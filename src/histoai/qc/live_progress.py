"""Live tile-progress preview written while a section is being analysed.

At the start of a section a small (``max_px``) composite of the image is built with
:func:`histoai.qc.thumbnails.composite_rgb`. As the tiled segmentation finishes tiles, their
core boxes are scaled to preview coordinates and painted (green tint + thin border = tile
with tissue, subtle grey = empty background tile). Two files in ``out_dir`` are replaced
atomically, so a viewer never reads a half-written file::

    live_progress.png    the preview with processed tiles painted
    live_progress.json   {"state", "section", "stage", "tiles_done", "tiles_total",
                          "n_cm_so_far", "elapsed_sec", "stages": {name: counts}, ...}

``n_cm_so_far`` counts the objects the cell segmentation has kept so far, before the shape
filters (at the end it equals the section's ``n_objects``, not ``n_cm_accepted``).

Everything happens at preview resolution (about 1024 x 1024 x 3 bytes) and writes are
throttled (every ``every`` tiles and at most every ``min_interval_s`` seconds), so the cost
is a strided read of the image at the start plus a few milliseconds per write. Full-resolution
outputs are still written only at the end, by the plugin.
"""

from __future__ import annotations

import io
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import dask.array as da
import numpy as np
from PIL import Image, ImageDraw

from histoai.io.models import SeriesInfo
from histoai.qc.thumbnails import composite_rgb, preview_level_for

PNG_NAME = "live_progress.png"
JSON_NAME = "live_progress.json"
DONE_RGB = (0, 255, 0)
EMPTY_RGB = (128, 128, 128)
BORDER_RGB = (0, 200, 0)


class TileProgress(Protocol):
    """What a plugin calls from inside its tiled loop (see ``run_tiled(on_tile=...)``)."""

    def begin_stage(self, name: str, tiles_total: int, *, paint: bool = True) -> None: ...

    def tile_done(self, box_yx: tuple[int, int, int, int], n_objects: int, empty: bool) -> None: ...


def _atomic_write_bytes(path: Path, data: bytes, retries: int = 5) -> bool:
    """Write via a temp file + ``os.replace``. On Windows the target can be briefly locked
    by a reader; then retry a few times and otherwise skip this update (it is only a preview)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    tmp.unlink(missing_ok=True)
    return False


class LiveProgress:
    """Writes ``live_progress.png`` / ``.json`` for one section at a time."""

    def __init__(self, out_dir: Path, *, max_px: int = 1024, every: int = 1, min_interval_s: float = 0.5,
                 alpha: float = 0.35, empty_alpha: float = 0.25) -> None:
        self.out_dir = Path(out_dir)
        self.max_px = max_px
        self.every = max(1, every)
        self.min_interval_s = min_interval_s
        self.alpha = alpha
        self.empty_alpha = empty_alpha
        self._base: np.ndarray | None = None
        self._scale = (1.0, 1.0)
        self._done: list[tuple[int, int, int, int]] = []
        self._empty: list[tuple[int, int, int, int]] = []
        self._meta: dict[str, Any] = {}
        self._paint = True
        self._since_write = 0
        self._last_write = 0.0
        self._t0 = time.perf_counter()
        self.writes = 0

    @property
    def png_path(self) -> Path:
        return self.out_dir / PNG_NAME

    @property
    def json_path(self) -> Path:
        return self.out_dir / JSON_NAME

    # ------------------------------------------------------------------ lifecycle
    def start_section(self, image: da.Array, info: SeriesInfo, *, section: str = "",
                      sections_done: int = 0, sections_total: int = 1) -> None:
        """Build the preview from a strided read of ``image`` (C, Z, Y, X or C, Y, X)."""
        self._t0 = time.perf_counter()
        step = 2 ** preview_level_for(info, self.max_px)
        sub = image[..., ::step, ::step]
        planes = sub.max(axis=1) if sub.ndim == 4 else sub
        self._base = composite_rgb(np.asarray(planes.compute()), info)
        h, w = image.shape[-2:]
        ph, pw = self._base.shape[:2]
        self._scale = (ph / h, pw / w)
        self._done, self._empty = [], []
        self._meta = {"state": "running", "section": section, "sections_done": sections_done,
                      "sections_total": sections_total, "stage": "preparing", "stage_index": 0,
                      "tiles_done": 0, "tiles_total": 0, "tiles_empty": 0, "n_cm_so_far": 0,
                      "image_shape_yx": [int(h), int(w)], "preview_shape_yx": [int(ph), int(pw)],
                      "stages": {}, "qc_image": None}
        self._write()

    def begin_stage(self, name: str, tiles_total: int, *, paint: bool = True) -> None:
        """A new tiled pass. Only painted stages (the cell segmentation) colour tiles; later
        passes (capillaries, nuclei) update the counters on top of the finished picture."""
        if paint:
            self._done, self._empty = [], []
        self._paint = paint
        self._meta.update(stage=name, stage_index=int(self._meta.get("stage_index", 0)) + 1,
                          tiles_done=0, tiles_total=int(tiles_total), tiles_empty=0)
        if tiles_total:
            self._meta.setdefault("stages", {})[name] = {"tiles_done": 0, "tiles_total": int(tiles_total),
                                                         "tiles_empty": 0}
        self._write()

    def tile_done(self, box_yx: tuple[int, int, int, int], n_objects: int, empty: bool) -> None:
        """``box_yx`` = (y0, y1, x0, x1) of the tile core in full-resolution pixels."""
        m = self._meta
        m["tiles_done"] = int(m.get("tiles_done", 0)) + 1
        if empty:
            m["tiles_empty"] = int(m.get("tiles_empty", 0)) + 1
        if (hist := m.get("stages", {}).get(m.get("stage"))) is not None:
            hist["tiles_done"], hist["tiles_empty"] = m["tiles_done"], m.get("tiles_empty", 0)
        if self._paint:
            (self._empty if empty else self._done).append(box_yx)
            m["n_cm_so_far"] = int(m.get("n_cm_so_far", 0)) + int(n_objects)
        self._since_write += 1
        last = m["tiles_done"] >= m.get("tiles_total", 0)
        if last or (self._since_write >= self.every
                    and time.perf_counter() - self._last_write >= self.min_interval_s):
            self._write()

    def finish_section(self, qc_image: Path | None = None, extra: dict[str, Any] | None = None) -> None:
        self._meta.update(state="section_done", qc_image=str(qc_image) if qc_image else None,
                          sections_done=int(self._meta.get("sections_done", 0)) + 1, **(extra or {}))
        self._write()

    def finish_run(self) -> None:
        self._meta["state"] = "done"
        self._write(image=False)

    def fail(self, error: str) -> None:
        self._meta.update(state="failed", error=error)
        self._write(image=False)

    # ------------------------------------------------------------------ rendering
    def _to_preview(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        y0, y1, x0, x1 = box
        sy, sx = self._scale
        ph, pw = self._base.shape[:2] if self._base is not None else (0, 0)
        py0, px0 = int(y0 * sy), int(x0 * sx)
        py1 = min(ph, max(py0 + 1, int(round(y1 * sy))))
        px1 = min(pw, max(px0 + 1, int(round(x1 * sx))))
        return py0, py1, px0, px1

    def render(self) -> np.ndarray:
        """Current preview as (Y, X, 3) uint8."""
        if self._base is None:
            raise RuntimeError("start_section() first")
        out = self._base.astype(np.float32)
        for boxes, rgb, a in ((self._empty, EMPTY_RGB, self.empty_alpha), (self._done, DONE_RGB, self.alpha)):
            if not boxes:
                continue
            mask = np.zeros(out.shape[:2], bool)
            for b in boxes:
                y0, y1, x0, x1 = self._to_preview(b)
                mask[y0:y1, x0:x1] = True
            out[mask] = out[mask] * (1 - a) + np.asarray(rgb, np.float32) * a
        img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        if self._done:
            d = ImageDraw.Draw(img)
            for b in self._done:
                y0, y1, x0, x1 = self._to_preview(b)
                d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=BORDER_RGB, width=1)
        return np.asarray(img)

    def status(self) -> dict[str, Any]:
        return {**self._meta, "elapsed_sec": round(time.perf_counter() - self._t0, 1), "updated": time.time()}

    def _write(self, image: bool = True) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if image and self._base is not None:
            buf = io.BytesIO()
            Image.fromarray(self.render()).save(buf, format="PNG", compress_level=1)
            _atomic_write_bytes(self.png_path, buf.getvalue())
        _atomic_write_bytes(self.json_path, json.dumps(self.status(), indent=2).encode())
        self._since_write = 0
        self._last_write = time.perf_counter()
        self.writes += 1


def read_status(out_dir: Path) -> dict[str, Any] | None:
    """The newest ``live_progress.json`` in ``out_dir`` or one level below (``--stain all``
    writes ``<out>/<stain>/``). Adds ``png`` (path) and ``dir``. ``None`` if there is none."""
    out_dir = Path(out_dir)
    cands: Sequence[Path] = [out_dir / JSON_NAME, *out_dir.glob(f"*/{JSON_NAME}")]
    found = [p for p in cands if p.is_file()]
    if not found:
        return None
    newest = max(found, key=lambda p: p.stat().st_mtime)
    try:
        data = json.loads(newest.read_text())
    except (OSError, ValueError):
        return None  # mid-replace on some filesystems: try again on the next refresh
    png = newest.with_name(PNG_NAME)
    data["png"] = str(png) if png.is_file() else None
    data["dir"] = str(newest.parent)
    return data
