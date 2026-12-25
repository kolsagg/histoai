"""Live tile-progress preview: run_tiled callbacks, PNG/JSON writer, engine + UI plumbing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
from PIL import Image

from histoai.core.engine import analyze_sheet
from histoai.core.tiling import TileGrid, run_tiled
from histoai.io import open_image
from histoai.metadata import SampleSheet
from histoai.qc.live_progress import JSON_NAME, PNG_NAME, LiveProgress, read_status
from histoai.ui import core


def _blobs_top_left(h: int = 300, w: int = 300) -> np.ndarray:
    img = np.zeros((h, w), np.uint16)
    yy, xx = np.mgrid[:h, :w]
    for cy, cx in [(20, 20), (20, 60), (60, 30), (80, 80)]:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= 36] = 1000
    return img


def _seg(tile: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    return ndi.label(tile[0] > 0)[0]


def test_run_tiled_calls_on_tile_once_per_tile() -> None:
    img = _blobs_top_left()
    grid = TileGrid(img.shape, 100, 10)
    calls: list[tuple[int, int, bool]] = []
    res = run_tiled(da.from_array(img[None]), _seg, grid, on_tile=lambda t, n, e: calls.append((t.index, n, e)))
    assert [c[0] for c in calls] == list(range(grid.n_tiles))
    assert sum(c[1] for c in calls) == len(res.objects) == 4
    assert calls[0][2] is False and sum(c[2] for c in calls) >= 5  # blobs only in the top-left tiles


def _section(study: Path):  # noqa: ANN202
    s = SampleSheet.load(study).samples[0]
    r = open_image(s.file, channel_order=s.channel_order, pixel_size_override_um=s.pixel_size_um)
    return r, r.get_dask(s.series_selector), r.get_series(s.series_selector)


def test_live_progress_paints_tiles_atomically(study: Path, tmp_path: Path) -> None:
    r, image, info = _section(study)
    with r:
        live = LiveProgress(tmp_path, max_px=256, min_interval_s=0)
        live.start_section(image, info, section="A1/S1")
        h, w = image.shape[-2:]
        live.begin_stage("cells", 4)
        live.tile_done((0, h // 2, 0, w // 2), 7, False)
        live.tile_done((0, h // 2, w // 2, w), 0, True)
    st = json.loads((tmp_path / JSON_NAME).read_text())
    assert st["state"] == "running" and st["section"] == "A1/S1" and st["stage"] == "cells"
    assert (st["tiles_done"], st["tiles_total"], st["tiles_empty"], st["n_cm_so_far"]) == (2, 4, 1, 7)
    assert st["elapsed_sec"] >= 0 and st["stages"]["cells"]["tiles_done"] == 2
    png = np.asarray(Image.open(tmp_path / PNG_NAME).convert("RGB")).astype(int)
    assert max(png.shape[:2]) <= 256
    ph, pw = png.shape[:2]
    base = live._base.astype(int)  # noqa: SLF001
    inner = (slice(4, ph // 2 - 4), slice(4, pw // 2 - 4))
    assert (png[inner][..., 1] - base[inner][..., 1]).mean() > 20  # green tint on the processed tile
    grey = (slice(4, ph // 2 - 4), slice(pw // 2 + 4, pw - 4))
    assert np.abs(png[grey] - (0.75 * base[grey] + 0.25 * 128)).max() <= 2  # subtle grey on the empty one
    untouched = (slice(ph // 2 + 4, ph), slice(0, pw))
    assert np.array_equal(png[untouched], base[untouched])
    assert not list(tmp_path.glob("*.tmp"))
    live.finish_section(tmp_path / "qc_overview.png")
    assert read_status(tmp_path)["state"] == "section_done"


def test_live_progress_throttles_writes(study: Path, tmp_path: Path) -> None:
    r, image, info = _section(study)
    with r:
        live = LiveProgress(tmp_path, max_px=128, every=5, min_interval_s=0)
        live.start_section(image, info)
    live.begin_stage("cells", 12)
    n0 = live.writes
    for i in range(12):
        live.tile_done((0, 10, i, i + 1), 1, False)
    assert live.writes - n0 == 3  # after tiles 5, 10 and the last one


@pytest.mark.slow
def test_analyze_writes_live_progress(study: Path, tmp_path: Path) -> None:
    sheet = SampleSheet.load(study)
    out = tmp_path / "run"
    secs = analyze_sheet(sheet, "wga_ib4", out, params={"tiling": {"tile_px": 200}},
                         animals=[sheet.samples[0].animal_id])
    st = read_status(out)
    assert st is not None and st["state"] == "done" and st["png"]
    assert st["sections_done"] == st["sections_total"] == len(secs) == 2
    cells = st["stages"]["cardiomyocytes (WGA)"]
    assert cells["tiles_done"] == cells["tiles_total"] == int(secs.n_tiles.iloc[-1]) == 9
    assert st["n_cm_so_far"] == int(secs.n_objects.iloc[-1])
    assert Path(st["qc_image"]).name == "qc_overview.png" and Path(st["qc_image"]).is_file()
    off = tmp_path / "off"
    analyze_sheet(sheet, "wga_ib4", off, animals=[sheet.samples[0].animal_id], live=False)
    assert read_status(off) is None


def test_ui_live_status_and_caption(tmp_path: Path) -> None:
    sub = tmp_path / "wga_ib4"
    sub.mkdir()
    (sub / JSON_NAME).write_text(json.dumps({
        "state": "running", "section": "M1/S2", "sections_done": 1, "sections_total": 4,
        "stage": "cardiomyocytes (WGA)", "tiles_done": 37, "tiles_total": 120, "tiles_empty": 5,
        "n_cm_so_far": 1234, "elapsed_sec": 85.2, "updated": 2e9}))
    st = core.live_status(tmp_path)
    assert st is not None and st["dir"] == str(sub) and st["png"] is None
    assert core.live_status(tmp_path, since=3e9) is None  # left over from an earlier run
    cap = core.live_caption(st)
    assert cap == "section M1/S2 (2/4) · cardiomyocytes (WGA) · 37/120 tiles (5 empty) · 1,234 cells segmented so far · 85 s"


def test_run_streaming_ticks_while_silent() -> None:
    ticks: list[int] = []
    lines: list[str] = []
    code = "import time, sys; print('start', flush=True); time.sleep(1.0); print('end'); sys.exit(4)"
    rc = core.run_streaming([sys.executable, "-c", code], lines.append, on_tick=lambda: ticks.append(1), tick_s=0.2)
    assert rc == 4 and lines == ["start", "end"]
    assert len(ticks) >= 4
