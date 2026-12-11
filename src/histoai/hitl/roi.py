"""ROI masks for region-aware plugins (Sirius Red ``roi_mask``): preview, save, sheet update.

Mask format (what :func:`histoai.plugins.sirius_red.plugin.load_roi_mask` reads): a single-band
8-bit PNG (or TIFF) with the section's aspect ratio, at any resolution, codes
``0 = automatic``, ``1 = perivascular``, ``2 = exclude``.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from histoai.core.engine import _safe
from histoai.io import ChannelMapper, open_image
from histoai.metadata.schema import SampleRecord, normalise_token
from histoai.qc.overlays import stretch

ROI_CODES = {0: "automatic", 1: "perivascular", 2: "exclude"}


def preview_rgb(image: da.Array, is_rgb: bool, max_px: int) -> tuple[np.ndarray, int]:
    """Lazy (C, Z, Y, X) -> (Y', X', 3) uint8 preview and its downsample factor."""
    img = image[:, 0] if image.shape[1] == 1 else image.max(axis=1)
    h, w = img.shape[-2:]
    f = max(1, math.ceil(max(h, w) / max_px))
    hh, ww = (h // f) * f, (w // f) * f
    low = da.coarsen(np.mean, img[:, :hh, :ww].astype(np.float32), {1: f, 2: f}).compute()
    if is_rgb:
        return np.clip(np.moveaxis(low[:3], 0, -1), 0, 255).astype(np.uint8), f
    cols = [(0, 255, 0), (255, 0, 255), (0, 128, 255)]
    out = np.zeros(low.shape[1:] + (3,), np.float32)
    for ch, col in zip(low[:3], cols, strict=False):
        out += stretch(ch)[..., None] * np.asarray(col, np.float32)
    return np.clip(out, 0, 255).astype(np.uint8), f


def save_roi_mask(mask: np.ndarray, path: Path) -> Path:
    mask = np.squeeze(np.asarray(mask))
    if mask.ndim != 2:
        raise ValueError(f"ROI mask must be 2-D, got {mask.shape}")
    bad = set(np.unique(mask).tolist()) - set(ROI_CODES)
    if bad:
        raise ValueError(f"ROI mask has codes {sorted(bad)}; allowed {ROI_CODES}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".tif", ".tiff"}:
        import tifffile

        tifffile.imwrite(path, mask.astype(np.uint8), compression="zlib")
    else:
        Image.fromarray(mask.astype(np.uint8), mode="L").save(path.with_suffix(".png"))
        path = path.with_suffix(".png")
    return path


def roi_mask_name(sample: SampleRecord) -> str:
    return _safe(f"{sample.animal_id}_{sample.organ}_{sample.stain}_{sample.section_id}") + "_roi.png"


def _match(row: dict[str, Any], sample: SampleRecord) -> bool:
    return (str(row.get("animal_id")) == sample.animal_id and str(row.get("section_id")) == sample.section_id
            and normalise_token(str(row.get("stain"))) == sample.stain)


def set_sheet_roi(sheet_path: Path, sample: SampleRecord, mask_path: Path, *, backup: bool = True) -> None:
    """Write ``mask_path`` (relative to the sheet when possible) into the ``roi_mask`` column of
    the sample's row. The first edit keeps a ``.bak`` copy of the original sheet."""
    sheet_path = Path(sheet_path)
    if backup and not sheet_path.with_suffix(sheet_path.suffix + ".bak").exists():
        shutil.copy2(sheet_path, sheet_path.with_suffix(sheet_path.suffix + ".bak"))
    try:
        rel = Path(mask_path).resolve().relative_to(sheet_path.parent.resolve()).as_posix()
    except ValueError:
        rel = Path(mask_path).resolve().as_posix()
    suffix = sheet_path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(sheet_path, sep=sep, dtype=str, keep_default_na=False, comment="#")
        if "roi_mask" not in df.columns:
            df["roi_mask"] = ""
        hits = [i for i, r in df.iterrows() if _match(r.to_dict(), sample)]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} rows match {sample.animal_id}/{sample.section_id} in {sheet_path}")
        df.loc[hits[0], "roi_mask"] = rel
        df.to_csv(sheet_path, sep=sep, index=False)
    else:
        data = yaml.safe_load(sheet_path.read_text())
        rows = data["samples"] if isinstance(data, dict) else data
        hits = [r for r in rows if _match(r, sample)]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} rows match {sample.animal_id}/{sample.section_id} in {sheet_path}")
        hits[0]["roi_mask"] = rel
        sheet_path.write_text(yaml.safe_dump(data, sort_keys=False))


class RoiSession:
    """Headless model behind the Napari ROI widget: one section's preview + editable mask."""

    def __init__(self, sheet_path: Path, sample: SampleRecord, *, max_px: int = 2048, reader: str = "auto",
                 channel_mapper: ChannelMapper | None = None, masks_dir: Path | None = None) -> None:
        self.sheet_path, self.sample = Path(sheet_path), sample
        with open_image(sample.file, reader=reader, channel_mapper=channel_mapper,
                        channel_order=sample.channel_order, pixel_size_override_um=sample.pixel_size_um) as r:
            info = r.get_series(sample.series_selector)
            self.preview, self.factor = preview_rgb(r.get_dask(sample.series_selector), info.is_rgb, max_px)
            self.pixel_um = info.pixel_size.x_um * self.factor
            self.full_shape = info.size_yx
        self.masks_dir = Path(masks_dir) if masks_dir else self.sheet_path.parent / "roi_masks"
        self.mask = np.zeros(self.preview.shape[:2], np.uint8)
        if sample.roi_mask is not None and Path(sample.roi_mask).exists():
            from histoai.plugins.sirius_red.plugin import load_roi_mask

            self.mask = load_roi_mask(Path(sample.roi_mask), self.mask.shape).astype(np.uint8)

    @property
    def mask_path(self) -> Path:
        return self.masks_dir / roi_mask_name(self.sample)

    def save(self, update_sheet: bool = True) -> Path:
        path = save_roi_mask(self.mask, self.mask_path)
        (path.with_suffix(".json")).write_text(json.dumps(
            {"codes": ROI_CODES, "mask_shape": list(self.mask.shape), "full_shape": list(self.full_shape),
             "downsample": self.factor, "pixel_size_um": self.pixel_um, "file": str(self.sample.file),
             "series": self.sample.series}, indent=2))
        if update_sheet:
            set_sheet_roi(self.sheet_path, self.sample, path)
            self.sample.roi_mask = path
        return path
