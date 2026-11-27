"""Export representative crops with baseline predictions for human correction.

Layout of a crops directory::

    manifest.csv                     one row per crop (metadata + paths + status)
    export.json                      parameters, predictor description, run record
    <crop_id>/image.tif              (C, Y, X) raw crop, original dtype, channel names in meta
    <crop_id>/pred_labels.tif        baseline instance labels (int32)
    <crop_id>/corrected_labels.tif   written by the Napari widget (or by hand)
    <crop_id>/meta.json              animal/section metadata, crop position, µm/px, predictor

Crops are sampled reproducibly (``seed`` + section identity), only where the baseline finds
enough objects, and spread over the section (non-overlapping candidate grid).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from skimage.segmentation import relabel_sequential

from histoai.core.engine import _safe, sample_meta
from histoai.core.provenance import RunRecord
from histoai.io import ChannelMapper, open_image
from histoai.metadata.schema import SampleRecord, SampleSheet
from histoai.plugins import get_plugin

PRED, CORRECTED, IMAGE, META = "pred_labels.tif", "corrected_labels.tif", "image.tif", "meta.json"


@dataclass(frozen=True)
class CropBox:
    y0: int
    x0: int
    size: int


def section_seed(seed: int, sample: SampleRecord) -> int:
    key = f"{seed}|{sample.animal_id}|{sample.organ}|{sample.stain}|{sample.section_id}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def candidate_boxes(shape_yx: tuple[int, int], size: int) -> list[CropBox]:
    h, w = shape_yx
    ys = range(0, max(1, h - size + 1), size)
    xs = range(0, max(1, w - size + 1), size)
    return [CropBox(y, x, min(size, h, w)) for y in ys for x in xs]


def load_run_params(run_dir: Path, stain: str) -> dict[str, Any]:
    f = Path(run_dir) / f"params_{stain}.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: is {run_dir} an `histoai analyze` output for {stain}?")
    return json.loads(f.read_text())["params"]


def export_crops(
    sheet: SampleSheet,
    stain: str,
    out_dir: Path,
    *,
    params: dict[str, Any] | None = None,
    per_section: int = 3,
    crop_um: float = 200.0,
    halo_um: float = 30.0,
    min_objects: int = 10,
    seed: int = 0,
    animals: list[str] | None = None,
    reader: str = "auto",
    channel_mapper: ChannelMapper | None = None,
    run_dir: Path | None = None,
) -> pd.DataFrame:
    plugin = get_plugin(stain)(params)
    if plugin.hitl_target is None:
        raise ValueError(f"{stain}: no correctable instance labels (use `histoai hitl roi` for region masks)")
    samples = sheet.filter(stain=stain)
    if animals:
        samples = [s for s in samples if s.animal_id in set(animals)]
    if not samples:
        raise ValueError(f"No samples with stain {stain!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    described: dict[str, Any] = {}
    rec = RunRecord(command="hitl export-crops", parameters={
        "stain": plugin.key, "per_section": per_section, "crop_um": crop_um, "halo_um": halo_um,
        "min_objects": min_objects, "seed": seed, "run_dir": str(run_dir) if run_dir else None,
        "plugin_params": plugin.params.model_dump(mode="json")})
    for s in samples:
        with open_image(s.file, reader=reader, channel_mapper=channel_mapper,
                        channel_order=s.channel_order, pixel_size_override_um=s.pixel_size_um) as r:
            info = r.get_series(s.series_selector)
            image = r.get_dask(s.series_selector)
            img = image[:, 0] if image.shape[1] == 1 else image.max(axis=1)
            predict, described = plugin.hitl_predictor(image, info, s)
            px = info.pixel_size.x_um
            size, halo = int(round(crop_um / px)), int(round(halo_um / px))
            h, w = img.shape[-2:]
            rng = np.random.default_rng(section_seed(seed, s))
            boxes = candidate_boxes((h, w), size)
            order = rng.permutation(len(boxes))
            taken = 0
            for i in order:
                if taken >= per_section:
                    break
                b = boxes[i]
                y0, x0 = max(0, b.y0 - halo), max(0, b.x0 - halo)
                y1, x1 = min(h, b.y0 + b.size + halo), min(w, b.x0 + b.size + halo)
                window = np.asarray(img[:, y0:y1, x0:x1].compute())
                lab = predict(window)
                cy, cx = b.y0 - y0, b.x0 - x0
                lab = lab[cy:cy + b.size, cx:cx + b.size]
                crop = window[:, cy:cy + b.size, cx:cx + b.size]
                lab = relabel_sequential(lab.astype(np.int32))[0]
                n = int(lab.max())
                if n < min_objects:
                    continue
                taken += 1
                crop_id = _safe(f"{s.animal_id}_{s.organ}_{plugin.key}_{s.section_id}_y{b.y0}_x{b.x0}")
                d = out_dir / crop_id
                d.mkdir(exist_ok=True)
                tifffile.imwrite(d / IMAGE, crop, photometric="minisblack", compression="zlib")
                tifffile.imwrite(d / PRED, lab, compression="zlib")
                meta = {**sample_meta(s), "crop_id": crop_id, "target": plugin.hitl_target,
                        "y0": b.y0, "x0": b.x0, "size_px": b.size, "pixel_size_um": px,
                        "channels": [c.name for c in info.channels], "series_name": info.name,
                        "n_pred_objects": n, "predictor": described}
                (d / META).write_text(json.dumps(meta, indent=2, default=str))
                rows.append({k: v for k, v in meta.items() if k not in {"predictor", "channels"}})
            rec.add_input(s.file)
    manifest = pd.DataFrame(rows)
    if (out_dir / "manifest.csv").exists():  # re-export: keep older crops, replace same ids
        old = pd.read_csv(out_dir / "manifest.csv", dtype={"section_id": str, "animal_id": str})
        manifest = pd.concat([old[~old.crop_id.isin(manifest.crop_id)], manifest], ignore_index=True)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    (out_dir / "export.json").write_text(json.dumps(
        {"stain": plugin.key, "target": plugin.hitl_target, "predictor": described,
         "params": plugin.params.model_dump(mode="json")}, indent=2, default=str))
    rec.outputs.append(str(out_dir / "manifest.csv"))
    rec.write(out_dir / "_runs")
    return manifest


def crop_status(crops_dir: Path) -> pd.DataFrame:
    """Manifest plus whether each crop has a corrected mask yet."""
    m = pd.read_csv(crops_dir / "manifest.csv", dtype={"section_id": str, "animal_id": str})
    m["corrected"] = [(crops_dir / c / CORRECTED).exists() for c in m.crop_id]
    return m
