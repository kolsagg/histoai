"""Benchmark segmentation models on held-out corrected crops, with side-by-side QC PNGs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from histoai.core.provenance import RunRecord
from histoai.hitl.dataset import load_split
from histoai.hitl.metrics import iou_matrix, match_instances, summarise
from histoai.plugins import get_plugin
from histoai.qc.overlays import save_png, stretch

MATCH, FALSE_POS, GT_COLOR, MISSED = (0, 230, 0), (255, 60, 60), (255, 255, 255), (255, 170, 0)


def _outline_panel(gray: np.ndarray, labels: np.ndarray, colors: dict[int, tuple[int, int, int]],
                   default: tuple[int, int, int], title: str) -> np.ndarray:
    rgb = np.repeat((stretch(gray) * 200)[..., None], 3, -1).astype(np.uint8)
    b = find_boundaries(labels, mode="inner")
    lut = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    lut[1:] = default
    for k, c in colors.items():
        lut[k] = c
    rgb[b] = lut[labels[b]]
    pil = Image.fromarray(rgb)
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, 8 + 6 * len(title), 15], fill=(0, 0, 0))
    d.text((4, 2), title, fill=(255, 255, 255))
    return np.asarray(pil)


def _matched(gt: np.ndarray, pred: np.ndarray, thr: float) -> tuple[set[int], set[int]]:
    from scipy.optimize import linear_sum_assignment

    iou = iou_matrix(gt, pred)
    if not iou.size:
        return set(), set()
    r, c = linear_sum_assignment(-iou)
    keep = iou[r, c] >= thr
    return {int(i) + 1 for i in r[keep]}, {int(j) + 1 for j in c[keep]}


def comparison_png(gray: np.ndarray, gt: np.ndarray, preds: dict[str, np.ndarray],
                   metrics: dict[str, dict[str, Any]], path: Path, thr: float = 0.5) -> Path:
    """Panels: raw | corrected GT (orange = missed by the last model) | each model
    (green = matched, red = false positive)."""
    last = list(preds)[-1]
    gt_hit, _ = _matched(gt, preds[last], thr)
    panels = [np.repeat((stretch(gray) * 255)[..., None], 3, -1).astype(np.uint8),
              _outline_panel(gray, gt, dict.fromkeys(gt_hit, GT_COLOR), MISSED, f"corrected (n={int(gt.max())})")]
    for name, lab in preds.items():
        _, hit = _matched(gt, lab, thr)
        m = metrics[name]
        panels.append(_outline_panel(gray, lab, dict.fromkeys(hit, MATCH), FALSE_POS,
                                     f"{name}: F1 {m['f1']:.2f} IoU {m['mean_matched_iou']:.2f}"))
    sep = np.full((gray.shape[0], 4, 3), 255, np.uint8)
    row = [panels[0]]
    for pnl in panels[1:]:
        row += [sep, pnl]
    return save_png(np.concatenate(row, 1), path)


def evaluate_models(dataset_dir: Path, models: list[str], out_dir: Path, *, split: str = "val",
                    iou_threshold: float = 0.5, params: dict[str, Any] | None = None,
                    max_png: int = 12) -> pd.DataFrame:
    """Run each model on the crops of ``split`` and compare with the corrected masks.

    Returns one summary row per model; writes ``eval_summary.csv``, ``eval_per_crop.csv``,
    ``eval.json`` and ``compare_<crop_id>.png``.
    """
    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    ds = json.loads((dataset_dir / "dataset.json").read_text())
    items = {i["crop_id"]: i for i in ds["items"]}
    crops = load_split(dataset_dir, split)
    if not crops:
        raise ValueError(f"{dataset_dir}: no crops in split {split!r}")
    stain = {i["stain"] for i in ds["items"]}.pop()
    plugin = get_plugin(stain)
    pixel_um = items[crops[0][0]]["pixel_size_um"]
    channels = ds["channels"]
    lower = [c.lower() for c in channels]
    wga = lower.index("wga") if "wga" in lower else 0  # display channel
    predictors = {}
    described = {}
    for m in models:
        predictors[m], described[m] = plugin.hitl_crop_predictor(m, channels, pixel_um, params)
    rows: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, (cid, img, gt) in enumerate(crops):
        preds = {m: np.asarray(fn(img), np.int32) for m, fn in predictors.items()}
        res = {m: match_instances(gt, lab, iou_threshold) for m, lab in preds.items()}
        for m, r in res.items():
            rows.append({"model": m, "crop_id": cid, "animal_id": items[cid]["animal_id"], **r})
        if k < max_png:
            comparison_png(img[wga], gt, preds, res, out_dir / f"compare_{cid}.png", iou_threshold)
    per_crop = pd.DataFrame(rows)
    summary = pd.DataFrame([{"model": m, **summarise(per_crop[per_crop.model == m].to_dict("records"))}
                            for m in models])
    per_crop.to_csv(out_dir / "eval_per_crop.csv", index=False)
    summary.to_csv(out_dir / "eval_summary.csv", index=False)
    rec = RunRecord(command="hitl eval", parameters={"dataset": str(dataset_dir), "models": models,
                                                     "split": split, "iou_threshold": iou_threshold})
    (out_dir / "eval.json").write_text(json.dumps(
        {"summary": summary.to_dict("records"), "models": described, "split": split,
         "val_groups": sorted({items[c]["group"] for c, _, _ in crops}), "run_record": rec.model_dump()},
        indent=2, default=str))
    return summary
