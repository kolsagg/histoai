"""Corrected crops -> training/validation dataset with leakage-free, reproducible splits.

The split unit is a *group* (default: animal), never a crop or section: every crop of an
animal lands in the same split, so a model is never validated on an animal it was trained on.
A group's split is decided once from a seeded hash and then stored in ``dataset.json``; adding
new animals later never moves existing ones (otherwise old validation crops could leak into
training).

Layout (Cellpose naming)::

    dataset.json                         splits per group, items, channels, seed, provenance
    train/<crop_id>_img.tif, _masks.tif  (C, Y, X) image + int32 labels
    val/<crop_id>_img.tif,   _masks.tif
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from skimage.segmentation import relabel_sequential

from histoai.hitl.crops import CORRECTED, IMAGE, META

SPLITS = ("train", "val")


def _hash01(seed: int, group: str) -> float:
    return int.from_bytes(hashlib.sha256(f"{seed}|{group}".encode()).digest()[:8], "little") / 2**64


def assign_splits(groups: list[str], *, val_fraction: float, seed: int,
                  existing: dict[str, str] | None = None) -> dict[str, str]:
    """Deterministic group -> split. Existing assignments are kept; new groups are added so
    that the validation share of *new* groups approaches ``val_fraction``, and with >= 2 groups
    in total there is always at least one validation and one training group."""
    out = dict(existing or {})
    new = sorted({g for g in groups if g not in out}, key=lambda g: _hash01(seed, g))
    n_val = math.floor(val_fraction * len(new) + 0.5)
    for i, g in enumerate(new):
        out[g] = "val" if i < n_val else "train"
    if len(out) >= 2:
        vals = [g for g, s in out.items() if s == "val"]
        trains = [g for g, s in out.items() if s == "train"]
        if not vals and new:  # only possible for newly added groups
            out[min(new, key=lambda g: _hash01(seed, g))] = "val"
        elif not trains and new:
            out[max(new, key=lambda g: _hash01(seed, g))] = "train"
    return out


def validate_labels(mask: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    mask = np.squeeze(np.asarray(mask))
    if mask.shape != shape:
        raise ValueError(f"{name}: corrected mask shape {mask.shape} != crop shape {shape}")
    if not np.issubdtype(mask.dtype, np.integer):
        if not np.allclose(mask, np.round(mask)):
            raise ValueError(f"{name}: corrected mask must be an integer label image")
        mask = np.round(mask)
    if mask.min() < 0:
        raise ValueError(f"{name}: negative labels")
    return relabel_sequential(mask.astype(np.int64))[0].astype(np.int32)


def import_corrections(
    crops_dir: Path,
    dataset_dir: Path,
    *,
    masks_dir: Path | None = None,
    val_fraction: float = 0.25,
    seed: int = 0,
    group_by: str = "animal_id",
    min_objects: int = 1,
) -> dict[str, Any]:
    """Add every crop that has a corrected mask to the dataset. ``masks_dir`` (optional) holds
    corrected masks named ``<crop_id>.tif`` instead of ``<crop_id>/corrected_labels.tif``."""
    crops_dir, dataset_dir = Path(crops_dir), Path(dataset_dir)
    meta_path = dataset_dir / "dataset.json"
    ds: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if ds and (ds.get("seed") != seed or ds.get("group_by") != group_by):
        raise ValueError(f"{dataset_dir} was built with seed={ds.get('seed')} group_by={ds.get('group_by')}; "
                         "use the same values (changing them would reshuffle splits and leak data)")
    items: dict[str, dict[str, Any]] = {i["crop_id"]: i for i in ds.get("items", [])}
    found: list[tuple[dict[str, Any], Path]] = []
    skipped: list[str] = []
    for d in sorted(p for p in crops_dir.iterdir() if (p / META).exists()):
        corrected = (Path(masks_dir) / f"{d.name}.tif") if masks_dir else d / CORRECTED
        if not corrected.exists():
            skipped.append(d.name)
            continue
        found.append((json.loads((d / META).read_text()), corrected))
    if not found and not items:
        raise ValueError(f"No corrected masks found in {masks_dir or crops_dir}")

    groups = [str(m[group_by]) for m, _ in found] + [i["group"] for i in items.values()]
    splits = assign_splits(groups, val_fraction=val_fraction, seed=seed, existing=ds.get("splits"))
    for sp in SPLITS:
        (dataset_dir / sp).mkdir(parents=True, exist_ok=True)

    added = 0
    channels = ds.get("channels")
    for meta, corrected in found:
        img = tifffile.imread(crops_dir / meta["crop_id"] / IMAGE)
        img = img[None] if img.ndim == 2 else img
        if channels is not None and meta["channels"] != channels:
            raise ValueError(f"{meta['crop_id']}: channels {meta['channels']} differ from dataset {channels}")
        channels = meta["channels"]
        masks = validate_labels(tifffile.imread(corrected), img.shape[-2:], meta["crop_id"])
        if masks.max() < min_objects:
            skipped.append(meta["crop_id"])
            continue
        group = str(meta[group_by])
        split = splits[group]
        old = items.get(meta["crop_id"])
        if old and old["split"] != split:  # cannot happen with stored splits; guard anyway
            raise RuntimeError(f"{meta['crop_id']} would move from {old['split']} to {split}")
        tifffile.imwrite(dataset_dir / split / f"{meta['crop_id']}_img.tif", img, photometric="minisblack", compression="zlib")
        tifffile.imwrite(dataset_dir / split / f"{meta['crop_id']}_masks.tif", masks, compression="zlib")
        items[meta["crop_id"]] = {
            "crop_id": meta["crop_id"], "split": split, "group": group, "animal_id": meta["animal_id"],
            "genotype": meta["genotype"], "condition": meta["condition"], "section_id": meta["section_id"],
            "n_objects": int(masks.max()), "pixel_size_um": meta["pixel_size_um"],
            "target": meta.get("target"), "stain": meta["stain"], "organ": meta["organ"],
            "source": str(corrected), "predictor": meta.get("predictor", {})}
        added += 1

    ds = {"created_utc": ds.get("created_utc", datetime.now(UTC).isoformat()),
          "updated_utc": datetime.now(UTC).isoformat(), "seed": seed, "group_by": group_by,
          "val_fraction": val_fraction, "channels": channels, "splits": splits,
          "items": sorted(items.values(), key=lambda i: i["crop_id"])}
    meta_path.write_text(json.dumps(ds, indent=2, default=str))
    check_no_leakage(ds)
    return {"added": added, "skipped_uncorrected": skipped, "n_train": sum(i["split"] == "train" for i in ds["items"]),
            "n_val": sum(i["split"] == "val" for i in ds["items"]), "splits": splits}


def check_no_leakage(ds: dict[str, Any]) -> None:
    seen: dict[str, set[str]] = {}
    for i in ds["items"]:
        seen.setdefault(i["group"], set()).add(i["split"])
        seen.setdefault(f"animal:{i['animal_id']}", set()).add(i["split"])
    bad = {g: s for g, s in seen.items() if len(s) > 1}
    if bad:
        raise RuntimeError(f"Data leakage: groups in several splits: {bad}")


def load_split(dataset_dir: Path, split: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """[(crop_id, (C, Y, X) image, labels)] for one split."""
    d = Path(dataset_dir) / split
    out = []
    for f in sorted(d.glob("*_img.tif")):
        cid = f.name.removesuffix("_img.tif")
        img = tifffile.imread(f)
        out.append((cid, img[None] if img.ndim == 2 else img, tifffile.imread(d / f"{cid}_masks.tif")))
    return out


def dataset_fingerprint(dataset_dir: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(Path(dataset_dir).glob("*/*.tif")):
        h.update(f"{f.parent.name}/{f.name}".encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()
