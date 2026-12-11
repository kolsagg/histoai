"""Cellpose fine-tuning on a HITL dataset, registered as a new model version."""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from histoai.core.device import select_device
from histoai.core.provenance import RunRecord
from histoai.hitl import cellpose_backend as cb
from histoai.hitl.dataset import check_no_leakage, dataset_fingerprint, load_split
from histoai.hitl.registry import ModelRegistry, ModelVersion
from histoai.plugins import get_plugin


def _default_learning_rate() -> float:
    """Cellpose 4 (cpsam, AdamW) icin 1e-5, cellpose 3 (SGD) veya kurulu degilse 0.1."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return 1e-5 if int(version("cellpose").split(".")[0]) >= 4 else 0.1
    except PackageNotFoundError:
        return 0.1


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stain: str = "wga_ib4"
    organ: str = "heart"
    channel: str = Field("WGA", description="Image channel the model sees")
    base_model: str = Field("cyto3", description="Built-in, registry reference or weights file to start from")
    epochs: int = Field(100, ge=1)
    learning_rate: float = Field(default_factory=_default_learning_rate, gt=0,
                             description="Default follows installed cellpose: 0.1 (v3, SGD), 1e-5 (v4, AdamW)")
    weight_decay: float = Field(1e-4, ge=0)
    batch_size: int = Field(8, ge=1)
    min_train_masks: int = Field(5, ge=0)
    diameter_um: float = Field(18.0, gt=0, description="Typical object diameter; stored with the model")
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    seed: int = 0
    notes: str = ""


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def _channel(img: np.ndarray, channels: list[str], name: str) -> np.ndarray:
    lower = [c.lower() for c in channels]
    if name.lower() not in lower:
        raise ValueError(f"channel {name!r} not in dataset channels {channels}")
    return img[lower.index(name.lower())].astype(np.float32)


def train_model(dataset_dir: Path, cfg: TrainConfig, registry: ModelRegistry) -> ModelVersion:
    """Fine-tune ``cfg.base_model`` on the train split, validate on val, register the weights."""
    dataset_dir = Path(dataset_dir)
    ds = json.loads((dataset_dir / "dataset.json").read_text())
    check_no_leakage(ds)
    channels = ds["channels"]
    train = load_split(dataset_dir, "train")
    val = load_split(dataset_dir, "val")
    if not train:
        raise ValueError(f"{dataset_dir}: no training crops (import corrected masks first)")
    px = {i["pixel_size_um"] for i in ds["items"]}
    if len(px) > 1:
        raise ValueError(f"crops have different pixel sizes {sorted(px)}; resample before training")
    pixel_um = px.pop()
    _seed_everything(cfg.seed)
    device = select_device(cfg.device)
    resolved = cb.resolve_model(cfg.base_model, registry)
    model = cb.load_model(resolved, device.name)
    rec = RunRecord(command="hitl train", parameters={"config": cfg.model_dump(), "dataset": str(dataset_dir)})
    plugin_input = get_plugin(cfg.stain).hitl_model_input(channels)

    def to_input(img: np.ndarray) -> np.ndarray:
        return np.asarray(plugin_input(img), np.float32) if plugin_input else _channel(img, channels, cfg.channel)

    with tempfile.TemporaryDirectory() as tmp:
        weights, losses = cb.train(
            model, [to_input(i) for _, i, _ in train], [m for _, _, m in train],
            [to_input(i) for _, i, _ in val], [m for _, _, m in val],
            save_dir=Path(tmp), model_name=f"{cfg.stain}_{cfg.organ}", epochs=cfg.epochs,
            learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay, batch_size=cfg.batch_size,
            min_train_masks=cfg.min_train_masks)
        info: dict[str, Any] = {
            "framework": "cellpose", "base_model": resolved.describe(), "training_config": cfg.model_dump(),
            "channel": "plugin membrane signal" if plugin_input else cfg.channel,
            "diameter_um": cfg.diameter_um, "pixel_size_um": pixel_um,
            "device": {"name": device.name, "reason": device.reason},
            "dataset": {"path": str(dataset_dir.resolve()), "fingerprint": dataset_fingerprint(dataset_dir),
                        "n_train": len(train), "n_val": len(val), "seed": ds["seed"], "group_by": ds["group_by"],
                        "train_groups": sorted({g for g, s in ds["splits"].items() if s == "train"}),
                        "val_groups": sorted({g for g, s in ds["splits"].items() if s == "val"}),
                        "n_train_objects": int(sum(m.max() for _, _, m in train))},
            "losses": losses, "run_record": rec.model_dump(),
        }
        return registry.register(cfg.stain, cfg.organ, weights, info)
