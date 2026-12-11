"""Thin, version-tolerant wrapper around Cellpose (3.x and 4.x): load, predict, fine-tune.

Everything that touches the ``cellpose`` package lives here, so the rest of HistoAI (and the
headless tests, which inject a fake ``cellpose`` module) never depends on its API details.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from histoai.hitl.registry import ModelRegistry, ModelVersion, is_registry_ref

BUILTIN_MODELS = {"cyto", "cyto2", "cyto3", "nuclei", "cpsam", "tissuenet_cp3", "livecell_cp3"}


class CellposeUnavailable(ImportError):
    pass


def _import() -> tuple[Any, Any]:
    try:
        import torch
        from cellpose import models
    except ImportError as e:
        raise CellposeUnavailable("Cellpose needs `pip install -e '.[ml]'` (torch + cellpose)") from e
    return torch, models


@dataclass
class ResolvedModel:
    """What a ``cellpose_model`` setting points to."""

    spec: str  # as given
    kind: str  # builtin | registry | file
    pretrained: str  # builtin name or weights path passed to Cellpose
    version: ModelVersion | None = None
    info: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        d: dict[str, Any] = {"model": self.spec, "model_kind": self.kind}
        if self.version is not None:
            d |= {"model_ref": self.version.ref, "weights_sha256": self.version.info.get("weights_sha256")}
        return d


FALLBACK_MODEL = "cyto3"


def default_model_spec(stain: str, organ: str, registry: ModelRegistry | None = None) -> str:
    """Kapıdan geçmiş ``best`` sürümün sabit referansı; yoksa (ya da kayıt yoksa) yerleşik model."""
    try:
        return (registry or ModelRegistry()).resolve(f"{stain}/{organ}/best").ref
    except (KeyError, ValueError, OSError):
        return FALLBACK_MODEL


def resolve_model(spec: str, registry: ModelRegistry | None = None) -> ResolvedModel:
    if spec in BUILTIN_MODELS:
        return ResolvedModel(spec, "builtin", spec)
    if is_registry_ref(spec):
        try:
            mv = (registry or ModelRegistry()).resolve(spec)
        except KeyError:
            if spec.endswith("/default"):  # kapıdan geçen model yok: yerleşik modele dön, ``latest``e değil
                return ResolvedModel(spec, "builtin", FALLBACK_MODEL)
            raise
        mv.verify()
        return ResolvedModel(spec, "registry", str(mv.weights), mv, mv.info)
    path = Path(spec).expanduser()
    if path.exists():
        return ResolvedModel(spec, "file", str(path))
    raise ValueError(f"Unknown Cellpose model {spec!r}: not a built-in ({sorted(BUILTIN_MODELS)}), "
                     "registry reference (stain/organ/vNNN) or existing weights file")


def load_model(resolved: ResolvedModel, device: str) -> Any:
    torch, models = _import()
    dev = torch.device(device)
    gpu = device != "cpu"
    params = inspect.signature(models.CellposeModel).parameters
    kw: dict[str, Any] = {"gpu": gpu, "device": dev}
    if resolved.kind == "builtin" and "model_type" in params:  # cellpose 3.x built-ins
        kw["model_type"] = resolved.pretrained
    else:
        kw["pretrained_model"] = resolved.pretrained
    return models.CellposeModel(**{k: v for k, v in kw.items() if k in params or "kwargs" in params})


def predict(model: Any, image: np.ndarray, *, diameter_px: float, flow_threshold: float = 0.4,
            cellprob_threshold: float = 0.0) -> np.ndarray:
    """Single-channel (Y, X) image -> int32 labels."""
    kw: dict[str, Any] = {"diameter": diameter_px, "flow_threshold": flow_threshold,
                          "cellprob_threshold": cellprob_threshold}
    try:
        out = model.eval(image.astype(np.float32), channels=[0, 0], **kw)
    except TypeError:  # cellpose 4 has no `channels`
        out = model.eval(image.astype(np.float32), **kw)
    return np.asarray(out[0], dtype=np.int32)


def train(model: Any, train_images: list[np.ndarray], train_masks: list[np.ndarray],
          val_images: list[np.ndarray], val_masks: list[np.ndarray], *, save_dir: Path, model_name: str,
          epochs: int, learning_rate: float, weight_decay: float, batch_size: int,
          min_train_masks: int) -> tuple[Path, dict[str, Any]]:
    """Fine-tune ``model`` in place. Returns (weights path, losses)."""
    try:
        from cellpose import train as cp_train
    except ImportError as e:
        raise CellposeUnavailable("Cellpose training needs `pip install -e '.[ml]'`") from e
    net = getattr(model, "net", model)
    kw: dict[str, Any] = {
        "train_data": train_images, "train_labels": train_masks,
        "test_data": val_images or None, "test_labels": val_masks or None,
        "save_path": str(save_dir), "model_name": model_name, "n_epochs": epochs,
        "learning_rate": learning_rate, "weight_decay": weight_decay, "batch_size": batch_size,
        "min_train_masks": min_train_masks, "channels": [0, 0], "normalize": True,
    }
    params = inspect.signature(cp_train.train_seg).parameters
    if "kwargs" not in params:
        kw = {k: v for k, v in kw.items() if k in params}
    out = cp_train.train_seg(net, **kw)
    if isinstance(out, tuple):
        path = Path(out[0])
        losses = {"train_losses": [float(x) for x in np.asarray(out[1]).ravel()] if len(out) > 1 else [],
                  "val_losses": [float(x) for x in np.asarray(out[2]).ravel()] if len(out) > 2 else []}
    else:
        path, losses = Path(out), {}
    if not path.exists():  # some versions save under save_path/models/
        cand = Path(save_dir) / "models" / model_name
        path = cand if cand.exists() else path
    return path, losses
