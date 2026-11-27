"""Stand-ins for ``torch`` and ``cellpose`` so the HITL train/eval/analyze loop runs headless.

They mimic the Cellpose 3 API surface HistoAI uses (``models.CellposeModel(gpu, device,
model_type | pretrained_model)``, ``model.eval`` -> (masks, flows, styles), ``model.net``,
``train.train_seg(net, ...)`` -> (path, train_losses, test_losses)). Behaviour:

* a built-in model ("cyto3") segments with the classical watershed but under-segments area
  (labels eroded by 2 px), like an off-the-shelf model on unfamiliar data;
* a trained model (weights = JSON written by ``train_seg``) segments with the classical
  watershed unchanged, so evaluation must rank it above the built-in.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

CALLS: dict[str, list[dict[str, Any]]] = {"init": [], "eval": [], "train": []}


def _segment(img: np.ndarray, erode: int) -> np.ndarray:
    from histoai.plugins.wga_ib4.params import WgaSegmentationParams
    from histoai.plugins.wga_ib4.segment import ClassicalCardiomyocyteSegmenter

    seg = ClassicalCardiomyocyteSegmenter(WgaSegmentationParams(), 0.5, 0)
    data = img[None].astype(np.float32)
    seg.calibrate([data])
    lab = seg(data)
    if erode:
        lab = np.where(ndi.grey_erosion(lab, size=2 * erode + 1) == lab, lab, 0)
    return lab.astype(np.int32)


class CellposeModel:
    def __init__(self, gpu: bool = False, device: Any = None, model_type: str | None = None,
                 pretrained_model: str | None = None, **kw: Any) -> None:
        self.spec = pretrained_model or model_type or "cyto3"
        self.trained = Path(str(self.spec)).exists()
        self.meta = json.loads(Path(self.spec).read_text()) if self.trained else {}
        self.net = self
        CALLS["init"].append({"spec": self.spec, "device": str(device), "gpu": gpu})

    def eval(self, image: np.ndarray, channels: Any = None, diameter: float | None = None,
             flow_threshold: float = 0.4, cellprob_threshold: float = 0.0, **kw: Any) -> tuple:
        CALLS["eval"].append({"spec": self.spec, "diameter": diameter, "shape": image.shape})
        return _segment(np.asarray(image), 0 if self.trained else 2), None, None


def train_seg(net: CellposeModel, train_data: list, train_labels: list, test_data: Any = None,
              test_labels: Any = None, save_path: str = ".", model_name: str = "model", n_epochs: int = 10,
              learning_rate: float = 0.1, weight_decay: float = 1e-4, batch_size: int = 8,
              min_train_masks: int = 5, channels: Any = None, normalize: bool = True, **kw: Any) -> tuple:
    assert len(train_data) == len(train_labels) and train_data
    assert all(d.ndim == 2 for d in train_data), "HistoAI must pass single-channel images"
    CALLS["train"].append({"n_train": len(train_data), "n_test": len(test_data or []), "epochs": n_epochs,
                           "lr": learning_rate, "base": net.spec})
    out = Path(save_path) / "models" / model_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"fake": True, "base": str(net.spec), "epochs": n_epochs}))
    losses = np.linspace(1.0, 0.2, n_epochs)
    return str(out), losses, losses[::2] if test_data else np.array([])


def install(monkeypatch: Any) -> None:
    torch = types.ModuleType("torch")
    torch.__version__ = "0.0-fake"
    torch.device = lambda name: f"device({name})"
    torch.manual_seed = lambda seed: None
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    cellpose = types.ModuleType("cellpose")
    models = types.ModuleType("cellpose.models")
    models.CellposeModel = CellposeModel
    train = types.ModuleType("cellpose.train")
    train.train_seg = train_seg
    cellpose.models, cellpose.train = models, train
    for name, mod in {"torch": torch, "cellpose": cellpose, "cellpose.models": models,
                      "cellpose.train": train}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for v in CALLS.values():
        v.clear()
