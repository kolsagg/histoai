"""Headless model behind the Napari crop-review widget (testable without a GUI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from histoai.hitl.crops import CORRECTED, IMAGE, META, PRED, crop_status
from histoai.hitl.dataset import validate_labels


class CropReviewSession:
    def __init__(self, crops_dir: Path, *, only_uncorrected: bool = False) -> None:
        self.crops_dir = Path(crops_dir)
        status = crop_status(self.crops_dir)
        if only_uncorrected:
            status = status[~status.corrected]
        self.crop_ids: list[str] = status.crop_id.tolist()
        if not self.crop_ids:
            raise ValueError(f"No crops to review in {self.crops_dir}")
        self.index = 0

    # ---------------------------------------------------------------- navigation
    @property
    def crop_id(self) -> str:
        return self.crop_ids[self.index]

    def go(self, step: int) -> str:
        self.index = (self.index + step) % len(self.crop_ids)
        return self.crop_id

    # ---------------------------------------------------------------- data
    def meta(self) -> dict[str, Any]:
        return json.loads((self.crops_dir / self.crop_id / META).read_text())

    def image(self) -> np.ndarray:
        img = tifffile.imread(self.crops_dir / self.crop_id / IMAGE)
        return img[None] if img.ndim == 2 else img

    def prediction(self) -> np.ndarray:
        return tifffile.imread(self.crops_dir / self.crop_id / PRED).astype(np.int32)

    def labels_to_edit(self) -> np.ndarray:
        """The corrected mask if one was saved before, else a copy of the prediction."""
        f = self.crops_dir / self.crop_id / CORRECTED
        return (tifffile.imread(f) if f.exists() else self.prediction()).astype(np.int32).copy()

    def save(self, labels: np.ndarray) -> Path:
        shape = self.image().shape[-2:]
        clean = validate_labels(labels, shape, self.crop_id)
        path = self.crops_dir / self.crop_id / CORRECTED
        tifffile.imwrite(path, clean, compression="zlib")
        return path

    def progress(self) -> tuple[int, int]:
        st = crop_status(self.crops_dir)
        return int(st.corrected.sum()), len(st)
