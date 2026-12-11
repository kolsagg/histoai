"""Shared engine for "cells outlined by a membrane" stains (myofibers on laminin, adipocytes on
H&E/perilipin). A subclass only says which signal outlines the cells; segmentation (membrane
threshold + h-maxima watershed, tiled + de-duplicated), shape filters, area statistics, size
distribution, density and QC are common.

Phase 5 baseline plugins built on it: ``laminin_csa`` (quad) and ``adipocyte_area`` (adipose).
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal

import dask.array as da
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from histoai.core.device import select_device
from histoai.core.tiling import TileGrid, overlap_px, read_tile, run_tiled
from histoai.io.models import SeriesInfo
from histoai.metadata.schema import SampleRecord
from histoai.plugins.base import AnalysisResult, BaseStainAnalyzer
from histoai.plugins.wga_ib4.params import CardiomyocyteFilters, RoiParams, WgaSegmentationParams
from histoai.plugins.wga_ib4.plugin import RULES, classify_cells, cross_sectional_roi
from histoai.plugins.wga_ib4.segment import (
    CellposeCardiomyocyteSegmenter,
    ClassicalCardiomyocyteSegmenter,
    measure_cells,
)
from histoai.qc.overlays import render_overlay, save_png, stretch


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MosaicTiling(_Strict):
    tile_px: int = Field(2048, ge=256)
    calibration_tiles: int = Field(4, ge=1)


class MosaicQc(_Strict):
    overview_max_px: int = Field(1600, ge=256)
    crop_px: int = Field(1024, ge=128)


class MosaicParams(_Strict):
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    segmentation: WgaSegmentationParams
    filters: CardiomyocyteFilters
    area_bins_um2: list[float] = Field(description="Edges for the size-distribution fractions")
    roi: RoiParams = Field(default_factory=lambda: RoiParams(closing_um=6.0, fill_holes_um2=20000.0))
    tiling: MosaicTiling = Field(default_factory=MosaicTiling)
    qc: MosaicQc = Field(default_factory=MosaicQc)


CAT_OK, CAT_REJ = 1, 2


class _CropInfo:
    """The bit of SeriesInfo that ``membrane_signal`` needs, for already-exported crops."""

    def __init__(self, channels: list[str]) -> None:
        self.names = [c.lower() for c in channels]

    def channel_index(self, name: str) -> int:
        return self.names.index(name.lower())


class _SignalSegmenter:
    """Feeds the plugin's membrane signal (1, Y, X) to the membrane segmenter (classical or Cellpose)."""

    def __init__(self, signal: Callable[[np.ndarray], np.ndarray],
                 seg: ClassicalCardiomyocyteSegmenter | CellposeCardiomyocyteSegmenter) -> None:
        self.signal, self.seg = signal, seg

    def calibrate(self, tiles: list[np.ndarray]) -> None:
        self.seg.calibrate([self.signal(t) for t in tiles])

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return self.seg(self.signal(data))

    def describe(self) -> dict[str, Any]:
        return self.seg.describe()


class MosaicAnalyzer(BaseStainAnalyzer):
    object_name: ClassVar[str] = "cell"
    metric_prefix: ClassVar[str] = "area_um2"
    params: MosaicParams
    hitl_target = "cells"

    @abstractmethod
    def membrane_signal(self, info: SeriesInfo) -> Callable[[np.ndarray], np.ndarray]:
        """Return f((C, Y, X) tile) -> (1, Y, X) float32, high on membranes."""

    def _segmenter(self, info: SeriesInfo) -> _SignalSegmenter:
        return self._make_segmenter(self.membrane_signal(info), info.pixel_size.x_um)

    def _make_segmenter(self, signal: Callable[[np.ndarray], np.ndarray], px: float) -> _SignalSegmenter:
        s = self.params.segmentation
        if s.backend == "cellpose":  # fine-tuned model on the membrane signal (histoai hitl train)
            return _SignalSegmenter(signal, CellposeCardiomyocyteSegmenter(s, px, 0, select_device(self.params.device).name))
        return _SignalSegmenter(signal, ClassicalCardiomyocyteSegmenter(s, px, 0))

    @classmethod
    def hitl_model_input(cls, channels: list[str],
                         params: dict[str, Any] | None = None) -> Callable[[np.ndarray], np.ndarray] | None:
        """Cellpose is trained on the same membrane signal it gets during analysis."""
        signal = cls(params).membrane_signal(_CropInfo(channels))
        return lambda crop: signal(crop)[0]

    @classmethod
    def hitl_crop_predictor(cls, model: str, channels: list[str], pixel_um: float,
                            params: dict[str, Any] | None = None) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        """``model`` = ``classical`` (thresholds calibrated on each crop) or a Cellpose model spec."""
        p = cls.Params.model_validate(params or {})
        seg_p = p.segmentation.model_copy(update={"backend": "classical"} if model == "classical"
                                          else {"backend": "cellpose", "cellpose_model": model})
        plugin = cls(p.model_copy(update={"segmentation": seg_p}))
        seg = plugin._make_segmenter(plugin.membrane_signal(_CropInfo(channels)), pixel_um)

        def predict(crop: np.ndarray) -> np.ndarray:
            seg.calibrate([crop])
            return seg(crop)

        return predict, {"model": model, **seg.describe()}

    def hitl_predictor(self, image: da.Array, info: SeriesInfo,
                       sample: SampleRecord) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        self.check(info, sample)
        img = image[:, 0] if image.shape[1] == 1 else image.max(axis=1)
        seg = self._segmenter(info)
        grid = TileGrid(img.shape[-2:], self.params.tiling.tile_px, 0)
        seg.calibrate([read_tile(img, t) for t in grid.sample(self.params.tiling.calibration_tiles)])
        return seg, seg.describe()

    def analyze(self, image: da.Array, info: SeriesInfo, sample: SampleRecord, out_dir: Path) -> AnalysisResult:
        self.check(info, sample)
        p = self.params
        px = info.pixel_size.x_um
        img = image[:, 0] if image.shape[1] == 1 else image.max(axis=1)
        h, w = img.shape[-2:]
        max_d = math.sqrt(4 * p.filters.max_area_um2 / math.pi)
        grid = TileGrid((h, w), p.tiling.tile_px, overlap_px(max_d, px))
        seg = self._segmenter(info)
        seg.calibrate([read_tile(img, t) for t in grid.sample(p.tiling.calibration_tiles)])
        signal = seg.signal
        res = run_tiled(img, seg, grid, measure=lambda lab, data, kept: measure_cells(px, 0)(lab, signal(data), kept),
                        on_tile=self.tile_hook(f"{self.object_name} segmentation", grid))
        objs = classify_cells(res.objects, p.filters) if len(res.objects) else res.objects
        acc = objs[objs["accepted"]] if len(objs) else objs
        # tissue = closed union of all plausible cells (oversized "cells" = glass / tears excluded)
        all_ids = objs.loc[~objs["fail_area_large"], "label"].to_numpy() if len(objs) else np.array([])
        roi, f = cross_sectional_roi(res.labels, all_ids, px, p.roi)
        tissue_mm2 = float(roi.sum()) * (px * f) ** 2 / 1e6
        a = acc["area_um2"] if len(acc) else pd.Series(dtype=float)
        pre = self.metric_prefix
        reasons = objs["reject_reason"].value_counts().to_dict() if len(objs) else {}
        edges = [0.0, *p.area_bins_um2, math.inf]
        bins = {f"frac_{pre.split('_')[0]}_{int(lo)}_{'inf' if hi == math.inf else int(hi)}":
                float(((a >= lo) & (a < hi)).mean()) if len(a) else float("nan")
                for lo, hi in zip(edges[:-1], edges[1:], strict=True)}
        summary: dict[str, Any] = {
            "pixel_size_um": px, "calibration_source": info.pixel_size.source,
            f"n_{self.object_name}_accepted": int(len(acc)), "n_objects": int(len(objs)),
            **{f"n_rejected_{k}": int(reasons.get(k, 0)) for k in RULES},
            f"{pre}_mean": float(a.mean()) if len(a) else float("nan"),
            f"{pre}_median": float(a.median()) if len(a) else float("nan"),
            f"{pre}_sd": float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
            f"{pre}_cv": float(a.std(ddof=1) / a.mean()) if len(a) > 1 else float("nan"),
            f"{pre}_p10": float(a.quantile(0.1)) if len(a) else float("nan"),
            f"{pre}_p90": float(a.quantile(0.9)) if len(a) else float("nan"),
            "min_diameter_um_mean": float(acc["minor_axis_um"].mean()) if len(acc) else float("nan"),
            f"{pre}_sum": float(a.sum()),
            "tissue_area_mm2": tissue_mm2,
            f"{self.object_name}_density_per_mm2": len(acc) / tissue_mm2 if tissue_mm2 > 0 else float("nan"),
            **bins, "n_tiles": grid.n_tiles, **seg.describe(),
        }
        qc = self._qc(img, res.labels, objs, signal, px, out_dir, summary)
        table = objs.assign(centroid_y_um=objs["centroid_y_px"] * px, centroid_x_um=objs["centroid_x_px"] * px) \
            if len(objs) else objs
        return AnalysisResult(tables={f"{self.object_name}s": table}, section_summary=summary, qc_images=qc,
                              parameters=p.model_dump(mode="json"))

    def _qc(self, img: da.Array, labels: Any, objs: pd.DataFrame, signal: Callable[[np.ndarray], np.ndarray],
            px: float, out_dir: Path, s: dict[str, Any]) -> list[Path]:
        h, w = img.shape[-2:]
        lut = np.zeros(int(objs["label"].max()) + 1 if len(objs) else 1, np.uint8)
        if len(objs):
            lut[objs["label"].to_numpy()] = np.where(objs["accepted"], CAT_OK, CAT_REJ)
        pre = self.metric_prefix
        legend = [(f"accepted {self.object_name}s (n={s[f'n_{self.object_name}_accepted']}, "
                   f"mean {s[f'{pre}_mean']:.0f} um2)", (0, 230, 0)), ("rejected (shape / size / border)", (255, 140, 0)),
                  ("analysed tissue", (60, 140, 255))]
        out = []

        def render(y0: int, y1: int, x0: int, x1: int, step: int, name: str) -> None:
            win = np.asarray(img[:, y0:y1:step, x0:x1:step].compute())
            base = np.repeat((stretch(signal(win)[0]) * 220)[..., None], 3, -1).astype(np.uint8)
            lab = np.asarray(labels[y0:y1:step, x0:x1:step])
            ov = render_overlay(base, lab, lut, {CAT_OK: (0, 230, 0), CAT_REJ: (255, 140, 0)}, legend=legend,
                                um_per_px=px * step)
            out.append(save_png(ov, out_dir / name))

        step = max(1, math.ceil(max(h, w) / self.params.qc.overview_max_px))
        render(0, h, 0, w, step, "qc_overview.png")
        if step > 1:
            c = min(self.params.qc.crop_px, h, w)
            render((h - c) // 2, (h - c) // 2 + c, (w - c) // 2, (w - c) // 2 + c, 1, "qc_crop_fullres.png")
        return out
