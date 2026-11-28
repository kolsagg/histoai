"""Quadriceps myofiber CSA from laminin (or dystrophin/WGA) immunofluorescence.

Baseline plugin: laminin outlines every fiber; fibers are segmented like cardiomyocytes
(membrane threshold + h-maxima watershed) with skeletal-muscle size/shape filters.
Outputs fiber CSA (mean/median/SD/CV, p10/p90), min diameter (minor-axis proxy for minimal
Feret), CSA distribution fractions and fiber density. Fiber typing (MyHC isoforms) and central
nuclei are natural extensions (see docs/PLUGIN_GUIDE.md).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from pydantic import Field

from histoai.io.models import SeriesInfo
from histoai.metadata.schema import Organ
from histoai.plugins.mosaic_base import MosaicAnalyzer, MosaicParams
from histoai.plugins.registry import register_plugin
from histoai.plugins.wga_ib4.params import CardiomyocyteFilters, WgaSegmentationParams


class LamininCsaParams(MosaicParams):
    laminin_channel: str = "LAMININ"
    segmentation: WgaSegmentationParams = Field(default_factory=lambda: WgaSegmentationParams(
        smooth_sigma_um=0.5, h_maxima_um=5.0, speck_um2=30.0, min_object_um2=80.0))
    filters: CardiomyocyteFilters = Field(default_factory=lambda: CardiomyocyteFilters(
        min_area_um2=200.0, max_area_um2=8000.0, min_circularity=0.5, max_aspect_ratio=2.5, min_solidity=0.8))
    area_bins_um2: list[float] = Field(default_factory=lambda: [500.0, 1000.0, 2000.0, 3000.0, 4000.0])


@register_plugin
class LamininCsaAnalyzer(MosaicAnalyzer):
    key = "laminin_csa"
    description = "Skeletal myofiber CSA, min diameter, size distribution, density (laminin IF)"
    required_channels = ("LAMININ",)
    optional_channels = ("DAPI",)
    supported_organs = (Organ.QUAD,)
    Params = LamininCsaParams
    params: LamininCsaParams
    object_name = "fiber"
    metric_prefix = "fiber_csa_um2"
    ratio_metrics = {"fiber_density_per_mm2": ("n_fiber_accepted", "tissue_area_mm2", 1.0)}
    key_metrics = {"fiber_csa_um2_mean": "Myofiber CSA (um2)", "fiber_csa_um2_cv": "Myofiber CSA CV",
                   "fiber_density_per_mm2_pooled": "Fiber density (/mm2)"}

    def channel_names(self) -> dict[str, str]:
        return {"LAMININ": self.params.laminin_channel, "DAPI": "DAPI"}

    def membrane_signal(self, info: SeriesInfo) -> Callable[[np.ndarray], np.ndarray]:
        i = info.channel_index(self.params.laminin_channel)
        return lambda data: data[i:i + 1].astype(np.float32)
