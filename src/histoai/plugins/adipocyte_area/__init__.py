"""Adipocyte size distribution on brightfield H&E (or any RGB stain with dark membranes).

Baseline plugin: membrane signal = optical density (thin eosin membranes on white lipid
interiors), segmented with the shared membrane watershed; glass and torn regions are removed
by the size/shape filters. Outputs adipocyte area (mean/median/SD/CV, p10/p90), size-class
fractions, adipocyte density. Perilipin IF works by subclassing and returning the perilipin
channel as the signal (docs/PLUGIN_GUIDE.md). Crown-like structures are a natural extension.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from pydantic import Field

from histoai.core.color import to_od
from histoai.io.models import SeriesInfo
from histoai.metadata.schema import Organ, SampleRecord
from histoai.plugins.base import PluginError
from histoai.plugins.mosaic_base import MosaicAnalyzer, MosaicParams
from histoai.plugins.registry import register_plugin
from histoai.plugins.wga_ib4.params import CardiomyocyteFilters, RoiParams, WgaSegmentationParams


class AdipocyteParams(MosaicParams):
    background_rgb: tuple[float, float, float] = Field((245.0, 245.0, 245.0), description="White level")
    segmentation: WgaSegmentationParams = Field(default_factory=lambda: WgaSegmentationParams(
        smooth_sigma_um=0.5, h_maxima_um=6.0, speck_um2=20.0, min_object_um2=100.0))
    filters: CardiomyocyteFilters = Field(default_factory=lambda: CardiomyocyteFilters(
        min_area_um2=150.0, max_area_um2=30000.0, min_circularity=0.5, max_aspect_ratio=3.0, min_solidity=0.85))
    area_bins_um2: list[float] = Field(default_factory=lambda: [1000.0, 2000.0, 4000.0, 8000.0])
    roi: RoiParams = Field(default_factory=lambda: RoiParams(closing_um=10.0, fill_holes_um2=40000.0))


@register_plugin
class AdipocyteAreaAnalyzer(MosaicAnalyzer):
    key = "adipocyte_area"
    description = "Adipocyte area distribution, size classes and density (H&E brightfield)"
    required_channels = ("R", "G", "B")
    supported_organs = (Organ.ADIPOSE,)
    Params = AdipocyteParams
    params: AdipocyteParams
    object_name = "adipocyte"
    metric_prefix = "adipocyte_area_um2"
    ratio_metrics = {"adipocyte_density_per_mm2": ("n_adipocyte_accepted", "tissue_area_mm2", 1.0)}
    key_metrics = {"adipocyte_area_um2_mean": "Adipocyte area (um2)", "adipocyte_area_um2_median":
                   "Adipocyte area, median (um2)", "adipocyte_density_per_mm2_pooled": "Adipocyte density (/mm2)"}

    def check(self, info: SeriesInfo, sample: SampleRecord) -> list[str]:
        if not info.is_rgb:
            raise PluginError(f"adipocyte_area needs an RGB brightfield image; {info.name} is not RGB")
        return super().check(info, sample)

    def membrane_signal(self, info: SeriesInfo) -> Callable[[np.ndarray], np.ndarray]:
        bg = np.asarray(self.params.background_rgb, np.float32)
        return lambda data: to_od(np.moveaxis(data[:3], 0, -1), bg).sum(-1)[None]
