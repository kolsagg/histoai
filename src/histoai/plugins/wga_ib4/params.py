"""Parameters for the WGA + IB4 (+ DAPI) plugin. Every value is in physical units and is
written verbatim into each run's parameter snapshot."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WgaSegmentationParams(_Strict):
    backend: Literal["classical", "cellpose"] = "classical"
    smooth_sigma_um: float = Field(0.5, ge=0)
    membrane_threshold: Literal["midpoint", "otsu"] | float = Field(
        "midpoint", description="'midpoint' (half-way between Otsu class means, i.e. the "
        "half-maximum membrane edge), 'otsu', or an absolute value; computed once per section "
        "on calibration tiles")
    threshold_scale: float = Field(1.0, gt=0, description="Multiplier on the computed threshold")
    h_maxima_um: float = Field(1.5, gt=0, description="Watershed seed depth; larger = fewer splits")
    speck_um2: float = Field(4.0, ge=0, description="Membrane-mask blobs below this are ignored")
    min_object_um2: float = Field(10.0, ge=0, description="Drop segmentation fragments below this")
    cellpose_model: str = Field(
        "cyto3", description="Built-in Cellpose model, registry reference (wga_ib4/heart/v001, "
        "wga_ib4/heart/latest; see `histoai hitl models`) or a weights file")
    cellpose_diameter_um: float = Field(18.0, gt=0)
    cellpose_flow_threshold: float = 0.4
    cellpose_cellprob_threshold: float = 0.0


class CardiomyocyteFilters(_Strict):
    """Geometric filters that keep true cross-sections and reject longitudinal/oblique cuts."""

    min_area_um2: float = Field(60.0, ge=0)
    max_area_um2: float = Field(1000.0, gt=0)
    min_circularity: float = Field(0.55, ge=0, le=1, description="4πA/P²")
    max_aspect_ratio: float = Field(2.0, ge=1, description="major / minor axis")
    min_solidity: float = Field(0.85, ge=0, le=1)
    exclude_border: bool = True


class CapillaryParams(_Strict):
    smooth_sigma_um: float = Field(0.4, ge=0)
    background_size_um: float = Field(12.0, gt=0, description="Grey-opening size for background")
    threshold: Literal["otsu"] | float = "otsu"
    threshold_scale: float = Field(1.0, gt=0)
    split_min_distance_um: float = Field(2.0, gt=0)
    min_area_um2: float = Field(3.0, ge=0)
    max_area_um2: float = Field(60.0, gt=0)
    max_aspect_ratio: float = Field(3.0, ge=1, description="Per detected capillary")
    max_component_aspect_ratio: float = Field(
        4.0, ge=1, description="IB4 blobs more elongated than this (longitudinal capillary "
        "streaks, vessel endothelium) are dropped before splitting touching puncta")


class DapiParams(_Strict):
    enabled: Literal["auto", "on", "off"] = "auto"
    smooth_sigma_um: float = Field(0.5, ge=0)
    threshold: Literal["otsu"] | float = "otsu"
    threshold_scale: float = Field(1.0, gt=0)
    split_min_distance_um: float = Field(2.5, gt=0)
    min_area_um2: float = Field(8.0, ge=0)
    max_area_um2: float = Field(150.0, gt=0)
    max_offset_rel: float = Field(
        0.6, gt=0, description="Nucleus counts as a myocyte nucleus if its distance from the "
        "cell centre is ≤ this fraction of the cell's equivalent radius")


class RoiParams(_Strict):
    """Cross-sectional ROI: where CSA cells, capillaries and the area for density are counted."""

    closing_um: float = Field(3.0, ge=0, description="Bridges membranes between accepted cells")
    edge_dilation_um: float = Field(1.0, ge=0, description="Puts the ROI edge on the membrane midline")
    fill_holes_um2: float = Field(1000.0, ge=0, description="Holes larger than this (vessels) stay out")
    min_component_um2: float = Field(5000.0, ge=0, description="Drop isolated ROI islands")
    max_render_px: int = Field(4096, ge=256, description="ROI is computed at most at this size")


class TilingParams(_Strict):
    tile_px: int = Field(2048, ge=128)
    overlap_um: float = Field(40.0, ge=0, description="≥ largest cell diameter of interest")
    calibration_tiles: int = Field(4, ge=1)
    labels_on_disk_above_mpx: float = Field(64.0, description="Use a disk-backed label store above")


class QcParams(_Strict):
    overview_max_px: int = Field(2048, ge=256)
    crop_px: int = Field(1024, ge=128)


class WgaIb4Params(_Strict):
    wga_channel: str = "WGA"
    ib4_channel: str = "IB4"
    dapi_channel: str = "DAPI"
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    segmentation: WgaSegmentationParams = Field(default_factory=WgaSegmentationParams)
    filters: CardiomyocyteFilters = Field(default_factory=CardiomyocyteFilters)
    capillaries: CapillaryParams = Field(default_factory=CapillaryParams)
    dapi: DapiParams = Field(default_factory=DapiParams)
    roi: RoiParams = Field(default_factory=RoiParams)
    tiling: TilingParams = Field(default_factory=TilingParams)
    qc: QcParams = Field(default_factory=QcParams)
