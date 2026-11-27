"""Parameters for the Sirius Red (picrosirius) brightfield fibrosis plugin."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BackgroundParams(_Strict):
    rgb: Literal["auto"] | tuple[float, float, float] = Field(
        "auto", description="Glass/illumination RGB. 'auto' = median of glass pixels in the section")
    glass_od_max: float = Field(0.25, gt=0, description="Pixels with OD (vs white) below this are glass")
    min_glass_fraction: float = Field(0.002, ge=0, description="Below this, fall back to 255,255,255")


class TissueParams(_Strict):
    od_threshold: Literal["otsu"] | float = "otsu"
    od_threshold_range: tuple[float, float] = Field(
        (0.05, 0.25), description="Otsu (glass vs tissue) is clipped to this; pale counterstain needs a low cap")
    smooth_um: float = Field(0.5, ge=0)
    open_um: float = Field(1.5, ge=0, description="Morphological opening near lumens before hole "
                           "detection, so blood cells touching a vessel wall do not split its lumen")
    min_tissue_um2: float = Field(5000.0, ge=0, description="Drop tissue fragments / debris below this")
    fill_holes_um2: float = Field(150.0, ge=0, description="Holes up to this are tissue (cracks, capillaries)")
    vessel_max_lumen_um2: float = Field(
        20000.0, gt=0, description="Holes above fill_holes_um2 and up to this are vessel lumens; "
        "larger ones (ventricle, big lumens) are excluded without a perivascular zone")
    max_render_px: int = Field(4096, ge=256, description="Masks are computed at most at this size")


class StainParams(_Strict):
    counterstain: Literal["picric", "fast_green"] = "picric"
    sirius_vector: tuple[float, float, float] | None = Field(None, description="OD vector; None = default")
    counter_vector: tuple[float, float, float] | None = None
    estimate: Literal["macenko", "fixed"] = Field(
        "macenko", description="Estimate stain vectors per section (corrects hue shifts between batches)")
    macenko_od_min: float = 0.15
    macenko_alpha: float = 1.0
    max_deviation_deg: float = Field(25.0, description="Larger deviations fall back to the reference vectors")


class NormalizationParams(_Strict):
    method: Literal["collagen_reference", "none"] = Field(
        "collagen_reference", description="Scale sirius concentration so the section's typical "
        "collagen intensity (median over sirius-dominant pixels) equals reference_level")
    reference: Path | None = Field(None, description="YAML from `histoai stain-reference` (vectors + level)")
    reference_level: float = Field(1.2, gt=0, description="Default = typical level of a well-stained section")
    min_sirius: float = Field(0.15, ge=0, description="Absolute floor for 'sirius-dominant' pixels")
    scale_limits: tuple[float, float] = (0.33, 3.0)


class CollagenParams(_Strict):
    method: Literal["deconvolution", "lab", "hsv"] = Field(
        "deconvolution", description="deconvolution (recommended); lab = adaptive CIELAB hue angle "
        "fallback; hsv = adaptive saturation of red-hue pixels")
    threshold: float = Field(0.4, gt=0, description="Normalised sirius concentration (deconvolution)")
    adaptive_threshold: Literal["otsu_midpoint"] | float = Field(
        "otsu_midpoint", description="lab/hsv: Otsu split, then midpoint of the two class medians "
        "(less biased by the small collagen fraction); or a fixed value (negative Lab hue angle in degrees / HSV saturation)")
    hsv_hue_range: tuple[float, float] = Field((320.0, 20.0), description="Red hue band, degrees (wraps)")


class RegionParams(_Strict):
    auto_perivascular: bool = True
    perivascular_width_um: float = Field(50.0, ge=0, description="Tissue within this of a vessel lumen")
    roi_mask_mode: Literal["add", "replace"] = Field(
        "add", description="User ROI mask (sample sheet column roi_mask): 1 = perivascular, 2 = exclude. "
        "'add' combines with automatic zones, 'replace' uses only the manual perivascular zones")


class TilingParams(_Strict):
    tile_px: int = Field(2048, ge=128)
    calibration_tiles: int = Field(4, ge=1)


class QcParams(_Strict):
    overview_max_px: int = Field(1600, ge=256)
    crop_px: int = Field(1024, ge=128)


class SiriusRedParams(_Strict):
    background: BackgroundParams = Field(default_factory=BackgroundParams)
    tissue: TissueParams = Field(default_factory=TissueParams)
    stain: StainParams = Field(default_factory=StainParams)
    normalization: NormalizationParams = Field(default_factory=NormalizationParams)
    collagen: CollagenParams = Field(default_factory=CollagenParams)
    regions: RegionParams = Field(default_factory=RegionParams)
    tiling: TilingParams = Field(default_factory=TilingParams)
    qc: QcParams = Field(default_factory=QcParams)
