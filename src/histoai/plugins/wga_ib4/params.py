"""Parameters for the WGA + IB4 (+ DAPI) plugin. Every value is in physical units and is
written verbatim into each run's parameter snapshot."""

from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    cellpose_model: str | None = Field(
        None, description="Built-in Cellpose model, registry reference (wga_ib4/heart/v001, "
        "wga_ib4/heart/latest; see `histoai hitl models`) or a weights file. Unset with backend "
        "cellpose: the gate-approved registry `best` (pinned version), else the built-in cyto3")
    cellpose_diameter_um: float = Field(18.0, gt=0)
    cellpose_flow_threshold: float = 0.4
    cellpose_cellprob_threshold: float = 0.0

    @model_validator(mode="before")
    @classmethod
    def _default_model_is_best(cls, data: Any) -> Any:
        """Cellpose seçili ve model verilmemişse kayıttaki kapıdan geçmiş ``best`` sürüm seçilir;
        koşu kaydına gerçekte kullanılan model yazılsın diye burada somutlaştırılır."""
        if isinstance(data, dict) and data.get("backend") == "cellpose" and data.get("cellpose_model") is None:
            from histoai.hitl.cellpose_backend import default_model_spec

            return {**data, "cellpose_model": default_model_spec("wga_ib4", "heart")}
        return data


class CardiomyocyteFilters(_Strict):
    """Geometric filters that keep true cross-sections and reject longitudinal/oblique cuts.

    Shared with the laminin_csa and adipocyte_area plugins; the axis-ratio and enclosing-circle
    rules are off by default here (0) and switched on in the WGA/IB4 defaults
    (:func:`wga_ib4_filters`)."""

    min_area_um2: float = Field(60.0, ge=0)
    max_area_um2: float = Field(1000.0, gt=0)
    min_circularity: float = Field(0.55, ge=0, le=1, description="4πA/P² (0 = off)")
    max_aspect_ratio: float | None = Field(2.0, ge=1, description="major / minor axis (None = off)")
    min_axis_ratio: float = Field(
        0.0, ge=0, le=1, description="minor / major axis of the fitted ellipse (0 = off)")
    min_solidity: float = Field(0.85, ge=0, le=1)
    min_enclosing_circle_fill: float = Field(
        0.0, ge=0, le=1, description="area / area of the minimum enclosing circle (0 = off)")
    exclude_border: bool = True


def wga_ib4_filters() -> CardiomyocyteFilters:
    """Cardiomyocyte cross-section filters of the decoupled WGA/IB4/DAPI pipeline:
    100 ≤ area ≤ 1200 µm², minor/major ≥ 0.45, solidity ≥ 0.80, enclosing-circle fill ≥ 0.48
    (relaxed 2026-12-02 for polygonal hypertrophic myocytes). (minor/major replaces
    major/minor, so max_aspect_ratio is off; the
    enclosing-circle fill replaces the perimeter-based circularity, which depends on pixel
    staircase noise.)"""
    return CardiomyocyteFilters(min_area_um2=100.0, max_area_um2=1200.0, min_circularity=0.0,
                                max_aspect_ratio=None, min_axis_ratio=0.45, min_solidity=0.80,
                                min_enclosing_circle_fill=0.48)


class CapillaryParams(_Strict):
    """IB4 channel alone: white top-hat background suppression, then small-object detection
    tuned to ~5 µm capillaries. Large vessel endothelium (vessel diameter above
    ``max_equivalent_diameter_um``, the Q-VAT capillary/large-vessel separation) is excluded."""

    capillary_diameter_um: float = Field(5.0, gt=0, description="Expected capillary diameter "
                                         "(QC marker size; endothelial nucleus matching radius)")
    smooth_sigma_um: float = Field(0.4, ge=0)
    tophat_radius_um: float = Field(
        6.0, gt=0, description="White top-hat disk radius: structures wider than 2x this "
        "(diffuse background, large vessel walls) are suppressed")
    background_size_um: float | None = Field(
        None, gt=0, description="Deprecated (old square grey-opening size); if set, the top-hat "
        "radius becomes half of it")
    threshold: Literal["otsu"] | float = "otsu"
    threshold_scale: float = Field(1.0, gt=0)
    split_min_distance_um: float = Field(2.0, gt=0)
    min_area_um2: float = Field(3.0, ge=0)
    max_area_um2: float = Field(150.0, gt=0, description="150 µm² ≈ 13.8 µm: room for filled open-lumen rings")
    hollow_rings: bool = Field(True, description="Also detect open-lumen capillaries (bright IB4 ring, dark lumen)")
    ring_local_window_um: float = Field(15.0, gt=0, description="Local-threshold background window")
    ring_local_offset: float = Field(0.25, ge=0, description="Ring pixel: IB4 > local background x (1 + this)")
    ring_closing_um: float = Field(1.5, ge=0, description="Closes C-shaped endothelial arcs before hole filling")
    ring_min_diameter_um: float = Field(4.0, gt=0)
    ring_max_diameter_um: float = Field(13.0, gt=0)
    ring_min_axis_ratio: float = Field(0.55, ge=0, le=1, description="minor / major of the filled ring")
    ring_rim_um: float = Field(1.2, gt=0, description="Outer shell used as the ring rim")
    ring_rim_to_background: float = Field(1.5, ge=1, description="Rim mean ≥ this x local background")
    ring_lumen_to_rim: float = Field(0.75, gt=0, le=1, description="Lumen mean < this x rim mean")
    dedup_min_distance_um: float = Field(
        4.0, ge=0, description="Objects with centroids closer than this are one capillary (oblique cuts)")
    max_equivalent_diameter_um: float = Field(
        14.0, gt=0, description="Q-VAT capillary/large-vessel separation threshold: IB4 components "
        "whose vessel diameter (largest disk inscribed in the convex hull, so open endothelial arcs "
        "count with their lumen) and detected objects whose equivalent diameter exceed it are excluded")
    max_aspect_ratio: float = Field(3.0, ge=1, description="Per detected capillary")
    max_component_aspect_ratio: float = Field(
        4.0, ge=1, description="IB4 blobs more elongated than this (longitudinal capillary "
        "streaks, vessel endothelium) are dropped before splitting touching puncta")

    @property
    def tophat_radius(self) -> float:
        return self.background_size_um / 2 if self.background_size_um is not None else self.tophat_radius_um


class FusionParams(_Strict):
    """Post-hoc spatial fusion of the three independent label images."""

    cm_interior_erosion_um: float = Field(
        1.5, ge=0, description="cm_interior = accepted myocyte masks eroded by this; IB4 "
        "capillaries centred inside it are discarded (intracellular IB4 / bleed-through)")
    nucleus_capillary_match_um: float | None = Field(
        None, gt=0, description="A DAPI nucleus whose centre is within this distance of a kept "
        "capillary centre is an endothelial nucleus (default: capillary radius + 1.5 µm)")
    capillary_cm_contact_um: float = Field(
        2.0, ge=0, description="HeartJ: a counted capillary enters the capillary:CM ratio only if its "
        "edge is within this distance of a shape-filtered cardiomyocyte in the ROI")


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
    gate_erosion_um: float = Field(
        2.0, ge=0, description="require_dapi_nucleus: the nucleus centre must lie inside the "
        "cell mask eroded by this distance (so membrane-bound interstitial nuclei do not count)")


class WgaFibrosisParams(_Strict):
    """Extracellular WGA (interstitial + perivascular ECM) as % of myocardial tissue area.

    ECM pixel = smoothed WGA above the threshold, outside accepted cardiomyocyte interiors and
    outside a sarcolemmal ring of ``sarcolemma_ring_um`` around every segmented myocyte profile
    (so normal membranes between neighbouring cells are not counted), inside the tissue mask.
    Tissue mask = closing of (segmented myocytes ∪ WGA+ signal) with small holes filled; large
    dark holes (vessel lumen) and empty background stay out."""

    enabled: bool = True
    threshold: Literal["auto"] | float = Field(
        "auto", description="'auto' = the section's WGA membrane threshold (computed on the "
        "calibration tiles), or an absolute intensity")
    threshold_scale: float = Field(1.0, gt=0, description="Multiplier on the threshold")
    smooth_sigma_um: float = Field(0.5, ge=0)
    sarcolemma_ring_um: float = Field(1.5, ge=0, description="Membrane ring excluded around each myocyte")
    min_blob_um2: float = Field(4.0, ge=0, description="ECM specks below this (debris, puncta) are ignored")
    tissue_closing_um: float = Field(5.0, ge=0, description="Closing radius for the tissue mask")
    fill_holes_um2: float = Field(1000.0, ge=0, description="Tissue-mask holes larger than this (lumen) stay out")
    min_tissue_component_um2: float = Field(5000.0, ge=0, description="Drop isolated tissue islands")
    max_render_px: int = Field(4096, ge=256, description="Tissue mask is computed at most at this size")


class RoiParams(_Strict):
    """Cross-sectional ROI: where CSA cells, capillaries and the area for density are counted.

    Envelope: accepted myocytes closed over membranes, small holes filled, then dilated by
    ``envelope_dilation_um`` so the pericellular capillaries around every accepted cluster are
    inside; large holes (vessel lumen) are cut out again and the envelope is clipped to
    segmented tissue (no glass/background)."""

    envelope_dilation_um: float = Field(0.0, ge=0, description="Envelope around accepted myocyte clusters "
                                        "(WGA/IB4 default 15 µm; 0 = off)")

    closing_um: float = Field(3.0, ge=0, description="Bridges membranes between accepted cells")
    edge_dilation_um: float = Field(1.0, ge=0, description="Puts the ROI edge on the membrane midline")
    fill_holes_um2: float = Field(1000.0, ge=0, description="Holes larger than this (vessels) stay out")
    min_component_um2: float = Field(5000.0, ge=0, description="Drop isolated ROI islands")
    max_render_px: int = Field(4096, ge=256, description="ROI is computed at most at this size")


class SmartRoiParams(_Strict):
    """Segmentasyon öncesi Akıllı ROI kapısı (:mod:`histoai.plugins.wga_ib4.roi_gate`): kapı
    karoları araştırmacının onay/ret tıklamalarıyla eğitilen yerel sınıflandırıcıyla puanlanır
    (02_hitl_crops/roi_memory.json); ``min_labels`` altında kural tabanlı puan kullanılır."""

    gate_tile_um: float = Field(400.0, gt=0, description="Edge of one gate tile (the unit that is kept or rejected)")
    thumb_px: int = Field(512, ge=64, description="Gate tiles are scored at most at this size")
    min_tissue_frac: float = Field(0.45, ge=0, le=1, description="Only tiles with at least this tissue "
                                   "fraction are scored; the rest (section edge, glass) is analysed as usual")
    stretch_low_pct: float = Field(0.5, ge=0, lt=50, description="Section-wide low percentile of the RGB stretch")
    min_labels: int = Field(20, ge=1, description="Fewer approve/reject clicks than this (or only one class): "
                            "the rule-based gate is used instead of the classifier")
    uncertain_action: Literal["keep", "skip"] = Field("keep", description="Uncertain tiles: analyse (keep) or leave out")
    reject_low_score: bool = Field(False, description="Also reject low-score tiles without a recognised artefact "
                                   "(else they are treated as uncertain)")
    max_reject_frac: float = Field(0.6, gt=0, le=1, description="If more scored tiles than this would be rejected, "
                                   "the gate is ignored for the section (staining unlike the training examples)")
    max_uncertain_saved: int = Field(50, ge=0, description="Uncertain tiles saved for review per section")

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy_referee(cls, data: Any) -> Any:
        """Eski ayar dosyalari (Ollama hakemi) bozulmasin: anahtarlar uyariyla yok sayilir."""
        if not isinstance(data, dict):
            return data
        legacy = [k for k in ("use_vision_referee", "ollama_model", "unload_before_segmentation") if k in data]
        if legacy:
            logging.getLogger(__name__).warning(
                "smart_roi ayari %s yok sayildi: gorsel LLM hakemi kaldirildi, kapi yerel siniflandirici kullaniyor",
                ", ".join(legacy))
        return {k: v for k, v in data.items() if k not in legacy}


class TissueMaskParams(_Strict):
    """Doku maskesi (:mod:`histoai.plugins.wga_ib4.tissue`): doku = membranlardan 1-4 µm
    içeride ölçülen miyosit iç düzeyinin ``glass_frac`` katından parlak yumuşatılmış WGA.
    Kardiyomiyosit segmentasyonu bunun dışında nesne üretmez (boş cam, boşluk, yırtık); eşikler
    yalnız çoğu doku olan ve Akıllı ROI kapısının reddetmediği karolarda kalibre edilir."""

    enabled: bool = True
    threshold: Literal["auto"] | float = Field("auto", description="'auto' or an absolute WGA intensity")
    glass_frac: float = Field(0.5, gt=0, lt=1, description="Tissue = WGA above this x the cell-interior level")
    fill_holes_um2: float = Field(50.0, ge=0, description="Darker holes up to this inside tissue "
                                  "(nuclei in the WGA channel) count as tissue")
    min_cell_tissue_frac: float = Field(0.5, ge=0, le=1, description="Cellpose objects with less of "
                                        "their area in tissue are removed")
    calibration_min_tissue_frac: float = Field(0.9, ge=0, le=1, description="Calibration tiles need at "
                                               "least this tissue fraction (gate-rejected area counts as none)")
    max_render_px: int = Field(4096, ge=256, description="Tissue mask is computed at most at this size")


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
    filters: CardiomyocyteFilters = Field(default_factory=wga_ib4_filters)
    capillaries: CapillaryParams = Field(default_factory=CapillaryParams)
    fusion: FusionParams = Field(default_factory=FusionParams)
    dapi: DapiParams = Field(default_factory=DapiParams)
    require_dapi_nucleus: bool = Field(
        False, description="If DAPI is present: accepted cardiomyocytes (n_cm_accepted, CSA) must "
        "contain a cardiomyocyte nucleus (not matched to an IB4 capillary) inside the eroded cell "
        "mask (dapi.gate_erosion_um)")
    fibrosis: WgaFibrosisParams = Field(default_factory=WgaFibrosisParams)
    use_smart_roi: bool = Field(
        True, description="Score tissue tiles before segmentation (local classifier / rules) and skip "
        "longitudinal fibres, papillary muscle, lumen voids and tissue folds")
    smart_roi: SmartRoiParams = Field(default_factory=SmartRoiParams)
    roi: RoiParams = Field(default_factory=lambda: RoiParams(envelope_dilation_um=15.0))
    tissue_mask: TissueMaskParams = Field(default_factory=TissueMaskParams)
    tiling: TilingParams = Field(default_factory=TilingParams)
    qc: QcParams = Field(default_factory=QcParams)

    @model_validator(mode="before")
    @classmethod
    def _filters_on_wga_defaults(cls, data: Any) -> Any:
        """A partial ``filters`` override (UI, YAML) fills the missing keys from the WGA/IB4
        defaults, not from the generic :class:`CardiomyocyteFilters` defaults."""
        if isinstance(data, dict) and isinstance(data.get("filters"), dict):
            data = {**data, "filters": {**wga_ib4_filters().model_dump(), **data["filters"]}}
        if isinstance(data, dict) and isinstance(data.get("roi"), dict):
            data = {**data, "roi": {"envelope_dilation_um": 15.0, **data["roi"]}}
        return data
