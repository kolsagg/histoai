"""WGA + IB4 analyzer.

Decoupled 3-channel pipeline: every channel is segmented alone (grayscale, no other channel's
pixels), then the label images are fused geometrically. Per section:

1. WGA alone -> ``cm_labels`` (classical watershed or Cellpose), tiled + de-duplicated;
2. geometric filters before any fusion: 100 ≤ area ≤ 1200 µm², minor/major axis ≥ 0.50,
   solidity ≥ 0.85, enclosing-circle fill ≥ 0.55, not on the image border; every object keeps
   its rejection reason, and rejected candidates are drawn dim + dashed on the QC images;
3. cross-sectional ROI = accepted cells, closed over membranes, vessels left out;
4. IB4 alone -> ``cap_labels``: white top-hat background suppression, small-object detection
   tuned to ~5 µm capillaries, large vessel endothelium (Q-VAT vessel diameter > 14 µm) and
   streaks excluded;
5. fusion (:mod:`histoai.plugins.wga_ib4.fusion`): capillaries centred inside ``cm_interior``
   (accepted myocytes eroded by 1.5 µm) are discarded; the rest, inside the ROI, give count,
   density /mm² and the capillary:cardiomyocyte ratio;
6. optional DAPI alone -> ``dapi_labels``; nuclei matched to ``cap_labels`` (endothelial) vs
   ``cm_labels`` (cardiomyocyte) vs neither (interstitial). ``require_dapi_nucleus`` gates
   accepted myocytes on a *cardiomyocyte* nucleus inside the eroded cell;
7. extracellular WGA (interstitial + perivascular ECM) as % of myocardial tissue
   (``interstitial_wga_pct``, see :mod:`histoai.plugins.wga_ib4.fibrosis`);
8. QC overlays + tables.

Before step 1 (``use_smart_roi``), the Smart ROI gate (:mod:`histoai.plugins.wga_ib4.roi_gate`)
scores tissue tiles with a local classifier (ROI memory clicks) and removes longitudinal fibres, papillary
muscle, lumen voids and tissue folds from every later step.

Ratio definition: myocyte profiles whose centre is in the ROI, ≥ the minimum area and passing
the shape filters (``in_ratio``, C13) form the denominator. A counted capillary belongs to every
myocyte profile (≥ minimum area) whose edge is within ``fusion.capillary_cm_contact_um``
(2 µm, HeartJ) of its own edge and is shared equally among them; the numerator
(``capillaries_on_ratio_cm``) is the sum of the shares that fall on ratio cells
(capillaries ``n_cm_contacts``, ``ratio_share``; cells ``capillary_share``). Capillaries next to
misshapen profiles therefore leave the numerator together with those profiles. Capillary
density still uses every counted capillary in the ROI. Cells and capillaries come from the same area, so partial cells at the
image border do not bias it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import disk

from histoai.core.device import select_device
from histoai.core.tiling import TiledResult, TileGrid, lookup_labels, overlap_px, read_tile, run_tiled
from histoai.io.models import SeriesInfo
from histoai.metadata.schema import Organ, SampleRecord
from histoai.plugins.base import AnalysisResult, BaseStainAnalyzer
from histoai.plugins.registry import register_plugin
from histoai.plugins.wga_ib4.fibrosis import (
    WgaEcm,
    ecm_and_gating_pass,
    ecm_threshold,
    empty_objects,
    pass_grid,
    tissue_mask,
)
from histoai.plugins.wga_ib4.fusion import (
    capillaries_in_cm_interior,
    capillary_cell_contacts,
    default_match_um,
    match_nuclei_to_capillaries,
)
from histoai.plugins.wga_ib4.params import CardiomyocyteFilters, RoiParams, WgaIb4Params
from histoai.plugins.wga_ib4.roi_gate import GateResult, crops_root_for, run_gate, safe_id, smart_roi_disabled_by_env
from histoai.plugins.wga_ib4.segment import (
    CellposeCardiomyocyteSegmenter,
    ClassicalCardiomyocyteSegmenter,
    TileSegmenter,
    _smooth,
    capillary_detector,
    measure_blobs,
    measure_cells,
    nucleus_detector,
)
from histoai.plugins.wga_ib4.tissue import calibration_tiles, drop_outside_tissue, section_tissue, tissue_pixels
from histoai.qc.overlays import PointLayer, base_rgb, render_overlay, save_png

CAT_ACCEPTED, CAT_SHAPE, CAT_OTHER = 1, 2, 3
COLORS = {CAT_ACCEPTED: (0, 255, 0), CAT_SHAPE: (255, 140, 0), CAT_OTHER: (90, 110, 255)}
CAP_IN, CAP_OUT, ROI_COLOR = (255, 255, 0), (0, 200, 200), (255, 255, 255)
CAP_IN_CM = (255, 60, 60)
DASHED = (CAT_SHAPE, CAT_OTHER)  # rejected candidates: dim, dashed contours
SHAPE_REASONS = ("low_circularity", "high_aspect", "low_axis_ratio", "low_solidity", "low_circle_fill")
RULES = ("smart_roi", "truncated", "border", "area_small", *SHAPE_REASONS, "area_large", "no_nucleus")
ECM_RGB, TISSUE_RGB = (255, 0, 255), (0, 200, 255)
GATE_REJECT_RGB, GATE_UNCERTAIN_RGB, GATE_KEEP_RGB = (255, 40, 40), (255, 210, 0), (0, 220, 0)


def classify_cells(cells: pd.DataFrame, f: CardiomyocyteFilters) -> pd.DataFrame:
    """Add one boolean column per rule (``fail_*``), ``reject_reason`` (first failing rule in
    the order below, '' if accepted), ``shape_rejected`` and ``accepted``.

    Shape rules come before the large-area rule so a long longitudinal myocyte is reported
    as a shape rejection, not just as "too large".
    """
    off = pd.Series(False, index=cells.index)
    fill = cells.get("enclosing_circle_fill")
    rules = {
        "truncated": cells["truncated"].astype(bool),
        "border": cells["touches_image_border"].astype(bool) & f.exclude_border,
        "area_small": cells["area_um2"] < f.min_area_um2,
        "low_circularity": cells["circularity"] < f.min_circularity,
        "high_aspect": cells["aspect_ratio"] > f.max_aspect_ratio if f.max_aspect_ratio is not None else off,
        "low_axis_ratio": (1.0 / cells["aspect_ratio"].clip(lower=1e-6)) < f.min_axis_ratio,
        "low_solidity": cells["solidity"] < f.min_solidity,
        "low_circle_fill": fill.fillna(0.0) < f.min_enclosing_circle_fill
        if fill is not None and f.min_enclosing_circle_fill > 0 else off,
        "area_large": cells["area_um2"] > f.max_area_um2,
    }
    out = cells.assign(**{f"fail_{k}": v.to_numpy() for k, v in rules.items()})
    reason = np.select([v.to_numpy() for v in rules.values()], list(rules), default="")
    shape = np.zeros(len(cells), bool)
    for r in SHAPE_REASONS:
        shape |= rules[r].to_numpy()
    return out.assign(reject_reason=reason, accepted=reason == "", shape_rejected=shape)


def cross_sectional_roi(labels: Any, accepted_ids: np.ndarray, pixel_um: float,
                        p: RoiParams, non_tissue_ids: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Low-resolution boolean ROI and its subsampling factor.

    With ``p.envelope_dilation_um`` > 0 the ROI is an envelope around every accepted myocyte
    cluster (see :class:`RoiParams`), clipped to segmented tissue; ``non_tissue_ids`` =
    segmented objects that are not tissue (dark oversized lumen/glass objects)."""
    f = max(1, math.ceil(max(labels.shape) / p.max_render_px))
    lab = np.asarray(labels[::f, ::f])
    m = np.isin(lab, accepted_ids)
    px = pixel_um * f
    r = int(round(p.closing_um / px))
    if r > 0:
        m = ndi.binary_closing(np.pad(m, r), disk(r))[r:-r, r:-r]
    holes = ndi.binary_fill_holes(m) & ~m
    hl, _ = ndi.label(holes)
    hs = np.bincount(hl.ravel())
    small = (hs[hl] <= p.fill_holes_um2 / px**2) & (hl > 0)
    large = (hl > 0) & ~small
    m = m | small
    re = int(round(p.envelope_dilation_um / px))
    if re > 0:
        m = ndi.binary_dilation(np.pad(m, re), disk(re))[re:-re, re:-re] & ~large
        tissue = lab > 0
        if non_tissue_ids is not None and len(non_tissue_ids):
            tissue &= ~np.isin(lab, non_tissue_ids)
        rt = max(r, 1)
        tissue = ndi.binary_closing(np.pad(tissue, rt), disk(rt))[rt:-rt, rt:-rt]  # include membranes
        m &= tissue
    cl, _ = ndi.label(m)
    cs = np.bincount(cl.ravel())
    m = m & (cs[cl] >= p.min_component_um2 / px**2)
    r2 = int(round(p.edge_dilation_um / px))
    if r2 > 0 and re == 0:
        m = ndi.binary_dilation(m, disk(r2))
    return m, f


def _in_roi(roi: np.ndarray, f: int, y_px: pd.Series, x_px: pd.Series) -> np.ndarray:
    yi = np.clip((y_px.to_numpy() / f).astype(int), 0, roi.shape[0] - 1)
    xi = np.clip((x_px.to_numpy() / f).astype(int), 0, roi.shape[1] - 1)
    return roi[yi, xi]


def _ratio_shares(caps: pd.DataFrame, cells: pd.DataFrame, ratio_cells: pd.DataFrame, labels,  # noqa: ANN001
                  p: WgaIb4Params, px: float) -> tuple[pd.DataFrame, dict[int, float]]:
    """Kapiller tablosuna ``n_cm_contacts`` ve ``ratio_share`` ekler; oran hücresi başına payı döndürür."""
    contacts = capillary_cell_contacts(labels, caps, p.fusion.capillary_cm_contact_um, px, p.tiling.tile_px)
    # temas yalnız miyosit boyutundaki profillerle (küçük parça kapiller payı çalmaz)
    myo = set(cells.loc[cells["area_um2"] >= p.filters.min_area_um2, "label"].tolist()) if len(cells) else set()
    ratio_ids = set(ratio_cells["label"].tolist()) if len(ratio_cells) else set()
    counted = caps["counted"].to_numpy()
    n_contacts, shares, per_cell = np.zeros(len(caps), np.int64), np.zeros(len(caps)), {}
    for i, labs in enumerate(contacts):
        mine = [int(lab) for lab in labs if int(lab) in myo]
        n_contacts[i] = len(mine)
        if not counted[i] or not mine:
            continue
        for lab in mine:
            if lab in ratio_ids:
                shares[i] += 1.0 / len(mine)
                per_cell[lab] = per_cell.get(lab, 0.0) + 1.0 / len(mine)
    return caps.assign(n_cm_contacts=n_contacts, ratio_share=shares), per_cell


def _px_to_um(df: pd.DataFrame, px: float) -> pd.DataFrame:
    if df.empty:
        return df
    return df.assign(centroid_y_um=df["centroid_y_px"] * px, centroid_x_um=df["centroid_x_px"] * px)


def _stats(x: pd.Series, prefix: str) -> dict[str, float]:
    if x.empty:
        return {f"{prefix}_{k}": float("nan") for k in ("mean", "median", "sd", "p10", "p90")}
    return {f"{prefix}_mean": float(x.mean()), f"{prefix}_median": float(x.median()),
            f"{prefix}_sd": float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
            f"{prefix}_p10": float(x.quantile(0.1)), f"{prefix}_p90": float(x.quantile(0.9))}


@register_plugin
class WgaIb4Analyzer(BaseStainAnalyzer):
    key = "wga_ib4"
    description = "Cardiomyocyte CSA (WGA) + capillary density and capillary:CM ratio (IB4)"
    required_channels = ("WGA", "IB4")
    optional_channels = ("DAPI",)
    supported_organs = (Organ.HEART,)
    Params = WgaIb4Params
    params: WgaIb4Params
    key_metrics = {
        "n_cm_accepted": "Cardiomyocyte count", "n_capillaries_in_roi": "Capillary count",
        "csa_um2_mean": "Cardiomyocyte CSA (um2)",
        "capillary_to_cm_ratio_pooled": "Capillary:CM ratio",
        "capillary_density_per_mm2_pooled": "Capillary density (/mm2)",
        "interstitial_wga_pct": "Interstitial/perivascular WGA fibrosis (%)",
    }
    ratio_metrics = {
        "capillary_to_cm_ratio": ("capillaries_on_ratio_cm", "n_cm_in_roi", 1.0),
        "capillary_density_per_mm2": ("n_capillaries_in_roi", "roi_area_mm2", 1.0),
        "cm_density_per_mm2": ("n_cm_in_roi", "roi_area_mm2", 1.0),
        "interstitial_wga_pct": ("wga_ecm_area_mm2", "wga_tissue_area_mm2", 100.0),
    }

    def channel_names(self) -> dict[str, str]:
        p = self.params
        return {"WGA": p.wga_channel, "IB4": p.ib4_channel, "DAPI": p.dapi_channel}

    def _segmenter(self, px: float, idx: int, device: str) -> TileSegmenter:
        s = self.params.segmentation
        if s.backend == "cellpose":
            return CellposeCardiomyocyteSegmenter(s, px, idx, device)
        return ClassicalCardiomyocyteSegmenter(s, px, idx)

    hitl_target = "cells"

    def hitl_predictor(self, image: da.Array, info: SeriesInfo,
                       sample: SampleRecord) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        self.check(info, sample)
        p = self.params
        px = info.pixel_size.x_um
        img = image[:, 0] if image.shape[1] == 1 else image.max(axis=1)
        grid = TileGrid(img.shape[-2:], p.tiling.tile_px, 0)
        seg = self._segmenter(px, info.channel_index(self.channel_names()["WGA"]), select_device(p.device).name)
        seg.calibrate([read_tile(img, t) for t in grid.sample(p.tiling.calibration_tiles)])
        return seg, seg.describe()

    @classmethod
    def hitl_crop_predictor(cls, model: str, channels: list[str], pixel_um: float,
                            params: dict[str, Any] | None = None) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        """``model`` = ``classical`` (thresholds calibrated on each crop) or any Cellpose model
        spec (built-in name, registry reference, weights file)."""
        p = WgaIb4Params.model_validate(params or {})
        seg_p = p.segmentation.model_copy(update={"backend": "classical"} if model == "classical"
                                          else {"backend": "cellpose", "cellpose_model": model})
        plugin = cls(p.model_copy(update={"segmentation": seg_p}))
        idx = [c.lower() for c in channels].index(p.wga_channel.lower())
        seg = plugin._segmenter(pixel_um, idx, select_device(p.device).name)

        def predict(crop: np.ndarray) -> np.ndarray:
            seg.calibrate([crop])
            return seg(crop)

        return predict, {"model": model, **seg.describe()}

    def analyze(self, image: da.Array, info: SeriesInfo, sample: SampleRecord,
                out_dir: Path) -> AnalysisResult:
        p = self.params
        present = self.check(info, sample)
        roles = self.channel_names()
        use_dapi = p.dapi.enabled == "on" or (p.dapi.enabled == "auto" and "DAPI" in present)
        if p.dapi.enabled == "on" and "DAPI" not in present:
            raise ValueError("dapi.enabled=on but no DAPI channel")
        idx = {r: info.channel_index(roles[r]) for r in ("WGA", "IB4", *(["DAPI"] if use_dapi else []))}
        notes: list[str] = []
        px, py = info.pixel_size.x_um, info.pixel_size.y_um
        if not info.pixel_size.is_isotropic:
            notes.append("anisotropic pixels: areas use x*y, lengths use x")
        img = image[:, 0] if image.shape[1] == 1 else image.max(axis=1)
        if image.shape[1] > 1:
            notes.append(f"Z={image.shape[1]}: maximum projection used")
        h, w = img.shape[-2:]
        device = select_device(p.device)
        max_cell_um = math.sqrt(4 * p.filters.max_area_um2 / math.pi)
        grid = TileGrid((h, w), p.tiling.tile_px, overlap_px(max(p.tiling.overlap_um, max_cell_um), px))
        on_disk = h * w / 1e6 > p.tiling.labels_on_disk_above_mpx
        lab_dir = out_dir / "labels"
        if on_disk:
            lab_dir.mkdir(parents=True, exist_ok=True)

        # 0. Akıllı ROI kapısı: herhangi bir Cellpose/MPS modeli oluşturulmadan önce
        sroi = self._smart_roi_gate(img, idx, px, sample, out_dir, notes)
        skip = sroi.skip_tiles(grid)
        # doku maskesi (F3); eşikler yalnız doku içeren, kapıdan geçen karolardan (F2)
        tm, sig = p.tissue_mask, p.segmentation.smooth_sigma_um
        tissue_thr, ok, f_ok = section_tissue(img, idx["WGA"], px, sig, tm)
        ok = ok & ~sroi.lowres(ok.shape, f_ok)
        calib = [read_tile(img, t) for t in calibration_tiles(grid, p.tiling.calibration_tiles, ok, f_ok,
                                                              tm.calibration_min_tissue_frac)]
        seg = self._segmenter(px, idx["WGA"], device.name)
        seg.calibrate(calib)
        caps_det = capillary_detector(p.capillaries, idx["IB4"], px)
        caps_det.calibrate(calib)

        # 1-2. cardiomyocytes
        segment: Callable[[np.ndarray], np.ndarray] = seg
        if tissue_thr is not None:
            def tissue_of(sm: np.ndarray) -> np.ndarray:
                return tissue_pixels(sm, tissue_thr, tm.fill_holes_um2 / (px * py))

            if isinstance(seg, ClassicalCardiomyocyteSegmenter):
                seg.tissue_fn = tissue_of
            else:  # Cellpose: dokuda olmayan nesneler sonradan silinir
                def segment(d: np.ndarray) -> np.ndarray:
                    return drop_outside_tissue(seg(d), tissue_of(_smooth(d[idx["WGA"]], sig / px)),
                                               tm.min_cell_tissue_frac)
        cres = run_tiled(img, segment, grid, measure=measure_cells(px, idx["WGA"], py),
                         label_path=lab_dir / "cells.zarr" if on_disk else None,
                         on_tile=self.tile_hook("cardiomyocytes (WGA)", grid), skip=skip)
        cells = classify_cells(cres.objects, p.filters) if not cres.objects.empty else cres.objects
        if len(cells):
            gated = sroi.rejected_at(cells["centroid_y_px"], cells["centroid_x_px"])
            cells["fail_smart_roi"] = gated
            cells["reject_reason"] = np.where(gated, "smart_roi", cells["reject_reason"])
            cells["accepted"] = cells["accepted"].to_numpy() & ~gated
        accepted_ids = cells.loc[cells["accepted"], "label"].to_numpy() if len(cells) else np.array([])

        # 3. ROI
        roi, f = cross_sectional_roi(cres.labels, accepted_ids, px, p.roi,
                                     empty_objects(cells) if len(cells) else None)
        roi &= ~sroi.lowres(roi.shape, f)
        roi_area_mm2 = float(roi.sum()) * (px * f) * (py * f) / 1e6
        if len(cells):
            cells["in_roi"] = _in_roi(roi, f, cells["centroid_y_px"], cells["centroid_x_px"])
            # oran paydası yalnız şekil filtresinden geçen profiller (C13)
            cells["in_ratio"] = (cells["in_roi"] & (cells["area_um2"] >= p.filters.min_area_um2)
                                 & ~cells["truncated"] & ~cells["shape_rejected"])
            cells["capillary_share"] = 0.0
        cm_for_ratio = cells[cells["in_ratio"]] if len(cells) else cells

        # 4. capillaries
        kres = run_tiled(img, caps_det, grid, measure=measure_blobs(px, idx["IB4"], py),
                         label_path=lab_dir / "capillaries.zarr" if on_disk else None,
                         on_tile=self.tile_hook("capillaries (IB4)", grid, paint=False), skip=skip)
        caps = kres.objects
        cp = p.capillaries
        if len(caps):
            large = caps["equivalent_diameter_um"] > cp.max_equivalent_diameter_um
            valid = ((caps["area_um2"] >= cp.min_area_um2) & (caps["area_um2"] <= cp.max_area_um2)
                     & (caps["aspect_ratio"] <= cp.max_aspect_ratio) & ~large)
            # 5. post-hoc fusion: no capillary centred inside cm_interior (accepted CM eroded 1.5 µm)
            in_cmi = capillaries_in_cm_interior(cres.labels, caps, accepted_ids, p.fusion.cm_interior_erosion_um,
                                                px, p.tiling.tile_px)
            caps = caps.assign(valid=valid, large_vessel=large, in_cm_interior=in_cmi,
                               in_roi=_in_roi(roi, f, caps["centroid_y_px"], caps["centroid_x_px"]))
            caps["kept"] = caps["valid"] & ~caps["in_cm_interior"]
            caps["counted"] = caps["kept"] & caps["in_roi"]
            # oran payı (HeartJ): kapiller 2 µm içindeki profillere eşit paylaşılır, paya
            # yalnız oran hücrelerine düşen kısım girer (C13 ile birlikte bozuk profilin kapilleri düşer)
            caps, share = _ratio_shares(caps, cells, cm_for_ratio, cres.labels, p, px)
            if len(cells):
                cells["capillary_share"] = cells["label"].map(share).fillna(0.0).to_numpy()
            caps["reject_reason"] = np.select(
                [large.to_numpy(), ~valid.to_numpy(), in_cmi, ~caps["in_roi"].to_numpy()],
                ["large_vessel", "size_shape", "inside_cardiomyocyte", "outside_roi"], default="")
        n_caps = int(caps["counted"].sum()) if len(caps) else 0
        caps_on_ratio = float(caps["ratio_share"].sum()) if len(caps) else 0.0

        # 5. DAPI
        nuclei = pd.DataFrame()
        dapi_summary: dict[str, Any] = {"dapi_used": use_dapi}
        if use_dapi:
            ndet = nucleus_detector(p.dapi, idx["DAPI"], px)
            ndet.calibrate(calib)
            nres = run_tiled(img, ndet, grid, measure=measure_blobs(px, idx["DAPI"], py),
                             on_tile=self.tile_hook("nuclei (DAPI)", grid, paint=False), skip=skip)
            nuclei = nres.objects
            if not len(cells):  # hucre yok: cekirdekler siniflanamaz, bos sonuc (F7)
                nuclei = nuclei.iloc[0:0]
            if len(nuclei):
                nuclei = nuclei[(nuclei["area_um2"] >= p.dapi.min_area_um2)
                                & (nuclei["area_um2"] <= p.dapi.max_area_um2)].copy()
                nuclei["cell_label"] = lookup_labels(cres.labels, nuclei["centroid_y_px"],
                                                     nuclei["centroid_x_px"])
                nuclei["in_roi"] = _in_roi(roi, f, nuclei["centroid_y_px"], nuclei["centroid_x_px"])
            if len(nuclei):
                # fusion: nuclei next to a kept IB4 capillary are endothelial, never myocyte nuclei
                match_um = p.fusion.nucleus_capillary_match_um or default_match_um(cp.capillary_diameter_um)
                kept_caps = caps[caps["kept"]] if len(caps) else caps
                nuclei["cap_label"], nuclei["cap_dist_um"] = match_nuclei_to_capillaries(nuclei, kept_caps, match_um, px)
                nuclei["endothelial"] = nuclei["cap_label"] > 0
                # a myocyte nucleus sits centrally; nuclei near the edge of a profile are most
                # likely interstitial/endothelial nuclei lying on the membrane
                geo = cells.set_index("label")[["centroid_y_px", "centroid_x_px", "area_um2"]]
                j = geo.reindex(nuclei["cell_label"].to_numpy())
                r_eq = np.sqrt(j["area_um2"].to_numpy() / math.pi) / px
                off = np.hypot(nuclei["centroid_y_px"].to_numpy() - j["centroid_y_px"].to_numpy(),
                               nuclei["centroid_x_px"].to_numpy() - j["centroid_x_px"].to_numpy())
                nuclei["offset_rel"] = off / r_eq
                nuclei["myocyte_nucleus"] = ((nuclei["cell_label"] > 0) & (nuclei["offset_rel"] <= p.dapi.max_offset_rel)
                                             & ~nuclei["endothelial"])
                nuclei["nucleus_class"] = np.select([nuclei["myocyte_nucleus"], nuclei["endothelial"]],
                                                    ["cardiomyocyte", "endothelial"], default="interstitial")
            mn = nuclei[nuclei["myocyte_nucleus"]] if len(nuclei) else nuclei
            per_cell = mn.groupby("cell_label").size() if len(mn) else pd.Series(dtype=int)
            if len(cells):
                cells["n_nuclei"] = cells["label"].map(per_cell).fillna(0).astype(int)
            acc = cells[cells["accepted"]] if len(cells) else cells
            dapi_summary.update({
                "dapi_threshold": ndet.threshold,
                "n_nuclei_in_roi": int(nuclei["in_roi"].sum()) if len(nuclei) else 0,
                "nuclei_per_mm2_roi": (float(nuclei["in_roi"].sum()) / roi_area_mm2
                                       if roi_area_mm2 > 0 and len(nuclei) else float("nan")),
                "frac_accepted_cm_with_nucleus": float((acc["n_nuclei"] > 0).mean()) if len(acc) else float("nan"),
                "frac_accepted_cm_multinucleated_profile": float((acc["n_nuclei"] > 1).mean()) if len(acc) else float("nan"),
                "n_non_myocyte_nuclei_in_roi": int((nuclei["in_roi"] & ~nuclei["myocyte_nucleus"]).sum()) if len(nuclei) else 0,
                "n_endothelial_nuclei_in_roi": int((nuclei["in_roi"] & nuclei["endothelial"]).sum()) if len(nuclei) else 0,
            })

        # 5b-6. one tiled pass: extracellular WGA + nucleus gating (both need the cell labels)
        gate = p.require_dapi_nucleus and use_dapi
        if p.require_dapi_nucleus and not use_dapi:
            notes.append("require_dapi_nucleus ignored: no DAPI channel (or dapi.enabled=off)")
        fp = p.fibrosis
        ecm = None
        fib_summary: dict[str, Any] = {}
        tissue, f_t = None, 1
        if fp.enabled:
            thr = ecm_threshold(calib, idx["WGA"], px, fp)
            tissue, f_t = tissue_mask(img, cres.labels, idx["WGA"], thr, px, fp, empty_objects(cells))
            tissue &= ~sroi.lowres(tissue.shape, f_t)
            ecm = WgaEcm(img, cres.labels, idx["WGA"], accepted_ids, thr, tissue, f_t, px, fp)
            fib_summary["wga_ecm_threshold"] = thr
        overview_step = max(1, math.ceil(max(h, w) / p.qc.overview_max_px))
        ecm_res = None
        # only nuclei not matched to a capillary can make a myocyte "nucleated"
        gate_rows = np.flatnonzero(~nuclei["endothelial"].to_numpy()) if gate and len(nuclei) else np.zeros(0, int)
        gate_nuc = nuclei.iloc[gate_rows] if len(gate_rows) else None
        if ecm is not None or gate_nuc is not None:
            er_px = int(round(p.dapi.gate_erosion_um / px))
            egrid = pass_grid((h, w), p.tiling.tile_px, ecm, er_px)
            stage = "WGA fibrosis" if ecm is not None else "nucleus gating"
            ecm_res = ecm_and_gating_pass(ecm, cres.labels, egrid, nuclei=gate_nuc,
                                          gate_erosion_px=er_px, overview_step=overview_step,
                                          on_tile=self.tile_hook(stage, egrid, paint=False))
        if ecm is not None and ecm_res is not None:
            a_px = px * px / 1e6
            fib_summary.update({
                "wga_ecm_area_mm2": ecm_res.ecm_px * a_px,
                "wga_tissue_area_mm2": ecm_res.tissue_px * a_px,
                "interstitial_wga_pct": 100.0 * ecm_res.ecm_px / ecm_res.tissue_px if ecm_res.tissue_px else float("nan"),
            })
        if gate and len(cells):
            if gate_nuc is not None and ecm_res is not None:
                gl = np.zeros(len(nuclei), np.uint32)
                gl[gate_rows] = ecm_res.nucleus_cell
                nuclei["gate_cell_label"] = gl
                with_nuc = np.unique(ecm_res.nucleus_cell[ecm_res.nucleus_cell > 0])
            else:
                with_nuc = np.array([], np.uint32)
            has = cells["label"].isin(with_nuc).to_numpy()
            geo = cells["accepted"].to_numpy()
            cells["accepted_geometry"] = geo
            cells["has_central_nucleus"] = has
            cells["fail_no_nucleus"] = ~has
            cells["reject_reason"] = np.where(geo & ~has, "no_nucleus", cells["reject_reason"])
            cells["accepted"] = geo & has
        dapi_summary["require_dapi_nucleus_applied"] = bool(gate)

        # 7. summary
        acc = cells[cells["accepted"]] if len(cells) else cells
        reasons = cells["reject_reason"].value_counts().to_dict() if len(cells) else {}
        summary: dict[str, Any] = {
            "pixel_size_um": px, "calibration_source": info.pixel_size.source,
            "image_area_mm2": h * w * px * px / 1e6,
            "empty_section": not len(cells),
            "n_objects": int(len(cells)), "n_cm_accepted": int(len(acc)),
            "n_rejected_shape": int((cells["shape_rejected"] & ~cells["accepted"]).sum()) if len(cells) else 0,
            **{f"n_rejected_{k}": int(reasons.get(k, 0)) for k in RULES},
            **_stats(acc["area_um2"] if len(acc) else pd.Series(dtype=float), "csa_um2"),
            "roi_area_mm2": roi_area_mm2,
            "n_cm_in_roi": int(len(cm_for_ratio)),
            "n_capillaries_in_roi": n_caps,
            "capillary_density_per_mm2": n_caps / roi_area_mm2 if roi_area_mm2 > 0 else float("nan"),
            "cm_density_per_mm2": len(cm_for_ratio) / roi_area_mm2 if roi_area_mm2 > 0 else float("nan"),
            "capillaries_on_ratio_cm": caps_on_ratio,
            "capillary_to_cm_ratio": caps_on_ratio / len(cm_for_ratio) if len(cm_for_ratio) else float("nan"),
            "n_capillary_candidates_rejected": int((~caps["valid"]).sum()) if len(caps) else 0,
            "n_capillaries_large_vessel": int(caps["large_vessel"].sum()) if len(caps) else 0,
            "n_capillaries_inside_cm_interior": int(caps["in_cm_interior"].sum()) if len(caps) else 0,
            "n_capillaries_hollow_in_roi": int((caps["counted"] & (caps["centre_to_mean"] < 0.75)).sum()) if len(caps) else 0,
            **dapi_summary,
            **fib_summary,
            **sroi.summary(px),
            "device": device.name, "device_reason": device.reason,
            "n_tiles": grid.n_tiles, "tile_px": grid.tile, "overlap_px": grid.overlap,
            "n_truncated_objects": int(cells["truncated"].sum()) if len(cells) else 0,
            "tissue_threshold": tissue_thr,
            **seg.describe(), **caps_det.describe(),
        }
        if summary["n_truncated_objects"]:
            notes.append(f"{summary['n_truncated_objects']} objects larger than the tile overlap "
                         "were flagged truncated and excluded")

        if self.live is not None:
            self.live.begin_stage("QC overlays", 0, paint=False)
        qc = self._qc(img, info, cells, caps, cres, roi, f, idx, out_dir, summary)
        if ecm is not None and ecm_res is not None and tissue is not None:
            qc += self._qc_fibrosis(img, info, ecm, ecm_res.ecm_overview, tissue, f_t, overview_step,
                                    idx["WGA"], out_dir, summary)
        if len(sroi.tiles):
            qc.append(self._qc_smart_roi(img, info, sroi, idx, out_dir, summary))
        tables = {"cells": _px_to_um(cells, px), "capillaries": _px_to_um(caps, px)}
        if len(sroi.tiles):
            tables["smart_roi_tiles"] = sroi.tiles.assign(y0_um=sroi.tiles.y0 * px, x0_um=sroi.tiles.x0 * px)
        if use_dapi:
            tables["nuclei"] = _px_to_um(nuclei, px)
        return AnalysisResult(tables=tables, section_summary=summary, qc_images=qc,
                              parameters=p.model_dump(mode="json"), notes=notes)

    # ------------------------------------------------------------------------------- Smart ROI
    def _smart_roi_gate(self, img: da.Array, idx: dict[str, int], px: float, sample: SampleRecord,
                        out_dir: Path, notes: list[str]) -> GateResult:
        p = self.params
        if not p.use_smart_roi:
            return GateResult("off")
        if smart_roi_disabled_by_env():
            return GateResult("disabled_by_env")
        live = self.live

        def on_stage(name: str, total: int):  # noqa: ANN202
            if live is None:
                return None
            live.begin_stage(name, total, paint=False)
            return lambda tile, n, empty: live.tile_done(tile.core, n, empty)

        prefix = safe_id(f"{sample.animal_id}__{sample.organ}_{sample.section_id}")
        gate = run_gate(img, idx, px, p.smart_roi, section_id=f"{sample.animal_id}/{sample.section_id}",
                        tile_prefix=prefix, crops_root=crops_root_for(out_dir), on_stage=on_stage)
        notes.extend(gate.notes)
        return gate

    def _qc_smart_roi(self, img: da.Array, info: SeriesInfo, gate: GateResult, idx: dict[str, int],
                      out_dir: Path, summary: dict[str, Any]) -> Path:
        """Gate decisions on the overview: red = rejected, yellow = uncertain, green = kept."""
        from PIL import Image, ImageDraw

        h, w = img.shape[-2:]
        px = info.pixel_size.x_um
        step = max(1, math.ceil(max(h, w) / self.params.qc.overview_max_px))
        win = np.asarray(img[:, ::step, ::step].compute())
        base = base_rgb([win[idx["WGA"]], win[idx["IB4"]]], [(200, 200, 200), (200, 0, 200)]).astype(np.float32)
        colors = {"reject": GATE_REJECT_RGB, "reject_ignored": GATE_REJECT_RGB, "uncertain": GATE_UNCERTAIN_RGB}
        for _, t in gate.tiles.iterrows():
            col = colors.get(t["decision"])
            if col is None:
                continue
            sl = (slice(t.y0 // step, -(-t.y1 // step)), slice(t.x0 // step, -(-t.x1 // step)))
            base[sl] = base[sl] * 0.6 + np.asarray(col, np.float32) * 0.4
        im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for _, t in gate.tiles[gate.tiles["scored"]].iterrows():
            col = colors.get(t["decision"], GATE_KEEP_RGB)
            d.rectangle([t.x0 // step, t.y0 // step, max(t.x0 // step, -(-t.x1 // step) - 1),
                         max(t.y0 // step, -(-t.y1 // step) - 1)], outline=col, width=1)
        legend = [(f"rejected tile (n={summary['smart_roi_n_rejected']}, "
                   f"{summary['smart_roi_rejected_area_mm2']:.3f} mm2 left out)", GATE_REJECT_RGB),
                  (f"uncertain, kept + saved for review (n={summary['smart_roi_n_uncertain']})", GATE_UNCERTAIN_RGB),
                  (f"kept (outline); status: {gate.status}", GATE_KEEP_RGB)]
        arr = render_overlay(np.asarray(im), np.zeros((im.height, im.width), np.int32), np.zeros(1, np.uint8), {},
                             legend=legend, um_per_px=px * step)
        return save_png(arr, out_dir / "qc_smart_roi.png")

    # ------------------------------------------------------------------------------- QC
    def _qc(self, img: da.Array, info: SeriesInfo, cells: pd.DataFrame, caps: pd.DataFrame,
            cres: TiledResult, roi: np.ndarray, f_roi: int, idx: dict[str, int], out_dir: Path,
            summary: dict[str, Any]) -> list[Path]:
        p = self.params.qc
        h, w = img.shape[-2:]
        px = info.pixel_size.x_um
        max_label = int(cells["label"].max()) if len(cells) else 0
        lut = np.zeros(max_label + 1, np.uint8)
        if len(cells):
            cat = np.where(cells["accepted"], CAT_ACCEPTED,
                           np.where(cells["shape_rejected"], CAT_SHAPE, CAT_OTHER))
            lut[cells["label"].to_numpy()] = cat
        legend = [
            (f"accepted cross-section CM (n={summary['n_cm_accepted']}, "
             f"mean CSA {summary['csa_um2_mean']:.0f} um2)", COLORS[CAT_ACCEPTED]),
            (f"rejected, dashed: shape / longitudinal (n={summary['n_rejected_shape']})", COLORS[CAT_SHAPE]),
            ("rejected, dashed: border / size / truncated / no nucleus", COLORS[CAT_OTHER]),
            (f"capillary counted (n={summary['n_capillaries_in_roi']}, "
             f"{summary['capillary_density_per_mm2']:.0f}/mm2, "
             f"ratio {summary['capillary_to_cm_ratio']:.2f}; open-lumen {summary['n_capillaries_hollow_in_roi']})", CAP_IN),
            (f"IB4 inside CM interior, discarded (n={summary['n_capillaries_inside_cm_interior']})", CAP_IN_CM),
            ("capillary not counted (outside ROI / streak / vessel)", CAP_OUT),
            ("cross-sectional ROI", ROI_COLOR),
        ]
        out: list[Path] = []

        def render(y0: int, y1: int, x0: int, x1: int, step: int, name: str) -> None:
            win = np.asarray(img[:, y0:y1:step, x0:x1:step].compute())
            base = base_rgb([win[idx["WGA"]], win[idx["IB4"]]], [(200, 200, 200), (200, 0, 200)])
            lab = np.asarray(cres.labels[y0:y1:step, x0:x1:step])
            ry = np.clip(((np.arange(y0, y1, step)) / f_roi).astype(int), 0, roi.shape[0] - 1)
            rx = np.clip(((np.arange(x0, x1, step)) / f_roi).astype(int), 0, roi.shape[1] - 1)
            roi_win = roi[np.ix_(ry, rx)]
            layers = []
            if len(caps):
                inwin = ((caps["centroid_y_px"] >= y0) & (caps["centroid_y_px"] < y1)
                         & (caps["centroid_x_px"] >= x0) & (caps["centroid_x_px"] < x1))
                in_cm = caps["in_cm_interior"] if "in_cm_interior" in caps else pd.Series(False, index=caps.index)
                r = max(2.0, 0.6 * self.params.capillaries.capillary_diameter_um / px / step)
                for sel_mask, col in ((caps["counted"], CAP_IN), (in_cm, CAP_IN_CM), (~caps["counted"] & ~in_cm, CAP_OUT)):
                    sel = caps[inwin & sel_mask]
                    yx = np.c_[(sel["centroid_y_px"] - y0) / step, (sel["centroid_x_px"] - x0) / step]
                    layers.append(PointLayer(yx, col, r))
            arr = render_overlay(base, lab, lut, COLORS, points=layers, contour=roi_win,
                                 contour_color=ROI_COLOR, legend=legend, um_per_px=px * step,
                                 dashed_categories=DASHED)
            out.append(save_png(arr, out_dir / name))

        step = max(1, math.ceil(max(h, w) / p.overview_max_px))
        render(0, h, 0, w, step, "qc_overview.png")
        c = min(p.crop_px, h, w)
        cy, cx = (h - c) // 2, (w - c) // 2
        if step > 1 or c < max(h, w):
            render(cy, cy + c, cx, cx + c, 1, "qc_crop_fullres.png")
        return out

    def _qc_fibrosis(self, img: da.Array, info: SeriesInfo, ecm: WgaEcm, ecm_ov: np.ndarray | None,
                     tissue: np.ndarray, f_t: int, step: int, wga: int, out_dir: Path,
                     summary: dict[str, Any]) -> list[Path]:
        """ECM pixels (magenta) on WGA, tissue-mask outline (cyan): overview + full-res crop."""
        p = self.params.qc
        h, w = img.shape[-2:]
        px = info.pixel_size.x_um
        legend = [(f"extracellular WGA+ (ECM): {summary.get('interstitial_wga_pct', float('nan')):.2f}% "
                   "of tissue", ECM_RGB),
                  (f"tissue mask ({summary.get('wga_tissue_area_mm2', float('nan')):.3f} mm2; lumen/background out)",
                   TISSUE_RGB),
                  (f"not counted: myocyte interiors + {self.params.fibrosis.sarcolemma_ring_um:g} um "
                   "sarcolemmal ring", (200, 200, 200))]
        out: list[Path] = []

        def render(y0: int, y1: int, x0: int, x1: int, s: int, e: np.ndarray, name: str) -> None:
            win = np.asarray(img[wga, y0:y1:s, x0:x1:s].compute())
            base = base_rgb([win], [(220, 220, 220)]).astype(np.float32)
            e = e[: base.shape[0], : base.shape[1]]
            base[e] = base[e] * 0.35 + np.asarray(ECM_RGB, np.float32) * 0.65
            ry = np.clip(np.arange(y0, y1, s) // f_t, 0, tissue.shape[0] - 1)
            rx = np.clip(np.arange(x0, x1, s) // f_t, 0, tissue.shape[1] - 1)
            arr = render_overlay(base.astype(np.uint8), np.zeros(base.shape[:2], np.int32), np.zeros(1, np.uint8),
                                 {}, contour=tissue[np.ix_(ry, rx)], contour_color=TISSUE_RGB, legend=legend,
                                 um_per_px=px * s)
            out.append(save_png(arr, out_dir / name))

        if ecm_ov is not None:
            render(0, h, 0, w, step, ecm_ov, "qc_wga_fibrosis.png")
        c = min(p.crop_px, h, w)
        cy, cx = (h - c) // 2, (w - c) // 2
        if step > 1 or c < max(h, w):
            hy0, hx0 = max(0, cy - ecm.halo), max(0, cx - ecm.halo)
            e, _, _ = ecm.window(hy0, min(h, cy + c + ecm.halo), hx0, min(w, cx + c + ecm.halo))
            render(cy, cy + c, cx, cx + c, 1, e[cy - hy0: cy - hy0 + c, cx - hx0: cx - hx0 + c],
                   "qc_wga_fibrosis_crop_fullres.png")
        return out
