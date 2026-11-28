"""WGA + IB4 analyzer.

Per section:

1. cardiomyocytes from WGA (classical watershed or Cellpose), tiled + de-duplicated;
2. geometric filters (area, circularity, aspect ratio, solidity, image border) keep true
   cross-sections; every object keeps its rejection reason;
3. cross-sectional ROI = accepted cells, closed over membranes, vessels left out;
4. IB4 capillaries (background-subtracted puncta; streaks rejected by aspect ratio) counted
   inside the ROI -> count, density /mm², capillary:cardiomyocyte ratio;
5. optional DAPI: nuclei count, fraction of accepted myocytes with a nucleus;
6. QC overlays + tables.

Ratio definition: capillaries whose centre is in the ROI divided by myocyte profiles (≥ the
minimum area, any shape) whose centre is in the ROI. Cells and capillaries come from the same
area, so partial cells at the image border do not bias it.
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
from histoai.plugins.wga_ib4.params import CardiomyocyteFilters, RoiParams, WgaIb4Params
from histoai.plugins.wga_ib4.segment import (
    CellposeCardiomyocyteSegmenter,
    ClassicalCardiomyocyteSegmenter,
    TileSegmenter,
    capillary_detector,
    measure_blobs,
    measure_cells,
    nucleus_detector,
)
from histoai.qc.overlays import PointLayer, base_rgb, render_overlay, save_png

CAT_ACCEPTED, CAT_SHAPE, CAT_OTHER = 1, 2, 3
COLORS = {CAT_ACCEPTED: (0, 255, 0), CAT_SHAPE: (255, 140, 0), CAT_OTHER: (90, 110, 255)}
CAP_IN, CAP_OUT, ROI_COLOR = (255, 255, 0), (0, 200, 200), (255, 255, 255)
SHAPE_REASONS = ("low_circularity", "high_aspect", "low_solidity")
RULES = ("truncated", "border", "area_small", *SHAPE_REASONS, "area_large")


def classify_cells(cells: pd.DataFrame, f: CardiomyocyteFilters) -> pd.DataFrame:
    """Add one boolean column per rule (``fail_*``), ``reject_reason`` (first failing rule in
    the order below, '' if accepted), ``shape_rejected`` and ``accepted``.

    Shape rules come before the large-area rule so a long longitudinal myocyte is reported
    as a shape rejection, not just as "too large".
    """
    rules = {
        "truncated": cells["truncated"].astype(bool),
        "border": cells["touches_image_border"].astype(bool) & f.exclude_border,
        "area_small": cells["area_um2"] < f.min_area_um2,
        "low_circularity": cells["circularity"] < f.min_circularity,
        "high_aspect": cells["aspect_ratio"] > f.max_aspect_ratio,
        "low_solidity": cells["solidity"] < f.min_solidity,
        "area_large": cells["area_um2"] > f.max_area_um2,
    }
    out = cells.assign(**{f"fail_{k}": v.to_numpy() for k, v in rules.items()})
    reason = np.select([v.to_numpy() for v in rules.values()], list(rules), default="")
    shape = np.zeros(len(cells), bool)
    for r in SHAPE_REASONS:
        shape |= rules[r].to_numpy()
    return out.assign(reject_reason=reason, accepted=reason == "", shape_rejected=shape)


def cross_sectional_roi(labels: Any, accepted_ids: np.ndarray, pixel_um: float,
                        p: RoiParams) -> tuple[np.ndarray, int]:
    """Low-resolution boolean ROI and its subsampling factor."""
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
    m = m | ((hs[hl] <= p.fill_holes_um2 / px**2) & (hl > 0))
    cl, _ = ndi.label(m)
    cs = np.bincount(cl.ravel())
    m = m & (cs[cl] >= p.min_component_um2 / px**2)
    r2 = int(round(p.edge_dilation_um / px))
    if r2 > 0:
        m = ndi.binary_dilation(m, disk(r2))
    return m, f


def _in_roi(roi: np.ndarray, f: int, y_px: pd.Series, x_px: pd.Series) -> np.ndarray:
    yi = np.clip((y_px.to_numpy() / f).astype(int), 0, roi.shape[0] - 1)
    xi = np.clip((x_px.to_numpy() / f).astype(int), 0, roi.shape[1] - 1)
    return roi[yi, xi]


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
        "csa_um2_mean": "Cardiomyocyte CSA (um2)",
        "capillary_to_cm_ratio_pooled": "Capillary:CM ratio",
        "capillary_density_per_mm2_pooled": "Capillary density (/mm2)",
    }
    ratio_metrics = {
        "capillary_to_cm_ratio": ("n_capillaries_in_roi", "n_cm_in_roi", 1.0),
        "capillary_density_per_mm2": ("n_capillaries_in_roi", "roi_area_mm2", 1.0),
        "cm_density_per_mm2": ("n_cm_in_roi", "roi_area_mm2", 1.0),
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
        px = info.pixel_size.x_um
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

        calib = [read_tile(img, t) for t in grid.sample(p.tiling.calibration_tiles)]
        seg = self._segmenter(px, idx["WGA"], device.name)
        seg.calibrate(calib)
        caps_det = capillary_detector(p.capillaries, idx["IB4"], px)
        caps_det.calibrate(calib)

        # 1-2. cardiomyocytes
        cres = run_tiled(img, seg, grid, measure=measure_cells(px, idx["WGA"]),
                         label_path=lab_dir / "cells.zarr" if on_disk else None)
        cells = classify_cells(cres.objects, p.filters) if not cres.objects.empty else cres.objects
        accepted_ids = cells.loc[cells["accepted"], "label"].to_numpy() if len(cells) else np.array([])

        # 3. ROI
        roi, f = cross_sectional_roi(cres.labels, accepted_ids, px, p.roi)
        roi_area_mm2 = float(roi.sum()) * (px * f) ** 2 / 1e6
        if len(cells):
            cells["in_roi"] = _in_roi(roi, f, cells["centroid_y_px"], cells["centroid_x_px"])
        cm_for_ratio = cells[cells["in_roi"] & (cells["area_um2"] >= p.filters.min_area_um2)
                             & ~cells["truncated"]] if len(cells) else cells

        # 4. capillaries
        kres = run_tiled(img, caps_det, grid, measure=measure_blobs(px, idx["IB4"]),
                         label_path=lab_dir / "capillaries.zarr" if on_disk else None)
        caps = kres.objects
        cp = p.capillaries
        if len(caps):
            caps = caps.assign(
                valid=(caps["area_um2"] >= cp.min_area_um2) & (caps["area_um2"] <= cp.max_area_um2)
                & (caps["aspect_ratio"] <= cp.max_aspect_ratio),
                in_roi=_in_roi(roi, f, caps["centroid_y_px"], caps["centroid_x_px"]),
            )
            caps["counted"] = caps["valid"] & caps["in_roi"]
        n_caps = int(caps["counted"].sum()) if len(caps) else 0

        # 5. DAPI
        nuclei = pd.DataFrame()
        dapi_summary: dict[str, Any] = {"dapi_used": use_dapi}
        if use_dapi:
            ndet = nucleus_detector(p.dapi, idx["DAPI"], px)
            ndet.calibrate(calib)
            nres = run_tiled(img, ndet, grid, measure=measure_blobs(px, idx["DAPI"]))
            nuclei = nres.objects
            if len(nuclei):
                nuclei = nuclei[(nuclei["area_um2"] >= p.dapi.min_area_um2)
                                & (nuclei["area_um2"] <= p.dapi.max_area_um2)].copy()
                nuclei["cell_label"] = lookup_labels(cres.labels, nuclei["centroid_y_px"],
                                                     nuclei["centroid_x_px"])
                nuclei["in_roi"] = _in_roi(roi, f, nuclei["centroid_y_px"], nuclei["centroid_x_px"])
            if len(nuclei):
                # a myocyte nucleus sits centrally; nuclei near the edge of a profile are most
                # likely interstitial/endothelial nuclei lying on the membrane
                geo = cells.set_index("label")[["centroid_y_px", "centroid_x_px", "area_um2"]]
                j = geo.reindex(nuclei["cell_label"].to_numpy())
                r_eq = np.sqrt(j["area_um2"].to_numpy() / math.pi) / px
                off = np.hypot(nuclei["centroid_y_px"].to_numpy() - j["centroid_y_px"].to_numpy(),
                               nuclei["centroid_x_px"].to_numpy() - j["centroid_x_px"].to_numpy())
                nuclei["offset_rel"] = off / r_eq
                nuclei["myocyte_nucleus"] = (nuclei["cell_label"] > 0) & (nuclei["offset_rel"] <= p.dapi.max_offset_rel)
            mn = nuclei[nuclei["myocyte_nucleus"]] if len(nuclei) else nuclei
            per_cell = mn.groupby("cell_label").size() if len(mn) else pd.Series(dtype=int)
            cells["n_nuclei"] = cells["label"].map(per_cell).fillna(0).astype(int)
            acc = cells[cells["accepted"]]
            dapi_summary.update({
                "dapi_threshold": ndet.threshold,
                "n_nuclei_in_roi": int(nuclei["in_roi"].sum()) if len(nuclei) else 0,
                "nuclei_per_mm2_roi": (float(nuclei["in_roi"].sum()) / roi_area_mm2
                                       if roi_area_mm2 > 0 and len(nuclei) else float("nan")),
                "frac_accepted_cm_with_nucleus": float((acc["n_nuclei"] > 0).mean()) if len(acc) else float("nan"),
                "frac_accepted_cm_multinucleated_profile": float((acc["n_nuclei"] > 1).mean()) if len(acc) else float("nan"),
                "n_non_myocyte_nuclei_in_roi": int((nuclei["in_roi"] & ~nuclei["myocyte_nucleus"]).sum()) if len(nuclei) else 0,
            })

        # 6. summary
        acc = cells[cells["accepted"]] if len(cells) else cells
        reasons = cells["reject_reason"].value_counts().to_dict() if len(cells) else {}
        summary: dict[str, Any] = {
            "pixel_size_um": px, "calibration_source": info.pixel_size.source,
            "image_area_mm2": h * w * px * px / 1e6,
            "n_objects": int(len(cells)), "n_cm_accepted": int(len(acc)),
            "n_rejected_shape": int((cells["shape_rejected"] & ~cells["accepted"]).sum()) if len(cells) else 0,
            **{f"n_rejected_{k}": int(reasons.get(k, 0)) for k in RULES},
            **_stats(acc["area_um2"] if len(acc) else pd.Series(dtype=float), "csa_um2"),
            "roi_area_mm2": roi_area_mm2,
            "n_cm_in_roi": int(len(cm_for_ratio)),
            "n_capillaries_in_roi": n_caps,
            "capillary_density_per_mm2": n_caps / roi_area_mm2 if roi_area_mm2 > 0 else float("nan"),
            "cm_density_per_mm2": len(cm_for_ratio) / roi_area_mm2 if roi_area_mm2 > 0 else float("nan"),
            "capillary_to_cm_ratio": n_caps / len(cm_for_ratio) if len(cm_for_ratio) else float("nan"),
            "n_capillary_candidates_rejected": int((~caps["valid"]).sum()) if len(caps) else 0,
            **dapi_summary,
            "device": device.name, "device_reason": device.reason,
            "n_tiles": grid.n_tiles, "tile_px": grid.tile, "overlap_px": grid.overlap,
            "n_truncated_objects": int(cells["truncated"].sum()) if len(cells) else 0,
            **seg.describe(), **caps_det.describe(),
        }
        if summary["n_truncated_objects"]:
            notes.append(f"{summary['n_truncated_objects']} objects larger than the tile overlap "
                         "were flagged truncated and excluded")

        qc = self._qc(img, info, cells, caps, cres, roi, f, idx, out_dir, summary)
        tables = {"cells": _px_to_um(cells, px), "capillaries": _px_to_um(caps, px)}
        if use_dapi:
            tables["nuclei"] = _px_to_um(nuclei, px)
        return AnalysisResult(tables=tables, section_summary=summary, qc_images=qc,
                              parameters=p.model_dump(mode="json"), notes=notes)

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
            (f"rejected: shape / longitudinal (n={summary['n_rejected_shape']})", COLORS[CAT_SHAPE]),
            ("rejected: border / size / truncated (regular shape)", COLORS[CAT_OTHER]),
            (f"capillary counted (n={summary['n_capillaries_in_roi']}, "
             f"{summary['capillary_density_per_mm2']:.0f}/mm2, "
             f"ratio {summary['capillary_to_cm_ratio']:.2f})", CAP_IN),
            ("capillary not counted (outside ROI / streak)", CAP_OUT),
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
                for flag, col in ((True, CAP_IN), (False, CAP_OUT)):
                    sel = caps[inwin & (caps["counted"] == flag)]
                    yx = np.c_[(sel["centroid_y_px"] - y0) / step, (sel["centroid_x_px"] - x0) / step]
                    layers.append(PointLayer(yx, col, max(2.0, 3.0 / px / step)))
            arr = render_overlay(base, lab, lut, COLORS, points=layers, contour=roi_win,
                                 contour_color=ROI_COLOR, legend=legend, um_per_px=px * step)
            out.append(save_png(arr, out_dir / name))

        step = max(1, math.ceil(max(h, w) / p.overview_max_px))
        render(0, h, 0, w, step, "qc_overview.png")
        c = min(p.crop_px, h, w)
        cy, cx = (h - c) // 2, (w - c) // 2
        if step > 1 or c < max(h, w):
            render(cy, cy + c, cx, cx + c, 1, "qc_crop_fullres.png")
        return out
