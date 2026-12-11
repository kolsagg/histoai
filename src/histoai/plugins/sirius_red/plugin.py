"""Sirius Red (picrosirius) brightfield fibrosis analyzer.

Pipeline per section:

1. **Low-resolution masks** (≤ ``max_render_px``): glass/illumination RGB, tissue by optical
   density, holes classified as filled (cracks), vessel lumens or large lumens (ventricle);
   automatic perivascular zones (tissue within ``perivascular_width_um`` of a vessel lumen);
   optional user ROI mask (1 = perivascular, 2 = exclude).
2. **Stain model** from full-resolution calibration tiles: Macenko stain vectors (falls back
   to reference vectors if implausible) and a normalisation scale that maps the section's
   typical collagen intensity to ``reference_level``, so staining-intensity batches cancel.
3. **Full-resolution pass**, tile by tile (pixel-wise, no halo needed): collagen = normalised
   sirius concentration > threshold (or the HSV fallback) inside tissue; areas accumulated
   per region and per vessel. Peak memory ~ one tile.
4. Metrics: tissue, collagen, fibrosis % for the whole section, interstitial and
   perivascular compartments; per-vessel table; QC overlays.

Region codes in the region map: 0 background, 1 large lumen, 2 vessel lumen, 3 interstitial
tissue, 4 perivascular tissue, 5 user-excluded.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.filters import threshold_otsu
from skimage.segmentation import find_boundaries

from histoai.core.color import (
    STAIN_VECTORS,
    angle_deg,
    deconvolve,
    macenko_vectors,
    rgb_to_hsv,
    stain_matrix,
    to_od,
    unit,
)
from histoai.core.tiling import TileGrid, read_tile
from histoai.io.models import SeriesInfo
from histoai.metadata.schema import Organ, SampleRecord
from histoai.plugins.base import AnalysisResult, BaseStainAnalyzer, PluginError
from histoai.plugins.registry import register_plugin
from histoai.plugins.sirius_red.params import SiriusRedParams
from histoai.qc.overlays import save_png
from histoai.qc.thumbnails import draw_scale_bar

BG, BIG_LUMEN, VESSEL_LUMEN, INTERSTITIAL, PERIVASCULAR, EXCLUDED = range(6)
REGION_NAMES = {BG: "background", BIG_LUMEN: "large_lumen", VESSEL_LUMEN: "vessel_lumen",
                INTERSTITIAL: "interstitial", PERIVASCULAR: "perivascular", EXCLUDED: "excluded"}


def _block_mean(img: da.Array, f: int) -> np.ndarray:
    """(3, Y, X) lazy -> (Y//f, X//f, 3) float32 block mean (reads the image once, chunked)."""
    if f == 1:
        return np.moveaxis(np.asarray(img.compute(), np.float32), 0, -1)
    h, w = (img.shape[1] // f) * f, (img.shape[2] // f) * f
    low = da.coarsen(np.mean, img[:, :h, :w].astype(np.float32), {1: f, 2: f})
    return np.moveaxis(np.asarray(low.compute(), np.float32), 0, -1)


def _remove_small(mask: np.ndarray, min_px: float) -> np.ndarray:
    lab, _ = ndi.label(mask)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def load_roi_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Label image at any resolution -> nearest-neighbour resized to ``shape``."""
    if path.suffix.lower() in {".tif", ".tiff"}:
        import tifffile

        m = np.asarray(tifffile.imread(path))
    else:
        m = np.asarray(Image.open(path))
    m = np.squeeze(m)
    if m.ndim == 3:
        m = m[..., 0]
    ar_mask, ar_img = m.shape[1] / m.shape[0], shape[1] / shape[0]
    if abs(ar_mask / ar_img - 1) > 0.02:
        raise ValueError(f"ROI mask {path.name} aspect ratio {ar_mask:.3f} != image {ar_img:.3f}")
    yi = np.minimum((np.arange(shape[0]) * m.shape[0] / shape[0]).astype(int), m.shape[0] - 1)
    xi = np.minimum((np.arange(shape[1]) * m.shape[1] / shape[1]).astype(int), m.shape[1] - 1)
    return m[np.ix_(yi, xi)]


def _upsample(lowres: np.ndarray, f: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    yi = np.minimum(np.arange(y0, y1) // f, lowres.shape[0] - 1)
    xi = np.minimum(np.arange(x0, x1) // f, lowres.shape[1] - 1)
    return lowres[np.ix_(yi, xi)]


@register_plugin
class SiriusRedAnalyzer(BaseStainAnalyzer):
    key = "sirius_red"
    description = "Collagen area / fibrosis % (total, interstitial, perivascular) on brightfield picrosirius red"
    required_channels = ("R", "G", "B")
    supported_organs = (Organ.HEART, Organ.QUAD, Organ.ADIPOSE)
    Params = SiriusRedParams
    params: SiriusRedParams
    key_metrics = {
        "fibrosis_pct_pooled": "Fibrosis (%)",
        "interstitial_fibrosis_pct_pooled": "Interstitial fibrosis (%)",
        "perivascular_fibrosis_pct_pooled": "Perivascular fibrosis (%)",
    }
    ratio_metrics = {
        "fibrosis_pct": ("collagen_area_mm2", "tissue_area_mm2", 100.0),
        "interstitial_fibrosis_pct": ("interstitial_collagen_mm2", "interstitial_area_mm2", 100.0),
        "perivascular_fibrosis_pct": ("perivascular_collagen_mm2", "perivascular_area_mm2", 100.0),
    }

    def check(self, info: SeriesInfo, sample: SampleRecord) -> list[str]:
        if not info.is_rgb or info.shape_czyx[0] < 3:
            raise PluginError(f"sirius_red needs an RGB brightfield image; {info.name} is not RGB")
        return super().check(info, sample)

    # ------------------------------------------------------------------ stain model
    def _reference(self) -> dict[str, Any]:
        p = self.params
        ref = {"sirius": p.stain.sirius_vector or STAIN_VECTORS["sirius_red"],
               "counter": p.stain.counter_vector or STAIN_VECTORS[p.stain.counterstain],
               "level": p.normalization.reference_level}
        if p.normalization.reference is not None:
            data = yaml.safe_load(Path(p.normalization.reference).read_text())
            ref.update({"sirius": data["sirius_vector"], "counter": data["counter_vector"],
                        "level": float(data["reference_level"])})
        return ref

    def _fit_stains(self, tiles_od: list[np.ndarray], tiles_tissue: list[np.ndarray],
                    notes: list[str]) -> dict[str, Any]:
        p = self.params
        ref = self._reference()
        od = np.concatenate([o[t] for o, t in zip(tiles_od, tiles_tissue, strict=True)])
        if len(od) > 400_000:
            od = od[:: len(od) // 400_000]
        vs, vc = unit(np.array(ref["sirius"])), unit(np.array(ref["counter"]))
        mres = None
        if p.stain.estimate == "macenko":
            mres = macenko_vectors(od, vs, vc, od_min=p.stain.macenko_od_min,
                                   alpha=p.stain.macenko_alpha, max_deviation_deg=p.stain.max_deviation_deg)
            if mres.ok:
                vs, vc = mres.vectors
            else:
                notes.append(f"Macenko estimate rejected ({mres.reason}); reference stain vectors used")
        m = stain_matrix([vs, vc])
        conc = deconvolve(od, m)
        scale = 1.0
        level = float("nan")
        if p.normalization.method == "collagen_reference":
            dom = conc[(conc[:, 0] > conc[:, 1]) & (conc[:, 0] > p.normalization.min_sirius), 0]
            if len(dom) < 200:
                notes.append(f"only {len(dom)} sirius-dominant calibration pixels; normalisation off")
            else:
                level = float(np.median(dom))
                lo, hi = p.normalization.scale_limits
                raw = ref["level"] / level
                scale = float(np.clip(raw, lo, hi))
                if scale != raw:
                    notes.append(f"normalisation scale {raw:.2f} clipped to {scale:.2f}")
        return {"matrix": m, "sirius_vector": vs, "counter_vector": vc, "scale": scale,
                "collagen_level_raw": level, "macenko_ok": bool(mres.ok) if mres else None,
                "sirius_vector_shift_deg": angle_deg(vs, np.array(ref["sirius"])),
                "counter_vector_shift_deg": angle_deg(vc, np.array(ref["counter"]))}

    def _color_feature(self, rgb: np.ndarray) -> np.ndarray:
        """Per-pixel redness for the colour-space fallbacks (higher = more collagen-like)."""
        c = self.params.collagen
        if c.method == "lab":
            lab = rgb2lab(np.asarray(rgb, np.uint8))
            # negative CIELAB hue angle: red collagen ~ -30 deg, yellow picric ~ -80, green < -120
            hab = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
            hab = np.where(hab < -120, hab + 360, hab)  # keep magenta-red contiguous, teal/blue far away
            return (-hab).astype(np.float32)
        hsv = rgb_to_hsv(rgb)
        lo, hi = c.hsv_hue_range
        hue = hsv[..., 0]
        red = (hue >= lo) | (hue <= hi) if lo > hi else (hue >= lo) & (hue <= hi)
        return np.where(red, hsv[..., 1], 0.0).astype(np.float32)

    def _collagen(self, rgb: np.ndarray, od: np.ndarray, model: dict[str, Any]) -> np.ndarray:
        """(Y, X, 3) -> bool collagen mask (not yet restricted to tissue)."""
        if self.params.collagen.method == "deconvolution":
            conc = deconvolve(od, model["matrix"])
            return conc[..., 0] * model["scale"] > self.params.collagen.threshold
        return self._color_feature(rgb) > model["color_threshold"]

    def _fit_color_threshold(self, rgbs: list[np.ndarray], tissue: list[np.ndarray]) -> float:
        c = self.params.collagen
        if c.adaptive_threshold != "otsu_midpoint":
            return float(c.adaptive_threshold)
        v = np.concatenate([self._color_feature(r)[t] for r, t in zip(rgbs, tissue, strict=True)])
        t0 = float(threshold_otsu(v))
        return float((np.median(v[v > t0]) + np.median(v[v <= t0])) / 2)

    # ------------------------------------------------------------------ main
    def analyze(self, image: da.Array, info: SeriesInfo, sample: SampleRecord,
                out_dir: Path) -> AnalysisResult:
        self.check(info, sample)
        p = self.params
        notes: list[str] = []
        px = info.pixel_size.x_um
        img = (image[:3, 0] if image.shape[1] == 1 else image[:3].max(axis=1))
        h, w = img.shape[-2:]
        f = max(1, math.ceil(max(h, w) / p.tissue.max_render_px))
        pxl = px * f
        low = _block_mean(img, f)

        # 1a. background / illumination
        if p.background.rgb == "auto":
            glass = to_od(low, np.full(3, 255.0)).sum(-1) < p.background.glass_od_max
            if glass.mean() >= p.background.min_glass_fraction:
                bg = np.median(low[glass], axis=0)
            else:
                bg = np.full(3, 255.0)
                notes.append("no glass found; background RGB assumed 255,255,255")
        else:
            bg = np.asarray(p.background.rgb, np.float32)
        od_low = to_od(low, bg)

        # 1b. tissue and holes
        odsum = od_low.sum(-1)
        odsum_s = ndi.gaussian_filter(odsum, p.tissue.smooth_um / pxl) if p.tissue.smooth_um > 0 else odsum
        if p.tissue.od_threshold == "otsu":
            t_tissue = float(np.clip(threshold_otsu(odsum_s), *p.tissue.od_threshold_range))
        else:
            t_tissue = float(p.tissue.od_threshold)
        tissue = _remove_small(odsum_s > t_tissue, p.tissue.min_tissue_um2 / pxl**2)
        # thin bridges (blood cells touching a vessel wall) must not split a lumen: open the
        # tissue mask next to holes only, then drop the detached fragments
        if p.tissue.open_um > 0:
            r = max(1, round(p.tissue.open_um / pxl))
            fp = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
            near_holes = ndi.binary_dilation(ndi.binary_fill_holes(tissue) & ~tissue, fp, iterations=2)
            opened = ndi.binary_opening(tissue, fp)
            tissue = _remove_small(np.where(near_holes, opened, tissue), p.tissue.min_tissue_um2 / pxl**2)
        holes = ndi.binary_fill_holes(tissue) & ~tissue
        hl, n_holes = ndi.label(holes)
        hsz = np.bincount(hl.ravel()) * pxl**2
        small = (hsz <= p.tissue.fill_holes_um2)
        small[0] = False
        vessel = (hsz > p.tissue.fill_holes_um2) & (hsz <= p.tissue.vessel_max_lumen_um2)
        vessel[0] = False
        big = hsz > p.tissue.vessel_max_lumen_um2
        big[0] = False
        vessel_lumen = vessel[hl]
        vessel_ids = np.where(vessel_lumen, hl, 0)
        # blood cells / debris floating in a lumen belong to the lumen, not to tissue
        islands = ndi.binary_fill_holes(vessel_lumen) & ~vessel_lumen
        if islands.any():
            _, (iy, ix) = ndi.distance_transform_edt(~vessel_lumen, return_indices=True)
            vessel_ids[islands] = vessel_ids[iy, ix][islands]
            vessel_lumen = vessel_lumen | islands
            tissue = tissue & ~islands
        tissue_region = tissue | small[hl]
        # relabel vessels 1..n
        uniq = np.unique(vessel_ids[vessel_ids > 0])
        lut = np.zeros(hl.max() + 1, np.int32)
        lut[uniq] = np.arange(1, len(uniq) + 1)
        vessel_ids = lut[vessel_ids]

        regions = np.full(tissue.shape, BG, np.uint8)
        regions[big[hl]] = BIG_LUMEN
        regions[vessel_lumen] = VESSEL_LUMEN
        regions[tissue_region] = INTERSTITIAL
        zone_ids = np.zeros(tissue.shape, np.int32)

        roi = None
        if sample.roi_mask is not None:
            roi = load_roi_mask(Path(sample.roi_mask), tissue.shape)
        if p.regions.auto_perivascular and len(uniq) and not (roi is not None and p.regions.roi_mask_mode == "replace"):
            dist, (iy, ix) = ndi.distance_transform_edt(vessel_ids == 0, return_indices=True)
            pv = (dist * pxl <= p.regions.perivascular_width_um) & tissue_region
            regions[pv] = PERIVASCULAR
            zone_ids[pv] = vessel_ids[iy, ix][pv]
        if roi is not None:
            regions[(roi == 1) & tissue_region] = PERIVASCULAR
            regions[(roi == 2)] = EXCLUDED
            zone_ids[regions != PERIVASCULAR] = 0
            notes.append(f"user ROI mask applied ({p.regions.roi_mask_mode})")

        # 2. stain model from calibration tiles
        grid = TileGrid((h, w), p.tiling.tile_px, 0)
        cal_od, cal_tis, cal_rgb = [], [], []
        for t in grid.sample(p.tiling.calibration_tiles):
            rgb = np.moveaxis(read_tile(img, t), 0, -1)
            od = to_od(rgb, bg)
            reg = _upsample(regions, f, *t.read)
            tis = np.isin(reg, (INTERSTITIAL, PERIVASCULAR)) & (od.sum(-1) > t_tissue)
            cal_od.append(od)
            cal_tis.append(tis)
            cal_rgb.append(rgb)
        model = self._fit_stains(cal_od, cal_tis, notes)
        if p.collagen.method != "deconvolution":
            model["color_threshold"] = self._fit_color_threshold(cal_rgb, cal_tis)

        # 3. full-resolution pass
        n_codes = 6
        tissue_px = np.zeros(n_codes, np.int64)
        collagen_px = np.zeros(n_codes, np.int64)
        nv = int(zone_ids.max())
        zone_tissue = np.zeros(nv + 1, np.int64)
        zone_coll = np.zeros(nv + 1, np.int64)
        hook = self.tile_hook("collagen (Sirius Red)", grid)
        for t in grid:
            y0, y1, x0, x1 = t.read
            rgb = np.moveaxis(read_tile(img, t), 0, -1)
            od = to_od(rgb, bg)
            reg = _upsample(regions, f, y0, y1, x0, x1)
            tis = (od.sum(-1) > t_tissue) & np.isin(reg, (INTERSTITIAL, PERIVASCULAR))
            col = self._collagen(rgb, od, model) & tis
            tissue_px += np.bincount(reg[tis], minlength=n_codes)
            collagen_px += np.bincount(reg[col], minlength=n_codes)
            if nv:
                z = _upsample(zone_ids, f, y0, y1, x0, x1)
                zone_tissue += np.bincount(z[tis], minlength=nv + 1)
                zone_coll += np.bincount(z[col], minlength=nv + 1)
            if hook:
                hook(t, 0, not bool(tis.any()))

        # 4. metrics
        a = px * px / 1e6
        tis_i, tis_p = tissue_px[INTERSTITIAL], tissue_px[PERIVASCULAR]
        col_i, col_p = collagen_px[INTERSTITIAL], collagen_px[PERIVASCULAR]

        def pct(c: float, t: float) -> float:
            return 100.0 * c / t if t > 0 else float("nan")

        vessels = pd.DataFrame()
        if nv:
            com = ndi.center_of_mass(vessel_ids > 0, vessel_ids, np.arange(1, nv + 1))
            lumen_px = np.bincount(vessel_ids.ravel(), minlength=nv + 1)[1:]
            vessels = pd.DataFrame({
                "vessel_id": np.arange(1, nv + 1),
                "centroid_y_um": [c[0] * pxl for c in com], "centroid_x_um": [c[1] * pxl for c in com],
                "lumen_area_um2": lumen_px * pxl**2,
                "zone_tissue_um2": zone_tissue[1:] * px * px,
                "zone_collagen_um2": zone_coll[1:] * px * px,
            })
            vessels["perivascular_fibrosis_pct"] = 100 * vessels.zone_collagen_um2 / vessels.zone_tissue_um2.replace(0, np.nan)
            vessels["pvca_ratio"] = vessels.zone_collagen_um2 / vessels.lumen_area_um2
        lowa = pxl * pxl / 1e6
        summary: dict[str, Any] = {
            "pixel_size_um": px, "calibration_source": info.pixel_size.source,
            "tissue_area_mm2": float(tis_i + tis_p) * a,
            "collagen_area_mm2": float(col_i + col_p) * a,
            "fibrosis_pct": pct(col_i + col_p, tis_i + tis_p),
            "interstitial_area_mm2": float(tis_i) * a,
            "interstitial_collagen_mm2": float(col_i) * a,
            "interstitial_fibrosis_pct": pct(col_i, tis_i),
            "perivascular_area_mm2": float(tis_p) * a,
            "perivascular_collagen_mm2": float(col_p) * a,
            "perivascular_fibrosis_pct": pct(col_p, tis_p),
            "n_vessels": nv,
            "vessel_lumen_area_mm2": float((regions == VESSEL_LUMEN).sum()) * lowa,
            "large_lumen_area_mm2": float((regions == BIG_LUMEN).sum()) * lowa,
            "excluded_area_mm2": float((regions == EXCLUDED).sum()) * lowa,
            "mean_pvca_ratio": float(vessels.pvca_ratio.mean()) if nv else float("nan"),
            "collagen_method": p.collagen.method,
            "background_rgb": [round(float(v), 1) for v in bg],
            "tissue_od_threshold": t_tissue,
            "sirius_vector": [round(float(v), 4) for v in model["sirius_vector"]],
            "counter_vector": [round(float(v), 4) for v in model["counter_vector"]],
            "sirius_vector_shift_deg": model["sirius_vector_shift_deg"],
            "macenko_ok": model["macenko_ok"],
            "normalization_scale": model["scale"],
            "collagen_level_raw": model["collagen_level_raw"],
            "mask_downsample": f, "n_tiles": grid.n_tiles,
        }
        if "color_threshold" in model:
            summary["color_threshold"] = model["color_threshold"]
        region_table = pd.DataFrame({
            "region": [REGION_NAMES[c] for c in (INTERSTITIAL, PERIVASCULAR)],
            "tissue_area_mm2": [tis_i * a, tis_p * a],
            "collagen_area_mm2": [col_i * a, col_p * a],
            "fibrosis_pct": [pct(col_i, tis_i), pct(col_p, tis_p)],
        })
        qc = self._qc(img, info, regions, f, bg, t_tissue, model, out_dir, summary)
        tables = {"regions": region_table}
        if nv:
            tables["vessels"] = vessels
        return AnalysisResult(tables=tables, section_summary=summary, qc_images=qc,
                              parameters=p.model_dump(mode="json"), notes=notes)

    # ------------------------------------------------------------------ QC
    def _qc(self, img: da.Array, info: SeriesInfo, regions: np.ndarray, f: int, bg: np.ndarray,
            t_tissue: float, model: dict[str, Any], out_dir: Path, s: dict[str, Any]) -> list[Path]:
        p = self.params.qc
        h, w = img.shape[-2:]
        px = info.pixel_size.x_um
        out: list[Path] = []
        legend = [
            ("tissue outline", (40, 120, 255)),
            (f"collagen, interstitial ({s['interstitial_fibrosis_pct']:.2f}%)", (0, 230, 0)),
            (f"collagen, perivascular ({s['perivascular_fibrosis_pct']:.2f}%)", (255, 230, 0)),
            (f"perivascular zone ({s['n_vessels']} vessels)", (230, 0, 230)),
            ("lumen (vessel / ventricle), excluded", (0, 200, 220)),
            ("user-excluded", (60, 60, 60)),
            (f"total fibrosis {s['fibrosis_pct']:.2f}% of {s['tissue_area_mm2']:.3f} mm2", (255, 255, 255)),
        ]

        def render(y0: int, y1: int, x0: int, x1: int, step: int, name: str) -> None:
            rgb = np.moveaxis(np.asarray(img[:, y0:y1:step, x0:x1:step].compute()), 0, -1)
            od = to_od(rgb, bg)
            ys, xs = np.arange(y0, y1, step), np.arange(x0, x1, step)
            reg = regions[np.ix_(np.minimum(ys // f, regions.shape[0] - 1),
                                 np.minimum(xs // f, regions.shape[1] - 1))]
            tis = (od.sum(-1) > t_tissue) & np.isin(reg, (INTERSTITIAL, PERIVASCULAR))
            col = self._collagen(rgb, od, model) & tis
            gray = rgb.mean(-1, keepdims=True).repeat(3, -1) * 0.75
            ov = gray.copy()

            def tint(mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
                ov[mask] = (1 - alpha) * ov[mask] + alpha * np.asarray(color, np.float32)

            tint(reg == PERIVASCULAR, (230, 0, 230), 0.25)
            tint(np.isin(reg, (VESSEL_LUMEN, BIG_LUMEN)), (0, 200, 220), 0.45)
            tint(reg == EXCLUDED, (60, 60, 60), 0.7)
            ov[col & (reg == INTERSTITIAL)] = (0, 230, 0)
            ov[col & (reg == PERIVASCULAR)] = (255, 230, 0)
            ov[find_boundaries(np.isin(reg, (INTERSTITIAL, PERIVASCULAR)), mode="inner")] = (40, 120, 255)
            ov = draw_scale_bar(np.clip(ov, 0, 255).astype(np.uint8), px * step)
            panel = np.concatenate([rgb.astype(np.uint8), np.full((rgb.shape[0], 6, 3), 255, np.uint8), ov], 1)
            pil = Image.fromarray(panel)
            from PIL import ImageDraw

            d = ImageDraw.Draw(pil)
            x_off = rgb.shape[1] + 6
            d.rectangle([x_off, 0, x_off + 330, 8 + 13 * len(legend)], fill=(0, 0, 0))
            for i, (text, colr) in enumerate(legend):
                y = 4 + 13 * i
                d.rectangle([x_off + 4, y + 2, x_off + 13, y + 11], fill=colr)
                d.text((x_off + 18, y), text, fill=(255, 255, 255))
            out.append(save_png(np.asarray(pil), out_dir / name))

        step = max(1, math.ceil(max(h, w) / p.overview_max_px))
        render(0, h, 0, w, step, "qc_overview.png")
        c = min(p.crop_px, h, w)
        if step > 1:
            render((h - c) // 2, (h - c) // 2 + c, (w - c) // 2, (w - c) // 2 + c, 1, "qc_crop_fullres.png")
        return out


def build_reference(image: da.Array, info: SeriesInfo, sample: SampleRecord, out_dir: Path,
                    params: SiriusRedParams | None = None) -> dict[str, Any]:
    """Stain reference from a well-stained section: its stain vectors and raw collagen level.

    Other sections are then normalised to this section's collagen intensity
    (``normalization.reference: ref.yaml``).
    """
    p = (params or SiriusRedParams()).model_copy(deep=True)
    p.normalization.reference = None
    res = SiriusRedAnalyzer(p).analyze(image, info, sample, out_dir)
    s = res.section_summary
    if not np.isfinite(s["collagen_level_raw"]):
        raise PluginError("too few collagen pixels to build a stain reference from this section")
    return {"sirius_vector": s["sirius_vector"], "counter_vector": s["counter_vector"],
            "reference_level": round(float(s["collagen_level_raw"]), 4),
            "counterstain": p.stain.counterstain, "source": str(sample.file), "series": info.name,
            "macenko_ok": s["macenko_ok"]}
