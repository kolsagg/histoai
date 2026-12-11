"""Synthetic WGA / IB4 (/ DAPI) mouse heart sections with exact ground truth.

Each section contains

* a **cross-sectional** region: polygonal cardiomyocyte profiles (jittered hexagonal
  Voronoi, mean spacing ``cm_diameter_um``), the region where CSA and capillary:CM ratio are
  measured;
* a **longitudinal** region: elongated myocytes (anisotropic Voronoi, ``fiber_length_um`` x
  ``fiber_width_um``) that geometric filters must reject;
* WGA membranes (+ bright ECM ring around one arteriole, + small bright debris);
* IB4 capillary puncta at myocyte junctions (exact count = ratio x cross-sectional cells),
  streak-like capillaries in the longitudinal region, arteriole endothelium;
* optional DAPI: myocyte nuclei (round / elongated) and interstitial nuclei near capillaries;
* blur, vignetting, Poisson + read noise, 12- or 16-bit range.

Ground truth: label image of myocyte interiors, per-cell table (µm units), capillary centres
and section summary. Everything is deterministic for a given seed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, cKDTree
from skimage.draw import disk, ellipse, line
from skimage.measure import regionprops_table
from skimage.morphology import disk as disk_fp
from skimage.segmentation import find_boundaries, relabel_sequential

CHANNELS_TARGET = ("WGA-AF488", "IB4-AF647", "DAPI")
CHANNELS_LUT = ("Green", "Red", "Gray")  # how LAS X often names channels


@dataclass(frozen=True)
class SectionParams:
    height_px: int = 2048
    width_px: int = 2048
    pixel_size_um: float = 0.5
    cm_diameter_um: float = 18.0
    longitudinal_fraction: float = 0.35
    fiber_length_um: float = 90.0
    fiber_width_um: float = 16.0
    capillary_to_cm_ratio: float = 1.1
    capillary_diameter_um: float = 5.0
    membrane_um: float = 1.2
    nucleus_fraction: float = 0.4
    include_dapi: bool = True
    include_vessel: bool = True
    fibrosis_patches: int = 0  # interstitial ECM patches (bright WGA, no myocytes) in the cross region
    fibrosis_patch_um: float = 25.0  # patch radius
    n_debris: int = 12
    bit_depth: int = 16
    noise: bool = True
    seed: int = 0


@dataclass
class SyntheticSection:
    image: np.ndarray  # (C, Y, X) uint16
    channel_names: list[str]
    labels: np.ndarray  # (Y, X) int32 myocyte interiors, 0 = background
    longitudinal_mask: np.ndarray  # (Y, X) bool
    cells: pd.DataFrame
    capillaries_um: np.ndarray  # (N, 2) y, x in µm (cross-sectional region only)
    summary: dict[str, Any]
    params: SectionParams = field(default_factory=SectionParams)


def _hex_seeds(h: int, w: int, spacing: float, jitter: float, rng: np.random.Generator,
               ) -> np.ndarray:
    dy = spacing * np.sqrt(3) / 2
    pts = []
    for r, y in enumerate(np.arange(-spacing, h + spacing, dy)):
        off = spacing / 2 if r % 2 else 0.0
        for x in np.arange(-spacing + off, w + spacing, spacing):
            pts.append((y, x))
    p = np.asarray(pts) + rng.normal(0, jitter * spacing, (len(pts), 2))
    return p


def _voronoi(h: int, w: int, seeds: np.ndarray) -> np.ndarray:
    seed_img = np.zeros((h, w), np.int32)
    yi, xi = np.round(seeds).astype(int).T
    ok = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
    seed_img[yi[ok], xi[ok]] = np.arange(1, ok.sum() + 1)
    _, (iy, ix) = ndi.distance_transform_edt(seed_img == 0, return_indices=True)
    return seed_img[iy, ix]


def generate_wga_ib4_section(p: SectionParams = SectionParams()) -> SyntheticSection:  # noqa: B008
    rng = np.random.default_rng(p.seed)
    h, w, px = p.height_px, p.width_px, p.pixel_size_um
    um = 1.0 / px  # px per µm
    yy, xx = np.mgrid[0:h, 0:w]

    # --- regions: longitudinal on the left, wavy boundary
    boundary = w * p.longitudinal_fraction + 0.04 * w * np.sin(2 * np.pi * yy[:, 0] / (0.7 * h))
    long_mask = xx < boundary[:, None]

    # --- cross-sectional myocytes
    cross_seeds = _hex_seeds(h, w, p.cm_diameter_um * um, 0.18, rng)
    lab_cross = _voronoi(h, w, cross_seeds)

    # --- longitudinal myocytes: hex Voronoi in a space compressed along x
    a = p.fiber_width_um / p.fiber_length_um
    wl = int(np.ceil(w * a)) + 1
    long_seeds = _hex_seeds(h, wl, p.fiber_width_um * um, 0.12, rng)
    lab_long_small = _voronoi(h, wl, long_seeds)
    lab_long = lab_long_small[:, np.minimum((np.arange(w) * a).astype(int), wl - 1)]

    labels = np.where(long_mask, lab_long + lab_cross.max() + 1, lab_cross)
    # split pieces of the same id that ended up disconnected (region boundary cuts)
    labels, _, _ = relabel_sequential(labels)
    pieces = np.zeros_like(labels)
    nxt = 1
    for sl_id, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        sub, n = ndi.label(labels[sl] == sl_id)
        m = sub > 0
        pieces[sl][m] = sub[m] + nxt - 1
        nxt += n

    labels = pieces

    # --- arteriole
    vessel_wall = np.zeros((h, w), bool)
    vessel_lumen = np.zeros((h, w), bool)
    vessel_excl = np.zeros((h, w), bool)
    if p.include_vessel:
        r_l, r_w = 20 * um, 32 * um
        cross_x0 = int(np.max(boundary)) + r_w + 8 * um
        if cross_x0 < w - r_w - 8 * um:
            cy = rng.uniform(r_w + 8 * um, h - r_w - 8 * um)
            cx = rng.uniform(cross_x0, w - r_w - 8 * um)
            rr = np.hypot(yy - cy, xx - cx)
            vessel_lumen = rr < r_l
            vessel_wall = (rr >= r_l) & (rr < r_w)
            vessel_excl = rr < r_w + 4 * um
            labels[vessel_excl] = 0

    # --- interstitial fibrosis patches: myocytes replaced by WGA-bright ECM
    ecm_patch = np.zeros((h, w), bool)
    if p.fibrosis_patches:
        rp = p.fibrosis_patch_um * um
        x_lo = int(np.max(boundary)) + rp + 4 * um
        far = ~ndi.binary_dilation(vessel_excl, iterations=int(rp + 8 * um)) if vessel_excl.any() else np.ones((h, w), bool)
        for _ in range(p.fibrosis_patches):
            for _try in range(50):
                cy, cx = rng.uniform(rp, h - rp), rng.uniform(min(x_lo, w - rp - 1), w - rp)
                if far[int(cy), int(cx)] and not ecm_patch[int(cy), int(cx)]:
                    break
            ecm_patch |= np.hypot(yy - cy, xx - cx) < rp
        labels[ecm_patch] = 0

    # --- membranes and myocyte interiors (ground truth)
    r_mem = max(1, int(round(p.membrane_um * um / 2)))
    membrane = ndi.binary_dilation(find_boundaries(labels, mode="thick"), disk_fp(r_mem))
    membrane |= ndi.binary_dilation(vessel_excl, disk_fp(r_mem)) & ~vessel_excl
    membrane &= ~ecm_patch
    gt = np.where(membrane | vessel_excl | ecm_patch, 0, labels).astype(np.int32)
    gt, _, _ = relabel_sequential(gt)
    min_px = int(20 / px**2)  # drop slivers < 20 µm²
    sizes = np.bincount(gt.ravel())
    gt[sizes[gt] < min_px] = 0
    gt, _, _ = relabel_sequential(gt)

    props = pd.DataFrame(regionprops_table(
        gt, properties=("label", "area", "centroid", "eccentricity",
                        "axis_major_length", "axis_minor_length", "orientation", "bbox"),
    ))
    cy_px = props["centroid-0"].to_numpy()
    cx_px = props["centroid-1"].to_numpy()
    region = np.where(long_mask[cy_px.astype(int), cx_px.astype(int)], "longitudinal", "cross")
    touches = ((props["bbox-0"] == 0) | (props["bbox-1"] == 0) |
               (props["bbox-2"] == h) | (props["bbox-3"] == w)).to_numpy()
    cells = pd.DataFrame({
        "label": props["label"].astype(int),
        "region": region,
        "area_um2": props["area"] * px * px,
        "major_axis_um": props["axis_major_length"] * px,
        "minor_axis_um": props["axis_minor_length"] * px,
        "eccentricity": props["eccentricity"],
        "orientation_rad": props["orientation"],
        "centroid_y_um": cy_px * px,
        "centroid_x_um": cx_px * px,
        "touches_border": touches,
    })

    # --- WGA channel
    per_cell = rng.uniform(0.8, 1.2, gt.max() + 1)
    wga = np.full((h, w), 350.0)
    wga += np.where(gt > 0, 700.0 * per_cell[gt], 0.0)
    wga[membrane] = 9000.0 * rng.uniform(0.7, 1.3)
    texture = ndi.gaussian_filter(rng.normal(0, 1, (h, w)), 3 * um)
    wga[vessel_wall] = 14000.0 * (1 + 0.6 * texture[vessel_wall] / (texture.std() + 1e-9))
    wga[vessel_lumen] = 250.0
    if ecm_patch.any():
        wga[ecm_patch] = 9000.0 * (1 + 0.3 * texture[ecm_patch] / (texture.std() + 1e-9))
    debris_um = []
    for _ in range(p.n_debris):
        r = rng.uniform(1.0, 2.0) * um
        y0, x0 = rng.uniform(r, h - r), rng.uniform(r, w - r)
        rr, cc = disk((y0, x0), r, shape=(h, w))
        wga[rr, cc] = 16000.0
        debris_um.append((y0 * px, x0 * px))

    # --- IB4 channel
    ib4 = np.full((h, w), 250.0)
    cross_ids = cells.loc[cells.region == "cross", "label"].to_numpy()
    in_img = ((cross_seeds[:, 0] > -p.cm_diameter_um * um) & (cross_seeds[:, 0] < h + 20 * um) &
              (cross_seeds[:, 1] > -20 * um) & (cross_seeds[:, 1] < w + 20 * um))
    tri = Delaunay(cross_seeds[in_img])
    cc_all = []
    for simplex in tri.simplices:
        pa, pb, pc = tri.points[simplex]
        d = 2 * (pa[0] * (pb[1] - pc[1]) + pb[0] * (pc[1] - pa[1]) + pc[0] * (pa[1] - pb[1]))
        if abs(d) < 1e-9:
            continue
        ux = ((pa @ pa) * (pb[1] - pc[1]) + (pb @ pb) * (pc[1] - pa[1]) + (pc @ pc) * (pa[1] - pb[1])) / d
        uy = ((pa @ pa) * (pc[0] - pb[0]) + (pb @ pb) * (pa[0] - pc[0]) + (pc @ pc) * (pb[0] - pa[0])) / d
        cc_all.append((ux, uy))  # (y, x) because points are (y, x)
    cc_all = np.asarray(cc_all)
    cap_r = p.capillary_diameter_um * um / 2
    m = cap_r + 1
    ok = ((cc_all[:, 0] > m) & (cc_all[:, 0] < h - m) & (cc_all[:, 1] > m) & (cc_all[:, 1] < w - m))
    cand = cc_all[ok]
    ci, cj = cand[:, 0].astype(int), cand[:, 1].astype(int)
    cand = cand[~long_mask[ci, cj] & ~ndi.binary_dilation(vessel_excl, iterations=int(4 * um))[ci, cj]]
    # capillaries must be physically resolvable: near-cocircular seeds give almost coincident
    # circumcentres, keep only one of any pair closer than 1.3 capillary diameters
    cand = cand[rng.permutation(len(cand))]
    keep: list[int] = []
    tree = cKDTree(cand)
    taken = np.zeros(len(cand), bool)
    for i in range(len(cand)):
        if taken[i]:
            continue
        keep.append(i)
        taken[tree.query_ball_point(cand[i], 1.3 * 2 * cap_r)] = True
    cand = cand[keep]
    n_caps = min(len(cand), int(round(p.capillary_to_cm_ratio * len(cross_ids))))
    caps = cand[rng.choice(len(cand), n_caps, replace=False)] if n_caps else np.empty((0, 2))
    for y0, x0 in caps:
        rr, cc = disk((y0, x0), cap_r * rng.uniform(0.8, 1.2), shape=(h, w))
        ib4[rr, cc] = 7000.0 * rng.uniform(0.6, 1.4)
        rr, cc = disk((y0, x0), cap_r * 0.35, shape=(h, w))
        ib4[rr, cc] *= 0.6  # lumen slightly dimmer
    # longitudinal capillaries: streaks parallel to fibres
    row_dy = p.fiber_width_um * um * np.sqrt(3) / 2
    for y_row in np.arange(row_dy / 2, h, row_dy):
        x = 0.0
        while x < np.max(boundary):
            length = rng.uniform(40, 150) * um
            y0 = y_row + rng.normal(0, 1.0 * um)
            x1 = min(x + length, w - 1)
            rr, cc = line(int(np.clip(y0, 0, h - 1)), int(x), int(np.clip(y0, 0, h - 1)), int(x1))
            keep = long_mask[rr, cc]
            streak = np.zeros((h, w), bool)
            streak[rr[keep], cc[keep]] = True
            ib4[ndi.binary_dilation(streak, iterations=max(1, int(1.5 * um)))] = 6000.0
            x = x1 + rng.uniform(10, 40) * um
    if p.include_vessel and vessel_lumen.any():
        endo = ndi.binary_dilation(vessel_lumen, iterations=max(1, int(1.5 * um))) & ~vessel_lumen
        ib4[endo] = 5000.0
    ib4 += 0.02 * wga  # spectral bleed-through

    # --- DAPI channel
    dapi = np.full((h, w), 200.0)
    has_nucleus = rng.random(len(cells)) < p.nucleus_fraction
    for has, row in zip(has_nucleus, cells.itertuples(), strict=True):
        if not has:
            continue
        y0, x0 = row.centroid_y_um * um, row.centroid_x_um * um
        if row.region == "cross":
            r1, r2, rot = 3.0 * um, 2.5 * um, rng.uniform(0, np.pi)
        else:
            r1, r2, rot = 2.0 * um, 6.0 * um, 0.0  # long axis along x (fibre axis)
        rr, cc = ellipse(y0, x0, r1, r2, shape=(h, w), rotation=rot)
        dapi[rr, cc] = 10000.0 * rng.uniform(0.7, 1.3)
    for y0, x0 in caps[rng.random(len(caps)) < 0.3]:
        ang = rng.uniform(0, 2 * np.pi)
        rr, cc = ellipse(y0 + 3 * um * np.sin(ang), x0 + 3 * um * np.cos(ang), 1.5 * um, 3 * um,
                         shape=(h, w), rotation=ang)
        dapi[rr, cc] = 9000.0
    cells["has_nucleus"] = has_nucleus

    # --- optics + noise
    vign = 1 - 0.15 * (((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2) / 2
    max_val = 2**p.bit_depth - 1
    scale = max_val / 65535.0
    chans = [wga, ib4] + ([dapi] if p.include_dapi else [])
    out = []
    for c in chans:
        c = ndi.gaussian_filter(c, 0.45 * um) * vign * scale
        if p.noise:
            c = rng.poisson(np.clip(c, 0, None) / 4.0) * 4.0 + rng.normal(0, 20 * scale, c.shape)
        out.append(np.clip(np.round(c), 0, max_val).astype(np.uint16))
    image = np.stack(out)

    # --- summary (what Phase 2 must recover)
    cross = cells[cells.region == "cross"]
    cross_complete = cross[~cross.touches_border]
    cross_area_mm2 = float((~long_mask & ~vessel_excl).sum()) * px * px / 1e6
    summary = {
        "pixel_size_um": px,
        "shape_yx": [h, w],
        "n_cells_total": int(len(cells)),
        "n_cells_cross": int(len(cross)),
        "n_cells_cross_complete": int(len(cross_complete)),
        "n_cells_longitudinal": int((cells.region == "longitudinal").sum()),
        "mean_csa_um2_cross_complete": float(cross_complete.area_um2.mean()),
        "median_csa_um2_cross_complete": float(cross_complete.area_um2.median()),
        "n_capillaries_cross": int(len(caps)),
        "capillary_to_cm_ratio_cross": float(len(caps) / max(1, len(cross))),
        "capillary_density_per_mm2_cross": float(len(caps) / cross_area_mm2),
        "cross_region_area_mm2": cross_area_mm2,
        "longitudinal_region_area_mm2": float(long_mask.sum()) * px * px / 1e6,
        "n_debris": p.n_debris,
        "debris_um": debris_um,
        "has_vessel": bool(vessel_wall.any()),
        # extracellular WGA ground truth: vessel wall + ECM patches, % of tissue (all but lumen)
        "wga_ecm_pct": float(100.0 * (vessel_wall | ecm_patch).sum() / max(1, (~vessel_lumen).sum())),
        "fibrosis_patch_area_mm2": float(ecm_patch.sum()) * px * px / 1e6,
    }
    names = list(CHANNELS_TARGET[: len(chans)])
    return SyntheticSection(image, names, gt, long_mask, cells, caps * px, summary, p)


# ---------------------------------------------------------------------------- fixture sets
GROUP_EFFECTS: dict[tuple[str, str], dict[str, float]] = {
    ("WT", "Chow"): {"cm_scale": 1.0, "cap_scale": 1.0},
    ("WT", "HFpEF"): {"cm_scale": 1.15, "cap_scale": 0.85},  # hypertrophy + rarefaction
}


def write_ome_tiff(path: Path, sections: list[tuple[str, np.ndarray]], channel_names: list[str],
                   pixel_size_um: float, bit_depth: int = 16) -> None:
    """Multi-series OME-TIFF (one series per section), tiled + compressed."""
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tif:
        for name, img in sections:
            tif.write(
                img, tile=(256, 256), compression="zlib", photometric="minisblack",
                metadata={
                    "axes": "CYX", "Name": name,
                    "PhysicalSizeX": pixel_size_um, "PhysicalSizeXUnit": "µm",
                    "PhysicalSizeY": pixel_size_um, "PhysicalSizeYUnit": "µm",
                    "SignificantBits": bit_depth,
                    "Channel": {"Name": channel_names},
                },
            )


def write_fixture_set(
    out_dir: Path,
    *,
    animals_per_group: int = 3,
    sections_per_animal: int = 2,
    base: SectionParams = SectionParams(),  # noqa: B008
    channel_naming: str = "target",
    seed: int = 0,
) -> Path:
    """Write a small synthetic study: OME-TIFF per animal + sample sheet + ground truth.

    Animal-level biological variation (per-animal size factor) is larger than section-level
    variation, so treating sections as independent would visibly inflate n.
    Returns the sample sheet path.
    """
    out_dir = Path(out_dir)
    (out_dir / "ground_truth").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    names_style = CHANNELS_TARGET if channel_naming == "target" else CHANNELS_LUT
    rows: list[dict[str, Any]] = []
    all_cells = []
    k = 0
    for (genotype, condition), eff in GROUP_EFFECTS.items():
        for a in range(animals_per_group):
            animal = f"{genotype}-{condition}-{a + 1:02d}"
            animal_factor = float(rng.normal(1.0, 0.04))
            sections = []
            for s in range(sections_per_animal):
                k += 1
                sp = replace(
                    base,
                    cm_diameter_um=base.cm_diameter_um * eff["cm_scale"] * animal_factor
                    * float(rng.normal(1.0, 0.01)),
                    capillary_to_cm_ratio=base.capillary_to_cm_ratio * eff["cap_scale"],
                    seed=seed * 1000 + k,
                )
                sec = generate_wga_ib4_section(sp)
                sec_name = f"Section {s + 1}"
                sections.append((sec_name, sec.image))
                stem = f"{animal}_S{s + 1}"
                tifffile.imwrite(out_dir / "ground_truth" / f"{stem}_labels.tif", sec.labels,
                                 compression="zlib")
                (out_dir / "ground_truth" / f"{stem}.json").write_text(json.dumps(
                    {"summary": sec.summary, "params": asdict(sp),
                     "capillaries_um": sec.capillaries_um.round(3).tolist()}, indent=1))
                all_cells.append(sec.cells.assign(animal_id=animal, section_id=f"S{s + 1}"))
                channel_names = list(names_style[: sec.image.shape[0]])
                rows.append({
                    "animal_id": animal, "genotype": genotype, "condition": condition,
                    "organ": "heart", "stain": "wga_ib4", "section_id": f"S{s + 1}",
                    "file": f"{animal}_heart_wga_ib4.ome.tif", "series": sec_name,
                    "channel_order": ",".join(["WGA", "IB4", "DAPI"][: sec.image.shape[0]]),
                })
            write_ome_tiff(out_dir / f"{animal}_heart_wga_ib4.ome.tif", sections,
                           channel_names, base.pixel_size_um, base.bit_depth)
    pd.concat(all_cells).to_csv(out_dir / "ground_truth" / "cells.csv", index=False)
    sheet = out_dir / "sample_sheet.csv"
    pd.DataFrame(rows).to_csv(sheet, index=False)
    return sheet
