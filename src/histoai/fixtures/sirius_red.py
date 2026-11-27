"""Synthetic picrosirius-red (PSR) brightfield heart sections with exact ground truth.

Each section (rendered by Beer-Lambert from stain concentration maps) contains

* glass background along one tissue edge,
* a ventricular lumen (large hole, no perivascular zone),
* myocardium (picric yellow, faint sirius background staining, per-myocyte texture),
* interstitial collagen: a patchy subset of the endomysial network (Voronoi edges around
  ~18 µm myocytes) plus a few thick perimysial strands,
* arterioles: lumen (some with red blood cells), yellow media, dense red adventitial collagen
  ring of irregular thickness,
* per-section "batch" shifts: rotated stain vectors, stain intensity scales, illumination tint,
* blur and sensor noise.

Ground truth: region map (0 glass, 1 ventricular lumen, 2 vessel lumen, 3 tissue), drawn
collagen mask, vessel table, and summary metrics with the same perivascular-zone definition
as the plugin (lumen dilated by ``perivascular_width_um``).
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
from skimage.draw import disk, line
from skimage.segmentation import find_boundaries

from histoai.core.color import STAIN_VECTORS, from_od, unit

GLASS, VENTRICLE, VESSEL_LUMEN, TISSUE = 0, 1, 2, 3


@dataclass(frozen=True)
class BatchShift:
    """Slide-to-slide staining/imaging variation."""

    sirius_rotation_deg: float = 0.0
    counter_rotation_deg: float = 0.0
    sirius_scale: float = 1.0
    counter_scale: float = 1.0
    illumination_rgb: tuple[float, float, float] = (245.0, 245.0, 242.0)

    @classmethod
    def random(cls, rng: np.random.Generator, strength: float = 1.0) -> BatchShift:
        return cls(
            sirius_rotation_deg=float(rng.uniform(-6, 6) * strength),
            counter_rotation_deg=float(rng.uniform(-6, 6) * strength),
            sirius_scale=float(1 + rng.uniform(-0.25, 0.25) * strength),
            counter_scale=float(1 + rng.uniform(-0.25, 0.25) * strength),
            illumination_rgb=tuple(float(v) for v in np.clip(
                245 + rng.uniform(-14, 8, 3) * strength, 200, 255)),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SiriusParams:
    height_px: int = 2048
    width_px: int = 2048
    pixel_size_um: float = 0.5
    counterstain: str = "picric"  # or "fast_green"
    myocyte_diameter_um: float = 18.0
    interstitial_edge_fraction: float = 0.18  # fraction of endomysial edges with collagen
    fiber_width_um: float = 1.4
    n_perimysial_strands: int = 3
    n_vessels: int = 5
    vessel_lumen_radius_um: tuple[float, float] = (10.0, 35.0)
    adventitia_thickness_um: tuple[float, float] = (8.0, 18.0)
    perivascular_width_um: float = 50.0
    include_ventricle: bool = True
    include_glass_edge: bool = True
    batch: BatchShift = field(default_factory=BatchShift)
    noise_sd: float = 2.5
    seed: int = 0


@dataclass
class SyntheticBrightfield:
    image: np.ndarray  # (Y, X, 3) uint8
    regions: np.ndarray  # (Y, X) uint8, codes above
    collagen: np.ndarray  # (Y, X) bool, drawn collagen inside tissue
    vessel_labels: np.ndarray  # (Y, X) int32, vessel lumen ids
    vessels: pd.DataFrame
    summary: dict[str, Any]
    params: SiriusParams


def _rotate(v: np.ndarray, deg: float, rng: np.random.Generator) -> np.ndarray:
    """Rotate unit vector v by ``deg`` around a random axis orthogonal to it."""
    if deg == 0:
        return unit(v)
    a = unit(np.cross(v, rng.normal(size=3)))
    t = np.radians(deg)
    return unit(v * np.cos(t) + np.cross(a, v) * np.sin(t) + a * (a @ v) * (1 - np.cos(t)))


def _smooth_noise(shape: tuple[int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    n = ndi.gaussian_filter(rng.normal(size=shape), sigma)
    return (n - n.mean()) / (n.std() + 1e-9)


def perivascular_zone(vessel_lumen: np.ndarray, tissue: np.ndarray, width_um: float,
                      pixel_um: float) -> np.ndarray:
    """Tissue within ``width_um`` of a vessel lumen (shared definition with the plugin)."""
    if not vessel_lumen.any():
        return np.zeros_like(tissue)
    dist = ndi.distance_transform_edt(~vessel_lumen) * pixel_um
    return (dist <= width_um) & tissue


def generate_sirius_section(p: SiriusParams = SiriusParams()) -> SyntheticBrightfield:  # noqa: B008
    rng = np.random.default_rng(p.seed)
    h, w, px = p.height_px, p.width_px, p.pixel_size_um
    um = 1 / px
    yy, xx = np.mgrid[0:h, 0:w]

    # --- tissue outline: glass on the right, wavy edge
    regions = np.full((h, w), TISSUE, np.uint8)
    if p.include_glass_edge:
        edge = 0.86 * w + 0.03 * w * np.sin(2 * np.pi * yy[:, 0] / (0.8 * h)) \
            + 6 * um * _smooth_noise((h, 1), 20, rng)[:, 0]
        regions[xx > edge[:, None]] = GLASS
    if p.include_ventricle:
        cy, cx, ry, rx = 0.3 * h, 0.3 * w, 0.19 * h, 0.22 * w
        ang = np.arctan2(yy - cy, xx - cx)
        rr = np.hypot((yy - cy) / ry, (xx - cx) / rx) * (1 + 0.06 * np.sin(5 * ang))
        regions[rr < 1] = VENTRICLE

    # --- vessels (placed in tissue, away from edges and each other)
    vessel_labels = np.zeros((h, w), np.int32)
    media = np.zeros((h, w), bool)
    adventitia = np.zeros((h, w), bool)
    rbc = np.zeros((h, w), bool)
    vrows = []
    placed: list[tuple[float, float, float]] = []
    tries = 0
    while len(placed) < p.n_vessels and tries < 500:
        tries += 1
        r_l = rng.uniform(*p.vessel_lumen_radius_um) * um
        t_m = 0.4 * r_l
        t_a = rng.uniform(*p.adventitia_thickness_um) * um
        outer = r_l + t_m + t_a * 1.4
        margin = outer + p.perivascular_width_um * um
        cy, cx = rng.uniform(margin, h - margin), rng.uniform(margin, w - margin)
        region_ok = (regions[max(0, int(cy - margin)):int(cy + margin),
                             max(0, int(cx - margin)):int(cx + margin)] == TISSUE).all()
        far = all(np.hypot(cy - y, cx - x) > outer + o + 2 * p.perivascular_width_um * um
                  for y, x, o in placed)
        if not (region_ok and far):
            continue
        placed.append((cy, cx, outer))
        vid = len(placed)
        ang = np.arctan2(yy - cy, xx - cx)
        rr = np.hypot(yy - cy, xx - cx)
        wob = 1 + 0.08 * np.sin(3 * ang + rng.uniform(0, 6))
        lumen = rr < r_l * wob
        med = (rr >= r_l * wob) & (rr < (r_l + t_m) * wob)
        ring_noise = 1 + 0.35 * np.sin(4 * ang + rng.uniform(0, 6)) + 0.15 * np.sin(9 * ang)
        adv = (rr >= (r_l + t_m) * wob) & (rr < (r_l + t_m) * wob + t_a * ring_noise)
        vessel_labels[lumen] = vid
        regions[lumen] = VESSEL_LUMEN
        media |= med
        adventitia |= adv
        if rng.random() < 0.5:  # red blood cells, covering 5-25% of the lumen
            n_rbc = int(rng.uniform(0.05, 0.25) * np.pi * (r_l * px) ** 2 / (np.pi * 3.5**2))
            for _ in range(max(1, n_rbc)):
                a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.6) * r_l
                rr_, cc_ = disk((cy + d * np.sin(a), cx + d * np.cos(a)), 3.5 * um, shape=(h, w))
                rbc[rr_, cc_] = True
        vrows.append({"vessel_id": vid, "centroid_y_um": cy * px, "centroid_x_um": cx * px,
                      "lumen_area_um2": float(lumen.sum()) * px * px})
    rbc &= regions == VESSEL_LUMEN
    tissue = regions == TISSUE

    # --- interstitial collagen: patchy subset of endomysial network + perimysial strands
    s = p.myocyte_diameter_um * um
    seeds = np.c_[rng.uniform(0, h, int(h * w / s**2 * 1.15)), rng.uniform(0, w, int(h * w / s**2 * 1.15))]
    seed_img = np.zeros((h, w), np.int32)
    seed_img[seeds[:, 0].astype(int), seeds[:, 1].astype(int)] = np.arange(1, len(seeds) + 1)
    _, (iy, ix) = ndi.distance_transform_edt(seed_img == 0, return_indices=True)
    cells = seed_img[iy, ix]
    edges = find_boundaries(cells, mode="inner")
    # choose edges per cell pair via a patchy probability field
    patch = 1 / (1 + np.exp(-1.6 * _smooth_noise((h, w), 60 * um / 2, rng)))
    pair_rand = rng.random(len(seeds) + 2)
    keep = pair_rand[cells] < p.interstitial_edge_fraction * 2 * patch
    collagen_int = edges & keep
    extra = int(round((p.fiber_width_um * um - 2) / 2))  # boundary lines are already 2 px wide
    if extra > 0:
        collagen_int = ndi.binary_dilation(collagen_int, iterations=extra)
    strands = np.zeros((h, w), bool)
    for _ in range(p.n_perimysial_strands):
        y0, x0 = rng.uniform(0, h), rng.uniform(0, w)
        th = rng.uniform(0, np.pi)
        pts = [(y0, x0)]
        for _ in range(40):
            th += rng.normal(0, 0.15)
            y0, x0 = y0 + 12 * um * np.sin(th), x0 + 12 * um * np.cos(th)
            pts.append((y0, x0))
        for (a, b), (c, d) in zip(pts[:-1], pts[1:], strict=True):
            rr_, cc_ = line(int(np.clip(a, 0, h - 1)), int(np.clip(b, 0, w - 1)),
                            int(np.clip(c, 0, h - 1)), int(np.clip(d, 0, w - 1)))
            strands[rr_, cc_] = True
    strands = ndi.binary_dilation(strands, iterations=int(1.8 * um))
    collagen = (collagen_int | strands | adventitia) & tissue

    # --- concentration maps
    cell_tex = rng.uniform(0.85, 1.15, len(seeds) + 2)[cells]
    c_counter = np.where(tissue, 0.55 * cell_tex * (1 + 0.08 * _smooth_noise((h, w), 40, rng)), 0.0)
    c_counter[media & tissue] = 0.85
    c_counter[rbc] = 0.9
    c_sirius = np.where(tissue, 0.04, 0.0)
    c_sirius[rbc] = 0.12
    dens = 1.0 + 0.25 * _smooth_noise((h, w), 4 * um, rng)
    c_sirius[collagen_int & tissue] = 1.05 * dens[collagen_int & tissue]
    c_sirius[strands & tissue] = 1.3 * dens[strands & tissue]
    c_sirius[adventitia & tissue] = 1.6 * dens[adventitia & tissue]
    c_counter[collagen] *= 0.4

    b = p.batch
    vs = _rotate(np.array(STAIN_VECTORS["sirius_red"]), b.sirius_rotation_deg, rng)
    vc = _rotate(np.array(STAIN_VECTORS[p.counterstain]), b.counter_rotation_deg, rng)
    od = (c_sirius * b.sirius_scale)[..., None] * vs + (c_counter * b.counter_scale)[..., None] * vc
    od = ndi.gaussian_filter(od, (0.5, 0.5, 0))
    rgb = from_od(od, np.array(b.illumination_rgb))
    rgb = rgb + rng.normal(0, p.noise_sd, rgb.shape)
    image = np.clip(np.round(rgb), 0, 255).astype(np.uint8)

    # --- ground truth summary
    vessel_lumen = regions == VESSEL_LUMEN
    pv = perivascular_zone(vessel_lumen, tissue, p.perivascular_width_um, px)
    inter = tissue & ~pv
    a = px * px / 1e6

    def pct(c: np.ndarray, t: np.ndarray) -> float:
        return float(100 * c.sum() / max(1, t.sum()))

    vessels = pd.DataFrame(vrows)
    if len(vessels):
        _, (vy, vx) = ndi.distance_transform_edt(~vessel_lumen, return_indices=True)
        nearest = vessel_labels[vy, vx]
        zone_id = np.where(pv, nearest, 0)
        vessels["zone_area_um2"] = [float((zone_id == v).sum()) * px * px for v in vessels.vessel_id]
        vessels["zone_collagen_um2"] = [float(((zone_id == v) & collagen).sum()) * px * px
                                        for v in vessels.vessel_id]
        vessels["perivascular_fibrosis_pct"] = 100 * vessels.zone_collagen_um2 / vessels.zone_area_um2
        vessels["pvca_ratio"] = vessels.zone_collagen_um2 / vessels.lumen_area_um2
    summary = {
        "pixel_size_um": px,
        "tissue_area_mm2": float(tissue.sum()) * a,
        "collagen_area_mm2": float(collagen.sum()) * a,
        "fibrosis_pct": pct(collagen, tissue),
        "interstitial_area_mm2": float(inter.sum()) * a,
        "interstitial_collagen_mm2": float((collagen & inter).sum()) * a,
        "interstitial_fibrosis_pct": pct(collagen & inter, inter),
        "perivascular_area_mm2": float(pv.sum()) * a,
        "perivascular_collagen_mm2": float((collagen & pv).sum()) * a,
        "perivascular_fibrosis_pct": pct(collagen & pv, pv),
        "n_vessels": int(len(vessels)),
        "ventricle_lumen_area_mm2": float((regions == VENTRICLE).sum()) * a,
        "vessel_lumen_area_mm2": float(vessel_lumen.sum()) * a,
        "perivascular_width_um": p.perivascular_width_um,
        "batch": asdict(b),
    }
    return SyntheticBrightfield(image, regions, collagen, vessel_labels, vessels, summary, p)


# ---------------------------------------------------------------------------- fixture sets
GROUP_EFFECTS: dict[tuple[str, str], dict[str, float]] = {
    ("WT", "Chow"): {"interstitial": 1.0, "adventitia": 1.0},
    ("WT", "HFpEF"): {"interstitial": 1.9, "adventitia": 1.5},  # interstitial + perivascular fibrosis
}


def write_rgb_ome_tiff(path: Path, sections: list[tuple[str, np.ndarray]], pixel_size_um: float) -> None:
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tif:
        for name, img in sections:
            tif.write(img, tile=(256, 256), compression="zlib", photometric="rgb",
                      metadata={"axes": "YXS", "Name": name,
                                "PhysicalSizeX": pixel_size_um, "PhysicalSizeXUnit": "µm",
                                "PhysicalSizeY": pixel_size_um, "PhysicalSizeYUnit": "µm"})


def write_sirius_fixture_set(
    out_dir: Path,
    *,
    animals_per_group: int = 3,
    sections_per_animal: int = 2,
    base: SiriusParams = SiriusParams(),  # noqa: B008
    batch_strength: float = 1.0,
    seed: int = 0,
) -> Path:
    """Synthetic PSR study: one RGB OME-TIFF per animal (one series per section), sample sheet,
    ground truth. Each animal's slide gets its own batch shift; returns the sheet path."""
    out_dir = Path(out_dir)
    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    k = 0
    for (genotype, condition), eff in GROUP_EFFECTS.items():
        for a in range(animals_per_group):
            animal = f"{genotype}-{condition}-{a + 1:02d}"
            batch = BatchShift.random(rng, batch_strength)  # one slide per animal
            animal_factor = float(rng.normal(1.0, 0.08))
            sections = []
            for s in range(sections_per_animal):
                k += 1
                lo, hi = base.adventitia_thickness_um
                sp = replace(
                    base, batch=batch, seed=seed * 1000 + 500 + k,
                    interstitial_edge_fraction=base.interstitial_edge_fraction * eff["interstitial"]
                    * animal_factor,
                    adventitia_thickness_um=(lo * eff["adventitia"], hi * eff["adventitia"]),
                )
                sec = generate_sirius_section(sp)
                name = f"Section {s + 1}"
                sections.append((name, sec.image))
                stem = f"{animal}_S{s + 1}"
                tifffile.imwrite(gt_dir / f"{stem}_regions.tif", sec.regions, compression="zlib")
                tifffile.imwrite(gt_dir / f"{stem}_collagen.tif", sec.collagen.astype(np.uint8),
                                 compression="zlib")
                sec.vessels.to_csv(gt_dir / f"{stem}_vessels.csv", index=False)
                (gt_dir / f"{stem}.json").write_text(json.dumps(
                    {"summary": sec.summary, "params": asdict(sp)}, indent=1, default=str))
                rows.append({"animal_id": animal, "genotype": genotype, "condition": condition,
                             "organ": "heart", "stain": "sirius_red", "section_id": f"S{s + 1}",
                             "file": f"{animal}_heart_sirius_red.ome.tif", "series": name})
            write_rgb_ome_tiff(out_dir / f"{animal}_heart_sirius_red.ome.tif", sections, base.pixel_size_um)
    sheet = out_dir / "sample_sheet.csv"
    pd.DataFrame(rows).to_csv(sheet, index=False)
    return sheet
