"""Synthetic quadriceps (laminin IF) and adipose (H&E brightfield) sections with ground truth.

Both are polygonal cell mosaics outlined by a membrane signal:

* **Quad / laminin**: myofibers (mouse quad CSA ~1,500-2,500 µm²) with a bright laminin
  basement membrane, a few interstitial gaps, peripheral myonuclei (DAPI), vignetting and
  Poisson noise. 16-bit, channels ``Laminin``, ``DAPI``.
* **Adipose / H&E**: unilocular adipocytes (white interiors, thin pink membranes), scattered
  stromal nuclei, glass at one edge. 8-bit RGB.

Ground truth = interior labels and a summary over cells that do not touch the image edge.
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
from skimage.draw import disk
from skimage.segmentation import find_boundaries, relabel_sequential

from histoai.fixtures.sirius_red import write_rgb_ome_tiff
from histoai.fixtures.wga_ib4 import _hex_seeds, _voronoi, write_ome_tiff


@dataclass(frozen=True)
class MosaicParams:
    kind: str = "quad"  # quad | adipose
    height_px: int = 1024
    width_px: int = 1024
    pixel_size_um: float = 1.0
    cell_diameter_um: float = 45.0  # quad fiber ~45 µm (CSA ~1,600 µm²); adipocyte ~60 µm
    jitter: float = 0.22
    membrane_um: float = 2.0
    size_cv: float = 0.0  # extra lognormal size variation (adipocytes are heterogeneous)
    glass_edge: bool = False
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


QUAD = MosaicParams()
ADIPOSE = MosaicParams(kind="adipose", cell_diameter_um=60.0, membrane_um=2.0, jitter=0.25, size_cv=0.25,
                       glass_edge=True)


@dataclass
class SyntheticMosaic:
    image: np.ndarray  # quad: (2, Y, X) uint16; adipose: (Y, X, 3) uint8
    labels: np.ndarray  # (Y, X) int32 interiors
    summary: dict[str, Any]
    params: MosaicParams


def _weighted_voronoi(h: int, w: int, seeds: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Additively weighted Voronoi (bigger weight -> bigger cell), via a coarse power diagram."""
    if np.allclose(weights, 0):
        return _voronoi(h, w, seeds)
    from scipy.spatial import cKDTree

    tree = cKDTree(seeds)
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.c_[yy.ravel(), xx.ravel()]
    d, idx = tree.query(pts, k=min(8, len(seeds)))
    score = d - weights[idx]
    best = idx[np.arange(len(pts)), np.argmin(score, axis=1)]
    return (best + 1).reshape(h, w).astype(np.int32)


def generate_mosaic(p: MosaicParams = QUAD) -> SyntheticMosaic:
    rng = np.random.default_rng(p.seed)
    h, w, px = p.height_px, p.width_px, p.pixel_size_um
    spacing = p.cell_diameter_um / px
    seeds = _hex_seeds(h, w, spacing, p.jitter, rng)
    weights = rng.normal(0, p.size_cv, len(seeds)) * spacing / 2 if p.size_cv else np.zeros(len(seeds))
    cells = _weighted_voronoi(h, w, seeds, weights)
    # power-diagram cells can be disconnected: keep the largest piece, give the rest to neighbours
    cells, _, _ = relabel_sequential(cells)
    r_mem = max(1, int(round(p.membrane_um / px / 2)))
    membrane = ndi.binary_dilation(find_boundaries(cells, mode="thick"), iterations=r_mem - 1) \
        if r_mem > 1 else find_boundaries(cells, mode="thick")
    tissue = np.ones((h, w), bool)
    if p.glass_edge:
        edge = 0.88 * w + 0.03 * w * np.sin(2 * np.pi * np.arange(h) / (0.7 * h))
        tissue = np.arange(w)[None, :] < edge[:, None]
    interior = ~membrane & tissue
    lab, _ = ndi.label(interior)
    sizes = np.bincount(lab.ravel())
    small = sizes < 0.15 * (spacing**2)
    small[0] = False
    lab[small[lab]] = 0
    lab = relabel_sequential(lab)[0].astype(np.int32)
    membrane = (lab == 0) & tissue

    img = _render_quad(lab, membrane, px, rng) if p.kind == "quad" else _render_adipose(lab, membrane, tissue, px, rng)

    # ground truth over cells not touching the image edge
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    areas = np.bincount(lab.ravel())[1:] * px * px
    keep = np.setdiff1d(np.arange(1, lab.max() + 1), border)
    a = areas[keep - 1]
    summary = {"n_cells": int(len(keep)), "area_um2_mean": float(a.mean()), "area_um2_median": float(np.median(a)),
               "area_um2_sd": float(a.std(ddof=1)), "cell_diameter_um": p.cell_diameter_um,
               "tissue_area_mm2": float(tissue.sum()) * px * px / 1e6}
    return SyntheticMosaic(img, lab, summary, p)


def _render_quad(lab: np.ndarray, membrane: np.ndarray, px: float, rng: np.random.Generator) -> np.ndarray:
    h, w = lab.shape
    lam = np.where(membrane, 2600.0, 300.0)
    lam *= 1 + 0.25 * ndi.gaussian_filter(rng.normal(0, 1, (h, w)), 25 / px) * 5
    fiber_tex = rng.uniform(0.8, 1.2, lab.max() + 1)[lab]
    lam = np.where(membrane, lam, lam * fiber_tex)
    lam = ndi.gaussian_filter(lam, 0.6 / px)
    dapi = np.full((h, w), 150.0)
    # peripheral myonuclei: one or two per fiber, just inside the membrane
    dist = ndi.distance_transform_edt(~membrane)
    for _ in range(int(lab.max() * 1.3)):
        y, x = rng.integers(0, h), rng.integers(0, w)
        if lab[y, x] and 1.5 / px < dist[y, x] < 4 / px:
            rr, cc = disk((y, x), 2.5 / px, shape=(h, w))
            dapi[rr, cc] = 2200
    dapi = ndi.gaussian_filter(dapi, 0.7 / px)
    yy, xx = np.mgrid[0:h, 0:w]
    vign = 1 - 0.25 * (((yy - h / 2) / h) ** 2 + ((xx - w / 2) / w) ** 2) * 4
    img = np.stack([lam, dapi]) * vign
    img = rng.poisson(np.clip(img, 0, None)).astype(np.float64)
    return np.clip(img, 0, 4095).astype(np.uint16)


def _render_adipose(lab: np.ndarray, membrane: np.ndarray, tissue: np.ndarray, px: float,
                    rng: np.random.Generator) -> np.ndarray:
    h, w = lab.shape
    bg = np.array([244.0, 242.0, 246.0])
    od_eosin = np.array([0.05, 0.75, 0.35])
    od_hema = np.array([0.65, 0.70, 0.29])
    c_e = np.where(membrane & tissue, 0.9, 0.0)
    c_h = np.zeros((h, w))
    # stromal nuclei on the membranes
    ys, xs = np.nonzero(membrane & tissue)
    for i in rng.choice(len(ys), size=max(1, int(lab.max() * 0.25)), replace=False):
        rr, cc = disk((ys[i], xs[i]), 3.0 / px, shape=(h, w))
        c_h[rr, cc] = 1.0
    c_e = ndi.gaussian_filter(c_e, 0.6 / px)
    c_h = ndi.gaussian_filter(c_h, 0.6 / px)
    od = c_e[..., None] * od_eosin + c_h[..., None] * od_hema + 0.015 * tissue[..., None]
    rgb = bg * 10 ** (-od) + rng.normal(0, 2.5, (h, w, 3))
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def write_mosaic(path_img: Path, gt_dir: Path, stem: str, sections: list[tuple[str, SyntheticMosaic]]) -> None:
    gt_dir.mkdir(parents=True, exist_ok=True)
    kind = sections[0][1].params.kind
    px = sections[0][1].params.pixel_size_um
    for name, sec in sections:
        s = f"{stem}_S{name.split()[-1]}"
        tifffile.imwrite(gt_dir / f"{s}_labels.tif", sec.labels, compression="zlib")
        (gt_dir / f"{s}.json").write_text(json.dumps({"summary": sec.summary, "params": asdict(sec.params)},
                                                     indent=1, default=str))
    if kind == "quad":
        write_ome_tiff(path_img, [(n, s.image) for n, s in sections], ["Laminin", "DAPI"], px, 12)
    else:
        write_rgb_ome_tiff(path_img, [(n, s.image) for n, s in sections], px)


GROUP_EFFECTS = {("WT", "Chow"): 1.0, ("WT", "HFpEF"): 0.9}  # quad atrophy / adipocyte factor below


def write_mosaic_fixture_set(out_dir: Path, *, kind: str = "quad", animals_per_group: int = 2,
                             sections_per_animal: int = 1, size: int = 1024, seed: int = 0) -> Path:
    """Single-organ synthetic study (quad: laminin_csa, adipose: adipocyte_area)."""
    out_dir = Path(out_dir)
    base = replace(QUAD if kind == "quad" else ADIPOSE, height_px=size, width_px=size)
    stain, organ = ("laminin_csa", "quad") if kind == "quad" else ("adipocyte_area", "adipose")
    rng = np.random.default_rng(seed)
    rows = []
    for (genotype, condition), eff in GROUP_EFFECTS.items():
        factor = eff if kind == "quad" else 1 / eff * 1.25 if condition != "Chow" else 1.0
        for a in range(animals_per_group):
            animal = f"{genotype}-{condition}-{a + 1:02d}"
            d = base.cell_diameter_um * factor * float(rng.normal(1, 0.04))
            secs = [(f"Section {s + 1}", generate_mosaic(replace(base, cell_diameter_um=d,
                                                                 seed=seed * 1000 + len(rows) + s)))
                    for s in range(sections_per_animal)]
            fname = f"{animal}_{organ}_{stain}.ome.tif"
            write_mosaic(out_dir / fname, out_dir / "ground_truth", f"{animal}_{organ}", secs)
            for s in range(sections_per_animal):
                rows.append({"animal_id": animal, "genotype": genotype, "condition": condition, "organ": organ,
                             "stain": stain, "section_id": f"S{s + 1}", "file": fname, "series": f"Section {s + 1}",
                             **({"channel_order": "LAMININ,DAPI"} if kind == "quad" else {})})
    sheet = out_dir / "sample_sheet.csv"
    pd.DataFrame(rows).to_csv(sheet, index=False)
    return sheet
