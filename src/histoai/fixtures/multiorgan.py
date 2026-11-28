"""Synthetic multi-organ HFpEF study: the same animals sectioned in heart (WGA/IB4 + Sirius
Red), quadriceps (laminin) and adipose (H&E), with a built-in inter-organ link.

Each animal gets a latent disease severity ``z`` (group mean + animal noise). It drives every
organ, so animal-level metrics correlate across organs in known directions:

=====================  ===========================================  ==========
organ / stain          effect of severity z                         sign
=====================  ===========================================  ==========
heart / wga_ib4        cardiomyocyte diameter x (1 + 0.07 z),        CSA +
                       capillary:CM ratio x (1 - 0.08 z)             ratio -
heart / sirius_red     interstitial collagen x (1 + 0.8 z)           fibrosis +
quad / laminin_csa     fiber diameter x (1 - 0.06 z)                 CSA -
adipose / adipocyte    adipocyte diameter x (1 + 0.12 z)             area +
=====================  ===========================================  ==========

Each organ sees ``z`` plus its own noise (``organ_sd``), so correlations are strong but not
perfect. Groups: WT / Chow (z ~ 0), WT / HFpEF (z ~ 1), Musclin-KO / HFpEF (z ~ 1.5, i.e. worse).
``truth.csv`` lists every animal's z and the expected direction of each correlation.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from histoai.fixtures.membrane_tissue import ADIPOSE, QUAD, generate_mosaic, write_mosaic
from histoai.fixtures.sirius_red import BatchShift, SiriusParams, generate_sirius_section, write_rgb_ome_tiff
from histoai.fixtures.wga_ib4 import SectionParams, generate_wga_ib4_section, write_ome_tiff

GROUPS: dict[tuple[str, str], float] = {("WT", "Chow"): 0.0, ("WT", "HFpEF"): 1.0, ("Musclin-KO", "HFpEF"): 1.5}


def write_multiorgan_study(out_dir: Path, *, animals_per_group: int = 3, sections_per_organ: int = 1,
                           animal_sd: float = 0.35, organ_sd: float = 0.3, heart_px: int = 512, sirius_px: int = 1024,
                           mosaic_px: int = 768, seed: int = 0) -> Path:
    out_dir = Path(out_dir)
    gt = out_dir / "ground_truth"
    gt.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    truth: list[dict] = []
    k = 0
    for (genotype, condition), mu in GROUPS.items():
        for a in range(animals_per_group):
            animal = f"{genotype}-{condition}-{a + 1:02d}"
            z = float(mu + rng.normal(0, animal_sd))
            truth.append({"animal_id": animal, "genotype": genotype, "condition": condition, "severity_z": z})
            meta = {"animal_id": animal, "genotype": genotype, "condition": condition}

            def zo(z: float = z) -> float:  # organ-specific deviation: organs share z but are not identical
                return float(z + rng.normal(0, organ_sd))

            zh = zo()

            def secs(make):  # noqa: ANN001, ANN202
                nonlocal k
                out = []
                for s in range(sections_per_organ):
                    k += 1
                    out.append((f"Section {s + 1}", make(seed * 10000 + k)))
                return out

            # heart: WGA/IB4
            wga = secs(lambda sd, zh=zh: generate_wga_ib4_section(SectionParams(
                height_px=heart_px, width_px=heart_px, cm_diameter_um=18.0 * (1 + 0.07 * zh),
                capillary_to_cm_ratio=1.1 * (1 - 0.08 * zh), seed=sd)))
            f = f"{animal}_heart_wga_ib4.ome.tif"
            write_ome_tiff(out_dir / f, [(n, s.image) for n, s in wga], ["WGA", "IB4", "DAPI"], 0.5, 16)
            for i, (n, _s) in enumerate(wga):
                rows.append({**meta, "organ": "heart", "stain": "wga_ib4", "section_id": f"S{i + 1}", "file": f,
                             "series": n, "channel_order": "WGA,IB4,DAPI"})
            # heart: Sirius Red (own slide batch per animal)
            batch = BatchShift.random(rng, 0.5)
            psr = secs(lambda sd, batch=batch: generate_sirius_section(SiriusParams(
                height_px=sirius_px, width_px=sirius_px, interstitial_edge_fraction=0.18 * (1 + 0.8 * zo()),
                batch=batch, seed=sd)))
            f = f"{animal}_heart_sirius_red.ome.tif"
            write_rgb_ome_tiff(out_dir / f, [(n, s.image) for n, s in psr], 0.5)
            for i, (n, _s) in enumerate(psr):
                rows.append({**meta, "organ": "heart", "stain": "sirius_red", "section_id": f"S{i + 1}", "file": f,
                             "series": n})
            # quad: laminin
            quad = secs(lambda sd: generate_mosaic(replace(QUAD, height_px=mosaic_px, width_px=mosaic_px,
                                                           cell_diameter_um=45.0 * (1 - 0.06 * zo()), seed=sd)))
            f = f"{animal}_quad_laminin_csa.ome.tif"
            write_mosaic(out_dir / f, gt, f"{animal}_quad", quad)
            for i, (n, _s) in enumerate(quad):
                rows.append({**meta, "organ": "quad", "stain": "laminin_csa", "section_id": f"S{i + 1}", "file": f,
                             "series": n, "channel_order": "LAMININ,DAPI"})
            # adipose: H&E
            adi = secs(lambda sd: generate_mosaic(replace(ADIPOSE, height_px=mosaic_px, width_px=mosaic_px,
                                                          cell_diameter_um=60.0 * (1 + 0.12 * zo()), seed=sd)))
            f = f"{animal}_ewat_adipocyte_area.ome.tif"
            write_mosaic(out_dir / f, gt, f"{animal}_adipose", adi)
            for i, (n, _s) in enumerate(adi):
                rows.append({**meta, "organ": "eWAT", "stain": "adipocyte_area", "section_id": f"S{i + 1}", "file": f,
                             "series": n})
    pd.DataFrame(truth).to_csv(gt / "truth.csv", index=False)
    pd.DataFrame([
        {"metric_a": "heart.wga_ib4.csa_um2_mean", "metric_b": "quad.laminin_csa.fiber_csa_um2_mean", "sign": -1},
        {"metric_a": "heart.wga_ib4.csa_um2_mean", "metric_b": "adipose_eWAT.adipocyte_area.adipocyte_area_um2_mean",
         "sign": 1},
        {"metric_a": "heart.sirius_red.fibrosis_pct_pooled", "metric_b": "adipose_eWAT.adipocyte_area.adipocyte_area_um2_mean",
         "sign": 1},
        {"metric_a": "heart.sirius_red.fibrosis_pct_pooled", "metric_b": "quad.laminin_csa.fiber_csa_um2_mean",
         "sign": -1},
    ]).to_csv(gt / "expected_correlations.csv", index=False)
    sheet = out_dir / "sample_sheet.csv"
    pd.DataFrame(rows).to_csv(sheet, index=False)
    return sheet
