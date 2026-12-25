"""Quantitative validation of the WGA/IB4 plugin against the synthetic ground truth."""

import json
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import pytest

from histoai.core.engine import analyze_sheet
from histoai.fixtures import SectionParams, generate_wga_ib4_section
from histoai.io.models import ChannelInfo, PixelSize, SeriesInfo
from histoai.metadata import SampleRecord, SampleSheet
from histoai.plugins.wga_ib4 import WgaIb4Analyzer

TOL = {"csa": 0.05, "ratio": 0.08, "density": 0.10, "nucleus_frac": 0.10}


@pytest.fixture(scope="module")
def analysed(study_large: Path, tmp_path_factory: pytest.TempPathFactory):
    out = tmp_path_factory.mktemp("analysis")
    sheet = SampleSheet.load(study_large)
    sections = analyze_sheet(sheet, "wga_ib4", out, params={"tiling": {"tile_px": 512}})
    gt_dir = study_large.parent / "ground_truth"
    gt_cells = pd.read_csv(gt_dir / "cells.csv")
    gts = {}
    for _, r in sections.iterrows():
        g = json.loads((gt_dir / f"{r.animal_id}_{r.section_id}.json").read_text())["summary"]
        c = gt_cells[(gt_cells.animal_id == r.animal_id) & (gt_cells.section_id == r.section_id)]
        g["nucleus_frac"] = c[(c.region == "cross") & ~c.touches_border].has_nucleus.mean()
        gts[(r.animal_id, r.section_id)] = g
    return out, sections, gts, gt_cells


def _rel(a: float, b: float) -> float:
    return abs(a / b - 1)


@pytest.mark.slow
def test_section_metrics_match_ground_truth(analysed) -> None:
    _, sections, gts, _ = analysed
    rows = []
    for _, r in sections.iterrows():
        g = gts[(r.animal_id, r.section_id)]
        rows.append({
            "section": f"{r.animal_id}/{r.section_id}",
            "csa": _rel(r.csa_um2_mean, g["mean_csa_um2_cross_complete"]),
            "ratio": _rel(r.capillary_to_cm_ratio, g["capillary_to_cm_ratio_cross"]),
            "density": _rel(r.capillary_density_per_mm2, g["capillary_density_per_mm2_cross"]),
            "nucleus_frac": abs(r.frac_accepted_cm_with_nucleus - g["nucleus_frac"]),
        })
    err = pd.DataFrame(rows).set_index("section")
    print("\nrelative errors vs ground truth:\n", err.round(3).to_string())
    for k, tol in TOL.items():
        assert (err[k] <= tol).all(), f"{k} error above {tol}:\n{err[k]}"


@pytest.mark.slow
def test_cross_sections_found_and_longitudinal_rejected(analysed) -> None:
    out, sections, _, gt_cells = analysed
    import zarr  # noqa: F401
    recall, leak = [], []
    for _, r in sections.iterrows():
        cells = pd.read_parquet(out / r.animal_id / f"heart_wga_ib4_{r.section_id}" / "cells.parquet")
        gt = gt_cells[(gt_cells.animal_id == r.animal_id) & (gt_cells.section_id == r.section_id)
                      & ~gt_cells.touches_border]
        acc = cells[cells.accepted]
        # nearest accepted cell centre within 4 µm of each GT centre
        from scipy.spatial import cKDTree

        tree = cKDTree(acc[["centroid_y_um", "centroid_x_um"]].to_numpy())
        d, _ = tree.query(gt[["centroid_y_um", "centroid_x_um"]].to_numpy())
        hit = d < 4.0
        cross = (gt.region == "cross").to_numpy()
        recall.append(hit[cross].mean())
        # truly elongated longitudinal profiles (aspect > 2.5). Short fibre fragments cut by the
        # region boundary / image edge are round-ish and geometrically indistinguishable from
        # cross-sections, so they are not counted as leaks here.
        elongated = (~cross) & (gt.major_axis_um / gt.minor_axis_um > 2.5).to_numpy()
        leak.append(int(hit[elongated].sum()))
    print("cross-section recall:", np.round(recall, 3))
    assert min(recall) > 0.9, recall
    assert max(leak) == 0, leak


@pytest.mark.slow
def test_group_effect_detected_at_animal_level(analysed) -> None:
    _, sections, _, _ = analysed
    animals = sections.groupby(["animal_id", "condition"], as_index=False)[
        ["csa_um2_mean", "capillary_to_cm_ratio"]].mean()  # animal = statistical unit
    g = animals.groupby("condition").mean(numeric_only=True)
    assert len(animals) == 4
    assert g.loc["HFpEF", "csa_um2_mean"] > 1.2 * g.loc["Chow", "csa_um2_mean"]
    assert g.loc["HFpEF", "capillary_to_cm_ratio"] < 0.92 * g.loc["Chow", "capillary_to_cm_ratio"]


@pytest.mark.slow
def test_outputs_written(analysed) -> None:
    out, sections, _, _ = analysed
    sec = out / sections.animal_id[0] / f"heart_wga_ib4_{sections.section_id[0]}"
    for name in ("cells", "capillaries", "nuclei"):
        t = pd.read_parquet(sec / f"{name}.parquet")
        assert {"animal_id", "genotype", "section_id", "centroid_x_um"} <= set(t.columns)
    assert (sec / "qc_overview.png").exists() and (sec / "summary.json").exists()
    assert pd.read_parquet(out / "sections.parquet").shape[0] == 4
    params = json.loads((out / "params_wga_ib4.json").read_text())
    assert params["params"]["tiling"]["tile_px"] == 512
    run = json.loads(next((out / "_runs").glob("analyze_run_*.json")).read_text())
    f = run["parameters"]["plugin_params"]["filters"]
    assert f["max_aspect_ratio"] is None and f["min_axis_ratio"] == 0.45 and f["min_enclosing_circle_fill"] == 0.48
    assert len(run["inputs"]) == 4


def _section(p: SectionParams):
    s = generate_wga_ib4_section(p)
    names = ["WGA", "IB4", "DAPI"][: s.image.shape[0]]
    info = SeriesInfo(index=0, name="syn", shape_czyx=(len(names), 1, *s.image.shape[1:]),
                      dtype="uint16", pixel_size=PixelSize(x_um=p.pixel_size_um, y_um=p.pixel_size_um),
                      channels=[ChannelInfo(index=i, raw_name=n, name=n) for i, n in enumerate(names)],
                      adapter="test")
    rec = SampleRecord(animal_id="A", genotype="WT", condition="Chow", organ="heart",
                       stain="wga_ib4", section_id="S", file="x")
    return s, da.from_array(s.image[:, None], chunks=(1, 1, 128, 128)), info, rec


@pytest.mark.slow
def test_tiling_does_not_change_results(tmp_path: Path) -> None:
    s, img, info, rec = _section(SectionParams(height_px=640, width_px=640, seed=5))
    fixed = {"segmentation": {"membrane_threshold": 3800.0},
             "capillaries": {"threshold": 2400.0}, "dapi": {"threshold": 3000.0}}
    whole = WgaIb4Analyzer({**fixed, "tiling": {"tile_px": 4096}}).analyze(img, info, rec, tmp_path / "a")
    tiled = WgaIb4Analyzer({**fixed, "tiling": {"tile_px": 200}}).analyze(img, info, rec, tmp_path / "b")
    assert tiled.section_summary["n_tiles"] == 16 and whole.section_summary["n_tiles"] == 1
    for k in ("n_cm_accepted", "n_capillaries_in_roi", "n_cm_in_roi"):
        assert tiled.section_summary[k] == whole.section_summary[k], k
    a = np.sort(whole.tables["cells"].query("accepted").area_um2.to_numpy())
    b = np.sort(tiled.tables["cells"].query("accepted").area_um2.to_numpy())
    np.testing.assert_allclose(a, b)


def test_without_dapi(tmp_path: Path) -> None:
    s, img, info, rec = _section(SectionParams(height_px=384, width_px=384, include_dapi=False))
    res = WgaIb4Analyzer().analyze(img, info, rec, tmp_path)
    assert res.section_summary["dapi_used"] is False and "nuclei" not in res.tables
    assert res.section_summary["n_cm_accepted"] > 30
    with pytest.raises(ValueError, match="DAPI"):
        WgaIb4Analyzer({"dapi": {"enabled": "on"}}).analyze(img, info, rec, tmp_path)


@pytest.mark.slow
def test_rejection_reasons_are_explicit(analysed) -> None:
    out, sections, _, _ = analysed
    cells = pd.read_parquet(next(out.glob("*/heart_wga_ib4_S1/cells.parquet")))
    assert set(cells.loc[~cells.accepted, "reject_reason"]) <= {
        "truncated", "border", "area_small", "low_axis_ratio", "low_solidity", "low_circle_fill",
        "area_large"}
    assert (cells.loc[cells.accepted, "reject_reason"] == "").all()
    assert {"fail_low_axis_ratio", "fail_low_circle_fill", "axis_ratio", "enclosing_circle_fill",
            "solidity"} <= set(cells.columns)
