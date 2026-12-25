"""Extracellular WGA fibrosis (interstitial_wga_pct) and central-DAPI nucleus gating."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_wga_ib4_accuracy import _section

from histoai.aggregate.master import aggregate_runs
from histoai.core.engine import analyze_sheet
from histoai.fixtures.wga_ib4 import SectionParams
from histoai.metadata import SampleSheet
from histoai.plugins.wga_ib4.plugin import WgaIb4Analyzer

TILED = {"tiling": {"tile_px": 300}}


@pytest.fixture(scope="module")
def fibrosis_pair(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("fib")
    res = {}
    for n in (0, 4):
        s, img, info, rec = _section(SectionParams(height_px=1024, width_px=1024, seed=7, fibrosis_patches=n))
        r = WgaIb4Analyzer(TILED).analyze(img, info, rec, out / str(n))
        res[n] = (s, r)
    return res


@pytest.mark.slow
def test_wga_fibrosis_matches_ground_truth(fibrosis_pair: dict) -> None:
    for s, r in fibrosis_pair.values():
        truth, ss = s.summary["wga_ecm_pct"], r.section_summary
        # slightly low by design: the sarcolemmal ring also trims ECM edges next to myocytes
        assert truth * 0.8 <= ss["interstitial_wga_pct"] <= truth * 1.05 + 0.05
        lumen_mm2 = np.pi * 20**2 / 1e6
        assert ss["wga_tissue_area_mm2"] == pytest.approx(ss["image_area_mm2"] - lumen_mm2, rel=0.01)
        assert ss["interstitial_wga_pct"] == pytest.approx(
            100 * ss["wga_ecm_area_mm2"] / ss["wga_tissue_area_mm2"])
    (_, r0), (s4, r4) = fibrosis_pair[0], fibrosis_pair[4]
    added = r4.section_summary["wga_ecm_area_mm2"] - r0.section_summary["wga_ecm_area_mm2"]
    assert added == pytest.approx(s4.summary["fibrosis_patch_area_mm2"], rel=0.15)


@pytest.mark.slow
def test_wga_fibrosis_qc_images(fibrosis_pair: dict) -> None:
    names = {p.name for p in fibrosis_pair[4][1].qc_images}
    assert {"qc_overview.png", "qc_wga_fibrosis.png"} <= names
    assert all(p.is_file() for p in fibrosis_pair[4][1].qc_images)


@pytest.mark.slow
def test_normal_membranes_are_not_fibrosis(tmp_path: Path) -> None:
    s, img, info, rec = _section(SectionParams(height_px=512, width_px=512, seed=3, include_vessel=False, n_debris=0))
    ss = WgaIb4Analyzer(TILED).analyze(img, info, rec, tmp_path).section_summary
    assert s.summary["wga_ecm_pct"] == 0
    assert ss["interstitial_wga_pct"] < 0.5  # membranes cover ~15% of this field
    off = WgaIb4Analyzer({**TILED, "fibrosis": {"enabled": False}}).analyze(img, info, rec, tmp_path / "off")
    assert "interstitial_wga_pct" not in off.section_summary
    assert off.section_summary["n_cm_accepted"] == ss["n_cm_accepted"]


def _truth_has_nucleus(s, cells: pd.DataFrame) -> np.ndarray:  # noqa: ANN001
    gl = s.labels[np.round(cells.centroid_y_px).astype(int), np.round(cells.centroid_x_px).astype(int)]
    return s.cells.set_index("label").has_nucleus.reindex(gl).fillna(False).to_numpy(bool)


@pytest.mark.slow
def test_require_dapi_nucleus_gates_accepted_cells(tmp_path: Path) -> None:
    s, img, info, rec = _section(SectionParams(height_px=768, width_px=768, seed=7))
    base = WgaIb4Analyzer(TILED).analyze(img, info, rec, tmp_path / "a")
    gated = WgaIb4Analyzer({**TILED, "require_dapi_nucleus": True}).analyze(img, info, rec, tmp_path / "b")
    b, g = base.section_summary, gated.section_summary
    assert not b["require_dapi_nucleus_applied"] and g["require_dapi_nucleus_applied"]
    cells = gated.tables["cells"]
    geo = cells[cells.accepted_geometry]
    assert len(geo) == b["n_cm_accepted"]
    assert g["n_cm_accepted"] == int(cells.accepted.sum()) == int(geo.has_central_nucleus.sum())
    assert g["n_rejected_no_nucleus"] == b["n_cm_accepted"] - g["n_cm_accepted"] > 0
    assert set(cells.loc[cells.accepted_geometry & ~cells.accepted, "reject_reason"]) == {"no_nucleus"}
    assert g["csa_um2_mean"] == pytest.approx(cells.loc[cells.accepted, "area_um2"].mean())
    # agrees with the generator's ground truth (40% of myocytes carry a central nucleus)
    assert (_truth_has_nucleus(s, geo) == geo.has_central_nucleus.to_numpy()).mean() >= 0.95
    # ROI, capillary ratio and density do not depend on the gate
    for k in ("roi_area_mm2", "n_capillaries_in_roi", "n_cm_in_roi"):
        assert g[k] == b[k], k


def test_require_dapi_nucleus_without_dapi_is_ignored(tmp_path: Path) -> None:
    s, img, info, rec = _section(SectionParams(height_px=384, width_px=384, include_dapi=False))
    r = WgaIb4Analyzer({"require_dapi_nucleus": True}).analyze(img, info, rec, tmp_path)
    assert r.section_summary["require_dapi_nucleus_applied"] is False
    assert any("require_dapi_nucleus ignored" in n for n in r.notes)
    assert "accepted_geometry" not in r.tables["cells"]


@pytest.mark.slow
def test_interstitial_wga_exported_to_master_and_prism(study: Path, tmp_path: Path) -> None:
    sheet = SampleSheet.load(study)
    run = tmp_path / "run"
    secs = analyze_sheet(sheet, "wga_ib4", run, live=False)
    assert secs["interstitial_wga_pct"].notna().all()
    agg = tmp_path / "agg"
    aggregate_runs([run], agg)
    feat = "heart.wga_ib4.interstitial_wga_pct"
    master = pd.read_csv(agg / "animal_master.csv")
    assert feat in master.columns and f"{feat}_pooled" in pd.read_csv(agg / "animal_master_all.csv").columns
    assert master[feat].notna().all() and len(master) == len(set(s.animal_id for s in sheet.samples))
    assert (agg / "prism" / f"{feat}.csv").is_file()


def test_ui_exposes_new_wga_controls() -> None:
    from histoai.ui import core

    d = core.param_defaults("wga_ib4")
    assert d["require_dapi_nucleus"] is False and d["fibrosis.sarcolemma_ring_um"] == 1.5
    ov = core.param_overrides("wga_ib4", {**d, "require_dapi_nucleus": True, "fibrosis.sarcolemma_ring_um": 2.0})
    assert ov == {"require_dapi_nucleus": True, "fibrosis": {"sarcolemma_ring_um": 2.0}}
