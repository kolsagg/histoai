"""Phase 5: quad/adipose plugins, multi-organ animal-level aggregation, Prism exports,
inter-organ correlations, and the demo notebook."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from histoai.aggregate.master import (
    animal_long,
    bh_fdr,
    default_group_order,
    group_label,
    interorgan_correlations,
    load_sections,
    prism_tables,
    wide,
)
from histoai.cli import app
from histoai.core.engine import analyze_sheet
from histoai.fixtures.membrane_tissue import ADIPOSE, QUAD, generate_mosaic, write_mosaic_fixture_set
from histoai.hitl.crops import export_crops
from histoai.metadata import SampleSheet
from histoai.plugins import available_plugins, get_plugin
from histoai.plugins.base import PluginError

runner = CliRunner()
ROOT = Path(__file__).parents[1]


# ------------------------------------------------------------------ new plugins
@pytest.mark.slow
@pytest.mark.parametrize(("kind", "stain", "organ", "prefix", "obj"), [
    ("quad", "laminin_csa", "quad", "fiber_csa_um2", "fiber"),
    ("adipose", "adipocyte_area", "adipose", "adipocyte_area_um2", "adipocyte"),
])
def test_mosaic_plugin_accuracy(kind: str, stain: str, organ: str, prefix: str, obj: str, tmp_path: Path) -> None:
    sheet = write_mosaic_fixture_set(tmp_path / "fx", kind=kind, animals_per_group=1, size=768)
    secs = analyze_sheet(SampleSheet.load(sheet), stain, tmp_path / "out")
    assert len(secs) == 2
    for _, r in secs.iterrows():
        gt = json.loads((tmp_path / "fx" / "ground_truth" / f"{r.animal_id}_{organ}_{r.section_id}.json")
                        .read_text())["summary"]
        assert r[f"{prefix}_mean"] == pytest.approx(gt["area_um2_mean"], rel=0.06)
        assert r[f"n_{obj}_accepted"] == pytest.approx(gt["n_cells"], rel=0.08)
        assert r.tissue_area_mm2 == pytest.approx(gt["tissue_area_mm2"], rel=0.06)
        fracs = [c for c in secs.columns if c.startswith("frac_") and pd.notna(r[c])]
        assert sum(r[c] for c in fracs) == pytest.approx(1.0)
    hf = secs[secs.condition == "HFpEF"][f"{prefix}_mean"].iloc[0]
    chow = secs[secs.condition == "Chow"][f"{prefix}_mean"].iloc[0]
    assert (hf < chow) if kind == "quad" else (hf > chow)  # atrophy / adipocyte hypertrophy
    sec_dir = next((tmp_path / "out").glob("*/*"))
    assert (sec_dir / f"{obj}s.csv").exists() and (sec_dir / "qc_overview.png").exists()
    animals = pd.read_csv(tmp_path / "out" / "animals.csv")
    assert f"{obj}_density_per_mm2_pooled" in animals


def test_new_plugins_registered_and_checked() -> None:
    plugins = available_plugins()
    assert {"wga_ib4", "sirius_red", "laminin_csa", "adipocyte_area"} <= set(plugins)
    for p in plugins.values():
        for m in p.key_metrics:  # key metrics are section metrics or declared pooled ratios
            assert not m.endswith("_pooled") or m.removesuffix("_pooled") in p.ratio_metrics
    assert get_plugin("Adipocyte Area").supported_organs[0] == "adipose"


def test_adipocyte_rejects_fluorescence(tmp_path: Path) -> None:
    sheet = write_mosaic_fixture_set(tmp_path / "fx", kind="quad", animals_per_group=1, size=512)
    s = SampleSheet.load(sheet)
    for x in s.samples:
        x.stain, x.organ = "adipocyte_area", "adipose"
    with pytest.raises(PluginError, match="RGB"):
        analyze_sheet(s, "adipocyte_area", tmp_path / "out")


@pytest.mark.slow
def test_laminin_channel_alias_and_hitl_export(tmp_path: Path) -> None:
    sheet = write_mosaic_fixture_set(tmp_path / "fx", kind="quad", animals_per_group=1, size=512)
    df = pd.read_csv(sheet).drop(columns="channel_order")  # rely on the "Laminin" channel name
    df.to_csv(sheet, index=False)
    secs = analyze_sheet(SampleSheet.load(sheet), "laminin_csa", tmp_path / "out")
    assert (secs.n_fiber_accepted > 50).all()
    m = export_crops(SampleSheet.load(sheet), "laminin_csa", tmp_path / "crops", per_section=1, crop_um=250,
                     min_objects=5)
    assert len(m) == 2 and (m.target == "cells").all()


def test_generators_are_deterministic() -> None:
    a = generate_mosaic(replace(QUAD, height_px=256, width_px=256, seed=4))
    b = generate_mosaic(replace(QUAD, height_px=256, width_px=256, seed=4))
    assert np.array_equal(a.image, b.image)
    c = generate_mosaic(replace(ADIPOSE, height_px=256, width_px=256))
    assert c.image.shape == (256, 256, 3) and c.image.dtype == np.uint8


# ------------------------------------------------------------------ aggregation units
def _sections() -> pd.DataFrame:
    rows = []
    for animal, geno, cond, base in [("A1", "WT", "Chow", 1.0), ("A2", "WT", "HFpEF", 2.0), ("A3", "Musclin-KO", "HFpEF", 3.0)]:
        for s, (col, area) in enumerate([(1.0, 10.0), (3.0, 30.0)]):
            rows.append({"animal_id": animal, "genotype": geno, "condition": cond, "organ": "heart",
                         "stain": "sirius_red", "section_id": f"S{s}", "depot": None,
                         "collagen_area_mm2": col * base, "tissue_area_mm2": area,
                         "fibrosis_pct": 100 * col * base / area, "interstitial_collagen_mm2": col,
                         "interstitial_area_mm2": area, "interstitial_fibrosis_pct": 100 * col / area,
                         "perivascular_collagen_mm2": col, "perivascular_area_mm2": area,
                         "perivascular_fibrosis_pct": 100 * col / area, "runtime_s": 1.0})
    return pd.DataFrame(rows)


def test_animal_long_collapses_sections(tmp_path: Path) -> None:
    sec = _sections()
    (tmp_path / "run").mkdir()
    sec.to_parquet(tmp_path / "run" / "sections.parquet")
    long = animal_long(load_sections([tmp_path / "run"]))
    f = long[long.metric == "fibrosis_pct"].set_index("animal_id")
    assert len(f) == 3 and (f.n_sections == 2).all()  # one row per animal, never per section
    assert f.loc["A1", "value"] == pytest.approx(10.0)  # mean of 10 and 10
    pooled = long[long.metric == "fibrosis_pct_pooled"].set_index("animal_id")
    assert pooled.loc["A2", "value"] == pytest.approx(100 * (2 + 6) / 40)
    assert "runtime_s" not in set(long.metric)
    m = wide(long, ["heart.sirius_red.fibrosis_pct_pooled", "heart.sirius_red.fibrosis_pct"])
    assert len(m) == 3 and "heart.sirius_red.n_sections" in m and "heart.sirius_red.fibrosis_pct_sd_sections" in m
    assert m.columns[3] == "heart.sirius_red.fibrosis_pct_pooled"


def test_load_sections_guards(tmp_path: Path) -> None:
    sec = _sections()
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    sec.to_parquet(tmp_path / "a" / "sections.parquet")
    sec.to_parquet(tmp_path / "b" / "sections.parquet")
    with pytest.raises(ValueError, match="twice"):
        load_sections([tmp_path / "a", tmp_path / "b"])
    other = sec.assign(stain="wga_ib4")
    other.loc[other.animal_id == "A1", "genotype"] = "Musclin-KO"
    other.to_parquet(tmp_path / "b" / "sections.parquet")
    with pytest.raises(ValueError, match="conflicting"):
        load_sections([tmp_path / "a", tmp_path / "b"])


def test_group_labels_and_prism(tmp_path: Path) -> None:
    assert group_label("HFpEF (HFD+L-NAME)", "Musclin-KO") == "HFpEFHFDLNAME_MusclinKO"
    master = pd.DataFrame({"animal_id": ["a", "b", "c", "d", "e"], "genotype": ["Musclin-KO", "WT", "WT", "WT", "WT"],
                           "condition": ["HFpEF", "HFpEF", "Sham", "Sham", "HFpEF"], "x.y.z": [5.0, 3, 1, 2, np.nan]})
    assert default_group_order(master) == ["Sham_WT", "HFpEF_WT", "HFpEF_MusclinKO"]
    paths, summ = prism_tables(master, {"x.y.z": "Z"}, tmp_path)
    t = pd.read_csv(paths[0])
    assert list(t.columns) == ["Sham_WT", "HFpEF_WT", "HFpEF_MusclinKO"]
    assert t.Sham_WT.tolist() == [1, 2] and t.HFpEF_WT.dropna().tolist() == [3] and len(t) == 2  # ragged, NaN dropped
    s = summ.set_index("group")
    assert s.loc["Sham_WT", "n_animals"] == 2 and s.loc["Sham_WT", "mean"] == 1.5
    ids = pd.read_csv(tmp_path / "x.y.z__animal_ids.csv")
    assert ids["Sham_WT__animal_id"].tolist() == ["c", "d"]
    with pytest.raises(ValueError, match="missing"):
        prism_tables(master, {"x.y.z": "Z"}, tmp_path, ["Sham_WT"])


def test_bh_fdr_and_correlation_signs() -> None:
    q = bh_fdr(np.array([0.01, 0.04, 0.03, np.nan, 0.5]))
    assert np.allclose(q[[0, 1, 2, 4]], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5]) and np.isnan(q[3])
    rng = np.random.default_rng(0)
    z = rng.normal(size=12)
    m = pd.DataFrame({"animal_id": [f"a{i}" for i in range(12)], "condition": ["C", "H"] * 6, "genotype": "WT",
                      "heart.s.a": z, "quad.s.b": -z + rng.normal(0, 0.2, 12), "fat.s.c": rng.normal(size=12)})
    c = interorgan_correlations(m, ["heart.s.a", "quad.s.b", "fat.s.c"], min_animals=5, by="condition")
    allc = c[c.stratum == "all"].set_index("feature_other")
    assert allc.loc["quad.s.b", "spearman_rho"] < -0.9 and allc.loc["quad.s.b", "spearman_q_bh"] < 0.01
    assert abs(allc.loc["fat.s.c", "pearson_r"]) < 0.7
    assert set(c.stratum) == {"all", "condition=C", "condition=H"}
    assert (c[c.stratum != "all"].n_animals == 6).all()


# ------------------------------------------------------------------ end to end across organs
@pytest.fixture(scope="module")
def multiorgan(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("multiorgan")
    res = runner.invoke(app, ["fixtures", str(out / "study"), "--stain", "multiorgan", "--animals-per-group", "3",
                              "--sections", "1", "--seed", "1"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["analyze", str(out / "study" / "sample_sheet.csv"), "--stain", "all",
                              "--out", str(out / "runs")])
    assert res.exit_code == 0, res.output
    runs = [str(p) for p in sorted((out / "runs").iterdir())]
    res = runner.invoke(app, ["aggregate", *runs, "--out", str(out / "agg"), "--min-animals", "5"])
    assert res.exit_code == 0, res.output
    return out


@pytest.mark.slow
def test_multiorgan_master_table(multiorgan: Path) -> None:
    agg = multiorgan / "agg"
    master = pd.read_parquet(agg / "animal_master.parquet")
    assert len(master) == 9 and master.animal_id.is_unique  # one row per animal
    for f in ["heart.wga_ib4.csa_um2_mean", "heart.sirius_red.fibrosis_pct_pooled",
              "quad.laminin_csa.fiber_csa_um2_mean", "adipose_eWAT.adipocyte_area.adipocyte_area_um2_mean"]:
        assert master[f].notna().all(), f
        assert f"{f}_cv_sections" in master or f.endswith("_pooled")
    assert (master["heart.wga_ib4.n_sections"] == 1).all()
    long = pd.read_parquet(agg / "animal_long.parquet")
    assert not long.duplicated(["animal_id", "feature"]).any()
    assert len(pd.read_parquet(agg / "animal_master_all.parquet").columns) > len(master.columns)
    info = json.loads((agg / "aggregate.json").read_text())
    assert info["groups"] == ["Chow_WT", "HFpEF_WT", "HFpEF_MusclinKO"] and info["n_animals"] == 9
    t = pd.read_csv(agg / "prism" / "adipose_eWAT.adipocyte_area.adipocyte_area_um2_mean.csv")
    assert list(t.columns) == info["groups"] and len(t) == 3
    assert t.HFpEF_MusclinKO.mean() > t.Chow_WT.mean()


@pytest.mark.slow
def test_multiorgan_correlations_recover_known_links(multiorgan: Path) -> None:
    corr = pd.read_csv(multiorgan / "agg" / "correlations.csv")
    exp = pd.read_csv(multiorgan / "study" / "ground_truth" / "expected_correlations.csv")
    c = corr[corr.stratum == "all"].set_index(["feature_ref", "feature_other"])
    for _, e in exp.iterrows():
        rho = c.loc[(e.metric_a, e.metric_b), "spearman_rho"]
        assert np.sign(rho) == e.sign and abs(rho) >= 0.5, (e.metric_a, e.metric_b, rho)
    assert set(corr.organ_other) == {"quad", "adipose_eWAT"}
    assert (multiorgan / "agg" / "correlations_spearman.png").stat().st_size > 1000


@pytest.mark.slow
def test_notebook_runs_on_aggregate_output(multiorgan: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    nb = json.loads((ROOT / "notebooks" / "interorgan_analysis_demo.ipynb").read_text())
    monkeypatch.setenv("HISTOAI_AGG_DIR", str(multiorgan / "agg"))
    monkeypatch.setenv("HISTOAI_FIG_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    ns: dict = {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            exec(compile("\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))),
                         "notebook", "exec"), ns)
    assert {"master", "tests", "corr"} <= set(ns)
    assert len(ns["tests"]) >= 4 and (ns["tests"]["n_animals_total"] == 6).all()  # 3 + 3 animals per contrast
    assert list(tmp_path.glob("*.png"))
    assert os.environ["HISTOAI_AGG_DIR"]


# ------------------------------------------------------------------ HITL on the new plugins
@pytest.mark.slow
def test_laminin_hitl_finetune_eval_analyze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fake_cellpose
    import tifffile

    from histoai.hitl.dataset import import_corrections
    from histoai.hitl.evaluate import evaluate_models
    from histoai.hitl.registry import ModelRegistry
    from histoai.hitl.review import CropReviewSession
    from histoai.hitl.train import TrainConfig, train_model

    fake_cellpose.install(monkeypatch)
    monkeypatch.setenv("HISTOAI_MODELS_DIR", str(tmp_path / "models"))
    sheet = write_mosaic_fixture_set(tmp_path / "fx", kind="quad", animals_per_group=2, size=512)
    crops = tmp_path / "crops"
    export_crops(SampleSheet.load(sheet), "laminin_csa", crops, per_section=2, crop_um=200, min_objects=5)
    session = CropReviewSession(crops)
    for _ in range(len(session.crop_ids)):  # simulated correction with the true labels
        m = session.meta()
        gt = tifffile.imread(tmp_path / "fx" / "ground_truth" / f"{m['animal_id']}_quad_{m['section_id']}_labels.tif")
        session.save(gt[m["y0"]:m["y0"] + m["size_px"], m["x0"]:m["x0"] + m["size_px"]])
        session.go(1)
    ds = tmp_path / "dataset"
    import_corrections(crops, ds, val_fraction=0.5, seed=0)
    mv = train_model(ds, TrainConfig(stain="laminin_csa", organ="quad", epochs=2, diameter_um=45.0),
                     ModelRegistry(tmp_path / "models"))
    assert mv.ref == "laminin_csa/quad/v001" and mv.info["channel"] == "plugin membrane signal"
    s = evaluate_models(ds, ["classical", mv.ref], tmp_path / "eval").set_index("model")
    assert s.loc["classical", "f1"] > 0.8  # classical laminin baseline vs true fibers
    res = runner.invoke(app, ["analyze", str(sheet), "--stain", "laminin_csa", "--out", str(tmp_path / "run"),
                              "--model", "laminin_csa/quad/latest"])
    assert res.exit_code == 0, res.output
    summ = json.loads(next((tmp_path / "run").glob("*/*/summary.json")).read_text())
    assert summ["backend"] == "cellpose" and summ["model_ref"] == "laminin_csa/quad/v001"
