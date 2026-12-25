"""Sirius Red: synthetic ground truth, colour maths, plugin accuracy, batch robustness,
fallbacks, ROI masks, tiling invariance, animal aggregation and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner

from histoai.aggregate import aggregate_animals
from histoai.cli import app
from histoai.core.color import STAIN_VECTORS, deconvolve, from_od, macenko_vectors, stain_matrix, to_od, unit
from histoai.fixtures.sirius_red import (
    GLASS,
    TISSUE,
    VENTRICLE,
    VESSEL_LUMEN,
    BatchShift,
    SiriusParams,
    SyntheticBrightfield,
    generate_sirius_section,
    perivascular_zone,
)
from histoai.io.models import ChannelInfo, PixelSize, SeriesInfo
from histoai.metadata.schema import SampleRecord
from histoai.plugins import get_plugin
from histoai.plugins.base import AnalysisResult, PluginError
from histoai.plugins.sirius_red import SiriusRedAnalyzer
from histoai.plugins.sirius_red.plugin import load_roi_mask

runner = CliRunner()
SIZE = 1536
KEYS = ("tissue_area_mm2", "fibrosis_pct", "interstitial_fibrosis_pct", "perivascular_fibrosis_pct")


def section(seed: int = 1, batch: BatchShift | None = None, **kw: Any) -> SyntheticBrightfield:
    return generate_sirius_section(SiriusParams(height_px=SIZE, width_px=SIZE, seed=seed,
                                                batch=batch or BatchShift(), **kw))


def as_input(sec: SyntheticBrightfield, roi_mask: Path | None = None) -> tuple[da.Array, SeriesInfo, SampleRecord]:
    h, w = sec.image.shape[:2]
    img = da.from_array(np.moveaxis(sec.image, -1, 0)[:, None], chunks=(3, 1, 512, 512))
    px = sec.params.pixel_size_um
    info = SeriesInfo(index=0, name="s", shape_czyx=(3, 1, h, w), dtype="uint8",
                      pixel_size=PixelSize(x_um=px, y_um=px), is_rgb=True, adapter="test",
                      channels=[ChannelInfo(index=i, raw_name=c, name=c, matched_by="rgb")
                                for i, c in enumerate("RGB")])
    smp = SampleRecord(animal_id="a1", genotype="WT", condition="Chow", organ="heart", stain="sirius_red",
                       section_id="s1", file=Path("x.tif"), roi_mask=roi_mask)
    return img, info, smp


def run(sec: SyntheticBrightfield, tmp: Path, params: dict | None = None,
        roi_mask: Path | None = None) -> AnalysisResult:
    return SiriusRedAnalyzer(params).analyze(*as_input(sec, roi_mask), tmp)


def rel_err(res: AnalysisResult, sec: SyntheticBrightfield, key: str) -> float:
    return abs(res.section_summary[key] / sec.summary[key] - 1)


@pytest.fixture(scope="module")
def nominal() -> SyntheticBrightfield:
    return section(seed=1)


# ------------------------------------------------------------------ generator
@pytest.mark.slow
def test_generator_ground_truth_is_consistent(nominal: SyntheticBrightfield) -> None:
    s, sec = nominal.summary, nominal
    assert set(np.unique(sec.regions)) == {GLASS, VENTRICLE, VESSEL_LUMEN, TISSUE}
    assert not sec.collagen[sec.regions != TISSUE].any()
    a = sec.params.pixel_size_um ** 2 / 1e6
    assert s["tissue_area_mm2"] == pytest.approx((sec.regions == TISSUE).sum() * a)
    assert s["fibrosis_pct"] == pytest.approx(100 * s["collagen_area_mm2"] / s["tissue_area_mm2"])
    assert s["tissue_area_mm2"] == pytest.approx(s["interstitial_area_mm2"] + s["perivascular_area_mm2"])
    assert s["n_vessels"] == len(sec.vessels) == sec.vessel_labels.max() >= 3
    # dense perivascular collagen rings vs sparse interstitial fibres
    assert s["perivascular_fibrosis_pct"] > 4 * s["interstitial_fibrosis_pct"] > 0
    assert sec.image.dtype == np.uint8 and sec.image.shape == (SIZE, SIZE, 3)


@pytest.mark.slow
def test_batch_shift_changes_colour_not_truth(nominal: SyntheticBrightfield) -> None:
    shifted = section(seed=1, batch=BatchShift(sirius_scale=0.6, sirius_rotation_deg=8,
                                               illumination_rgb=(230, 236, 240)))
    assert shifted.summary["fibrosis_pct"] == nominal.summary["fibrosis_pct"]
    assert np.array_equal(shifted.collagen, nominal.collagen)
    assert np.abs(shifted.image.astype(int) - nominal.image).mean() > 3


# ------------------------------------------------------------------ colour maths
def test_od_roundtrip_and_deconvolution() -> None:
    bg = np.array([240.0, 242.0, 238.0])
    m = stain_matrix([np.array(STAIN_VECTORS["sirius_red"]), np.array(STAIN_VECTORS["picric"])])
    conc = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.6], [0.8, 0.3]])
    od = conc @ m[:2]
    rgb = from_od(od, bg)
    back = deconvolve(to_od(rgb, bg), m)[:, :2]
    assert np.allclose(back, conc, atol=0.02)


def test_macenko_recovers_rotated_vectors_and_falls_back() -> None:
    rng = np.random.default_rng(0)
    vs, vc = unit(np.array([0.16, 0.78, 0.60])), unit(np.array([0.06, 0.28, 0.96]))
    fibre = rng.random(20000) < 0.3  # collagen pixels carry little counterstain (as in PSR)
    conc = np.c_[rng.uniform(0.6, 1.8, 20000) * fibre, rng.uniform(0.3, 0.8, 20000) * np.where(fibre, 0.05, 1)]
    od = conc[:, :1] * vs + conc[:, 1:] * vc
    res = macenko_vectors(od, np.array(STAIN_VECTORS["sirius_red"]), np.array(STAIN_VECTORS["picric"]))
    assert res.ok
    assert np.degrees(np.arccos(res.vectors[0] @ vs)) < 3
    assert np.degrees(np.arccos(res.vectors[1] @ vc)) < 3
    few = macenko_vectors(od[:10], vs, vc)
    assert not few.ok and np.allclose(few.vectors[0], vs)


# ------------------------------------------------------------------ plugin accuracy
@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_accuracy_vs_ground_truth(seed: int, tmp_path: Path) -> None:
    sec = section(seed=seed, batch=BatchShift.random(np.random.default_rng(seed), 1.0))
    res = run(sec, tmp_path)
    s = res.section_summary
    assert s["n_vessels"] == sec.summary["n_vessels"]
    assert rel_err(res, sec, "tissue_area_mm2") < 0.02
    assert rel_err(res, sec, "fibrosis_pct") < 0.05
    assert rel_err(res, sec, "interstitial_fibrosis_pct") < 0.10
    assert rel_err(res, sec, "perivascular_fibrosis_pct") < 0.10
    assert rel_err(res, sec, "perivascular_area_mm2") < 0.10
    assert s["large_lumen_area_mm2"] == pytest.approx(sec.summary["ventricle_lumen_area_mm2"], rel=0.05)
    assert s["macenko_ok"] is True
    vessels = res.tables["vessels"]
    assert len(vessels) == s["n_vessels"]
    assert vessels.zone_collagen_um2.sum() / 1e6 == pytest.approx(s["perivascular_collagen_mm2"], rel=1e-6)
    regions = res.tables["regions"].set_index("region")
    assert regions.loc["interstitial", "fibrosis_pct"] == pytest.approx(s["interstitial_fibrosis_pct"])
    assert "qc_overview.png" in {p.name for p in res.qc_images}
    assert all(p.exists() for p in res.qc_images)


@pytest.mark.slow
def test_normalisation_cancels_staining_intensity_batches(tmp_path: Path) -> None:
    for batch in (BatchShift(sirius_scale=0.55), BatchShift(sirius_scale=1.6, counter_scale=1.3)):
        sec = section(seed=5, batch=batch)
        normed = run(sec, tmp_path)
        raw = run(sec, tmp_path, {"normalization": {"method": "none"}})
        e_norm, e_raw = rel_err(normed, sec, "fibrosis_pct"), rel_err(raw, sec, "fibrosis_pct")
        assert e_norm < 0.03
        assert e_norm < e_raw
        assert normed.section_summary["normalization_scale"] != 1.0


@pytest.mark.slow
def test_hue_shift_handled_by_macenko(tmp_path: Path) -> None:
    sec = section(seed=5, batch=BatchShift(sirius_rotation_deg=10, counter_rotation_deg=-8))
    res = run(sec, tmp_path)
    assert res.section_summary["sirius_vector_shift_deg"] > 3
    assert rel_err(res, sec, "fibrosis_pct") < 0.05


@pytest.mark.slow
def test_fast_green_counterstain(tmp_path: Path) -> None:
    sec = section(seed=4, counterstain="fast_green")
    res = run(sec, tmp_path, {"stain": {"counterstain": "fast_green"}})
    assert rel_err(res, sec, "fibrosis_pct") < 0.05


HUE_SHIFT = BatchShift(sirius_rotation_deg=10, counter_rotation_deg=-8)


@pytest.mark.slow
@pytest.mark.parametrize(("method", "batch"), [("lab", BatchShift()), ("lab", HUE_SHIFT), ("hsv", BatchShift())])
def test_colour_space_fallbacks(method: str, batch: BatchShift, tmp_path: Path) -> None:
    """Colour-only fallbacks: ±25 %. HSV uses a fixed red hue band, so it is not robust to stain
    hue shifts between batches (~30 % error at 10°); Lab's adaptive hue threshold is."""
    sec = section(seed=5, batch=batch)
    res = run(sec, tmp_path, {"collagen": {"method": method}})
    assert rel_err(res, sec, "fibrosis_pct") < 0.25
    assert res.section_summary["collagen_method"] == method
    assert "color_threshold" in res.section_summary


@pytest.mark.slow
def test_tile_size_does_not_change_result(nominal: SyntheticBrightfield, tmp_path: Path) -> None:
    a = run(nominal, tmp_path, {"tiling": {"tile_px": 4096}}).section_summary
    b = run(nominal, tmp_path, {"tiling": {"tile_px": 384, "calibration_tiles": 40}}).section_summary
    assert b["n_tiles"] > 1 == a["n_tiles"]
    assert b["tissue_area_mm2"] == a["tissue_area_mm2"]
    assert b["fibrosis_pct"] == pytest.approx(a["fibrosis_pct"], rel=0.01)


@pytest.mark.slow
def test_mask_downsampling_keeps_accuracy(nominal: SyntheticBrightfield, tmp_path: Path) -> None:
    res = run(nominal, tmp_path, {"tissue": {"max_render_px": 512}})
    assert res.section_summary["mask_downsample"] == 3
    assert rel_err(res, nominal, "tissue_area_mm2") < 0.02
    assert rel_err(res, nominal, "fibrosis_pct") < 0.05
    assert rel_err(res, nominal, "perivascular_fibrosis_pct") < 0.15


# ------------------------------------------------------------------ ROI masks
def _mask(tmp: Path, shape: tuple[int, int], boxes: dict[int, tuple[int, int, int, int]]) -> Path:
    m = np.zeros(shape, np.uint8)
    for code, (y0, y1, x0, x1) in boxes.items():
        m[y0:y1, x0:x1] = code
    path = tmp / "roi.png"
    Image.fromarray(m).save(path)
    return path


@pytest.mark.slow
def test_roi_exclude_and_manual_perivascular(nominal: SyntheticBrightfield, tmp_path: Path) -> None:
    base = run(nominal, tmp_path).section_summary
    # a 200 x 200 px block of interstitial tissue (no lumen, no perivascular zone)
    tis = nominal.regions == TISSUE
    pv = perivascular_zone(nominal.regions == VESSEL_LUMEN, tis, 60.0, nominal.params.pixel_size_um)
    free = tis & ~pv
    y0, x0 = next((y, x) for y in range(0, SIZE - 200, 50) for x in range(0, SIZE - 200, 50)
                  if free[y:y + 200, x:x + 200].all())
    y1, x1 = y0 + 200, x0 + 200
    # half-resolution mask: exclude the block
    roi = _mask(tmp_path, (SIZE // 2, SIZE // 2), {2: (y0 // 2, y1 // 2, x0 // 2, x1 // 2)})
    ex = run(nominal, tmp_path, roi_mask=roi)
    lost = tis[y0:y1, x0:x1].sum() * 0.25 / 1e6
    assert ex.section_summary["excluded_area_mm2"] == pytest.approx(200 * 200 * 0.25 / 1e6, rel=0.02)
    assert base["tissue_area_mm2"] - ex.section_summary["tissue_area_mm2"] == pytest.approx(lost, rel=0.03)
    assert any("ROI" in n for n in ex.notes)

    # code 1 adds a manual perivascular region ("add"); "replace" uses only manual zones
    roi = _mask(tmp_path, (SIZE, SIZE), {1: (y0, y1, x0, x1)})
    add = run(nominal, tmp_path, roi_mask=roi).section_summary
    assert add["perivascular_area_mm2"] == pytest.approx(base["perivascular_area_mm2"] + lost, rel=0.03)
    rep = run(nominal, tmp_path, {"regions": {"roi_mask_mode": "replace"}}, roi_mask=roi).section_summary
    assert rep["perivascular_area_mm2"] == pytest.approx(lost, rel=0.03)
    assert rep["tissue_area_mm2"] == pytest.approx(base["tissue_area_mm2"], rel=1e-6)


def test_roi_mask_aspect_ratio_checked(tmp_path: Path) -> None:
    path = _mask(tmp_path, (100, 300), {})
    with pytest.raises(ValueError, match="aspect"):
        load_roi_mask(path, (200, 200))


@pytest.mark.slow
def test_rejects_non_rgb(nominal: SyntheticBrightfield, tmp_path: Path) -> None:
    img, info, smp = as_input(nominal)
    info = info.model_copy(update={"is_rgb": False})
    with pytest.raises(PluginError, match="RGB"):
        SiriusRedAnalyzer().analyze(img, info, smp, tmp_path)


def test_registered_and_strict_params() -> None:
    assert get_plugin("Sirius Red") is SiriusRedAnalyzer
    with pytest.raises(ValueError):
        SiriusRedAnalyzer({"collagen": {"treshold": 0.3}})
    cfg = yaml.safe_load(Path(__file__).parents[1].joinpath("configs/sirius_red.params.yaml").read_text())
    assert SiriusRedAnalyzer(cfg).params == SiriusRedAnalyzer().params


# ------------------------------------------------------------------ aggregation + CLI
def test_aggregate_animals_pools_ratios() -> None:
    df = pd.DataFrame({"animal_id": ["a", "a", "b"], "genotype": "WT", "condition": "Chow", "organ": "heart",
                       "stain": "sirius_red", "collagen_area_mm2": [1.0, 3.0, 2.0],
                       "tissue_area_mm2": [10.0, 50.0, 20.0], "fibrosis_pct": [10.0, 6.0, 10.0]})
    out = aggregate_animals(df, SiriusRedAnalyzer.ratio_metrics).set_index("animal_id")
    assert out.loc["a", "n_sections"] == 2
    assert out.loc["a", "fibrosis_pct"] == pytest.approx(8.0)  # mean of sections
    assert out.loc["a", "fibrosis_pct_pooled"] == pytest.approx(100 * 4 / 60)  # area-weighted
    assert out.loc["a", "fibrosis_pct_sd_sections"] == pytest.approx(np.std([10, 6], ddof=1))
    assert np.isnan(out.loc["b", "fibrosis_pct_sd_sections"])


@pytest.fixture(scope="module")
def psr_study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("psr_study")
    res = runner.invoke(app, ["fixtures", str(out), "--stain", "sirius_red", "--animals-per-group", "2",
                              "--sections", "2", "--size", "1024", "--seed", "3"])
    assert res.exit_code == 0, res.output
    return out / "sample_sheet.csv"


@pytest.mark.slow
def test_cli_analyze_sirius_end_to_end(psr_study: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, ["analyze", str(psr_study), "--stain", "sirius_red", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "fibrosis_pct=" in res.output
    sections = pd.read_csv(tmp_path / "sections.csv")
    animals = pd.read_csv(tmp_path / "animals.csv")
    assert len(sections) == 8 and len(animals) == 4
    assert (animals.n_sections == 2).all()
    gt_dir = psr_study.parent / "ground_truth"
    for _, r in sections.iterrows():
        gt = json.loads((gt_dir / f"{r.animal_id}_{r.section_id}.json").read_text())["summary"]
        assert r.fibrosis_pct == pytest.approx(gt["fibrosis_pct"], rel=0.06)
        assert r.tissue_area_mm2 == pytest.approx(gt["tissue_area_mm2"], rel=0.02)
    by_cond = animals.groupby("condition").interstitial_fibrosis_pct_pooled.mean()
    assert by_cond["HFpEF"] > 1.3 * by_cond["Chow"]
    sec_dir = tmp_path / "WT-Chow-01" / "heart_sirius_red_S1"
    assert {"regions.csv", "vessels.parquet", "summary.json", "qc_overview.png"} <= {p.name for p in sec_dir.iterdir()}
    snap = json.loads((tmp_path / "params_sirius_red.json").read_text())
    assert snap["params"]["collagen"]["method"] == "deconvolution"
    assert list((tmp_path / "_runs").glob("analyze_run_*.json"))


@pytest.mark.slow
def test_cli_stain_reference_roundtrip(psr_study: Path, tmp_path: Path) -> None:
    image = sorted(psr_study.parent.glob("WT-Chow-01_*.ome.tif"))[0]
    ref = tmp_path / "ref.yaml"
    res = runner.invoke(app, ["stain-reference", str(image), "--out", str(ref), "--series", "0"])
    assert res.exit_code == 0, res.output
    data = yaml.safe_load(ref.read_text())
    assert data["reference_level"] > 0 and len(data["sirius_vector"]) == 3
    params = tmp_path / "p.yaml"
    params.write_text(yaml.safe_dump({"normalization": {"reference": str(ref)}}))
    out = tmp_path / "out"
    res = runner.invoke(app, ["analyze", str(psr_study), "--stain", "sirius_red", "--out", str(out),
                              "--params", str(params), "--animal", "WT-Chow-01"])
    assert res.exit_code == 0, res.output
    s = pd.read_csv(out / "sections.csv")
    # the reference section itself is normalised to scale 1
    assert s.loc[s.section_id == "S1", "normalization_scale"].iloc[0] == pytest.approx(1.0, abs=0.01)


@pytest.mark.slow
def test_cli_rejects_backend_for_sirius(psr_study: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, ["analyze", str(psr_study), "--stain", "sirius_red", "--out", str(tmp_path),
                              "--backend", "cellpose"])
    assert res.exit_code == 2


@pytest.mark.slow
def test_generator_set_metadata(psr_study: Path) -> None:
    sheet = pd.read_csv(psr_study)
    assert set(sheet.stain) == {"sirius_red"} and len(sheet) == 8
    gts = list((psr_study.parent / "ground_truth").glob("*.json"))
    batches = {json.dumps(json.loads(p.read_text())["summary"]["batch"]) for p in gts}
    assert len(batches) == 4  # one staining batch per animal slide
