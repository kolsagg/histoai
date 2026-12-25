"""Phase 4 HITL loop, headless: crop export -> simulated correction -> dataset split ->
mocked Cellpose fine-tune -> registry -> eval -> analyze --model, plus the ROI round-trip into
Sirius Red. Live Napari / Cellpose tests are skipped when those packages are missing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import fake_cellpose
import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml
from typer.testing import CliRunner

from histoai.cli import app
from histoai.core.engine import analyze_sheet
from histoai.hitl.crops import CORRECTED, PRED, export_crops
from histoai.hitl.dataset import assign_splits, check_no_leakage, import_corrections
from histoai.hitl.metrics import match_instances
from histoai.hitl.registry import ModelRegistry, is_registry_ref
from histoai.hitl.review import CropReviewSession
from histoai.hitl.roi import RoiSession, save_roi_mask, set_sheet_roi
from histoai.hitl.train import TrainConfig, train_model
from histoai.metadata import SampleSheet

runner = CliRunner()
CROP_UM = 100.0  # 200 px crops on the 512 px fixture sections -> 2 x 2 candidate grid


def correct_with_ground_truth(crops: Path, sheet: Path, only: set[str] | None = None) -> int:
    """Simulated human correction: replace each prediction by the true labels of that crop."""
    gt_dir = sheet.parent / "ground_truth"
    session = CropReviewSession(crops)
    n = 0
    for _ in range(len(session.crop_ids)):
        m = session.meta()
        if only is None or m["animal_id"] in only:
            gt = tifffile.imread(gt_dir / f"{m['animal_id']}_{m['section_id']}_labels.tif")
            y, x, s = m["y0"], m["x0"], m["size_px"]
            session.save(gt[y:y + s, x:x + s])
            n += 1
        session.go(1)
    return n


@pytest.fixture(scope="module")
def crops(study: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("crops")
    export_crops(SampleSheet.load(study), "wga_ib4", out, per_section=2, crop_um=CROP_UM, min_objects=5, seed=3)
    return out


@pytest.fixture
def fake_cp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModelRegistry:
    fake_cellpose.install(monkeypatch)
    monkeypatch.setenv("HISTOAI_MODELS_DIR", str(tmp_path / "models"))
    return ModelRegistry(tmp_path / "models")


# ------------------------------------------------------------------ crops
@pytest.mark.slow
def test_export_crops_layout_and_reproducibility(crops: Path, study: Path, tmp_path: Path) -> None:
    m = pd.read_csv(crops / "manifest.csv")
    assert 12 <= len(m) <= 16 and m.animal_id.nunique() == 4  # <= 8 sections x 2 (crops need >= 5 cells)
    assert m.groupby(["animal_id", "section_id"]).size().max() == 2
    assert (m.size_px == 200).all() and (m.n_pred_objects >= 5).all()
    row = m.iloc[0]
    d = crops / row.crop_id
    img, pred = tifffile.imread(d / "image.tif"), tifffile.imread(d / PRED)
    assert img.shape == (3, 200, 200) and img.dtype == np.uint16
    assert pred.shape == (200, 200) and pred.max() == row.n_pred_objects
    assert np.array_equal(np.unique(pred), np.arange(pred.max() + 1))  # sequential labels
    meta = json.loads((d / "meta.json").read_text())
    assert meta["channels"] == ["WGA", "IB4", "DAPI"] and meta["pixel_size_um"] == 0.5
    assert meta["predictor"]["backend"] == "classical" and meta["genotype"] and meta["condition"]
    assert (crops / "export.json").exists() and list((crops / "_runs").glob("*.json"))
    again = export_crops(SampleSheet.load(study), "wga_ib4", tmp_path / "a", per_section=2, crop_um=CROP_UM,
                         min_objects=5, seed=3)
    assert sorted(again.crop_id) == sorted(m.crop_id)
    other = export_crops(SampleSheet.load(study), "wga_ib4", tmp_path / "b", per_section=2, crop_um=CROP_UM,
                         min_objects=5, seed=4)
    assert sorted(other.crop_id) != sorted(m.crop_id)


def test_export_crops_rejects_region_only_plugin(study: Path, tmp_path: Path) -> None:
    sheet = SampleSheet.load(study)
    for s in sheet.samples:
        s.stain = "sirius_red"
    with pytest.raises(ValueError, match="roi"):
        export_crops(sheet, "sirius_red", tmp_path)


def test_review_session_save_validates(crops: Path) -> None:
    s = CropReviewSession(crops)
    lab = s.labels_to_edit()
    assert np.array_equal(lab, s.prediction())
    lab[lab == 3] = 999  # gaps in label ids are fine: saved masks are relabelled
    path = s.save(lab.astype(np.float32))
    saved = tifffile.imread(path)
    assert saved.dtype == np.int32 and saved.max() == s.prediction().max()
    assert np.array_equal(s.labels_to_edit(), saved)
    with pytest.raises(ValueError, match="shape"):
        s.save(lab[:10])
    with pytest.raises(ValueError, match="integer"):
        s.save(lab + 0.5)
    path.unlink()


# ------------------------------------------------------------------ dataset splits
def test_assign_splits_stable_and_never_empty() -> None:
    a = assign_splits(["m1", "m2", "m3", "m4"], val_fraction=0.25, seed=0)
    assert sorted(a.values()).count("val") == 1
    assert assign_splits(["m4", "m3", "m2", "m1"], val_fraction=0.25, seed=0) == a
    grown = assign_splits(["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"], val_fraction=0.25, seed=0, existing=a)
    assert all(grown[g] == a[g] for g in a)  # earlier animals never move
    assert set(assign_splits(["x", "y"], val_fraction=0.01, seed=1).values()) == {"train", "val"}
    assert set(assign_splits(["x", "y"], val_fraction=0.99, seed=1).values()) == {"train", "val"}


def test_import_corrections_animal_level_split(crops: Path, study: Path, tmp_path: Path) -> None:
    animals = sorted(pd.read_csv(crops / "manifest.csv").animal_id.unique())
    work = tmp_path / "crops"
    shutil.copytree(crops, work)
    # first batch: 2 animals corrected; then the other 2
    correct_with_ground_truth(work, study, only=set(animals[:2]))
    ds = tmp_path / "ds"
    r1 = import_corrections(work, ds, val_fraction=0.5, seed=0)
    assert r1["added"] + len(r1["skipped_uncorrected"]) == len(pd.read_csv(work / "manifest.csv"))
    assert r1["added"] >= 6
    correct_with_ground_truth(work, study, only=set(animals[2:]))
    r2 = import_corrections(work, ds, val_fraction=0.5, seed=0)
    meta = json.loads((ds / "dataset.json").read_text())
    check_no_leakage(meta)
    n = len(pd.read_csv(work / "manifest.csv"))
    assert len(meta["items"]) == n and r2["n_train"] + r2["n_val"] == n
    assert all(r2["splits"][a] == r1["splits"][a] for a in animals[:2])
    for i in meta["items"]:
        assert i["split"] == meta["splits"][i["animal_id"]]
        assert (ds / i["split"] / f"{i['crop_id']}_masks.tif").exists()
    assert {i["split"] for i in meta["items"]} == {"train", "val"}
    # same inputs, fresh directory, imported in one go -> same assignment for this seed
    r3 = import_corrections(work, tmp_path / "ds2", val_fraction=0.5, seed=0)
    assert r3["n_val"] >= 1 and r3["n_train"] >= 1
    with pytest.raises(ValueError, match="seed"):
        import_corrections(work, ds, val_fraction=0.5, seed=1)


def test_import_from_separate_masks_dir(crops: Path, tmp_path: Path) -> None:
    masks = tmp_path / "masks"
    masks.mkdir()
    m = pd.read_csv(crops / "manifest.csv")
    for cid in m.crop_id[:4]:
        tifffile.imwrite(masks / f"{cid}.tif", tifffile.imread(crops / cid / PRED))
    r = import_corrections(crops, tmp_path / "ds", masks_dir=masks, val_fraction=0.5)
    assert r["added"] == 4
    tifffile.imwrite(masks / f"{m.crop_id[5]}.tif", np.zeros((50, 50), np.int32))
    with pytest.raises(ValueError, match="shape"):
        import_corrections(crops, tmp_path / "ds", masks_dir=masks, val_fraction=0.5)


# ------------------------------------------------------------------ metrics
def test_match_instances_nonsequential_labels() -> None:
    gt = np.zeros((40, 40), np.int32)
    gt[2:12, 2:12], gt[20:30, 20:30], gt[2:12, 25:35] = 1, 5, 9  # bosluklu etiketler
    pred = np.zeros_like(gt)
    pred[2:12, 2:12], pred[20:30, 20:30], pred[35:39, 35:39] = 3, 7, 20
    r = match_instances(gt, pred)
    assert (r["n_gt"], r["n_pred"]) == (3, 3)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["f1"] == pytest.approx(2 * 2 / (2 * 2 + 2))


def test_match_instances() -> None:
    gt = np.zeros((40, 40), np.int32)
    gt[2:12, 2:12], gt[20:30, 20:30], gt[2:12, 25:35] = 1, 2, 3
    perfect = match_instances(gt, gt)
    assert perfect["f1"] == 1.0 and perfect["mean_matched_iou"] == 1.0 and perfect["mean_area_rel_err"] == 0
    pred = np.zeros_like(gt)
    pred[2:12, 2:12] = 1  # exact
    pred[21:30, 20:30] = 2  # IoU 0.9
    pred[35:39, 35:39] = 3  # false positive; gt 3 missed
    r = match_instances(gt, pred)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["f1"] == pytest.approx(2 * 2 / (2 * 2 + 2))
    assert r["mean_matched_iou"] == pytest.approx((1 + 0.9) / 2)
    assert match_instances(gt, np.zeros_like(gt))["recall"] == 0


# ------------------------------------------------------------------ train / registry / eval / analyze
@pytest.fixture(scope="module")
def dataset(crops: Path, study: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    work = tmp_path_factory.mktemp("crops_corrected") / "crops"
    shutil.copytree(crops, work)
    correct_with_ground_truth(work, study)
    ds = work.parent / "dataset"
    import_corrections(work, ds, val_fraction=0.5, seed=0)
    return ds


def test_train_registers_versioned_model(dataset: Path, fake_cp: ModelRegistry) -> None:
    cfg = TrainConfig(epochs=7, base_model="cyto3", device="auto", notes="test")
    mv = train_model(dataset, cfg, fake_cp)
    assert mv.ref == "wga_ib4/heart/v001" and mv.path == fake_cp.root / "wga_ib4" / "heart" / "v001"
    info = json.loads((mv.path / "model.json").read_text())
    assert info["training_config"]["epochs"] == 7 and info["diameter_um"] == 18.0
    assert info["device"]["name"] == "cpu" and info["base_model"]["model"] == "cyto3"
    n_items = len(json.loads((dataset / "dataset.json").read_text())["items"])
    assert info["dataset"]["n_train"] + info["dataset"]["n_val"] == n_items
    assert not set(info["dataset"]["train_groups"]) & set(info["dataset"]["val_groups"])
    assert len(info["losses"]["train_losses"]) == 7 and len(info["dataset"]["fingerprint"]) == 64
    call = fake_cellpose.CALLS["train"][-1]
    assert call["n_train"] == info["dataset"]["n_train"] and call["n_test"] == info["dataset"]["n_val"]
    mv.verify()
    # second run -> v002 (fine-tuned from v001); "latest" resolves to it; v001 untouched
    mv2 = train_model(dataset, cfg.model_copy(update={"base_model": "wga_ib4/heart/v001"}), fake_cp)
    assert mv2.ref == "wga_ib4/heart/v002" and fake_cp.resolve("wga_ib4/heart/latest").ref == mv2.ref
    assert mv2.info["base_model"]["model_ref"] == "wga_ib4/heart/v001"
    assert [m.version for m in fake_cp.all()] == ["v001", "v002"]
    mv.weights.write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        fake_cp.resolve("wga_ib4/heart/v001").verify()


def test_registry_refs() -> None:
    assert is_registry_ref("wga_ib4/heart/v003") and is_registry_ref("registry:wga_ib4/heart/latest")
    assert not is_registry_ref("cyto3") and not is_registry_ref("/tmp/model")
    with pytest.raises(KeyError):
        ModelRegistry(Path("/nonexistent")).resolve("wga_ib4/heart/latest")


def test_eval_ranks_finetuned_above_offtheshelf(dataset: Path, fake_cp: ModelRegistry, tmp_path: Path) -> None:
    mv = train_model(dataset, TrainConfig(epochs=3), fake_cp)
    res = runner.invoke(app, ["hitl", "eval", str(dataset), "--out", str(tmp_path / "eval"),
                              "--baseline", "classical", "--baseline", "cyto3", "--model", mv.ref])
    assert res.exit_code == 0, res.output
    s = pd.read_csv(tmp_path / "eval" / "eval_summary.csv").set_index("model")
    assert set(s.index) == {"classical", "cyto3", mv.ref}
    # the fake fine-tuned model reproduces the classical watershed; the fake "cyto3" erodes it
    assert s.loc[mv.ref, "f1"] == pytest.approx(s.loc["classical", "f1"])
    assert s.loc[mv.ref, "f1"] > s.loc["cyto3", "f1"]
    assert s.loc[mv.ref, "mean_matched_iou"] > s.loc["cyto3", "mean_matched_iou"] + 0.1
    assert s.loc[mv.ref, "mean_matched_iou"] > 0.8
    pngs = list((tmp_path / "eval").glob("compare_*.png"))
    assert pngs and len(pngs) == s.loc[mv.ref, "n_crops"]
    per_crop = pd.read_csv(tmp_path / "eval" / "eval_per_crop.csv")
    ds = json.loads((dataset / "dataset.json").read_text())
    val_animals = {a for a, sp in ds["splits"].items() if sp == "val"}
    assert set(per_crop.animal_id) <= val_animals  # evaluated only on held-out animals
    evals = fake_cp.resolve(mv.ref).info["evaluations"]
    assert evals[-1]["metrics"]["f1"] == pytest.approx(s.loc[mv.ref, "f1"])
    res = runner.invoke(app, ["hitl", "models"])
    assert mv.ref in res.output and "F1" in res.output


@pytest.mark.slow
def test_analyze_with_registered_model(dataset: Path, fake_cp: ModelRegistry, study: Path, tmp_path: Path) -> None:
    train_model(dataset, TrainConfig(epochs=2, diameter_um=17.0), fake_cp)
    out = tmp_path / "run"
    res = runner.invoke(app, ["analyze", str(study), "--out", str(out), "--animal", "WT-Chow-01",
                              "--model", "wga_ib4/heart/latest"])
    assert res.exit_code == 0, res.output
    snap = json.loads((out / "params_wga_ib4.json").read_text())["params"]["segmentation"]
    assert snap["backend"] == "cellpose" and snap["cellpose_model"] == "registry:wga_ib4/heart/v001"
    summ = json.loads(next(out.glob("WT-Chow-01/*/summary.json")).read_text())
    assert summ["model_ref"] == "wga_ib4/heart/v001" and summ["diameter_um"] == 17.0
    assert summ["weights_sha256"] and summ["n_cm_accepted"] > 20
    assert fake_cellpose.CALLS["eval"][-1]["diameter"] == pytest.approx(17.0 / 0.5)
    res = runner.invoke(app, ["analyze", str(study), "--out", str(out), "--model", "wga_ib4/heart/v009"])
    assert res.exit_code == 2


def test_cli_full_loop(study: Path, fake_cp: ModelRegistry, tmp_path: Path) -> None:
    crops = tmp_path / "crops"
    res = runner.invoke(app, ["hitl", "export-crops", str(study), "--out", str(crops), "--per-section", "1",
                              "--crop-um", str(CROP_UM), "--min-objects", "5"])
    assert res.exit_code == 0, res.output
    correct_with_ground_truth(crops, study)
    res = runner.invoke(app, ["hitl", "import", str(crops), "--dataset", str(tmp_path / "ds"), "--val-fraction", "0.5"])
    assert res.exit_code == 0 and "train" in res.output, res.output
    cfg = tmp_path / "train.yaml"
    cfg.write_text(Path(__file__).parents[1].joinpath("configs/hitl_train.yaml").read_text())
    res = runner.invoke(app, ["hitl", "train", str(tmp_path / "ds"), "--config", str(cfg), "--epochs", "2"])
    assert res.exit_code == 0 and "wga_ib4/heart/v001" in res.output, res.output


def test_train_inside_project_registers_under_project_models(dataset: Path, fake_cp: ModelRegistry,
                                                             monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # proje içindeki veri kümesi: ortam değişkeni yoksa kayıt <proje>/03_models olur, çalışma klasörüne ./models değil
    monkeypatch.delenv("HISTOAI_MODELS_DIR")
    proj = tmp_path / "proj"
    ds = proj / "04_hitl" / "dataset"
    shutil.copytree(dataset, ds)
    (proj / "sample_sheet.csv").write_text("x\n")
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    res = runner.invoke(app, ["hitl", "train", str(ds), "--epochs", "2"])
    assert res.exit_code == 0 and "wga_ib4/heart/v001" in res.output, res.output
    assert (proj / "03_models" / "wga_ib4").exists() and not (elsewhere / "models").exists()
    res = runner.invoke(app, ["hitl", "train", str(ds), "--epochs", "2", "--models-dir", str(tmp_path / "explicit")])
    assert res.exit_code == 0 and (tmp_path / "explicit" / "wga_ib4").exists()


@pytest.mark.slow
def test_export_from_run_uses_run_params(study: Path, tmp_path: Path) -> None:
    run = tmp_path / "run"
    analyze_sheet(SampleSheet.load(study), "wga_ib4", run, params={"segmentation": {"h_maxima_um": 2.5}},
                  animals=["WT-Chow-01"])
    res = runner.invoke(app, ["hitl", "export-crops", str(study), "--out", str(tmp_path / "c"), "--run", str(run),
                              "--animal", "WT-Chow-01", "--per-section", "1", "--crop-um", str(CROP_UM)])
    assert res.exit_code == 0, res.output
    exp = json.loads((tmp_path / "c" / "export.json").read_text())
    assert exp["params"]["segmentation"]["h_maxima_um"] == 2.5


# ------------------------------------------------------------------ ROI masks -> Sirius Red
@pytest.fixture(scope="module")
def psr_sheet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("psr")
    res = runner.invoke(app, ["fixtures", str(out), "--stain", "sirius_red", "--animals-per-group", "1",
                              "--sections", "1", "--size", "1024", "--seed", "2"])
    assert res.exit_code == 0, res.output
    return out / "sample_sheet.csv"


@pytest.mark.slow
def test_roi_mask_roundtrip_into_sirius_red(psr_sheet: Path, tmp_path: Path) -> None:
    sheet_path = tmp_path / "sheet.csv"
    shutil.copy(psr_sheet, sheet_path)
    df = pd.read_csv(sheet_path)
    df["file"] = [str((psr_sheet.parent / f).resolve()) for f in df.file]
    df.to_csv(sheet_path, index=False)
    sample = SampleSheet.load(sheet_path).samples[0]
    base = analyze_sheet(SampleSheet.load(sheet_path), "sirius_red", tmp_path / "base").iloc[0]

    session = RoiSession(sheet_path, sample, max_px=256)  # mask at 1/4 resolution
    assert session.preview.shape == (256, 256, 3) and session.factor == 4
    session.mask[200:240, 20:60] = 2  # exclude a 160 x 160 px block of the full image
    path = session.save()
    assert path.suffix == ".png" and path.parent.name == "roi_masks"
    assert (sheet_path.with_suffix(".csv.bak")).exists()
    reloaded = SampleSheet.load(sheet_path).samples[0]
    assert reloaded.roi_mask == path.resolve()
    assert pd.read_csv(sheet_path).roi_mask[0] == "roi_masks/" + path.name  # relative to the sheet

    res = analyze_sheet(SampleSheet.load(sheet_path), "sirius_red", tmp_path / "roi").iloc[0]
    assert res.excluded_area_mm2 == pytest.approx(160 * 160 * 0.25 / 1e6, rel=0.01)
    assert res.tissue_area_mm2 < base.tissue_area_mm2
    assert "ROI" in res.notes
    # reopening the section loads the saved mask for further editing
    again = RoiSession(sheet_path, reloaded, max_px=256)
    assert (again.mask == 2).sum() == 40 * 40


def test_roi_mask_validation_and_yaml_sheet(psr_sheet: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="codes"):
        save_roi_mask(np.full((10, 10), 3, np.uint8), tmp_path / "x.png")
    rows = pd.read_csv(psr_sheet).to_dict("records")
    for r in rows:
        r["file"] = str((psr_sheet.parent / r["file"]).resolve())
    ysheet = tmp_path / "sheet.yaml"
    ysheet.write_text(yaml.safe_dump({"samples": rows}))
    sample = SampleSheet.load(ysheet).samples[0]
    mask = save_roi_mask(np.ones((64, 64), np.uint8), tmp_path / "m" / "roi.png")
    set_sheet_roi(ysheet, sample, mask)
    assert SampleSheet.load(ysheet).samples[0].roi_mask == mask.resolve()


# ------------------------------------------------------------------ optional live GUI / Cellpose
def test_gui_extra_missing_message(crops: Path) -> None:
    try:
        import napari  # noqa: F401
    except ImportError:
        from histoai.hitl.napari_widget import launch_crop_review

        with pytest.raises(ImportError, match=r"\[gui\]"):
            launch_crop_review(crops)
    else:
        pytest.skip("napari installed: covered by the live widget test")


def test_napari_widgets_live(crops: Path, psr_sheet: Path, tmp_path: Path) -> None:
    napari = pytest.importorskip("napari")
    pytest.importorskip("magicgui")
    from histoai.hitl.napari_widget import crop_review_widget, roi_widget

    work = tmp_path / "crops"
    shutil.copytree(crops, work)
    viewer = napari.Viewer(show=False)
    try:
        session = CropReviewSession(work)
        w = crop_review_widget(viewer, session)
        assert "corrected (edit me)" in [layer.name for layer in viewer.layers]
        viewer.layers["corrected (edit me)"].data[:5, :5] = 0
        w[2].clicked.emit()  # "Save corrected" (w[0] = info, w[1] = "Save corrected + next")
        assert (work / session.crop_id / CORRECTED).exists()
        sheet = tmp_path / "s.csv"
        df = pd.read_csv(psr_sheet)
        df["file"] = [str((psr_sheet.parent / f).resolve()) for f in df.file]
        df.to_csv(sheet, index=False)
        rs = RoiSession(sheet, SampleSheet.load(sheet).samples[0], max_px=256)
        rw = roi_widget(viewer, [rs])
        viewer.layers["roi (1 perivascular, 2 exclude)"].data[10:20, 10:20] = 2
        rw[3].clicked.emit()  # "Save ROI"
        assert SampleSheet.load(sheet).samples[0].roi_mask is not None
    finally:
        viewer.close()


def test_real_cellpose_smoke(crops: Path) -> None:
    pytest.importorskip("cellpose")
    pytest.importorskip("torch")
    from histoai.hitl import cellpose_backend as cb

    model = cb.load_model(cb.resolve_model("cyto3"), "cpu")
    img = tifffile.imread(next(crops.glob("*/image.tif")))[0]
    lab = cb.predict(model, img, diameter_px=36)
    assert lab.shape == img.shape and lab.dtype == np.int32
