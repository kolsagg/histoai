"""Phase 6: `histoai ui`. The helpers in histoai.ui.core are tested without Streamlit; the
Streamlit page itself is smoke-tested with streamlit.testing (skipped without the [ui] extra)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from histoai.aggregate.master import aggregate_runs
from histoai.cli import app, ui_command
from histoai.metadata import SampleSheet
from histoai.ui import core

runner = CliRunner()
APP = Path(__file__).parents[1] / "src" / "histoai" / "ui" / "app.py"


# ------------------------------------------------------------------ series discovery
def test_find_images(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    for name in ["a.lif", "sub/b.ome.tif", "sub/._a.lif", "notes.txt", "c.TIF"]:
        (tmp_path / name).write_bytes(b"x")
    found = [p.relative_to(tmp_path).as_posix() for p in core.find_images([str(tmp_path)])]
    assert found == ["a.lif", "c.TIF", "sub/b.ome.tif"]
    assert [p.name for p in core.find_images([tmp_path], recursive=False)] == ["a.lif", "c.TIF"]
    assert core.find_images([f'"{tmp_path / "a.lif"}"', ""]) == [tmp_path / "a.lif"]  # pasted with quotes
    with pytest.raises(FileNotFoundError):
        core.find_images([tmp_path / "missing.lif"])


def test_classify_and_filter_series() -> None:
    names = ["Overview", "TileScan 1", "TileScan 1/Merged", "TileScan 2", "Image 3", "Image 4", "Region 5_Merging"]
    sizes = [(4000, 4000), (9000, 9000), (9000, 9000), (8000, 8000), (2048, 2048), (200, 300), (5000, 5000)]
    mosaic = [False, True, False, True, False, False, False]
    kinds = core.classify_series(names, sizes, mosaic)
    assert kinds == ["overview", "tiles (merged exists)", "merged", "tile scan", "image", "overview", "merged"]
    df = pd.DataFrame({"series": names, "file_name": "M01_heart.lif", "kind": kinds,
                       "Y": [s[0] for s in sizes], "X": [s[1] for s in sizes]})
    assert core.filter_series(df).series.tolist() == ["TileScan 1/Merged", "TileScan 2", "Image 3", "Region 5_Merging"]
    assert len(core.filter_series(df, hide_overview=False, hide_unmerged_tiles=False)) == 7
    assert core.filter_series(df, text="tilescan").series.tolist() == ["TileScan 1/Merged", "TileScan 2"]
    assert core.filter_series(df, min_px=6000).series.tolist() == ["TileScan 1/Merged", "TileScan 2"]


def test_list_series_and_thumbnail_cache(study: Path, tmp_path: Path) -> None:
    files = core.find_images([study.parent], recursive=False)
    df, errors = core.list_series(files)
    assert not errors and len(df) == 2 * len(files)  # 2 series per fixture file
    r = df.iloc[0]
    assert r.um_per_px == 0.5 and r.C == 3 and r.Y == 512 and "WGA" in r.channels and r.kind == "image"
    t = core.thumbnail(r.file, int(r.series_index), tmp_path, max_px=128)
    assert t.exists() and t.stat().st_size > 500
    mtime = t.stat().st_mtime_ns
    assert core.thumbnail(r.file, int(r.series_index), tmp_path, max_px=128).stat().st_mtime_ns == mtime  # cached
    bad = tmp_path / "broken.lif"
    bad.write_bytes(b"not a lif")
    df2, errors2 = core.list_series([bad, files[0]])
    assert len(df2) == 2 and len(errors2) == 1 and "broken.lif" in errors2[0]


def test_list_series_real_lif(lif_file: dict) -> None:
    df, errors = core.list_series([lif_file["path"]], channel_order=None)
    assert not errors
    assert df.series.tolist() == ["Section 1", "TileScan 1"]
    assert df.set_index("series").loc["TileScan 1", "kind"] == "tile scan"
    assert df.set_index("series").loc["Section 1", "um_per_px"] == pytest.approx(0.4)


# ------------------------------------------------------------------ sample sheet building
def test_guess_metadata() -> None:
    assert core.guess_metadata("/x/M03_heart_WGA.lif", "TileScan 1/Merged") == \
        {"organ": "heart", "stain": "wga_ib4", "animal_id": "M03"}
    g = core.guess_metadata("Mouse12_eWAT_HE.lif", "Image 2")
    assert g == {"organ": "eWAT", "stain": "adipocyte_area", "animal_id": "Mouse12"}
    assert core.guess_metadata("A7-quad laminin.lif", "Region 1")["stain"] == "laminin_csa"
    assert core.guess_metadata("slide.lif", "PSR 3") == {"stain": "sirius_red"}


def _series_rows(study: Path) -> pd.DataFrame:
    df, _ = core.list_series(core.find_images([study.parent], recursive=False))
    return df


def test_draft_batch_fill_validate_save(study: Path, tmp_path: Path) -> None:
    series = _series_rows(study)
    draft = core.draft_sheet(series.head(4), {"organ": "heart", "stain": "wga_ib4"})
    assert list(draft.columns) == core.SHEET_COLUMNS and draft.keep.all()
    check = core.validate_sheet(draft, check_files=False)
    assert not check.ok and any("missing animal_id, genotype, condition" in e for e in check.errors)
    # two files x two series -> two animals
    filled = core.batch_fill(draft, {"animal_id": "M01", "genotype": "WT", "condition": "Chow"}, rows=[0, 1])
    filled = core.batch_fill(filled, {"animal_id": "M02", "genotype": "Musclin-KO", "condition": "HFpEF"}, rows=[2, 3])
    filled = core.batch_fill(filled, {"genotype": "SHOULD-NOT-APPLY"}, only_empty=True)
    assert filled.genotype.tolist() == ["WT", "WT", "Musclin-KO", "Musclin-KO"]
    filled = core.renumber_sections(filled, overwrite=True)
    assert filled.section_id.tolist() == ["S1", "S2", "S1", "S2"]
    check = core.validate_sheet(filled)
    assert check.ok and len(check.sheet.samples) == 4 and not check.errors
    # an excluded row is ignored; a wrong organ for the stain and conflicting genotypes are reported
    bad = filled.copy()
    bad.loc[0, "organ"] = "quad"
    bad.loc[1, "genotype"] = "Musclin-KO"
    errs = core.validate_sheet(bad).errors
    assert any("conflicting genotype" in e for e in errs)
    bad.loc[1, "genotype"] = "WT"
    assert core.validate_sheet(bad).errors == ["row 1: wga_ib4 does not support organ quad"]
    bad.loc[0, "keep"] = False
    assert core.validate_sheet(bad).ok
    assert not core.validate_sheet(filled.assign(keep=False)).ok
    path = core.save_sheet(filled, tmp_path / "sheets")
    loaded = SampleSheet.load(path)
    assert [s.animal_id for s in loaded.samples] == ["M01", "M01", "M02", "M02"]
    assert "pixel_size_um" not in pd.read_csv(path).columns  # empty optional columns dropped
    with pytest.raises(FileExistsError):
        core.save_sheet(filled, tmp_path / "sheets")
    with pytest.raises(ValueError, match="invalid"):
        core.save_sheet(draft, tmp_path / "sheets2")
    again = core.load_sheet_for_editing(path)
    assert again.keep.all() and core.validate_sheet(again).ok


def test_sample_sheet_from_frame_blank_cells() -> None:
    df = pd.DataFrame([{"animal_id": "M1", "genotype": "WT", "condition": "Chow", "organ": "eWAT",
                        "stain": "Adipocyte Area", "section_id": "S1", "file": "x.lif", "series": "",
                        "pixel_size_um": float("nan"), "channel_order": " "}])
    s = SampleSheet.from_frame(df).samples[0]
    assert s.series is None and s.pixel_size_um is None and s.channel_order is None
    assert s.organ == "adipose" and s.depot == "eWAT" and s.stain == "adipocyte_area"


# ------------------------------------------------------------------ parameters and commands
def test_param_overrides_and_params_file(tmp_path: Path) -> None:
    d = core.param_defaults("wga_ib4")
    assert d["filters.min_enclosing_circle_fill"] == 0.48 and d["filters.min_axis_ratio"] == 0.45
    ov = core.param_overrides("wga_ib4", {**d, "filters.min_enclosing_circle_fill": 0.6})
    assert ov == {"filters": {"min_enclosing_circle_fill": 0.6}}
    assert core.param_overrides("sirius_red", core.param_defaults("sirius_red")) == {}
    with pytest.raises(ValueError):
        core.param_overrides("wga_ib4", {**d, "filters.min_enclosing_circle_fill": 1.5})
    m = core.model_params("laminin_csa", "laminin_csa/quad/v002")
    assert m == {"segmentation": {"backend": "cellpose", "cellpose_model": "registry:laminin_csa/quad/v002"}}
    assert core.model_params("sirius_red", "x") == {} and core.model_params("wga_ib4", "classical") == {}
    merged = core.merge(ov, core.model_params("wga_ib4", "cyto3"))
    assert merged["filters"] == {"min_enclosing_circle_fill": 0.6} and merged["segmentation"]["cellpose_model"] == "cyto3"
    f = core.write_params({"wga_ib4": merged, "sirius_red": {}}, tmp_path / "p.yaml", all_stains=True)
    import yaml

    assert set(yaml.safe_load(f.read_text())) == {"wga_ib4"}
    f = core.write_params({"wga_ib4": merged}, tmp_path / "q.yaml", all_stains=False)
    assert "filters" in yaml.safe_load(f.read_text())
    assert core.write_params({"wga_ib4": {}}, tmp_path / "r.yaml", all_stains=False) is None


def test_command_builders() -> None:
    cmd = core.analyze_cmd(Path("s.csv"), Path("out"), "all", Path("p.yaml"), animals=["M1", "M2"])
    assert cmd[:3] == [sys.executable, "-m", "histoai.cli"]
    assert cmd[3:] == ["analyze", "s.csv", "--stain", "all", "--out", "out", "--params", "p.yaml",
                       "--animal", "M1", "--animal", "M2"]
    a = core.aggregate_cmd([Path("r/wga_ib4"), Path("r/sirius_red")], Path("agg"), "Sham_WT, HFpEF_WT", min_animals=4)
    assert a[3:6] == ["aggregate", "r/wga_ib4", "r/sirius_red"] and a[-2:] == ["--group-order", "Sham_WT,HFpEF_WT"]
    assert "--min-animals" in a and "4" in a
    assert core.is_section_line("WT-Chow-01/S1: csa_um2_mean=210  (3.2s)")
    assert not core.is_section_line("== wga_ib4") and not core.is_section_line("8 sections -> out/sections.csv")


@pytest.mark.slow
def test_ui_analyze_run_streams_progress(study: Path, tmp_path: Path) -> None:
    """The UI's Analyze button path: params file + CLI subprocess + per-section progress lines."""
    out = tmp_path / "run"
    animal = SampleSheet.load(study).samples[0].animal_id
    ov = core.param_overrides("wga_ib4", {**core.param_defaults("wga_ib4"), "filters.min_enclosing_circle_fill": 0.5})
    pfile = core.write_params({"wga_ib4": ov}, out / "_ui_params.yaml", all_stains=True)
    lines: list[str] = []
    rc = core.run_streaming(core.analyze_cmd(study, out, "all", pfile, animals=[animal]), lines.append)
    assert rc == 0, "\n".join(lines)
    n = core.count_sections(study, "all", [animal])
    assert n == 2 and sum(core.is_section_line(x) for x in lines) == n
    snap = json.loads((out / "wga_ib4" / "params_wga_ib4.json").read_text())
    assert snap["params"]["filters"]["min_enclosing_circle_fill"] == 0.5
    assert snap["params"]["filters"]["min_area_um2"] == 100.0  # partial override keeps WGA/IB4 defaults
    runs = core.find_runs(out)
    assert runs == [out / "wga_ib4"]
    qc = core.qc_images(runs[0])
    assert set(qc.animal_id) == {animal} and {"qc_overview", "qc_crop_fullres"} <= set(qc.image) or len(qc) >= 2
    assert len(core.run_sections(runs[0])) == 2
    assert core.run_streaming([sys.executable, "-c", "import sys; print('x'); sys.exit(3)"], lines.append) == 3


def _fake_aggregate(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    runs = []
    for organ, stain, metric in [("heart", "sirius_red", "fibrosis_pct"), ("quad", "laminin_csa", "fiber_csa_um2_mean")]:
        rows = []
        for i, (geno, cond) in enumerate([("WT", "Chow")] * 3 + [("WT", "HFpEF")] * 3 + [("Musclin-KO", "HFpEF")] * 3):
            for s in range(2):
                rows.append({"animal_id": f"A{i}", "genotype": geno, "condition": cond, "organ": organ, "stain": stain,
                             "section_id": f"S{s}", "depot": None, metric: float(i + rng.normal(0, 0.3))})
        d = tmp_path / stain
        d.mkdir()
        pd.DataFrame(rows).to_parquet(d / "sections.parquet")
        pd.DataFrame(rows).to_csv(d / "sections.csv", index=False)
        runs.append(d)
    aggregate_runs(runs, tmp_path / "aggregate", extra_features=["heart.sirius_red.fibrosis_pct",
                                                                  "quad.laminin_csa.fiber_csa_um2_mean"])
    return tmp_path / "aggregate"


def test_aggregate_outputs_for_ui(tmp_path: Path) -> None:
    agg = _fake_aggregate(tmp_path)
    assert core.find_runs(tmp_path) == [tmp_path / "laminin_csa", tmp_path / "sirius_red"]  # aggregate/ excluded
    res = core.load_aggregate(agg)
    assert res["info"]["groups"] == ["Chow_WT", "HFpEF_WT", "HFpEF_MusclinKO"] and len(res["master"]) == 9
    feats = core.readouts(res["master"])
    assert "heart.sirius_red.fibrosis_pct" in feats and not any(f.endswith("_sd_sections") for f in feats)
    d = core.dot_plot_frame(res["master"], "heart.sirius_red.fibrosis_pct", res["info"]["groups"])
    assert len(d) == 9 and d.group.value_counts().to_dict() == {"Chow_WT": 3, "HFpEF_WT": 3, "HFpEF_MusclinKO": 3}
    assert d.groupby("group").x.apply(lambda x: x.round().unique().tolist()).to_dict() == \
        {"Chow_WT": [0.0], "HFpEF_WT": [1.0], "HFpEF_MusclinKO": [2.0]}
    assert res["heatmap"] is not None and res["prism"]


def test_hitl_train_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "dataset.json").write_text(json.dumps({
        "channels": ["Laminin", "DAPI"], "splits": {"A": "train", "B": "val", "C": "train"},
        "items": [{"crop_id": "c1", "stain": "laminin_csa", "organ": "quad"}]}))
    assert core.dataset_summary(ds)["groups_per_split"] == {"train": 2, "val": 1}
    cfg = core.train_config(ds, base_model="cyto3", epochs=5, diameter_um=45.0,
                            base_config=Path(__file__).parents[1] / "configs" / "hitl_train.yaml")
    assert (cfg["stain"], cfg["organ"], cfg["epochs"], cfg["diameter_um"]) == ("laminin_csa", "quad", 5, 45.0)
    for ver, lr in (("4.0.1", 1e-5), ("3.1.0", 0.1)):  # varsayilan kurulu cellpose surumune bagli
        with monkeypatch.context() as m:
            m.setattr("importlib.metadata.version", lambda _name, v=ver: v)
            assert core.train_config(ds)["learning_rate"] == pytest.approx(lr)
            assert core.train_config(ds, learning_rate=3e-4)["learning_rate"] == pytest.approx(3e-4)


# ------------------------------------------------------------------ OS helpers
def test_browse_and_open_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    script = core.osascript_choose("file", 'Pick "lif"', multiple=True, extensions=(".lif",))
    assert 'of type {"lif"}' in script and "multiple selections" in script and '"' not in "Pick 'lif'"
    assert core.osascript_choose("folder", "x") == 'POSIX path of (choose folder with prompt "x")'
    assert core.parse_paths("/Volumes/SSD/a.lif\n\n/Volumes/SSD/b c.lif\n") == ["/Volumes/SSD/a.lif", "/Volumes/SSD/b c.lif"]
    monkeypatch.setattr(core.platform, "system", lambda: "Darwin")
    assert core.open_folder_cmd(Path("/x")) == ["open", "/x"]
    monkeypatch.setattr(core.platform, "system", lambda: "Linux")
    assert core.open_folder_cmd(Path("/x"))[0] == "xdg-open"
    calls = []

    def fake_run(cmd, **kw):  # noqa: ANN001, ANN003, ANN202
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="/data/one.lif\n/data/two.lif\n")

    monkeypatch.setattr(core.subprocess, "run", fake_run)
    assert core.browse("file", "Pick", multiple=True) == ["/data/one.lif", "/data/two.lif"]
    assert calls[-1][0] == sys.executable  # tkinter helper process off macOS
    monkeypatch.setattr(core.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(core.shutil, "which", lambda name: "/usr/bin/osascript")
    core.browse("folder", "Pick")
    assert calls[-1][:2] == ["osascript", "-e"]

    def cancelled(cmd, **kw):  # noqa: ANN001, ANN003, ANN202
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="User canceled.")

    monkeypatch.setattr(core.subprocess, "run", cancelled)
    assert core.browse("file", "Pick") == []

    def broken(cmd, **kw):  # noqa: ANN001, ANN003, ANN202
        raise OSError("no display")

    monkeypatch.setattr(core.subprocess, "run", broken)
    assert core.browse("file", "Pick") == []


def test_ui_cli_command(monkeypatch: pytest.MonkeyPatch) -> None:
    cmd = ui_command(8600, open_browser=False)
    assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"] and Path(cmd[4]) == APP
    assert "--theme.base=dark" in cmd and "--server.address=localhost" in cmd and "--server.headless=true" in cmd
    assert "--browser.gatherUsageStats=false" in cmd and "--server.port=8600" in cmd
    assert "--theme.base=light" in ui_command(theme="light")
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "streamlit" else real(name, *a))
    res = runner.invoke(app, ["ui"])
    assert res.exit_code == 2 and "[ui]" in res.output


def test_extras_declared() -> None:
    import tomllib

    extras = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert any(d.startswith("streamlit") for d in extras["ui"])
    assert any(d.startswith("PyQt6") for d in extras["gui"]) and not any("pyqt5" in d.lower() for d in extras["gui"])
    assert "streamlit" not in " ".join(tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
                                       ["project"]["dependencies"])


# ------------------------------------------------------------------ the Streamlit page (needs [ui])
@pytest.fixture
def apptest():  # noqa: ANN201
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def make() -> AppTest:
        at = AppTest.from_file(str(APP), default_timeout=180)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        return at

    return make


def _button(at, label: str):  # noqa: ANN001, ANN202
    return next(b for b in at.button if b.label.startswith(label))


def test_app_tab1_list_series_and_sheet(apptest, study: Path, tmp_path: Path) -> None:  # noqa: ANN001
    at = apptest()
    assert [t.label for t in at.tabs] == ["1 · Images & sample sheet", "2 · Analyze & QC", "3 · Train (HITL)",
                                          "4 · Results"]
    assert any(e.label == "Advanced settings" for e in at.expander)
    proj = tmp_path / "proj"
    at.session_state["project"] = str(proj)
    at.session_state["t1_folder"] = str(study.parent)
    at.session_state["t1_rec"] = False  # ground_truth/ label images live in a sub-folder
    at.run()
    assert all((proj / d).is_dir() for d in ("01_analysis", "02_hitl_crops", "03_models", "04_results"))
    _button(at, "List series").click().run()
    assert not at.exception, [e.value for e in at.exception]
    df = at.session_state["series_df"]
    assert len(df) == 8 and (df.kind == "image").all()
    assert any(b.label.startswith("➕ Add 0 selected") for b in at.button)
    # the editable sheet: rows with missing metadata are reported, completed rows validate
    draft = core.draft_sheet(df.head(2), {"organ": "heart", "stain": "wga_ib4"})
    at.session_state["sheet_base"] = draft
    at.run()
    assert any("missing animal_id" in e.value for e in at.error)
    at.session_state["sheet_base"] = core.batch_fill(draft, {"animal_id": "M1", "genotype": "WT", "condition": "Chow"})
    at.session_state["sheet_v"] = 1
    at.run()
    assert any(s.value.startswith("Valid: 2 sections, 1 animals") for s in at.success), [e.value for e in at.error]
    _button(at, "💾 Save sample_sheet.csv").click().run()
    assert (proj / "sample_sheet.csv").exists()
    _button(at, "💾 Save sample_sheet.csv").click().run()  # second save keeps a backup of the first
    assert len(list((proj / ".histoai" / "sheet_backups").glob("*.csv"))) == 1
    # a custom folder (Advanced settings) still works and is preselected in tabs 2 and 3
    at.session_state["t1_save_dir"] = str(tmp_path)
    at.run()
    _button(at, "💾 Save").click().run()
    assert (tmp_path / "sample_sheet.csv").exists()
    assert at.session_state["t2_sheet"] == str(tmp_path / "sample_sheet.csv")


@pytest.mark.slow
def test_app_tab2_runs_in_project_and_shows_qc(apptest, study: Path, tmp_path: Path) -> None:  # noqa: ANN001
    proj = core.project_paths(tmp_path / "proj")
    animal = SampleSheet.load(study).samples[0].animal_id
    assert core.run_streaming(core.analyze_cmd(study, proj.analysis, "wga_ib4", animals=[animal]), lambda _: None) == 0
    at = apptest()
    at.session_state["project"] = str(proj.root)
    at.session_state["t2_sheet"] = str(study)  # Advanced override; default is <project>/sample_sheet.csv
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(b.label == "▶ Run analysis · 8 sections" for b in at.button)
    labels = [n.label for n in at.number_input]
    assert "Min enclosing-circle fill" in labels and "Max CM area (µm²)" in labels  # inside Advanced settings
    assert any(s.label == "Segmentation model (wga_ib4)" for s in at.selectbox)
    assert any(s.label == "Require central DAPI nucleus" for s in at.selectbox)
    assert len(at.get("image")) >= 1  # QC images of 01_analysis, no path typed
    assert not any(c.value.startswith("histoai analyze") for c in at.code)  # CLI previews hidden by default


def test_app_tab4_export_view(apptest, tmp_path: Path) -> None:  # noqa: ANN001
    proj = core.project_paths(tmp_path / "proj")
    _fake_aggregate(proj.analysis)
    from histoai.aggregate.export import export_results

    export_results(core.find_runs(proj.analysis), proj.results)
    at = apptest()
    at.session_state["project"] = str(proj.root)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert {m.label: m.value for m in at.metric} == {"Animals": "9", "Sections": "36", "Groups": "3", "QC images": "0"}
    assert any(s.label == "Dot plot (one dot per animal)" for s in at.selectbox)
    assert any(b.label == "📦 Export final tables" for b in at.button)
