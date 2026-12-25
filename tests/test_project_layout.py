"""Project Folder layout (01_analysis … 04_results) and the clean 04_results export."""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from histoai.aggregate.export import export_results, find_analysis_runs
from histoai.cli import app
from histoai.core.engine import analyze_sheet
from histoai.metadata import SampleSheet
from histoai.ui import core


def test_project_paths(tmp_path: Path) -> None:
    p = core.project_paths(tmp_path / "Cohort")
    assert [d.name for d in (p.analysis, p.crops_root, p.models, p.results)] == \
        ["01_analysis", "02_hitl_crops", "03_models", "04_results"]
    assert all(d.is_dir() for d in (p.analysis, p.crops_root, p.models, p.results, p.internal))
    assert p.crops.parent == p.dataset.parent == p.eval.parent == p.crops_root
    assert p.sample_sheet == p.root / "sample_sheet.csv" and p.stain_run("wga_ib4") is None
    assert not core.project_paths(tmp_path / "nope", create=False).root.exists()


@pytest.mark.slow
def test_export_results_layout(study: Path, tmp_path: Path) -> None:
    proj = core.project_paths(tmp_path / "proj")
    sheet = SampleSheet.load(study)
    analyze_sheet(sheet, "wga_ib4", proj.analysis / "wga_ib4", live=False)
    assert proj.stain_run("wga_ib4") == proj.analysis / "wga_ib4"
    runs = find_analysis_runs(proj.analysis)
    r = export_results(runs, proj.results)
    res = proj.results
    top = {p.name for p in res.iterdir()}
    assert top == {"summary_by_animal.csv", "qc_images", "prism_tables", ".internal"}
    summ = pd.read_csv(res / "summary_by_animal.csv")
    n_animals = len({s.animal_id for s in sheet.samples})
    assert len(summ) == n_animals == r["n_animals"]
    for m in ("n_cm_accepted", "n_capillaries_in_roi", "csa_um2_mean", "interstitial_wga_pct"):
        assert f"heart.wga_ib4.{m}" in summ.columns, m
    prism = sorted(p.name for p in (res / "prism_tables").iterdir())
    assert "heart.wga_ib4.n_cm_accepted.csv" in prism and "heart.wga_ib4.n_cm_accepted__animal_ids.csv" in prism
    assert "group_summary.csv" not in prism and all(p.endswith(".csv") for p in prism)
    qc = list((res / "qc_images").glob("*.png"))
    assert len(qc) == r["n_qc_images"] >= len(sheet.samples) and all(q.name.count("__") == 2 for q in qc)
    internal = res / ".internal"
    assert {"manifest.csv", "export.json", "aggregate"} <= {p.name for p in internal.iterdir()}
    assert not list(res.glob("*.parquet")) and list((internal / "aggregate").glob("*.parquet"))
    man = pd.read_csv(internal / "manifest.csv")
    assert set(man.kind) == {"summary", "prism", "prism_ids", "qc"} and all((res / f).exists() for f in man.file)
    assert json.loads((internal / "export.json").read_text())["n_qc_images"] == len(qc)
    # derived folders are rebuilt, never left stale
    (res / "qc_images" / "old.png").write_bytes(b"x")
    export_results(runs, res)
    assert not (res / "qc_images" / "old.png").exists()
    # the download zip holds only deliverables
    names = zipfile.ZipFile(BytesIO(core.results_zip(res))).namelist()
    assert "04_results/summary_by_animal.csv" in names and not any(".internal" in n for n in names)
    loaded = core.load_results(res)
    assert loaded is not None and len(loaded["qc_images"]) == len(qc) and loaded["prism"]


@pytest.mark.slow
def test_export_results_cli(study: Path, tmp_path: Path) -> None:
    run = tmp_path / "a" / "wga_ib4"
    sheet = SampleSheet.load(study)
    analyze_sheet(sheet, "wga_ib4", run, animals=[sheet.samples[0].animal_id], live=False)
    out = tmp_path / "res"
    r = CliRunner().invoke(app, ["export-results", str(tmp_path / "a"), "--out", str(out), "--min-animals", "3"])
    assert r.exit_code == 0, r.output
    assert (out / "summary_by_animal.csv").exists() and "QC images" in r.output
    assert core.export_cmd(tmp_path / "a", out, "Chow_WT,HFpEF_WT")[-2:] == ["--group-order", "Chow_WT,HFpEF_WT"]
    (tmp_path / "empty").mkdir()
    bad = CliRunner().invoke(app, ["export-results", str(tmp_path / "empty"), "--out", str(out / "x")])
    assert bad.exit_code == 2


def test_save_project_sheet_backs_up(study: Path, tmp_path: Path) -> None:
    proj = core.project_paths(tmp_path / "p")
    df = core.load_sheet_for_editing(study)
    path, backup = core.save_project_sheet(df, proj)
    assert path == proj.sample_sheet and backup is None
    _, backup = core.save_project_sheet(df, proj)
    assert backup is not None and backup.parent == proj.internal / "sheet_backups" and backup.read_text()


def _deny(root: Path) -> list[str]:
    return json.loads((root / ".claude" / "settings.json").read_text())["permissions"]["deny"]


def test_project_gets_deny_rules(tmp_path: Path) -> None:
    proj = core.project_paths(tmp_path / "p")
    deny = _deny(proj.root)
    assert all(r.startswith(("Read(", "Edit(")) for r in deny)
    # onay/varsayılan dosyaları ve izin dosyası ajanın dosya araçlarıyla yazılamaz; imza anahtarı okunamaz;
    # aday koşu klasörü (kesit bazında sonuç) okunamaz
    for rule in ("Edit(/.histoai/**)", "Edit(/.claude/**)", "Read(~/.histoai/**)", "Edit(~/.histoai/**)",
                 "Read(/.histoai/candidates/**)"):
        assert rule in deny, rule
    for name in core.PROJECT_SUBDIRS.values():
        assert any(name in r for r in deny), name
    # model kaydı: model.json eğitim hayvanlarını ve veri yolunu tutar, best.json varsayılan modeli seçer (D1)
    assert "Read(/03_models/**)" in deny and "Edit(/03_models/**)" in deny
    assert any(r.endswith(".lif)") for r in deny) and any(r.endswith(".ome.tif)") for r in deny)
    # büyük harfli uzantılar ve zarr dizin deposu ayrı kural olarak kapalı (.TIF, .CZI, .LIF, .ZARR)
    for rule in ("Read(//**/*.TIF)", "Read(//**/*.CZI)", "Read(//**/*.LIF)", "Read(//**/*.OME.TIF)",
                 "Read(//**/*.zarr/**)", "Read(//**/*.ZARR)", "Read(//**/*.ZARR/**)"):
        assert rule in deny, rule


def test_existing_settings_kept_and_no_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "p"
    (root / ".claude").mkdir(parents=True)
    existing = {"model": "x", "permissions": {"allow": ["Bash(ls)"], "deny": ["Read(secret)"]}}
    (root / ".claude" / "settings.json").write_text(json.dumps(existing))
    core.project_paths(root)
    first = json.loads((root / ".claude" / "settings.json").read_text())
    assert first["model"] == "x" and first["permissions"]["allow"] == ["Bash(ls)"]
    assert first["permissions"]["deny"][0] == "Read(secret)" and len(first["permissions"]["deny"]) > 1
    core.project_paths(root)
    assert json.loads((root / ".claude" / "settings.json").read_text()) == first


def test_moved_approval_key_folder_is_denied_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # anahtar ortam değişkeniyle başka klasöre taşınırsa izin dosyası o klasörü de kapatır
    key = tmp_path / "keys" / "approval.key"
    monkeypatch.setenv("HISTOAI_APPROVAL_KEY", str(key))
    deny = _deny(core.project_paths(tmp_path / "p").root)
    posix = key.parent.resolve().as_posix()
    if posix[1:2] == ":":  # Windows: C:/x -> /c/x (Claude Code izin yolu biçimi)
        posix = f"/{posix[0].lower()}{posix[2:]}"
    for tool in ("Read", "Edit"):
        assert f"{tool}(/{posix}/**)" in deny


def test_sample_sheet_and_its_backups_and_jpeg_are_denied(tmp_path: Path) -> None:
    # numune listesi hayvan/kesit kimliği, grup etiketi ve görüntü yolu tutar (P4)
    deny = _deny(core.project_paths(tmp_path / "p").root)
    for rule in ("Read(/sample_sheet.csv)", "Read(/.histoai/sheet_backups/**)", "Read(//**/*.jpeg)"):
        assert rule in deny, rule


def test_agent_cannot_write_into_the_manual_or_analysis_folder(tmp_path: Path) -> None:
    # eval yalnız 05_manual/ tablosunu ve gerçek analiz koşusunu okur; ajan ikisine de yazamamalı (P3)
    deny = _deny(core.project_paths(tmp_path / "p").root)
    assert "Edit(/05_manual/**)" in deny and "Edit(/01_analysis/**)" in deny
