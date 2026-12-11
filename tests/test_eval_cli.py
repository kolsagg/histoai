"""``histoai eval template | compare`` (#5): elle ölçüm şablonu, sütun eşleme, karşılaştırma zarfı."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.cli import app
from histoai.eval.project import read_manual

runner = CliRunner()


def test_template_writes_documented_columns_into_manual_folder(tmp_path: Path) -> None:
    res = runner.invoke(app, ["eval", "template", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.stdout
    env = json.loads(res.stdout)
    assert env["ok"] is True and env["command"] == "eval template" and res.stderr == ""
    assert env["summary"]["columns"] == ["hayvan", "kesit", "ölçüm", "değer", "tekrar"]
    assert env["summary"]["files_written"] == 2
    csv = tmp_path / "05_manual" / "manual_measurements.csv"
    assert list(pd.read_csv(csv, encoding="utf-8-sig").columns) == ["hayvan", "kesit", "ölçüm", "değer", "tekrar"]
    assert (tmp_path / "05_manual" / "columns.yaml").is_file()


def test_template_never_overwrites_filled_manual_table(tmp_path: Path) -> None:
    runner.invoke(app, ["eval", "template", str(tmp_path)])
    csv = tmp_path / "05_manual" / "manual_measurements.csv"
    csv.write_text("hayvan,kesit,ölçüm,değer\nA,S1,csa,1\n", encoding="utf-8")
    res = runner.invoke(app, ["eval", "template", str(tmp_path), "--json"])
    assert json.loads(res.stdout)["summary"]["files_written"] == 0
    assert "A,S1,csa,1" in csv.read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- compare
def _make(root: Path, animals: int = 8, sections: int = 2) -> dict:
    """Sentetik proje: elle yazılmış ``sections.csv`` (CSA sabit %30 fazla, kapiller yoğunluk %10 az),
    numune listesi ve araştırmacı başlıklı elle ölçüm tablosu."""
    ids = [(f"M{a:02d}", f"S{s}") for a in range(1, animals + 1) for s in range(1, sections + 1)]
    rng = np.random.default_rng(1)
    csa, cap = rng.normal(400, 60, len(ids)), rng.normal(2500, 300, len(ids))
    sheet = root / "sample_sheet.csv"
    base = pd.DataFrame({"animal_id": [a for a, _ in ids], "section_id": [s for _, s in ids],
                         "genotype": "Musclin-KO", "condition": "HFpEF", "organ": "heart", "stain": "wga_ib4"})
    base.assign(file=[f"img_{a}_{s}.lif" for a, s in ids]).to_csv(sheet, index=False)
    run = root / "01_analysis"
    run.mkdir()
    base.assign(csa_um2_mean=csa * 1.3, capillary_density_per_mm2=cap * 0.9).to_csv(run / "sections.csv", index=False)
    # Türkçe Excel biçimi: ';' ayırıcı, ondalık virgül, kendi başlık ve ölçüm adları
    lines = ["Mouse;Slide;Parameter;Value"]
    for (a, s), x, c in zip(ids, csa, cap, strict=True):
        lines += [f"{a};{s};CSA (um2);{x:.6f}".replace(".", ","), f"{a};{s};Cap density;{c:.6f}".replace(".", ",")]
    lines += [f"{ids[0][0]};{ids[0][1]};Nuclei;12,5",  # eşlenmemiş ölçüm
              f"{ids[0][0]};{ids[0][1]};CSA (um2);"]  # boş değer: atlanır
    manual_dir = root / "05_manual"
    manual_dir.mkdir()
    (manual_dir / "manual_measurements.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    colmap = manual_dir / "benim_eslemem.yaml"
    colmap.write_text("columns: {hayvan: Mouse, kesit: Slide, ölçüm: Parameter, değer: Value}\n"
                      "measurements: {'CSA (um2)': csa, 'Cap density': capillary_density}\n", encoding="utf-8")
    return {"root": root, "map": colmap, "sheet": sheet, "run": run}


@pytest.fixture
def project(tmp_path: Path) -> dict:
    return _make(tmp_path)


def _compare(p: dict, *extra: str):
    return runner.invoke(app, ["eval", "compare", str(p["root"]), "--map", str(p["map"]), *extra, "--json"])


def _safe(p: dict, res) -> dict:  # noqa: ANN001
    """Gizlilik denetimi: kimlik, yol, kesit/hayvan bazında program ve elle ölçüm değeri yok."""
    return assert_agent_safe(res.stdout, p["sheet"], run_dirs=[p["run"]], extra_paths=[p["root"], p["map"]],
                             stderr=res.stderr, manual=read_manual(p["root"], None, p["map"]))


def test_compare_json_reads_researcher_headers_via_map_and_reports_only_aggregates(project: dict) -> None:
    root = project["root"]
    res = _compare(project)
    assert res.exit_code == 0, res.stdout
    env = _safe(project, res)
    assert env["ok"] is True and env["command"] == "eval compare"
    s = env["summary"]
    assert s["status"] == "ok" and s["scope"] == "all" and s["min_animals"] == 6
    by = {m["measurement"]: m for m in s["measurements"]}
    assert set(by) == {"csa", "capillary_density"}
    assert set(by["csa"]) == {"measurement", "n_sections", "n_animals", "percent_error", "ccc", "direction"}
    assert by["csa"]["n_sections"] == 16 and by["csa"]["n_animals"] == 8
    assert by["csa"]["percent_error"] == pytest.approx(30.0, abs=1e-3) and by["csa"]["direction"] == "over"
    assert by["csa"]["ccc"] < 0.6
    assert by["capillary_density"]["percent_error"] == pytest.approx(10.0, abs=1e-3)
    assert by["capillary_density"]["direction"] == "under"
    assert s["manual_rows_unused"] == 1
    # tam kesit tablosu yalnız yerelde, ajana kapalı klasörde
    full = pd.read_csv(root / "05_manual" / "compare_sections.csv")
    assert len(full) == 32 and {"program", "manual", "difference"} <= set(full.columns)
    assert (root / "05_manual" / "compare_metrics.csv").is_file()


def test_compare_human_output_shows_bias_and_limits(project: dict) -> None:
    res = runner.invoke(app, ["eval", "compare", str(project["root"]), "--map", str(project["map"])])
    assert res.exit_code == 0, res.output
    assert "csa: n=16 sections / 8 animals" in res.stdout and "LoA=[" in res.stdout and "(over)" in res.stdout


@pytest.mark.parametrize(("animals", "sections"), [(1, 1), (5, 2)])
def test_compare_below_min_animals_withholds_every_number(tmp_path: Path, animals: int, sections: int) -> None:
    # tek kesitte toplam = o kesitin değeri; 6'dan az hayvanda toplam tek hayvana yaklaşır (P3)
    p = _make(tmp_path, animals, sections)
    for human in (False, True):
        res = runner.invoke(app, ["eval", "compare", str(tmp_path), "--map", str(p["map"]),
                                  *([] if human else ["--json"])])
        assert res.exit_code == 4, res.output
        if human:
            assert "veri yetmiyor" in res.stdout and "error=" not in res.stdout and "LoA" not in res.stdout
            continue
        s = _safe(p, res)["summary"]
        assert s["status"] == "veri yetmiyor"
        for m in s["measurements"]:
            assert set(m) == {"measurement", "n_sections", "n_animals", "n_sections_eligible"}
            assert m["n_animals"] == animals


def test_compare_uses_only_tuning_animals_once_the_split_exists(tmp_path: Path) -> None:
    # test hayvanları ayar aramasına girmez (P1): test hayvanlarında program bozuk ölçse de sonuç değişmez
    p = _make(tmp_path, animals=16)
    assert runner.invoke(app, ["eval", "split", str(tmp_path), "--map", str(p["map"])]).exit_code == 0
    split = json.loads((tmp_path / "05_manual" / "split.json").read_text(encoding="utf-8"))
    sec = pd.read_csv(p["run"] / "sections.csv", dtype={"animal_id": str, "section_id": str})
    test = sec["animal_id"].isin(split["test"])
    sec.loc[test, "csa_um2_mean"] *= 3
    sec.to_csv(p["run"] / "sections.csv", index=False)
    res = _compare(p)
    assert res.exit_code == 0, res.stdout
    s = _safe(p, res)["summary"]
    by = {m["measurement"]: m for m in s["measurements"]}
    assert s["scope"] == "tune" and by["csa"]["n_animals"] == len(split["tune"])
    assert by["csa"]["percent_error"] == pytest.approx(30.0, abs=1e-3)


@pytest.mark.parametrize(("case", "code", "exit_code"), [
    ("no_runs", "not_found", 3), ("no_manual", "manual_not_found", 3),
    ("no_map", "manual_bad_format", 2), ("other_ids", "eval_no_match", 3)])
def test_compare_json_errors(project: dict, case: str, code: str, exit_code: int) -> None:
    root, argv = project["root"], ["--map", str(project["map"])]
    if case == "no_runs":
        (root / "01_analysis" / "sections.csv").unlink()
    elif case == "no_manual":
        (root / "05_manual" / "manual_measurements.csv").unlink()
    elif case == "no_map":
        argv = []  # araştırmacı başlıkları eşlemesiz okunamaz
    else:
        (root / "05_manual" / "manual_measurements.csv").write_text("Mouse;Slide;Parameter;Value\nX9;S9;CSA (um2);1,5\n",
                                                                   encoding="utf-8")
    res = runner.invoke(app, ["eval", "compare", str(root), *argv, "--json"])
    env = assert_agent_safe(res.stdout, project["sheet"], extra_paths=[root, project["map"]], stderr=res.stderr)
    assert res.exit_code == exit_code and env["error"]["code"] == code and env["summary"] is None
    assert res.stderr == ""


@pytest.mark.parametrize("where", ["outside", "project_root", "analysis_folder"])
@pytest.mark.parametrize("option", ["--manual", "--map"])
def test_manual_or_map_outside_the_manual_folder_is_refused(project: dict, tmp_path_factory: pytest.TempPathFactory,
                                                            option: str, where: str) -> None:
    # ajanın kendi yazdığı tablo (05_manual dışında) programın kesit değerini geri vermesin (P3)
    root = project["root"]
    folder = {"outside": tmp_path_factory.mktemp("disarisi"), "project_root": root,
              "analysis_folder": root / "01_analysis"}[where]
    src = root / "05_manual" / "manual_measurements.csv" if option == "--manual" else project["map"]
    (folder / f"kopya_{src.name}").write_bytes(src.read_bytes())
    argv = ["--map", str(project["map"])] if option == "--manual" else []
    for cmd in ("compare", "split"):
        res = runner.invoke(app, ["eval", cmd, str(root), *argv, option, str(folder / f"kopya_{src.name}"), "--json"])
        env = json.loads(res.stdout)
        assert res.exit_code == 2 and env["error"]["code"] == "manual_outside_project", res.stdout


@pytest.mark.parametrize("drop", ["row", "one_measurement"])
def test_compare_withholds_numbers_when_the_run_lacks_a_measured_section(project: dict, drop: str) -> None:
    # iki çağrının farkı tek kesitin değerini vermesin: program tarafı elle ölçülen her kesiti eşlemeli
    sec = pd.read_csv(project["run"] / "sections.csv", dtype={"animal_id": str, "section_id": str})
    if drop == "row":
        sec = sec.iloc[1:]
    else:
        sec.loc[0, "csa_um2_mean"] = np.nan
    sec.to_csv(project["run"] / "sections.csv", index=False)
    res = _compare(project)
    assert res.exit_code == 4, res.stdout
    s = _safe(project, res)["summary"]
    by = {m["measurement"]: m for m in s["measurements"]}
    assert s["status"] == "veri yetmiyor"
    assert set(by["csa"]) == {"measurement", "n_sections", "n_animals", "n_sections_eligible"}
    assert (by["csa"]["n_sections"], by["csa"]["n_sections_eligible"]) == (15, 16)
    assert ("percent_error" in by["capillary_density"]) == (drop == "one_measurement")


def test_compare_uses_only_the_latest_run_and_never_mixes_runs(project: dict) -> None:
    # eski tam koşu + yeni tek kesitlik koşu: kesit kesit "en son" karışımı tam kapsama gibi görünmesin
    newer = project["root"] / "01_analysis" / "tek_kesit"
    newer.mkdir()
    sec = pd.read_csv(project["run"] / "sections.csv", dtype={"animal_id": str, "section_id": str})
    sec.iloc[:1].assign(csa_um2_mean=1.0).to_csv(newer / "sections.csv", index=False)
    old = (project["run"] / "sections.csv").stat().st_mtime
    os.utime(newer / "sections.csv", (old + 10, old + 10))
    res = _compare(project)
    assert res.exit_code == 4, res.stdout
    s = _safe(project, res)["summary"]
    assert s["status"] == "veri yetmiyor"
    assert all(m["n_sections"] == 1 and "percent_error" not in m for m in s["measurements"])


def test_compare_ignores_a_run_planted_outside_the_analysis_folder(project: dict) -> None:
    # ajan 01_analysis'e yazamaz; proje kökünde başka bir klasöre koyduğu sahte koşu sayılmamalı
    fake = project["root"] / "sahte"
    fake.mkdir()
    sec = pd.read_csv(project["run"] / "sections.csv", dtype={"animal_id": str, "section_id": str})
    sec.assign(csa_um2_mean=sec["csa_um2_mean"] * 2).to_csv(fake / "sections.csv", index=False)
    old = (project["run"] / "sections.csv").stat().st_mtime
    os.utime(fake / "sections.csv", (old + 10, old + 10))
    by = {m["measurement"]: m for m in _safe(project, _compare(project))["summary"]["measurements"]}
    assert by["csa"]["percent_error"] == pytest.approx(30.0, abs=1e-3)
