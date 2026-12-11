"""``histoai eval template | compare`` (#5): elle ölçüm şablonu, sütun eşleme, karşılaştırma zarfı."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.cli import app
from histoai.metadata import SampleSheet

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
@pytest.fixture
def project(tmp_path: Path, study: Path) -> dict:
    """Sentetik proje: fikstür numune listesinin kesitleri için elle yazılmış ``sections.csv``
    (CSA sabit %30 fazla, kapiller yoğunluk %10 az) ve araştırmacı başlıklı elle ölçüm tablosu."""
    samples = SampleSheet.load(study).samples
    rng = np.random.default_rng(1)
    csa, cap = rng.normal(400, 60, len(samples)), rng.normal(2500, 300, len(samples))
    run = tmp_path / "01_analysis"
    run.mkdir()
    pd.DataFrame({"animal_id": [s.animal_id for s in samples], "genotype": [s.genotype for s in samples],
                  "condition": [s.condition for s in samples], "organ": "heart", "stain": "wga_ib4",
                  "section_id": [s.section_id for s in samples], "csa_um2_mean": csa * 1.3,
                  "capillary_density_per_mm2": cap * 0.9}).to_csv(run / "sections.csv", index=False)
    # Türkçe Excel biçimi: ';' ayırıcı, ondalık virgül, kendi başlık ve ölçüm adları
    lines = ["Mouse;Slide;Parameter;Value"]
    for s, a, c in zip(samples, csa, cap, strict=True):
        lines += [f"{s.animal_id};{s.section_id};CSA (um2);{a:.6f}".replace(".", ","),
                  f"{s.animal_id};{s.section_id};Cap density;{c:.6f}".replace(".", ",")]
    lines += [f"{samples[0].animal_id};{samples[0].section_id};Nuclei;12,5",  # eşlenmemiş ölçüm
              f"{samples[0].animal_id};{samples[0].section_id};CSA (um2);"]  # boş değer: atlanır
    manual_dir = tmp_path / "05_manual"
    manual_dir.mkdir()
    (manual_dir / "manual_measurements.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    colmap = tmp_path / "benim_eslemem.yaml"
    colmap.write_text("columns: {hayvan: Mouse, kesit: Slide, ölçüm: Parameter, değer: Value}\n"
                      "measurements: {'CSA (um2)': csa, 'Cap density': capillary_density}\n", encoding="utf-8")
    return {"root": tmp_path, "map": colmap, "manual": {round(float(v), 6) for v in [*csa, *cap]}}


def test_compare_json_reads_researcher_headers_via_map_and_reports_only_aggregates(project: dict,
                                                                                    study: Path) -> None:
    root = project["root"]
    res = runner.invoke(app, ["eval", "compare", str(root), "--map", str(project["map"]), "--json"])
    assert res.exit_code == 0, res.stdout
    env = assert_agent_safe(res.stdout, study, run_dirs=[root / "01_analysis"], extra_paths=[root, project["map"]],
                            stderr=res.stderr)
    assert env["ok"] is True and env["command"] == "eval compare"
    by = {m["measurement"]: m for m in env["summary"]["measurements"]}
    assert set(by) == {"csa", "capillary_density"}
    assert set(by["csa"]) == {"measurement", "n_sections", "n_animals", "percent_error", "ccc", "direction"}
    assert by["csa"]["n_sections"] == 8 and by["csa"]["n_animals"] == 4
    assert by["csa"]["percent_error"] == pytest.approx(30.0, abs=1e-3) and by["csa"]["direction"] == "over"
    assert by["csa"]["ccc"] < 0.6
    assert by["capillary_density"]["percent_error"] == pytest.approx(10.0, abs=1e-3)
    assert by["capillary_density"]["direction"] == "under"
    assert env["summary"]["manual_rows_unused"] == 1
    leaves = json.dumps(env)
    assert not [v for v in project["manual"] if f"{v:.6f}".rstrip("0") in leaves], "elle ölçüm değeri sızdı"
    # tam kesit tablosu yalnız yerelde, ajana kapalı klasörde
    full = pd.read_csv(root / "05_manual" / "compare_sections.csv")
    assert len(full) == 16 and {"program", "manual", "difference"} <= set(full.columns)
    assert (root / "05_manual" / "compare_metrics.csv").is_file()


def test_compare_human_output_shows_bias_and_limits(project: dict) -> None:
    res = runner.invoke(app, ["eval", "compare", str(project["root"]), "--map", str(project["map"])])
    assert res.exit_code == 0, res.output
    assert "csa: n=8 sections / 4 animals" in res.stdout and "LoA=[" in res.stdout and "(over)" in res.stdout


@pytest.mark.parametrize(("case", "code", "exit_code"), [
    ("no_runs", "not_found", 3), ("no_manual", "manual_not_found", 3),
    ("no_map", "manual_bad_format", 2), ("other_ids", "eval_no_match", 3)])
def test_compare_json_errors(project: dict, study: Path, case: str, code: str, exit_code: int) -> None:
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
    env = assert_agent_safe(res.stdout, study, run_dirs=[], extra_paths=[root, project["map"]], stderr=res.stderr)
    assert res.exit_code == exit_code and env["error"]["code"] == code and env["summary"] is None
    assert res.stderr == ""


@pytest.mark.parametrize("option", ["--manual", "--map"])
def test_manual_or_map_outside_the_project_is_refused(project: dict, tmp_path_factory: pytest.TempPathFactory,
                                                      option: str) -> None:
    # ajanın kendi yazdığı tablo (proje dışında) programın kesit değerini geri vermesin (P3)
    root, outside = project["root"], tmp_path_factory.mktemp("disarisi")
    src = root / "05_manual" / "manual_measurements.csv" if option == "--manual" else project["map"]
    (outside / src.name).write_bytes(src.read_bytes())
    argv = ["--map", str(project["map"])] if option == "--manual" else []
    for cmd in ("compare", "split"):
        res = runner.invoke(app, ["eval", cmd, str(root), *argv, option, str(outside / src.name), "--json"])
        env = json.loads(res.stdout)
        assert res.exit_code == 2 and env["error"]["code"] == "manual_outside_project", res.stdout
