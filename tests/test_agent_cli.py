"""Ajan CLI sözleşmesi (#3): JSON zarfı, sabit çıkış kodları, izin listeli ajan görünümü."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.cli import app

runner = CliRunner()


@pytest.fixture(scope="module")
def project(study: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Sentetik proje: bir hayvanın 2 kesiti analiz edilmiş (``<proje>/01_analysis``)."""
    root = tmp_path_factory.mktemp("project")
    res = runner.invoke(app, ["analyze", str(study), "--out", str(root / "01_analysis"), "--animal", "WT-Chow-01"])
    assert res.exit_code == 0, res.output
    return root


@pytest.mark.slow
def test_status_json_reports_finished_run(project: Path, study: Path) -> None:
    res = runner.invoke(app, ["status", str(project), "--json"])
    assert res.exit_code == 0, res.stderr
    env = assert_agent_safe(res.stdout, study, run_dirs=[project / "01_analysis"], extra_paths=[project])
    assert env["ok"] is True and env["command"] == "status" and env["error"] is None
    (run,) = env["summary"]["runs"]
    assert run["state"] == "done" and run["stain"] == "wga_ib4"
    assert run["sections_done"] == 2 and run["sections_total"] == 2 and run["sections_failed"] == 0
    assert run["duration_s"] > 0 and run["run_id"].startswith("analyze_run_")


def _fake_run(d: Path, live: dict) -> Path:
    """Analiz klasörü taklidi: koşu başında yazılan parametre dosyası + canlı durum dosyası."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "params_wga_ib4.json").write_text("{}")
    (d / "live_progress.json").write_text(json.dumps(live))
    return d


def test_status_json_failed_run_names_section_only_by_anonymous_code(tmp_path: Path, study: Path) -> None:
    from histoai.metadata import SampleSheet

    s = SampleSheet.load(study).samples[1]
    shutil.copy(study, tmp_path / "sample_sheet.csv")  # kod evreni projenin numune listesidir (S4)
    _fake_run(tmp_path / "01_analysis", {
        "state": "failed", "sections_done": 1, "sections_total": 3, "section": f"{s.animal_id}/{s.section_id}",
        "error": f"{s.animal_id}/{s.section_id}: cannot read {s.file} ({s.genotype}, {s.condition})"})
    res = runner.invoke(app, ["status", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.stderr
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path])
    (run,) = env["summary"]["runs"]
    assert run["state"] == "failed" and run["failed_section"] == "kesit-02"
    assert run["sections_done"] == 1 and run["sections_total"] == 3 and run["run_id"] is None


def test_status_json_counts_failed_sections_from_run_record(tmp_path: Path, study: Path) -> None:
    """#15 biçimi: kayıttaki hatalı kesitlerden ajana yalnız sayı gider (ad, hata metni gitmez)."""
    from histoai.metadata import SampleSheet

    s = SampleSheet.load(study).samples[0]
    d = tmp_path / "01_analysis"
    d.mkdir()
    (d / "params_wga_ib4.json").write_text("{}")
    (d / "_runs").mkdir()
    (d / "_runs" / "analyze_run_20261211T101500Z.json").write_text(json.dumps({"parameters": {
        "n_sections": 3, "failed_sections": [{"animal_id": s.animal_id, "section_id": s.section_id,
                                              "error": f"OSError: cannot read {s.file} ({s.condition})"}]}}))
    res = runner.invoke(app, ["status", str(tmp_path), "--json"])
    assert res.exit_code == 0
    (run,) = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path], stderr=res.stderr)["summary"]["runs"]
    assert run["state"] == "done" and run["run_id"] == "analyze_run_20261211T101500Z"
    assert (run["sections_done"], run["sections_total"], run["sections_failed"]) == (2, 3, 1)


def test_status_json_running_run(tmp_path: Path, study: Path) -> None:
    _fake_run(tmp_path, {"state": "running", "sections_done": 0, "sections_total": 4, "section": "WT-Chow-01/S1"})
    res = runner.invoke(app, ["status", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.stderr
    (run,) = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path])["summary"]["runs"]
    assert run["state"] == "running" and (run["sections_done"], run["sections_total"]) == (0, 4)


@pytest.mark.parametrize("where", ["empty", "missing"])
def test_status_json_not_found_exit_3(tmp_path: Path, study: Path, where: str) -> None:
    target = tmp_path if where == "empty" else tmp_path / "nope"
    res = runner.invoke(app, ["status", str(target), "--json"])
    assert res.exit_code == 3
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path])
    assert env["ok"] is False and env["summary"] is None and env["error"]["code"] == "not_found"
    assert env["error"]["message"] and env["error"]["suggestion"]


def test_status_json_unexpected_error_exit_1_without_exception_text(tmp_path: Path, study: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    import histoai.agent.status as status_mod

    def boom(path: Path) -> dict:
        raise RuntimeError(f"broken file {path}")

    monkeypatch.setattr(status_mod, "collect_status", boom)
    monkeypatch.setattr("histoai.agent.collect_status", boom)
    res = runner.invoke(app, ["status", str(tmp_path), "--json"])
    assert res.exit_code == 1
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path])
    assert env["error"]["code"] == "unexpected" and "RuntimeError" in env["error"]["message"]
    assert "broken file" not in res.stdout


@pytest.mark.parametrize("argv", [["status", "--json", "--no-such-flag", "{secret}"],
                                  ["{secret}", "--json"], ["analyze", "{secret}", "--json"]])
def test_bad_arguments_give_bad_args_envelope_and_silent_stderr(study: Path, argv: list[str]) -> None:
    """Click argüman değerini yineler (yol, numune adı); --json kipinde bu hiçbir yere gitmez."""
    from histoai.metadata import SampleSheet

    secret = str(SampleSheet.load(study).samples[0].file)
    res = runner.invoke(app, [a.format(secret=secret) for a in argv])
    assert res.exit_code == 2
    env = assert_agent_safe(res.stdout, study, stderr=res.stderr)
    assert env["error"]["code"] == "bad_args" and res.stderr == ""


@pytest.mark.slow
def test_json_mode_sends_logs_and_warnings_to_project_log_not_stderr(project: Path, study: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    import logging
    import sys
    import warnings

    from histoai.agent import collect_status
    from histoai.metadata import SampleSheet

    s = SampleSheet.load(study).samples[0]

    def noisy(path: Path) -> dict:
        logging.getLogger("histoai.engine").warning("live preview disabled for %s/%s", s.animal_id, s.section_id)
        warnings.warn(f"cannot read {s.file} ({s.genotype})", UserWarning, stacklevel=1)
        print(f"progress {s.animal_id}", file=sys.stderr)
        return collect_status(path)

    monkeypatch.setattr("histoai.agent.collect_status", noisy)
    monkeypatch.chdir(project)
    res = runner.invoke(app, ["status", ".", "--json"])
    assert res.exit_code == 0
    assert_agent_safe(res.stdout, study, run_dirs=[project / "01_analysis"], extra_paths=[project], stderr=res.stderr)
    assert res.stderr == ""
    log = (project / "01_analysis" / "agent.log").read_text(encoding="utf-8")
    assert "live preview disabled for" in log and "cannot read" in log and "progress" in log


@pytest.mark.slow
def test_json_log_goes_to_the_target_project_not_the_working_folder(project: Path, study: Path, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    # ajan herhangi bir yerde 01_analysis açıp oradan komut koşarsa günlük (hata metni) oraya düşmemeli (D3)
    import logging

    from histoai.agent import collect_status

    def noisy(path: Path) -> dict:
        logging.getLogger("histoai.engine").warning("secret detail")
        return collect_status(path)

    monkeypatch.setattr("histoai.agent.collect_status", noisy)
    decoy = tmp_path / "decoy"
    (decoy / "01_analysis").mkdir(parents=True)
    monkeypatch.chdir(decoy)
    assert runner.invoke(app, ["status", str(project), "--json"]).exit_code == 0
    assert "secret detail" in (project / "01_analysis" / "agent.log").read_text(encoding="utf-8")
    # hedef proje değilse (01_analysis yok) günlük atılır, çalışma klasörüne de yazılmaz
    assert runner.invoke(app, ["status", str(project / "01_analysis"), "--json"]).exit_code == 0
    assert not (decoy / "01_analysis" / "agent.log").exists()


def test_exit_codes_are_fixed() -> None:
    """docs/agent-cli.md ile aynı tablo; sürümler arasında değişmez."""
    from histoai.agent import ExitCode

    assert {c.name: c.value for c in ExitCode} == {
        "OK": 0, "UNEXPECTED": 1, "BAD_ARGS": 2, "NOT_FOUND": 3, "GATE_FAILED": 4, "AWAITING_APPROVAL": 5}
    doc = (Path(__file__).parents[1] / "docs" / "agent-cli.md").read_text(encoding="utf-8")
    for c in ExitCode:
        assert f"| {c.value} | `{c.name}` |" in doc


def test_agent_view_writes_only_allow_listed_fields() -> None:
    from histoai.agent import agent_view

    out = agent_view("status", {"runs": [{
        "state": "done", "stain": "wga_ib4", "sections_done": 2, "sections_total": 2, "duration_s": 3.5,
        "run_id": "WT-Chow-01",  # kalıba uymuyor -> düşer
        "failed_section": "WT-Chow-01/S1",  # anonim kod değil -> düşer
        "csa_um2_mean": 512.3, "animal_id": "WT-Chow-01", "file": "C:/data/a.lif"}],  # listede yok
        "genotype": "WT"})
    assert out == {"runs": [{"state": "done", "stain": "wga_ib4", "sections_done": 2, "sections_total": 2,
                             "duration_s": 3.5}]}


@pytest.mark.slow
@pytest.mark.parametrize("leak", ["animal", "group", "path", "value"])
def test_privacy_check_catches_each_leak_kind(project: Path, study: Path, leak: str) -> None:
    """Gizlilik denetiminin kendisi: fikstür verisi zarfa girerse kırılmalı."""
    import pandas as pd

    from histoai.metadata import SampleSheet

    s = SampleSheet.load(study).samples[0]
    value = float(pd.read_csv(project / "01_analysis" / "sections.csv")["csa_um2_mean"].iloc[0])
    payload = {"animal": f"run of {s.animal_id}", "group": s.condition,
               "path": str(s.file), "value": value}[leak]
    stdout = json.dumps({"ok": True, "command": "x", "run_id": None, "summary": {"v": payload}, "error": None})
    with pytest.raises(AssertionError):
        assert_agent_safe(stdout, study, run_dirs=[project / "01_analysis"])


@pytest.mark.slow
def test_human_status_output(project: Path) -> None:
    res = runner.invoke(app, ["status", str(project)])
    assert res.exit_code == 0 and res.stdout.startswith("wga_ib4: done  2/2 sections  ")
