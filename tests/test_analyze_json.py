"""``histoai analyze --json`` (spec P5): zarfta yalnız run_id ve kesit sayıları, kesit değeri ya da ad yok."""

from __future__ import annotations

from pathlib import Path

import pytest
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.cli import app

runner = CliRunner()


@pytest.mark.slow
def test_analyze_json_envelope_has_counts_only(study: Path, tmp_path: Path) -> None:
    out = tmp_path / "01_analysis"
    res = runner.invoke(app, ["analyze", str(study), "--out", str(out), "--animal", "WT-Chow-01", "--json"])
    assert res.exit_code == 0, res.stdout
    env = assert_agent_safe(res.stdout, study, run_dirs=[out], extra_paths=[tmp_path], stderr=res.stderr)
    assert env["ok"] is True and env["command"] == "analyze" and env["run_id"].startswith("analyze_run_")
    assert env["summary"] == {"n_sections_ok": 2, "n_sections_failed": 0}
    assert res.stderr == ""


def test_analyze_json_bad_stain_is_an_envelope(study: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, ["analyze", str(study), "--out", str(tmp_path / "o"), "--stain", "nope", "--json"])
    assert res.exit_code != 0
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path], stderr=res.stderr)
    assert env["ok"] is False and env["summary"] is None
