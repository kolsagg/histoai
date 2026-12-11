"""``histoai explain`` (#11): koşunun ayarları ve model sürümü, veri ve yol olmadan."""

from __future__ import annotations

import json
from pathlib import Path

from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.cli import app

runner = CliRunner()
RUN = "analyze_run_20261211T101500Z"


def _run(root: Path, cellpose_model: str) -> Path:
    d = root / "01_analysis"
    (d / "_runs").mkdir(parents=True)
    (d / "params_wga_ib4.json").write_text("{}")
    params = {"segmentation": {"backend": "cellpose", "cellpose_model": cellpose_model, "threshold_scale": 1.5,
                               "use_gpu": True, "label": "D:/gizli/yol", "cellpose_diameter_um": 18},
              "device": "cpu", "channels": ["wga", "ib4"]}
    (d / "_runs" / f"{RUN}.json").write_text(json.dumps({"parameters": {
        "stain": "wga_ib4", "n_sections": 4, "plugin_params": params}}))
    return d


def test_explain_json_gives_settings_and_model_version_only(tmp_path: Path, study: Path) -> None:
    _run(tmp_path, "registry:wga_ib4/heart/v002")
    res = runner.invoke(app, ["explain", RUN, str(tmp_path), "--json"])
    assert res.exit_code == 0, res.stderr
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path])
    s = env["summary"]
    assert env["run_id"] == RUN and s["model"] == {"kind": "registry", "name": "wga_ib4/heart/v002"}
    assert {"key": "segmentation.threshold_scale", "value": 1.5} in s["settings"]
    assert {"key": "segmentation.use_gpu", "value": True} in s["flags"]
    assert s["n_other_settings"] == 5  # backend, cellpose_model, label, device, channels(liste) -> metin/liste sayılır
    assert "gizli" not in res.stdout and res.stderr == ""


def test_explain_file_model_hides_path(tmp_path: Path, study: Path) -> None:
    _run(tmp_path, "C:/agirliklar/benim_model")
    res = runner.invoke(app, ["explain", RUN, str(tmp_path), "--json"])
    assert assert_agent_safe(res.stdout, study, extra_paths=[tmp_path])["summary"]["model"] == {"kind": "file"}
    assert "agirliklar" not in res.stdout


def test_explain_unknown_run_is_not_found_exit_3(tmp_path: Path, study: Path) -> None:
    _run(tmp_path, "cyto3")
    for run in ("analyze_run_20000101T000000Z", "../../etc/passwd"):
        res = runner.invoke(app, ["explain", run, str(tmp_path), "--json"])
        assert res.exit_code == 3 and json.loads(res.stdout)["error"]["code"] == "not_found"
