"""UI parametre kutuları proje varsayılanından başlar (#10): eklenti < proje; dokunulmayan kutu ayar göndermez."""

from __future__ import annotations

from pathlib import Path

import pytest

from histoai.proposals.approval import sign
from histoai.proposals.defaults import save_defaults
from histoai.ui import core

KEY = "filters.min_enclosing_circle_fill"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HISTOAI_APPROVAL_KEY", str(tmp_path / "key" / "approval.key"))
    sign({}, create_key=True)
    proj = tmp_path / "proje"
    save_defaults(proj, {"stains": {"wga_ib4": {"filters": {"min_enclosing_circle_fill": 0.6}}}, "log": []})
    return proj


def test_controls_start_from_project_default(project: Path) -> None:
    d = core.param_defaults("wga_ib4", project)
    assert d[KEY] == 0.6
    assert d["filters.min_axis_ratio"] == core.param_defaults("wga_ib4")["filters.min_axis_ratio"]
    assert core.param_defaults("wga_ib4")[KEY] == 0.48  # proje verilmezse eklenti varsayılanı


def test_untouched_control_sends_nothing(project: Path) -> None:
    assert core.param_overrides("wga_ib4", core.param_defaults("wga_ib4", project), project) == {}


def test_back_to_plugin_default_is_sent_as_override(project: Path) -> None:
    values = {**core.param_defaults("wga_ib4", project), KEY: 0.48}
    assert core.param_overrides("wga_ib4", values, project) == {"filters": {"min_enclosing_circle_fill": 0.48}}


def test_stain_without_project_default_is_unchanged(project: Path) -> None:
    assert core.param_defaults("sirius_red", project) == core.param_defaults("sirius_red")
