"""Öneri akışı (#9): propose/proposals zarfı, onayın yalnız UI'da olması, analizin öneriden habersizliği."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import typer
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.agent import AgentError
from histoai.cli import app
from histoai.proposals import create_proposal, decide, list_proposals, shown_hash

runner = CliRunner()


@pytest.fixture(autouse=True)
def _approval_key(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # UI onayı imzalanır; testler gerçek ~/.histoai anahtarına dokunmaz
    monkeypatch.setenv("HISTOAI_APPROVAL_KEY", str(tmp_path_factory.mktemp("key") / "approval.key"))


SET = ["--set", "segmentation.threshold_scale=1.2", "--rationale", "Membranlar fazla bolunuyor",
       "--expected", "Daha az bolunme"]


def _propose(project: Path, *args: str):
    return runner.invoke(app, ["propose", "--path", str(project), *args, "--json"])


def test_propose_json_awaits_approval_and_writes_pending_file(tmp_path: Path, study: Path) -> None:
    res = _propose(tmp_path, *SET)
    assert res.exit_code == 5, res.stdout
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path], stderr=res.stderr)
    assert env["ok"] is True and env["command"] == "propose"
    s = env["summary"]
    assert s["status"] == "bekliyor" and s["changed_keys"] == ["segmentation.threshold_scale"]
    (prop,) = list_proposals(tmp_path)
    assert prop["id"] == s["proposal_id"] and prop["decision"] is None
    assert prop["diff"] == {"segmentation.threshold_scale": {"old": 1.0, "new": 1.2}}
    assert prop["rationale"] == "Membranlar fazla bolunuyor"


@pytest.mark.parametrize("bad", ["nope.key=1", "segmentation=1", "segmentation.threshold_scale=-5",
                                 "segmentation.backend=\"x\"", "novalue"])
def test_propose_rejects_unknown_key_or_invalid_value(tmp_path: Path, study: Path, bad: str) -> None:
    res = _propose(tmp_path, "--set", bad, "--rationale", "r")
    assert res.exit_code == 2
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path], stderr=res.stderr)
    assert env["ok"] is False and env["error"]["code"] == "invalid_proposal"
    assert list_proposals(tmp_path) == []


def test_proposals_json_lists_keys_and_counts_only(tmp_path: Path, study: Path) -> None:
    _propose(tmp_path, *SET)
    res = runner.invoke(app, ["proposals", str(tmp_path), "--json"])
    assert res.exit_code == 0
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path], stderr=res.stderr)
    (p,) = env["summary"]["proposals"]
    assert p["status"] == "bekliyor" and p["changed_keys"] == ["segmentation.threshold_scale"] and p["n_changes"] == 1
    assert env["summary"]["counts"]["bekliyor"] == 1 and env["summary"]["counts"]["onaylandı"] == 0
    assert "1.2" not in res.stdout and "rationale" not in res.stdout  # değerler ve gerekçe listeye girmez


def test_no_cli_path_can_approve(tmp_path: Path) -> None:
    def walk(group: typer.Typer, prefix: str = ""):
        for c in group.registered_commands:
            yield c.name or c.callback.__name__.replace("_", "-"), c
        for g in group.registered_groups:
            yield from walk(g.typer_instance)

    cmds = list(walk(app))
    banned = re.compile(r"approv|onay|reject|decid", re.I)
    for name, _c in cmds:
        assert not banned.search(name), name
        for p in typer.main.get_command(app).commands[name].params if name in typer.main.get_command(app).commands else []:
            assert not banned.search(" ".join(p.opts) + (p.name or "")), (name, p.opts)
    # onay bayrağı uydurulsa da durum bekliyor kalır
    res = runner.invoke(app, ["propose", "--path", str(tmp_path), *SET, "--status", "onaylandı"])
    assert res.exit_code == 2
    assert _propose(tmp_path, *SET).exit_code == 5
    assert {p["status"] for p in list_proposals(tmp_path)} == {"bekliyor"}
    runner.invoke(app, ["proposals", str(tmp_path), "--json"])
    assert {p["status"] for p in list_proposals(tmp_path)} == {"bekliyor"}


def _h(project: Path, pid: str) -> str:
    return shown_hash(next(p for p in list_proposals(project) if p["id"] == pid))


def _tamper(project: Path, pid: str, **changes) -> None:  # noqa: ANN003
    f = project / ".histoai" / "proposals" / f"{pid}.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    f.write_text(json.dumps({**d, **changes}), encoding="utf-8")


@pytest.mark.parametrize("changes", [
    {"diff": {"nope.key": {"old": 1, "new": 1}}},
    {"diff": {"segmentation.threshold_scale": {"old": 1.0, "new": -5}}},
    {"status": "onaylandı"},
    {"decision": {"by": "x"}},
    {"stain": "yok"},
])
def test_tampered_proposal_file_cannot_be_approved(tmp_path: Path, changes: dict) -> None:
    a = create_proposal(tmp_path, "wga_ib4", {"segmentation.threshold_scale": 1.2}, "r", "")
    _tamper(tmp_path, a["id"], **changes)
    with pytest.raises(AgentError):
        decide(tmp_path, a["id"], True, run_id=None, shown=_h(tmp_path, a["id"]))
    assert not any(p["status"] == "onaylandı" and p.get("decision", {}) and p["decision"].get("at")
                   for p in list_proposals(tmp_path))


def test_decide_rejects_hash_mismatch_after_edit(tmp_path: Path) -> None:
    a = create_proposal(tmp_path, "wga_ib4", {"segmentation.threshold_scale": 1.2}, "r", "")
    shown = _h(tmp_path, a["id"])
    _tamper(tmp_path, a["id"], rationale="baska bir gerekce")  # gösterimden sonra değişti
    with pytest.raises(AgentError):
        decide(tmp_path, a["id"], True, run_id=None, shown=shown)


def test_stain_is_stored_normalised(tmp_path: Path) -> None:
    assert create_proposal(tmp_path, "WGA-IB4", {"segmentation.threshold_scale": 1.2}, "r", "")["stain"] == "wga_ib4"


def test_ui_decision_records_run_id_and_settings_snapshot(tmp_path: Path) -> None:
    a = create_proposal(tmp_path, "wga_ib4", {"segmentation.threshold_scale": 1.2}, "r", "")
    b = create_proposal(tmp_path, "wga_ib4", {"capillaries.threshold_scale": 0.9}, "r", "")
    ok = decide(tmp_path, a["id"], True, run_id="analyze_run_20261211T101010Z", shown=_h(tmp_path, a["id"]))
    no = decide(tmp_path, b["id"], False, run_id=None, shown=_h(tmp_path, b["id"]))
    assert ok["status"] == "onaylandı" and no["status"] == "reddedildi"
    d = {p["id"]: p for p in list_proposals(tmp_path)}[a["id"]]["decision"]
    assert d["run_id"] == "analyze_run_20261211T101010Z" and d["by"] == "ui" and d["at"]
    assert d["settings_snapshot"]["segmentation"]["threshold_scale"] == 1.0  # karar anındaki ayarlar
    with pytest.raises(AgentError):  # karar verilmiş öneri bir daha değişmez
        decide(tmp_path, a["id"], False, run_id=None, shown="x")


def test_pending_proposal_does_not_change_analysis_settings(tmp_path: Path) -> None:
    from histoai.plugins import get_plugin

    before = get_plugin("wga_ib4")().params.model_dump(mode="json")
    create_proposal(tmp_path, "wga_ib4", {"segmentation.threshold_scale": 2.0}, "r", "")
    assert get_plugin("wga_ib4")().params.model_dump(mode="json") == before
    # analiz kodu öneri dosyalarına hiç bakmaz
    src = Path(__file__).parents[1] / "src" / "histoai"
    for f in [*src.glob("core/**/*.py"), *src.glob("plugins/**/*.py")]:
        assert "proposals" not in f.read_text(encoding="utf-8"), f


def test_json_error_for_missing_project(tmp_path: Path) -> None:
    res = runner.invoke(app, ["proposals", str(tmp_path / "yok"), "--json"])
    assert res.exit_code == 3 and json.loads(res.stdout)["error"]["code"] == "project_not_found"


def test_ui_page_approve_and_reject_buttons_record_decision(tmp_path: Path) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    a = create_proposal(tmp_path, "wga_ib4", {"segmentation.threshold_scale": 1.2}, "r1", "")
    b = create_proposal(tmp_path, "wga_ib4", {"capillaries.threshold_scale": 0.9}, "r2", "")
    at = AppTest.from_file(str(Path(__file__).parents[1] / "src" / "histoai" / "ui" / "app.py"), default_timeout=180)
    at.session_state["project"] = str(tmp_path)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    next(x for x in at.button if x.key == f"prop_Approve_{a['id']}").click().run()
    next(x for x in at.button if x.key == f"prop_Reject_{b['id']}").click().run()
    st = {p["id"]: p["status"] for p in list_proposals(tmp_path)}
    assert st == {a["id"]: "onaylandı", b["id"]: "reddedildi"}


def test_forged_old_value_cannot_be_approved(tmp_path: Path) -> None:
    a = create_proposal(tmp_path, "wga_ib4", {"segmentation.threshold_scale": 1.2}, "r", "")
    _tamper(tmp_path, a["id"], diff={"segmentation.threshold_scale": {"old": 0.5, "new": 1.2}})
    with pytest.raises(AgentError):
        decide(tmp_path, a["id"], True, run_id=None, shown=_h(tmp_path, a["id"]))


def test_ui_click_after_file_change_is_rejected(tmp_path: Path) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    a = create_proposal(tmp_path, "wga_ib4", {"segmentation.threshold_scale": 1.2}, "r", "")
    at = AppTest.from_file(str(Path(__file__).parents[1] / "src" / "histoai" / "ui" / "app.py"), default_timeout=180)
    at.session_state["project"] = str(tmp_path)
    at.run()
    _tamper(tmp_path, a["id"], rationale="gösterilmeyen yeni gerekçe")  # çizimden sonra, tıklamadan önce
    next(x for x in at.button if x.key == f"prop_Approve_{a['id']}").click().run()
    assert {p["status"] for p in list_proposals(tmp_path)} == {"bekliyor"}
    assert any("changed" in e.value for e in at.error)
