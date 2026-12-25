"""Onaylı önerinin aday koşusu, kapısı ve varsayılan ayar (#10), sentetik koşu klasörleriyle.

Gerçek analiz yerine ``candidate.run_analysis`` sentetik ``sections.csv`` yazar (#6 kapı testlerindeki gibi):
mevcut ayar ``CUR`` hatasıyla, aday kendi hatasıyla ölçer. Gerçek analiz yolu ayrı bir küçük testte.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agent_privacy import assert_agent_safe
from test_eval_gate import CUR, _split, _truth, _write_manual, _write_run, _write_sheet
from typer.testing import CliRunner

from histoai.cli import app
from histoai.proposals import candidate, create_proposal, decide, list_proposals, shown_hash
from histoai.proposals.defaults import load_defaults

runner = CliRunner()
BETTER = {"csa": (0.05, 3), "capillary_density": (0.10, 2)}  # CSA %20 -> %5: kapıdan geçer
WORSE = {"csa": (0.05, 3), "capillary_density": (0.30, 4)}  # kapiller kötüleşir: kalır
KEY = "segmentation.threshold_scale"


@pytest.fixture(autouse=True)
def _key(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # onay anahtarı gerçek ev klasörüne yazılmasın
    monkeypatch.setenv("HISTOAI_APPROVAL_KEY", str(tmp_path_factory.mktemp("key") / "approval.key"))


def _project(root: Path, mp: pytest.MonkeyPatch, cand_errs: dict, n: int = 12) -> tuple[Path, list]:
    truth = _truth(n)
    _write_manual(root, truth)
    _split(root)
    sheet = _write_sheet(root, truth)
    calls: list = []

    def fake_run(project: Path, stain: str, out: Path, params: dict | None, animals: list[str]) -> Path:
        calls.append((out.name, params, sorted(animals)))
        return _write_run(out, truth, cand_errs if params else CUR)

    mp.setattr(candidate, "run_analysis", fake_run)
    return sheet, calls


def _approved(root: Path, value: float = 1.2) -> str:
    p = create_proposal(root, "wga_ib4", {KEY: value}, "Membranlar bolunuyor", "")
    decide(root, p["id"], True, run_id=None, shown=shown_hash(p))
    return p["id"]


def _run(root: Path, pid: str):
    return runner.invoke(app, ["proposal-run", pid, "--path", str(root), "--json"])


def _status(root: Path, pid: str) -> str:
    return {p["id"]: p["status"] for p in list_proposals(root)}[pid]


def test_passing_proposal_becomes_the_default_and_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sheet, calls = _project(tmp_path, monkeypatch, BETTER)
    pid = _approved(tmp_path)
    res = _run(tmp_path, pid)
    runs = [tmp_path / ".histoai" / "candidates" / pid / d for d in ("candidate", "current")]
    env = assert_agent_safe(res.stdout, sheet, run_dirs=runs, extra_paths=[tmp_path], stderr=res.stderr)
    assert res.exit_code == 0 and res.stderr == "", res.stdout
    s = env["summary"]
    assert s["proposal_id"] == pid and s["decision"] == "geçti" and s["status"] == "kapıdan geçti"
    by = {m["measurement"]: m for m in s["measurements"]}
    assert by["csa"]["change"] == "better" and by["csa"]["candidate_error"] == pytest.approx(5, abs=1)
    assert _status(tmp_path, pid) == "kapıdan geçti"
    # aday ve mevcut koşu yalnız dondurulmuş test hayvanlarında, aday öneri farkıyla
    test = sorted(json.loads((tmp_path / "05_manual" / "split.json").read_text(encoding="utf-8"))["test"])
    assert sorted(calls, key=lambda c: c[0]) == [("candidate", {"segmentation": {"threshold_scale": 1.2}}, test),
                                                ("current", None, test)]
    d = load_defaults(tmp_path)
    assert d["stains"] == {"wga_ib4": {"segmentation": {"threshold_scale": 1.2}}}
    (entry,) = d["log"]
    assert entry["proposal_id"] == pid and entry["decision"] == "geçti" and entry["applied"] is True
    assert entry["changes"] == {KEY: {"old": 1.0, "new": 1.2}} and entry["approved_by"] == "ui"
    assert {m["measurement"] for m in entry["measurements"]} == {"csa", "capillary_density"}
    assert (tmp_path / "05_manual" / "gate_sets.json").is_file()  # geçen set eski onaylı setlere eklenir


@pytest.mark.parametrize(("errs", "n", "decision", "status"), [(WORSE, 12, "kaldı", "kapıda kaldı"),
                                                               (BETTER, 6, "veri yetmiyor", "onaylandı")])
def test_gate_failure_keeps_the_old_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, errs: dict, n: int,
                                            decision: str, status: str) -> None:
    sheet, _ = _project(tmp_path, monkeypatch, errs, n=n)
    pid = _approved(tmp_path)
    res = _run(tmp_path, pid)
    env = assert_agent_safe(res.stdout, sheet, extra_paths=[tmp_path], stderr=res.stderr)
    assert res.exit_code == 4 and env["ok"] is True
    assert env["summary"]["decision"] == decision and env["summary"]["status"] == status
    assert _status(tmp_path, pid) == status
    d = load_defaults(tmp_path)
    assert d["stains"] == {}  # eski ayar aynen kalır
    (entry,) = d["log"]
    assert entry["proposal_id"] == pid and entry["decision"] == decision and entry["applied"] is False


def test_not_enough_data_keeps_the_proposal_runnable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # veri yetmiyor bir ret değil: araştırmacı hayvan ekleyince aynı onaylı öneri yeniden koşturulur (P8)
    _, calls = _project(tmp_path, monkeypatch, BETTER, n=6)
    pid = _approved(tmp_path)
    assert _run(tmp_path, pid).exit_code == 4
    last = next(p for p in list_proposals(tmp_path) if p["id"] == pid)["last_gate"]
    assert last["decision"] == "veri yetmiyor" and last["reasons"] == ["too_few_animals"]
    calls.clear()
    res = _run(tmp_path, pid)
    assert res.exit_code == 4 and json.loads(res.stdout)["summary"]["status"] == "onaylandı" and len(calls) == 2
    assert [e["decision"] for e in load_defaults(tmp_path)["log"]] == ["veri yetmiyor", "veri yetmiyor"]


@pytest.mark.parametrize(("errs", "best"), [(BETTER, "v002"), (WORSE, None)])
def test_passing_model_proposal_advances_best_and_failing_does_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                   errs: dict, best: str | None) -> None:
    # kayıttaki "best" yalnız onaylı önerinin kapıdan geçmesiyle ilerler (F2); ajanın kabuğunda (ortam değişkeni
    # yok) kayıt projenin 03_models'i, UI'nin okuduğu kayıt (D2)
    from histoai.hitl.registry import ModelRegistry
    from histoai.ui.core import ProjectPaths

    monkeypatch.delenv("HISTOAI_MODELS_DIR", raising=False)
    reg = ModelRegistry(ProjectPaths(tmp_path).models)
    for i in range(2):
        (tmp_path / f"w{i}.bin").write_bytes(bytes([i]))
        reg.register("wga_ib4", "heart", tmp_path / f"w{i}.bin", {}, move=False)
    _project(tmp_path, monkeypatch, errs)
    p = create_proposal(tmp_path, "wga_ib4", {"segmentation.cellpose_model": "wga_ib4/heart/v002"}, "yeni model", "")
    decide(tmp_path, p["id"], True, run_id=None, shown=shown_hash(p))
    _run(tmp_path, p["id"])
    assert getattr(reg.best("wga_ib4", "heart"), "version", None) == best


def _file(root: Path, pid: str) -> Path:
    return root / ".histoai" / "proposals" / f"{pid}.json"


def _edit(root: Path, pid: str, **changes) -> None:  # noqa: ANN003
    d = json.loads(_file(root, pid).read_text(encoding="utf-8"))
    _file(root, pid).write_text(json.dumps({**d, **changes}), encoding="utf-8")


def _refused(root: Path, pid: str, code: str, calls: list) -> None:
    res = _run(root, pid)
    env = json.loads(res.stdout)
    assert res.exit_code == 5 and env["ok"] is False and env["error"]["code"] == code, res.stdout
    assert calls == [] and load_defaults(root)["stains"] == {}  # hiçbir koşu başlamadı, varsayılan aynı


def test_pending_proposal_is_not_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, calls = _project(tmp_path, monkeypatch, BETTER)
    p = create_proposal(tmp_path, "wga_ib4", {KEY: 1.2}, "r", "")
    _refused(tmp_path, p["id"], "proposal_not_approved", calls)


def test_forged_approval_without_ui_signature_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, calls = _project(tmp_path, monkeypatch, BETTER)
    _approved(tmp_path, 1.1)  # anahtar var: imza yalnız eksik değil, sahte
    p = create_proposal(tmp_path, "wga_ib4", {KEY: 1.2}, "r", "")
    _edit(tmp_path, p["id"], status="onaylandı", decision={"by": "ui", "at": "20261211T101010Z", "run_id": None,
                                                           "sig": "0" * 64})
    _refused(tmp_path, p["id"], "approval_invalid", calls)


def test_approved_proposal_edited_afterwards_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, calls = _project(tmp_path, monkeypatch, BETTER)
    pid = _approved(tmp_path)
    d = json.loads(_file(tmp_path, pid).read_text(encoding="utf-8"))
    _edit(tmp_path, pid, diff={KEY: {"old": 1.0, "new": 3.0}})  # onaydan sonra değer değişti
    _refused(tmp_path, pid, "approval_invalid", calls)
    _edit(tmp_path, pid, diff=d["diff"], rationale="baska")
    _refused(tmp_path, pid, "approval_invalid", calls)


def test_rejected_proposal_flipped_to_approved_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, calls = _project(tmp_path, monkeypatch, BETTER)
    p = create_proposal(tmp_path, "wga_ib4", {KEY: 1.2}, "r", "")
    decide(tmp_path, p["id"], False, run_id=None, shown=shown_hash(p))
    _edit(tmp_path, p["id"], status="onaylandı")
    _refused(tmp_path, p["id"], "approval_invalid", calls)


def test_gated_proposal_cannot_be_rerun_even_if_status_is_reset(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    _, calls = _project(tmp_path, monkeypatch, WORSE)
    pid = _approved(tmp_path)
    assert _run(tmp_path, pid).exit_code == 4
    _edit(tmp_path, pid, status="onaylandı")  # gürültüde şans aramak için yeniden koşturma
    calls.clear()
    res = _run(tmp_path, pid)
    assert res.exit_code == 5 and json.loads(res.stdout)["error"]["code"] == "proposal_not_approved"
    assert calls == []


def test_defaults_file_edited_outside_histoai_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sheet, _ = _project(tmp_path, monkeypatch, BETTER)
    assert _run(tmp_path, _approved(tmp_path)).exit_code == 0
    nxt = _approved(tmp_path, 1.1)
    f = tmp_path / ".histoai" / "defaults.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["stains"]["wga_ib4"]["segmentation"]["threshold_scale"] = 5.0  # imzasız varsayılan değişikliği
    f.write_text(json.dumps(d), encoding="utf-8")
    res = _run(tmp_path, nxt)
    assert res.exit_code == 2 and json.loads(res.stdout)["error"]["code"] == "defaults_invalid"
    # analiz de değiştirilmiş varsayılanla çalışmaz (görüntü açılmadan durur)
    res = runner.invoke(app, ["analyze", str(sheet), "--out", str(tmp_path / "x"), "--no-live"])
    assert res.exit_code == 2 and "defaults.json" in res.stderr and not (tmp_path / "x" / "sections.csv").exists()


def test_unknown_proposal_id(tmp_path: Path) -> None:
    res = runner.invoke(app, ["proposal-run", "prop_20261211T101010Z_abcd", "--path", str(tmp_path), "--json"])
    assert res.exit_code == 3 and json.loads(res.stdout)["error"]["code"] == "proposal_not_found"


@pytest.mark.slow
def test_real_analysis_uses_project_defaults_and_candidate_diff(tmp_path: Path) -> None:
    from histoai.fixtures import SectionParams, write_fixture_set
    from histoai.proposals.defaults import save_defaults

    sheet = write_fixture_set(tmp_path, animals_per_group=1, sections_per_animal=1,
                              base=SectionParams(height_px=256, width_px=256, pixel_size_um=0.5))
    animal = sheet.read_text(encoding="utf-8").splitlines()[1].split(",")[0]
    _approved(tmp_path)  # anahtar oluşur
    save_defaults(tmp_path, {"stains": {"wga_ib4": {"segmentation": {"threshold_scale": 1.3}}}, "log": []})
    out = tmp_path / ".histoai" / "candidates" / "p"
    candidate.run_analysis(tmp_path, "wga_ib4", out / "current", None, [animal])
    candidate.run_analysis(tmp_path, "wga_ib4", out / "candidate", {"capillaries": {"threshold_scale": 0.9}}, [animal])

    def used(run: str) -> dict:
        return json.loads((out / run / "params_wga_ib4.json").read_text(encoding="utf-8"))["params"]

    assert used("current")["segmentation"]["threshold_scale"] == 1.3  # proje varsayılanı
    assert used("candidate")["segmentation"]["threshold_scale"] == 1.3
    assert used("candidate")["capillaries"]["threshold_scale"] == 0.9 != used("current")["capillaries"]["threshold_scale"]
    assert (out / "candidate" / "sections.csv").is_file()


def test_ui_shows_gate_result_per_proposal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    _project(tmp_path, monkeypatch, BETTER)
    passed = _approved(tmp_path)
    assert _run(tmp_path, passed).exit_code == 0
    pending = create_proposal(tmp_path, "wga_ib4", {"capillaries.threshold_scale": 0.9}, "r", "")
    at = AppTest.from_file(str(Path(__file__).parents[1] / "src" / "histoai" / "ui" / "app.py"), default_timeout=180)
    at.session_state["project"] = str(tmp_path)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    texts = [t.value for t in at.text]
    gate = [t for t in texts if t.startswith("Gate:")]
    assert len(gate) == 1 and "geçti" in gate[0] and "now the project default" in gate[0]
    assert any(passed in t and "kapıdan geçti" in t for t in texts)
    assert any(pending["id"] in t and "bekliyor" in t for t in texts)


def test_floating_model_ref_is_pinned_before_the_run_and_only_that_version_becomes_best(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # "latest" kapı koşusu sırasında yeni bir modele kayarsa kapıdan geçmemiş model best olmamalı (F2)
    from histoai.hitl.registry import ModelRegistry
    from histoai.ui.core import ProjectPaths

    monkeypatch.delenv("HISTOAI_MODELS_DIR", raising=False)
    reg = ModelRegistry(ProjectPaths(tmp_path).models)

    def register(i: int) -> None:
        (tmp_path / f"w{i}.bin").write_bytes(bytes([i]))
        reg.register("wga_ib4", "heart", tmp_path / f"w{i}.bin", {}, move=False)

    register(0)
    register(1)
    _, calls = _project(tmp_path, monkeypatch, BETTER)
    fake_run = candidate.run_analysis

    def run_then_register(project: Path, stain: str, out: Path, params: dict | None, animals: list[str]) -> Path:
        if params:
            register(2)  # aday koşarken yeni (kapıdan geçmemiş) model kaydedilir
        return fake_run(project, stain, out, params, animals)

    monkeypatch.setattr(candidate, "run_analysis", run_then_register)
    p = create_proposal(tmp_path, "wga_ib4", {"segmentation.cellpose_model": "wga_ib4/heart/latest"}, "yeni model", "")
    decide(tmp_path, p["id"], True, run_id=None, shown=shown_hash(p))
    assert _run(tmp_path, p["id"]).exit_code == 0
    assert calls[-1][1] == {"segmentation": {"cellpose_model": "wga_ib4/heart/v002"}}
    assert reg.best("wga_ib4", "heart").version == "v002" and reg.resolve("wga_ib4/heart/latest").version == "v003"


def test_advance_best_refuses_a_floating_ref(tmp_path: Path) -> None:
    from histoai.hitl.registry import ModelRegistry

    reg = ModelRegistry(tmp_path)
    (tmp_path / "w.bin").write_bytes(b"0")
    reg.register("wga_ib4", "heart", tmp_path / "w.bin", {}, move=False)
    for ref in ("wga_ib4/heart/latest", "wga_ib4/heart/best", "wga_ib4/heart/default"):
        with pytest.raises(ValueError, match="pinned"):
            reg.advance_best(ref, "geçti")
    assert reg.best("wga_ib4", "heart") is None
