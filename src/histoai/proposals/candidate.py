"""Onaylı önerinin aday koşusu ve eval kapısı; kapıdan geçen öneri proje varsayılanı olur (#10).

Akış (``histoai proposal-run``): öneri ``onaylandı`` ve UI imzası geçerli olmalı, daha önce koşturulmamış
olmalı -> dondurulmuş test hayvanlarında iki analiz: mevcut (proje varsayılanları) ve aday (varsayılanlar +
öneri farkı) -> ``eval.gate.gate_project`` -> ``geçti``: fark proje varsayılanına yazılır, öneri
``kapıdan geçti`` (fark bir kayıtlı model ise kayıttaki ``best`` ona ilerler); ``kaldı``: varsayılan aynen
kalır, öneri ``kapıda kaldı``; ``veri yetmiyor``: varsayılan aynen kalır, öneri ``onaylandı`` kalır (son kapı
sonucu ``last_gate``), araştırmacı hayvan ekleyince yeniden koşturulabilir.
Her karar varsayılan dosyasının imzalı kaydına (defaults.py ``log``) öneri kimliği ve toplam puanlarla yazılır.

Koşu çıktıları ``.histoai/candidates/<id>/`` altındadır (kesit bazında sonuç: izin dosyası okumayı kapatır).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from histoai.agent.contract import AgentError, ExitCode
from histoai.agent.view import agent_view
from histoai.proposals.defaults import load_defaults, save_defaults
from histoai.proposals.store import (
    APPROVED,
    GATE_FAILED,
    GATE_PASSED,
    ID_RE,
    _validated_diff,
    _write,
    approval_verified,
    list_proposals,
)

CANDIDATES = "candidates"  # project_permissions.py Read deny kuralı ile aynı (BAGIMLILIKLAR.md)


def candidates_dir(project: Path, proposal_id: str) -> Path:
    return Path(project) / ".histoai" / CANDIDATES / proposal_id


def _nested(diff: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, change in diff.items():
        *head, last = key.split(".")
        node = out
        for part in head:
            node = node.setdefault(part, {})
        node[last] = change["new"]
    return out


def run_analysis(project: Path, stain: str, out: Path, params: dict[str, Any] | None, animals: list[str]) -> Path:
    """Normal ``histoai analyze`` yolu, alt süreçte (proje varsayılanlarını analyze kendisi okur; ``params``
    onların üstüne). Ekran çıktısı (hayvan adları, değerler) yalnız ``<out>.log`` dosyasına gider."""
    from histoai.ui.core import ProjectPaths, cli_cmd

    out.parent.mkdir(parents=True, exist_ok=True)
    args: list[Any] = ["analyze", ProjectPaths(Path(project)).sample_sheet, "--stain", stain, "--out", out, "--no-live"]
    if params:
        pfile = out.parent / f"{out.name}_params.json"
        pfile.write_text(json.dumps(params), encoding="utf-8")
        args += ["--params", pfile]
    for a in animals:
        args += ["--animal", a]
    with (out.parent / f"{out.name}.log").open("w", encoding="utf-8") as log:
        rc = subprocess.call(cli_cmd(*args), stdout=log, stderr=subprocess.STDOUT, cwd=project)
    if rc != 0:
        raise AgentError("candidate_run_failed")
    return out


def _registry(project: Path):  # noqa: ANN202 - hitl.registry yalnız gerektiğinde yüklenir
    from histoai.hitl.registry import ModelRegistry, project_models_dir

    # analiz alt süreci projenin numune listesini okur, aynı kaydı seçer (cli.py analyze)
    return ModelRegistry(project_models_dir(project))


def _pin_models(project: Path, changes: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Farktaki kayıtlı model ref'lerini koşudan önce sabit sürüme (stain/organ/vNNN) çevirir: aday o sürümle
    koşar, ``best`` yalnız ona ilerler; ``latest`` arada yeni bir modele kayamaz."""
    from histoai.hitl.registry import is_registry_ref

    reg = _registry(project)
    try:
        return {k: {**c, "new": reg.resolve(c["new"]).ref}
                if isinstance(c["new"], str) and is_registry_ref(c["new"]) else c for k, c in changes.items()}
    except (KeyError, ValueError) as e:
        raise AgentError("invalid_proposal") from e


def _advance_models(project: Path, changes: dict[str, dict[str, Any]]) -> None:
    """Kapıdan geçen farktaki (sabitlenmiş) kayıtlı model sürümünü ``best`` yapar (yalnız bu yol ilerletir)."""
    from histoai.eval.gate import PASSED
    from histoai.hitl.registry import is_registry_ref

    reg = _registry(project)
    for change in changes.values():
        if isinstance(change["new"], str) and is_registry_ref(change["new"]):
            reg.advance_best(change["new"], PASSED)


def run_proposal(project: Path, proposal_id: str) -> tuple[dict[str, Any], ExitCode]:
    """Onaylı öneriyi aday olarak koşturur ve kapıya sokar. Dönen özet yalnız karar ve toplam puanlar."""
    from histoai.eval.gate import INSUFFICIENT, PASSED, gate_exit_code, gate_project
    from histoai.eval.split import load_split
    from histoai.ui.core import ProjectPaths, merge

    project = Path(project)
    if not project.is_dir():
        raise AgentError("project_not_found")
    prop = next((p for p in list_proposals(project) if p["id"] == proposal_id), None)
    if not ID_RE.fullmatch(proposal_id) or prop is None:
        raise AgentError("proposal_not_found")
    body = load_defaults(project)
    # veri yetmiyor bir karar değil: yalnız geçti/kaldı kaydı yeniden koşturmayı (gürültüde şans aramayı) kapatır
    if prop["status"] != APPROVED or any(e.get("proposal_id") == proposal_id and e.get("decision") != INSUFFICIENT
                                         for e in body["log"]):
        raise AgentError("proposal_not_approved")
    if not approval_verified(prop):
        raise AgentError("approval_invalid")
    diff = prop.get("diff")
    if not isinstance(diff, dict) or not all(isinstance(v, dict) and "new" in v for v in diff.values()):
        raise AgentError("invalid_proposal")
    # old = projedeki şu anki varsayılan (öneri yazıldığından beri başka bir öneri geçmiş olabilir)
    stain, changes = _validated_diff(prop["stain"], {k: v["new"] for k, v in diff.items()}, project)
    changes = _pin_models(project, changes)
    ProjectPaths(project).ensure()  # izin dosyası, kesit sonuçları yazılmadan önce
    test = list(load_split(project)["test"])
    work = candidates_dir(project, proposal_id)
    shutil.rmtree(work, ignore_errors=True)
    current = run_analysis(project, stain, work / "current", None, test)
    cand = run_analysis(project, stain, work / "candidate", _nested(changes), test)
    gate = gate_project(project, cand, current, record=True)  # eski onaylı setlere yalnız bu yol ekler
    view = agent_view("proposal-run", gate)  # kayda da yalnız ajana gidebilecek toplamlar girer
    passed = gate["decision"] == PASSED
    entry = {"proposal_id": proposal_id, "stain": stain, "at": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
             "decision": gate["decision"], "applied": passed, "changes": changes,
             "approved_by": prop["decision"].get("by"), "approved_at": prop["decision"].get("at"),
             **{k: view.get(k) for k in ("reasons", "measurements", "n_test_animals")}}
    stains = body["stains"]
    if passed:
        stains = {**stains, stain: merge(stains.get(stain, {}), _nested(changes))}
    save_defaults(project, {"stains": stains, "log": [*body["log"], entry]})
    status = GATE_PASSED if passed else APPROVED if gate["decision"] == INSUFFICIENT else GATE_FAILED
    _write(project, {**prop, "status": status,
                     "last_gate": {k: entry[k] for k in ("decision", "at")} | {"reasons": entry["reasons"]}})
    if passed:
        _advance_models(project, changes)
    summary = {"proposal_id": proposal_id, "status": status,
               **{k: view.get(k) for k in ("decision", "reasons", "measurements", "n_test_animals")}}
    return summary, gate_exit_code(gate)
