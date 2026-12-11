"""Öneri dosyalarının okunması, yazılması ve doğrulanması (Streamlit gerektirmez)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from histoai.agent.contract import AgentError
from histoai.proposals.approval import sign, verify

PENDING = "bekliyor"
APPROVED = "onaylandı"
REJECTED = "reddedildi"
GATE_PASSED = "kapıdan geçti"
GATE_FAILED = "kapıda kaldı"
STATUSES = (PENDING, APPROVED, REJECTED, GATE_PASSED, GATE_FAILED)
ID_RE = re.compile(r"prop_\d{8}T\d{6}Z_[0-9a-f]{4}")
KEY_RE = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*")
MAX_TEXT = 1000

Proposal = dict[str, Any]


def proposals_dir(project: Path) -> Path:
    return Path(project) / ".histoai" / "proposals"


def _field(model: type[BaseModel], key: str) -> Any:
    """Noktalı anahtarın gerçek ayar modelindeki alanı; yoksa ``invalid_proposal``."""
    cur: Any = model
    for part in key.split("."):
        if not (isinstance(cur, type) and issubclass(cur, BaseModel)) or part not in cur.model_fields:
            raise AgentError("invalid_proposal")
        field = cur.model_fields[part]
        cur = field.annotation
    if isinstance(cur, type) and issubclass(cur, BaseModel):
        raise AgentError("invalid_proposal")  # yaprak değil, bütün bir bölüm
    return field


def _get(data: dict[str, Any], key: str) -> Any:
    for part in key.split("."):
        data = data[part]
    return data


def _set(data: dict[str, Any], key: str, value: Any) -> None:
    *head, last = key.split(".")
    for part in head:
        data = data[part]
    data[last] = value


def params_snapshot(stain: str, project: Path) -> dict[str, Any]:
    """Boyanın projedeki şu anki varsayılan ayarları (eklenti varsayılanı + proje varsayılanı)."""
    from histoai.plugins import get_plugin
    from histoai.proposals.defaults import project_defaults
    from histoai.ui.core import merge

    try:
        base = get_plugin(stain).Params().model_dump(mode="json")
    except (KeyError, TypeError) as e:
        raise AgentError("invalid_proposal") from e
    return merge(base, project_defaults(project, stain))


def _validated_diff(stain: str, new_values: dict[str, Any], project: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    """Boyayı ve anahtarları/değerleri gerçek ayar modeline karşı doğrular; (normal boya anahtarı, diff).
    ``old`` = projedeki şu anki varsayılan. Hem yazarken, karar verirken hem uygularken çağrılır
    (dosyaya güvenilmez)."""
    from histoai.metadata.schema import normalise_token
    from histoai.plugins import get_plugin

    if not isinstance(new_values, dict) or not new_values:
        raise AgentError("invalid_proposal")
    try:
        plugin = get_plugin(stain)
    except (KeyError, TypeError) as e:
        raise AgentError("invalid_proposal") from e
    base = params_snapshot(stain, project)
    merged = json.loads(json.dumps(base))
    diff: dict[str, dict[str, Any]] = {}
    for key, new in new_values.items():
        if not isinstance(key, str) or not KEY_RE.fullmatch(key):
            raise AgentError("invalid_proposal")
        _field(plugin.Params, key)
        diff[key] = {"old": _get(base, key), "new": new}
        _set(merged, key, new)
    try:
        plugin.Params.model_validate(merged)  # değer türü ve sınırları gerçek modelden
    except ValidationError as e:
        raise AgentError("invalid_proposal") from e
    return normalise_token(plugin.key), diff


def _check_texts(rationale: Any, expected_effect: Any) -> None:
    if not all(isinstance(t, str) and len(t) <= MAX_TEXT for t in (rationale, expected_effect)):
        raise AgentError("invalid_proposal")


def create_proposal(project: Path, stain: str, new_values: dict[str, Any], rationale: str,
                    expected_effect: str) -> Proposal:
    """Doğrulanmış öneriyi ``bekliyor`` durumuyla yazar. Ayarlara dokunmaz."""
    project = Path(project)
    if not project.is_dir():
        raise AgentError("project_not_found")
    _check_texts(rationale, expected_effect)
    stain_key, diff = _validated_diff(stain, new_values, project)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    prop: Proposal = {"id": f"prop_{stamp}_{secrets.token_hex(2)}", "created": stamp, "stain": stain_key,
                      "diff": diff, "rationale": rationale, "expected_effect": expected_effect,
                      "status": PENDING, "decision": None}
    _write(project, prop)
    return prop


def shown_hash(prop: Proposal) -> str:
    """Kullanıcıya gösterilen içeriğin özeti; onay bu özete bağlanır."""
    shown = {k: prop.get(k) for k in ("stain", "diff", "rationale", "expected_effect")}
    return hashlib.sha256(json.dumps(shown, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _write(project: Path, prop: Proposal) -> None:
    d = proposals_dir(project)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{prop['id']}.tmp"
    tmp.write_text(json.dumps(prop, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, d / f"{prop['id']}.json")


def list_proposals(project: Path) -> list[Proposal]:
    """Eskiden yeniye; okunamayan ya da kimliği dosya adına uymayan dosyalar atlanır."""
    out: list[Proposal] = []
    for f in sorted(proposals_dir(project).glob("prop_*.json")):
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(p, dict) and p.get("id") == f.stem and p.get("status") in STATUSES:
            out.append(p)
    return out


def decide(project: Path, proposal_id: str, approve: bool, *, run_id: str | None, shown: str,
           decided_by: str = "ui") -> Proposal:
    """Yalnız UI çağırır: ``bekliyor`` öneriyi onaylar ya da reddeder; karar koşu kimliği ve ayar
    görüntüsüyle kaydedilir. ``shown`` = kullanıcıya gösterilen önerinin ``shown_hash``i; dosya
    gösterimden sonra değiştiyse ya da yüklenen öneri doğrulamadan geçmezse ``invalid_proposal``.

    Karar proje dışındaki anahtarla imzalanır (approval.py); dosyadaki ``status`` tek başına güvenilmez,
    öneriyi uygulayan kod ``approval_verified`` ile doğrular."""
    prop = next((p for p in list_proposals(project) if p["id"] == proposal_id), None)
    if prop is None or prop["status"] != PENDING or prop.get("decision") is not None:
        raise AgentError("invalid_proposal")
    if not ID_RE.fullmatch(prop["id"]):
        raise AgentError("invalid_proposal")
    _check_texts(prop.get("rationale"), prop.get("expected_effect"))
    diff = prop.get("diff")
    if not isinstance(diff, dict) or not all(isinstance(v, dict) and "new" in v for v in diff.values()):
        raise AgentError("invalid_proposal")
    stain_key, fresh = _validated_diff(prop.get("stain"), {k: v["new"] for k, v in diff.items()}, project)
    # old değerleri de güncel varsayılanla eşleşmeli (uydurma old reddedilir)
    if stain_key != prop["stain"] or fresh != diff or shown_hash(prop) != shown:
        raise AgentError("invalid_proposal")
    status = APPROVED if approve else REJECTED
    decision = {"by": decided_by, "at": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), "run_id": run_id}
    decision["sig"] = sign(_approval_payload(prop, status, decision), create_key=True)
    prop = {**prop, "status": status,
            "decision": {**decision, "settings_snapshot": params_snapshot(prop["stain"], project)}}
    _write(Path(project), prop)
    return prop


def _approval_payload(prop: Proposal, status: str, decision: dict[str, Any]) -> dict[str, Any]:
    """İmzalanan içerik: gösterilen öneri (özet), verilen karar, kimin/ne zaman."""
    return {"id": prop.get("id"), "shown": shown_hash(prop), "status": status,
            **{k: decision.get(k) for k in ("by", "at", "run_id")}}


def approval_verified(prop: Proposal) -> bool:
    """Öneri UI'da onaylanmış ve o andan beri gösterilen içeriği değişmemiş mi (imza)."""
    d = prop.get("decision")
    return isinstance(d, dict) and verify(_approval_payload(prop, APPROVED, d), d.get("sig"))


def latest_run_id(project: Path) -> str | None:
    """Projedeki en yeni bitmiş koşunun kimliği (karar kaydına yazılır); yoksa ``None``."""
    from histoai.agent.status import collect_status

    try:
        runs = collect_status(Path(project))["runs"]
    except AgentError:
        return None
    return next((r["run_id"] for r in runs if r.get("run_id")), None)
