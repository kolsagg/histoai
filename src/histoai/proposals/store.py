"""Öneri dosyalarının okunması, yazılması ve doğrulanması (Streamlit gerektirmez)."""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from histoai.agent.contract import AgentError

PENDING = "bekliyor"
APPROVED = "onaylandı"
REJECTED = "reddedildi"
STATUSES = (PENDING, APPROVED, REJECTED, "kapıdan geçti", "kapıda kaldı")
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


def params_snapshot(stain: str) -> dict[str, Any]:
    """Boyanın şu anki (varsayılan) ayarları."""
    from histoai.plugins import get_plugin

    try:
        return get_plugin(stain).Params().model_dump(mode="json")
    except KeyError as e:
        raise AgentError("invalid_proposal") from e


def create_proposal(project: Path, stain: str, new_values: dict[str, Any], rationale: str,
                    expected_effect: str) -> Proposal:
    """Doğrulanmış öneriyi ``bekliyor`` durumuyla yazar. Ayarlara dokunmaz."""
    project = Path(project)
    if not project.is_dir():
        raise AgentError("project_not_found")
    if not new_values or len(rationale) > MAX_TEXT or len(expected_effect) > MAX_TEXT:
        raise AgentError("invalid_proposal")
    base = params_snapshot(stain)
    from histoai.plugins import get_plugin

    params_cls = get_plugin(stain).Params
    merged = json.loads(json.dumps(base))
    diff: dict[str, dict[str, Any]] = {}
    for key, new in new_values.items():
        if not KEY_RE.fullmatch(key):
            raise AgentError("invalid_proposal")
        _field(params_cls, key)
        diff[key] = {"old": _get(base, key), "new": new}
        _set(merged, key, new)
    try:
        params_cls.model_validate(merged)  # değer türü ve sınırları gerçek modelden
    except ValidationError as e:
        raise AgentError("invalid_proposal") from e
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    prop: Proposal = {"id": f"prop_{stamp}_{secrets.token_hex(2)}", "created": stamp, "stain": stain,
                      "diff": diff, "rationale": rationale, "expected_effect": expected_effect,
                      "status": PENDING, "decision": None}
    _write(project, prop)
    return prop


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


def decide(project: Path, proposal_id: str, approve: bool, *, run_id: str | None,
           decided_by: str = "ui") -> Proposal:
    """Yalnız UI çağırır: ``bekliyor`` öneriyi onaylar ya da reddeder; karar koşu kimliği ve ayar
    görüntüsüyle kaydedilir. Bekleyen olmayan öneri değişmez."""
    prop = next((p for p in list_proposals(project) if p["id"] == proposal_id), None)
    if prop is None or prop["status"] != PENDING:
        raise AgentError("invalid_proposal")
    prop = {**prop, "status": APPROVED if approve else REJECTED,
            "decision": {"by": decided_by, "at": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                         "run_id": run_id, "settings_snapshot": params_snapshot(prop["stain"])}}
    _write(Path(project), prop)
    return prop


def latest_run_id(project: Path) -> str | None:
    """Projedeki en yeni bitmiş koşunun kimliği (karar kaydına yazılır); yoksa ``None``."""
    from histoai.agent.status import collect_status

    try:
        runs = collect_status(Path(project))["runs"]
    except AgentError:
        return None
    return next((r["run_id"] for r in runs if r.get("run_id")), None)
