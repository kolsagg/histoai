"""``histoai explain <koşu>``: bir koşunun hangi ayarlarla ve hangi modelle yapıldığı (veri yok).

Kaynak: ``_runs/<koşu>.json`` kaydındaki ``parameters.plugin_params``. Ajana yalnız sayısal ve mantıksal
ayarlar, model adı/sürümü gider; metin ayarları (yol ya da ad olabilir) yalnız ``n_other_settings`` olarak sayılır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from histoai.agent.contract import AgentError
from histoai.agent.view import RUN_ID, SETTING_KEY


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out |= _flatten(v, key + ".") if isinstance(v, dict) else {key: v}
    return out


def _model(spec: str | None) -> dict[str, str] | None:
    from histoai.hitl.cellpose_backend import BUILTIN_MODELS
    from histoai.hitl.registry import REGISTRY_PREFIX, is_registry_ref

    if not spec:
        return None
    if spec in BUILTIN_MODELS:
        return {"kind": "builtin", "name": spec}
    if is_registry_ref(spec):
        return {"kind": "registry", "name": spec.removeprefix(REGISTRY_PREFIX)}
    return {"kind": "file"}  # dosya yolu ajana gitmez


def explain_run(run: str, path: Path) -> tuple[dict[str, Any], str]:
    path = Path(path)
    if not path.is_dir() or not RUN_ID.fullmatch(run):  # kimlik biçimi yol sızdırmayı da keser
        raise AgentError("not_found")
    rec = next((f for d in (path, *path.glob("*"), *path.glob("*/*")) if d.is_dir()
                for f in [d / "_runs" / f"{run}.json"] if f.is_file()), None)
    if rec is None:
        raise AgentError("not_found")
    p = json.loads(rec.read_text()).get("parameters") or {}
    flat = _flatten(p.get("plugin_params") or {})
    ok_key = {k: v for k, v in flat.items() if SETTING_KEY.fullmatch(k)}
    nums = [{"key": k, "value": v} for k, v in ok_key.items() if isinstance(v, int | float) and not isinstance(v, bool)]
    flags = [{"key": k, "value": v} for k, v in ok_key.items() if isinstance(v, bool)]
    spec = next((v for k, v in flat.items() if k.endswith("cellpose_model") and isinstance(v, str)), None)
    backend = next((v for k, v in flat.items() if k.endswith("backend") and isinstance(v, str)), None)
    summary = {"run_id": run, "stain": p.get("stain"), "n_sections": p.get("n_sections"), "backend": backend,
               "model": _model(spec) if backend == "cellpose" else None, "settings": nums, "flags": flags,
               "n_other_settings": len(flat) - len(nums) - len(flags)}
    return summary, run
