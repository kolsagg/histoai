"""Proje varsayılan ayarları: ``<proje>/.histoai/defaults.json`` (eklenti varsayılanlarının üstüne).

Dosya::

    {"stains": {"<boya>": {<iç içe kısmi ayarlar>}},
     "log": [{"proposal_id", "stain", "at", "decision", "applied", "changes", "approved_by", "approved_at",
              "reasons", "measurements", "n_test_animals"}],
     "sig": "<HMAC>"}

Yalnız kapıdan geçen onaylı öneri ``stains``i değiştirir (proposals/candidate.py); her kapı kararı (geçen ve
kalan) ``log``a yazılır, aynı öneri ikinci kez koşturulamaz. ``analyze`` bu dosyayı numune listesinin
klasöründen (proje kökü) okur; imza tutmazsa analiz çalışmaz (dosya histoai dışında değiştirilmiş).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from histoai.agent.contract import AgentError
from histoai.proposals.approval import sign, verify

DEFAULTS_NAME = "defaults.json"


def defaults_path(project: Path) -> Path:
    return Path(project) / ".histoai" / DEFAULTS_NAME


def load_defaults(project: Path) -> dict[str, Any]:
    """İmzası doğrulanmış dosya; yoksa boş varsayılan, imza tutmazsa ``defaults_invalid``."""
    path = defaults_path(project)
    if not path.is_file():
        return {"stains": {}, "log": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        body = {"stains": data["stains"], "log": data["log"]}
    except (OSError, ValueError, TypeError, KeyError) as e:
        raise AgentError("defaults_invalid") from e
    if not verify(body, data.get("sig")):
        raise AgentError("defaults_invalid")
    return body


def save_defaults(project: Path, body: dict[str, Any]) -> None:
    path = defaults_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**body, "sig": sign(body)}, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def project_defaults(project: Path, stain: str) -> dict[str, Any]:
    """Boyanın proje varsayılanları (eklenti varsayılanından farklı kısmi ayarlar); yoksa ``{}``."""
    from histoai.metadata.schema import normalise_token

    return load_defaults(project)["stains"].get(normalise_token(stain), {})

