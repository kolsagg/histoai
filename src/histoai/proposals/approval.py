"""Onay ve varsayılan ayar kayıtlarının HMAC imzası (ajanın uydurduğu/düzenlediği kaydı ayırt etmek için).

Anahtar proje klasörünün dışında, ``~/.histoai/approval.key`` dosyasındadır (``HISTOAI_APPROVAL_KEY`` ile
başka yol verilebilir). Proje izin dosyası bu klasörü ajanın okuma/yazma araçlarına kapatır
(project_permissions.py). Anahtarı ilk onayda UI oluşturur.

Sınır: aynı kullanıcıyla kabuk ya da Python çalıştırabilen bir ajan anahtarı okuyup imza üretebilir;
imza yalnız dosya araçlarıyla ya da elle yapılan düzenlemeyi yakalar, işletim sistemi düzeyinde ayrım değildir.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any

KEY_ENV = "HISTOAI_APPROVAL_KEY"
DEFAULT_KEY = Path("~/.histoai/approval.key")  # project_permissions.py deny kuralı ile aynı (BAGIMLILIKLAR.md)


def key_path() -> Path:
    return Path(os.environ.get(KEY_ENV) or DEFAULT_KEY).expanduser()


def _key(create: bool) -> bytes | None:
    path = key_path()
    if not path.is_file():
        if not create:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(secrets.token_bytes(32))
    return path.read_bytes()


def _mac(key: bytes, payload: Any) -> str:
    body = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def sign(payload: Any, *, create_key: bool = False) -> str:
    """İmza; anahtar yoksa ``create_key`` ile oluşturulur (yalnız UI onayı), yoksa ``FileNotFoundError``."""
    key = _key(create_key)
    if key is None:
        raise FileNotFoundError("approval key missing")
    return _mac(key, payload)


def verify(payload: Any, sig: Any) -> bool:
    key = _key(False)
    return key is not None and isinstance(sig, str) and hmac.compare_digest(_mac(key, payload), sig)
