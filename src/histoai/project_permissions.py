"""Proje klasorune Claude Code okuma/yazma yasagi (.claude/settings.json permissions.deny) yazar."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

# Goruntuler proje disinda durur: uzantiya gore, diskin her yerinde (//**) yasak.
IMAGE_EXTENSIONS = ("lif", "czi", "tif", "tiff", "ome.tif", "png", "jpg", "npy", "npz", "h5")


def deny_rules(folders: Iterable[str]) -> list[str]:
    rules = [f"Read(//**/*.{e})" for e in IMAGE_EXTENSIONS]
    rules += ["Read(//**/*.zarr)", "Read(//**/*.zarr/**)"]
    # "/klasor/**" ayar dosyasinin bulundugu proje kokune gore cozulur
    rules += [f"Read(/{f}/**)" for f in folders]
    # Öneri onayı ve proje varsayılanı (.histoai/) ile bu izin dosyası ajanın dosya araçlarıyla yazılamaz;
    # onay imza anahtarı (~/.histoai/, proposals/approval.py ile aynı) okunamaz/yazılamaz; aday koşular
    # kesit bazında sonuç tutar. shortcut: kabuk/Python çalıştıran ajanı durdurmaz, gerekirse ayrı OS kullanıcısı
    rules += ["Edit(/.histoai/**)", "Edit(/.claude/**)", "Read(/.histoai/candidates/**)",
              "Read(~/.histoai/**)", "Edit(~/.histoai/**)"]
    return rules


def write_deny_rules(root: Path, folders: Iterable[str]) -> None:
    """Var olan dosyayi korur; yalniz eksik deny kurallarini sona ekler."""
    path = Path(root) / ".claude" / "settings.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    deny = data.setdefault("permissions", {}).setdefault("deny", [])
    missing = [r for r in deny_rules(folders) if r not in deny]
    if not missing and path.exists():
        return
    deny.extend(missing)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
