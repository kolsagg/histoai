"""Proje klasorune Claude Code okuma/yazma yasagi (.claude/settings.json permissions.deny) yazar."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

# Goruntuler proje disinda durur: uzantiya gore, diskin her yerinde (//**) yasak.
IMAGE_EXTENSIONS = ("lif", "czi", "tif", "tiff", "ome.tif", "png", "jpg", "jpeg", "npy", "npz", "h5")


def deny_rules(folders: Iterable[str]) -> list[str]:
    # büyük/küçük harf eşleşmesi doğrulanmadı: her uzantı iki yazımıyla ayrı kural (karışık .Tif kapsanmaz)
    rules = [f"Read(//**/*.{c})" for e in IMAGE_EXTENSIONS for c in (e, e.upper())]
    rules += [f"Read(//**/*.{z})" for e in ("zarr", "ZARR") for z in (e, f"{e}/**")]
    # "/klasor/**" ayar dosyasinin bulundugu proje kokune gore cozulur
    rules += [f"Read(/{f}/**)" for f in folders]
    # elle ölçüm klasörü araştırmacının, program çıktısı yalnız gerçek analyze koşusundan: ajan ikisine de dosya
    # araçlarıyla yazıp eval'e okutamasın (eval/project.py read_manual, compare/points)
    from histoai.ui.core import PROJECT_SUBDIRS

    # model kaydı: ajan best.json yazıp kapıdan geçmemiş modeli varsayılan yapamasın (D1)
    rules += [f"Edit(/{PROJECT_SUBDIRS[k]}/**)" for k in ("manual", "analysis", "models")]
    # Öneri onayı ve proje varsayılanı (.histoai/) ile bu izin dosyası ajanın dosya araçlarıyla yazılamaz;
    # onay imza anahtarı (~/.histoai/, proposals/approval.py ile aynı) okunamaz/yazılamaz; aday koşular
    # kesit bazında sonuç tutar. shortcut: kabuk/Python çalıştıran ajanı durdurmaz, gerekirse ayrı OS kullanıcısı
    rules += ["Edit(/.histoai/**)", "Edit(/.claude/**)", "Read(/.histoai/candidates/**)",
              "Read(~/.histoai/**)", "Edit(~/.histoai/**)"]
    # numune listesi (ui/core.py ProjectPaths.sample_sheet) ve yedekleri: hayvan/kesit kimliği, grup, görüntü yolu
    rules += ["Read(/sample_sheet.csv)", "Read(/.histoai/sheet_backups/**)"]
    from histoai.proposals.approval import key_path

    key_dir = key_path().parent.resolve()
    if key_dir != Path("~/.histoai").expanduser().resolve():  # HISTOAI_APPROVAL_KEY anahtarı taşıdıysa
        rules += [f"{t}(/{_rule_path(key_dir)}/**)" for t in ("Read", "Edit")]
    return rules


def _rule_path(p: Path) -> str:
    """Mutlak yol, Claude Code izin biçiminde: Windows ``C:/x`` -> ``/c/x``."""
    s = p.as_posix()
    return f"/{s[0].lower()}{s[2:]}" if s[1:2] == ":" else s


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
