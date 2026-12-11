"""``histoai status``: analiz koşularının durumu, yalnız koşu dosyalarından türetilir.

Bir analiz klasörü ``params_<boya>.json`` içeren klasördür (koşu başında yazılır). Durum:
- ``done``: bu koşudan sonra yazılmış ``_runs/analyze_run_*.json`` kaydı var,
- ``failed``: ``live_progress.json`` durumu ``failed`` (hatalı kesit anonim kodla verilir),
- ``running``: ``live_progress.json`` sürüyor,
- ``unknown``: canlı önizleme kapalıyken kayıt yok (sürüyor ya da yarıda kesilmiş).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from histoai.agent.contract import AgentError
from histoai.qc.live_progress import JSON_NAME


def read_json(path: Path) -> dict[str, Any] | None:
    """JSON nesnesi; dosya yok, bozuk ya da tam o an değiştiriliyorsa ``None``."""
    try:
        v = json.loads(path.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def _failed_code(root: Path, live: dict[str, Any]) -> str | None:
    """Hatalı kesitin anonim kodu: canlı kayıttaki ``hayvan/kesit`` adı, proje evrenindeki koda eşlenir
    (``eval.codes``; status, suggest ve report aynı kodu verir). Eşleşmezse kod verilmez."""
    from histoai.eval.codes import code_table

    # verilen klasör proje kökü ya da analiz klasörü olabilir: numune listesi en çok iki üst klasörde aranır
    tables = [code_table(r) for r in (root, *root.parents[:2])]
    t = next((t for t in tables if len(t)), None)
    if t is None:
        return None
    names = dict(zip(t["animal_id"] + "/" + t["section_id"], t["code"], strict=True))
    return names.get(str(live.get("section")))


def _run(d: Path, root: Path) -> dict[str, Any]:
    params = max(d.glob("params_*.json"), key=lambda p: p.stat().st_mtime)
    start = params.stat().st_mtime
    records = [r for r in (d / "_runs").glob("analyze_run_*.json") if r.stat().st_mtime >= start]
    rec = max(records, key=lambda p: p.stat().st_mtime) if records else None
    live_path = d / JSON_NAME
    live = read_json(live_path) if live_path.is_file() and live_path.stat().st_mtime >= start else None
    live = live or {}
    run: dict[str, Any] = {"run_id": None, "stain": params.stem.removeprefix("params_"),
                           "sections_done": live.get("sections_done"), "sections_total": live.get("sections_total")}
    if rec is not None:
        p = (read_json(rec) or {}).get("parameters") or {}
        n = int(p.get("n_sections", 0))
        # #15 hatalı kesitleri kayda yazar; ajana yalnız sayısı gider (ad ve hata metni gitmez).
        failed = len(p.get("failed_sections") or [])
        run |= {"run_id": rec.stem, "state": "done", "sections_done": n - failed, "sections_total": n,
                "sections_failed": failed}
        end = rec.stat().st_mtime
    elif live.get("state") == "failed":
        run["state"] = "failed"
        if code := _failed_code(root, live):
            run["failed_section"] = code
        end = live_path.stat().st_mtime
    else:
        run["state"] = "running" if live.get("state") in {"running", "section_done"} else "unknown"
        end = time.time()
    run["duration_s"] = round(end - start, 1)
    run["_start"] = start
    return run


def collect_status(path: Path) -> dict[str, Any]:
    """``path`` (proje klasörü ya da analyze --out klasörü) ve iki alt düzeyindeki koşular,
    en yenisi önce. Hiç koşu yoksa ``not_found``."""
    path = Path(path)
    if not path.is_dir():
        raise AgentError("not_found")
    dirs = [d for d in (path, *path.glob("*"), *path.glob("*/*")) if d.is_dir() and any(d.glob("params_*.json"))]
    if not dirs:
        raise AgentError("not_found")
    runs = sorted((_run(d, path) for d in dirs), key=lambda r: r["_start"], reverse=True)
    return {"runs": runs}
