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
from histoai.agent.view import section_code
from histoai.qc.live_progress import JSON_NAME


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None  # yok ya da tam o an değiştiriliyor


def _run(d: Path) -> dict[str, Any]:
    params = max(d.glob("params_*.json"), key=lambda p: p.stat().st_mtime)
    start = params.stat().st_mtime
    records = [r for r in (d / "_runs").glob("analyze_run_*.json") if r.stat().st_mtime >= start]
    rec = max(records, key=lambda p: p.stat().st_mtime) if records else None
    live_path = d / JSON_NAME
    live = _read_json(live_path) if live_path.is_file() and live_path.stat().st_mtime >= start else None
    live = live or {}
    run: dict[str, Any] = {"run_id": None, "stain": params.stem.removeprefix("params_"),
                           "sections_done": live.get("sections_done"), "sections_total": live.get("sections_total")}
    if rec is not None:
        p = (_read_json(rec) or {}).get("parameters") or {}
        n = int(p.get("n_sections", 0))
        # #15 hatalı kesitleri kayda yazar; ajana yalnız sayısı gider (ad ve hata metni gitmez).
        # shortcut: anonim kod (kesit-NN) yok, kayıtta kesitin koşu sırası tutulmuyor; tutulunca eklenmeli
        failed = len(p.get("failed_sections") or [])
        run |= {"run_id": rec.stem, "state": "done", "sections_done": n - failed, "sections_total": n,
                "sections_failed": failed}
        end = rec.stat().st_mtime
    elif live.get("state") == "failed":
        run |= {"state": "failed", "failed_section": section_code(int(live.get("sections_done", 0)) + 1)}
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
    runs = sorted((_run(d) for d in dirs), key=lambda r: r["_start"], reverse=True)
    return {"runs": runs}
