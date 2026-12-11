"""Eval raporu sayfasının verisi: yerel dosyalardan okur, görüntü görmez (yalnız UI kullanır, ajana gitmez).

Girdi (``05_manual/``): ``compare_sections.csv`` + ``compare_metrics.csv`` (eval compare),
isteğe bağlı ``gate_result.json`` (eval gate). Anonim kod ajanın gördüğü şemayla aynıdır
(``section_code``); gerçek adla eşleşme yalnız burada üretilir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from histoai.agent.status import read_json
from histoai.eval.codes import code_table
from histoai.eval.gate import FAILED, INSUFFICIENT, PASSED, RESULT_NAME
from histoai.eval.project import METRICS_OUT, SECTIONS_OUT

WORST_N = 5
# kapı kararı (ölçüm başına "change") -> durum
STATUS = {"better": PASSED, "worse": FAILED, "no_change": INSUFFICIENT, "too_few_animals": INSUFFICIENT}
EXPLAIN = {
    PASSED: "Yeni ayar elle ölçüme eskisinden belirgin biçimde daha yakın.",
    FAILED: "Yeni ayar elle ölçümden eskisinden belirgin biçimde daha uzak.",
    INSUFFICIENT: "Fark gürültüden ayırt edilemiyor ya da test hayvanı az; daha çok hayvan ölçülmeli.",
}
NEXT = {"compare": "histoai eval template, elle ölçümü doldurup histoai eval compare <proje>"}


def section_names(root: Path, sections: pd.DataFrame) -> pd.DataFrame:
    """Kod -> gerçek ad; kodlar tüm yüzeylerle aynı evrenden (``eval.codes``)."""
    t = code_table(root, sections)
    return t.assign(name=t["animal_id"] + " / " + t["section_id"])[["code", "name", "animal_id", "section_id"]]


def _measurement_rows(metrics: pd.DataFrame, gate: dict[str, Any] | None) -> list[dict[str, Any]]:
    by_m = {r["measurement"]: r for r in (gate or {}).get("measurements", [])}
    rows = []
    for r in metrics.to_dict("records"):
        g = by_m.get(r["measurement"])
        status = STATUS.get(g["change"]) if g else None
        rows.append({**r, "status": status, "explain": EXPLAIN.get(status, "") if status else "",
                     "gate": g})
    return rows


def build_report(root: Path) -> dict[str, Any]:
    """Sayfa verisi. Dosya yoksa ``missing`` bu sayfanın söyleyeceği komutları listeler (çökmez)."""
    manual_dir = Path(root) / "05_manual"
    sec_p, met_p = manual_dir / SECTIONS_OUT, manual_dir / METRICS_OUT
    if not (sec_p.is_file() and met_p.is_file()):
        return {"missing": [NEXT["compare"]], "measurements": [], "decision": None, "gate_missing": True}
    try:
        sections = pd.read_csv(sec_p, dtype={"animal_id": str, "section_id": str})
        metrics = pd.read_csv(met_p)
    except (OSError, ValueError, pd.errors.ParserError):
        return {"missing": [NEXT["compare"]], "measurements": [], "decision": None, "gate_missing": True}
    gate = read_json(manual_dir / RESULT_NAME)
    names = section_names(root, sections)
    code_of = {(a, s): c for a, s, c in zip(names["animal_id"], names["section_id"], names["code"], strict=True)}
    sections = sections.assign(code=[code_of[(a, s)] for a, s in zip(sections["animal_id"], sections["section_id"],
                                                                     strict=True)],
                               mean=(sections["program"] + sections["manual"]) / 2)
    nz = sections[sections["manual"] != 0]
    pct = (nz["difference"].abs() / nz["manual"].abs() * 100).rename("percent_error")
    worst = nz.assign(percent_error=pct).nlargest(WORST_N, "percent_error")[
        ["code", "measurement", "manual", "program", "percent_error"]].reset_index(drop=True)
    return {"missing": [], "gate_missing": gate is None, "decision": (gate or {}).get("decision"),
            "measurements": _measurement_rows(metrics, gate),
            "bland_altman": sections[["code", "measurement", "mean", "difference"]],
            "worst": worst, "names": names}
