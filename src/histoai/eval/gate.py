"""Eval kapısı: aday sonuç mevcut sonuçtan gürültü payından fazla iyi mi (görüntü görmez).

Girdi: aday ve mevcut analiz klasörlerinin kesit tabloları, elle ölçüm tablosu, dondurulmuş ayrım.
Yalnız test kümesindeki hayvanlar ve üç tarafta da (aday, mevcut, elle) bulunan kesitler kullanılır.

Hata ölçüsü: kesit başına yüzde hata ``|program - elle| / |elle| * 100`` (elle 0 ise kesit atlanır).
Tekrar ölçümü varsa çıta ``R`` = araştırmacının tekrar farkı (aynı kesitin tekrarlarında
``(en büyük - en küçük) / ortalama * 100``, kesitler üzerinden ortalama, ölçüm başına); kesit hatası
``max(0, yüzde hata - R)`` olur: programdan araştırmacının kendisinden tutarlı olması beklenmez,
R altındaki fark ne iyileşme ne kötüleşme sayılır. Tekrar yoksa R = 0.

Eşli bootstrap: hayvan başına ortalama kesit hatası alınır, fark ``d = aday - mevcut`` (negatif =
aday iyi). Hayvanlar yerine koyarak ``N_BOOT`` kez yeniden örneklenir, ortalama d'nin studentize
(bootstrap-t) güven aralığı alınır (az hayvanda yüzdelik aralık fazla dar kalır). Aralık düzeyi
Bonferroni ile ölçüm sayısına bölünür (5 ölçümde %99): beş ölçümden birinin şans eseri "iyileşmesi"
kapıyı geçirmesin.

Karar:
- kaldı: herhangi bir ölçümde (test kümesi ya da kayıtlı eski set) aralığın alt ucu > 0, ya da adayda
  mevcut sonuçta olan kesitler eksik (eksik kesit hatayı gizleyemez).
- veri yetmiyor: bir ölçümde test hayvanı ``MIN_ANIMALS`` altında ya da hiçbir ölçümde üst uç < 0 değil.
- geçti: en az bir ölçümde üst uç < 0, hiçbir ölçüm kötüleşmemiş, hepsinde yeterli hayvan var.
Geçen kesit seti ``05_manual/gate_sets.json``e "eski onaylı set" olarak kaydedilir; sonraki kapılarda
aday bu setlerin hiçbirinde kötüleşemez.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from histoai.agent.contract import AgentError, ExitCode
from histoai.eval.metrics import direction
from histoai.eval.project import _project, read_manual
from histoai.eval.split import load_split
from histoai.eval.tables import KEY, load_program, pair

PASSED, FAILED, INSUFFICIENT = "geçti", "kaldı", "veri yetmiyor"  # kapı kararları (tek tanım)
MIN_ANIMALS = 6  # en az 6 test hayvanı: 6/6 aynı yön, işaret testinde iki yönlü p = 0.03
N_BOOT = 10_000
ALPHA = 0.05
SEED = 0
SETS_NAME = "gate_sets.json"
RESULT_NAME = "gate_result.json"  # son kapı kararı; yalnız yerel UI raporu okur


def replicate_threshold(manual: pd.DataFrame) -> dict[str, float]:
    """Ölçüm başına araştırmacının tekrar farkı (yüzde); tekrarı olmayan ölçüm sözlükte yok."""
    g = manual.dropna(subset=["measurement"]).groupby(KEY)["value"].agg(["count", "min", "max", "mean"])
    rep = g[(g["count"] > 1) & (g["mean"] != 0)]
    rel = (rep["max"] - rep["min"]) / rep["mean"].abs() * 100
    return {str(k): float(v) for k, v in rel.groupby(level="measurement").mean().items()}


def _section_errors(paired: pd.DataFrame, threshold: dict[str, float]) -> pd.Series:
    pct = (paired["program"] - paired["manual"]).abs() / paired["manual"].abs() * 100
    return (pct - paired["measurement"].map(threshold).fillna(0.0)).clip(lower=0)


def _bootstrap(d: np.ndarray, alpha: float) -> tuple[float, float]:
    """Ortalama d için studentize (bootstrap-t) aralık, Efron & Tibshirani 1993 böl. 12.5. Düz yüzdelik
    aralık 6 hayvanda sıfır etkide "iyileşme"yi hedefin ~5 katı sıklıkta buluyordu (gürültüyü geçirir)."""
    n, mean = len(d), float(d.mean())
    se = float(d.std(ddof=1)) / math.sqrt(n)
    if se == 0:  # bütün hayvanlarda aynı fark (ör. aday ile mevcut aynı): belirsizlik yok
        return mean, mean
    x = d[np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))]
    s = x.std(axis=1, ddof=1) / math.sqrt(n)
    t = (x.mean(axis=1) - mean) / np.where(s > 0, s, np.nan)  # tek hayvandan oluşan örnek: t tanımsız
    q_lo, q_hi = np.nanquantile(t, [alpha / 2, 1 - alpha / 2])
    return mean - float(q_hi) * se, mean - float(q_lo) * se


def _more_animals(n: int, mean: float, hi: float) -> int | None:
    """Üst ucun sıfırın altına inmesi için gereken ek test hayvanı: aralık yarı genişliği 1/sqrt(n) ile
    daralır varsayımı, ``n' = n * (yarı genişlik / |ortalama|)^2``. İyileşme görülmüyorsa yok."""
    if mean >= 0:
        return None
    return max(1, math.ceil(n * ((hi - mean) / -mean) ** 2) - n)


def _compare(both: pd.DataFrame, alpha: float) -> list[dict[str, Any]]:
    """Ölçüm başına aday-mevcut karşılaştırması (``both``: kesit satırları, err_cand, err_cur, bias_cand)."""
    out = []
    for m, g in both.groupby("measurement", sort=True):
        per_animal = g.groupby("animal_id")[["err_cand", "err_cur"]].mean()
        n = len(per_animal)
        bias = float(g["bias_cand"].mean())
        row: dict[str, Any] = {"measurement": m, "n_animals": n, "n_sections": len(g),
                               "direction": direction(bias)}
        if n < MIN_ANIMALS:  # az hayvanda toplam, tek hayvanın değerine yaklaşır: yazılmaz
            out.append(row | {"change": "too_few_animals", "more_test_animals": MIN_ANIMALS - n})
            continue
        d = (per_animal["err_cand"] - per_animal["err_cur"]).to_numpy()
        lo, hi = _bootstrap(d, alpha)
        change = "better" if hi < 0 else "worse" if lo > 0 else "no_change"
        out.append(row | {"current_error": float(per_animal["err_cur"].mean()),
                          "candidate_error": float(per_animal["err_cand"].mean()), "ci_low": lo, "ci_high": hi,
                          "change": change,
                          "more_test_animals": _more_animals(n, float(d.mean()), hi) if change == "no_change" else None})
    return out


def _alpha(both: pd.DataFrame) -> float:
    k = int((both.groupby("measurement")["animal_id"].nunique() >= MIN_ANIMALS).sum())
    return ALPHA / max(k, 1)


def gate_project(root: Path, candidate: Path, current: Path, manual: Path | None = None,
                 column_map: Path | None = None, record: bool = False) -> dict[str, Any]:
    """Kapı kararı. Dönen sözlükte hayvan kimliği ve hayvan/kesit bazında değer yok; ajana yalnız
    ``agent_view("eval gate")`` süzgecinden gider (hata ve güven aralığı yok). ``record``: geçen kesit seti
    eski onaylı setlere eklenir; yalnız onaylı öneri yolu (proposals/candidate.py) True verir."""
    from histoai.aggregate.export import find_analysis_runs

    split = load_split(root)
    runs = [find_analysis_runs(Path(p)) for p in (candidate, current)]
    if not all(runs):
        raise AgentError("not_found")
    man = read_manual(root, manual, column_map)
    threshold = replicate_threshold(man)
    test = set(split["test"])
    cand, cur = (pair(load_program(r), man)[0] for r in runs)
    cand, cur = (p[p["animal_id"].isin(test) & (p["manual"] != 0)] for p in (cand, cur))
    missing = len(cur[KEY].merge(cand[KEY], how="left", on=KEY, indicator=True).query("_merge == 'left_only'"))
    both = cand.merge(cur[[*KEY, "program"]], on=KEY, suffixes=("", "_cur"))
    both = both.assign(err_cand=_section_errors(both, threshold),
                       err_cur=_section_errors(both.assign(program=both["program_cur"]), threshold),
                       bias_cand=both["program"] - both["manual"])
    if both.empty:
        raise AgentError("eval_no_match")
    alpha = _alpha(both)
    rows = [r | {"threshold": threshold.get(r["measurement"])} for r in _compare(both, alpha)]

    _, manual_dir = _project(root)
    sets_path = manual_dir / SETS_NAME
    sets = json.loads(sets_path.read_text(encoding="utf-8"))["sets"] if sets_path.is_file() else []
    section = both["animal_id"] + "\x00" + both["section_id"]
    checked = worse = 0
    for s in sets:
        res = _compare(both[section.isin({"\x00".join(x) for x in s["sections"]})], alpha)
        checked += any(r["change"] != "too_few_animals" for r in res)
        worse += any(r["change"] == "worse" for r in res)

    changes = {r["change"] for r in rows}
    reasons = [code for code, hit in (("worse_measurement", "worse" in changes), ("worse_old_set", worse > 0),
                                      ("missing_sections", missing > 0)) if hit]
    if reasons:
        decision = FAILED
    elif "too_few_animals" in changes or "better" not in changes:
        decision = INSUFFICIENT
        reasons = ["too_few_animals" if "too_few_animals" in changes else "ci_covers_zero"]
    else:
        decision, reasons = PASSED, ["improved"]

    more = None
    if decision == INSUFFICIENT:
        needs = [r["more_test_animals"] for r in rows if r.get("more_test_animals") is not None]
        if needs:  # az hayvan: en eksik ölçüm; aralık sıfırı kapsıyor: en yakın iyileşme
            more = max(needs) if "too_few_animals" in changes else min(needs)
    sec_per_animal = len(both[KEY[:2]].drop_duplicates()) / both["animal_id"].nunique()
    # yeni hayvanlar TEST_FRACTION payıyla teste düşer: ölçülecek hayvan = gereken test hayvanı / pay
    more_animals = None if more is None else math.ceil(more / split["test_fraction"])

    if decision == PASSED and record:
        sections = sorted(map(list, set(zip(both["animal_id"], both["section_id"], strict=True))))
        if all(s["sections"] != sections for s in sets):
            sets_path.write_text(json.dumps({"sets": [*sets, {"created": datetime.now(UTC).isoformat(),
                                                              "sections": sections}]}, ensure_ascii=False)
                                 + "\n", encoding="utf-8")
    result = {"decision": decision, "reasons": reasons, "measurements": rows,
            "n_test_animals": int(both["animal_id"].nunique()),
            "n_unassigned_animals": len(set(man["animal_id"]) - test - set(split["tune"])),
            "n_sections_missing": missing,
            "old_sets": {"n_sets": len(sets), "n_checked": checked, "n_worse": worse},
            "more_animals": more_animals,
            "more_sections": None if more_animals is None else math.ceil(more_animals * sec_per_animal),
            "ci_level": 1 - alpha, "n_bootstrap": N_BOOT, "min_animals": MIN_ANIMALS}
    (manual_dir / RESULT_NAME).write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def gate_exit_code(summary: dict[str, Any]) -> ExitCode:
    """Yalnız ``geçti`` 0 verir; ``kaldı`` ve ``veri yetmiyor`` 4 (değişiklik kalıcı olmaz)."""
    return ExitCode.OK if summary["decision"] == PASSED else ExitCode.GATE_FAILED
