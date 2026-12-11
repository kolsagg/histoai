"""``eval suggest``: elle ölçülmesi en faydalı kesitler, yaklaşık %70 hatalı görünen + %30 rastgele.

"Hatalı görünme" işareti elle veri gerektirmez (basit tutuldu):
- koşuda hata veren kesit (``failed_sections.csv``) ya da ölçümü boş kalan kesit (bir ölçüm sütunu o koşuda
  başka kesitlerde dolu, bu kesitte NaN) -> en üstte,
- aksi halde kesitin koşudaki dağılıma göre en uç ölçümü: sağlam z = |x - medyan| / (1.4826 MAD), ölçüm başına
  hesaplanır, kesitin en büyüğü puanıdır.
Zaten elle ölçülmüş kesitler çıkarılır. Ayrım (``05_manual/split.json``) varsa yalnız ayarlama hayvanlarının
kesitleri önerilir: "hatalı görünen" kesitleri seçmek önyargılıdır, test hayvanı seçilirse kapı kararı
şişer. Ayrıma henüz eklenmemiş hayvan, ayrımın kendi özetiyle test'e düşecekse o da çıkarılır.
Rastgele pay sabit tohumludur: aynı girdi aynı listeyi verir. Kesit kodu ``kesit-NN``: ``eval.codes.code_table``
(sıralı benzersiz hayvan/kesit çiftlerinde 1 tabanlı sıra; tüm yüzeyler aynı şemayı kullanır).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from histoai.agent.contract import AgentError
from histoai.eval.codes import code_table
from histoai.eval.project import _project, read_manual
from histoai.eval.split import SPLIT_NAME, _hash_test
from histoai.eval.tables import PROGRAM_COLUMNS

SEED = 20261212
N_DEFAULT = 10
WRONG_SHARE = 0.7
SUGGEST_OUT = "suggested_sections.csv"
_BROKEN = float("inf")


def _run_scores(d: Path) -> pd.DataFrame:
    """Koşunun kesitleri: ``animal_id, section_id, score`` (başarısız kesitler sona eklenir)."""
    sec = pd.read_csv(d / "sections.csv", dtype={"animal_id": str, "section_id": str})
    cols = [c for c in PROGRAM_COLUMNS.values() if c in sec.columns and sec[c].notna().any()]
    score = pd.Series(0.0, index=sec.index)
    for c in cols:
        x = sec[c].astype(float)
        mad = 1.4826 * (x - x.median()).abs().median()
        scale = mad if mad > 0 else x.std(ddof=0)
        z = (x - x.median()).abs() / scale if scale > 0 else x * 0.0
        score = np.maximum(score, z.where(x.notna(), _BROKEN))
    out = sec[["animal_id", "section_id"]].assign(score=score)
    failed = d / "failed_sections.csv"
    if failed.is_file():
        f = pd.read_csv(failed, dtype={"animal_id": str, "section_id": str})[["animal_id", "section_id"]]
        f = f.merge(out[["animal_id", "section_id"]], how="left", indicator=True)
        out = pd.concat([out, f[f["_merge"] == "left_only"].drop(columns="_merge").assign(score=_BROKEN)])
    return out


def _pool(runs: list[Path]) -> pd.DataFrame:
    """Tüm kesitler, kodlarıyla; aynı kesit birden çok koşuda varsa en son yazılan koşu."""
    ordered = sorted(runs, key=lambda d: (d / "sections.csv").stat().st_mtime)
    pool = pd.concat([_run_scores(d) for d in ordered], ignore_index=True)
    pool = pool.drop_duplicates(["animal_id", "section_id"], keep="last", ignore_index=True)
    return pool.merge(code_table(pool), on=["animal_id", "section_id"])


def _excluded_animals(manual_dir: Path, animals: set[str]) -> set[str]:
    path = manual_dir / SPLIT_NAME
    if not path.is_file():
        return set()
    split = json.loads(path.read_text(encoding="utf-8"))
    known = {*split["tune"], *split["test"]}
    return set(split["test"]) | {a for a in animals - known if _hash_test(a, split["seed"], split["test_fraction"])}


def suggest_project(root: Path, n: int = N_DEFAULT) -> dict[str, Any]:
    """Öneri listesini kurar, gerçek adlı tam listeyi ``05_manual/suggested_sections.csv``e yazar.
    ``sections`` yalnız anonim kod ve neden içerir (ajana gidebilir)."""
    from histoai.aggregate.export import find_analysis_runs

    runs = find_analysis_runs(Path(root))
    if not runs:
        raise AgentError("not_found")
    _, manual_dir = _project(root)
    pool = _pool(runs)
    try:
        measured = read_manual(root)[["animal_id", "section_id"]].drop_duplicates()
    except AgentError as e:
        if e.code != "manual_not_found":
            raise
        measured = pd.DataFrame(columns=["animal_id", "section_id"])  # henüz elle ölçüm yok: hepsi aday
    skip = _excluded_animals(manual_dir, set(pool["animal_id"]))
    free = pool.merge(measured.assign(done=True), how="left", on=["animal_id", "section_id"])
    free = free[free["done"].isna() & ~free["animal_id"].isin(skip)].drop(columns="done")
    n = max(0, min(n, len(free)))
    n_wrong = min(round(n * WRONG_SHARE), len(free))
    # kararlı sıralama: eşit puanda koşu sırası
    wrong = free.sort_values("score", ascending=False, kind="stable").head(n_wrong).assign(reason="looks_wrong")
    rest = free.drop(wrong.index)
    pick = np.random.default_rng(SEED).choice(len(rest), size=n - n_wrong, replace=False)
    rand = rest.iloc[np.sort(pick)].assign(reason="random")
    chosen = pd.concat([wrong, rand])
    chosen.to_csv(manual_dir / SUGGEST_OUT, index=False, encoding="utf-8-sig",
                  columns=["code", "reason", "animal_id", "section_id", "score"])
    n_measured = len(pool.merge(measured, on=["animal_id", "section_id"]))
    return {"sections": [{"code": r.code, "reason": r.reason} for r in chosen.itertuples()],
            "n_suggested": len(chosen), "n_looks_wrong": n_wrong, "n_random": len(rand),
            "n_candidates": len(free), "n_already_measured": n_measured,
            "scope": "tune" if (manual_dir / SPLIT_NAME).is_file() else "all", "seed": SEED,
            "tables": [manual_dir / SUGGEST_OUT]}
