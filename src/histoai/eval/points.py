"""Kapiller nokta işaretleme eval'i: araştırmacının işaretlediği damar noktaları ile programın sayılan
kapiller merkezleri bire bir eşlenir, kesit başına TP/FP/FN, F1 ve sayım hatası hesaplanır (görüntü görmez).

Nokta tablosu ``05_manual/capillary_points.csv``: ``hayvan, kesit, x_um, y_um`` (her satır bir damar;
koordinat µm, kesit koordinatında: programın ``capillaries.csv`` içindeki ``centroid_x_um/_y_um`` ile aynı
eksen). Program noktaları koşuların ``<hayvan>/<kesit klasörü>/capillaries.csv`` dosyasındaki ``counted``
satırlarıdır. Eşleme: mesafesi ``tolerance_um`` içindeki çiftler arasında Hungarian (en çok eşleşme, sonra
en küçük toplam mesafe).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from histoai.agent.contract import AgentError
from histoai.eval.project import _project, analysis_dir
from histoai.eval.tables import PROGRAM_COLUMNS

POINTS_NAME = "capillary_points.csv"
POINTS_OUT = "points_sections.csv"
TOLERANCE_UM = 3.0  # kapiller çapı ~5 µm: yarıçaptan biraz küçük
HEADERS = {"hayvan": "animal_id", "kesit": "section_id", "x_um": "x_um", "y_um": "y_um"}
BIG = 1e6  # tolerans dışı çift maliyeti: eşleşme sayısı toplam mesafeden önce gelir


def match_points(manual: np.ndarray, program: np.ndarray, tolerance_um: float) -> int:
    """Tolerans içinde bire bir eşleşen çift sayısı (TP). Girdiler ``(n, 2)`` µm."""
    if not len(manual) or not len(program):
        return 0
    d = cdist(manual, program)
    rows, cols = linear_sum_assignment(np.where(d <= tolerance_um, d, BIG))
    return int((d[rows, cols] <= tolerance_um).sum())


def score_section(manual: np.ndarray, program: np.ndarray, tolerance_um: float) -> dict[str, float]:
    tp = match_points(manual, program, tolerance_um)
    fp, fn = len(program) - tp, len(manual) - tp
    return {"n_manual": len(manual), "n_program": len(program), "tp": tp, "fp": fp, "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if len(manual) + len(program) else float("nan"),
            "count_error_percent": (len(program) - len(manual)) / len(manual) * 100 if len(manual) else float("nan")}


def load_points(path: Path) -> pd.DataFrame:
    """``animal_id, section_id, x_um, y_um``; ondalık virgül kabul edilir."""
    try:
        df = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
        df.columns = [str(c).strip() for c in df.columns]
        if missing := [c for c in HEADERS if c not in df.columns]:
            raise ValueError(f"missing columns: {missing}")
        df = df.rename(columns=HEADERS)[list(HEADERS.values())].apply(lambda s: s.str.strip())
        for c in ("x_um", "y_um"):
            df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="raise")
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError, AttributeError) as e:
        raise AgentError("points_bad_format") from e
    return df.dropna()


def _program_points(runs: list[Path]) -> dict[tuple[str, str], np.ndarray]:
    """Kesit -> sayılan kapiller merkezleri; aynı kesit birden çok koşuda varsa en son yazılan koşu."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for d in sorted(runs, key=lambda d: (d / "sections.csv").stat().st_mtime):
        sec = pd.read_csv(d / "sections.csv", dtype={"animal_id": str, "section_id": str})
        # kapiller ölçümü olmayan satır yer tutucudur, eşleşmiş sayılmaz; kapiller tablosu boşsa dosyada satır olmaz
        real = sec[sec.get(PROGRAM_COLUMNS["capillary_density"], pd.Series(index=sec.index)).notna()]
        for key in zip(real["animal_id"], real["section_id"], strict=True):
            out[key] = np.empty((0, 2))
        for f in d.glob("*/*/capillaries.csv"):
            t = pd.read_csv(f, dtype={"animal_id": str, "section_id": str})
            if t.empty or "counted" not in t:
                continue
            t = t[t["counted"].astype(bool)]
            for key, g in t.groupby(["animal_id", "section_id"]):
                if key in out:
                    out[key] = g[["centroid_x_um", "centroid_y_um"]].to_numpy(float)
    return out


def points_project(root: Path, tolerance_um: float = TOLERANCE_UM) -> dict[str, Any]:
    """Nokta tablosunu programla karşılaştırır, kesit tablosunu ``05_manual``e yazar. Dönen sözlüğün
    ajana giden alanları yalnız toplamlardır. Ayrım varsa yalnız ayarlama hayvanları (``scope``); ``MIN_ANIMALS``
    altında sayılar verilmez (``status`` "veri yetmiyor")."""
    from histoai.aggregate.export import find_analysis_runs
    from histoai.eval.gate import MIN_ANIMALS
    from histoai.eval.split import SPLIT_NAME
    from histoai.eval.suggest import _excluded_animals

    runs = find_analysis_runs(analysis_dir(root))
    if not runs:
        raise AgentError("not_found")
    _, manual_dir = _project(root)
    path = manual_dir / POINTS_NAME
    if not path.is_file():
        raise AgentError("points_not_found")
    # yalnız en son tek koşu: koşulardan kesit kesit karışım, eksik kesitli iki çağrıyı tam gösterebilir (B1)
    points, program = load_points(path), _program_points([max(runs, key=lambda d: (d / "sections.csv").stat().st_mtime)])
    # test hayvanları ayar aramasına hiç girmez (yerel tabloya da)
    points = points[~points["animal_id"].isin(_excluded_animals(manual_dir, set(points["animal_id"])))]
    rows, missing = [], 0
    for (animal, section), g in points.groupby(["animal_id", "section_id"]):
        if (animal, section) not in program:
            missing += 1
            continue
        rows.append({"animal_id": animal, "section_id": section,
                     **score_section(g[["x_um", "y_um"]].to_numpy(float), program[(animal, section)], tolerance_um)})
    if not rows:
        raise AgentError("eval_no_match")
    df = pd.DataFrame(rows)
    df.to_csv(manual_dir / POINTS_OUT, index=False)
    tp, fp, fn = (int(df[c].sum()) for c in ("tp", "fp", "fn"))
    bias = int(df["n_program"].sum() - df["n_manual"].sum())
    n_animals = int(df["animal_id"].nunique())
    base = {"n_sections": len(df), "n_animals": n_animals, "n_sections_missing": missing,
            "tolerance_um": float(tolerance_um), "scope": "tune" if (manual_dir / SPLIT_NAME).is_file() else "all",
            "min_animals": MIN_ANIMALS, "tables": [manual_dir / POINTS_OUT]}
    # tek kesitte TP+FP o kesitin program sayımıdır; eksik kesitli iki çağrının farkı da öyle: sayılar yalnız
    # işaretli kesitlerin hepsi koşuda varken ve en az MIN_ANIMALS hayvanda ajana gider (B1)
    if missing or n_animals < MIN_ANIMALS:
        return {**base, "status": "veri yetmiyor"}
    return {**base, "status": "ok", "tp": tp, "fp": fp, "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,  # tüm kesitlerin toplamı (mikro)
            "count_error_percent": float(df["count_error_percent"].abs().mean()),  # kesit başına |hata| ortalaması
            "direction": "over" if bias > 0 else "under" if bias < 0 else "none"}
