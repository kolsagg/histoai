"""ROI kapisi icin kucuk yerel siniflandirici: arastirmacinin onay/ret tiklamalarindan ogrenir.

Egitim ve tahmin tek yerde (ROI dogruluk sayfasi #19 buraya capraz dogrulama ekleyecek).
Model standardize edilmis lojistik regresyon; sabit random_state ile ayni girdi ayni cikti verir.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_LABELS = 20  # bunun altinda (ya da tek sinif varsa) kural tabanli kapi kullanilir


def fit(X: np.ndarray, y: np.ndarray, min_labels: int = MIN_LABELS) -> object | None:
    """Egitilmis model ya da yetersiz etiket / tek sinif ise ``None`` (kurallara dus)."""
    if len(y) < min_labels or len(set(y.tolist())) < 2:
        return None
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced",
                                                               max_iter=1000, random_state=0))
    return model.fit(X, y)


def predict_proba(model: object, x: np.ndarray) -> float:
    """Onay olasiligi (sinif 1) tek karo icin."""
    return float(model.predict_proba(x.reshape(1, -1))[0, 1])  # type: ignore[attr-defined]


def animal_of(section_id: str) -> str | None:
    """Hafiza kaydinin ``section_id`` alani ``<hayvan>/<kesit>`` yazilir (wga_ib4 plugin); baska bicim (``manual``,
    bos) guvenilir eslesemez, ``None``."""
    animal, sep, section = str(section_id).rpartition("/")
    return animal if sep and animal and section else None


def cross_validate_by_animal(X: np.ndarray, y: np.ndarray, groups: np.ndarray, min_labels: int = MIN_LABELS,
                             n_splits: int = 5) -> dict:
    """Hayvan bazinda capraz dogrulama: ayni hayvan hic iki katmana (egitim/test) birden dusmez.

    ``accuracy`` katmanlar uzerinden havuzlanir. Etiket < ``min_labels``, < 2 hayvan ya da tek sinif ise
    ``method`` "not enough labels" olur (``accuracy`` None). ``folds`` yalniz yerel (UI) icindir."""
    n_animals = len(set(groups.tolist()))
    out = {"method": "not enough labels", "accuracy": None, "n_labels": int(len(y)), "n_animals": n_animals,
           "n_folds": 0, "folds": []}
    if len(y) < min_labels or n_animals < 2 or len(set(y.tolist())) < 2:
        return out
    correct = total = 0
    for train, test in GroupKFold(n_splits=min(n_splits, n_animals)).split(X, y, groups):
        model = fit(X[train], y[train], min_labels=1)  # etiket esigi tum veri icin yukarida denetlendi
        if model is None:  # egitim katmaninda tek sinif kaldi: o katman puanlanamaz
            continue
        hit = int((model.predict(X[test]) == y[test]).sum())  # type: ignore[attr-defined]
        correct, total = correct + hit, total + len(test)
        out["folds"].append({"accuracy": hit / len(test), "n_test": int(len(test))})
    if total:
        out.update(method="classifier", accuracy=correct / total, n_folds=len(out["folds"]))
    return out


def accuracy_from_memory(memory_dir: Path, min_labels: int = MIN_LABELS) -> dict:
    """``roi_memory.json``dan hayvan bazinda dogruluk; hayvana eslesemeyen kayitlar disarida kalir
    (``n_unmapped``, yalniz yerel)."""
    from histoai.smart_roi import FEATURE_NAMES, ROIMemory

    mem = ROIMemory(memory_dir) if (Path(memory_dir) / "roi_memory.json").exists() else None
    rows, unmapped = [], 0
    for e in (mem.entries if mem else []):
        animal, feat = animal_of(e.section_id), mem._features_of(e)
        if animal is None or feat is None:
            unmapped += 1
            continue
        rows.append(([feat[k] for k in FEATURE_NAMES], e.label, animal))
    X = np.array([r[0] for r in rows], dtype=np.float64).reshape(len(rows), len(FEATURE_NAMES))
    res = cross_validate_by_animal(X, np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), min_labels)
    return {**res, "n_unmapped": unmapped}
