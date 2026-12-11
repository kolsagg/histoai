"""ROI kapisi icin kucuk yerel siniflandirici: arastirmacinin onay/ret tiklamalarindan ogrenir.

Egitim ve tahmin tek yerde (ROI dogruluk sayfasi #19 buraya capraz dogrulama ekleyecek).
Model standardize edilmis lojistik regresyon; sabit random_state ile ayni girdi ayni cikti verir.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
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
