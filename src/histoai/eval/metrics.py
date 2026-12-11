"""Program ile elle ölçüm arasında uyum metrikleri: saf tablo hesabı, görüntü görmez.

Girdi (eşleşmiş tablo): ``animal_id, section_id, measurement, program, manual``; bir satır bir
kesitin bir ölçümü. Fark yönü ``d = program - elle`` (pozitif = program fazla ölçüyor).

- Bland & Altman (1986, Lancet): sapma = ortalama d; %95 uyum aralığı = sapma -+ 1.96 * SD(d)
  (SD n-1 ile; makale 2 yaklaşığını kullanır, 1.96 kesin değerdir).
- Lin (1989, Biometrics) CCC = 2 s_xy / (s_x² + s_y² + (x̄ - ȳ)²), momentler 1/n ile.
- Yüzde hata = ortalama |d| / |elle| * 100; elle değeri 0 olan kesit bu ortalamaya girmez.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["measurement", "n_sections", "n_animals", "bias", "loa_low", "loa_high", "ccc", "pearson_r",
           "percent_error", "direction"]


def direction(bias: float) -> str:
    """Sapmanın yönü: ``over`` (program fazla ölçüyor), ``under`` ya da ``none``."""
    return "over" if bias > 0 else "under" if bias < 0 else "none"


def _one(g: pd.DataFrame) -> dict:
    x, y = g["manual"].to_numpy(float), g["program"].to_numpy(float)
    d = y - x
    n = len(d)
    bias = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else np.nan
    sxy = float(((x - x.mean()) * (y - y.mean())).mean())
    denom = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    ccc = 2 * sxy / denom if n > 1 and denom > 0 else (1.0 if n > 1 else np.nan)  # denom 0: iki seri aynı sabit
    r = float(np.corrcoef(x, y)[0, 1]) if n > 1 and x.std() > 0 and y.std() > 0 else np.nan
    nz = x != 0
    pct = float(np.mean(np.abs(d[nz]) / np.abs(x[nz])) * 100) if nz.any() else np.nan
    return {"n_sections": n, "n_animals": int(g["animal_id"].nunique()), "bias": bias,
            "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd, "ccc": ccc, "pearson_r": r,
            "percent_error": pct, "direction": direction(bias)}


def agreement(paired: pd.DataFrame) -> pd.DataFrame:
    """Ölçüm başına bir satır (``COLUMNS``). #6 bunu hayvan alt kümeleriyle (eğitim/test) çağırır."""
    rows = [{"measurement": m, **_one(g)} for m, g in paired.groupby("measurement", sort=True)]
    return pd.DataFrame(rows, columns=COLUMNS)
