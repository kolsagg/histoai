"""Eval hesabı (S3): bilinen sapma eklenmiş tablolarda uyum metrikleri (#5).

Beklenen değerler elle hesaplandı (Bland & Altman 1986, Lin 1989 formülleri; açıklama her testte).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from histoai.eval import agreement


def _paired(manual: list[float], program: list[float], measurement: str = "csa",
            animals: list[str] | None = None) -> pd.DataFrame:
    n = len(manual)
    return pd.DataFrame({"animal_id": animals or [f"A{i}" for i in range(n)],
                         "section_id": [f"S{i}" for i in range(n)], "measurement": measurement,
                         "program": program, "manual": manual})


def test_hand_computed_bias_limits_ccc_and_percent_error() -> None:
    # d = program - elle = [2, -1, 3, 0]; ortalama 1; SD (n-1) = sqrt(10/3) = 1.825742
    # uyum aralığı = 1 -+ 1.96 * 1.825742 = [-2.578454, 4.578454]
    # Lin CCC (1/n momentler): x=[10,20,30,40] x̄=25 s_x²=125; y=[12,19,33,40] ȳ=26 s_y²=122.5
    # s_xy = (-15*-14 + -5*-7 + 5*7 + 15*14)/4 = 122.5 -> 2*122.5 / (125 + 122.5 + 1) = 0.985915
    # yüzde hata = ortalama |d|/elle * 100 = (20 + 5 + 10 + 0)/4 = 8.75
    (row,) = agreement(_paired([10, 20, 30, 40], [12, 19, 33, 40])).to_dict("records")
    assert row["measurement"] == "csa" and row["n_sections"] == 4 and row["n_animals"] == 4
    assert row["bias"] == pytest.approx(1.0)
    assert row["loa_low"] == pytest.approx(-2.578454, abs=1e-6)
    assert row["loa_high"] == pytest.approx(4.578454, abs=1e-6)
    assert row["ccc"] == pytest.approx(0.985915, abs=1e-6)
    assert row["percent_error"] == pytest.approx(8.75)
    assert row["direction"] == "over"


def test_constant_30pct_over_measuring_tool_high_r_but_low_ccc_and_large_error() -> None:
    """Spec S3: sabit %30 fazla ölçen araç neredeyse kusursuz korelasyon alır, yine de kötüdür."""
    rng = np.random.default_rng(0)
    manual = rng.normal(400.0, 60.0, 40)  # CSA benzeri, CV ~%15
    (row,) = agreement(_paired(list(manual), list(manual * 1.3))).to_dict("records")
    assert row["pearson_r"] > 0.999
    assert row["percent_error"] == pytest.approx(30.0)
    assert row["ccc"] < 0.5  # Lin: 2.6 / (2.69 + 0.09 * (x̄/s)²) ~ 0.4 burada
    assert row["direction"] == "over" and row["bias"] > 0


def test_perfect_agreement_and_under_measuring_direction() -> None:
    (same,) = agreement(_paired([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])).to_dict("records")
    assert same["ccc"] == pytest.approx(1.0) and same["percent_error"] == 0 and same["direction"] == "none"
    (under,) = agreement(_paired([1.0, 2.0, 3.0], [0.9, 1.8, 2.7])).to_dict("records")
    assert under["direction"] == "under" and under["percent_error"] == pytest.approx(10.0)


def test_counts_animals_and_skips_zero_manual_in_percent_error() -> None:
    # iki hayvan, üç kesit; elle değeri 0 olan kesit yüzde hatada sayılmaz (sıfıra bölme)
    df = _paired([0.0, 2.0, 4.0], [0.5, 3.0, 4.0], animals=["A", "A", "B"])
    (row,) = agreement(df).to_dict("records")
    assert row["n_sections"] == 3 and row["n_animals"] == 2
    assert row["percent_error"] == pytest.approx(25.0)  # (50 + 0) / 2


def test_one_row_per_measurement_and_single_section_has_no_ccc() -> None:
    df = pd.concat([_paired([1.0, 2.0], [1.1, 2.2], "csa"), _paired([5.0], [6.0], "capillary_density")])
    out = agreement(df).set_index("measurement")
    assert set(out.index) == {"csa", "capillary_density"}
    assert math.isnan(out.loc["capillary_density", "ccc"]) and out.loc["capillary_density", "n_sections"] == 1
