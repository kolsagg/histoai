"""Eval raporu sayfası verisi: sentetik 05_manual dosyalarıyla."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from histoai.eval.report import build_report


def _write(root: Path, gate: dict | None = None) -> None:
    d = root / "05_manual"
    d.mkdir(parents=True)
    rows = [("A1", f"s{i}", "csa", 100 + i, 100 + i + (i * 3 if i != 2 else 40)) for i in range(1, 8)]
    rows += [("A2", "s1", "csa", 0, 5)]  # elle 0: yüzde hatadan dışlanır
    df = pd.DataFrame(rows, columns=["animal_id", "section_id", "measurement", "manual", "program"])
    df.assign(difference=df["program"] - df["manual"]).to_csv(d / "compare_sections.csv", index=False)
    pd.DataFrame([{"measurement": "csa", "n_sections": 8, "n_animals": 2, "bias": 10.0, "loa_low": -5.0,
                   "loa_high": 25.0, "ccc": 0.9, "pearson_r": 0.95, "percent_error": 12.0,
                   "direction": "over"}]).to_csv(d / "compare_metrics.csv", index=False)
    if gate is not None:
        (d / "gate_result.json").write_text(json.dumps(gate), encoding="utf-8")


def test_no_data_names_command(tmp_path: Path) -> None:
    rep = build_report(tmp_path)
    assert rep["missing"] and "eval compare" in rep["missing"][0]
    assert rep["measurements"] == []


def test_compare_only_has_no_status(tmp_path: Path) -> None:
    _write(tmp_path)
    rep = build_report(tmp_path)
    assert rep["gate_missing"] and rep["measurements"][0]["status"] is None


def test_status_worst_and_codes(tmp_path: Path) -> None:
    _write(tmp_path, {"decision": "geçti", "measurements": [{"measurement": "csa", "change": "better"}]})
    rep = build_report(tmp_path)
    assert rep["decision"] == "geçti" and rep["measurements"][0]["status"] == "geçti"
    worst = rep["worst"]
    assert len(worst) == 5 and worst["percent_error"].is_monotonic_decreasing
    assert 0 not in worst["manual"].tolist()
    names = rep["names"].set_index("code")["name"]
    assert names["kesit-01"] == "A1 / s1" and len(names) == 8
    assert set(worst["code"]) <= set(names.index)
    assert set(rep["bland_altman"]["code"]) == set(names.index)


def test_gate_changes_map_to_status(tmp_path: Path) -> None:
    for change, want in (("worse", "kaldı"), ("no_change", "veri yetmiyor"), ("too_few_animals", "veri yetmiyor")):
        root = tmp_path / change
        _write(root, {"decision": "x", "measurements": [{"measurement": "csa", "change": change}]})
        assert build_report(root)["measurements"][0]["status"] == want
