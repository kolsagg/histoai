"""Gizlilik denetçisinin kendisi (P6): elle ölçüm değeri ve hayvan ortalaması ajan çıktısında yakalanır."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from agent_privacy import assert_agent_safe


@pytest.fixture
def case(tmp_path: Path) -> dict:
    sheet = tmp_path / "sample_sheet.csv"
    pd.DataFrame({"animal_id": ["M1", "M1", "M2"], "section_id": ["S1", "S2", "S1"], "genotype": "KO",
                  "condition": "HFpEF", "organ": "heart", "stain": "wga_ib4",
                  "file": ["a.lif", "b.lif", "c.lif"]}).to_csv(sheet, index=False)
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"animal_id": ["M1", "M1", "M2"], "section_id": ["S1", "S2", "S1"],
                  "csa_um2_mean": [400.5, 420.5, 380.25]}).to_csv(run / "sections.csv", index=False)
    # M1/S1 iki tekrar: kesit ortalaması 501.0, M1 hayvan ortalaması (501.0 + 520.5) / 2 = 510.75
    manual = pd.DataFrame({"animal_id": ["M1", "M1", "M1", "M2"], "section_id": ["S1", "S1", "S2", "S1"],
                           "measurement": "csa", "value": [500.5, 501.5, 520.5, 480.25]})
    return {"sheet": sheet, "run": run, "manual": manual}


def _env(value: float) -> str:
    return json.dumps({"ok": True, "command": "eval compare", "run_id": None, "error": None,
                       "summary": {"measurements": [{"measurement": "csa", "percent_error": value}]}})


@pytest.mark.parametrize("value", [410.5,  # programın M1 hayvan ortalaması
                                   500.5,  # elle ölçüm değeri
                                   501.0,  # elle kesit ortalaması (tekrarlar)
                                   510.75])  # elle hayvan ortalaması
def test_manual_values_and_animal_means_are_caught(case: dict, value: float) -> None:
    with pytest.raises(AssertionError):
        assert_agent_safe(_env(value), case["sheet"], run_dirs=[case["run"]], manual=case["manual"])


def test_true_aggregate_passes(case: dict) -> None:
    assert_agent_safe(_env(12.345), case["sheet"], run_dirs=[case["run"]], manual=case["manual"])
