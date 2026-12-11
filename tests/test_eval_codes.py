"""Anonim kesit kodu tek evrenden gelir: aynı kesit status, suggest ve report'ta aynı kodu alır (S4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from histoai.agent.status import collect_status
from histoai.cli import app
from histoai.eval.report import build_report

runner = CliRunner()
TARGET = ("M05", "S1")
# sıralı 20 çift içinde 11. indeks (0 tabanlı) -> kod kesit-12
EXPECTED = "kesit-12"


def _project(root: Path) -> None:
    sheet = pd.DataFrame([{"animal_id": f"M{i:02d}", "section_id": f"S{j}", "genotype": "WT", "condition": "Chow",
                           "organ": "heart", "stain": "wga_ib4", "file": f"img_{i}_{j}.lif"}
                          for i in range(10) for j in range(2)])
    sheet.to_csv(root / "sample_sheet.csv", index=False)
    run = root / "01_analysis" / "run"
    run.mkdir(parents=True)
    rng = np.random.default_rng(0)
    # koşu tablosu ilk iki hayvanı içermez: koşu tablosundan numaralansaydı kod farklı çıkardı
    rows = [{"animal_id": f"M{i:02d}", "section_id": f"S{j}", "csa_um2_mean": 400 + rng.normal(0, 10)}
            for i in range(2, 10) for j in range(2)]
    pd.DataFrame(rows).to_csv(run / "sections.csv", index=False)
    (run / "params_wga_ib4.json").write_text("{}")
    (run / "live_progress.json").write_text(json.dumps(
        {"state": "failed", "section": "M05/S1", "sections_done": 3, "sections_total": 20, "error": "x"}))
    man = root / "05_manual"
    man.mkdir()
    pd.DataFrame([{"animal_id": a, "section_id": s, "measurement": "csa", "manual": 100.0 + i, "program": 110.0 + i,
                   "difference": 10.0} for i, (a, s) in enumerate([("M04", "S0"), TARGET, ("M09", "S1")])]
                 ).to_csv(man / "compare_sections.csv", index=False)
    pd.DataFrame([{"measurement": "csa", "n_sections": 3, "n_animals": 3, "bias": 10.0, "loa_low": 0.0,
                   "loa_high": 20.0, "ccc": 0.9, "pearson_r": 0.9, "percent_error": 9.0,
                   "direction": "over"}]).to_csv(man / "compare_metrics.csv", index=False)


def test_same_section_same_code_in_status_suggest_report(tmp_path: Path) -> None:
    _project(tmp_path)
    (failed_run,) = collect_status(tmp_path)["runs"]
    assert failed_run["failed_section"] == EXPECTED
    res = runner.invoke(app, ["eval", "suggest", str(tmp_path), "--n", "100", "--json"])
    assert res.exit_code == 0, res.stdout
    local = pd.read_csv(tmp_path / "05_manual" / "suggested_sections.csv", dtype=str)
    row = local[(local["animal_id"] == TARGET[0]) & (local["section_id"] == TARGET[1])]
    assert row["code"].tolist() == [EXPECTED]
    names = build_report(tmp_path)["names"].set_index("name")["code"]
    assert names["M05 / S1"] == EXPECTED
