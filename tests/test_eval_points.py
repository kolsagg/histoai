"""``histoai eval points`` (#8): nokta eşleştirme, F1 ve sayım hatası, sentetik noktalarla."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.cli import app
from histoai.eval.points import match_points

runner = CliRunner()


def _grid(n: int, step: float = 20.0) -> np.ndarray:
    return np.array([[i * step, 0.0] for i in range(n)])


def _project(root: Path, manual: dict[tuple[str, str], np.ndarray], prog: dict[tuple[str, str], np.ndarray]) -> Path:
    """Koşu klasörü (sections.csv + kesit başına capillaries.csv) ve nokta tablosu."""
    run = root / "01_analysis" / "run"
    run.mkdir(parents=True)
    pd.DataFrame([{"animal_id": a, "section_id": s, "csa_um2_mean": 400.0} for a, s in prog]
                 ).to_csv(run / "sections.csv", index=False)
    for (a, s), pts in prog.items():
        d = run / a / f"heart_wga_ib4_{s}"
        d.mkdir(parents=True)
        pd.DataFrame({"animal_id": a, "section_id": s, "centroid_x_um": pts[:, 0], "centroid_y_um": pts[:, 1],
                      "counted": True}).to_csv(d / "capillaries.csv", index=False)
    rows = [f"{a},{s},{x},{y}" for (a, s), pts in manual.items() for x, y in pts]
    (root / "05_manual").mkdir()
    (root / "05_manual" / "capillary_points.csv").write_text("hayvan,kesit,x_um,y_um\n" + "\n".join(rows) + "\n",
                                                             encoding="utf-8")
    return run


def _run(root: Path, *extra: str):
    return runner.invoke(app, ["eval", "points", str(root), *extra, "--json"])


def test_known_miss_and_extra_give_exact_f1_and_count_error(tmp_path: Path) -> None:
    man = _grid(10)
    # program: ilk 8 işaretli damarı 1 µm kaymayla buldu (2 eksik), 3 fazladan damar saydı
    prog = np.vstack([man[:8] + [1.0, 0.5], [[500.0, 0.0], [520.0, 0.0], [540.0, 0.0]]])
    _project(tmp_path, {("A1", "S1"): man}, {("A1", "S1"): prog})
    res = _run(tmp_path)
    assert res.exit_code == 0, res.stdout
    s = json.loads(res.stdout)["summary"]
    assert (s["tp"], s["fp"], s["fn"]) == (8, 3, 2)
    assert s["f1"] == 2 * 8 / (2 * 8 + 3 + 2)
    assert s["count_error_percent"] == 10.0  # program 11, elle 10
    assert s["direction"] == "over"


def test_matching_is_one_to_one_and_respects_tolerance() -> None:
    man = np.array([[0.0, 0.0], [4.0, 0.0]])
    # tek program noktası iki işaretli damara da yakın: yalnız biri eşleşebilir
    assert match_points(man, np.array([[2.0, 0.0]]), 3.0) == 1
    # tolerans dışı
    assert match_points(man, np.array([[0.0, 3.5]]), 3.0) == 0
    # Hungarian: açgözlü eşleme (0.1 yakın olanı alıp diğerini boşta bırakmak) yerine 2 eşleşme bulunur
    assert match_points(np.array([[0.0, 0.0], [5.0, 0.0]]), np.array([[2.9, 0.0], [7.0, 0.0]]), 3.0) == 2


def test_aggregate_pools_sections_and_privacy(tmp_path: Path) -> None:
    man = {("M01", "S1"): _grid(6), ("M02", "S1"): _grid(4)}
    prog = {("M01", "S1"): _grid(6), ("M02", "S1"): _grid(2)}  # 2. kesitte 2 eksik
    run = _project(tmp_path, man, prog)
    sheet = pd.DataFrame([{"animal_id": a, "section_id": s, "genotype": "KO", "condition": "HFpEF",
                           "organ": "heart", "stain": "wga_ib4", "file": f"img_{a}.lif"} for a, s in man])
    sheet_path = tmp_path / "sample_sheet.csv"
    sheet.to_csv(sheet_path, index=False)
    res = _run(tmp_path)
    env = assert_agent_safe(res.stdout, sheet_path, run_dirs=[run], extra_paths=[tmp_path], stderr=res.stderr)
    s = env["summary"]
    assert (s["n_sections"], s["n_animals"], s["tp"], s["fn"], s["fp"]) == (2, 2, 8, 2, 0)
    assert s["f1"] == 16 / 18
    assert s["count_error_percent"] == 25.0  # (0 + 50) / 2, mutlak
    assert s["direction"] == "under"
    table = pd.read_csv(tmp_path / "05_manual" / "points_sections.csv")
    assert set(table["animal_id"]) == {"M01", "M02"}  # gerçek adlar yalnız yerel dosyada


def test_missing_points_file_is_stable_error(tmp_path: Path) -> None:
    _project(tmp_path, {("A1", "S1"): _grid(2)}, {("A1", "S1"): _grid(2)})
    (tmp_path / "05_manual" / "capillary_points.csv").unlink()
    res = _run(tmp_path)
    assert res.exit_code == 3
    assert json.loads(res.stdout)["error"]["code"] == "points_not_found"
