"""``histoai eval points`` (#8): nokta eşleştirme, F1 ve sayım hatası, sentetik noktalarla."""

from __future__ import annotations

import json
import os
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
    pd.DataFrame([{"animal_id": a, "section_id": s, "csa_um2_mean": 400.0,
                   "capillary_density_per_mm2": 1000.0 + len(pts)} for (a, s), pts in prog.items()]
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


ANIMALS = [f"M{i:02d}" for i in range(1, 7)]  # MIN_ANIMALS kadar hayvan, birer kesit


def test_known_miss_and_extra_give_exact_f1_and_count_error(tmp_path: Path) -> None:
    man = _grid(10)
    # program: her kesitte ilk 8 işaretli damarı 1 µm kaymayla buldu (2 eksik), 3 fazladan damar saydı
    prog = np.vstack([man[:8] + [1.0, 0.5], [[500.0, 0.0], [520.0, 0.0], [540.0, 0.0]]])
    _project(tmp_path, {(a, "S1"): man for a in ANIMALS}, {(a, "S1"): prog for a in ANIMALS})
    res = _run(tmp_path)
    assert res.exit_code == 0, res.stdout
    s = json.loads(res.stdout)["summary"]
    assert s["status"] == "ok" and s["scope"] == "all"
    assert (s["tp"], s["fp"], s["fn"]) == (48, 18, 12)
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
    man = {(a, "S1"): _grid(6 if i < 3 else 4) for i, a in enumerate(ANIMALS)}
    prog = {(a, "S1"): _grid(6 if i < 3 else 2) for i, a in enumerate(ANIMALS)}  # son 3 kesitte 2'şer eksik
    run = _project(tmp_path, man, prog)
    sheet = pd.DataFrame([{"animal_id": a, "section_id": s, "genotype": "KO", "condition": "HFpEF",
                           "organ": "heart", "stain": "wga_ib4", "file": f"img_{a}.lif"} for a, s in man])
    sheet_path = tmp_path / "sample_sheet.csv"
    sheet.to_csv(sheet_path, index=False)
    res = _run(tmp_path)
    env = assert_agent_safe(res.stdout, sheet_path, run_dirs=[run], extra_paths=[tmp_path], stderr=res.stderr)
    s = env["summary"]
    assert (s["n_sections"], s["n_animals"], s["tp"], s["fn"], s["fp"]) == (6, 6, 24, 6, 0)
    assert s["f1"] == 48 / 54
    assert s["count_error_percent"] == 25.0  # (0 * 3 + 50 * 3) / 6, mutlak
    assert s["direction"] == "under"
    table = pd.read_csv(tmp_path / "05_manual" / "points_sections.csv")
    assert set(table["animal_id"]) == set(ANIMALS)  # gerçek adlar yalnız yerel dosyada


def test_missing_points_file_is_stable_error(tmp_path: Path) -> None:
    _project(tmp_path, {("A1", "S1"): _grid(2)}, {("A1", "S1"): _grid(2)})
    (tmp_path / "05_manual" / "capillary_points.csv").unlink()
    res = _run(tmp_path)
    assert res.exit_code == 3
    assert json.loads(res.stdout)["error"]["code"] == "points_not_found"


def _sheet(root: Path, keys) -> Path:  # noqa: ANN001
    path = root / "sample_sheet.csv"
    pd.DataFrame([{"animal_id": a, "section_id": s, "genotype": "KO", "condition": "HFpEF", "organ": "heart",
                   "stain": "wga_ib4", "file": f"img_{a}_{s}.lif"} for a, s in keys]).to_csv(path, index=False)
    return path


def test_below_min_animals_withholds_every_number(tmp_path: Path) -> None:
    # tek kesitte TP+FP programın o kesitteki sayımıdır; 6'dan az hayvanda sayı ajana gitmez (P3)
    keys = [("M01", "S1")]
    run = _project(tmp_path, {k: _grid(10) for k in keys}, {k: _grid(7) for k in keys})
    res = _run(tmp_path)
    assert res.exit_code == 4, res.stdout
    s = assert_agent_safe(res.stdout, _sheet(tmp_path, keys), run_dirs=[run], extra_paths=[tmp_path],
                          stderr=res.stderr)["summary"]
    assert s["status"] == "veri yetmiyor" and s["n_animals"] == 1 and s["min_animals"] == 6
    assert not {"tp", "fp", "fn", "f1", "count_error_percent", "direction"} & set(s)
    human = runner.invoke(app, ["eval", "points", str(tmp_path)])
    assert human.exit_code == 4 and "veri yetmiyor" in human.stdout and "TP=" not in human.stdout


def test_points_use_only_tuning_animals_once_the_split_exists(tmp_path: Path) -> None:
    # test hayvanlarında program hiç damar bulmasa da sonuç değişmez (P1)
    tune, test = ANIMALS, [f"T{i:02d}" for i in range(1, 7)]
    _project(tmp_path, {(a, "S1"): _grid(10) for a in tune + test},
             {**{(a, "S1"): _grid(10) for a in tune}, **{(a, "S1"): np.empty((0, 2)) for a in test}})
    (tmp_path / "05_manual" / "split.json").write_text(json.dumps(
        {"seed": 1, "test_fraction": 0.5, "tune": tune, "test": test}), encoding="utf-8")
    res = _run(tmp_path)
    assert res.exit_code == 0, res.stdout
    s = json.loads(res.stdout)["summary"]
    assert s["scope"] == "tune" and s["n_animals"] == 6 and (s["tp"], s["fp"], s["fn"]) == (60, 0, 0)


def test_a_marked_section_missing_from_the_run_withholds_every_number(tmp_path: Path) -> None:
    # iki çağrının farkı tek kesitin sayımını vermesin: program tarafı işaretli her kesiti içermeli
    man = {(a, s): _grid(10) for a in ANIMALS for s in ("S1", "S2")}
    prog = {k: _grid(10) for k in man if k != ("M01", "S2")}
    _project(tmp_path, man, prog)
    res = _run(tmp_path)
    assert res.exit_code == 4, res.stdout
    s = json.loads(res.stdout)["summary"]
    assert s["status"] == "veri yetmiyor" and (s["n_sections"], s["n_sections_missing"]) == (11, 1)
    assert not {"tp", "fp", "fn", "f1", "count_error_percent", "direction"} & set(s)


def test_placeholder_section_without_program_output_does_not_count_as_paired(tmp_path: Path) -> None:
    # sections.csv satırı var ama kapiller ölçümü yok (yer tutucu): eşleşmiş sayılmaz, sayılar verilmez
    man = {(a, "S1"): _grid(10) for a in ANIMALS}
    run = _project(tmp_path, man, man)
    sec = pd.read_csv(run / "sections.csv", dtype={"animal_id": str, "section_id": str})
    sec.loc[0, "capillary_density_per_mm2"] = np.nan
    sec.to_csv(run / "sections.csv", index=False)
    res = _run(tmp_path)
    assert res.exit_code == 4, res.stdout
    s = json.loads(res.stdout)["summary"]
    assert s["status"] == "veri yetmiyor" and s["n_sections_missing"] == 1 and "tp" not in s


def test_points_use_only_the_latest_run_and_never_mix_runs(tmp_path: Path) -> None:
    man = {(a, "S1"): _grid(10) for a in ANIMALS}
    run = _project(tmp_path, man, man)
    newer = tmp_path / "01_analysis" / "yeni"
    newer.mkdir()
    pd.read_csv(run / "sections.csv").iloc[:1].to_csv(newer / "sections.csv", index=False)
    old = (run / "sections.csv").stat().st_mtime
    os.utime(newer / "sections.csv", (old + 10, old + 10))
    res = _run(tmp_path)
    assert res.exit_code == 4, res.stdout
    s = json.loads(res.stdout)["summary"]
    assert s["status"] == "veri yetmiyor" and (s["n_sections"], s["n_sections_missing"]) == (1, 5)
