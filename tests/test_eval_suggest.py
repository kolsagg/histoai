"""``histoai eval suggest`` (#8): %70 hatalı görünen + %30 rastgele, tekrarlanabilir, gizlilik."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.cli import app

runner = CliRunner()
N = 40


def _project(root: Path, n: int = N, bad: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27), failed: int | None = 31) -> Path:
    """n kesit (hayvan başına 2); ``bad`` indeksleri uç değerli, ``failed`` indeksi koşuda hata vermiş."""
    run = root / "01_analysis" / "run"
    run.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = [{"animal_id": f"M{i // 2:02d}", "section_id": f"S{i % 2}",
             "csa_um2_mean": 400 + (900 if i in bad else rng.normal(0, 10)),
             "capillary_density_per_mm2": 2500 + rng.normal(0, 20)} for i in range(n) if i != failed]
    pd.DataFrame(rows).to_csv(run / "sections.csv", index=False)
    if failed is not None:
        pd.DataFrame([{"animal_id": f"M{failed // 2:02d}", "section_id": f"S{failed % 2}", "error": "X"}]
                     ).to_csv(run / "failed_sections.csv", index=False)
    return run


def _suggest(root: Path, *extra: str):
    return runner.invoke(app, ["eval", "suggest", str(root), "--json", *extra])


def _local(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "05_manual" / "suggested_sections.csv", dtype=str)


def test_ratio_70_30_picks_wrong_ones_and_is_reproducible(tmp_path: Path) -> None:
    _project(tmp_path)
    a = json.loads(_suggest(tmp_path, "--n", "10").stdout)["summary"]
    assert (a["n_suggested"], a["n_looks_wrong"], a["n_random"]) == (10, 7, 3)
    local = _local(tmp_path)
    wrong = local[local["reason"] == "looks_wrong"]
    # 7 uç değer + 1 hatalı kesit var: hatalı kesit ve en uçlar önce gelir
    assert "M15/S1" in set(wrong["animal_id"] + "/" + wrong["section_id"])
    assert len(wrong) == 7
    b = json.loads(_suggest(tmp_path, "--n", "10").stdout)["summary"]
    assert a == b
    assert local.equals(_local(tmp_path))
    assert not set(local["code"]) - set(x["code"] for x in a["sections"])


def test_measured_sections_are_excluded(tmp_path: Path) -> None:
    _project(tmp_path)
    (tmp_path / "05_manual").mkdir()
    (tmp_path / "05_manual" / "manual_measurements.csv").write_text(
        "hayvan,kesit,ölçüm,değer\nM01,S1,csa,400\n", encoding="utf-8")  # kesit 3 (uç değerli) ölçülmüş
    s = json.loads(_suggest(tmp_path, "--n", "10").stdout)["summary"]
    local = _local(tmp_path)
    assert ("M01", "S1") not in set(zip(local["animal_id"], local["section_id"], strict=True))
    assert s["n_already_measured"] == 1


def test_test_animals_are_never_suggested_once_split_exists(tmp_path: Path) -> None:
    _project(tmp_path)
    (tmp_path / "05_manual").mkdir()
    test_animals = [f"M{i:02d}" for i in range(0, 20, 2)]
    tune_animals = [f"M{i:02d}" for i in range(1, 20, 2)]
    (tmp_path / "05_manual" / "split.json").write_text(
        json.dumps({"seed": 1, "test_fraction": 0.5, "test": test_animals, "tune": tune_animals}), encoding="utf-8")
    s = json.loads(_suggest(tmp_path, "--n", "10").stdout)["summary"]
    assert s["scope"] == "tune"
    assert not set(_local(tmp_path)["animal_id"]) & set(test_animals)


def test_agent_output_has_only_codes_and_counts(tmp_path: Path) -> None:
    run = _project(tmp_path)
    sheet = pd.read_csv(run / "sections.csv")[["animal_id", "section_id"]].assign(
        genotype="Musclin-KO", condition="HFpEF", organ="heart", stain="wga_ib4",
        file=lambda d: "img_" + d["animal_id"] + d["section_id"] + ".lif")
    sheet_path = tmp_path / "sample_sheet.csv"
    sheet.to_csv(sheet_path, index=False)
    res = _suggest(tmp_path)
    env = assert_agent_safe(res.stdout, sheet_path, run_dirs=[run], extra_paths=[tmp_path], stderr=res.stderr)
    assert all(x["code"].startswith("kesit-") for x in env["summary"]["sections"])
    assert env["summary"]["sections"], env


def test_no_run_is_stable_error(tmp_path: Path) -> None:
    res = _suggest(tmp_path)
    assert res.exit_code == 3
    assert json.loads(res.stdout)["error"]["code"] == "not_found"
