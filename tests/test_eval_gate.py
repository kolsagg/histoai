"""``histoai eval split | gate`` (#6): dondurulmuş hayvan ayrımı ve kapı kararı, sentetik tablolarla.

Program tablosu elle ölçümden bilinen göreli hatayla türetilir: ``program = elle * (1 + hata + gürültü)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai.cli import app

runner = CliRunner()
COLS = {"csa": "csa_um2_mean", "capillary_density": "capillary_density_per_mm2"}


def _truth(n: int, start: int = 0, sections: int = 2) -> pd.DataFrame:
    """Elle ölçümün doğru değeri (tekrarların ortalaması), hayvan başına ``sections`` kesit."""
    rng = np.random.default_rng(start)
    rows = [{"animal_id": f"M{a:03d}", "section_id": f"S{s}", "csa": rng.normal(400, 60),
             "capillary_density": rng.normal(2500, 300)}
            for a in range(start, start + n) for s in range(1, sections + 1)]
    return pd.DataFrame(rows)


def _write_manual(root: Path, truth: pd.DataFrame, replicate: float | None = None) -> None:
    """Uzun biçim elle ölçüm; ``replicate`` verilirse her kesit iki kez, ``(max-min)/ortalama = replicate``."""
    lines = ["hayvan,kesit,ölçüm,değer,tekrar"]
    for r in truth.itertuples():
        for m in COLS:
            v = getattr(r, m)
            reps = [v] if replicate is None else [v * (1 - replicate / 2), v * (1 + replicate / 2)]
            lines += [f"{r.animal_id},{r.section_id},{m},{x:.6f},{i + 1}" for i, x in enumerate(reps)]
    d = root / "05_manual"
    d.mkdir(parents=True, exist_ok=True)
    (d / "manual_measurements.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_run(run: Path, truth: pd.DataFrame, errs: dict[str, tuple[float, int]]) -> Path:
    """``errs``: ölçüm -> (göreli hata, gürültü tohumu). Aynı (hata, tohum) aynı değerleri verir."""
    run.mkdir(parents=True, exist_ok=True)
    out = truth[["animal_id", "section_id"]].assign(genotype="WT", condition="Chow", organ="heart", stain="wga_ib4")
    for m, (err, seed) in errs.items():
        noise = np.random.default_rng(seed).normal(0, 0.01, len(truth))
        out[COLS[m]] = truth[m] * (1 + err + noise)
    out.to_csv(run / "sections.csv", index=False)
    return run


def _write_sheet(root: Path, truth: pd.DataFrame) -> Path:
    """Gizlilik testi için numune listesi (görüntü dosyaları yok, yalnız adları)."""
    sheet = truth[["animal_id", "section_id"]].assign(
        genotype="Musclin-KO", condition="HFpEF", organ="heart", stain="wga_ib4",
        file=[f"img_{a}_{s}.lif" for a, s in zip(truth["animal_id"], truth["section_id"], strict=True)])
    path = root / "sample_sheet.csv"
    sheet.to_csv(path, index=False)
    return path


def _split(root: Path) -> dict:
    res = runner.invoke(app, ["eval", "split", str(root), "--json"])
    assert res.exit_code == 0, res.stdout
    return json.loads(res.stdout)["summary"]


def _gate(root: Path, cand: Path, cur: Path, *extra: str):
    return runner.invoke(app, ["eval", "gate", str(root), "--candidate", str(cand), "--current", str(cur),
                               *extra, "--json"])


# ----------------------------------------------------------------------------- split
def test_split_is_animal_level_created_once_and_frozen(tmp_path: Path) -> None:
    truth = _truth(12, sections=3)
    _write_manual(tmp_path, truth)
    first = _split(tmp_path)
    assert first["state"] == "created" and first["n_test"] == 6 and first["n_tune"] == 6
    path = tmp_path / "05_manual" / "split.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved["test"]).isdisjoint(saved["tune"])  # bir hayvanın kesitleri iki kümeye düşmez
    assert set(saved["test"]) | set(saved["tune"]) == set(truth["animal_id"])
    before = path.read_bytes()
    again = _split(tmp_path)
    assert again["state"] == "unchanged" and again["n_added"] == 0 and path.read_bytes() == before


def test_split_assigns_new_animals_without_moving_old_ones(tmp_path: Path) -> None:
    _write_manual(tmp_path, _truth(12))
    _split(tmp_path)
    old = json.loads((tmp_path / "05_manual" / "split.json").read_text(encoding="utf-8"))
    _write_manual(tmp_path, pd.concat([_truth(12), _truth(10, start=100)]))
    out = _split(tmp_path)
    new = json.loads((tmp_path / "05_manual" / "split.json").read_text(encoding="utf-8"))
    assert out["state"] == "extended" and out["n_added"] == 10 and out["n_test"] + out["n_tune"] == 22
    assert set(old["test"]) <= set(new["test"]) and set(old["tune"]) <= set(new["tune"])


def test_split_file_is_in_a_folder_denied_to_the_agent(tmp_path: Path) -> None:
    _write_manual(tmp_path, _truth(12))
    _split(tmp_path)
    deny = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["deny"]
    assert "Read(/05_manual/**)" in deny and (tmp_path / "05_manual" / "split.json").is_file()


def test_split_json_reveals_no_animal_ids(tmp_path: Path) -> None:
    truth = _truth(12)
    _write_manual(tmp_path, truth)
    sheet = _write_sheet(tmp_path, truth)
    res = runner.invoke(app, ["eval", "split", str(tmp_path), "--json"])
    env = assert_agent_safe(res.stdout, sheet, extra_paths=[tmp_path], stderr=res.stderr)
    assert env["ok"] is True and env["command"] == "eval split" and res.stderr == ""


# ----------------------------------------------------------------------------- gate
CUR = {"csa": (0.20, 1), "capillary_density": (0.10, 2)}  # mevcut: CSA %20, kapiller %10 fazla


def _scenario(root: Path, cand: dict, n: int = 12, cur: dict = CUR, replicate: float | None = None) -> tuple:
    truth = _truth(n)
    _write_manual(root, truth, replicate)
    _split(root)
    runs = root / "01_analysis"
    return _write_run(runs / "cand", truth, cand), _write_run(runs / "cur", truth, cur), truth


def test_gate_passes_clear_improvement_and_reports_only_aggregates(tmp_path: Path) -> None:
    cand, cur, truth = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.10, 2)})
    sheet = _write_sheet(tmp_path, truth)
    res = _gate(tmp_path, cand, cur)
    env = assert_agent_safe(res.stdout, sheet, run_dirs=[cand, cur], extra_paths=[tmp_path, cand, cur],
                            stderr=res.stderr)
    assert res.exit_code == 0 and res.stderr == "", res.stdout
    s = env["summary"]
    assert s["decision"] == "geçti" and s["reasons"] == ["improved"]
    by = {m["measurement"]: m for m in s["measurements"]}
    assert by["csa"]["change"] == "better" and by["capillary_density"]["change"] == "no_change"
    assert by["csa"]["current_error"] == pytest.approx(20, abs=1) and by["csa"]["candidate_error"] == pytest.approx(5, abs=1)
    assert by["csa"]["ci_high"] < 0 and by["csa"]["direction"] == "over" and by["csa"]["n_animals"] == 6
    assert s["n_test_animals"] == 6 and s["n_sections_missing"] == 0
    # ajan yalnız toplamları görür: hayvan/kesit bazında değer ya da kimlik alanı yok
    assert set(by["csa"]) <= {"measurement", "n_animals", "n_sections", "current_error", "candidate_error", "ci_low",
                              "ci_high", "change", "direction", "threshold", "more_test_animals"}


def test_gate_fails_when_one_measurement_gets_worse(tmp_path: Path) -> None:
    # CSA belirgin iyileşiyor ama kapiller sabit %30 fazla ölçmeye başlıyor: kapıda kalır
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.30, 4)})
    res = _gate(tmp_path, cand, cur)
    s = json.loads(res.stdout)["summary"]
    assert res.exit_code == 4 and s["decision"] == "kaldı" and s["reasons"] == ["worse_measurement"]
    by = {m["measurement"]: m for m in s["measurements"]}
    assert by["capillary_density"]["change"] == "worse" and by["capillary_density"]["ci_low"] > 0
    assert by["csa"]["change"] == "better"


def test_gate_says_not_enough_data_with_few_animals_and_how_many_more(tmp_path: Path) -> None:
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.10, 2)}, n=6)
    res = _gate(tmp_path, cand, cur)
    s = json.loads(res.stdout)["summary"]
    assert res.exit_code == 4 and s["decision"] == "veri yetmiyor" and s["reasons"] == ["too_few_animals"]
    assert {m["change"] for m in s["measurements"]} == {"too_few_animals"}
    assert all("current_error" not in m for m in s["measurements"])  # 3 hayvanın toplamı yazılmaz
    # 3 test hayvanı var, 6 gerekiyor; yeni hayvanların yarısı teste düşer: 6 hayvan, 12 kesit
    assert s["measurements"][0]["more_test_animals"] == 3 and s["more_animals"] == 6 and s["more_sections"] == 12


def test_gate_does_not_pass_noise(tmp_path: Path) -> None:
    # aday mevcutla aynı hatada, yalnız gürültüsü farklı: iyileşme yok, geçti olmamalı
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.20, 9), "capillary_density": (0.10, 8)})
    res = _gate(tmp_path, cand, cur)
    s = json.loads(res.stdout)["summary"]
    assert res.exit_code == 4 and s["decision"] == "veri yetmiyor" and s["reasons"] == ["ci_covers_zero"]
    assert {m["change"] for m in s["measurements"]} == {"no_change"}
    assert all(m["ci_low"] < 0 < m["ci_high"] for m in s["measurements"])


def test_gate_fails_when_candidate_drops_sections(tmp_path: Path) -> None:
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.10, 2)})
    sec = pd.read_csv(cand / "sections.csv")
    sec[sec["section_id"] != "S2"].to_csv(cand / "sections.csv", index=False)  # zor kesitler düşürülemez
    s = json.loads(_gate(tmp_path, cand, cur).stdout)["summary"]
    assert s["decision"] == "kaldı" and s["reasons"] == ["missing_sections"] and s["n_sections_missing"] == 12


def test_gate_fails_on_worsening_in_a_registered_old_set(tmp_path: Path) -> None:
    old_cand, old_cur, old = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.10, 2)})
    first = json.loads(_gate(tmp_path, old_cand, old_cur).stdout)["summary"]
    assert first["decision"] == "geçti" and first["old_sets"]["n_sets"] == 0  # geçen set kaydedilir
    new = _truth(28, start=100)
    _write_manual(tmp_path, pd.concat([old, new]))
    assert _split(tmp_path)["n_added"] == 28
    runs = tmp_path / "01_analysis"
    keep = {"capillary_density": (0.10, 2)}
    cur = runs / "cur2"
    _write_run(cur / "old", old, {"csa": (0.40, 1), **keep})
    _write_run(cur / "new", new, {"csa": (0.40, 1), **keep})
    cand = runs / "cand2"
    _write_run(cand / "old", old, {"csa": (0.50, 5), **keep})  # eski onaylı sette CSA bozuluyor
    _write_run(cand / "new", new, {"csa": (0.00, 6), **keep})  # yeni hayvanlarda belirgin iyileşme
    res = _gate(tmp_path, cand, cur)
    s = json.loads(res.stdout)["summary"]
    by = {m["measurement"]: m for m in s["measurements"]}
    assert by["csa"]["change"] == "better"  # test kümesinin tamamında iyileşme var
    assert res.exit_code == 4 and s["decision"] == "kaldı" and s["reasons"] == ["worse_old_set"]
    assert s["old_sets"] == {"n_sets": 1, "n_checked": 1, "n_worse": 1}


@pytest.mark.parametrize(("replicate", "decision"), [(None, "geçti"), (0.10, "veri yetmiyor")])
def test_gate_uses_researchers_replicate_difference_as_the_bar(tmp_path: Path, replicate, decision) -> None:
    # %8 -> %2 hata: tekrar yoksa iyileşme; araştırmacının kendi tekrar farkı %10 ise ikisi de çıtanın altında
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.02, 3), "capillary_density": (0.05, 2)},
                             cur={"csa": (0.08, 1), "capillary_density": (0.05, 2)}, replicate=replicate)
    s = json.loads(_gate(tmp_path, cand, cur).stdout)["summary"]
    assert s["decision"] == decision
    for m in s["measurements"]:
        assert m["threshold"] == (None if replicate is None else pytest.approx(10.0))
    if replicate:
        csa = next(m for m in s["measurements"] if m["measurement"] == "csa")
        assert csa["current_error"] == csa["candidate_error"] == 0 and csa["more_test_animals"] is None


def test_gate_without_split_says_how_to_create_it(tmp_path: Path) -> None:
    truth = _truth(12)
    _write_manual(tmp_path, truth)
    sheet = _write_sheet(tmp_path, truth)
    cand = _write_run(tmp_path / "01_analysis" / "cand", truth, CUR)
    res = _gate(tmp_path, cand, cand)
    env = assert_agent_safe(res.stdout, sheet, extra_paths=[tmp_path, cand], stderr=res.stderr)
    assert res.exit_code == 3 and env["error"]["code"] == "split_not_found" and res.stderr == ""


def test_gate_human_output_shows_decision_and_exit_code(tmp_path: Path) -> None:
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.30, 4)})
    res = runner.invoke(app, ["eval", "gate", str(tmp_path), "--candidate", str(cand), "--current", str(cur)])
    assert res.exit_code == 4 and "gate: kaldı (worse_measurement)" in res.stdout and "capillary_density: worse" in res.stdout
