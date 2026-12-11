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
from histoai.eval.gate import gate_project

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


def _by(s: dict) -> dict:
    return {m["measurement"]: m for m in s["measurements"]}


# ajanın gördüğü kapı (eval gate): yalnız karar, nedenler ve sayılar; ölçüm başına yalnız bunlar (P2)
AGENT_MEASUREMENT_KEYS = {"measurement", "n_animals", "n_sections"}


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
    assert s["n_test_animals"] == 6 and s["n_sections_missing"] == 0
    # test hayvanlarında hata değeri, güven aralığı, ölçüm başına yön ajana gitmez (açık kahin değil)
    assert all(set(m) == AGENT_MEASUREMENT_KEYS for m in s["measurements"]) and _by(s)["csa"]["n_animals"] == 6
    full = _by(gate_project(tmp_path, cand, cur))  # ayrıntı yalnız Python/UI tarafında
    assert full["csa"]["change"] == "better" and full["capillary_density"]["change"] == "no_change"
    assert full["csa"]["current_error"] == pytest.approx(20, abs=1)
    assert full["csa"]["candidate_error"] == pytest.approx(5, abs=1)
    assert full["csa"]["ci_high"] < 0 and full["csa"]["direction"] == "over"


def test_ad_hoc_gate_never_registers_a_set_and_its_text_has_no_errors(tmp_path: Path) -> None:
    # yalnız onaylı öneri yolu (proposal-run) eski onaylı setlere ekler (P2)
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.10, 2)})
    assert _gate(tmp_path, cand, cur).exit_code == 0
    human = runner.invoke(app, ["eval", "gate", str(tmp_path), "--candidate", str(cand), "--current", str(cur)])
    assert human.exit_code == 0 and "gate: geçti (improved)" in human.stdout
    assert "%" not in human.stdout and "CI [" not in human.stdout and "better" not in human.stdout
    assert not (tmp_path / "05_manual" / "gate_sets.json").exists()


def test_gate_fails_when_one_measurement_gets_worse(tmp_path: Path) -> None:
    # CSA belirgin iyileşiyor ama kapiller sabit %30 fazla ölçmeye başlıyor: kapıda kalır
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.30, 4)})
    res = _gate(tmp_path, cand, cur)
    s = json.loads(res.stdout)["summary"]
    assert res.exit_code == 4 and s["decision"] == "kaldı" and s["reasons"] == ["worse_measurement"]
    by = _by(gate_project(tmp_path, cand, cur))
    assert by["capillary_density"]["change"] == "worse" and by["capillary_density"]["ci_low"] > 0
    assert by["csa"]["change"] == "better"


def test_gate_says_not_enough_data_with_few_animals_and_how_many_more(tmp_path: Path) -> None:
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.10, 2)}, n=6)
    res = _gate(tmp_path, cand, cur)
    s = json.loads(res.stdout)["summary"]
    assert res.exit_code == 4 and s["decision"] == "veri yetmiyor" and s["reasons"] == ["too_few_animals"]
    # 3 test hayvanı var, 6 gerekiyor; yeni hayvanların yarısı teste düşer: 6 hayvan, 12 kesit
    assert s["more_animals"] == 6 and s["more_sections"] == 12
    full = gate_project(tmp_path, cand, cur)["measurements"]
    assert {m["change"] for m in full} == {"too_few_animals"}
    assert all("current_error" not in m for m in full)  # 3 hayvanın toplamı UI'a da yazılmaz
    assert full[0]["more_test_animals"] == 3


def test_gate_does_not_pass_noise(tmp_path: Path) -> None:
    # aday mevcutla aynı hatada, yalnız gürültüsü farklı: iyileşme yok, geçti olmamalı
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.20, 9), "capillary_density": (0.10, 8)})
    res = _gate(tmp_path, cand, cur)
    s = json.loads(res.stdout)["summary"]
    assert res.exit_code == 4 and s["decision"] == "veri yetmiyor" and s["reasons"] == ["ci_covers_zero"]
    full = gate_project(tmp_path, cand, cur)["measurements"]
    assert {m["change"] for m in full} == {"no_change"} and all(m["ci_low"] < 0 < m["ci_high"] for m in full)


def test_gate_fails_when_candidate_drops_sections(tmp_path: Path) -> None:
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.10, 2)})
    sec = pd.read_csv(cand / "sections.csv")
    sec[sec["section_id"] != "S2"].to_csv(cand / "sections.csv", index=False)  # zor kesitler düşürülemez
    s = json.loads(_gate(tmp_path, cand, cur).stdout)["summary"]
    assert s["decision"] == "kaldı" and s["reasons"] == ["missing_sections"] and s["n_sections_missing"] == 12


def test_gate_fails_on_worsening_in_a_registered_old_set(tmp_path: Path) -> None:
    old_cand, old_cur, old = _scenario(tmp_path, {"csa": (0.05, 3), "capillary_density": (0.10, 2)})
    first = gate_project(tmp_path, old_cand, old_cur, record=True)  # onaylı öneri yolu: geçen set kaydedilir
    assert first["decision"] == "geçti" and first["old_sets"]["n_sets"] == 0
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
    assert _by(gate_project(tmp_path, cand, cur))["csa"]["change"] == "better"  # tüm test kümesinde iyileşme
    assert res.exit_code == 4 and s["decision"] == "kaldı" and s["reasons"] == ["worse_old_set"]
    assert s["old_sets"] == {"n_sets": 1, "n_checked": 1, "n_worse": 1}


@pytest.mark.parametrize(("replicate", "decision"), [(None, "geçti"), (0.10, "veri yetmiyor")])
def test_gate_uses_researchers_replicate_difference_as_the_bar(tmp_path: Path, replicate, decision) -> None:
    # %8 -> %2 hata: tekrar yoksa iyileşme; araştırmacının kendi tekrar farkı %10 ise ikisi de çıtanın altında
    cand, cur, _ = _scenario(tmp_path, {"csa": (0.02, 3), "capillary_density": (0.05, 2)},
                             cur={"csa": (0.08, 1), "capillary_density": (0.05, 2)}, replicate=replicate)
    assert json.loads(_gate(tmp_path, cand, cur).stdout)["summary"]["decision"] == decision
    s = gate_project(tmp_path, cand, cur)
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
    assert res.exit_code == 4 and "gate: kaldı (worse_measurement)" in res.stdout and "capillary_density" in res.stdout
    assert "worse  error" not in res.stdout and "CI [" not in res.stdout


@pytest.mark.parametrize("which", ["candidate", "current"])
def test_gate_refuses_runs_outside_the_analysis_folder(tmp_path: Path, which: str) -> None:
    # ajan 01_analysis'e yazamaz; başka bir klasöre koyduğu sahte koşuyu kapıya okutamamalı
    cand, cur, truth = _scenario(tmp_path, CUR)
    fake = _write_run(tmp_path / "sahte", truth, CUR)
    res = _gate(tmp_path, *((fake, cur) if which == "candidate" else (cand, fake)))
    env = assert_agent_safe(res.stdout, _write_sheet(tmp_path, truth), extra_paths=[tmp_path], stderr=res.stderr)
    assert res.exit_code == 2 and env["error"]["code"] == "run_outside_analysis"
