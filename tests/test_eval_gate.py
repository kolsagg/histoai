"""``histoai eval split | gate`` (#6): dondurulmuş hayvan ayrımı ve kapı kararı, sentetik tablolarla.

Program tablosu elle ölçümden bilinen göreli hatayla türetilir: ``program = elle * (1 + hata + gürültü)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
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
