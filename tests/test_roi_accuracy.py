"""ROI siniflandirici dogrulugu (#19): hayvan bazinda capraz dogrulama, CLI --json ozeti, gizlilik."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from agent_privacy import assert_agent_safe
from typer.testing import CliRunner

from histoai import roi_classifier
from histoai.cli import app
from histoai.smart_roi import FEATURE_NAMES

runner = CliRunner()


def _data(n_animals: int = 6, per: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], n_animals * per // 2)
    g = np.repeat([f"A{i}" for i in range(n_animals)], per)
    X = rng.normal(0, 0.3, (len(y), 3)) + y[:, None] * 2.0
    return X, y, g


def test_no_animal_in_train_and_test_of_any_fold(monkeypatch) -> None:
    X, y, g = _data()
    X = np.c_[X, np.array([int(a[1:]) for a in g], dtype=float)]  # son sutun hayvan kimligi
    seen: list[tuple[set, set]] = []

    class Spy:
        def __init__(self, train_animals: set) -> None:
            self.train_animals = train_animals

        def predict(self, Xt: np.ndarray) -> np.ndarray:
            seen.append((self.train_animals, set(Xt[:, -1].tolist())))
            return np.zeros(len(Xt), dtype=int)

    monkeypatch.setattr(roi_classifier, "fit", lambda Xt, yt, min_labels=1: Spy(set(Xt[:, -1].tolist())))
    res = roi_classifier.cross_validate_by_animal(X, y, g)
    assert len(seen) == res["n_folds"] > 1
    assert all(train.isdisjoint(test) and test for train, test in seen)
    assert set().union(*(t for _, t in seen)) == set(range(6))  # her hayvan tam bir kez test edilir


def test_separable_data_gives_high_pooled_accuracy() -> None:
    res = roi_classifier.cross_validate_by_animal(*_data())
    assert res["method"] == "classifier" and res["n_animals"] == 6 and res["n_labels"] == 48
    assert res["accuracy"] > 0.9


def test_too_few_labels_or_animals_is_not_an_error() -> None:
    X, y, g = _data(n_animals=1)
    assert roi_classifier.cross_validate_by_animal(X, y, g)["method"] == "not enough labels"
    X, y, g = _data(n_animals=2, per=4)  # 8 etiket < MIN_LABELS
    res = roi_classifier.cross_validate_by_animal(X, y, g)
    assert res["method"] == "not enough labels" and res["accuracy"] is None


def test_animal_of() -> None:
    assert roi_classifier.animal_of("WT-01/S2") == "WT-01"
    assert roi_classifier.animal_of("manual") is None and roi_classifier.animal_of("") is None


def _write_memory(project: Path, n_animals: int, per: int = 8) -> None:
    rng = np.random.default_rng(1)
    d = project / "02_hitl_crops"
    d.mkdir(parents=True)
    rows = []
    for i in range(n_animals * per):
        label = i % 2
        feat = {k: float(rng.normal(0, 0.2) + label * 2.0) for k in FEATURE_NAMES}
        rows.append({"tile_id": f"t{i}", "section_id": f"SECRET-MOUSE-{i // per}/S1", "label": label,
                     "reason": "x", "features": feat, "thumb_path": ""})
    (d / "roi_memory.json").write_text(json.dumps(rows), encoding="utf-8")


def test_cli_json_totals_only_and_private(tmp_path: Path, study: Path) -> None:
    _write_memory(tmp_path, n_animals=6)
    res = runner.invoke(app, ["roi-accuracy", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.stderr
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path], stderr=res.stderr)
    s = env["summary"]
    assert set(s) == {"method", "accuracy", "n_labels", "n_animals", "n_folds"}
    assert s["method"] == "classifier" and s["n_labels"] == 48 and s["n_animals"] == 6 and s["accuracy"] > 0.9
    assert "SECRET-MOUSE" not in res.stdout


def test_cli_json_not_enough_labels_and_missing_project(tmp_path: Path, study: Path) -> None:
    res = runner.invoke(app, ["roi-accuracy", str(tmp_path), "--json"])  # hafiza yok
    env = assert_agent_safe(res.stdout, study, extra_paths=[tmp_path], stderr=res.stderr)
    assert res.exit_code == 0 and env["summary"]["method"] == "not enough labels" and env["summary"]["n_labels"] == 0
    res = runner.invoke(app, ["roi-accuracy", str(tmp_path / "yok"), "--json"])
    assert res.exit_code == 3 and json.loads(res.stdout)["error"]["code"] == "project_not_found"
