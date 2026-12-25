"""Smart ROI gate (smart_roi.py + roi_gate) in wga_ib4 and the tab 3 teaching panel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from test_wga_ib4_accuracy import _section

from histoai import smart_roi
from histoai.fixtures.wga_ib4 import SectionParams
from histoai.plugins.wga_ib4.params import SmartRoiParams
from histoai.plugins.wga_ib4.plugin import WgaIb4Analyzer
from histoai.plugins.wga_ib4.roi_gate import classify_rejection, crops_root_for, run_gate
from histoai.ui import core

GATE = {"tiling": {"tile_px": 256}, "smart_roi": {"gate_tile_um": 128.0, "thumb_px": 128, "min_tissue_frac": 0.0}}


class FakeSmartRoi:
    """score_candidate_tiles stand-in: verdict by tile index (``g0000`` ...), records calls."""

    def __init__(self, verdicts: dict[int, str]) -> None:
        self.verdicts = verdicts
        self.events: list[str] = []
        self.extract_tile_features = smart_roi.extract_tile_features

    def score_candidate_tiles(self, tiles, memory_dir, min_labels=20):  # noqa: ANN001, ANN201
        self.events.append(f"score:{len(tiles)}")
        out = []
        for tid, rgb in tiles:
            assert rgb.dtype == np.uint8 and rgb.shape[-1] == 3
            v = self.verdicts.get(int(tid.rsplit("g", 1)[1]), "keep")
            score = {"keep": 0.9, "reject": 0.1, "uncertain": 0.5}[v]
            out.append({"tile_id": tid, "final_score": score, "memory_score": score, "accepted": score >= 0.55,
                        "uncertain_for_review": v == "uncertain", "method": "rules",
                        # reddedilen karo taninan bir artefakt (kat) tasir, yoksa kapi "belirsiz" sayar
                        "features": {**smart_roi.extract_tile_features(rgb),
                                     **({"fold_artifact_score": 3.0} if v == "reject" else {})}})
        return out


@pytest.fixture
def gate_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HISTOAI_SMART_ROI", raising=False)


def _install(monkeypatch: pytest.MonkeyPatch, fake: FakeSmartRoi) -> None:
    monkeypatch.setattr(smart_roi, "score_candidate_tiles", fake.score_candidate_tiles)


def _tile(kind: str, seed: int) -> np.ndarray:
    """Synthetic 128 px tile: 'good' = membrane lattice with cell interiors, 'bad' = parallel stripes."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:128, :128]
    if kind == "good":
        step = int(rng.integers(14, 20))
        wga = 40 + 180 * (((xx + int(rng.integers(0, step))) % step < 2) | ((yy + int(rng.integers(0, step))) % step < 2))
    else:
        wga = 130 + 100 * np.sin(2 * np.pi * (xx * 0.95 + yy * 0.25) / float(rng.integers(10, 16)))
    rgb = np.zeros((128, 128, 3), np.float32)
    rgb[..., 0] = wga + rng.normal(0, 8, wga.shape)
    rgb[..., 1] = rng.random(wga.shape) > 0.93
    rgb[..., 1] *= 200
    rgb[..., 2] = 60 * (rng.random(wga.shape) > 0.9)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _teach(memory_dir: Path, n_per_class: int) -> None:
    mem = smart_roi.ROIMemory(memory_dir)
    for i in range(n_per_class):
        for kind in ("good", "bad"):
            mem.add_feedback(f"{kind}{i}", "A/S", kind == "good", "synthetic", _tile(kind, i))


def test_classify_rejection() -> None:
    assert classify_rejection({"features": {"fold_artifact_score": 3.0}}) == "fold"
    assert classify_rejection({"features": {"wga_coherence": 0.7}}) == "low_score"
    assert classify_rejection({"features": {"tissue_fraction": 0.1}}) == "lumen"


def test_crops_root_for_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HISTOAI_PROJECT", raising=False)
    sec = tmp_path / "proj" / "01_analysis" / "wga_ib4" / "A" / "heart_wga_ib4_S"
    assert crops_root_for(sec) == (tmp_path / "proj" / "02_hitl_crops").resolve()
    assert crops_root_for(tmp_path / "x") == (tmp_path / "x" / "smart_roi").resolve()
    monkeypatch.setenv("HISTOAI_PROJECT", str(tmp_path / "p2"))
    assert crops_root_for(tmp_path / "x") == tmp_path / "p2" / "02_hitl_crops"


@pytest.mark.slow
def test_gate_rejects_and_skips_before_segmentation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    gate_on: None) -> None:
    s, img, info, rec = _section(SectionParams(height_px=512, width_px=512, seed=5))
    # gate tiles of 256 px (128 µm at 0.5 µm/px): 2 x 2; reject the top-left, one uncertain
    fake = FakeSmartRoi({0: "reject", 3: "uncertain"})
    _install(monkeypatch, fake)
    order: list[str] = []
    orig = WgaIb4Analyzer._segmenter

    def seg(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        order.append("segmenter")
        return orig(self, *a, **k)

    monkeypatch.setattr(WgaIb4Analyzer, "_segmenter", seg)
    out = tmp_path / "proj" / "01_analysis" / "A" / "S"
    r = WgaIb4Analyzer(GATE).analyze(img, info, rec, out)
    base = WgaIb4Analyzer({**GATE, "use_smart_roi": False}).analyze(img, info, rec, tmp_path / "off")
    ss, s0 = r.section_summary, base.section_summary
    # kapi, segmentasyon modelinden once calisir
    assert fake.events == ["score:4"] and order and order[0] == "segmenter"
    assert ss["smart_roi_status"] == "ok" and ss["smart_roi_n_rejected"] == 1 and ss["smart_roi_n_uncertain"] == 1
    assert ss["smart_roi_rejected_area_mm2"] == pytest.approx(256 * 256 * 0.25 / 1e6)
    cells = r.tables["cells"]
    in_rej = (cells.centroid_y_um < 128) & (cells.centroid_x_um < 128)
    assert not (cells.accepted & in_rej).any()
    assert ss["n_cm_accepted"] < s0["n_cm_accepted"]
    assert ss["roi_area_mm2"] < s0["roi_area_mm2"]
    assert ss["wga_tissue_area_mm2"] < s0["wga_tissue_area_mm2"]
    assert "smart_roi_tiles" in r.tables and (out / "qc_smart_roi.png").is_file()
    # the uncertain tile is kept (not rejected) and saved for review in the project
    review = tmp_path / "proj" / "02_hitl_crops" / "uncertain_tiles"
    js = list(review.glob("*.json"))
    assert len(js) == 1 and js[0].with_suffix(".png").is_file()
    meta = json.loads(js[0].read_text())
    assert meta["uncertain_for_review"] is True and meta["section_id"] == "A/S" and meta["final_score"] == 0.5
    assert s0["smart_roi_status"] == "off"


def test_safety_valve_and_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate_on: None) -> None:
    _, img, _, _ = _section(SectionParams(height_px=512, width_px=512, seed=5))
    p = SmartRoiParams(gate_tile_um=128.0, thumb_px=128, min_tissue_frac=0.0)
    ch = {"WGA": 0, "IB4": 1, "DAPI": 2}
    fake = FakeSmartRoi({i: "reject" for i in range(4)})
    g = run_gate(img[:, 0], ch, 0.5, p, section_id="A/S", tile_prefix="A_S", crops_root=tmp_path, smart_roi=fake)
    assert g.status.startswith("unreliable") and not g.active and g.notes
    # rejected gate tiles map to whole segmentation tiles that can be skipped
    from histoai.core.tiling import TileGrid

    fake2 = FakeSmartRoi({0: "reject", 2: "reject"})
    g2 = run_gate(img[:, 0], ch, 0.5, p.model_copy(update={"max_reject_frac": 1.0}), section_id="A/S",
                  tile_prefix="A_S", crops_root=tmp_path, smart_roi=fake2)
    assert g2.skip_tiles(TileGrid((512, 512), 256, 20)) == {0, 2}
    assert g2.skip_tiles(TileGrid((512, 512), 512, 20)) == set()  # partly rejected tiles still run

    class Boom(FakeSmartRoi):
        def score_candidate_tiles(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
            raise RuntimeError("scorer crashed")

    boom = Boom({})
    g3 = run_gate(img[:, 0], ch, 0.5, p, section_id="A/S", tile_prefix="A_S", crops_root=tmp_path, smart_roi=boom)
    assert g3.status.startswith("error") and not g3.active


def test_real_scorer_runs_end_to_end(tmp_path: Path, gate_on: None) -> None:
    """The real smart_roi.score_candidate_tiles (rule fallback: empty memory) runs end to end."""
    _, img, _, _ = _section(SectionParams(height_px=512, width_px=512, seed=5))
    p = SmartRoiParams(gate_tile_um=128.0, thumb_px=128)
    g = run_gate(img[:, 0], {"WGA": 0, "IB4": 1, "DAPI": 2}, 0.5, p, section_id="A/S", tile_prefix="A_S",
                 crops_root=tmp_path)
    assert g.status in {"ok"} or g.status.startswith("unreliable")
    assert len(g.tiles) == 4 and {"decision", "final_score", "tissue_fraction"} <= set(g.tiles.columns)
    assert g.model == "rules"


def test_classifier_learns_from_clicks_and_is_deterministic(tmp_path: Path) -> None:
    _teach(tmp_path, 12)
    tiles = [("g_good", _tile("good", 100)), ("g_bad", _tile("bad", 101)), ("g_good2", _tile("good", 102))]
    first = smart_roi.score_candidate_tiles(tiles, memory_dir=tmp_path)
    again = smart_roi.score_candidate_tiles(tiles, memory_dir=tmp_path)
    assert first == again
    by = {r["tile_id"]: r for r in first}
    assert all(r["method"] == "classifier" for r in first)
    assert by["g_good"]["accepted"] and by["g_good2"]["accepted"] and not by["g_bad"]["accepted"]


def test_fallback_to_rules_below_minimum_labels(tmp_path: Path) -> None:
    _teach(tmp_path, 2)  # 4 labels < min_labels
    tile = _tile("good", 7)
    (r,) = smart_roi.score_candidate_tiles([("t", tile)], memory_dir=tmp_path)
    assert r["method"] == "rules"
    assert r["final_score"] == pytest.approx(smart_roi.heuristic_transverse_score(r["features"]), abs=1e-4)
    # yeterli etiket olsa bile tek sinif varsa kurallara dusulur
    one = tmp_path / "one"
    mem = smart_roi.ROIMemory(one)
    for i in range(6):
        mem.add_feedback(f"good{i}", "A/S", True, "synthetic", _tile("good", i))
    (r1,) = smart_roi.score_candidate_tiles([("t", tile)], memory_dir=one, min_labels=4)
    assert r1["method"] == "rules"


def test_old_referee_setting_warns_but_runs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        p = SmartRoiParams.model_validate({"use_vision_referee": True, "ollama_model": "qwen3-vl:8b",
                                           "unload_before_segmentation": True})
    assert "use_vision_referee" in caplog.text and p.min_labels >= 1
    assert not hasattr(p, "use_vision_referee")


def test_roi_feedback_teaches_memory(tmp_path: Path) -> None:
    proj = core.project_paths(tmp_path / "proj")
    proj.uncertain_tiles.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(2):
        tid = f"A__heart_S__g{i:04d}"
        from PIL import Image

        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(proj.uncertain_tiles / f"{tid}.png")
        (proj.uncertain_tiles / f"{tid}.json").write_text(json.dumps(
            {"tile_id": tid, "section_id": "A/S", "final_score": 0.5, "memory_score": 0.4, "reason": "fold",
             "method": "classifier"}))
    tiles = core.uncertain_tiles(proj)
    assert len(tiles) == 2 and tiles.method.iloc[0] == "classifier"
    assert core.roi_feedback(proj, tiles.json.iloc[0], accepted=True) == 1
    assert core.roi_feedback(proj, tiles.json.iloc[1], accepted=False) == 2
    mem = json.loads(proj.roi_memory.read_text())
    assert [e["label"] for e in mem] == [1, 0] and mem[1]["reason"] == "user_rejected_fold"
    assert core.roi_memory_stats(proj) == {"n": 2, "approved": 1, "rejected": 1}
    assert core.uncertain_tiles(proj).empty and len(list((proj.uncertain_tiles / "reviewed").glob("*.png"))) == 2


def test_app_tab3_roi_teaching_panel(tmp_path: Path) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from test_ui import APP

    proj = core.project_paths(tmp_path / "proj")
    proj.uncertain_tiles.mkdir(parents=True)
    from PIL import Image

    tid = "A__heart_S__g0001"
    Image.fromarray(np.full((64, 64, 3), 120, np.uint8)).save(proj.uncertain_tiles / f"{tid}.png")
    (proj.uncertain_tiles / f"{tid}.json").write_text(json.dumps({"tile_id": tid, "section_id": "A/S",
                                                                  "final_score": 0.52}))
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.session_state["project"] = str(proj.root)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(m.value.startswith("**ROI teaching** · 1 uncertain") for m in at.markdown)
    next(b for b in at.button if b.label == "Approve Transverse ROI").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert core.roi_memory_stats(proj)["approved"] == 1
    assert any(m.value.startswith("**ROI teaching** · 0 uncertain") for m in at.markdown)


def test_coherence_separates_transverse_from_longitudinal() -> None:
    s, _, _, _ = _section(SectionParams(height_px=512, width_px=512, seed=5, include_vessel=False))
    w = s.image[0].astype(float)
    transverse = (w - w.min()) / np.ptp(w)
    yy, xx = np.mgrid[:512, :512]
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * (xx * 0.9 + yy * 0.3) / 30)
    t, lng = smart_roi._structure_tensor_coherence(transverse), smart_roi._structure_tensor_coherence(stripes)
    assert t < 0.28 < 0.7 < lng  # below / above the heuristic's penalty threshold
