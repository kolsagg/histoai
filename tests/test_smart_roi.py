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
        fake = self

        class Referee:
            def __init__(self, model: str | None = None, base_url: str = "") -> None:
                self.model = model

            def unload(self) -> None:
                fake.events.append("unload")

        self.OllamaVisionReferee = Referee

    def score_candidate_tiles(self, tiles, memory_dir, use_ollama=True, ollama_model=None):  # noqa: ANN001, ANN201
        self.events.append(f"score:{len(tiles)}")
        out = []
        for tid, rgb in tiles:
            assert rgb.dtype == np.uint8 and rgb.shape[-1] == 3
            v = self.verdicts.get(int(tid.rsplit("g", 1)[1]), "keep")
            qv = {"is_valid_transverse_roi": v == "keep", "confidence": 0.9, "transverse_myocyte_pct": 10,
                  "artifacts": ["longitudinal fibers"] if v == "reject" else [], "reason": v}
            score = {"keep": 0.9, "reject": 0.1, "uncertain": 0.5}[v]
            out.append({"tile_id": tid, "final_score": score, "memory_score": score, "accepted": score >= 0.55,
                        "uncertain_for_review": v == "uncertain", "features": smart_roi.extract_tile_features(rgb),
                        "qwen_verdict": qv})
        return out


@pytest.fixture
def gate_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HISTOAI_SMART_ROI", raising=False)
    monkeypatch.delenv("HISTOAI_NO_OLLAMA", raising=False)  # fakes only: no network


def _install(monkeypatch: pytest.MonkeyPatch, fake: FakeSmartRoi) -> None:
    for name in ("score_candidate_tiles", "OllamaVisionReferee"):
        monkeypatch.setattr(smart_roi, name, getattr(fake, name))


def test_classify_rejection() -> None:
    assert classify_rejection({"qwen_verdict": {"artifacts": ["Tissue fold"], "reason": ""}}) == "fold"
    assert classify_rejection({"qwen_verdict": {"artifacts": [], "reason": "papillary muscle"}}) == "papillary"
    assert classify_rejection({"qwen_verdict": {"error": "x"}, "features": {"wga_coherence": 0.7}}) == "low_score"
    assert classify_rejection({"qwen_verdict": None, "features": {"tissue_fraction": 0.1}}) == "lumen"


def test_crops_root_for_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HISTOAI_PROJECT", raising=False)
    sec = tmp_path / "proj" / "01_analysis" / "wga_ib4" / "A" / "heart_wga_ib4_S"
    assert crops_root_for(sec) == (tmp_path / "proj" / "02_hitl_crops").resolve()
    assert crops_root_for(tmp_path / "x") == (tmp_path / "x" / "smart_roi").resolve()
    monkeypatch.setenv("HISTOAI_PROJECT", str(tmp_path / "p2"))
    assert crops_root_for(tmp_path / "x") == tmp_path / "p2" / "02_hitl_crops"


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
    # Ollama unloaded before any segmentation model exists
    assert fake.events[:2] == ["score:4", "unload"] and order and order[0] == "segmenter"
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


def test_safety_valve_and_unload_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate_on: None) -> None:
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
            raise RuntimeError("ollama crashed")

    boom = Boom({})
    g3 = run_gate(img[:, 0], ch, 0.5, p, section_id="A/S", tile_prefix="A_S", crops_root=tmp_path, smart_roi=boom)
    assert g3.status.startswith("error") and not g3.active and boom.events == ["unload"]


def test_real_scorer_without_ollama(tmp_path: Path, gate_on: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real smart_roi.score_candidate_tiles (memory/heuristic score only) runs end to end."""
    monkeypatch.setenv("HISTOAI_NO_OLLAMA", "1")
    _, img, _, _ = _section(SectionParams(height_px=512, width_px=512, seed=5))
    p = SmartRoiParams(gate_tile_um=128.0, thumb_px=128)
    g = run_gate(img[:, 0], {"WGA": 0, "IB4": 1, "DAPI": 2}, 0.5, p, section_id="A/S", tile_prefix="A_S",
                 crops_root=tmp_path)
    assert g.status in {"ok"} or g.status.startswith("unreliable")
    assert len(g.tiles) == 4 and {"decision", "final_score", "tissue_fraction"} <= set(g.tiles.columns)
    assert (tmp_path / "memory_thumbs").is_dir()  # ROIMemory lives in 02_hitl_crops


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
             "qwen_verdict": {"is_valid_transverse_roi": False, "confidence": 0.6, "artifacts": ["fold"],
                              "reason": "tissue fold"}}))
    tiles = core.uncertain_tiles(proj)
    assert len(tiles) == 2 and tiles.qwen.iloc[0] == "artifact (0.60)"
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
                                                                  "final_score": 0.52, "qwen_verdict": None}))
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
