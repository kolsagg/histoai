"""Kararlilik (F6, F7): bos kesit coker mi, tek kesit hatasi koşuyu yikar mi."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from histoai.core.engine import analyze_sheet
from histoai.fixtures import SectionParams, write_fixture_set
from histoai.metadata.schema import SampleSheet

SMALL = SectionParams(height_px=512, width_px=512, pixel_size_um=0.5)


@pytest.fixture()
def mini(tmp_path: Path) -> Path:
    return write_fixture_set(tmp_path / "s", animals_per_group=1, sections_per_animal=1, base=SMALL)


def _first_file(sheet: Path) -> Path:
    return sheet.parent / pd.read_csv(sheet)["file"].iloc[0]


class _BosSegmenter:
    """Hicbir nesne bulmayan segmenter (bos doku / cam)."""

    def calibrate(self, tiles) -> None:  # noqa: ANN001
        return None

    def describe(self) -> dict:
        return {}

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return np.zeros(data.shape[-2:], np.uint32)


@pytest.mark.slow
def test_sifir_nesneli_kesit_cokmez_ve_bos_isaretlenir(mini: Path, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from histoai.plugins.wga_ib4.plugin import WgaIb4Analyzer

    monkeypatch.setattr(WgaIb4Analyzer, "_segmenter", lambda self, px, idx, device: _BosSegmenter())
    secs = analyze_sheet(SampleSheet.load(mini), "wga_ib4", tmp_path / "o", live=False)
    assert len(secs) == 2
    assert (secs["n_cm_accepted"] == 0).all()
    assert secs["empty_section"].all()


def test_bozuk_kesit_koşuyu_yıkmaz(mini: Path, tmp_path: Path) -> None:
    bad = _first_file(mini)
    bad.write_bytes(b"bozuk dosya")
    out = tmp_path / "o"
    secs = analyze_sheet(SampleSheet.load(mini), "wga_ib4", out, live=False)
    assert len(secs) == 1
    assert (out / "animals.csv").exists()
    failed = secs.attrs["failed_sections"]
    assert len(failed) == 1 and failed[0]["section_id"] == "S1" and failed[0]["error"]
    run = json.loads(next((out / "_runs").glob("*.json")).read_text())
    assert run["parameters"]["failed_sections"] == failed
    assert (out / "failed_sections.csv").exists()
