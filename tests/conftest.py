from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from lif_writer import write_lif  # noqa: E402

from histoai.fixtures import SectionParams, write_fixture_set  # noqa: E402

# The Smart ROI gate (Qwen-VL via a local Ollama) is off for the suite; tests/test_smart_roi.py
# turns it on with a fake referee. Set here so `histoai analyze` subprocesses inherit it.
os.environ.setdefault("HISTOAI_SMART_ROI", "off")

SMALL = SectionParams(height_px=512, width_px=512, pixel_size_um=0.5)


@pytest.fixture(scope="session")
def study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic study: 2 groups x 2 animals x 2 sections. Returns the sample sheet path."""
    out = tmp_path_factory.mktemp("study")
    return write_fixture_set(out, animals_per_group=2, sections_per_animal=2, base=SMALL)


@pytest.fixture(scope="session")
def lif_file(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Hand-built .lif: one 3-channel image + one 2x2 tile scan with 10 px overlap."""
    import importlib.util

    def has(mod: str) -> bool:
        try:
            return importlib.util.find_spec(mod) is not None
        except ImportError:
            return False

    if not any(has(m) for m in ("bioio_lif", "readlif")):
        pytest.skip("no Leica reader installed (pip install -e '.[lif]')")
    rng = np.random.default_rng(1)
    plain = rng.integers(0, 4000, (3, 64, 96), dtype=np.uint16)
    tiles = rng.integers(0, 4000, (4, 2, 50, 60), dtype=np.uint16)
    px = 0.5
    pos = [(fx, fy, fx * 50 * px * 1e-6, fy * 40 * px * 1e-6) for fy in range(2) for fx in range(2)]
    path = tmp_path_factory.mktemp("lif") / "test.lif"
    write_lif(path, [
        {"name": "Section 1", "data": plain, "px_um": 0.4, "luts": ["Green", "Red", "Gray"]},
        {"name": "TileScan 1", "data": tiles, "px_um": px, "tiles": pos},
    ])
    return {"path": path, "plain": plain, "tiles": tiles, "step_yx": (40, 50)}


@pytest.fixture(scope="session")
def study_large(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """1 mm-wide sections (2 groups x 2 animals x 1 section) for accuracy validation: large
    enough that the counting ROI holds several hundred myocytes."""
    out = tmp_path_factory.mktemp("study_large")
    base = SectionParams(height_px=1024, width_px=1024, pixel_size_um=0.5)
    return write_fixture_set(out, animals_per_group=2, sections_per_animal=1, base=base, seed=7)
