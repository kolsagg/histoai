"""Doku maskesi ve doku-içi eşik kalibrasyonu (#13, F2/F3): boş cam ve yırtıklar ölçümü bozmasın."""

from pathlib import Path

import dask.array as da
import numpy as np
import pytest
from skimage.draw import disk, rectangle

from histoai.fixtures import SectionParams, generate_wga_ib4_section
from histoai.io.models import ChannelInfo, PixelSize, SeriesInfo
from histoai.metadata import SampleRecord
from histoai.plugins.wga_ib4 import WgaIb4Analyzer

PX = 0.5
GLASS = 150.0  # kamera ofseti düzeyinde boş cam
PARAMS = {"tiling": {"tile_px": 256}}


def _glass(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    return np.clip(rng.normal(GLASS, 20.0, shape), 0, None).astype(np.uint16)


def _analyze(image: np.ndarray, out: Path):  # noqa: ANN202
    names = ["WGA", "IB4", "DAPI"][: image.shape[0]]
    info = SeriesInfo(index=0, name="syn", shape_czyx=(len(names), 1, *image.shape[1:]), dtype="uint16",
                      pixel_size=PixelSize(x_um=PX, y_um=PX),
                      channels=[ChannelInfo(index=i, raw_name=n, name=n) for i, n in enumerate(names)],
                      adapter="test")
    rec = SampleRecord(animal_id="A", genotype="WT", condition="Chow", organ="heart",
                       stain="wga_ib4", section_id="S", file="x")
    img = da.from_array(image[:, None], chunks=(1, 1, 256, 256))
    return WgaIb4Analyzer(PARAMS).analyze(img, info, rec, out)


@pytest.fixture(scope="module")
def section() -> np.ndarray:
    return generate_wga_ib4_section(SectionParams(height_px=512, width_px=512, pixel_size_um=PX, seed=2)).image


@pytest.mark.slow
def test_large_blank_glass_leaves_threshold_and_csa_unchanged(section: np.ndarray, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    canvas = _glass((section.shape[0], 1024, 1024), rng)  # kesit alanın %25'i, kalanı cam
    canvas[:, :512, :512] = section
    plain = _analyze(section, tmp_path / "plain").section_summary
    glass = _analyze(canvas, tmp_path / "glass").section_summary
    print({k: (plain[k], glass[k]) for k in ("membrane_threshold", "csa_um2_mean", "n_cm_accepted",
                                              "ib4_threshold")})
    assert glass["membrane_threshold"] == pytest.approx(plain["membrane_threshold"], rel=0.03)
    assert glass["ib4_threshold"] == pytest.approx(plain["ib4_threshold"], rel=0.10)
    assert glass["csa_um2_mean"] == pytest.approx(plain["csa_um2_mean"], rel=0.03)
    assert glass["n_cm_accepted"] == pytest.approx(plain["n_cm_accepted"], rel=0.05)


@pytest.mark.slow
def test_tears_and_gaps_yield_no_objects(section: np.ndarray, tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    img = section.copy()
    gap = np.zeros(img.shape[1:], bool)
    um = 1 / PX
    # hücre büyüklüğünde yuvarlak boşluklar (kenarında parlak WGA: şekil filtresinden geçerdi)
    # ve ince uzun bir yırtık, kesitin enine bölgesinde
    for cy, cx in ((40, 130), (60, 200), (120, 170), (200, 220)):  # µm
        rr, cc = disk((cy * um, cx * um), 10 * um, shape=gap.shape)
        img[0][rr, cc] = 9000
        rr, cc = disk((cy * um, cx * um), 9 * um, shape=gap.shape)
        gap[rr, cc] = True
    rr, cc = rectangle((150 * um, 100 * um), extent=(5 * um, 50 * um), shape=gap.shape)
    gap[rr, cc] = True
    img[:, gap] = _glass((img.shape[0], int(gap.sum())), rng)
    res = _analyze(img, tmp_path / "gaps")
    cells = res.tables["cells"]
    yi = np.round(cells["centroid_y_px"]).astype(int)
    xi = np.round(cells["centroid_x_px"]).astype(int)
    inside = gap[yi, xi]
    print(cells.loc[inside, ["label", "area_um2", "accepted", "reject_reason"]])
    assert not inside.any()
    assert res.section_summary["n_cm_accepted"] > 50
