import numpy as np
import pytest
from conftest import SMALL

from histoai.fixtures import SectionParams, generate_wga_ib4_section


@pytest.fixture(scope="module")
def section():
    return generate_wga_ib4_section(SMALL)


def test_image_format(section) -> None:
    assert section.image.shape == (3, 512, 512)
    assert section.image.dtype == np.uint16
    assert section.channel_names == ["WGA-AF488", "IB4-AF647", "DAPI"]
    assert section.summary["pixel_size_um"] == 0.5


def test_round_and_elongated_myocytes(section) -> None:
    c = section.cells[~section.cells.touches_border]
    cross, long_ = c[c.region == "cross"], c[c.region == "longitudinal"]
    assert len(cross) > 50 and len(long_) > 5
    # cross-sections: mouse-like CSA, compact; longitudinal: long and eccentric
    assert 150 < cross.area_um2.median() < 350
    assert cross.eccentricity.median() < 0.8
    assert long_.eccentricity.median() > 0.9
    assert long_.major_axis_um.median() > 3 * long_.minor_axis_um.median()


def test_capillary_ratio_exact(section) -> None:
    s = section.summary
    assert s["n_capillaries_cross"] == round(SMALL.capillary_to_cm_ratio * s["n_cells_cross"])
    assert 2000 < s["capillary_density_per_mm2_cross"] < 6000
    # capillaries sit in the cross-sectional region and are IB4-bright
    caps_px = np.round(section.capillaries_um / 0.5).astype(int)
    assert not section.longitudinal_mask[caps_px[:, 0], caps_px[:, 1]].any()
    ib4 = section.image[1]
    assert np.median(ib4[caps_px[:, 0], caps_px[:, 1]]) > 5 * np.median(ib4)


def test_deterministic_and_options() -> None:
    p = SectionParams(height_px=256, width_px=256, include_dapi=False, bit_depth=12, seed=3)
    a, b = generate_wga_ib4_section(p), generate_wga_ib4_section(p)
    assert np.array_equal(a.image, b.image)
    assert a.image.shape[0] == 2 and a.image.max() <= 4095


def test_hfpef_effect_present() -> None:
    base = generate_wga_ib4_section(SMALL)
    hyper = generate_wga_ib4_section(SectionParams(**{**SMALL.__dict__, "cm_diameter_um": 18 * 1.15}))
    assert hyper.summary["mean_csa_um2_cross_complete"] > 1.2 * base.summary["mean_csa_um2_cross_complete"]
