"""CSA düzeltmeleri (#12): üst sınır ayarı, MinFeret, x*y alan, çözünürlük bağımsızlığı."""

from pathlib import Path

import dask.array as da
import numpy as np
import pytest
from skimage.draw import ellipse

from histoai.fixtures import SectionParams, generate_wga_ib4_section
from histoai.io.models import ChannelInfo, PixelSize, SeriesInfo
from histoai.metadata import SampleRecord
from histoai.plugins.wga_ib4 import WgaIb4Analyzer
from histoai.plugins.wga_ib4.params import WgaIb4Params
from histoai.plugins.wga_ib4.segment import measure_cells


def _run(p: SectionParams, params: dict | None = None, y_um: float | None = None,
         out: Path | None = None):
    s = generate_wga_ib4_section(p)
    names = ["WGA", "IB4", "DAPI"][: s.image.shape[0]]
    info = SeriesInfo(index=0, name="syn", shape_czyx=(len(names), 1, *s.image.shape[1:]),
                      dtype="uint16", pixel_size=PixelSize(x_um=p.pixel_size_um, y_um=y_um or p.pixel_size_um),
                      channels=[ChannelInfo(index=i, raw_name=n, name=n) for i, n in enumerate(names)],
                      adapter="test")
    rec = SampleRecord(animal_id="A", genotype="WT", condition="Chow", organ="heart",
                       stain="wga_ib4", section_id="S", file="x")
    img = da.from_array(s.image[:, None], chunks=(1, 1, 128, 128))
    return WgaIb4Analyzer(params or {}).analyze(img, info, rec, out).tables["cells"]


@pytest.mark.slow
def test_upper_bound_is_a_setting_and_hypertrophic_cells_count_when_raised(tmp_path: Path) -> None:
    assert WgaIb4Params().filters.max_area_um2 == 1200.0  # varsayılan değişmedi
    p = SectionParams(height_px=640, width_px=640, cm_diameter_um=48.0, seed=3)  # ~1800 µm2 hücreler
    default = _run(p, out=tmp_path / "a")
    raised = _run(p, {"filters": {"max_area_um2": 4000.0}}, out=tmp_path / "b")
    assert raised.accepted.sum() > default.accepted.sum() + 10
    assert raised.loc[raised.accepted, "area_um2"].max() > 1200.0
    assert (default.loc[default.accepted, "area_um2"] <= 1200.0).all()


def test_min_feret_on_known_ellipses() -> None:
    px = 0.5
    lab = np.zeros((200, 300), np.int32)
    for i, (a, b, ang) in enumerate([(40, 20, 0.0), (45, 15, 0.7), (30, 30, 0.0)], start=1):
        rr, cc = ellipse(100, 50 + 90 * (i - 1), a, b, shape=lab.shape, rotation=ang)
        lab[rr, cc] = i
    t = measure_cells(px, 0)(lab, np.zeros((1, *lab.shape), np.float32), np.array([1, 2, 3]))
    # en dar çap = 2 * küçük yarı eksen (px), 1 px dijitalleşme toleransı
    for got, b in zip(t["min_feret_um"], (20, 15, 30), strict=True):
        assert got == pytest.approx(2 * b * px, abs=1.5 * px)


def test_area_uses_x_times_y_pixel_size() -> None:
    lab = np.zeros((60, 60), np.int32)
    lab[10:30, 10:30] = 1  # 400 px
    t = measure_cells(0.5, 0, pixel_y_um=1.0)(lab, np.zeros((1, 60, 60), np.float32), np.array([1]))
    assert t["area_um2"].iloc[0] == pytest.approx(400 * 0.5 * 1.0)


def test_plugin_anisotropic_pixels_scale_area_by_y(tmp_path: Path) -> None:
    p = SectionParams(height_px=384, width_px=384, seed=1)
    iso = _run(p, out=tmp_path / "a").set_index("label").area_um2
    aniso = _run(p, y_um=1.0, out=tmp_path / "b").set_index("label").area_um2
    common = iso.index.intersection(aniso.index)
    assert len(common) > 30
    np.testing.assert_allclose(aniso[common] / iso[common], 2.0, rtol=1e-6)


@pytest.mark.slow
def test_same_scene_two_resolutions_same_result(tmp_path: Path) -> None:
    res = {}
    for px in (0.5, 0.35, 0.25):
        n = round(320 / px)
        t = _run(SectionParams(height_px=n, width_px=n, pixel_size_um=px, seed=7), out=tmp_path / str(px))
        acc = t[t.accepted]
        res[px] = (len(acc), acc.area_um2.mean())
    (n1, a1), (n2, a2) = res[0.5], res[0.25]
    print(res)
    assert abs(a1 / a2 - 1) < 0.06, res
    assert abs(n1 / n2 - 1) < 0.15, res
