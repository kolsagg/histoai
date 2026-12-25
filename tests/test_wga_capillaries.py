"""Kapiller düzeltmeleri (#14): büyük damar dışlama, 2 µm temas kuralı, şekil filtreli oran paydası,
bilinen kapiller sayısı. Yalnız kodla üretilen sentetik görüntüler."""

from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from histoai.fixtures import SectionParams, generate_wga_ib4_section
from histoai.io.models import ChannelInfo, PixelSize, SeriesInfo
from histoai.metadata import SampleRecord
from histoai.plugins.wga_ib4 import WgaIb4Analyzer
from histoai.plugins.wga_ib4.fusion import capillary_cell_contacts

PX = 0.5


def _analyze(image: np.ndarray, out: Path, params: dict | None = None):
    names = ["WGA", "IB4", "DAPI"][: image.shape[0]]
    info = SeriesInfo(index=0, name="syn", shape_czyx=(len(names), 1, *image.shape[1:]),
                      dtype="uint16", pixel_size=PixelSize(x_um=PX, y_um=PX),
                      channels=[ChannelInfo(index=i, raw_name=n, name=n) for i, n in enumerate(names)],
                      adapter="test")
    rec = SampleRecord(animal_id="A", genotype="WT", condition="Chow", organ="heart",
                       stain="wga_ib4", section_id="S", file="x")
    return WgaIb4Analyzer(params or {}).analyze(da.from_array(image[:, None], chunks=(1, 1, 128, 128)),
                                                info, rec, out)


def test_capillary_belongs_to_cell_only_within_2_um() -> None:
    lab = np.zeros((200, 220), np.int32)
    lab[50:150, 50:150] = 5  # sağ kenar pikseli x=149
    lab[50:150, 167:220] = 9  # sol kenar pikseli x=167
    r = 2.5  # µm, kapiller eşdeğer yarıçapı
    caps = pd.DataFrame({
        "label": [1, 2, 3, 4],
        "centroid_y_px": [100.0, 60.0, 140.0, 20.0],
        # 5'e kenar-kenar boşluk 1.5 µm, tam 2.0 µm, 2.5 µm; 9'a 2.5 µm, 2.0 µm, 1.5 µm; 4. hiçbirine yakın değil
        "centroid_x_px": [157.0, 158.0, 159.0, 100.0],
        "area_um2": [np.pi * r**2] * 4,
    })
    got = capillary_cell_contacts(lab, caps, 2.0, PX, tile_px=64)
    assert [sorted(c.tolist()) for c in got] == [[5], [5, 9], [9], []]


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory):
    """Enine + boyuna bölgeli kesit: ROI zarfına şekli bozuk (boyuna) profiller de girer."""
    s = generate_wga_ib4_section(SectionParams(height_px=640, width_px=640, longitudinal_fraction=0.35, seed=4))
    return s, _analyze(s.image, tmp_path_factory.mktemp("mixed"))


@pytest.mark.slow
def test_ratio_denominator_counts_only_shape_filtered_cells(mixed) -> None:
    s, res = mixed
    cells, summ = res.tables["cells"], res.section_summary
    assert (cells.in_roi & cells.shape_rejected).sum() >= 5  # sınama anlamlı: ROI'de bozuk profil var
    assert not (cells.in_ratio & cells.shape_rejected).any()
    assert summ["n_cm_in_roi"] == int(cells.in_ratio.sum())
    # yalnız şekil yüzünden atılanlar dışarıda; büyük alanlı (hipertrofik) profiller paydada kalır
    kept_out = cells.in_roi & ~cells.in_ratio & ~cells.truncated & (cells.area_um2 >= 100.0)
    assert cells.loc[kept_out, "shape_rejected"].all()


@pytest.mark.slow
def test_ratio_numerator_is_capillary_shares_of_ratio_cells(mixed) -> None:
    """Kapiller 2 µm içindeki k profile eşit paylaşılır; paya yalnız oran hücrelerine düşen pay girer."""
    _, res = mixed
    cells, caps, summ = res.tables["cells"], res.tables["capillaries"], res.section_summary
    counted = caps[caps.counted]
    assert (counted.ratio_share.between(0, 1)).all()
    assert (counted.loc[counted.n_cm_contacts == 0, "ratio_share"] == 0).all()
    assert (caps.loc[~caps.counted, "ratio_share"] == 0).all()
    # her kapiller toplamda en fazla 1 sayılır: hücre payları kapiller paylarına eşit
    assert cells.loc[cells.in_ratio, "capillary_share"].sum() == pytest.approx(counted.ratio_share.sum())
    assert not cells.loc[~cells.in_ratio, "capillary_share"].any()
    # bozuk profillerin bitişiğindeki kapillerlerin bir kısmı paya girmez (tam pay < 1)
    assert (counted.ratio_share < 1).sum() >= 5
    assert summ["capillaries_on_ratio_cm"] == pytest.approx(counted.ratio_share.sum())
    assert summ["capillary_to_cm_ratio"] == pytest.approx(summ["capillaries_on_ratio_cm"] / summ["n_cm_in_roi"])
    assert summ["capillary_density_per_mm2"] == pytest.approx(summ["n_capillaries_in_roi"] / summ["roi_area_mm2"])


# (merkez y, x piksel, dış çap µm, endotel duvarı açık mı): kapalı halkalar ve C biçimli açık yaylar
VESSELS = [(160, 160, 16.0, False), (160, 480, 16.0, True), (480, 160, 24.0, True), (320, 320, 30.0, False),
           (480, 480, 20.0, True)]


def _paint_vessels(image: np.ndarray) -> np.ndarray:
    """Bilinen yerlere arteriyol/venül çizer: IB4 endotel halkası (2 µm), karanlık lümen, WGA adventisya."""
    img = image.copy()
    yy, xx = np.mgrid[0:img.shape[1], 0:img.shape[2]]
    for cy, cx, d, gap in VESSELS:
        r = np.hypot(yy - cy, xx - cx) * PX
        body, wall = r <= d / 2, (r > d / 2) & (r <= d / 2 + 1.0)
        endo = body & (r > d / 2 - 2.0)
        if gap:
            endo &= np.abs(np.arctan2(yy - cy, xx - cx)) > 0.6  # ~70 derecelik açıklık
        img[0][body], img[0][wall] = 300, 9000
        img[1][body | wall] = 250
        img[1][endo] = 6000
    return img


@pytest.fixture(scope="module")
def vessels(tmp_path_factory: pytest.TempPathFactory):
    s = generate_wga_ib4_section(SectionParams(height_px=640, width_px=640, longitudinal_fraction=0.0,
                                               include_vessel=False, seed=4))
    return s, _analyze(_paint_vessels(s.image), tmp_path_factory.mktemp("vessels"))


@pytest.mark.slow
def test_large_vessel_is_not_cut_into_capillaries(vessels) -> None:
    """Q-VAT ayrımı: çapı 14 µm'yi aşan damarın (açık yay dahil) hiçbir parçası kapiller olarak çıkmaz."""
    _, res = vessels
    caps = res.tables["capillaries"]
    for cy, cx, d, _gap in VESSELS:
        inside = np.hypot(caps.centroid_y_px - cy, caps.centroid_x_px - cx) * PX <= d / 2 + 1.0
        assert not inside.any(), (d, _gap)  # damar içinde hiçbir kapiller adayı (sayılan ya da atılan) yok


@pytest.mark.slow
def test_known_capillary_count_next_to_large_vessels(vessels) -> None:
    """Bilinen kapiller merkezleri (fikstür): damarlar varken her biri bir kez bulunur, fazlası yok.

    Değerlendirme bölgesi: kenardan 20 µm içeri ve boyanan damarların 3.5 µm dışı (orada kapiller silindi)."""
    s, res = vessels
    caps, edge = res.tables["capillaries"], s.image.shape[1] * PX

    def zone(yx: np.ndarray) -> np.ndarray:
        ok = (yx.min(1) >= 20) & (yx.max(1) <= edge - 20)
        for cy, cx, d, _ in VESSELS:
            ok &= np.hypot(yx[:, 0] - cy * PX, yx[:, 1] - cx * PX) > d / 2 + 3.5
        return ok

    gt = s.capillaries_um[zone(s.capillaries_um)]
    for col in ("kept", "counted"):
        det = caps.loc[caps[col], ["centroid_y_um", "centroid_x_um"]].to_numpy()
        det = det[zone(det)]
        dm = cdist(gt, det)
        r, c = linear_sum_assignment(dm)
        tp = int((dm[r, c] <= 2.5).sum())
        assert tp == len(det), col  # sayılan her kapiller gerçek bir kapillere 2.5 µm içinde eşleşir
        if col == "kept":
            assert len(gt) >= 250 and tp == len(gt)  # dedektör bilinen sayıyı tam bulur
