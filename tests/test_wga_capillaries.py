"""Kapiller düzeltmeleri (#14): büyük damar dışlama, 2 µm temas kuralı, şekil filtreli oran paydası,
bilinen kapiller sayısı. Yalnız kodla üretilen sentetik görüntüler."""

import numpy as np
import pandas as pd

from histoai.plugins.wga_ib4.fusion import capillary_cm_contacts

PX = 0.5


def test_capillary_belongs_to_cell_only_within_2_um() -> None:
    lab = np.zeros((200, 220), np.int32)
    lab[50:150, 50:150] = 5  # kabul edilen hücre, sağ kenar pikseli x=149
    lab[50:150, 190:220] = 9  # şekil filtresinden geçmemiş hücre
    r = 2.5  # µm, kapiller eşdeğer yarıçapı
    caps = pd.DataFrame({
        "label": [1, 2, 3, 4],
        "centroid_y_px": [100.0, 60.0, 140.0, 100.0],
        # kenar-kenar boşluk: 1.5 µm, tam 2.0 µm, 2.5 µm; 4. kapiller yalnız 9'a 1 µm uzakta
        "centroid_x_px": [157.0, 158.0, 159.0, 183.0],
        "area_um2": [np.pi * r**2] * 4,
    })
    cell, gap = capillary_cm_contacts(lab, caps, np.array([5]), 2.0, PX, tile_px=64)
    assert cell.tolist() == [5, 5, 0, 0]
    np.testing.assert_allclose(gap[:3], [1.5, 2.0, 2.5], atol=1e-6)
