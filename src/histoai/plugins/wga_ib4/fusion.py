"""Post-hoc spatial fusion of the three single-channel label images.

The WGA (``cm_labels``), IB4 (``cap_labels``) and DAPI (``dapi_labels``) segmentations are
computed independently (:mod:`histoai.plugins.wga_ib4.segment`) and only combined here, by
geometry:

* ``cm_interior`` = accepted cardiomyocyte masks eroded by ``fusion.cm_interior_erosion_um``
  (1.5 µm). An IB4 object whose centroid lies inside ``cm_interior`` cannot be a capillary
  (capillaries sit in the interstitium between myocytes): it is discarded
  (``reject_reason = "inside_cardiomyocyte"``).
* each DAPI nucleus is matched against both label images: a nucleus within
  ``fusion.nucleus_capillary_match_um`` of a kept capillary centre is an endothelial nucleus;
  only the remaining nuclei can be cardiomyocyte nuclei, so ``require_dapi_nucleus`` checks
  cardiomyocyte nuclei only.

Erosion by a disk of radius r at a point == "every label pixel within r of the point has the
same, non-zero label", which is what :func:`eroded_label_lookup` evaluates tile by tile, so
peak memory is one label tile.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import disk

from histoai.core.tiling import TileGrid


def eroded_label_lookup(labels, ys: np.ndarray, xs: np.ndarray, erosion_px: int,  # noqa: ANN001
                        tile_px: int = 2048) -> np.ndarray:
    """Label of the disk-eroded label image at every (y, x) point (0 = outside any eroded
    object). ``labels`` is any 2-D array-like (zarr / numpy); only tiles holding points are read."""
    ys, xs = np.asarray(ys, float), np.asarray(xs, float)
    out = np.zeros(len(ys), np.uint32)
    if not len(ys):
        return out
    h, w = labels.shape
    yi = np.clip(np.round(ys).astype(int), 0, h - 1)
    xi = np.clip(np.round(xs).astype(int), 0, w - 1)
    fp = disk(erosion_px) if erosion_px > 0 else None
    for tile in TileGrid((h, w), tile_px, erosion_px + 1):
        cy0, cy1, cx0, cx1 = tile.core
        sel = np.flatnonzero((yi >= cy0) & (yi < cy1) & (xi >= cx0) & (xi < cx1))
        if not len(sel):
            continue
        ry0, ry1, rx0, rx1 = tile.read
        lab = np.asarray(labels[ry0:ry1, rx0:rx1])
        if fp is not None:
            same = ndi.minimum_filter(lab, footprint=fp) == ndi.maximum_filter(lab, footprint=fp)
            lab = np.where(same, lab, 0)
        out[sel] = lab[yi[sel] - ry0, xi[sel] - rx0]
    return out


def capillaries_in_cm_interior(cm_labels, caps: pd.DataFrame, accepted_ids: np.ndarray,  # noqa: ANN001
                               erosion_um: float, px: float, tile_px: int = 2048) -> np.ndarray:
    """Boolean per capillary: centroid inside ``cm_interior`` (accepted myocytes eroded by
    ``erosion_um``)."""
    if not len(caps) or not len(accepted_ids):
        return np.zeros(len(caps), bool)
    lab = eroded_label_lookup(cm_labels, caps["centroid_y_px"].to_numpy(), caps["centroid_x_px"].to_numpy(),
                              int(round(erosion_um / px)), tile_px)
    return np.isin(lab, accepted_ids) & (lab > 0)


def capillary_cell_contacts(cm_labels, caps: pd.DataFrame, max_gap_um: float, px: float,  # noqa: ANN001
                            tile_px: int = 2048) -> list[np.ndarray]:
    """Her kapiller için kenarı ``max_gap_um`` içinde kalan hücre profillerinin etiketleri.

    HeartJ kuralı: kapiller bir hücreye ancak kenar-kenar boşluk en fazla ``max_gap_um`` ise
    aittir. Boşluk = merkezden hücre pikseline uzaklık - eşdeğer yarıçap (``area_um2``).
    Bir karo tek seferde okunur; her kapiller için yalnız merkez çevresindeki pencere taranır."""
    n = len(caps)
    out = [np.zeros(0, np.int64)] * n
    if not n:
        return out
    h, w = cm_labels.shape
    ys, xs = caps["centroid_y_px"].to_numpy(), caps["centroid_x_px"].to_numpy()
    yi, xi = np.clip(np.round(ys).astype(int), 0, h - 1), np.clip(np.round(xs).astype(int), 0, w - 1)
    r_um = np.sqrt(caps["area_um2"].to_numpy(float) / math.pi)
    halo = int(math.ceil((max_gap_um + float(r_um.max())) / px)) + 2
    for tile in TileGrid((h, w), tile_px, halo):
        cy0, cy1, cx0, cx1 = tile.core
        sel = np.flatnonzero((yi >= cy0) & (yi < cy1) & (xi >= cx0) & (xi < cx1))
        if not len(sel):
            continue
        ry0, ry1, rx0, rx1 = tile.read
        lab = np.asarray(cm_labels[ry0:ry1, rx0:rx1])
        for i in sel:
            reach = (max_gap_um + r_um[i]) / px  # merkezden piksel cinsinden en uzak temas
            k = int(math.ceil(reach))
            y, x = yi[i] - ry0, xi[i] - rx0
            y0, x0 = max(y - k, 0), max(x - k, 0)
            win = lab[y0:y + k + 1, x0:x + k + 1]
            gy, gx = np.ogrid[y0 - y:y0 - y + win.shape[0], x0 - x:x0 - x + win.shape[1]]
            near = (win > 0) & (gy * gy + gx * gx <= reach * reach + 1e-9)
            out[i] = np.unique(win[near]).astype(np.int64)
    return out


def match_nuclei_to_capillaries(nuclei: pd.DataFrame, caps: pd.DataFrame, max_dist_um: float,
                                px: float) -> tuple[np.ndarray, np.ndarray]:
    """(capillary label or 0, distance in µm or NaN) of the nearest kept capillary centre
    within ``max_dist_um`` of each nucleus centre."""
    n = len(nuclei)
    if not n or not len(caps):
        return np.zeros(n, np.int64), np.full(n, np.nan)
    tree = cKDTree(caps[["centroid_y_px", "centroid_x_px"]].to_numpy())
    d, j = tree.query(nuclei[["centroid_y_px", "centroid_x_px"]].to_numpy(), k=1,
                      distance_upper_bound=max_dist_um / px)
    hit = np.isfinite(d)
    lab = np.zeros(n, np.int64)
    lab[hit] = caps["label"].to_numpy()[j[hit]]
    return lab, np.where(hit, d * px, np.nan)


def default_match_um(capillary_diameter_um: float) -> float:
    """Capillary radius + 1.5 µm: an endothelial nucleus hugs the capillary lumen."""
    return capillary_diameter_um / 2 + 1.5


def equivalent_radius_px(area_um2: np.ndarray, px: float) -> np.ndarray:
    return np.sqrt(np.asarray(area_um2, float) / math.pi) / px
