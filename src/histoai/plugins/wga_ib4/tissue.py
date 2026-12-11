"""Doku maskesi (F3) ve doku içeren kalibrasyon karoları (F2).

Doku = yumuşatılmış WGA > ``glass_frac`` x hücre içi düzey. Hücre içi düzey, membranlara
``BAND_UM`` uzaklıktaki piksellerin medyanıdır: boş cam membrandan uzak olduğu için bu
ölçüme girmez, cam ne kadar büyük olursa olsun eşik dokudan gelir. Hücre içi camdan
parlak değilse eşik camın altına düşer ve maske hiçbir şeyi dışarıda bırakmaz (eski davranış).
"""

from __future__ import annotations

import math

import dask.array as da
import numpy as np
from scipy import ndimage as ndi

from histoai.core.tiling import Tile, TileGrid
from histoai.plugins.wga_ib4.params import TissueMaskParams
from histoai.plugins.wga_ib4.segment import _otsu_on, _smooth

BAND_UM = (1.0, 4.0)  # hücre içi düzeyin ölçüldüğü, membrana uzaklık aralığı


def section_tissue(img: da.Array, wga_index: int, px: float, sigma_um: float,
                   p: TissueMaskParams) -> tuple[float | None, np.ndarray, int]:
    """(doku eşiği ya da None, düşük çözünürlüklü doku maskesi, alt örnekleme çarpanı)."""
    h, w = img.shape[-2:]
    f = max(1, math.ceil(max(h, w) / p.max_render_px))
    if not p.enabled:
        return None, np.ones((math.ceil(h / f), math.ceil(w / f)), bool), f
    pxl = px * f
    s = _smooth(np.asarray(img[wga_index, ::f, ::f].compute()), sigma_um / pxl)
    t = float(p.threshold) if p.threshold != "auto" else _auto_threshold(s, pxl, p.glass_frac)
    return t, (s > t) if t is not None else np.ones(s.shape, bool), f


def _auto_threshold(s: np.ndarray, pxl: float, glass_frac: float) -> float | None:
    membrane = s > _otsu_on([s])
    if not membrane.any() or membrane.all():
        return None
    dist = ndi.distance_transform_edt(~membrane) * pxl
    band = (dist > BAND_UM[0]) & (dist <= BAND_UM[1])
    return glass_frac * float(np.median(s[band])) if band.any() else None


def calibration_tiles(grid: TileGrid, n: int, ok: np.ndarray, f: int, min_frac: float) -> list[Tile]:
    """Eşik kalibrasyonu için karolar: okuma penceresinin en az ``min_frac``'ı ``ok`` (doku,
    kapıdan geçmiş) olanlar. Örneklem zaten uygunsa eskisiyle aynı karolar; uygun karo yoksa
    en çok doku içerenler."""
    def frac(t: Tile) -> float:
        y0, y1, x0, x1 = t.read
        return float(ok[y0 // f: -(-y1 // f), x0 // f: -(-x1 // f)].mean())

    fr = {t.index: frac(t) for t in grid}
    picked = [t for t in grid.sample(n) if fr[t.index] >= min_frac]
    rest = sorted((t for t in grid if t not in picked), key=lambda t: -fr[t.index])
    picked += [t for t in rest if fr[t.index] >= min_frac][: n - len(picked)]
    return picked or rest[:n]


def tissue_pixels(wga_smoothed: np.ndarray, threshold: float, fill_holes_px: float) -> np.ndarray:
    """Karo düzeyinde doku maskesi; ``fill_holes_px``'ten küçük delikler (WGA'da koyu
    çekirdek) doku sayılır, hücre bölünmesin."""
    tis = wga_smoothed > threshold
    hl, _ = ndi.label(ndi.binary_fill_holes(tis) & ~tis)
    return tis | ((np.bincount(hl.ravel())[hl] < fill_holes_px) & (hl > 0))


def drop_outside_tissue(lab: np.ndarray, tissue: np.ndarray, min_frac: float) -> np.ndarray:
    """Pikselinin en az ``min_frac``'ı dokuda olmayan nesneleri siler (cam, boşluk, yırtık)."""
    if lab.max() == 0:
        return lab
    n = np.bincount(lab.ravel())
    inside = np.bincount(lab.ravel(), weights=tissue.ravel(), minlength=len(n))
    bad = inside < min_frac * n
    bad[0] = False
    return np.where(bad[lab], 0, lab).astype(lab.dtype)
