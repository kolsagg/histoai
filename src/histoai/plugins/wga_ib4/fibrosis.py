"""Extracellular WGA (interstitial / perivascular ECM) and nucleus gating, tile by tile.

Both need the cardiomyocyte label image, so they share one tiled pass after segmentation:

* ECM pixel = smoothed WGA > threshold, outside accepted myocyte interiors, outside a
  sarcolemmal ring around every segmented myocyte profile, inside the tissue mask;
* for each DAPI nucleus, the myocyte whose *eroded* mask contains the nucleus centre.

Peak memory is one tile (with a small halo) plus low-resolution masks.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import dask.array as da
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import disk

from histoai.core.tiling import Tile, TileGrid
from histoai.plugins.wga_ib4.params import WgaFibrosisParams
from histoai.plugins.wga_ib4.segment import _drop_small, _midpoint_on, _smooth


def ecm_threshold(calib: list[np.ndarray], wga_index: int, px: float, p: WgaFibrosisParams) -> float:
    """'auto' = half-maximum WGA membrane edge on the calibration tiles (as the classical
    segmenter computes it), times ``threshold_scale``."""
    if p.threshold != "auto":
        return float(p.threshold) * p.threshold_scale
    return _midpoint_on([_smooth(t[wga_index], p.smooth_sigma_um / px) for t in calib]) * p.threshold_scale


def empty_objects(cells: pd.DataFrame, dark_frac: float = 0.5) -> np.ndarray:
    """Labels of oversized, dark "cells": vessel lumen or background glass that the membrane
    watershed closed into an object. Their mean WGA is below ``dark_frac`` x the median of
    accepted myocytes; they are not tissue."""
    if not len(cells) or "wga_mean_interior" not in cells or not cells["accepted"].any():
        return np.zeros(0, np.int64)
    ref = float(cells.loc[cells["accepted"], "wga_mean_interior"].median())
    bad = cells["fail_area_large"] & (cells["wga_mean_interior"] < dark_frac * ref)
    return cells.loc[bad, "label"].to_numpy()


def tissue_mask(img: da.Array, labels, wga_index: int, threshold: float, px: float,  # noqa: ANN001
                p: WgaFibrosisParams, exclude_ids: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Low-resolution valid-myocardium mask and its subsampling factor. ``exclude_ids`` =
    segmented objects that are not tissue (see :func:`empty_objects`)."""
    h, w = img.shape[-2:]
    f = max(1, math.ceil(max(h, w) / p.max_render_px))
    pxl = px * f
    wga = _smooth(np.asarray(img[wga_index, ::f, ::f].compute()), p.smooth_sigma_um / pxl)
    lab = np.asarray(labels[::f, ::f])
    cells = lab > 0
    if exclude_ids is not None and len(exclude_ids):
        cells &= ~np.isin(lab, exclude_ids)
    m = (wga > threshold) | cells
    # lumen = large enclosed hole of the *unclosed* mask (closing would shrink it below the limit)
    hl, _ = ndi.label(ndi.binary_fill_holes(m) & ~m)
    hs = np.bincount(hl.ravel())
    lumen = (hs[hl] > p.fill_holes_um2 / pxl**2) & (hl > 0)
    r = int(round(p.tissue_closing_um / pxl))
    if r > 0:
        m = ndi.binary_closing(np.pad(m, r), disk(r))[r:-r, r:-r]
    holes = ndi.binary_fill_holes(m) & ~m
    hl, _ = ndi.label(holes)
    hs = np.bincount(hl.ravel())
    m = (m | ((hs[hl] <= p.fill_holes_um2 / pxl**2) & (hl > 0))) & ~lumen
    cl, _ = ndi.label(m)
    cs = np.bincount(cl.ravel())
    return m & (cs[cl] >= p.min_tissue_component_um2 / pxl**2), f


def _upsample(mask: np.ndarray, f: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    ry = np.clip(np.arange(y0, y1) // f, 0, mask.shape[0] - 1)
    rx = np.clip(np.arange(x0, x1) // f, 0, mask.shape[1] - 1)
    return mask[np.ix_(ry, rx)]


@dataclass
class EcmResult:
    ecm_px: int = 0
    tissue_px: int = 0
    ecm_overview: np.ndarray | None = None  # bool, at the QC overview step
    nucleus_cell: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint32))


class WgaEcm:
    """Computes the ECM mask for any window of the section (tiles, QC crop)."""

    def __init__(self, img: da.Array, labels, wga_index: int, accepted_ids: np.ndarray,  # noqa: ANN001
                 threshold: float, tissue: np.ndarray, f_tissue: int, px: float, p: WgaFibrosisParams) -> None:
        self.img, self.labels, self.c = img, labels, wga_index
        self.accepted = np.asarray(accepted_ids)
        self.threshold, self.tissue, self.f, self.px, self.p = threshold, tissue, f_tissue, px, p
        self.ring_px = p.sarcolemma_ring_um / px
        self.halo = int(math.ceil(self.ring_px + 3 * p.smooth_sigma_um / px + math.sqrt(p.min_blob_um2) / px)) + 2

    def window(self, y0: int, y1: int, x0: int, x1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(ecm, tissue, labels) for the window [y0:y1, x0:x1] (read with the caller's halo)."""
        wga = _smooth(np.asarray(self.img[self.c, y0:y1, x0:x1].compute()), self.p.smooth_sigma_um / self.px)
        lab = np.asarray(self.labels[y0:y1, x0:x1])
        tis = _upsample(self.tissue, self.f, y0, y1, x0, x1)
        cells = lab > 0
        ring = ~cells & (ndi.distance_transform_edt(~cells) <= self.ring_px) if cells.any() else np.zeros_like(cells)
        ecm = (wga > self.threshold) & ~np.isin(lab, self.accepted) & ~ring & tis
        ecm = _drop_small(ecm, int(math.ceil(self.p.min_blob_um2 / self.px**2)))
        return ecm, tis, lab


def pass_grid(shape_yx: tuple[int, int], tile_px: int, ecm: WgaEcm | None, gate_erosion_px: int) -> TileGrid:
    """Tile grid whose halo covers the ECM filters and the nucleus-gating erosion."""
    return TileGrid(shape_yx, tile_px, max(ecm.halo if ecm else 0, gate_erosion_px + 1))


def ecm_and_gating_pass(ecm: WgaEcm | None, labels, grid: TileGrid, *,  # noqa: ANN001
                        nuclei: pd.DataFrame | None = None, gate_erosion_px: int = 0,
                        overview_step: int = 1,
                        on_tile: Callable[[Tile, int, bool], None] | None = None) -> EcmResult:
    """One tiled pass: ECM/tissue pixel counts (+ a QC overview of the ECM mask) when ``ecm``
    is given, and the eroded-mask myocyte label at every nucleus centre when ``nuclei`` is."""
    h, w = grid.shape_yx
    er_px = gate_erosion_px
    res = EcmResult()
    if ecm is not None:
        res.ecm_overview = np.zeros((math.ceil(h / overview_step), math.ceil(w / overview_step)), bool)
    ny = nx = None
    if nuclei is not None:
        res.nucleus_cell = np.zeros(len(nuclei), np.uint32)
        ny = nuclei["centroid_y_px"].to_numpy()
        nx = nuclei["centroid_x_px"].to_numpy()
    fp = disk(er_px) if er_px > 0 else None
    for tile in grid:
        ry0, ry1, rx0, rx1 = tile.read
        cy0, cy1, cx0, cx1 = tile.core
        core = (slice(cy0 - ry0, cy1 - ry0), slice(cx0 - rx0, cx1 - rx0))
        lab = None
        empty = True
        if ecm is not None:
            e, tis, lab = ecm.window(ry0, ry1, rx0, rx1)
            e, tis = e[core], tis[core]
            res.ecm_px += int(e.sum())
            res.tissue_px += int(tis.sum())
            empty = not bool(tis.any())
            if e.any():
                s = overview_step
                oy, ox = (-cy0) % s, (-cx0) % s
                sub = (ndi.maximum_filter(e, size=s) if s > 1 else e)[oy::s, ox::s]
                gy, gx = (cy0 + oy) // s, (cx0 + ox) // s
                res.ecm_overview[gy:gy + sub.shape[0], gx:gx + sub.shape[1]] |= sub  # type: ignore[index]
        if ny is not None:
            sel = np.flatnonzero((ny >= cy0) & (ny < cy1) & (nx >= cx0) & (nx < cx1))
            if len(sel):
                if lab is None:
                    lab = np.asarray(labels[ry0:ry1, rx0:rx1])
                if fp is not None:
                    same = ndi.minimum_filter(lab, footprint=fp) == ndi.maximum_filter(lab, footprint=fp)
                    er = np.where(same, lab, 0)
                else:
                    er = lab
                yi = np.clip(np.round(ny[sel]).astype(int) - ry0, 0, er.shape[0] - 1)
                xi = np.clip(np.round(nx[sel]).astype(int) - rx0, 0, er.shape[1] - 1)
                res.nucleus_cell[sel] = er[yi, xi]
            if ecm is None:
                empty = len(sel) == 0
        if on_tile:
            on_tile(tile, 0, empty)
    return res
