"""Tile-level single-channel segmenters (cardiomyocytes, capillaries, nuclei) and their
measurements.

Decoupled design: each segmenter reads exactly one grayscale channel
(``segment_channel(ch)`` takes a 2-D array; ``__call__(data)`` only selects that channel from
the (C, Y, X) tile for :func:`histoai.core.tiling.run_tiled`). WGA -> ``cm_labels``,
IB4 -> ``cap_labels``, DAPI -> ``dapi_labels``; no channel ever sees another channel's pixels,
so bleed-through cannot leak between them. The three label images are fused afterwards,
geometrically (:mod:`histoai.plugins.wga_ib4.fusion`).

Thresholds are computed once per section from calibration tiles (``calibrate``) and then
applied identically to every tile, so tiling cannot change the result.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops, regionprops_table
from skimage.morphology import disk, h_maxima, skeletonize, white_tophat
from skimage.segmentation import watershed

from histoai.plugins.base import PluginError
from histoai.plugins.wga_ib4.params import (
    CapillaryParams,
    DapiParams,
    WgaSegmentationParams,
)


class TileSegmenter(Protocol):
    def calibrate(self, tiles: list[np.ndarray]) -> None: ...
    def __call__(self, data: np.ndarray) -> np.ndarray: ...
    def describe(self) -> dict[str, Any]: ...


# ----------------------------------------------------------------------------- geometry
def _circle2(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    c = (a + b) / 2
    return c, float(np.hypot(*(a - c)))


def _circle3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float]:
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-12:  # collinear: the widest pair
        return max((_circle2(a, b), _circle2(a, c), _circle2(b, c)), key=lambda t: t[1])
    aa, bb, cc = a @ a, b @ b, c @ c
    ux = (aa * (b[1] - c[1]) + bb * (c[1] - a[1]) + cc * (a[1] - b[1])) / d
    uy = (aa * (c[0] - b[0]) + bb * (a[0] - c[0]) + cc * (b[0] - a[0])) / d
    centre = np.array([ux, uy])
    return centre, float(np.hypot(*(a - centre)))


def min_enclosing_circle(points: np.ndarray, seed: int = 0) -> tuple[np.ndarray, float]:
    """Smallest circle containing all (N, 2) points (Welzl, randomised incremental, O(N))."""
    pts = np.asarray(points, np.float64)
    pts = pts[np.random.default_rng(seed).permutation(len(pts))]
    c, r = pts[0], 0.0
    eps = 1e-9
    for i in range(1, len(pts)):
        if np.hypot(*(pts[i] - c)) <= r + eps:
            continue
        c, r = pts[i], 0.0
        for j in range(i):
            if np.hypot(*(pts[j] - c)) <= r + eps:
                continue
            c, r = _circle2(pts[i], pts[j])
            for k in range(j):
                if np.hypot(*(pts[k] - c)) > r + eps:
                    c, r = _circle3(pts[i], pts[j], pts[k])
    return c, r


_CORNERS = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])


def enclosing_circle_fill(coords: np.ndarray) -> float:
    """Pixel area / area of the minimum circle enclosing the pixel squares (1 = disk,
    ~0.83 regular hexagon, 0.64 square, 0.5 ellipse with minor/major 0.5)."""
    corners = (coords[:, None, :] + _CORNERS[None]).reshape(-1, 2)
    try:
        hull = corners[ConvexHull(corners).vertices]
    except QhullError:
        hull = corners
    _, r = min_enclosing_circle(hull)
    return float(len(coords) / (math.pi * r * r)) if r > 0 else 0.0


def min_feret_px(coords: np.ndarray) -> float:
    """En dar çap (MinFeret, piksel): piksel karelerinin dışbükey zarfının en küçük genişliği;
    kesit açısından etkilenmez. Zarf kenarlarına dik genişlikler arasındaki en küçüğü."""
    corners = (coords[:, None, :] + _CORNERS[None]).reshape(-1, 2)
    try:
        h = corners[ConvexHull(corners).vertices]
    except QhullError:
        return 0.0
    e = np.roll(h, -1, axis=0) - h
    n = np.stack([-e[:, 1], e[:, 0]], axis=1) / np.linalg.norm(e, axis=1, keepdims=True)
    proj = h @ n.T
    return float((proj.max(axis=0) - proj.min(axis=0)).min())


# Eskiden piksel olarak yazılmış sabitler (0,5 µm/px'te 1 px ve 3 px) mikrometre cinsinden
OPEN_RADIUS_UM = 0.5
MIN_SPECK_UM2 = 0.75


def _um_to_px(um: float, px: float) -> int:
    return max(1, int(round(um / px)))


def _speck_px(px: float) -> int:
    return max(1, int(round(MIN_SPECK_UM2 / px**2)))


def _smooth(img: np.ndarray, sigma_px: float) -> np.ndarray:
    img = img.astype(np.float32)
    return ndi.gaussian_filter(img, sigma_px) if sigma_px > 0 else img


def _sample(samples: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([s.ravel()[:: max(1, s.size // 2_000_000)] for s in samples])


def _otsu_on(samples: list[np.ndarray]) -> float:
    return float(threshold_otsu(_sample(samples)))


def _membrane_otsu(samples: list[np.ndarray], min_frac: float = 0.05) -> float:
    """Otsu on the membrane channel, robust to a few very bright structures. In a small field a
    thick arteriole ECM ring or debris can be the brightest class on its own, and plain Otsu then
    separates "vessel" from "everything else" (<5% of pixels above it). Membranes cover ~10-30%
    of a section, so in that case Otsu is re-run on the pixels below the first threshold."""
    v = _sample(samples)
    t = float(threshold_otsu(v))
    for _ in range(2):
        if (v > t).mean() >= min_frac:
            break
        t = float(threshold_otsu(v[v <= t]))
    return t


def _midpoint_on(samples: list[np.ndarray]) -> float:
    """Half-maximum edge of a blurred membrane: half-way between the interior level (median
    below Otsu) and the membrane crest (median intensity on the skeleton of the above-Otsu
    mask). Skeleton pixels sample the crest of every membrane equally, so neither blurred
    edge pixels nor thick bright structures (vessel walls) bias the threshold."""
    t = _membrane_otsu(samples)
    interior, crest = [], []
    for sm in samples:
        m = sm > t
        interior.append(sm[~m][:: max(1, (~m).sum() // 500_000)])
        crest.append(sm[skeletonize(m)])
    return float((np.median(np.concatenate(interior)) + np.median(np.concatenate(crest))) / 2)


def _drop_small(arr: np.ndarray, min_px: int) -> np.ndarray:
    """Remove objects with fewer than ``min_px`` pixels (labels or boolean mask)."""
    if min_px <= 1:
        return arr
    lab = arr if arr.dtype != bool else ndi.label(arr)[0]
    sizes = np.bincount(lab.ravel())
    small = sizes < min_px
    small[0] = False
    out = arr.copy()
    out[small[lab]] = 0 if arr.dtype != bool else False
    return out


def _merge_close(lab: np.ndarray, min_distance_px: float) -> np.ndarray:
    """Merge objects whose centroids are closer than ``min_distance_px`` (union-find), so a
    capillary split into 2-3 pieces (oblique cut, ring arcs) is one object."""
    if min_distance_px <= 0 or lab.max() < 2:
        return lab
    from scipy.spatial import cKDTree

    t = regionprops_table(lab, properties=("label", "centroid"))
    ids = t["label"]
    pairs = cKDTree(np.c_[t["centroid-0"], t["centroid-1"]]).query_pairs(min_distance_px)
    if not pairs:
        return lab
    parent = np.arange(len(ids))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    lut = np.zeros(int(lab.max()) + 1, lab.dtype)
    lut[ids] = ids[[find(i) for i in range(len(ids))]]
    return lut[lab]


def _split_blobs(mask: np.ndarray, min_distance_px: int) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return lab
    dist = ndi.distance_transform_edt(mask)
    peaks = peak_local_max(dist, min_distance=max(1, min_distance_px), labels=lab,
                           exclude_border=False)
    markers = np.zeros_like(lab)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # blobs without a peak (tiny/flat) keep one marker so they are not lost
    missing = np.setdiff1d(np.unique(lab[mask]), np.unique(lab[markers > 0]))
    if len(missing):
        com = ndi.center_of_mass(mask, lab, missing)
        for j, (y, x) in enumerate(com, start=len(peaks) + 1):
            markers[int(round(y)), int(round(x))] = j
    return watershed(-dist, markers, mask=mask)


# ----------------------------------------------------------------------------- cardiomyocytes
class ClassicalCardiomyocyteSegmenter:
    """WGA membranes -> interiors -> distance-transform watershed with h-maxima seeds.

    h-maxima (instead of local peaks) keeps one seed per long, flat-ridged longitudinal
    myocyte, so those are not chopped into round fragments that would pass the shape filter.
    """

    def __init__(self, p: WgaSegmentationParams, pixel_um: float, wga_index: int) -> None:
        self.p, self.px, self.c = p, pixel_um, wga_index
        self.threshold: float | None = (
            None if p.membrane_threshold in ("otsu", "midpoint") else float(p.membrane_threshold))
        # yumuşatılmış WGA -> doku maskesi (eklenti verir); dışındaki pikseller hücre olamaz (F3)
        self.tissue_fn: Callable[[np.ndarray], np.ndarray] | None = None

    def _sm(self, wga: np.ndarray) -> np.ndarray:
        return _smooth(wga, self.p.smooth_sigma_um / self.px)

    def calibrate(self, tiles: list[np.ndarray]) -> None:
        if self.p.membrane_threshold in ("otsu", "midpoint"):
            fn = _otsu_on if self.p.membrane_threshold == "otsu" else _midpoint_on
            self.threshold = fn([self._sm(t[self.c]) for t in tiles]) * self.p.threshold_scale

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return self.segment_channel(data[self.c])

    def segment_channel(self, wga: np.ndarray) -> np.ndarray:
        """WGA channel alone (2-D grayscale) -> ``cm_labels``."""
        if self.threshold is None:
            raise RuntimeError("calibrate() first")
        sm = self._sm(wga)
        membrane = sm > self.threshold
        # isolated bright specks (noise, puncta) inside a cell would carve a hole into the
        # distance map and split the cell; the membrane network itself is large and connected
        membrane = _drop_small(membrane, int(math.ceil(self.p.speck_um2 / self.px**2)))
        interior = ndi.binary_opening(~membrane, disk(_um_to_px(OPEN_RADIUS_UM, self.px)))
        tissue = self.tissue_fn(sm) if self.tissue_fn is not None else None
        if tissue is not None:
            interior &= tissue
        dist = ndi.distance_transform_edt(interior)
        # 8-connected: distance ridges of oblique cells are only diagonally connected; a
        # 4-connected labelling would turn one ridge into many seeds and slice the cell.
        eight = np.ones((3, 3), bool)
        # h_maxima can return several single-pixel maxima of equal height a few px apart on
        # one peak; dilating before labelling merges them into one seed.
        hmax = h_maxima(dist, self.p.h_maxima_um / self.px, footprint=eight)
        hmax = ndi.binary_dilation(hmax, disk(max(1, int(round(1.0 / self.px))))) & interior
        seeds, _ = ndi.label(hmax, structure=eight)
        lab = watershed(-dist, seeds, mask=interior)
        if tissue is not None:
            # membransız doğrudan cama/yırtığa değen hücre kesilmiş profildir (görüntü kenarı gibi)
            cut = np.unique(lab[ndi.binary_dilation(~tissue, eight)])
            lab = np.where(np.isin(lab, cut[cut > 0]), 0, lab)
        min_px = int(self.p.min_object_um2 / self.px**2)
        return _drop_small(lab, min_px)

    def describe(self) -> dict[str, Any]:
        return {"backend": "classical", "membrane_threshold": self.threshold}


class CellposeCardiomyocyteSegmenter:
    """Cellpose on the WGA channel. ``cellpose_model`` is a built-in name (UNVERIFIED on real
    WGA: pretrained models expect cytoplasm), a registry reference such as
    ``wga_ib4/heart/v002`` (fine-tuned with ``histoai hitl train``) or a weights file."""

    def __init__(self, p: WgaSegmentationParams, pixel_um: float, wga_index: int,
                 device: str) -> None:
        from histoai.hitl import cellpose_backend as cb

        self.p, self.px, self.c, self.device = p, pixel_um, wga_index, device
        try:
            self.resolved = cb.resolve_model(p.cellpose_model or cb.FALLBACK_MODEL)
            self.model = cb.load_model(self.resolved, device)
        except cb.CellposeUnavailable as e:
            raise PluginError(str(e)) from e
        # a fine-tuned model is used at the diameter it was trained for
        self.diameter_um = float(self.resolved.info.get("diameter_um") or p.cellpose_diameter_um)

    def calibrate(self, tiles: list[np.ndarray]) -> None:
        return None

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return self.segment_channel(data[self.c])

    def segment_channel(self, wga: np.ndarray) -> np.ndarray:
        """WGA channel alone (2-D grayscale) -> ``cm_labels``."""
        from histoai.hitl import cellpose_backend as cb

        return cb.predict(self.model, wga, diameter_px=self.diameter_um / self.px,
                          flow_threshold=self.p.cellpose_flow_threshold,
                          cellprob_threshold=self.p.cellpose_cellprob_threshold)

    def describe(self) -> dict[str, Any]:
        return {"backend": "cellpose", "device": self.device, "diameter_um": self.diameter_um,
                **self.resolved.describe()}


def measure_cells(pixel_um: float, wga_index: int, pixel_y_um: float | None = None):  # noqa: ANN201
    """Alan x*y piksel boyutuyla, uzunluklar x ile (eşyönsüz piksellerde yaklaşık) hesaplanır."""
    area_px_um2 = pixel_um * (pixel_y_um or pixel_um)

    def _measure(lab: np.ndarray, data: np.ndarray, kept: np.ndarray) -> pd.DataFrame:
        t = pd.DataFrame(regionprops_table(
            lab, intensity_image=data[wga_index],
            properties=("label", "area", "perimeter_crofton", "axis_major_length",
                        "axis_minor_length", "solidity", "eccentricity", "orientation",
                        "intensity_mean"),
        ))
        t = t[t["label"].isin(kept)]
        regs = [r for r in regionprops(lab) if r.label in set(t["label"])]
        fill = {r.label: enclosing_circle_fill(r.coords) for r in regs}
        feret = {r.label: min_feret_px(r.coords) * pixel_um for r in regs}
        area = t["area"] * area_px_um2
        perim = t["perimeter_crofton"].clip(lower=1e-6) * pixel_um
        return pd.DataFrame({
            "label": t["label"],
            "area_um2": area,
            "perimeter_um": perim,
            "circularity": (4 * math.pi * area / perim**2).clip(upper=1.0),
            "major_axis_um": t["axis_major_length"] * pixel_um,
            "minor_axis_um": t["axis_minor_length"] * pixel_um,
            "min_feret_um": t["label"].map(feret).astype(float),
            "aspect_ratio": t["axis_major_length"] / t["axis_minor_length"].clip(lower=1e-6),
            "axis_ratio": t["axis_minor_length"] / t["axis_major_length"].clip(lower=1e-6),
            "solidity": t["solidity"],
            "enclosing_circle_fill": t["label"].map(fill).astype(float),
            "eccentricity": t["eccentricity"],
            "orientation_rad": t["orientation"],
            "wga_mean_interior": t["intensity_mean"],
        })
    return _measure


# ----------------------------------------------------------------------------- capillaries
class BlobDetector:
    """Background-subtracted, thresholded, distance-split puncta (IB4 capillaries, DAPI nuclei)."""

    def __init__(self, channel_index: int, pixel_um: float, *, smooth_sigma_um: float,
                 threshold: str | float, threshold_scale: float, split_min_distance_um: float,
                 background_size_um: float | None, name: str,
                 max_component_aspect: float | None = None) -> None:
        self.c, self.px, self.name = channel_index, pixel_um, name
        self.sigma = smooth_sigma_um / pixel_um
        self.bg = None if background_size_um is None else max(3, int(round(background_size_um / pixel_um)))
        self.mode, self.scale = threshold, threshold_scale
        self.split = int(round(split_min_distance_um / pixel_um))
        self.threshold: float | None = None if threshold == "otsu" else float(threshold)
        self.max_component_aspect = max_component_aspect

    def _signal(self, ch: np.ndarray) -> np.ndarray:
        s = _smooth(ch, self.sigma)
        if self.bg is not None:
            s = s - ndi.grey_opening(s, size=(self.bg, self.bg))
        return s

    def calibrate(self, tiles: list[np.ndarray]) -> None:
        if self.mode == "otsu":
            self.threshold = _otsu_on([self._signal(t[self.c]) for t in tiles]) * self.scale

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return self.segment_channel(data[self.c])

    def _component_filter(self, mask: np.ndarray) -> np.ndarray:
        return mask

    def segment_channel(self, ch: np.ndarray) -> np.ndarray:
        """One channel alone (2-D grayscale) -> labels."""
        if self.threshold is None:
            raise RuntimeError("calibrate() first")
        mask = self._component_filter(
            _drop_small(self._signal(ch) > self.threshold, _speck_px(self.px)))
        if self.max_component_aspect is not None and mask.any():
            lab, _ = ndi.label(mask)
            t = regionprops_table(lab, properties=("label", "axis_major_length", "axis_minor_length"))
            aspect = t["axis_major_length"] / np.maximum(t["axis_minor_length"], 1.0)
            bad = np.zeros(lab.max() + 1, bool)
            bad[t["label"][aspect > self.max_component_aspect]] = True
            mask &= ~bad[lab]
        return _split_blobs(mask, self.split)

    def describe(self) -> dict[str, Any]:
        return {f"{self.name}_threshold": self.threshold}


class CapillaryDetector(BlobDetector):
    """IB4 channel alone -> ``cap_labels``.

    1. white top-hat with a disk of ``tophat_radius_um`` (default 6 µm): keeps bright
       structures narrower than ~12 µm (5 µm capillaries), removes diffuse background and
       the broad signal of large vessels;
    2. Otsu threshold (per section, calibration tiles) on the top-hat signal;
    3. connected components with a vessel diameter above ``max_equivalent_diameter_um``
       (14 µm, Q-VAT capillary/large-vessel separation; diameter = largest disk inscribed in the
       component's convex hull, :func:`vessel_diameter_px`, so open C-shaped arcs count with their
       lumen: arteriole/venule endothelium, which the distance split would otherwise chop into
       capillary-sized pieces) or an aspect ratio
       above ``max_component_aspect_ratio`` (longitudinal streaks) are removed;
    4. hollow-ring branch (``hollow_rings``): perfused open-lumen capillaries are bright IB4
       rings (4-13 µm outer diameter) with a dark lumen, which the solid branch misses. Local
       threshold (smoothed IB4 above its ``ring_local_window_um`` Gaussian background by
       ``ring_local_offset``) -> closing with a ``ring_closing_um`` disk (closes C-shaped
       arcs) -> ``binary_fill_holes``; a filled object is kept if
       ``ring_min/max_diameter_um`` (equivalent diameter), minor/major ≥ ``ring_min_axis_ratio``,
       rim mean (outer ``ring_rim_um`` shell) ≥ ``ring_rim_to_background`` x the local
       background (annulus just outside) and lumen mean < ``ring_lumen_to_rim`` x rim mean;
    5. solid ∪ filled rings, touching puncta split on the distance transform
       (``split_min_distance_um``), then objects whose centroids are closer than
       ``dedup_min_distance_um`` (4 µm) are merged, so one oblique capillary is counted once."""

    def __init__(self, p: CapillaryParams, channel_index: int, pixel_um: float) -> None:
        super().__init__(channel_index, pixel_um, smooth_sigma_um=p.smooth_sigma_um, threshold=p.threshold,
                         threshold_scale=p.threshold_scale, split_min_distance_um=p.split_min_distance_um,
                         background_size_um=None, name="ib4", max_component_aspect=p.max_component_aspect_ratio)
        self.p = p
        self.tophat_px = max(1, int(round(p.tophat_radius / pixel_um)))
        self._fp = disk(self.tophat_px, decomposition="sequence")
        self.max_eqd_px = p.max_equivalent_diameter_um / pixel_um
        self.n_rings_last = 0

    def segment_channel(self, ch: np.ndarray) -> np.ndarray:
        """IB4 channel alone (2-D grayscale) -> ``cap_labels`` (solid blobs + filled rings)."""
        if self.threshold is None:
            raise RuntimeError("calibrate() first")
        mask = self._component_filter(
            _drop_small(self._signal(ch) > self.threshold, _speck_px(self.px)))
        if mask.any() and self.max_component_aspect is not None:
            lab, _ = ndi.label(mask)
            t = regionprops_table(lab, properties=("label", "axis_major_length", "axis_minor_length"))
            aspect = t["axis_major_length"] / np.maximum(t["axis_minor_length"], 1.0)
            bad = np.zeros(lab.max() + 1, bool)
            bad[t["label"][aspect > self.max_component_aspect]] = True
            mask &= ~bad[lab]
        if self.p.hollow_rings:
            # a small dark hole enclosed by a solid IB4 detection is a capillary lumen
            holes = ndi.binary_fill_holes(mask) & ~mask
            if holes.any():
                # (round and small: elongated slits are interstitial cracks, not lumens)
                hl, _ = ndi.label(holes)
                t = regionprops_table(hl, properties=("label", "area", "axis_major_length", "axis_minor_length"))
                ok = ((t["area"] <= (self.p.ring_max_diameter_um / self.px) ** 2 * math.pi / 4)
                      & (t["axis_minor_length"] >= self.p.ring_min_axis_ratio * t["axis_major_length"]))
                good = np.zeros(hl.max() + 1, bool)
                good[t["label"][ok]] = True
                mask |= good[hl]
            rings = self.hollow_rings(ch)
            self.n_rings_last = int(ndi.label(rings & ~mask)[1])
            mask |= rings
        lab = _split_blobs(mask, self.split)
        return _merge_close(lab, self.p.dedup_min_distance_um / self.px)

    def hollow_rings(self, ch: np.ndarray) -> np.ndarray:
        """Filled open-lumen capillary rings (bool mask), see the class docstring."""
        p, px = self.p, self.px
        sm = _smooth(ch, self.sigma)
        bg = ndi.gaussian_filter(sm, p.ring_local_window_um / px / 2)
        m = sm > bg * (1 + p.ring_local_offset)
        r = max(1, int(round(p.ring_closing_um / px)))
        m = ndi.binary_closing(np.pad(m, r), disk(r))[r:-r, r:-r]
        filled = ndi.binary_fill_holes(m)
        lab, n = ndi.label(filled)
        out = np.zeros_like(filled)
        if n == 0:
            return out
        rim_px = max(1, int(round(p.ring_rim_um / px)))
        bg_px = rim_px + max(1, int(round(1.5 / px)))
        # 1 px tolerance on the diameter bounds: pixelised disks lose ~half a pixel at the rim
        lo = (max(p.ring_min_diameter_um / px - 1, 0)) ** 2 * math.pi / 4
        hi = (p.ring_max_diameter_um / px + 1) ** 2 * math.pi / 4
        for reg in regionprops(lab):
            if not lo <= reg.area <= hi:
                continue
            if reg.axis_minor_length / max(reg.axis_major_length, 1e-6) < p.ring_min_axis_ratio:
                continue
            y0, x0, y1, x1 = reg.bbox
            Y0, X0 = max(0, y0 - bg_px - 1), max(0, x0 - bg_px - 1)
            Y1, X1 = min(lab.shape[0], y1 + bg_px + 1), min(lab.shape[1], x1 + bg_px + 1)
            obj = lab[Y0:Y1, X0:X1] == reg.label
            win = sm[Y0:Y1, X0:X1]
            inner = ndi.binary_erosion(obj, disk(rim_px))
            if not inner.any():
                continue
            rim = obj & ~inner
            near = ndi.binary_dilation(obj, disk(_um_to_px(OPEN_RADIUS_UM, px)))
            shell = ndi.binary_dilation(obj, disk(bg_px)) & ~near & (lab[Y0:Y1, X0:X1] == 0)
            if not shell.any():
                continue
            rim_mean, lumen_mean, bg_mean = float(win[rim].mean()), float(win[inner].mean()), float(win[shell].mean())
            if rim_mean >= p.ring_rim_to_background * bg_mean and lumen_mean < p.ring_lumen_to_rim * rim_mean:
                out[Y0:Y1, X0:X1] |= obj
        return out

    def _signal(self, ch: np.ndarray) -> np.ndarray:
        return white_tophat(_smooth(ch, self.sigma), footprint=self._fp)

    def _component_filter(self, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        lab, _ = ndi.label(mask)
        bad = np.zeros(lab.max() + 1, bool)
        for reg in regionprops(lab):
            y0, x0, y1, x1 = reg.bbox
            # içe çizilen dairenin çapı en kısa kutu kenarını aşamaz: küçük bileşenlerde zarf hesaplanmaz
            if min(y1 - y0, x1 - x0) > self.max_eqd_px:
                bad[reg.label] = vessel_diameter_px(reg.image_convex) > self.max_eqd_px
        return mask & ~bad[lab]

    def describe(self) -> dict[str, Any]:
        return {"ib4_threshold": self.threshold, "ib4_tophat_radius_um": self.tophat_px * self.px,
                "ib4_hollow_rings": self.p.hollow_rings}


def vessel_diameter_px(obj: np.ndarray) -> float:
    """Q-VAT tarzı damar çapı (piksel): bileşenin dışbükey zarfına çizilen en büyük dairenin çapı.

    Q-VAT çapı, lümeni doldurulmuş damar maskesinin yerel kalınlığıdır; dışbükey zarf açık
    C biçimli endotel yaylarının lümenini de doldurur, kapiller ve yan yana kapiller zincirleri
    ise kendi genişliğinde kalır."""
    return 2.0 * float(ndi.distance_transform_edt(np.pad(obj, 1)).max())


def capillary_detector(p: CapillaryParams, index: int, pixel_um: float) -> CapillaryDetector:
    return CapillaryDetector(p, index, pixel_um)


def nucleus_detector(p: DapiParams, index: int, pixel_um: float) -> BlobDetector:
    return BlobDetector(index, pixel_um, smooth_sigma_um=p.smooth_sigma_um, threshold=p.threshold,
                        threshold_scale=p.threshold_scale,
                        split_min_distance_um=p.split_min_distance_um,
                        background_size_um=None, name="dapi")


def measure_blobs(pixel_um: float, index: int, pixel_y_um: float | None = None):  # noqa: ANN201
    def _measure(lab: np.ndarray, data: np.ndarray, kept: np.ndarray) -> pd.DataFrame:
        t = pd.DataFrame(regionprops_table(
            lab, intensity_image=data[index],
            properties=("label", "area", "axis_major_length", "axis_minor_length",
                        "intensity_mean"),
        ))
        t = t[t["label"].isin(kept)]
        img = data[index].astype(np.float32)
        centre = {}  # IB4 at the centroid / object mean: < 0.75 = open lumen (hollow ring)
        for r in regionprops(lab):
            if r.label in kept:
                cy, cx = (int(round(v)) for v in r.centroid)
                centre[r.label] = float(img[cy, cx]) / max(float(img[r.coords[:, 0], r.coords[:, 1]].mean()), 1e-6)
        return pd.DataFrame({
            "label": t["label"],
            "area_um2": t["area"] * pixel_um * (pixel_y_um or pixel_um),
            "equivalent_diameter_um": np.sqrt(4 * t["area"] / math.pi) * pixel_um,
            "centre_to_mean": t["label"].map(centre).astype(float),
            "aspect_ratio": t["axis_major_length"] / t["axis_minor_length"].clip(lower=1.0),
            "mean_intensity": t["intensity_mean"],
        })
    return _measure
