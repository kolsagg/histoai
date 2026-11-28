"""Tile-level segmenters (cardiomyocytes, capillaries, nuclei) and their measurements.

Thresholds are computed once per section from calibration tiles (``calibrate``) and then
applied identically to every tile, so tiling cannot change the result.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops_table
from skimage.morphology import disk, h_maxima, skeletonize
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

    def _sm(self, data: np.ndarray) -> np.ndarray:
        return _smooth(data[self.c], self.p.smooth_sigma_um / self.px)

    def calibrate(self, tiles: list[np.ndarray]) -> None:
        if self.p.membrane_threshold in ("otsu", "midpoint"):
            fn = _otsu_on if self.p.membrane_threshold == "otsu" else _midpoint_on
            self.threshold = fn([self._sm(t) for t in tiles]) * self.p.threshold_scale

    def __call__(self, data: np.ndarray) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("calibrate() first")
        membrane = self._sm(data) > self.threshold
        # isolated bright specks (noise, puncta) inside a cell would carve a hole into the
        # distance map and split the cell; the membrane network itself is large and connected
        membrane = _drop_small(membrane, int(math.ceil(self.p.speck_um2 / self.px**2)))
        interior = ndi.binary_opening(~membrane, disk(1))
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
            self.resolved = cb.resolve_model(p.cellpose_model)
            self.model = cb.load_model(self.resolved, device)
        except cb.CellposeUnavailable as e:
            raise PluginError(str(e)) from e
        # a fine-tuned model is used at the diameter it was trained for
        self.diameter_um = float(self.resolved.info.get("diameter_um") or p.cellpose_diameter_um)

    def calibrate(self, tiles: list[np.ndarray]) -> None:
        return None

    def __call__(self, data: np.ndarray) -> np.ndarray:
        from histoai.hitl import cellpose_backend as cb

        return cb.predict(self.model, data[self.c], diameter_px=self.diameter_um / self.px,
                          flow_threshold=self.p.cellpose_flow_threshold,
                          cellprob_threshold=self.p.cellpose_cellprob_threshold)

    def describe(self) -> dict[str, Any]:
        return {"backend": "cellpose", "device": self.device, "diameter_um": self.diameter_um,
                **self.resolved.describe()}


def measure_cells(pixel_um: float, wga_index: int):  # noqa: ANN201
    def _measure(lab: np.ndarray, data: np.ndarray, kept: np.ndarray) -> pd.DataFrame:
        t = pd.DataFrame(regionprops_table(
            lab, intensity_image=data[wga_index],
            properties=("label", "area", "perimeter_crofton", "axis_major_length",
                        "axis_minor_length", "solidity", "eccentricity", "orientation",
                        "intensity_mean"),
        ))
        t = t[t["label"].isin(kept)]
        area = t["area"] * pixel_um**2
        perim = t["perimeter_crofton"].clip(lower=1e-6) * pixel_um
        return pd.DataFrame({
            "label": t["label"],
            "area_um2": area,
            "perimeter_um": perim,
            "circularity": (4 * math.pi * area / perim**2).clip(upper=1.0),
            "major_axis_um": t["axis_major_length"] * pixel_um,
            "minor_axis_um": t["axis_minor_length"] * pixel_um,
            "aspect_ratio": t["axis_major_length"] / t["axis_minor_length"].clip(lower=1e-6),
            "solidity": t["solidity"],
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

    def _signal(self, data: np.ndarray) -> np.ndarray:
        s = _smooth(data[self.c], self.sigma)
        if self.bg is not None:
            s = s - ndi.grey_opening(s, size=(self.bg, self.bg))
        return s

    def calibrate(self, tiles: list[np.ndarray]) -> None:
        if self.mode == "otsu":
            self.threshold = _otsu_on([self._signal(t) for t in tiles]) * self.scale

    def __call__(self, data: np.ndarray) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("calibrate() first")
        mask = _drop_small(self._signal(data) > self.threshold, 3)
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


def capillary_detector(p: CapillaryParams, index: int, pixel_um: float) -> BlobDetector:
    return BlobDetector(index, pixel_um, smooth_sigma_um=p.smooth_sigma_um, threshold=p.threshold,
                        threshold_scale=p.threshold_scale,
                        split_min_distance_um=p.split_min_distance_um,
                        background_size_um=p.background_size_um, name="ib4",
                        max_component_aspect=p.max_component_aspect_ratio)


def nucleus_detector(p: DapiParams, index: int, pixel_um: float) -> BlobDetector:
    return BlobDetector(index, pixel_um, smooth_sigma_um=p.smooth_sigma_um, threshold=p.threshold,
                        threshold_scale=p.threshold_scale,
                        split_min_distance_um=p.split_min_distance_um,
                        background_size_um=None, name="dapi")


def measure_blobs(pixel_um: float, index: int):  # noqa: ANN201
    def _measure(lab: np.ndarray, data: np.ndarray, kept: np.ndarray) -> pd.DataFrame:
        t = pd.DataFrame(regionprops_table(
            lab, intensity_image=data[index],
            properties=("label", "area", "axis_major_length", "axis_minor_length",
                        "intensity_mean"),
        ))
        t = t[t["label"].isin(kept)]
        return pd.DataFrame({
            "label": t["label"],
            "area_um2": t["area"] * pixel_um**2,
            "aspect_ratio": t["axis_major_length"] / t["axis_minor_length"].clip(lower=1.0),
            "mean_intensity": t["intensity_mean"],
        })
    return _measure
