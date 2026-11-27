"""Brightfield colour maths: optical density, colour deconvolution, Macenko stain estimation.

All stain vectors are unit-length optical-density (OD) vectors in RGB order. OD uses the
log10 Beer-Lambert convention: ``OD = -log10(I / I0)``.

The default vectors are generic literature-style values, NOT calibrated on this lab's
slides. Use ``histoai stain-reference`` on a well-stained reference section (or rely on the
per-section Macenko estimate) and check the QC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STAIN_VECTORS: dict[str, tuple[float, float, float]] = {
    "sirius_red": (0.10, 0.80, 0.59),  # collagen: red, absorbs green >> blue
    "picric": (0.04, 0.22, 0.97),  # picric acid (yellow muscle/cytoplasm), absorbs blue
    "fast_green": (0.97, 0.13, 0.20),  # Fast Green FCF counterstain, absorbs red
}


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def to_od(rgb: np.ndarray, background: np.ndarray) -> np.ndarray:
    """(..., 3) uint8/float RGB -> (..., 3) float32 OD, clipped at 0."""
    rgb = np.asarray(rgb, np.float32)
    bg = np.asarray(background, np.float32)
    od = -np.log10(np.clip(rgb + 1.0, 1.0, None) / (bg + 1.0))
    return np.clip(od, 0, None).astype(np.float32)


def from_od(od: np.ndarray, background: np.ndarray) -> np.ndarray:
    bg = np.asarray(background, np.float32)
    return np.clip((bg + 1.0) * np.power(10.0, -od) - 1.0, 0, 255)


def stain_matrix(vectors: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """(k, 3) unit stain vectors -> (3, 3) matrix (adds an orthogonal residual if k == 2)."""
    m = unit(np.asarray(vectors, np.float64))
    if m.shape[0] == 2:
        r = np.cross(m[0], m[1])
        m = np.vstack([m, unit(r)])
    if m.shape != (3, 3):
        raise ValueError(f"Need 2 or 3 stain vectors, got {m.shape}")
    return m


def deconvolve(od: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """(..., 3) OD -> (..., 3) concentrations for the rows of ``matrix``."""
    inv = np.linalg.inv(matrix)
    return (od.reshape(-1, 3) @ inv).reshape(od.shape).astype(np.float32)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(unit(a) @ unit(b)), -1, 1))))


@dataclass
class MacenkoResult:
    vectors: np.ndarray  # (2, 3): [target stain, counterstain]
    n_pixels: int
    ok: bool
    reason: str = ""


def macenko_vectors(
    od: np.ndarray,
    target_ref: np.ndarray,
    counter_ref: np.ndarray,
    *,
    od_min: float = 0.15,
    alpha: float = 1.0,
    max_deviation_deg: float = 25.0,
    min_pixels: int = 500,
) -> MacenkoResult:
    """Macenko et al. (2009) stain vectors from OD pixels (N, 3).

    Pixels with OD magnitude ≥ ``od_min`` (a per-channel cut would drop yellow picric pixels,
    which barely absorb red) span a plane (top-2 eigenvectors); the
    ``alpha`` / ``100-alpha`` percentile angles in that plane are the two stain directions.
    The direction closer to ``target_ref`` becomes the target stain. If an estimate deviates
    more than ``max_deviation_deg`` from its reference, the reference is returned (``ok=False``).
    """
    refs = unit(np.vstack([target_ref, counter_ref]))
    px = od.reshape(-1, 3)
    px = px[np.linalg.norm(px, axis=1) > od_min]
    if len(px) < min_pixels:
        return MacenkoResult(refs, len(px), False, f"only {len(px)} stained pixels")
    _, vecs = np.linalg.eigh(np.cov(px.T))
    plane = vecs[:, 1:3]  # two largest eigenvalues
    proj = px @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100 - alpha])
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    v1, v2 = (unit(v if v.sum() >= 0 else -v) for v in (v1, v2))
    if angle_deg(v1, refs[0]) + angle_deg(v2, refs[1]) > angle_deg(v2, refs[0]) + angle_deg(v1, refs[1]):
        v1, v2 = v2, v1
    dev = max(angle_deg(v1, refs[0]), angle_deg(v2, refs[1]))
    if dev > max_deviation_deg:
        return MacenkoResult(refs, len(px), False, f"estimate deviates {dev:.1f}° from reference")
    return MacenkoResult(np.vstack([v1, v2]), len(px), True)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) uint8 -> (..., 3) float32 HSV with H in degrees [0, 360), S and V in [0, 1]."""
    x = np.asarray(rgb, np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    nz = d > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = (60 * ((g - b)[rm] / d[rm])) % 360
    h[gm] = 60 * ((b - r)[gm] / d[gm]) + 120
    h[bm] = 60 * ((r - g)[bm] / d[bm]) + 240
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return np.stack([h, s, mx], -1).astype(np.float32)
