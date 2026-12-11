"""Category-coloured outline overlays for segmentation QC."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from histoai.qc.thumbnails import draw_scale_bar

RGB = tuple[int, int, int]


def stretch(img: np.ndarray, pct: tuple[float, float] = (1, 99.5)) -> np.ndarray:
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, pct)
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def base_rgb(channels: Sequence[np.ndarray], colors: Sequence[RGB], gain: float = 0.8) -> np.ndarray:
    out = np.zeros(channels[0].shape + (3,), np.float32)
    for ch, col in zip(channels, colors, strict=True):
        out += stretch(ch)[..., None] * np.asarray(col, np.float32) * gain
    return np.clip(out, 0, 255).astype(np.uint8)


@dataclass
class PointLayer:
    yx: np.ndarray  # (N, 2) in the overlay's pixel coordinates
    color: RGB
    radius: float


def render_overlay(
    base: np.ndarray,
    labels: np.ndarray,
    label_category: np.ndarray,
    category_colors: Mapping[int, RGB],
    *,
    points: Sequence[PointLayer] = (),
    contour: np.ndarray | None = None,
    contour_color: RGB = (255, 255, 255),
    legend: Sequence[tuple[str, RGB]] = (),
    um_per_px: float | None = None,
    dashed_categories: Collection[int] = (),
    dash_px: int = 3,
    dim: float = 0.8,
) -> np.ndarray:
    """Outline each label in its category colour, add point markers, ROI contour and legend.

    ``label_category[label_id]`` gives a category code; 0 = not drawn. Categories in
    ``dashed_categories`` (e.g. rejected candidates) are drawn dashed (checkerboard of
    ``dash_px`` cells, so horizontal, vertical and diagonal edges all break up) and dimmed
    (``dim`` = colour weight blended over the image).
    """
    out = base.copy()
    bounds = find_boundaries(labels, mode="inner")
    cats = label_category[np.clip(labels, 0, len(label_category) - 1)]
    dash = None
    if dashed_categories:
        yy, xx = np.indices(labels.shape)
        dash = ((yy // dash_px + xx // dash_px) % 2) == 0
    for code, color in category_colors.items():
        m = bounds & (cats == code)
        if dash is not None and code in dashed_categories:
            m &= dash
            out[m] = (out[m].astype(np.float32) * (1 - dim) + np.asarray(color, np.float32) * dim).astype(out.dtype)
        else:
            out[m] = color
    if contour is not None:
        out[find_boundaries(contour, mode="inner")] = contour_color
    pil = Image.fromarray(out)
    d = ImageDraw.Draw(pil)
    for layer in points:
        r = layer.radius
        for y, x in layer.yx:
            d.ellipse([x - r, y - r, x + r, y + r], outline=layer.color, width=1)
    if legend:
        pad, lh = 6, 13
        d.rectangle([0, 0, 330, pad * 2 + lh * len(legend)], fill=(0, 0, 0))
        for i, (text, col) in enumerate(legend):
            y = pad + i * lh
            d.rectangle([pad, y + 2, pad + 9, y + 11], fill=col)
            d.text((pad + 15, y), text, fill=(255, 255, 255))
    arr = np.asarray(pil)
    return draw_scale_bar(arr, um_per_px) if um_per_px else arr


def save_png(arr: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path
