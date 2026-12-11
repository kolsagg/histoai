"""Composite thumbnails with a calibrated scale bar (memory-safe: strided preview level)."""

from __future__ import annotations

import math
from pathlib import Path

import dask.array as da
import numpy as np
from PIL import Image, ImageDraw

from histoai.io.models import SeriesInfo

_COLORS = {"WGA": (255, 0, 0), "IB4": (0, 255, 0), "DAPI": (0, 0, 255),
           "Red": (255, 0, 0), "Green": (0, 255, 0), "Blue": (0, 0, 255),
           "CD31": (0, 255, 0)}
_FALLBACK = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]


def preview_level_for(info: SeriesInfo, max_px: int) -> int:
    longest = max(info.size_yx)
    return max(0, math.ceil(math.log2(longest / max_px))) if longest > max_px else 0


def composite_rgb(planes: np.ndarray, info: SeriesInfo, pct: tuple[float, float] = (25, 99.7),
                  ) -> np.ndarray:
    """(C, Y, X) -> (Y, X, 3) uint8 using per-channel percentile stretch and additive colour."""
    if info.is_rgb:
        rgb = np.moveaxis(planes[:3], 0, -1).astype(np.float32)
        hi = float(np.iinfo(planes.dtype).max) if np.issubdtype(planes.dtype, np.integer) else 1.0
        return np.clip(rgb / hi * 255, 0, 255).astype(np.uint8)
    out = np.zeros(planes.shape[1:] + (3,), np.float32)
    for i, ch in enumerate(info.channels):
        p = planes[i].astype(np.float32)
        lo, hi = np.percentile(p, pct)
        norm = np.clip((p - lo) / max(hi - lo, 1e-6), 0, 1)
        color = _COLORS.get(getattr(ch, "role", None)) or _COLORS.get(ch.name) or _FALLBACK[i % len(_FALLBACK)]
        out += norm[..., None] * np.asarray(color, np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _nice_bar_um(width_um: float) -> float:
    nice = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
    fitting = [v for v in nice if v <= width_um / 4]
    return float(fitting[-1] if fitting else nice[0])


def draw_scale_bar(img: np.ndarray, um_per_px: float) -> np.ndarray:
    h, w = img.shape[:2]
    bar_um = _nice_bar_um(w * um_per_px)
    bar_px = max(1, int(round(bar_um / um_per_px)))
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    m = max(4, w // 50)
    th = max(2, h // 150)
    d.rectangle([w - m - bar_px, h - m - th, w - m, h - m], fill=(255, 255, 255))
    label = f"{bar_um:g} um" if bar_um < 1000 else f"{bar_um / 1000:g} mm"
    d.text((w - m - bar_px, h - m - th - 12), label, fill=(255, 255, 255))
    return np.asarray(pil)


def save_thumbnail(arr: da.Array, info: SeriesInfo, out_path: Path, max_px: int = 1024,
                   z: int | None = None) -> Path:
    """Render a CZYX lazy array to a PNG, reading only a strided subset of pixels."""
    level = preview_level_for(info, max_px)
    step = 2**level
    sub = arr[..., ::step, ::step]
    planes = (sub.max(axis=1) if z is None else sub[:, z]).compute()
    rgb = composite_rgb(np.asarray(planes), info)
    rgb = draw_scale_bar(rgb, info.pixel_size.x_um * step)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path)
    return out_path
