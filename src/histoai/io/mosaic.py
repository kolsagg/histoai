"""Lazy tile-scan assembly for readers that hand back individual tiles.

Tiles are placed on their (FieldX, FieldY) grid; stage positions are used only to estimate
the overlap, which is cropped (no blending). This is a deliberately simple, memory-safe
fallback: when LAS X already wrote a merged/stitched series, prefer that series.

UNVERIFIED on real Leica files: stage-axis direction and whether overlap should be cropped
from the leading or trailing edge. Both are isolated here.
"""

from __future__ import annotations

from collections.abc import Sequence

import dask.array as da
import numpy as np


def grid_step_px(positions_um: Sequence[float], fields: Sequence[int], tile_len: int) -> int:
    """Median stage step between neighbouring fields, in pixels (≤ tile_len)."""
    by_field: dict[int, list[float]] = {}
    for f, p in zip(fields, positions_um, strict=True):
        by_field.setdefault(f, []).append(p)
    if len(by_field) < 2:
        return tile_len
    centers = [float(np.median(by_field[f])) for f in sorted(by_field)]
    step = float(np.median(np.abs(np.diff(centers))))
    if not 0 < step <= tile_len * 1.001:
        return tile_len
    return int(round(min(step, tile_len)))


def stitch_grid(
    tiles: Sequence[da.Array],
    field_xy: Sequence[tuple[int, int]],
    step_yx: tuple[int, int],
) -> da.Array:
    """Assemble tiles (each ``(..., H, W)``) into one lazy array, cropping overlap.

    Every tile except the last in its row/column is cropped to ``step`` pixels.
    """
    if len(tiles) != len(field_xy):
        raise ValueError("tiles and field_xy differ in length")
    nx = max(f[0] for f in field_xy) + 1
    ny = max(f[1] for f in field_xy) + 1
    if nx * ny != len(tiles):
        raise ValueError(f"Tile grid {nx}x{ny} does not match {len(tiles)} tiles")
    lookup = {f: t for f, t in zip(field_xy, tiles, strict=True)}
    sy, sx = step_yx
    rows = []
    for fy in range(ny):
        row = []
        for fx in range(nx):
            t = lookup[(fx, fy)]
            ys = slice(None) if fy == ny - 1 else slice(0, sy)
            xs = slice(None) if fx == nx - 1 else slice(0, sx)
            row.append(t[..., ys, xs])
        rows.append(da.concatenate(row, axis=-1))
    return da.concatenate(rows, axis=-2)
