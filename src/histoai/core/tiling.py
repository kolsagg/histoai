"""Memory-safe overlapping tiling with boundary de-duplication.

Each tile is read with a halo of ``overlap`` px on every side. The segmenter sees the whole
read window; an object is kept only by the tile whose *core* (the non-overlapping partition
of the image) contains the object's centroid, so every object is counted exactly once. As
long as ``overlap`` ≥ the largest object of interest, every kept object is complete inside
its read window, so its measurements equal those of a whole-image run. Objects that touch an
inner read-window edge cannot be guaranteed complete: they are flagged ``truncated``.

Global labels go to a zarr array (in memory for small images, on disk otherwise); peak RAM
is O(tile²), independent of slide size.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Container, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import zarr
from skimage.measure import regionprops_table

SegmentFn = Callable[[np.ndarray], np.ndarray]
"""(C, Y, X) tile -> (Y, X) integer labels, 0 = background."""

MeasureFn = Callable[[np.ndarray, np.ndarray, np.ndarray], pd.DataFrame]
"""(labels, tile (C,Y,X), kept label ids) -> one row per kept label, column 'label' required.
Coordinates in the returned frame are tile-local pixels; the engine shifts them."""

TileCallback = Callable[["Tile", int, bool], None]
"""(tile, number of objects this tile kept, tile was empty) -> None; called after each tile."""

_IN_MEMORY_LIMIT_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class Tile:
    index: int
    read: tuple[int, int, int, int]  # y0, y1, x0, x1 (with halo)
    core: tuple[int, int, int, int]  # y0, y1, x0, x1 (owned region)


@dataclass(frozen=True)
class TileGrid:
    shape_yx: tuple[int, int]
    tile: int
    overlap: int

    def __post_init__(self) -> None:
        if self.tile <= 0 or self.overlap < 0:
            raise ValueError("tile must be > 0 and overlap >= 0")

    @property
    def n_tiles(self) -> int:
        h, w = self.shape_yx
        return math.ceil(h / self.tile) * math.ceil(w / self.tile)

    def __iter__(self) -> Iterator[Tile]:
        h, w = self.shape_yx
        i = 0
        for y0 in range(0, h, self.tile):
            for x0 in range(0, w, self.tile):
                y1, x1 = min(y0 + self.tile, h), min(x0 + self.tile, w)
                read = (max(0, y0 - self.overlap), min(h, y1 + self.overlap),
                        max(0, x0 - self.overlap), min(w, x1 + self.overlap))
                yield Tile(i, read, (y0, y1, x0, x1))
                i += 1

    def sample(self, n: int, seed: int = 0) -> list[Tile]:
        """Up to n tiles for threshold calibration: the central one plus random others."""
        tiles = list(self)
        if len(tiles) <= n:
            return tiles
        h, w = self.shape_yx
        centre = min(tiles, key=lambda t: abs((t.core[0] + t.core[1]) / 2 - h / 2)
                     + abs((t.core[2] + t.core[3]) / 2 - w / 2))
        rest = [t for t in tiles if t is not centre]
        rng = np.random.default_rng(seed)
        return [centre, *(rest[i] for i in rng.choice(len(rest), n - 1, replace=False))]


@dataclass
class TiledResult:
    labels: zarr.Array  # (Y, X) uint32, global ids
    objects: pd.DataFrame  # one row per object: label, centroid_y/x (px, global), truncated
    grid: TileGrid


def make_label_store(shape_yx: tuple[int, int], path: Path | None, chunk: int = 1024) -> zarr.Array:
    nbytes = shape_yx[0] * shape_yx[1] * 4
    chunks = (min(chunk, shape_yx[0]), min(chunk, shape_yx[1]))
    if path is None:
        if nbytes > _IN_MEMORY_LIMIT_BYTES:
            import tempfile
            store: zarr.storage.StoreLike = tempfile.mkdtemp(prefix="histoai_labels_") + "/labels.zarr"
        else:
            store = zarr.storage.MemoryStore()
    else:
        store = str(path)
    return zarr.create_array(store, shape=shape_yx, chunks=chunks, dtype="uint32",
                             fill_value=0, overwrite=True)


def read_tile(image: da.Array, tile: Tile) -> np.ndarray:
    y0, y1, x0, x1 = tile.read
    return np.asarray(image[..., y0:y1, x0:x1].compute())


def run_tiled(
    image: da.Array,
    segment: SegmentFn,
    grid: TileGrid,
    *,
    measure: MeasureFn | None = None,
    label_path: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
    on_tile: TileCallback | None = None,
    skip: Container[int] | None = None,
) -> TiledResult:
    """Segment ``image`` (lazy C,Y,X) tile by tile into a de-duplicated global label image.

    ``progress(done, total)`` and ``on_tile(tile, n_objects_kept, empty)`` are called once per
    tile after it is finished (``empty`` = the segmenter found nothing, e.g. background glass);
    they drive the live preview (:mod:`histoai.qc.live_progress`). Tiles whose index is in
    ``skip`` (e.g. rejected by the Smart ROI gate) are not read or segmented; objects centred
    in their cores are therefore not kept by any tile.
    """
    if image.ndim != 3:
        raise ValueError(f"run_tiled expects (C, Y, X), got {image.shape}")
    h, w = image.shape[-2:]
    if (h, w) != grid.shape_yx:
        raise ValueError(f"grid {grid.shape_yx} != image {(h, w)}")
    store = make_label_store((h, w), label_path)
    rows: list[pd.DataFrame] = []
    next_id = 1

    def _done(tile: Tile, n_kept: int, empty: bool) -> None:
        if progress:
            progress(tile.index + 1, grid.n_tiles)
        if on_tile:
            on_tile(tile, n_kept, empty)

    for tile in grid:
        if skip is not None and tile.index in skip:
            _done(tile, 0, True)
            continue
        data = read_tile(image, tile)
        lab = segment(data)
        if lab.shape != data.shape[-2:]:
            raise ValueError(f"segment returned {lab.shape}, expected {data.shape[-2:]}")
        ry0, ry1, rx0, rx1 = tile.read
        cy0, cy1, cx0, cx1 = tile.core
        if lab.max() == 0:
            _done(tile, 0, True)
            continue
        props = pd.DataFrame(regionprops_table(lab, properties=("label", "centroid", "bbox")))
        gy = props["centroid-0"] + ry0
        gx = props["centroid-1"] + rx0
        own = (gy >= cy0) & (gy < cy1) & (gx >= cx0) & (gx < cx1)
        props = props[own]
        if props.empty:
            _done(tile, 0, False)
            continue
        # touching an inner (non-image-border) edge of the read window => maybe incomplete
        trunc = (((props["bbox-0"] == 0) & (ry0 > 0)) | ((props["bbox-1"] == 0) & (rx0 > 0))
                 | ((props["bbox-2"] == lab.shape[0]) & (ry1 < h))
                 | ((props["bbox-3"] == lab.shape[1]) & (rx1 < w)))
        kept = props["label"].to_numpy()
        new_ids = np.arange(next_id, next_id + len(kept), dtype=np.uint32)
        next_id += len(kept)

        lut = np.zeros(int(lab.max()) + 1, np.uint32)
        lut[kept] = new_ids
        mapped = lut[lab]
        window = store[ry0:ry1, rx0:rx1]
        m = mapped > 0
        window[m] = mapped[m]
        store[ry0:ry1, rx0:rx1] = window

        base = pd.DataFrame({
            "tile_label": kept, "label": new_ids,
            "centroid_y_px": gy[own].to_numpy(), "centroid_x_px": gx[own].to_numpy(),
            "bbox_y0": props["bbox-0"].to_numpy() + ry0, "bbox_x0": props["bbox-1"].to_numpy() + rx0,
            "bbox_y1": props["bbox-2"].to_numpy() + ry0, "bbox_x1": props["bbox-3"].to_numpy() + rx0,
            "touches_image_border": ((props["bbox-0"] + ry0 == 0) | (props["bbox-1"] + rx0 == 0)
                                     | (props["bbox-2"] + ry0 == h)
                                     | (props["bbox-3"] + rx0 == w)).to_numpy(),
            "truncated": trunc.to_numpy(), "tile": tile.index,
        })
        if measure is not None:
            meas = measure(lab, data, kept).rename(columns={"label": "tile_label"})
            base = base.merge(meas, on="tile_label", how="left")
        rows.append(base.drop(columns="tile_label"))
        _done(tile, len(kept), False)
    objects = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["label", "centroid_y_px", "centroid_x_px", "truncated"])
    return TiledResult(store, objects, grid)


def overlap_px(max_object_um: float, pixel_um: float, margin: float = 1.1) -> int:
    return int(math.ceil(max_object_um * margin / pixel_um))


def lookup_labels(labels: zarr.Array, ys: Sequence[float], xs: Sequence[float]) -> np.ndarray:
    """Label value at each (y, x) pixel position (reads only the needed chunks)."""
    yi = np.clip(np.round(np.asarray(ys)).astype(int), 0, labels.shape[0] - 1)
    xi = np.clip(np.round(np.asarray(xs)).astype(int), 0, labels.shape[1] - 1)
    if len(yi) == 0:
        return np.zeros(0, np.uint32)
    return np.asarray(labels.get_coordinate_selection((yi, xi)))
