"""Optional OME-Zarr (NGFF 0.4, zarr v2 on disk) export, chunk by chunk.

Memory use is bounded by the chunk size: level 0 is streamed from the lazy source, and
each pyramid level is computed from the level just written to disk, never from RAM.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import zarr

from histoai.io.models import SeriesInfo

_DEFAULT_COLORS = {"WGA": "00FF00", "IB4": "FF00FF", "DAPI": "0000FF", "CD31": "FF0000",
                   "R": "FF0000", "G": "00FF00", "B": "0000FF"}
_FALLBACK = ["00FF00", "FF00FF", "0000FF", "FFFF00", "00FFFF", "FF0000"]


class InsufficientSpaceError(OSError):
    pass


def check_free_space(target_dir: Path, needed_bytes: int, min_free_gb: float) -> None:
    probe = target_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free - needed_bytes < min_free_gb * 1e9:
        raise InsufficientSpaceError(
            f"Writing ~{needed_bytes / 1e9:.1f} GB to {target_dir} would leave "
            f"{(free - needed_bytes) / 1e9:.1f} GB free (< {min_free_gb} GB minimum). "
            "Choose another --out (e.g. an external drive) or lower --min-free-gb."
        )


def _downsample2(arr: da.Array) -> da.Array:
    """2x2 mean in YX, keeping dtype."""
    trimmed = arr[..., : arr.shape[-2] // 2 * 2, : arr.shape[-1] // 2 * 2]
    out = da.coarsen(np.mean, trimmed, {arr.ndim - 2: 2, arr.ndim - 1: 2}, trim_excess=True)
    if np.issubdtype(arr.dtype, np.integer):
        out = da.round(out)
    return out.astype(arr.dtype)


def write_ome_zarr(
    arr: da.Array,
    info: SeriesInfo,
    out_path: Path,
    *,
    levels: int = 4,
    chunk_yx: int = 1024,
    overwrite: bool = False,
    min_free_gb: float = 20.0,
) -> Path:
    """Write a CZYX array as a multiscale OME-Zarr image."""
    if arr.ndim != 4:
        raise ValueError(f"Expected CZYX, got shape {arr.shape}")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists (use --overwrite)")
    check_free_space(out_path.parent, int(info.nbytes * 1.4), min_free_gb)

    root = zarr.open_group(str(out_path), mode="w", zarr_format=2)
    chunks = (1, 1, chunk_yx, chunk_yx)
    px = info.pixel_size
    datasets: list[dict[str, Any]] = []
    src = arr
    for lvl in range(levels):
        if lvl > 0:
            if min(src.shape[-2:]) < 2 * 64:
                break
            src = _downsample2(da.from_zarr(root[str(lvl - 1)]))
        shape = tuple(int(s) for s in src.shape)
        target = root.create_array(
            str(lvl), shape=shape, dtype=src.dtype,
            chunks=tuple(min(c, s) for c, s in zip(chunks, shape, strict=True)),
            chunk_key_encoding={"name": "v2", "separator": "/"}, fill_value=0,
        )
        da.store(src.rechunk(target.chunks), target, lock=False)
        f = 2**lvl
        datasets.append({
            "path": str(lvl),
            "coordinateTransformations": [
                {"type": "scale", "scale": [1.0, px.z_um or 1.0, px.y_um * f, px.x_um * f]}
            ],
        })

    root.attrs["multiscales"] = [{
        "version": "0.4",
        "name": info.name,
        "axes": [
            {"name": "c", "type": "channel"},
            {"name": "z", "type": "space", "unit": "micrometer"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"},
        ],
        "datasets": datasets,
    }]
    maxval = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 1.0
    root.attrs["omero"] = {
        "version": "0.4",
        "channels": [
            {"label": ch.name, "color": _DEFAULT_COLORS.get(ch.name, _FALLBACK[i % 6]),
             "active": True, "window": {"start": 0, "end": maxval, "min": 0, "max": maxval}}
            for i, ch in enumerate(info.channels)
        ],
    }
    root.attrs["histoai"] = {"series": info.model_dump(mode="json")}
    return out_path
