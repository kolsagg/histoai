"""OME-TIFF adapter (tifffile, lazy via its zarr store).

Used for the synthetic fixtures and for any OME-TIFF exported from LAS X / Fiji.
"""

from __future__ import annotations

from typing import Any

import dask.array as da
import tifffile
import zarr

from histoai.io.base import ImageReader, RawSeries
from histoai.io.registry import register_reader

_UNIT_TO_UM = {"µm": 1.0, "um": 1.0, "micron": 1.0, "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}


def _as_list(x: Any) -> list[Any]:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _to_um(value: Any, unit: Any) -> float | None:
    if value is None:
        return None
    factor = _UNIT_TO_UM.get(str(unit) if unit is not None else "µm")
    if factor is None:
        raise ValueError(f"Unknown physical size unit {unit!r}")
    return float(value) * factor


def _to_czyx(arr: da.Array, axes: str) -> tuple[da.Array, bool]:
    """Reorder tifffile axes (e.g. 'CYX', 'ZCYX', 'YXS', 'TCZYX') to CZYX."""
    axes = axes.upper()
    is_rgb = "S" in axes and arr.shape[axes.index("S")] in (3, 4)
    for ax in ("T",):  # select the first time point
        if ax in axes:
            arr = arr[tuple(0 if a == ax else slice(None) for a in axes)]
            axes = axes.replace(ax, "")
    if "S" in axes:
        if "C" in axes:
            raise ValueError(f"Cannot handle both C and S axes ({axes})")
        axes = axes.replace("S", "C")
    for ax in ("C", "Z"):
        if ax not in axes:
            arr = arr[None]
            axes = ax + axes
    unknown = set(axes) - set("CZYX")
    if unknown:
        raise ValueError(f"Unsupported axes {axes}")
    return da.transpose(arr, [axes.index(a) for a in "CZYX"]), is_rgb


@register_reader
class OmeTiffReader(ImageReader):
    name = "ometiff"
    suffixes = (".ome.tif", ".ome.tiff", ".tif", ".tiff")
    priority = 50

    def _list_series(self) -> list[RawSeries]:
        out: list[RawSeries] = []
        with tifffile.TiffFile(self.path) as tf:
            ome = tifffile.xml2dict(tf.ome_metadata)["OME"] if tf.ome_metadata else {}
            images = _as_list(ome.get("Image"))
            for i, s in enumerate(tf.series):
                img = images[i] if i < len(images) else {}
                pixels = img.get("Pixels", {})
                chans = _as_list(pixels.get("Channel"))
                axes = s.axes.upper()
                n_c = s.shape[axes.index("C")] if "C" in axes else 1
                names = [str(c.get("Name", f"C{j}")) for j, c in enumerate(chans)]
                if len(names) != n_c:
                    names = [f"C{j}" for j in range(n_c)]
                x = _to_um(pixels.get("PhysicalSizeX"), pixels.get("PhysicalSizeXUnit"))
                y = _to_um(pixels.get("PhysicalSizeY"), pixels.get("PhysicalSizeYUnit"))
                z = _to_um(pixels.get("PhysicalSizeZ"), pixels.get("PhysicalSizeZUnit"))
                lazy, is_rgb = _to_czyx(da.zeros(s.shape, dtype=s.dtype, chunks=-1), s.axes)
                if is_rgb:
                    names = ["R", "G", "B", "A"][: lazy.shape[0]]
                bits = pixels.get("SignificantBits")
                out.append(RawSeries(
                    index=i,
                    name=str(img.get("Name") or s.name or f"Series {i}"),
                    raw_channel_names=names,
                    shape_czyx=tuple(int(v) for v in lazy.shape),  # type: ignore[arg-type]
                    dtype=str(s.dtype),
                    pixel_size_xyz_um=(x, y, z),
                    is_rgb=is_rgb,
                    bit_depth=int(bits) if bits else None,
                    extra={"axes": s.axes, "pyramid_levels": len(s.levels),
                           "description": img.get("Description")},
                ))
        return out

    def _dask(self, index: int) -> da.Array:
        # The TiffFile handle must stay open while the dask graph is alive; tifffile's zarr
        # store reopens the file per chunk when given a filehandle-less TiffFile.
        tf = tifffile.TiffFile(self.path)
        s = tf.series[index]
        store = s.aszarr(level=0)
        z = zarr.open(store, mode="r")
        arr = da.from_zarr(z)
        arr, _ = _to_czyx(arr, s.axes)
        self._handles.append(tf)
        return arr

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._handles: list[tifffile.TiffFile] = []

    def raw_metadata(self, index: int | None = None) -> str | None:
        with tifffile.TiffFile(self.path) as tf:
            return tf.ome_metadata

    def close(self) -> None:
        for h in self._handles:
            h.close()
        self._handles.clear()
