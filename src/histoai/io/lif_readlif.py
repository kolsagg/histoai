"""Fallback Leica .lif adapter: readlif (frame-wise reads wrapped in dask.delayed).

Used when bioio-lif fails on a file. readlif reports scale in px/µm and gives no channel
names, so names come from the XML LUTName (when unambiguous) or ``channel_order``.

UNVERIFIED on real files: tile placement orientation (see ``mosaic.py``), RGB detection
(currently: 3 channels, all 8-bit, LUTs Red/Green/Blue).
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import dask
import dask.array as da
import numpy as np

from histoai.io.base import ImageReader, RawSeries
from histoai.io.mosaic import grid_step_px, stitch_grid
from histoai.io.registry import register_reader


def _lut_names_by_element(lif: Any) -> dict[str, list[list[str]]]:
    """Element name -> list of LUTName lists (a name can occur more than once)."""
    out: dict[str, list[list[str]]] = {}
    root = getattr(lif, "xml_root", None)
    if root is None:
        return out
    for el in root.iter("Element"):
        chans = el.findall("./Data/Image/ImageDescription/Channels/ChannelDescription")
        if chans:
            out.setdefault(el.attrib.get("Name", ""), []).append(
                [c.attrib.get("LUTName", "") for c in chans]
            )
    return out


@register_reader
class ReadlifReader(ImageReader):
    name = "readlif"
    suffixes = (".lif",)
    priority = 20

    @classmethod
    def available(cls) -> bool:
        try:
            import readlif  # noqa: F401
        except ImportError:
            return False
        return True

    @cached_property
    def _lif(self) -> Any:
        from readlif.reader import LifFile

        return LifFile(str(self.path))

    def _images(self) -> list[Any]:
        return list(self._lif.get_iter_image())

    def _list_series(self) -> list[RawSeries]:
        luts = _lut_names_by_element(self._lif)
        return [self._describe(i, im, luts) for i, im in enumerate(self._images())]

    def _describe(self, i: int, im: Any, luts: dict[str, list[list[str]]]) -> RawSeries:
        n_c = int(im.channels)
        leaf = str(im.name).split("/")[-1]
        cands = luts.get(leaf, [])
        names = cands[0] if len(cands) == 1 and len(cands[0]) == n_c else [f"C{j}" for j in range(n_c)]
        bits = tuple(int(b) for b in im.bit_depth) or (16,)
        is_rgb = n_c == 3 and all(b == 8 for b in bits) and \
            [n.lower() for n in names] == ["red", "green", "blue"]
        sx, sy, sz = (im.scale[k] for k in range(3))
        inv = [None if not s else 1.0 / float(s) for s in (sx, sy, sz)]
        tiles = int(im.n_mosaic)
        h, w = int(im.dims.y), int(im.dims.x)
        if tiles > 1:
            h, w = self._mosaic_shape(im, inv[0], inv[1])
        return RawSeries(
            index=i, name=str(im.name), raw_channel_names=names,
            shape_czyx=(n_c, int(im.nz), h, w),
            dtype="uint8" if max(bits) <= 8 else "uint16",
            pixel_size_xyz_um=(inv[0], inv[1], inv[2]),
            is_rgb=is_rgb, is_mosaic=tiles > 1, n_tiles=tiles, bit_depth=max(bits),
            extra={"readlif_dims": tuple(im.dims), "settings": dict(im.settings)},
        )

    @staticmethod
    def _steps(im: Any, px_x: float | None, px_y: float | None) -> tuple[int, int]:
        pos = im.mosaic_position  # (FieldX, FieldY, PosX[m], PosY[m])
        h, w = int(im.dims.y), int(im.dims.x)
        if not pos or not px_x or not px_y:
            return h, w
        sx = grid_step_px([p[2] * 1e6 / px_x for p in pos], [p[0] for p in pos], w)
        sy = grid_step_px([p[3] * 1e6 / px_y for p in pos], [p[1] for p in pos], h)
        return sy, sx

    def _mosaic_shape(self, im: Any, px_x: float | None, px_y: float | None) -> tuple[int, int]:
        pos = im.mosaic_position
        sy, sx = self._steps(im, px_x, px_y)
        nx = max(p[0] for p in pos) + 1
        ny = max(p[1] for p in pos) + 1
        return sy * (ny - 1) + int(im.dims.y), sx * (nx - 1) + int(im.dims.x)

    def _dask(self, index: int) -> da.Array:
        im = self._images()[index]
        raw = self.raw_series()[index]
        h, w = int(im.dims.y), int(im.dims.x)
        dtype = np.dtype(raw.dtype)

        def frame(z: int, c: int, m: int) -> da.Array:
            d = dask.delayed(lambda: np.asarray(im.get_frame(z=z, t=0, c=c, m=m), dtype=dtype))()
            return da.from_delayed(d, shape=(h, w), dtype=dtype)

        def tile(m: int) -> da.Array:
            return da.stack(
                [da.stack([frame(z, c, m) for z in range(int(im.nz))]) for c in range(im.channels)]
            )

        if int(im.n_mosaic) <= 1:
            return tile(0)
        px_x, px_y = raw.pixel_size_xyz_um[0], raw.pixel_size_xyz_um[1]
        step = self._steps(im, px_x, px_y)
        fields = [(int(p[0]), int(p[1])) for p in im.mosaic_position]
        return stitch_grid([tile(m) for m in range(int(im.n_mosaic))], fields, step)

    def raw_metadata(self, index: int | None = None) -> str | None:
        import xml.etree.ElementTree as ET

        root = getattr(self._lif, "xml_root", None)
        return ET.tostring(root, encoding="unicode") if root is not None else None
