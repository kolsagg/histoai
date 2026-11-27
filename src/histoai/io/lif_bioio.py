"""Primary Leica .lif adapter: bioio + bioio-lif (lazy dask, mosaic reconstruction).

UNVERIFIED on real files (check at the lab; all fixes belong in this module):
* channel names: bioio-lif builds them from LUT / contrast method / filter cube, so they may
  be colours ("Green") rather than targets -> use ``channel_order`` in the sample sheet;
* RGB brightfield layout: whether colour arrives as S=3 (handled) or as C=3 (then set
  ``is_rgb`` from the 8-bit x 3 channel pattern here);
* mosaics: bioio-lif stitches assuming a 1-px overlap (ignores stage positions), so an
  unmerged tile scan with e.g. 10 % overlap would contain duplicated strips. Prefer the LAS X
  "Merged" series, or the readlif adapter (position-based overlap cropping);
* stitched mosaic laziness/memory on multi-GB tile scans;
* pixel size convention Length/(N-1) vs LAS X "voxel size".
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from functools import cached_property
from typing import Any

import dask.array as da

from histoai.io.base import ImageReader, RawSeries
from histoai.io.registry import register_reader


@register_reader
class BioioLifReader(ImageReader):
    name = "bioio-lif"
    suffixes = (".lif",)
    priority = 10

    @classmethod
    def available(cls) -> bool:
        try:
            import bioio  # noqa: F401
            import bioio_lif  # noqa: F401
        except ImportError:
            return False
        return True

    @cached_property
    def _img(self) -> Any:
        import bioio_lif
        from bioio import BioImage

        return BioImage(self.path, reader=bioio_lif.Reader, reconstruct_mosaic=True)

    def _list_series(self) -> list[RawSeries]:
        img = self._img
        out: list[RawSeries] = []
        for i, scene in enumerate(img.scenes):
            img.set_scene(i)
            order: str = img.dims.order
            sizes = {d: int(getattr(img.dims, d)) for d in order}
            is_rgb = sizes.get("S", 1) > 1
            n_c = sizes["S"] if is_rgb else sizes.get("C", 1)
            if is_rgb and sizes.get("C", 1) > 1:
                raise ValueError(f"{scene}: both C>1 and S>1 ({sizes}) not supported")
            pps = img.physical_pixel_sizes  # (Z, Y, X) in µm
            names = ["R", "G", "B"][:n_c] if is_rgb else [str(c) for c in img.channel_names]
            extra: dict[str, Any] = {"bioio_dims": order, "bioio_sizes": sizes}
            if sizes.get("T", 1) > 1:
                extra["note"] = f"T={sizes['T']}; only T=0 is used"
            n_tiles = 1
            try:
                rdims = img.reader.dims
                if "M" in rdims.order:
                    n_tiles = int(rdims.M)
            except Exception:  # noqa: BLE001
                pass
            # bioio-lif logs full tracebacks when optional metadata is absent; silence them.
            lif_log = logging.getLogger("bioio_lif.reader")
            prev, lif_log.disabled = lif_log.disabled, True
            try:
                for key in ("objective", "imaging_datetime"):
                    try:
                        extra[key] = str(getattr(img.reader, key))
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                lif_log.disabled = prev
            if n_tiles > 1:
                self.notes.append(
                    f"{scene}: {n_tiles}-tile mosaic stitched by bioio-lif, which assumes a 1-px "
                    "tile overlap and ignores stage positions; compare with the LAS X merged image"
                )
            out.append(RawSeries(
                index=i, name=str(scene), raw_channel_names=names,
                shape_czyx=(n_c, sizes.get("Z", 1), sizes["Y"], sizes["X"]),
                dtype=str(img.dtype), pixel_size_xyz_um=(pps.X, pps.Y, pps.Z),
                is_rgb=is_rgb, is_mosaic=n_tiles > 1, n_tiles=n_tiles, extra=extra,
            ))
        return out

    def _dask(self, index: int) -> da.Array:
        img = self._img
        img.set_scene(index)
        order = img.dims.order
        fixed: dict[str, int] = {}
        if "T" in order:
            fixed["T"] = 0
        if "S" in order and int(img.dims.S) > 1:
            fixed["C"] = 0
            return img.get_image_dask_data("SZYX", **fixed)
        if "S" in order:
            fixed["S"] = 0
        return img.get_image_dask_data("CZYX", **fixed)

    def raw_metadata(self, index: int | None = None) -> str | None:
        meta = self._img.metadata
        if isinstance(meta, ET.Element):
            return ET.tostring(meta, encoding="unicode")
        return str(meta) if meta is not None else None
