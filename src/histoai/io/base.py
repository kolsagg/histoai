"""Reader adapter interface.

Every file format / library sits behind :class:`ImageReader`. Adapters only translate their
library's view of a file into :class:`RawSeries` + a lazy dask array in canonical **CZYX**
order (RGB brightfield: C = 3 samples, ``is_rgb=True``; a single time point is selected).

Everything that turns raw metadata into trustworthy metadata — calibration checks, manual
overrides, channel-name normalisation — happens here in the base class, once, for all
formats. So a quirk found on real Leica files is fixed either in the one adapter that
mis-reads it or in ``channels.py``; analysis code never changes.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar

import dask.array as da

from histoai.io.channels import ChannelMapper
from histoai.io.models import PixelSize, SeriesInfo

log = logging.getLogger(__name__)

SeriesSelector = int | str


@dataclass
class RawSeries:
    """What an adapter knows about one series before normalisation."""

    index: int
    name: str
    raw_channel_names: list[str]
    shape_czyx: tuple[int, int, int, int]
    dtype: str
    pixel_size_xyz_um: tuple[float | None, float | None, float | None]
    is_rgb: bool = False
    is_mosaic: bool = False
    n_tiles: int = 1
    bit_depth: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ImageReader(ABC):
    """Base class for all format adapters."""

    name: ClassVar[str]
    suffixes: ClassVar[tuple[str, ...]]
    priority: ClassVar[int] = 100  # lower = tried first for a given suffix

    def __init__(
        self,
        path: Path | str,
        *,
        channel_mapper: ChannelMapper | None = None,
        channel_order: Sequence[str] | None = None,
        pixel_size_override_um: float | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.channel_mapper = channel_mapper or ChannelMapper()
        self.channel_order = list(channel_order) if channel_order else None
        self.pixel_size_override_um = pixel_size_override_um
        self._raw: list[RawSeries] | None = None
        self.notes: list[str] = []

    # ------------------------------------------------------------ adapter API
    @classmethod
    def available(cls) -> bool:
        """True if the adapter's optional dependencies are importable."""
        return True

    @abstractmethod
    def _list_series(self) -> list[RawSeries]:
        """Read metadata for all series. Must not load pixel data."""

    @abstractmethod
    def _dask(self, index: int) -> da.Array:
        """Lazy CZYX array for one series (full resolution)."""

    def raw_metadata(self, index: int | None = None) -> str | None:
        """Raw metadata text (e.g. Leica XML) for diagnostics, if the adapter exposes it."""
        return None

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release file handles."""

    # ------------------------------------------------------------ public API
    def raw_series(self) -> list[RawSeries]:
        if self._raw is None:
            self._raw = self._list_series()
            if not self._raw:
                raise ValueError(f"No image series found in {self.path}")
        return self._raw

    def series(self) -> list[SeriesInfo]:
        return [self._normalise(r) for r in self.raw_series()]

    def get_series(self, selector: SeriesSelector | None = None) -> SeriesInfo:
        return self._normalise(self._select(selector))

    def get_dask(
        self,
        selector: SeriesSelector | None = None,
        *,
        channels: Sequence[str] | None = None,
        preview_level: int = 0,
    ) -> da.Array:
        """Lazy CZYX array. ``preview_level`` n subsamples YX by 2**n (strided, for QC only)."""
        raw = self._select(selector)
        arr = self._dask(raw.index)
        if tuple(arr.shape) != raw.shape_czyx:
            raise RuntimeError(
                f"{self.name}: array shape {arr.shape} != metadata shape {raw.shape_czyx}"
            )
        if channels is not None:
            info = self._normalise(raw)
            arr = arr[[info.channel_index(c) for c in channels]]
        if preview_level > 0:
            step = 2**preview_level
            arr = arr[..., ::step, ::step]
        return arr

    def __enter__(self) -> ImageReader:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------ internals
    def _select(self, selector: SeriesSelector | None) -> RawSeries:
        raws = self.raw_series()
        if selector is None:
            if len(raws) > 1:
                raise ValueError(
                    f"{self.path.name} has {len(raws)} series; choose one of "
                    f"{[r.name for r in raws]}"
                )
            return raws[0]
        if isinstance(selector, int) or (isinstance(selector, str) and selector.isdigit()):
            i = int(selector)
            if not 0 <= i < len(raws):
                raise IndexError(f"Series index {i} out of range (0..{len(raws) - 1})")
            return raws[i]
        matches = [r for r in raws if r.name == selector]
        if not matches:  # Leica names are often paths like "Folder/TileScan 1/Merged"
            matches = [r for r in raws if r.name.split("/")[-1] == selector]
        if len(matches) != 1:
            raise KeyError(f"Series {selector!r}: {len(matches)} matches in "
                           f"{[r.name for r in raws]}")
        return matches[0]

    def _normalise(self, raw: RawSeries) -> SeriesInfo:
        where = f"{self.path.name}::{raw.name}"
        if self.pixel_size_override_um is not None:
            v = self.pixel_size_override_um
            px = PixelSize.checked(v, v, raw.pixel_size_xyz_um[2], source="user_override",
                                   where=where)
            file_xy = raw.pixel_size_xyz_um[:2]
            if all(file_xy) and abs(file_xy[0] - v) / v > 0.01:  # type: ignore[operator]
                log.warning("%s: override %.4f µm/px differs from file %.4f µm/px",
                            where, v, file_xy[0])
        else:
            x, y, z = raw.pixel_size_xyz_um
            px = PixelSize.checked(x, y, z, where=where)
        channels = self.channel_mapper.resolve(
            raw.raw_channel_names, None if raw.is_rgb else self.channel_order, raw.is_rgb
        )
        return SeriesInfo(
            index=raw.index, name=raw.name, shape_czyx=raw.shape_czyx, dtype=raw.dtype,
            pixel_size=px, channels=channels, is_rgb=raw.is_rgb, is_mosaic=raw.is_mosaic,
            n_tiles=raw.n_tiles, bit_depth=raw.bit_depth, adapter=self.name, extra=raw.extra,
        )
