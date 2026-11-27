"""Reader-independent image metadata. Downstream code only ever sees these types."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CalibrationSource = Literal["file_metadata", "user_override"]

# Sanity window for light microscopy of tissue sections (µm per pixel).
MIN_PLAUSIBLE_UM_PER_PX = 0.02
MAX_PLAUSIBLE_UM_PER_PX = 50.0


class CalibrationError(ValueError):
    """Physical pixel size missing or implausible. Never silently assume a value."""


class PixelSize(BaseModel):
    model_config = ConfigDict(frozen=True)

    x_um: float = Field(gt=0)
    y_um: float = Field(gt=0)
    z_um: float | None = None
    source: CalibrationSource = "file_metadata"

    @property
    def area_um2(self) -> float:
        """Area of one pixel in µm²."""
        return self.x_um * self.y_um

    @property
    def is_isotropic(self) -> bool:
        return abs(self.x_um - self.y_um) / max(self.x_um, self.y_um) < 1e-3

    @classmethod
    def checked(
        cls, x_um: float | None, y_um: float | None, z_um: float | None = None,
        source: CalibrationSource = "file_metadata", where: str = "",
    ) -> PixelSize:
        """Validate a calibration read from metadata; raise rather than guess."""
        if x_um is None or y_um is None or x_um <= 0 or y_um <= 0:
            raise CalibrationError(
                f"No usable XY pixel size in metadata{f' for {where}' if where else ''} "
                f"(x={x_um}, y={y_um}). Provide --pixel-size-um explicitly; it will be "
                "recorded as a user override."
            )
        for v in (x_um, y_um):
            if not MIN_PLAUSIBLE_UM_PER_PX <= v <= MAX_PLAUSIBLE_UM_PER_PX:
                raise CalibrationError(
                    f"Implausible pixel size {v} µm/px{f' for {where}' if where else ''}; "
                    "check units in the file metadata."
                )
        return cls(x_um=x_um, y_um=y_um, z_um=z_um, source=source)


class ChannelInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int
    raw_name: str = Field(description="Name exactly as stored in the file")
    name: str = Field(description="Canonical name after alias mapping (e.g. WGA, IB4, DAPI)")
    matched_by: Literal["alias", "channel_order", "unmatched", "rgb"] = "unmatched"


class SeriesInfo(BaseModel):
    """One image (Leica 'series' / OME 'Image') inside a container file."""

    index: int
    name: str
    shape_czyx: tuple[int, int, int, int]
    dtype: str
    pixel_size: PixelSize
    channels: list[ChannelInfo]
    is_rgb: bool = False
    is_mosaic: bool = False
    n_tiles: int = 1
    bit_depth: int | None = None
    adapter: str
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def size_yx(self) -> tuple[int, int]:
        return self.shape_czyx[2], self.shape_czyx[3]

    @property
    def physical_extent_mm(self) -> tuple[float, float]:
        y, x = self.size_yx
        return y * self.pixel_size.y_um / 1000.0, x * self.pixel_size.x_um / 1000.0

    @property
    def nbytes(self) -> int:
        import numpy as np

        n = 1
        for s in self.shape_czyx:
            n *= s
        return n * np.dtype(self.dtype).itemsize

    def channel_index(self, name: str) -> int:
        for ch in self.channels:
            if ch.name.lower() == name.lower():
                return ch.index
        raise KeyError(f"Channel {name!r} not in {[c.name for c in self.channels]} ({self.name})")
