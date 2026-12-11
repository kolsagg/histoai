"""Stain plugin interface.

A plugin receives a lazy CZYX array with canonical channel names and a checked pixel size,
and returns object tables in µm units, a section summary, QC images and the exact
parameters it used. New stains subclass :class:`BaseStainAnalyzer` and register with
:func:`histoai.plugins.registry.register_plugin` (or the ``histoai.plugins`` entry point);
the core engine never changes.

Section summaries are *section-level*. Animal-level aggregation is done downstream, never
by treating sections as independent samples.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import dask.array as da
import numpy as np
import pandas as pd
from pydantic import BaseModel

from histoai.core.tiling import TileCallback, TileGrid
from histoai.io.models import SeriesInfo
from histoai.metadata.schema import Organ, SampleRecord

if TYPE_CHECKING:
    from histoai.qc.live_progress import TileProgress


class PluginError(RuntimeError):
    """A plugin cannot run on this image (missing channel, unsupported organ ...)."""


@dataclass
class AnalysisResult:
    tables: dict[str, pd.DataFrame]  # e.g. {"cells": ..., "capillaries": ...}, µm units
    section_summary: dict[str, Any]
    qc_images: list[Path] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class BaseStainAnalyzer(ABC):
    key: ClassVar[str]  # matches SampleRecord.stain, e.g. "wga_ib4"
    description: ClassVar[str] = ""
    required_channels: ClassVar[tuple[str, ...]]
    optional_channels: ClassVar[tuple[str, ...]] = ()
    supported_organs: ClassVar[tuple[Organ, ...]]
    Params: ClassVar[type[BaseModel]]
    key_metrics: ClassVar[dict[str, str]] = {}
    """Animal-level readouts exported as Prism tables and used for inter-organ correlations:
    column name in the animal table (a section metric, or ``<ratio>_pooled``) -> axis label."""
    ratio_metrics: ClassVar[dict[str, tuple[str, str, float]]] = {}
    """Section metrics that are ratios: name -> (numerator, denominator, factor). Animal-level
    aggregation reports them both as the mean of section values and pooled
    (factor * sum(numerator) / sum(denominator))."""

    def __init__(self, params: BaseModel | dict[str, Any] | None = None) -> None:
        if params is None:
            self.params = self.Params()
        elif isinstance(params, dict):
            self.params = self.Params.model_validate(params)
        else:
            self.params = params
        self.live: TileProgress | None = None
        """Set by the engine while a section runs; plugins report tiled passes through
        :meth:`tile_hook` so the live preview can paint finished tiles. ``None`` = off."""

    def tile_hook(self, stage: str, grid: TileGrid, *, paint: bool = True) -> TileCallback | None:
        """``on_tile`` callback for :func:`histoai.core.tiling.run_tiled` (``None`` when no live
        preview is attached). ``paint=False`` for secondary passes: counters only."""
        live = self.live
        if live is None:
            return None
        live.begin_stage(stage, grid.n_tiles, paint=paint)

        def on_tile(tile, n_objects: int, empty: bool) -> None:  # noqa: ANN001
            live.tile_done(tile.core, n_objects, empty)

        return on_tile

    def channel_names(self) -> dict[str, str]:
        """Role -> canonical channel name. Override when params rename channels."""
        return {c: c for c in (*self.required_channels, *self.optional_channels)}

    def check(self, info: SeriesInfo, sample: SampleRecord) -> list[str]:
        """Validate inputs; return the optional channels that are present."""
        if sample.organ not in self.supported_organs:
            raise PluginError(f"{self.key} does not support organ {sample.organ}")
        names = {c.name.lower() for c in info.channels}
        roles = self.channel_names()
        missing = [roles[r] for r in self.required_channels if roles[r].lower() not in names]
        if missing:
            raise PluginError(
                f"{self.key}: channels {missing} not found in {[c.name for c in info.channels]} "
                f"({info.name}). Set channel_order in the sample sheet."
            )
        return [r for r in self.optional_channels if roles[r].lower() in names]

    @abstractmethod
    def analyze(self, image: da.Array, info: SeriesInfo, sample: SampleRecord,
                out_dir: Path) -> AnalysisResult:
        """Run on one section. ``image`` is lazy CZYX; never call ``.compute()`` on all of it."""

    # ------------------------------------------------------------------ HITL (Phase 4)
    hitl_target: ClassVar[str | None] = None
    """Name of the instance-label layer this plugin can export for human correction (e.g.
    ``"cells"``), or None if the plugin has no correctable instance segmentation."""

    def hitl_predictor(self, image: da.Array, info: SeriesInfo,
                       sample: SampleRecord) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        """Return ``(predict, description)``: ``predict`` maps a (C, Y, X) crop of this section
        to an int32 label image, using thresholds calibrated on the whole section exactly as
        :meth:`analyze` does."""
        raise PluginError(f"{self.key} has no correctable instance segmentation for HITL")

    @classmethod
    def hitl_crop_predictor(cls, model: str, channels: list[str], pixel_um: float,
                            params: dict[str, Any] | None = None) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        """Predictor for already-cropped (C, Y, X) images (evaluation). ``model`` names a
        backend/model in the plugin's own terms (e.g. ``classical``, ``cyto3``, ``wga_ib4/heart/v002``)."""
        raise PluginError(f"{cls.key} has no correctable instance segmentation for HITL")

    @classmethod
    def hitl_model_input(cls, channels: list[str],
                         params: dict[str, Any] | None = None) -> Callable[[np.ndarray], np.ndarray] | None:
        """Map a (C, Y, X) crop to the single 2-D image a Cellpose model is trained on and later
        sees in :meth:`analyze`. None = train on the channel named in the training config."""
        return None
