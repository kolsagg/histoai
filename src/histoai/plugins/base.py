"""Stain plugin interface (preview; implemented and registered from Phase 2).

A plugin receives a lazy CZYX array with canonical channel names and calibrated pixel size,
and must return per-object/per-ROI tables in µm units, QC overlays, and its parameters.
New stains subclass this; the core engine never changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import dask.array as da
import pandas as pd
from pydantic import BaseModel

from histoai.io.models import SeriesInfo
from histoai.metadata.schema import Organ, SampleRecord


@dataclass
class AnalysisResult:
    objects: pd.DataFrame  # one row per object (cell, capillary, ...), µm units
    section_summary: dict[str, Any]  # section-level metrics; animal aggregation happens later
    qc_images: list[Path] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)


class BaseStainAnalyzer(ABC):
    key: ClassVar[str]  # matches SampleRecord.stain, e.g. "wga_ib4"
    required_channels: ClassVar[tuple[str, ...]]
    supported_organs: ClassVar[tuple[Organ, ...]]
    Params: ClassVar[type[BaseModel]]

    def __init__(self, params: BaseModel | None = None) -> None:
        self.params = params or self.Params()

    @abstractmethod
    def analyze(self, image: da.Array, info: SeriesInfo, sample: SampleRecord,
                qc_dir: Path) -> AnalysisResult:
        """Run the analysis on one section."""
