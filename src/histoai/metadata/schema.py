"""Sample sheet schema (CSV or YAML).

One row = one tissue section image (a file + a series inside it). Statistical unit is the
animal: sections/ROIs are technical replicates and must be aggregated per animal before any
group comparison. The sheet enforces the invariants that make that possible:

* ``(animal_id, organ, stain, section_id)`` is unique,
* every animal has exactly one genotype and one condition across all its rows,
* each ``(file, series)`` image is referenced once.

``stain`` is a free, normalised string (not an enum) so a new stain plugin never requires a
schema change; it is validated against the plugin registry at analysis time.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ORGAN_ALIASES: dict[str, str] = {
    "heart": "heart", "lv": "heart", "ventricle": "heart", "myocardium": "heart",
    "quad": "quad", "quads": "quad", "quadriceps": "quad", "skeletal_muscle": "quad",
    "adipose": "adipose", "fat": "adipose", "wat": "adipose", "ewat": "adipose",
    "iwat": "adipose", "gwat": "adipose", "bat": "adipose", "scwat": "adipose",
}
_DEPOT_FROM_ORGAN = {"ewat": "eWAT", "iwat": "iWAT", "gwat": "gWAT", "bat": "BAT", "scwat": "scWAT"}


class Organ(StrEnum):
    HEART = "heart"
    QUAD = "quad"
    ADIPOSE = "adipose"


def normalise_token(value: str) -> str:
    """'Sirius Red' / 'sirius-red' -> 'sirius_red'; 'WGA+IB4' -> 'wga_ib4'."""
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


class SampleRecord(BaseModel):
    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    animal_id: str = Field(min_length=1)
    genotype: str = Field(min_length=1, description="e.g. WT, Musclin-KO")
    condition: str = Field(min_length=1, description="e.g. Chow, HFpEF (HFD+L-NAME)")
    organ: Organ
    stain: str = Field(min_length=1, description="Normalised plugin key, e.g. wga_ib4")
    section_id: str = Field(min_length=1)
    file: Path
    series: str | None = Field(
        default=None, description="Series name or integer index inside the file; None = only series"
    )
    depot: str | None = Field(default=None, description="Adipose depot (eWAT, iWAT, BAT ...)")
    channel_order: list[str] | None = Field(
        default=None,
        description="Canonical channel names in acquisition order, e.g. WGA,IB4,DAPI. "
        "Overrides name-based matching when Leica channel names are just LUT colours.",
    )
    roi_mask: Path | None = Field(
        default=None, description="Optional label image (any resolution, same aspect ratio): "
        "1 = perivascular region, 2 = exclude (folds, artefacts). Used by region-aware plugins.")
    pixel_size_um: float | None = Field(
        default=None, gt=0, description="Manual calibration override; recorded as such."
    )

    @model_validator(mode="before")
    @classmethod
    def _organ_and_depot(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("organ"), str):
            key = normalise_token(data["organ"])
            if key not in _ORGAN_ALIASES:
                raise ValueError(f"Unknown organ {data['organ']!r}; expected heart, quad or adipose")
            if key in _DEPOT_FROM_ORGAN and not data.get("depot"):
                data = {**data, "depot": _DEPOT_FROM_ORGAN[key]}
            data = {**data, "organ": _ORGAN_ALIASES[key]}
        return data

    @field_validator("stain")
    @classmethod
    def _norm_stain(cls, v: str) -> str:
        return normalise_token(v)

    @field_validator("animal_id", "section_id", "series", mode="before")
    @classmethod
    def _as_str(cls, v: Any) -> Any:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        return str(v).strip() or None

    @field_validator("channel_order", mode="before")
    @classmethod
    def _split_channels(cls, v: Any) -> Any:
        if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
            return None
        if isinstance(v, str):
            return [c.strip() for c in re.split(r"[,;|]", v) if c.strip()]
        return v

    @property
    def group(self) -> str:
        return f"{self.genotype} | {self.condition}"

    @property
    def series_selector(self) -> int | str | None:
        if self.series is None:
            return None
        return int(self.series) if self.series.isdigit() else self.series


class SampleSheet(BaseModel):
    samples: list[SampleRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def _invariants(self) -> SampleSheet:
        errors: list[str] = []
        keys = Counter((s.animal_id, s.organ, s.stain, s.section_id) for s in self.samples)
        errors += [f"duplicate section {k}" for k, n in keys.items() if n > 1]

        images = Counter((str(s.file), s.series) for s in self.samples)
        errors += [f"image {k} listed {n} times" for k, n in images.items() if n > 1]

        per_animal: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for s in self.samples:
            per_animal[s.animal_id].add((s.genotype, s.condition))
        errors += [
            f"animal {a} has conflicting genotype/condition {sorted(v)}"
            for a, v in per_animal.items() if len(v) > 1
        ]
        if errors:
            raise ValueError("Sample sheet invalid:\n  " + "\n  ".join(errors))
        return self

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, path: Path) -> SampleSheet:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in {".csv", ".tsv"}:
            df = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", dtype=str,
                             keep_default_na=False, comment="#")
            return cls.from_frame(df, base_dir=path.parent)
        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(path.read_text())
            return cls.from_records(data["samples"] if isinstance(data, dict) else data, base_dir=path.parent)
        raise ValueError(f"Unsupported sample sheet format: {path.suffix}")

    @classmethod
    def from_frame(cls, df: pd.DataFrame, base_dir: Path | None = None) -> SampleSheet:
        """Validate a table (e.g. an edited spreadsheet); empty cells mean "not set"."""
        def blank(v: Any) -> bool:
            return v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and not v.strip())
        rows = [{k: (None if blank(v) else v) for k, v in r.items()} for r in df.to_dict("records")]
        return cls.from_records(rows, base_dir=base_dir)

    @classmethod
    def from_records(cls, rows: list[dict[str, Any]], base_dir: Path | None = None) -> SampleSheet:
        sheet = cls.model_validate({"samples": rows})
        if base_dir is not None:  # relative paths are relative to the sheet, not the working directory
            for s in sheet.samples:
                if not s.file.is_absolute():
                    s.file = (Path(base_dir) / s.file).resolve()
                if s.roi_mask is not None and not s.roi_mask.is_absolute():
                    s.roi_mask = (Path(base_dir) / s.roi_mask).resolve()
        return sheet

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([s.model_dump(mode="json") for s in self.samples])

    # ---------------------------------------------------------------- queries
    def animals(self) -> pd.DataFrame:
        """One row per animal with section counts per organ/stain (the statistical units)."""
        df = self.to_frame()
        counts = (
            df.groupby(["animal_id", "genotype", "condition", "organ", "stain"])
            .size().rename("n_sections").reset_index()
        )
        return counts.sort_values(["genotype", "condition", "animal_id", "organ", "stain"],
                                  ignore_index=True)

    def filter(self, *, organ: Organ | str | None = None, stain: str | None = None) -> list[SampleRecord]:
        out = self.samples
        if organ is not None:
            out = [s for s in out if s.organ == Organ(organ)]
        if stain is not None:
            out = [s for s in out if s.stain == normalise_token(stain)]
        return out

    def missing_files(self) -> list[Path]:
        files = {s.file for s in self.samples} | {s.roi_mask for s in self.samples if s.roi_mask}
        return sorted(f for f in files if not f.exists())
