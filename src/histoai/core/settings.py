"""User/environment settings.

Large outputs (OME-Zarr, caches) must never land on the internal SSD by accident, so
there is deliberately no silent default for ``output_dir``: it comes from (highest wins)

1. an explicit CLI flag,
2. the ``HISTOAI_OUTPUT_DIR`` / ``HISTOAI_CACHE_DIR`` environment variables,
3. a settings YAML (``--settings`` or ``./configs/histoai.yaml``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

ENV_OUTPUT_DIR = "HISTOAI_OUTPUT_DIR"
ENV_CACHE_DIR = "HISTOAI_CACHE_DIR"
DEFAULT_SETTINGS_PATH = Path("configs/histoai.yaml")


class ExportSettings(BaseModel):
    ome_zarr: bool = Field(
        default=False,
        description="Convert inputs to OME-Zarr before analysis. Off by default: analysis "
        "reads .lif lazily, conversion is an explicit opt-in.",
    )
    pyramid_levels: int = Field(default=4, ge=1, le=10)
    chunk_yx: int = Field(default=1024, ge=64)
    min_free_gb: float = Field(
        default=20.0, ge=0, description="Refuse to write if the target disk would drop below this."
    )


class Settings(BaseModel):
    output_dir: Path | None = None
    cache_dir: Path | None = None
    device: str = "auto"
    reader: str = "auto"
    channels_config: Path | None = Field(
        default=None, description="YAML with channel alias patterns (see configs/channels.yaml)."
    )
    export: ExportSettings = Field(default_factory=ExportSettings)

    @classmethod
    def load(cls, path: Path | None = None) -> Settings:
        data: dict[str, Any] = {}
        p = path if path is not None else DEFAULT_SETTINGS_PATH
        if p.exists():
            data = yaml.safe_load(p.read_text()) or {}
        elif path is not None:
            raise FileNotFoundError(f"Settings file not found: {p}")
        settings = cls.model_validate(data)
        if env := os.environ.get(ENV_OUTPUT_DIR):
            settings.output_dir = Path(env)
        if env := os.environ.get(ENV_CACHE_DIR):
            settings.cache_dir = Path(env)
        return settings

    def resolve_output_dir(self, cli_value: Path | None) -> Path:
        out = cli_value or self.output_dir
        if out is None:
            raise ValueError(
                "No output directory given. Pass --out, set "
                f"{ENV_OUTPUT_DIR}, or set output_dir in {DEFAULT_SETTINGS_PATH}. "
                "(There is no default so large scans never fill the internal SSD by accident.)"
            )
        return out.expanduser()
