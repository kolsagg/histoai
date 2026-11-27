"""Run snapshots: every command writes a JSON record of exactly what it did."""

from __future__ import annotations

import hashlib
import json
import platform as _platform
import sys
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

import histoai

_TRACKED_PACKAGES = (
    "numpy", "dask", "zarr", "tifffile", "scikit-image", "scipy", "pydantic",
    "bioio", "bioio-lif", "readlif", "torch", "cellpose",
)

_FINGERPRINT_CHUNK = 1 << 20  # 1 MiB


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _TRACKED_PACKAGES:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out


def file_fingerprint(path: Path) -> dict[str, Any]:
    """Fast identity for multi-GB files: size + sha256 of the first and last MiB.

    Not a full checksum (that would take minutes on tile scans); it detects swapped or
    re-exported files, which is what reproducibility needs here.
    """
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as fh:
        h.update(fh.read(_FINGERPRINT_CHUNK))
        if size > 2 * _FINGERPRINT_CHUNK:
            fh.seek(-_FINGERPRINT_CHUNK, 2)
            h.update(fh.read(_FINGERPRINT_CHUNK))
    return {"path": str(path.resolve()), "size_bytes": size, "sha256_head_tail": h.hexdigest()}


class RunRecord(BaseModel):
    command: str
    histoai_version: str = histoai.__version__
    started_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    python: str = Field(default_factory=lambda: sys.version.split()[0])
    platform: str = Field(default_factory=_platform.platform)
    machine: str = Field(default_factory=_platform.machine)
    packages: dict[str, str | None] = Field(default_factory=package_versions)
    parameters: dict[str, Any] = Field(default_factory=dict)
    inputs: list[dict[str, Any]] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def add_input(self, path: Path) -> None:
        self.inputs.append(file_fingerprint(path) if path.is_file() else {"path": str(path)})

    def write(self, out_dir: Path, stem: str | None = None) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = out_dir / f"{stem or self.command}_run_{ts}.json"
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=2, default=str))
        return path
