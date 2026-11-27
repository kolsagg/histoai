"""Compute device selection (MPS / CUDA / CPU) without a hard torch dependency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DeviceName = Literal["mps", "cuda", "cpu"]


@dataclass(frozen=True)
class DeviceInfo:
    name: DeviceName
    reason: str
    torch_version: str | None = None


def select_device(prefer: str = "auto") -> DeviceInfo:
    """Pick the best available device.

    ``prefer`` is ``auto`` (CUDA > MPS > CPU) or a specific name. A requested device that is
    unavailable falls back to CPU, and ``reason`` says so (recorded in run snapshots).
    """
    prefer = prefer.lower()
    if prefer not in {"auto", "mps", "cuda", "cpu"}:
        raise ValueError(f"Unknown device {prefer!r}; use auto, mps, cuda or cpu.")
    try:
        import torch
    except ImportError:
        return DeviceInfo("cpu", "torch not installed")

    version = str(torch.__version__)
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    if prefer == "cpu":
        return DeviceInfo("cpu", "requested", version)
    if prefer in {"auto", "cuda"} and cuda_ok:
        return DeviceInfo("cuda", "available", version)
    if prefer in {"auto", "mps"} and mps_ok:
        return DeviceInfo("mps", "available", version)
    if prefer == "auto":
        return DeviceInfo("cpu", "no GPU backend available", version)
    return DeviceInfo("cpu", f"{prefer} requested but unavailable", version)
