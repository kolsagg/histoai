"""Adapter registry and the single entry point :func:`open_image`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from histoai.io.base import ImageReader

log = logging.getLogger(__name__)

_READERS: dict[str, type[ImageReader]] = {}


def register_reader(cls: type[ImageReader]) -> type[ImageReader]:
    if cls.name in _READERS:
        raise ValueError(f"Reader {cls.name!r} already registered")
    _READERS[cls.name] = cls
    return cls


def available_readers() -> dict[str, type[ImageReader]]:
    _ensure_builtin()
    return dict(_READERS)


def _ensure_builtin() -> None:
    # Import for registration side effects; adapters guard their own optional imports.
    from histoai.io import lif_bioio, lif_readlif, ometiff  # noqa: F401


class ReaderSelectionError(RuntimeError):
    pass


def open_image(path: Path | str, reader: str = "auto", **kwargs: Any) -> ImageReader:
    """Open ``path`` with a named adapter, or try every adapter for its suffix in priority order.

    The adapters tried and why any failed are kept in ``reader.notes`` (goes into run records).
    """
    _ensure_builtin()
    path = Path(path)
    if reader != "auto":
        if reader not in _READERS:
            raise ReaderSelectionError(f"Unknown reader {reader!r}; have {sorted(_READERS)}")
        candidates: Sequence[type[ImageReader]] = [_READERS[reader]]
    else:
        name = path.name.lower()
        candidates = sorted(
            (c for c in _READERS.values() if any(name.endswith(s) for s in c.suffixes)),
            key=lambda c: c.priority,
        )
        if not candidates:
            raise ReaderSelectionError(f"No reader for {path.name}; have {sorted(_READERS)}")

    failures: list[str] = []
    for cls in candidates:
        if not cls.available():
            failures.append(f"{cls.name}: dependency not installed")
            continue
        try:
            r = cls(path, **kwargs)
            r.raw_series()  # force a metadata read so broken files fail here, not later
        except (FileNotFoundError, KeyboardInterrupt):
            raise
        except Exception as exc:  # noqa: BLE001 - we report every adapter failure
            failures.append(f"{cls.name}: {type(exc).__name__}: {exc}")
            log.warning("Reader %s failed on %s: %s", cls.name, path.name, exc)
            continue
        r.notes.extend(f"fallback: {f}" for f in failures)
        return r
    raise ReaderSelectionError(f"No reader could open {path}:\n  " + "\n  ".join(failures))
