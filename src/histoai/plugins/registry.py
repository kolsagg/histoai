"""Plugin registry: built-ins plus third-party plugins via the ``histoai.plugins`` entry point."""

from __future__ import annotations

from importlib.metadata import entry_points

from histoai.metadata.schema import normalise_token
from histoai.plugins.base import BaseStainAnalyzer

_PLUGINS: dict[str, type[BaseStainAnalyzer]] = {}
_loaded = False


def register_plugin(cls: type[BaseStainAnalyzer]) -> type[BaseStainAnalyzer]:
    key = normalise_token(cls.key)
    if key in _PLUGINS and _PLUGINS[key] is not cls:
        raise ValueError(f"Plugin key {key!r} already registered by {_PLUGINS[key].__name__}")
    _PLUGINS[key] = cls
    return cls


def _load() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    from histoai.plugins import adipocyte_area, laminin_csa, sirius_red, wga_ib4  # noqa: F401  (built-in)

    for ep in entry_points(group="histoai.plugins"):
        register_plugin(ep.load())


def available_plugins() -> dict[str, type[BaseStainAnalyzer]]:
    _load()
    return dict(_PLUGINS)


def get_plugin(stain: str) -> type[BaseStainAnalyzer]:
    _load()
    key = normalise_token(stain)
    if key not in _PLUGINS:
        raise KeyError(f"No plugin for stain {stain!r}; available: {sorted(_PLUGINS)}")
    return _PLUGINS[key]
