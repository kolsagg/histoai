"""Stain plugins (one per staining modality)."""

from histoai.plugins.base import AnalysisResult, BaseStainAnalyzer, PluginError
from histoai.plugins.registry import available_plugins, get_plugin, register_plugin

__all__ = ["AnalysisResult", "BaseStainAnalyzer", "PluginError", "available_plugins",
           "get_plugin", "register_plugin"]
