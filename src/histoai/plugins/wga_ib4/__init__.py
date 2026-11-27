"""WGA + IB4 (+ optional DAPI) plugin: cardiomyocyte CSA and capillarisation."""

from histoai.plugins.wga_ib4.params import WgaIb4Params
from histoai.plugins.wga_ib4.plugin import WgaIb4Analyzer

__all__ = ["WgaIb4Analyzer", "WgaIb4Params"]
