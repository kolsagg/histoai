"""Image I/O behind one adapter interface.

    from histoai.io import open_image
    with open_image("slide.lif", channel_order=["WGA", "IB4", "DAPI"]) as r:
        info = r.get_series("TileScan 1/Merged")
        wga = r.get_dask("TileScan 1/Merged", channels=["WGA"])  # lazy CZYX
"""

from histoai.io.base import ImageReader, RawSeries
from histoai.io.channels import ChannelMapper
from histoai.io.models import CalibrationError, ChannelInfo, PixelSize, SeriesInfo
from histoai.io.registry import available_readers, open_image, register_reader

__all__ = [
    "CalibrationError", "ChannelInfo", "ChannelMapper", "ImageReader", "PixelSize",
    "RawSeries", "SeriesInfo", "available_readers", "open_image", "register_reader",
]
