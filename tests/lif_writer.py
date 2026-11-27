"""Minimal Leica .lif writer for tests (2D, multi-channel, optional tile mosaic).

Real LAS X files carry far more metadata; this produces only the structure that readlif and
bioio-lif parse, so both adapters can be exercised end-to-end before real files arrive.
"""

from __future__ import annotations

import struct
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

_LUTS = ("Green", "Red", "Blue", "Gray", "Cyan", "Magenta")


def _image_xml(name: str, mem_id: str, data: np.ndarray, px_um: float, luts: list[str],
               tiles: list[tuple[int, int, float, float]] | None) -> str:
    m, c, h, w = data.shape
    bps = data.dtype.itemsize
    plane = h * w * bps
    chans = "".join(
        f'<ChannelDescription DataType="0" ChannelTag="0" Resolution="{8 * bps}" '
        f'NameOfMeasuredQuantity="" Min="0" Max="{2 ** (8 * bps) - 1}" Unit="" '
        f'LUTName={quoteattr(luts[i])} IsLUTInverted="0" BytesInc="{i * plane}" BitInc="0"/>'
        for i in range(c)
    )
    dims = (
        f'<DimensionDescription DimID="1" NumberOfElements="{w}" Origin="0" '
        f'Length="{(w - 1) * px_um * 1e-6!r}" Unit="m" BitInc="0" BytesInc="{bps}"/>'
        f'<DimensionDescription DimID="2" NumberOfElements="{h}" Origin="0" '
        f'Length="{(h - 1) * px_um * 1e-6!r}" Unit="m" BitInc="0" BytesInc="{w * bps}"/>'
    )
    attach = ""
    if m > 1:
        dims += (f'<DimensionDescription DimID="10" NumberOfElements="{m}" Origin="0" '
                 f'Length="0" Unit="" BitInc="0" BytesInc="{c * plane}"/>')
        tl = "".join(f'<Tile FieldX="{fx}" FieldY="{fy}" PosX="{px!r}" PosY="{py!r}"/>'
                     for fx, fy, px, py in (tiles or []))
        attach = f'<Attachment Name="TileScanInfo" Application="LAS AF">{tl}</Attachment>'
    return (
        f'<Element Name={quoteattr(name)} Visibility="1" CopyOption="1" UniqueID="x">'
        f'<Data><Image TextDescription=""><ImageDescription><Channels>{chans}</Channels>'
        f'<Dimensions>{dims}</Dimensions></ImageDescription>{attach}</Image></Data>'
        f'<Memory Size="{data.nbytes}" MemoryBlockID="{mem_id}"/><Children/></Element>'
    )


def write_lif(path: Path, series: list[dict]) -> None:
    """``series`` items: {name, data (M,C,Y,X) or (C,Y,X), px_um, luts?, tiles?}."""
    blocks: list[tuple[str, bytes]] = [("MemBlock_root", b"")]
    elems = []
    for i, s in enumerate(series):
        data = s["data"]
        if data.ndim == 3:
            data = data[None]
        mem_id = f"MemBlock_{i + 1}"
        luts = s.get("luts") or list(_LUTS[: data.shape[1]])
        elems.append(_image_xml(s["name"], mem_id, data, s["px_um"], luts, s.get("tiles")))
        blocks.append((mem_id, np.ascontiguousarray(data).tobytes()))
    xml = (
        '<LMSDataContainerHeader Version="2"><Element Name="test" Visibility="1" '
        'CopyOption="1" UniqueID="root"><Data><Experiment IsSavedFlag="1"/></Data>'
        '<Memory Size="0" MemoryBlockID="MemBlock_root"/>'
        f'<Children>{"".join(elems)}</Children></Element></LMSDataContainerHeader>'
    )
    xml_b = xml.encode("utf-16-le")
    with Path(path).open("wb") as f:
        f.write(struct.pack("<ii", 0x70, len(xml_b) + 5))
        f.write(b"\x2a" + struct.pack("<i", len(xml) ) + xml_b)
        for mem_id, payload in blocks:
            mid = mem_id.encode("utf-16-le")
            f.write(struct.pack("<ii", 0x70, 0))
            f.write(b"\x2a" + struct.pack("<q", len(payload)))
            f.write(b"\x2a" + struct.pack("<i", len(mem_id)) + mid)
            f.write(payload)
