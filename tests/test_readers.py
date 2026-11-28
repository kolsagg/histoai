from pathlib import Path

import dask.array as da
import numpy as np
import pytest

from histoai.io import CalibrationError, ChannelMapper, PixelSize, open_image
from histoai.io.mosaic import grid_step_px, stitch_grid
from histoai.io.registry import ReaderSelectionError
from histoai.metadata import SampleSheet


def _ometiff(study: Path) -> Path:
    return SampleSheet.load(study).samples[0].file


def test_ometiff_lazy_and_calibrated(study: Path) -> None:
    with open_image(_ometiff(study)) as r:
        assert r.name == "ometiff"
        infos = r.series()
        assert [i.name for i in infos] == ["Section 1", "Section 2"]
        info = r.get_series("Section 2")
        assert info.pixel_size == PixelSize(x_um=0.5, y_um=0.5)
        assert info.shape_czyx == (3, 1, 512, 512)
        assert [c.name for c in info.channels] == ["WGA", "IB4", "DAPI"]  # via aliases
        arr = r.get_dask("Section 2", channels=["IB4"])
        assert isinstance(arr, da.Array) and arr.shape == (1, 1, 512, 512)
        assert arr.chunksize[-1] < 512  # tiled, not one big block
        assert r.get_dask(1, preview_level=2).shape[-2:] == (128, 128)


def test_series_selection_errors(study: Path) -> None:
    with open_image(_ometiff(study)) as r:
        with pytest.raises(ValueError, match="2 series"):
            r.get_series(None)
        with pytest.raises(KeyError):
            r.get_series("nope")


def test_channel_order_and_lut_names() -> None:
    m = ChannelMapper()
    lut = m.resolve(["Green", "Red", "Gray"])
    assert [c.matched_by for c in lut] == ["unmatched"] * 3
    ordered = m.resolve(["Green", "Red", "Gray"], channel_order=["WGA", "IB4", "DAPI"])
    assert [c.name for c in ordered] == ["WGA", "IB4", "DAPI"]
    with pytest.raises(ValueError, match="channel_order has 2"):
        m.resolve(["Green", "Red", "Gray"], channel_order=["WGA", "IB4"])
    with pytest.raises(ValueError, match="Several channels"):
        m.resolve(["WGA 488", "wga copy"])


def test_calibration_never_guessed() -> None:
    with pytest.raises(CalibrationError):
        PixelSize.checked(None, None)
    with pytest.raises(CalibrationError, match="Implausible"):
        PixelSize.checked(500.0, 500.0)  # e.g. nm stored as µm


def test_pixel_override_recorded(study: Path) -> None:
    with open_image(_ometiff(study), pixel_size_override_um=0.65) as r:
        px = r.get_series(0).pixel_size
        assert px.x_um == 0.65 and px.source == "user_override"


def test_unknown_suffix(tmp_path: Path) -> None:
    p = tmp_path / "x.czi"
    p.write_bytes(b"0")
    with pytest.raises(ReaderSelectionError):
        open_image(p)


@pytest.mark.parametrize("reader", ["bioio-lif", "readlif"])
def test_lif_adapters_plain_series(lif_file: dict, reader: str) -> None:
    pytest.importorskip("bioio_lif" if reader == "bioio-lif" else "readlif")
    with open_image(lif_file["path"], reader=reader,
                    channel_order=["WGA", "IB4", "DAPI"]) as r:
        info = r.get_series("Section 1")
        assert info.adapter == reader
        assert info.pixel_size.x_um == pytest.approx(0.4)
        assert [c.raw_name for c in info.channels] == ["Green", "Red", "Gray"]
        assert [c.name for c in info.channels] == ["WGA", "IB4", "DAPI"]
        data = r.get_dask("Section 1").compute()
        np.testing.assert_array_equal(data[:, 0], lif_file["plain"])


def test_lif_auto_prefers_bioio(lif_file: dict) -> None:
    pytest.importorskip("bioio_lif")
    with open_image(lif_file["path"]) as r:
        assert r.name == "bioio-lif"
        assert len(r.series()) == 2


def test_readlif_mosaic_uses_stage_positions(lif_file: dict) -> None:
    pytest.importorskip("readlif")
    tiles, (sy, sx) = lif_file["tiles"], lif_file["step_yx"]
    with open_image(lif_file["path"], reader="readlif") as r:
        info = r.get_series("TileScan 1")
        assert info.is_mosaic and info.n_tiles == 4
        assert info.shape_czyx == (2, 1, sy + 50, sx + 60)
        m = r.get_dask("TileScan 1").compute()[:, 0]
    np.testing.assert_array_equal(m[:, :sy, :sx], tiles[0][:, :sy, :sx])
    np.testing.assert_array_equal(m[:, sy:, sx:], tiles[3])


def test_stitch_grid_pure() -> None:
    t = [da.full((1, 10, 12), i, dtype=np.uint16) for i in range(4)]
    fields = [(0, 0), (1, 0), (0, 1), (1, 1)]
    out = stitch_grid(t, fields, (8, 10)).compute()
    assert out.shape == (1, 18, 22)
    assert out[0, 0, 0] == 0 and out[0, 0, 21] == 1 and out[0, 17, 0] == 2 and out[0, 17, 21] == 3
    assert grid_step_px([0, 0, 5.0, 5.0], [0, 0, 1, 1], tile_len=12) == 5
    assert grid_step_px([0, 50.0], [0, 1], tile_len=12) == 12  # implausible -> no overlap
