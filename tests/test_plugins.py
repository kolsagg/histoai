import pytest

from histoai.io.models import ChannelInfo, PixelSize, SeriesInfo
from histoai.metadata import SampleRecord
from histoai.plugins import PluginError, available_plugins, get_plugin, register_plugin
from histoai.plugins.wga_ib4 import WgaIb4Analyzer, WgaIb4Params


def _info(names):
    return SeriesInfo(index=0, name="s", shape_czyx=(len(names), 1, 64, 64), dtype="uint16",
                      pixel_size=PixelSize(x_um=0.5, y_um=0.5), adapter="test",
                      channels=[ChannelInfo(index=i, raw_name=n, name=n) for i, n in enumerate(names)])


def _sample(organ="heart"):
    return SampleRecord(animal_id="M1", genotype="WT", condition="Chow", organ=organ,
                        stain="WGA+IB4", section_id="S1", file="x.tif")


def test_registry_lookup() -> None:
    assert get_plugin("WGA + IB4") is WgaIb4Analyzer
    assert "wga_ib4" in available_plugins()
    with pytest.raises(KeyError, match="No plugin"):
        get_plugin("masson_trichrome")
    register_plugin(WgaIb4Analyzer)  # idempotent

    class Clash(WgaIb4Analyzer):
        pass

    with pytest.raises(ValueError, match="already registered"):
        register_plugin(Clash)


def test_input_checks() -> None:
    a = WgaIb4Analyzer()
    assert a.check(_info(["WGA", "IB4", "DAPI"]), _sample()) == ["DAPI"]
    assert a.check(_info(["WGA", "IB4"]), _sample()) == []
    with pytest.raises(PluginError, match="channel_order"):
        a.check(_info(["Green", "Red"]), _sample())
    with pytest.raises(PluginError, match="organ"):
        a.check(_info(["WGA", "IB4"]), _sample("quad"))


def test_params_strict_and_partial() -> None:
    p = WgaIb4Analyzer({"filters": {"max_aspect_ratio": 1.8}}).params
    assert isinstance(p, WgaIb4Params) and p.filters.max_aspect_ratio == 1.8
    # untouched keys keep the WGA/IB4 defaults (not the generic CardiomyocyteFilters ones)
    assert p.filters.min_area_um2 == 100 and p.filters.min_enclosing_circle_fill == 0.48
    with pytest.raises(Exception, match="extra"):
        WgaIb4Analyzer({"filters": {"max_aspect": 1.8}})  # typo must not pass silently


def test_cellpose_backend_reports_missing_dependency() -> None:
    pytest.importorskip("numpy")
    try:
        import cellpose  # noqa: F401
        pytest.skip("cellpose installed")
    except ImportError:
        pass
    from histoai.plugins.wga_ib4.segment import CellposeCardiomyocyteSegmenter

    with pytest.raises(PluginError, match=r"\[ml\]"):
        CellposeCardiomyocyteSegmenter(WgaIb4Params().segmentation, 0.5, 0, "cpu")
