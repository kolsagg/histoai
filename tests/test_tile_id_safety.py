import numpy as np
import pytest

from histoai.smart_roi import ROIMemory

RGB = np.full((32, 32, 3), 200, dtype=np.uint8)


@pytest.mark.parametrize("bad", ["../evil", "..\\evil", "/etc/x", "C:\\x", "a/b", "..", "", "sub/../../x"])
def test_kotu_karo_kimligi_klasor_disina_yazamaz(tmp_path, bad):
    mem = ROIMemory(tmp_path / "crops")
    with pytest.raises(ValueError):
        mem.add_feedback(bad, "s", True, "r", RGB)
    assert not list(tmp_path.rglob("evil*")) and not (tmp_path / "x.png").exists()
    assert mem.entries == []


def test_normal_karo_kimligi_ayni_dosya_adi(tmp_path):
    mem = ROIMemory(tmp_path / "crops")
    e = mem.add_feedback("sec1_ROI-2__g0003", "s", True, "r", RGB)
    assert (tmp_path / "crops" / "memory_thumbs" / "sec1_ROI-2__g0003.png").is_file()
    assert e.thumb_path.endswith("sec1_ROI-2__g0003.png")
