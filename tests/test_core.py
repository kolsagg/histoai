from pathlib import Path

import pytest

from histoai.core.device import select_device
from histoai.core.provenance import RunRecord, file_fingerprint
from histoai.core.settings import Settings


def test_device_fallback() -> None:
    assert select_device("cpu").name == "cpu"
    assert select_device("auto").name in {"cpu", "mps", "cuda"}
    with pytest.raises(ValueError):
        select_device("tpu")


def test_settings_env_override(tmp_path: Path, monkeypatch) -> None:
    cfg = tmp_path / "s.yaml"
    cfg.write_text("output_dir: /a\nexport: {min_free_gb: 5}\n")
    monkeypatch.setenv("HISTOAI_OUTPUT_DIR", str(tmp_path / "ext"))
    s = Settings.load(cfg)
    assert s.output_dir == tmp_path / "ext" and s.export.min_free_gb == 5
    assert s.resolve_output_dir(Path("/cli")) == Path("/cli")


def test_fingerprint_changes_with_content(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"a" * 10)
    a = file_fingerprint(p)
    p.write_bytes(b"b" * 10)
    assert a["sha256_head_tail"] != file_fingerprint(p)["sha256_head_tail"]
    rec = RunRecord(command="t")
    rec.add_input(p)
    assert rec.write(tmp_path).exists()
