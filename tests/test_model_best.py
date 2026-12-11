"""Model kaydında ``best`` işaretçisi (#11, C17): yalnız kapıdan geçen model ilerletir."""

from __future__ import annotations

from pathlib import Path

import pytest

from histoai.hitl.registry import ModelRegistry, is_registry_ref


@pytest.fixture
def reg(tmp_path: Path) -> ModelRegistry:
    r = ModelRegistry(tmp_path / "models")
    for i in range(3):
        w = tmp_path / f"w{i}.bin"
        w.write_bytes(bytes([i]))
        r.register("wga_ib4", "heart", w, {}, move=False)
    return r


def test_failed_gate_does_not_move_best_but_latest_moves(reg: ModelRegistry) -> None:
    assert reg.advance_best("wga_ib4/heart/v001", "geçti")
    for decision in ("kaldı", "veri yetmiyor"):
        assert not reg.advance_best("wga_ib4/heart/v003", decision)
    assert reg.resolve("wga_ib4/heart/best").version == "v001"
    assert reg.resolve("wga_ib4/heart/latest").version == "v003"


def test_passed_gate_advances_best(reg: ModelRegistry) -> None:
    reg.advance_best("wga_ib4/heart/v001", "geçti")
    assert reg.advance_best("wga_ib4/heart/v002", "geçti")
    assert reg.resolve("wga_ib4/heart/best").version == "v002"


def test_default_resolves_to_best_else_latest(reg: ModelRegistry, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="histoai.hitl.registry"):
        assert reg.resolve("wga_ib4/heart/default").version == "v003"
    assert "falls back to latest" in caplog.text
    reg.advance_best("wga_ib4/heart/v002", "geçti")
    assert reg.resolve("wga_ib4/heart/default").version == "v002"
    assert is_registry_ref("registry:wga_ib4/heart/default")


def test_best_without_any_passed_model_is_an_error(reg: ModelRegistry) -> None:
    with pytest.raises(KeyError):
        reg.resolve("wga_ib4/heart/best")
