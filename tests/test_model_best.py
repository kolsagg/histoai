"""Model kaydında ``best`` işaretçisi (#11, C17): yalnız kapıdan geçen model ilerletir."""

from __future__ import annotations

from pathlib import Path

import pytest

from histoai.hitl.registry import ModelRegistry, is_registry_ref


@pytest.fixture(autouse=True)
def _key(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # best.json onay anahtarıyla imzalanır; anahtar gerçek ev klasörüne yazılmasın
    from histoai.proposals.approval import sign

    monkeypatch.setenv("HISTOAI_APPROVAL_KEY", str(tmp_path_factory.mktemp("key") / "approval.key"))
    sign({}, create_key=True)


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


def test_default_resolves_to_best(reg: ModelRegistry) -> None:
    reg.advance_best("wga_ib4/heart/v002", "geçti")
    assert reg.resolve("wga_ib4/heart/default").version == "v002"
    assert is_registry_ref("registry:wga_ib4/heart/default")


def test_best_without_any_passed_model_is_an_error(reg: ModelRegistry) -> None:
    with pytest.raises(KeyError):
        reg.resolve("wga_ib4/heart/best")


def test_default_without_best_is_an_error_never_latest(reg: ModelRegistry) -> None:
    with pytest.raises(KeyError):
        reg.resolve("wga_ib4/heart/default")


def test_resolve_model_default_falls_back_to_builtin(reg: ModelRegistry) -> None:
    from histoai.hitl.cellpose_backend import resolve_model

    r = resolve_model("wga_ib4/heart/default", reg)
    assert (r.kind, r.pretrained) == ("builtin", "cyto3")
    reg.advance_best("wga_ib4/heart/v002", "geçti")
    r = resolve_model("wga_ib4/heart/default", reg)
    assert r.kind == "registry" and r.version.version == "v002"


def test_cellpose_params_default_to_best_pinned(reg: ModelRegistry, monkeypatch: pytest.MonkeyPatch) -> None:
    from histoai.hitl.registry import ENV_MODELS_DIR
    from histoai.plugins.wga_ib4.params import WgaSegmentationParams

    monkeypatch.setenv(ENV_MODELS_DIR, str(reg.root))
    assert WgaSegmentationParams(backend="cellpose").cellpose_model == "cyto3"  # kapıdan geçen yok
    reg.advance_best("wga_ib4/heart/v002", "geçti")
    assert WgaSegmentationParams(backend="cellpose").cellpose_model == "wga_ib4/heart/v002"
    assert WgaSegmentationParams(backend="cellpose", cellpose_model="cyto2").cellpose_model == "cyto2"
    assert WgaSegmentationParams().cellpose_model is None  # klasik arka uç


def _best_file(reg: ModelRegistry) -> Path:
    return reg.root / "wga_ib4" / "heart" / "best.json"


def test_agent_written_best_json_is_ignored(reg: ModelRegistry, caplog: pytest.LogCaptureFixture) -> None:
    # ajan dosya aracıyla best.json yazarsa (ya da eski sürümün imzasız dosyası) kapıdan geçmemiş model
    # varsayılan olmaz: best yok sayılır, analiz yerleşik cyto3'e döner (D1)
    from histoai.hitl.cellpose_backend import default_model_spec

    _best_file(reg).write_text('{"version": "v002"}')
    with caplog.at_level("WARNING"):
        assert reg.best("wga_ib4", "heart") is None
    assert default_model_spec("wga_ib4", "heart", reg) == "cyto3"
    assert "signature" in caplog.text


def test_signed_best_json_edited_to_another_version_is_ignored(reg: ModelRegistry) -> None:
    import json

    reg.advance_best("wga_ib4/heart/v001", "geçti")
    assert reg.best("wga_ib4", "heart").version == "v001"
    f = _best_file(reg)
    f.write_text(json.dumps({**json.loads(f.read_text()), "version": "v003"}))
    assert reg.best("wga_ib4", "heart") is None


def test_best_json_copied_to_another_organ_is_ignored(reg: ModelRegistry, tmp_path: Path) -> None:
    # imza boya/organ/sürüme ve ağırlık özetine bağlı: başka bir kayda kopyalanan imzalı dosya geçmez
    w = tmp_path / "m.bin"
    w.write_bytes(b"m")
    reg.register("wga_ib4", "muscle", w, {}, move=False)
    reg.advance_best("wga_ib4/heart/v001", "geçti")
    (reg.root / "wga_ib4" / "muscle" / "best.json").write_text(_best_file(reg).read_text())
    assert reg.best("wga_ib4", "muscle") is None


def test_analysis_of_a_project_sheet_uses_the_project_registry_best(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    # ajanın kabuğundan, başka bir çalışma klasöründe: analiz projenin 03_models kaydındaki best'i kullanır,
    # ./models'i değil (D2)
    import json

    import fake_cellpose
    from typer.testing import CliRunner

    import histoai.core.engine  # noqa: F401 - sahte torch'tan önce yüklensin (array kütüphaneleri torch'u yoklar)
    from histoai.cli import app
    from histoai.fixtures import SectionParams, write_fixture_set
    from histoai.hitl.registry import ENV_MODELS_DIR
    from histoai.ui.core import ProjectPaths

    fake_cellpose.install(monkeypatch)
    monkeypatch.delenv(ENV_MODELS_DIR, raising=False)
    sheet = write_fixture_set(tmp_path / "proje", animals_per_group=1, sections_per_animal=1,
                              base=SectionParams(height_px=256, width_px=256, pixel_size_um=0.5))
    reg = ModelRegistry(ProjectPaths(sheet.parent).models)
    for i in range(2):
        w = tmp_path / f"m{i}.json"
        w.write_text(json.dumps({"fake": True}))
        reg.register("wga_ib4", "heart", w, {}, move=False)
    reg.advance_best("wga_ib4/heart/v001", "geçti")
    decoy = ModelRegistry(tmp_path / "cwd" / "models")  # ajanın açabileceği göreli kayıt: kullanılmamalı
    decoy.register("wga_ib4", "heart", w, {}, move=False)
    monkeypatch.chdir(decoy.root.parent)
    animal = sheet.read_text(encoding="utf-8").splitlines()[1].split(",")[0]
    out = tmp_path / "run"
    res = CliRunner().invoke(app, ["analyze", str(sheet), "--backend", "cellpose", "--out", str(out),
                                   "--animal", animal, "--no-live"])
    assert res.exit_code == 0, res.output
    used = json.loads((out / "params_wga_ib4.json").read_text(encoding="utf-8"))["params"]["segmentation"]
    assert used["cellpose_model"] == "wga_ib4/heart/v001"
