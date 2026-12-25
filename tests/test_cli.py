import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from typer.testing import CliRunner

from histoai.cli import app
from histoai.metadata import SampleSheet

runner = CliRunner()


def test_inspect_writes_qc_and_run_record(study: Path, tmp_path: Path) -> None:
    f = SampleSheet.load(study).samples[0].file
    res = runner.invoke(app, ["inspect", str(f), "--out", str(tmp_path), "--dump-xml"])
    assert res.exit_code == 0, res.output
    assert "2 series via 'ometiff'" in res.output and "0.5000 x 0.5000 µm" in res.output
    assert len(list(tmp_path.glob("*.qc.png"))) == 2
    assert list(tmp_path.glob("*.metadata.xml"))
    rec = json.loads(next(tmp_path.glob("inspect_run_*.json")).read_text())
    assert rec["inputs"][0]["size_bytes"] > 0 and rec["packages"]["numpy"]


def test_inspect_lif(lif_file: dict) -> None:
    res = runner.invoke(app, ["inspect", str(lif_file["path"]), "--channel-order", "WGA,IB4,DAPI"])
    # the 2-channel tile scan cannot take a 3-name channel_order -> clear error, not a crash
    assert res.exit_code != 0
    res = runner.invoke(app, ["inspect", str(lif_file["path"])])
    assert res.exit_code == 0, res.output
    assert "mosaic(4 tiles)" in res.output


def test_convert_requires_output_dir(study: Path, monkeypatch) -> None:
    monkeypatch.delenv("HISTOAI_OUTPUT_DIR", raising=False)
    monkeypatch.chdir(study.parent)
    res = runner.invoke(app, ["convert", str(study)])
    assert res.exit_code == 2 and "No output directory" in res.output


def test_convert_sample_sheet_to_ome_zarr(study: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, ["convert", str(study), "--out", str(tmp_path), "--levels", "3",
                              "--chunk", "128", "--min-free-gb", "0"])
    assert res.exit_code == 0, res.output
    s = SampleSheet.load(study).samples[0]
    zp = tmp_path / s.animal_id / "heart_wga_ib4_S1.ome.zarr"
    g = zarr.open_group(str(zp), mode="r")
    ms = g.attrs["multiscales"][0]
    assert [d["coordinateTransformations"][0]["scale"][-1] for d in ms["datasets"]] == [0.5, 1.0, 2.0]
    assert [c["label"] for c in g.attrs["omero"]["channels"]] == ["WGA", "IB4", "DAPI"]
    from histoai.io import open_image
    with open_image(s.file) as r:
        src = r.get_dask("Section 1").compute()
    np.testing.assert_array_equal(np.asarray(g["0"][:]), src)
    assert g["1"].shape[-1] == 256
    assert (tmp_path / s.animal_id / "heart_wga_ib4_S1.qc.png").exists()
    assert list((tmp_path / "_runs").glob("convert_run_*.json"))


def test_convert_env_output_dir_and_free_space_guard(study: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HISTOAI_OUTPUT_DIR", str(tmp_path))
    f = SampleSheet.load(study).samples[0].file
    res = runner.invoke(app, ["convert", str(f), "--series", "0", "--min-free-gb", "1e9"])
    assert res.exit_code != 0 and "free" in str(res.exception)


def test_fixtures_and_sheet_validate(tmp_path: Path) -> None:
    res = runner.invoke(app, ["fixtures", str(tmp_path), "--animals-per-group", "1",
                              "--sections", "1", "--size", "256", "--lut-names"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["sheet", "validate", str(tmp_path / "sample_sheet.csv")])
    assert res.exit_code == 0 and "2 sections from 2 animals" in res.output


def test_device() -> None:
    res = runner.invoke(app, ["device"])
    assert res.exit_code == 0 and res.output.split()[0] in {"cpu", "mps", "cuda"}


@pytest.mark.slow
def test_analyze_cli(study: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, ["analyze", str(study), "--out", str(tmp_path),
                              "--animal", "WT-Chow-01"])
    assert res.exit_code == 0, res.output
    assert "WT-Chow-01/S1: n_cm_accepted=" in res.output
    import pandas as pd
    assert len(pd.read_csv(tmp_path / "sections.csv")) == 2
    res = runner.invoke(app, ["plugins"])
    assert "wga_ib4" in res.output
