from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from histoai.metadata import Organ, SampleRecord, SampleSheet

ROW = dict(animal_id="M1", genotype="WT", condition="Chow", organ="Heart", stain="WGA+IB4",
           section_id="S1", file="a.lif", series="0")


def test_normalisation() -> None:
    r = SampleRecord(**{**ROW, "organ": "eWAT", "channel_order": "WGA, IB4;DAPI"})
    assert r.organ is Organ.ADIPOSE and r.depot == "eWAT"
    assert r.stain == "wga_ib4"
    assert r.channel_order == ["WGA", "IB4", "DAPI"]
    assert r.series_selector == 0


def test_unknown_organ_rejected() -> None:
    with pytest.raises(ValidationError):
        SampleRecord(**{**ROW, "organ": "liver"})


def test_duplicate_section_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate section"):
        SampleSheet(samples=[ROW, {**ROW, "series": "1"}])


def test_conflicting_genotype_rejected() -> None:
    with pytest.raises(ValidationError, match="conflicting genotype"):
        SampleSheet(samples=[ROW, {**ROW, "section_id": "S2", "series": "1", "genotype": "KO"}])


def test_csv_roundtrip_and_animal_table(tmp_path: Path) -> None:
    rows = [ROW, {**ROW, "section_id": "S2", "series": "1"},
            {**ROW, "animal_id": "M2", "genotype": "KO", "condition": "HFpEF", "file": "b.lif"}]
    p = tmp_path / "sheet.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    sheet = SampleSheet.load(p)
    assert sheet.samples[0].file == (tmp_path / "a.lif").resolve()  # relative to sheet
    animals = sheet.animals()
    assert len(animals) == 2  # 3 sections, but 2 statistical units
    assert animals.set_index("animal_id").loc["M1", "n_sections"] == 2
    assert len(sheet.missing_files()) == 2


def test_fixture_sheet_is_valid(study: Path) -> None:
    sheet = SampleSheet.load(study)
    assert sheet.missing_files() == []
    assert len(sheet.animals()) == 4 and len(sheet.samples) == 8
