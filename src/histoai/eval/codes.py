"""Anonim kesit kodları tek yerde: tüm yüzeyler (status, suggest, report) aynı evreni kullanır.

Evren: projenin numune listesi (``<proje>/sample_sheet.csv``); sıralı benzersiz (animal_id, section_id)
çiftlerine 1 tabanlı ``kesit-NN``. Liste yoksa ya da okunamıyorsa program tablosunun çiftleri kullanılır.
Listede olmayan program çifti sona eklenir, böylece listedeki kodlar kaymaz.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from histoai.agent.view import section_code

_COLS = ["animal_id", "section_id"]


def _pairs(df: pd.DataFrame) -> pd.DataFrame:
    return df[_COLS].astype(str).drop_duplicates().sort_values(_COLS, ignore_index=True)


def _sheet_pairs(root: Path) -> pd.DataFrame | None:
    from histoai.metadata import SampleSheet
    from histoai.ui.core import ProjectPaths

    path = ProjectPaths(Path(root).expanduser()).sample_sheet
    if not path.is_file():
        return None
    try:
        sheet = SampleSheet.load(path)
    except (ValueError, OSError, KeyError):
        return None  # bozuk liste kod evrenini bozmasın: program tablosuna düşülür
    return _pairs(pd.DataFrame([{"animal_id": s.animal_id, "section_id": s.section_id} for s in sheet.samples]))


def code_table(root: Path, program: pd.DataFrame | None = None) -> pd.DataFrame:
    """``code, animal_id, section_id``. ``program``: ``animal_id, section_id`` içeren program tablosu."""
    base = _sheet_pairs(root)
    prog = _pairs(program) if program is not None else pd.DataFrame(columns=_COLS)
    if base is None:
        pairs = prog
    else:
        extra = prog.merge(base, how="left", indicator=True).query("_merge == 'left_only'")[_COLS]
        pairs = pd.concat([base, extra], ignore_index=True)
    return pairs.assign(code=[section_code(i + 1) for i in range(len(pairs))])[["code", *_COLS]]
