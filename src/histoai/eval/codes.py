"""Anonim kesit kodları tek yerde: sıralı benzersiz (animal_id, section_id) çiftlerine 1 tabanlı ``kesit-NN``."""

from __future__ import annotations

import pandas as pd

from histoai.agent.view import section_code


def code_table(df: pd.DataFrame) -> pd.DataFrame:
    """``code, animal_id, section_id``; çiftler (hayvan, kesit) sırasıyla sıralanır, kod sırası bundan gelir."""
    pairs = df[["animal_id", "section_id"]].astype(str).drop_duplicates().sort_values(
        ["animal_id", "section_id"], ignore_index=True)
    return pairs.assign(code=[section_code(i + 1) for i in range(len(pairs))])[["code", "animal_id", "section_id"]]
