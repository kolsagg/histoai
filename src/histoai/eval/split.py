"""Dondurulmuş hayvan ayrımı: elle ölçülmüş hayvanlar bir kez ayarlama (tune) ve test kümelerine ayrılır.

Dosya ``05_manual/split.json`` (hayvan kimlikleri içerir; proje izin dosyası bu klasörü ajana kapatır).
- İlk çağrı: hayvanlar sabit tohumlu karıştırmayla ayrılır, test payı ``TEST_FRACTION`` (yukarı yuvarlanır).
- Sonraki çağrı: var olan atamalar hiç değişmez. Elle ölçüm tablosuna sonradan eklenen hayvan, kimliğinin
  tohumlu özetine (sha256) göre kümelere eklenir: sonuç ekleme sırasına bağlı değil, tekrar çağrıda aynı.
- Ayrım kesit değil hayvan bazındadır: bir hayvanın bütün kesitleri aynı kümededir.
Ayrımı baştan kurmak için araştırmacı dosyayı elle siler (CLI'da sıfırlama yoktur).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from histoai.agent.contract import AgentError
from histoai.eval.project import _project, read_manual

SPLIT_NAME = "split.json"
SEED = 20261211
TEST_FRACTION = 0.5


def _hash_test(animal: str, seed: int, fraction: float) -> bool:
    h = hashlib.sha256(f"{seed}:{animal}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < fraction


def split_project(root: Path, manual: Path | None = None, column_map: Path | None = None) -> dict[str, Any]:
    """Ayrımı kurar ya da yeni hayvanları ekler. Dönen sözlükte hayvan kimliği yok (ajana gidebilir)."""
    _, manual_dir = _project(root)
    animals = sorted(set(read_manual(root, manual, column_map)["animal_id"]))
    path = manual_dir / SPLIT_NAME
    try:
        split = load_split(root)
    except AgentError:  # ayrım henüz yok
        split = None
    if split is not None:
        new = [a for a in animals if a not in {*split["tune"], *split["test"]}]
        test = [a for a in new if _hash_test(a, split["seed"], split["test_fraction"])]
        split = {**split, "test": sorted([*split["test"], *test]),
                 "tune": sorted([*split["tune"], *(a for a in new if a not in test)])}
        state = "extended" if new else "unchanged"
    else:
        if len(animals) < 2:
            raise AgentError("split_too_few_animals")
        order = [str(a) for a in np.random.default_rng(SEED).permutation(animals)]
        n_test = int(len(order) * TEST_FRACTION + 0.5)
        split = {"seed": SEED, "test_fraction": TEST_FRACTION, "created": datetime.now(UTC).isoformat(),
                 "test": sorted(order[:n_test]), "tune": sorted(order[n_test:])}
        new, state = animals, "created"
    if state != "unchanged":
        path.write_text(json.dumps(split, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"state": state, "n_tune": len(split["tune"]), "n_test": len(split["test"]),
            "n_added": len(new) if state == "extended" else 0, "test_fraction": split["test_fraction"],
            "seed": split["seed"]}


def excluded_animals(root: Path, animals: set[str]) -> set[str]:
    """Ayarlamadan çıkarılacak hayvanlar: kayıtlı test hayvanları ve ayrıma henüz eklenmemiş olup ayrımın kendi
    özetiyle test'e düşecekler. Ayrım yoksa boş küme."""
    try:
        split = load_split(root)
    except AgentError:
        return set()
    known = {*split["tune"], *split["test"]}
    return set(split["test"]) | {a for a in animals - known if _hash_test(a, split["seed"], split["test_fraction"])}


def load_split(root: Path) -> dict[str, Any]:
    """Kayıtlı ayrım; yoksa ``split_not_found``. Ayrım dosyasının tek okuyucusu."""
    _, manual_dir = _project(root)
    path = manual_dir / SPLIT_NAME
    if not path.is_file():
        raise AgentError("split_not_found")
    return json.loads(path.read_text(encoding="utf-8"))
