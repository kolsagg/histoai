"""Elle ölçüm ve program tablolarını okuyup kesit bazında eşleştirir (görüntü görmez).

Elle ölçüm uzun biçimdedir: ``hayvan, kesit, ölçüm, değer`` (+ isteğe bağlı ``tekrar``). Farklı
başlıklar ve ölçüm adları ``columns.yaml`` eşleme dosyasıyla tanımlanır (Q13: araştırmacının
gerçek biçimi henüz bilinmiyor). Ayırıcı (``,`` ya da ``;``) kendiliğinden tanınır; ondalık
virgül kabul edilir (Türkçe Excel).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

# Belgelenen şablon sütunları -> iç ad. Sıra şablondaki sıradır.
MANUAL_COLUMNS = {"hayvan": "animal_id", "kesit": "section_id", "ölçüm": "measurement", "değer": "value",
                  "tekrar": "repeat"}
REQUIRED = ("hayvan", "kesit", "ölçüm", "değer")
# ölçüm adı -> programın kesit tablosundaki sütun (cli.py REPORT_KEYS ile aynı adlar)
PROGRAM_COLUMNS = {"csa": "csa_um2_mean", "capillary_density": "capillary_density_per_mm2",
                   "capillary_to_cm_ratio": "capillary_to_cm_ratio",
                   "interstitial_fibrosis": "interstitial_fibrosis_pct",
                   "adipocyte_area": "adipocyte_area_um2_mean"}
MEASUREMENTS = tuple(PROGRAM_COLUMNS)
KEY = ["animal_id", "section_id", "measurement"]


class ManualFormatError(ValueError):
    """Elle ölçüm tablosu ya da eşleme dosyası okunamadı (eksik sütun, sayı olmayan değer)."""


def load_manual(path: Path, mapping: Mapping | None = None) -> pd.DataFrame:
    """``animal_id, section_id, measurement, value`` (+ ``repeat``); tanınmayan ölçüm adı NaN kalır,
    boş değerli satır atılır."""
    mapping = mapping or {}
    if not isinstance(mapping, Mapping) or not all(isinstance(mapping.get(k) or {}, Mapping)
                                                   for k in ("columns", "measurements")):
        raise ManualFormatError("column map must have 'columns' and 'measurements' mappings")
    headers = {**{c: c for c in MANUAL_COLUMNS}, **(mapping.get("columns") or {})}
    names = {**{m: m for m in MEASUREMENTS}, **(mapping.get("measurements") or {})}
    try:
        df = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as e:
        raise ManualFormatError("manual table is not a readable CSV") from e
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED if str(headers[c]).strip() not in df.columns]
    if missing:
        raise ManualFormatError(f"missing columns: {missing}")
    df = df.rename(columns={str(headers[c]).strip(): MANUAL_COLUMNS[c] for c in MANUAL_COLUMNS})
    df = df[[c for c in MANUAL_COLUMNS.values() if c in df.columns]].apply(lambda s: s.str.strip())
    df = df[df["value"].fillna("") != ""]
    value = pd.to_numeric(df["value"].str.replace(",", ".", regex=False), errors="coerce")
    if value.isna().any():
        raise ManualFormatError("non-numeric manual values")
    return df.assign(value=value, measurement=df["measurement"].map({str(k): v for k, v in names.items()}))


def runs_by_age(run_dirs: Iterable[Path]) -> list[Path]:
    """Koşular eskiden yeniye (``sections.csv`` yazım zamanı); "en son yazılan koşu geçerli" kuralı tek yerde."""
    return sorted((Path(d) for d in run_dirs), key=lambda d: (d / "sections.csv").stat().st_mtime)


def load_program(run_dirs: Iterable[Path]) -> pd.DataFrame:
    """Koşuların ``sections.csv``inden ``animal_id, section_id, measurement, program``. Aynı kesit
    ve ölçüm birden çok koşuda varsa en son yazılan koşu geçerlidir."""
    runs = runs_by_age(run_dirs)
    parts = []
    for d in runs:
        sec = pd.read_csv(d / "sections.csv", dtype={"animal_id": str, "section_id": str})
        parts += [sec[["animal_id", "section_id"]].assign(measurement=m, program=sec[col])
                  for m, col in PROGRAM_COLUMNS.items() if col in sec.columns]
    if not parts:
        return pd.DataFrame(columns=[*KEY, "program"])
    return pd.concat(parts, ignore_index=True).dropna(subset=["program"]).drop_duplicates(KEY, keep="last")


def pair(program: pd.DataFrame, manual: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Kesit bazında eşleşmiş tablo (``metrics.agreement`` girdisi) ve eşleşmeyen elle ölçüm satırı
    sayısı. Tekrar ölçümler kesit başına ortalanır."""
    keys = manual[KEY].merge(program[KEY], how="left", on=KEY, indicator=True)
    unused = int((keys["_merge"] != "both").sum())
    man = manual.dropna(subset=["measurement"]).groupby(KEY, as_index=False)["value"].mean()
    paired = program.merge(man.rename(columns={"value": "manual"}), on=KEY, how="inner")
    return paired.sort_values(KEY, ignore_index=True), unused
