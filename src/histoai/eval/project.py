"""Proje klasöründe eval: şablon yazımı ve karşılaştırma (CLI ``histoai eval`` bunu çağırır).

Tam kesit tablosu yalnız ``05_manual/`` içine yazılır (proje izin dosyası bu klasörü ajana
kapatır); ajana dönen özet yalnız ölçüm başına toplam değerlerdir (karar B1).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from histoai.agent.contract import AgentError
from histoai.eval.metrics import agreement
from histoai.eval.tables import KEY, MANUAL_COLUMNS, MEASUREMENTS, ManualFormatError, load_manual, load_program, pair, runs_by_age

MANUAL_NAME = "manual_measurements.csv"
MAP_NAME = "columns.yaml"
SECTIONS_OUT = "compare_sections.csv"
METRICS_OUT = "compare_metrics.csv"

MAP_TEMPLATE = """\
# Elle ölçüm sütun eşlemesi (histoai eval compare okur).
# columns: histoai sütun adı -> sizin CSV dosyanızdaki başlık. Başlıklarınız farklıysa sağ tarafı değiştirin.
columns:
{columns}
# measurements: sizin dosyanızdaki ölçüm adı -> histoai ölçüm adı. Kendi adlarınızı sola ekleyin.
measurements:
{measurements}
"""


def _project(root: Path):  # noqa: ANN202 - ui.core ağır; yalnız eval komutunda yüklenir
    from histoai.ui.core import PROJECT_SUBDIRS, ProjectPaths

    paths = ProjectPaths(Path(root).expanduser().resolve()).ensure()
    return paths, paths.root / PROJECT_SUBDIRS["manual"]


def analysis_dir(root: Path, *runs: Path) -> Path:
    """Projenin analiz klasörü; verilen koşu klasörleri onun dışındaysa ``run_outside_analysis``.

    Ajan 01_analysis'e dosya araçlarıyla yazamaz (project_permissions); eval yalnız oradaki koşuları okursa
    ajanın başka bir klasöre koyduğu sahte koşu ölçümlere girmez."""
    from histoai.ui.core import PROJECT_SUBDIRS

    out = Path(root).expanduser().resolve() / PROJECT_SUBDIRS["analysis"]
    if not all(Path(r).expanduser().resolve().is_relative_to(out) for r in runs):
        raise AgentError("run_outside_analysis")
    return out


def project_runs(root: Path) -> tuple[list[Path], Path]:
    """``01_analysis`` altındaki koşular eskiden yeniye (sonuncu = geçerli koşu) ve ``05_manual``; koşu yoksa
    ``not_found``. compare, suggest ve points aynı açılışı kullanır."""
    from histoai.aggregate.export import find_analysis_runs

    runs = find_analysis_runs(analysis_dir(root))
    if not runs:
        raise AgentError("not_found")
    return runs_by_age(runs), _project(root)[1]


def write_template(root: Path) -> dict[str, Any]:
    """Boş elle ölçüm tablosu ve eşleme dosyası; var olan dosyanın üstüne yazmaz."""
    _, manual_dir = _project(root)
    files = {manual_dir / MANUAL_NAME: ",".join(MANUAL_COLUMNS) + "\n",
             manual_dir / MAP_NAME: MAP_TEMPLATE.format(
                 columns="\n".join(f"  {c}: {c}" for c in MANUAL_COLUMNS),
                 measurements="\n".join(f"  {m}: {m}" for m in MEASUREMENTS))}
    written = [p for p in files if not p.exists()]
    for p in written:
        # utf-8-sig: Excel (Mac/Windows) ö, ç, ğ harflerini BOM ile doğru açar
        p.write_text(files[p], encoding="utf-8-sig" if p.suffix == ".csv" else "utf-8")
    return {"columns": list(MANUAL_COLUMNS), "measurements": list(MEASUREMENTS), "files_written": len(written),
            "written": written}


def _finite(v: Any) -> Any:
    return None if isinstance(v, float) and not math.isfinite(v) else v


def read_manual(root: Path, manual: Path | None = None, column_map: Path | None = None) -> pd.DataFrame:
    """Elle ölçüm tablosu (varsayılan: ``05_manual`` içindeki dosyalar), sabit metinli ajan hatalarıyla."""
    _, manual_dir = _project(root)
    manual = Path(manual) if manual else manual_dir / MANUAL_NAME
    column_map = Path(column_map) if column_map else manual_dir / MAP_NAME
    # ajanın kendi yazdığı uydurma tablo, toplamdan programın kesit değerini geri çıkarmasın (P3): yalnız
    # araştırmacının 05_manual/ klasörü (izin dosyası ajana Read/Edit kapatır)
    if not all(p.resolve().is_relative_to(manual_dir.resolve()) for p in (manual, column_map)):
        raise AgentError("manual_outside_project")
    if not manual.is_file() or (column_map != manual_dir / MAP_NAME and not column_map.is_file()):
        raise AgentError("manual_not_found")
    try:
        mapping = yaml.safe_load(column_map.read_text(encoding="utf-8-sig")) if column_map.is_file() else None
        return load_manual(manual, mapping)
    except (ManualFormatError, yaml.YAMLError) as e:
        raise AgentError("manual_bad_format") from e


def compare_project(root: Path, manual: Path | None = None, column_map: Path | None = None) -> dict[str, Any]:
    """Programın kesit tablosunu elle ölçümle karşılaştırır, tam tabloları ``05_manual``e yazar.
    Ayrım (``eval split``) varsa yalnız ayarlama hayvanları kullanılır (``scope``: tune/all). ``MIN_ANIMALS``
    altındaki ölçümün sayıları verilmez, ``status`` "veri yetmiyor" olur. Dönen sözlüğün ``tables`` dışındaki
    alanları ajana gidebilir."""
    from histoai.eval.gate import INSUFFICIENT, MIN_ANIMALS
    from histoai.eval.split import SPLIT_NAME, excluded_animals

    runs, manual_dir = project_runs(root)
    man = read_manual(root, manual, column_map)
    # yalnız en son tek koşu: koşulardan kesit kesit karışım, eksik kesitli iki çağrıyı tam gösterebilir (B1)
    paired, unused = pair(load_program(runs[-1:]), man)
    if paired.empty:
        raise AgentError("eval_no_match")
    # test hayvanları ayar aramasına hiç girmez (yerel tablolara da)
    skip = excluded_animals(root, set(man["animal_id"]))
    paired = paired[~paired["animal_id"].isin(skip)]
    # uygun kesitler elle ölçüm tablosundan gelir (program tarafını ajan seçebilir)
    eligible = (man[~man["animal_id"].isin(skip)].dropna(subset=["measurement"]).drop_duplicates(KEY)
                .groupby("measurement").agg(n=("section_id", "size"), animals=("animal_id", "nunique")))
    metrics = agreement(paired)
    paired.assign(difference=paired["program"] - paired["manual"]).to_csv(manual_dir / SECTIONS_OUT, index=False)
    metrics.to_csv(manual_dir / METRICS_OUT, index=False)
    rows = [{k: _finite(v) for k, v in r.items()} for r in metrics.to_dict("records")]
    # sayılar yalnız program uygun kesitlerin hepsini eşlediğinde ve en az MIN_ANIMALS hayvanda verilir; yoksa
    # az hayvanda toplam tek hayvana yaklaşır, eksik kesitli iki çağrının farkı o kesitin değerini verir (B1)
    rows = [r if r["n_sections"] == eligible.loc[r["measurement"], "n"]
            and eligible.loc[r["measurement"], "animals"] >= MIN_ANIMALS
            else {**{k: r[k] for k in ("measurement", "n_sections", "n_animals")},
                  "n_sections_eligible": int(eligible.loc[r["measurement"], "n"])} for r in rows]
    ok = bool(rows) and all("percent_error" in r for r in rows)
    return {"status": "ok" if ok else INSUFFICIENT, "scope": "tune" if (manual_dir / SPLIT_NAME).is_file()
            else "all", "min_animals": MIN_ANIMALS, "measurements": rows, "manual_rows_unused": unused,
            "tables": [manual_dir / SECTIONS_OUT, manual_dir / METRICS_OUT]}

