"""Analysis engine: sample sheet -> plugin per section -> tables, QC, snapshots.

Output layout (``out_dir``)::

    sections.csv / sections.parquet          one row per section (section-level metrics)
    animals.csv / animals.parquet            one row per animal (mean of sections + pooled ratios)
    params_<stain>.json                       exact plugin parameters used
    live_progress.png / live_progress.json    live tile preview of the section being analysed
    _runs/analyze_run_<UTC>.json              provenance (versions, inputs, notes)
    <animal>/<organ>_<stain>_<section>/
        cells.csv|parquet, capillaries.csv|parquet, nuclei.csv|parquet
        summary.json, qc_overview.png, qc_crop_fullres.png

Every table row carries animal_id / genotype / condition / organ / stain / section_id, so
animal-level aggregation (Phase 5) is a group-by, never a pooled-section test.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from histoai.aggregate import aggregate_animals
from histoai.core.provenance import RunRecord
from histoai.io import ChannelMapper, open_image
from histoai.metadata.schema import SampleRecord, SampleSheet
from histoai.plugins import BaseStainAnalyzer, get_plugin
from histoai.qc.live_progress import LiveProgress

log = logging.getLogger(__name__)

META_COLS = ("animal_id", "genotype", "condition", "organ", "stain", "section_id")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "x"


def sample_meta(s: SampleRecord) -> dict[str, Any]:
    return {"animal_id": s.animal_id, "genotype": s.genotype, "condition": s.condition,
            "organ": str(s.organ), "stain": s.stain, "section_id": s.section_id,
            "depot": s.depot, "file": str(s.file), "series": s.series}


def write_table(df: pd.DataFrame, base: Path) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    csv, pq = base.with_suffix(".csv"), base.with_suffix(".parquet")
    df.to_csv(csv, index=False)
    df.to_parquet(pq, index=False)
    return [csv, pq]


def analyze_sheet(
    sheet: SampleSheet,
    stain: str,
    out_dir: Path,
    *,
    params: dict[str, Any] | None = None,
    reader: str = "auto",
    channel_mapper: ChannelMapper | None = None,
    animals: list[str] | None = None,
    on_section: Callable[[SampleRecord, dict[str, Any]], None] | None = None,
    live: bool = True,
    live_every: int | None = None,
) -> pd.DataFrame:
    """``live`` writes ``live_progress.png/.json`` in ``out_dir`` while each section runs.
    ``live_every`` = refresh the PNG every N tiles (default: 5 on a GPU device, else 1; writes
    are also limited to two per second)."""
    plugin_cls = get_plugin(stain)
    plugin: BaseStainAnalyzer = plugin_cls(params)
    samples = sheet.filter(stain=stain)
    if animals:
        samples = [s for s in samples if s.animal_id in set(animals)]
    if not samples:
        raise ValueError(f"No samples with stain {stain!r} in the sheet")

    out_dir.mkdir(parents=True, exist_ok=True)
    param_dump = plugin.params.model_dump(mode="json")
    params_path = out_dir / f"params_{plugin.key}.json"
    params_path.write_text(json.dumps({"plugin": plugin.key, "params": param_dump}, indent=2))
    rec = RunRecord(command="analyze", parameters={
        "stain": plugin.key, "plugin": plugin_cls.__name__, "plugin_params": param_dump,
        "reader": reader, "n_sections": len(samples)})
    rec.outputs.append(str(params_path))

    progress: LiveProgress | None = None
    if live:
        if live_every is None:
            from histoai.core.device import select_device

            dev = getattr(plugin.params, "device", "auto")
            live_every = 1 if select_device(str(dev)).name == "cpu" else 5
        progress = LiveProgress(out_dir, every=live_every)

    rows: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []  # hatali kesitler: animal_id, section_id, error
    first_exc: Exception | None = None
    for i_sec, s in enumerate(samples):
        t0 = time.perf_counter()
        try:
            meta = sample_meta(s)
            sec_dir = out_dir / _safe(s.animal_id) / f"{s.organ}_{plugin.key}_{_safe(s.section_id)}"
            with open_image(s.file, reader=reader, channel_mapper=channel_mapper,
                            channel_order=s.channel_order, pixel_size_override_um=s.pixel_size_um) as r:
                info = r.get_series(s.series_selector)
                image = r.get_dask(s.series_selector)
                plugin.live = None
                if progress is not None:
                    try:
                        progress.start_section(image, info, section=f"{s.animal_id}/{s.section_id}",
                                               sections_done=i_sec, sections_total=len(samples))
                        plugin.live = progress
                    except Exception as e:  # noqa: BLE001  (a preview must never stop an analysis)
                        log.warning("live preview disabled for %s/%s: %s", s.animal_id, s.section_id, e)
                try:
                    result = plugin.analyze(image, info, s, sec_dir)
                except Exception as e:
                    if plugin.live is not None:
                        progress.fail(f"{s.animal_id}/{s.section_id}: {e}")  # type: ignore[union-attr]
                    raise
                finally:
                    plugin.live = None
                notes = [*r.notes, *result.notes]
                rec.add_input(s.file)
            for name, df in result.tables.items():
                df = df.assign(**{k: meta[k] for k in META_COLS})
                df = df[[*META_COLS, *(c for c in df.columns if c not in META_COLS)]]
                rec.outputs += [str(p) for p in write_table(df, sec_dir / name)]
            summary = {**meta, "series_name": info.name, "adapter": info.adapter,
                       **result.section_summary, "runtime_s": round(time.perf_counter() - t0, 2),
                       "notes": " | ".join(notes)}
            (sec_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            rec.outputs += [str(p) for p in result.qc_images] + [str(sec_dir / "summary.json")]
            rec.notes += [f"{s.animal_id}/{s.section_id}: {n}" for n in notes]
            rows.append(summary)
            if progress is not None:
                qc = [q for q in result.qc_images if Path(q).name == "qc_overview.png"] or result.qc_images[:1]
                progress.finish_section(qc[0] if qc else None, {"runtime_s": summary["runtime_s"]})
        except Exception as e:  # noqa: BLE001  (tek kesit hatasi butun koşuyu yikmasin, F6)
            first_exc = first_exc or e
            log.warning("kesit atlandi %s/%s: %s", s.animal_id, s.section_id, e)
            failed.append({"animal_id": s.animal_id, "section_id": s.section_id,
                           "error": f"{type(e).__name__}: {e}"})
        else:
            if on_section:
                on_section(s, rows[-1])

    sections = pd.DataFrame(rows)
    rec.outputs += [str(p) for p in write_table(sections, out_dir / "sections")]
    animals_df = aggregate_animals(sections, plugin_cls.ratio_metrics)
    rec.outputs += [str(p) for p in write_table(animals_df, out_dir / "animals")]
    if failed:
        rec.parameters["failed_sections"] = failed
        rec.outputs += [str(p) for p in write_table(pd.DataFrame(failed), out_dir / "failed_sections")]
    rec.write(out_dir / "_runs")
    if progress is not None:
        progress.finish_run()
    sections.attrs["failed_sections"] = failed
    if failed and not rows:
        raise first_exc  # type: ignore[misc]  # hicbir kesit basarili olmadi: ilk hatayi oldugu gibi ver
    return sections
