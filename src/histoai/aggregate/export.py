"""Final, user-facing results folder (``04_results/``) built from ``histoai analyze`` runs.

Layout::

    04_results/
        summary_by_animal.csv     one row per animal, every key readout (animal_master.csv)
        qc_images/                every QC overlay of every section, collected in one place
                                  (<animal>__<organ_stain_section>__<qc_name>.png)
        prism_tables/             one GraphPad Prism column table per readout
                                  (<readout>.csv) + its animal IDs (<readout>__animal_ids.csv)
        .internal/
            aggregate/            full aggregate output: parquet tables, animal_long, animal_master_all,
                                  group_summary, correlations, aggregate.json
            manifest.csv          every deliverable file -> its source file
            export.json           provenance: version, time, sources, counts

``qc_images/`` and ``prism_tables/`` are regenerated on every export (they are derived),
so a re-export never leaves stale files behind. Source runs are never modified.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from histoai import __version__
from histoai.aggregate.master import aggregate_runs

SUMMARY_NAME = "summary_by_animal.csv"
QC_DIR = "qc_images"
PRISM_DIR = "prism_tables"
INTERNAL_DIR = ".internal"


def find_analysis_runs(root: Path) -> list[Path]:
    """``histoai analyze`` output dirs (contain sections.csv) at or below ``root`` (depth <= 2)."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    cands = [root, *[p for p in root.iterdir() if p.is_dir()],
             *[q for p in root.iterdir() if p.is_dir() for q in p.iterdir() if q.is_dir()]]
    return sorted({p for p in cands if (p / "sections.csv").exists() and p.name not in {"aggregate", "_runs"}})


def _fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def export_results(runs: Sequence[Path], results_dir: Path, *, group_order: Sequence[str] | None = None,
                   reference_organ: str = "heart", min_animals: int = 5,
                   correlate_by: str | None = "condition") -> dict[str, Any]:
    """Aggregate ``runs`` at animal level and write the clean ``results_dir`` layout above."""
    runs = [Path(r) for r in runs]
    if not runs:
        raise ValueError("No analysis runs (folders with sections.csv) to export")
    results_dir = Path(results_dir).expanduser()
    internal = results_dir / INTERNAL_DIR
    agg_dir = internal / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    info = aggregate_runs(runs, agg_dir, group_order=group_order, reference_organ=reference_organ,
                          min_animals=min_animals, correlate_by=correlate_by)

    manifest: list[dict[str, Any]] = []
    summary = results_dir / SUMMARY_NAME
    shutil.copyfile(agg_dir / "animal_master.csv", summary)
    manifest.append({"kind": "summary", "file": SUMMARY_NAME, "source": str(agg_dir / "animal_master.csv")})

    prism = _fresh_dir(results_dir / PRISM_DIR)
    for src in sorted((agg_dir / "prism").glob("*.csv")):
        if src.name == "group_summary.csv":
            continue  # mean/SD/SEM per group stays in .internal/aggregate/prism/
        shutil.copyfile(src, prism / src.name)
        manifest.append({"kind": "prism_ids" if "__" in src.name else "prism", "file": f"{PRISM_DIR}/{src.name}",
                         "source": str(src)})

    qc = _fresh_dir(results_dir / QC_DIR)
    for run in runs:
        for png in sorted(run.glob("*/*/qc_*.png")):
            name = f"{png.parent.parent.name}__{png.parent.name}__{png.stem}.png"
            if (qc / name).exists():  # same section in two runs (e.g. re-analysis): keep both
                name = f"{run.name}__{name}"
            shutil.copyfile(png, qc / name)
            manifest.append({"kind": "qc", "file": f"{QC_DIR}/{name}", "source": str(png),
                             "animal_id": png.parent.parent.name, "section": png.parent.name, "run": str(run)})

    man = pd.DataFrame(manifest, columns=["kind", "file", "source", "animal_id", "section", "run"])
    man.to_csv(internal / "manifest.csv", index=False)
    n = man.kind.value_counts().to_dict()
    record = {
        "histoai_version": __version__, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runs": [str(r) for r in runs], "results_dir": str(results_dir),
        "n_animals": int(info.get("n_animals", 0)), "n_sections": int(info.get("n_sections", 0)),
        "groups": info.get("groups", []), "n_qc_images": int(n.get("qc", 0)),
        "n_prism_tables": int(n.get("prism", 0)), "summary": SUMMARY_NAME,
        "settings": {"group_order": list(group_order or []), "reference_organ": reference_organ,
                     "min_animals": min_animals, "correlate_by": correlate_by},
    }
    (internal / "export.json").write_text(json.dumps(record, indent=2))
    return {**record, "summary_path": str(summary), "aggregate_dir": str(agg_dir)}
