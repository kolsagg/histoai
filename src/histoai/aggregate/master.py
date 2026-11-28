"""Multi-organ, multi-stain animal-level aggregation, Prism exports and inter-organ correlations.

Input: one or more ``histoai analyze`` output directories (their ``sections.parquet``).
Statistical unit: the animal. Every section metric is first collapsed per
(animal, organ[+depot], stain) to the mean over sections, with the between-section SD, CV and
section count kept for QC; ratio metrics are additionally pooled (Σ numerator / Σ denominator).
Only then are organs/stains joined into one row per animal, and only those animal rows enter
Prism tables, group comparisons and correlations.

Feature names in the wide tables: ``<organ>.<stain>.<metric>``, e.g. ``heart.sirius_red.fibrosis_pct_pooled``
(``adipose_eWAT.…`` when a depot is given).

Outputs (``out_dir``)::

    animal_long.parquet|csv     tidy: animal x organ x stain x metric (value, sd/cv/n sections)
    animal_master.parquet|csv   one row per animal, key readouts (+ _sd_sections, _cv_sections, _n_sections)
    animal_master_all.parquet   one row per animal, every numeric metric
    prism/<readout>.csv         Prism column tables: one column per condition_genotype group
    prism/group_summary.csv     mean, SD, SEM, n animals per readout and group
    correlations.csv            reference-organ vs other-organ readouts: Spearman + Pearson, BH-FDR
    correlations_spearman.png   heatmap (rows: reference organ readouts, columns: other organs)
    aggregate.json              inputs, readouts, groups, run record
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import stats

from histoai.core.provenance import RunRecord
from histoai.plugins import get_plugin

ANIMAL_COLS = ["animal_id", "genotype", "condition"]
_NOT_METRICS = {"series", "index", "runtime_s", "pixel_size_um", "n_tiles", "tile_px", "overlap_px",
                "mask_downsample", "tissue_od_threshold", "membrane_threshold", "dapi_threshold",
                "ib4_threshold", "collagen_level_raw", "normalization_scale", "sirius_vector_shift_deg",
                "color_threshold", "image_area_mm2"}
CONTROL_WORDS = ("sham", "chow", "control", "ctrl", "nd", "vehicle", "baseline")


def _organ_key(row: pd.Series) -> str:
    depot = row.get("depot")
    return f"{row['organ']}_{depot}" if isinstance(depot, str) and depot else str(row["organ"])


def load_sections(sources: Sequence[Path]) -> pd.DataFrame:
    frames = []
    for src in sources:
        src = Path(src)
        f = src / "sections.parquet" if src.is_dir() else src
        if not f.exists():
            f = f.with_suffix(".csv")
        if not f.exists():
            raise FileNotFoundError(f"No sections.parquet/csv in {src}")
        df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f, dtype={"animal_id": str, "section_id": str})
        frames.append(df.assign(source=str(src)))
    sec = pd.concat(frames, ignore_index=True)
    dup = sec.duplicated(["animal_id", "organ", "stain", "section_id", *(["depot"] if "depot" in sec else [])])
    if dup.any():
        twice = sec.loc[dup, ["animal_id", "organ", "stain", "section_id"]].values.tolist()
        raise ValueError(f"Sections listed twice across inputs: {twice}")
    meta = sec.groupby("animal_id")[["genotype", "condition"]].nunique()
    bad = meta[(meta > 1).any(axis=1)]
    if len(bad):
        raise ValueError(f"Animals with conflicting genotype/condition across runs: {bad.index.tolist()}")
    sec["organ_key"] = sec.apply(_organ_key, axis=1)
    return sec


def _metric_columns(sec: pd.DataFrame) -> list[str]:
    num = sec.select_dtypes(include=[np.number, "bool"]).columns
    return [c for c in num if c not in _NOT_METRICS and not c.startswith("n_rejected_") and c != "source"]


def animal_long(sec: pd.DataFrame) -> pd.DataFrame:
    """Tidy animal-level table (no pseudoreplication: one value per animal x organ x stain x metric)."""
    out = []
    for (organ_key, stain), g in sec.groupby(["organ_key", "stain"]):
        try:
            plugin = get_plugin(stain)
            ratios = plugin.ratio_metrics
        except KeyError:
            ratios = {}
        cols = [c for c in _metric_columns(g) if g[c].notna().any()]
        by = g.groupby(ANIMAL_COLS)
        mean, sd, n = by[cols].mean(), by[cols].std(ddof=1), by.size()
        for m in cols:
            cv = sd[m] / mean[m].abs().replace(0, np.nan)
            out.append(pd.DataFrame({"organ": organ_key, "stain": stain, "metric": m, "value": mean[m],
                                     "sd_sections": sd[m], "cv_sections": cv, "n_sections": n}).reset_index())
        for name, (num, den, factor) in ratios.items():
            if num in g and den in g:
                s = by[[num, den]].sum()
                val = factor * s[num] / s[den].replace(0, np.nan)
                out.append(pd.DataFrame({"organ": organ_key, "stain": stain, "metric": f"{name}_pooled",
                                         "value": val, "sd_sections": np.nan, "cv_sections": np.nan,
                                         "n_sections": n}).reset_index())
    long = pd.concat(out, ignore_index=True)
    long["feature"] = long["organ"] + "." + long["stain"] + "." + long["metric"]
    return long


def key_features(long: pd.DataFrame) -> dict[str, str]:
    """feature -> label for every plugin's declared key metrics present in the data."""
    feats: dict[str, str] = {}
    for (organ, stain), _ in long.groupby(["organ", "stain"]):
        try:
            km = get_plugin(stain).key_metrics
        except KeyError:
            continue
        present = set(long.loc[(long.organ == organ) & (long.stain == stain), "metric"])
        for m, label in km.items():
            if m in present:
                feats[f"{organ}.{stain}.{m}"] = f"{organ} {label}"
    return feats


def wide(long: pd.DataFrame, features: Sequence[str] | None = None, qc: bool = True) -> pd.DataFrame:
    sub = long if features is None else long[long.feature.isin(features)]
    val = sub.pivot_table(index=ANIMAL_COLS, columns="feature", values="value", aggfunc="first")
    parts = [val]
    if qc:  # SD/CV columns always present (NaN for single-section animals) so schemas are stable
        for stat in ("sd_sections", "cv_sections"):
            t = sub.pivot_table(index=ANIMAL_COLS, columns="feature", values=stat, aggfunc="first")
            parts.append(t.reindex(index=val.index, columns=val.columns).add_suffix(f"_{stat}"))
        ns = sub.drop_duplicates(["animal_id", "organ", "stain"]).assign(
            col=lambda d: d.organ + "." + d.stain + ".n_sections")
        parts.append(ns.pivot_table(index=ANIMAL_COLS, columns="col", values="n_sections", aggfunc="first"))
    out = pd.concat(parts, axis=1)
    ordered = [c for f in (features or val.columns) for c in (f, f"{f}_sd_sections", f"{f}_cv_sections") if c in out]
    rest = [c for c in out.columns if c not in ordered]
    return out[ordered + sorted(rest)].reset_index()


# ------------------------------------------------------------------ groups / Prism
def group_label(condition: str, genotype: str) -> str:
    def clean(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9]+", "", str(s))
    return f"{clean(condition)}_{clean(genotype)}"


def default_group_order(animals: pd.DataFrame) -> list[str]:
    pairs = animals[["condition", "genotype"]].drop_duplicates()

    def rank(row: pd.Series) -> tuple:
        c, g = str(row.condition).lower(), str(row.genotype).lower()
        return (0 if any(w == c or c.startswith(w) for w in CONTROL_WORDS) else 1, c,
                0 if g in {"wt", "wildtype", "wild-type", "control"} else 1, g)

    return [group_label(r.condition, r.genotype) for _, r in sorted(pairs.iterrows(), key=lambda t: rank(t[1]))]


def prism_tables(master: pd.DataFrame, features: dict[str, str], out_dir: Path,
                 group_order: Sequence[str] | None = None) -> tuple[list[Path], pd.DataFrame]:
    """One Prism *Column* table per readout (paste or import: columns = groups, rows = animals),
    plus a long group summary (mean, SD, SEM, n)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m = master.assign(group=[group_label(c, g) for c, g in zip(master.condition, master.genotype, strict=True)])
    groups = list(group_order) if group_order else default_group_order(master)
    unknown = set(m.group) - set(groups)
    if unknown:
        raise ValueError(f"groups {sorted(unknown)} missing from group order {groups}")
    paths, summary = [], []
    for feat, label in features.items():
        if feat not in m:
            continue
        cols = {g: m.loc[m.group == g, feat].dropna().reset_index(drop=True) for g in groups}
        table = pd.DataFrame(cols)
        ids = pd.DataFrame({f"{g}__animal_id": m.loc[m.group == g].loc[m[feat].notna(), "animal_id"]
                           .reset_index(drop=True) for g in groups})
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", feat)
        p = out_dir / f"{safe}.csv"
        table.to_csv(p, index=False)
        ids.to_csv(out_dir / f"{safe}__animal_ids.csv", index=False)
        paths.append(p)
        for g, v in cols.items():
            summary.append({"feature": feat, "label": label, "group": g, "n_animals": len(v),
                            "mean": v.mean() if len(v) else np.nan, "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                            "sem": v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else np.nan})
    summ = pd.DataFrame(summary)
    summ.to_csv(out_dir / "group_summary.csv", index=False)
    return paths, summ


# ------------------------------------------------------------------ correlations
def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        order = np.argsort(pv)
        ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty_like(pv)
        out[order] = np.clip(ranked, 0, 1)
        q[ok] = out
    return q


def interorgan_correlations(master: pd.DataFrame, features: Sequence[str], *, reference_organ: str = "heart",
                            min_animals: int = 5, by: str | None = None) -> pd.DataFrame:
    """Every reference-organ readout vs every readout of the other organs, across animals.
    ``by`` (e.g. ``condition``) adds within-stratum correlations, which separate a real
    inter-organ link from a pure group effect."""
    ref = [f for f in features if f.split(".")[0] == reference_organ]
    other = [f for f in features if f.split(".")[0] != reference_organ]
    strata = [("all", master)]
    if by:
        strata += [(f"{by}={k}", g) for k, g in master.groupby(by)]
    rows = []
    for name, d in strata:
        for a in ref:
            for b in other:
                x = d[[a, b]].dropna()
                n = len(x)
                row = {"stratum": name, "feature_ref": a, "feature_other": b, "n_animals": n,
                       "organ_other": b.split(".")[0]}
                if n >= min_animals and x[a].nunique() > 1 and x[b].nunique() > 1:
                    rho, ps = stats.spearmanr(x[a], x[b])
                    r, pp = stats.pearsonr(x[a], x[b])
                    row |= {"spearman_rho": rho, "spearman_p": ps, "pearson_r": r, "pearson_p": pp}
                else:
                    row |= {"spearman_rho": np.nan, "spearman_p": np.nan, "pearson_r": np.nan, "pearson_p": np.nan}
                rows.append(row)
    out = pd.DataFrame(rows)
    for meth in ("spearman", "pearson"):
        out[f"{meth}_q_bh"] = np.nan
        for _, idx in out.groupby("stratum").groups.items():
            out.loc[idx, f"{meth}_q_bh"] = bh_fdr(out.loc[idx, f"{meth}_p"].to_numpy())
    return out


def correlation_heatmap(corr: pd.DataFrame, labels: dict[str, str], path: Path, stratum: str = "all") -> Path:
    d = corr[corr.stratum == stratum]
    rows, cols = list(dict.fromkeys(d.feature_ref)), list(dict.fromkeys(d.feature_other))
    cell, left, top = 46, 300, 230
    img = Image.new("RGB", (left + cell * len(cols) + 20, top + cell * len(rows) + 50), "white")
    dr = ImageDraw.Draw(img)
    for j, c in enumerate(cols):  # rotated column labels
        t = Image.new("RGB", (top - 10, cell), "white")
        ImageDraw.Draw(t).text((4, cell // 2 - 6), labels.get(c, c)[:40], fill="black")
        t = t.rotate(90, expand=True)
        img.paste(t, (left + j * cell, 5))
    for i, r in enumerate(rows):
        dr.text((6, top + i * cell + cell // 2 - 6), labels.get(r, r)[:46], fill="black")
        for j, c in enumerate(cols):
            v = d[(d.feature_ref == r) & (d.feature_other == c)]
            rho = float(v.spearman_rho.iloc[0]) if len(v) else np.nan
            q = float(v.spearman_q_bh.iloc[0]) if len(v) else np.nan
            if np.isfinite(rho):
                a = abs(rho)
                col = (255, int(255 * (1 - a)), int(255 * (1 - a))) if rho > 0 else (int(255 * (1 - a)), int(255 * (1 - a)), 255)
            else:
                col = (220, 220, 220)
            x0, y0 = left + j * cell, top + i * cell
            dr.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=col)
            txt = f"{rho:+.2f}" if np.isfinite(rho) else "n/a"
            ink = "white" if np.isfinite(rho) and abs(rho) > 0.6 else "black"
            dr.text((x0 + 6, y0 + 10), txt, fill=ink)
            if np.isfinite(q) and q < 0.05:
                dr.text((x0 + 18, y0 + 24), "*", fill=ink)
    n = int(d.n_animals.max()) if len(d) else 0
    dr.text((6, top + cell * len(rows) + 12),
            f"Spearman rho across animals (n<={n}), {stratum}; * BH-FDR q < 0.05; red +, blue -", fill="black")
    img.save(path)
    return path


# ------------------------------------------------------------------ orchestration
def aggregate_runs(sources: Sequence[Path], out_dir: Path, *, group_order: Sequence[str] | None = None,
                   reference_organ: str = "heart", min_animals: int = 5, correlate_by: str | None = "condition",
                   extra_features: Sequence[str] = ()) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sec = load_sections(sources)
    long = animal_long(sec)
    feats = key_features(long)
    for f in extra_features:
        if f not in set(long.feature):
            raise ValueError(f"unknown feature {f!r}; see animal_long.csv")
        feats.setdefault(f, f)
    master = wide(long, list(feats))
    master_all = wide(long, None, qc=True)
    for name, df in {"animal_long": long, "animal_master": master, "animal_master_all": master_all}.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        if name != "animal_master_all":
            df.to_csv(out_dir / f"{name}.csv", index=False)
    prism, summ = prism_tables(master, feats, out_dir / "prism", group_order)
    organs = {f.split(".")[0] for f in feats}
    corr = None
    if reference_organ in organs and len(organs) > 1:
        corr = interorgan_correlations(master, list(feats), reference_organ=reference_organ,
                                       min_animals=min_animals, by=correlate_by)
        corr.insert(3, "label_ref", corr.feature_ref.map(feats))
        corr.insert(4, "label_other", corr.feature_other.map(feats))
        corr.to_csv(out_dir / "correlations.csv", index=False)
        correlation_heatmap(corr, feats, out_dir / "correlations_spearman.png")
    rec = RunRecord(command="aggregate", parameters={"sources": [str(s) for s in sources], "reference_organ":
                                                     reference_organ, "min_animals": min_animals,
                                                     "correlate_by": correlate_by})
    info = {"n_animals": int(master.animal_id.nunique()), "n_sections": int(len(sec)),
            "organs_stains": sorted({f"{o}.{s}" for o, s in zip(long.organ, long.stain, strict=True)}),
            "readouts": feats, "groups": group_order or default_group_order(master),
            "sections_per_animal": sec.groupby(["organ_key", "stain"]).animal_id.value_counts().describe().to_dict(),
            "run_record": rec.model_dump()}
    (out_dir / "aggregate.json").write_text(json.dumps(info, indent=2, default=str))
    return {"master": master, "long": long, "correlations": corr, "prism": prism, "group_summary": summ, **info}
