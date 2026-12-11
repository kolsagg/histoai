"""Headless logic behind ``histoai ui``: series listing, thumbnails, sample-sheet drafting and
validation, parameter overrides, command building, run discovery and OS helpers.

Nothing here imports Streamlit, so all of it is tested with plain pytest. Analysis itself is
never re-implemented: the app runs the same ``histoai`` CLI commands in a subprocess (so long
runs stream progress and cannot freeze the page) and reads the files they write.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import ValidationError

from histoai.io import ChannelMapper, open_image
from histoai.metadata import SampleSheet
from histoai.metadata.schema import Organ, normalise_token
from histoai.plugins import available_plugins, get_plugin
from histoai.project_permissions import write_deny_rules
from histoai.qc.thumbnails import save_thumbnail

IMAGE_SUFFIXES = (".lif", ".ome.tif", ".ome.tiff", ".tif", ".tiff")
SHEET_COLUMNS = ["keep", "animal_id", "genotype", "condition", "organ", "stain", "section_id", "file", "series",
                 "channel_order", "depot", "pixel_size_um", "roi_mask"]
SHEET_FIELDS = SHEET_COLUMNS[1:]


# ------------------------------------------------------------------ finding and listing images
def find_images(paths: Iterable[str | Path], recursive: bool = True) -> list[Path]:
    """Expand files and folders into a sorted list of image files (.lif first-class)."""
    out: set[Path] = set()
    for raw in paths:
        p = Path(str(raw).strip().strip('"').strip("'")).expanduser()
        if not str(raw).strip():
            continue
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            out |= {f for f in it if f.is_file() and f.name.lower().endswith(IMAGE_SUFFIXES)
                    and not f.name.startswith("._")}
        elif p.is_file():
            out.add(p)
        else:
            raise FileNotFoundError(f"Not found: {p}")
    return sorted(out)


_OVERVIEW = re.compile(r"overview|navigator|preview|thumbnail|macro|label|snapshot", re.I)
_MERGED = re.compile(r"merg", re.I)


def _base_name(name: str) -> str:
    return re.split(r"[/_ ]?merg", name, flags=re.I)[0].strip("/_ ")


def classify_series(names: Sequence[str], sizes_yx: Sequence[tuple[int, int]], mosaic: Sequence[bool],
                    min_px: int = 512) -> list[str]:
    """Label each series: ``merged`` | ``tiles (merged exists)`` | ``tile scan`` | ``overview`` | ``image``."""
    merged_bases = {_base_name(n) for n in names if _MERGED.search(n)}
    kinds = []
    for n, (y, x), m in zip(names, sizes_yx, mosaic, strict=True):
        if _MERGED.search(n):
            kinds.append("merged")
        elif _OVERVIEW.search(n):
            kinds.append("overview")
        elif n.strip("/_ ") in merged_bases or (m and _base_name(n) in merged_bases):
            kinds.append("tiles (merged exists)")
        elif m or re.search(r"tile ?scan", n, re.I):
            kinds.append("tile scan")
        elif max(y, x) < min_px:
            kinds.append("overview")
        else:
            kinds.append("image")
    return kinds


def list_series(files: Sequence[Path], *, reader: str = "auto", channel_order: Sequence[str] | None = None,
                channel_mapper: ChannelMapper | None = None, min_px: int = 512) -> tuple[pd.DataFrame, list[str]]:
    """Metadata of every series in ``files`` (reads no pixels). Returns (table, errors)."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for f in files:
        try:
            with open_image(f, reader=reader, channel_order=list(channel_order) if channel_order else None,
                            channel_mapper=channel_mapper) as r:
                infos = r.series()
                adapter = r.name
        except Exception as e:  # noqa: BLE001  (one bad file must not hide the others)
            errors.append(f"{f.name}: {e}")
            continue
        kinds = classify_series([i.name for i in infos], [i.size_yx for i in infos],
                                [i.is_mosaic for i in infos], min_px)
        for info, kind in zip(infos, kinds, strict=True):
            c, z, y, x = info.shape_czyx
            hy, hx = info.physical_extent_mm
            rows.append({
                "file": str(f), "file_name": f.name, "series_index": info.index, "series": info.name, "kind": kind,
                "C": c, "Z": z, "Y": y, "X": x, "dtype": info.dtype, "rgb": info.is_rgb,
                "mosaic_tiles": info.n_tiles if info.is_mosaic else 1,
                "um_per_px": round(info.pixel_size.x_um, 4), "calibration": info.pixel_size.source,
                "extent_mm": f"{hy:.2f} x {hx:.2f}", "GB": round(info.nbytes / 1e9, 2),
                "channels": ", ".join(f"{ch.raw_name}->{ch.name}" if ch.raw_name != ch.name else ch.name
                                      for ch in info.channels),
                "adapter": adapter,
            })
    return pd.DataFrame(rows), errors


def filter_series(df: pd.DataFrame, *, hide_overview: bool = True, hide_unmerged_tiles: bool = True,
                  text: str = "", min_px: int = 0) -> pd.DataFrame:
    if df.empty:
        return df
    keep = pd.Series(True, index=df.index)
    if hide_overview:
        keep &= df["kind"] != "overview"
    if hide_unmerged_tiles:
        keep &= df["kind"] != "tiles (merged exists)"
    if min_px:
        keep &= df[["Y", "X"]].max(axis=1) >= min_px
    if text.strip():
        pat = re.escape(text.strip())
        keep &= df["series"].str.contains(pat, case=False) | df["file_name"].str.contains(pat, case=False)
    return df[keep]


def thumbnail(file: str | Path, series: int | str, cache_dir: Path, *, max_px: int = 384, reader: str = "auto",
              channel_order: Sequence[str] | None = None) -> Path:
    """Strided preview PNG of one series, cached by file identity + series + size."""
    f = Path(file)
    st = f.stat()
    key = hashlib.sha1(f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}|{series}|{max_px}|{channel_order}".encode())
    out = Path(cache_dir) / f"{key.hexdigest()[:20]}.png"
    if out.exists():
        return out
    with open_image(f, reader=reader, channel_order=list(channel_order) if channel_order else None) as r:
        info = r.get_series(series)
        save_thumbnail(r.get_dask(info.index), info, out, max_px=max_px)
    return out


# ------------------------------------------------------------------ sample sheet drafting
_ORGAN_HINTS = [(r"heart|cardiac|\blv\b|ventric", "heart"), (r"quad|muscle|\bgast", "quad"),
                (r"ewat|gwat|\bepi", "eWAT"), (r"iwat|\bscwat|inguinal", "iWAT"), (r"\bbat\b|brown", "BAT"),
                (r"adipo|\bwat\b|\bfat\b", "adipose")]
_STAIN_HINTS = [(r"wga|ib4|lectin", "wga_ib4"), (r"sirius|\bpsr\b|picro", "sirius_red"),
                (r"laminin|\blam\b|dystroph", "laminin_csa"), (r"\bh&?e\b|\bhne\b|hemato", "adipocyte_area")]
_NOT_ANIMAL = re.compile(r"^(s|sec|section|series|image|img|region|tile|tilescan|slide|cd|f)\d+$|^\d{3,}x$", re.I)
_ANIMAL = re.compile(r"^(?=.*\d)[A-Za-z]{0,6}[-_]?\d{1,4}[A-Za-z]?$")


def _tokens(text: str) -> str:
    return " " + re.sub(r"[^A-Za-z0-9&]+", " ", text).lower() + " "


def guess_metadata(file: str, series: str) -> dict[str, str]:
    """Best-effort suggestions from the file and series names; always shown for editing."""
    text = _tokens(f"{Path(file).name} {series}")
    out: dict[str, str] = {}
    for pat, organ in _ORGAN_HINTS:
        if re.search(pat, text):
            out["organ"] = organ
            break
    for pat, stain in _STAIN_HINTS:
        if re.search(pat, text):
            out["stain"] = stain
            break
    stem = re.sub(r"\.ome$", "", Path(file).stem, flags=re.I)
    for tok in re.split(r"[_\s.]+", stem):
        t = _tokens(tok)
        if any(re.search(pat, t) for pat, _ in _ORGAN_HINTS + _STAIN_HINTS) or _NOT_ANIMAL.match(tok):
            continue
        if _ANIMAL.match(tok):
            out["animal_id"] = tok
            break
    return out


def draft_sheet(selected: pd.DataFrame, defaults: dict[str, str] | None = None, guess: bool = True) -> pd.DataFrame:
    """Editable sample-sheet rows for the selected series (one row per series)."""
    rows = []
    for _, r in selected.iterrows():
        row = dict.fromkeys(SHEET_FIELDS, "")
        row.update({"file": r["file"], "series": r["series"], "keep": True})
        if guess:
            row.update(guess_metadata(r["file"], r["series"]))
        row.update({k: v for k, v in (defaults or {}).items() if v})
        rows.append(row)
    df = pd.DataFrame(rows, columns=SHEET_COLUMNS)
    return renumber_sections(df) if len(df) else df


def batch_fill(df: pd.DataFrame, values: dict[str, Any], rows: Sequence[int] | None = None,
               only_empty: bool = False) -> pd.DataFrame:
    """Set ``values`` (column -> value) on ``rows`` (positions; default all kept rows)."""
    out = df.copy()
    idx = out.index[list(rows)] if rows is not None else out.index[out["keep"].astype(bool)]
    for col, v in values.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        target = idx[out.loc[idx, col].fillna("").astype(str).str.strip() == ""] if only_empty else idx
        out.loc[target, col] = v
    return out


def renumber_sections(df: pd.DataFrame, overwrite: bool = False) -> pd.DataFrame:
    """Fill ``section_id`` with S1, S2 ... per animal x organ x stain, in table order."""
    out = df.copy()
    counters: dict[tuple, int] = {}
    for i, r in out.iterrows():
        if not bool(r.get("keep", True)):
            continue
        key = (str(r["animal_id"]), normalise_token(str(r["organ"] or "")), normalise_token(str(r["stain"] or "")))
        counters[key] = counters.get(key, 0) + 1
        if overwrite or not str(r["section_id"] or "").strip():
            out.at[i, "section_id"] = f"S{counters[key]}"
    return out


@dataclass
class SheetCheck:
    sheet: SampleSheet | None
    errors: list[str]
    warnings: list[str]

    @property
    def ok(self) -> bool:
        return self.sheet is not None and not self.errors


def sheet_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Kept rows, sample-sheet columns only, empty optional columns dropped."""
    kept = df[df["keep"].astype(bool)] if "keep" in df else df
    kept = kept[[c for c in SHEET_FIELDS if c in kept]].copy()
    empty = [c for c in kept if kept[c].fillna("").astype(str).str.strip().eq("").all()
             and c not in ("animal_id", "genotype", "condition", "organ", "stain", "section_id", "file")]
    return kept.drop(columns=empty).reset_index(drop=True)


def validate_sheet(df: pd.DataFrame, check_files: bool = True) -> SheetCheck:
    """Validate against the pydantic ``SampleSheet`` plus plugin/organ compatibility."""
    table = sheet_frame(df)
    if table.empty:
        return SheetCheck(None, ["no rows selected"], [])
    errors: list[str] = []
    for i, r in table.iterrows():  # row-level messages first, so the user knows which row to fix
        missing = [c for c in ("animal_id", "genotype", "condition", "organ", "stain", "section_id", "file")
                   if not str(r.get(c, "") or "").strip()]
        if missing:
            errors.append(f"row {i + 1}: missing {', '.join(missing)}")
    if errors:
        return SheetCheck(None, errors, [])
    try:
        sheet = SampleSheet.from_frame(table.astype(object))
    except ValidationError as e:
        msgs = []
        for err in e.errors():
            loc = err["loc"]
            where = f"row {loc[1] + 1} {loc[2]}" if len(loc) >= 3 and loc[0] == "samples" else ".".join(map(str, loc))
            msgs.append(f"{where}: {err['msg'].removeprefix('Value error, ')}")
        return SheetCheck(None, msgs, [])
    plugins = available_plugins()
    warnings: list[str] = []
    for i, s in enumerate(sheet.samples):
        if s.stain not in plugins:
            errors.append(f"row {i + 1}: no plugin for stain {s.stain!r} (have {', '.join(sorted(plugins))})")
        elif s.organ not in plugins[s.stain].supported_organs:
            errors.append(f"row {i + 1}: {s.stain} does not support organ {s.organ}")
    if check_files:
        warnings += [f"file not found: {f}" for f in sheet.missing_files()]
    animals = sheet.animals()
    one = animals[animals.n_sections == 1]
    if len(one):
        warnings.append(f"{len(one)} animal/organ/stain combinations have a single section (SD/CV will be NaN)")
    return SheetCheck(sheet if not errors else None, errors, warnings)


def save_sheet(df: pd.DataFrame, folder: str | Path, name: str = "sample_sheet.csv",
               overwrite: bool = False) -> Path:
    """Validate, write the CSV and read it back with ``SampleSheet.load``."""
    check = validate_sheet(df, check_files=False)
    if not check.ok:
        raise ValueError("Sample sheet invalid:\n  " + "\n  ".join(check.errors))
    path = Path(folder).expanduser() / name
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists (tick overwrite)")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet_frame(df).to_csv(path, index=False)
    SampleSheet.load(path)
    return path


def load_sheet_for_editing(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(Path(path).expanduser(), dtype=str, keep_default_na=False, comment="#")
    df.insert(0, "keep", True)
    for c in SHEET_COLUMNS:
        if c not in df:
            df[c] = ""
    return df[SHEET_COLUMNS + [c for c in df if c not in SHEET_COLUMNS]]


# ------------------------------------------------------------------ parameters
@dataclass(frozen=True)
class ParamControl:
    path: str  # dotted path in the plugin Params, e.g. "filters.min_circularity"
    label: str
    kind: str = "float"  # float | int | choice | bool
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str | bool, ...] = ()


_SHAPE = [ParamControl("filters.min_area_um2", "Min object area (µm²)", min=0.0, step=10.0),
          ParamControl("filters.max_area_um2", "Max object area (µm²)", min=1.0, step=50.0),
          ParamControl("filters.min_circularity", "Min circularity", min=0.0, max=1.0, step=0.05),
          ParamControl("filters.max_aspect_ratio", "Max aspect ratio", min=1.0, step=0.1),
          ParamControl("filters.min_solidity", "Min solidity", min=0.0, max=1.0, step=0.05),
          ParamControl("segmentation.threshold_scale", "Membrane threshold scale", min=0.1, max=3.0, step=0.05),
          ParamControl("segmentation.h_maxima_um", "Watershed seed depth (µm)", min=0.1, step=0.5)]
_WGA_SHAPE = [ParamControl("filters.min_area_um2", "Min CM area (µm²)", min=0.0, step=10.0),
              ParamControl("filters.max_area_um2", "Max CM area (µm²)", min=1.0, step=50.0),
              ParamControl("filters.min_axis_ratio", "Min minor/major axis", min=0.0, max=1.0, step=0.05),
              ParamControl("filters.min_solidity", "Min solidity", min=0.0, max=1.0, step=0.05),
              ParamControl("filters.min_enclosing_circle_fill", "Min enclosing-circle fill", min=0.0, max=1.0, step=0.05),
              *_SHAPE[-2:],
              ParamControl("capillaries.max_equivalent_diameter_um", "Max capillary diameter (µm)", min=1.0, step=1.0),
              ParamControl("fusion.cm_interior_erosion_um", "CM interior erosion for IB4 (µm)", min=0.0, step=0.5)]
PARAM_CONTROLS: dict[str, list[ParamControl]] = {
    "wga_ib4": [*_WGA_SHAPE,
                ParamControl("fibrosis.sarcolemma_ring_um", "WGA fibrosis: sarcolemmal ring (µm)", min=0.0, step=0.5),
                ParamControl("require_dapi_nucleus", "Require central DAPI nucleus", "choice", choices=(False, True))],
    "laminin_csa": _SHAPE,
    "adipocyte_area": _SHAPE,
    "sirius_red": [
        ParamControl("collagen.method", "Collagen detection", "choice", choices=("deconvolution", "lab", "hsv")),
        ParamControl("collagen.threshold", "Collagen threshold (deconvolution)", min=0.05, max=2.0, step=0.05),
        ParamControl("normalization.method", "Stain normalisation", "choice", choices=("collagen_reference", "none")),
        ParamControl("regions.perivascular_width_um", "Perivascular zone width (µm)", min=0.0, step=5.0),
        ParamControl("regions.roi_mask_mode", "ROI mask mode", "choice", choices=("add", "replace")),
    ],
}


def _get(d: dict[str, Any], path: str) -> Any:
    for k in path.split("."):
        d = d[k]
    return d


def param_defaults(stain: str) -> dict[str, Any]:
    """Current defaults for the controls exposed in the UI (read from the plugin's Params)."""
    full = get_plugin(stain).Params().model_dump(mode="json")
    return {c.path: _get(full, c.path) for c in PARAM_CONTROLS.get(stain, [])}


def param_overrides(stain: str, values: dict[str, Any]) -> dict[str, Any]:
    """Nested override dict with only the values that differ from the defaults, validated."""
    defaults = param_defaults(stain)
    nested: dict[str, Any] = {}
    for path, v in values.items():
        if path in defaults and v != defaults[path]:
            node = nested
            *parents, leaf = path.split(".")
            for k in parents:
                node = node.setdefault(k, {})
            node[leaf] = v
    get_plugin(stain).Params.model_validate(nested)  # raises on an invalid combination
    return nested


def write_params(stain_params: dict[str, dict[str, Any]], path: Path, all_stains: bool) -> Path | None:
    """Write a params YAML for ``analyze`` (``--stain all`` takes a stain -> params mapping)."""
    data = {k: v for k, v in stain_params.items() if v}
    if not data:
        return None
    if not all_stains:
        (data,) = data.values()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def registered_models(stain: str | None = None) -> list[str]:
    from histoai.hitl.registry import ModelRegistry

    try:
        refs = [mv.ref for mv in ModelRegistry().all()]
    except (OSError, ValueError):
        return []
    return [r for r in refs if stain is None or r.split("/")[0] == stain]


# ------------------------------------------------------------------ commands
def cli_cmd(*args: str | Path) -> list[str]:
    """The exact ``histoai`` command, run with this interpreter (works without the console script)."""
    return [sys.executable, "-m", "histoai.cli", *[a.as_posix() if isinstance(a, Path) else str(a) for a in args]]


def analyze_cmd(sheet: Path, out: Path, stain: str = "all", params: Path | None = None, model: str | None = None,
                animals: Sequence[str] = ()) -> list[str]:
    args: list[str | Path] = ["analyze", sheet, "--stain", stain, "--out", out]
    if params:
        args += ["--params", params]
    if model:
        args += ["--model", model]
    for a in animals:
        args += ["--animal", a]
    return cli_cmd(*args)


def aggregate_cmd(runs: Sequence[Path], out: Path, group_order: str = "", reference_organ: str = "heart",
                  min_animals: int = 5, correlate_by: str = "condition") -> list[str]:
    args: list[str | Path] = ["aggregate", *runs, "--out", out, "--reference-organ", reference_organ,
                              "--min-animals", str(min_animals), "--correlate-by", correlate_by]
    if group_order.strip():
        args += ["--group-order", group_order.replace(" ", "")]
    return cli_cmd(*args)


_SECTION_LINE = re.compile(r"^\S+/\S+: ")


def count_sections(sheet: Path, stain: str = "all", animals: Sequence[str] = ()) -> int:
    s = SampleSheet.load(sheet)
    return sum(1 for x in s.samples if (stain == "all" or x.stain == normalise_token(stain))
               and (not animals or x.animal_id in animals))


def is_section_line(line: str) -> bool:
    """``analyze`` prints one ``animal/section: metrics`` line per finished section."""
    return bool(_SECTION_LINE.match(line))


def run_streaming(cmd: Sequence[str], on_line: Callable[[str], None], cwd: Path | None = None,
                  env: dict[str, str] | None = None, on_tick: Callable[[], None] | None = None,
                  tick_s: float = 2.5) -> int:
    """Run a command, calling ``on_line`` for every output line; returns the exit code.

    With ``on_tick``, output is read on a background thread and ``on_tick`` runs on the calling
    thread every ``tick_s`` seconds even while the command prints nothing (live preview)."""
    proc = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            cwd=cwd, env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})})
    assert proc.stdout is not None
    if on_tick is None:
        for line in proc.stdout:
            on_line(line.rstrip("\n"))
        return proc.wait()

    import queue
    import threading

    q: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            q.put(line.rstrip("\n"))
        q.put(None)

    threading.Thread(target=pump, daemon=True).start()
    next_tick = time.monotonic()
    while True:
        now = time.monotonic()
        if now >= next_tick:
            on_tick()
            next_tick = now + tick_s
        try:
            item = q.get(timeout=max(0.05, next_tick - time.monotonic()))
        except queue.Empty:
            continue
        if item is None:
            break
        on_line(item)
    rc = proc.wait()
    on_tick()
    return rc


# ------------------------------------------------------------------ live preview
def live_status(out_dir: str | Path, since: float = 0.0) -> dict[str, Any] | None:
    """Newest ``live_progress.json`` under an analyze output dir (or its stain sub-folders),
    ignoring files older than ``since`` (epoch seconds, i.e. left over from an earlier run)."""
    from histoai.qc.live_progress import read_status

    st_ = read_status(Path(out_dir).expanduser())
    if st_ is None or float(st_.get("updated", 0)) < since:
        return None
    return st_


def live_caption(status: dict[str, Any]) -> str:
    """One line for the live preview: section, stage, tiles, objects so far, elapsed time."""
    parts = []
    tot = int(status.get("sections_total") or 0)
    if status.get("section"):
        n = min(int(status.get("sections_done") or 0) + (status.get("state") == "running"), tot)
        parts.append(f"section {status['section']}" + (f" ({n}/{tot})" if tot > 1 else ""))
    if status.get("stage"):
        parts.append(str(status["stage"]))
    if status.get("tiles_total"):
        t = f"{status.get('tiles_done', 0)}/{status['tiles_total']} tiles"
        if status.get("tiles_empty"):
            t += f" ({status['tiles_empty']} empty)"
        parts.append(t)
    if status.get("n_cm_so_far"):
        parts.append(f"{int(status['n_cm_so_far']):,} cells segmented so far")
    parts.append(f"{float(status.get('elapsed_sec', 0)):.0f} s")
    if status.get("state") == "failed":
        parts.append(f"FAILED: {status.get('error', '')}")
    return " · ".join(parts)


def launch_detached(cmd: Sequence[str], log: Path) -> subprocess.Popen:
    """Start a GUI tool (Napari) in its own process; the web page stays responsive."""
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log, "a")  # noqa: SIM115  (handle owned by the child process)
    return subprocess.Popen(list(cmd), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})


# ------------------------------------------------------------------ project folder
PROJECT_SUBDIRS = {"analysis": "01_analysis", "crops": "02_hitl_crops", "models": "03_models",
                   "results": "04_results", "manual": "05_manual"}


@dataclass(frozen=True)
class ProjectPaths:
    """One project folder; every tab derives its inputs/outputs from it::

        <root>/sample_sheet.csv
        <root>/01_analysis/      histoai analyze runs (tables, QC, Zarr label stores, live preview)
        <root>/02_hitl_crops/    crops/ (Napari correction), dataset/ (train/val), eval/,
                                 uncertain_tiles/ + roi_memory.json (Smart ROI gate teaching)
        <root>/03_models/        fine-tuned Cellpose registry (HISTOAI_MODELS_DIR)
        <root>/04_results/       summary_by_animal.csv, qc_images/, prism_tables/ (+ .internal/)
        <root>/.histoai/         UI files: parameter files, sample-sheet backups
    """

    root: Path

    @property
    def sample_sheet(self) -> Path:
        return self.root / "sample_sheet.csv"

    @property
    def analysis(self) -> Path:
        return self.root / PROJECT_SUBDIRS["analysis"]

    @property
    def crops_root(self) -> Path:
        return self.root / PROJECT_SUBDIRS["crops"]

    @property
    def crops(self) -> Path:
        return self.crops_root / "crops"

    @property
    def dataset(self) -> Path:
        return self.crops_root / "dataset"

    @property
    def eval(self) -> Path:
        return self.crops_root / "eval"

    @property
    def uncertain_tiles(self) -> Path:
        return self.crops_root / "uncertain_tiles"

    @property
    def roi_memory(self) -> Path:
        return self.crops_root / "roi_memory.json"

    @property
    def models(self) -> Path:
        return self.root / PROJECT_SUBDIRS["models"]

    @property
    def results(self) -> Path:
        return self.root / PROJECT_SUBDIRS["results"]

    @property
    def internal(self) -> Path:
        return self.root / ".histoai"

    def ensure(self) -> ProjectPaths:
        for d in (self.analysis, self.crops_root, self.models, self.results, self.internal):
            d.mkdir(parents=True, exist_ok=True)
        write_deny_rules(self.root, (v for k, v in PROJECT_SUBDIRS.items() if k != "models"))
        return self

    def stain_run(self, stain: str) -> Path | None:
        """The analysis run of ``stain`` (``01_analysis/<stain>`` from ``--stain all``, or
        ``01_analysis`` itself after a single-stain run), if it exists."""
        for d in (self.analysis / stain, self.analysis):
            if (d / "sections.csv").exists() and (d / f"params_{stain}.json").exists():
                return d
        return None


def project_paths(root: str | Path, create: bool = True) -> ProjectPaths:
    p = ProjectPaths(Path(root).expanduser().resolve())
    return p.ensure() if create else p


def save_project_sheet(df: pd.DataFrame, project: ProjectPaths) -> tuple[Path, Path | None]:
    """Save ``<project>/sample_sheet.csv``; an existing one is first copied to
    ``.histoai/sheet_backups/`` (returned as the second value)."""
    backup = None
    if project.sample_sheet.exists():
        bdir = project.internal / "sheet_backups"
        bdir.mkdir(parents=True, exist_ok=True)
        backup = bdir / f"sample_sheet_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        shutil.copyfile(project.sample_sheet, backup)
    return save_sheet(df, project.root, project.sample_sheet.name, overwrite=True), backup


def export_cmd(analysis: Path, results: Path, group_order: str = "", reference_organ: str = "heart",
               min_animals: int = 5, correlate_by: str = "condition") -> list[str]:
    args: list[str | Path] = ["export-results", analysis, "--out", results, "--reference-organ", reference_organ,
                              "--min-animals", str(min_animals), "--correlate-by", correlate_by]
    if group_order:
        args += ["--group-order", group_order]
    return cli_cmd(*args)


def load_results(results: Path) -> dict[str, Any] | None:
    """What tab 4 shows after an export (``None`` before the first one)."""
    from histoai.aggregate.export import INTERNAL_DIR, PRISM_DIR, QC_DIR, SUMMARY_NAME

    results = Path(results)
    agg = results / INTERNAL_DIR / "aggregate"
    if not (results / SUMMARY_NAME).exists() or not (agg / "aggregate.json").exists():
        return None
    out = load_aggregate(agg)
    out["export"] = json.loads((results / INTERNAL_DIR / "export.json").read_text())
    out["summary"] = results / SUMMARY_NAME
    out["prism"] = sorted(p for p in (results / PRISM_DIR).glob("*.csv") if "__" not in p.name)
    out["qc_images"] = sorted((results / QC_DIR).glob("*.png"))
    return out


def results_zip(results: Path) -> bytes:
    """``04_results`` as a zip (deliverables only, no ``.internal``) for the download button."""
    import io
    import zipfile

    results = Path(results)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(results.rglob("*")):
            rel = f.relative_to(results)
            if f.is_file() and not any(part.startswith(".") for part in rel.parts):
                z.write(f, f"{results.name}/{rel.as_posix()}")
    return buf.getvalue()


# ------------------------------------------------------------------ outputs
def find_runs(root: str | Path) -> list[Path]:
    """``histoai analyze`` output dirs (contain sections.csv) at or below ``root`` (depth <= 2)."""
    from histoai.aggregate.export import find_analysis_runs

    return find_analysis_runs(Path(root))


def run_sections(run: Path) -> pd.DataFrame:
    df = pd.read_csv(run / "sections.csv")
    df.insert(0, "run", run.name)
    return df


def qc_images(run: Path) -> pd.DataFrame:
    """One row per section folder with its QC PNGs: run/<animal>/<organ_stain_section>/qc_*.png."""
    rows = []
    for png in sorted(run.glob("*/*/qc_*.png")):
        rows.append({"animal_id": png.parent.parent.name, "section": png.parent.name, "image": png.stem,
                     "path": str(png)})
    return pd.DataFrame(rows, columns=["animal_id", "section", "image", "path"])


def eval_images(eval_dir: Path) -> list[Path]:
    return sorted(Path(eval_dir).glob("compare_*.png"))


def load_aggregate(agg: Path) -> dict[str, Any]:
    agg = Path(agg)
    out: dict[str, Any] = {"info": json.loads((agg / "aggregate.json").read_text())}
    out["master"] = pd.read_parquet(agg / "animal_master.parquet")
    corr = agg / "correlations.csv"
    out["correlations"] = pd.read_csv(corr) if corr.exists() else None
    heat = agg / "correlations_spearman.png"
    out["heatmap"] = heat if heat.exists() else None
    out["prism"] = sorted(p for p in (agg / "prism").glob("*.csv") if "__" not in p.name)
    return out


def readouts(master: pd.DataFrame) -> list[str]:
    skip = ("_sd_sections", "_cv_sections", ".n_sections")
    return [c for c in master.columns if c.count(".") >= 2 and not c.endswith(skip)]


def dot_plot_frame(master: pd.DataFrame, feature: str, groups: Sequence[str], seed: int = 0) -> pd.DataFrame:
    """Long table for a one-dot-per-animal plot: group, x (jittered position), value, animal_id."""
    from histoai.aggregate.master import group_label

    d = master[["animal_id", "genotype", "condition", feature]].dropna(subset=[feature]).copy()
    d["group"] = [group_label(c, g) for c, g in zip(d.condition, d.genotype, strict=True)]
    order = {g: i for i, g in enumerate(groups)}
    d = d[d.group.isin(order)]
    rng = np.random.default_rng(seed)
    d["x"] = d.group.map(order) + rng.uniform(-0.15, 0.15, len(d))
    d = d.rename(columns={feature: "value"})
    return d[["animal_id", "group", "x", "value"]].reset_index(drop=True)


# ------------------------------------------------------------------ OS helpers
def open_folder_cmd(path: Path) -> list[str]:
    system = platform.system()
    if system == "Darwin":
        return ["open", Path(path).as_posix()]
    if system == "Windows":
        return ["explorer", str(path)]
    return ["xdg-open", Path(path).as_posix()]


def open_folder(path: Path) -> None:
    subprocess.Popen(open_folder_cmd(Path(path)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def osascript_choose(kind: str, prompt: str, multiple: bool = False, extensions: Sequence[str] = ()) -> str:
    """AppleScript for a native macOS picker that prints POSIX paths, one per line."""
    p = prompt.replace('"', "'")
    if kind == "folder":
        return f'POSIX path of (choose folder with prompt "{p}")'
    types = (" of type {" + ", ".join(f'"{e.lstrip(".")}"' for e in extensions) + "}") if extensions else ""
    if kind == "save":
        return f'POSIX path of (choose file name with prompt "{p}")'
    if multiple:
        return (f'set fs to choose file with prompt "{p}"{types} with multiple selections allowed\n'
                'set out to ""\nrepeat with f in fs\nset out to out & POSIX path of f & linefeed\nend repeat\nreturn out')
    return f'POSIX path of (choose file with prompt "{p}"{types})'


_TK = """
import sys, tkinter as tk
from tkinter import filedialog
kind, multiple, title = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
if kind == "folder":
    r = filedialog.askdirectory(title=title); r = [r] if r else []
elif multiple:
    r = list(filedialog.askopenfilenames(title=title))
else:
    r = filedialog.askopenfilename(title=title); r = [r] if r else []
print("\\n".join(r))
"""


def parse_paths(output: str) -> list[str]:
    return [ln.strip() for ln in output.splitlines() if ln.strip()]


def browse(kind: str = "file", prompt: str = "Choose", multiple: bool = False,
           extensions: Sequence[str] = ()) -> list[str]:
    """Native file/folder picker on the machine running the app (the paths never go through the
    browser, so multi-GB .lif files are never uploaded). macOS: osascript; elsewhere: tkinter in
    a helper process. Returns [] if cancelled or no dialog is available."""
    try:
        if platform.system() == "Darwin" and shutil.which("osascript"):
            res = subprocess.run(["osascript", "-e", osascript_choose(kind, prompt, multiple, extensions)],
                                 capture_output=True, text=True, timeout=600)
        else:
            res = subprocess.run([sys.executable, "-c", _TK, kind, "1" if multiple else "0", prompt],
                                 capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_paths(res.stdout) if res.returncode == 0 else []


def default_cache_dir() -> Path:
    from histoai.core.settings import Settings

    base = Settings.load().cache_dir or Path.home() / ".cache" / "histoai"
    return Path(base) / "ui_thumbnails"


ORGANS = [o.value for o in Organ] + ["eWAT", "iWAT", "BAT"]


# ------------------------------------------------------------------ HITL helpers
def model_params(stain: str, model: str | None) -> dict[str, Any]:
    """Params override that makes a plugin use a Cellpose model (registry ref, built-in or file).
    Goes into the params YAML, so it also applies with ``--stain all``."""
    if not model or model == "classical" or "segmentation" not in get_plugin(stain).Params.model_fields:
        return {}
    from histoai.hitl.registry import is_registry_ref

    spec = f"registry:{model.removeprefix('registry:')}" if is_registry_ref(model) else model
    return {"segmentation": {"backend": "cellpose", "cellpose_model": spec}}


def merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def dataset_summary(dataset: Path) -> dict[str, Any]:
    ds = json.loads((Path(dataset) / "dataset.json").read_text())
    items = ds["items"]
    splits = pd.Series(ds["splits"]).value_counts().to_dict()
    return {"stain": items[0]["stain"] if items else None, "organ": items[0].get("organ") if items else None,
            "n_crops": len(items), "channels": ds.get("channels", []), "groups_per_split": splits}


def train_config(dataset: Path, *, base_model: str = "cyto3", epochs: int = 100, device: str = "auto",
                 diameter_um: float | None = None, learning_rate: float | None = None,
                 base_config: Path | None = None) -> dict[str, Any]:
    """TrainConfig for ``histoai hitl train``: stain/organ come from the dataset itself."""
    from histoai.hitl.train import TrainConfig

    cfg: dict[str, Any] = yaml.safe_load(Path(base_config).read_text()) if base_config else {}
    info = dataset_summary(dataset)
    cfg |= {"stain": info["stain"], "organ": info["organ"], "base_model": base_model, "epochs": epochs,
            "device": device}
    if diameter_um:
        cfg["diameter_um"] = diameter_um
    if learning_rate:
        cfg["learning_rate"] = learning_rate
    if info["stain"] != "wga_ib4":
        cfg.pop("channel", None)  # membrane-signal plugins feed their own model input
    return TrainConfig.model_validate(cfg).model_dump()


# ------------------------------------------------------------------ Smart ROI teaching (tab 3)
def ollama_status(model: str = "qwen3-vl:8b", url: str = "http://localhost:11434", timeout: float = 1.5) -> str:
    """One line for the UI: is the local Ollama running and is ``model`` installed?"""
    import urllib.request

    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout) as resp:
            names = [m.get("name", "") for m in json.loads(resp.read().decode()).get("models", [])]
    except Exception:  # noqa: BLE001
        return "Ollama is not running: tiles are scored by the ROI memory only (start the Ollama app)"
    if model and model in names:
        return f"Qwen-VL referee ready ({model})"
    vl = [n for n in names if any(k in n.lower() for k in ("qwen3-vl", "qwen2.5vl", "qwen2-vl", "llava", "minicpm-v"))]
    if vl:
        return f"{model} not installed; would fall back to {vl[0]} only if the model parameter is empty"
    return f"Ollama runs but no vision model is installed: ollama pull {model}"


def uncertain_tiles(project: ProjectPaths) -> pd.DataFrame:
    """Unreviewed tiles saved by the Smart ROI gate (``02_hitl_crops/uncertain_tiles``)."""
    cols = ["tile_id", "section_id", "png", "json", "final_score", "memory_score", "reason", "qwen", "qwen_reason"]
    d = project.uncertain_tiles
    rows = []
    for j in sorted(d.glob("*.json")) if d.is_dir() else []:
        png = j.with_suffix(".png")
        if not png.exists():
            continue
        try:
            rec = json.loads(j.read_text())
        except (OSError, ValueError):
            continue
        qv = rec.get("qwen_verdict")
        if isinstance(qv, dict) and "error" not in qv and "is_valid_transverse_roi" in qv:
            conf = qv.get("confidence")
            qwen = ("transverse" if qv["is_valid_transverse_roi"] else "artifact") + (
                f" ({float(conf):.2f})" if isinstance(conf, int | float) else "")
            arts = ", ".join(str(a) for a in qv.get("artifacts") or [])
            qreason = (f"{arts}: " if arts else "") + str(qv.get("reason", ""))
        else:
            qwen = "no answer" if isinstance(qv, dict) else "not asked"
            qreason = str(qv.get("error", ""))[:120] if isinstance(qv, dict) else ""
        rows.append({"tile_id": rec.get("tile_id", j.stem), "section_id": rec.get("section_id", ""),
                     "png": png, "json": j, "final_score": rec.get("final_score"),
                     "memory_score": rec.get("memory_score"), "reason": rec.get("reason") or "",
                     "qwen": qwen, "qwen_reason": qreason})
    return pd.DataFrame(rows, columns=cols)


def roi_memory_stats(project: ProjectPaths) -> dict[str, int]:
    try:
        entries = json.loads(project.roi_memory.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        entries = []
    pos = sum(1 for e in entries if int(e.get("label", 0)) == 1)
    return {"n": len(entries), "approved": pos, "rejected": len(entries) - pos}


def roi_feedback(project: ProjectPaths, tile_json: Path, accepted: bool, reason: str | None = None) -> int:
    """Teach the ROI memory with one reviewed tile (``ROIMemory.add_feedback``), then move the
    tile to ``uncertain_tiles/reviewed/`` with the decision recorded. Returns the memory size."""
    from PIL import Image

    from histoai.smart_roi import ROIMemory

    tile_json = Path(tile_json)
    rec = json.loads(tile_json.read_text())
    png = tile_json.with_suffix(".png")
    rgb = np.asarray(Image.open(png).convert("RGB"))
    tile_id = rec.get("tile_id", tile_json.stem)
    if reason is None:
        auto = rec.get("reason") or ""
        reason = "user_approved_transverse" if accepted else f"user_rejected_{auto or 'artifact'}"
    mem = ROIMemory(project.crops_root)
    mem.add_feedback(tile_id=tile_id, section_id=str(rec.get("section_id", "")), accepted=accepted,
                     reason=reason, rgb_tile=rgb)
    done = tile_json.parent / "reviewed"
    done.mkdir(exist_ok=True)
    rec.update(feedback={"accepted": accepted, "reason": reason, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    (done / tile_json.name).write_text(json.dumps(rec, indent=2))
    shutil.move(str(png), done / png.name)
    tile_json.unlink()
    return len(mem.entries)
