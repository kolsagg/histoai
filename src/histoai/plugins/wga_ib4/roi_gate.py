"""Smart ROI gate: scores tissue tiles with :mod:`histoai.smart_roi` *before* segmentation.

Flow for one section (``WgaIb4Params.use_smart_roi``):

1. the section is cut into gate tiles of ``smart_roi.gate_tile_um`` (independent of the
   segmentation tile size, so a rejected region is small);
2. each gate tile is read once at ``smart_roi.thumb_px`` and turned into an RGB thumbnail
   (R = WGA, G = IB4, B = DAPI) with one section-wide percentile stretch per channel;
3. tiles with enough tissue (``min_tissue_frac``, :func:`smart_roi.extract_tile_features`) go
   to :func:`smart_roi.score_candidate_tiles` (ROI memory score + Qwen-VL referee via Ollama);
   Ollama is unloaded (``keep_alive=0``) before this function returns, also on errors, so the
   unified memory is free before Cellpose/MPS starts;
4. rejected tiles (longitudinal fibres, papillary muscle, lumen voids, folds/tears) leave the
   analysis: segmentation tiles fully inside them are skipped, objects centred in them are
   rejected (``reject_reason = smart_roi``) and the cross-sectional ROI and the fibrosis tissue
   mask exclude them. Uncertain tiles are kept by default and saved for review in
   ``02_hitl_crops/uncertain_tiles/`` (PNG thumbnail + JSON with scores and the verdict).

Safety valve: if more than ``max_reject_frac`` of the scored tiles would be rejected the gate
is treated as unreliable for that section (e.g. unusual staining) and nothing is rejected;
the section notes say so.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import pandas as pd
from PIL import Image

from histoai.core.tiling import Tile, TileGrid
from histoai.plugins.wga_ib4.params import SmartRoiParams

log = logging.getLogger(__name__)

ENV_DISABLE = "HISTOAI_SMART_ROI"  # "off" disables the gate (tests, batch reruns)
ENV_PROJECT = "HISTOAI_PROJECT"
UNCERTAIN_DIR = "uncertain_tiles"
REVIEWED_DIR = "reviewed"

REJECT_CLASSES = ("longitudinal", "papillary", "lumen", "fold")
_KEYWORDS: dict[str, tuple[str, ...]] = {
    "longitudinal": ("longitud", "oblique", "parallel fib", "elongated"),
    "papillary": ("papillary", "trabecul", "chordae"),
    "lumen": ("lumen", "vessel", "void", "empty", "background", "hole"),
    "fold": ("fold", "tear", "wrinkle", "crease", "bubble", "overlap"),
}


def smart_roi_disabled_by_env() -> bool:
    return os.environ.get(ENV_DISABLE, "").strip().lower() in {"0", "off", "false", "no"}


def crops_root_for(out_dir: Path) -> Path:
    """``<project>/02_hitl_crops`` for an analysis output dir: the project that contains
    ``01_analysis`` above ``out_dir``, else ``$HISTOAI_PROJECT``, else ``<out_dir>/smart_roi``."""
    out_dir = Path(out_dir).resolve()
    for parent in (out_dir, *out_dir.parents):
        if parent.name == "01_analysis":
            return parent.parent / "02_hitl_crops"
    if os.environ.get(ENV_PROJECT):
        return Path(os.environ[ENV_PROJECT]).expanduser() / "02_hitl_crops"
    return out_dir / "smart_roi"


def classify_rejection(result: dict[str, Any]) -> str:
    """One of REJECT_CLASSES (or ``low_score``) from the Qwen-VL verdict, else the features."""
    qv = result.get("qwen_verdict")
    if isinstance(qv, dict) and "error" not in qv:
        arts = qv.get("artifacts") or []
        text = " ".join([*(str(a) for a in arts), str(qv.get("reason", ""))]).lower()
        for cls in REJECT_CLASSES:
            if any(k in text for k in _KEYWORDS[cls]):
                return cls
    # without a referee answer only the unambiguous features name an artefact. Not the
    # coherence: smart_roi's per-pixel coherence is ~0.7 on transverse membrane networks too
    f = result.get("features") or {}
    if f.get("fold_artifact_score", 0.0) > 2.2:
        return "fold"
    if f.get("tissue_fraction", 1.0) < 0.45:
        return "lumen"
    return "low_score"


def _qwen_fields(qv: Any) -> dict[str, Any]:
    if not isinstance(qv, dict):
        return {"qwen_valid": None, "qwen_confidence": None, "qwen_transverse_pct": None,
                "qwen_artifacts": "", "qwen_reason": "", "qwen_error": ""}
    return {"qwen_valid": qv.get("is_valid_transverse_roi"), "qwen_confidence": qv.get("confidence"),
            "qwen_transverse_pct": qv.get("transverse_myocyte_pct"),
            "qwen_artifacts": ", ".join(str(a) for a in qv.get("artifacts") or []),
            "qwen_reason": str(qv.get("reason", "")), "qwen_error": str(qv.get("error", ""))}


@dataclass
class GateResult:
    status: str  # ok | off | disabled_by_env | unavailable: ... | error: ... | unreliable: ...
    cell_px: int = 1
    shape_yx: tuple[int, int] = (0, 0)
    reject: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))  # (ny, nx) gate grid
    tiles: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)
    model: str | None = None

    @property
    def active(self) -> bool:
        return bool(self.reject.size and self.reject.any())

    def rejected_at(self, y_px: Any, x_px: Any) -> np.ndarray:
        ys = np.asarray(y_px, float)
        if not self.active:
            return np.zeros(len(ys), bool)
        yi = np.clip((ys // self.cell_px).astype(int), 0, self.reject.shape[0] - 1)
        xi = np.clip((np.asarray(x_px, float) // self.cell_px).astype(int), 0, self.reject.shape[1] - 1)
        return self.reject[yi, xi]

    def lowres(self, shape: tuple[int, ...], f: int) -> np.ndarray:
        """Rejected mask on a grid subsampled by ``f`` (ROI / tissue masks)."""
        if not self.active:
            return np.zeros(shape[:2], bool)
        ry = np.clip(np.arange(shape[0]) * f // self.cell_px, 0, self.reject.shape[0] - 1)
        rx = np.clip(np.arange(shape[1]) * f // self.cell_px, 0, self.reject.shape[1] - 1)
        return self.reject[np.ix_(ry, rx)]

    def skip_tiles(self, grid: TileGrid) -> set[int]:
        """Segmentation tiles whose whole core lies in rejected gate tiles."""
        if not self.active:
            return set()
        out = set()
        for t in grid:
            y0, y1, x0, x1 = t.core
            sub = self.reject[y0 // self.cell_px: (y1 - 1) // self.cell_px + 1,
                              x0 // self.cell_px: (x1 - 1) // self.cell_px + 1]
            if sub.size and sub.all():
                out.add(t.index)
        return out

    def summary(self, px: float) -> dict[str, Any]:
        t = self.tiles
        dec = t["decision"].value_counts().to_dict() if len(t) else {}
        rej_area = 0.0
        if self.active and len(t):
            r = t[t["decision"] == "reject"]
            rej_area = float(((r.y1 - r.y0) * (r.x1 - r.x0)).sum()) * px * px / 1e6
        return {"smart_roi_status": self.status, "smart_roi_model": self.model,
                "smart_roi_n_tiles": int(len(t)), "smart_roi_n_scored": int(t["scored"].sum()) if len(t) else 0,
                "smart_roi_n_rejected": int(dec.get("reject", 0)), "smart_roi_n_uncertain": int(dec.get("uncertain", 0)),
                "smart_roi_rejected_area_mm2": rej_area}


def _stretch(planes: list[np.ndarray], pct: tuple[float, float]) -> list[tuple[float, float]]:
    out = []
    for p in planes:
        if p.size == 0:
            out.append((0.0, 1.0))
            continue
        sample = p.ravel()[:: max(1, p.size // 2_000_000)]
        lo, hi = np.percentile(sample, pct)
        out.append((float(lo), float(max(hi, lo + 1e-6))))
    return out


def to_rgb(raw: np.ndarray, lims: list[tuple[float, float]]) -> np.ndarray:
    """(3, Y, X) raw (missing channel = zeros) -> (Y, X, 3) uint8 with the section-wide stretch."""
    rgb = np.zeros((*raw.shape[1:], 3), np.uint8)
    for c in range(3):
        lo, hi = lims[c]
        if hi <= lo or not raw[c].any():
            continue
        rgb[..., c] = (np.clip((raw[c].astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return rgb


def run_gate(img: da.Array, channels: dict[str, int], px: float, p: SmartRoiParams, *,
             section_id: str, tile_prefix: str, crops_root: Path,
             on_stage: Callable[[str, int], Callable[[Tile, int, bool], None] | None] | None = None,
             smart_roi: Any = None) -> GateResult:
    """Score the gate tiles of one section. ``channels`` = role -> channel index (WGA, IB4,
    optional DAPI); ``smart_roi`` = module override (tests)."""
    if smart_roi is None:
        try:
            from histoai import smart_roi as smart_roi_mod
        except Exception as e:  # noqa: BLE001
            return GateResult(f"unavailable: cannot import histoai.smart_roi ({e})",
                              notes=[f"Smart ROI gate skipped: histoai.smart_roi not importable ({e})"])
        smart_roi = smart_roi_mod
    h, w = img.shape[-2:]
    cell = max(64, int(round(p.gate_tile_um / px)))
    grid = TileGrid((h, w), cell, 0)
    step = max(1, math.ceil(cell / p.thumb_px))
    roles = ("WGA", "IB4", "DAPI")

    # 1. read every gate tile once (thumbnail resolution, raw intensities)
    hook = on_stage("Smart ROI: reading tiles", grid.n_tiles) if on_stage else None
    raws: list[tuple[Tile, np.ndarray]] = []
    for t in grid:
        y0, y1, x0, x1 = t.core
        planes = [np.asarray(img[channels[r], y0:y1:step, x0:x1:step].compute()) if r in channels else None
                  for r in roles]
        shape = next(q.shape for q in planes if q is not None)
        raws.append((t, np.stack([q if q is not None else np.zeros(shape, np.float32) for q in planes])))
        if hook:
            hook(t, 0, False)
    lims = _stretch([np.concatenate([r[c].ravel() for _, r in raws]) for c in range(3)], (p.stretch_low_pct, 99.7))

    # 2. candidates = tiles with enough tissue
    rows: list[dict[str, Any]] = []
    candidates: list[tuple[str, np.ndarray]] = []
    rgbs: dict[str, tuple[Tile, np.ndarray]] = {}
    for t, raw in raws:
        rgb = to_rgb(raw, lims)
        tid = f"{tile_prefix}__g{t.index:04d}"
        feat = smart_roi.extract_tile_features(rgb)
        y0, y1, x0, x1 = t.core
        row = {"gate_tile": t.index, "tile_id": tid, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
               "tissue_fraction": feat.get("tissue_fraction", 0.0), "scored": False}
        if feat.get("tissue_fraction", 0.0) >= p.min_tissue_frac:
            candidates.append((tid, rgb))
            rgbs[tid] = (t, rgb)
            row["scored"] = True
        rows.append(row)
    del raws

    # 3. score (memory + Qwen-VL); Ollama is unloaded before returning, even on errors
    crops_root = Path(crops_root)
    crops_root.mkdir(parents=True, exist_ok=True)
    hook = on_stage(f"Smart ROI: scoring {len(candidates)} tiles (Qwen-VL)", len(candidates)) if on_stage else None
    use_ollama = p.use_vision_referee and os.environ.get("HISTOAI_NO_OLLAMA", "") in {"", "0"}
    model = p.ollama_model or None
    try:
        results = smart_roi.score_candidate_tiles(candidates, memory_dir=crops_root, use_ollama=use_ollama,
                                                  ollama_model=model) if candidates else []
    except Exception as e:  # noqa: BLE001  (a failing referee must never stop an analysis)
        log.warning("smart ROI scoring failed: %s", e)
        return GateResult(f"error: {e}", notes=[f"Smart ROI gate skipped: scoring failed ({e})"])
    finally:
        if use_ollama and p.unload_before_segmentation:
            try:
                smart_roi.OllamaVisionReferee(model=model).unload()
            except Exception as e:  # noqa: BLE001
                log.warning("could not unload the Ollama model: %s", e)
    if hook:
        for tid, _ in candidates:
            hook(rgbs[tid][0], 0, False)

    # 4. decisions
    by_id = {r["tile_id"]: r for r in results}
    reject = np.zeros((math.ceil(h / cell), math.ceil(w / cell)), bool)
    nx = reject.shape[1]
    n_err = 0
    for row in rows:
        r = by_id.get(row["tile_id"])
        if r is None:
            row.update(decision="not_scored", reason="", final_score=np.nan, memory_score=np.nan,
                       **_qwen_fields(None))
            continue
        qv = r.get("qwen_verdict")
        n_err += int(isinstance(qv, dict) and "error" in qv)
        uncertain = bool(r.get("uncertain_for_review"))
        accepted = bool(r.get("accepted"))
        if uncertain:
            decision = "uncertain"
        elif accepted:
            decision = "keep"
        else:
            decision = "reject"
        reason = classify_rejection(r) if not accepted or uncertain else ""
        if decision == "reject" and reason not in REJECT_CLASSES and not p.reject_low_score:
            decision = "uncertain"  # rejected without a recognised artefact: let a human decide
        row.update(decision=decision, reason=reason, final_score=r.get("final_score"),
                   memory_score=r.get("memory_score"), uncertain_for_review=uncertain or decision == "uncertain",
                   **{f"feat_{k}": v for k, v in (r.get("features") or {}).items()}, **_qwen_fields(qv))
        if decision == "reject" or (decision == "uncertain" and p.uncertain_action == "skip"):
            gi = row["gate_tile"]
            reject[gi // nx, gi % nx] = True
    tiles = pd.DataFrame(rows)
    notes: list[str] = []
    status = "ok"
    n_scored = int(tiles["scored"].sum()) if len(tiles) else 0
    if use_ollama and n_scored and n_err == n_scored:
        status = "ok (memory score only: Qwen-VL unavailable)"
        notes.append("Smart ROI: Ollama/Qwen-VL did not answer; tiles scored by the ROI memory only")
    n_rej = int((tiles.get("decision") == "reject").sum()) if len(tiles) else 0
    if n_scored and n_rej / n_scored > p.max_reject_frac:
        notes.append(f"Smart ROI: {n_rej}/{n_scored} tiles would be rejected (> max_reject_frac "
                     f"{p.max_reject_frac:g}); gate ignored for this section, please check qc_smart_roi.png")
        status = f"unreliable: {n_rej}/{n_scored} rejected"
        reject[:] = False
        tiles.loc[tiles["decision"] == "reject", "decision"] = "reject_ignored"

    # 5. uncertain tiles for the Tab 3 teaching panel
    review = crops_root / UNCERTAIN_DIR
    unc = tiles[tiles["decision"] == "uncertain"].sort_values("final_score", ascending=False) if len(tiles) else tiles
    saved = 0
    for _, row in unc.iterrows():
        if saved >= p.max_uncertain_saved:
            break
        tid = row["tile_id"]
        review.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgbs[tid][1]).save(review / f"{tid}.png")
        rec = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
        rec.update(section_id=section_id, pixel_size_um=px, thumb_step=step, uncertain_for_review=True,
                   qwen_verdict=by_id[tid].get("qwen_verdict"), features=by_id[tid].get("features"),
                   gate_status=status)
        (review / f"{tid}.json").write_text(json.dumps(rec, indent=2, default=_json_default))
        saved += 1
    if len(tiles):
        tiles["saved_for_review"] = tiles["tile_id"].isin(unc["tile_id"].head(saved))
    return GateResult(status, cell, (h, w), reject, tiles, notes, model)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "x"
