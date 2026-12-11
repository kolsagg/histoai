from __future__ import annotations
import re

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, gaussian_filter, laplace
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops

from histoai import roi_classifier


FEATURE_NAMES = [
    "tissue_fraction",
    "wga_mean",
    "wga_p95_p50",
    "wga_coherence",
    "ib4_density",
    "ib4_coherence",
    "dapi_fraction",
    "fold_artifact_score",
    "aspect_ratio",
    "solidity",
    "min_feret_ratio",
    "object_density",
    "laplacian_var",
    "edge_density",
    "saturation_fraction",
]


def _structure_tensor_coherence(channel: np.ndarray, sigma: float = 3.0) -> float:
    """Measures directional alignment (0 = isotropic cross-section, 1 = parallel longitudinal fibers).

    The structure tensor is averaged over the tile *before* the coherence is computed. (A mean
    of per-pixel coherence is ~0.7 on any membrane network, because every single edge is locally
    oriented, so it cannot separate transverse polygons from longitudinal fibres.)"""
    gy, gx = np.gradient(channel.astype(np.float32))
    jxx = float(gaussian_filter(gx * gx, sigma=sigma).mean())
    jyy = float(gaussian_filter(gy * gy, sigma=sigma).mean())
    jxy = float(gaussian_filter(gx * gy, sigma=sigma).mean())
    num = np.sqrt((jxx - jyy) ** 2 + 4.0 * (jxy ** 2))
    den = jxx + jyy + 1e-6
    return float(num / den)


def _min_feret_ratio(region: Any, n_angles: int = 12) -> float:
    """MinFeret / MaxFeret: en dar kaliper genisligi bolu en genis (daire = 1, uzun lif -> 0)."""
    pts = np.argwhere(region.image_convex).astype(np.float32)
    ang = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    proj = pts @ np.stack([np.cos(ang), np.sin(ang)])
    widths = proj.max(axis=0) - proj.min(axis=0) + 1.0
    return float(widths.min() / (widths.max() + 1e-6))


def _cell_shape_features(r: np.ndarray, tissue: np.ndarray, max_objects: int = 300) -> dict[str, float]:
    """Hucre ici (koyu) nesnelerin sekil istatistikleri: kaba kesit-sekil ozeti, segmentasyon degil."""
    out = {"aspect_ratio": 0.0, "solidity": 0.0, "min_feret_ratio": 0.0, "object_density": 0.0}
    r_tis = r[tissue]
    if r_tis.size < 50 or float(np.ptp(r_tis)) < 1e-3:
        return out
    interior = binary_opening(tissue & (r < threshold_otsu(r_tis)), iterations=1)
    regs = [g for g in regionprops(label(interior)) if 12 <= g.area <= 0.2 * r.size][:max_objects]
    if not regs:
        return out
    return {
        "aspect_ratio": float(np.median([g.axis_major_length / (g.axis_minor_length + 1e-6) for g in regs])),
        "solidity": float(np.median([g.solidity for g in regs])),
        "min_feret_ratio": float(np.median([_min_feret_ratio(g) for g in regs])),
        "object_density": float(len(regs) / tissue.sum() * 1000.0),
    }


def _quality_features(arr: np.ndarray) -> dict[str, float]:
    """HistoQC tarzi kalite olculeri: odak (Laplace varyansi), kenar yogunlugu, doygun piksel orani."""
    gray = arr.mean(axis=-1)
    gy, gx = np.gradient(gray)
    return {
        "laplacian_var": float(laplace(gray).var()),
        "edge_density": float((np.hypot(gx, gy) > 0.05).mean()),
        "saturation_fraction": float((arr.max(axis=-1) >= 0.98).mean()),
    }


def extract_tile_features(rgb_tile: np.ndarray) -> dict[str, float]:
    """Extracts a morphological, intensity, cell-shape and quality descriptor from an RGB tile (R=WGA, G=IB4, B=DAPI)."""
    arr = rgb_tile.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / (255.0 if arr.max() <= 255.0 else 65535.0)

    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    tissue = (r > 0.06) | (g > 0.06) | (b > 0.06)
    tissue_fraction = float(tissue.mean())

    if tissue_fraction < 0.15:
        return {k: 0.0 for k in FEATURE_NAMES}

    r_tis = r[tissue]
    p50 = float(np.percentile(r_tis, 50))
    p95 = float(np.percentile(r_tis, 95))
    p99 = float(np.percentile(r_tis, 99))

    wga_mean = float(r_tis.mean())
    wga_p95_p50 = float(p95 / (p50 + 1e-4))
    wga_coherence = _structure_tensor_coherence(r, sigma=3.0)

    g_tis = g[tissue]
    ib4_thresh = np.percentile(g_tis, 85) if g_tis.size > 0 else 0.2
    ib4_density = float((g[tissue] > max(ib4_thresh, 0.12)).mean())
    ib4_coherence = _structure_tensor_coherence(g, sigma=2.5)

    dapi_fraction = float((b[tissue] > 0.12).mean())
    fold_artifact_score = float(p99 / (p95 + 1e-4))

    return {
        "tissue_fraction": tissue_fraction,
        "wga_mean": wga_mean,
        "wga_p95_p50": wga_p95_p50,
        "wga_coherence": wga_coherence,
        "ib4_density": ib4_density,
        "ib4_coherence": ib4_coherence,
        "dapi_fraction": dapi_fraction,
        "fold_artifact_score": fold_artifact_score,
        **_cell_shape_features(r, tissue),
        **_quality_features(arr),
    }


def heuristic_transverse_score(feat: dict[str, float]) -> float:
    """Prior biological score before user examples accumulate."""
    if feat["tissue_fraction"] < 0.45:
        return 0.05
    score = 0.50
    score += 0.20 * min(max((feat["tissue_fraction"] - 0.55) / 0.40, 0.0), 1.0)
    score -= 0.45 * max(feat["wga_coherence"] - 0.28, 0.0)
    score -= 0.30 * max(feat["ib4_coherence"] - 0.32, 0.0)
    score += 0.15 * min(feat["ib4_density"] / 0.15, 1.0)
    score += 0.10 * min(feat["dapi_fraction"] / 0.08, 1.0)
    if feat["fold_artifact_score"] > 2.2:
        score -= 0.25
    return float(np.clip(score, 0.01, 0.99))


@dataclass
class MemoryEntry:
    tile_id: str
    section_id: str
    label: int  # 1 = valid transverse ROI, 0 = reject artifact
    reason: str
    features: dict[str, float]
    thumb_path: str


class ROIMemory:
    """Incremental few-shot visual & feature memory stored in 02_hitl_crops/roi_memory.json."""

    def __init__(self, memory_dir: Path) -> None:
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir = self.memory_dir / "memory_thumbs"
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.memory_dir / "roi_memory.json"
        self.entries: list[MemoryEntry] = []
        self._load()

    def _load(self) -> None:
        if self.db_path.exists():
            raw = json.loads(self.db_path.read_text(encoding="utf-8"))
            self.entries = [MemoryEntry(**item) for item in raw]

    def save(self) -> None:
        self.db_path.write_text(
            json.dumps([asdict(e) for e in self.entries], indent=2),
            encoding="utf-8",
        )

    def _safe_thumb_path(self, tile_id: str) -> Path:
        # Karo kimligi dosya adi olur: izinli karakter listesi + cozulmus yolun thumbs_dir icinde kalmasi sart
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(tile_id)):
            raise ValueError(f"Gecersiz karo kimligi (yalniz harf, rakam, . _ - izinli): {tile_id!r}")
        path = (self.thumbs_dir / f"{tile_id}.png").resolve()
        if not path.is_relative_to(self.thumbs_dir.resolve()):
            raise ValueError(f"Karo kimligi thumbs klasorunun disina cikiyor: {tile_id!r}")
        return path

    def add_feedback(
        self,
        tile_id: str,
        section_id: str,
        accepted: bool,
        reason: str,
        rgb_tile: np.ndarray,
    ) -> MemoryEntry:
        feat = extract_tile_features(rgb_tile)
        thumb_path = self._safe_thumb_path(tile_id)
        arr = (np.clip(rgb_tile, 0, 1) * 255).astype(np.uint8) if rgb_tile.max() <= 1.0 else rgb_tile.astype(np.uint8)
        Image.fromarray(arr).resize((224, 224), Image.Resampling.BILINEAR).save(thumb_path)

        self.entries = [e for e in self.entries if e.tile_id != tile_id]
        entry = MemoryEntry(
            tile_id=tile_id,
            section_id=section_id,
            label=1 if accepted else 0,
            reason=reason,
            features=feat,
            thumb_path=str(thumb_path),
        )
        self.entries.append(entry)
        self.save()
        return entry

    def _features_of(self, e: MemoryEntry) -> dict[str, float] | None:
        """Eski kayitlarda yeni ozellikler yok: kucuk resimden yeniden hesaplanir, yoksa kayit atlanir."""
        if all(k in e.features for k in FEATURE_NAMES):
            return e.features
        thumb = Path(e.thumb_path)
        return extract_tile_features(np.array(Image.open(thumb).convert("RGB"))) if thumb.exists() else None

    def fit(self, min_labels: int = roi_classifier.MIN_LABELS) -> Any | None:
        """Etiketlerden siniflandirici; yetersiz etiket ya da tek sinif ise ``None`` (kural tabanli kapi)."""
        rows = [(f, e.label) for e in self.entries if (f := self._features_of(e)) is not None]
        if not rows:
            return None
        X = np.array([[f[k] for k in FEATURE_NAMES] for f, _ in rows], dtype=np.float64)
        return roi_classifier.fit(X, np.array([y for _, y in rows]), min_labels)

    def predict_score(self, feat: dict[str, float], model: Any | None = None) -> float:
        if model is None:
            return heuristic_transverse_score(feat)
        score = roi_classifier.predict_proba(model, np.array([feat[k] for k in FEATURE_NAMES], dtype=np.float64))
        return float(np.clip(score, 0.01, 0.99))


def score_candidate_tiles(
    tiles: list[tuple[str, np.ndarray]],
    memory_dir: Path,
    min_labels: int = roi_classifier.MIN_LABELS,
) -> list[dict[str, Any]]:
    """Karolari siniflandirici (yeterli etiket varsa) ya da kural tabanli skorla puanlar."""
    memory = ROIMemory(memory_dir)
    model = memory.fit(min_labels)
    results: list[dict[str, Any]] = []
    for tile_id, rgb_tile in tiles:
        feat = extract_tile_features(rgb_tile)
        score = memory.predict_score(feat, model)
        results.append(
            {
                "tile_id": tile_id,
                "final_score": round(score, 4),
                "memory_score": round(score, 4),
                "accepted": bool(score >= 0.55),
                "uncertain_for_review": bool(0.38 <= score <= 0.68),
                "features": feat,
                "method": "classifier" if model is not None else "rules",
            }
        )
    return sorted(results, key=lambda r: r["final_score"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="HistoAI Smart ROI selector with a local classifier & active memory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score", help="Score a folder of RGB crop TIF/PNG files")
    p_score.add_argument("--crops-dir", type=Path, required=True)
    p_score.add_argument("--memory-dir", type=Path, required=True)
    p_score.add_argument("--min-labels", type=int, default=roi_classifier.MIN_LABELS)

    p_fb = sub.add_parser("feedback", help="Teach ROI memory with an approved or rejected crop")
    p_fb.add_argument("--tile-image", type=Path, required=True)
    p_fb.add_argument("--memory-dir", type=Path, required=True)
    p_fb.add_argument("--section-id", type=str, default="manual")
    p_fb.add_argument("--accept", action="store_true")
    p_fb.add_argument("--reject", action="store_true")
    p_fb.add_argument("--reason", type=str, default="user_verified")

    args = parser.parse_args()

    if args.cmd == "feedback":
        if args.accept == args.reject:
            raise SystemExit("Specify exactly one of --accept or --reject")
        img = np.array(Image.open(args.tile_image).convert("RGB"))
        mem = ROIMemory(args.memory_dir)
        entry = mem.add_feedback(
            tile_id=args.tile_image.parent.name if args.tile_image.name == "image.tif" else args.tile_image.stem,
            section_id=args.section_id,
            accepted=args.accept,
            reason=args.reason,
            rgb_tile=img,
        )
        print(f"Saved feedback for {entry.tile_id} (label={entry.label}, total_examples={len(mem.entries)})")

    elif args.cmd == "score":
        paths = sorted(list(args.crops_dir.rglob("image.tif")) + list(args.crops_dir.rglob("*.png")))
        tiles: list[tuple[str, np.ndarray]] = []
        for p in paths:
            if "memory_thumbs" in p.parts or p.name.endswith(".qc.png"):
                continue
            tid = p.parent.name if p.name == "image.tif" else p.stem
            tiles.append((tid, np.array(Image.open(p).convert("RGB"))))
        ranked = score_candidate_tiles(
            tiles,
            memory_dir=args.memory_dir,
            min_labels=args.min_labels,
        )
        print(json.dumps(ranked, indent=2))


if __name__ == "__main__":
    main()
