from __future__ import annotations
import re

import argparse
import base64
import io
import json
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


FEATURE_NAMES = [
    "tissue_fraction",
    "wga_mean",
    "wga_p95_p50",
    "wga_coherence",
    "ib4_density",
    "ib4_coherence",
    "dapi_fraction",
    "fold_artifact_score",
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


def extract_tile_features(rgb_tile: np.ndarray) -> dict[str, float]:
    """Extracts an 8D morphological & intensity descriptor from an RGB tile (R=WGA, G=IB4, B=DAPI)."""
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

    def _matrix(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = np.array([[e.features[k] for k in FEATURE_NAMES] for e in self.entries], dtype=np.float32)
        y = np.array([e.label for e in self.entries], dtype=np.float32)
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-5
        return (X - mu) / sd, y, mu, sd

    def predict_score(self, feat: dict[str, float]) -> float:
        prior = heuristic_transverse_score(feat)
        if len(self.entries) < 4 or len({e.label for e in self.entries}) < 2:
            return prior

        X_norm, y, mu, sd = self._matrix()
        x_q = (np.array([feat[k] for k in FEATURE_NAMES], dtype=np.float32) - mu) / sd

        lam = 1.5
        w = np.linalg.solve(X_norm.T @ X_norm + lam * np.eye(X_norm.shape[1]), X_norm.T @ (y - 0.5))
        raw_pred = float(0.5 + x_q @ w)

        sims = (X_norm @ x_q) / (np.linalg.norm(X_norm, axis=1) * (np.linalg.norm(x_q) + 1e-6) + 1e-6)
        top_idx = np.argsort(sims)[::-1][: min(5, len(sims))]
        knn_pred = float(np.average(y[top_idx], weights=np.maximum(sims[top_idx] + 1.0, 0.05)))

        learned = 0.5 * np.clip(raw_pred, 0.0, 1.0) + 0.5 * knn_pred
        alpha = min(len(self.entries) / 20.0, 0.85)
        return float(np.clip((1.0 - alpha) * prior + alpha * learned, 0.01, 0.99))

    def get_few_shot_examples(self, feat: dict[str, float], k_per_class: int = 1) -> list[MemoryEntry]:
        if not self.entries:
            return []
        X_norm, y, mu, sd = self._matrix()
        x_q = (np.array([feat[k] for k in FEATURE_NAMES], dtype=np.float32) - mu) / sd
        sims = (X_norm @ x_q) / (np.linalg.norm(X_norm, axis=1) * (np.linalg.norm(x_q) + 1e-6) + 1e-6)

        selected: list[MemoryEntry] = []
        for target_label in (1, 0):
            idxs = [i for i in np.argsort(sims)[::-1] if int(y[i]) == target_label and Path(self.entries[i].thumb_path).exists()]
            for i in idxs[:k_per_class]:
                selected.append(self.entries[i])
        return selected


class OllamaVisionReferee:
    """Queries local Ollama Qwen-VL and immediately unloads unified RAM via keep_alive=0."""

    def __init__(self, model: str | None = None, base_url: str = "http://localhost:11434") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model or self._discover_vision_model()

    def _discover_vision_model(self) -> str | None:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            names = [m["name"] for m in data.get("models", [])]
            for preferred in ("qwen3-vl", "qwen2.5vl", "qwen2-vl", "llava", "minicpm-v"):
                for name in names:
                    if preferred in name.lower():
                        return name
        except Exception:
            return None
        return None

    @staticmethod
    def _encode_image(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.resize((224, 224), Image.Resampling.BILINEAR).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def evaluate_tile(
        self,
        rgb_tile: np.ndarray,
        few_shot: list[MemoryEntry] | None = None,
        unload_after: bool = False,
    ) -> dict[str, Any] | None:
        if not self.model:
            return None

        arr = (np.clip(rgb_tile, 0, 1) * 255).astype(np.uint8) if rgb_tile.max() <= 1.0 else rgb_tile.astype(np.uint8)
        target_b64 = self._encode_image(Image.fromarray(arr))

        images: list[str] = []
        ref_notes: list[str] = []
        for idx, ex in enumerate(few_shot or [], start=1):
            images.append(self._encode_image(Image.open(ex.thumb_path)))
            tag = "VALID_TRANSVERSE_ROI" if ex.label == 1 else "REJECT_ARTIFACT"
            ref_notes.append(f"Reference image {idx}: {tag} ({ex.reason}).")

        images.append(target_b64)
        target_idx = len(images)

        system_prompt = (
            "You are an expert cardiac histopathologist evaluating mouse myocardium fluorescence microscopy tiles "
            "(Red = WGA sarcolemma/ECM, Green = IB4 capillaries, Blue = DAPI nuclei). "
            "Valid ROIs must contain predominantly cross-sectional (transverse) polygonal cardiomyocytes with punctate "
            "capillaries. Reject tiles dominated by longitudinal muscle fibers, papillary muscles, large vessel lumens, "
            "or tissue folds/tears. Respond strictly in JSON."
        )
        user_prompt = (
            "\n".join(ref_notes)
            + f"\nEvaluate image {target_idx}. Return JSON with keys: "
            '{"is_valid_transverse_roi": bool, "confidence": float (0-1), '
            '"transverse_myocyte_pct": int (0-100), "artifacts": [str], "reason": str (max 6 words)}. /no_think'
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt, "images": images},
            ],
            "stream": False,
            "keep_alive": 0 if unload_after else "2m",
            "think": False,
            "options": {"temperature": 0.1, "num_predict": 240},
        }

        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body.get("message", {}).get("content", "{}")
            m = re.search(r"\{.*\}", content, flags=re.DOTALL)
            raw_json = m.group(0) if m else content
            try:
                return json.loads(raw_json)
            except Exception:
                mv = re.search(r'"is_valid_transverse_roi"\s*:\s*(true|false)', content, re.I)
                mc = re.search(r'"confidence"\s*:\s*([0-9.]+)', content)
                if mv:
                    return {
                        "is_valid_transverse_roi": mv.group(1).lower() == "true",
                        "confidence": float(mc.group(1)) if mc else 0.75,
                        "reason": "partial_json_recovered",
                    }
                raise
        except Exception as exc:
            return {"error": str(exc)}

    def unload(self) -> None:
        if not self.model:
            return
        payload = {"model": self.model, "keep_alive": 0}
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5).read()
        except Exception:
            pass


def score_candidate_tiles(
    tiles: list[tuple[str, np.ndarray]],
    memory_dir: Path,
    use_ollama: bool = True,
    ollama_model: str | None = None,
    max_vlm_tiles: int = 8,
    **_: Any,
) -> list[dict[str, Any]]:
    memory = ROIMemory(memory_dir)
    referee = OllamaVisionReferee(model=ollama_model) if use_ollama else None

    pre_scored = []
    for tile_id, rgb_tile in tiles:
        feat = extract_tile_features(rgb_tile)
        mem_score = memory.predict_score(feat)
        pre_scored.append((tile_id, rgb_tile, feat, mem_score))

    # Yalnizca en yuksek morfolojik skora sahip ilk N doku karosunu Qwen-VL ile dogrula
    eligible_indices = [
        idx for idx, (_, _, feat, _) in sorted(
            enumerate(pre_scored), key=lambda item: item[1][3], reverse=True
        )
        if feat["tissue_fraction"] >= 0.45
    ][:max_vlm_tiles]
    vlm_targets = set(eligible_indices)

    results: list[dict[str, Any]] = []
    vlm_done = 0
    for idx, (tile_id, rgb_tile, feat, mem_score) in enumerate(pre_scored):
        vlm_out = None
        if referee and referee.model and idx in vlm_targets:
            vlm_done += 1
            few_shot = memory.get_few_shot_examples(feat, k_per_class=1)
            print(f"[Smart ROI] Qwen-VL {vlm_done}/{len(vlm_targets)}: {tile_id}", flush=True)
            vlm_out = referee.evaluate_tile(
                rgb_tile,
                few_shot=few_shot,
                unload_after=(vlm_done == len(vlm_targets)),
            )

        if vlm_out and "is_valid_transverse_roi" in vlm_out:
            vlm_prob = float(vlm_out.get("confidence", 0.75)) if vlm_out["is_valid_transverse_roi"] else float(
                1.0 - vlm_out.get("confidence", 0.75)
            )
            final_score = 0.45 * mem_score + 0.55 * vlm_prob
            disagreement = abs(mem_score - vlm_prob) > 0.35
        else:
            final_score = mem_score
            disagreement = False

        uncertain = (0.38 <= final_score <= 0.68) or disagreement
        results.append(
            {
                "tile_id": tile_id,
                "final_score": round(float(final_score), 4),
                "memory_score": round(float(mem_score), 4),
                "accepted": bool(final_score >= 0.55),
                "uncertain_for_review": bool(uncertain),
                "features": feat,
                "qwen_verdict": vlm_out,
            }
        )

    if referee:
        referee.unload()

    return sorted(results, key=lambda r: r["final_score"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="HistoAI Smart ROI selector with Qwen-VL & active memory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score", help="Score a folder of RGB crop TIF/PNG files")
    p_score.add_argument("--crops-dir", type=Path, required=True)
    p_score.add_argument("--memory-dir", type=Path, required=True)
    p_score.add_argument("--no-ollama", action="store_true")
    p_score.add_argument("--model", type=str, default=None)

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
            use_ollama=not args.no_ollama,
            ollama_model=args.model,
        )
        print(json.dumps(ranked, indent=2))


if __name__ == "__main__":
    main()
