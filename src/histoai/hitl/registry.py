"""Versioned model registry: ``<models_dir>/<stain>/<organ>/<version>/``.

Each version directory holds the weights file and ``model.json`` (training config, dataset
fingerprint, metrics, base model, device, package versions). Versions are ``v001``, ``v002``
... and are never overwritten, so a run snapshot that names ``wga_ib4/heart/v003`` stays
reproducible. Refer to a model as ``<stain>/<organ>/<version>`` or ``<stain>/<organ>/latest``
(highest version), ``.../best`` (last one that passed the eval gate, ``best.json``, signed with the
approval key; unsigned or altered -> no best) or
``.../default`` (``best``; ``KeyError`` while no model has passed the gate yet, callers fall back to a built-in).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import histoai
from histoai.core.provenance import package_versions
from histoai.metadata.schema import normalise_token

ENV_MODELS_DIR = "HISTOAI_MODELS_DIR"
REGISTRY_PREFIX = "registry:"
_VERSION = re.compile(r"^v(\d{3,})$")
BEST_FILE = "best.json"
log = logging.getLogger("histoai.hitl.registry")


def default_models_dir() -> Path:
    return Path(os.environ.get(ENV_MODELS_DIR, "models")).expanduser()


def project_models_dir(project: Path) -> Path:
    """Projenin model kaydı: ``HISTOAI_MODELS_DIR`` verilmişse o (UI proje açınca onu ``03_models`` yapar),
    yoksa ``<proje>/03_models``; çalışma klasörüne göre ``./models`` yalnız projesiz koşular içindir."""
    from histoai.ui.core import ProjectPaths

    env = os.environ.get(ENV_MODELS_DIR)
    return Path(env).expanduser() if env else ProjectPaths(Path(project)).models


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ModelVersion:
    stain: str
    organ: str
    version: str
    path: Path  # version directory
    info: dict[str, Any]

    @property
    def ref(self) -> str:
        return f"{self.stain}/{self.organ}/{self.version}"

    @property
    def weights(self) -> Path:
        return self.path / self.info["weights_file"]

    def verify(self) -> None:
        """Raise if the weights file was changed after registration."""
        actual = sha256_file(self.weights)
        if actual != self.info["weights_sha256"]:
            raise ValueError(f"{self.ref}: weights checksum mismatch (file modified after registration)")


class ModelRegistry:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_models_dir()

    def _dir(self, stain: str, organ: str) -> Path:
        return self.root / normalise_token(stain) / normalise_token(organ)

    def versions(self, stain: str, organ: str) -> list[ModelVersion]:
        d = self._dir(stain, organ)
        if not d.is_dir():
            return []
        out = []
        for v in sorted((p for p in d.iterdir() if _VERSION.match(p.name)), key=lambda p: int(p.name[1:])):
            meta = v / "model.json"
            if meta.exists():
                out.append(ModelVersion(normalise_token(stain), normalise_token(organ), v.name, v,
                                        json.loads(meta.read_text())))
        return out

    def all(self) -> list[ModelVersion]:
        if not self.root.is_dir():
            return []
        return [mv for s in sorted(self.root.iterdir()) if s.is_dir()
                for o in sorted(s.iterdir()) if o.is_dir() for mv in self.versions(s.name, o.name)]

    def next_version(self, stain: str, organ: str) -> str:
        d = self._dir(stain, organ)
        nums = [int(m.group(1)) for p in (d.iterdir() if d.is_dir() else []) if (m := _VERSION.match(p.name))]
        return f"v{max(nums, default=0) + 1:03d}"

    def register(self, stain: str, organ: str, weights: Path, info: dict[str, Any],
                 *, move: bool = True) -> ModelVersion:
        """Copy/move ``weights`` into a new version directory and write ``model.json``."""
        version = self.next_version(stain, organ)
        vdir = self._dir(stain, organ) / version
        vdir.mkdir(parents=True, exist_ok=False)
        target = vdir / weights.name
        (shutil.move if move else shutil.copy2)(str(weights), target)
        meta = {
            "ref": f"{normalise_token(stain)}/{normalise_token(organ)}/{version}",
            "created_utc": datetime.now(UTC).isoformat(),
            "histoai_version": histoai.__version__,
            "packages": {k: v for k, v in package_versions().items() if k in {"torch", "cellpose", "numpy"}},
            **info,
            "weights_file": target.name,
            "weights_sha256": sha256_file(target),
        }
        (vdir / "model.json").write_text(json.dumps(meta, indent=2, default=str))
        return ModelVersion(normalise_token(stain), normalise_token(organ), version, vdir, meta)

    def update_info(self, mv: ModelVersion, **extra: Any) -> ModelVersion:
        """Add fields (e.g. evaluation metrics) to a version's model.json."""
        info = {**mv.info, **extra}
        (mv.path / "model.json").write_text(json.dumps(info, indent=2, default=str))
        return ModelVersion(mv.stain, mv.organ, mv.version, mv.path, info)

    def best(self, stain: str, organ: str) -> ModelVersion | None:
        """Eval kapısından geçen son sürüm; hiç geçen yoksa ``None``."""
        from histoai.proposals.approval import verify

        f = self._dir(stain, organ) / BEST_FILE
        try:
            data = json.loads(f.read_text())
            want = data["version"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        mv = next((mv for mv in self.versions(stain, organ) if mv.version == want), None)
        # imzasız (ajanın yazdığı ya da eski sürümden kalan) ya da değiştirilmiş işaretçi kapıdan geçmiş sayılmaz
        if mv is None or not verify(_best_payload(mv, data.get("advanced_utc")), data.get("sig")):
            log.warning("%s/%s: best.json signature missing or invalid; ignored (no gate-passed model)",
                        normalise_token(stain), normalise_token(organ))
            return None
        return mv

    def advance_best(self, ref: str, decision: str) -> bool:
        """``best`` işaretçisini ``ref`` sürümüne taşır; yalnız kapı kararı ``geçti`` ise. ``latest`` hep
        en yüksek sürümdür, kapıda kalan yeni model onu ilerletir ama ``best``i değil."""
        from histoai.eval.gate import PASSED

        if decision != PASSED:
            return False
        # kayan ref (latest/best/default) kapı koşusundan sonra başka sürüme kayabilir: yalnız sabit vNNN
        if not _VERSION.match(ref.removeprefix(REGISTRY_PREFIX).strip("/").split("/")[-1]):
            raise ValueError(f"{ref}: best can only advance to a pinned version (stain/organ/vNNN)")
        from histoai.proposals.approval import sign

        mv = self.resolve(ref)
        at = datetime.now(UTC).isoformat()
        (self._dir(mv.stain, mv.organ) / BEST_FILE).write_text(
            json.dumps({"version": mv.version, "advanced_utc": at, "sig": sign(_best_payload(mv, at))}))
        return True

    def resolve(self, ref: str) -> ModelVersion:
        """``stain/organ/vNNN`` or ``stain/organ/latest`` (optionally prefixed ``registry:``)."""
        ref = ref.removeprefix(REGISTRY_PREFIX)
        parts = ref.strip("/").split("/")
        if len(parts) != 3:
            raise ValueError(f"Model reference {ref!r} must look like wga_ib4/heart/v001 or wga_ib4/heart/latest")
        stain, organ, version = parts
        versions = self.versions(stain, organ)
        if not versions:
            raise KeyError(f"No registered models for {stain}/{organ} in {self.root}")
        if version == "latest":
            return versions[-1]
        if version in {"best", "default"}:
            if (b := self.best(stain, organ)) is not None:
                return b
            raise KeyError(f"{ref}: no model has passed the eval gate yet")
        for mv in versions:
            if mv.version == version:
                return mv
        raise KeyError(f"{ref} not found; available: {[m.version for m in versions]}")


def _best_payload(mv: ModelVersion, advanced_utc: Any) -> dict[str, Any]:
    """best.json imzasının kapsadığı alanlar: kayıt yeri, sürüm ve ağırlık özeti (başka organa kopyalanan ya da
    ağırlığı değiştirilen işaretçi geçmez)."""
    return {"kind": "best", "ref": mv.ref, "weights_sha256": mv.info.get("weights_sha256"),
            "advanced_utc": advanced_utc}


def is_registry_ref(value: str) -> bool:
    return value.startswith(REGISTRY_PREFIX) or bool(re.match(r"^[a-z0-9_]+/[a-z0-9_]+/(v\d{3,}|latest|best|default)$", value))
