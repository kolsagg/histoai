"""Ajan çıktısı gizlilik denetimi: her ``--json`` komutunun testi bunu çağırır.

Kullanım (sonraki komutlar için de aynı)::

    res = runner.invoke(app, ["<komut>", ..., "--json"])
    env = assert_agent_safe(res.stdout, sheet, extra_paths=[proje_klasoru])

stdout tek bir JSON zarfı değilse ya da fikstür projesinin numune adı, grup etiketi,
dosya yolu veya kesit bazında bir ölçüm değeri çıktıda geçiyorsa AssertionError verir.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from histoai.metadata import SampleSheet

# kesit tablosunda ölçüm olmayan sütunlar (kimlik ve süre)
_NOT_MEASUREMENTS = {"runtime_s", "series", "depot"}


def private_strings(sheet: Path, extra_paths: Iterable[Path] = ()) -> set[str]:
    """Numune adları, grup etiketleri ve dosya yolları (tam yol, posix yol, dosya adı)."""
    out: set[str] = set()
    paths = [sheet, sheet.parent, *extra_paths]
    for s in SampleSheet.load(sheet).samples:
        out |= {s.animal_id, s.section_id, s.genotype, s.condition}
        paths.append(s.file)
    for p in paths:
        p = Path(p)
        out |= {str(p), p.as_posix(), str(p.resolve()), p.resolve().as_posix(), p.name}
    return {x for x in out if x}


def section_values(run_dirs: Iterable[Path]) -> set[float]:
    """Kesit bazında ölçüm değerleri (``sections.csv`` içindeki sayısal ölçüm sütunları)."""
    vals: set[float] = set()
    for d in run_dirs:
        df = pd.read_csv(Path(d) / "sections.csv")
        num = df.drop(columns=[c for c in _NOT_MEASUREMENTS if c in df], errors="ignore").select_dtypes("number")
        # küçük tam sayılar (0, 1, 2 ...) sayaçlarla rastlantısal çakışır; onlar sızıntı sayılmaz
        vals |= {float(v) for v in num.to_numpy().ravel()
                 if math.isfinite(v) and not (float(v).is_integer() and abs(v) < 100)}
    return vals


def _leaves(x: Any) -> Iterator[Any]:
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from _leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from _leaves(v)
    else:
        yield x


def _contains(text: str, needle: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(needle)}(?![A-Za-z0-9])", text) is not None


def assert_agent_safe(stdout: str, sheet: Path, *, run_dirs: Iterable[Path] = (),
                      extra_paths: Iterable[Path] = (), stderr: str = "") -> dict[str, Any]:
    """stdout = yalnız JSON zarfı ve içinde gizli veri yok; ``stderr`` (ajan onu da okur) gizli dize
    içermiyor. Çözülmüş zarfı döndürür."""
    env = json.loads(stdout)  # stdout'ta JSON dışında bir şey varsa burada kırılır
    assert set(env) == {"ok", "command", "run_id", "summary", "error"}, env
    secrets = private_strings(sheet, extra_paths)
    values = section_values(run_dirs)
    leaked = [s for s in secrets if _contains(stderr, s)]
    assert not leaked, f"gizli dize stderr'de: {leaked!r}"
    for leaf in _leaves(env):
        if isinstance(leaf, str):
            leaked = [s for s in secrets if _contains(leaf, s)]
            assert not leaked, f"gizli dize ajan çıktısında: {leaked!r}"
        elif isinstance(leaf, int | float) and not isinstance(leaf, bool):
            hit = [v for v in values if math.isclose(leaf, v, rel_tol=1e-9, abs_tol=1e-12)]
            assert not hit, f"kesit bazında değer ajan çıktısında: {leaf!r}"
    return env
