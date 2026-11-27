"""Collapse section-level metrics to one row per animal (per organ and stain).

For every numeric section metric the animal row holds the mean over sections (``<m>``) and
the between-section SD (``<m>_sd_sections``). Ratio metrics declared by the plugin are also
pooled (``<m>_pooled`` = factor x sum(numerator) / sum(denominator)), which weights sections
by their size. Group statistics (Phase 5) must use these rows, never the section rows.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

KEYS = ["animal_id", "genotype", "condition", "organ", "stain"]
_SKIP = {"series", "index", "runtime_s", "pixel_size_um", "n_tiles", "tile_px", "overlap_px"}


def aggregate_animals(sections: pd.DataFrame,
                      ratio_metrics: Mapping[str, tuple[str, str, float]] | None = None) -> pd.DataFrame:
    if sections.empty:
        return pd.DataFrame(columns=KEYS)
    keys = [k for k in KEYS if k in sections.columns]
    num = [c for c in sections.select_dtypes(include=[np.number, "bool"]).columns
           if c not in keys and c not in _SKIP]
    g = sections.groupby(keys, dropna=False)
    out = g[num].mean(numeric_only=True)
    sd = g[num].std(ddof=1, numeric_only=True).add_suffix("_sd_sections")
    out = out.join(sd)
    out.insert(0, "n_sections", g.size())
    for name, (n, d, factor) in (ratio_metrics or {}).items():
        if n in sections.columns and d in sections.columns:
            sums = g[[n, d]].sum()
            out[f"{name}_pooled"] = factor * sums[n] / sums[d].replace(0, np.nan)
    return out.reset_index()
