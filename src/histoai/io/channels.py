"""Channel-name normalisation: the single place to fix Leica channel naming quirks.

Leica files often store channels by LUT colour ("Green", "Red", "Gray") or by dye/filter
("FITC", "Alexa 488") rather than by biological target. Resolution order per channel:

1. ``channel_order`` (from the sample sheet or CLI) — positional, always wins when given,
2. regex aliases (``configs/channels.yaml``) on the raw name,
3. otherwise keep the raw name and mark it ``unmatched`` (plugins will then refuse to guess).

Wavelength/colour defaults are intentionally NOT built in: which dye sits on 488 depends on
the panel, and a wrong silent mapping would swap WGA and IB4.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from histoai.io.models import ChannelInfo

DEFAULT_ALIASES: dict[str, list[str]] = {
    "WGA": [r"\bwga\b", r"wheat\s*germ"],
    "IB4": [r"\bib4\b", r"isolectin", r"\bgs-?ib4\b", r"griffonia"],
    "DAPI": [r"\bdapi\b", r"hoechst"],
    "LAMININ": [r"laminin", r"\blam\b"],
    "CD31": [r"\bcd31\b", r"pecam"],
}


class ChannelMapper:
    def __init__(self, aliases: Mapping[str, Sequence[str]] | None = None) -> None:
        src = DEFAULT_ALIASES if aliases is None else aliases
        self._patterns = {k: [re.compile(p, re.IGNORECASE) for p in v] for k, v in src.items()}

    @classmethod
    def from_yaml(cls, path: Path | None) -> ChannelMapper:
        if path is None:
            return cls()
        data = yaml.safe_load(Path(path).read_text()) or {}
        merged = {**DEFAULT_ALIASES, **(data.get("aliases") or {})}
        return cls(merged)

    def resolve(
        self,
        raw_names: Sequence[str],
        channel_order: Sequence[str] | None = None,
        is_rgb: bool = False,
    ) -> list[ChannelInfo]:
        if is_rgb:
            return [ChannelInfo(index=i, raw_name=r, name=n, matched_by="rgb")
                    for i, (r, n) in enumerate(zip(raw_names, ("R", "G", "B"), strict=False))]
        if channel_order:
            if len(channel_order) != len(raw_names):
                raise ValueError(
                    f"channel_order has {len(channel_order)} names {list(channel_order)} but the "
                    f"image has {len(raw_names)} channels {list(raw_names)}"
                )
            return [ChannelInfo(index=i, raw_name=r, name=n, matched_by="channel_order")
                    for i, (r, n) in enumerate(zip(raw_names, channel_order, strict=True))]

        out: list[ChannelInfo] = []
        for i, raw in enumerate(raw_names):
            hits = [k for k, pats in self._patterns.items() if any(p.search(raw) for p in pats)]
            if len(hits) == 1:
                out.append(ChannelInfo(index=i, raw_name=raw, name=hits[0], matched_by="alias"))
            else:
                out.append(ChannelInfo(index=i, raw_name=raw, name=raw or f"C{i}"))
        names = [c.name for c in out if c.matched_by == "alias"]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"Several channels map to {sorted(dupes)}: {list(raw_names)}. "
                             "Pass channel_order explicitly.")
        return out
