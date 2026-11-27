"""Synthetic, ground-truthed test images (used until real .lif files are available)."""

from histoai.fixtures.wga_ib4 import (
    SectionParams,
    SyntheticSection,
    generate_wga_ib4_section,
    write_fixture_set,
)

__all__ = ["SectionParams", "SyntheticSection", "generate_wga_ib4_section", "write_fixture_set"]
