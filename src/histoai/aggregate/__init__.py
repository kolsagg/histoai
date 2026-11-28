"""Animal-level aggregation: the animal, not the section, is the statistical unit."""

from histoai.aggregate.animal import aggregate_animals
from histoai.aggregate.master import aggregate_runs, animal_long, interorgan_correlations, load_sections

__all__ = ["aggregate_animals", "aggregate_runs", "animal_long", "interorgan_correlations", "load_sections"]
