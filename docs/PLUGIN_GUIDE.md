# Adding a stain plugin

A plugin turns **one section** into object tables + a section summary. Everything else (reading
`.lif`, µm calibration, channel naming, tiling, run records, `sections.*`, animal-level
aggregation, Prism tables, inter-organ correlations, HITL crop export) is done by the engine,
so a new stain is usually one file plus a test.

```
sample sheet row ──► reader + calibration ──► channel mapping ──► YourAnalyzer.analyze()
                                                                      │  tables, section_summary, QC PNGs, params
engine: sections.csv/.parquet ◄───────────────────────────────────────┘
        animals.csv  (mean, SD, CV, n_sections per animal; *_pooled ratios)
histoai aggregate ──► animal_master + prism/<key_metric>.csv + correlations.csv
```

## 1. The contract (`histoai/plugins/base.py`)

```python
from histoai.plugins.base import AnalysisResult, BaseStainAnalyzer, PluginError
from histoai.plugins.registry import register_plugin

class MusclinParams(BaseModel):                  # pydantic, extra="forbid" recommended
    model_config = ConfigDict(extra="forbid")
    signal_channel: str = "MUSCLIN"
    background_percentile: float = Field(5.0, ge=0, le=50)

@register_plugin
class MusclinIntensityAnalyzer(BaseStainAnalyzer):
    key = "musclin_if"                           # == sample sheet `stain` (case/space-insensitive)
    description = "Musclin IF mean intensity per fiber (quad)"
    required_channels = ("MUSCLIN", "LAMININ")   # canonical names after channel mapping
    optional_channels = ("DAPI",)
    supported_organs = (Organ.QUAD,)
    Params = MusclinParams
    ratio_metrics = {"musclin_pos_fiber_frac": ("n_musclin_pos", "n_fiber_accepted", 1.0)}
    key_metrics = {"musclin_mean_intensity_bgsub": "Musclin IF (a.u.)",
                   "musclin_pos_fiber_frac_pooled": "Musclin+ fibers (fraction)"}

    def analyze(self, image, info, sample, out_dir) -> AnalysisResult:
        present = self.check(info, sample)       # organ + channels; raises PluginError
        ...
        return AnalysisResult(tables={"fibers": df}, section_summary=summary,
                              qc_images=[...], parameters=self.params.model_dump(mode="json"))
```

| Attribute | What it does |
|---|---|
| `key` | Stain name in the sheet; also the output folder for `analyze --stain all`. |
| `required_channels` / `optional_channels` | Checked by `self.check()`. Names are canonical (`WGA`, `IB4`, `DAPI`, `LAMININ`, …). Add new names + regex aliases in `io/channels.py` / `configs/channels.yaml`; users can always set `channel_order` in the sheet. |
| `supported_organs` | Organs from `metadata/schema.py` (`heart`, `quad`, `adipose`; depots like `eWAT` map to `adipose` + `depot`). |
| `Params` | Pydantic model; partial YAML via `analyze --params`. The full resolved params are saved to `params_<key>.json` for every run. |
| `ratio_metrics` | Section metrics that are ratios. Animal level reports the mean of section values **and** `<name>_pooled` = factor × Σnum / Σden (area-weighted, robust to small sections). Put the numerator and denominator in the summary as well. |
| `key_metrics` | The readouts that matter biologically: they become Prism tables, the default master-table columns and the correlation features. Use section metric names or `<ratio>_pooled`. |
| `hitl_target` + `hitl_predictor()` / `hitl_crop_predictor()` | Optional: lets `histoai hitl export-crops / eval` work on your instance segmentation. |

Rules the engine relies on:

* **Lazy:** `image` is a CZYX dask array. Never `.compute()` the whole section; use
  `core.tiling.TileGrid` + `run_tiled` (objects owned by the tile holding their centroid,
  halo ≥ largest object) or a strided overview for masks.
* **µm only:** pixel size is `info.pixel_size.x_um` and is already validated. Report areas in
  µm² / mm², densities per mm². Parameters are in µm, never pixels.
* **Section summary = flat dict of scalars.** Everything numeric is aggregated per animal
  automatically (mean, between-section SD/CV, `n_sections`). Bookkeeping keys such as
  thresholds, tile counts and runtimes are excluded by name in `aggregate/master.py:_NOT_METRICS`;
  add yours there if they are not readouts.
* **Calibrate once per section** (thresholds on a few sampled tiles), then apply per tile, so
  tiling cannot change results.
* **QC:** write at least one overlay PNG (`qc.overlays.render_overlay` gives legend + scale bar).
* Never aggregate sections yourself: the animal is the unit, and that happens downstream.

## 2. Shortcut for "cells outlined by a membrane": `MosaicAnalyzer`

`plugins/mosaic_base.py` is the shared engine behind `laminin_csa` (quad fibers) and
`adipocyte_area` (H&E adipocytes): membrane threshold → h-maxima watershed (tiled) → shape
filters → area stats, size-distribution fractions, density, tissue ROI and QC. A subclass only
supplies the membrane signal:

```python
@register_plugin
class DystrophinCsaAnalyzer(MosaicAnalyzer):
    key = "dystrophin_csa"; required_channels = ("DYSTROPHIN",); supported_organs = (Organ.QUAD,)
    Params = DystrophinParams            # subclass of MosaicParams with your defaults
    object_name, metric_prefix = "fiber", "fiber_csa_um2"
    key_metrics = {"fiber_csa_um2_mean": "Myofiber CSA (um2)"}

    def membrane_signal(self, info):
        i = info.channel_index("DYSTROPHIN")
        return lambda tile: tile[i:i + 1].astype(np.float32)      # (C,Y,X) -> (1,Y,X), bright = membrane
```

You get `hitl_target = "cells"` for free, so Cellpose fine-tuning works on it too.

## 3. Worked ideas for the next stains

**Musclin IF intensity (quad or heart).** Reuse the laminin segmentation for fibers (call
`LamininCsaAnalyzer`'s segmenter, or subclass `MosaicAnalyzer` and override `analyze` to add
intensity measures). Per fiber: mean Musclin intensity after background subtraction (a low
percentile of the tissue, or a no-primary control slide passed as a param). Section summary:
`musclin_mean_intensity_bgsub`, `n_musclin_pos` with a threshold fixed **per experiment**
(not per section, or you normalise away the effect). Keep acquisition settings in the sheet
(extra column) and refuse to compare runs with different exposure.

**Macrophage markers (CD68 / F4/80, any organ).** Instance counting like IB4 puncta in
`wga_ib4` (`wga_ib4.segment.BlobDetector` / `capillary_detector` is a template): nucleus-anchored detection (DAPI seeds,
marker-positive ring), report `n_macrophages`, `tissue_area_mm2` and
`ratio_metrics = {"macrophage_density_per_mm2": ("n_macrophages", "tissue_area_mm2", 1)}`.
For adipose crown-like structures, count macrophage clusters touching ≥ 3/4 of an adipocyte
membrane using the `adipocyte_area` labels.

**Fiber-type switching (MyHC I / IIa / IIb / IIx on quad).** Laminin segmentation gives fibers;
each MyHC channel gives a per-fiber mean intensity → type by thresholds (or argmax of
normalised intensities; unstained = IIx). Summary: `frac_type_I`, `frac_type_IIa`, …, plus
CSA per type (`csa_type_IIb_um2_mean`). Pooled ratios (`n_type_I / n_fiber_accepted`) are the
right animal-level readout.

## 4. Fixtures and tests (required)

1. **Synthetic generator with ground truth** in `src/histoai/fixtures/` (see
   `membrane_tissue.py`): deterministic from a seed, writes OME-TIFF + `ground_truth/*.json`
   with the expected summary, and a `write_*_fixture_set()` that makes a small sample sheet
   with ≥ 2 groups. Build in a known group effect.
2. **Accuracy test** (`tests/test_<stain>.py`): run `analyze_sheet` on the fixture, compare key
   metrics with ground truth (e.g. within 5 %), check the group effect direction, the QC PNG and
   that a wrong input (missing channel, RGB vs fluorescence) raises `PluginError`.
3. Add the stain to the `multiorgan` fixture (`fixtures/multiorgan.py`) if it should take part in
   the inter-organ correlations; `tests/test_phase5.py` then covers it end to end.
4. `histoai plugins` must list it; `ruff check` and the full `pytest` must pass headlessly.

## 5. Registering outside this repo

Lab-specific plugins can live in their own package:

```toml
# pyproject.toml of your package
[project.entry-points."histoai.plugins"]
musclin_if = "mylab_histo.musclin:MusclinIntensityAnalyzer"
```

`pip install -e .` it next to histoai and `histoai plugins` shows it. Built-ins are imported in
`plugins/registry.py:_load` instead.
