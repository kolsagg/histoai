# HistoAI

Reproducible histology quantification for the HFpEF Musclin-axis project (Heart, Quad,
Adipose) from Leica LAS X `.lif` files: section-level image analysis per stain, then
**animal-level** tables across organs, GraphPad Prism exports and inter-organ correlations.

**Phases 1–6 done:** 1 I/O + metadata · 2 tiling engine + WGA/IB4 · 3 Sirius Red fibrosis ·
4 Napari HITL + Cellpose fine-tuning · 5 multi-organ aggregation, quad/adipose plugins, Prism +
correlation exports · 6 local web UI (`histoai ui`).

| Stain plugin (`--stain`) | Organ | Main readouts |
|---|---|---|
| `wga_ib4` | heart | cardiomyocyte CSA, capillary density, capillary:CM ratio, nuclei |
| `sirius_red` | heart | total / interstitial / perivascular fibrosis %, per-vessel table |
| `laminin_csa` | quad | myofiber CSA (mean/median/CV), min diameter, size distribution, fiber density |
| `adipocyte_area` | adipose (eWAT, iWAT, …) | adipocyte area mean/median, size distribution, density (H&E) |

New stains: [docs/PLUGIN_GUIDE.md](docs/PLUGIN_GUIDE.md).

## 1. Install (macOS Apple Silicon, Python 3.12)

```bash
git clone … histoai   # or unzip histoai-phase5.zip
cd histoai
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[lif,dev]"       # core + Leica readers (bioio, bioio-lif, readlif) + pytest/ruff
pip install -e ".[notebook]"      # optional: matplotlib + Jupyter for notebooks/
pip install -e ".[ml,gui]"        # optional: Cellpose + torch (MPS) and Napari review widgets (PyQt6)
pip install -e ".[ui]"            # optional: local web UI (Streamlit) -> histoai ui
pytest -m "not slow"              # fast set for work in progress: 290 tests, ~2.5 min
pytest                            # full run before finishing: 358 tests, ~18 min (both measured on a busy
                                  # 12-thread Windows PC); Napari/Cellpose live tests skip unless installed
histoai device                    # shows mps / cuda / cpu
```

Extras are independent: nothing in the core imports torch, cellpose, napari, streamlit or matplotlib, so
`pip install -e ".[dev]"` alone runs the whole suite (CI setting); tests that need an extra use
`pytest.importorskip`. Put big outputs on an external disk:
`export HISTOAI_OUTPUT_DIR=/Volumes/LabSSD/histoai` (models: `HISTOAI_MODELS_DIR`).

## Web UI: `histoai ui` (easiest start)

```bash
pip install -e ".[ui]"
histoai ui                      # opens http://localhost:8501 (dark theme); --port, --no-browser, --theme light
```

A local web page with four tabs; it runs only on your Mac (localhost) and **never uploads
images**: every file is picked by path (type it, or **Browse…** opens the native macOS dialog)
and read in place from the disk / external SSD.

1. **Inspect & sample sheet**: pick `.lif` files or a whole folder → every series with kind
   (merged / unmerged tiles / tile scan / overview), size, channels, µm/px and GB; toggles hide
   navigator/overview images and tile scans that also have a Merged series; strided thumbnails on
   demand (cached). Tick series → they become rows of an editable sheet with suggestions from the
   file names (`M03_heart_WGA.lif` → animal M03, heart, wga_ib4), batch fill (genotype, condition,
   organ, stain, channel order for all or chosen rows), automatic S1, S2… section IDs, **live
   validation** with the same `SampleSheet` rules as the CLI (plus plugin/organ checks), then
   **Save sample sheet**.
2. **Analyze & QC**: sheet + output folder, key parameters per stain in an expander (shape
   filters, membrane threshold, Sirius Red detection method / normalisation / perivascular width,
   segmentation model incl. your fine-tuned registry versions; only changes are written to the
   params YAML), **Analyze** with a live progress bar and log, then the sections table and every
   QC overlay per animal/section.
3. **HITL & Napari**: export crops (reusing a run's parameters), open the Napari crop review or
   the Sirius Red ROI painter in their own window, import corrections (animal-level split),
   fine-tune Cellpose (stain/organ taken from the dataset) and evaluate with the comparison images.
4. **Aggregate & Prism**: choose analysis runs (found automatically under a folder), group order,
   reference organ → animal master table, a one-dot-per-animal plot for any readout, the
   correlation heatmap and top pairs, Prism table preview, and **Open Prism folder in Finder**.

Every button runs the same `histoai` command as the cheat sheet below (shown in the status box,
logs in `~/.cache/histoai/ui_logs/`), so results are identical to the CLI and reproducible from a
terminal. The UI logic lives in `src/histoai/ui/core.py` (Streamlit-free, unit-tested);
`src/histoai/ui/app.py` is only the page.

## 2. First contact with lab `.lif` files (do this before any analysis)

```bash
# a) what is inside: series, CZYX shape, µm/px (+ source), channel names, tile-scan layout
histoai inspect M01_heart.lif --out lif_check/ --dump-xml -v
histoai inspect M01_heart.lif --reader readlif --out lif_check_readlif/     # fallback adapter
# b) compare lif_check/*thumbnail*.png with LAS X; compare µm/px with LAS X "Voxel size"
# c) if channels show as LUT colours (Green/Red/Gray), fix the order explicitly
histoai inspect M01_heart.lif --channel-order WGA,IB4,DAPI
```

Then write the sample sheet (one row per section; template `configs/sample_sheet.example.csv`):

| column | example | notes |
|---|---|---|
| `animal_id`, `genotype`, `condition` | `M01`, `Musclin-KO`, `HFpEF` | must be consistent per animal (checked) |
| `organ` | `heart`, `quad`, `eWAT` | adipose depots map to `adipose` + `depot` |
| `stain` | `wga_ib4`, `sirius_red`, `laminin_csa`, `adipocyte_area` | |
| `section_id`, `file`, `series` | `S1`, `M01_heart.lif`, `TileScan 1/Merged` | series name from `inspect` |
| `channel_order` (opt.) | `WGA,IB4,DAPI` | beats name guessing |
| `pixel_size_um` (opt.) | `0.325` | only if metadata is wrong; recorded as an override |
| `roi_mask` (opt.) | `roi_masks/M01_S1.png` | Sirius Red: 1 = perivascular, 2 = exclude |

```bash
histoai sheet validate sample_sheet.csv
```

The checklist of things to confirm on real files is at the end of this README.

## 3. CLI cheat sheet

```bash
histoai ui                                                 # local web UI for all of the below
histoai plugins                                            # registered stains
histoai analyze sheet.csv --stain wga_ib4 --out runs/wga   # one stain
histoai analyze sheet.csv --stain all --out runs/          # every stain in the sheet -> runs/<stain>/
histoai analyze sheet.csv --stain sirius_red --params configs/sirius_red.params.yaml --out runs/psr
histoai analyze sheet.csv --stain all --params my_params.yaml --out runs/   # YAML: {stain: {params...}}
histoai analyze sheet.csv --stain wga_ib4 --model wga_ib4/heart/latest --out runs/wga_ft   # fine-tuned Cellpose
histoai stain-reference best_section.ome.tif --out psr_ref.yaml            # Sirius Red normalisation target

# animal-level master table + Prism + inter-organ correlations (any number of runs/organs)
histoai aggregate runs/wga_ib4 runs/sirius_red runs/laminin_csa runs/adipocyte_area --out runs/aggregate \
    --group-order Sham_WT,HFpEF_WT,HFpEF_MusclinKO --reference-organ heart --min-animals 5

histoai convert sheet.csv                                  # optional OME-Zarr export
histoai fixtures OUT --stain wga_ib4|sirius_red|laminin_csa|adipocyte_area|multiorgan   # synthetic data
```

Try the whole pipeline on synthetic data (≈3 min):

```bash
histoai fixtures demo/study --stain multiorgan --animals-per-group 3
histoai analyze demo/study/sample_sheet.csv --stain all --out demo/runs
histoai aggregate demo/runs/* --out demo/aggregate
HISTOAI_AGG_DIR=demo/aggregate jupyter lab notebooks/interorgan_analysis_demo.ipynb
```

Every command that writes something also writes a run record (`*_run_<UTC>.json`: parameters,
package versions, platform, input fingerprints) and QC images with a calibrated scale bar.
`convert` refuses to start if the target disk would drop below `min_free_gb` (default 20 GB).

## 4. HITL fine-tuning in 6 steps (needs `[ml,gui]`)

```bash
histoai hitl export-crops sheet.csv --run runs/wga_ib4 --out hitl/crops --per-section 3 --crop-um 200
histoai hitl review hitl/crops                      # Napari: fix "corrected (edit me)", Save + next
histoai hitl import hitl/crops --dataset hitl/dataset --val-fraction 0.25   # split by animal
histoai hitl train hitl/dataset --config configs/hitl_train.yaml            # -> models/wga_ib4/heart/v001
histoai hitl eval hitl/dataset --model wga_ib4/heart/v001 --baseline classical --out hitl/eval_v001
histoai analyze sheet.csv --stain wga_ib4 --model wga_ib4/heart/v001 --out runs/wga_v001
histoai hitl roi sheet.csv --stain sirius_red       # paint Sirius Red ROI masks into the sheet
```

Works for every plugin with an instance segmentation (`wga_ib4`, `laminin_csa`,
`adipocyte_area`). Details in the Phase 4 section below.

## Layout

```
src/histoai/
  io/          reader adapters behind ImageReader (base.py), registry/open_image, channel
               mapping (channels.py), mosaic assembly, OME-Zarr export
               lif_bioio.py (primary) · lif_readlif.py (fallback) · ometiff.py (fixtures/Fiji)
  metadata/    SampleSheet / SampleRecord (pydantic) — CSV or YAML
  core/        settings (output/cache dirs), device (MPS/CUDA/CPU), provenance (run records)
  qc/          composite thumbnails + scale bar
  fixtures/    synthetic sections with ground truth: wga_ib4, sirius_red, membrane_tissue
               (quad laminin + adipose H&E), multiorgan (one study across all organs)
  plugins/     BaseStainAnalyzer + registry; wga_ib4/, sirius_red/, mosaic_base.py ->
               laminin_csa/, adipocyte_area/
  core/        + tiling.py (overlapping tiles, de-dup), engine.py (sheet -> tables/QC)
  aggregate/   animal.py (per-run animals.*), master.py (multi-organ master, Prism, correlations)
  hitl/        crops, dataset split, Cellpose training/eval, model registry, Napari widgets
configs/       histoai.yaml, channels.yaml, sample_sheet.example.csv, *.params.yaml, hitl_train.yaml
  ui/          core.py (headless UI logic) + app.py (Streamlit page) for `histoai ui`
docs/          PLUGIN_GUIDE.md
notebooks/     interorgan_analysis_demo.ipynb
models/<stain>/<organ>/<version>/    fine-tuned models (registry)
tests/         incl. lif_writer.py: a tiny hand-built .lif so both Leica adapters run in CI
```

### Design rules enforced in code

* **Calibration is never guessed.** Missing/implausible µm/px raises `CalibrationError`; a
  manual `--pixel-size-um` / sheet `pixel_size_um` is stored with `source: user_override`.
* **One place for Leica quirks.** Adapters only translate library output to `RawSeries` +
  lazy CZYX dask; calibration checks and channel naming live in `io/base.py` / `io/channels.py`.
* **Channel names:** sample sheet `channel_order` (e.g. `WGA,IB4,DAPI`) beats regex aliases;
  no wavelength-based defaults (would silently swap WGA/IB4 on a different panel).
* **Animal is the unit.** The sheet rejects duplicate sections and animals with conflicting
  genotype/condition; `SampleSheet.animals()` gives the per-animal design table.
* **Memory:** everything is lazy dask; thumbnails read a strided subset; OME-Zarr pyramid
  levels are built from the level already on disk.

## Phase 2: tiling engine + WGA/IB4 plugin

**Engine** (`core/tiling.py`, `core/engine.py`): tiles of `tile_px` with a halo of
`max(overlap_um, largest accepted cell diameter)`; an object belongs to the tile whose core
holds its centroid, so it is counted once and measured complete. Objects larger than the halo
are flagged `truncated` and excluded. Thresholds are computed once per section on calibration
tiles, so tiling does not change results (tested: 1 vs 16 tiles give identical cells). Labels
go to an in-memory zarr, or to disk above 64 Mpx. Peak RAM on a 4096² 3-channel section was
about 1 GB (65 s, CPU).

**Plugins** (`plugins/base.py`, `plugins/registry.py`): subclass `BaseStainAnalyzer`, declare
`key`, channels, organs and a pydantic `Params`, and register with `@register_plugin` or a
`histoai.plugins` entry point. The engine never changes.

**WGA + IB4** (`plugins/wga_ib4/`): a decoupled 3-channel pipeline. Each channel is segmented
alone, as a grayscale image (no other channel's pixels, so no bleed-through), and the three
label images are fused afterwards by geometry (`plugins/wga_ib4/fusion.py`).

1. WGA alone → `cm_labels`: smoothed WGA → membrane mask at the half-maximum edge (half-way
   between the interior level and the membrane crest measured on the membrane skeleton) →
   interiors → distance-transform watershed with h-maxima seeds. Cellpose is an optional backend.
2. Geometric cardiomyocyte filters, before fusion (µm units, all configurable):
   100 ≤ area ≤ 1200 µm², minor/major axis ≥ 0.45, solidity ≥ 0.80, enclosing-circle fill
   (area / minimum enclosing circle) ≥ 0.48, not touching the image edge. Every object is kept in
   `cells.*` with a `fail_*` column per rule and its first `reject_reason`; rejected candidates
   are drawn dim and dashed on the QC images.
3. Cross-sectional ROI: an envelope around all accepted myocyte clusters (closed over the
   membranes, then dilated by 15 µm so pericellular capillaries are inside), clipped to segmented
   tissue. Vessels (holes > 1000 µm²) stay out and small islands are dropped.
4. IB4 alone → `cap_labels`: white top-hat (disk radius 6 µm) background suppression, Otsu, then
   small-object detection tuned to ~5 µm capillaries. Components with a hole-filled equivalent
   diameter > 14 µm (large vessel endothelium) or aspect > 4 (longitudinal streaks) are dropped,
   touching puncta are split, then 3–150 µm², aspect ≤ 3 and equivalent diameter ≤ 14 µm are kept.
   Open-lumen (hollow) capillaries: a second branch finds bright IB4 rings with a dark lumen
   (local threshold, 1.5 µm closing, hole filling; 4–13 µm, minor/major ≥ 0.55, rim ≥ 1.5×
   local background, lumen < 0.75× rim) and small round lumens inside solid detections are
   filled. Solid ∪ rings, then objects closer than 4 µm are merged (one oblique capillary = one).
5. Fusion: `cm_interior` = accepted myocytes eroded by 1.5 µm; IB4 objects centred inside it are
   discarded (`reject_reason = inside_cardiomyocyte`).
   - **Density** = capillaries in ROI / ROI area (mm²).
   - **Capillary:CM ratio** = capillaries in ROI / myocyte profiles (≥ min area) in ROI. Both counts
     come from the same area, so partial cells at the image edge cannot bias the ratio.
6. DAPI alone → `dapi_labels` (auto when present). Each nucleus is matched to `cap_labels`
   (within capillary radius + 1.5 µm of a kept capillary: `endothelial`) and to `cm_labels`
   (within 0.6 equivalent radii of a cell centre: `cardiomyocyte`), else `interstitial`
   (`nucleus_class`). `require_dapi_nucleus` only counts cardiomyocyte nuclei.
7. QC (`qc_overview.png`, `qc_crop_fullres.png`):
   - green = accepted cross-sections
   - orange dashed = shape-rejected / longitudinal
   - blue dashed = border / size / truncated / no nucleus
   - yellow = counted capillaries
   - red = IB4 inside a cardiomyocyte interior (discarded)
   - cyan = not counted
   - white = ROI
   Legend shows the counts.

**Accuracy vs synthetic ground truth** (4 sections of 1024², `tests/test_wga_ib4_accuracy.py`):
mean CSA within 1–2 %, capillary:CM ratio within 1–4 %, capillary density within 1–2 %,
nucleus fraction within 0.01. Over 90 % of cross-sections are recovered and 0 elongated
longitudinal myocytes are accepted. The HFpEF vs Chow difference shows at the animal level.
Short fibre fragments at the region boundary are round and can pass the filters, the same
as in real tissue.

## Phase 3: Sirius Red fibrosis plugin

**Pipeline** (`plugins/sirius_red/`, colour maths in `core/color.py`):

1. **Masks at reduced resolution** (≤ 4096 px on the long side, read once with a lazy block mean):
   - glass RGB estimated from the slide (illumination/white balance per section);
   - tissue = smoothed optical density above an Otsu threshold (capped at 0.25);
   - holes inside tissue: ≤ 150 µm² are tissue (cracks), up to 20,000 µm² are **vessel lumens**,
     larger ones (ventricle) are excluded without a perivascular zone;
   - **perivascular zone** = tissue within 50 µm of a vessel lumen (each zone pixel is assigned
     to its nearest vessel); the rest is **interstitial**.
2. **Stain model** from full-resolution calibration tiles: Macenko stain vectors (rejected and
   replaced by the reference vectors if they deviate > 25°), colour deconvolution against
   Sirius Red + picric acid (or fast green), then **normalisation**: the section's typical
   collagen intensity is scaled to a reference level (default, or a `stain-reference` YAML).
3. **Full-resolution pass**, tile by tile (pixel-wise, so tiling cannot change the result):
   collagen = normalised Sirius Red concentration > 0.4 inside tissue. Fallbacks:
   `collagen.method: lab` (CIELAB hue angle) or `hsv` (saturation of red-hue pixels), both with an
   adaptive Otsu-midpoint threshold.
4. **Optional ROI mask** per section (sample sheet column `roi_mask`, any resolution, same aspect
   ratio): 1 = perivascular, 2 = exclude (folds, tears, valves). `regions.roi_mask_mode: add`
   combines it with the automatic zones, `replace` uses only the drawn zones.

**Outputs** per section: `summary.json` with tissue / collagen area (mm²) and fibrosis % for the
whole section, interstitial and perivascular compartments; `regions.*`; `vessels.*` (lumen area,
zone collagen, perivascular fibrosis %, collagen/lumen ratio per vessel); QC overlays. Run level:
`sections.*`, **`animals.*`** (mean and between-section SD per animal, plus `*_pooled` ratios =
Σ collagen / Σ tissue, i.e. area-weighted), `params_sirius_red.json`, `_runs/*.json`.
`animals.csv` is also written for WGA/IB4 now.

**QC colours**: blue = tissue outline, green = interstitial collagen, yellow = perivascular
collagen, magenta tint = perivascular zone, cyan = lumens (excluded), dark grey = user-excluded.

**Accuracy vs synthetic ground truth** (`tests/test_sirius_red.py`, 1536² sections with random
slide batches): tissue area within 0.5 %, total fibrosis within ~1–2 %, interstitial within
~2–3 %, perivascular within ~3–6 %, every vessel found. Staining intensity × 0.55 or × 1.6: error
stays < 1 % with normalisation, versus 8–12 % without it. 10° stain hue shifts: Macenko absorbs
them. Lab fallback: within ~25 %, also under hue shifts; HSV fallback: within ~25 % only without
hue shifts (fixed red hue band). Colour-only methods cannot correct over-staining.
Performance: a 6144² RGB section (3 x 3 mm at 0.5 µm/px, 12 vessels) ran in 17 s at 1.55 GB peak RSS (CPU).

## Phase 4: human-in-the-loop review, ROI masks, Cellpose fine-tuning

```bash
# 1. sample crops (with the baseline masks) from a run, reusing its exact parameters
histoai hitl export-crops sheet.csv --run /Volumes/LabSSD/histoai/wga_run1 --out hitl/crops \
    --per-section 3 --crop-um 200
# 2. correct them in Napari (needs [gui]): edit "corrected (edit me)", "Save corrected + next"
histoai hitl review hitl/crops
# 3. corrected crops -> dataset with animal-level train/val split (re-run as you correct more)
histoai hitl import hitl/crops --dataset hitl/dataset --val-fraction 0.25 --seed 0
# 4. fine-tune Cellpose (MPS on Apple Silicon) -> models/wga_ib4/heart/v001/
histoai hitl train hitl/dataset --config configs/hitl_train.yaml
# 5. benchmark on held-out animals vs the baseline(s): F1 / IoU / CSA error + comparison PNGs
histoai hitl eval hitl/dataset --model wga_ib4/heart/v001 --baseline classical --baseline cyto3 --out hitl/eval_v001
histoai hitl models
# 6. use it
histoai analyze sheet.csv --out ... --model wga_ib4/heart/latest   # snapshot pins the resolved version

# Sirius Red ROI masks: paint 1 = perivascular, 2 = exclude; saves roi_masks/*.png + updates the sheet
histoai hitl roi sheet.csv --stain sirius_red
```

* **Crops** (`hitl/crops.py`): spread over each section (non-overlapping grid, seeded per section
  so re-exports are identical), only where the baseline finds ≥ `min_objects`; thresholds are
  calibrated on the whole section exactly as in `analyze`. Each crop: `image.tif` (all channels,
  raw dtype), `pred_labels.tif`, `meta.json` (animal, genotype, condition, section, position,
  µm/px, predictor), and after review `corrected_labels.tif`.
* **Dataset** (`hitl/dataset.py`): the split unit is the animal, never a crop or section. A new
  animal's split comes from a seeded hash and is then stored in `dataset.json`, so adding animals
  later never moves old ones (no leakage). Masks are validated (shape, integer) and relabelled.
  Cellpose file naming (`*_img.tif` / `*_masks.tif`). `--masks DIR` imports masks corrected elsewhere.
* **Training** (`hitl/train.py`, `hitl/cellpose_backend.py`): Cellpose 3 or 4 API, base model =
  built-in, registry version or file; device via `select_device` (MPS / CUDA / CPU).
* **Registry** (`hitl/registry.py`): `models/<stain>/<organ>/vNNN/` with weights + `model.json`
  (training config, dataset fingerprint and train/val animals, losses, device, package versions,
  weights SHA-256, later evaluation results). Versions are never overwritten; the checksum is
  verified on every load. `HISTOAI_MODELS_DIR` / `--models-dir` move it to an external drive.
* **Evaluation** (`hitl/evaluate.py`, `hitl/metrics.py`): one-to-one Hungarian matching at IoU ≥ 0.5;
  precision, recall, F1 (pooled over crops), mean matched IoU, foreground IoU, mean-area (CSA) error.
  `compare_<crop>.png`: raw | corrected (orange = missed) | each model (green = matched, red = false positive).
* **Napari** (`hitl/napari_widget.py`): dock widgets only wire layers and buttons to the headless
  `CropReviewSession` / `RoiSession`, so all logic is tested without a GUI.
* **Tests** (`tests/test_hitl.py`): crop export → simulated correction (ground-truth labels) →
  split → fake Cellpose fine-tune (`tests/fake_cellpose.py` stands in for torch + cellpose) →
  registry → eval → `analyze --model`, and the ROI mask round-trip into Sirius Red. Live Napari
  and real-Cellpose tests are skipped unless those packages are installed.

## Phase 5: multi-organ animal-level aggregation, Prism + inter-organ exports, quad/adipose plugins

```bash
histoai aggregate runs/wga_ib4 runs/sirius_red runs/laminin_csa runs/adipocyte_area --out runs/aggregate
```

**Statistical unit = animal.** `aggregate/master.py` reads each run's `sections.*`, refuses the
same section twice and animals whose genotype/condition differ between runs, and collapses
sections per animal × organ × stain (adipose depots are kept apart: `adipose_eWAT`, `adipose_iWAT`).
Features are named `organ.stain.metric`.

| Output | Content |
|---|---|
| `animal_master.parquet/.csv` | **one row per animal**: key readouts of every plugin, each followed by `_sd_sections` and `_cv_sections` (between-section QC; NaN with one section), plus `organ.stain.n_sections` |
| `animal_master_all.parquet` | same, every numeric section metric |
| `animal_long.parquet/.csv` | tidy: animal, organ, stain, metric, value, n_sections, sd/cv |
| `prism/<feature>.csv` | **GraphPad Prism column table**: one column per `condition_genotype` (`Sham_WT`, `HFpEF_WT`, `HFpEF_MusclinKO`, …), one row per animal; `__animal_ids.csv` says which animal each cell is; `group_summary.csv` = mean/SD/SEM/n |
| `correlations.csv` | every heart readout × every quad / adipose readout across animals: Spearman ρ and Pearson r with p and BH-FDR q, overall and **within each condition** (guards against correlations that only reflect the group difference); pairs with < `--min-animals` animals are NaN |
| `correlations_spearman.png` | heatmap (★ = q < 0.05) |
| `aggregate.json` | inputs, group order, readouts, counts, run record |

* Values per animal: mean of section values; for ratio metrics also `<metric>_pooled` =
  Σ numerator / Σ denominator over sections (area-weighted, e.g. total collagen / total tissue).
  Each plugin's `key_metrics` decides which readouts go to the master table and Prism.
* Group columns default to controls first (sham/chow/control/vehicle), WT first within a
  condition; override with `--group-order` (unknown or missing groups are an error).
* `analyze --stain all` runs every stain in the sheet into `<out>/<stain>/` and prints the matching
  `aggregate` command.
* Statistics and plots: `notebooks/interorgan_analysis_demo.ipynb` (Welch / Mann-Whitney with
  n = animals and BH across readouts, dot plots, correlation matrix, top pairs; mixed-model
  alternative described).

**New plugins** (both on `plugins/mosaic_base.py`, the shared "cells outlined by a membrane"
engine; HITL export / Cellpose fine-tuning / `--model` work as for WGA):

* `laminin_csa` (quad, laminin IF, channel `LAMININ`, optional `DAPI`): fiber CSA mean / median /
  SD / CV / p10 / p90, min-diameter proxy, size-distribution fractions, fiber density per mm².
  Filters: 200–8000 µm², circularity ≥ 0.5, aspect ≤ 2.5, solidity ≥ 0.8.
* `adipocyte_area` (adipose, H&E RGB): adipocyte area statistics and distribution, density.
  Membranes = summed optical density; tissue = closed union of plausible adipocytes, so glass
  and tears are excluded. Non-RGB input is rejected.

**Accuracy vs synthetic ground truth** (`tests/test_phase5.py`): myofiber mean CSA −2 to −3 %,
fiber count within ~2 %; adipocyte mean area −3 to +1 %, tissue area within ~4 %. Multi-organ
study (`histoai fixtures OUT --stain multiorgan`: 3 groups × 3 animals, shared latent severity +
organ noise): group order Chow_WT < HFpEF_WT < HFpEF_MusclinKO for fibrosis (4.9 / 5.5 / 6.9 %),
CM CSA and adipocyte area, reversed for quad CSA; recovered inter-organ links, e.g. heart
fibrosis ~ adipocyte area ρ = +0.97, heart fibrosis ~ quad CSA ρ = −0.92, heart CSA ~ quad CSA
ρ = −0.85 (n = 9 animals).

**Fix found while testing:** on small fields where a bright arteriole ECM ring is the brightest
structure, the WGA membrane Otsu split "vessel vs everything" and found almost no cells.
The membrane threshold now re-runs Otsu below the first threshold when < 5 % of pixels lie above
it (membranes cover ~10–30 %). Results on normal sections are unchanged.

## Synthetic fixtures

Per section (default 2048² px at 0.5 µm/px ≈ 1 mm²): a cross-sectional region of polygonal
cardiomyocytes (CSA ~220 µm² in Chow, +32 % in "HFpEF"), a longitudinal region of elongated
myocytes (~90 x 16 µm, eccentricity > 0.9), one arteriole with a bright WGA ECM ring, small
WGA debris, IB4 capillary puncta at myocyte junctions (exact count = ratio x cross-sectional
cells; 1.1 Chow, 0.94 "HFpEF"), IB4 streaks in the longitudinal region, optional DAPI, 2 %
WGA→IB4 bleed-through, blur, vignetting and Poisson noise. Animal-level variation (4 %) is
larger than section-level (1 %). Ground truth per section: label image, JSON summary
(cell counts, mean CSA, capillary count/ratio/density), and `ground_truth/cells.csv`.
`--lut-names` names channels Green/Red/Gray to rehearse the LAS X naming problem.

**Sirius Red** (`histoai fixtures OUT --stain sirius_red`, RGB OME-TIFF): myocardium with a
picric-yellow (or `--counterstain fast_green`) background, a ventricular lumen, glass at one edge,
5 vessels with media and dense red adventitial collagen rings (thicker in "HFpEF"), patchy
endomysial collagen fibres (×1.9 in "HFpEF") and perimysial strands, red blood cells in some
lumens. Every animal slide gets a random batch shift (stain hue ±6°, intensity ±25 %,
illumination). Ground truth per section: region map, collagen mask, vessel table, summary JSON
(total / interstitial / perivascular fibrosis with the same 50 µm zone definition).

**Quad / adipose** (`--stain laminin_csa`, `--stain adipocyte_area`): polygonal myofiber mosaics
(laminin + peripheral myonuclei, 12-bit, vignetting, Poisson noise; ~1,600 µm² fibers, smaller in
"HFpEF") and unilocular adipocytes on H&E (size CV 25 %, stromal nuclei, glass edge; larger in
"HFpEF"). Ground truth: label image + summary JSON per section.

**Multi-organ** (`--stain multiorgan`): the same animals in heart (WGA/IB4 + Sirius Red), quad and
eWAT. Each animal has a latent severity z (Chow 0, HFpEF 1, Musclin-KO HFpEF 1.5, animal SD 0.35)
that drives every organ with organ-specific noise; `ground_truth/truth.csv` and
`expected_correlations.csv` give z and the expected sign of each inter-organ correlation.

## To verify on real Leica files (lab visit)

Run on 2–3 representative files and keep the outputs:

```bash
histoai inspect FILE.lif --out lif_check/ --dump-xml -v
histoai inspect FILE.lif --reader readlif --out lif_check_readlif/
```

1. **Pixel size** vs LAS X "Voxel size" (bioio-lif and readlif both use Length/(N-1)).
2. **Channel names**: targets or just LUT colours? Then set `channel_order` in the sheet.
3. **Tile scans**: is there a LAS X "Merged" series? If not, bioio-lif stitches assuming a
   1-px overlap and ignores stage positions (seen on the test .lif) → duplicated strips with
   real 10 % overlaps. The readlif adapter crops overlap from stage positions, but its axis
   direction/flip handling is unverified. Compare both thumbnails with LAS X.
4. **Brightfield RGB** (Sirius Red): does colour arrive as S=3 or C=3 (8-bit)? Check `is_rgb`.
5. **Bit depth**: 12-bit data in 16-bit containers (affects display windows only).
6. **Memory/time** of `convert`/`analyze` on the largest tile scan (watch Activity Monitor).
7. **WGA/IB4 parameters on real sections** (Phase 2 defaults were tuned only on synthetic data):
   * membrane threshold: real WGA is patchier and stains interstitium. Check that green outlines
     follow the membranes in `qc_crop_fullres.png` and tune `segmentation.threshold_scale`;
   * `filters.*` (real mouse CSA ~200–600 µm²; HFpEF can exceed 1000 µm², so raise `max_area_um2`);
   * IB4 also labels larger vessels and some interstitial cells, so check the yellow markers;
   * Cellpose backend (`--backend cellpose`) is untested here: compare it with classical on a few
     sections and keep the better one per QC.
8. **Sirius Red on real slides** (defaults tuned only on synthetic data):
   * Brightfield RGB must arrive with `is_rgb` (see item 4) and the right µm/px (objective!).
   * Run `histoai stain-reference` on one well-stained section per batch series and check that
     `macenko_ok` is true in `summary.json` on the others. If Macenko is often rejected, set
     `stain.estimate: fixed` with measured vectors.
   * Collagen threshold: compare the green/yellow pixels in `qc_crop_fullres.png` with the red
     fibres; tune `collagen.threshold` (0.3–0.5). Polarised-light images need a different plugin.
   * Lumens: check that real arterioles are cyan with a magenta zone, and that large
     lumens/ventricle are excluded (`tissue.vessel_max_lumen_um2`). Capillaries are filled on purpose.
   * Draw ROI masks (`roi_mask`, code 2) for folds, valves, epicardial fat and big perivascular
     regions the automatic zone misses.
9. **Phase 4 on the Mac** (not runnable in the cloud build):
   * `pip install -e ".[ml,gui]"`, then `pytest tests/test_hitl.py`: the 2 live tests (Napari
     widgets, real Cellpose) must pass, not skip.
   * `histoai hitl review` / `histoai hitl roi`: check painting, saving and that the sheet is updated.
   * `histoai hitl train`: check `model.json` says `"device": {"name": "mps"}`; lower `batch_size` if
     MPS runs out of memory. Cellpose 4 (`cpsam`) wants `learning_rate` ~1e-5.
   * Classical baseline on synthetic crops: F1 0.84–0.98 on cross-sectional crops, but it merges
     longitudinal fibres (F1 ≈ 0 on longitudinal crops). These are excluded from CSA by the shape
     filters; correct a few if you want a model that handles them.
10. **Phase 5 on real data:**
   * Quad laminin: check `qc_crop_fullres.png` (green = counted fibers). Real mouse quad CSA spans
     ~500–4000 µm² with fiber-type differences; adjust `filters.max_area_um2` and
     `segmentation.h_maxima_um` if large fibers split or small ones merge. Longitudinal / oblique
     regions are rejected by the shape filters; draw no ROI for them.
   * Adipose H&E: tears and collapsed adipocytes are the main failure; check orange (rejected)
     objects and `filters.max_area_um2` (eWAT in HFpEF can exceed 10,000 µm²).
   * Sample sheet: one `animal_id` spelling across all organs, otherwise the animal splits in
     two rows of the master table. `histoai aggregate` errors on conflicting genotype/condition.
   * Prism: open a `prism/*.csv` in a Column table and check the group order; set
     `--group-order` once and keep it in your analysis notes.
11. **Phase 6 UI on the Mac:** `pip install -e ".[ui]"`, `histoai ui`. Check that **Browse…** opens
    the macOS dialog (Terminal may ask once for permission to control "System Events"/Finder),
    that a multi-series `.lif` lists quickly and the overview/unmerged-tile toggles hide the right
    series, and that thumbnails of the largest tile scan render in reasonable time. If a dialog
    never appears, paste paths into the text box; nothing else depends on it.

