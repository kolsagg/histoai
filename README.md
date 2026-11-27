# HistoAI

Reproducible histology quantification for the HFpEF Musclin-axis project (Heart, Quad,
Adipose) from Leica LAS X `.lif` files. **Phases 1–3 done: I/O + metadata, tiling engine + WGA/IB4, Sirius Red fibrosis.**

Roadmap: 1 I/O + metadata ✓ · 2 core engine + WGA/IB4 ✓ · 3 Sirius Red ✓ · 4 Napari HITL (next) ·
5 animal-level aggregation + extension.

## Install (macOS Apple Silicon, Python 3.12)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[lif,dev]"        # [lif] = bioio + bioio-lif + readlif
pytest                             # 49 tests, ~1 min
```

## Use

```bash
# 1. Synthetic study (2 groups x 3 animals x 2 sections, ground truth included)
histoai fixtures ~/histoai_fixtures --size 2048
histoai sheet validate ~/histoai_fixtures/sample_sheet.csv

# 2. Inspect any file: series, CZYX shape, µm/px, extent, channel mapping (metadata only)
histoai inspect ~/histoai_fixtures/WT-Chow-01_heart_wga_ib4.ome.tif
histoai inspect M01_heart.lif --channel-order WGA,IB4,DAPI --out qc/ --dump-xml

# 3. Optional OME-Zarr export (never needed for analysis; there is no default output dir)
export HISTOAI_OUTPUT_DIR=/Volumes/LabSSD/histoai     # keep big data off the internal SSD
histoai convert sample_sheet.csv                      # every row -> <animal>/<organ>_<stain>_<section>.ome.zarr
histoai convert M01_heart.lif --series "TileScan 1/Merged" --out /Volumes/LabSSD/histoai
```

```bash
# 4. WGA/IB4 analysis (cardiomyocyte CSA, capillary density, capillary:CM ratio, DAPI check)
histoai plugins
histoai analyze ~/histoai_fixtures/sample_sheet.csv --out /Volumes/LabSSD/histoai/wga_run1
histoai analyze sheet.csv --out ... --params configs/wga_ib4.params.yaml   # partial YAML is fine
histoai analyze sheet.csv --out ... --backend cellpose                     # needs pip install -e ".[ml]"

# 5. Sirius Red fibrosis (brightfield RGB): total, interstitial and perivascular fibrosis %
histoai fixtures ~/histoai_psr --stain sirius_red          # synthetic PSR study with ground truth
histoai analyze ~/histoai_psr/sample_sheet.csv --stain sirius_red --out /Volumes/LabSSD/histoai/psr_run1
histoai stain-reference best_section.ome.tif --out psr_ref.yaml   # optional normalisation target
histoai analyze sheet.csv --stain sirius_red --params configs/sirius_red.params.yaml --out ...
```

Every command that writes something also writes a run record (`*_run_<UTC>.json`: parameters,
package versions, platform, input fingerprints) and a QC thumbnail with a calibrated scale bar.
`convert` refuses to start if the target disk would drop below `min_free_gb` (default 20 GB).

## Layout

```
src/histoai/
  io/          reader adapters behind ImageReader (base.py), registry/open_image, channel
               mapping (channels.py), mosaic assembly, OME-Zarr export
               lif_bioio.py (primary) · lif_readlif.py (fallback) · ometiff.py (fixtures/Fiji)
  metadata/    SampleSheet / SampleRecord (pydantic) — CSV or YAML
  core/        settings (output/cache dirs), device (MPS/CUDA/CPU), provenance (run records)
  qc/          composite thumbnails + scale bar
  fixtures/    synthetic WGA/IB4/DAPI heart sections with ground truth
  plugins/     BaseStainAnalyzer + registry; wga_ib4/ (params, segmenters, plugin)
  core/        + tiling.py (overlapping tiles, de-dup), engine.py (sheet -> tables/QC)
  aggregate/ hitl/   Phase 5 / Phase 4
configs/       histoai.yaml, channels.yaml, sample_sheet.example.csv, wga_ib4.params.yaml
models/<stain>/<organ>/<version>/    (Phase 2+)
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

**WGA + IB4** (`plugins/wga_ib4/`):

1. Cardiomyocytes: smoothed WGA → membrane mask at the half-maximum edge (half-way between
   the interior level and the membrane crest measured on the membrane skeleton) → interiors →
   distance-transform watershed with h-maxima seeds. Cellpose is an optional backend.
2. Filters (µm units, all configurable): area 60–1000 µm², circularity ≥ 0.55, aspect ratio ≤ 2,
   solidity ≥ 0.85, not touching the image edge. Every object is kept in `cells.*` with a `fail_*`
   column per rule and its first `reject_reason`.
3. Cross-sectional ROI: accepted cells closed over the membranes. Vessels (holes > 1000 µm²) stay
   out, the ROI edge sits on the membrane midline, and small islands are dropped.
4. IB4: background-subtracted puncta. Elongated blobs (longitudinal capillary streaks, vessel
   endothelium) are dropped, touching puncta are split, then 3–60 µm² and aspect ≤ 3 are kept.
   - **Density** = capillaries in ROI / ROI area (mm²).
   - **Capillary:CM ratio** = capillaries in ROI / myocyte profiles (≥ min area) in ROI. Both counts
     come from the same area, so partial cells at the image edge cannot bias the ratio.
5. DAPI (auto when present): nuclei count/density. A nucleus within 0.6 equivalent radii of a
   cell centre counts as a myocyte nucleus, and `frac_accepted_cm_with_nucleus` is reported.
6. QC (`qc_overview.png`, `qc_crop_fullres.png`):
   - green = accepted cross-sections
   - orange = shape-rejected / longitudinal
   - blue = border / size / truncated
   - yellow = counted capillaries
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
