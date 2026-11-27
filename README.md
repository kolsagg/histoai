# HistoAI

Reproducible histology quantification for the HFpEF Musclin-axis project (Heart, Quad,
Adipose) from Leica LAS X `.lif` files. **Phase 1: I/O + metadata foundation.**

Roadmap: 1 I/O + metadata (this) · 2 core engine + WGA/IB4 · 3 Sirius Red · 4 Napari HITL ·
5 animal-level aggregation + extension.

## Install (macOS Apple Silicon, Python 3.12)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[lif,dev]"        # [lif] = bioio + bioio-lif + readlif
pytest                             # 32 tests, ~15 s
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
  plugins/     BaseStainAnalyzer interface (implemented from Phase 2)
  aggregate/ hitl/   Phase 5 / Phase 4
configs/       histoai.yaml, channels.yaml, sample_sheet.example.csv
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
6. **Memory/time** of `convert` on the largest tile scan (watch Activity Monitor).
