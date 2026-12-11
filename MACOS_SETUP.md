# HistoAI on macOS (Apple Silicon)

HistoAI v0.6.0 with the local patches below. Tested on macOS with Apple Silicon (M1 to M4), 16 GB RAM, Python 3.12.

## 1. Prerequisites (one time)

```bash
# Homebrew (skip if `brew --version` already works)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Python 3.12 (arm64 build)
brew install python@3.12
python3.12 -c "import platform; print(platform.machine())"   # must print: arm64
```

If that prints `x86_64`, your Terminal is running under Rosetta. Turn off "Open using Rosetta" for Terminal and try again, otherwise PyTorch cannot use the GPU.

## 2. Unzip and create a fresh virtual environment

```bash
cd ~/Projects                      # or anywhere you like
unzip ~/Downloads/histoai_macos_patched.zip
cd histoai

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
```

## 3. Install

Pick one line.

```bash
# Everything: .lif readers, Cellpose/PyTorch (MPS), Napari, web UI, notebooks, tests
pip install -e ".[lif,ml,gui,ui,notebook,dev]"

# Minimum for the web UI on real .lif files with the GPU
pip install -e ".[lif,ml,ui]"
```

`pip install -e .` on its own installs the core engine only (no .lif reader, no UI).

## 4. Check Apple Silicon GPU (MPS)

```bash
python -c "import torch; print(torch.__version__, 'MPS available:', torch.backends.mps.is_available())"
histoai device --prefer mps        # should report: mps (available)
```

## 5. Run the web UI with MPS

```bash
cd ~/Projects/histoai              # run from the repo root so configs/histoai.yaml is picked up
source .venv/bin/activate

# Keep large outputs off the internal SSD (change to your external drive)
export HISTOAI_OUTPUT_DIR=/Volumes/LabSSD/histoai/output
export HISTOAI_CACHE_DIR=/Volumes/LabSSD/histoai/cache

# Let PyTorch fall back to CPU for the few ops MPS does not support yet
export PYTORCH_ENABLE_MPS_FALLBACK=1

histoai ui                         # opens http://localhost:8501
```

The device is chosen from `configs/histoai.yaml`. The default `device: auto` already picks MPS on a Mac when PyTorch is installed (order is CUDA, then MPS, then CPU). To force MPS, edit that file:

```yaml
device: mps
```

Every run records the device it actually used in its parameter snapshot, so you can confirm it there.

## 6. Working in the web UI: one Project Folder

Pick one **Project Folder** in the sidebar (for example `/Volumes/LabSSD/HFpEF_Cohort`). HistoAI creates and uses:

```
HFpEF_Cohort/
  sample_sheet.csv        tab 1 saves it here (older versions are backed up in .histoai/)
  01_analysis/            tab 2: raw plugin runs, Zarr label stores, live preview
  02_hitl_crops/          tab 3: crops/ for Napari, dataset/, eval/
  03_models/              tab 3: fine-tuned Cellpose models
  04_results/             tab 4: the files you share
    summary_by_animal.csv   one row per animal, every key readout
    qc_images/              every QC overlay in one folder
    prism_tables/           one GraphPad Prism table per readout (+ __animal_ids.csv)
    .internal/              parquet tables, manifest.csv, export.json, correlations
```

Each tab shows only its main steps. Image reader, CLI command previews, crop/training settings, analysis parameters and path overrides are in the collapsed **Advanced settings** expanders. The same export from a terminal: `histoai export-results HFpEF_Cohort/01_analysis --out HFpEF_Cohort/04_results`.

## 7. Live tile-progress preview

While `histoai analyze` runs, it keeps two small files in the output folder (in `<out>/<stain>/` with `--stain all`):

- `live_progress.png`: a preview of the section (at most 1024 px) where finished tiles get a green tint and border, and empty background tiles get a light grey.
- `live_progress.json`: `tiles_done`, `tiles_total`, `n_cm_so_far`, `elapsed_sec`, the current stage and section.

In the web UI (tab 2) the preview appears above the log and refreshes every 2.5 s. When the run finishes it is replaced by the final `qc_overview.png`. From the terminal, open `live_progress.png` in Preview, which reloads it as the file changes. Use `--no-live` to turn it off, or `--live-every N` to refresh every N tiles (the default is 5 on MPS/CUDA and 1 on CPU, at most twice a second).

## 8. Smart ROI gate (local classifier)

`wga_ib4` scores tissue tiles before segmentation (`use_smart_roi: true`, the toggle above
"Run analysis" in tab 2) with `src/histoai/smart_roi.py`: a small scikit-learn classifier
trained on your approve/reject clicks (`02_hitl_crops/roi_memory.json`). Below
`smart_roi.min_labels` clicks (default 20), or with clicks of one class only, the rule-based
score is used. Nothing leaves the machine; no Ollama needed (old `use_vision_referee` settings
are ignored with a warning).

- Gate tiles are 400 µm (`smart_roi.gate_tile_um`). Only tiles with ≥ 45 % tissue are scored;
  section edges are analysed as usual.
- Rejected tiles (longitudinal fibres, papillary muscle, lumen voids, folds/tears) are skipped by
  segmentation and left out of the ROI, capillary density and the WGA-fibrosis tissue area.
  `qc_smart_roi.png` shows them in red; `smart_roi_tiles.csv` lists every decision.
- Uncertain tiles are kept and saved to `02_hitl_crops/uncertain_tiles/`. Tab 3 › ROI teaching
  shows them with the score and the deciding method (classifier or rules); "Approve Transverse ROI" / "Reject
  Artifact" adds them to `02_hitl_crops/roi_memory.json` (used from the next analysis on).
- If more than 60 % of a
  section's scored tiles would be rejected, the gate is ignored for that section and the notes
  say so (`smart_roi.max_reject_frac`).
- `HISTOAI_SMART_ROI=off` disables the gate for a run (the test suite does this).

## 9. Optional: run the tests

```bash
pytest
```

Expect all tests to pass except a few skips (live Napari/Cellpose, and .lif reader tests if `.[lif]` is not installed). The 2 live Napari/Cellpose tests run only when `.[ml,gui]` is installed.

## Local patches included in this package

1. `src/histoai/ui/app.py`: the thumbnail count slider is skipped when there are 0 or 1 series (`len(src_df) in (0, 1)`), so `st.slider` no longer raises `StreamlitInvalidMinMaxError`.
2. `src/histoai/qc/thumbnails.py`: Leica LAS X preview colours by channel role (WGA red, IB4 green, DAPI blue) with `(25, 99.7)` percentile black/white points.
3. `src/histoai/plugins/wga_ib4/plugin.py`: `n_cm_accepted` (Cardiomyocyte count) and `n_capillaries_in_roi` (Capillary count) are in `key_metrics`, so they export to `animal_master.csv` and the Prism tables.
4. `src/histoai/aggregate/master.py`: `animal_master_all.csv` is written next to `animal_master_all.parquet` and `animal_master.parquet`.
5. Live tile-progress preview (`src/histoai/qc/live_progress.py`, used by `histoai analyze` and tab 2), with tests in `tests/test_live_progress.py`.
6. WGA/IB4 plugin: extracellular WGA fibrosis `interstitial_wga_pct` (% of myocardial tissue, outside accepted myocyte interiors and a 1.5 µm sarcolemmal ring; lumen/background excluded; QC image `qc_wga_fibrosis.png`), exported to `animal_master.csv` and Prism. Optional `require_dapi_nucleus: true` keeps only accepted cardiomyocytes with a DAPI nucleus inside the cell mask eroded by `dapi.gate_erosion_um` (2 µm). Tests in `tests/test_wga_fibrosis.py`.
7. Web UI: one Project Folder (`01_analysis` … `04_results`), simple mode with Advanced settings expanders, and a clean `04_results/` (`histoai export-results`). Tests in `tests/test_project_layout.py`.
8. Smart ROI gate: `src/histoai/smart_roi.py` (lab version; one fix: `_structure_tensor_coherence` averages the structure tensor over the tile before computing coherence, so transverse tissue scores ~0.2 and longitudinal fibres ~0.85) wired into `wga_ib4` through `src/histoai/plugins/wga_ib4/roi_gate.py`, with the tab 2 toggle and the tab 3 ROI teaching panel. Tests in `tests/test_smart_roi.py`.
