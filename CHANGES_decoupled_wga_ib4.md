# 2026-12-02: decoupled 3-channel WGA/IB4/DAPI pipeline

Based on histoai_macos_patched.zip (2026-12-01) + guncel_yerel_yamalar.zip.

Local patches kept:
- smart_roi.py: max_vlm_tiles=8, `/no_think`, think=False, 224 px thumbnails, timeout 45 s,
  regex JSON recovery. Fixed: line 297 of the uploaded file was corrupted (two pasted lines,
  SyntaxError); restored as `is_valid_transverse_roi` + `confidence` keys. num_predict set to
  240 (the uploaded file had 220). Tensor-averaged coherence fix kept.
- core/tiling.py: disk-backed temp Zarr (tempfile.mkdtemp) for label arrays > 512 MB when no
  path is given (instead of raising).
- The uploaded `wga_ib4.py` is the synthetic fixture generator (fixtures/wga_ib4.py) and was
  byte-identical to the zip's copy; the stain module itself came from the zip.

New / changed:
- segment.py: every segmenter has `segment_channel(2-D array)`; WGA -> cm_labels,
  IB4 -> cap_labels (CapillaryDetector: white top-hat, disk 6 µm; hole-filled equivalent
  diameter > 14 µm dropped), DAPI -> dapi_labels. `enclosing_circle_fill` (Welzl).
- params.py: CardiomyocyteFilters.min_axis_ratio / min_enclosing_circle_fill (off for
  laminin/adipocyte); WGA/IB4 defaults 100-1200 µm², minor/major >= 0.50, solidity >= 0.85,
  fill >= 0.55 (circularity and max_aspect_ratio off). Partial `filters` overrides keep the
  WGA/IB4 defaults. CapillaryParams: capillary_diameter_um, tophat_radius_um,
  max_equivalent_diameter_um (background_size_um kept as deprecated alias). FusionParams.
- fusion.py: cm_interior capillary exclusion (1.5 µm erosion), nucleus <-> capillary matching.
- plugin.py: capillaries.reject_reason / in_cm_interior / kept; nuclei.cap_label /
  endothelial / nucleus_class; require_dapi_nucleus uses non-endothelial nuclei only;
  new summary keys n_capillaries_inside_cm_interior, n_capillaries_large_vessel,
  n_endothelial_nuclei_in_roi, n_rejected_low_axis_ratio, n_rejected_low_circle_fill.
- qc/overlays.py: rejected contours dashed + dimmed (dashed_categories).
- UI Advanced settings: new WGA/IB4 filter, capillary diameter and erosion controls.
- tests/test_wga_decoupled.py (9 tests).

## 2026-12-02 (second round, from the S5 QC review)

- IB4 open-lumen capillaries: `CapillaryDetector.hollow_rings` (local threshold, 1.5 µm closing,
  binary_fill_holes; kept if 4-13 µm, minor/major >= 0.55, rim >= 1.5x local background,
  lumen < 0.75x rim). Small round holes inside solid IB4 detections are filled too. Solid ∪ rings,
  then centroid dedup (`dedup_min_distance_um` 4 µm, union-find merge). New params under
  `capillaries.ring_*`, `hollow_rings`, `dedup_min_distance_um`; `max_area_um2` 60 -> 150.
  Summary `n_capillaries_hollow_in_roi`; capillaries table `centre_to_mean`.
- Relaxed CM filters: minor/major >= 0.45, solidity >= 0.80, enclosing-circle fill >= 0.48.
- ROI: `roi.envelope_dilation_um` (15 µm for WGA/IB4, 0 for laminin/adipocyte): envelope around
  all accepted clusters, vessel holes cut out again, clipped to segmented tissue; clusters are
  merged before the min-component test.
