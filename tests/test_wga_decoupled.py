"""Decoupled 3-channel WGA / IB4 / DAPI pipeline: single-channel segmentation, geometric
cardiomyocyte filters, post-hoc spatial fusion and dashed QC contours."""

from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from skimage.draw import disk, ellipse

from histoai.fixtures import SectionParams, generate_wga_ib4_section
from histoai.io.models import ChannelInfo, PixelSize, SeriesInfo
from histoai.metadata import SampleRecord
from histoai.plugins.wga_ib4 import WgaIb4Analyzer
from histoai.plugins.wga_ib4.fusion import (
    capillaries_in_cm_interior,
    eroded_label_lookup,
    match_nuclei_to_capillaries,
)
from histoai.plugins.wga_ib4.params import CapillaryParams, WgaIb4Params, WgaSegmentationParams
from histoai.plugins.wga_ib4.plugin import classify_cells
from histoai.plugins.wga_ib4.segment import (
    ClassicalCardiomyocyteSegmenter,
    capillary_detector,
    enclosing_circle_fill,
)
from histoai.qc.overlays import render_overlay

PX = 0.5


def _fill(mask: np.ndarray) -> float:
    return enclosing_circle_fill(np.argwhere(mask))


def test_enclosing_circle_fill_reference_shapes() -> None:
    m = np.zeros((160, 160), bool)
    m[disk((80, 80), 30)] = True
    assert _fill(m) > 0.93
    m[:] = False
    m[30:90, 30:90] = True
    assert abs(_fill(m) - 2 / np.pi) < 0.01  # square: 2/π
    m[:] = False
    m[ellipse(80, 80, 20, 40)] = True
    assert abs(_fill(m) - 0.5) < 0.02  # ellipse with minor/major 0.5


def test_geometric_filters_follow_the_spec() -> None:
    f = WgaIb4Params().filters
    assert (f.min_area_um2, f.max_area_um2, f.min_axis_ratio, f.min_solidity, f.min_enclosing_circle_fill) == (
        100.0, 1200.0, 0.45, 0.80, 0.48)
    base = {"truncated": False, "touches_image_border": False, "area_um2": 300.0, "circularity": 0.8,
            "aspect_ratio": 1.2, "solidity": 0.95, "enclosing_circle_fill": 0.7}
    rows = [base, {**base, "area_um2": 99.0}, {**base, "area_um2": 1201.0}, {**base, "aspect_ratio": 2.3},
            {**base, "solidity": 0.79}, {**base, "enclosing_circle_fill": 0.47}, {**base, "aspect_ratio": 2.2},
            {**base, "circularity": 0.3}]  # circularity is no longer a rule
    out = classify_cells(pd.DataFrame(rows), f)
    assert out["reject_reason"].tolist() == ["", "area_small", "area_large", "low_axis_ratio", "low_solidity",
                                             "low_circle_fill", "", ""]


def _section(p: SectionParams, image: np.ndarray | None = None):
    s = generate_wga_ib4_section(p)
    img = s.image if image is None else image
    names = ["WGA", "IB4", "DAPI"][: img.shape[0]]
    info = SeriesInfo(index=0, name="syn", shape_czyx=(len(names), 1, *img.shape[1:]),
                      dtype="uint16", pixel_size=PixelSize(x_um=p.pixel_size_um, y_um=p.pixel_size_um),
                      channels=[ChannelInfo(index=i, raw_name=n, name=n) for i, n in enumerate(names)],
                      adapter="test")
    rec = SampleRecord(animal_id="A", genotype="WT", condition="Chow", organ="heart",
                       stain="wga_ib4", section_id="S", file="x")
    return s, da.from_array(img[:, None], chunks=(1, 1, 128, 128)), info, rec


def test_each_channel_is_segmented_alone() -> None:
    """Changing IB4/DAPI pixels never changes cm_labels, and vice versa (no bleed-through)."""
    s = generate_wga_ib4_section(SectionParams(height_px=384, width_px=384, seed=2))
    rng = np.random.default_rng(0)
    scrambled = s.image.copy()
    scrambled[1:] = rng.integers(0, 60000, scrambled[1:].shape, dtype=np.uint16)
    seg = ClassicalCardiomyocyteSegmenter(WgaSegmentationParams(), PX, 0)
    seg.calibrate([s.image])
    np.testing.assert_array_equal(seg(s.image), seg(scrambled))
    np.testing.assert_array_equal(seg(s.image), seg.segment_channel(s.image[0]))
    cap = capillary_detector(CapillaryParams(), 1, PX)
    cap.calibrate([s.image])
    wga_scrambled = s.image.copy()
    wga_scrambled[0] = rng.integers(0, 60000, wga_scrambled[0].shape, dtype=np.uint16)
    np.testing.assert_array_equal(cap(s.image), cap(wga_scrambled))


def test_ib4_tophat_keeps_capillaries_and_drops_vessel_endothelium() -> None:
    h = w = 400
    yy, xx = np.mgrid[0:h, 0:w]
    ib4 = 300.0 + 3.0 * xx  # broad background gradient (removed by the top-hat)
    centres = [(60 + 50 * i, 60 + 50 * j) for i in range(3) for j in range(3)]
    for c in centres:
        ib4[disk(c, 5)] += 6000  # 5 µm capillaries
    rr = np.hypot(yy - 300, xx - 300)
    ib4[(rr >= 40) & (rr < 43)] += 5000  # endothelial ring of a 40 µm vessel
    img = ib4[None].astype(np.float32)
    det = capillary_detector(CapillaryParams(), 0, PX)
    det.calibrate([img])
    lab = det(img)
    found = [lab[c] for c in centres]
    assert all(v > 0 for v in found) and len(set(found)) == len(centres)
    assert not lab[(rr >= 40) & (rr < 43)].any()  # vessel endothelium: equivalent diameter > 14 µm


def test_eroded_lookup_and_cm_interior() -> None:
    lab = np.zeros((100, 100), np.uint32)
    lab[20:60, 20:60] = 7
    # centre, 1 px (0.5 µm) inside the edge, outside
    ys, xs = np.array([40.0, 21.0, 80.0]), np.array([40.0, 40.0, 80.0])
    np.testing.assert_array_equal(eroded_label_lookup(lab, ys, xs, 3, tile_px=32), [7, 0, 0])
    caps = pd.DataFrame({"centroid_y_px": ys, "centroid_x_px": xs})
    assert capillaries_in_cm_interior(lab, caps, np.array([7]), 1.5, PX, 32).tolist() == [True, False, False]
    assert not capillaries_in_cm_interior(lab, caps, np.array([8]), 1.5, PX, 32).any()  # not accepted


def test_nucleus_capillary_matching() -> None:
    caps = pd.DataFrame({"label": [11, 12], "centroid_y_px": [10.0, 100.0], "centroid_x_px": [10.0, 100.0]})
    nuc = pd.DataFrame({"centroid_y_px": [10.0, 16.0, 50.0], "centroid_x_px": [16.0, 10.0, 50.0]})
    lab, d = match_nuclei_to_capillaries(nuc, caps, 4.0, PX)  # 6 px = 3 µm, 3 µm, far
    assert lab.tolist() == [11, 11, 0] and np.allclose(d[:2], 3.0) and np.isnan(d[2])


@pytest.mark.slow
def test_fusion_discards_intracellular_ib4_and_gates_on_cm_nuclei(tmp_path: Path) -> None:
    p = SectionParams(height_px=512, width_px=512, longitudinal_fraction=0.0, seed=4)
    s, img, info, rec = _section(p)
    base = WgaIb4Analyzer({"require_dapi_nucleus": True}).analyze(img, info, rec, tmp_path / "a")
    acc = base.tables["cells"].query("accepted")
    pick = acc.sample(15, random_state=0)
    injected = s.image.copy()
    for y, x in zip(pick.centroid_y_px, pick.centroid_x_px, strict=True):
        injected[1][disk((y, x), 4, shape=injected.shape[1:])] = 7000  # IB4 punctum inside a myocyte
    _, img2, _, _ = _section(p, injected)
    fused = WgaIb4Analyzer({"require_dapi_nucleus": True}).analyze(img2, info, rec, tmp_path / "b")
    a, b = base.section_summary, fused.section_summary
    # WGA is untouched, so cm_labels and the accepted cells are identical
    assert a["n_cm_accepted"] == b["n_cm_accepted"] and a["csa_um2_mean"] == b["csa_um2_mean"]
    assert b["n_capillaries_inside_cm_interior"] - a["n_capillaries_inside_cm_interior"] >= 14
    assert abs(b["n_capillaries_in_roi"] - a["n_capillaries_in_roi"]) <= 2
    caps = fused.tables["capillaries"]
    assert set(caps.loc[caps.in_cm_interior, "reject_reason"]) == {"inside_cardiomyocyte"}
    assert not caps.loc[caps.in_cm_interior, "counted"].any()
    nuc = fused.tables["nuclei"]
    assert {"cap_label", "nucleus_class", "endothelial"} <= set(nuc.columns)
    assert b["n_endothelial_nuclei_in_roi"] > 0
    # endothelial nuclei never make a cardiomyocyte "nucleated"
    assert (nuc.loc[nuc.endothelial, "gate_cell_label"] == 0).all()
    assert not nuc.loc[nuc.endothelial, "myocyte_nucleus"].any()


def test_rejected_contours_are_dim_and_dashed() -> None:
    base = np.zeros((60, 60, 3), np.uint8)
    lab = np.zeros((60, 60), np.int32)
    lab[5:25, 5:25], lab[35:55, 35:55] = 1, 2
    lut = np.array([0, 1, 2], np.uint8)
    colors = {1: (0, 255, 0), 2: (255, 140, 0)}
    out = render_overlay(base, lab, lut, colors, dashed_categories=(2,))
    solid = (out[..., 1] == 255).sum()
    dashed = out[35:55, 35:55]
    lit = dashed.any(axis=-1)
    assert solid == 76 and 0 < lit.sum() < 76 * 0.75  # broken outline
    assert dashed[lit].max() < 255 * 0.85  # dimmed colour


def _ring_image() -> tuple[np.ndarray, list, list]:
    h = w = 300
    rng = np.random.default_rng(3)
    ib4 = 400.0 + rng.normal(0, 30, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    rings = [(50, 50, 4.0), (50, 150, 6.0), (150, 50, 10.0), (150, 150, 12.0)]  # outer diameters µm
    for cy, cx, d in rings:
        rr = np.hypot(yy - cy, xx - cx) * PX
        ib4[(rr <= d / 2) & (rr > d / 2 - 1.2)] = 4000  # bright rim, dark lumen
    solids = [(250, 60), (250, 160)]
    for c in solids:
        ib4[disk(c, 5)] = 5000
    # oblique capillary seen as two touching lobes 2 µm apart -> one object
    ib4[disk((250, 250), 4)] = 5000
    ib4[disk((250, 254), 4)] = 5000
    # elongated interstitial crack (closed, lumen dark): rejected by minor/major
    ib4[(np.abs(yy - 60) * PX <= 1.5) & (np.abs(xx - 250) * PX <= 8)] = 400
    ib4[((np.abs(yy - 60) * PX <= 2.5) & (np.abs(xx - 250) * PX <= 9))
       & ~((np.abs(yy - 60) * PX <= 1.5) & (np.abs(xx - 250) * PX <= 8))] = 4000
    return ib4.astype(np.float32)[None], rings, solids


def test_hollow_ring_capillaries_detected_and_deduplicated() -> None:
    img, rings, solids = _ring_image()
    det = capillary_detector(CapillaryParams(), 0, PX)
    det.calibrate([img])
    lab = det(img)
    for cy, cx, d in rings:
        assert lab[cy, cx] > 0, f"{d} µm ring missed"  # lumen filled
    for c in solids:
        assert lab[c] > 0
    assert lab[250, 250] > 0 and lab[250, 250] == lab[250, 254]  # one oblique capillary, one object
    assert lab[60, 250] == 0  # crack: minor/major < 0.55
    # + the crack's bright frame itself (unfilled, aspect 3.6: dropped later by capillaries.max_aspect_ratio 3)
    assert len(np.unique(lab[lab > 0])) == len(rings) + len(solids) + 1 + 1
    off = capillary_detector(CapillaryParams(hollow_rings=False), 0, PX)
    off.calibrate([img])
    assert off(img)[150, 150] == 0  # the solid branch alone misses a 12 µm open lumen


def test_roi_envelope_covers_all_accepted_clusters() -> None:
    from histoai.plugins.wga_ib4.plugin import cross_sectional_roi

    # tissue of 20 µm cells (2 px membranes); two separate 3x3 clusters are accepted
    lab = np.zeros((420, 420), np.int32)
    for i in range(10):
        for j in range(10):
            lab[42 * i: 42 * i + 40, 42 * j: 42 * j + 40] = 1 + 10 * i + j
    acc = np.array([1 + 10 * i + j for oi, oj in ((0, 0), (6, 6)) for i in range(oi, oi + 3) for j in range(oj, oj + 3)])
    p = WgaIb4Params().roi
    assert p.envelope_dilation_um == 15.0
    roi, f = cross_sectional_roi(lab, acc, PX, p)
    assert f == 1 and roi[60, 60] and roi[6 * 42 + 60, 6 * 42 + 60]  # both clusters in the ROI
    # pericellular zone: 5 µm (10 px) outside a cluster's outer membrane is inside, 25 µm is not
    assert roi[126 + 10, 60] and not roi[126 + 50, 60]
    old, _ = cross_sectional_roi(lab, acc, PX, p.model_copy(update={"envelope_dilation_um": 0.0}))
    assert not old[126 + 10, 60] and old.sum() < roi.sum()
