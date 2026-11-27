from pathlib import Path

import dask.array as da
import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.draw import disk

from histoai.core.tiling import TileGrid, lookup_labels, run_tiled


def _blobs(shape=(300, 340), n=60, r=6, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros(shape, np.uint16)
    centres = []
    while len(centres) < n:
        c = rng.uniform(r, np.array(shape) - r)
        if all(np.hypot(*(c - o)) > 2 * r + 3 for o in centres):
            centres.append(c)
            rr, cc = disk(tuple(c), r, shape=shape)
            img[rr, cc] = 1000
    return img, np.array(centres)


def _seg(data: np.ndarray) -> np.ndarray:
    return ndi.label(data[0] > 500)[0]


def test_grid_cores_partition_image() -> None:
    g = TileGrid((300, 340), 128, 20)
    cover = np.zeros((300, 340), int)
    for t in g:
        y0, y1, x0, x1 = t.core
        cover[y0:y1, x0:x1] += 1
        ry0, ry1, rx0, rx1 = t.read
        assert ry0 <= y0 and ry1 >= y1 and rx0 <= x0 and rx1 >= x1
    assert (cover == 1).all() and g.n_tiles == 9
    assert len(g.sample(4)) == 4


@pytest.mark.parametrize("tile", [64, 100, 1000])
def test_each_object_counted_once(tile: int) -> None:
    img, centres = _blobs()
    arr = da.from_array(img[None], chunks=(1, 64, 64))
    res = run_tiled(arr, _seg, TileGrid(img.shape, tile, 16))
    assert len(res.objects) == len(centres)
    assert res.objects["label"].is_unique
    labs = lookup_labels(res.labels, centres[:, 0], centres[:, 1])
    assert len(np.unique(labs)) == len(centres) and (labs > 0).all()
    # every object's pixels are complete: same areas as a whole-image labelling
    sizes = np.sort(np.bincount(np.asarray(res.labels[:]).ravel())[1:])
    expected = np.sort(np.bincount(ndi.label(img > 500)[0].ravel())[1:])
    np.testing.assert_array_equal(sizes, expected)


def test_object_larger_than_overlap_is_flagged(tmp_path: Path) -> None:
    img = np.zeros((200, 200), np.uint16)
    img[90:110, 20:180] = 1000  # 160 px long bar, overlap only 10
    res = run_tiled(da.from_array(img[None]), _seg, TileGrid(img.shape, 100, 10),
                    label_path=tmp_path / "lab.zarr")
    assert res.objects["truncated"].all()
    assert (tmp_path / "lab.zarr").exists()
    full = run_tiled(da.from_array(img[None]), _seg, TileGrid(img.shape, 200, 0))
    assert not full.objects["truncated"].any()
