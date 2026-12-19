"""Reference-mask extraction and segmentation metrics on small synthetic masks."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from stylematch.evaluation.segmentation import (annotation_mask, boundary, boundary_f_score,
                                                crop_box, crop_with_margin,
                                                decode_rle_counts, encode_rle_counts, iou,
                                                rle_to_mask)


def _square(h=40, w=40, y0=10, x0=10, size=20):
    m = np.zeros((h, w), np.uint8)
    m[y0:y0 + size, x0:x0 + size] = 255
    return m


def _runs(mask):
    """Column-major run lengths starting with background (COCO convention)."""
    flat = (mask.T.reshape(-1) > 0).astype(np.uint8)
    runs, value, count = [], 0, 0
    for v in flat:
        if v == value:
            count += 1
        else:
            runs.append(count)
            value, count = v, 1
    runs.append(count)
    return runs


# --- mask extraction --------------------------------------------------------

def test_polygon_mask_fills_the_rectangle():
    m = annotation_mask([[2, 3, 7, 3, 7, 8, 2, 8]], 12, 10)
    assert m.dtype == np.uint8 and m.shape == (12, 10)
    assert set(np.unique(m)) == {0, 255}
    assert (m[3:9, 2:8] == 255).all()
    assert m[:3].max() == 0 and m[9:].max() == 0 and m[:, 8:].max() == 0


def test_several_polygons_are_one_mask_and_short_ones_ignored():
    segs = [[0, 0, 3, 0, 3, 3, 0, 3], [6, 6, 9, 6, 9, 9, 6, 9], [1, 1, 2, 2]]
    m = annotation_mask(segs, 10, 10)
    assert m[1, 1] == 255 and m[7, 7] == 255 and m[5, 5] == 0


def test_plain_rle_is_column_major():
    truth = np.zeros((4, 3), np.uint8)
    truth[1:3, 1] = 255                      # two pixels in the middle column
    m = annotation_mask({"size": [4, 3], "counts": _runs(truth)}, 4, 3)
    assert np.array_equal(m, truth)
    assert np.array_equal(rle_to_mask(_runs(truth), 4, 3), truth)


@pytest.mark.parametrize("runs", [[5], [0, 3, 2], [7, 2, 30, 1, 4, 100, 3, 0]])
def test_compressed_rle_round_trip(runs):
    assert decode_rle_counts(encode_rle_counts(runs)) == runs


def test_compressed_rle_gives_the_same_mask_as_plain():
    rng = np.random.default_rng(0)
    truth = (rng.random((30, 25)) > 0.6).astype(np.uint8) * 255
    compressed = {"size": [30, 25], "counts": encode_rle_counts(_runs(truth))}
    assert np.array_equal(annotation_mask(compressed, 30, 25), truth)


def test_known_compressed_string():
    # 2x2 mask with only the bottom-right pixel set: runs [3, 1] -> "31"
    assert decode_rle_counts("31") == [3, 1]
    m = annotation_mask({"size": [2, 2], "counts": "31"}, 2, 2)
    assert m[1, 1] == 255 and m.sum() == 255


def test_unknown_format_raises():
    with pytest.raises(ValueError):
        annotation_mask("abc", 5, 5)


def test_crop_box_adds_margin_and_clips():
    assert crop_box([10, 20, 40, 60], 200, 200, 0.25) == (0, 5, 60, 95)
    assert crop_box([150, 150, 40, 40], 180, 170, 0.5) == (130, 130, 170, 180)


def test_crop_with_margin_keeps_image_and_mask_aligned_and_binary():
    img = np.zeros((300, 200, 3), np.uint8)
    mask = np.zeros((300, 200), np.uint8)
    mask[100:200, 50:150] = 255
    img[mask > 0] = 200
    crop, m = crop_with_margin(img, mask, [50, 100, 100, 100], margin=0.1)
    assert crop.shape[:2] == m.shape == (120, 120)
    assert np.array_equal(crop[:, :, 0] > 0, m > 0)
    small, sm = crop_with_margin(img, mask, [50, 100, 100, 100], margin=0.1, max_side=60)
    assert max(small.shape[:2]) == 60 and sm.shape == small.shape[:2]
    assert set(np.unique(sm)) <= {0, 255}


# --- metrics ----------------------------------------------------------------

def test_iou_simple_cases():
    a = _square()
    assert iou(a, a) == 1.0
    assert iou(a, np.zeros_like(a)) == 0.0
    assert iou(np.zeros_like(a), np.zeros_like(a)) == 1.0
    half = a.copy()
    half[:, 20:] = 0                          # left half of the square
    assert iou(half, a) == pytest.approx(0.5)


def test_boundary_is_one_pixel_ring_and_ignores_the_image_edge():
    b = boundary(_square(size=5))
    assert b.sum() == 16                      # 5x5 square: 25 - 9 inner pixels
    full = np.full((10, 10), 255, np.uint8)
    assert not boundary(full).any()


def test_boundary_f_identical_and_empty():
    a = _square()
    assert boundary_f_score(a, a) == 1.0
    empty = np.zeros_like(a)
    assert boundary_f_score(empty, empty) == 1.0
    assert boundary_f_score(a, empty) == 0.0
    assert boundary_f_score(empty, a) == 0.0


def test_boundary_f_tolerance():
    a = _square(h=60, w=60, y0=20, x0=20, size=20)
    shifted = _square(h=60, w=60, y0=22, x0=22, size=20)       # 2 px down and right
    assert boundary_f_score(shifted, a, tolerance=3) == 1.0
    assert boundary_f_score(shifted, a, tolerance=0) < 0.6
    far = _square(h=60, w=60, y0=30, x0=30, size=20)
    assert boundary_f_score(far, a, tolerance=3) < boundary_f_score(shifted, a, tolerance=3)


def test_boundary_f_precision_and_recall():
    big = _square(h=60, w=60, y0=10, x0=10, size=40)
    small = _square(h=60, w=60, y0=25, x0=25, size=10)        # far inside: no match at all
    assert boundary_f_score(small, big, tolerance=3) == 0.0
    inner = big.copy()
    inner[10:50, 30:50] = 0                                    # left half of the square
    f = boundary_f_score(inner, big, tolerance=1)
    assert 0.5 < f < 1.0


# --- sampling of the reference set -----------------------------------------

def _load_script():
    path = Path(__file__).resolve().parents[1] / "experiments" / "fashionpedia_masks.py"
    spec = importlib.util.spec_from_file_location("fashionpedia_masks", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fashionpedia_masks"] = module
    spec.loader.exec_module(module)
    return module


def test_sample_is_reproducible_balanced_and_one_garment_per_photo():
    fm = _load_script()
    rng = np.random.default_rng(1)
    anns = []
    for i in range(400):
        anns.append({"id": i, "image_id": int(rng.integers(0, 120)),
                     "category_id": int(rng.choice([0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 31])),
                     "bbox": [0, 0, float(rng.integers(40, 200)), float(rng.integers(40, 200))],
                     "iscrowd": 0})
    data = {"annotations": anns}
    a = fm.sample(fm.candidates(data), 5)
    b = fm.sample(fm.candidates(data), 5)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert len({x["image_id"] for x in a}) == len(a)
    counts = {c: sum(x["our_class"] == c for x in a) for c in fm.CLASSES}
    assert all(n == 5 for n in counts.values())
    assert all(min(x["bbox"][2:]) >= fm.MIN_SIDE for x in a)
    assert all(fm.CATEGORY_MAP[x["category_id"]] == x["our_class"] for x in a)
