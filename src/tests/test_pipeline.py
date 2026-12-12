"""Unit tests on synthetic images with known ground truth."""

import cv2
import numpy as np
import pytest

from stylematch.analysis.color import (color_consistency, delta_e,
                                       dominant_colors, hsv_histogram, name_color)
from stylematch.conditions import apply_color_cast, lighting_conditions
from stylematch.preprocessing.illumination import (clahe_lab, correct_illumination,
                                                   gamma_correction, gray_world,
                                                   white_patch)
from stylematch.preprocessing.segmentation import (apply_mask, fill_holes, mask_iou,
                                                   refine_mask, segment)


def make_shirt(color_bgr=(40, 40, 200), bg_bgr=(235, 235, 235), size=200):
    """A T-shirt-like polygon on a plain background, plus its true mask."""
    img = np.full((size, size, 3), bg_bgr, np.uint8)
    s = size / 200
    pts = (np.array([[60, 30], [140, 30], [180, 70], [155, 90], [145, 80],
                     [145, 175], [55, 175], [55, 80], [45, 90], [20, 70]]) * s)
    pts = pts.astype(np.int32)
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    img[mask > 0] = color_bgr
    return img, mask


# -- segmentation -----------------------------------------------------------

@pytest.mark.parametrize("method", ["otsu", "grabcut"])
@pytest.mark.parametrize("bg", [(235, 235, 235), (30, 30, 30)])
def test_segmentation_iou(method, bg):
    img, truth = make_shirt(bg_bgr=bg)
    pred = segment(img, method=method)
    assert mask_iou(pred, truth) > 0.9


def test_fill_holes_and_refine():
    mask = np.zeros((50, 50), np.uint8)
    cv2.rectangle(mask, (10, 10), (40, 40), 255, -1)
    mask[20:25, 20:25] = 0          # hole
    mask[2, 2] = 255                # noise speck
    assert fill_holes(mask)[22, 22] == 255
    refined = refine_mask(mask)
    assert refined[22, 22] == 255 and refined[2, 2] == 0


def test_apply_mask():
    img, mask = make_shirt()
    out = apply_mask(img, mask, background=(0, 0, 0))
    assert (out[mask == 0] == 0).all()


# -- illumination -----------------------------------------------------------

def test_white_balance_removes_cast_on_gray():
    gray = np.full((50, 50, 3), 128, np.uint8)
    cast = apply_color_cast(gray, "warm")
    for fn in (gray_world, white_patch):
        out = fn(cast).reshape(-1, 3).mean(axis=0)
        assert np.ptp(out) < 3


def test_gamma_and_clahe_shapes():
    img, _ = make_shirt()
    assert gamma_correction(img, 2.0).mean() < img.mean()
    assert clahe_lab(img).shape == img.shape


def test_correction_improves_color_consistency():
    img, mask = make_shirt(color_bgr=(160, 90, 40))   # blue shirt
    raw, corrected = [], []
    for cond in lighting_conditions(img).values():
        raw.append(dominant_colors(cond, mask, k=2))
        fixed = correct_illumination(cond, mask=mask)
        corrected.append(dominant_colors(fixed, mask, k=2))
    assert color_consistency(corrected) < color_consistency(raw)


# -- color ------------------------------------------------------------------

@pytest.mark.parametrize("bgr,name", [
    ((0, 0, 0), "black"), ((255, 255, 255), "white"), ((128, 128, 128), "gray"),
    ((0, 0, 220), "red"), ((220, 0, 0), "blue"), ((0, 200, 0), "green"),
    ((0, 220, 220), "yellow"), ((90, 30, 20), "navy"),
])
def test_name_color(bgr, name):
    assert name_color(bgr) == name


def test_correction_keeps_black_garment_black():
    img, mask = make_shirt(color_bgr=(25, 25, 25), bg_bgr=(200, 180, 150))
    fixed = correct_illumination(img, mask=mask)
    assert dominant_colors(fixed, mask)[0].name == "black"


def test_dominant_colors_two_tone():
    img, mask = make_shirt(color_bgr=(40, 40, 200))
    img[100:150][mask[100:150] > 0] = (200, 40, 40)  # lower half blue
    colors = dominant_colors(img, mask, k=2)
    assert {c.name for c in colors} == {"red", "blue"}
    assert abs(sum(c.ratio for c in colors) - 1.0) < 1e-6


def test_hsv_histogram_normalised():
    img, mask = make_shirt()
    hist = hsv_histogram(img, mask)
    assert hist.shape == (18 * 8,) and abs(hist.sum() - 1) < 1e-5


def test_delta_e_identity():
    assert delta_e((50, 10, 10), (50, 10, 10)) == pytest.approx(0)
    assert delta_e((50, 0, 0), (60, 0, 0)) > 5
