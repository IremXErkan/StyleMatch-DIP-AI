"""Tests for the white-paper reference patch detector and white balance."""

import logging

import cv2
import numpy as np
import pytest

from stylematch.conditions import add_noise, apply_color_cast, lighting_conditions
from stylematch.preprocessing.reference_patch import (PAPER_TARGET, detect_reference_patch,
                                                      reference_patch_balance,
                                                      srgb_from_lightness)
from stylematch.preprocessing.segmentation import mask_iou
from stylematch.synthetic import (make_background, make_shirt, paper_patch_mask,
                                  scene_shape, synthetic_garments)

BACKGROUNDS = ("gray", "beige", "wood", "fabric")


def test_paper_target_lightness():
    assert srgb_from_lightness(100) == pytest.approx(255, abs=0.5)
    assert srgb_from_lightness(95) == pytest.approx(PAPER_TARGET)
    assert 238 < PAPER_TARGET < 243


@pytest.mark.parametrize("background", BACKGROUNDS)
def test_detects_paper_under_every_lighting_condition(background):
    truth = paper_patch_mask(*scene_shape(96))
    items = synthetic_garments(size=96, backgrounds=(background,), paper=True,
                               garments=("solid_red", "solid_white", "striped_blue"))
    for item, (img, mask) in items.items():
        for condition, degraded in lighting_conditions(img).items():
            patch = detect_reference_patch(degraded, mask)
            assert patch is not None, (item, condition)
            assert mask_iou(patch.mask, truth) > 0.9, (item, condition)


@pytest.mark.parametrize("background", BACKGROUNDS)
def test_no_false_detection_without_paper(background):
    items = synthetic_garments(size=96, backgrounds=(background,), paper=False,
                               garments=("solid_white", "striped_black", "solid_navy"))
    for item, (img, mask) in items.items():
        for condition, degraded in lighting_conditions(img).items():
            assert detect_reference_patch(degraded, mask) is None, (item, condition)


def test_detects_tilted_sheet_in_noisy_jpeg_next_to_white_garment():
    """Closer to a real photo: perspective, sensor noise, JPEG, white garment."""
    h, w = scene_shape(240)
    scene = make_background("beige", (h, w))
    shirt, shirt_mask = make_shirt((245, 245, 245), size=240)
    scene[:, :240][shirt_mask > 0] = shirt[shirt_mask > 0]
    garment = np.zeros((h, w), np.uint8)
    garment[:, :240] = shirt_mask
    quad = np.array([[0.74 * w, 0.50 * h], [0.95 * w, 0.55 * h],
                     [0.97 * w, 0.93 * h], [0.72 * w, 0.90 * h]], np.int32)
    truth = np.zeros((h, w), np.uint8)
    cv2.fillPoly(truth, [quad], 255)
    scene[truth > 0] = (240, 242, 244)
    photo = add_noise(apply_color_cast(scene, "warm"), sigma=6)
    photo = cv2.imdecode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], 1)
    patch = detect_reference_patch(photo, garment)
    assert patch is not None and mask_iou(patch.mask, truth) > 0.85


def test_balance_makes_paper_neutral_white():
    img, mask = synthetic_garments(size=120, backgrounds=("wood",), paper=True,
                                   garments=("solid_red",))["solid_red__wood"]
    warm = apply_color_cast(img, "warm")
    balanced, patch = reference_patch_balance(warm, mask)
    assert patch is not None
    paper = balanced[paper_patch_mask(*scene_shape(120)) > 0].reshape(-1, 3)
    assert np.abs(np.median(paper, axis=0) - PAPER_TARGET).max() < 3


def test_balance_falls_back_to_no_white_balance(caplog):
    img, mask = synthetic_garments(size=96, backgrounds=("beige",),
                                   garments=("solid_red",))["solid_red__beige"]
    with caplog.at_level(logging.INFO):
        out, patch = reference_patch_balance(img, mask)
    assert patch is None and np.array_equal(out, img)
    assert "No reference patch found" in caplog.text


def test_overexposed_sheet_is_found_but_not_used(caplog):
    from stylematch.conditions import change_exposure_gain
    img, mask = synthetic_garments(size=120, backgrounds=("wood",), paper=True,
                                   garments=("solid_red",))["solid_red__wood"]
    bright = change_exposure_gain(img, 1.8)
    patch = detect_reference_patch(bright, mask)
    assert patch is not None and patch.status == "overexposed" and not patch.usable
    with caplog.at_level(logging.INFO):
        out, returned = reference_patch_balance(bright, mask)
    assert returned is not None and not returned.usable and np.array_equal(out, bright)
    assert "overexposed" in caplog.text


@pytest.mark.parametrize("cast", ["warm", "cool", "fluorescent"])
def test_color_cast_alone_does_not_count_as_overexposed(cast):
    img, mask = synthetic_garments(size=120, backgrounds=("gray",), paper=True,
                                   garments=("solid_red",))["solid_red__gray"]
    patch = detect_reference_patch(apply_color_cast(img, cast), mask)
    assert patch is not None and patch.usable and patch.clipped_share < 0.2
