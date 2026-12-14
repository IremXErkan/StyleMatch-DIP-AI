"""Segmentation of garments that reach the image border or hang on a hanger.

Synthetic versions of what went wrong on real photos (data/test_conditions):
a sleeve touching the image border was cut off, and the hanger's hook was
part of the garment mask.
"""

import cv2
import numpy as np
import pytest

from stylematch.conditions import add_noise
from stylematch.preprocessing.segmentation import (grabcut_garment, grabcut_segment,
                                                   mask_iou, remove_thin_top)
from stylematch.synthetic import make_background, make_shirt, scene_shape

BACKGROUNDS = ("wood", "beige", "gray")
COLORS = {"dark_brown": (40, 30, 45), "denim": (150, 100, 60)}


def _scene(color, background, dx=0, dy=0, hanger=False, size=240):
    """A shirt on a background, moved by (dx, dy); optionally hung on a thin hook."""
    h, w = scene_shape(size)
    img = make_background(background, (h, w))
    shirt, mask = make_shirt(color, size=size)
    move = np.float32([[1, 0, dx], [0, 1, dy]])
    shirt = cv2.warpAffine(shirt, move, (w, h), flags=cv2.INTER_NEAREST)
    mask = cv2.warpAffine(mask, move, (w, h), flags=cv2.INTER_NEAREST)
    img[mask > 0] = shirt[mask > 0]
    hook = np.zeros((h, w), np.uint8)
    if hanger:
        ys, xs = np.nonzero(mask)
        top, cx, rise = ys.min(), int(xs.mean()), int(0.12 * h)
        cv2.line(hook, (cx, top), (cx, top - rise), 255, 3)
        cv2.ellipse(hook, (cx - 8, top - rise), (8, 8), 0, 180, 360, 255, 3)
        hook[mask > 0] = 0
        img[hook > 0] = (30, 30, 30)
    return add_noise(img, sigma=3), mask, hook


def _run(func, img, **kwargs):
    cv2.setRNGSeed(42)
    return func(img, **kwargs)


@pytest.mark.parametrize("background", BACKGROUNDS)
@pytest.mark.parametrize("color", COLORS.values(), ids=COLORS.keys())
def test_garment_reaching_the_border_is_not_cut(background, color):
    """Left sleeve and hem run into the image border (sura_3, sura_5)."""
    img, truth, _ = _scene(color, background, dx=-30, dy=30)
    h, w = truth.shape
    border = np.zeros_like(truth, dtype=bool)
    border[:, :int(0.05 * w)] = True
    border[-int(0.05 * h):] = True
    at_border = border & (truth > 0)
    assert at_border.sum() > 500

    old = _run(grabcut_segment, img)
    new = _run(grabcut_garment, img)
    assert (old[at_border] > 0).mean() < 0.1          # the rectangle init cuts it off
    assert (new[at_border] > 0).mean() > 0.95
    assert mask_iou(new, truth) > 0.97


@pytest.mark.parametrize("background", BACKGROUNDS)
def test_background_does_not_leak_in_when_the_garment_is_inside(background):
    img, truth, _ = _scene(COLORS["denim"], background)
    assert mask_iou(_run(grabcut_garment, img), truth) > 0.97


@pytest.mark.parametrize("background", BACKGROUNDS)
@pytest.mark.parametrize("color", COLORS.values(), ids=COLORS.keys())
def test_hanger_hook_is_removed(background, color):
    img, truth, hook = _scene(color, background, dy=30, hanger=True)
    with_hook = _run(grabcut_garment, img, remove_hanger=False)
    assert (with_hook[hook > 0] > 0).mean() > 0.8      # GrabCut keeps the dark hook
    mask = _run(grabcut_garment, img)
    assert (mask[hook > 0] > 0).mean() < 0.1
    assert mask_iou(mask, truth) > 0.97


def test_sure_background_is_never_garment():
    img, truth, _ = _scene(COLORS["denim"], "beige")
    sure = np.zeros_like(truth)
    sure[:, 150:175] = 255                              # a band through the right sleeve
    mask = _run(grabcut_garment, img, sure_background=sure)
    assert not (mask[sure > 0] > 0).any()


def test_remove_thin_top_keeps_wide_straps_and_lower_parts():
    mask = np.zeros((200, 200), np.uint8)
    mask[60:190, 40:160] = 255                          # body
    mask[30:60, 50:70] = 255                            # wide straps (20 px)
    mask[30:60, 130:150] = 255
    mask[5:60, 99:102] = 255                            # thin hook (3 px)
    mask[190:200, 60:63] = 255                          # thin fringe at the bottom
    out = remove_thin_top(mask)
    assert not out[5:30, 99:102].any()
    assert out[35:55, 52:68].all() and out[35:55, 132:148].all()
    assert out[190:200, 60:63].all()
    assert out[66:190, 46:154].all()                    # only the corners get rounded


def test_remove_thin_top_on_empty_mask():
    empty = np.zeros((50, 50), np.uint8)
    assert not remove_thin_top(empty).any()
