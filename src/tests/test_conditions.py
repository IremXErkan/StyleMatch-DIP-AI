"""Tests for the synthetic lighting conditions."""

import numpy as np

from stylematch.conditions import (all_lighting_conditions, change_exposure_gain,
                                   lighting_conditions, linear_to_srgb, srgb_to_linear)
from stylematch.synthetic import make_shirt


def test_srgb_linear_round_trip():
    values = np.arange(256, dtype=np.uint8).reshape(1, -1, 1).repeat(3, axis=2)
    assert np.array_equal(linear_to_srgb(srgb_to_linear(values)), values)


def test_gain_exposure_scales_linear_light_and_clips():
    img, mask = make_shirt(color_bgr=(160, 90, 40), bg_bgr=(250, 250, 250))
    assert np.array_equal(change_exposure_gain(img, 1.0), img)
    dim = change_exposure_gain(img, 0.4)
    ratio = srgb_to_linear(dim)[mask > 0].mean(axis=0) / srgb_to_linear(img)[mask > 0].mean(axis=0)
    assert np.allclose(ratio, 0.4, atol=0.02)
    bright = change_exposure_gain(img, 1.8)
    assert (bright[mask == 0] == 255).all()          # the light background clips


def test_all_lighting_conditions_extends_the_standard_set():
    img, _ = make_shirt()
    standard, extended = lighting_conditions(img), all_lighting_conditions(img)
    assert list(extended) == ["original", "warm", "fluorescent", "cool", "dim", "bright",
                              "dim_gain", "bright_gain", "shadow"]
    assert all(np.array_equal(standard[k], extended[k]) for k in standard)
