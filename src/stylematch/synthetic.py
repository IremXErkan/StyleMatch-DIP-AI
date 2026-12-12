"""Synthetic garments with known ground truth, for tests, experiments and demos.

The garments are flat T-shirt-like polygons on a plain background, so the true
mask and the true colors are known exactly. A little Gaussian noise can be added
so the color clusters are not perfectly flat, as in real fabric photos.
"""

from __future__ import annotations

import cv2
import numpy as np

_SHIRT_POLYGON = np.array([[60, 30], [140, 30], [180, 70], [155, 90], [145, 80],
                           [145, 175], [55, 175], [55, 80], [45, 90], [20, 70]])

# Garment colors in BGR. The names are what ``name_color`` returns for them.
SOLID_COLORS = {
    "red": (40, 40, 200),
    "navy": (90, 40, 25),
    "black": (25, 25, 25),
    "white": (245, 245, 245),
    "beige": (160, 200, 225),
    "green": (60, 140, 50),
}
BLUE = (160, 90, 40)
BACKGROUND = (215, 215, 215)


def make_shirt(color_bgr=(40, 40, 200), bg_bgr=(235, 235, 235), size=200):
    """A T-shirt-like polygon on a plain background, plus its true mask."""
    img = np.full((size, size, 3), bg_bgr, np.uint8)
    pts = (_SHIRT_POLYGON * (size / 200)).astype(np.int32)
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    img[mask > 0] = color_bgr
    return img, mask


def make_striped_shirt(color_bgr=BLUE, stripe_bgr=(240, 240, 240),
                       bg_bgr=BACKGROUND, size=200, period=24, stripe_width=8):
    """Horizontal stripes: ``stripe_width`` rows of ``stripe_bgr`` every ``period`` rows."""
    img, mask = make_shirt(color_bgr, bg_bgr, size)
    rows = (np.arange(size) % period) < stripe_width
    stripes = np.zeros_like(mask, dtype=bool)
    stripes[rows] = True
    img[stripes & (mask > 0)] = stripe_bgr
    return img, mask


def make_two_tone_shirt(top_bgr, bottom_bgr, bg_bgr=BACKGROUND, size=200, split=0.55):
    """Upper part in ``top_bgr``, lower part in ``bottom_bgr``."""
    img, mask = make_shirt(top_bgr, bg_bgr, size)
    lower = np.zeros_like(mask, dtype=bool)
    lower[int(size * split):] = True
    img[lower & (mask > 0)] = bottom_bgr
    return img, mask


def add_fabric_noise(image_bgr: np.ndarray, sigma: float = 3.0, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sigma, image_bgr.shape)
    return np.clip(image_bgr.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def synthetic_garments(size: int = 240, noise_sigma: float = 0.0,
                       seed: int = 42) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The standard synthetic set: six solid colors, two striped, two two-tone.

    Returns ``{item_id: (image_bgr, true_mask)}`` in a fixed order. The result
    is deterministic for a given ``seed``.
    """
    items: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, bgr in SOLID_COLORS.items():
        items[f"solid_{name}"] = make_shirt(bgr, BACKGROUND, size)
    items["striped_blue"] = make_striped_shirt(BLUE, (240, 240, 240), size=size)
    items["striped_black"] = make_striped_shirt(SOLID_COLORS["black"], (240, 240, 240),
                                                size=size)
    items["two_tone_red_navy"] = make_two_tone_shirt(SOLID_COLORS["red"],
                                                     SOLID_COLORS["navy"], size=size)
    items["two_tone_beige_green"] = make_two_tone_shirt(SOLID_COLORS["beige"],
                                                        SOLID_COLORS["green"], size=size)
    if noise_sigma > 0:
        items = {key: (add_fabric_noise(img, noise_sigma, seed + i), mask)
                 for i, (key, (img, mask)) in enumerate(items.items())}
    return items
