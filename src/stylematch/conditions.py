"""Synthetic lighting and background degradations for controlled experiments.

These let us measure robustness on public datasets in addition to our own
photos taken under real lighting conditions.
"""

from __future__ import annotations

import cv2
import numpy as np

# Approximate BGR gains for common light sources (relative to daylight).
COLOR_CASTS = {
    "daylight": (1.00, 1.00, 1.00),
    "warm": (0.70, 0.88, 1.10),         # tungsten bulb, yellow/orange cast
    "fluorescent": (1.05, 1.05, 0.85),  # cool, slightly green-blue cast
    "cool": (1.15, 1.00, 0.80),         # overcast shade, blue cast
}


def apply_color_cast(image_bgr: np.ndarray, cast: str = "warm") -> np.ndarray:
    gains = np.array(COLOR_CASTS[cast], dtype=np.float32)
    return np.clip(image_bgr.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def change_exposure(image_bgr: np.ndarray, gamma: float = 1.8) -> np.ndarray:
    """gamma > 1 darkens (dim light), gamma < 1 brightens (overexposure)."""
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)
    return cv2.LUT(image_bgr, lut)


def add_shadow(image_bgr: np.ndarray, strength: float = 0.5,
               seed: int = 0) -> np.ndarray:
    """Darken the image with a soft linear gradient in a random direction."""
    h, w = image_bgr.shape[:2]
    angle = np.random.default_rng(seed).uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx - w / 2) * np.cos(angle) + (yy - h / 2) * np.sin(angle)
    proj = (proj - proj.min()) / max(float(np.ptp(proj)), 1e-6)
    factor = 1.0 - strength * proj
    return np.clip(image_bgr * factor[..., None], 0, 255).astype(np.uint8)


def add_noise(image_bgr: np.ndarray, sigma: float = 8.0, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sigma, image_bgr.shape)
    return np.clip(image_bgr + noise, 0, 255).astype(np.uint8)


def replace_background(image_bgr: np.ndarray, mask: np.ndarray,
                       background_bgr: np.ndarray) -> np.ndarray:
    """Paste the garment (mask > 0) onto a new background image."""
    bg = cv2.resize(background_bgr, (image_bgr.shape[1], image_bgr.shape[0]))
    out = bg.copy()
    out[mask > 0] = image_bgr[mask > 0]
    return out


def lighting_conditions(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Standard set of degraded versions used in the experiments."""
    return {
        "original": image_bgr,
        "warm": apply_color_cast(image_bgr, "warm"),
        "fluorescent": apply_color_cast(image_bgr, "fluorescent"),
        "cool": apply_color_cast(image_bgr, "cool"),
        "dim": change_exposure(image_bgr, 1.8),
        "bright": change_exposure(image_bgr, 0.6),
        "shadow": add_shadow(image_bgr, 0.5),
    }


# ---------------------------------------------------------------------------
# Camera-like exposure (multiplicative gain in linear RGB)
# ---------------------------------------------------------------------------

def srgb_to_linear(image_bgr: np.ndarray) -> np.ndarray:
    """8-bit sRGB to linear RGB in [0, 1] (float32), per channel."""
    v = image_bgr.astype(np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear RGB in [0, 1] back to 8-bit sRGB (values outside are clipped)."""
    v = np.clip(linear, 0.0, 1.0)
    s = np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)


def change_exposure_gain(image_bgr: np.ndarray, gain: float = 0.4) -> np.ndarray:
    """Exposure change as a camera sees it: scale linear RGB by ``gain`` and clip.

    Less light (``gain < 1``) or more light (``gain > 1``) multiplies the sensor
    signal; highlights that exceed the sensor range clip to white. This is more
    realistic than the power-law ``change_exposure``.
    """
    return linear_to_srgb(srgb_to_linear(image_bgr) * gain)


def all_lighting_conditions(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """``lighting_conditions`` plus camera-like exposure: ``dim_gain``, ``bright_gain``."""
    conditions = lighting_conditions(image_bgr)
    shadow = conditions.pop("shadow")
    conditions["dim_gain"] = change_exposure_gain(image_bgr, 0.4)
    conditions["bright_gain"] = change_exposure_gain(image_bgr, 1.8)
    conditions["shadow"] = shadow
    return conditions
