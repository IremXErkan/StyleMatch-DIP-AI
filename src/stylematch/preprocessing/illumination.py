"""Illumination and color-cast correction.

Color constancy (white balance):
    * ``gray_world``       assumes the average scene color is gray
    * ``white_patch``      assumes the brightest pixels are white (percentile based)
    * ``shades_of_gray``   Minkowski p-norm generalisation of the two above

Intensity / contrast:
    * ``gamma_correction`` power-law intensity transformation (lookup table)
    * ``clahe_lab``        CLAHE on the L channel of LAB so hue is untouched
    * ``multi_scale_retinex`` removes slowly varying illumination

All functions take and return ``uint8`` BGR images. An optional ``mask``
restricts the statistics to garment pixels, which keeps a large colored
background from biasing the white balance.
"""

from __future__ import annotations

import cv2
import numpy as np


def _pixels(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    px = image.reshape(-1, 3).astype(np.float64)
    if mask is not None:
        px = px[mask.reshape(-1) > 0]
    return px if len(px) else image.reshape(-1, 3).astype(np.float64)


def _scale_channels(image: np.ndarray, gains: np.ndarray) -> np.ndarray:
    out = image.astype(np.float32) * gains.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def shades_of_gray(image_bgr: np.ndarray, p: float = 6.0,
                   mask: np.ndarray | None = None) -> np.ndarray:
    """Shades of Gray color constancy (Finlayson & Trezzi, 2004).

    p = 1 is Gray World, p -> infinity approaches White Patch.
    """
    px = _pixels(image_bgr, mask)
    illum = np.power(np.mean(np.power(px, p), axis=0), 1.0 / p)
    illum = np.maximum(illum, 1e-6)
    gains = illum.mean() / illum
    return _scale_channels(image_bgr, gains)


def gray_world(image_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Gray World white balance: scale channels so their means are equal."""
    return shades_of_gray(image_bgr, p=1.0, mask=mask)


def white_patch(image_bgr: np.ndarray, percentile: float = 99.0,
                mask: np.ndarray | None = None) -> np.ndarray:
    """White Patch (max-RGB) white balance using a robust percentile."""
    px = _pixels(image_bgr, mask)
    ref = np.maximum(np.percentile(px, percentile, axis=0), 1e-6)
    gains = 255.0 / ref
    return _scale_channels(image_bgr, gains)


def gamma_correction(image_bgr: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Power-law transformation s = 255 * (r / 255) ** gamma."""
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)
    return cv2.LUT(image_bgr, lut)


def auto_gamma(image_bgr: np.ndarray, target_mean: float = 0.5,
               mask: np.ndarray | None = None) -> np.ndarray:
    """Choose gamma so the mean luminance moves toward ``target_mean``."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    vals = gray[mask > 0] if mask is not None and (mask > 0).any() else gray
    mean = float(np.clip(vals.mean() / 255.0, 1e-3, 0.999))
    gamma = np.log(target_mean) / np.log(mean)
    return gamma_correction(image_bgr, float(np.clip(gamma, 0.3, 3.0)))


def clahe_lab(image_bgr: np.ndarray, clip_limit: float = 2.0,
              tile_grid: int = 8) -> np.ndarray:
    """Apply CLAHE to the lightness channel only, leaving a and b unchanged."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


def multi_scale_retinex(image_bgr: np.ndarray,
                        sigmas: tuple[float, ...] = (15, 80, 250)) -> np.ndarray:
    """Multi-Scale Retinex on the V channel of HSV (keeps hue and saturation)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32) + 1.0
    log_v = np.log(v)
    msr = np.zeros_like(v)
    for s in sigmas:
        msr += log_v - np.log(cv2.GaussianBlur(v, (0, 0), s) + 1.0)
    msr /= len(sigmas)
    msr = cv2.normalize(msr, None, 0, 255, cv2.NORM_MINMAX)
    hsv[:, :, 2] = msr.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


WHITE_BALANCE = {
    "none": lambda img, mask=None: img,
    "gray_world": gray_world,
    "white_patch": white_patch,
    "shades_of_gray": shades_of_gray,
}


def correct_illumination(image_bgr: np.ndarray, mask: np.ndarray | None = None,
                         white_balance: str = "shades_of_gray",
                         use_clahe: bool = True, use_gamma: bool = True) -> np.ndarray:
    """Default correction pipeline: white balance, exposure (gamma), CLAHE.

    The white balance uses garment pixels (``mask``), but the exposure gamma is
    estimated on the whole image. Normalising exposure on the garment alone
    would push every garment toward mid-gray, so black clothes would turn gray
    and white clothes would darken.
    """
    if white_balance not in WHITE_BALANCE:
        raise ValueError(f"Unknown white balance '{white_balance}', "
                         f"choose from {list(WHITE_BALANCE)}")
    out = WHITE_BALANCE[white_balance](image_bgr, mask=mask)
    if use_gamma:
        out = auto_gamma(out, mask=None)
    if use_clahe:
        out = clahe_lab(out)
    return out
