"""Color analysis: dominant colors, color names, histograms and ΔE.

Dominant colors are found with K-means in CIELAB, which is approximately
perceptually uniform, so cluster distances match perceived color differences.
Color names are assigned from HSV, where hue, saturation and value separate
"which color" from "how vivid" and "how bright".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000


@dataclass
class DominantColor:
    bgr: tuple[int, int, int]
    lab: tuple[float, float, float]   # CIELAB, L in [0, 100]
    ratio: float                      # share of garment pixels
    name: str

    @property
    def hex(self) -> str:
        b, g, r = self.bgr
        return f"#{r:02x}{g:02x}{b:02x}"


# Hue ranges in OpenCV units (0-179), upper bound exclusive.
_HUE_NAMES = [
    (0, 8, "red"), (8, 20, "orange"), (20, 33, "yellow"), (33, 78, "green"),
    (78, 100, "cyan"), (100, 130, "blue"), (130, 150, "purple"),
    (150, 170, "pink"), (170, 180, "red"),
]


# Dark colors (value below 50) with a clear hue. Hue ranges as above.
_DARK_HUE_NAMES = [
    (0, 25, "dark brown"), (25, 33, "olive"), (33, 78, "dark green"),
    (78, 100, "dark teal"), (100, 130, "navy"), (130, 150, "dark purple"),
    (150, 170, "plum"), (170, 180, "dark brown"),
]
DARK_MIN_VALUE = 20         # below this a color is black whatever its hue
DARK_MIN_SATURATION = 45    # dark colors need this much saturation to keep a hue


def _dark_name(h: int, s: int, v: int) -> str:
    """Name of a dark color (value < 50): black unless the hue is clear.

    HSV saturation is (max - min) / max, so for dark pixels a few levels of
    noise or color cast already give a large value. A dark pixel keeps its
    hue only when it is not almost black (value >= ``DARK_MIN_VALUE``) and is
    clearly saturated (>= ``DARK_MIN_SATURATION``): dark brown #2e2625
    (s 50), dark denim #131b24 (s 120) and dark navy #0e141d (s 132) are
    named, a neutral black #191919 (s 0) or a black stripe #06070a (v 10) is
    not. Dark reds are called dark brown, except strongly saturated ones.
    """
    if v < DARK_MIN_VALUE or s < DARK_MIN_SATURATION:
        return "black"
    if (h < 8 or h >= 170) and s >= 150:
        return "dark red"
    for lo, hi, name in _DARK_HUE_NAMES:
        if lo <= h < hi:
            return name
    return "black"


# Light colors (value above 200) with little saturation. Warm hues (orange to
# yellow, 8-33) are handled separately: off-white there is cream, not a pastel.
_LIGHT_HUE_NAMES = [
    (0, 8, "light pink"), (33, 78, "light green"), (78, 130, "light blue"),
    (130, 150, "lavender"), (150, 180, "light pink"),
]
LIGHT_MIN_VALUE = 200       # above this a weakly saturated color is light, not gray
WHITE_MAX_SATURATION = 15   # below this a light color is white whatever its hue
LIGHT_MAX_SATURATION = 90   # pastel range: saturation from 15 (cool hues 20) to here


def _light_name(h: int, s: int) -> str | None:
    """Name of a light color (value > 200), or ``None`` to use the normal rules.

    Pastels have a clear hue but low HSV saturation: the light blue blazer
    #d6f0fd has saturation 39, the old white threshold was 40. White paper
    and white fabric stay below 15 even under a small color cast. Warm
    off-whites (hue 8-33, saturation below 40) are cream, e.g. the cream
    stripes #f0ebd9 (saturation 24); stronger warm tones keep the beige,
    orange and yellow rules. Cool and pink hues need saturation 20 to be
    called a pastel ("light blue", "light pink", "light green", "lavender").
    """
    if s < WHITE_MAX_SATURATION:
        return "white"
    if 8 <= h < 33:
        return "cream" if s < 40 else None
    if s >= LIGHT_MAX_SATURATION:
        return None
    if s < 20:
        return "white"
    for lo, hi, name in _LIGHT_HUE_NAMES:
        if lo <= h < hi:
            return name
    return None


def name_color(bgr: tuple[int, int, int]) -> str:
    """Map a BGR color to a simple color name using HSV thresholds."""
    pixel = np.uint8([[list(bgr)]])
    h, s, v = (int(x) for x in cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0])
    if v < 50:
        return _dark_name(h, s, v)
    if v > LIGHT_MIN_VALUE:
        light = _light_name(h, s)
        if light is not None:
            return light
    if s < 40:
        if v > 200:
            return "white"
        return "gray"
    # Low-saturation warm tones read as beige, dark orange reads as brown.
    if 8 <= h < 25 and s < 110 and v > 150:
        return "beige"
    if 5 <= h < 25 and v < 150:
        return "brown"
    if 100 <= h < 130 and v < 110:
        return "navy"
    for lo, hi, name in _HUE_NAMES:
        if lo <= h < hi:
            return name
    return "red"


def _lab_to_cielab(lab_cv: np.ndarray) -> np.ndarray:
    """Convert OpenCV 8-bit LAB to standard CIELAB (L 0-100, a/b centred at 0)."""
    lab = lab_cv.astype(np.float64)
    return np.stack([lab[..., 0] * 100.0 / 255.0, lab[..., 1] - 128.0,
                     lab[..., 2] - 128.0], axis=-1)


def dominant_colors(image_bgr: np.ndarray, mask: np.ndarray | None = None,
                    k: int = 4, min_ratio: float = 0.05, max_pixels: int = 20000,
                    seed: int = 42) -> list[DominantColor]:
    """Find the ``k`` dominant colors of the garment with K-means in LAB.

    Clusters covering less than ``min_ratio`` of the pixels are dropped.
    Results are sorted by ratio, largest first.
    """
    lab_cv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    px_lab = lab_cv.reshape(-1, 3)
    if mask is not None:
        px_lab = px_lab[mask.reshape(-1) > 0]
    if len(px_lab) == 0:
        return []
    rng = np.random.default_rng(seed)
    if len(px_lab) > max_pixels:
        px_lab = px_lab[rng.choice(len(px_lab), max_pixels, replace=False)]
    k = min(k, len(np.unique(px_lab, axis=0)))

    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, centers = cv2.kmeans(px_lab.astype(np.float32), k, None, criteria,
                                    5, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)

    results = []
    for idx in np.argsort(-counts):
        ratio = counts[idx] / counts.sum()
        if ratio < min_ratio:
            continue
        center_lab = np.clip(centers[idx], 0, 255).astype(np.uint8).reshape(1, 1, 3)
        bgr = tuple(int(x) for x in cv2.cvtColor(center_lab, cv2.COLOR_LAB2BGR)[0, 0])
        cielab = tuple(float(x) for x in _lab_to_cielab(center_lab)[0, 0])
        results.append(DominantColor(bgr=bgr, lab=cielab, ratio=float(ratio),
                                     name=name_color(bgr)))
    return results


def hsv_histogram(image_bgr: np.ndarray, mask: np.ndarray | None = None,
                  bins: tuple[int, int] = (18, 8)) -> np.ndarray:
    """Normalised 2D hue-saturation histogram, flattened (feature vector)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, list(bins), [0, 180, 0, 256])
    total = hist.sum()
    return (hist / total).ravel() if total > 0 else hist.ravel()


def delta_e(lab1: tuple[float, float, float], lab2: tuple[float, float, float]) -> float:
    """CIEDE2000 color difference between two CIELAB colors."""
    return float(deltaE_ciede2000(np.array(lab1, dtype=np.float64),
                                  np.array(lab2, dtype=np.float64)))


def color_consistency(colors_per_condition: list[list[DominantColor]]) -> float:
    """Mean pairwise ΔE00 of the main dominant color across conditions.

    Used to measure how stable the detected garment color is when the same
    garment is photographed under different lighting. Lower is better.
    """
    mains = [c[0].lab for c in colors_per_condition if c]
    if len(mains) < 2:
        return 0.0
    diffs = [delta_e(mains[i], mains[j])
             for i in range(len(mains)) for j in range(i + 1, len(mains))]
    return float(np.mean(diffs))
