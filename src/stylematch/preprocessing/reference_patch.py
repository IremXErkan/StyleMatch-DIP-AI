"""White balance from a reference patch: a sheet of white paper in the frame.

Gray-world style methods have to *guess* the illuminant from scene statistics
and fail when the scene is not neutral on average (a red shirt, a wooden floor).
A known white object removes the guess: whatever color the paper has in the
photo is the color of the light, so per-channel gains that make the paper
white undo the color cast, and (partly) the exposure.

Detection is classical DIP, no learning:

1. candidate pixels: bright (LAB lightness above an adaptive threshold) and
   weakly saturated (HSV saturation), outside the (dilated) garment mask;
2. morphological opening and closing to clean the binary map;
3. external contours, polygon approximation (Douglas-Peucker) and shape tests:
   4-6 corners, convex, rectangular (area / minimum-area rectangle), A4-like
   aspect ratio, plausible area, and clearly brighter than a ring around it.
   A sheet photographed at an angle is a trapezoid, not a rectangle, and fails
   the rectangularity test; it is accepted by a second, quadrilateral test
   instead (see ``_perspective_quad``).

The lightness threshold is tried at several percentiles of the non-garment
pixels, from strict to loose, so the paper is found on dark and on light
backgrounds and under dim or bright light. It is tried on the lightness itself
and on a shading-flattened lightness (lightness divided by a heavy Gaussian
blur of itself), because under a shadow gradient one part of the paper can be
darker than another part of the background. Among the valid shapes the
brightest is kept (the largest if several are about equally bright).

An overexposed sheet is still detected (so it can be shown) but marked as
not usable: once all three channels clip, the photo no longer records the
color of the light on the paper. A pixel counts as clipped when every channel
is at least ``CLIP_LEVEL`` (250); the sheet is overexposed when more than
``MAX_CLIPPED_SHARE`` (20%) of its interior pixels are clipped.

Why all channels and 20%: on the synthetic scenes (40 garments x 4
backgrounds, added noise sigma 0/3/8), "any channel >= 250" marks the sheet
as clipped in 94-100% of its pixels under every color cast (the red channel
under a warm lamp, blue under cool shade), where the sheet works best. With
"all channels", conditions that are not overexposed reach at most 6.8%
(bright gamma, sigma 8), while the x1.8 camera-like gain gives 39-99.5%.
20% sits between the two with a margin on both sides.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


def srgb_from_lightness(l_star: float) -> float:
    """8-bit sRGB value of a neutral gray with CIELAB lightness ``l_star``."""
    y = ((l_star + 16) / 116) ** 3 if l_star > 8 else l_star / 903.3
    v = 12.92 * y if y <= 0.0031308 else 1.055 * y ** (1 / 2.4) - 0.055
    return float(255 * v)


PAPER_TARGET_L = 95.0                           # white paper, slightly below pure white
PAPER_TARGET = srgb_from_lightness(PAPER_TARGET_L)
CLIP_LEVEL = 250                                # a channel this bright may be clipped
MAX_CLIPPED_SHARE = 0.20                        # above this the sheet is overexposed


@dataclass
class ReferencePatch:
    mask: np.ndarray                    # uint8, 255 inside the detected sheet
    corners: np.ndarray                 # (n, 2) int polygon, n in 4..6
    color_bgr: tuple[float, float, float]   # robust (median) color of the interior
    area_ratio: float                   # share of the image
    rectangularity: float               # contour area / minimum-area rectangle
    clipped_share: float = 0.0          # interior pixels with every channel >= CLIP_LEVEL

    @property
    def status(self) -> str:
        """``"ok"`` or ``"overexposed"`` (too clipped to measure the light)."""
        return "overexposed" if self.clipped_share > MAX_CLIPPED_SHARE else "ok"

    @property
    def usable(self) -> bool:
        return self.status == "ok"


def _odd(n: float) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def detect_reference_patch(image_bgr: np.ndarray, garment_mask: np.ndarray | None = None,
                           *, min_area: float = 0.01, max_area: float = 0.30,
                           max_saturation: int = 120, min_rectangularity: float = 0.85,
                           max_aspect: float = 2.5, min_contrast: float = 8.0,
                           perspective: bool = True,
                           ) -> ReferencePatch | None:
    """Find a white, rectangular sheet outside the garment. ``None`` if absent.

    With ``perspective`` a sheet that is not rectangular in the photo because
    of the camera angle is also accepted when it is a clean quadrilateral.
    """
    h, w = image_bgr.shape[:2]
    short = min(h, w)
    lightness = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    saturation = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]

    allowed = np.ones((h, w), bool)
    if garment_mask is not None and (garment_mask > 0).any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(0.02 * short),) * 2)
        allowed = cv2.dilate((garment_mask > 0).astype(np.uint8), k) == 0
    if allowed.sum() < min_area * h * w:
        return None

    # Shading-flattened lightness: divide out slowly varying illumination.
    # Normalized (masked) convolution ignores garment pixels, so a dark garment
    # does not make the background next to it look bright. The blur runs on a
    # 64 px thumbnail: shading varies slowly and a full-size Gaussian with this
    # sigma would be slow.
    lf = lightness.astype(np.float32)
    weight = allowed.astype(np.float32)
    scale = 64.0 / short
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    num = cv2.GaussianBlur(cv2.resize(lf * weight, size, interpolation=cv2.INTER_AREA),
                           (0, 0), 16.0)
    den = cv2.GaussianBlur(cv2.resize(weight, size, interpolation=cv2.INTER_AREA),
                           (0, 0), 16.0)
    shading = cv2.resize(num / np.maximum(den, 1e-3), (w, h),
                         interpolation=cv2.INTER_LINEAR)
    flat = np.clip(lf / np.maximum(shading, 1.0) * 128.0, 0, 255).astype(np.uint8)

    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(0.01 * short),) * 2)
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(0.02 * short),) * 2)
    ring_k = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(0.04 * short),) * 2)
    base = (saturation <= max_saturation) & allowed & (lightness >= 80)
    candidates = []
    for level_map in (lightness, flat):
        values = level_map[allowed]
        tried = set()
        for q in (99, 97, 95, 92, 88, 84, 80, 75, 70, 60, 50):
            t = float(np.percentile(values, q))
            if t in tried:
                continue
            tried.add(t)
            binary = ((level_map >= t) & base).astype(np.uint8) * 255
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                found = _check_shape(contour, h, w, min_area, max_area,
                                     min_rectangularity, max_aspect, perspective)
                if found is None:
                    continue
                approx, rectangularity, ratio = found
                patch = np.zeros((h, w), np.uint8)
                cv2.drawContours(patch, [contour], -1, 255, thickness=cv2.FILLED)
                ring = (cv2.dilate(patch, ring_k) > 0) & (patch == 0) & allowed
                inside = float(flat[patch > 0].mean())
                contrast = float(lightness[patch > 0].mean()) - (
                    float(lightness[ring].mean()) if ring.any() else 0.0)
                if contrast < min_contrast:
                    continue
                area = float(ratio * h * w)
                candidates.append((inside, area, patch, approx.reshape(-1, 2),
                                   rectangularity, ratio))
    if not candidates:
        return None

    brightest = max(c[0] for c in candidates)   # in the shading-flattened lightness
    mean_l, _, patch, corners, rectangularity, ratio = max(
        (c for c in candidates if c[0] >= brightest - 8), key=lambda c: c[1])
    # Measure the color on the interior only: edges mix paper and background.
    erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(0.01 * short),) * 2)
    interior = cv2.erode(patch, erode_k)
    if not (interior > 0).any():
        interior = patch
    pixels = image_bgr[interior > 0]
    color = np.median(pixels.astype(np.float64), axis=0)
    clipped = float((pixels >= CLIP_LEVEL).all(axis=1).mean())
    return ReferencePatch(mask=patch, corners=corners,
                          color_bgr=tuple(float(c) for c in color),
                          area_ratio=float(ratio), rectangularity=float(rectangularity),
                          clipped_share=clipped)


# Quadrilateral test for sheets seen at an angle (see ``_perspective_quad``).
QUAD_MIN_SOLIDITY = 0.95        # contour area / convex hull area
QUAD_MAX_FILL_ERROR = 0.06      # |contour area / quadrilateral area - 1|
QUAD_ANGLE_RANGE = (50.0, 130.0)    # interior angles, degrees
QUAD_MAX_SIDE_RATIO = 2.0       # longer / shorter of two opposite sides


def _perspective_quad(contour, approx, h, w, max_aspect) -> bool:
    """A rectangle seen at an angle: a clean, convex quadrilateral inside the frame.

    Under perspective a sheet becomes a general convex quadrilateral, so the
    minimum-area-rectangle test fails (a trapezoid fills only part of its
    bounding rectangle; the tilted sheet in ``blazer_aci`` reaches 0.81).
    Instead the contour must be almost exactly its 4-corner polygon: solid
    (no notches), filling the polygon, with no very sharp or very flat
    corners and opposite sides of comparable length. White objects that are
    not sheets fail this: folds of a blanket or a radiator are not straight-
    edged polygons, and a shape cut by the image border is rejected because
    only part of the object is visible.
    """
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return False
    x, y, bw, bh = cv2.boundingRect(contour)
    if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
        return False
    area = cv2.contourArea(contour)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    quad_area = cv2.contourArea(approx)
    if hull_area <= 0 or quad_area <= 0:
        return False
    if area / hull_area < QUAD_MIN_SOLIDITY or abs(area / quad_area - 1) > QUAD_MAX_FILL_ERROR:
        return False
    pts = approx.reshape(4, 2).astype(np.float64)
    sides = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    if sides.min() < 1:
        return False
    for i in range(4):
        a, b = pts[i - 1] - pts[i], pts[(i + 1) % 4] - pts[i]
        cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        if not QUAD_ANGLE_RANGE[0] <= angle <= QUAD_ANGLE_RANGE[1]:
            return False
    pair1, pair2 = sides[[0, 2]], sides[[1, 3]]
    if pair1.max() / pair1.min() > QUAD_MAX_SIDE_RATIO or \
            pair2.max() / pair2.min() > QUAD_MAX_SIDE_RATIO:
        return False
    long_side, short_side = max(pair1.mean(), pair2.mean()), min(pair1.mean(), pair2.mean())
    return long_side / short_side <= max_aspect


def _check_shape(contour, h, w, min_area, max_area, min_rectangularity, max_aspect,
                 perspective=True):
    """Return ``(polygon, rectangularity, area_ratio)`` if it looks like a sheet."""
    area = cv2.contourArea(contour)
    ratio = area / (h * w)
    if not min_area <= ratio <= max_area:
        return None
    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
    if min(rw, rh) < 1:
        return None
    rectangularity = area / (rw * rh)
    aspect = max(rw, rh) / min(rw, rh)
    approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
    if (4 <= len(approx) <= 6 and cv2.isContourConvex(approx)
            and rectangularity >= min_rectangularity and aspect <= max_aspect):
        return approx, rectangularity, ratio
    if perspective and _perspective_quad(contour, approx, h, w, max_aspect):
        return approx, rectangularity, ratio
    return None


def reference_patch_gains(patch: ReferencePatch, target: float = PAPER_TARGET) -> np.ndarray:
    """Per-channel (BGR) gains that map the patch color to neutral ``target``."""
    color = np.maximum(np.array(patch.color_bgr, dtype=np.float64), 1.0)
    return np.clip(target / color, 0.25, 4.0)


def reference_patch_balance(image_bgr: np.ndarray, garment_mask: np.ndarray | None = None,
                            target: float = PAPER_TARGET,
                            patch: ReferencePatch | None = None,
                            ) -> tuple[np.ndarray, ReferencePatch | None]:
    """White-balance with the detected paper; returns ``(image, patch or None)``.

    Without a detectable sheet, or with an overexposed one (``patch.usable``
    is False), the image is returned unchanged (no white balance) and the
    fallback is logged. An overexposed patch is still returned so callers can
    show it. A ``patch`` found earlier on the same image is used as is
    instead of detecting the sheet again.
    """
    if patch is None:
        patch = detect_reference_patch(image_bgr, garment_mask)
    if patch is None:
        log.info("No reference patch found; skipping white balance")
        return image_bgr.copy(), None
    if not patch.usable:
        log.info("Reference patch overexposed (%.0f%% clipped); skipping white balance",
                 100 * patch.clipped_share)
        return image_bgr.copy(), patch
    gains = reference_patch_gains(patch, target).astype(np.float32)
    out = np.clip(image_bgr.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return out, patch
