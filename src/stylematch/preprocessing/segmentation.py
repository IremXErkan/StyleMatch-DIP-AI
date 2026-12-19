"""Background segmentation for clothing images.

Three methods are provided so they can be compared in the experiments:

* ``otsu_segment``    classical: distance from the estimated background color
                      in LAB space, thresholded with Otsu's method
* ``grabcut_segment`` classical: graph-cut segmentation (GrabCut)
* ``rembg_segment``   deep learning: U^2-Net through the ``rembg`` package

All methods return a binary ``uint8`` mask (255 = garment, 0 = background)
with the same height and width as the input BGR image.
"""

from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Morphological post-processing
# ---------------------------------------------------------------------------

def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes inside the foreground using a flood fill from the border."""
    h, w = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected foreground component."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def refine_mask(mask: np.ndarray, kernel_size: int = 5,
                keep_largest: bool = True) -> np.ndarray:
    """Clean a raw binary mask with morphological operations.

    Opening removes small noise blobs, closing bridges small gaps along the
    garment edge, then holes are filled and (optionally) only the largest
    component is kept.
    """
    mask = (mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    if keep_largest:
        mask = largest_component(mask)
    return fill_holes(mask)


# ---------------------------------------------------------------------------
# Segmentation methods
# ---------------------------------------------------------------------------

def estimate_background_lab(image_bgr: np.ndarray, border: int = 10) -> np.ndarray:
    """Estimate the background color as the median LAB value of the border."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(1, min(border, min(lab.shape[:2]) // 4))
    strips = [lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
              lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)]
    return np.median(np.concatenate(strips), axis=0)


def otsu_segment(image_bgr: np.ndarray, blur_ksize: int = 5,
                 refine: bool = True) -> np.ndarray:
    """Segment the garment by thresholding its color distance to the background.

    Works on light and dark backgrounds because it thresholds the LAB
    distance to the border color instead of raw intensity.
    """
    blurred = cv2.GaussianBlur(image_bgr, (blur_ksize, blur_ksize), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = estimate_background_lab(blurred)
    dist = np.linalg.norm(lab - bg, axis=2)
    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return refine_mask(mask) if refine else mask


def grabcut_segment(image_bgr: np.ndarray, margin: float = 0.05,
                    iterations: int = 5, refine: bool = True) -> np.ndarray:
    """Segment with GrabCut, initialised with a rectangle inside the border.

    ``margin`` is the fraction of width/height treated as sure background.
    """
    h, w = image_bgr.shape[:2]
    mx, my = max(1, int(w * margin)), max(1, int(h * margin))
    rect = (mx, my, w - 2 * mx, h - 2 * my)
    gc_mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, gc_mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0)
    mask = mask.astype(np.uint8)
    return refine_mask(mask) if refine else mask


def remove_thin_top(mask: np.ndarray, top_fraction: float = 0.3,
                    width_fraction: float = 0.08) -> np.ndarray:
    """Remove thin structures (a hanger's hook and bar) from the top of a mask.

    A morphological opening with a disc of ``width_fraction`` of the mask's
    width deletes everything thinner than the disc; it is applied only to the
    top ``top_fraction`` of the mask's height, where the hanger is, so thin
    parts lower down (a sleeve hem, fringes) are left alone. Shoulder straps
    wider than the disc survive; very thin straps are lost as well.

    Run it on the raw mask, before ``refine_mask``: once the hanger's arms are
    in the mask, hole filling closes the triangle between them and the
    neckline, and that triangle (background) is no longer thin.
    """
    mask = (mask > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask
    y0, y1 = ys.min(), ys.max() + 1
    size = int(round(width_fraction * (xs.max() + 1 - xs.min())))
    if size < 3:
        return mask
    size += 1 - size % 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    top = y0 + int(round(top_fraction * (y1 - y0)))
    out = mask.copy()
    out[:top] = opened[:top]
    return largest_component(out)


def grabcut_garment(image_bgr: np.ndarray, sure_background: np.ndarray | None = None,
                    margin: float = 0.05, iterations: int = 5, refine: bool = True,
                    remove_hanger: bool = True) -> np.ndarray:
    """GrabCut for real garment photos (used by the app).

    Differences from ``grabcut_segment``:

    * ``sure_background`` (e.g. a white sheet found beforehand) is fixed as
      background, so GrabCut can not join it to the garment;
    * the garment may reach the image border. The border strip of the
      rectangle initialisation is sure background, which cuts off a sleeve
      that touches the border and, worse, teaches the background model the
      garment's color. A second pass starts from the first result with
      every label only *probable* (the border strip probable background), so
      garment-colored pixels at the border can join the garment. The second
      pass starts from color models that saw the first result, not the whole
      rectangle, so the background does not leak in;
    * thin structures at the top (a hanger) are removed (``remove_thin_top``).
    """
    h, w = image_bgr.shape[:2]
    mx, my = max(1, int(w * margin)), max(1, int(h * margin))
    fixed_bg = np.zeros((h, w), bool) if sure_background is None else sure_background > 0

    gc_mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc_mask[my:h - my, mx:w - mx] = cv2.GC_PR_FGD
    gc_mask[fixed_bg] = cv2.GC_BGD
    if not (gc_mask == cv2.GC_PR_FGD).any():
        return np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, gc_mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    first = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)

    if first.any() and (~first & ~fixed_bg).any():
        gc_mask = np.where(first, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        gc_mask[fixed_bg] = cv2.GC_BGD
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(image_bgr, gc_mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)

    mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0)
    mask = mask.astype(np.uint8)
    if remove_hanger:
        mask = remove_thin_top(mask)
    return refine_mask(mask) if refine else mask


def rembg_segment(image_bgr: np.ndarray, refine: bool = True, session=None) -> np.ndarray:
    """Segment with a background-removal model from ``rembg`` (downloads weights once).

    ``session`` is a model session from ``rembg.new_session(name)``, e.g.
    ``new_session("u2net")`` for U^2-Net; reuse it over many images so the model
    is loaded only once. Without it rembg picks its default model (in
    rembg 2.0.92 that is "bria-rmbg", not U^2-Net) and loads it on every call.
    """
    try:
        from rembg import remove
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("rembg is not installed: pip install rembg") from exc
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgba = remove(rgb) if session is None else remove(rgb, session=session)
    alpha = np.asarray(rgba)[:, :, 3]
    mask = np.where(alpha > 127, 255, 0).astype(np.uint8)
    return refine_mask(mask) if refine else mask


METHODS = {
    "otsu": otsu_segment,
    "grabcut": grabcut_segment,
    "rembg": rembg_segment,
}


def segment(image_bgr: np.ndarray, method: str = "grabcut", **kwargs) -> np.ndarray:
    """Run one of the segmentation methods by name."""
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}', choose from {list(METHODS)}")
    return METHODS[method](image_bgr, **kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def apply_mask(image_bgr: np.ndarray, mask: np.ndarray,
               background: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """Replace background pixels with a constant color."""
    out = np.full_like(image_bgr, background, dtype=np.uint8)
    keep = mask > 0
    out[keep] = image_bgr[keep]
    return out


def mask_iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """Intersection over union between two binary masks."""
    p, t = pred > 0, truth > 0
    union = np.logical_or(p, t).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(p, t).sum() / union)
