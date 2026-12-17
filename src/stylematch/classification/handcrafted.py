"""Handcrafted features for the classical classifiers (SVM, Random Forest).

``handcrafted_features(image_bgr, mask)`` returns one fixed-length vector:

* texture: LBP, GLCM, Gabor and FFT (``stylematch.analysis.texture``), inside the mask
* shape:   HOG of the garment's bounding-box crop (gray, resized to ``HOG_SIZE``)
           and the log aspect ratio of that box (pants are tall, shorts are wide)

The same vector is used for the category and the pattern classifier, so the
comparison with the CNN (which sees the same crop) is like for like.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog

from stylematch.analysis.texture import FEATURE_LENGTH as TEXTURE_LENGTH
from stylematch.analysis.texture import feature_names as texture_names
from stylematch.analysis.texture import texture_features

HOG_SIZE = 64            # crop resized to 64 x 64 pixels
HOG_CELL = 16            # 4 x 4 cells
HOG_BLOCK = 2            # 3 x 3 blocks of 2 x 2 cells
HOG_ORIENTATIONS = 9
HOG_LENGTH = ((HOG_SIZE // HOG_CELL) - HOG_BLOCK + 1) ** 2 * HOG_BLOCK ** 2 * HOG_ORIENTATIONS
FEATURE_LENGTH = TEXTURE_LENGTH + HOG_LENGTH + 1


def feature_names() -> list[str]:
    return (list(texture_names()) + [f"hog_{i}" for i in range(HOG_LENGTH)]
            + ["log_aspect_ratio"])


def _box(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def shape_features(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """HOG of the garment box (background set to the mean gray) + log aspect ratio."""
    x0, y0, x1, y1 = _box(mask)
    gray = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = mask[y0:y1, x0:x1] > 0
    if m.any() and not m.all():
        gray[~m] = gray[m].mean()
    gray = cv2.resize(gray, (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_AREA)
    h = hog(gray, orientations=HOG_ORIENTATIONS, pixels_per_cell=(HOG_CELL, HOG_CELL),
            cells_per_block=(HOG_BLOCK, HOG_BLOCK), block_norm="L2-Hys")
    aspect = np.log((y1 - y0) / max(1, x1 - x0))
    return np.concatenate([h, [aspect]]).astype(np.float32)


def handcrafted_features(image_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Texture + shape vector of length ``FEATURE_LENGTH``.

    Without a mask the whole image is treated as the garment (the Fashionpedia
    crops are tight boxes around one garment).
    """
    if mask is None:
        mask = np.full(image_bgr.shape[:2], 255, np.uint8)
    texture = texture_features(image_bgr, mask).vector
    return np.concatenate([texture, shape_features(image_bgr, mask)]).astype(np.float32)
