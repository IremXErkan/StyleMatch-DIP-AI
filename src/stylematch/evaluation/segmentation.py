"""Segmentation evaluation against reference masks (Fashionpedia).

* ``annotation_mask``   one Fashionpedia (COCO format) annotation -> binary mask;
                        polygons and run-length encodings (plain or compressed)
* ``crop_with_margin``  crop an image and its mask around a box, with a margin
* ``iou``               intersection over union
* ``boundary_f_score``  F-measure of the boundary pixels with a distance tolerance

Masks are ``uint8`` (255 = garment, 0 = background), like everywhere else.
"""

from __future__ import annotations

import cv2
import numpy as np

from stylematch.preprocessing.segmentation import mask_iou


# ---------------------------------------------------------------------------
# Reference masks
# ---------------------------------------------------------------------------

def decode_rle_counts(counts: str) -> list[int]:
    """Decode the compressed COCO run-length string into run lengths.

    Each run length is stored as 5-bit groups in characters offset by 48;
    bit 0x20 means "more groups follow", 0x10 in the last group is the sign.
    From the third run on, the value is a difference to the run two places back.
    """
    runs: list[int] = []
    p = 0
    while p < len(counts):
        x, k, more = 0, 0, True
        while more:
            c = ord(counts[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(runs) > 2:
            x += runs[-2]
        runs.append(x)
    return runs


def encode_rle_counts(runs: list[int]) -> str:
    """Inverse of ``decode_rle_counts`` (used by the tests)."""
    out = []
    for i, run in enumerate(runs):
        x = run - runs[i - 2] if i > 2 else run
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = not ((c & 0x10) == 0 and x == 0 or (c & 0x10) and x == -1)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return "".join(out)


def rle_to_mask(counts: list[int], height: int, width: int) -> np.ndarray:
    """Run lengths (alternating background, foreground; column-major) -> mask."""
    flat = np.zeros(height * width, np.uint8)
    pos, value = 0, 0
    for run in counts:
        if value:
            flat[pos:pos + run] = 255
        pos += run
        value ^= 1
    return flat.reshape((width, height)).T.copy()


def annotation_mask(segmentation, height: int, width: int) -> np.ndarray:
    """Binary mask of one annotation's ``segmentation`` field.

    A list is one or more polygons ``[x1, y1, x2, y2, ...]``; a dict is a
    run-length encoding whose ``counts`` is a list (plain) or a string
    (compressed).
    """
    if isinstance(segmentation, list):
        mask = np.zeros((height, width), np.uint8)
        polys = [np.round(np.asarray(p, np.float64).reshape(-1, 2)).astype(np.int32)
                 for p in segmentation if len(p) >= 6]
        if polys:
            cv2.fillPoly(mask, polys, 255)
        return mask
    if isinstance(segmentation, dict):
        h, w = segmentation.get("size", (height, width))
        counts = segmentation["counts"]
        if isinstance(counts, str):
            counts = decode_rle_counts(counts)
        mask = rle_to_mask(counts, int(h), int(w))
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        return mask
    raise ValueError(f"Unknown segmentation format: {type(segmentation).__name__}")


def crop_box(bbox, height: int, width: int, margin: float) -> tuple[int, int, int, int]:
    """Pixel box ``(x0, y0, x1, y1)`` of a COCO ``[x, y, w, h]`` box grown by
    ``margin`` of its width/height on every side, clipped to the image."""
    x, y, bw, bh = bbox
    x0 = int(np.floor(max(0, x - margin * bw)))
    y0 = int(np.floor(max(0, y - margin * bh)))
    x1 = int(np.ceil(min(width, x + bw * (1 + margin))))
    y1 = int(np.ceil(min(height, y + bh * (1 + margin))))
    return x0, y0, x1, y1


def crop_with_margin(image: np.ndarray, mask: np.ndarray, bbox, margin: float = 0.15,
                     max_side: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Crop the image and its mask around ``bbox``; optionally shrink so the
    longer side is at most ``max_side`` (area interpolation for the image,
    nearest for the mask, so the mask stays binary)."""
    x0, y0, x1, y1 = crop_box(bbox, *image.shape[:2], margin)
    img, m = image[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy()
    if max_side is not None and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        size = (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    return img, m


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """Intersection over union (1.0 when both masks are empty)."""
    return mask_iou(pred, truth)


def boundary(mask: np.ndarray) -> np.ndarray:
    """Boolean map of the mask's boundary pixels (foreground pixels with a
    background 4-neighbour). The image border does not count as background,
    so a garment cut by the crop has no boundary along the crop edge."""
    m = (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    eroded = cv2.erode(m, kernel, borderType=cv2.BORDER_REPLICATE)
    return (m > 0) & (eroded == 0)


def boundary_f_score(pred: np.ndarray, truth: np.ndarray, tolerance: float = 3.0) -> float:
    """Boundary F-measure: a predicted boundary pixel is correct when a true
    boundary pixel is at most ``tolerance`` pixels away (precision), and the
    other way round (recall); F = 2PR / (P + R).

    Both boundaries empty -> 1.0; only one empty -> 0.0.
    """
    bp, bt = boundary(pred), boundary(truth)
    if not bp.any() and not bt.any():
        return 1.0
    if not bp.any() or not bt.any():
        return 0.0
    # distance of every pixel to the nearest boundary pixel of the other mask
    dist_to_t = cv2.distanceTransform((~bt).astype(np.uint8), cv2.DIST_L2, 5)
    dist_to_p = cv2.distanceTransform((~bp).astype(np.uint8), cv2.DIST_L2, 5)
    precision = float((dist_to_t[bp] <= tolerance).mean())
    recall = float((dist_to_p[bt] <= tolerance).mean())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
