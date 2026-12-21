"""Grad-CAM: where the ResNet18 classifiers look when they predict.

Grad-CAM (Selvaraju et al., 2017) weights the activation maps of the last
convolutional block (``layer4``, 7x7 for a 224x224 input) by the mean gradient of
the class score with respect to each map, sums them and keeps the positive part.
Large values mark the regions that raised the score of that class the most.

The input is built exactly like ``predict``: ``garment_crop`` then ``to_tensor``,
with the same cached models. Every function returns ``None`` (never raises) when
the model file is missing or something fails, so the app can show "model coming
soon" like the rest of the page.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from stylematch.classification import predict as P

log = logging.getLogger(__name__)

_LOCK = threading.Lock()      # hooks and gradients live on the shared cached model


@dataclass
class Explanation:
    task: str                 # "category" or "pattern"
    label: str
    confidence: float         # softmax probability of ``label``
    heat: np.ndarray          # float32 in [0, 1], same size as the crop
    overlay: np.ndarray       # BGR uint8, heat map blended on the crop
    attention: float | None   # share of the heat inside the garment mask


def _loaded(task: str):
    """(model, classes) used by ``predict`` for ``task``, or None."""
    path = P.model_path(task)
    return P._load(str(path)) if path is not None else None


def _cam(model, classes: list[str], crop_bgr: np.ndarray,
         class_name: str | None) -> tuple[np.ndarray, str, float]:
    """Heat map at crop size, the explained class and its probability."""
    import torch

    store: dict = {}

    def keep_grad(grad):
        store["grad"] = grad.detach()

    def forward_hook(_module, _inputs, output):
        if torch.is_grad_enabled():           # ignore no_grad calls (``predict``)
            store["act"] = output.detach()
            output.register_hook(keep_grad)   # backward hook on the activation

    x = P.to_tensor(crop_bgr)
    with _LOCK:
        handle = model.layer4.register_forward_hook(forward_hook)
        try:
            with torch.enable_grad():
                logits = model(x)
                probs = torch.softmax(logits.detach(), dim=1)[0]
                index = (classes.index(class_name) if class_name is not None
                         else int(torch.argmax(probs)))
                logits[0, index].backward()
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)
    act, grad = store["act"][0], store["grad"][0]             # (C, 7, 7)
    weights = grad.mean(dim=(1, 2))                            # one weight per map
    cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).numpy().astype(np.float32)
    h, w = crop_bgr.shape[:2]
    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    low, high = float(cam.min()), float(cam.max())
    cam = (cam - low) / (high - low) if high - low > 1e-12 else np.zeros_like(cam)
    return np.clip(cam, 0.0, 1.0), classes[index], float(probs[index])


def gradcam(task: str, crop_bgr: np.ndarray, class_name: str | None = None,
            model=None, classes: list[str] | None = None) -> np.ndarray | None:
    """Grad-CAM heat map in [0, 1], same size as ``crop_bgr``, or None.

    Explains the predicted class, or ``class_name`` when given. ``model`` and
    ``classes`` replace the app's model (used by the tests).
    """
    try:
        if model is None:
            loaded = _loaded(task)
            if loaded is None:
                return None
            model, classes = loaded
        if class_name is not None and class_name not in classes:
            return None
        return _cam(model, list(classes), crop_bgr, class_name)[0]
    except Exception:
        log.exception("Grad-CAM failed for %s", task)
        return None


def overlay(crop_bgr: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """JET-colored heat map blended on the crop (BGR uint8, same size)."""
    h, w = crop_bgr.shape[:2]
    if heat.shape[:2] != (h, w):
        heat = cv2.resize(heat.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    colored = cv2.applyColorMap(np.uint8(np.clip(heat, 0, 1) * 255), cv2.COLORMAP_JET)
    return cv2.addWeighted(crop_bgr.astype(np.uint8), 1.0 - alpha, colored, alpha, 0)


def attention_on_garment(heat: np.ndarray, mask: np.ndarray) -> float:
    """Share of the heat-map mass inside the garment mask (0 to 1).

    ``mask`` must be cropped like the image; it is resized to the heat map if needed.
    """
    h, w = heat.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    total = float(heat.sum())
    if total <= 0:
        return 0.0
    return float(heat[mask > 0].sum() / total)


def crop_pair(image_bgr: np.ndarray, mask: np.ndarray | None
              ) -> tuple[np.ndarray, np.ndarray | None]:
    """The classifier's crop of the image and the same crop of the mask."""
    crop = P.garment_crop(image_bgr, mask)
    if mask is None or mask.shape[:2] != image_bgr.shape[:2]:
        return crop, None
    x0, y0, x1, y1 = P.garment_box(image_bgr, mask)
    return crop, mask[y0:y1, x0:x1]


def explain(image_bgr: np.ndarray, mask: np.ndarray | None,
            alpha: float = 0.45) -> dict[str, Explanation] | None:
    """Grad-CAM for every available model on the classifier's crop, or None."""
    try:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            return None
        if all(P.model_path(task) is None for task in P.MODEL_FILES):
            return None
        crop, crop_mask = crop_pair(image_bgr, mask)
        result = {}
        for task in P.MODEL_FILES:
            loaded = _loaded(task)
            if loaded is None:
                continue
            heat, label, confidence = _cam(loaded[0], list(loaded[1]), crop, None)
            share = attention_on_garment(heat, crop_mask) if crop_mask is not None else None
            result[task] = Explanation(task, label, confidence, heat,
                                       overlay(crop, heat, alpha), share)
        return result or None
    except Exception:
        log.exception("Grad-CAM explain failed")
        return None
