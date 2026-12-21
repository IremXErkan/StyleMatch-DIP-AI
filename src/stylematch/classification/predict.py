"""Category and pattern prediction: the interface the app uses.

Contract for the teammates who train the models (CNN, SVM/RF):

* ``predict(image_bgr, mask)`` receives the *uncorrected* BGR image (uint8)
  and the garment mask (uint8, 255 = garment). Apply your own preprocessing.
* It returns a ``Prediction``. Leave a field ``None`` when that model is not
  available yet; the app then shows a "model coming soon" state.
* Labels are lower-case strings chosen by the model owners (e.g. ``"t-shirt"``,
  ``"striped"``); confidences are probabilities in [0, 1]. The ``*_runner_up``
  fields hold the second most likely label, so the app can say when the model is
  not sure (confidence below ``UNSURE_BELOW``).
* It must never raise: catch errors, log them and return what you have.
* Load models once (module-level cache or ``functools.lru_cache``), not per call.

CNN models (ResNet18 transfer learning, trained in Colab, see
``notebooks/train_cnn_colab.ipynb``), looked up in ``models/`` in this order:

* category: ``category_resnet18_v2.pt`` (Fashionpedia + product photos, better on our
  own photos), else ``category_resnet18.pt``; classes dress, jacket, pants, shirt,
  shorts, skirt, sweater, t-shirt
* pattern: ``pattern_resnet18.pt`` (v1: as good as v2 on our photos and better on
  Fashionpedia); classes checked, dotted, floral, printed, solid, striped

So copying every ``.pt`` file from the team Drive into ``models/`` gives the chosen
models. Each file holds ``{"state_dict", "classes", "arch"}``. A missing file means that
field stays ``None``. The folder can be changed with the environment variable
``STYLEMATCH_MODEL_DIR``.

Preprocessing matches training: crop the garment's bounding box (from the mask)
with a 5% margin, RGB, resize to 224x224, ImageNet normalization.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

_DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / "models"
MODEL_FILES = {                      # first existing file is used
    "category": ("category_resnet18_v2.pt", "category_resnet18.pt"),
    "pattern": ("pattern_resnet18.pt",),
}
INPUT_SIZE = 224
CROP_MARGIN = 0.05
UNSURE_BELOW = 0.5          # below this the app shows the two most likely labels
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Prediction:
    category: str | None = None
    category_confidence: float | None = None
    pattern: str | None = None
    pattern_confidence: float | None = None
    category_runner_up: str | None = None
    category_runner_up_confidence: float | None = None
    pattern_runner_up: str | None = None
    pattern_runner_up_confidence: float | None = None

    @property
    def is_empty(self) -> bool:
        return self.category is None and self.pattern is None


def model_dir() -> Path:
    return Path(os.environ.get("STYLEMATCH_MODEL_DIR", _DEFAULT_MODEL_DIR))


def model_path(task: str) -> Path | None:
    """The model file used for ``task`` ('category' or 'pattern'), or None."""
    for name in MODEL_FILES[task]:
        path = model_dir() / name
        if path.is_file():
            return path
    return None


@lru_cache(maxsize=None)
def _load(path: str):
    """Load one model file once. Returns (model, classes) or None."""
    if not os.path.isfile(path):
        return None
    try:
        import torch
        from torchvision import models

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        classes = list(ckpt["classes"])
        if ckpt.get("arch", "resnet18") != "resnet18":
            raise ValueError(f"unsupported arch {ckpt.get('arch')!r}")
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, classes
    except Exception:
        log.exception("Could not load model %s", path)
        return None


def _usable_mask(image_bgr: np.ndarray, mask: np.ndarray | None) -> bool:
    return mask is not None and mask.shape[:2] == image_bgr.shape[:2] and bool((mask > 0).any())


def garment_box(image_bgr: np.ndarray, mask: np.ndarray | None) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the mask box plus a small margin (whole image without a mask)."""
    h, w = image_bgr.shape[:2]
    if _usable_mask(image_bgr, mask):
        ys, xs = np.nonzero(mask > 0)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        mx, my = CROP_MARGIN * (x1 - x0), CROP_MARGIN * (y1 - y0)
        x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
        x1, y1 = min(w, int(np.ceil(x1 + mx))), min(h, int(np.ceil(y1 + my)))
        return x0, y0, x1, y1
    return 0, 0, w, h


def garment_crop(image_bgr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Bounding box of the mask plus a small margin (whole image without a mask)."""
    if not _usable_mask(image_bgr, mask):
        return image_bgr
    x0, y0, x1, y1 = garment_box(image_bgr, mask)
    return image_bgr[y0:y1, x0:x1]


def to_tensor(image_bgr: np.ndarray):
    """BGR uint8 -> normalized 1x3x224x224 float tensor."""
    import torch
    from PIL import Image

    # Same resize as training (torchvision Resize on a PIL image = PIL bilinear)
    rgb = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    rgb = np.asarray(rgb.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR))
    x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def _classify(task: str, x) -> tuple[str | None, float | None, str | None, float | None]:
    """Best label and its probability, then the runner-up and its probability."""
    path = model_path(task)
    loaded = _load(str(path)) if path is not None else None
    if loaded is None:
        return None, None, None, None
    model, classes = loaded
    try:
        import torch

        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        top = torch.topk(probs, k=min(2, len(classes)))
        i = [int(v) for v in top.indices]
        p = [float(v) for v in top.values]
        if len(i) < 2:
            return classes[i[0]], p[0], None, None
        return classes[i[0]], p[0], classes[i[1]], p[1]
    except Exception:
        log.exception("%s model failed", task)
        return None, None, None, None


def predict(image_bgr: np.ndarray, mask: np.ndarray | None) -> Prediction:
    """Predict category and pattern. Fields stay ``None`` when a model is missing."""
    try:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            return Prediction()
        if all(model_path(task) is None for task in MODEL_FILES):
            return Prediction()                 # no models: skip importing torch
        x = to_tensor(garment_crop(image_bgr, mask))
        cat, cat_p, cat2, cat2_p = _classify("category", x)
        pat, pat_p, pat2, pat2_p = _classify("pattern", x)
        return Prediction(cat, cat_p, pat, pat_p, cat2, cat2_p, pat2, pat2_p)
    except Exception:
        log.exception("predict failed")
        return Prediction()
