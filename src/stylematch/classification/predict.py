"""Category and pattern prediction: the interface the app uses.

Contract for the teammates who train the models (CNN, SVM/RF):

* ``predict(image_bgr, mask)`` receives the *uncorrected* BGR image (uint8)
  and the garment mask (uint8, 255 = garment). Apply your own preprocessing.
* It returns a ``Prediction``. Leave a field ``None`` when that model is not
  available yet; the app then shows a "model coming soon" state.
* Labels are lower-case strings chosen by the model owners (e.g. ``"t-shirt"``,
  ``"striped"``); confidences are probabilities in [0, 1].
* It must never raise: catch errors, log them and return what you have.
* Load models once (module-level cache or ``functools.lru_cache``), not per call.

Until models exist this returns an empty prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

@dataclass
class Prediction:
    category: str | None = None
    category_confidence: float | None = None
    pattern: str | None = None
    pattern_confidence: float | None = None

    @property
    def is_empty(self) -> bool:
        return self.category is None and self.pattern is None


def predict(image_bgr: np.ndarray, mask: np.ndarray | None) -> Prediction:
    """Predict category and pattern. Returns all ``None`` until models exist."""
    return Prediction()
