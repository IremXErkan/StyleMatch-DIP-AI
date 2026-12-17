"""Tests for the handcrafted feature vector used by the SVM / Random Forest."""

import numpy as np

from stylematch.classification import handcrafted as H
from stylematch.synthetic import synthetic_patterns


def test_vector_has_fixed_length_for_any_size_and_mask():
    rng = np.random.default_rng(0)
    for h, w in ((64, 64), (300, 120), (90, 400)):
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), np.uint8)
        mask[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 255
        for m in (None, mask):
            v = H.handcrafted_features(img, m)
            assert v.shape == (H.FEATURE_LENGTH,) and v.dtype == np.float32
            assert np.isfinite(v).all()
    assert len(H.feature_names()) == H.FEATURE_LENGTH


def test_aspect_ratio_feature_tells_tall_from_wide():
    img = np.full((200, 200, 3), 128, np.uint8)
    tall, wide = np.zeros((200, 200), np.uint8), np.zeros((200, 200), np.uint8)
    tall[10:190, 80:120] = 255
    wide[80:120, 10:190] = 255
    assert H.shape_features(img, tall)[-1] > 0 > H.shape_features(img, wide)[-1]


def test_svm_on_handcrafted_features_learns_synthetic_patterns():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from stylematch.synthetic import pattern_label

    items = synthetic_patterns(n_per_class=8, size=128, classes=("solid", "striped", "dotted"))
    ids = sorted(items)
    X = np.stack([H.handcrafted_features(*items[i]) for i in ids])
    y = np.array([pattern_label(i) for i in ids])
    train = np.arange(len(ids)) % 4 != 0
    clf = make_pipeline(StandardScaler(), SVC()).fit(X[train], y[train])
    assert (clf.predict(X[~train]) == y[~train]).mean() >= 0.8
