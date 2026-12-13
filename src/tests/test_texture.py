import cv2
import numpy as np
import pytest
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stylematch.analysis.texture import (FEATURE_LENGTH, FFT_NAMES, feature_names,
                                         texture_features)
from stylematch.synthetic import (PATTERN_CLASSES, make_background, make_pattern,
                                  make_patterned_shirt, pattern_label, synthetic_patterns)

PERIODIC = ("striped", "checked", "dotted")


def _features(items):
    X = np.array([texture_features(img, mask).vector for img, mask in items.values()])
    y = np.array([pattern_label(k) for k in items])
    return X, y


@pytest.fixture(scope="module")
def train_test():
    train = _features(synthetic_patterns(20, 240, seed=1))
    test = _features(synthetic_patterns(10, 240, seed=2, backgrounds=("wood",)))
    return train, test


def test_pattern_generator_is_deterministic_and_labelled():
    a = synthetic_patterns(2, 120, seed=7, backgrounds=("gray", "wood"))
    b = synthetic_patterns(2, 120, seed=7, backgrounds=("gray", "wood"))
    assert len(a) == len(PATTERN_CLASSES) * 2 * 2
    for key in a:
        assert np.array_equal(a[key][0], b[key][0])
    assert {pattern_label(k) for k in a} == set(PATTERN_CLASSES)
    assert pattern_label("dotted_004__wood") == "dotted"
    with pytest.raises(ValueError):
        make_pattern("paisley")


def test_vector_length_is_fixed_for_any_size_and_mask():
    assert len(feature_names()) == FEATURE_LENGTH
    lengths = set()
    for size in (90, 240, 500):
        img, mask = make_patterned_shirt("striped", size=size, seed=3)
        lengths.add(texture_features(img, mask).vector.shape)
        # A non-square image and other mask shapes
        wide = cv2.resize(img, (size * 2, size))
        rect = np.zeros(wide.shape[:2], np.uint8)
        rect[10:-10, size // 3: size] = 255
        circle = np.zeros(wide.shape[:2], np.uint8)
        cv2.circle(circle, (size, size // 2), size // 3, 255, -1)
        for m in (rect, circle):
            res = texture_features(wide, m)
            lengths.add(res.vector.shape)
            assert np.all(np.isfinite(res.vector))
            assert sum(len(p) for p in res.parts.values()) == FEATURE_LENGTH
    assert lengths == {(FEATURE_LENGTH,)}


def test_features_ignore_the_background():
    fabric = make_pattern("checked", 240, seed=5)
    _, mask = make_patterned_shirt("solid", 240)
    vectors = []
    for kind in ("gray", "wood", "fabric", "beige"):
        img = make_background(kind, 240, seed=11)
        img[mask > 0] = fabric[mask > 0]
        vectors.append(texture_features(img, mask).vector)
    noise = np.random.default_rng(0).integers(0, 256, (240, 240, 3), dtype=np.uint8)
    noise[mask > 0] = fabric[mask > 0]
    vectors.append(texture_features(noise, mask).vector)
    for v in vectors[1:]:
        np.testing.assert_allclose(v, vectors[0], rtol=1e-5, atol=1e-6)


def test_mask_from_segmentation_works():
    img, _ = make_patterned_shirt("dotted", size=200, seed=2)
    res = texture_features(img, seg_method="otsu")
    assert res.vector.shape == (FEATURE_LENGTH,)


def test_empty_mask_is_rejected():
    img, mask = make_patterned_shirt("solid", size=100)
    with pytest.raises(ValueError):
        texture_features(img, np.zeros_like(mask))


def test_nearest_centroid_separates_the_six_patterns(train_test):
    (X_train, y_train), (X_test, y_test) = train_test
    clf = make_pipeline(StandardScaler(), NearestCentroid()).fit(X_train, y_train)
    accuracy = float((clf.predict(X_test) == y_test).mean())
    assert accuracy >= 0.9, accuracy


def test_fft_peaks_separate_periodic_patterns_from_solid(train_test):
    (X, y), _ = train_test
    fft = X[:, FEATURE_LENGTH - len(FFT_NAMES):]
    strength = fft[:, FFT_NAMES.index("peaks_strength")]
    solid_max = strength[y == "solid"].max()
    periodic_min = strength[np.isin(y, PERIODIC)].min()
    # Periodic patterns concentrate their power in a few peaks; solid fabric
    # (sensor noise only) spreads it. Require a wide margin, not just an ordering.
    assert periodic_min > 5 * solid_max, (periodic_min, solid_max)


def test_fft_directions_match_the_pattern_geometry(train_test):
    (X, y), _ = train_test
    fft = X[:, FEATURE_LENGTH - len(FFT_NAMES):]
    n_dir = fft[:, FFT_NAMES.index("n_directions")]
    angle = fft[:, FFT_NAMES.index("peak_angle")]
    assert np.all(n_dir[y == "striped"] == 1)
    checked = y == "checked"
    assert np.median(angle[checked]) == pytest.approx(90.0, abs=5.0)
