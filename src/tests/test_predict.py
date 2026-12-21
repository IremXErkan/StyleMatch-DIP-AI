"""Tests for the CNN classifiers behind ``predict`` (with small untrained models)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
models = pytest.importorskip("torchvision.models")

from stylematch.classification import predict as P  # noqa: E402

CATEGORIES = ["dress", "jacket", "pants", "shirt", "shorts", "skirt", "sweater", "t-shirt"]
PATTERNS = ["checked", "dotted", "floral", "printed", "solid", "striped"]


def save_model(path, classes):
    net = models.resnet18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, len(classes))
    torch.save({"state_dict": net.state_dict(), "classes": classes, "arch": "resnet18"}, path)


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("STYLEMATCH_MODEL_DIR", str(tmp_path))
    P._load.cache_clear()
    yield tmp_path
    P._load.cache_clear()


def photo():
    image = np.full((300, 200, 3), 230, np.uint8)
    mask = np.zeros((300, 200), np.uint8)
    mask[50:250, 40:160] = 255
    image[mask > 0] = (40, 40, 180)
    return image, mask


def test_both_models_give_labels_and_probabilities(model_dir):
    save_model(model_dir / P.MODEL_FILES["category"][-1], CATEGORIES)
    save_model(model_dir / P.MODEL_FILES["pattern"][-1], PATTERNS)
    result = P.predict(*photo())
    assert result.category in CATEGORIES and result.pattern in PATTERNS
    assert 0.0 <= result.category_confidence <= 1.0
    assert 0.0 <= result.pattern_confidence <= 1.0


def test_only_one_model_leaves_the_other_field_empty(model_dir):
    save_model(model_dir / P.MODEL_FILES["category"][-1], CATEGORIES)
    result = P.predict(*photo())
    assert result.category in CATEGORIES
    assert result.pattern is None and result.pattern_confidence is None


def test_broken_model_file_and_bad_input_never_raise(model_dir):
    (model_dir / P.MODEL_FILES["category"][-1]).write_bytes(b"not a model")
    assert P.predict(*photo()).is_empty
    assert P.predict(None, None).is_empty
    assert P.predict(np.zeros((10, 10), np.uint8), None).is_empty


def test_crop_uses_the_mask_box_with_margin():
    image, mask = photo()
    crop = P.garment_crop(image, mask)
    assert crop.shape[:2] == (220, 132)          # 200x120 box + 5% on each side
    assert P.garment_crop(image, None).shape == image.shape
    assert P.garment_crop(image, np.zeros_like(mask)).shape == image.shape


def test_v2_category_model_is_preferred(model_dir):
    save_model(model_dir / "category_resnet18.pt", CATEGORIES)
    assert P.model_path("category").name == "category_resnet18.pt"
    save_model(model_dir / "category_resnet18_v2.pt", ["only-v2"] * 1 + CATEGORIES[1:])
    assert P.model_path("category").name == "category_resnet18_v2.pt"
    assert P.predict(*photo()).category in ["only-v2"] + CATEGORIES[1:]
    assert P.model_path("pattern") is None


def test_runner_up_is_the_second_most_likely_label(model_dir):
    save_model(model_dir / P.MODEL_FILES["category"][-1], CATEGORIES)
    result = P.predict(*photo())
    assert result.category_runner_up in CATEGORIES
    assert result.category_runner_up != result.category
    assert result.category_runner_up_confidence <= result.category_confidence
    assert result.pattern_runner_up is None              # no pattern model


def _old_garment_crop(image_bgr, mask):
    """garment_crop as it was before garment_box existed (reference for the test below)."""
    h, w = image_bgr.shape[:2]
    if mask is not None and mask.shape[:2] == (h, w) and (mask > 0).any():
        ys, xs = np.nonzero(mask > 0)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        mx, my = P.CROP_MARGIN * (x1 - x0), P.CROP_MARGIN * (y1 - y0)
        x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
        x1, y1 = min(w, int(np.ceil(x1 + mx))), min(h, int(np.ceil(y1 + my)))
        return image_bgr[y0:y1, x0:x1]
    return image_bgr


def _masks(shape):
    h, w = shape
    empty = np.zeros(shape, np.uint8)
    box = empty.copy(); box[50:250, 40:160] = 255
    border = empty.copy(); border[0:120, 150:w] = 255           # touches top and right
    full = np.full(shape, 255, np.uint8)
    pixel = empty.copy(); pixel[h - 1, 0] = 255                  # one corner pixel
    odd = empty.copy(); odd[7:211, 13:97] = 1; odd[260:299, 3:5] = 9
    return [None, empty, box, border, full, pixel, odd, np.zeros((5, 5), np.uint8)]


def test_garment_crop_is_unchanged_and_matches_garment_box():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (300, 200, 3), dtype=np.uint8)
    for mask in _masks(image.shape[:2]):
        crop, old = P.garment_crop(image, mask), _old_garment_crop(image, mask)
        assert crop.shape == old.shape and np.array_equal(crop, old)
        x0, y0, x1, y1 = P.garment_box(image, mask)
        assert np.array_equal(image[y0:y1, x0:x1], crop)
