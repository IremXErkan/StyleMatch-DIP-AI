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
