"""Tests for Grad-CAM (tiny ResNet18 with random weights, no model files needed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
models = pytest.importorskip("torchvision.models")

from stylematch.classification import gradcam as G  # noqa: E402
from stylematch.classification import predict as P  # noqa: E402

CLASSES = ["checked", "dotted", "floral", "printed", "solid", "striped"]


def tiny_resnet(classes=CLASSES):
    torch.manual_seed(0)
    net = models.resnet18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, len(classes))
    return net.eval()


def save_model(path, classes):
    torch.save({"state_dict": tiny_resnet(classes).state_dict(), "classes": classes,
                "arch": "resnet18"}, path)


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("STYLEMATCH_MODEL_DIR", str(tmp_path))
    P._load.cache_clear()
    yield tmp_path
    P._load.cache_clear()


def photo():
    rng = np.random.default_rng(1)
    image = rng.integers(150, 256, (300, 200, 3), dtype=np.uint8)
    mask = np.zeros((300, 200), np.uint8)
    mask[50:250, 40:160] = 255
    image[mask > 0] = (40, 40, 180)
    return image, mask


def test_heat_map_has_crop_size_and_range():
    crop = photo()[0][:180, :130]
    net = tiny_resnet()
    heat = G.gradcam("pattern", crop, model=net, classes=CLASSES)
    assert heat.shape == crop.shape[:2] and heat.dtype == np.float32
    assert heat.min() >= 0.0 and heat.max() <= 1.0
    assert all(p.grad is None for p in net.parameters())       # gradients cleaned up
    given = G.gradcam("pattern", crop, "striped", model=net, classes=CLASSES)
    assert given.shape == crop.shape[:2]
    assert G.gradcam("pattern", crop, "unknown", model=net, classes=CLASSES) is None


def test_overlay_shape_and_dtype():
    crop = photo()[0][:120, :90]
    heat = np.linspace(0, 1, 120 * 90, dtype=np.float32).reshape(120, 90)
    out = G.overlay(crop, heat)
    assert out.shape == crop.shape and out.dtype == np.uint8
    assert G.overlay(crop, heat[:60, :45]).shape == crop.shape


def test_attention_share_full_and_empty_mask():
    heat = np.random.default_rng(2).random((64, 48)).astype(np.float32)
    assert G.attention_on_garment(heat, np.full((64, 48), 255, np.uint8)) == pytest.approx(1.0)
    assert G.attention_on_garment(heat, np.zeros((64, 48), np.uint8)) == 0.0
    half = np.zeros((64, 48), np.uint8); half[:, :24] = 255
    assert G.attention_on_garment(heat, half) == pytest.approx(
        heat[:, :24].sum() / heat.sum())
    assert G.attention_on_garment(heat, np.full((32, 24), 255, np.uint8)) == pytest.approx(1.0)
    assert G.attention_on_garment(np.zeros((8, 8), np.float32), np.full((8, 8), 255)) == 0.0


def test_crop_pair_cuts_the_mask_like_the_image():
    image, mask = photo()
    crop, crop_mask = G.crop_pair(image, mask)
    assert crop.shape[:2] == crop_mask.shape
    assert np.array_equal(crop, P.garment_crop(image, mask))
    assert G.crop_pair(image, None)[1] is None


def test_missing_models_give_none(model_dir):
    image, mask = photo()
    assert G.gradcam("category", image) is None
    assert G.explain(image, mask) is None
    assert G.explain(None, mask) is None


def test_explain_matches_predict(model_dir):
    save_model(model_dir / P.MODEL_FILES["pattern"][-1], CLASSES)
    image, mask = photo()
    result = G.explain(image, mask)
    assert set(result) == {"pattern"}
    e, p = result["pattern"], P.predict(image, mask)
    assert e.label == p.pattern
    assert e.confidence == pytest.approx(p.pattern_confidence, abs=1e-5)
    crop = P.garment_crop(image, mask)
    assert e.heat.shape == crop.shape[:2] and e.overlay.shape == crop.shape
    assert 0.0 <= e.attention <= 1.0
    assert np.allclose(G.gradcam("pattern", crop), e.heat)
