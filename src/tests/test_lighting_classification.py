"""Small deterministic tests for the lighting/classification experiment helpers."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "lighting_classification.py"
spec = importlib.util.spec_from_file_location("lighting_classification", SCRIPT)
lc = importlib.util.module_from_spec(spec)
sys.modules["lighting_classification"] = lc
spec.loader.exec_module(lc)


def _rows():
    rows = []
    categories = lc.MODEL_CLASSES["category"]
    for source in ("fashionpedia", "products"):
        for category in categories:
            n = 20 if source == "products" and category == "skirt" else 28 if (
                source == "products" and category == "sweater") else 45
            for i in range(n):
                rows.append({"file": f"c_{source}_{category}_{i}.jpg", "split": "test",
                             "category": category, "pattern": "solid", "use_category": 1,
                             "use_pattern": 0, "source": source})
    for pattern in lc.MODEL_CLASSES["pattern"]:
        for i in range(45):
            rows.append({"file": f"p_{pattern}_{i}.jpg", "split": "test",
                         "category": "t-shirt", "pattern": pattern, "use_category": 0,
                         "use_pattern": 1, "source": "fashionpedia"})
    return pd.DataFrame(rows)


def test_samples_are_seeded_unique_and_cap_small_product_strata():
    category, pattern = lc.sample_sets(_rows())
    assert len(category) == 608 and category["file"].is_unique
    assert len(pattern) == 240 and pattern["file"].is_unique
    counts = category.groupby(["source", "category"]).size()
    assert counts["products", "skirt"] == 20
    assert counts["products", "sweater"] == 28
    assert set(counts.drop(index=[("products", "skirt"),
                                  ("products", "sweater")])) == {40}
    category_2, pattern_2 = lc.sample_sets(_rows())
    assert category_2["file"].tolist() == category["file"].tolist()
    assert pattern_2["file"].tolist() == pattern["file"].tolist()
    category_bg, pattern_bg = lc.background_sample_sets(category, pattern)
    assert len(category_bg) == 160 and len(pattern_bg) == 60
    assert set(category_bg.groupby(["source", "category"]).size()) == {10}
    assert set(pattern_bg.groupby("pattern").size()) == {10}


def test_reference_sheet_is_outside_crop_and_removed_after_correction():
    image = np.full((180, 140, 3), (60, 80, 180), np.uint8)
    scene = lc.paste_reference_sheet(image)
    assert np.array_equal(scene.image[:180], image)
    assert not scene.paper_mask[:180].any()
    assert scene.paper_mask[180:].any()
    corrected, status = lc.reference_patch_variant(image, "warm")
    assert corrected.shape == image.shape and status == "ok"


def test_single_condition_matches_the_shared_condition_definitions():
    from stylematch.conditions import all_lighting_conditions

    image = np.random.default_rng(0).integers(0, 256, (31, 47, 3), dtype=np.uint8)
    expected = all_lighting_conditions(image)
    for name in lc.CONDITIONS:
        assert np.array_equal(lc.apply_condition(image, name), expected[name])
    with pytest.raises(ValueError):
        lc.apply_condition(image, "moonlight")
    big = np.zeros((1000, 500, 3), np.uint8)
    assert lc.downscale(big).shape[:2] == (512, 256)
    assert lc.downscale(image) is image


def test_bootstrap_accuracy_is_deterministic_and_interval_comparison_is_conservative():
    correct = np.array([1, 1, 1, 0, 0, 1], dtype=bool)
    a = lc.bootstrap_accuracy_ci(correct, reps=300, seed=7)
    assert a == lc.bootstrap_accuracy_ci(correct, reps=300, seed=7)
    assert a[0] <= correct.mean() <= a[1]
    assert lc.bootstrap_accuracy_ci(np.ones(8), reps=100) == (1.0, 1.0)
    assert lc.intervals_overlap(0.6, 0.8, 0.75, 0.9)
    assert not lc.intervals_overlap(0.6, 0.7, 0.71, 0.8)


def test_metrics_include_product_macro_f1_and_image_bootstrap():
    records = []
    for condition in ("original", "warm"):
        for i, true in enumerate(("dress", "dress", "skirt", "skirt")):
            records.append({"file": f"{i}.jpg", "task": "category",
                            "model": "category_cnn_v2", "source": "products",
                            "true": true, "prediction": true if i != 3 else "dress",
                            "confidence": 0.8, "condition": condition,
                            "preprocessing": "raw", "sheet_status": "not_applicable"})
    metrics = lc.metrics_table(pd.DataFrame(records), reps=100)
    product = metrics[(metrics["source"] == "products") & (metrics["scope"] == "mean")]
    assert len(product) == 1
    assert product.iloc[0]["accuracy"] == pytest.approx(0.75)
    assert 0 < product.iloc[0]["macro_f1"] < 1


def test_category_v2_all_view_never_mixes_real_photos_with_crops():
    rows = []
    for source, file in (("fashionpedia", "fp.jpg"), ("products", "p.jpg"),
                         ("real", "real.jpg")):
        rows.append({"file": file, "task": "category", "model": "category_cnn_v2",
                     "source": source, "true": "dress", "prediction": "dress",
                     "confidence": 0.9, "condition": "original", "preprocessing": "raw",
                     "sheet_status": "ok"})
    metrics = lc.condition_metrics(pd.DataFrame(rows), reps=50, seed=1)
    assert metrics.set_index("source").loc["all", "n"] == 2
    assert metrics.set_index("source").loc["real", "n"] == 1
