import numpy as np

from experiments import app_model_classification_report as report


def test_metric_rows_include_every_class_and_summary():
    rows = report.metric_rows(
        "pattern", np.array(["solid", "solid", "striped", "striped"]),
        np.array(["solid", "striped", "striped", "striped"]),
        "pattern_resnet18.pt", "fashionpedia")
    assert [row["class"] for row in rows] == ["solid", "striped", "macro avg",
                                                "weighted avg"]
    assert rows[0]["support"] == 2
    assert rows[-1]["support"] == 4


def test_markdown_contains_models_metrics_and_accuracy():
    rows = report.metric_rows(
        "category", np.array(["dress", "dress", "shirt"]),
        np.array(["dress", "shirt", "shirt"]),
        "category_resnet18_v2.pt", "fashionpedia")
    text = report.markdown(rows, {"category": 2 / 3})
    assert "`category_resnet18_v2.pt`" in text
    assert "| Class | Precision | Recall | F1 | Support |" in text
    assert "Accuracy: 0.667" in text
