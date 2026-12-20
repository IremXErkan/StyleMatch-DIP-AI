"""Per-class test metrics for the category and pattern models used by the app.

The report uses the Fashionpedia portion of the prepared v2 test split, matching the
CNN rows in ``classifier_comparison.{csv,md}``.

Run from the repository root:
    python src/experiments/app_model_classification_report.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from stylematch.classification import predict as P  # noqa: E402


TASKS = ("category", "pattern")
SUMMARY_ROWS = ("macro avg", "weighted avg")


def load_rows(data: Path) -> list[dict[str, str]]:
    with (data / "labels.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_rows(rows: list[dict[str, str]], task: str,
              source: str) -> list[dict[str, str]]:
    return [row for row in rows if row["split"] == "test"
            and row[f"use_{task}"] == "1" and row["source"] == source]


def cnn_predictions(data: Path, rows: list[dict[str, str]], task: str,
                    batch_size: int) -> tuple[np.ndarray, str]:
    model_path = P.model_path(task)
    loaded = P._load(str(model_path)) if model_path is not None else None
    if loaded is None or model_path is None:
        raise FileNotFoundError(f"No app model found for {task}")
    import torch

    model, classes = loaded
    predictions: list[int] = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            images = []
            for row in rows[start:start + batch_size]:
                image = cv2.imread(str(data / "crops" / row["file"]))
                if image is None:
                    raise FileNotFoundError(data / "crops" / row["file"])
                images.append(P.to_tensor(image))
            predictions.extend(model(torch.cat(images)).argmax(1).tolist())
    return np.array([classes[index] for index in predictions]), model_path.name


def metric_rows(task: str, y_true: np.ndarray, y_pred: np.ndarray, model: str,
                source: str) -> list[dict[str, object]]:
    classes = sorted(set(y_true))
    report = classification_report(y_true, y_pred, labels=classes, output_dict=True,
                                   zero_division=0)
    rows = []
    for label in (*classes, *SUMMARY_ROWS):
        values = report[label]
        rows.append({"task": task, "model": model, "source": source, "class": label,
                     "precision": values["precision"], "recall": values["recall"],
                     "f1_score": values["f1-score"], "support": int(values["support"])})
    return rows


def markdown(rows: list[dict[str, object]], accuracies: dict[str, float]) -> str:
    lines = ["# App model classification report", "",
             "Fashionpedia test crops; the models and preprocessing are exactly those used "
             "by the app. Metrics come from `sklearn.metrics.classification_report`."]
    for task in TASKS:
        task_rows = [row for row in rows if row["task"] == task]
        if not task_rows:
            continue
        support = next(row["support"] for row in task_rows if row["class"] == "weighted avg")
        lines += ["", f"## {task.title()}", "",
                  f"Model: `{task_rows[0]['model']}` · Test images: "
                  f"{support} "
                  f"· Accuracy: {accuracies[task]:.3f}", "",
                  "| Class | Precision | Recall | F1 | Support |",
                  "|---|---:|---:|---:|---:|"]
        for row in task_rows:
            label = str(row["class"])
            if label in SUMMARY_ROWS:
                label = f"**{label}**"
            lines.append(f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | "
                         f"{row['f1_score']:.3f} | {row['support']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data/processed/stylematch_data_v2")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/tables")
    parser.add_argument("--source", default="fashionpedia")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)

    labels = load_rows(args.data)
    output_rows: list[dict[str, object]] = []
    accuracies = {}
    for task in TASKS:
        selected = test_rows(labels, task, args.source)
        y_true = np.array([row[task] for row in selected])
        y_pred, model = cnn_predictions(args.data, selected, task, args.batch_size)
        accuracies[task] = accuracy_score(y_true, y_pred)
        output_rows.extend(metric_rows(task, y_true, y_pred, model, args.source))
        print(f"{task}: {len(selected)} images, accuracy {accuracies[task]:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "app_model_classification_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    report = markdown(output_rows, accuracies)
    (args.out / "app_model_classification_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
