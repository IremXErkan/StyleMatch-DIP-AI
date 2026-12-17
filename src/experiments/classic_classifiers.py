"""SVM and Random Forest on handcrafted features, compared with the CNN.

Uses the prepared Fashionpedia garment crops (``labels.csv`` + ``crops/``, the
same train/val/test split the CNNs were trained on):

    python src/experiments/classic_classifiers.py --data data/processed/stylematch_data

Steps:
1. handcrafted features (texture + HOG + aspect ratio) for every crop, cached
   in ``<data>/handcrafted_features.npz``
2. for the category and the pattern task: SVM (RBF, C and gamma chosen on val)
   and Random Forest (number of features per split chosen on val), refit on train
3. test accuracy and macro F1 for SVM, RF and, if ``models/*_resnet18.pt``
   exist, the CNN on the same test crops
4. results to ``reports/tables/classifier_comparison.{csv,md}``, confusion
   matrices to ``reports/figures/confusion_<task>_<model>.png``, the trained
   classical models to ``models/<task>_{svm,rf}.joblib``
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,  # noqa: E402
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from stylematch.classification import handcrafted  # noqa: E402

TASKS = ("category", "pattern")
SVM_GRID = [(c, g) for c in (1.0, 10.0) for g in ("scale", 0.001)]
RF_GRID = ("sqrt", 0.1)


def load_rows(data: Path) -> list[dict]:
    with open(data / "labels.csv", newline="") as f:
        return list(csv.DictReader(f))


def _one(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        return np.full(handcrafted.FEATURE_LENGTH, np.nan, np.float32)
    return handcrafted.handcrafted_features(img)


def extract(data: Path, rows: list[dict], jobs: int) -> np.ndarray:
    cache = data / "handcrafted_features.npz"
    files = np.array([r["file"] for r in rows])
    if cache.exists():
        z = np.load(cache)
        if z["files"].tolist() == files.tolist() and z["X"].shape[1] == handcrafted.FEATURE_LENGTH:
            print(f"features from cache {cache}")
            return z["X"]
    t0 = time.time()
    paths = [str(data / "crops" / f) for f in files]
    X = np.stack(joblib.Parallel(n_jobs=jobs, batch_size=64)(
        joblib.delayed(_one)(p) for p in paths))
    np.savez_compressed(cache, X=X, files=files)
    print(f"extracted {X.shape} features in {time.time() - t0:.0f}s")
    return X


def split(rows, X, task):
    out = {}
    for s in ("train", "val", "test"):
        idx = [i for i, r in enumerate(rows) if r[f"use_{task}"] == "1" and r["split"] == s]
        out[s] = (X[idx], np.array([rows[i][task] for i in idx]), idx)
    return out


def fit_svm(d, jobs):
    best = None
    for c, g in SVM_GRID:
        m = make_pipeline(StandardScaler(), SVC(C=c, gamma=g, kernel="rbf"))
        m.fit(d["train"][0], d["train"][1])
        f1 = f1_score(d["val"][1], m.predict(d["val"][0]), average="macro")
        print(f"  SVM C={c} gamma={g}: val macro F1 {f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, m, {"C": c, "gamma": g})
    return best[1], best[2]


def fit_rf(d, jobs):
    best = None
    for mf in RF_GRID:
        m = RandomForestClassifier(n_estimators=400, max_features=mf, n_jobs=jobs,
                                   random_state=0, class_weight="balanced")
        m.fit(d["train"][0], d["train"][1])
        f1 = f1_score(d["val"][1], m.predict(d["val"][0]), average="macro")
        print(f"  RF max_features={mf}: val macro F1 {f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, m, {"max_features": mf})
    return best[1], best[2]


def cnn_predictions(data: Path, rows, idx, task):
    """CNN test predictions with the app's predict() preprocessing, or None."""
    from stylematch.classification import predict as P
    path = P.model_path(task)
    loaded = P._load(str(path)) if path is not None else None
    if loaded is None:
        return None
    import torch
    model, classes = loaded
    preds = []
    with torch.no_grad():
        for start in range(0, len(idx), 64):
            batch = [P.to_tensor(cv2.imread(str(data / "crops" / rows[i]["file"])))
                     for i in idx[start:start + 64]]
            preds += model(torch.cat(batch)).argmax(1).tolist()
    return np.array([classes[p] for p in preds])


def save_confusion(y, p, classes, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    cm = confusion_matrix(y, p, labels=classes)
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data/processed/stylematch_data")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    args = ap.parse_args(argv)

    rows = load_rows(args.data)
    X = extract(args.data, rows, args.jobs)
    bad = np.isnan(X).any(1)
    if bad.any():
        print(f"warning: {bad.sum()} crops could not be read, set to 0")
        X[bad] = 0
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)

    results = []
    for task in TASKS:
        print(f"\n=== {task} ===")
        d = split(rows, X, task)
        classes = sorted(set(d["train"][1]))
        y_test = d["test"][1]
        print("sizes:", {s: len(v[1]) for s, v in d.items()})
        preds = {}
        for name, fit in (("svm", fit_svm), ("rf", fit_rf)):
            t0 = time.time()
            model, params = fit(d, args.jobs)
            preds[name] = (model.predict(d["test"][0]), params)
            joblib.dump({"model": model, "classes": classes, "params": params,
                         "features": "handcrafted v1 (texture + HOG + aspect)"},
                        args.models / f"{task}_{name}.joblib", compress=3)
            print(f"  {name}: chosen {params}, {time.time() - t0:.0f}s")
        from stylematch.classification import predict as P
        cnn = cnn_predictions(args.data, rows, d["test"][2], task)
        if cnn is not None:
            preds["cnn"] = (cnn, {"arch": "resnet18", "file": P.model_path(task).name})
        labels = {"svm": "SVM (handcrafted)", "rf": "Random Forest (handcrafted)",
                  "cnn": "CNN (ResNet18)"}
        for name, (p, params) in preds.items():
            acc = accuracy_score(y_test, p)
            f1 = f1_score(y_test, p, average="macro")
            results.append({"task": task, "model": labels[name], "accuracy": round(acc, 3),
                            "macro_f1": round(f1, 3), "n_test": len(y_test),
                            "params": ";".join(f"{k}={v}" for k, v in params.items())})
            print(f"  TEST {labels[name]:28s} acc {acc:.3f}  macro F1 {f1:.3f}")
            save_confusion(y_test, p, classes, f"{task}: {labels[name]} - test set",
                           args.out / "figures" / f"confusion_{task}_{name}.png")

    with open(args.out / "tables/classifier_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    lines = ["## Classifier comparison (Fashionpedia crops, test set)", "",
             "| Task | Model | Accuracy | Macro F1 |", "|---|---|---:|---:|"]
    lines += [f"| {r['task']} | {r['model']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |"
              for r in results]
    (args.out / "tables/classifier_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
