"""Classification robustness before and after DIP preprocessing under simulated light.

Design
------
The CNNs are evaluated without retraining.  They were trained on raw crops, so color
correction and background removal deliberately test a distribution shift.  The fixed
test split is sampled with seed 42: up to 40 images per category and source, and 40
Fashionpedia images per pattern.  The product test split contains only 20 skirts and
28 sweaters, hence the category sample has 608 unique images rather than 640.  The
pattern sample has 240 unique images.

Every crop is rendered under the nine conditions from ``all_lighting_conditions`` and
classified in four forms:

``raw``
    No preprocessing.
``white_patch``
    White Patch statistics from the whole image.  This is a selected no-sheet
    comparison, not the overall winner of the no-sheet color ablation.
``reference_patch``
    A synthetic A4-like sheet is attached below the crop before the light change.  It
    is detected and used by the app's default reference-patch correction.  The added
    band is cropped away before classification, so the classifier never sees it.
``reference_patch_grabcut``
    Reference-patch correction followed by the best method in the segmentation
    comparison (standard GrabCut); the removed background becomes neutral gray.  A
    timing run exceeded two hours, so this expensive variant uses a second fixed
    sample of 10 images per class and source (160 category, 60 pattern), with a raw
    baseline on exactly the same images.  Variants a–c keep the 608/240 samples.

Category ResNet18 v2 is measured on Fashionpedia and product images separately and
together.  Category ResNet18 v1, pattern ResNet18 and both handcrafted SVMs are
measured on Fashionpedia, the data on which they were trained.  SVM hyperparameters
are selected on the validation split and the clean test split is used only once for
the final check.  Accuracy gets a 95% bootstrap confidence interval over images;
macro F1 is reported alongside it.  A difference is described as higher or lower
only when the two accuracy intervals do not overlap.

The 20 real photos are a separate small test.  Their real sheet is kept in the frame,
the same simulated lights are applied, and the CNNs compare raw input with the app's
default correction.  Counts are reported as well as rates.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,  # noqa: E402
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from stylematch.classification.handcrafted import FEATURE_LENGTH, handcrafted_features  # noqa: E402
from stylematch.classification.predict import _load, garment_crop, to_tensor  # noqa: E402
from stylematch.conditions import (add_shadow, apply_color_cast, change_exposure,  # noqa: E402
                                   change_exposure_gain)
from stylematch.evaluation.color_ablation import APP_DEFAULT  # noqa: E402
from stylematch.preprocessing.illumination import white_patch  # noqa: E402
from stylematch.preprocessing.reference_patch import (ReferencePatch,  # noqa: E402
                                                       detect_reference_patch)
from stylematch.preprocessing.segmentation import (apply_mask, grabcut_garment,  # noqa: E402
                                                    grabcut_segment)

SEED = 42
CATEGORY_PER_STRATUM = 40
PATTERN_PER_CLASS = 40
BACKGROUND_PER_STRATUM = 10
BOOTSTRAP_REPS = 2000
NEUTRAL_BGR = (127, 127, 127)
PAPER_BGR = (245, 245, 245)

CONDITIONS = ("original", "warm", "fluorescent", "cool", "dim", "bright",
              "dim_gain", "bright_gain", "shadow")
VARIANTS = ("raw", "white_patch", "reference_patch", "reference_patch_grabcut")
VARIANT_LABELS = {
    "raw": "Raw",
    "raw_grabcut_subset": "Raw (GrabCut subset)",
    "white_patch": "White Patch (whole image)",
    "reference_patch": "Reference sheet",
    "reference_patch_grabcut": "Reference sheet + GrabCut (subset)",
}
MODEL_LABELS = {
    "category_cnn_v2": "Category CNN v2",
    "category_cnn_v1": "Category CNN v1",
    "category_svm": "Category SVM",
    "pattern_cnn": "Pattern CNN",
    "pattern_svm": "Pattern SVM",
}
MODEL_CLASSES = {
    "category": ("dress", "jacket", "pants", "shirt", "shorts", "skirt",
                 "sweater", "t-shirt"),
    "pattern": ("checked", "dotted", "floral", "printed", "solid", "striped"),
}
SVM_GRID = {
    "category": ((1.0, "scale"), (1.0, 0.001), (10.0, "scale"), (10.0, 0.001)),
    "pattern": ((1.0, "scale"), (1.0, 0.001), (10.0, "scale"), (10.0, 0.001)),
}


@dataclass(frozen=True)
class SheetScene:
    image: np.ndarray
    content_box: tuple[int, int, int, int]
    paper_mask: np.ndarray


def stable_seed(*parts: object, seed: int = SEED) -> int:
    text = "|".join(str(p) for p in (seed, *parts))
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def stratified_sample(rows: pd.DataFrame, task: str, per_group: int,
                      sources: Sequence[str], seed: int = SEED) -> pd.DataFrame:
    """Fixed test sample, capped by the number of unique images in each stratum."""
    label = task
    use = f"use_{task}"
    sub = rows[(rows["split"] == "test") & (rows[use].astype(int) == 1)
               & rows["source"].isin(sources)].copy()
    chosen = []
    for keys, group in sub.groupby(["source", label], sort=True):
        n = min(per_group, len(group))
        chosen.append(group.sample(n=n, replace=False,
                                   random_state=stable_seed(task, *keys, seed=seed)))
    if not chosen:
        return sub.iloc[:0].copy()
    return pd.concat(chosen, ignore_index=True).sort_values(
        ["source", label, "file"]).reset_index(drop=True)


def sample_sets(rows: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    category = stratified_sample(rows, "category", CATEGORY_PER_STRATUM,
                                 ("fashionpedia", "products"), seed)
    pattern = stratified_sample(rows, "pattern", PATTERN_PER_CLASS,
                                ("fashionpedia",), seed)
    return category, pattern


def background_sample_sets(category: pd.DataFrame, pattern: pd.DataFrame,
                           seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Smaller fixed cohorts for the expensive GrabCut variant."""
    category_small = stratified_sample(category, "category", BACKGROUND_PER_STRATUM,
                                       ("fashionpedia", "products"), seed)
    pattern_small = stratified_sample(pattern, "pattern", BACKGROUND_PER_STRATUM,
                                      ("fashionpedia",), seed)
    return category_small, pattern_small


def paste_reference_sheet(image_bgr: np.ndarray) -> SheetScene:
    """Attach a neutral band and A4-like sheet without covering the crop.

    The original image occupies the top of the canvas unchanged.  The sheet is
    entirely in the added band, which is removed after correction.
    """
    h, w = image_bgr.shape[:2]
    margin = max(4, round(0.035 * min(h, w)))
    paper_w = max(16, round(0.34 * w))
    paper_h = max(12, round(paper_w / math.sqrt(2.0)))
    band_h = paper_h + 2 * margin
    canvas = np.full((h + band_h, w, 3), 96, np.uint8)
    canvas[:h] = image_bgr
    x0, y0 = margin, h + margin
    x1, y1 = min(w - margin, x0 + paper_w), h + margin + paper_h
    if x1 - x0 < 8:
        x0, x1 = 2, max(10, w - 2)
    canvas[y0:y1, x0:x1] = PAPER_BGR
    paper = np.zeros(canvas.shape[:2], np.uint8)
    paper[y0:y1, x0:x1] = 255
    return SheetScene(canvas, (0, 0, w, h), paper)


def apply_condition(image_bgr: np.ndarray, condition: str) -> np.ndarray:
    """One member of ``all_lighting_conditions``, without computing the other eight."""
    if condition == "original":
        return image_bgr.copy()
    if condition in ("warm", "fluorescent", "cool"):
        return apply_color_cast(image_bgr, condition)
    if condition == "dim":
        return change_exposure(image_bgr, 1.8)
    if condition == "bright":
        return change_exposure(image_bgr, 0.6)
    if condition == "dim_gain":
        return change_exposure_gain(image_bgr, 0.4)
    if condition == "bright_gain":
        return change_exposure_gain(image_bgr, 1.8)
    if condition == "shadow":
        return add_shadow(image_bgr, 0.5)
    raise ValueError(f"Unknown lighting condition: {condition}")


def downscale(image_bgr: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Match the app's processing size without enlarging small images."""
    scale = max_side / max(image_bgr.shape[:2])
    if scale >= 1:
        return image_bgr
    return cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def reference_patch_variant(image_bgr: np.ndarray, condition: str,
                            ) -> tuple[np.ndarray, str]:
    """Degrade crop and sheet together, correct, then remove the added band."""
    scene = paste_reference_sheet(image_bgr)
    lit = apply_condition(scene.image, condition)
    # Keep the crop pixel-for-pixel equal to the raw variant before correction.
    h, w = image_bgr.shape[:2]
    lit[:h, :w] = apply_condition(image_bgr, condition)
    patch = detect_reference_patch(lit)
    corrected = APP_DEFAULT.apply(lit, None, patch=patch)
    x0, y0, x1, y1 = scene.content_box
    status = "missing" if patch is None else patch.status
    return corrected[y0:y1, x0:x1].copy(), status


def make_variant(image_bgr: np.ndarray, condition: str, variant: str,
                 ) -> tuple[np.ndarray, str]:
    if variant == "raw":
        return apply_condition(image_bgr, condition), "not_applicable"
    if variant == "white_patch":
        return white_patch(apply_condition(image_bgr, condition)), "not_applicable"
    corrected, status = reference_patch_variant(image_bgr, condition)
    if variant == "reference_patch":
        return corrected, status
    if variant == "reference_patch_grabcut":
        mask = grabcut_segment(corrected)
        return apply_mask(corrected, mask, NEUTRAL_BGR), status
    raise ValueError(f"Unknown preprocessing variant: {variant}")


def bootstrap_accuracy_ci(correct: np.ndarray, reps: int = BOOTSTRAP_REPS,
                          seed: int = SEED) -> tuple[float, float]:
    """Percentile 95% CI by resampling images (rows), preserving conditions."""
    values = np.asarray(correct, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(reps, np.float64)
    for start in range(0, reps, 250):
        count = min(250, reps - start)
        idx = rng.integers(0, len(values), size=(count, len(values)))
        draws[start:start + count] = values[idx].mean(axis=(1, 2))
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def intervals_overlap(a_low: float, a_high: float, b_low: float, b_high: float) -> bool:
    return not (a_low > b_high or b_low > a_high)


def _feature_one(image: np.ndarray) -> np.ndarray:
    return handcrafted_features(image)


def _feature_path(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return np.full(FEATURE_LENGTH, np.nan, np.float32)
    return handcrafted_features(image)


def features_for_images(images: Sequence[np.ndarray], jobs: int) -> np.ndarray:
    return np.stack(joblib.Parallel(n_jobs=jobs, prefer="threads", batch_size=16)(
        joblib.delayed(_feature_one)(im) for im in images))


def clean_feature_matrix(data: Path, rows: pd.DataFrame, jobs: int) -> np.ndarray:
    """Handcrafted features for Fashionpedia rows, cached outside git."""
    rows = rows[rows["source"] == "fashionpedia"].reset_index(drop=True)
    files = rows["file"].astype(str).to_numpy(dtype=str)
    cache = data / "handcrafted_features_fashionpedia.npz"
    if cache.exists():
        # Older local runs stored the same file names as an object array.  This cache is
        # generated from labels.csv by this script; rewrite it as plain Unicode below.
        z = np.load(cache, allow_pickle=True)
        if z["files"].tolist() == files.tolist() and z["X"].shape == (len(files), FEATURE_LENGTH):
            print(f"features from cache {cache}", flush=True)
            X = z["X"]
            if z["files"].dtype.kind == "O":
                np.savez_compressed(cache, X=X, files=files)
            return X
    paths = [data / "crops" / f for f in files]
    start = time.perf_counter()
    X = np.stack(joblib.Parallel(n_jobs=jobs, batch_size=64)(
        joblib.delayed(_feature_path)(p) for p in paths))
    bad = np.isnan(X).any(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} Fashionpedia crops could not be read")
    np.savez_compressed(cache, X=X, files=files)
    print(f"extracted clean Fashionpedia features in {time.perf_counter() - start:.0f}s",
          flush=True)
    return X


def _task_split(rows: pd.DataFrame, X: np.ndarray, task: str) -> dict[str, tuple]:
    out = {}
    for split in ("train", "val", "test"):
        take = (rows["split"] == split) & (rows[f"use_{task}"].astype(int) == 1)
        idx = np.flatnonzero(take.to_numpy())
        out[split] = (X[idx], rows.iloc[idx][task].astype(str).to_numpy())
    return out


def fit_svm(d: dict[str, tuple], task: str) -> tuple[object, dict]:
    """Choose existing experiment's grid on validation; never inspect test labels."""
    best = None
    for c, gamma in SVM_GRID[task]:
        model = make_pipeline(StandardScaler(), SVC(C=c, gamma=gamma, kernel="rbf"))
        model.fit(d["train"][0], d["train"][1])
        score = f1_score(d["val"][1], model.predict(d["val"][0]), average="macro")
        if best is None or score > best[0]:
            best = score, model, {"C": c, "gamma": gamma}
    return best[1], best[2]


def load_expected_clean_results(path: Path) -> dict[str, dict]:
    rows = pd.read_csv(path)
    rows = rows[rows["model"] == "SVM (handcrafted)"]
    return {r.task: {"accuracy": float(r.accuracy), "macro_f1": float(r.macro_f1)}
            for r in rows.itertuples()}


def rebuild_svms(data: Path, labels: pd.DataFrame, models_dir: Path, jobs: int,
                  expected_csv: Path) -> tuple[dict[str, object], pd.DataFrame]:
    """Load or recreate both SVMs, then check the untouched clean test split."""
    fp = labels[labels["source"] == "fashionpedia"].reset_index(drop=True)
    X = clean_feature_matrix(data, labels, jobs)
    expected = load_expected_clean_results(expected_csv)
    models, checks = {}, []
    for task in ("category", "pattern"):
        path = models_dir / f"{task}_svm.joblib"
        d = _task_split(fp, X, task)
        if path.exists():
            payload = joblib.load(path)
            model, params = payload["model"], payload.get("params", {})
            print(f"loaded {path}", flush=True)
        else:
            start = time.perf_counter()
            model, params = fit_svm(d, task)
            payload = {"model": model, "classes": sorted(set(d["train"][1])),
                       "params": params,
                       "features": "handcrafted v1 (texture + HOG + aspect)"}
            joblib.dump(payload, path, compress=3)
            print(f"rebuilt {task} SVM in {time.perf_counter() - start:.0f}s: {params}",
                  flush=True)
        pred = model.predict(d["test"][0])
        acc = accuracy_score(d["test"][1], pred)
        f1 = f1_score(d["test"][1], pred, average="macro")
        old = expected[task]
        checks.append({"task": task, "n": len(pred), "accuracy": acc,
                       "reported_accuracy": old["accuracy"],
                       "accuracy_difference": acc - old["accuracy"],
                       "macro_f1": f1, "reported_macro_f1": old["macro_f1"],
                       "macro_f1_difference": f1 - old["macro_f1"],
                       "params": ";".join(f"{k}={v}" for k, v in params.items())})
        models[task] = model
    return models, pd.DataFrame(checks)


def load_cnns(models_dir: Path) -> dict[str, tuple]:
    paths = {
        "category_cnn_v2": models_dir / "category_resnet18_v2.pt",
        "category_cnn_v1": models_dir / "category_resnet18.pt",
        "pattern_cnn": models_dir / "pattern_resnet18.pt",
    }
    loaded = {name: _load(str(path)) for name, path in paths.items()}
    missing = [name for name, value in loaded.items() if value is None]
    if missing:
        raise FileNotFoundError(f"Could not load CNN models: {', '.join(missing)}")
    return loaded


def cnn_predictions(loaded: tuple, images: Sequence[np.ndarray], masks=None,
                    batch_size: int = 32) -> tuple[list[str], list[float]]:
    model, classes = loaded
    labels, confidences = [], []
    masks = [None] * len(images) if masks is None else masks
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch_images = images[start:start + batch_size]
            batch_masks = masks[start:start + batch_size]
            tensors = [to_tensor(garment_crop(im, mask))
                       for im, mask in zip(batch_images, batch_masks)]
            probs = torch.softmax(model(torch.cat(tensors, dim=0)), dim=1)
            conf, idx = probs.max(dim=1)
            labels.extend(classes[int(i)] for i in idx)
            confidences.extend(float(v) for v in conf)
    return labels, confidences


def _prediction_rows(rows: pd.DataFrame, model_name: str, predictions: Sequence[str],
                     confidences: Sequence[float], task: str, condition: str,
                     variant: str, statuses: Sequence[str]) -> list[dict]:
    return [{"file": r.file, "task": task, "model": model_name, "source": r.source,
             "true": getattr(r, task), "prediction": pred, "confidence": conf,
             "condition": condition, "preprocessing": variant, "sheet_status": status}
            for r, pred, conf, status in zip(rows.itertuples(), predictions, confidences,
                                             statuses)]


def evaluate_variant(task: str, rows: pd.DataFrame, images: Sequence[np.ndarray],
                     statuses: Sequence[str], condition: str, variant: str,
                     cnns: dict[str, tuple], svms: dict[str, object], jobs: int,
                     batch_size: int) -> list[dict]:
    records = []
    if task == "category":
        pred, conf = cnn_predictions(cnns["category_cnn_v2"], images,
                                     batch_size=batch_size)
        records += _prediction_rows(rows, "category_cnn_v2", pred, conf, task,
                                    condition, variant, statuses)
        fp = rows["source"].eq("fashionpedia").to_numpy()
        fp_rows = rows[fp].reset_index(drop=True)
        fp_images = [im for im, keep in zip(images, fp) if keep]
        fp_status = [s for s, keep in zip(statuses, fp) if keep]
        pred, conf = cnn_predictions(cnns["category_cnn_v1"], fp_images,
                                     batch_size=batch_size)
        records += _prediction_rows(fp_rows, "category_cnn_v1", pred, conf, task,
                                    condition, variant, fp_status)
        X = features_for_images(fp_images, jobs)
        pred = svms["category"].predict(X).tolist()
        records += _prediction_rows(fp_rows, "category_svm", pred,
                                    [float("nan")] * len(pred), task, condition, variant,
                                    fp_status)
    else:
        pred, conf = cnn_predictions(cnns["pattern_cnn"], images, batch_size=batch_size)
        records += _prediction_rows(rows, "pattern_cnn", pred, conf, task, condition,
                                    variant, statuses)
        X = features_for_images(images, jobs)
        pred = svms["pattern"].predict(X).tolist()
        records += _prediction_rows(rows, "pattern_svm", pred,
                                    [float("nan")] * len(pred), task, condition, variant,
                                    statuses)
    return records


def _expected_group_size(task: str, rows: pd.DataFrame) -> int:
    if task == "category":
        fp = int(rows["source"].eq("fashionpedia").sum())
        return len(rows) + 2 * fp
    return 2 * len(rows)


def _group_complete(checkpoint: pd.DataFrame, task: str, condition: str, variant: str,
                    expected: int) -> bool:
    if checkpoint.empty:
        return False
    take = ((checkpoint["task"] == task) & (checkpoint["condition"] == condition)
            & (checkpoint["preprocessing"] == variant))
    return int(take.sum()) == expected


def evaluate_crop_samples(data: Path, category: pd.DataFrame, pattern: pd.DataFrame,
                          category_background: pd.DataFrame,
                          pattern_background: pd.DataFrame,
                          cnns: dict[str, tuple], svms: dict[str, object], jobs: int,
                          batch_size: int, checkpoint_path: Path) -> pd.DataFrame:
    if checkpoint_path.exists():
        checkpoint = pd.read_csv(checkpoint_path)
    else:
        checkpoint = pd.DataFrame()
    cohorts = (("category", category, category_background),
               ("pattern", pattern, pattern_background))
    for task, rows, background_rows in cohorts:
        originals = {f: cv2.imread(str(data / "crops" / f), cv2.IMREAD_COLOR)
                     for f in rows["file"]}
        if any(im is None for im in originals.values()):
            raise ValueError(f"Unreadable {task} sample crop")
        for condition in CONDITIONS:
            for variant in VARIANTS:
                current_rows = background_rows if variant == "reference_patch_grabcut" else rows
                expected = _expected_group_size(task, current_rows)
                if _group_complete(checkpoint, task, condition, variant, expected):
                    print(f"cached {task:8s} {condition:12s} {variant}", flush=True)
                    continue
                if not checkpoint.empty:
                    stale = ((checkpoint["task"] == task)
                             & (checkpoint["condition"] == condition)
                             & (checkpoint["preprocessing"] == variant))
                    checkpoint = checkpoint[~stale].copy()
                start = time.perf_counter()
                made = [make_variant(originals[f], condition, variant)
                        for f in current_rows["file"]]
                images = [v[0] for v in made]
                statuses = [v[1] for v in made]
                records = evaluate_variant(task, current_rows, images, statuses, condition,
                                           variant, cnns, svms, jobs, batch_size)
                checkpoint = pd.concat([checkpoint, pd.DataFrame(records)], ignore_index=True)
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.to_csv(checkpoint_path, index=False)
                print(f"done {task:8s} {condition:12s} {variant:28s} "
                      f"{time.perf_counter() - start:7.1f}s", flush=True)
    return checkpoint


def _sheet_margin(sheet: ReferencePatch | None) -> np.ndarray | None:
    if sheet is None:
        return None
    short = min(sheet.mask.shape[:2])
    size = max(3, round(0.02 * short) | 1)
    return cv2.dilate(sheet.mask, cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))


def _real_mask_and_patch(image: np.ndarray) -> tuple[np.ndarray, ReferencePatch | None]:
    early = detect_reference_patch(image)
    mask = grabcut_garment(image, sure_background=_sheet_margin(early))
    patch = detect_reference_patch(image, mask)
    if patch is None and early is not None:
        covered = float((mask[early.mask > 0] > 0).mean())
        patch = early if covered < 0.05 else None
    return mask, patch


def evaluate_real_photos(folder: Path, labels_path: Path, cnns: dict[str, tuple],
                         batch_size: int, checkpoint_path: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_path, keep_default_na=False)
    checkpoint = pd.read_csv(checkpoint_path) if checkpoint_path.exists() else pd.DataFrame()
    expected = 2 * (2 * len(labels) + int(labels["pattern"].astype(bool).sum()))
    for condition in CONDITIONS:
        if (not checkpoint.empty
                and int((checkpoint["condition"] == condition).sum()) == expected):
            print(f"cached real photos {condition}", flush=True)
            continue
        images, corrected, masks, statuses = [], [], [], []
        for row in labels.itertuples():
            image = downscale(cv2.imread(str(folder / row.file), cv2.IMREAD_COLOR))
            lit = apply_condition(image, condition)
            mask, patch = _real_mask_and_patch(lit)
            images.append(lit)
            corrected.append(APP_DEFAULT.apply(lit, mask, patch=patch))
            masks.append(mask)
            statuses.append("missing" if patch is None else patch.status)
        for variant, batch in (("raw", images), ("reference_patch", corrected)):
            for task, model_name in (("category", "category_cnn_v2"),
                                     ("category", "category_cnn_v1"),
                                     ("pattern", "pattern_cnn")):
                keep = np.array([bool(getattr(r, task)) for r in labels.itertuples()])
                task_rows = labels[keep].reset_index(drop=True).copy()
                task_rows["source"] = "real"
                task_images = [im for im, yes in zip(batch, keep) if yes]
                task_masks = [m for m, yes in zip(masks, keep) if yes]
                task_status = [s for s, yes in zip(statuses, keep) if yes]
                pred, conf = cnn_predictions(cnns[model_name], task_images, task_masks,
                                             batch_size=batch_size)
                records = _prediction_rows(task_rows, model_name, pred, conf, task,
                                           condition, variant, task_status)
                checkpoint = pd.concat([checkpoint, pd.DataFrame(records)], ignore_index=True)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.to_csv(checkpoint_path, index=False)
        print(f"done real photos {condition}", flush=True)
    return checkpoint


def _views(predictions: pd.DataFrame) -> Iterable[tuple[str, pd.DataFrame]]:
    model = predictions["model"].iloc[0]
    crops = predictions[predictions["source"] != "real"]
    real = predictions[predictions["source"] == "real"]
    if model == "category_cnn_v2" and not crops.empty:
        yield "all", crops
        for source in ("fashionpedia", "products"):
            rows = crops[crops["source"] == source]
            if not rows.empty:
                yield source, rows
    else:
        for source, rows in crops.groupby("source", sort=True):
            yield source, rows
    if not real.empty:
        yield "real", real


def condition_metrics(predictions: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    results = []
    groups = predictions.groupby(["task", "model", "condition", "preprocessing"],
                                  sort=False)
    for (task, model, condition, variant), group in groups:
        for source, view in _views(group):
            correct = (view["true"] == view["prediction"]).to_numpy()
            low, high = bootstrap_accuracy_ci(correct, reps,
                                              stable_seed(task, model, source, condition,
                                                          variant, seed=seed))
            results.append({"scope": "condition", "dataset": "real" if source == "real"
                            else "crops", "task": task, "model": model, "source": source,
                            "condition": condition, "preprocessing": variant,
                            "n": len(view), "correct": int(correct.sum()),
                            "accuracy": float(correct.mean()), "accuracy_ci_low": low,
                            "accuracy_ci_high": high,
                            "macro_f1": f1_score(view["true"], view["prediction"],
                                                 average="macro")})
    return pd.DataFrame(results)


def aggregate_metrics(predictions: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    results = []
    groups = predictions.groupby(["task", "model", "preprocessing"], sort=False)
    for (task, model, variant), group in groups:
        for source, view in _views(group):
            view = view.copy()
            view["correct_value"] = view["true"] == view["prediction"]
            pivot = view.pivot(index="file", columns="condition", values="correct_value")
            pivot = pivot.reindex(columns=CONDITIONS)
            low, high = bootstrap_accuracy_ci(pivot.to_numpy(dtype=float), reps,
                                              stable_seed(task, model, source, variant,
                                                          "aggregate", seed=seed))
            f1s = [f1_score(g["true"], g["prediction"], average="macro")
                   for _, g in view.groupby("condition")]
            results.append({"scope": "mean", "dataset": "real" if source == "real"
                            else "crops", "task": task, "model": model, "source": source,
                            "condition": "mean", "preprocessing": variant,
                            "n": view["file"].nunique(),
                            "correct": int(view["correct_value"].sum()),
                            "accuracy": float(view["correct_value"].mean()),
                            "accuracy_ci_low": low, "accuracy_ci_high": high,
                            "macro_f1": float(np.mean(f1s))})
    return pd.DataFrame(results)


def add_comparison_labels(summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()
    summary["difference_vs_raw"] = "baseline"
    keys = ["dataset", "task", "model", "source"]
    for _, group in summary.groupby(keys):
        raw_full = group[group["preprocessing"] == "raw"]
        if raw_full.empty:
            continue
        raw_full = raw_full.iloc[0]
        for idx, row in group.iterrows():
            if row["preprocessing"] in ("raw", "raw_grabcut_subset"):
                continue
            raw = raw_full
            if row["preprocessing"] == "reference_patch_grabcut":
                subset = group[group["preprocessing"] == "raw_grabcut_subset"]
                if not subset.empty:
                    raw = subset.iloc[0]
            if intervals_overlap(row.accuracy_ci_low, row.accuracy_ci_high,
                                 raw.accuracy_ci_low, raw.accuracy_ci_high):
                label = "overlapping 95% CIs"
            elif row.accuracy > raw.accuracy:
                label = "higher (non-overlapping 95% CIs)"
            else:
                label = "lower (non-overlapping 95% CIs)"
            summary.at[idx, "difference_vs_raw"] = label
    return summary


def metrics_table(predictions: pd.DataFrame, reps: int = BOOTSTRAP_REPS,
                  seed: int = SEED) -> pd.DataFrame:
    condition = condition_metrics(predictions, reps, seed)
    summary = add_comparison_labels(aggregate_metrics(predictions, reps, seed))
    condition["difference_vs_raw"] = ""
    return pd.concat([condition, summary], ignore_index=True)


def add_grabcut_subset_baselines(predictions: pd.DataFrame,
                                 category_background: pd.DataFrame,
                                 pattern_background: pd.DataFrame) -> pd.DataFrame:
    """Duplicate raw predictions on small cohorts for a fair variant-d baseline."""
    pieces = [predictions]
    for task, rows in (("category", category_background), ("pattern", pattern_background)):
        raw = predictions[(predictions["task"] == task)
                          & (predictions["preprocessing"] == "raw")
                          & predictions["file"].isin(set(rows["file"]))].copy()
        raw["preprocessing"] = "raw_grabcut_subset"
        pieces.append(raw)
    return pd.concat(pieces, ignore_index=True)


def main_source(model: str, dataset: str) -> str:
    if dataset == "real":
        return "real"
    return "all" if model == "category_cnn_v2" else "fashionpedia"


def save_accuracy_figure(metrics: pd.DataFrame, path: Path) -> None:
    condition = metrics[(metrics["scope"] == "condition") & (metrics["dataset"] == "crops")]
    models = [m for m in MODEL_LABELS if m in set(condition["model"])]
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), sharey=True)
    axes = axes.ravel()
    x = np.arange(len(CONDITIONS))
    for ax, model in zip(axes, models):
        source = main_source(model, "crops")
        sub = condition[(condition["model"] == model) & (condition["source"] == source)]
        for variant in VARIANTS:
            rows = sub[sub["preprocessing"] == variant].set_index("condition").reindex(CONDITIONS)
            style = {"color": "tab:red"} if variant == "reference_patch_grabcut" else {}
            ax.plot(x, rows["accuracy"], marker="o", linewidth=1.8,
                    label=VARIANT_LABELS[variant], **style)
        subset = (sub[sub["preprocessing"] == "raw_grabcut_subset"]
                  .set_index("condition").reindex(CONDITIONS))
        ax.plot(x, subset["accuracy"], color="tab:red", linestyle="--",
                linewidth=1.8, label=VARIANT_LABELS["raw_grabcut_subset"])
        ax.set_title(MODEL_LABELS[model])
        ax.set_xticks(x, CONDITIONS, rotation=35, ha="right")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.set_ylabel("Accuracy")
    for ax in axes[len(models):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Classification accuracy under simulated lighting")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def worst_conditions(metrics: pd.DataFrame) -> dict[str, str]:
    rows = metrics[(metrics["scope"] == "condition") & (metrics["dataset"] == "crops")
                   & (metrics["preprocessing"] == "raw")
                   & (metrics["condition"] != "original")]
    out = {}
    for model in rows["model"].unique():
        source = main_source(model, "crops")
        sub = rows[(rows["model"] == model) & (rows["source"] == source)]
        out[model] = sub.sort_values(["accuracy", "condition"]).iloc[0]["condition"]
    return out


def save_confusion_figures(predictions: pd.DataFrame, metrics: pd.DataFrame,
                           figures: Path) -> None:
    worst = worst_conditions(metrics)
    for model, condition in worst.items():
        task = predictions[predictions["model"] == model]["task"].iloc[0]
        source = main_source(model, "crops")
        base = predictions[(predictions["model"] == model)
                           & (predictions["condition"] == condition)]
        if source != "all":
            base = base[base["source"] == source]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for ax, variant in zip(axes, ("raw", "reference_patch")):
            rows = base[base["preprocessing"] == variant]
            matrix = confusion_matrix(rows["true"], rows["prediction"],
                                      labels=MODEL_CLASSES[task], normalize="true")
            ConfusionMatrixDisplay(matrix, display_labels=MODEL_CLASSES[task]).plot(
                ax=ax, cmap="Blues", colorbar=False, values_format=".2f")
            ax.set_title(f"{VARIANT_LABELS[variant]} · {condition}")
            ax.tick_params(axis="x", rotation=35)
        fig.suptitle(MODEL_LABELS[model] + ": worst raw condition")
        fig.tight_layout()
        fig.savefig(figures / f"lighting_confusion_{model}.png", dpi=180)
        plt.close(fig)


def save_qualitative_grid(predictions: pd.DataFrame, data: Path, figures: Path) -> None:
    model = "category_cnn_v2"
    condition = worst_conditions_from_predictions(predictions, model)
    sub = predictions[(predictions["model"] == model) & (predictions["condition"] == condition)
                      & predictions["preprocessing"].isin(("raw", "reference_patch"))]
    pivot = sub.pivot(index="file", columns="preprocessing", values="prediction")
    truth = sub.drop_duplicates("file").set_index("file")["true"]
    changed = pivot[pivot["raw"] != pivot["reference_patch"]].index.tolist()
    picks = changed[:4]
    if len(picks) < 4:
        picks += [f for f in pivot.index if f not in picks][:4 - len(picks)]
    fig, axes = plt.subplots(len(picks), 2, figsize=(8, 3.2 * len(picks)))
    axes = np.atleast_2d(axes)
    for row_no, file in enumerate(picks):
        image = cv2.imread(str(data / "crops" / file), cv2.IMREAD_COLOR)
        for col, variant in enumerate(("raw", "reference_patch")):
            shown, _ = make_variant(image, condition, variant)
            rec = sub[(sub["file"] == file) & (sub["preprocessing"] == variant)].iloc[0]
            ok = rec.prediction == rec.true
            title = f"{VARIANT_LABELS[variant]}: {rec.prediction} ({rec.confidence:.2f})"
            axes[row_no, col].imshow(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB))
            axes[row_no, col].set_title(title, color="#2e7d32" if ok else "#b3261e")
            axes[row_no, col].axis("off")
        axes[row_no, 0].set_ylabel(f"true: {truth[file]}")
    fig.suptitle(f"Category CNN v2 examples under {condition} light")
    fig.tight_layout()
    fig.savefig(figures / "lighting_classification_examples.png", dpi=180)
    plt.close(fig)


def worst_conditions_from_predictions(predictions: pd.DataFrame, model: str) -> str:
    rows = predictions[(predictions["model"] == model)
                       & (predictions["preprocessing"] == "raw")
                       & (predictions["condition"] != "original")]
    scores = rows.groupby("condition").apply(
        lambda g: float((g["true"] == g["prediction"]).mean()), include_groups=False)
    return str(scores.sort_values().index[0])


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def sample_count_lines(category: pd.DataFrame, pattern: pd.DataFrame,
                       category_background: pd.DataFrame,
                       pattern_background: pd.DataFrame) -> list[str]:
    lines = ["### Evaluation sample", "",
             "Seed 42, unique test images only. Category counts:", "",
             "| Source | Class | n |", "|---|---|---:|"]
    counts = category.groupby(["source", "category"]).size()
    for (source, label), n in counts.items():
        lines.append(f"| {source} | {label} | {n} |")
    lines += ["", f"Category total: **{len(category)}**. The product test split has only "
              f"**{counts.get(('products', 'skirt'), 0)} skirts** and "
              f"**{counts.get(('products', 'sweater'), 0)} sweaters**, so these strata fall "
              "short of 40 and no images are duplicated.", "",
              "Pattern counts (Fashionpedia only):", "",
              "| Class | n |", "|---|---:|"]
    for label, n in pattern.groupby("pattern").size().items():
        lines.append(f"| {label} | {n} |")
    lines += ["", f"Pattern total: **{len(pattern)}**.", "",
              "The expensive reference-sheet + GrabCut variant uses a second seed-42 "
              f"stratified cohort: **{len(category_background)} category images** "
              f"({BACKGROUND_PER_STRATUM} per class per source) and "
              f"**{len(pattern_background)} pattern images** "
              f"({BACKGROUND_PER_STRATUM} per class). Its raw baseline is recomputed on "
              "the same files; a–c retain the 608/240 cohorts."]
    return lines


def markdown_report(metrics: pd.DataFrame, clean: pd.DataFrame, category: pd.DataFrame,
                    pattern: pd.DataFrame, category_background: pd.DataFrame,
                    pattern_background: pd.DataFrame) -> str:
    summary = metrics[(metrics["scope"] == "mean") & (metrics["dataset"] == "crops")]
    condition = metrics[(metrics["scope"] == "condition") & (metrics["dataset"] == "crops")]
    lines = ["# Lighting classification: raw vs DIP preprocessing", "",
             "Accuracy is the mean over all nine lighting conditions. The 95% confidence "
             "interval bootstraps images (2,000 repetitions); macro F1 is the mean of the "
             "nine condition-level macro F1 scores. A change is called higher or lower only "
             "when its interval does not overlap the raw interval.", "",
             "| Task / model | Source | Preprocessing | n | Accuracy (95% CI) | Macro F1 | "
             "vs raw | Worst condition (accuracy) |",
             "|---|---|---|---:|---:|---:|---|---|"]
    for row in summary.itertuples():
        worst = condition[(condition["model"] == row.model)
                          & (condition["source"] == row.source)
                          & (condition["preprocessing"] == row.preprocessing)]
        worst = worst[worst["condition"] != "original"].sort_values("accuracy").iloc[0]
        lines.append(f"| {MODEL_LABELS[row.model]} | {row.source} | "
                     f"{VARIANT_LABELS[row.preprocessing]} | {row.n} | {_pct(row.accuracy)} "
                     f"({_pct(row.accuracy_ci_low)}–{_pct(row.accuracy_ci_high)}) | "
                     f"{row.macro_f1:.3f} | {row.difference_vs_raw} | "
                     f"{worst.condition} ({_pct(worst.accuracy)}) |")
    lines += ["", "### Rebuilt SVM clean-test check", "",
              "The earlier classifier comparison table is read-only; it was not overwritten.",
              "", "| Task | n | Rebuilt accuracy | Earlier | Difference | Rebuilt macro F1 | "
              "Earlier | Difference |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in clean.itertuples():
        lines.append(f"| {row.task} | {row.n} | {row.accuracy:.4f} | "
                     f"{row.reported_accuracy:.4f} | {row.accuracy_difference:+.4f} | "
                     f"{row.macro_f1:.4f} | {row.reported_macro_f1:.4f} | "
                     f"{row.macro_f1_difference:+.4f} |")
    lines += ["", *sample_count_lines(category, pattern, category_background,
                                        pattern_background), "",
              "### Notes and limitations", "",
              "- White Patch on the whole image is the selected no-sheet comparison. In the "
              "color ablation, no correction was the best no-sheet option overall across all "
              "conditions; White Patch was useful for specific color casts/backgrounds.",
              "- The light changes are synthetic. They isolate robustness but do not replace "
              "photos captured under several real lamps.",
              "- The CNNs were trained on raw crops and were not retrained for corrected or "
              "background-removed images, so preprocessing moves them away from their training "
              "distribution.",
              "- Fashionpedia garments are usually worn by people; the product photos and our "
              "own photos are closer to the flat/hanging app use case.",
              "- The real-photo set contains only 20 garments (19 with a pattern label); its "
              "results are reported as counts and are indicative only."]
    return "\n".join(lines) + "\n"


def real_markdown(metrics: pd.DataFrame) -> list[str]:
    rows = metrics[(metrics["scope"] == "condition") & (metrics["dataset"] == "real")]
    lines = ["", "### Real photos: counts under simulated light", "",
             "| Model | Condition | Raw | Reference sheet |", "|---|---|---:|---:|"]
    for model in rows["model"].unique():
        for condition in CONDITIONS:
            sub = rows[(rows["model"] == model) & (rows["condition"] == condition)]
            raw = sub[sub["preprocessing"] == "raw"].iloc[0]
            cor = sub[sub["preprocessing"] == "reference_patch"].iloc[0]
            lines.append(f"| {MODEL_LABELS[model]} | {condition} | "
                         f"{raw.correct}/{raw.n} | {cor.correct}/{cor.n} |")
    return lines


def validate_inputs(data: Path, models: Path, real_photos: Path, real_labels: Path) -> None:
    needed = [data / "labels.csv", data / "crops", models / "category_resnet18_v2.pt",
              models / "category_resnet18.pt", models / "pattern_resnet18.pt",
              real_photos, real_labels, ROOT / "reports/tables/classifier_comparison.csv"]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data/processed/stylematch_data_v2")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--real-photos", type=Path, default=ROOT / "data/raw/real_photos")
    ap.add_argument("--real-labels", type=Path, default=ROOT / "data/real_photos_labels.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    validate_inputs(args.data, args.models, args.real_photos, args.real_labels)
    args.models.mkdir(parents=True, exist_ok=True)
    tables, figures = args.out / "tables", args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(args.data / "labels.csv")
    category, pattern = sample_sets(labels, args.seed)
    category_background, pattern_background = background_sample_sets(category, pattern,
                                                                      args.seed)
    print(f"category sample {len(category)}, pattern sample {len(pattern)}; "
          f"GrabCut subsets {len(category_background)}/{len(pattern_background)}", flush=True)
    svms, clean = rebuild_svms(args.data, labels, args.models, args.jobs,
                                tables / "classifier_comparison.csv")
    cnns = load_cnns(args.models)
    checkpoint = args.data.parent / "lighting_classification_predictions.csv"
    crop_predictions = evaluate_crop_samples(
        args.data, category, pattern, category_background, pattern_background, cnns, svms,
        args.jobs, args.batch_size, checkpoint)
    real_checkpoint = args.data.parent / "lighting_classification_real_predictions.csv"
    real_predictions = evaluate_real_photos(args.real_photos, args.real_labels, cnns,
                                             args.batch_size, real_checkpoint)
    crop_predictions = add_grabcut_subset_baselines(
        crop_predictions, category_background, pattern_background)
    predictions = pd.concat([crop_predictions, real_predictions], ignore_index=True)
    metrics = metrics_table(predictions, args.bootstrap, args.seed)
    metrics.to_csv(tables / "lighting_classification.csv", index=False)
    report = markdown_report(metrics, clean, category, pattern, category_background,
                             pattern_background)
    report += "\n".join(real_markdown(metrics)) + "\n"
    (tables / "lighting_classification.md").write_text(report, encoding="utf-8")
    save_accuracy_figure(metrics, figures / "lighting_classification_accuracy.png")
    save_confusion_figures(crop_predictions, metrics, figures)
    save_qualitative_grid(crop_predictions, args.data, figures)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
