"""How well do the classifiers work on our own photos?

Runs the app's Analyze pipeline (segmentation, white sheet, prediction) on each photo
listed in ``data/real_photos_labels.csv`` (``file,category,pattern,description``; an
empty pattern means "not one of our pattern classes", that photo then only counts for
the category) and compares the prediction with the true label:

    python src/experiments/real_photo_eval.py                       # models/ as the app uses it
    python src/experiments/real_photo_eval.py --models models/v2    # another model folder
    python src/experiments/real_photo_eval.py --models models --models models/v2   # compare

The photos are not in git (``data/raw/real_photos/``, from the team Drive). These photos
are only used for testing, never for training. Writes
``reports/tables/real_photo_eval.{csv,md}`` (one row per photo and model folder) and
prints the accuracy per model folder.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "app"))

import cv2  # noqa: E402


def load_labels(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def evaluate(photos: Path, labels: list[dict], model_dir: Path) -> list[dict]:
    os.environ["STYLEMATCH_MODEL_DIR"] = str(model_dir)
    from stylematch.classification import predict as P
    P._load.cache_clear()
    import services

    rows = []
    for item in labels:
        image = cv2.imread(str(photos / item["file"]))
        if image is None:
            print(f"  missing photo {item['file']}, skipped")
            continue
        a = services.analyze(services.downscale(image))
        p = a.prediction
        name = str(model_dir.relative_to(ROOT) if model_dir.is_relative_to(ROOT) else model_dir)
        if model_dir == (ROOT / "models").resolve():
            name = f"models (used by the app: {P.model_path('category').name if P.model_path('category') else '-'}, " \
                   f"{P.model_path('pattern').name if P.model_path('pattern') else '-'})"
        rows.append({
            "models": name,
            "file": item["file"], "description": item["description"],
            "true_category": item["category"], "pred_category": p.category or "",
            "category_conf": round(p.category_confidence or 0.0, 2),
            "true_pattern": item["pattern"], "pred_pattern": p.pattern or "",
            "pattern_conf": round(p.pattern_confidence or 0.0, 2),
            "sheet_found": a.sheet is not None,
        })
    return rows


def summary(rows: list[dict]) -> tuple[int, int, int, int]:
    cat_ok = sum(r["pred_category"] == r["true_category"] for r in rows)
    with_pattern = [r for r in rows if r["true_pattern"]]
    pat_ok = sum(r["pred_pattern"] == r["true_pattern"] for r in with_pattern)
    return cat_ok, len(rows), pat_ok, len(with_pattern)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photos", type=Path, default=ROOT / "data/raw/real_photos")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/real_photos_labels.csv")
    ap.add_argument("--models", type=Path, action="append",
                    help="model folder (repeat to compare); default models/")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/tables")
    args = ap.parse_args(argv)

    labels = load_labels(args.labels)
    all_rows, lines = [], ["## Real photo test (our own photos, never used for training)", "",
                           "| Models | Category correct | Pattern correct |", "|---|---:|---:|"]
    for model_dir in args.models or [ROOT / "models"]:
        model_dir = model_dir.resolve()
        print(f"=== {model_dir} ===")
        rows = evaluate(args.photos, labels, model_dir)
        if not rows:
            print("no photos found")
            return 1
        for r in rows:
            c = "ok " if r["pred_category"] == r["true_category"] else "X  "
            p = ("ok " if r["pred_pattern"] == r["true_pattern"] else "X  ") if r["true_pattern"] else "-  "
            print(f"  {r['file']:13s} {c}{r['pred_category']:8s} ({r['category_conf']:.2f})"
                  f"  {p}{r['pred_pattern']:8s} ({r['pattern_conf']:.2f})  {r['description']}")
        cat_ok, n, pat_ok, n_pat = summary(rows)
        print(f"  category {cat_ok}/{n}   pattern {pat_ok}/{n_pat}")
        lines.append(f"| {rows[0]['models']} | {cat_ok}/{n} ({cat_ok / n:.0%}) "
                     f"| {pat_ok}/{n_pat} ({pat_ok / max(n_pat, 1):.0%}) |")
        all_rows += rows

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "real_photo_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    (args.out / "real_photo_eval.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
