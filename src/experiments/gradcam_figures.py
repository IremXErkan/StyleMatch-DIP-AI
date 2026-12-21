"""Grad-CAM on our real photos: where do the two classifiers look?

Runs the app's Analyze pipeline on every photo in ``data/real_photos_labels.csv``
(same as ``real_photo_eval.py``), then Grad-CAM (Selvaraju et al., 2017) for the
category and the pattern CNN on the classifier's crop of the garment:

    python src/experiments/gradcam_figures.py

Writes

* ``reports/figures/gradcam_real_photos.png``: eight photos (three with a wrong
  category, five right), each as crop, category overlay and pattern overlay;
* ``reports/tables/gradcam_attention.{csv,md}``: for all photos, the share of each
  heat map that falls inside the garment mask, and the mean for photos whose
  category was predicted right or wrong.

Needs the photos (``data/raw/real_photos/``, team Drive) and the CNN models in
``models/``.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "app"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from stylematch import palette  # noqa: E402

FIGURE_PHOTOS = ("sura_4.png", "extra_1.png", "sura_1.png",          # wrong category
                 "asli_2.png", "asli_4.png", "asli_5.png", "sura_2.png", "extra_3.png")
FIELDS = ["file", "description", "true_category", "pred_category", "category_conf",
          "category_correct", "category_attention", "true_pattern", "pred_pattern",
          "pattern_conf", "pattern_attention"]


def load_labels(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def explain_photos(photos: Path, labels: list[dict]) -> tuple[list[dict], dict]:
    """One table row per photo, and the crops and explanations for the figure."""
    import services
    from stylematch.classification import gradcam as G

    rows, shown = [], {}
    for item in labels:
        image = cv2.imread(str(photos / item["file"]))
        if image is None:
            print(f"  missing photo {item['file']}, skipped")
            continue
        a = services.analyze(services.downscale(image))
        ex = G.explain(a.image, a.mask)
        if ex is None or set(ex) != {"category", "pattern"}:
            raise SystemExit("both CNN models are needed in models/")
        cat, pat = ex["category"], ex["pattern"]
        if cat.label != a.prediction.category or pat.label != a.prediction.pattern:
            print(f"  warning: {item['file']} Grad-CAM class differs from the prediction")
        rows.append({
            "file": item["file"], "description": item["description"],
            "true_category": item["category"], "pred_category": cat.label,
            "category_conf": round(cat.confidence, 2),
            "category_correct": cat.label == item["category"],
            "category_attention": round(cat.attention, 3),
            "true_pattern": item["pattern"], "pred_pattern": pat.label,
            "pattern_conf": round(pat.confidence, 2),
            "pattern_attention": round(pat.attention, 3),
        })
        if item["file"] in FIGURE_PHOTOS:
            shown[item["file"]] = (G.crop_pair(a.image, a.mask)[0], cat, pat, item)
        print(f"  {item['file']:13s} category {cat.label:8s} {cat.attention:.0%} on garment"
              f"   pattern {pat.label:8s} {pat.attention:.0%} on garment")
    return rows, shown


def summary(rows: list[dict]) -> list[dict]:
    """Mean attention share for right and wrong category predictions, and all photos."""
    out = []
    for name, group in (("category right", [r for r in rows if r["category_correct"]]),
                        ("category wrong", [r for r in rows if not r["category_correct"]]),
                        ("all photos", rows)):
        if not group:
            continue
        out.append({"photos": name, "n": len(group),
                    "category_attention": float(np.mean([r["category_attention"]
                                                         for r in group])),
                    "pattern_attention": float(np.mean([r["pattern_attention"]
                                                        for r in group]))})
    return out


def markdown(rows: list[dict], means: list[dict]) -> str:
    lines = ["## Grad-CAM: share of the heat map on the garment (real photos)", "",
             "Share of each Grad-CAM heat map (layer4 of the ResNet18) that falls inside "
             "the garment mask, on the classifier's crop of the photo.", "",
             "| Photos | n | Category CNN | Pattern CNN |", "|---|---:|---:|---:|"]
    lines += [f"| {m['photos']} | {m['n']} | {m['category_attention']:.0%} "
              f"| {m['pattern_attention']:.0%} |" for m in means]
    lines += ["", "| Photo | True category | Predicted (conf.) | On garment "
                  "| True pattern | Predicted (conf.) | On garment |",
              "|---|---|---|---:|---|---|---:|"]
    for r in rows:
        lines.append(f"| {r['file']} | {r['true_category']} | {r['pred_category']} "
                     f"({r['category_conf']:.2f}) | {r['category_attention']:.0%} "
                     f"| {r['true_pattern'] or '-'} | {r['pred_pattern']} "
                     f"({r['pattern_conf']:.2f}) | {r['pattern_attention']:.0%} |")
    return "\n".join(lines) + "\n"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": palette.BORDER,
        "axes.titlecolor": palette.TEXT,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "text.color": palette.TEXT,
        "figure.facecolor": palette.SURFACE,
        "axes.facecolor": palette.SURFACE,
        "savefig.facecolor": palette.SURFACE,
    })
    return plt


def figure(shown: dict, path: Path) -> None:
    plt = _style()
    files = [f for f in FIGURE_PHOTOS if f in shown]
    fig, axes = plt.subplots(len(files), 3, figsize=(10.5, 3.3 * len(files)),
                             squeeze=False)
    for row, name in zip(axes, files):
        crop, cat, pat, item = shown[name]
        true_pattern = item["pattern"] or "not in our classes"
        panels = [
            (crop, f"{name[:-4]}\ntrue: {item['category']}, {true_pattern}", palette.TEXT),
            (cat.overlay, f"category: {cat.label} {cat.confidence:.0%}"
                          f" ({'right' if cat.label == item['category'] else 'wrong'})\n"
                          f"on garment {cat.attention:.0%}",
             palette.SUCCESS if cat.label == item["category"] else palette.ACCENT),
            (pat.overlay, f"pattern: {pat.label} {pat.confidence:.0%}"
                          + (f" ({'right' if pat.label == item['pattern'] else 'wrong'})"
                             if item["pattern"] else "")
                          + f"\non garment {pat.attention:.0%}",
             palette.TEXT if not item["pattern"] else
             palette.SUCCESS if pat.label == item["pattern"] else palette.ACCENT),
        ]
        for ax, (image, title, color) in zip(row, panels):
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(title, color=color)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Grad-CAM on our real photos (red = drove the prediction most, "
                 "blue = ignored)", x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photos", type=Path, default=ROOT / "data/raw/real_photos")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/real_photos_labels.csv")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--figures", type=Path, default=ROOT / "reports/figures")
    ap.add_argument("--tables", type=Path, default=ROOT / "reports/tables")
    args = ap.parse_args(argv)
    os.environ["STYLEMATCH_MODEL_DIR"] = str(args.models.resolve())

    t0 = time.time()
    rows, shown = explain_photos(args.photos, load_labels(args.labels))
    if not rows:
        print("no photos found")
        return 1
    means = summary(rows)
    args.tables.mkdir(parents=True, exist_ok=True)
    with open(args.tables / "gradcam_attention.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (args.tables / "gradcam_attention.md").write_text(markdown(rows, means), encoding="utf-8")
    figure(shown, args.figures / "gradcam_real_photos.png")
    print("\n" + markdown(rows, means).split("\n\n| Photo |")[0])
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
