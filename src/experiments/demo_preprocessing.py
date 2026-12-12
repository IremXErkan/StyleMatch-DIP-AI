"""Visualise the preprocessing pipeline on one clothing photo.

For each lighting condition the figure shows: degraded input, segmentation
mask, corrected garment and its dominant colors, plus the ΔE00 consistency
of the main color before and after correction.

Usage (from the repository root):
    python src/experiments/demo_preprocessing.py path/to/shirt.jpg
    python src/experiments/demo_preprocessing.py path/to/shirt.jpg --method otsu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stylematch.analysis.color import color_consistency, dominant_colors  # noqa: E402
from stylematch.conditions import lighting_conditions  # noqa: E402
from stylematch.preprocessing.illumination import correct_illumination  # noqa: E402
from stylematch.preprocessing.segmentation import apply_mask, segment  # noqa: E402


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def swatch(ax, colors):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    x = 0.0
    for c in colors:
        b, g, r = c.bgr
        ax.add_patch(plt.Rectangle((x, 0), c.ratio, 1, color=(r / 255, g / 255, b / 255)))
        ax.text(x + c.ratio / 2, 0.5, f"{c.name}\n{c.ratio:.0%}", ha="center",
                va="center", fontsize=7,
                color="white" if c.lab[0] < 55 else "black")
        x += c.ratio
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--method", default="grabcut", choices=["otsu", "grabcut", "rembg"])
    parser.add_argument("--max-size", type=int, default=512)
    parser.add_argument("--out", default="reports/figures/demo_preprocessing.png")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Could not read {args.image}")
    scale = args.max_size / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    conditions = lighting_conditions(img)
    fig, axes = plt.subplots(len(conditions), 5, figsize=(13, 2.4 * len(conditions)),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.3, 1.3]})
    raw_colors, fixed_colors = [], []

    for row, (name, cond) in zip(axes, conditions.items()):
        mask = segment(cond, method=args.method)
        fixed = correct_illumination(cond, mask=mask)
        raw_c = dominant_colors(cond, mask)
        fix_c = dominant_colors(fixed, mask)
        raw_colors.append(raw_c)
        fixed_colors.append(fix_c)

        row[0].imshow(rgb(cond)); row[0].set_title(name, fontsize=9)
        row[1].imshow(mask, cmap="gray"); row[1].set_title("mask", fontsize=9)
        row[2].imshow(rgb(apply_mask(fixed, mask))); row[2].set_title("corrected", fontsize=9)
        swatch(row[3], raw_c); row[3].set_title("colors (raw)", fontsize=9)
        swatch(row[4], fix_c); row[4].set_title("colors (corrected)", fontsize=9)
        for ax in row[:3]:
            ax.axis("off")

    before, after = color_consistency(raw_colors), color_consistency(fixed_colors)
    fig.suptitle(f"Main color consistency ΔE00 — before: {before:.2f}   after: {after:.2f}",
                 fontsize=11)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"ΔE00 before: {before:.2f}  after: {after:.2f}")
    print(f"Saved figure to {args.out}")


if __name__ == "__main__":
    main()
