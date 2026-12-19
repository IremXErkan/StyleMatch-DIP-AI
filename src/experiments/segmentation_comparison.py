"""Segmentation comparison: our methods against human-made masks (report 6.1).

Four methods are compared on the Fashionpedia sample made by
``fashionpedia_masks.py`` (garment crops with masks drawn by people):

* Otsu                  ``otsu_segment``      LAB distance to the border color + Otsu
* GrabCut               ``grabcut_segment``   rectangle initialisation (original)
* GrabCut, real photos  ``grabcut_garment``   the app's version (border, hanger)
* U²-Net (rembg)        ``rembg_segment`` with a ``u2net`` session

Metrics per image: IoU, boundary F-score (boundary pixels matched within
``--tolerance`` px, default 3) and the runtime of the call on this CPU (each
method runs once untimed first, so model loading is not counted). The
summary gives mean ± standard deviation (ddof=1) per method, overall and per
category. If U²-Net cannot run, the reason is printed and written into the
table instead of leaving the method out silently.

Fashionpedia garments are worn by people, in street and catalogue photos; our
own photos show garments lying flat or on a hanger. Our photos have no
reference masks, so they appear only in a qualitative figure (each method's
outline over the photo).

Usage (from the repository root):
    python src/experiments/fashionpedia_masks.py          # once: crops and masks
    python src/experiments/segmentation_comparison.py
    python src/experiments/segmentation_comparison.py --figures-only   # from the raw CSV

Outputs:
    reports/tables/segmentation_comparison.csv and .md     summary
    reports/tables/segmentation_comparison_raw.csv         one row per image and method
    reports/figures/segmentation_iou_bars.png              mean IoU, every image as a dot
    reports/figures/segmentation_examples.png              best, typical, worst cases
    reports/figures/segmentation_own_photos.png            our photos, outlines only
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import sys
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from stylematch import palette  # noqa: E402
from stylematch.evaluation.segmentation import boundary_f_score, iou  # noqa: E402
from stylematch.preprocessing.segmentation import (grabcut_garment,  # noqa: E402
                                                   grabcut_segment, otsu_segment,
                                                   rembg_segment)

log = logging.getLogger("segmentation_comparison")

DATA = ROOT / "data" / "processed" / "fashionpedia_seg"
PHOTO_DIRS = [ROOT / "data" / "test_conditions", ROOT / "data" / "raw" / "real_photos"]
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 42
OWN_PHOTO_SIDE = 512          # the app's processing size (services.MAX_SIDE)

U2NET = "U²-Net (rembg)"
METHOD_ORDER = ["Otsu", "GrabCut", "GrabCut, real photos", U2NET]


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------

def build_methods() -> tuple[dict[str, Callable], dict[str, str]]:
    """The methods that can run here, and the reason for any that can not."""
    methods: dict[str, Callable] = {
        "Otsu": otsu_segment,
        "GrabCut": grabcut_segment,
        "GrabCut, real photos": grabcut_garment,
    }
    problems: dict[str, str] = {}
    try:
        from rembg import new_session
        session = new_session("u2net")
        methods[U2NET] = lambda img: rembg_segment(img, session=session)
    except BaseException as exc:  # noqa: BLE001 - rembg exits via SystemExit without a backend
        problems[U2NET] = f"{type(exc).__name__}: {exc}".strip().splitlines()[0]
        log.error("U²-Net (rembg) can not run: %s", problems[U2NET])
    return methods, problems


def run_method(fn: Callable, img: np.ndarray) -> tuple[np.ndarray, float]:
    cv2.setRNGSeed(SEED)
    t0 = time.perf_counter()
    mask = fn(img)
    return mask, (time.perf_counter() - t0) * 1000


def cpu_name() -> str:
    name = ""
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return f"{name or platform.processor() or 'unknown CPU'}, {os.cpu_count()} logical cores"


# ---------------------------------------------------------------------------
# Fashionpedia run and summary
# ---------------------------------------------------------------------------

def load_sample(data: Path, limit: int | None = None) -> pd.DataFrame:
    samples = pd.read_csv(data / "samples.csv")
    return samples.head(limit) if limit else samples


def read_pair(data: Path, sid: str) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(str(data / "crops" / f"{sid}.jpg"), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(data / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        raise FileNotFoundError(f"crop or mask of {sid} missing in {data}")
    return img, mask


def evaluate(data: Path, samples: pd.DataFrame, methods: dict[str, Callable],
             tolerance: float) -> pd.DataFrame:
    first, _ = read_pair(data, samples.iloc[0]["id"])
    for fn in methods.values():                    # warm-up: model loading, caches
        run_method(fn, first)
    rows = []
    for i, s in enumerate(samples.itertuples(), 1):
        img, truth = read_pair(data, s.id)
        for name, fn in methods.items():
            pred, ms = run_method(fn, img)
            rows.append({"id": s.id, "category": s.category, "method": name,
                         "iou": iou(pred, truth),
                         "boundary_f": boundary_f_score(pred, truth, tolerance),
                         "runtime_ms": ms, "pred_share": float((pred > 0).mean())})
        if i % 20 == 0 or i == len(samples):
            log.info("%d/%d images", i, len(samples))
    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean and std per method, over all images and per category."""
    def agg(df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("method", sort=False)
        out = pd.DataFrame({
            "n": g["iou"].count(),
            "iou_mean": g["iou"].mean(), "iou_std": g["iou"].std(),
            "boundary_f_mean": g["boundary_f"].mean(), "boundary_f_std": g["boundary_f"].std(),
            "runtime_ms_mean": g["runtime_ms"].mean(), "runtime_ms_std": g["runtime_ms"].std(),
        })
        return out.reset_index()
    parts = [agg(raw).assign(category="all")]
    for cat in sorted(raw["category"].unique()):
        parts.append(agg(raw[raw["category"] == cat]).assign(category=cat))
    out = pd.concat(parts, ignore_index=True)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    out["_cat"] = out["category"] != "all"
    out["_m"] = out["method"].map(order)
    out = out.sort_values(["_cat", "category", "_m"]).drop(columns=["_cat", "_m"])
    return out[["category", "method", "n", "iou_mean", "iou_std", "boundary_f_mean",
                "boundary_f_std", "runtime_ms_mean", "runtime_ms_std"]]


def pm(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def markdown(summary: pd.DataFrame, problems: dict[str, str], n_images: int,
             tolerance: float, cpu: str, crop_note: str) -> str:
    overall = summary[summary["category"] == "all"]
    lines = [
        "# Segmentation comparison against Fashionpedia reference masks",
        "",
        f"{n_images} garment crops from the Fashionpedia validation set (masks drawn by "
        f"people), {crop_note}. Mean ± standard deviation over the images. Boundary F: "
        f"boundary pixels matched within {tolerance:g} px. Runtime: one call on {cpu}.",
        "",
        "Fashionpedia garments are worn by people; our own photos show garments lying flat "
        "or on a hanger, so these numbers are a proxy for our use case.",
        "",
        "| Method | IoU | Boundary F | Runtime (ms) |",
        "|---|---:|---:|---:|",
    ]
    for r in overall.itertuples():
        lines.append(f"| {r.method} | {pm(r.iou_mean, r.iou_std)} | "
                     f"{pm(r.boundary_f_mean, r.boundary_f_std)} | "
                     f"{pm(r.runtime_ms_mean, r.runtime_ms_std, 0)} |")
    for name, reason in problems.items():
        lines.append(f"| {name} | could not run | could not run | {reason} |")

    per_cat = summary[summary["category"] != "all"]
    methods = [m for m in METHOD_ORDER if m in set(per_cat["method"])]
    for metric, title in (("iou", "IoU"), ("boundary_f", "Boundary F")):
        lines += ["", f"## {title} per category", "",
                  "| Category | n | " + " | ".join(methods) + " |",
                  "|---|---:|" + "---:|" * len(methods)]
        for cat, sub in per_cat.groupby("category"):
            sub = sub.set_index("method")
            cells = [pm(sub.loc[m, f"{metric}_mean"], sub.loc[m, f"{metric}_std"])
                     for m in methods]
            lines.append(f"| {cat} | {int(sub['n'].iloc[0])} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 12,
        "axes.edgecolor": palette.BORDER,
        "axes.labelcolor": palette.TEXT,
        "axes.titlecolor": palette.TEXT,
        "axes.titlesize": 14,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "xtick.color": palette.TEXT,
        "ytick.color": palette.TEXT_SECONDARY,
        "text.color": palette.TEXT,
        "figure.facecolor": palette.SURFACE,
        "axes.facecolor": palette.SURFACE,
        "savefig.facecolor": palette.SURFACE,
        "svg.fonttype": "none",
    })
    return plt


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def outline(image_bgr: np.ndarray, mask: np.ndarray, color: str = palette.ACCENT) -> np.ndarray:
    """RGB image with the mask's outline: a white halo under a colored line,
    so it stays visible on dark and light garments when projected."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    t = max(2, round(max(rgb.shape[:2]) / 160))
    cv2.drawContours(rgb, contours, -1, (255, 255, 255), t + 2 * max(1, t // 2),
                     cv2.LINE_AA)
    cv2.drawContours(rgb, contours, -1, _hex_to_rgb(color), t, cv2.LINE_AA)
    return rgb


def bars_figure(raw: pd.DataFrame, problems: dict[str, str], out: Path) -> None:
    plt = _style()
    methods = [m for m in METHOD_ORDER if m in set(raw["method"])]
    means = [raw.loc[raw["method"] == m, "iou"].mean() for m in methods]
    best = methods[int(np.argmax(means))]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    rng = np.random.default_rng(SEED)
    for x, (m, mean) in enumerate(zip(methods, means)):
        vals = raw.loc[raw["method"] == m, "iou"].to_numpy()
        ax.bar(x, mean, width=0.62, color=palette.ACCENT if m == best else palette.NEUTRAL_MARK,
               zorder=1)
        ax.scatter(x + rng.uniform(-0.22, 0.22, len(vals)), vals, s=11,
                   color=palette.TEXT, alpha=0.45, linewidths=0, zorder=2)
        ax.text(x, 1.03, f"{mean:.2f}", ha="center", va="bottom", fontsize=14,
                fontweight="bold", color=palette.TEXT)
    ax.set_xticks(range(len(methods)), methods, fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("IoU with the reference mask")
    ax.grid(axis="y", color=palette.BORDER, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0)
    n = raw["id"].nunique()
    ax.set_title("Segmentation quality on Fashionpedia garments (masks drawn by people)",
                 pad=24)
    note = (f"Bars: mean IoU over {n} garment crops; dots: single images. "
            "Fashionpedia garments are worn by people.")
    if problems:
        note += " Not run: " + ", ".join(problems) + "."
    fig.text(0.01, 0.01, note, fontsize=10, color=palette.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def pick_examples(raw: pd.DataFrame, per_group: int = 2) -> list[tuple[str, str]]:
    """(group, id) for the best, typical (closest to the median) and worst
    images by their mean IoU over the methods."""
    score = raw.groupby("id")["iou"].mean().sort_values()
    med = score.median()
    typical = (score - med).abs().sort_values().index[:per_group]
    best = score.index[::-1][:per_group]
    worst = score.index[:per_group]
    return ([("best", i) for i in best] + [("typical", i) for i in typical]
            + [("worst", i) for i in worst])


def examples_figure(raw: pd.DataFrame, data: Path, out: Path) -> None:
    plt = _style()
    methods = [m for m in METHOD_ORDER if m in set(raw["method"])]
    picks = pick_examples(raw)
    cols = 1 + len(methods)
    fig, axes = plt.subplots(len(picks), cols, figsize=(2.6 * cols + 0.6, 2.9 * len(picks)))
    preds = _recompute_masks(data, [i for _, i in picks], methods)
    for r, (group, sid) in enumerate(picks):
        img, truth = read_pair(data, sid)
        cells = [("Reference (people)", outline(img, truth, palette.SUCCESS), None)]
        for m in methods:
            v = raw[(raw["id"] == sid) & (raw["method"] == m)]["iou"].iloc[0]
            cells.append((m, outline(img, preds[sid][m]), v))
        for c, (title, rgb, v) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=12, loc="center")
            if v is not None:
                ax.text(0.03, 0.97, f"IoU {v:.2f}", transform=ax.transAxes, fontsize=11,
                        va="top", fontweight="bold", color=palette.TEXT,
                        bbox={"facecolor": palette.SURFACE, "edgecolor": "none",
                              "pad": 2, "alpha": 0.9})
        cat = raw.loc[raw["id"] == sid, "category"].iloc[0]
        axes[r, 0].set_ylabel(f"{group}\n{cat}", fontsize=12, rotation=0, ha="right",
                              va="center", labelpad=8)
    fig.suptitle("Fashionpedia examples: best, typical and worst cases (mean IoU over the "
                 "methods)", x=0.01, ha="left", fontsize=15, fontweight="semibold")
    fig.text(0.01, 0.005, "Green: reference mask drawn by people. Terracotta: each method's "
             "mask. The person and other garments count as background.",
             fontsize=10, color=palette.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _recompute_masks(data: Path, ids: list[str], method_names: list[str]) -> dict:
    """Masks for a few images (the raw CSV keeps only the scores)."""
    methods, _ = build_methods()
    out = {}
    for sid in ids:
        img, _ = read_pair(data, sid)
        out[sid] = {m: run_method(methods[m], img)[0] for m in method_names if m in methods}
    return out


def own_photos(dirs: list[Path], n: int) -> list[Path]:
    photos = []
    for d in dirs:
        if d.is_dir():
            photos += sorted(p for p in d.iterdir() if p.suffix.lower() in PHOTO_TYPES)
    if len(photos) <= n:
        return photos
    idx = np.linspace(0, len(photos) - 1, n).round().astype(int)
    return [photos[i] for i in idx]


def own_photos_figure(photos: list[Path], methods: dict[str, Callable], out: Path) -> None:
    """Rows: our photos; columns: each method's outline. GrabCut for real photos
    gets the white sheet as sure background, as in the app."""
    sys.path.insert(0, str(ROOT / "src" / "app"))
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    import services                                   # the app's loader and sheet finder

    plt = _style()
    names = [m for m in METHOD_ORDER if m in methods]
    rows = []
    for p in photos:
        img = services.downscale(services.decode_image(p.read_bytes()), OWN_PHOTO_SIDE)
        sheet = services.sheet_margin(services.early_sheet(img))
        masks = {}
        for m in names:
            fn = methods[m]
            if m == "GrabCut, real photos":
                fn = lambda x, s=sheet: grabcut_garment(x, s)   # noqa: E731
            masks[m] = run_method(fn, img)[0]
        rows.append((p, img, masks))
    ratios = [img.shape[0] / img.shape[1] for _, img, _ in rows]   # rows keep their shape
    w = 3.0
    fig, axes = plt.subplots(len(rows), 1 + len(names),
                             figsize=(w * (1 + len(names)) + 0.8, w * sum(ratios) + 1.2),
                             gridspec_kw={"height_ratios": ratios}, squeeze=False)
    for r, (p, img, masks) in enumerate(rows):
        cells = [("Photo", cv2.cvtColor(img, cv2.COLOR_BGR2RGB))]
        cells += [(m, outline(img, masks[m])) for m in names]
        for c, (title, rgb) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=12, loc="center")
        axes[r, 0].set_ylabel(p.stem, fontsize=11, rotation=0, ha="right", va="center",
                              labelpad=8)
    fig.suptitle("Our own photos: each method's garment outline (no reference masks)",
                 x=0.01, ha="left", fontsize=15, fontweight="semibold")
    fig.text(0.01, 0.005, "Qualitative only. GrabCut, real photos gets the detected white "
             "sheet as sure background, as in the app.", fontsize=10,
             color=palette.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--photos", type=Path, action="append",
                    help="folder with our own photos (repeatable; default "
                         "data/test_conditions and data/raw/real_photos)")
    ap.add_argument("--n-photos", type=int, default=5, help="rows of the own-photo figure")
    ap.add_argument("--tables", type=Path, default=TABLES)
    ap.add_argument("--figures", type=Path, default=FIGURES)
    ap.add_argument("--tolerance", type=float, default=3.0,
                    help="boundary F-score tolerance in pixels")
    ap.add_argument("--limit", type=int, help="only the first N images (quick check)")
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw the summary and figures from the saved raw CSV")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    args.tables.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    raw_csv = args.tables / "segmentation_comparison_raw.csv"
    if not (args.data / "samples.csv").exists():
        print(f"No sample in {args.data}: run src/experiments/fashionpedia_masks.py first")
        return 1

    samples = load_sample(args.data, args.limit)
    methods, problems = build_methods()
    cpu = cpu_name()
    if args.figures_only:
        raw = pd.read_csv(raw_csv)
    else:
        log.info("%d images x %d methods on %s", len(samples), len(methods), cpu)
        raw = evaluate(args.data, samples, methods, args.tolerance)
        raw.to_csv(raw_csv, index=False, float_format="%.5f")

    summary = summarize(raw)
    summary.to_csv(args.tables / "segmentation_comparison.csv", index=False,
                   float_format="%.4f")
    sizes = samples[["width", "height"]].max(axis=1)
    margin = samples["margin"].iloc[0] if "margin" in samples else 0.15
    crop_note = (f"cropped around the garment box with a {margin:.0%} margin, longer side "
                 f"{int(sizes.min())}-{int(sizes.max())} px (median {int(sizes.median())})")
    md = markdown(summary, problems, raw["id"].nunique(), args.tolerance, cpu, crop_note)
    (args.tables / "segmentation_comparison.md").write_text(md, encoding="utf-8")
    print(md)

    bars_figure(raw, problems, args.figures / "segmentation_iou_bars.png")
    examples_figure(raw, args.data, args.figures / "segmentation_examples.png")
    photos = own_photos(args.photos or PHOTO_DIRS, args.n_photos)
    if photos:
        own_photos_figure(photos, methods, args.figures / "segmentation_own_photos.png")
    else:
        log.warning("No own photos found: skipping the own-photo figure")
    for name, reason in problems.items():
        print(f"NOTE: {name} could not run: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
