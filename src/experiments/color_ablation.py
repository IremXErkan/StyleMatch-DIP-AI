"""Color-consistency ablation: which illumination correction keeps garment color stable?

Every garment is evaluated under several lighting conditions with every
correction configuration (white balance algorithm x statistics source x gamma x
CLAHE, plus the white-paper reference patch). The synthetic scenes are run
twice, with and without a sheet of white paper in the corner. See
``stylematch.evaluation.color_ablation`` for the metrics.

Inputs (any combination; with none, the synthetic set is used):
    --images "data/photos/*.jpg"   photos, each degraded with lighting_conditions()
    --real-sets data/test_conditions/
                                   our own photos named
                                   <item_id>_<lighting>_<background>.jpg with lighting in
                                   daylight, warm, fluorescent, dim; evaluated as they are,
                                   the daylight photo is the reference
    --aloi-dir path/               ALOI-COL (same object under different illuminant colors)

Usage (from the repository root):
    python src/experiments/color_ablation.py
    python src/experiments/color_ablation.py --real-sets data/test_conditions/
    python src/experiments/color_ablation.py --mask-mode reference --jobs 4

Outputs (deterministic for a given --seed):
    reports/tables/color_ablation_raw.csv
    reports/tables/color_ablation_summary.csv and .md
    reports/figures/color_ablation_bars.png
    reports/figures/color_ablation_conditions.png
    reports/figures/color_ablation_swatches.png          (main slide, --swatch-item)
    reports/figures/color_ablation_swatches_<item>.png   (one per --extra-swatch-items)
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stylematch import palette  # noqa: E402
from stylematch.analysis.color import dominant_colors  # noqa: E402
from stylematch.conditions import all_lighting_conditions  # noqa: E402
from stylematch.evaluation.color_ablation import (APP_DEFAULT, BASELINE,  # noqa: E402
                                                  JND_DELTA_E, best_config,
                                                  MASK_MODES, PAPER_LEVELS,
                                                  CorrectionConfig,
                                                  config_grid,
                                                  condition_breakdown, config_from_row,
                                                  evaluate_item, nearest_delta_e, select,
                                                  summarize, summary_markdown)
from stylematch.preprocessing.reference_patch import detect_reference_patch  # noqa: E402
from stylematch.preprocessing.segmentation import segment  # noqa: E402
from stylematch.synthetic import BACKGROUND_COLORS, split_item_id, synthetic_garments  # noqa: E402

log = logging.getLogger("color_ablation")

PREVIOUS_APP_DEFAULT = CorrectionConfig("shades_of_gray", True, True, "garment")  # before the ablation
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
REAL_LIGHTING = ("daylight", "warm", "fluorescent", "dim")


# ---------------------------------------------------------------------------
# Input sets. Each set is a dict with item, images, reference, source,
# background and paper.
# ---------------------------------------------------------------------------

def _read(path: Path, max_size: int) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        log.warning("Could not read %s, skipping", path)
        return None
    scale = max_size / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def _image_files(pattern: str) -> list[Path]:
    p = Path(pattern)
    paths = sorted(p.iterdir()) if p.is_dir() else sorted(Path(x) for x in glob.glob(pattern))
    return [x for x in paths if x.suffix.lower() in IMAGE_EXTENSIONS]


def synthetic_sets(size: int, backgrounds: list[str], seed: int,
                   papers: tuple[bool, ...] = (False, True)) -> list[dict]:
    sets = []
    for paper in papers:
        items = synthetic_garments(size=size, seed=seed, backgrounds=tuple(backgrounds),
                                   paper=paper)
        for item, (img, _) in items.items():
            sets.append({"item": item, "images": all_lighting_conditions(img),
                         "reference": "original", "source": "synthetic",
                         "background": split_item_id(item)[1],
                         "paper": PAPER_LEVELS[int(paper)]})
    return sets


def _paper_label(image_bgr: np.ndarray, seed: int = 42) -> str:
    """Whether a sheet of white paper is visible in a real photo."""
    cv2.setRNGSeed(seed)
    found = detect_reference_patch(image_bgr, segment(image_bgr)) is not None
    return PAPER_LEVELS[int(found)]


def photo_sets(pattern: str, max_size: int) -> list[dict]:
    sets = []
    for path in _image_files(pattern):
        img = _read(path, max_size)
        if img is not None:
            sets.append({"item": path.stem, "images": all_lighting_conditions(img),
                         "reference": "original", "source": "photo-synthetic",
                         "background": "unknown", "paper": _paper_label(img)})
    return sets


def real_sets(folder: str, max_size: int) -> list[dict]:
    """Group ``<item_id>_<lighting>_<background>.<ext>`` photos by item and background.

    Each (item, background) group is one set; its daylight photo is the
    reference. Groups without a daylight photo are skipped.
    """
    groups: dict[tuple[str, str], dict[str, Path]] = {}
    for path in _image_files(folder):
        parts = path.stem.rsplit("_", 2)
        if len(parts) != 3 or parts[1] not in REAL_LIGHTING:
            log.warning("Unexpected file name %s (want <item>_<lighting>_<background>)",
                        path.name)
            continue
        item, lighting, background = parts
        groups.setdefault((item, background), {})[lighting] = path
    sets = []
    for (item, background), files in sorted(groups.items()):
        if "daylight" not in files or len(files) < 2:
            log.warning("Skipping %s on %s: need a daylight photo and one more",
                        item, background)
            continue
        images = {}
        for lighting in REAL_LIGHTING:
            if lighting in files and (img := _read(files[lighting], max_size)) is not None:
                images[lighting] = img
        # Real photos differ in size slightly; bring them to the reference size.
        h, w = images["daylight"].shape[:2]
        images = {k: cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA)
                  for k, v in images.items()}
        sets.append({"item": f"{item}__{background}", "images": images,
                     "reference": "daylight", "source": "real", "background": background,
                     "paper": _paper_label(images["daylight"])})
    return sets


def aloi_sets(folder: str, max_size: int, reference_hint: str | None) -> list[dict]:
    """ALOI-COL loader that discovers the layout instead of assuming file names.

    Every directory that directly contains two or more images is treated as one
    object seen under different illuminant colors. The reference image is the
    first file whose name contains ``reference_hint``, or else the first file in
    sorted order. The discovered layout is logged so it can be checked.
    """
    root = Path(folder)
    if not root.is_dir():
        log.error("ALOI folder %s not found", folder)
        return []
    sets = []
    for directory in sorted({p.parent for p in root.rglob("*")
                             if p.suffix.lower() in IMAGE_EXTENSIONS}):
        files = _image_files(str(directory))
        if len(files) < 2:
            continue
        ref = next((f for f in files if reference_hint and reference_hint in f.stem), files[0])
        images = {f.stem: img for f in files if (img := _read(f, max_size)) is not None}
        if ref.stem not in images:
            continue
        sets.append({"item": f"aloi_{directory.name}", "images": images,
                     "reference": ref.stem, "source": "aloi", "background": "black",
                     "paper": "without paper"})
    if sets:
        log.info("ALOI: %d objects, e.g. %s with conditions %s (reference %s)",
                 len(sets), sets[0]["item"], list(sets[0]["images"])[:6], sets[0]["reference"])
    else:
        log.warning("ALOI: no folders with two or more images under %s", folder)
    return sets


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def _evaluate(task: tuple[dict, dict]) -> list[dict]:
    data, kwargs = task
    return evaluate_item(data["item"], data["images"], data["reference"],
                         source=data["source"], background=data["background"],
                         paper=data["paper"], **kwargs)


def run(sets: list[dict], modes: list[str], seg_method: str, k: int, seed: int,
        jobs: int, configs: list[CorrectionConfig] | None = None) -> pd.DataFrame:
    tasks = [(data, {"mask_mode": mode, "seg_method": seg_method, "k": k, "seed": seed,
                     "configs": configs})
             for mode in modes for data in sets]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_evaluate, tasks))   # map keeps the input order
    else:
        results = [_evaluate(t) for t in tasks]
    return pd.DataFrame([row for rows in results for row in rows])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

RAW_CSV = "tables/color_ablation_raw.csv"


def save_raw(raw: pd.DataFrame, path: Path) -> None:
    """Full float precision, so ``load_raw`` gives back exactly the same numbers
    and --figures-only reproduces the tables of the run."""
    raw.to_csv(path, index=False)


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[""], float_precision="round_trip")


WHITE_BALANCE_METHODS = list(dict.fromkeys(c.white_balance for c in config_grid()))
_SCENE_KEYS = ["source", "item", "background", "paper", "mask_mode", "condition"]


def update_raw(old: pd.DataFrame, new: pd.DataFrame, white_balance: str) -> pd.DataFrame:
    """Replace the rows of one white-balance method by a fresh run of it.

    Configurations of other methods do not use the sheet, so their results
    cannot change; only the per-scene sheet columns are refreshed for them
    from the new rows.
    """
    kept = old[old["white_balance"] != white_balance].drop(
        columns=["patch_detected", "patch_usable"], errors="ignore")
    sheet = new[_SCENE_KEYS + ["patch_detected", "patch_usable"]].drop_duplicates(_SCENE_KEYS)
    kept = kept.merge(sheet, on=_SCENE_KEYS, how="left", validate="many_to_one")
    if kept["patch_usable"].isna().any():
        raise ValueError("The new run does not cover every scene of the saved results")
    return pd.concat([kept, new], ignore_index=True)[new.columns]


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": palette.BORDER,
        "axes.labelcolor": palette.TEXT,
        "axes.titlecolor": palette.TEXT,
        "axes.titlesize": 14,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "xtick.color": palette.TEXT_SECONDARY,
        "ytick.color": palette.TEXT,
        "text.color": palette.TEXT,
        "figure.facecolor": palette.SURFACE,
        "axes.facecolor": palette.SURFACE,
        "savefig.facecolor": palette.SURFACE,
        "svg.fonttype": "none",
    })
    return plt


def bars_figure(summary: pd.DataFrame, mode: str, paper: str, n_conditions: int, out: Path):
    plt = _style()
    sub = select(summary, mode, paper)
    n_items = int(sub["n_items"].max())
    sub = sub.iloc[::-1]                       # best at the top
    best_label = sub.iloc[-1]["config"]
    colors = [palette.ACCENT if c == best_label else
              palette.TEXT_SECONDARY if b else palette.NEUTRAL_MARK
              for c, b in zip(sub["config"], sub["is_baseline"])]
    fig, ax = plt.subplots(figsize=(10, 0.27 * len(sub) + 1.8))
    y = np.arange(len(sub))
    ax.barh(y, sub["delta_e_ref_mean"], color=colors, height=0.72, edgecolor=palette.SURFACE,
            linewidth=1)
    ax.set_yticks(y, sub["config"], fontsize=9)
    for tick, (c, b) in zip(ax.get_yticklabels(), zip(sub["config"], sub["is_baseline"])):
        if c == best_label or b:
            tick.set_fontweight("bold")
    for yi, (v, c, b) in enumerate(zip(sub["delta_e_ref_mean"], sub["config"],
                                       sub["is_baseline"])):
        if c == best_label or b:
            ax.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=10, fontweight="bold",
                    color=palette.TEXT)
    ax.axvline(JND_DELTA_E, color=palette.TEXT, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(JND_DELTA_E + 0.25, -1.3, "just noticeable (ΔE00 ≈ 2.3)",
            fontsize=9, color=palette.TEXT_SECONDARY, va="bottom",
            bbox={"facecolor": palette.SURFACE, "edgecolor": "none", "pad": 1})
    ax.set_xlabel("Mean ΔE00 to the reference color (lower is better)")
    ax.set_xlim(0, sub["delta_e_ref_mean"].max() * 1.1)
    ax.set_ylim(-1.4, len(sub) - 0.4)
    ax.grid(axis="x", color=palette.BORDER, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Garment color shift under changing light, by correction setting")
    fig.text(0.01, 0.005, f"{n_items} garment scenes {paper} x {n_conditions} degraded lighting "
             f"conditions, {mode} masks. Bold: baseline (gray) and best (terracotta).",
             fontsize=9, color=palette.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def conditions_figure(raw: pd.DataFrame, summary: pd.DataFrame, mode: str, paper: str,
                      out: Path):
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap
    order = list(select(summary, mode, paper)["config"])
    table = condition_breakdown(raw, mode, paper).T.loc[order]
    cmap = LinearSegmentedColormap.from_list(
        "terracotta", [palette.BACKGROUND, "#E9B9A6", palette.ACCENT, palette.ACCENT_DARK])
    fig, ax = plt.subplots(figsize=(9, 0.27 * len(table) + 1.8))
    vmax = float(np.nanpercentile(table.values, 98))
    im = ax.imshow(table.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [c.replace("_", "\n(") + (")" if "_" in c else "") for c in table.columns], fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=9)
    ax.tick_params(length=0)
    baseline_label = BASELINE.label
    for i, cfg in enumerate(table.index):
        if i == 0 or cfg == baseline_label:
            ax.get_yticklabels()[i].set_fontweight("bold")
        for j, v in enumerate(table.values[i]):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color=palette.SURFACE if v > 0.55 * vmax else palette.TEXT)
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which="minor", color=palette.SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("Mean ΔE00 to reference", color=palette.TEXT_SECONDARY)
    bar.outline.set_visible(False)
    ax.set_title(f"Which lights hurt most? Mean ΔE00 per condition ({paper})", pad=28)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def _chip(ax, x, y, size, hex_color):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), size, size, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=hex_color, edgecolor=palette.TEXT_SECONDARY,
                                linewidth=0.8))


def swatches_figure(data: dict, columns: list[tuple[str, CorrectionConfig]], seg_method: str,
                    mask_mode: str, seed: int, k: int, out: Path):
    """Rows = conditions; one column per (title, config): corrected scene + main color.

    The whole corrected scene is shown so the effect on the background is
    visible too; for the reference patch the detected sheet is outlined (terracotta when
    used, the warning color when overexposed and therefore not used).
    """
    plt = _style()
    images, reference = data["images"], data["reference"]
    cv2.setRNGSeed(seed)
    ref_mask = segment(images[reference], method=seg_method)
    ref = dominant_colors(images[reference], ref_mask, k=k, seed=seed)[0]

    rows = []
    for cond, img in images.items():
        if mask_mode == "reference" or cond == reference:
            mask = ref_mask
        else:
            cv2.setRNGSeed(seed)
            mask = segment(img, method=seg_method)
        cells = []
        for _, cfg in columns:
            corrected = cv2.cvtColor(cfg.apply(img, mask), cv2.COLOR_BGR2RGB)
            if cfg.white_balance == "reference_patch":
                patch = detect_reference_patch(img, mask)
                if patch is not None:       # terracotta if used, warning color if overexposed
                    color = palette.ACCENT if patch.usable else palette.WARNING
                    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
                    corrected = corrected.copy()
                    cv2.polylines(corrected, [patch.corners.reshape(-1, 1, 2)], True,
                                  rgb, max(2, img.shape[0] // 80))
            colors = dominant_colors(cfg.apply(img, mask), mask, k=k, seed=seed)
            cells.append((corrected, colors[0], nearest_delta_e(ref.lab, colors)))
        rows.append((cond, cells))

    n, m = len(rows), len(columns)
    h, w = next(iter(images.values())).shape[:2]
    img_w = 1.45 * w / h
    fig_w, fig_h = 1.2 + m * (img_w + 1.55), 1.25 * n + 2.3
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(n, 2 * m, width_ratios=[img_w, 1.55] * m, hspace=0.12, wspace=0.06,
                          left=1.15 / fig_w, right=0.995, top=1 - 1.95 / fig_h, bottom=0.02)
    for r, (cond, cells) in enumerate(rows):
        for c, (img, main, de) in enumerate(cells):
            ax_img = fig.add_subplot(gs[r, 2 * c])
            ax_img.imshow(img)
            ax_img.axis("off")
            ax = fig.add_subplot(gs[r, 2 * c + 1])
            ax.set_xlim(0, 1.55)
            ax.set_ylim(0, 1)
            ax.axis("off")
            _chip(ax, 0.1, 0.14, 0.72, main.hex)
            ok = de <= 5 and main.name == ref.name
            ax.text(0.92, 0.70, main.name, fontsize=12, fontweight="semibold", va="center")
            ax.text(0.92, 0.45, main.hex.upper(), fontsize=9, color=palette.TEXT_SECONDARY,
                    va="center")
            ax.text(0.92, 0.20, f"ΔE {de:.1f}", fontsize=11, va="center",
                    color=palette.SUCCESS if ok else palette.ACCENT, fontweight="semibold")
            if c == 0:
                ax_img.text(-0.06, 0.5, cond, transform=ax_img.transAxes, ha="right",
                            va="center", fontsize=12,
                            fontweight="bold" if cond == reference else "normal")
            if r == 0:
                title, cfg = columns[c]
                ax_img.text(0, 1.42, title, transform=ax_img.transAxes, fontsize=12.5,
                            fontweight="semibold", va="bottom",
                            color=palette.ACCENT if c == m - 1 else palette.TEXT)
                ax_img.text(0, 1.12, "" if cfg.is_baseline else cfg.label,
                            transform=ax_img.transAxes, fontsize=9, va="bottom",
                            color=palette.TEXT_SECONDARY)
    garment, background = split_item_id(data["item"])
    fig.suptitle(f"Detected main color under changing light (reference: {ref.name} "
                 f"{ref.hex.upper()})", x=0.01, y=1 - 0.25 / fig_h, ha="left", va="top",
                 fontsize=15, fontweight="semibold")
    fig.text(0.01, 1 - 0.78 / fig_h,
             f"{garment.replace('_', ' ')} on {background}, {data['paper']}. ΔE00 to the "
             "reference color: green = same name and ΔE ≤ 5, terracotta = clearly different. "
             "Sheet outline: terracotta = used, amber = overexposed (not used).\n"
             f"Best other method (overall) = {columns[2][1].label}: lowest mean ΔE00 "
             "without the white sheet over all garments and backgrounds, the same in every "
             f"scene. App default = {columns[-1][1].label}, as in the live app.",
             fontsize=10, color=palette.TEXT_SECONDARY, va="top", linespacing=1.6)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def swatch_columns(summary: pd.DataFrame, mode: str,
                   paper: str) -> list[tuple[str, CorrectionConfig]]:
    """The same four columns for every scene, chosen without looking at it:

    no correction, the previous app default, the best method without the
    reference patch on the overall results (all garments and backgrounds of
    this paper level), and the current app default.
    """
    best_other = best_config(summary, mode, "all", paper, exclude_patch=True)
    return [("No correction", BASELINE), ("Previous app default", PREVIOUS_APP_DEFAULT),
            ("Best other method (overall)", best_other), ("App default", APP_DEFAULT)]


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", help="glob pattern or folder of garment photos")
    parser.add_argument("--real-sets", help="folder of <item>_<lighting>_<background> photos")
    parser.add_argument("--aloi-dir", help="ALOI-COL folder")
    parser.add_argument("--aloi-ref", help="substring of the ALOI reference file name")
    parser.add_argument("--seg-method", default="grabcut", choices=["grabcut", "otsu"])
    parser.add_argument("--mask-mode", default="both", choices=[*MASK_MODES, "both"],
                        help="per-condition (headline), reference, or both (default)")
    parser.add_argument("--backgrounds", default=",".join(BACKGROUND_COLORS),
                        help="synthetic background types (default: all)")
    parser.add_argument("--synthetic-size", type=int, default=240)
    parser.add_argument("--max-size", type=int, default=512, help="downscale photos to this")
    parser.add_argument("--k", type=int, default=4, help="number of dominant colors")
    parser.add_argument("--paper", default="both", choices=["both", "with", "without"],
                        help="synthetic scenes with/without a sheet of white paper")
    parser.add_argument("--extra-swatch-items", nargs="*", default=["solid_red__gray"],
                        help="more swatch figures, saved as "
                             "color_ablation_swatches_<item>.png")
    parser.add_argument("--swatch-item", default="solid_red__wood",
                        help="item id (or its prefix) for the swatches figure; "
                             "the scene with paper is used when there is one")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", default="reports/")
    parser.add_argument("--figures-only", action="store_true",
                        help="redraw tables and figures from the saved raw CSV")
    parser.add_argument("--only-white-balance", choices=WHITE_BALANCE_METHODS,
                        help="rerun only the configurations of this white-balance method "
                             "and replace their rows in the saved raw CSV "
                             "(e.g. reference_patch after a detector change)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # ΔE in the output on Windows consoles
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    sets = []
    if args.images:
        sets += photo_sets(args.images, args.max_size)
    if args.real_sets:
        sets += real_sets(args.real_sets, args.max_size)
    if args.aloi_dir:
        sets += aloi_sets(args.aloi_dir, args.max_size, args.aloi_ref)
    if not (args.images or args.real_sets or args.aloi_dir):
        papers = {"both": (False, True), "with": (True,), "without": (False,)}[args.paper]
        sets = synthetic_sets(args.synthetic_size, args.backgrounds.split(","), args.seed,
                              papers)
    if not sets:
        sys.exit("No usable inputs found.")

    out = Path(args.out)
    if args.figures_only:
        raw = load_raw(out / RAW_CSV)
        modes = [m for m in MASK_MODES if m in set(raw["mask_mode"])]
    else:
        modes = list(MASK_MODES) if args.mask_mode == "both" else [args.mask_mode]
        log.info("Evaluating %d garment sets x %d mask mode(s) with %d jobs",
                 len(sets), len(modes), args.jobs)
        start = time.perf_counter()
        if args.only_white_balance:
            old = load_raw(out / RAW_CSV)
            configs = [c for c in config_grid() if c.white_balance == args.only_white_balance]
            log.info("Rerunning %d %s configurations only", len(configs),
                     args.only_white_balance)
            new = run(sets, modes, args.seg_method, args.k, args.seed, args.jobs, configs)
            raw = update_raw(old, new, args.only_white_balance)
        else:
            raw = run(sets, modes, args.seg_method, args.k, args.seed, args.jobs)
        log.info("Done in %.0f s", time.perf_counter() - start)

    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    summary = summarize(raw)
    by_bg = summarize(raw, by_background=True)
    save_raw(raw, out / RAW_CSV)
    pd.concat([summary, by_bg if by_bg["background"].nunique() > 1 else None]).to_csv(
        out / "tables/color_ablation_summary.csv", index=False, float_format="%.4f")
    (out / "tables/color_ablation_summary.md").write_text(
        summary_markdown(summary, by_bg, raw), encoding="utf-8")

    mode = modes[0]
    papers_present = [p for p in PAPER_LEVELS if p in set(raw["paper"])]
    paper = papers_present[-1]          # figures show the scenes with paper if any
    n_conditions = raw[~raw["is_reference"]]["condition"].nunique()
    bars_figure(summary, mode, paper, n_conditions, out / "figures/color_ablation_bars.png")
    conditions_figure(raw, summary, mode, paper, out / "figures/color_ablation_conditions.png")
    candidates = [s for s in sets if s["paper"] == paper] or sets

    def find(item_id: str) -> dict:
        match = [s for s in candidates if s["item"] == item_id] or \
                [s for s in candidates if s["item"].startswith(item_id)] or candidates[:1]
        return match[0]

    swatch_files = [(args.swatch_item, "color_ablation_swatches.png")]
    swatch_files += [(item, f"color_ablation_swatches_{item.replace('__', '_')}.png")
                     for item in args.extra_swatch_items if item != args.swatch_item]
    for item_id, name in swatch_files:
        data = find(item_id)
        swatches_figure(data, swatch_columns(summary, mode, paper),
                        args.seg_method, mode, args.seed, args.k, out / "figures" / name)

    for p in papers_present:
        sub = select(summary, mode, p)
        best, base = sub.iloc[0], sub[sub["is_baseline"]].iloc[0]
        print(f"{p}: baseline ΔE00 {base['delta_e_ref_mean']:.2f}, best '{best['config']}' "
              f"{best['delta_e_ref_mean']:.2f} ({best['improvement_pct']:+.1f}%)")
    print(f"Wrote tables to {out / 'tables'} and figures to {out / 'figures'}")


if __name__ == "__main__":
    main()
