"""Color-consistency ablation over illumination-correction settings.

Question: which correction settings keep the detected garment color most
stable when the lighting changes?

Every garment is seen under several conditions (synthetic degradations or real
photos). Correction configurations combine the white-balance algorithm, the
source of the white-balance statistics, gamma and CLAHE (see ``config_grid``).
For each configuration we compare the corrected main color in every
condition with a fixed reference: the main color of the reference image
(``original`` / daylight) without any correction.

Metrics per garment and configuration:

* ``delta_e_ref``      CIEDE2000 between the reference main color and the
                       *closest* dominant color of the condition. Using the
                       nearest match means a swap of cluster order between
                       conditions is not counted as a color change.
* ``delta_e_pairwise`` ``color_consistency`` (mean pairwise ΔE00 of the main
                       colors) across all conditions.
* ``name_agreement``   share of degraded conditions whose main color name
                       equals the reference name.

``delta_e_ref`` and ``name_agreement`` are averaged over the degraded
conditions only; the reference condition itself is kept in the raw table and
the per-condition breakdown, where it shows how much a correction moves the
color of an image that was already fine.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
import pandas as pd

from stylematch.analysis.color import (DominantColor, color_consistency, delta_e,
                                       dominant_colors)
from stylematch.preprocessing.illumination import correct_illumination
from stylematch.preprocessing.reference_patch import (ReferencePatch,
                                                      detect_reference_patch,
                                                      reference_patch_balance)
from stylematch.preprocessing.segmentation import mask_iou, segment

log = logging.getLogger(__name__)

WHITE_BALANCE_ORDER = ("none", "gray_world", "white_patch", "shades_of_gray")
WHITE_BALANCE_LABELS = {
    "none": "No WB",
    "gray_world": "Gray World",
    "white_patch": "White Patch",
    "shades_of_gray": "Shades of Gray",
    "reference_patch": "Reference patch",
}
WB_STATS_ORDER = ("garment", "image", "background", "patch")
WB_STATS_LABELS = {"garment": "garment", "image": "whole image", "background": "background",
                   "patch": "white paper"}
PAPER_LEVELS = ("without paper", "with paper")
MASK_MODES = ("per-condition", "reference")
JND_DELTA_E = 2.3   # ΔE ≈ 2.3 is the commonly cited "just noticeable difference"


@dataclass(frozen=True)
class CorrectionConfig:
    """One illumination-correction setting.

    ``wb_stats`` is where the white-balance statistics are measured:

    * ``garment``     garment pixels only (what ``correct_illumination`` does
                      when it is given the garment mask)
    * ``image``       the whole image
    * ``background``  background pixels only (inverse of the garment mask), so
                      the garment's own color never enters the estimate
    * ``patch``       a detected sheet of white paper; only with
                      ``white_balance == "reference_patch"``, which scales the
                      channels so the paper becomes white (no white balance if
                      no sheet is found)

    It only matters when a white balance is applied; with ``white_balance ==
    "none"`` it is always ``"garment"``.
    """

    white_balance: str
    gamma: bool
    clahe: bool
    wb_stats: str = "garment"

    def __post_init__(self):
        if self.white_balance not in WHITE_BALANCE_LABELS:
            raise ValueError(f"Unknown white balance '{self.white_balance}'")
        if self.wb_stats not in WB_STATS_ORDER:
            raise ValueError(f"Unknown statistics source '{self.wb_stats}'")
        if (self.white_balance == "reference_patch") != (self.wb_stats == "patch"):
            raise ValueError("The reference patch white balance goes with wb_stats='patch'")

    @property
    def is_baseline(self) -> bool:
        return self.white_balance == "none" and not self.gamma and not self.clahe

    @property
    def label(self) -> str:
        if self.is_baseline:
            return "No correction (baseline)"
        parts = [WHITE_BALANCE_LABELS[self.white_balance]]
        if self.white_balance != "none":
            parts[0] += f" ({WB_STATS_LABELS[self.wb_stats]})"
        if self.gamma:
            parts.append("gamma")
        if self.clahe:
            parts.append("CLAHE")
        return " + ".join(parts)

    def stats_mask(self, mask: np.ndarray | None) -> np.ndarray | None:
        """The mask the white-balance statistics are computed on."""
        if mask is None or self.wb_stats == "image":
            return None
        if self.wb_stats == "background":
            inverse = np.where(mask > 0, 0, 255).astype(np.uint8)
            # If the garment fills the frame there is no background to measure.
            return inverse if inverse.any() else None
        return mask

    def apply(self, image_bgr: np.ndarray, mask: np.ndarray | None,
              patch: ReferencePatch | None = None) -> np.ndarray:
        """Correct ``image_bgr``; ``patch`` is a sheet already found on it (optional)."""
        if self.white_balance == "reference_patch":
            balanced, _ = reference_patch_balance(image_bgr, mask, patch=patch)
            return correct_illumination(balanced, white_balance="none",
                                        use_clahe=self.clahe, use_gamma=self.gamma)
        # correct_illumination uses its mask only for the white balance; gamma is
        # always estimated on the whole image.
        return correct_illumination(image_bgr, mask=self.stats_mask(mask),
                                    white_balance=self.white_balance,
                                    use_clahe=self.clahe, use_gamma=self.gamma)


BASELINE = CorrectionConfig("none", False, False)
# What the app does by default (src/app/services.py, Settings()): white balance from
# the white sheet, no gamma, CLAHE off. A test keeps the two in step.
APP_DEFAULT = CorrectionConfig("reference_patch", False, False, "patch")


def config_grid() -> list[CorrectionConfig]:
    """All distinct configurations, baseline first, in a fixed order.

    Gray-world family: white balance (4) x statistics source (garment, whole
    image, background) x gamma (2) x CLAHE (2) is 48 combinations, but without
    white balance the statistics source has no effect, so those 4 x 3 collapse
    to 4: 4 + 3 x 3 x 4 = 40. The reference patch adds 4 (gamma x CLAHE): 44.
    """
    toggles = list(itertools.product((False, True), (False, True)))
    grid = []
    for wb, stats in itertools.product(WHITE_BALANCE_ORDER, WB_STATS_ORDER[:3]):
        if wb == "none" and stats != "garment":
            continue
        grid += [CorrectionConfig(wb, gamma, clahe, stats) for gamma, clahe in toggles]
    grid += [CorrectionConfig("reference_patch", gamma, clahe, "patch")
             for gamma, clahe in toggles]
    return grid


def nearest_delta_e(ref_lab: Sequence[float], colors: Sequence[DominantColor]) -> float:
    """ΔE00 from ``ref_lab`` to the closest color in ``colors`` (NaN if empty)."""
    if not colors:
        return float("nan")
    return min(delta_e(tuple(ref_lab), c.lab) for c in colors)


def _segment(image_bgr: np.ndarray, method: str, seed: int) -> np.ndarray:
    """Segment deterministically; fall back to the full frame if it fails."""
    cv2.setRNGSeed(seed)
    try:
        mask = segment(image_bgr, method=method)
    except Exception:  # noqa: BLE001 - log and keep the experiment running
        log.exception("Segmentation failed, using the full image as mask")
        mask = None
    if mask is None or not (mask > 0).any():
        mask = np.full(image_bgr.shape[:2], 255, np.uint8)
    return mask


def evaluate_item(item_id: str, images: dict[str, np.ndarray], reference: str = "original",
                  *, configs: Sequence[CorrectionConfig] | None = None,
                  seg_method: str = "grabcut", mask_mode: str = "per-condition",
                  k: int = 4, seed: int = 42, source: str = "synthetic",
                  background: str = "unknown", paper: str = "without paper") -> list[dict]:
    """Evaluate one garment seen under several conditions.

    ``images`` maps condition name to BGR image and must contain ``reference``.
    ``background`` (e.g. ``"wood"``) and ``paper`` (``"with paper"`` or
    ``"without paper"``) are labels stored with every row; ``patch_detected``
    records whether a white sheet was found in that condition and
    ``patch_usable`` whether it was not overexposed (the reference patch is
    only used when it is usable).
    Returns one row (dict) per configuration x condition.
    """
    if mask_mode not in MASK_MODES:
        raise ValueError(f"Unknown mask mode '{mask_mode}', choose from {MASK_MODES}")
    if reference not in images:
        raise ValueError(f"Reference condition '{reference}' missing for {item_id}")
    configs = list(configs) if configs is not None else config_grid()

    ref_mask = _segment(images[reference], seg_method, seed)
    ref_colors = dominant_colors(images[reference], ref_mask, k=k, seed=seed)
    if not ref_colors:
        log.warning("No colors found for %s, skipping", item_id)
        return []
    ref = ref_colors[0]

    masks = {}
    for cond, img in images.items():
        if mask_mode == "reference" or cond == reference:
            masks[cond] = ref_mask
        else:
            masks[cond] = _segment(img, seg_method, seed)

    patches = {cond: detect_reference_patch(img, masks[cond]) for cond, img in images.items()}
    detected = {cond: p is not None for cond, p in patches.items()}
    usable = {cond: p is not None and p.usable for cond, p in patches.items()}
    rows = []
    for cfg in configs:
        colors = {cond: dominant_colors(cfg.apply(img, masks[cond]), masks[cond],
                                        k=k, seed=seed)
                  for cond, img in images.items()}
        pairwise = color_consistency(list(colors.values()))
        for cond, cols in colors.items():
            main = cols[0] if cols else None
            rows.append({
                "source": source,
                "item": item_id,
                "background": background,
                "paper": paper,
                "mask_mode": mask_mode,
                "config": cfg.label,
                "white_balance": cfg.white_balance,
                "wb_stats": cfg.wb_stats,
                "gamma": cfg.gamma,
                "clahe": cfg.clahe,
                "is_baseline": cfg.is_baseline,
                "condition": cond,
                "is_reference": cond == reference,
                "patch_detected": detected[cond],
                "patch_usable": usable[cond],
                "ref_name": ref.name,
                "ref_hex": ref.hex,
                "main_name": main.name if main else "",
                "main_hex": main.hex if main else "",
                "delta_e_ref": nearest_delta_e(ref.lab, cols),
                "name_match": bool(main and main.name == ref.name),
                "delta_e_pairwise_item": pairwise,
                "mask_iou_ref": mask_iou(masks[cond], ref_mask),
            })
    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

_CONFIG_KEYS = ["config", "white_balance", "wb_stats", "gamma", "clahe", "is_baseline"]


def item_scores(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per mask mode x garment x configuration."""
    degraded = raw[~raw["is_reference"]]
    keys = ["mask_mode", "paper", "source", "background", "item"] + _CONFIG_KEYS
    scores = degraded.groupby(keys, sort=False).agg(
        delta_e_ref=("delta_e_ref", "mean"),
        name_agreement=("name_match", "mean"),
        delta_e_pairwise=("delta_e_pairwise_item", "first"),
    )
    return scores.reset_index()


GROUPS = ["mask_mode", "paper", "background"]


def _order_map(values, preferred=()) -> dict:
    """Position of each value: ``preferred`` first, then in order of appearance."""
    seen = list(dict.fromkeys([*[v for v in preferred if v in set(values)], *values]))
    return {v: i for i, v in enumerate(seen)}


def summarize(raw: pd.DataFrame, by_background: bool = False) -> pd.DataFrame:
    """Mean ± std (across garments) per mask mode, paper condition and configuration.

    With ``by_background`` the statistics are computed separately per
    background type, otherwise over all garments (``background == "all"``).
    Sorted by mask mode (``per-condition`` first), paper (without first),
    background, then mean ``delta_e_ref``, best first. ``improvement_pct`` is
    the reduction of mean ``delta_e_ref`` relative to the baseline of the same
    group (positive is better).
    """
    scores = item_scores(raw)
    if not by_background:
        scores = scores.assign(background="all")
    summary = scores.groupby(GROUPS + _CONFIG_KEYS, sort=False).agg(
        n_items=("item", "nunique"),
        delta_e_ref_mean=("delta_e_ref", "mean"),
        delta_e_ref_std=("delta_e_ref", "std"),
        delta_e_pairwise_mean=("delta_e_pairwise", "mean"),
        delta_e_pairwise_std=("delta_e_pairwise", "std"),
        name_agreement_mean=("name_agreement", "mean"),
        name_agreement_std=("name_agreement", "std"),
    ).reset_index()
    summary = summary.fillna({c: 0.0 for c in summary.columns if c.endswith("_std")})

    base = summary[summary["is_baseline"]].set_index(GROUPS)["delta_e_ref_mean"]
    keys = list(zip(*(summary[g] for g in GROUPS)))
    summary["improvement_pct"] = [
        100.0 * (base[key] - v) / base[key] if key in base.index and base[key] > 0
        else float("nan") for key, v in zip(keys, summary["delta_e_ref_mean"])]

    sort_cols = []
    for col, preferred in (("mask_mode", MASK_MODES), ("paper", PAPER_LEVELS),
                           ("background", ("all",))):
        summary[f"_{col}"] = summary[col].map(_order_map(summary[col], preferred))
        sort_cols.append(f"_{col}")
    summary["_cfg"] = summary["config"].map(
        {label: i for i, label in enumerate(c.label for c in config_grid())})
    summary = summary.sort_values(sort_cols + ["delta_e_ref_mean", "_cfg"], kind="mergesort")
    summary["rank"] = summary.groupby(GROUPS, sort=False).cumcount() + 1
    return summary.drop(columns=sort_cols + ["_cfg"]).reset_index(drop=True)


def select(summary: pd.DataFrame, mask_mode: str = "per-condition",
           paper: str | None = None, background: str = "all") -> pd.DataFrame:
    """Rows of one group; ``paper=None`` takes the first paper level present."""
    sub = summary[(summary["mask_mode"] == mask_mode) & (summary["background"] == background)]
    if paper is None:
        paper = sub["paper"].iloc[0]
    return sub[sub["paper"] == paper]


def condition_breakdown(raw: pd.DataFrame, mask_mode: str = "per-condition",
                        paper: str | None = None) -> pd.DataFrame:
    """Mean ``delta_e_ref`` per condition (rows) x configuration (columns)."""
    sub = raw[raw["mask_mode"] == mask_mode]
    if paper is not None:
        sub = sub[sub["paper"] == paper]
    table = sub.pivot_table(index="condition", columns="config", values="delta_e_ref",
                            aggfunc="mean", sort=False)
    labels = [c.label for c in config_grid() if c.label in table.columns]
    return table[labels]


def config_from_row(row) -> CorrectionConfig:
    return CorrectionConfig(row["white_balance"], bool(row["gamma"]), bool(row["clahe"]),
                            row["wb_stats"])


def best_config(summary: pd.DataFrame, mask_mode: str = "per-condition",
                background: str = "all", paper: str | None = None,
                exclude_patch: bool = False) -> CorrectionConfig:
    sub = select(summary, mask_mode, paper, background)
    if exclude_patch:
        sub = sub[sub["white_balance"] != "reference_patch"]
    return config_from_row(sub.iloc[0])


FINDING_NOTE = (
    "**Finding.** Computing the white balance on the garment alone removes the "
    "garment's own color: the algorithms assume the measured pixels average to gray, "
    "so a red or green shirt is pushed toward gray. This also makes the colors look "
    "*consistent* across lights (low pairwise ΔE00) while moving them away from the "
    "true color (high ΔE00 to the reference, lower name agreement). Where the "
    "statistics come from matters more than which white-balance algorithm is used, "
    "and without a neutral object in the frame no statistic is reliable: background "
    "statistics help on a gray wall but hurt on wood or colored fabric. A sheet of "
    "white paper in the frame gives a known neutral reference (reference patch)."
)


LIMITATION_NOTE = (
    "**Limitation of the synthetic setup.** The `dim` and `bright` conditions change "
    "exposure with a power law (gamma) on the sRGB values, which also changes contrast "
    "and saturation; a per-channel gain cannot undo it. A real camera under less or more "
    "light behaves mostly like a multiplicative gain in linear RGB, with highlights "
    "clipping to white. `dim_gain` (x0.4) and `bright_gain` (x1.8) model that and are "
    "reported separately below; real photos are the final test."
)

SHEET_NOTE = (
    "**Overexposed sheet.** A detected sheet is not used when more than 20% of its "
    "interior pixels are clipped in all three channels (>= 250): it no longer records the "
    "color of the light, so the reference patch falls back to no white balance, as when "
    "no sheet is found. Share of scenes with paper per condition:"
)


def sheet_status_markdown(raw: pd.DataFrame, mask_mode: str) -> list[str]:
    """Share of scenes with paper where the sheet was usable, overexposed or not found."""
    sub = raw[(raw["mask_mode"] == mask_mode) & (raw["paper"] == "with paper")
              & raw["is_baseline"]]
    if sub.empty or "patch_usable" not in sub:
        return []
    detected = sub["patch_detected"].astype(bool)
    usable = sub["patch_usable"].astype(bool)
    status = pd.Series("not found", index=sub.index)
    status[detected & usable] = "usable"
    status[detected & ~usable] = "overexposed"
    order = list(dict.fromkeys(sub["condition"]))
    table = (pd.crosstab(sub["condition"], status, normalize="index")
             .reindex(index=order, columns=["usable", "overexposed", "not found"],
                      fill_value=0.0))
    lines = [SHEET_NOTE, "", "| Condition | usable | overexposed | not found |",
             "|---|---:|---:|---:|"]
    for cond, r in table.iterrows():
        lines.append(f"| {cond} | {r['usable']:.0%} | {r['overexposed']:.0%} | "
                     f"{r['not found']:.0%} |")
    return lines


CONDITION_GROUPS = {
    "Color casts": ("warm", "fluorescent", "cool"),
    "Exposure, gamma model": ("dim", "bright"),
    "Exposure, gain model": ("dim_gain", "bright_gain"),
    "Shadow": ("shadow",),
}


def condition_group_table(raw: pd.DataFrame, summary: pd.DataFrame,
                          mask_mode: str = "per-condition",
                          paper: str | None = None) -> pd.DataFrame:
    """Mean ΔE00 per condition group for the baseline, the best non-patch
    configuration and the best reference-patch configuration (chosen overall)."""
    ranked = select(summary, mask_mode, paper)
    paper = ranked["paper"].iloc[0]
    picks = [("No correction (baseline)", ranked[ranked["is_baseline"]])]
    others = ranked[(ranked["white_balance"] != "reference_patch") & ~ranked["is_baseline"]]
    picks.append(("Best other method", others))
    picks.append(("Best reference patch", ranked[ranked["white_balance"] == "reference_patch"]))
    sub = raw[(raw["mask_mode"] == mask_mode) & (raw["paper"] == paper)]
    records = []
    for title, rows in picks:
        if rows.empty:
            continue
        config = rows.iloc[0]["config"]
        rec = {"row": title, "config": config}
        cfg_rows = sub[sub["config"] == config]
        for group, conditions in CONDITION_GROUPS.items():
            values = cfg_rows[cfg_rows["condition"].isin(conditions)]["delta_e_ref"]
            if len(values):
                rec[group] = float(values.mean())
        records.append(rec)
    return pd.DataFrame(records)


def condition_group_markdown(table: pd.DataFrame) -> list[str]:
    groups = [c for c in table.columns if c not in ("row", "config")]
    lines = ["| Correction | " + " | ".join(groups) + " |", "|---|" + "---:|" * len(groups)]
    for _, r in table.iterrows():
        cells = [f"{r[g]:.2f}" if pd.notna(r.get(g)) else "—" for g in groups]
        label = r['row'] if r['row'] == r['config'] else f"{r['row']}<br><sub>{r['config']}</sub>"
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def _config_table(sub: pd.DataFrame) -> list[str]:
    lines = ["| Rank | Configuration | ΔE00 to reference | Improvement | "
             "Pairwise ΔE00 | Name agreement |",
             "|---:|---|---:|---:|---:|---:|"]
    for _, r in sub.iterrows():
        label = f"**{r['config']}**" if r["is_baseline"] else r["config"]
        improvement = "—" if r["is_baseline"] else f"{r['improvement_pct']:+.1f}%"
        lines.append(
            f"| {r['rank']} | {label} | "
            f"{r['delta_e_ref_mean']:.2f} ± {r['delta_e_ref_std']:.2f} | {improvement} | "
            f"{r['delta_e_pairwise_mean']:.2f} ± {r['delta_e_pairwise_std']:.2f} | "
            f"{r['name_agreement_mean']:.0%} ± {r['name_agreement_std']:.0%} |")
    return lines


def background_markdown(by_bg: pd.DataFrame, mask_mode: str, paper: str,
                        order: list[str]) -> list[str]:
    """Mean ΔE00 to reference per configuration (rows, in ``order``) x background."""
    sub = by_bg[(by_bg["mask_mode"] == mask_mode) & (by_bg["paper"] == paper)]
    table = sub.pivot_table(index="config", columns="background", values="delta_e_ref_mean",
                            sort=False)
    bgs = list(dict.fromkeys(sub["background"]))
    best = {b: table[b].idxmin() for b in bgs}
    lines = ["| Configuration | " + " | ".join(bgs) + " |",
             "|---|" + "---:|" * len(bgs)]
    for cfg in order:
        cells = [f"**{table.loc[cfg, b]:.2f}**" if best[b] == cfg else f"{table.loc[cfg, b]:.2f}"
                 for b in bgs]
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")
    return lines


def headline_table(summary: pd.DataFrame, by_background: pd.DataFrame,
                   mask_mode: str = "per-condition") -> pd.DataFrame:
    """Compact comparison: baseline, best gray-world-family config, reference patch.

    Columns are "all" plus every background; for each paper condition, three
    rows: the baseline, the best configuration without the reference patch
    (which may differ per column) and the best reference-patch configuration.
    """
    combined = pd.concat([summary, by_background]).drop_duplicates(
        subset=GROUPS + ["config"])
    combined = combined[combined["mask_mode"] == mask_mode]
    records = []
    for paper in [p for p in PAPER_LEVELS if p in set(combined["paper"])]:
        sub = combined[combined["paper"] == paper]
        for what in ("Baseline (no correction)", "Best without reference patch",
                     "Best reference patch"):
            rec = {"paper": paper, "row": what}
            for bg in dict.fromkeys(sub["background"]):
                group = sub[sub["background"] == bg]
                if what.startswith("Baseline"):
                    pick = group[group["is_baseline"]]
                elif what.startswith("Best without"):
                    pick = group[group["white_balance"] != "reference_patch"]
                else:
                    pick = group[group["white_balance"] == "reference_patch"]
                if len(pick):
                    r = pick.sort_values("delta_e_ref_mean", kind="mergesort").iloc[0]
                    rec[bg] = (float(r["delta_e_ref_mean"]), r["config"])
            records.append(rec)
    return pd.DataFrame(records)


def headline_markdown(table: pd.DataFrame) -> list[str]:
    bgs = [c for c in table.columns if c not in ("paper", "row")]
    lines = ["| Scene | Correction | " + " | ".join(bgs) + " |",
             "|---|---|" + "---:|" * len(bgs)]
    for _, r in table.iterrows():
        cells = []
        for bg in bgs:
            value = r.get(bg)
            if not isinstance(value, tuple):
                cells.append("—")
            elif r["row"].startswith("Baseline"):
                cells.append(f"{value[0]:.2f}")
            else:
                cells.append(f"{value[0]:.2f}<br><sub>{value[1]}</sub>")
        lines.append(f"| {r['paper']} | {r['row']} | " + " | ".join(cells) + " |")
    return lines


def summary_markdown(summary: pd.DataFrame, by_background: pd.DataFrame | None = None,
                     raw: pd.DataFrame | None = None) -> str:
    """Markdown report: finding, headline table, then full tables per group.

    ΔE values are mean ± std across garments. The baseline row is in bold;
    in the per-background tables the best value of each column is in bold.
    """
    titles = {
        "per-condition": "Mask per condition (headline result: segmentation and color together)",
        "reference": "Reference mask (isolates color correction from segmentation errors)",
    }
    out = ["## Color ablation: which correction keeps the garment color stable?", "",
           FINDING_NOTE, ""]
    multi_bg = by_background is not None and by_background["background"].nunique() > 1
    if by_background is not None:
        mode = summary["mask_mode"].iloc[0]
        out += [f"### Headline ({mode} masks): mean ΔE00 to the reference color", "",
                "Lower is better. Without paper, the reference patch finds no sheet and "
                "falls back to no white balance.", ""]
        out += headline_markdown(headline_table(summary, by_background, mode)) + [""]
    if raw is not None and set(raw["condition"]) & {"dim_gain", "bright_gain"}:
        mode = summary["mask_mode"].iloc[0]
        out += [LIMITATION_NOTE, ""]
        for paper in [p for p in PAPER_LEVELS if p in set(summary["paper"])]:
            out += [f"### By type of lighting change ({mode} masks, {paper}): mean ΔE00", ""]
            out += condition_group_markdown(
                condition_group_table(raw, summary, mode, paper)) + [""]
    if raw is not None:
        sheet_lines = sheet_status_markdown(raw, summary["mask_mode"].iloc[0])
        out += sheet_lines + ([""] if sheet_lines else [])
    for mode in summary["mask_mode"].unique():
        out += [f"### {titles.get(mode, mode)}", ""]
        for paper in summary[summary["mask_mode"] == mode]["paper"].unique():
            sub = select(summary, mode, paper)
            n = int(sub["n_items"].max())
            out += [f"#### {paper.capitalize()}", "",
                    f"{n} garments; mean ± std across garments; lower ΔE00 is better; "
                    "ranked by ΔE00 to the uncorrected reference color; improvement is "
                    "relative to the baseline.", ""]
            out += _config_table(sub) + [""]
            if multi_bg:
                out += [f"Per background type ({paper}): mean ΔE00 to reference", ""]
                out += background_markdown(by_background, mode, paper,
                                           list(sub["config"])) + [""]
    return "\n".join(out)
