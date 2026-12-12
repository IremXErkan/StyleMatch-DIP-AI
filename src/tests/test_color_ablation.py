"""Tests for the color-consistency ablation."""

import math

import numpy as np
import pandas as pd
import pytest

from stylematch.analysis.color import dominant_colors
from stylematch.conditions import lighting_conditions
from stylematch.evaluation.color_ablation import (BASELINE, CorrectionConfig, best_config,
                                                  condition_breakdown, config_grid,
                                                  evaluate_item, headline_table,
                                                  nearest_delta_e, select, summarize,
                                                  summary_markdown)
from stylematch.synthetic import make_shirt, synthetic_garments

# Small images and a subset of garments keep the tests fast; every background
# type is included because the white-balance statistics depend on it.
GARMENTS = ("solid_red", "striped_blue")
BACKGROUNDS = ("gray", "beige", "wood", "fabric")
N_CONFIGS = 44
REFERENCE_PATCH = CorrectionConfig("reference_patch", False, False, "patch")


def _run(paper, configs=None):
    rows = []
    items = synthetic_garments(size=96, garments=GARMENTS, backgrounds=BACKGROUNDS,
                               paper=paper)
    for item, (img, _) in items.items():
        rows += evaluate_item(item, lighting_conditions(img), mask_mode="reference",
                              configs=configs, background=item.split("__")[1],
                              paper="with paper" if paper else "without paper")
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synthetic_raw():
    return _run(paper=False)


@pytest.fixture(scope="module")
def paper_raw():
    return _run(paper=True, configs=[BASELINE, REFERENCE_PATCH])


def test_config_grid_has_44_distinct_entries():
    grid = config_grid()
    # 4 WB x 3 statistics sources x gamma x CLAHE = 48, minus the 8 duplicates
    # where no white balance is applied, plus 4 reference-patch configs.
    assert len(grid) == N_CONFIGS
    assert len(set(grid)) == N_CONFIGS and len({c.label for c in grid}) == N_CONFIGS
    assert grid[0] == BASELINE and BASELINE.is_baseline
    assert sum(c.is_baseline for c in grid) == 1
    assert {c.wb_stats for c in grid} == {"garment", "image", "background", "patch"}
    assert sum(c.white_balance == "reference_patch" for c in grid) == 4


def test_reference_patch_config_must_use_patch_statistics():
    with pytest.raises(ValueError):
        CorrectionConfig("reference_patch", False, False, "garment")
    with pytest.raises(ValueError):
        CorrectionConfig("gray_world", False, False, "patch")


def test_stats_mask_sources():
    _, mask = make_shirt()
    assert CorrectionConfig("gray_world", False, False, "garment").stats_mask(mask) is mask
    assert CorrectionConfig("gray_world", False, False, "image").stats_mask(mask) is None
    inverse = CorrectionConfig("gray_world", False, False, "background").stats_mask(mask)
    assert ((inverse > 0) == (mask == 0)).all()
    full = np.full_like(mask, 255)
    assert CorrectionConfig("gray_world", False, False, "background").stats_mask(full) is None


def test_garment_stats_gray_out_solid_garment_but_background_stats_do_not():
    img, mask = make_shirt(color_bgr=(40, 40, 200))        # red shirt, gray background
    ref = dominant_colors(img, mask)[0]
    on_garment = CorrectionConfig("gray_world", False, False, "garment").apply(img, mask)
    on_background = CorrectionConfig("gray_world", False, False, "background").apply(img, mask)
    assert dominant_colors(on_garment, mask)[0].name == "gray"
    assert nearest_delta_e(ref.lab, dominant_colors(on_background, mask)) < 1.0


def test_nearest_delta_e_zero_for_identical_input():
    img, mask = make_shirt()
    colors = dominant_colors(img, mask)
    assert nearest_delta_e(colors[0].lab, colors) == pytest.approx(0.0)


def test_nearest_delta_e_ignores_cluster_order():
    img, mask = make_shirt(color_bgr=(40, 40, 200))
    img[110:][mask[110:] > 0] = (200, 40, 40)
    colors = dominant_colors(img, mask, k=2)
    assert nearest_delta_e(colors[1].lab, colors) == pytest.approx(0.0)
    assert math.isnan(nearest_delta_e((50.0, 0.0, 0.0), []))


def test_raw_rows_cover_every_config_and_condition(synthetic_raw):
    assert len(synthetic_raw) == len(GARMENTS) * len(BACKGROUNDS) * N_CONFIGS * 7
    assert set(synthetic_raw["background"]) == set(BACKGROUNDS)
    assert not synthetic_raw["patch_detected"].any()


def test_summary_has_baseline_row_per_group(synthetic_raw):
    for by_background in (False, True):
        summary = summarize(synthetic_raw, by_background=by_background)
        groups = summary.groupby(["mask_mode", "paper", "background"])
        assert all(g["is_baseline"].sum() == 1 for _, g in groups)
        assert (groups.size() == N_CONFIGS).all()
        baseline = summary[summary["is_baseline"]]
        assert (baseline["improvement_pct"].abs() < 1e-9).all()
    report = summary_markdown(summarize(synthetic_raw), summarize(synthetic_raw, True))
    assert "**No correction (baseline)**" in report and "Finding" in report


def test_best_config_beats_baseline_on_neutral_background(synthetic_raw):
    by_bg = summarize(synthetic_raw, by_background=True)
    gray = select(by_bg, "reference", background="gray")
    base = gray[gray["is_baseline"]]["delta_e_ref_mean"].item()
    assert gray.iloc[0]["delta_e_ref_mean"] < base
    assert not best_config(by_bg, "reference", background="gray").is_baseline


def test_garment_statistics_are_worst_on_neutral_background(synthetic_raw):
    by_bg = summarize(synthetic_raw, by_background=True)
    gray = select(by_bg, "reference", background="gray").set_index("config")
    for wb in ("gray_world", "white_patch", "shades_of_gray"):
        de = {stats: gray.loc[CorrectionConfig(wb, False, False, stats).label,
                              "delta_e_ref_mean"]
              for stats in ("garment", "image", "background")}
        assert de["garment"] > max(de["image"], de["background"]), (wb, de)


def test_reference_patch_beats_baseline_on_every_background(paper_raw):
    assert paper_raw["patch_detected"].all()
    by_bg = summarize(paper_raw, by_background=True).set_index(["background", "config"])
    for background in BACKGROUNDS:
        patch = by_bg.loc[(background, REFERENCE_PATCH.label), "delta_e_ref_mean"]
        base = by_bg.loc[(background, BASELINE.label), "delta_e_ref_mean"]
        assert patch < base, (background, patch, base)


def test_headline_table_lists_paper_conditions(synthetic_raw, paper_raw):
    raw = pd.concat([synthetic_raw, paper_raw])
    table = headline_table(summarize(raw), summarize(raw, True), "reference")
    assert set(table["paper"]) == {"without paper", "with paper"}
    assert {"all", *BACKGROUNDS} <= set(table.columns)


def test_condition_breakdown_shape(synthetic_raw):
    table = condition_breakdown(synthetic_raw, "reference")
    assert table.shape == (7, N_CONFIGS)
    assert table.loc["original", BASELINE.label] == pytest.approx(0.0)


def test_overexposed_sheet_is_detected_but_not_used():
    from stylematch.conditions import change_exposure_gain
    from stylematch.evaluation.color_ablation import sheet_status_markdown
    img, _ = synthetic_garments(size=96, garments=("solid_red",), backgrounds=("wood",),
                                paper=True)["solid_red__wood"]
    images = {"original": img, "bright_gain": change_exposure_gain(img, 1.8)}
    raw = pd.DataFrame(evaluate_item("solid_red__wood", images, mask_mode="reference",
                                     configs=[BASELINE, REFERENCE_PATCH], background="wood",
                                     paper="with paper"))
    bright = raw[raw["condition"] == "bright_gain"].set_index("config")
    assert bright["patch_detected"].all() and not bright["patch_usable"].any()
    # Not usable: the reference patch falls back to no white balance.
    assert bright.loc[REFERENCE_PATCH.label, "delta_e_ref"] == pytest.approx(
        bright.loc[BASELINE.label, "delta_e_ref"])
    table = "\n".join(sheet_status_markdown(raw, "reference"))
    assert "| bright_gain | 0% | 100% | 0% |" in table
    assert "| original | 100% | 0% | 0% |" in table


def test_update_raw_replaces_one_method_and_refreshes_sheet_columns(paper_raw):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from color_ablation import update_raw

    old = paper_raw.copy()
    old.loc[old["white_balance"] == "reference_patch", "delta_e_ref"] = 99.0
    old["patch_usable"] = False                                       # stale flags
    new = paper_raw[paper_raw["white_balance"] == "reference_patch"]
    merged = update_raw(old, new, "reference_patch")
    assert len(merged) == len(paper_raw) and list(merged.columns) == list(paper_raw.columns)
    assert (merged["delta_e_ref"] != 99.0).all()
    assert merged["patch_usable"].all()
    key = ["item", "config", "condition"]
    pd.testing.assert_frame_equal(
        merged.sort_values(key).reset_index(drop=True),
        paper_raw.sort_values(key).reset_index(drop=True), check_dtype=False)
    with pytest.raises(ValueError):
        update_raw(old, new[new["item"] != new["item"].iloc[0]], "reference_patch")


def test_partial_rerun_option_accepts_every_method():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from color_ablation import WHITE_BALANCE_METHODS

    assert {c.white_balance for c in config_grid()} == set(WHITE_BALANCE_METHODS)
    assert "reference_patch" in WHITE_BALANCE_METHODS


def test_app_default_matches_the_app_settings():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    from services import Settings
    from stylematch.evaluation.color_ablation import APP_DEFAULT

    assert Settings().correction() == APP_DEFAULT


def test_swatch_columns_are_fixed_across_backgrounds(synthetic_raw, paper_raw):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from color_ablation import PREVIOUS_APP_DEFAULT, swatch_columns
    from stylematch.evaluation.color_ablation import APP_DEFAULT

    summary = summarize(pd.concat([synthetic_raw, paper_raw]))
    columns = swatch_columns(summary, "reference", "with paper")
    configs = [cfg for _, cfg in columns]
    assert configs[0] == BASELINE and configs[1] == PREVIOUS_APP_DEFAULT
    assert configs[-1] == APP_DEFAULT
    overall = select(summary, "reference", "with paper")
    others = overall[overall["white_balance"] != "reference_patch"]
    assert configs[2].label == others.iloc[0]["config"]
    assert configs[2].white_balance != "reference_patch"


def test_raw_csv_round_trip_reproduces_the_tables(synthetic_raw, paper_raw, tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from color_ablation import load_raw, save_raw

    raw = pd.concat([synthetic_raw, paper_raw], ignore_index=True)
    path = tmp_path / "raw.csv"
    save_raw(raw, path)
    loaded = load_raw(path)
    pd.testing.assert_frame_equal(loaded, raw, check_dtype=False, check_exact=True)

    def tables(frame):
        summary, by_bg = summarize(frame), summarize(frame, by_background=True)
        return summary_markdown(summary, by_bg, frame), summary.to_csv(float_format="%.4f")

    assert tables(loaded) == tables(raw)
