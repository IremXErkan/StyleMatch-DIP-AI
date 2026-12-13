"""Report figures for the texture features (``stylematch.analysis.texture``).

Uses the synthetic pattern set (``stylematch.synthetic.synthetic_patterns``):
one example garment per pattern class for the spectra and Gabor figures, and
every garment of the set for the mean LBP histograms.

Usage (from the repository root):
    python src/experiments/texture_figures.py
    python src/experiments/texture_figures.py --n-per-class 30 --example 3

Outputs (deterministic for a given --seed):
    reports/figures/texture_fft_spectra.png    example of each pattern and its power spectrum
    reports/figures/texture_gabor.png          Gabor amplitude per orientation, per pattern
    reports/figures/texture_lbp.png            mean uniform-LBP histogram per pattern
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from stylematch import palette  # noqa: E402
from stylematch.analysis.texture import (CROP_SIZE, FFT_MIN_RADIUS,  # noqa: E402
                                         GABOR_ORIENTATIONS_DEG, fft_features,
                                         gabor_responses, lbp_histograms, power_spectrum,
                                         prepare_texture_crop)
from stylematch.synthetic import PATTERN_CLASSES, pattern_label, synthetic_patterns  # noqa: E402

FIG_DIR = ROOT / "reports" / "figures"
TITLES = {"solid": "Solid", "striped": "Striped", "checked": "Checked", "dotted": "Dotted",
          "floral": "Floral", "printed": "Printed"}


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
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "xtick.color": palette.TEXT_SECONDARY,
        "ytick.color": palette.TEXT_SECONDARY,
        "text.color": palette.TEXT,
        "figure.facecolor": palette.SURFACE,
        "axes.facecolor": palette.SURFACE,
        "savefig.facecolor": palette.SURFACE,
        "svg.fonttype": "none",
    })
    return plt


def _ramp():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "terracotta", [palette.BACKGROUND, "#E9B9A6", palette.ACCENT, palette.ACCENT_DARK])


def color_crop(image_bgr: np.ndarray, mask: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """The garment as an RGB crop with the same framing as ``prepare_texture_crop``.

    Outside the garment the figure surface color is shown.
    """
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0)
    surface = np.array([int(palette.SURFACE[i:i + 2], 16) for i in (5, 3, 1)], np.uint8)
    sq = np.empty((side, side, 3), np.uint8)
    sq[:] = surface
    oy, ox = (side - (y1 - y0)) // 2, (side - (x1 - x0)) // 2
    patch = image_bgr[y0:y1, x0:x1].copy()
    patch[mask[y0:y1, x0:x1] == 0] = surface
    sq[oy:oy + y1 - y0, ox:ox + x1 - x0] = patch
    out = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def spectra_figure(examples: dict, out: Path) -> None:
    plt = _style()
    cmap = _ramp()
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 6.2))
    for j, (kind, (img, mask)) in enumerate(examples.items()):
        channel, m = prepare_texture_crop(img, mask)
        power = power_spectrum(channel, m)
        feats, summary = fft_features(channel, m)
        c = power.shape[0] // 2
        yy, xx = np.mgrid[0:power.shape[0], 0:power.shape[1]]
        shown = np.log10(power + 1e-6)
        r = np.hypot(yy - c, xx - c)
        floor = np.percentile(shown, 5)
        shown[r < FFT_MIN_RADIUS] = floor
        ax = axes[0, j]
        ax.imshow(color_crop(img, mask))
        ax.set_title(TITLES[kind], fontsize=14)
        _blank(ax)
        ax = axes[1, j]
        ax.imshow(shown, cmap=cmap, vmin=floor, vmax=np.percentile(shown, 99.9),
                  extent=(-c - 0.5, c - 0.5, c - 0.5, -c - 0.5))
        for pk in summary["peaks"][:1]:
            rad = pk.frequency * power.shape[0]
            a = np.deg2rad(pk.direction)
            for sgn in (1, -1):
                ax.add_patch(plt.Circle((sgn * rad * np.cos(a), sgn * rad * np.sin(a)), 4.5,
                                        fill=False, color=palette.TEXT, linewidth=1.4))
        ax.set_xlim(-c, c)
        ax.set_ylim(c, -c)
        _blank(ax)
        ax.set_xlabel(f"top peak {feats[1]:.0%} of power\n8 peaks {feats[2]:.0%}",
                      fontsize=10.5, color=palette.TEXT_SECONDARY)
    fig.suptitle("Periodic patterns put their power in a few spectral peaks",
                 x=0.012, ha="left", fontsize=16, fontweight="semibold", color=palette.TEXT)
    fig.text(0.012, 0.905, "Power spectrum of the garment (log scale, DC removed); "
             "the ring marks the strongest peak and its mirror.",
             fontsize=10.5, color=palette.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def gabor_figure(examples: dict, frequency: float, out: Path) -> None:
    plt = _style()
    cmap = _ramp()
    n_o = len(GABOR_ORIENTATIONS_DEG)
    fig, axes = plt.subplots(len(examples), n_o + 1, figsize=(2.05 * (n_o + 1), 2.0 * len(examples)))
    responses = {}
    for kind, (img, mask) in examples.items():
        channel, m = prepare_texture_crop(img, mask)
        responses[kind] = (gabor_responses(channel, m), m)
    vmax = max(np.percentile(r[(frequency, o)][m], 99) for r, m in responses.values()
               for o in GABOR_ORIENTATIONS_DEG)
    for i, (kind, (img, mask)) in enumerate(examples.items()):
        resp, m = responses[kind]
        axes[i, 0].imshow(color_crop(img, mask))
        _blank(axes[i, 0])
        axes[i, 0].set_ylabel(TITLES[kind], fontsize=13, fontweight="semibold",
                              color=palette.TEXT, rotation=0, ha="right", va="center")
        for j, o in enumerate(GABOR_ORIENTATIONS_DEG):
            ax = axes[i, j + 1]
            amp = np.where(m, resp[(frequency, o)], np.nan)
            ax.imshow(amp, cmap=cmap, vmin=0, vmax=vmax)
            _blank(ax)
            ax.set_xlabel(f"mean {np.nanmean(amp):.1f}", fontsize=9.5,
                          color=palette.TEXT_SECONDARY, labelpad=2)
            if i == 0:
                ax.set_title(f"{o}°", loc="center", fontsize=13)
    axes[0, 0].set_title("Garment", loc="center", fontsize=13)
    fig.suptitle(f"Gabor amplitude at {frequency:g} cycles/px (period {1 / frequency:g} px "
                 f"in the {CROP_SIZE} px crop)", x=0.012, ha="left", fontsize=15,
                 fontweight="semibold", color=palette.TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def lbp_figure(items: dict, radius: int, out: Path) -> None:
    plt = _style()
    hists: dict[str, list[np.ndarray]] = {k: [] for k in PATTERN_CLASSES}
    for key, (img, mask) in items.items():
        channel, m = prepare_texture_crop(img, mask)
        hists[pattern_label(key)].append(lbp_histograms(channel, m, (radius,))[radius])
    p = 8 * radius
    x = np.arange(p + 2)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True, sharey=True)
    ymax = max(np.mean(h, axis=0).max() + np.std(h, axis=0).max() for h in hists.values())
    for ax, kind in zip(axes.ravel(), PATTERN_CLASSES):
        h = np.array(hists[kind])
        mean, std = h.mean(axis=0), h.std(axis=0)
        colors = [palette.NEUTRAL_MARK] * (p + 2)
        colors[p] = palette.ACCENT            # flat area: all neighbours >= center
        colors[p + 1] = palette.TEXT_SECONDARY  # non-uniform codes
        ax.bar(x, mean, color=colors, width=0.8)
        ax.errorbar(x, mean, yerr=std, fmt="none", ecolor=palette.TEXT, elinewidth=0.8,
                    capsize=0)
        ax.set_title(f"{TITLES[kind]}  (n = {len(h)})", fontsize=13)
        ax.set_ylim(0, ymax * 1.05)
        ax.grid(axis="y", color=palette.BORDER, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xticks([0, p // 2, p], ["0", str(p // 2), str(p)])
        ax.set_xlabel("uniform LBP code (neighbours at least as bright as the center)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of garment pixels")
    fig.suptitle(f"Mean uniform-LBP histogram per pattern (radius {radius}, {p} neighbours)",
                 x=0.012, ha="left", fontsize=15, fontweight="semibold", color=palette.TEXT)
    fig.text(0.012, 0.91, f"Bars: mean over the synthetic set; lines: one standard deviation. "
             f"Terracotta: code {p} (no darker neighbour, e.g. flat fabric); "
             f"dark gray (last bar): all non-uniform codes.",
             fontsize=10.5, color=palette.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-per-class", type=int, default=20)
    ap.add_argument("--size", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--example", type=int, default=0, help="index of the example garment")
    ap.add_argument("--background", default="gray")
    ap.add_argument("--gabor-frequency", type=float, default=0.125)
    ap.add_argument("--lbp-radius", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=FIG_DIR)
    args = ap.parse_args(argv)

    items = synthetic_patterns(args.n_per_class, args.size, args.seed, (args.background,))
    examples = {k: items[f"{k}_{args.example:03d}__{args.background}"] for k in PATTERN_CLASSES}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    spectra_figure(examples, args.out_dir / "texture_fft_spectra.png")
    gabor_figure(examples, args.gabor_frequency, args.out_dir / "texture_gabor.png")
    lbp_figure(items, args.lbp_radius, args.out_dir / "texture_lbp.png")
    for name in ("texture_fft_spectra", "texture_gabor", "texture_lbp"):
        print(args.out_dir / f"{name}.png")


if __name__ == "__main__":
    main()
