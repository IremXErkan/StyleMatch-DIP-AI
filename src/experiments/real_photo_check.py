"""Run the app pipeline on our own photos and save overlays for a visual check.

Every image in ``data/test_conditions/`` (JPG, PNG or WebP, any name) goes
through ``services.analyze`` with the default app settings, exactly as an
upload in the Analyze screen. For each photo an overlay is written: the
processed photo with the garment outline in green and the detected white
sheet in red, next to the corrected image. A table with the sheet status, the
garment's share of the photo and the main color is printed.

Usage (from the repository root):
    python src/experiments/real_photo_check.py
    python src/experiments/real_photo_check.py --input data/test_conditions --out data/processed/real_photo_check
    python src/experiments/real_photo_check.py --failure-cases reports/figures/failure_cases

Outputs (not tracked by git):
    data/processed/real_photo_check/<name>.png    overlay | corrected image
    data/processed/real_photo_check/summary.md    the printed table

With ``--failure-cases DIR`` the known failure cases (``FAILURE_CASES``) are
also cut out of their overlays, enlarged, and written to DIR with a README.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "app"))

logging.getLogger("streamlit").setLevel(logging.ERROR)

import services  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
GARMENT_COLOR = (0, 200, 0)       # BGR green
SHEET_COLOR = (0, 0, 255)         # BGR red


# Known failures on our photos, kept as examples for the report:
# name -> (photo stem, crop box as fractions (x0, y0, x1, y1) of the photo, explanation).
FAILURE_CASES = {
    "sura_3_cuffs": (
        "sura_3", (0.0, 0.62, 0.80, 0.98),
        "The cream cuffs of both sleeves are left out of the garment mask: their color is "
        "almost the same as the beige wood behind them, so GrabCut's color models give "
        "them to the background."),
    "sura_3_hanger_body": (
        "sura_3", (0.10, 0.08, 0.80, 0.43),
        "The wide plastic body of the hanger stays in the garment mask: only thin parts "
        "(the hook) are removed, and the hanger is black like the black stripes."),
}
FAILURE_SCALE = 2.5


def save_failure_cases(results: dict[str, services.Analysis], folder: Path) -> list[str]:
    """Write enlarged crops of the outlined photo for every known failure case."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["# Failure cases on our own photos", "",
             "Cut from the overlays of `src/experiments/real_photo_check.py` (garment outline "
             "green, white sheet red); regenerate with "
             "`python src/experiments/real_photo_check.py --failure-cases "
             "reports/figures/failure_cases`.", ""]
    written = []
    for name, (stem, (x0, y0, x1, y1), text) in FAILURE_CASES.items():
        if stem not in results:
            print(f"Skipping failure case {name}: no photo named {stem}")
            continue
        outlined = overlay(results[stem])[:, :results[stem].image.shape[1]]
        h, w = outlined.shape[:2]
        crop = outlined[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)]
        crop = cv2.resize(crop, None, fx=FAILURE_SCALE, fy=FAILURE_SCALE,
                          interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(folder / f"{name}.png"), crop)
        lines.append(f"- `{name}.png`: {text}")
        written.append(name)
    (folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return written


def list_photos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def overlay(analysis: services.Analysis) -> np.ndarray:
    """Photo with outlines (garment green, sheet red) beside the corrected photo."""
    left = analysis.image.copy()
    thickness = max(2, round(max(left.shape[:2]) / 300))
    contours, _ = cv2.findContours(analysis.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(left, contours, -1, GARMENT_COLOR, thickness)
    if analysis.sheet is not None:
        contours, _ = cv2.findContours(analysis.sheet.mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(left, contours, -1, SHEET_COLOR, thickness)
    gap = np.full((left.shape[0], 8, 3), 255, np.uint8)
    return np.hstack([left, gap, analysis.corrected])


def summary_rows(results: list[tuple[str, services.Analysis]]) -> list[str]:
    lines = ["| Photo | Sheet | Garment share | Main color | Hex | Share of garment |",
             "|---|---|---|---|---|---|"]
    for name, a in results:
        main = a.main_color
        color = (main.name, main.hex, f"{100 * main.ratio:.0f}%") if main else ("-", "-", "-")
        lines.append(f"| {name} | {a.sheet_status} | {100 * (a.mask > 0).mean():.1f}% | "
                     f"{color[0]} | {color[1]} | {color[2]} |")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "test_conditions")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "real_photo_check")
    parser.add_argument("--failure-cases", type=Path, default=None,
                        help="also save the known failure cases to this folder")
    args = parser.parse_args(argv)

    photos = list_photos(args.input)
    if not photos:
        print(f"No photos found in {args.input}")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for path in photos:
        analysis = services.analyze(services.decode_image(path.read_bytes()))
        cv2.imwrite(str(args.out / f"{path.stem}.png"), overlay(analysis))
        results.append((path.stem, analysis))
        colors = ", ".join(f"{c.name} {c.hex} {100 * c.ratio:.0f}%" for c in analysis.colors)
        print(f"{path.name}: {colors}")
    table = "\n".join(summary_rows(results))
    print()
    print(table)
    (args.out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(f"\nOverlays written to {args.out}")
    if args.failure_cases is not None:
        written = save_failure_cases(dict(results), args.failure_cases)
        print(f"Failure cases written to {args.failure_cases}: {', '.join(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
