"""Run every experiment with one command and print what was done.

    python src/experiments/run_all.py            # everything (color ablation ~20 min)
    python src/experiments/run_all.py --quick    # about a minute: no long recomputation

Experiments (each runs in its own process, so one failure does not stop the rest):

1. color ablation      ``color_ablation.py``; with --quick only ``--figures-only``
                       (needs ``reports/tables/color_ablation_raw.csv`` from a full run)
2. texture figures     ``texture_figures.py``
3. classic vs CNN      ``classic_classifiers.py``; needs the prepared crops in
                       ``data/processed/stylematch_data/`` (team Drive, StyleMatch/)
4. real photo check    ``real_photo_check.py``; needs photos in ``data/test_conditions/``,
                       also run by the color ablation (``--real-sets``) in full mode
5. real photo test     ``real_photo_eval.py``; classifier accuracy on our own labelled
                       photos (``data/raw/real_photos/`` + ``data/real_photos_labels.csv``)
6. color ablation on   ``color_ablation.py --images data/raw/real_photos``: our 20 real
   real photos         garments under simulated lights, to ``reports/color_ablation_real/``
                       (with --quick only its figures, from that folder's raw CSV)
7. segmentation        ``segmentation_comparison.py``: Otsu, GrabCut (both) and U²-Net
   comparison          against Fashionpedia's human-made masks; the crops and masks are
                       made first by ``fashionpedia_masks.py`` if they are missing (needs
                       the Fashionpedia validation files in ``data/raw/fashionpedia/``);
                       with --quick only ``--figures-only``
8. lighting/classifier ``lighting_classification.py``: raw vs three DIP variants under
                       nine simulated lights; omitted by --quick because it is a long run
9. Grad-CAM            ``gradcam_figures.py``: where the two CNNs look on the 20 real
                       photos (needs the photos and both CNN models; about a minute)

An experiment whose inputs are missing is skipped with the reason; the exit code
is 1 only if an experiment that ran failed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "src" / "experiments"
DATA = ROOT / "data" / "processed" / "stylematch_data"
PHOTOS = ROOT / "data" / "test_conditions"
RAW_CSV = ROOT / "reports" / "tables" / "color_ablation_raw.csv"
REAL_PHOTOS = ROOT / "data" / "raw" / "real_photos"
REAL_LABELS = ROOT / "data" / "real_photos_labels.csv"
REAL_ABLATION = ROOT / "reports" / "color_ablation_real"
PHOTO_TYPES = (".jpg", ".jpeg", ".png")
FASHIONPEDIA = ROOT / "data" / "raw" / "fashionpedia"
SEG_SAMPLE = ROOT / "data" / "processed" / "fashionpedia_seg"
SEG_RAW_CSV = ROOT / "reports" / "tables" / "segmentation_comparison_raw.csv"
LIGHTING_DATA = ROOT / "data" / "processed" / "stylematch_data_v2"
LIGHTING_MODELS = (ROOT / "models" / "category_resnet18_v2.pt",
                   ROOT / "models" / "category_resnet18.pt",
                   ROOT / "models" / "pattern_resnet18.pt")
GRADCAM_MODELS = ((ROOT / "models" / "category_resnet18_v2.pt",
                   ROOT / "models" / "category_resnet18.pt"),
                  (ROOT / "models" / "pattern_resnet18.pt",))


@dataclass
class Step:
    name: str
    args: list[str] | None        # None = skipped
    reason: str = ""


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def has_photos(folder: Path | None = None) -> bool:
    folder = PHOTOS if folder is None else folder
    return folder.is_dir() and any(p.suffix.lower() in PHOTO_TYPES for p in folder.iterdir())


def plan(quick: bool) -> list[Step]:
    steps = []
    if quick:
        steps.append(Step("Color ablation (figures only)", ["color_ablation.py", "--figures-only"])
                     if RAW_CSV.exists() else
                     Step("Color ablation (figures only)", None,
                          f"{_rel(RAW_CSV)} is missing: run once without --quick"))
    else:
        args = ["color_ablation.py"]
        if has_photos():
            args += ["--real-sets", str(PHOTOS)]
        steps.append(Step("Color ablation", args))
    steps.append(Step("Texture figures", ["texture_figures.py"]))
    if (DATA / "labels.csv").exists() and (DATA / "crops").is_dir():
        steps.append(Step("Classic classifiers vs CNN",
                          ["classic_classifiers.py", "--data", str(DATA)]))
    else:
        steps.append(Step("Classic classifiers vs CNN", None,
                          f"no prepared crops in {_rel(DATA)}/ (unzip "
                          "stylematch_data.zip from the team Drive there)"))
    if has_photos():
        steps.append(Step("Real photo check", ["real_photo_check.py"]))
    else:
        steps.append(Step("Real photo check", None,
                          f"no photos in {_rel(PHOTOS)}/ yet"))
    if REAL_LABELS.exists() and has_photos(REAL_PHOTOS):
        steps.append(Step("Real photo test", ["real_photo_eval.py"]))
    else:
        steps.append(Step("Real photo test", None,
                          f"no labelled photos in {_rel(REAL_PHOTOS)}/ (team Drive)"))
    out = f"{_rel(REAL_ABLATION)}/"
    if quick:
        steps.append(Step("Color ablation, real photos (figures only)",
                          ["color_ablation.py", "--images", str(REAL_PHOTOS), "--out", out,
                           "--extra-swatch-items", "--figures-only"])
                     if (REAL_ABLATION / "tables" / "color_ablation_raw.csv").exists()
                     and has_photos(REAL_PHOTOS) else
                     Step("Color ablation, real photos (figures only)", None,
                          "needs the real photos and one full run"))
    elif has_photos(REAL_PHOTOS):
        steps.append(Step("Color ablation, real photos",
                          ["color_ablation.py", "--images", str(REAL_PHOTOS), "--out", out,
                           "--extra-swatch-items"]))
    else:
        steps.append(Step("Color ablation, real photos", None,
                          f"no photos in {_rel(REAL_PHOTOS)}/ (team Drive)"))
    steps += segmentation_steps(quick)
    steps.append(lighting_step(quick))
    steps.append(gradcam_step())
    return steps


def gradcam_step() -> Step:
    name = "Grad-CAM"
    have_models = all(any(path.exists() for path in choices) for choices in GRADCAM_MODELS)
    if have_models and REAL_LABELS.exists() and has_photos(REAL_PHOTOS):
        return Step(name, ["gradcam_figures.py"])
    return Step(name, None, "needs the real photos and both CNN models in models/")


def lighting_step(quick: bool) -> Step:
    name = "Lighting classification"
    if quick:
        return Step(name, None, "long experiment omitted by --quick")
    have_data = ((LIGHTING_DATA / "labels.csv").exists()
                 and (LIGHTING_DATA / "crops").is_dir())
    have_models = all(path.exists() for path in LIGHTING_MODELS)
    if have_data and have_models and REAL_LABELS.exists() and has_photos(REAL_PHOTOS):
        return Step(name, ["lighting_classification.py"])
    return Step(name, None, "needs stylematch_data_v2, all three CNN models and real photos")


def segmentation_steps(quick: bool) -> list[Step]:
    name = "Segmentation comparison"
    have_sample = (SEG_SAMPLE / "samples.csv").exists()
    have_raw = ((FASHIONPEDIA / "instances_attributes_val2020.json").exists()
                and (FASHIONPEDIA / "val_test2020.zip").exists())
    steps = []
    if not have_sample:
        if not have_raw:
            return [Step(name, None, f"no Fashionpedia validation files in "
                                     f"{_rel(FASHIONPEDIA)}/ (see data/README.md)")]
        steps.append(Step("Fashionpedia reference masks", ["fashionpedia_masks.py"]))
    if quick:
        steps.append(Step(f"{name} (figures only)",
                          ["segmentation_comparison.py", "--figures-only"])
                     if SEG_RAW_CSV.exists() else
                     Step(f"{name} (figures only)", None,
                          f"{_rel(SEG_RAW_CSV)} is missing: run once without --quick"))
    else:
        steps.append(Step(name, ["segmentation_comparison.py"]))
    return steps


def run(step: Step) -> tuple[str, float]:
    t0 = time.time()
    print(f"\n=== {step.name} ===", flush=True)
    result = subprocess.run([sys.executable, str(EXP / step.args[0]), *step.args[1:]],
                            cwd=ROOT)
    return ("done" if result.returncode == 0 else f"FAILED (exit {result.returncode})",
            time.time() - t0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true",
                    help="skip the 20-minute color ablation run (redraw its figures only)")
    ap.add_argument("--dry-run", action="store_true", help="only show what would run")
    args = ap.parse_args(argv)

    steps = plan(args.quick)
    results = []
    for step in steps:
        if step.args is None:
            results.append((step.name, f"skipped: {step.reason}", 0.0))
        elif args.dry_run:
            results.append((step.name, "would run: " + " ".join(step.args), 0.0))
        else:
            status, seconds = run(step)
            results.append((step.name, status, seconds))

    print("\n=== Summary ===")
    width = max(len(name) for name, _, _ in results)
    for name, status, seconds in results:
        took = f"  ({seconds:.0f}s)" if seconds else ""
        print(f"{name:<{width}}  {status}{took}")
    return 1 if any(s.startswith("FAILED") for _, s, _ in results) else 0


if __name__ == "__main__":
    sys.exit(main())
  
