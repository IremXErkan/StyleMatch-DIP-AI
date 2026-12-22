"""Check application and experiment prerequisites."""

import argparse
import csv
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PHOTO_TYPES = {".jpg", ".jpeg", ".png"}

MODULES = (
    "streamlit",
    "cv2",
    "numpy",
    "PIL",
    "torch",
    "torchvision",
    "skimage",
    "sklearn",
    "scipy",
    "pandas",
    "rembg",
    "onnxruntime",
)


def valid_file(path):
    return path.is_file() and path.stat().st_size > 0


def has_photos(folder):
    if not folder.is_dir():
        return False

    return any(
        valid_file(path) and path.suffix.lower() in PHOTO_TYPES
        for path in folder.iterdir()
    )


def missing_dependencies():
    return [
        module
        for module in MODULES
        if importlib.util.find_spec(module) is None
    ]


def check_models(root, full=False):
    models = root / "models"
    problems = []

    category_v1 = models / "category_resnet18.pt"
    category_v2 = models / "category_resnet18_v2.pt"
    pattern = models / "pattern_resnet18.pt"

    if full:
        for model in (category_v1, category_v2, pattern):
            if not valid_file(model):
                problems.append(f"Missing model: {model.name}")
    else:
        if not any(valid_file(p) for p in (category_v1, category_v2)):
            problems.append("Missing category CNN model")

        if not valid_file(pattern):
            problems.append("Missing pattern CNN model")

    return problems


def check_real_photos(root):
    labels = root / "data" / "real_photos_labels.csv"
    photos = root / "data" / "raw" / "real_photos"

    if not valid_file(labels):
        return ["Missing real_photos_labels.csv"]

    problems = []
    count = 0

    with labels.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if "file" not in (reader.fieldnames or []):
            return ["Invalid photo labels: missing file column"]

        for row in reader:
            name = (row.get("file") or "").strip()

            if not name or Path(name).name != name:
                problems.append("Invalid photo filename in labels")
                continue

            count += 1

            if not valid_file(photos / name):
                problems.append(f"Missing real photo: {name}")

    if count == 0:
        problems.append("No photo entries found in labels")

    return problems


def check_experiment_data(root):
    problems = []
    raw = root / "data" / "raw" / "fashionpedia"

    for name in (
        "instances_attributes_val2020.json",
        "val_test2020.zip",
    ):
        if not valid_file(raw / name):
            problems.append(f"Missing Fashionpedia file: {name}")

    for name in ("stylematch_data", "stylematch_data_v2"):
        folder = root / "data" / "processed" / name

        if not valid_file(folder / "labels.csv"):
            problems.append(f"Missing labels.csv in {name}")

        if not has_photos(folder / "crops"):
            problems.append(f"Missing crops in {name}")

    if not has_photos(root / "data" / "test_conditions"):
        problems.append("Missing test-condition photos")

    problems.extend(check_real_photos(root))

    return problems


def main():
    parser = argparse.ArgumentParser(
        description="Check StyleMatch installation prerequisites"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also check experiment datasets",
    )
    args = parser.parse_args()

    problems = []

    for module in missing_dependencies():
        problems.append(f"Missing Python dependency: {module}")

    problems.extend(check_models(ROOT, args.full))

    if args.full:
        problems.extend(check_experiment_data(ROOT))

    print("\n=== StyleMatch Installation Check ===")

    if problems:
        for problem in problems:
            print(f"[MISSING] {problem}")

        print(f"\n{len(problems)} issue(s) found.")
        return 1

    print("[OK] All checked prerequisites are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
