"""Build the bundled sample gallery from the labelled real-photo test set.

Run from the repository root:
    python src/app/assets/prepare_real_samples.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[3]
PHOTOS = ROOT / "data" / "raw" / "real_photos"
LABELS = ROOT / "data" / "real_photos_labels.csv"
OUT = Path(__file__).resolve().parent / "samples"
LONG_SIDE = 1200
JPEG_QUALITY = 85


def sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


def title_for(description: str) -> str:
    return sentence_case(description.split(" (", 1)[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    with LABELS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            source = PHOTOS / row["file"]
            image = cv2.imread(str(source))
            if image is None:
                raise FileNotFoundError(source)
            height, width = image.shape[:2]
            scale = min(1.0, LONG_SIDE / max(height, width))
            if scale < 1:
                image = cv2.resize(image, (round(width * scale), round(height * scale)),
                                   interpolation=cv2.INTER_AREA)
            key = source.stem
            filename = f"{key}.jpg"
            if not cv2.imwrite(str(OUT / filename), image,
                               [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY,
                                cv2.IMWRITE_JPEG_OPTIMIZE, 1]):
                raise OSError(f"Could not write {OUT / filename}")
            description = sentence_case(row["description"].strip())
            pattern = row["pattern"].strip()
            label = f"{row['category']} · {pattern or 'pattern not labelled'}"
            manifest.append({
                "key": key,
                "file": filename,
                "title": title_for(row["description"].strip()),
                "caption": f"{description} — {label}",
                "category": row["category"].strip(),
                "pattern": pattern,
            })
    (OUT / "samples.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest)} samples to {OUT}")


if __name__ == "__main__":
    main()
