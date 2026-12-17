"""Generate synthetic sample scenes (no license issues) into ``samples/synthetic/``.

The app's bundled samples (``samples/samples.json``) are now real photos of our own
garments; these synthetic scenes are kept for testing the pipeline.

Run from the repository root:
    python src/app/assets/make_samples.py

Each sample is a synthetic garment scene under one lighting condition; most
contain a white A4-like sheet so the default correction can be demonstrated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stylematch.conditions import add_noise, all_lighting_conditions  # noqa: E402
from stylematch.synthetic import synthetic_garments  # noqa: E402

OUT = Path(__file__).resolve().parent / "samples" / "synthetic"

SAMPLES = [
    ("red_tee_warm", "solid_red", "wood", True, "warm",
     "Red tee, warm lamp", "Wooden floor, white sheet, tungsten-like light"),
    ("striped_tee_daylight", "striped_blue", "beige", True, "original",
     "Striped tee, daylight", "Beige sheet, white paper, neutral light"),
    ("two_tone_fluorescent", "two_tone_beige_green", "fabric", True, "fluorescent",
     "Two-tone top, office light", "Teal fabric, white sheet, fluorescent cast"),
    ("navy_tee_no_sheet", "solid_navy", "gray", False, "cool",
     "Navy tee, no sheet", "Gray wall, cool shade, no white reference"),
    ("white_tee_dim", "solid_white", "wood", True, "dim_gain",
     "White tee, dim room", "Wooden floor, white sheet, low light"),
    ("black_stripes_shadow", "striped_black", "beige", True, "shadow",
     "Black stripes, side shadow", "Beige sheet, white paper, uneven light"),
]


def soften(scene: np.ndarray, mask: np.ndarray, seed: int) -> np.ndarray:
    """Make a flat synthetic scene look a little more like a photo."""
    out = scene.astype(np.float32)
    # Soft drop shadow under the garment.
    shadow = cv2.GaussianBlur(np.roll(mask, (10, 8), axis=(0, 1)).astype(np.float32) / 255,
                              (0, 0), 9)
    out *= (1 - 0.22 * shadow * (mask == 0))[..., None]
    # Gentle fabric shading: lighter at the top, darker at the hem.
    h = scene.shape[0]
    shade = np.linspace(1.04, 0.94, h, dtype=np.float32)[:, None]
    out = np.where((mask > 0)[..., None], out * shade[..., None], out)
    out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (3, 3), 0.7)
    return add_noise(out, sigma=2.0, seed=seed)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (key, garment, background, paper, condition, title, caption) in enumerate(SAMPLES):
        scene, mask = synthetic_garments(size=480, backgrounds=(background,), paper=paper,
                                         garments=(garment,))[f"{garment}__{background}"]
        photo = all_lighting_conditions(soften(scene, mask, seed=i))[condition]
        cv2.imwrite(str(OUT / f"{key}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        manifest.append({"key": key, "file": f"{key}.jpg", "title": title, "caption": caption})
    (OUT / "samples.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest)} samples to {OUT}")


if __name__ == "__main__":
    main()
