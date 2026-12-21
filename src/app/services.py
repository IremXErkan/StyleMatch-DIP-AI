"""Cached calls into ``stylematch`` for the app. No UI code lives here.

Every public function is safe to call from the UI: user-facing problems are
raised as ``ImageError`` with a friendly message, everything else is caught per
pipeline step, logged to the console and reported in ``Analysis.messages``.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stylematch.analysis.color import (DominantColor, delta_e,  # noqa: E402
                                       dominant_colors, hsv_histogram, name_color)
from stylematch.classification.gradcam import Explanation, explain  # noqa: E402
from stylematch.classification.predict import Prediction, predict  # noqa: E402
from stylematch.conditions import all_lighting_conditions  # noqa: E402
from stylematch.evaluation.color_ablation import (CorrectionConfig,  # noqa: E402
                                                  nearest_delta_e)
from stylematch.preprocessing.reference_patch import (ReferencePatch,  # noqa: E402
                                                      detect_reference_patch)
from stylematch.preprocessing.segmentation import (apply_mask,  # noqa: E402
                                                   grabcut_garment, largest_component,
                                                   segment)
from stylematch.wardrobe.store import WardrobeItem  # noqa: E402

log = logging.getLogger("stylematch.app")

MAX_SIDE = 512                    # processing size: keeps one photo under 3 s
SEGMENT_SIDE = 320                # GrabCut runs on a smaller copy (about 3x faster,
                                  # same IoU on the bundled samples), mask is scaled up
MERGE_DELTA_E = 6.0               # display: merge clusters closer than this (ΔE00)
MAX_UPLOAD_MB = 15
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp"]
SAMPLES_DIR = Path(__file__).resolve().parent / "assets" / "samples"
EXAMPLE_WARDROBE_DIR = Path(__file__).resolve().parent / "assets" / "example_wardrobe"
SHEET_MARGIN = 0.02               # sheet dilation (share of the short side) kept out
                                  # of the garment mask
SHEET_TIP = "For more accurate colors, place a white A4 sheet in the photo."
OVEREXPOSED_TIP = ("The white sheet is overexposed. Retake the photo with less light or "
                   "lower exposure.")


def sheet_status(sheet: ReferencePatch | None) -> str:
    """``"missing"``, ``"ok"`` or ``"overexposed"``."""
    return "missing" if sheet is None else sheet.status


class ImageError(ValueError):
    """A problem with the user's file; the message is shown as is."""


class LRUCache:
    """Small thread-safe least-recently-used cache for results.

    Used instead of ``st.cache_data`` so a progress callback can update the
    UI while a result is computed (``st.cache_data`` replays UI calls made
    inside a cached function). One instance is shared by all sessions through
    ``st.cache_resource``.
    """

    def __init__(self, max_entries: int):
        self.max_entries = max_entries
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
        return None

    def put(self, key, value) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._data


@st.cache_resource(show_spinner=False)
def _caches() -> dict[str, LRUCache]:
    return {"analysis": LRUCache(48), "lab": LRUCache(16)}


@st.cache_resource(show_spinner=False)
def _rembg_session():
    """One shared U²-Net session; creating it loads the model weights."""
    from rembg import new_session

    return new_session("u2net")


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def decode_image(data: bytes) -> np.ndarray:
    """Bytes of a JPG/PNG/WebP file to a BGR uint8 image, EXIF rotation applied."""
    if not data:
        raise ImageError("The file is empty. Please choose a photo.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ImageError(f"This file is larger than {MAX_UPLOAD_MB} MB. "
                         "Please use a smaller photo.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in {"JPEG", "PNG", "WEBP", "MPO"}:
                raise ImageError("Please upload a JPG, PNG or WebP photo.")
            rgb = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageError("We couldn't read this file as a photo. "
                         "Please upload a JPG, PNG or WebP image.") from exc
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def downscale(image_bgr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    scale = max_side / max(image_bgr.shape[:2])
    if scale >= 1:
        return image_bgr
    return cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def image_hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def png_bytes(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    return buf.tobytes() if ok else b""


def segment_garment(image_bgr: np.ndarray, method: str = "grabcut",
                    seed: int = 42, sure_background: np.ndarray | None = None) -> np.ndarray:
    """Garment mask, computed on a copy of at most ``SEGMENT_SIDE`` px.

    ``sure_background`` (e.g. the white sheet) is never part of the garment.
    GrabCut uses ``grabcut_garment``: garments may reach the image border and
    a hanger at the top is removed.
    """
    small = downscale(image_bgr, SEGMENT_SIDE)
    sure = None
    if sure_background is not None and (sure_background > 0).any():
        sure = cv2.resize(sure_background, (small.shape[1], small.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    cv2.setRNGSeed(seed)
    if method == "grabcut":
        mask = grabcut_garment(small, sure)
    else:
        kwargs = {"session": _rembg_session()} if method == "rembg" else {}
        mask = segment(small, method=method, **kwargs)
        if sure is not None:
            mask[sure > 0] = 0
            mask = largest_component(mask)
    if small.shape != image_bgr.shape:
        h, w = image_bgr.shape[:2]
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    return mask


# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------

def _lab_to_bgr(lab: tuple[float, float, float]) -> tuple[int, int, int]:
    pixel = np.array([[lab]], dtype=np.float32)            # CIELAB, L in 0..100
    bgr = cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0]
    return tuple(int(round(float(np.clip(v, 0, 1)) * 255)) for v in bgr)


def merge_similar(colors: list[DominantColor],
                  max_delta_e: float = MERGE_DELTA_E) -> list[DominantColor]:
    """Merge clusters that look the same (ΔE00 below ``max_delta_e``).

    K-means always returns ``k`` clusters, so a plain or textured garment is
    split into several near-identical shades. For display those are merged
    into one color (share-weighted mean in CIELAB), largest first.
    """
    groups: list[list[DominantColor]] = []
    for color in sorted(colors, key=lambda c: -c.ratio):
        for group in groups:
            if delta_e(group[0].lab, color.lab) < max_delta_e:
                group.append(color)
                break
        else:
            groups.append([color])
    merged = []
    for group in groups:
        ratio = sum(c.ratio for c in group)
        lab = tuple(float(sum(c.lab[i] * c.ratio for c in group) / ratio) for i in range(3))
        bgr = _lab_to_bgr(lab) if len(group) > 1 else group[0].bgr
        merged.append(DominantColor(bgr=bgr, lab=lab, ratio=ratio, name=name_color(bgr)))
    return sorted(merged, key=lambda c: -c.ratio)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

WHITE_BALANCE_OPTIONS = {
    "reference_sheet": "White sheet (automatic)",
    "none": "None",
    "gray_world": "Gray World",
    "white_patch": "White Patch",
    "shades_of_gray": "Shades of Gray",
}
WB_STATS_OPTIONS = {"background": "Background", "image": "Whole image", "garment": "Garment"}
SEGMENTATION_OPTIONS = {
    "grabcut": "GrabCut",
    "otsu": "Otsu threshold",
    "rembg": "U²-Net",
}


@dataclass(frozen=True)
class Settings:
    """Processing settings. The defaults follow the color ablation results:
    white balance from a detected white sheet, no gamma, CLAHE optional."""

    segmentation: str = "grabcut"
    white_balance: str = "reference_sheet"
    wb_stats: str = "background"          # only for the gray-world family
    gamma: bool = False
    clahe: bool = False

    def __post_init__(self):
        if self.segmentation not in SEGMENTATION_OPTIONS:
            raise ValueError(f"Unknown segmentation '{self.segmentation}'")
        if self.white_balance not in WHITE_BALANCE_OPTIONS:
            raise ValueError(f"Unknown white balance '{self.white_balance}'")
        if self.wb_stats not in WB_STATS_OPTIONS:
            raise ValueError(f"Unknown statistics source '{self.wb_stats}'")

    @property
    def is_default(self) -> bool:
        return self == Settings()

    def correction(self) -> CorrectionConfig:
        if self.white_balance == "reference_sheet":
            return CorrectionConfig("reference_patch", self.gamma, self.clahe, "patch")
        stats = "garment" if self.white_balance == "none" else self.wb_stats
        return CorrectionConfig(self.white_balance, self.gamma, self.clahe, stats)

    def describe(self, sheet_usable: bool | None = None) -> str:
        """Plain-language summary, e.g. 'White sheet + CLAHE'.

        ``sheet_usable`` False (no sheet, or an overexposed one) means the
        white-sheet setting applied no white balance.
        """
        if self.white_balance == "reference_sheet":
            parts = ["White sheet" if sheet_usable is not False else "No white balance"]
        elif self.white_balance == "none":
            parts = ["No white balance"]
        else:
            parts = [f"{WHITE_BALANCE_OPTIONS[self.white_balance]} "
                     f"({WB_STATS_OPTIONS[self.wb_stats].lower()})"]
        if self.gamma:
            parts.append("gamma")
        if self.clahe:
            parts.append("CLAHE")
        return " + ".join(parts)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

STEP_NAMES = ("Preparing image", "Separating garment from background",
              "Looking for a white sheet", "Correcting light and color",
              "Measuring colors", "Recognizing garment type")


@dataclass
class Step:
    name: str
    ms: float
    ok: bool = True


@dataclass
class Analysis:
    image: np.ndarray                     # BGR, downscaled input
    mask: np.ndarray                      # uint8, 255 = garment
    sheet: ReferencePatch | None
    corrected: np.ndarray                 # BGR, whole image after correction
    garment_raw: np.ndarray               # BGR, garment on white, no correction
    garment: np.ndarray                   # BGR, garment on white, corrected
    colors: list[DominantColor]           # corrected garment colors, similar shades merged
    raw_colors: list[DominantColor]       # uncorrected, merged
    clusters: list[DominantColor]         # corrected K-means clusters before merging
    prediction: Prediction
    hsv_hist: np.ndarray                  # (18, 8) hue x saturation, sums to 1
    settings: Settings
    steps: list[Step] = field(default_factory=list)
    messages: list[tuple[str, str]] = field(default_factory=list)   # (kind, text)

    @property
    def main_color(self) -> DominantColor | None:
        return self.colors[0] if self.colors else None

    @property
    def sheet_found(self) -> bool:
        """A sheet was detected (it may still be overexposed)."""
        return self.sheet is not None

    @property
    def sheet_status(self) -> str:
        return sheet_status(self.sheet)

    @property
    def sheet_usable(self) -> bool:
        return self.sheet_status == "ok"

    @property
    def total_ms(self) -> float:
        return sum(s.ms for s in self.steps)

    @property
    def color_shift(self) -> float | None:
        """ΔE00 between the main color before and after correction."""
        if not self.colors or not self.raw_colors:
            return None
        return nearest_delta_e(self.raw_colors[0].lab, self.colors)


def early_sheet(image_bgr: np.ndarray) -> ReferencePatch | None:
    """The sheet found on the whole photo, before the garment is segmented.

    Kept (with a margin) out of the garment: GrabCut otherwise can join a sheet
    lying next to the garment. ``None`` if there is none or detection fails.
    """
    try:
        return detect_reference_patch(image_bgr)
    except Exception:  # noqa: BLE001 - segmentation works without it
        log.exception("Sheet detection before segmentation failed")
        return None


def sheet_margin(sheet: ReferencePatch | None) -> np.ndarray | None:
    """The sheet dilated by ``SHEET_MARGIN``: sure background for segmentation."""
    if sheet is None:
        return None
    size = max(3, round(SHEET_MARGIN * min(sheet.mask.shape[:2])) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.dilate(sheet.mask, kernel)


def find_sheet(image_bgr: np.ndarray, mask: np.ndarray,
               early: ReferencePatch | None = None) -> ReferencePatch | None:
    """The white sheet, checked again now that the garment mask is known.

    ``early`` is the sheet found on the whole photo before segmentation. The
    check outside the garment is preferred (it can not mistake part of a
    white garment for the sheet); if it finds nothing, for example because
    the margin around the garment clips a sheet lying close to it, the early
    sheet is kept as long as the garment mask does not cover it.
    """
    sheet = detect_reference_patch(image_bgr, mask)
    if sheet is not None or early is None:
        return sheet
    covered = float((mask[early.mask > 0] > 0).mean())
    return early if covered < 0.05 else None


def _run(steps: list[Step], name: str, func: Callable, fallback, messages: list,
         failure: str, progress: Callable[[str], None] | None):
    if progress:
        progress(name)
    start = time.perf_counter()
    try:
        result, ok = func(), True
    except Exception:  # noqa: BLE001 - never show a stack trace in the UI
        log.exception("Step '%s' failed", name)
        result, ok = fallback, False
        messages.append(("error", failure))
    steps.append(Step(name, (time.perf_counter() - start) * 1000, ok))
    return result


def analyze(image_bgr: np.ndarray, settings: Settings = Settings(),
            progress: Callable[[str], None] | None = None, seed: int = 42) -> Analysis:
    """Run the whole pipeline on one photo. Never raises for image content."""
    steps: list[Step] = []
    messages: list[tuple[str, str]] = []
    image = _run(steps, STEP_NAMES[0], lambda: downscale(image_bgr), image_bgr, messages,
                 "We couldn't resize the photo; using it at full size.", progress)
    full = np.full(image.shape[:2], 255, np.uint8)
    early: list[ReferencePatch | None] = [None]

    def _segment():
        early[0] = early_sheet(image)
        mask = segment_garment(image, settings.segmentation, seed, sheet_margin(early[0]))
        if not (mask > 0).any():
            raise ValueError("empty mask")
        return mask

    mask = _run(steps, STEP_NAMES[1], _segment, full, messages,
                "We couldn't separate the garment from the background, so the whole photo "
                "is used. A plain background helps.", progress)
    sheet = _run(steps, STEP_NAMES[2], lambda: find_sheet(image, mask, early[0]), None,
                 messages, "We couldn't check for a white sheet.", progress)
    corrected = _run(steps, STEP_NAMES[3],
                     lambda: settings.correction().apply(image, mask, patch=sheet),
                     image, messages, "Color correction failed, so the original colors "
                     "are shown.", progress)

    def _colors():
        return (dominant_colors(corrected, mask, seed=seed),
                merge_similar(dominant_colors(image, mask, seed=seed)),
                hsv_histogram(corrected, mask))

    clusters, raw_colors, hist = _run(
        steps, STEP_NAMES[4], _colors, ([], [], np.zeros(18 * 8)), messages,
        "We couldn't measure the colors of this photo.", progress)
    prediction = _run(steps, STEP_NAMES[5], lambda: predict(image, mask), Prediction(),
                      messages, "The garment classifier had a problem.", progress)

    if settings.white_balance == "reference_sheet":
        status = sheet_status(sheet)
        if status == "missing":
            messages.append(("tip", SHEET_TIP))
        elif status == "overexposed":
            messages.append(("warning", OVEREXPOSED_TIP))
    if (mask > 0).mean() > 0.97:
        messages.append(("info", "The garment seems to fill the whole photo; "
                                 "colors may include some background."))
    return Analysis(image=image, mask=mask, sheet=sheet, corrected=corrected,
                    garment_raw=apply_mask(image, mask), garment=apply_mask(corrected, mask),
                    colors=merge_similar(clusters), raw_colors=raw_colors,
                    clusters=clusters, prediction=prediction,
                    hsv_hist=np.asarray(hist).reshape(18, 8), settings=settings,
                    steps=steps, messages=messages)


def analyze_bytes(data: bytes, settings: Settings,
                  progress: Callable[[str], None] | None = None) -> Analysis:
    """Decode and analyze, cached by image hash and settings.

    Raises ``ImageError`` (friendly message) if the file is not a usable photo.
    """
    cache, key = _caches()["analysis"], (image_hash(data), settings)
    result = cache.get(key)
    if result is None:
        result = analyze(decode_image(data), settings, progress)
        cache.put(key, result)
    return result


def is_cached(data: bytes, settings: Settings) -> bool:
    return (image_hash(data), settings) in _caches()["analysis"]


@st.cache_resource(show_spinner=False)
def _explanation_cache() -> LRUCache:
    return LRUCache(24)


def explain_bytes(data: bytes, settings: Settings) -> dict[str, Explanation] | None:
    """Grad-CAM for both classifiers, cached by image hash and settings.

    Uses the image and mask of the (cached) analysis, so it explains exactly the
    prediction shown on the page. None when no model is available.
    """
    cache, key = _explanation_cache(), (image_hash(data), settings)
    if key in cache:
        return cache.get(key)
    a = analyze_bytes(data, settings)
    result = explain(a.image, a.mask)
    cache.put(key, result)
    return result


# ---------------------------------------------------------------------------
# Lighting lab
# ---------------------------------------------------------------------------

CONDITION_LABELS = {
    "original": "Original", "warm": "Warm lamp", "fluorescent": "Fluorescent",
    "cool": "Cool shade", "dim": "Dim (gamma)", "bright": "Bright (gamma)",
    "dim_gain": "Dim (camera)", "bright_gain": "Bright (camera)", "shadow": "Side shadow",
}


@dataclass
class LabCondition:
    key: str
    label: str
    image: np.ndarray                     # BGR, as degraded
    corrected: np.ndarray                 # BGR
    raw_main: DominantColor | None
    corrected_main: DominantColor | None
    raw_delta_e: float                    # nearest-match ΔE00 to the reference color
    corrected_delta_e: float
    sheet_status: str                     # "missing", "ok" or "overexposed"

    @property
    def sheet_found(self) -> bool:
        return self.sheet_status != "missing"


@dataclass
class LabResult:
    conditions: list[LabCondition]
    reference: DominantColor | None

    def mean_shift(self, corrected: bool) -> float:
        values = [c.corrected_delta_e if corrected else c.raw_delta_e
                  for c in self.conditions if c.key != "original"]
        values = [v for v in values if np.isfinite(v)]
        return float(np.mean(values)) if values else float("nan")


def lighting_lab(image_bgr: np.ndarray, settings: Settings = Settings(),
                 seed: int = 42) -> LabResult:
    """The garment under synthetic lighting conditions, before and after correction.

    The reference color is the main color of the original photo without
    correction; the shift is the nearest-match ΔE00 to it (as in the ablation).
    The garment mask of the original photo is reused for every condition (the
    ablation's "reference" mask mode): it isolates the effect of the light and
    keeps the lab fast enough for a live demo. The white sheet is handled as in
    ``analyze``: found on the whole photo first (kept out of the garment mask),
    then checked again outside the garment, under every condition.
    """
    image = downscale(image_bgr, 384)
    ref_mask = segment_garment(image, settings.segmentation, seed,
                               sheet_margin(early_sheet(image)))
    ref_colors = merge_similar(dominant_colors(image, ref_mask, seed=seed))
    reference = ref_colors[0] if ref_colors else None
    config = settings.correction()
    results = []
    mask = ref_mask
    for key, img in all_lighting_conditions(image).items():
        # As in ``analyze``: the sheet on the whole photo first, checked again
        # outside the garment, and used for the white balance as found.
        sheet = find_sheet(img, mask, early_sheet(img))
        corrected = config.apply(img, mask, patch=sheet)
        raw_c = merge_similar(dominant_colors(img, mask, seed=seed))
        cor_c = merge_similar(dominant_colors(corrected, mask, seed=seed))
        ref_lab = reference.lab if reference else None
        results.append(LabCondition(
            key=key, label=CONDITION_LABELS.get(key, key), image=img, corrected=corrected,
            raw_main=raw_c[0] if raw_c else None, corrected_main=cor_c[0] if cor_c else None,
            raw_delta_e=nearest_delta_e(ref_lab, raw_c) if ref_lab else float("nan"),
            corrected_delta_e=nearest_delta_e(ref_lab, cor_c) if ref_lab else float("nan"),
            sheet_status=sheet_status(sheet)))
    return LabResult(results, reference)


def lighting_lab_bytes(data: bytes, settings: Settings) -> LabResult:
    """Cached by image hash and settings; raises ``ImageError`` for bad files."""
    cache, key = _caches()["lab"], (image_hash(data), settings)
    result = cache.get(key)
    if result is None:
        result = lighting_lab(decode_image(data), settings)
        cache.put(key, result)
    return result


# ---------------------------------------------------------------------------
# Wardrobe
# ---------------------------------------------------------------------------

def crop_to_mask(image: np.ndarray, mask: np.ndarray, margin: float = 0.06,
                 square: bool = True) -> np.ndarray:
    """Crop to the garment's bounding box (with a margin, square by default)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return image
    h, w = mask.shape[:2]
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side_x, side_y = x1 - x0, y1 - y0
    if square:
        side_x = side_y = max(side_x, side_y)
    pad = int(round(margin * max(side_x, side_y)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half_x, half_y = side_x // 2 + pad, side_y // 2 + pad
    x0, x1 = max(0, cx - half_x), min(w, cx + half_x)
    y0, y1 = max(0, cy - half_y), min(h, cy + half_y)
    return image[y0:y1, x0:x1]


def thumbnail(image_bgr: np.ndarray, mask: np.ndarray, size: int = 320) -> bytes:
    """Garment on white, cropped to the mask with a margin, as PNG bytes."""
    ys, xs = np.nonzero(mask > 0)
    garment = apply_mask(image_bgr, mask)
    if len(xs):
        h, w = mask.shape
        pad = int(0.06 * max(h, w))
        garment = garment[max(0, ys.min() - pad):min(h, ys.max() + pad + 1),
                          max(0, xs.min() - pad):min(w, xs.max() + pad + 1)]
    # Square canvas so cards line up.
    side = max(garment.shape[:2])
    canvas = np.full((side, side, 3), 255, np.uint8)
    y0, x0 = (side - garment.shape[0]) // 2, (side - garment.shape[1]) // 2
    canvas[y0:y0 + garment.shape[0], x0:x0 + garment.shape[1]] = garment
    return png_bytes(cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA))


def make_wardrobe_item(analysis: Analysis, name: str = "", category: str | None = None,
                       pattern: str | None = None) -> WardrobeItem:
    """A wardrobe item from an analysis; ``category``/``pattern`` replace the model's
    guess when the true labels are known (our sample and example photos)."""
    pred = analysis.prediction
    return WardrobeItem(thumbnail=thumbnail(analysis.corrected, analysis.mask),
                        colors=list(analysis.colors), category=category or pred.category,
                        pattern=pattern or pred.pattern, name=name)


def color_distance(a: DominantColor, b: DominantColor) -> float:
    return delta_e(a.lab, b.lab)


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    key: str
    title: str
    caption: str
    path: Path
    category: str = ""
    pattern: str = ""

    def read(self) -> bytes:
        return self.path.read_bytes()


def list_samples(folder: Path = SAMPLES_DIR, manifest_name: str = "samples.json"
                 ) -> list[Sample]:
    """Bundled sample photos, described in ``samples.json``; missing files are skipped."""
    manifest = folder / manifest_name
    if not manifest.exists():
        return []
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.exception("Could not read %s", manifest)
        return []
    return [Sample(e["key"], e["title"], e.get("caption", ""), folder / e["file"],
                   e.get("category", ""), e.get("pattern", ""))
            for e in entries if (folder / e["file"]).exists()]


def list_example_wardrobe(folder: Path = EXAMPLE_WARDROBE_DIR) -> list[Sample]:
    """Product photos for a fuller demo wardrobe, described in ``items.json``.

    They come from the test split of the Fashion Product Images dataset (never seen in
    training) and carry the dataset's labels.
    """
    return list_samples(folder, "items.json")
