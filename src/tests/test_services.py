"""Tests for the app's service layer (no UI)."""

import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import services  # noqa: E402
from services import ImageError, Settings  # noqa: E402
from stylematch.analysis.color import DominantColor  # noqa: E402
from stylematch.conditions import (add_noise, apply_color_cast,  # noqa: E402
                                   change_exposure_gain)
from stylematch.evaluation.color_ablation import CorrectionConfig  # noqa: E402
from stylematch.preprocessing.segmentation import grabcut_segment, mask_iou  # noqa: E402
from stylematch.synthetic import (make_background, make_shirt, scene_shape,  # noqa: E402
                                  synthetic_garments)


def encode(image_bgr, fmt):
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def scenes():
    """A red shirt on gray under a warm lamp, with and without the white sheet."""
    out = {}
    for paper in (True, False):
        scene, mask = synthetic_garments(size=240, garments=("solid_red",),
                                         paper=paper)["solid_red__gray"]
        out[paper] = (apply_color_cast(scene, "warm"), mask)
    return out


# ---------------------------------------------------------------------------
# Images

@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_decode_accepts_jpg_png_webp(fmt):
    image = np.full((20, 30, 3), (40, 90, 200), np.uint8)
    decoded = services.decode_image(encode(image, fmt))
    assert decoded.shape == (20, 30, 3) and decoded.dtype == np.uint8
    assert np.abs(decoded.astype(int) - image).max() <= 8              # BGR order kept


@pytest.mark.parametrize("data, message", [
    (b"", "empty"),
    (b"not an image at all", "couldn't read"),
    (encode(np.zeros((8, 8, 3), np.uint8), "GIF"), "JPG, PNG or WebP"),
    (encode(np.zeros((8, 8, 3), np.uint8), "BMP"), "JPG, PNG or WebP"),
])
def test_decode_rejects_other_files_politely(data, message):
    with pytest.raises(ImageError, match=message):
        services.decode_image(data)


def test_decode_rejects_large_files(monkeypatch):
    monkeypatch.setattr(services, "MAX_UPLOAD_MB", 0.001)
    with pytest.raises(ImageError, match="larger than"):
        noise = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        services.decode_image(encode(noise, "PNG"))                    # ~12 KB > 1 KB


def test_decode_applies_exif_rotation():
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[0x0112] = 6                                                    # rotate 90° on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert services.decode_image(buf.getvalue()).shape[:2] == (40, 20)


def test_downscale_keeps_aspect_and_never_upscales():
    big = np.zeros((1200, 900, 3), np.uint8)
    assert services.downscale(big).shape[:2] == (512, 384)
    small = np.zeros((100, 50, 3), np.uint8)
    assert services.downscale(small) is small


def test_rembg_segmentation_reuses_the_cached_session(monkeypatch):
    image = np.zeros((24, 32, 3), np.uint8)
    cached_session = object()
    calls = []

    monkeypatch.setattr(services, "_rembg_session", lambda: cached_session)

    def fake_segment(img, method, **kwargs):
        calls.append((method, kwargs))
        return np.full(img.shape[:2], 255, np.uint8)

    monkeypatch.setattr(services, "segment", fake_segment)
    mask = services.segment_garment(image, "rembg")
    assert np.all(mask == 255)
    assert calls == [("rembg", {"session": cached_session})]


def test_crop_and_thumbnail():
    image = np.full((100, 200, 3), 255, np.uint8)
    mask = np.zeros((100, 200), np.uint8)
    mask[40:60, 50:90] = 255
    crop = services.crop_to_mask(image, mask)
    assert crop.shape[0] == crop.shape[1] and crop.shape[0] < 60
    assert services.crop_to_mask(image, np.zeros_like(mask)) is image
    png = services.thumbnail(image, mask, size=64)
    assert Image.open(io.BytesIO(png)).size == (64, 64)


# ---------------------------------------------------------------------------
# Settings

def test_default_settings_use_the_white_sheet_without_gamma():
    settings = Settings()
    assert settings.is_default
    assert settings.correction() == CorrectionConfig("reference_patch", False, False, "patch")
    assert Settings(clahe=True).correction() == CorrectionConfig("reference_patch", False,
                                                                 True, "patch")
    assert Settings(white_balance="none").correction().white_balance == "none"
    assert Settings(white_balance="shades_of_gray", wb_stats="image",
                    gamma=True).correction() == CorrectionConfig("shades_of_gray", True,
                                                                 False, "image")
    assert settings.describe(True) == "White sheet" == settings.describe()
    assert settings.describe(False) == "No white balance"
    assert Settings(white_balance="gray_world", wb_stats="background",
                    clahe=True).describe() == "Gray World (background) + CLAHE"


def test_unknown_settings_are_rejected():
    with pytest.raises(ValueError):
        Settings(white_balance="magic")
    with pytest.raises(ValueError):
        Settings(wb_stats="sky")


def test_settings_are_hashable_cache_keys():
    assert hash(Settings()) == hash(Settings())
    assert len({Settings(), Settings(clahe=True), Settings()}) == 2


# ---------------------------------------------------------------------------
# Colors

def _color(lab, ratio):
    return DominantColor(bgr=(0, 0, 0), lab=lab, ratio=ratio, name="x")


def test_merge_similar_merges_close_shades_only():
    colors = [_color((50, 60, 40), 0.4), _color((51, 61, 40), 0.3), _color((30, 0, -40), 0.3)]
    merged = services.merge_similar(colors)
    assert len(merged) == 2
    assert merged[0].ratio == pytest.approx(0.7)
    assert merged[0].lab[0] == pytest.approx((50 * 0.4 + 51 * 0.3) / 0.7)
    assert merged[0].name == "red" and merged[0].hex.startswith("#")
    assert services.merge_similar([]) == []


# ---------------------------------------------------------------------------
# Analysis

def test_analysis_with_sheet_balances_the_photo(scenes):
    image, _ = scenes[True]
    steps = []
    result = services.analyze(image, progress=steps.append)
    assert result.sheet_found and not result.messages
    assert steps == list(services.STEP_NAMES)
    assert all(step.ok for step in result.steps) and result.total_ms > 0
    assert result.main_color.name == "red"
    # The warm cast is removed: the sheet turns neutral.
    sheet = result.corrected[result.sheet.mask > 0].astype(float).mean(axis=0)
    assert np.ptp(sheet) < 6
    assert result.prediction.is_empty
    assert result.hsv_hist.shape == (18, 8)
    assert result.image.shape == result.corrected.shape


def test_analysis_without_sheet_skips_white_balance_and_shows_the_tip(scenes):
    image, _ = scenes[False]
    result = services.analyze(image)
    assert not result.sheet_found
    assert ("tip", services.SHEET_TIP) in result.messages
    assert np.array_equal(result.corrected, result.image)               # nothing applied
    assert result.color_shift == pytest.approx(0, abs=1e-6)


def _sheet_next_to_garment(gap=2, size=240, cast="warm"):
    """A denim shirt on beige with the sheet almost touching its sleeve (sura_4)."""
    h, w = scene_shape(size)
    scene = make_background("beige", (h, w))
    shirt, garment = make_shirt((140, 90, 50), size=size)
    garment = np.pad(garment, ((0, 0), (0, w - size)))
    scene[garment > 0] = np.pad(shirt, ((0, 0), (0, w - size), (0, 0)))[garment > 0]
    sheet = np.zeros((h, w), np.uint8)
    x0, y0 = 195 + gap, int(0.45 * h)
    sheet[y0:y0 + 100, x0:x0 + 70] = 255
    scene[sheet > 0] = (240, 242, 244)
    if cast:
        scene = apply_color_cast(scene, cast)
    return add_noise(scene, sigma=3), garment, sheet


def test_sheet_next_to_the_garment_is_kept_out_of_the_mask():
    image, garment, sheet = _sheet_next_to_garment()
    # The plain rectangle GrabCut joins the sheet to the garment, and the sheet is
    # then not found outside the mask: no white balance at all.
    cv2.setRNGSeed(42)
    plain = grabcut_segment(image)
    assert (plain[sheet > 0] > 0).mean() > 0.5
    assert services.detect_reference_patch(image, plain) is None

    result = services.analyze(image)
    assert result.sheet_found and result.sheet_usable
    assert not (result.mask[sheet > 0] > 0).any()
    assert mask_iou(result.sheet.mask, sheet) > 0.9
    assert mask_iou(result.mask, garment) > 0.95
    corrected = result.corrected[sheet > 0].astype(float).mean(axis=0)
    assert np.ptp(corrected) < 6                     # the warm cast is removed


def test_early_sheet_is_kept_when_the_second_check_misses_it(monkeypatch):
    """The check outside the garment can miss a sheet close to it; keep the early one."""
    image, garment, _ = _sheet_next_to_garment(gap=6)
    early = services.detect_reference_patch(image)
    assert early is not None
    monkeypatch.setattr(services, "detect_reference_patch", lambda img, mask=None: None)
    assert services.find_sheet(image, garment, early) is early
    covering = np.full_like(garment, 255)
    assert services.find_sheet(image, covering, early) is None


def test_white_garment_without_sheet_is_not_cut():
    """No sheet: the early check on the whole photo must not take a white shirt for one."""
    scene, garment = synthetic_garments(size=240, backgrounds=("wood",),
                                        garments=("solid_white",))["solid_white__wood"]
    result = services.analyze(scene)
    assert not result.sheet_found
    assert mask_iou(result.mask, garment) > 0.9


def test_overexposed_sheet_is_shown_but_not_used():
    scene, _ = synthetic_garments(size=240, backgrounds=("wood",), garments=("solid_red",),
                                  paper=True)["solid_red__wood"]
    bright = change_exposure_gain(scene, 1.8)
    result = services.analyze(bright)
    assert result.sheet_found and result.sheet_status == "overexposed"
    assert not result.sheet_usable and result.sheet.clipped_share > 0.2
    assert ("warning", services.OVEREXPOSED_TIP) in result.messages
    assert ("tip", services.SHEET_TIP) not in result.messages
    assert np.array_equal(result.corrected, result.image)               # no white balance
    assert result.settings.describe(result.sheet_usable) == "No white balance"


def test_sheet_status_values(scenes):
    assert services.sheet_status(None) == "missing"
    assert services.analyze(scenes[True][0]).sheet_status == "ok"
    assert services.analyze(scenes[False][0]).sheet_status == "missing"


def test_other_methods_stay_selectable(scenes):
    image, _ = scenes[True]
    result = services.analyze(image, Settings(white_balance="gray_world", wb_stats="image"))
    assert not any(kind == "tip" for kind, _ in result.messages)
    assert not np.array_equal(result.corrected, result.image)


def test_analysis_never_raises_on_odd_images():
    for image in (np.zeros((40, 40, 3), np.uint8), np.full((3, 500, 3), 200, np.uint8)):
        result = services.analyze(image)
        assert isinstance(result, services.Analysis)
        assert all(kind in {"tip", "info", "warning", "error"}
                   for kind, _ in result.messages)


def test_failing_step_gives_a_friendly_message(scenes, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(services, "dominant_colors", boom)
    result = services.analyze(scenes[True][0])
    errors = [text for kind, text in result.messages if kind == "error"]
    assert errors and "internal detail" not in errors[0]
    assert result.colors == [] and result.main_color is None


def test_analyze_bytes_is_cached_by_content_and_settings(scenes):
    data = encode(scenes[True][0], "PNG")
    assert not services.is_cached(data, Settings(clahe=True))
    first = services.analyze_bytes(data, Settings(clahe=True))
    assert services.is_cached(data, Settings(clahe=True))
    assert services.analyze_bytes(data, Settings(clahe=True)) is first
    assert not services.is_cached(data, Settings())
    with pytest.raises(ImageError):
        services.analyze_bytes(b"junk", Settings())


def test_lru_cache_evicts_the_oldest_entry():
    cache = services.LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1                                          # a is now recent
    cache.put("c", 3)
    assert "b" not in cache and cache.get("a") == 1 and cache.get("c") == 3


def test_wardrobe_item_from_analysis(scenes):
    result = services.analyze(scenes[True][0])
    item = services.make_wardrobe_item(result, "Red tee")
    assert item.name == "Red tee" and item.main_color.name == "red"
    assert item.thumbnail.startswith(b"\x89PNG") and item.category is None


# ---------------------------------------------------------------------------
# Lighting lab and samples

def test_lighting_lab_correction_reduces_the_shift():
    scene, _ = synthetic_garments(size=240, garments=("solid_red",),
                                  paper=True)["solid_red__gray"]
    result = services.lighting_lab(scene)
    keys = [c.key for c in result.conditions]
    assert keys[0] == "original" and {"dim_gain", "bright_gain", "warm"} <= set(keys)
    assert result.reference.name == "red"
    assert result.mean_shift(corrected=True) < result.mean_shift(corrected=False)
    warm = next(c for c in result.conditions if c.key == "warm")
    assert warm.sheet_status == "ok" and warm.corrected_delta_e < warm.raw_delta_e
    statuses = {c.key: c.sheet_status for c in result.conditions}
    assert set(statuses.values()) <= {"ok", "overexposed", "missing"}


def test_lighting_lab_flags_the_overexposed_sheet():
    scene, _ = synthetic_garments(size=240, backgrounds=("wood",), garments=("solid_red",),
                                  paper=True)["solid_red__wood"]
    bright = next(c for c in services.lighting_lab(scene).conditions if c.key == "bright_gain")
    assert bright.sheet_found and bright.sheet_status == "overexposed"


def test_lighting_lab_finds_the_sheet_first_like_analyze(monkeypatch):
    """Sheet next to the garment: kept out of the mask and found under every light,
    even when the check outside the garment misses it."""
    image, _, sheet = _sheet_next_to_garment(cast=None)
    calls = []
    real = services.detect_reference_patch

    def whole_photo_only(img, mask=None):
        calls.append(mask is None)
        return real(img) if mask is None else None

    monkeypatch.setattr(services, "detect_reference_patch", whole_photo_only)
    monkeypatch.setattr(services, "segment_garment", _spy_segment(sheet))
    result = services.lighting_lab(image)
    assert calls and calls[0]                          # the whole photo comes first
    statuses = {c.key: c.sheet_status for c in result.conditions}
    assert statuses["original"] == statuses["warm"] == statuses["cool"] == "ok"
    warm = next(c for c in result.conditions if c.key == "warm")
    assert warm.corrected_delta_e < warm.raw_delta_e


def _spy_segment(sheet):
    real = services.segment_garment

    def segment(image, method="grabcut", seed=42, sure_background=None):
        assert sure_background is not None                # the sheet is sure background
        scaled = cv2.resize(sheet, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        assert (sure_background[scaled > 0] > 0).all()
        mask = real(image, method, seed, sure_background)
        assert not (mask[scaled > 0] > 0).any()
        return mask
    return segment


def test_bundled_samples_load_and_match_their_manifest():
    samples = services.list_samples()
    assert len(samples) == 21
    manifest = json.loads((services.SAMPLES_DIR / "samples.json").read_text("utf-8"))
    assert [s.key for s in samples] == [e["key"] for e in manifest]
    assert len({s.key for s in samples}) == len({services.image_hash(s.read()) for s in samples})
    for sample in samples:
        assert sample.title and sample.caption and sample.category
        assert sample.path.suffix.lower() == ".jpg"
        image = services.decode_image(sample.read())
        assert max(image.shape[:2]) <= 1200


def test_samples_missing_manifest_or_files(tmp_path):
    assert services.list_samples(tmp_path) == []
    (tmp_path / "samples.json").write_text(json.dumps(
        [{"key": "a", "title": "A", "file": "missing.jpg"}]), encoding="utf-8")
    assert services.list_samples(tmp_path) == []
    (tmp_path / "samples.json").write_text("{broken", encoding="utf-8")
    assert services.list_samples(tmp_path) == []
