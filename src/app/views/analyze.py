"""Analyze: the main demo screen. Photo in, pipeline, colors and prediction out."""

from __future__ import annotations

import logging
from html import escape

import cv2
import numpy as np
import streamlit as st

import components as ui
import services
import state
import theme
from components.settings_panel import settings_popover

log = logging.getLogger("stylematch.app")
PAGE = "analyze"


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def _use_upload(key: str, kind: str) -> None:
    file = st.session_state.get(key)
    if file is not None:
        state.set_photo(PAGE, state.PhotoSource(kind, file.name or "Camera photo",
                                                file.getvalue()))
    elif (current := state.photo(PAGE)) is not None and current.kind == kind:
        state.set_photo(PAGE, None)           # the user removed the file


def _use_sample(sample: services.Sample) -> None:
    state.set_photo(PAGE, state.PhotoSource("sample", sample.title, sample.read()))


GUIDE = [("crop_portrait", "One garment per photo",
          "Laid flat or on a hanger, the whole garment in the frame."),
         ("description", "A white A4 sheet in a corner",
          "Flat, not touching the garment. It is the reference for true white."),
         ("light_mode", "Even light",
          "Any lamp works, the sheet removes its tint. Avoid hard shadows.")]


def _filter_samples(samples: list[services.Sample], category: str,
                    pattern: str) -> list[services.Sample]:
    """Filter the sample gallery while keeping its stable manifest order."""
    return [sample for sample in samples
            if (category == "All categories" or sample.category == category)
            and (pattern == "All patterns"
                 or (sample.pattern or "Not labelled") == pattern)]


def _sample_gallery(samples: list[services.Sample]) -> None:
    st.html('<p class="sm-label">Or try one of our photos</p>')
    filters = st.columns(2, gap="small")
    categories = ["All categories", *sorted({s.category for s in samples if s.category})]
    patterns = ["All patterns", *sorted({s.pattern or "Not labelled" for s in samples})]
    with filters[0]:
        category = st.selectbox("Filter by category", categories,
                                key="sample-category-filter")
    with filters[1]:
        pattern = st.selectbox("Filter by pattern", patterns, key="sample-pattern-filter")
    shown = _filter_samples(samples, category, pattern)
    st.caption(f"{len(shown)} of {len(samples)} photos")
    with st.container(key="wells-samples"):
        per_row = 7                       # all 21 photos in three short rows
        for start in range(0, len(shown), per_row):
            for col, sample in zip(st.columns(per_row, gap="small"),
                                   shown[start:start + per_row]):
                with col:
                    st.image(sample.read(), width="stretch")
                    st.button(sample.title, key=f"sample-{sample.key}",
                              on_click=_use_sample, args=(sample,), width="stretch",
                              help=sample.caption)


def photo_input() -> None:
    samples = services.list_samples()
    left, right = st.columns([1, 1], gap="large")
    with left:
        mode = st.segmented_control("Photo source", ["Upload a photo", "Use camera"],
                                    default="Upload a photo", key="analyze-mode",
                                    label_visibility="collapsed")
        if mode == "Use camera":
            st.camera_input("Take a photo of one garment", key="analyze-camera",
                            on_change=_use_upload, args=("analyze-camera", "camera"))
        else:
            st.file_uploader("Drop a garment photo here", type=services.UPLOAD_TYPES,
                             key="analyze-upload", on_change=_use_upload,
                             args=("analyze-upload", "upload"),
                             help="JPG, PNG or WebP, up to 15 MB.")
    with right:
        rows = "".join(f'<div class="g"><span class="ic" aria-hidden="true">{icon}</span>'
                       f'<div><div class="t">{t}</div><p class="sm-caption">{body}</p></div>'
                       '</div>' for icon, t, body in GUIDE)
        st.html(f'<div class="sm-guide" style="margin-top:4px">{rows}</div>')
    if not samples:
        return
    st.space("small")
    _sample_gallery(samples)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def _captions(a: services.Analysis) -> dict[str, str]:
    s = a.settings
    seg = services.SEGMENTATION_OPTIONS[s.segmentation]
    if a.sheet_status == "ok":
        sheet = "Found a bright, low-saturation rectangle: thresholds, morphology, contour fit."
    elif a.sheet_status == "overexposed":
        sheet = (f"Found the sheet, but {a.sheet.clipped_share:.0%} of it is clipped to pure "
                 "white, so it can't measure the light.")
    else:
        sheet = "No white sheet found. Colors may carry the light's tint."
    if s.white_balance != "reference_sheet" and a.sheet_usable:
        sheet += " Not used with the current setting."
    if s.white_balance == "reference_sheet":
        if a.sheet_usable:
            corrected = "Channel gains turn the sheet neutral white, removing the color cast."
        elif a.sheet_found:
            corrected = "No white balance applied: the overexposed sheet is not reliable."
        else:
            corrected = "No white balance applied, nothing to calibrate on."
    else:
        corrected = f"Corrected with {s.describe()}."
    if s.clahe and s.white_balance == "reference_sheet":
        corrected += " CLAHE adds local contrast."
    return {
        "original": f"Your photo, scaled to {max(a.image.shape[:2])} px for speed.",
        "mask": f"{seg} separates the garment; opening, closing and hole filling clean it.",
        "sheet": sheet,
        "corrected": corrected,
        "garment": "Background removed: colors are measured on these pixels only.",
    }


def pipeline(a: services.Analysis) -> None:
    cap = _captions(a)
    original = services.to_rgb(a.image)
    sheet_img = ui.outline_sheet(original, a.sheet.corners if a.sheet else None,
                                 warning=a.sheet_status == "overexposed")
    if not a.sheet_found:                     # faded: nothing was found here
        sheet_img = cv2.addWeighted(sheet_img, 0.45, np.full_like(sheet_img, 255), 0.55, 0)
    steps = [("Original", original, cap["original"]),
             ("Garment mask", a.mask, cap["mask"]),
             ("White sheet", sheet_img, cap["sheet"]),
             ("Corrected", services.to_rgb(a.corrected), cap["corrected"]),
             ("Garment only", services.to_rgb(a.garment), cap["garment"])]
    for col, (number, (title, image, caption)) in zip(st.columns(5, gap="small"),
                                                       enumerate(steps, 1)):
        with col:
            ui.step_card(number, title, image, caption, key=f"step-{number}")


def color_results(a: services.Analysis, colors_col, compare_col) -> None:
    with colors_col, theme.card("row-colors", gap="small"):
        st.subheader("Main color", anchor=False)
        ui.main_color(a.main_color)
        st.space("xsmall")
        st.html('<p class="sm-label">All colors, by share of the garment</p>')
        ui.palette_strip(a.colors)
        ui.color_chips(a.colors)
    with compare_col, theme.card("row-compare", gap="small"):
        st.subheader("Before and after", anchor=False)
        ui.compare_slider(services.to_rgb(services.crop_to_mask(a.garment_raw, a.mask)),
                          services.to_rgb(services.crop_to_mask(a.garment, a.mask)))
        before, after = st.columns(2, gap="small")
        for col, title, colors in ((before, "As photographed", a.raw_colors),
                                   (after, "Corrected", a.colors)):
            with col:
                st.html(f'<p class="sm-label" style="margin:2px 0 4px">{title}</p>')
                ui.color_chips(colors[:1], show_share=False, small=True)
        shift = a.color_shift
        if shift is not None:
            verdict = ("barely visible" if shift < 2.3 else "noticeable" if shift < 5
                       else "clearly different")
            st.html(f'<p class="sm-caption">The main color moved by ΔE00 {shift:.1f}, '
                    f'{verdict}. Around 1 is barely visible, above 5 clearly different.</p>')


def _add_to_wardrobe(a: services.Analysis, key: str, name_key: str) -> None:
    gender = st.session_state.get("analyze-gender", "unisex")
    st.session_state["last-garment-gender"] = gender
    item = services.make_wardrobe_item(a, st.session_state.get(name_key, "").strip(),
                                      gender=gender)
    state.wardrobe().add(item)
    st.session_state.setdefault("added", set()).add(key)
    st.toast(f"Added “{item.display_name}” to your wardrobe", icon=":material/check_circle:")


def result_panel(a: services.Analysis, source: state.PhotoSource) -> None:
    """Garment type and the save form in one card, so the three cards of the row match."""
    key = (services.image_hash(source.data), a.settings)
    added = key in st.session_state.get("added", set())
    with theme.card("row-result", gap="small"):
        ui.prediction_card(a.prediction)
        st.html('<hr class="sm-rule">')
        main = a.main_color.name if a.main_color else ""
        kind = a.prediction.category or "garment"
        name_key = f"name-{key[0]}"
        st.text_input("Name in your wardrobe", key=name_key,
                      placeholder=f"{main} {kind}".strip().capitalize(), max_chars=40)
        genders = ["women", "men", "unisex"]
        st.session_state.setdefault("analyze-gender",
                                    st.session_state.get("last-garment-gender", "unisex"))
        gender = st.selectbox("Wardrobe category", genders, format_func=str.capitalize,
                              key="analyze-gender", disabled=added)
        st.session_state["last-garment-gender"] = gender
        st.button("Added to wardrobe" if added else "Add to wardrobe",
                  icon=":material/check:" if added else ":material/add:",
                  type="primary", width="stretch", disabled=added or not a.colors,
                  on_click=_add_to_wardrobe, args=(a, key, name_key))
        if added:
            st.page_link("views/wardrobe.py", label="Open wardrobe")


GRADCAM_CAPTION = "Red = regions that drove the prediction most; blue = regions it ignored."
GRADCAM_TITLES = {"category": "Category", "pattern": "Pattern"}


def model_attention(source: state.PhotoSource, settings: services.Settings) -> None:
    """Grad-CAM overlays, computed only while the section is open."""
    section = st.expander("Where the model looked", icon=":material/visibility:",
                          key="gradcam-open", on_change="rerun")
    with section:
        if not section.open:
            return
        with st.spinner("Computing the heat maps…"):
            result = services.explain_bytes(source.data, settings)
        if result is None:
            st.html('<div class="sm-callout neutral"><span class="ic" aria-hidden="true">'
                    'model_training</span><div><b>Model coming soon</b><br><span '
                    'class="sm-muted">The heat maps need the trained category and pattern '
                    'models.</span></div></div>')
            return
        cols = st.columns(4, gap="medium")
        for col, task in zip(cols, GRADCAM_TITLES):
            e = result.get(task)
            with col:
                if e is None:
                    st.html(f'<p class="sm-muted">{GRADCAM_TITLES[task]}: '
                            'not available yet</p>')
                    continue
                st.html(f'<p><b>{GRADCAM_TITLES[task]}:</b> <span style="text-transform:'
                        f'capitalize">{escape(e.label)}</span> '
                        f'<span class="sm-muted">({e.confidence:.0%})</span></p>')
                st.image(services.to_rgb(e.overlay), width="stretch")
                if e.attention is not None:
                    st.caption(f"Attention on garment: {e.attention:.0%}")
        st.caption(GRADCAM_CAPTION)


def technical_details(a: services.Analysis) -> None:
    with st.expander("Technical details", icon=":material/data_object:"):
        colors, hist, timing = st.tabs(["Color values", "HSV histogram", "Processing time"])
        with colors:
            st.caption("Dominant colors after correction (K-means in CIELAB, similar shades "
                       "merged), then the raw clusters before merging.")
            ui.color_table(a.colors)
            ui.color_table(a.clusters)
        with hist:
            st.caption("Hue distribution of the corrected garment pixels (HSV, 18 bins).")
            ui.hue_chart(a.hsv_hist)
        with timing:
            rows = [{"Step": s.name, "Time (ms)": round(s.ms), "Status":
                     "ok" if s.ok else "failed"} for s in a.steps]
            rows.append({"Step": "Total", "Time (ms)": round(a.total_ms), "Status": ""})
            st.dataframe(rows, hide_index=True, width="stretch")
            st.caption(f"Settings: {a.settings.describe(a.sheet_usable)}. Segmentation: "
                       f"{services.SEGMENTATION_OPTIONS[a.settings.segmentation]}.")


# ---------------------------------------------------------------------------

def run_analysis(source: state.PhotoSource, settings: services.Settings):
    if services.is_cached(source.data, settings):
        return services.analyze_bytes(source.data, settings)
    slot = st.empty()
    with slot.status("Analyzing your garment…", expanded=False) as status:
        try:
            a = services.analyze_bytes(source.data, settings,
                                       lambda step: status.update(label=f"{step}…"))
        except services.ImageError as exc:
            status.update(label="We couldn't use this photo", state="error")
            ui.callout(str(exc), "error")
            return None
        except Exception:  # noqa: BLE001 - friendly message, details in the console
            log.exception("Analysis failed")
            status.update(label="Something went wrong", state="error")
            ui.callout("Something went wrong while analyzing this photo. Please try "
                       "another photo or a sample.", "error")
            return None
    slot.empty()
    return a


settings = state.settings()
with st.container(horizontal=True, vertical_alignment="top"):
    with st.container():
        theme.page_header("Analyze a garment",
                          "One photo of one garment. We separate it from the background, "
                          "correct the light and measure its true colors.")
    settings = settings_popover("analyze")
photo_input()

source = state.photo(PAGE)
if source is None:
    theme.band()
    st.space("small")
    ui.empty_state("add_photo_alternate", "Add a photo to begin",
                   "Upload or take a photo of one garment, or pick one of our photos above.",
                   key="analyze-empty")
    st.stop()

analysis = run_analysis(source, settings)
if analysis is None:
    st.stop()
theme.band([c.hex for c in analysis.colors], [c.ratio for c in analysis.colors])
st.space("medium")
title_col, name_col = st.columns([3, 2], vertical_alignment="bottom")
with title_col:
    st.subheader("How the photo was processed", anchor=False)
name_col.html(f'<p class="sm-caption" style="text-align:right">{escape(source.name)} '
              f'({source.label.lower()})</p>')
for kind, text in analysis.messages:
    ui.callout(text, kind)
pipeline(analysis)
st.space("small")
colors_col, compare_col, side_col = st.columns(3, gap="medium")
color_results(analysis, colors_col, compare_col)
with side_col:
    result_panel(analysis, source)
model_attention(source, settings)
technical_details(analysis)
