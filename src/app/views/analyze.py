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


def photo_input() -> None:
    samples = services.list_samples()
    left, right = st.columns([5, 4], gap="large")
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
                             help="JPG, PNG or WebP, up to 15 MB. One garment, laid flat or "
                                  "hanging, with a white A4 sheet in a corner for best colors.")
    with right:
        st.html('<p class="sm-eyebrow" style="margin-top:4px">Try a sample</p>')
        if not samples:
            st.caption("No bundled samples found.")
        with st.container(horizontal=True, wrap=True, gap="small"):
            for sample in samples:
                with st.container(width=112, gap="xxsmall"):
                    st.image(sample.read(), width="stretch")
                    st.button(sample.title.split(",")[0], key=f"sample-{sample.key}",
                              on_click=_use_sample, args=(sample,), width="stretch",
                              help=f"{sample.title}: {sample.caption}")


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
    st.subheader("How the photo was processed", anchor=False)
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
    with colors_col, theme.card("row-colors"):
        st.subheader("Colors", anchor=False)
        ui.main_color(a.main_color)
        st.html('<p class="sm-eyebrow" style="margin-top:12px">All colors</p>')
        ui.color_chips(a.colors)
    with compare_col, theme.card("row-compare"):
        st.subheader("Before and after", anchor=False)
        before, after = st.columns(2, gap="medium")
        for col, title, image, colors in ((before, "Before", a.garment_raw, a.raw_colors),
                                          (after, "After", a.garment, a.colors)):
            with col:
                st.html(f'<p class="sm-eyebrow">{title}</p>')
                st.image(services.to_rgb(services.crop_to_mask(image, a.mask)),
                         width="stretch")
                ui.color_chips(colors[:1], show_share=False, small=True)
        shift = a.color_shift
        if shift is not None:
            verdict = ("barely visible" if shift < 2.3 else "noticeable" if shift < 5
                       else "clearly different")
            st.html(f'<p class="sm-caption">Main color changed by ΔE00 {shift:.1f} '
                    f'({verdict}). ΔE ≈ 1 is barely visible; above 5 is clearly different.'
                    '</p>')


def _add_to_wardrobe(a: services.Analysis, key: str, name_key: str) -> None:
    item = services.make_wardrobe_item(a, st.session_state.get(name_key, "").strip())
    state.wardrobe().add(item)
    st.session_state.setdefault("added", set()).add(key)
    st.toast(f"Added “{item.display_name}” to your wardrobe", icon=":material/check_circle:")


def save_panel(a: services.Analysis, source: state.PhotoSource) -> None:
    key = (services.image_hash(source.data), a.settings)
    added = key in st.session_state.get("added", set())
    with theme.card("row-save"):
        st.subheader("Save", anchor=False)
        main = a.main_color.name if a.main_color else ""
        name_key = f"name-{key[0]}"
        st.text_input("Name (optional)", key=name_key,
                      placeholder=f"{main} tee".strip().capitalize(), max_chars=40)
        st.button("Added to wardrobe" if added else "Add to wardrobe",
                  icon=":material/check:" if added else ":material/add:",
                  type="primary", width="stretch", disabled=added or not a.colors,
                  on_click=_add_to_wardrobe, args=(a, key, name_key))
        if added:
            st.page_link("views/wardrobe.py", label="Open wardrobe",
                         icon=":material/arrow_forward:")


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
            st.caption(f"Settings: {a.settings.describe(a.sheet_usable)} · segmentation "
                       f"{services.SEGMENTATION_OPTIONS[a.settings.segmentation]}")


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


theme.page_header("Analyze a garment",
                  "Add a photo of one garment. We separate it from the background, correct "
                  "the light and measure its true colors.")
settings = state.settings()
with st.container(horizontal=True, vertical_alignment="center"):
    source = state.photo(PAGE)
    if source:
        st.html(f'<span class="sm-muted">Showing <b style="color:{theme.TEXT}">'
                f'{escape(source.name)}</b> · {source.label.lower()}</span>')
    st.space("stretch")
    settings = settings_popover("analyze")
photo_input()
st.space("small")

source = state.photo(PAGE)
if source is None:
    ui.empty_state("add_photo_alternate", "Add a photo to get started",
                   "Upload or take a photo of one garment, or pick a sample above. "
                   "Tip: a white A4 sheet in a corner gives the most accurate colors.",
                   key="analyze-empty")
    st.stop()

analysis = run_analysis(source, settings)
if analysis is None:
    st.stop()
for kind, text in analysis.messages:
    ui.callout(text, kind)
pipeline(analysis)
st.space("small")
colors_col, compare_col, side_col = st.columns(3, gap="medium")
color_results(analysis, colors_col, compare_col)
with side_col:
    ui.prediction_card(analysis.prediction, key="prediction")
    save_panel(analysis, source)          # key card-row-save: fills the rest of the row
technical_details(analysis)
