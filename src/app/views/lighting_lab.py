"""Lighting Lab: one garment under simulated lights, with and without correction."""

from __future__ import annotations

import logging
from html import escape

import numpy as np
import streamlit as st

import components as ui
import services
import state
import theme
from components.settings_panel import settings_popover

log = logging.getLogger("stylematch.app")
DEFAULT_SAMPLE = "extra_3"          # a clear color: easy to see the drift


def verdict(delta: float) -> str:
    if not np.isfinite(delta):
        return "not measured"
    if delta < 2.3:
        return "barely visible"
    if delta < 5:
        return "noticeable"
    return "clearly different"


def _sources() -> dict[str, tuple[str, bytes]]:
    options = {}
    analyzed = state.photo("analyze")
    if analyzed is not None:
        options["analyze"] = (f"Current photo: {analyzed.name}", analyzed.data)
    for sample in services.list_samples():
        options[sample.key] = (f"Sample: {sample.title}", sample.read())
    return options


def condition_card(c: services.LabCondition, corrected: bool) -> None:
    before, after = c.raw_delta_e, c.corrected_delta_e
    shown = after if corrected else before
    main = c.corrected_main if corrected else c.raw_main
    with theme.card(f"row-lab-{c.key}", gap="small"):
        if main is not None:
            st.html(theme.edge([main.hex]))
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html(f'<div style="font-weight:600">{escape(c.label)}</div>')
            st.space("stretch")
            if c.key == "original":
                st.badge("Reference", color="gray")
            elif c.sheet_status == "overexposed":
                st.badge("Overexposed", icon=":material/warning:", color="orange")
            elif corrected and c.sheet_status == "ok":
                st.badge("Sheet found", icon=":material/check:", color="green")
        image = c.corrected if corrected else c.image
        st.image(services.to_rgb(image), width="stretch")
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            ui.color_chips([main] if main else [], small=True, show_share=False)
            st.space("stretch")
            if c.key != "original":
                st.html(f'<span class="sm-big" style="font-size:1.25rem">ΔE {shown:.1f}'
                        '</span>')
        if c.key == "original":
            st.html('<p class="sm-caption">The color every other light is compared to.</p>')
        else:
            change = ""
            if np.isfinite(before) and np.isfinite(after):
                arrow = "better" if after < before - 0.5 else (
                    "worse" if after > before + 0.5 else "about the same")
                change = f". Without correction {before:.1f}, with {after:.1f}: {arrow}"
            st.html(f'<p class="sm-caption">{verdict(shown).capitalize()}{change}.</p>')


theme.page_header("Lighting Lab",
                  "The same garment under nine simulated lights. Compare how far its color "
                  "drifts with and without correction.")

sources = _sources()
if not sources:
    theme.band()
    ui.empty_state("image_not_supported", "No photo to experiment with",
                   "Analyze a photo first, or restore the bundled samples.", key="lab-empty")
    st.stop()

keys = list(sources)
default = keys.index(DEFAULT_SAMPLE) if DEFAULT_SAMPLE in keys else 0
with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    choice = st.selectbox("Photo", keys, index=default, format_func=lambda k: sources[k][0],
                          key="lab-source", width=360)
    corrected = st.segmented_control("Show", ["Without correction", "With correction"],
                                     default="With correction", key="lab-view") \
        == "With correction"
    st.space("stretch")
    settings = settings_popover("lab")

try:
    with st.spinner("Simulating nine lights and measuring colors…"):
        result = services.lighting_lab_bytes(sources[choice][1], settings)
except services.ImageError as exc:
    ui.callout(str(exc), "error")
    st.stop()
except Exception:  # noqa: BLE001 - friendly message, details in the console
    log.exception("Lighting lab failed")
    ui.callout("Something went wrong while simulating the lights. Please try another photo.",
               "error")
    st.stop()

mains = [(c.corrected_main if corrected else c.raw_main) for c in result.conditions]
theme.band([m.hex for m in mains if m is not None])
before, after = result.mean_shift(False), result.mean_shift(True)
with theme.card("lab-summary"):
    left, mid, right = st.columns([1, 1, 2], gap="medium")
    left.metric("Average shift, raw", f"ΔE {before:.1f}")
    mid.metric("Average shift, corrected", f"ΔE {after:.1f}",
               delta=f"{after - before:+.1f}", delta_color="inverse")
    with right:
        st.html('<p style="margin:0"><b>How to read ΔE.</b> ΔE00 measures how different two '
                'colors look. ΔE ≈ 1 is barely visible, above 5 is clearly different.</p>'
                f'<p class="sm-caption" style="margin-top:6px">Correction: '
                f'{escape(settings.describe())}. Reference: the main color in the original '
                'photo. Sheet detection runs on every light.</p>')
        if not any(c.sheet_found for c in result.conditions):
            ui.callout(services.SHEET_TIP, "tip")

st.space("small")
for start in range(0, len(result.conditions), 3):
    row = result.conditions[start:start + 3]
    for col, cond in zip(st.columns(3, gap="medium"), row):
        with col:
            condition_card(cond, corrected)
st.html('<p class="sm-caption">Dim and bright come in two versions: a gamma curve (strong, '
        'changes saturation) and a camera-like gain in linear light (more realistic).</p>')
