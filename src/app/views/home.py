"""Home: what StyleMatch does, in one screen."""

from __future__ import annotations

import streamlit as st

import components as ui
import services
import state
import theme

HERO_SAMPLE = "checked_shirt"       # strong color, a clear correction, a confident model


def _start_with_sample() -> None:
    samples = services.list_samples()
    if samples and state.photo("analyze") is None:
        sample = next((s for s in samples if s.key == HERO_SAMPLE), samples[0])
        state.set_photo("analyze", state.PhotoSource("sample", sample.title, sample.read()))


def _go(page: str) -> None:
    st.session_state["_goto"] = page


if (target := st.session_state.pop("_goto", None)):
    st.switch_page(target)

left, right = st.columns([6, 5], gap="large", vertical_alignment="center")
with left:
    st.html('<div class="sm-hero"><h1>See the true color of every garment.</h1></div>'
            '<p class="sm-subtitle">Photograph a garment next to a sheet of white paper. '
            'StyleMatch removes the background, takes the lamp’s tint out of the colors, '
            'recognizes the garment and suggests outfits from your wardrobe.</p>')
    st.space("small")
    with st.container(horizontal=True, gap="small"):
        st.button("Analyze a garment", type="primary", key="home-analyze",
                  on_click=lambda: (_start_with_sample(), _go("views/analyze.py")))
        st.button("Open the Lighting Lab", key="home-lab",
                  on_click=_go, args=("views/lighting_lab.py",))
with right:
    samples = services.list_samples()
    sample = next((s for s in samples if s.key == HERO_SAMPLE), samples[0] if samples else None)
    if sample is not None:
        with theme.card("hero", gap="small"):
            try:
                analysis = services.analyze_bytes(sample.read(), state.settings())
            except Exception:  # noqa: BLE001 - the hero is decoration; never block Home
                analysis = None
            if analysis is not None:
                with st.container(key="wells-hero"):
                    before, after = st.columns(2, gap="small")
                    before.image(services.to_rgb(services.crop_to_mask(analysis.image,
                                                                       analysis.mask)),
                                 caption="As photographed", width="stretch")
                    after.image(services.to_rgb(services.crop_to_mask(analysis.corrected,
                                                                      analysis.mask)),
                                caption="Corrected", width="stretch")
                ui.main_color(analysis.main_color)
                ui.palette_strip(analysis.colors)
            else:
                st.image(sample.read(), width="stretch")

st.space("large")
st.subheader("How it works", anchor=False)
steps = [("Photo", "One garment, flat or on a hanger, with a white A4 sheet in a corner."),
         ("Segment", "GrabCut separates the garment from the background."),
         ("Find the sheet", "Thresholds, morphology and a contour fit locate the paper."),
         ("Correct", "Channel gains turn the sheet neutral white, so the lamp’s tint goes."),
         ("Recognize", "Colors by K-means in CIELAB; type and pattern by two CNNs.")]
cells = "".join(f'<div class="st"><div class="n">{i}</div><div class="t">{t}</div>'
                f'<p class="sm-caption">{body}</p></div>'
                for i, (t, body) in enumerate(steps, 1))
st.html(f'<div class="sm-steps">{cells}</div>')
