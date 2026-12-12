"""Home: what StyleMatch does, in one screen."""

from __future__ import annotations

import streamlit as st

import components as ui
import services
import state
import theme


def _start_with_sample() -> None:
    samples = services.list_samples()
    if samples and state.photo("analyze") is None:
        sample = samples[0]
        state.set_photo("analyze", state.PhotoSource("sample", sample.title, sample.read()))


left, right = st.columns([11, 9], gap="large")
with left:
    st.html('<p class="sm-eyebrow">StyleMatch · digital image processing</p>'
            '<div class="sm-hero"><h1>Know the true color of every garment.</h1></div>'
            '<p class="sm-subtitle">Take a photo of a piece of clothing. StyleMatch removes '
            'the background, corrects the light with a sheet of white paper and names its '
            'colors, so your wardrobe and outfit ideas are built on real colors, not on '
            'your lamp.</p>')
    st.space("small")
    with st.container(horizontal=True, gap="small"):
        if st.button("Analyze a garment", type="primary", icon=":material/arrow_forward:",
                     on_click=_start_with_sample):
            st.switch_page("views/analyze.py")
        st.page_link("views/lighting_lab.py", label="See the Lighting Lab",
                     icon=":material/wb_incandescent:")
with right:
    samples = services.list_samples()
    if samples:
        with theme.card("hero"):
            first = samples[0]
            data = first.read()
            try:
                analysis = services.analyze_bytes(data, state.settings())
            except Exception:  # noqa: BLE001 - the hero is decoration; never block Home
                analysis = None
            if analysis is not None:
                before, after = st.columns(2, gap="small")
                before.image(services.to_rgb(analysis.image), caption="Under a warm lamp",
                             width="stretch")
                after.image(services.to_rgb(analysis.corrected),
                            caption="Corrected with the white sheet", width="stretch")

                ui.main_color(analysis.main_color, label="Measured color")
            else:
                st.image(data, width="stretch")

st.space("medium")
st.header("What you can do", anchor=False)
features = [
    ("center_focus_strong", "Analyze", "Background removal, light correction and dominant "
     "colors for one photo, with every step shown.", "views/analyze.py", "Open Analyze"),
    ("checkroom", "Wardrobe", "Keep the garments you analyzed. Filter by color, search, "
     "and remove what you no longer own.", "views/wardrobe.py", "Open Wardrobe"),
    ("wb_incandescent", "Lighting Lab", "See how warm, cool, dim and uneven light change a "
     "color, and how much the correction brings back.", "views/lighting_lab.py",
     "Open Lighting Lab"),
]
for col, (icon, title, body, page, link) in zip(st.columns(3, gap="medium"), features):
    with col, theme.card(f"row-feature-{title.lower().replace(' ', '-')}"):
        st.html(f'<span style="font-family:\'Material Symbols Rounded\';font-size:32px;'
                f'color:{theme.ACCENT}" aria-hidden="true">{icon}</span>'
                f'<h3 style="margin:8px 0 6px 0;font-size:1.25rem">{title}</h3>'
                f'<p class="sm-muted" style="margin:0">{body}</p>')
        st.page_link(page, label=link, icon=":material/arrow_forward:")

st.space("medium")
st.header("How it works", anchor=False)
steps = [("photo_camera", "Photo", "One garment, a white A4 sheet in a corner."),
         ("content_cut", "Segment", "GrabCut separates the garment from the background."),
         ("description", "Find the sheet", "Thresholds, morphology and a contour fit."),
         ("tune", "Correct", "Channel gains make the sheet neutral white."),
         ("palette", "Name colors", "K-means in CIELAB, then the nearest color name.")]
parts = []
for i, (icon, title, body) in enumerate(steps):
    if i:
        parts.append('<span class="ar" aria-hidden="true">arrow_forward</span>')
    parts.append(f'<div class="st"><span class="ic" aria-hidden="true">{icon}</span>'
                 f'<div class="t">{i + 1}. {title}</div><p class="sm-caption">{body}</p></div>')
st.html(f'<div class="sm-flow">{"".join(parts)}</div>')
