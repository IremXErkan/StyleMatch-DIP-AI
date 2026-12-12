"""Reusable UI pieces: color chips, step cards, callouts, garment cards, empty states."""

from __future__ import annotations

from html import escape
from typing import Callable, Sequence

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import theme
from stylematch.analysis.color import DominantColor
from stylematch.classification.predict import Prediction
from stylematch.wardrobe.outfits import Outfit

ICONS = {"tip": "lightbulb", "info": "info", "error": "error", "success": "check_circle",
         "warning": "warning"}
SHEET_OK_RGB = (194, 85, 59)          # accent
SHEET_WARNING_RGB = (183, 121, 31)    # warning: overexposed sheet


# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------

def _text_on(color: DominantColor) -> str:
    return "#FFFFFF" if color.lab[0] < 55 else theme.TEXT


def color_chips(colors: Sequence[DominantColor], small: bool = False,
                show_share: bool = True) -> None:
    """Swatches with name, hex and share; the name is always printed."""
    if not colors:
        st.html('<p class="sm-caption">No colors measured.</p>')
        return
    chips = []
    for c in colors:
        meta = c.hex.upper() + (f" · {c.ratio:.0%}" if show_share else "")
        if small:
            chips.append(f'<div class="sm-chip sm" title="{meta}"><div class="sw" '
                         f'style="background:{c.hex}"></div><span>{escape(c.name)}</span></div>')
        else:
            chips.append(f'<div class="sm-chip"><div class="sw" style="background:{c.hex}">'
                         f'</div><div><div class="nm">{escape(c.name)}</div>'
                         f'<div class="mt">{meta}</div></div></div>')
    gap = ' style="gap:10px"' if small else ""
    st.html(f'<div class="sm-chips"{gap}>{"".join(chips)}</div>')


def main_color(color: DominantColor | None, label: str = "Main color") -> None:
    if color is None:
        st.html('<p class="sm-caption">No main color found.</p>')
        return
    L, a, b = color.lab
    st.html(f'<div class="sm-hero-color"><div class="sw" style="background:{color.hex}"></div>'
            f'<div><p class="sm-eyebrow">{label}</p><div class="nm">{escape(color.name)}</div>'
            f'<div class="sm-muted">{color.hex.upper()}</div><div class="sm-caption">'
            f'{color.ratio:.0%} of garment · L* {L:.0f} a* {a:.0f} b* {b:.0f}</div>'
            f'</div></div>')


# ---------------------------------------------------------------------------
# Layout pieces
# ---------------------------------------------------------------------------

def callout(text: str, kind: str = "tip") -> None:
    css = {"tip": "", "info": "", "warning": "", "error": "error", "success": "success"}[kind]
    st.html(f'<div class="sm-callout {css}" role="note"><span class="ic" aria-hidden="true">'
            f'{ICONS[kind]}</span><div>{escape(text)}</div></div>')


def step_card(number: int, title: str, image: np.ndarray, caption: str,
              key: str) -> None:
    """One pipeline step: number, title, image (RGB or gray) and a one-line caption."""
    with theme.card(key, gap="small"):
        st.html(f'<div class="sm-step"><span class="n">{number}</span>{escape(title)}</div>')
        st.image(image, width="stretch")
        st.html(f'<p class="sm-caption">{escape(caption)}</p>')


def empty_state(icon: str, title: str, body: str, key: str,
                action: tuple[str, Callable[[], None]] | None = None,
                secondary: tuple[str, Callable[[], None]] | None = None) -> None:
    with theme.card(key, horizontal_alignment="center", gap="small"):
        st.space("small")
        st.html(f'<div style="text-align:center"><span style="font-family:\'Material Symbols '
                f'Rounded\';font-size:44px;color:{theme.ACCENT}" aria-hidden="true">{icon}'
                f'</span><h3 style="margin:6px 0 4px 0">{escape(title)}</h3>'
                f'<p class="sm-muted" style="max-width:520px;margin:0 auto">{escape(body)}'
                '</p></div>')
        if action or secondary:
            with st.container(horizontal=True, horizontal_alignment="center"):
                if action:
                    st.button(action[0], type="primary", on_click=action[1],
                              key=f"{key}-action")
                if secondary:
                    st.button(secondary[0], on_click=secondary[1], key=f"{key}-secondary")
        st.space("small")


def outline_sheet(image_rgb: np.ndarray, corners: np.ndarray | None,
                  warning: bool = False) -> np.ndarray:
    """Spotlight the detected white sheet: dim the rest, outline the sheet.

    The outline alone can vanish on a background of similar hue (terracotta
    on wood), so everything outside the sheet is darkened as well. An
    overexposed sheet (``warning``) is outlined in the warning color.
    """
    if corners is None:
        return image_rgb.copy()
    poly = [corners.reshape(-1, 1, 2).astype(np.int32)]
    inside = np.zeros(image_rgb.shape[:2], np.uint8)
    cv2.fillPoly(inside, poly, 255)
    dimmed = (image_rgb.astype(np.float32) * 0.4).astype(np.uint8)
    out = np.where(inside[..., None] > 0, image_rgb, dimmed)
    thickness = max(3, image_rgb.shape[0] // 90)
    color = SHEET_WARNING_RGB if warning else SHEET_OK_RGB
    cv2.polylines(out, poly, True, color, thickness + 2, lineType=cv2.LINE_AA)
    cv2.polylines(out, poly, True, (255, 255, 255), max(1, thickness // 3),
                  lineType=cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def prediction_card(prediction: Prediction, key: str) -> None:
    with theme.card(key):
        st.subheader("Garment type", anchor=False)
        if prediction.is_empty:
            st.html('<div class="sm-callout" style="border-left-color:#B5AFA8">'
                    '<span class="ic" style="color:#6B6560" aria-hidden="true">model_training'
                    '</span><div><b>Model coming soon</b><br><span class="sm-muted">Category '
                    'and pattern recognition are being trained. Colors already work.</span>'
                    '</div></div>')
            return
        for label, value, conf in (("Category", prediction.category,
                                    prediction.category_confidence),
                                   ("Pattern", prediction.pattern,
                                    prediction.pattern_confidence)):
            if value is None:
                st.html(f'<p class="sm-muted">{label}: not available yet</p>')
                continue
            st.html(f'<div style="display:flex;justify-content:space-between"><span>{label}: '
                    f'<b style="text-transform:capitalize">{escape(value)}</b></span>'
                    f'<span class="sm-muted">{(conf or 0):.0%}</span></div>')
            st.progress(float(conf or 0))


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def hue_chart(hsv_hist: np.ndarray) -> None:
    """Hue distribution of the garment (18 bins of 20°), each bar in its own hue."""
    hue = hsv_hist.sum(axis=1)
    bins = np.arange(len(hue))
    swatches = []
    for i in bins:
        pixel = np.uint8([[[int(i * 10 + 5), 200, 220]]])        # OpenCV hue 0-179
        r, g, b = cv2.cvtColor(pixel, cv2.COLOR_HSV2RGB)[0, 0]
        swatches.append(f"#{r:02x}{g:02x}{b:02x}")
    data = pd.DataFrame({"hue": [f"{i * 20}°" for i in bins], "share": hue,
                         "order": bins})
    chart = alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("hue:N", sort=alt.SortField("order"), title="Hue",
                axis=alt.Axis(labelAngle=0, labelColor=theme.TEXT_SECONDARY)),
        y=alt.Y("share:Q", title="Share of garment pixels", axis=alt.Axis(format="%")),
        color=alt.Color("hue:N", scale=alt.Scale(domain=list(data["hue"]), range=swatches),
                        legend=None),
        tooltip=[alt.Tooltip("hue:N", title="Hue from"),
                 alt.Tooltip("share:Q", title="Share", format=".1%")],
    ).properties(height=220)
    st.altair_chart(chart, width="stretch")


def color_table(colors: Sequence[DominantColor]) -> None:
    st.dataframe(pd.DataFrame([{"Name": c.name, "Hex": c.hex.upper(),
                                "Share": c.ratio, "L*": c.lab[0], "a*": c.lab[1],
                                "b*": c.lab[2]} for c in colors]),
                 hide_index=True, width="stretch",
                 column_config={"Share": st.column_config.ProgressColumn(
                                    format="percent", min_value=0, max_value=1),
                                "L*": st.column_config.NumberColumn(format="%.1f"),
                                "a*": st.column_config.NumberColumn(format="%.1f"),
                                "b*": st.column_config.NumberColumn(format="%.1f")})


# ---------------------------------------------------------------------------
# Outfits
# ---------------------------------------------------------------------------

HARMONY_TEXT = {
    "complementary": ("contrast", "Complementary"),
    "analogous": ("gradient", "Analogous"),
    "neutral": ("contrast_square", "Neutral"),
}


def outfit_card(outfit: Outfit, key: str) -> None:
    """One outfit: garments side by side, harmony badge, score and explanation."""
    icon, label = HARMONY_TEXT.get(outfit.harmony, ("palette", outfit.harmony.capitalize()))
    with theme.card(f"row-outfit-{key}", gap="small"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(label, icon=f":material/{icon}:", color="gray")
            st.space("stretch")
            st.html(f'<span style="font-weight:650">{outfit.score:.0%}</span>'
                    '<span class="sm-caption"> match</span>')
        cols = st.columns(len(outfit.items), gap="small")
        for col, item in zip(cols, outfit.items):
            with col:
                st.image(item.thumbnail, width="stretch")
                st.html(f'<p class="sm-caption" style="text-align:center">'
                        f'{escape(item.display_name)}</p>')
        st.progress(float(np.clip(outfit.score, 0, 1)))
        st.html(f'<p style="margin:0">{escape(outfit.explanation)}</p>')
