"""Reusable UI pieces: color chips, step cards, callouts, garment cards, empty states."""

from __future__ import annotations

from html import escape
from typing import Callable, Sequence

import base64

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import theme
from stylematch.analysis.color import DominantColor
from stylematch.classification.predict import UNSURE_BELOW, Prediction
from stylematch.wardrobe.outfits import Outfit

ICONS = {"tip": "lightbulb", "info": "info", "error": "error", "success": "check_circle",
         "warning": "warning"}
SHEET_OK_RGB = (10, 102, 255)         # annotation blue: stands out on any garment or floor
SHEET_WARNING_RGB = (161, 92, 0)      # warning: overexposed sheet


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
        meta = c.hex.upper() + (f", {c.ratio:.0%}" if show_share else "")
        if small:
            chips.append(f'<div class="sm-chip sm" title="{meta}"><div class="sw" '
                         f'style="background:{c.hex}"></div><span>{escape(c.name)}</span></div>')
        else:
            chips.append(f'<div class="sm-chip"><div class="sw" style="background:{c.hex}">'
                         f'</div><div><div class="nm">{escape(c.name)}</div>'
                         f'<div class="mt">{meta}</div></div></div>')
    gap = ' style="gap:10px"' if small else ""
    st.html(f'<div class="sm-chips"{gap}>{"".join(chips)}</div>')


def main_color(color: DominantColor | None) -> None:
    """The measured main color as a paint chip: swatch on top, name and values below."""
    if color is None:
        st.html('<p class="sm-caption">No main color found.</p>')
        return
    L, a, b = color.lab
    st.html(f'<div class="sm-paint"><div class="sw" style="background:{color.hex}"></div>'
            f'<div class="info"><div class="nm">{escape(color.name)}</div>'
            f'<div class="row"><span>{color.hex.upper()}</span>'
            f'<span>{color.ratio:.0%} of the garment</span></div>'
            f'<div class="row"><span>L* {L:.0f}  a* {a:.0f}  b* {b:.0f}</span></div>'
            f'</div></div>')


def palette_strip(colors: Sequence[DominantColor]) -> None:
    """The garment's colors as one bar, each segment as wide as its share."""
    if not colors:
        return
    total = sum(c.ratio for c in colors) or 1.0
    parts = "".join(f'<span style="width:{100 * c.ratio / total:.2f}%;background:{c.hex}" '
                    f'title="{escape(c.name)} {c.ratio:.0%}"></span>' for c in colors)
    names = ", ".join(f"{c.name} {c.ratio:.0%}" for c in colors)
    st.html(f'<div class="sm-strip" role="img" aria-label="Colors: {escape(names)}">'
            f'{parts}</div>')


def swatch_fan(colors: Sequence[DominantColor], limit: int = 4) -> None:
    """The garment's colors as a fanned deck of paint chips (the Home signature)."""
    colors = list(colors)[:limit]
    if not colors:
        return
    n = len(colors)
    chips = []
    for i, c in enumerate(colors):
        angle = (i - (n - 1) / 2) * 5.0
        chips.append(f'<div class="chip" style="transform:rotate({angle:.1f}deg);'
                     f'animation-delay:{120 + 90 * i}ms;z-index:{n - i}">'
                     f'<div class="c" style="background:{c.hex}"></div><div class="t">'
                     f'<div class="nm">{escape(c.name)}</div>'
                     f'<div class="mt">{c.hex.upper()}, {c.ratio:.0%}</div></div></div>')
    names = ", ".join(c.name for c in colors)
    st.html(f'<div class="sm-fan" role="img" aria-label="Measured colors: {escape(names)}">'
            f'{"".join(chips)}</div>')


def _jpeg_uri(image_rgb: np.ndarray, max_side: int = 900) -> str:
    h, w = image_rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image_rgb = cv2.resize(image_rgb, (round(w * scale), round(h * scale)),
                               interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(data.tobytes()).decode()


def compare_slider(before_rgb: np.ndarray, after_rgb: np.ndarray,
                   labels: tuple[str, str] = ("As photographed", "Corrected"),
                   start: int = 50) -> None:
    """Before and after in one frame: drag the handle to reveal the corrected photo.

    Both images must have the same size. Works with the mouse, touch and the arrow keys
    (it is a range input over the picture; the script in ``theme`` moves the divider).
    """
    h, w = before_rgb.shape[:2]
    left, right = (escape(t) for t in labels)
    st.html(f'<div class="sm-compare" style="--ar:{w} / {h};--pos:{start}%">'
            f'<img src="{_jpeg_uri(before_rgb)}" alt="{left}">'
            f'<img class="after" src="{_jpeg_uri(after_rgb)}" alt="{right}">'
            f'<div class="bar"></div><div class="knob" aria-hidden="true">width</div>'
            f'<span class="tag l">{left}</span><span class="tag r">{right}</span>'
            f'<input type="range" min="0" max="100" value="{start}" '
            f'aria-label="Drag to compare {left.lower()} with {right.lower()}"></div>')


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
                f'Rounded\';font-size:40px;color:{theme.TEXT_SECONDARY}" aria-hidden="true">'
                f'{icon}'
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

def prediction_card(prediction: Prediction, key: str | None = None) -> None:
    """Category and pattern with their confidence. With ``key`` it gets its own card."""
    if key is not None:
        with theme.card(key):
            _prediction(prediction)
    else:
        _prediction(prediction)


def _prediction(prediction: Prediction) -> None:
    st.subheader("Garment type", anchor=False)
    if prediction.is_empty:
        st.html('<div class="sm-callout neutral">'
                '<span class="ic" aria-hidden="true">model_training'
                '</span><div><b>Model coming soon</b><br><span class="sm-muted">Category '
                'and pattern recognition are being trained. Colors already work.</span>'
                '</div></div>')
        return
    p = prediction
    for label, value, conf, second, second_conf in (
            ("Category", p.category, p.category_confidence,
             p.category_runner_up, p.category_runner_up_confidence),
            ("Pattern", p.pattern, p.pattern_confidence,
             p.pattern_runner_up, p.pattern_runner_up_confidence)):
        if value is None:
            st.html(f'<p class="sm-muted">{label}: not available yet</p>')
            continue
        unsure = (conf or 0) < UNSURE_BELOW and second is not None
        cap = '<span style="text-transform:capitalize">{}</span>'
        shown = (cap.format(escape(value)) + ' <span class="sm-muted" style="font-weight:'
                 '400">or</span> ' + cap.format(escape(second)) + '?'
                 if unsure else cap.format(escape(value)))
        st.html(f'<div style="display:flex;justify-content:space-between"><span>{label}: '
                f'<b>{shown}</b></span>'
                f'<span class="sm-muted">{(conf or 0):.0%}</span></div>')
        st.progress(float(conf or 0))
        if unsure:
            st.html(f'<p class="sm-caption">Not sure: {escape(value)} {conf:.0%}, '
                    f'{escape(second)} {(second_conf or 0):.0%}.</p>')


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
                axis=alt.Axis(labelAngle=0, labelColor=theme.CHART_TEXT,
                              titleColor=theme.CHART_TEXT)),
        y=alt.Y("share:Q", title="Share of garment pixels",
                axis=alt.Axis(format="%", labelColor=theme.CHART_TEXT,
                              titleColor=theme.CHART_TEXT)),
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


def outfit_card(outfit: Outfit, key: str, slots: int = 2) -> None:
    """One outfit: harmony and score, the garments side by side, their main colors, why.

    ``slots`` is the number of garment places in every card of the page, so that the
    images of all cards line up even when only some outfits have a jacket.
    """
    icon, label = HARMONY_TEXT.get(outfit.harmony, ("palette", outfit.harmony.capitalize()))
    items = outfit.items
    mains = [i.main_color for i in items if i.main_color is not None]
    with theme.card(f"row-outfit-{key}", gap="small"):
        if mains:
            st.html(theme.edge([c.hex for c in mains]))
        badge, score = st.columns([3, 2], vertical_alignment="center")
        with badge:
            st.badge(label, icon=f":material/{icon}:", color="gray")
        score.html(f'<div style="text-align:right;white-space:nowrap"><span class="sm-big" '
                   f'style="font-size:1.75rem">{outfit.score:.0%}</span>'
                   '<span class="sm-caption"> match</span></div>')
        cols = st.columns(max(slots, len(items)), gap="small")
        for col, item in zip(cols, items + [None] * (len(cols) - len(items))):
            with col:
                if item is None:
                    continue
                st.image(item.thumbnail, width="stretch")
                st.html(f'<p class="sm-caption" style="text-align:center;white-space:nowrap;'
                        f'overflow:hidden;text-overflow:ellipsis">{escape(item.display_name)}'
                        '</p>')
        st.html(f'<p style="margin:0;line-height:1.45">{escape(outfit.explanation)}</p>')
