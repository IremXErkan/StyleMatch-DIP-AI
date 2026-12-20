"""Processing settings, shared by Analyze and Lighting Lab through session state.

Widgets get their initial value from ``state.settings()`` and write back on
change, so the choice survives switching pages (Streamlit forgets the state of
widgets that are not on the current page).
"""

from __future__ import annotations

import streamlit as st

import state
from services import (SEGMENTATION_OPTIONS, WB_STATS_OPTIONS, WHITE_BALANCE_OPTIONS,
                      Settings)


def _sync(field: str, key: str) -> None:
    state.update_settings(**{field: st.session_state[key]})


def _reset(prefix: str) -> None:
    state.reset_settings()
    for name in ("clahe", "segmentation", "white_balance", "wb_stats", "gamma"):
        st.session_state.pop(f"{prefix}-{name}", None)


def settings_popover(prefix: str) -> Settings:
    """A "Settings" popover; returns the current settings."""
    current = state.settings()
    label = "Settings" if current.is_default else "Settings · custom"
    with st.popover(label, icon=":material/tune:", width="content"):
        st.markdown("**Color correction**")
        st.caption("Recommended: white balance from a white A4 sheet in the photo. Without "
                   "a sheet, no white balance is applied.")
        key = f"{prefix}-clahe"
        st.toggle("Local contrast (CLAHE)", value=current.clahe, key=key,
                  on_change=_sync, args=("clahe", key),
                  help="Contrast-limited adaptive histogram equalisation on the LAB "
                       "lightness channel. Brings out detail; hue is unchanged.")
        with st.expander("Advanced", icon=":material/science:"):
            st.caption("Compare methods live. The experiment showed that statistics-based "
                       "white balance is unreliable without a neutral object in the photo.")
            key = f"{prefix}-white_balance"
            st.selectbox("White balance", list(WHITE_BALANCE_OPTIONS),
                         index=list(WHITE_BALANCE_OPTIONS).index(current.white_balance),
                         format_func=WHITE_BALANCE_OPTIONS.get, key=key,
                         on_change=_sync, args=("white_balance", key))
            key = f"{prefix}-wb_stats"
            st.radio("Measure the light on", list(WB_STATS_OPTIONS),
                     index=list(WB_STATS_OPTIONS).index(current.wb_stats),
                     format_func=WB_STATS_OPTIONS.get, key=key, horizontal=True,
                     on_change=_sync, args=("wb_stats", key),
                     disabled=current.white_balance in ("reference_sheet", "none"),
                     help="Which pixels the Gray World, White Patch and Shades of Gray "
                          "statistics use. 'Garment' removes the garment's own color.")
            key = f"{prefix}-gamma"
            st.toggle("Exposure (auto gamma)", value=current.gamma, key=key,
                      on_change=_sync, args=("gamma", key),
                      help="Power-law correction toward mid-gray, estimated on the whole "
                           "image. It made colors less accurate in our experiment.")
            key = f"{prefix}-segmentation"
            st.radio("Background removal", list(SEGMENTATION_OPTIONS),
                     index=list(SEGMENTATION_OPTIONS).index(current.segmentation),
                     format_func=SEGMENTATION_OPTIONS.get, key=key, horizontal=True,
                     on_change=_sync, args=("segmentation", key),
                     help="GrabCut is a graph cut and the most reliable. Otsu thresholds "
                          "the color distance to the border and is faster. U²-Net is a "
                          "deep background-removal model; its cached session makes repeated "
                          "analyses faster.")
        st.button("Reset to recommended", icon=":material/restart_alt:", key=f"{prefix}-reset",
                  on_click=_reset, args=(prefix,), disabled=current.is_default,
                  type="tertiary")
    return state.settings()
