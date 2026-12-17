"""Wardrobe: the saved garments (kept between runs), with filters and search."""

from __future__ import annotations

import logging
from html import escape

import streamlit as st

import components as ui
import services
import state
import theme
from stylematch.wardrobe.store import WardrobeItem

log = logging.getLogger("stylematch.app")


def _add_samples() -> None:
    """Analyze the bundled samples and add them (handy for a demo)."""
    store, settings = state.wardrobe(), state.settings()
    for sample in services.list_samples():
        try:
            analysis = services.analyze_bytes(sample.read(), settings)
        except Exception:  # noqa: BLE001 - skip a broken sample, keep the rest
            log.exception("Could not add sample %s", sample.key)
            continue
        store.add(services.make_wardrobe_item(analysis, sample.title.split(",")[0]))
    st.toast("Added our sample photos", icon=":material/check_circle:")


def _go_analyze() -> None:
    st.session_state["_goto"] = "views/analyze.py"


def _clear_filters() -> None:
    for key in ("wardrobe-search", "wardrobe-color", "wardrobe-category", "wardrobe-pattern"):
        st.session_state.pop(key, None)


@st.dialog("Remove garment?", width="small")
def confirm_remove(item: WardrobeItem) -> None:
    st.image(item.thumbnail, width=160)
    st.write(f"**{item.display_name}** will be removed from your wardrobe. "
             "This cannot be undone.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Cancel", key="remove-cancel"):
            st.rerun()
        if st.button("Remove", type="primary", icon=":material/delete:", key="remove-ok"):
            state.wardrobe().remove(item.id)
            st.toast(f"Removed “{item.display_name}”", icon=":material/delete:")
            st.rerun()


def garment_card(item: WardrobeItem) -> None:
    with theme.card(f"row-item-{item.id}", gap="small"):
        st.image(item.thumbnail, width="stretch")
        name, remove = st.columns([5, 1], gap="small", vertical_alignment="center")
        name.html(f'<div style="font-weight:600;line-height:1.25;white-space:nowrap;'
                  f'overflow:hidden;text-overflow:ellipsis" title="{escape(item.display_name)}">'
                  f'{escape(item.display_name)}</div>')
        with remove:
            if st.button("", icon=":material/delete:", key=f"del-{item.id}",
                         type="tertiary", help=f"Remove {item.display_name}"):
                confirm_remove(item)
        ui.palette_strip(item.colors)
        tags = [t.capitalize() for t in (item.category, item.pattern) if t]
        meta = ", ".join(tags) if tags else "Type not recognized"
        st.html(f'<div style="display:flex;justify-content:space-between;gap:8px">'
                f'<span class="sm-caption">{escape(meta)}</span>'
                f'<span class="sm-caption">{item.created:%d %b, %H:%M}</span></div>')


theme.page_header("Wardrobe", "Your saved garments with their measured colors. They stay "
                  "here when you close the app.")
if (target := st.session_state.pop("_goto", None)):
    st.switch_page(target)

store = state.wardrobe()
everything = store.list()
if not everything:
    ui.empty_state("checkroom", "Your wardrobe is empty",
                   "Analyze a garment and press “Add to wardrobe”, or add our six sample "
                   "photos to try the filters and outfits.", key="wardrobe-empty",
                   action=("Analyze a garment", _go_analyze),
                   secondary=("Add our sample photos", _add_samples))
    st.stop()

colors = sorted({c.name for item in everything for c in item.colors})
categories = sorted({i.category for i in everything if i.category})
patterns = sorted({i.pattern for i in everything if i.pattern})

with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
    query = st.text_input("Search", key="wardrobe-search", placeholder="Name or color",
                          icon=":material/search:", width=280)
    category = st.selectbox("Category", categories, index=None, key="wardrobe-category",
                            placeholder="Any" if categories else "Model coming soon",
                            disabled=not categories, width=180)
    pattern = st.selectbox("Pattern", patterns, index=None, key="wardrobe-pattern",
                           placeholder="Any" if patterns else "Model coming soon",
                           disabled=not patterns, width=180)
    st.space("stretch")
    st.button("Add our sample photos", icon=":material/library_add:", on_click=_add_samples)
color = st.pills("Color", colors, key="wardrobe-color", format_func=str.capitalize)

items = store.list(category=category, pattern=pattern, color=color, query=query or None)
st.html(f'<p class="sm-caption">Showing {len(items)} of {len(everything)} garment'
        f'{"s" if len(everything) != 1 else ""}</p>')
if not items:
    ui.empty_state("filter_alt_off", "No garments match",
                   "Try another color or clear the search.", key="wardrobe-nomatch",
                   action=("Clear filters", _clear_filters))
    st.stop()

COLUMNS = 4
for start in range(0, len(items), COLUMNS):
    for col, item in zip(st.columns(COLUMNS, gap="medium"), items[start:start + COLUMNS]):
        with col:
            garment_card(item)
