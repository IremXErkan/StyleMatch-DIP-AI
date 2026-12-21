"""Wardrobe: the saved garments (kept between runs), with filters and search."""

from __future__ import annotations

import logging
from html import escape

import streamlit as st

import components as ui
import services
import state
import theme
from stylematch.wardrobe.outfits import can_anchor
from stylematch.wardrobe.store import WardrobeItem

log = logging.getLogger("stylematch.app")


def _add_photos(photos: list[services.Sample], done: str) -> None:
    """Analyze labelled photos and add them with their true category and pattern.

    The colors are measured by the app; the type comes from the label, so a wrong model
    guess cannot put, say, a shirt into an outfit as a jacket. Photos already in the
    wardrobe (same name) are skipped, so pressing the button twice adds nothing new.
    """
    store, settings = state.wardrobe(), state.settings()
    have = {item.name for item in store.list()}
    added = 0
    with st.spinner("Analyzing the photos…"):
        for photo in photos:
            if photo.title in have:
                continue
            try:
                analysis = services.analyze_bytes(photo.read(), settings)
            except Exception:  # noqa: BLE001 - skip a broken photo, keep the rest
                log.exception("Could not add photo %s", photo.key)
                continue
            store.add(services.make_wardrobe_item(analysis, photo.title,
                                                  photo.category or None,
                                                  photo.pattern or None, gender=photo.gender))
            added += 1
    st.toast(f"{done}: {added} added" if added else "These photos are already in your wardrobe",
             icon=":material/check_circle:")


def _add_samples() -> None:
    """Our own photos (handy for a demo)."""
    _add_photos(services.list_samples(), "Added our sample photos")


def _add_examples() -> None:
    """Product photos, so the outfit pages have enough tops and bottoms."""
    _add_photos(services.list_example_wardrobe(), "Added the example wardrobe")


def _outfits_with(item: WardrobeItem) -> None:
    st.session_state["outfit-anchor"] = item.id
    if item.gender in ("women", "men"):
        st.session_state["saved-outfit-gender"] = item.gender
        st.session_state["outfit-gender"] = item.gender
    st.session_state["_goto"] = "views/outfits.py"


def _go_analyze() -> None:
    st.session_state["_goto"] = "views/analyze.py"


def _clear_filters() -> None:
    for key in ("wardrobe-search", "wardrobe-color", "wardrobe-category", "wardrobe-pattern",
                "wardrobe-gender"):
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


@st.dialog("Clear wardrobe?", width="small")
def confirm_clear() -> None:
    store = state.wardrobe()
    st.write(f"Delete all {len(store.list())} garments? This cannot be undone.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Cancel", key="clear-cancel"):
            st.rerun()
        if st.button("Delete all", type="primary", key="clear-ok"):
            store.clear()
            _clear_filters()
            st.session_state.pop("outfit-anchor", None)
            st.toast("Wardrobe cleared", icon=":material/delete:")
            st.rerun()


def garment_card(item: WardrobeItem) -> None:
    with theme.card(f"row-item-{item.id}", gap="small"):
        if item.colors:
            st.html(theme.edge([c.hex for c in item.colors], [c.ratio for c in item.colors]))
        st.image(item.thumbnail, width="stretch")
        name, outfits, remove = st.columns([4, 1, 1], gap="small",
                                           vertical_alignment="center")
        name.html(f'<div style="font-weight:600;line-height:1.25;white-space:nowrap;'
                  f'overflow:hidden;text-overflow:ellipsis" title="{escape(item.display_name)}">'
                  f'{escape(item.display_name)}</div>')
        with outfits:
            st.button("", icon=":material/styler:", key=f"outfits-{item.id}", type="tertiary",
                      help=(f"Outfits with {item.display_name}" if can_anchor(item) else
                            "Outfits are built around tops, bottoms and jackets"),
                      disabled=not can_anchor(item), on_click=_outfits_with, args=(item,))
        with remove:
            if st.button("", icon=":material/delete:", key=f"del-{item.id}",
                         type="tertiary", help=f"Remove {item.display_name}"):
                confirm_remove(item)
        tags = [t.capitalize() for t in (item.category, item.pattern, item.gender) if t]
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
theme.band([i.main_color.hex for i in everything if i.main_color] if everything else None)
if not everything:
    ui.empty_state("checkroom", "Your wardrobe is empty",
                   "Analyze a garment and press “Add to wardrobe”, or add our sample "
                   "photos to try the filters and outfits.", key="wardrobe-empty",
                   action=("Analyze a garment", _go_analyze),
                   secondary=("Add our sample photos", _add_samples))
    st.button("Add example wardrobe", icon=":material/checkroom:", on_click=_add_examples)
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
    with st.popover("Add photos", icon=":material/library_add:"):
        st.button("Add our sample photos", icon=":material/photo_library:",
                  on_click=_add_samples, width="stretch",
                  help="Our 21 photos, with their true garment type and pattern")
        st.button("Add example wardrobe", icon=":material/checkroom:", on_click=_add_examples,
                  width="stretch", help="Modern free-licensed photos with manually labelled garment types, "
                                        "patterns and genders")
        if st.button("Clear wardrobe", icon=":material/delete:", width="stretch"):
            confirm_clear()
gender = st.radio("Wardrobe", ["all", "women", "men"], horizontal=True,
                  format_func=str.capitalize, key="wardrobe-gender")
color = st.pills("Color", colors, key="wardrobe-color", format_func=str.capitalize)

items = store.list(category=category, pattern=pattern, color=color, query=query or None,
                   gender=None if gender == "all" else gender)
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
