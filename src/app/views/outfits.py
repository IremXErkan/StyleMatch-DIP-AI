"""Outfits: suggested combinations from the wardrobe."""

from __future__ import annotations

import logging
from html import escape

import streamlit as st

import components as ui
import state
import theme
from stylematch.wardrobe.outfits import can_anchor, recommend

log = logging.getLogger("stylematch.app")
MIN_ITEMS = 2


def _go(page: str) -> None:
    st.session_state["_goto"] = page


theme.page_header("Outfits", "Combinations from your wardrobe, scored by how well their "
                  "colors go together.")
if (target := st.session_state.pop("_goto", None)):
    st.switch_page(target)

st.session_state.setdefault("outfit-gender",
                            st.session_state.get("saved-outfit-gender", "women"))
gender = st.radio("Outfits for", ["women", "men"], horizontal=True,
                  format_func=str.capitalize, key="outfit-gender")
st.session_state["saved-outfit-gender"] = gender
items = state.wardrobe().list(gender=gender)
if len(items) < MIN_ITEMS:
    theme.band()
    ui.empty_state("styler", "Add a few garments first",
                   f"Outfits need at least {MIN_ITEMS} garments in your wardrobe "
                   f"(you have {len(items)}). Analyze a top and a bottom to get started.",
                   key="outfits-few", action=("Analyze a garment", lambda: _go(
                       "views/analyze.py")),
                   secondary=("Open wardrobe", lambda: _go("views/wardrobe.py")))
    st.stop()

by_id = {item.id: item for item in items if can_anchor(item)}
if st.session_state.get("outfit-anchor") not in (None, *by_id):
    st.session_state.pop("outfit-anchor")            # the garment was removed
anchor_id = st.selectbox(
    "Build around a garment", list(by_id), index=None, key="outfit-anchor",
    placeholder="Any garment", format_func=lambda i: (
        f"{by_id[i].display_name} ({by_id[i].category})"),
    help="Pick a top, a bottom or a jacket to see only the outfits that include it.",
    width=360)
anchor = by_id.get(anchor_id)

try:
    outfits = recommend(items, top_k=9 if anchor else 6, anchor=anchor, gender=gender)
except Exception:  # noqa: BLE001 - the engine must never break the page
    log.exception("Outfit recommendation failed")
    outfits = []

if not outfits:
    theme.band()
if not outfits and anchor is not None:
    need = ("bottom (pants, shorts, skirt)" if anchor.category in ("t-shirt", "shirt", "sweater")
            else "top (t-shirt, shirt, sweater)" if anchor.category != "jacket"
            else "top and one bottom")
    ui.empty_state("styler", f"Nothing to pair with {anchor.display_name} yet",
                   f"An outfit with this {anchor.category} needs at least one {need} in "
                   "your wardrobe.", key="outfits-anchor-none",
                   action=("Show all outfits", lambda: st.session_state.pop("outfit-anchor",
                                                                             None)),
                   secondary=("Open wardrobe", lambda: _go("views/wardrobe.py")))
    st.stop()

if not outfits:
    typed = [i for i in items if i.category]
    if not typed:
        title, body = ("Garment types are needed for outfits",
                       "Outfits pair a top with a bottom, so each garment needs its type. Put "
                       "the model files in models/ and add the garments again.")
    else:
        title, body = ("Add a top and a bottom",
                       f"You have {len(items)} garments, but an outfit needs at least one top "
                       "(t-shirt, shirt, sweater) and one bottom (pants, shorts, skirt).")
    ui.empty_state("styler", title, body, key="outfits-none",
                   action=("Analyze a garment", lambda: _go("views/analyze.py")),
                   secondary=("Open wardrobe", lambda: _go("views/wardrobe.py")))
    st.stop()

theme.band([i.main_color.hex for o in outfits for i in o.items if i.main_color])
around = f" with {anchor.display_name}" if anchor else ""
st.html(f'<p class="sm-caption">{len(outfits)} suggestion{"s" if len(outfits) != 1 else ""}'
        f'{escape(around)}, best first. Colors are paired on the hue wheel: neutral, analogous or '
        'complementary.</p>')
slots = max(len(o.items) for o in outfits)
for start in range(0, len(outfits), 3):
    row = outfits[start:start + 3]
    for col, (i, outfit) in zip(st.columns(3, gap="medium"), enumerate(row, start)):
        with col:
            ui.outfit_card(outfit, key=str(i), slots=slots)
