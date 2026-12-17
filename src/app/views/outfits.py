"""Outfits: suggested combinations from the wardrobe."""

from __future__ import annotations

import logging

import streamlit as st

import components as ui
import state
import theme
from stylematch.wardrobe.outfits import recommend

log = logging.getLogger("stylematch.app")
MIN_ITEMS = 2


def _go(page: str) -> None:
    st.session_state["_goto"] = page


theme.page_header("Outfits", "Combinations from your wardrobe, scored by how well their "
                  "colors go together.")
if (target := st.session_state.pop("_goto", None)):
    st.switch_page(target)

items = state.wardrobe().list()
if len(items) < MIN_ITEMS:
    ui.empty_state("styler", "Add a few garments first",
                   f"Outfits need at least {MIN_ITEMS} garments in your wardrobe "
                   f"(you have {len(items)}). Analyze a top and a bottom to get started.",
                   key="outfits-few", action=("Analyze a garment", lambda: _go(
                       "views/analyze.py")),
                   secondary=("Open wardrobe", lambda: _go("views/wardrobe.py")))
    st.stop()

try:
    outfits = recommend(items, top_k=6)
except Exception:  # noqa: BLE001 - the engine must never break the page
    log.exception("Outfit recommendation failed")
    outfits = []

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

st.html(f'<p class="sm-caption">{len(outfits)} suggestion{"s" if len(outfits) != 1 else ""}'
        ', best first. Colors are paired on the hue wheel: neutral, analogous or '
        'complementary.</p>')
slots = max(len(o.items) for o in outfits)
for start in range(0, len(outfits), 3):
    row = outfits[start:start + 3]
    for col, (i, outfit) in zip(st.columns(3, gap="medium"), enumerate(row, start)):
        with col:
            ui.outfit_card(outfit, key=str(i), slots=slots)
