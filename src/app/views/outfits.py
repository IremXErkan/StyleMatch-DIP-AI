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


theme.page_header("Outfits", "Combinations from your wardrobe, scored by how well their colors "
                  "go together.")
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
    ui.empty_state("auto_awesome", "Outfit suggestions are on the way",
                   f"You have {len(items)} garments. The outfit engine, which pairs colors "
                   "by complementary, analogous and neutral harmony, is being built. Your "
                   "wardrobe is ready for it.", key="outfits-soon",
                   secondary=("Open wardrobe", lambda: _go("views/wardrobe.py")))
    st.stop()

st.html(f'<p class="sm-caption">{len(outfits)} suggestion{"s" if len(outfits) != 1 else ""}'
        ', best first</p>')
for start in range(0, len(outfits), 3):
    row = outfits[start:start + 3]
    for col, (i, outfit) in zip(st.columns(3, gap="medium"), enumerate(row, start)):
        with col:
            ui.outfit_card(outfit, key=str(i))
