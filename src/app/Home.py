"""StyleMatch app entry point.

Run from the repository root:
    streamlit run src/app/Home.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
for path in (APP, APP.parent):                 # src/app (UI modules) and src (stylematch)
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import streamlit as st  # noqa: E402

import theme  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="StyleMatch", page_icon=":material/checkroom:", layout="wide",
                   initial_sidebar_state="collapsed")
theme.apply()

pages = [
    st.Page(APP / "views" / "home.py", title="Home", icon=":material/home:", default=True),
    st.Page(APP / "views" / "analyze.py", title="Analyze", icon=":material/center_focus_strong:",
            url_path="analyze"),
    st.Page(APP / "views" / "wardrobe.py", title="Wardrobe", icon=":material/checkroom:",
            url_path="wardrobe"),
    st.Page(APP / "views" / "outfits.py", title="Outfits", icon=":material/styler:",
            url_path="outfits"),
    st.Page(APP / "views" / "lighting_lab.py", title="Lighting Lab",
            icon=":material/wb_incandescent:", url_path="lighting-lab"),
]
st.navigation(pages, position="top").run()
