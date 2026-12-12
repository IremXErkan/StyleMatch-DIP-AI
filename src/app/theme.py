"""Look and feel: palette, a small CSS layer and shared layout helpers.

The base theme (colors, font, radius, heading sizes) lives in
``.streamlit/config.toml``. The CSS below only adds what the theme cannot:

1. content width: centered, at most 1200 px, so lines stay readable on a
   1920 px projector;
2. cards: containers created with ``card()`` get a white surface, a 1 px
   border and a very soft shadow (selected through the ``st-key-card-*``
   class Streamlit derives from the container key, not internal class names);
3. color chips, step numbers, callouts and the hero, used by ``components``.

Everything is scoped to our own class names, so a Streamlit upgrade can at
worst lose a shadow, not break the layout.
"""

from __future__ import annotations

import sys
from itertools import count
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stylematch import palette as P  # noqa: E402

BACKGROUND = P.BACKGROUND
SURFACE = P.SURFACE
TEXT = P.TEXT
TEXT_SECONDARY = P.TEXT_SECONDARY
BORDER = P.BORDER
ACCENT = P.ACCENT
SUCCESS = P.SUCCESS
WARNING = P.WARNING

_CSS = f"""
<style>
/* 1. Content width */
[data-testid="stMainBlockContainer"] {{
  max-width: 1200px; padding-top: 5rem; padding-bottom: 4rem;   /* 5rem clears the top nav */
}}

/* 2. Cards */
[class*="st-key-card-"] {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px;
  box-shadow: 0 1px 2px rgba(31, 29, 27, 0.04); padding: 16px;
}}
[class*="st-key-card-"] img {{ border-radius: 8px; }}
/* Cards side by side in columns share the row height (keys card-step-*, card-row-*) */
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-card-step"]),
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-card-row"]) {{ flex: 1 1 auto; }}
[class*="st-key-card-step"], [class*="st-key-card-row"] {{ height: 100%; }}

/* 3a. Text helpers */
.sm-eyebrow {{ color: {TEXT_SECONDARY}; font-size: 0.8125rem; font-weight: 600;
  letter-spacing: 0.08em; text-transform: uppercase; margin: 0 0 4px 0; }}
.sm-subtitle {{ color: {TEXT_SECONDARY}; font-size: 1.125rem; margin: -4px 0 8px 0;
  max-width: 720px; line-height: 1.5; }}
.sm-caption {{ color: {TEXT_SECONDARY}; font-size: 0.8125rem; line-height: 1.45; margin: 0; }}
.sm-muted {{ color: {TEXT_SECONDARY}; }}

/* 3b. Color chips: rounded squares with a thin border so white stays visible */
.sm-chips {{ display: flex; flex-wrap: wrap; gap: 16px; }}
.sm-chip {{ display: flex; align-items: center; gap: 12px; min-width: 150px; }}
.sm-chip .sw {{ width: 48px; height: 48px; border-radius: 10px;
  border: 1px solid rgba(31, 29, 27, 0.18); flex: none; }}
.sm-chip.sm .sw {{ width: 22px; height: 22px; border-radius: 6px; }}
.sm-chip.sm {{ min-width: 0; gap: 6px; font-size: 0.8125rem; }}
.sm-chip .nm {{ font-weight: 600; text-transform: capitalize; line-height: 1.2; }}
.sm-chip .mt {{ color: {TEXT_SECONDARY}; font-size: 0.8125rem; line-height: 1.3; }}
.sm-hero-color {{ display: flex; align-items: center; gap: 20px; }}
.sm-hero-color .sw {{ width: 96px; height: 96px; border-radius: 16px;
  border: 1px solid rgba(31, 29, 27, 0.18); flex: none; }}
.sm-hero-color .nm {{ font-size: 1.75rem; font-weight: 650; text-transform: capitalize;
  line-height: 1.1; }}

/* 3c. Pipeline step number */
.sm-step {{ display: flex; align-items: center; gap: 8px; font-weight: 600;
  margin-bottom: 4px; }}
.sm-step .n {{ width: 24px; height: 24px; border-radius: 50%; background: {TEXT};
  color: {SURFACE}; font-size: 0.8125rem; display: inline-flex; align-items: center;
  justify-content: center; flex: none; }}

/* 3d. Callouts: colored edge and icon, text always in the text color (AA contrast) */
.sm-callout {{ display: flex; gap: 12px; align-items: flex-start; background: {SURFACE};
  border: 1px solid {BORDER}; border-left: 4px solid {WARNING}; border-radius: 10px;
  padding: 12px 16px; line-height: 1.45; }}
.sm-callout.success {{ border-left-color: {SUCCESS}; }}
.sm-callout.error {{ border-left-color: {ACCENT}; }}
.sm-callout .ic {{ font-family: 'Material Symbols Rounded'; font-size: 22px;
  line-height: 1; color: {WARNING}; }}
.sm-callout.success .ic {{ color: {SUCCESS}; }}
.sm-callout.error .ic {{ color: {ACCENT}; }}

/* 3e. Home hero and "how it works" strip */
.sm-hero h1 {{ font-size: 2.75rem; line-height: 1.1; margin: 0 0 12px 0; font-weight: 700; }}
.sm-flow {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; }}
.sm-flow .st {{ flex: 1 1 150px; background: {SURFACE}; border: 1px solid {BORDER};
  border-radius: 12px; padding: 14px 16px; }}
.sm-flow .st .ic {{ font-family: 'Material Symbols Rounded'; font-size: 26px;
  color: {ACCENT}; line-height: 1; }}
.sm-flow .st .t {{ font-weight: 600; margin: 6px 0 2px 0; }}
.sm-flow .ar {{ align-self: center; color: {TEXT_SECONDARY}; font-family:
  'Material Symbols Rounded'; font-size: 20px; }}
</style>
"""

_card_ids = count()


def apply() -> None:
    """Inject the CSS. Call once per run, before any content."""
    global _card_ids
    _card_ids = count()          # stable card keys from run to run
    st.html(_CSS)


def card(key: str | None = None, **kwargs):
    """A white card container (see section 2 of the CSS)."""
    return st.container(key=f"card-{key or next(_card_ids)}", **kwargs)


def page_header(title: str, subtitle: str | None = None, eyebrow: str | None = None) -> None:
    if eyebrow:
        st.html(f'<p class="sm-eyebrow">{eyebrow}</p>')
    st.title(title, anchor=False)
    if subtitle:
        st.html(f'<p class="sm-subtitle">{subtitle}</p>')
