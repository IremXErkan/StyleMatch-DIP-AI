"""Look and feel: palette, a small CSS layer and shared layout helpers.

Design idea, "calibrated studio": the app measures the true color of a garment, so
the interface itself stays neutral. The page is a neutral studio gray, cards are
white like the A4 reference sheet, text and actions are ink. The only saturated
colors on screen come from the garments. The one recurring visual motif is the
color chip (a paint-chip style swatch) and the palette strip (the garment's colors
as a bar, each segment as wide as its share of the garment).

The base theme (colors, font, radius, heading sizes) lives in
``.streamlit/config.toml``. The CSS below only adds what the theme cannot:

1. content width and page rhythm;
2. cards: containers created with ``card()`` get a white surface and a 1 px line;
   cards side by side in a row share the row height;
3. chips, palette strip, step numbers, callouts, the home hero and the steps strip,
   used by ``components``.

Everything is scoped to our own class names or ``st-key-*`` classes Streamlit derives
from container keys, so a Streamlit upgrade can at worst lose a border.
"""

from __future__ import annotations

from itertools import count

import streamlit as st

BACKGROUND = "#EFEFEF"      # neutral studio gray
SURFACE = "#FFFFFF"         # cards: the "sheet"
SUNKEN = "#F6F6F6"          # image wells, inputs
TEXT = "#1E1E1E"            # ink
TEXT_SECONDARY = "#666666"  # 5.7:1 on white, AA for body text
BORDER = "#D9D9D9"
ACCENT = TEXT               # actions are ink; color is reserved for garments
SUCCESS = "#2E7D57"
WARNING = "#A15C00"
ERROR = "#B3261E"
ANNOTATION = "#0A66FF"      # outlines drawn on photos (detected sheet)

_CSS = f"""
<style>
/* 1. Content width and rhythm */
[data-testid="stMainBlockContainer"] {{
  max-width: 1160px; padding-top: 4.5rem; padding-bottom: 4rem;   /* clears the top nav */
}}
h1, h2, h3 {{ letter-spacing: -0.015em; }}
[data-testid="stMarkdownContainer"] p, .sm-tab {{ font-variant-numeric: tabular-nums; }}

/* 2. Cards: white sheets on the studio gray, one hairline, no shadow */
[class*="st-key-card-"] {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 18px;
}}
[class*="st-key-card-"] img {{ border-radius: 6px; }}
/* Cards side by side in a row share the row height (keys card-step-*, card-row-*) */
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-card-step"]),
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-card-row"]),
[data-testid="stColumn"]:has(> div > [class*="st-key-card-row"]) {{ flex: 1 1 auto; }}
[class*="st-key-card-step"], [class*="st-key-card-row"] {{ height: 100%; }}
/* Image wells: one aspect ratio per row, the garment fits inside on a light gray */
[class*="st-key-wells"] [data-testid="stImage"] img,
[class*="st-key-card-row-item"] [data-testid="stImage"] img,
[class*="st-key-card-row-outfit"] [data-testid="stImage"] img {{
  aspect-ratio: 1 / 1; object-fit: contain; background: {SUNKEN}; width: 100%;
}}
[class*="st-key-wells-compare"] [data-testid="stImage"] img,
[class*="st-key-wells-hero"] [data-testid="stImage"] img {{ aspect-ratio: 4 / 3;
  background: none; }}
[class*="st-key-wells-samples"] [data-testid="stImage"] img {{ object-fit: cover; }}
/* Sample tiles: the photo and its label read as one button-like tile */
[class*="st-key-wells-samples"] [data-testid="stImage"] {{ margin-bottom: -6px; }}
[class*="st-key-card-step"] [data-testid="stImage"] img {{
  aspect-ratio: 4 / 3; object-fit: contain; background: {SUNKEN}; width: 100%;
}}

/* 3a. Text helpers */
.sm-label {{ color: {TEXT_SECONDARY}; font-size: 0.8125rem; font-weight: 500;
  margin: 0 0 6px 0; }}
.sm-subtitle {{ color: {TEXT_SECONDARY}; font-size: 1.0625rem; margin: -6px 0 4px 0;
  max-width: 640px; line-height: 1.5; }}
.sm-caption {{ color: {TEXT_SECONDARY}; font-size: 0.8125rem; line-height: 1.45; margin: 0; }}
.sm-muted {{ color: {TEXT_SECONDARY}; }}
.sm-rule {{ border: 0; border-top: 1px solid {BORDER}; margin: 6px 0; }}

/* 3b. Color chips: small swatches with a hairline so white stays visible */
.sm-chips {{ display: flex; flex-wrap: wrap; gap: 10px 16px; }}
.sm-chip {{ display: flex; align-items: center; gap: 10px; min-width: 140px; }}
.sm-chip .sw {{ width: 40px; height: 40px; border-radius: 4px;
  box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.12); flex: none; }}
.sm-chip.sm .sw {{ width: 16px; height: 16px; border-radius: 3px; }}
.sm-chip.sm {{ min-width: 0; gap: 6px; font-size: 0.8125rem; }}
.sm-chip .nm {{ font-weight: 600; text-transform: capitalize; line-height: 1.2; }}
.sm-chip .mt {{ color: {TEXT_SECONDARY}; font-size: 0.8125rem; line-height: 1.3;
  font-variant-numeric: tabular-nums; }}

/* 3c. Paint chip: the measured main color as a swatch card */
.sm-paint {{ border-radius: 6px; overflow: hidden;
  box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.12); }}
.sm-paint .sw {{ height: 132px; }}
.sm-paint .info {{ padding: 12px 14px; background: {SURFACE};
  border-top: 1px solid rgba(0, 0, 0, 0.08); }}
.sm-paint .nm {{ font-size: 1.5rem; font-weight: 650; letter-spacing: -0.01em;
  text-transform: capitalize; line-height: 1.15; }}
.sm-paint .row {{ display: flex; justify-content: space-between; gap: 12px;
  color: {TEXT_SECONDARY}; font-size: 0.8125rem; margin-top: 4px;
  font-variant-numeric: tabular-nums; }}

/* 3d. Palette strip: segments as wide as each color's share of the garment */
.sm-strip {{ display: flex; height: 10px; border-radius: 3px; overflow: hidden;
  box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.12); }}
.sm-strip span {{ display: block; height: 100%; }}

/* 3e. Pipeline step number */
.sm-step {{ display: flex; align-items: center; gap: 8px; font-weight: 600;
  margin-bottom: 2px; }}
.sm-step .n {{ width: 22px; height: 22px; border-radius: 50%; border: 1.5px solid {TEXT};
  font-size: 0.75rem; font-weight: 650; display: inline-flex; align-items: center;
  justify-content: center; flex: none; font-variant-numeric: tabular-nums; }}

/* 3f. Callouts: colored edge and icon, text always in the text color (AA contrast) */
.sm-callout {{ display: flex; gap: 12px; align-items: flex-start; background: {SURFACE};
  border: 1px solid {BORDER}; border-left: 3px solid {WARNING}; border-radius: 8px;
  padding: 12px 16px; line-height: 1.45; }}
.sm-callout.success {{ border-left-color: {SUCCESS}; }}
.sm-callout.error {{ border-left-color: {ERROR}; }}
.sm-callout .ic {{ font-family: 'Material Symbols Rounded'; font-size: 22px;
  line-height: 1; color: {WARNING}; }}
.sm-callout.success .ic {{ color: {SUCCESS}; }}
.sm-callout.error .ic {{ color: {ERROR}; }}

/* 3g. Photo guide next to the uploader */
.sm-guide {{ display: grid; gap: 12px; }}
.sm-guide .g {{ display: grid; grid-template-columns: 28px 1fr; gap: 10px;
  align-items: start; }}
.sm-guide .ic {{ font-family: 'Material Symbols Rounded'; font-size: 22px; line-height: 1.1;
  color: {TEXT}; }}
.sm-guide .t {{ font-weight: 600; line-height: 1.3; }}

/* 3h. Home hero and the five-step strip */
.sm-hero h1 {{ font-size: 3.25rem; line-height: 1.04; letter-spacing: -0.035em;
  margin: 0 0 20px 0; font-weight: 700; max-width: 11ch; }}
.sm-hero + .sm-subtitle {{ margin-top: 0; }}
.sm-steps {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 0;
  border-top: 1px solid {TEXT}; }}
.sm-steps .st {{ padding: 14px 18px 4px 0; }}
.sm-steps .n {{ font-size: 0.8125rem; color: {TEXT_SECONDARY};
  font-variant-numeric: tabular-nums; }}
.sm-steps .t {{ font-weight: 600; margin: 2px 0 4px 0; }}
@media (max-width: 760px) {{
  .sm-hero h1 {{ font-size: 2.4rem; }}
  .sm-steps {{ grid-template-columns: 1fr 1fr; }}
}}

/* Focus stays visible for keyboard users */
a:focus-visible, button:focus-visible {{ outline: 2px solid {TEXT}; outline-offset: 2px; }}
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


def page_header(title: str, subtitle: str | None = None) -> None:
    st.title(title, anchor=False)
    if subtitle:
        st.html(f'<p class="sm-subtitle">{subtitle}</p>')
