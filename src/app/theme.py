"""Look and feel: palette, a small CSS layer and shared layout helpers.

Design idea, "swatch book": StyleMatch measures the true color of a garment, so the
interface is a neutral swatch book and the garments' own colors are the only strong
colors on screen. Three pieces carry the look:

* the **swatch band**, a strip along the top edge of the window that shows the colors
  of the current page (the analyzed garment, the wardrobe, an outfit). Before there is
  a garment it is a gray scale, like a calibration target;
* the **paint chip**: a measured color as a big swatch with its name in the display
  face, the hex code and L*a*b* values;
* the **display face** Archivo (wide cut) for titles, color names and big numbers; text
  stays in the system font.

Light and dark: ``.streamlit/config.toml`` holds both Streamlit themes and the viewer
switches in the app menu. Streamlit does not tell the CSS which one is active, so a tiny
script compares the app background and sets ``data-sm-theme`` on ``<html>``; all colors
below are CSS variables with a light and a dark value.

Everything is scoped to our own class names or ``st-key-*`` classes Streamlit derives
from container keys, so a Streamlit upgrade can at worst lose a border.
"""

from __future__ import annotations

from html import escape
from itertools import count
from typing import Sequence

import streamlit as st

# Light theme values (Python code that needs a real color, e.g. charts, uses these).
LIGHT = {"page": "#F4F4F2", "surface": "#FFFFFF", "sunken": "#EBEBE8", "ink": "#151515",
         "ink2": "#5C5C5A", "line": "#D6D6D2", "success": "#2E7D57", "warning": "#9A5800",
         "error": "#B3261E"}
DARK = {"page": "#121213", "surface": "#1C1C1E", "sunken": "#262628", "ink": "#F0F0EE",
        "ink2": "#A8A8A4", "line": "#38383B", "success": "#5CC28F", "warning": "#E0A04A",
        "error": "#F08A80"}

# For HTML: these follow the active theme.
BACKGROUND = "var(--sm-page)"
SURFACE = "var(--sm-surface)"
SUNKEN = "var(--sm-sunken)"
TEXT = "var(--sm-ink)"
TEXT_SECONDARY = "var(--sm-ink2)"
BORDER = "var(--sm-line)"
SUCCESS = "var(--sm-success)"
WARNING = "var(--sm-warning)"
ERROR = "var(--sm-error)"
CHART_TEXT = "#8A8A86"      # chart labels: readable on both themes
ANNOTATION = "#0A66FF"      # outlines drawn on photos (detected sheet)
DISPLAY = "'Archivo SM', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
GRAY_RAMP = ["#151515", "#3A3A3A", "#5E5E5E", "#838383", "#A8A8A8", "#CDCDCD", "#F2F2F2"]


def _vars(t: dict[str, str]) -> str:
    return "".join(f"--sm-{k}:{v};" for k, v in t.items())


_THEME_SCRIPT = """
<script>
(function () {
  if (window.__smTheme) return;
  window.__smTheme = true;
  function update() {
    var app = document.querySelector('[data-testid="stApp"]');
    if (!app) return;
    var rgb = getComputedStyle(app).backgroundColor.match(/\\d+/g);
    if (!rgb) return;
    var lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    var mode = lum < 110 ? "dark" : "light";
    if (document.documentElement.dataset.smTheme !== mode)
      document.documentElement.dataset.smTheme = mode;
  }
  update();
  // Before/after sliders (components.compare_slider): the range input moves the divider
  document.addEventListener("input", function (e) {
    var box = e.target.closest && e.target.closest(".sm-compare");
    if (box) box.style.setProperty("--pos", e.target.value + "%");
  });
  new MutationObserver(update).observe(document.body,
    {attributes: true, subtree: true, attributeFilter: ["class"]});
  setInterval(update, 1000);
})();
</script>
"""

_CSS = f"""
<style>
:root {{ {_vars(LIGHT)} --sm-display: {DISPLAY}; }}
html[data-sm-theme="dark"] {{ {_vars(DARK)} }}
@media (prefers-color-scheme: dark) {{ html:not([data-sm-theme]) {{ {_vars(DARK)} }} }}

/* 1. Content width and rhythm */
[data-testid="stMainBlockContainer"] {{
  max-width: 1180px; padding-top: 4.75rem; padding-bottom: 4rem;   /* clears the top nav */
}}
h1, h2, h3 {{ font-family: var(--sm-display); letter-spacing: -0.01em; }}
h1 {{ font-stretch: 118%; letter-spacing: -0.025em; }}
h2, h3 {{ font-stretch: 108%; }}
[data-testid="stMarkdownContainer"] p, .sm-tab {{ font-variant-numeric: tabular-nums; }}

[data-testid="stMetricValue"] {{ font-family: var(--sm-display); font-stretch: 115%;
  font-weight: 780; letter-spacing: -0.02em; }}

/* 2. The swatch band along the top edge of the window */
.sm-band {{ position: fixed; top: 0; left: 0; right: 0; height: 6px; z-index: 1000100;
  display: flex; pointer-events: none; }}
.sm-band span {{ flex: 1 1 0; }}

/* 3. Cards: paper on the page, one hairline, crisp corners */
[class*="st-key-card-"] {{
  background: var(--sm-surface); border: 1px solid var(--sm-line); border-radius: 6px;
  padding: 18px;
}}
[class*="st-key-card-"] img {{ border-radius: 3px; }}
/* Cards side by side in a row share the row height (keys card-step-*, card-row-*) */
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-card-step"]),
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-card-row"]),
[data-testid="stColumn"]:has(> div > [class*="st-key-card-row"]) {{ flex: 1 1 auto; }}
[class*="st-key-card-step"], [class*="st-key-card-row"] {{ height: 100%; }}
/* A card can open with a color edge (a palette strip that bleeds to the card's edges) */
.sm-edge {{ display: flex; height: 10px; margin: -18px -18px 4px -18px;
  border-radius: 5px 5px 0 0; overflow: hidden; }}
.sm-edge span {{ display: block; height: 100%; }}
/* Image wells: one aspect ratio per row, the garment fits inside on a light gray */
[class*="st-key-wells"] [data-testid="stImage"] img,
[class*="st-key-card-row-item"] [data-testid="stImage"] img,
[class*="st-key-card-row-outfit"] [data-testid="stImage"] img {{
  aspect-ratio: 1 / 1; object-fit: contain; background: var(--sm-sunken); width: 100%;
}}
[class*="st-key-wells-samples"] [data-testid="stImage"] img {{ object-fit: cover; }}
[class*="st-key-wells-samples"] [data-testid="stImage"] {{ margin-bottom: -6px; }}
[class*="st-key-wells-samples"] button p {{ font-size: 0.75rem; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }}
[class*="st-key-card-step"] [data-testid="stImage"] img {{
  aspect-ratio: 4 / 3; object-fit: contain; background: var(--sm-sunken); width: 100%;
}}

/* 4a. Text helpers */
.sm-label {{ color: var(--sm-ink2); font-size: 0.8125rem; font-weight: 500;
  margin: 0 0 6px 0; }}
.sm-subtitle {{ color: var(--sm-ink2); font-size: 1.0625rem; margin: -4px 0 4px 0;
  max-width: 640px; line-height: 1.5; }}
.sm-caption {{ color: var(--sm-ink2); font-size: 0.8125rem; line-height: 1.45; margin: 0; }}
.sm-muted {{ color: var(--sm-ink2); }}
.sm-rule {{ border: 0; border-top: 1px solid var(--sm-line); margin: 6px 0; }}
.sm-big {{ font-family: var(--sm-display); font-stretch: 115%; font-weight: 780;
  letter-spacing: -0.02em; font-variant-numeric: tabular-nums; line-height: 1; }}

/* 4b. Color chips: small swatches with a hairline so white and black stay visible */
.sm-chips {{ display: flex; flex-wrap: wrap; gap: 10px 16px; }}
.sm-chip {{ display: flex; align-items: center; gap: 10px; min-width: 140px; }}
.sm-chip .sw {{ width: 40px; height: 40px; border-radius: 2px; flex: none;
  box-shadow: inset 0 0 0 1px rgba(128, 128, 128, 0.35); }}
.sm-chip.sm .sw {{ width: 16px; height: 16px; border-radius: 2px; }}
.sm-chip.sm {{ min-width: 0; gap: 6px; font-size: 0.8125rem; }}
.sm-chip .nm {{ font-weight: 600; text-transform: capitalize; line-height: 1.2; }}
.sm-chip .mt {{ color: var(--sm-ink2); font-size: 0.8125rem; line-height: 1.3;
  font-variant-numeric: tabular-nums; }}

/* 4c. Paint chip: the measured main color as a swatch card */
.sm-paint {{ border-radius: 4px; overflow: hidden; border: 1px solid var(--sm-line); }}
.sm-paint .sw {{ height: 150px; }}
.sm-paint .info {{ padding: 12px 14px 14px; background: var(--sm-surface); }}
.sm-paint .nm {{ font-family: var(--sm-display); font-stretch: 118%; font-size: 1.75rem;
  font-weight: 780; letter-spacing: -0.02em; text-transform: capitalize; line-height: 1.05; }}
.sm-paint .row {{ display: flex; justify-content: space-between; gap: 12px;
  color: var(--sm-ink2); font-size: 0.8125rem; margin-top: 6px;
  font-variant-numeric: tabular-nums; }}

/* 4d. Palette strip: segments as wide as each color's share of the garment */
.sm-strip {{ display: flex; height: 12px; border-radius: 2px; overflow: hidden;
  box-shadow: inset 0 0 0 1px rgba(128, 128, 128, 0.3); }}
.sm-strip span {{ display: block; height: 100%; }}

/* 4e. Pipeline step number */
.sm-step {{ display: flex; align-items: center; gap: 8px; font-weight: 600;
  margin-bottom: 2px; }}
.sm-step .n {{ font-family: var(--sm-display); font-stretch: 115%; font-weight: 780;
  font-size: 1.125rem; min-width: 18px; font-variant-numeric: tabular-nums; }}

/* 4f. Callouts: colored edge and icon, text always in the text color (AA contrast) */
.sm-callout {{ display: flex; gap: 12px; align-items: flex-start;
  background: var(--sm-surface); border: 1px solid var(--sm-line);
  border-left: 3px solid var(--sm-warning); border-radius: 4px; padding: 12px 16px;
  line-height: 1.45; }}
.sm-callout.success {{ border-left-color: var(--sm-success); }}
.sm-callout.error {{ border-left-color: var(--sm-error); }}
.sm-callout.neutral {{ border-left-color: var(--sm-ink2); }}
.sm-callout .ic {{ font-family: 'Material Symbols Rounded'; font-size: 22px;
  line-height: 1; color: var(--sm-warning); }}
.sm-callout.success .ic {{ color: var(--sm-success); }}
.sm-callout.error .ic {{ color: var(--sm-error); }}
.sm-callout.neutral .ic {{ color: var(--sm-ink2); }}

/* 4g. Photo guide next to the uploader */
.sm-guide {{ display: grid; gap: 12px; }}
.sm-guide .g {{ display: grid; grid-template-columns: 28px 1fr; gap: 10px;
  align-items: start; }}
.sm-guide .ic {{ font-family: 'Material Symbols Rounded'; font-size: 22px; line-height: 1.1;
  color: var(--sm-ink); }}
.sm-guide .t {{ font-weight: 600; line-height: 1.3; }}

/* 4h. Home: hero title, swatch fan, five steps */
.sm-hero h1 {{ font-family: var(--sm-display); font-stretch: 122%; font-size: 3.6rem;
  line-height: 0.98; letter-spacing: -0.035em; margin: 0 0 22px 0; font-weight: 800;
  max-width: 10.5ch; }}
.sm-hero + .sm-subtitle {{ margin-top: 0; }}
.sm-fan {{ display: flex; justify-content: center; align-items: flex-end; height: 186px;
  margin: -48px 0 0 0; position: relative; z-index: 2; }}
.sm-fan .chip {{ width: 112px; height: 172px; margin: 0 -3px; background: var(--sm-surface);
  border: 1px solid var(--sm-line); border-radius: 4px; overflow: hidden;
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.10); transform-origin: 50% 120%;
  animation: sm-fan 700ms cubic-bezier(.2, .8, .2, 1) both; }}
.sm-fan .chip .c {{ height: 112px; }}
.sm-fan .chip .t {{ padding: 8px 10px; }}
.sm-fan .chip .nm {{ font-family: var(--sm-display); font-stretch: 115%; font-weight: 750;
  text-transform: capitalize; line-height: 1.1; font-size: 0.95rem; }}
.sm-fan .chip .mt {{ color: var(--sm-ink2); font-size: 0.75rem;
  font-variant-numeric: tabular-nums; }}
@keyframes sm-fan {{ from {{ transform: rotate(0deg) translateY(10px); opacity: 0; }} }}
.sm-steps {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 0;
  border-top: 2px solid var(--sm-ink); }}
.sm-steps .st {{ padding: 14px 18px 4px 0; }}
.sm-steps .n {{ font-family: var(--sm-display); font-stretch: 115%; font-weight: 780;
  font-size: 1.5rem; line-height: 1; font-variant-numeric: tabular-nums; }}
.sm-steps .t {{ font-weight: 600; margin: 8px 0 4px 0; }}

/* 4i. Before/after slider: drag to reveal the corrected photo */
.sm-compare {{ position: relative; width: 100%; aspect-ratio: var(--ar, 4 / 3);
  background: var(--sm-sunken); border-radius: 3px; overflow: hidden; user-select: none;
  touch-action: none; }}
.sm-compare img {{ position: absolute; inset: 0; width: 100%; height: 100%;
  object-fit: contain; pointer-events: none; }}
.sm-compare .after {{ clip-path: inset(0 0 0 var(--pos, 50%)); }}
.sm-compare .bar {{ position: absolute; top: 0; bottom: 0; left: var(--pos, 50%); width: 2px;
  margin-left: -1px; background: #FFFFFF; box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.25); }}
.sm-compare .knob {{ position: absolute; top: 50%; left: var(--pos, 50%); width: 34px;
  height: 34px; margin: -17px 0 0 -17px; border-radius: 50%; background: #FFFFFF;
  box-shadow: 0 1px 6px rgba(0, 0, 0, 0.35); display: flex; align-items: center;
  justify-content: center; font-family: 'Material Symbols Rounded'; font-size: 20px;
  color: #151515; }}
.sm-compare .tag {{ position: absolute; bottom: 10px; padding: 3px 8px; border-radius: 3px;
  background: rgba(21, 21, 21, 0.72); color: #FFFFFF; font-size: 0.75rem;
  font-weight: 600; }}
.sm-compare .tag.l {{ left: 10px; }}
.sm-compare .tag.r {{ right: 10px; }}
.sm-compare input {{ position: absolute; inset: 0; width: 100%; height: 100%; margin: 0;
  opacity: 0; cursor: ew-resize; }}
.sm-compare:focus-within .knob {{ outline: 2px solid var(--sm-ink); outline-offset: 2px; }}

@media (max-width: 760px) {{
  .sm-hero h1 {{ font-size: 2.5rem; }}
  .sm-steps {{ grid-template-columns: 1fr 1fr; }}
  .sm-fan .chip {{ width: 96px; height: 150px; }}
}}
@media (prefers-reduced-motion: reduce) {{ .sm-fan .chip {{ animation: none; }} }}

/* Dark theme: primary buttons are paper white, so their text turns ink */
html[data-sm-theme="dark"] [data-testid="stBaseButton-primary"] {{ color: #151515; }}
html[data-sm-theme="dark"] [data-testid="stBaseButton-primary"] * {{ color: #151515; }}

/* Focus stays visible for keyboard users */
a:focus-visible, button:focus-visible {{ outline: 2px solid var(--sm-ink);
  outline-offset: 2px; }}
</style>
"""

_card_ids = count()


def apply() -> None:
    """Inject the CSS and the theme watcher. Call once per run, before any content."""
    global _card_ids
    _card_ids = count()          # stable card keys from run to run
    st.html(_CSS)
    st.html(_THEME_SCRIPT, unsafe_allow_javascript=True)


def card(key: str | None = None, **kwargs):
    """A paper card container (see section 3 of the CSS)."""
    return st.container(key=f"card-{key or next(_card_ids)}", **kwargs)


def band(hexes: Sequence[str] | None = None,
         weights: Sequence[float] | None = None) -> None:
    """The swatch band along the top of the window: the page's colors, else a gray scale.

    With ``weights`` each color gets a share of the band (e.g. its share of a garment).
    """
    colors = [h for h in (hexes or []) if h]
    if colors and weights:
        total = sum(weights) or 1.0
        colors = [h for h, w in zip(colors, weights)
                  for _ in range(max(1, round(24 * w / total)))]
    colors = colors[:48] or GRAY_RAMP
    parts = "".join(f'<span style="background:{escape(h)}"></span>' for h in colors)
    st.html(f'<div class="sm-band" aria-hidden="true">{parts}</div>')


def edge(hexes: Sequence[str], weights: Sequence[float] | None = None) -> str:
    """HTML for a color edge at the top of a card (call inside the card, first)."""
    weights = list(weights) if weights else [1.0] * len(hexes)
    total = sum(weights) or 1.0
    parts = "".join(f'<span style="width:{100 * w / total:.2f}%;background:{escape(h)}">'
                    '</span>' for h, w in zip(hexes, weights))
    return f'<div class="sm-edge" aria-hidden="true">{parts}</div>'


def page_header(title: str, subtitle: str | None = None) -> None:
    st.title(title, anchor=False)
    if subtitle:
        st.html(f'<p class="sm-subtitle">{subtitle}</p>')
