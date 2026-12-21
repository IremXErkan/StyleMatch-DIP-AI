"""Outfit recommendation: the interface the app uses.

Contract for the teammate who writes the outfit engine:

* ``recommend(items, top_k)`` gets the whole wardrobe and returns at most
  ``top_k`` outfits, best first. Return ``[]`` when no outfit is possible.
* ``Outfit.harmony`` is one of ``HARMONY_TYPES``; ``score`` is in [0, 1];
  ``explanation`` is one short, friendly sentence shown under the outfit,
  e.g. "Navy and beige are a calm neutral pairing."
* ``outer`` is optional (jacket, coat).
* It must not modify the items and must never raise.

How the engine works
--------------------
1. Roles from the category (classifier labels): tops ``t-shirt``, ``shirt``,
   ``sweater``; bottoms ``pants``, ``shorts``, ``skirt``; outer ``jacket``.
   Dresses and garments without a category are not used (an outfit is top + bottom).
2. Color harmony of the two main colors, on the HSV hue wheel (the same hue the
   color names come from):
   * neutral: one of them is black, white, gray, beige, cream, navy, brown or
     has very little chroma; neutrals go with everything
   * analogous: hues within ``ANALOGOUS_MAX_DEG`` of each other
   * complementary: hues about opposite (within ``COMPLEMENTARY_TOL_DEG`` of 180)
   * anything else clashes and gets a low score (labelled with the nearer type)
3. Rules: two patterned garments together (not solid) lower the score; a
   sweater with shorts is a season mismatch and lowers it a little.
4. A jacket is added as ``outer`` when it goes with both pieces.
5. Best first; one garment (the jacket too) appears in at most ``MAX_REPEATS``
   suggestions so the list is varied.
6. ``recommend(items, top_k, anchor=item)`` builds every outfit around one chosen
   garment: a top is paired with every bottom, a bottom with every top, and a jacket
   is worn over every pair (scored by how well it goes with both pieces). The anchor
   may repeat; the other garments still appear at most ``MAX_REPEATS`` times.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np

from stylematch.analysis.color import DominantColor
from stylematch.wardrobe.store import WardrobeItem

log = logging.getLogger(__name__)

HARMONY_TYPES = ("complementary", "analogous", "neutral")

TOPS = ("t-shirt", "shirt", "sweater")
BOTTOMS = ("pants", "shorts", "skirt")
OUTERS = ("jacket",)

NEUTRAL_NAMES = {"black", "white", "gray", "beige", "cream", "navy", "brown",
                 "dark brown"}
NEUTRAL_MAX_CHROMA = 12.0       # CIELAB chroma below this reads as gray
ANALOGOUS_MAX_DEG = 45.0
COMPLEMENTARY_TOL_DEG = 40.0
CLASH_SCORE = 0.3
TWO_PATTERNS_FACTOR = 0.7
SEASON_MISMATCH_FACTOR = 0.85
OUTER_MIN_SCORE = 0.75
MAX_REPEATS = 2


@dataclass
class Outfit:
    top: WardrobeItem
    bottom: WardrobeItem
    harmony: str
    score: float
    explanation: str
    outer: WardrobeItem | None = None

    @property
    def items(self) -> list[WardrobeItem]:
        return [i for i in (self.outer, self.top, self.bottom) if i is not None]


# ---------------------------------------------------------------- colors

def is_neutral(color: DominantColor) -> bool:
    chroma = math.hypot(color.lab[1], color.lab[2])
    return color.name in NEUTRAL_NAMES or chroma < NEUTRAL_MAX_CHROMA


def hue_deg(color: DominantColor) -> float:
    """HSV hue in degrees (0-360) of the color."""
    pixel = np.uint8([[list(color.bgr)]])
    return float(cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0, 0]) * 2.0


def hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def color_harmony(a: DominantColor, b: DominantColor) -> tuple[str, float]:
    """Harmony type and color score in [0, 1] for two colors."""
    na, nb = is_neutral(a), is_neutral(b)
    if na and nb:
        return "neutral", 0.8
    if na or nb:
        return "neutral", 0.85
    d = hue_distance(hue_deg(a), hue_deg(b))
    if d <= ANALOGOUS_MAX_DEG:
        return "analogous", 0.9 - 0.15 * d / ANALOGOUS_MAX_DEG
    off = abs(d - 180.0)
    if off <= COMPLEMENTARY_TOL_DEG:
        return "complementary", 0.9 - 0.15 * off / COMPLEMENTARY_TOL_DEG
    return ("analogous" if d < 90.0 else "complementary"), CLASH_SCORE


# ---------------------------------------------------------------- rules

def _patterned(item: WardrobeItem) -> bool:
    return item.pattern is not None and item.pattern != "solid"


def _rule_factor(top: WardrobeItem, bottom: WardrobeItem) -> float:
    factor = 1.0
    if _patterned(top) and _patterned(bottom):
        factor *= TWO_PATTERNS_FACTOR
    if top.category == "sweater" and bottom.category == "shorts":
        factor *= SEASON_MISMATCH_FACTOR
    return factor


def _color_word(item: WardrobeItem) -> str:
    return item.main_color.name if item.main_color else "this"


def _explain(top: WardrobeItem, bottom: WardrobeItem, harmony: str, color_score: float,
             outer: WardrobeItem | None) -> str:
    a, b = _color_word(top), _color_word(bottom)
    if color_score <= CLASH_SCORE:
        text = f"{a.capitalize()} and {b} compete for attention; a neutral piece would calm it down"
    elif harmony == "neutral":
        if is_neutral(top.main_color) and is_neutral(bottom.main_color):
            text = f"{a.capitalize()} and {b} are an easy, calm neutral pairing"
        else:
            accent, base = (top, bottom) if is_neutral(bottom.main_color) else (bottom, top)
            text = (f"{_color_word(base).capitalize()} keeps the {_color_word(accent)} "
                    f"{accent.category} in focus")
    elif harmony == "analogous":
        text = (f"Tonal {a} on {a} looks clean and put together" if a == b else
                f"{a.capitalize()} and {b} sit close on the color wheel, so they blend softly")
    else:
        text = f"{a.capitalize()} and {b} are opposites on the color wheel, a bold but balanced contrast"
    if _patterned(top) and _patterned(bottom):
        text += ", though two patterns at once is busy"
    if outer is not None:
        text += f", and the {_color_word(outer)} jacket works with both"
    return text + "."


# ---------------------------------------------------------------- engine

def _usable(items: list[WardrobeItem], roles: tuple[str, ...]) -> list[WardrobeItem]:
    return [i for i in items if i.category in roles and i.main_color is not None]


def _compatible(*items: WardrobeItem) -> bool:
    return len({item.gender for item in items if item.gender != "unisex"}) <= 1


def _best_outer(top, bottom, outers) -> WardrobeItem | None:
    best, best_score = None, OUTER_MIN_SCORE
    for jacket in outers:
        if not _compatible(top, bottom, jacket):
            continue
        s = min(color_harmony(jacket.main_color, top.main_color)[1],
                color_harmony(jacket.main_color, bottom.main_color)[1])
        if s >= best_score:
            best, best_score = jacket, s
    return best


def score_pair(top: WardrobeItem, bottom: WardrobeItem,
               outers: list[WardrobeItem] = ()) -> Outfit:
    harmony, color_score = color_harmony(top.main_color, bottom.main_color)
    score = color_score * _rule_factor(top, bottom)
    outer = _best_outer(top, bottom, outers) if color_score > CLASH_SCORE else None
    return Outfit(top=top, bottom=bottom, harmony=harmony,
                  score=float(np.clip(score, 0.0, 1.0)),
                  explanation=_explain(top, bottom, harmony, color_score, outer), outer=outer)


def can_anchor(item: WardrobeItem) -> bool:
    """True if outfits can be built around this garment (a top, bottom or jacket)."""
    return item.main_color is not None and item.category in TOPS + BOTTOMS + OUTERS


def _with_outer(outfit: Outfit, jacket: WardrobeItem) -> Outfit:
    """``outfit`` worn under ``jacket``; the score is limited by the jacket's fit."""
    fit = min(color_harmony(jacket.main_color, outfit.top.main_color)[1],
              color_harmony(jacket.main_color, outfit.bottom.main_color)[1])
    pair_color = color_harmony(outfit.top.main_color, outfit.bottom.main_color)[1]
    return Outfit(top=outfit.top, bottom=outfit.bottom, harmony=outfit.harmony,
                  score=float(min(outfit.score, fit)),
                  explanation=_explain(outfit.top, outfit.bottom, outfit.harmony,
                                       pair_color, jacket), outer=jacket)


def _candidates(items: list[WardrobeItem], anchor: WardrobeItem | None) -> list[Outfit]:
    tops, bottoms = _usable(items, TOPS), _usable(items, BOTTOMS)
    outers = _usable(items, OUTERS)
    if anchor is None:
        return [score_pair(t, b, outers) for t in tops for b in bottoms
                if _compatible(t, b)]
    if not can_anchor(anchor):
        return []
    if anchor.category in TOPS:
        return [score_pair(anchor, b, outers) for b in bottoms if _compatible(anchor, b)]
    if anchor.category in BOTTOMS:
        return [score_pair(t, anchor, outers) for t in tops if _compatible(t, anchor)]
    return [_with_outer(score_pair(t, b), anchor) for t in tops for b in bottoms
            if _compatible(t, b, anchor)]


def recommend(items: list[WardrobeItem], top_k: int = 5,
              anchor: WardrobeItem | None = None, gender: str | None = None) -> list[Outfit]:
    """Recommend at most ``top_k`` outfits from the wardrobe, best first.

    With ``anchor`` every outfit contains that garment (see step 6 above); a dress or
    a garment without a type or color gives ``[]``.
    """
    try:
        if gender is not None:
            if anchor is not None and anchor.gender not in (gender, "unisex"):
                return []
            items = [item for item in items if item.gender in (gender, "unisex")]
        candidates = _candidates(items, anchor)
        order = {i.id: n for n, i in enumerate(items)}
        order.setdefault(anchor.id if anchor else "", len(order))
        candidates.sort(key=lambda o: (-o.score, order[o.top.id], order[o.bottom.id]))
        chosen, used, skipped = [], {}, []
        for outfit in candidates:
            if len(chosen) >= top_k:
                break
            def overused(i: WardrobeItem) -> bool:
                return used.get(i.id, 0) >= MAX_REPEATS and (anchor is None
                                                            or i.id != anchor.id)
            if outfit.outer is not None and overused(outfit.outer):
                outfit = score_pair(outfit.top, outfit.bottom)     # same pair, no jacket
            if any(overused(i) for i in outfit.items):
                skipped.append(outfit)
                continue
            chosen.append(outfit)
            for i in outfit.items:
                used[i.id] = used.get(i.id, 0) + 1
        chosen += skipped[:top_k - len(chosen)]        # small wardrobe: repeats are fine
        chosen.sort(key=lambda o: -o.score)
        return chosen
    except Exception:
        log.exception("Outfit recommendation failed")
        return []
