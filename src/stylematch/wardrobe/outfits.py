"""Outfit recommendation: the interface the app uses.

Contract for the teammate who writes the outfit engine:

* ``recommend(items, top_k)`` gets the whole wardrobe and returns at most
  ``top_k`` outfits, best first. Return ``[]`` when no outfit is possible.
* ``Outfit.harmony`` is one of ``HARMONY_TYPES``; ``score`` is in [0, 1];
  ``explanation`` is one short, friendly sentence shown under the outfit,
  e.g. "Navy and beige are a calm neutral pairing."
* ``outer`` is optional (jacket, coat).
* It must not modify the items and must never raise.

Until the engine exists this returns no outfits.
"""

from __future__ import annotations

from dataclasses import dataclass

from stylematch.wardrobe.store import WardrobeItem

HARMONY_TYPES = ("complementary", "analogous", "neutral")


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


def recommend(items: list[WardrobeItem], top_k: int = 5) -> list[Outfit]:
    """Recommend outfits from the wardrobe. Returns ``[]`` until implemented."""
    return []
