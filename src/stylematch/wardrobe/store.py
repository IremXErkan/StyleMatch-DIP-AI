"""Wardrobe storage: the interface the app uses.

Contract for the teammate who writes the SQLite store:

* Implement the ``WardrobeStore`` protocol (``add``, ``list``, ``remove``, ``clear``).
* ``add`` stores a copy of the item and returns its id (use ``item.id``).
* ``list(**filters)`` supports the keyword filters ``category``, ``pattern``,
  ``color`` (a color name such as ``"navy"``, matched against all dominant
  colors), ``gender`` (selected gender plus unisex), and ``query`` (case-insensitive
  text search over name, category, pattern and color names). ``None`` means "no filter". Newest items first.
* ``remove`` of an unknown id does nothing.

``InMemoryStore`` is the reference implementation. The app uses
``stylematch.wardrobe.sqlite_store.SQLiteStore`` so the wardrobe is kept between runs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Protocol, runtime_checkable

from stylematch.analysis.color import DominantColor


def new_item_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class WardrobeItem:
    thumbnail: bytes                       # PNG bytes, garment on white, max ~256 px
    colors: list[DominantColor]            # dominant colors, largest first
    category: str | None = None            # None until the classifier exists
    pattern: str | None = None
    name: str = ""                         # optional display name
    id: str = field(default_factory=new_item_id)
    created: datetime = field(default_factory=datetime.now)
    gender: str = "unisex"

    @property
    def main_color(self) -> DominantColor | None:
        return self.colors[0] if self.colors else None

    @property
    def display_name(self) -> str:
        if self.name:
            return self.name
        color = self.main_color.name if self.main_color else ""
        return f"{color} {self.category or 'garment'}".strip().capitalize()


@runtime_checkable
class WardrobeStore(Protocol):
    def add(self, item: WardrobeItem) -> str: ...
    def list(self, **filters) -> list[WardrobeItem]: ...
    def remove(self, item_id: str) -> None: ...
    def clear(self) -> None: ...


def matches(item: WardrobeItem, category: str | None = None, pattern: str | None = None,
            color: str | None = None, query: str | None = None,
            gender: str | None = None) -> bool:
    """The filter semantics every store implementation should follow."""
    if gender is not None and item.gender not in (gender, "unisex"):
        return False
    color_names = {c.name for c in item.colors}
    if category is not None and item.category != category:
        return False
    if pattern is not None and item.pattern != pattern:
        return False
    if color is not None and color not in color_names:
        return False
    if query:
        text = " ".join([item.display_name, item.category or "", item.pattern or "",
                         *color_names]).lower()
        if not all(word in text for word in query.lower().split()):
            return False
    return True


class InMemoryStore:
    """Session-only wardrobe (reference implementation; the app uses SQLiteStore)."""

    def __init__(self) -> None:
        self._items: dict[str, WardrobeItem] = {}

    def add(self, item: WardrobeItem) -> str:
        self._items[item.id] = replace(item, colors=list(item.colors))
        return item.id

    def list(self, **filters) -> list[WardrobeItem]:
        items = [i for i in self._items.values() if matches(i, **filters)]
        return sorted(items, key=lambda i: i.created, reverse=True)

    def remove(self, item_id: str) -> None:
        self._items.pop(item_id, None)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
