"""SQLite wardrobe: the items survive closing the app.

``SQLiteStore(path)`` implements the ``WardrobeStore`` protocol of
``stylematch.wardrobe.store`` with the same filter semantics as
``InMemoryStore`` (it uses the shared ``matches`` function). One table:

    items(id TEXT PRIMARY KEY, name, category, pattern, colors_json,
          thumbnail BLOB, created TEXT, gender TEXT)

``colors_json`` is the list of dominant colors (bgr, lab, ratio, name) as JSON.
A connection is opened per call, so the store is safe to use from Streamlit's
threads. The app's database is ``data/wardrobe.db`` (not in git); set
``STYLEMATCH_DB`` to use another file.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from stylematch.analysis.color import DominantColor
from stylematch.wardrobe.store import WardrobeItem, matches

DEFAULT_DB = Path(__file__).resolve().parents[3] / "data" / "wardrobe.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL DEFAULT '',
    category    TEXT,
    pattern     TEXT,
    colors_json TEXT NOT NULL,
    thumbnail   BLOB NOT NULL,
    created     TEXT NOT NULL,
    gender      TEXT NOT NULL DEFAULT 'unisex'
)
"""


def db_path() -> Path:
    return Path(os.environ.get("STYLEMATCH_DB", DEFAULT_DB))


def _colors_to_json(colors: list[DominantColor]) -> str:
    return json.dumps([{"bgr": list(c.bgr), "lab": list(c.lab), "ratio": c.ratio,
                        "name": c.name} for c in colors])


def _colors_from_json(text: str) -> list[DominantColor]:
    return [DominantColor(bgr=tuple(int(v) for v in c["bgr"]),
                          lab=tuple(float(v) for v in c["lab"]),
                          ratio=float(c["ratio"]), name=c["name"]) for c in json.loads(text)]


class SQLiteStore:
    """Wardrobe kept in an SQLite file."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            con.execute(_SCHEMA)
            columns = {row[1] for row in con.execute("PRAGMA table_info(items)")}
            if "gender" not in columns:
                con.execute("ALTER TABLE items ADD COLUMN gender TEXT NOT NULL DEFAULT 'unisex'")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, item: WardrobeItem) -> str:
        with closing(self._connect()) as con, con:
            con.execute(
                "INSERT OR REPLACE INTO items (id, name, category, pattern, colors_json, "
                "thumbnail, created, gender) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (item.id, item.name, item.category, item.pattern,
                 _colors_to_json(item.colors), sqlite3.Binary(item.thumbnail),
                 item.created.isoformat(), item.gender))
        return item.id

    def _all(self) -> list[WardrobeItem]:
        with closing(self._connect()) as con:
            rows = con.execute("SELECT id, name, category, pattern, colors_json, "
                               "thumbnail, created, gender FROM items").fetchall()
        return [WardrobeItem(thumbnail=bytes(thumb), colors=_colors_from_json(colors),
                             category=category, pattern=pattern, name=name, id=item_id,
                             created=datetime.fromisoformat(created), gender=gender)
                for item_id, name, category, pattern, colors, thumb, created, gender in rows]

    def list(self, **filters) -> list[WardrobeItem]:
        items = [i for i in self._all() if matches(i, **filters)]
        return sorted(items, key=lambda i: i.created, reverse=True)

    def remove(self, item_id: str) -> None:
        with closing(self._connect()) as con, con:
            con.execute("DELETE FROM items WHERE id = ?", (item_id,))

    def clear(self) -> None:
        with closing(self._connect()) as con, con:
            con.execute("DELETE FROM items")

    def __len__(self) -> int:
        with closing(self._connect()) as con:
            return con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
