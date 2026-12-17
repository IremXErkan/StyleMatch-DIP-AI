"""Tests for the SQLite wardrobe: same behaviour as InMemoryStore, and it persists."""

from datetime import datetime, timedelta

from stylematch.analysis.color import DominantColor
from stylematch.wardrobe.sqlite_store import SQLiteStore, db_path
from stylematch.wardrobe.store import InMemoryStore, WardrobeItem, WardrobeStore


def color(name, ratio=1.0):
    return DominantColor(bgr=(0, 0, 200), lab=(50.0, 60.0, 40.0), ratio=ratio, name=name)


def item(name="", colors=("red",), category=None, pattern=None, minutes=0):
    return WardrobeItem(thumbnail=b"\x89PNG fake", colors=[color(c) for c in colors],
                        category=category, pattern=pattern, name=name,
                        created=datetime(2026, 1, 1) + timedelta(minutes=minutes))


def test_add_list_remove_and_kept_after_reopening(tmp_path):
    path = tmp_path / "w.db"
    store = SQLiteStore(path)
    assert isinstance(store, WardrobeStore) and len(store) == 0
    old, new = item("Old", minutes=0), item("New", ("navy", "white"), "pants", "solid", 5)
    store.add(old)
    store.add(new)
    store.remove("missing")                                       # no error
    reopened = SQLiteStore(path)                                  # like restarting the app
    assert [i.name for i in reopened.list()] == ["New", "Old"]   # newest first
    got = reopened.list()[0]
    assert got == new                                             # every field round-trips
    reopened.remove(old.id)
    assert len(SQLiteStore(path)) == 1


def test_filters_match_the_in_memory_store(tmp_path):
    items = [item("Red tee", ("red", "white"), "t-shirt", "solid", 1),
             item("Navy jeans", ("navy",), "pants", "solid", 2),
             item("Striped top", ("blue", "white"), "t-shirt", "striped", 3)]
    sql, mem = SQLiteStore(tmp_path / "w.db"), InMemoryStore()
    for i in items:
        sql.add(i)
        mem.add(i)
    for filters in ({}, {"color": "white"}, {"category": "t-shirt", "pattern": "solid"},
                    {"query": "NAVY"}, {"query": "tee white"}, {"color": "green"}):
        assert [i.id for i in sql.list(**filters)] == [i.id for i in mem.list(**filters)]


def test_store_keeps_its_own_copy(tmp_path):
    store, garment = SQLiteStore(tmp_path / "w.db"), item(colors=("red",))
    store.add(garment)
    garment.colors.append(color("blue"))
    assert [c.name for c in store.list()[0].colors] == ["red"]


def test_tests_never_touch_the_real_database():
    assert "wardrobe.db" in str(db_path()) and "data" not in db_path().parts[-2:-1]
