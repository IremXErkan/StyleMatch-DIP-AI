"""Gender filters, database migration and outfit compatibility."""

import sqlite3

import pytest

from stylematch.analysis.color import DominantColor
from stylematch.wardrobe.outfits import recommend
from stylematch.wardrobe.sqlite_store import SQLiteStore
from stylematch.wardrobe.store import InMemoryStore, WardrobeItem, matches


def garment(category, gender):
    color = DominantColor(bgr=(100, 100, 100), lab=(42., 0., 0.),
                          ratio=1., name="gray")
    return WardrobeItem(thumbnail=b"png", colors=[color], category=category,
                        pattern="solid", gender=gender)


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_gender_round_trip_and_filters(tmp_path, kind):
    store = InMemoryStore() if kind == "memory" else SQLiteStore(tmp_path / "w.db")
    pieces = [garment("shirt", g) for g in ("women", "men", "unisex")]
    for piece in pieces:
        store.add(piece)
    if kind == "sqlite":
        store = SQLiteStore(tmp_path / "w.db")
    assert {i.gender for i in store.list()} == {"women", "men", "unisex"}
    assert {i.gender for i in store.list(gender="women")} == {"women", "unisex"}
    assert {i.gender for i in store.list(gender="men")} == {"men", "unisex"}
    assert matches(pieces[2], gender="men")
    assert not matches(pieces[0], gender="men")


def test_existing_database_migration(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE items (id TEXT PRIMARY KEY, name TEXT NOT NULL, "
                    "category TEXT, pattern TEXT, colors_json TEXT NOT NULL, "
                    "thumbnail BLOB NOT NULL, created TEXT NOT NULL)")
        con.execute("INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("old", "Old shirt", "shirt", "solid", "[]",
                     b"png", "2026-01-01T00:00:00"))
    store = SQLiteStore(path)
    assert store.list()[0].id == "old"
    assert store.list()[0].name == "Old shirt"
    assert store.list()[0].gender == "unisex"
    new = garment("pants", "women")
    store.add(new)
    assert len(SQLiteStore(path)) == 2
    assert any(i == new for i in SQLiteStore(path).list())


@pytest.mark.parametrize("gender", [None, "women", "men"])
def test_outfits_never_mix_gender_including_anchors_and_jackets(gender):
    wardrobe = [garment(role, g) for role in ("shirt", "pants", "jacket")
                for g in ("women", "men", "unisex")]
    for anchor in [None, *wardrobe]:
        outfits = recommend(wardrobe, top_k=30, anchor=anchor, gender=gender)
        if anchor and gender and anchor.gender not in (gender, "unisex"):
            assert not outfits
            continue
        assert outfits
        for outfit in outfits:
            genders = {i.gender for i in outfit.items}
            assert not ({"men", "women"} <= genders)
            if gender:
                assert genders <= {gender, "unisex"}
            if anchor:
                assert anchor.id in {i.id for i in outfit.items}


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_clear_wardrobe(tmp_path, kind):
    store = InMemoryStore() if kind == "memory" else SQLiteStore(tmp_path / "w.db")
    for gender in ("men", "women", "unisex"):
        store.add(garment("shirt", gender))
    store.clear()
    assert len(store) == 0
    assert store.list() == []
    store.clear()
    if kind == "sqlite":
        store = SQLiteStore(tmp_path / "w.db")
        assert store.list() == []
    store.add(garment("pants", "men"))
    assert len(store) == 1
