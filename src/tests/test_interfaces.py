"""Tests for the interfaces shared with the classifier and outfit engine."""

from datetime import datetime, timedelta

import numpy as np

from stylematch.analysis.color import DominantColor
from stylematch.classification.predict import Prediction, predict
from stylematch.wardrobe.outfits import HARMONY_TYPES, Outfit, recommend
from stylematch.wardrobe.store import InMemoryStore, WardrobeItem, WardrobeStore, matches


def color(name, ratio=1.0):
    return DominantColor(bgr=(0, 0, 200), lab=(50.0, 60.0, 40.0), ratio=ratio, name=name)


def item(name="", colors=("red",), category=None, pattern=None, minutes=0):
    return WardrobeItem(thumbnail=b"png", colors=[color(c) for c in colors],
                        category=category, pattern=pattern, name=name,
                        created=datetime(2026, 1, 1) + timedelta(minutes=minutes))


def test_predict_returns_an_empty_prediction_and_never_raises():
    image = np.zeros((32, 32, 3), np.uint8)
    for mask in (None, np.zeros((32, 32), np.uint8)):
        result = predict(image, mask)
        assert isinstance(result, Prediction) and result.is_empty
    assert predict(None, None).is_empty                     # bad input: still no exception
    assert not Prediction(category="shirt", category_confidence=0.9).is_empty


def test_wardrobe_item_names_and_main_color():
    assert item(name="My tee").display_name == "My tee"
    unnamed = item(colors=("navy", "white"))
    assert unnamed.main_color.name == "navy"
    assert "navy" in unnamed.display_name.lower()
    assert WardrobeItem(thumbnail=b"", colors=[]).main_color is None
    assert item().id != item().id


def test_in_memory_store_add_list_remove():
    store = InMemoryStore()
    assert isinstance(store, WardrobeStore)
    old, new = item("Old", minutes=0), item("New", minutes=5)
    store.add(old)
    store.add(new)
    assert [i.name for i in store.list()] == ["New", "Old"]       # newest first
    store.remove(old.id)
    store.remove("missing")                                        # no error
    assert [i.name for i in store.list()] == ["New"] and len(store) == 1


def test_store_keeps_its_own_copy_of_the_colors():
    store, garment = InMemoryStore(), item(colors=("red",))
    store.add(garment)
    garment.colors.append(color("blue"))
    assert [c.name for c in store.list()[0].colors] == ["red"]


def test_filters_follow_the_shared_semantics():
    store = InMemoryStore()
    items = [item("Red tee", ("red", "white"), "t-shirt", "solid"),
             item("Navy jeans", ("navy",), "trousers", "solid"),
             item("Striped top", ("blue", "white"), "t-shirt", "striped")]
    for i in items:
        store.add(i)

    def names(**filters):
        return sorted(i.name for i in store.list(**filters))

    assert names(color="white") == ["Red tee", "Striped top"]
    assert names(category="t-shirt", pattern="solid") == ["Red tee"]
    assert names(query="NAVY") == ["Navy jeans"]
    assert names(query="tee white") == ["Red tee"]                  # every word must match
    assert names(color="green") == []
    assert matches(items[0]) is True


def test_recommend_stub_and_outfit_items():
    wardrobe = [item("A"), item("B")]
    assert recommend(wardrobe) == []
    outfit = Outfit(top=wardrobe[0], bottom=wardrobe[1], harmony=HARMONY_TYPES[0],
                    score=0.8, explanation="Fine.")
    assert outfit.items == wardrobe
    jacket = item("Jacket")
    assert Outfit(wardrobe[0], wardrobe[1], "neutral", 0.5, "", outer=jacket).items[0] is jacket
