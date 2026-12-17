"""Tests for the outfit engine (color harmony + rules)."""

import cv2
import numpy as np

from stylematch.analysis.color import DominantColor, name_color
from stylematch.wardrobe import outfits as O
from stylematch.wardrobe.store import WardrobeItem


def color(bgr):
    lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    cielab = (lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128)
    return DominantColor(bgr=tuple(bgr), lab=cielab, ratio=1.0, name=name_color(tuple(bgr)))


BLUE, ORANGE, RED, GREEN = (200, 60, 30), (30, 130, 240), (40, 40, 200), (60, 180, 60)
TEAL, BLACK, WHITE, BEIGE = (180, 140, 40), (20, 20, 20), (245, 245, 245), (170, 200, 225)


def item(name, bgr, category, pattern="solid"):
    return WardrobeItem(thumbnail=b"png", colors=[color(bgr)], category=category,
                        pattern=pattern, name=name)


def test_harmony_types():
    assert O.color_harmony(color(BLUE), color(BLACK))[0] == "neutral"
    assert O.color_harmony(color(WHITE), color(BEIGE)) == ("neutral", 0.8)
    harmony, score = O.color_harmony(color(BLUE), color(TEAL))
    assert harmony == "analogous" and score > 0.7
    harmony, score = O.color_harmony(color(BLUE), color(ORANGE))
    assert harmony == "complementary" and score > 0.7
    assert O.color_harmony(color(RED), color(GREEN))[1] == O.CLASH_SCORE


def test_recommend_pairs_tops_with_bottoms_best_first():
    wardrobe = [item("Blue tee", BLUE, "t-shirt"), item("Black jeans", BLACK, "pants"),
                item("Green skirt", GREEN, "skirt"), item("Red shirt", RED, "shirt"),
                item("Red dress", RED, "dress"), item("Mystery", WHITE, None)]
    result = O.recommend(wardrobe, top_k=10)
    assert len(result) == 4                             # 2 tops x 2 bottoms, no dress
    assert all(o.top.category in O.TOPS and o.bottom.category in O.BOTTOMS for o in result)
    assert [o.score for o in result] == sorted((o.score for o in result), reverse=True)
    assert result[-1].top.name == "Red shirt" and result[-1].bottom.name == "Green skirt"
    for o in result:
        assert o.harmony in O.HARMONY_TYPES and 0 <= o.score <= 1
        assert o.explanation.endswith(".") and len(o.explanation) < 160
    assert len(O.recommend(wardrobe, top_k=2)) == 2


def test_two_patterns_and_season_rules_lower_the_score():
    solid = O.score_pair(item("t", BLUE, "t-shirt"), item("b", BLACK, "pants", "solid"))
    busy = O.score_pair(item("t", BLUE, "t-shirt", "striped"), item("b", BLACK, "pants", "floral"))
    assert busy.score < solid.score and "two patterns" in busy.explanation
    winter = O.score_pair(item("t", BLUE, "sweater"), item("b", BLACK, "shorts"))
    assert winter.score < solid.score


def test_jacket_added_when_it_goes_with_both():
    top, bottom = item("Blue tee", BLUE, "t-shirt"), item("White pants", WHITE, "pants")
    outfit = O.recommend([top, bottom, item("Black jacket", BLACK, "jacket")])[0]
    assert outfit.outer is not None and outfit.items[0].name == "Black jacket"
    assert "jacket" in outfit.explanation
    clash = O.recommend([top, bottom, item("Orange-ish red jacket", RED, "jacket"),
                         item("Green jacket", GREEN, "jacket")])[0]
    assert clash.outer is None or O.is_neutral(clash.outer.main_color) is False


def test_variety_and_never_raises():
    tops = [item(f"Tee {i}", BLACK, "t-shirt") for i in range(5)]
    wardrobe = tops + [item("Jeans", BLUE, "pants"), item("Skirt", BEIGE, "skirt")]
    result = O.recommend(wardrobe, top_k=4)
    assert len(result) == 4
    assert sum(o.bottom.name == "Jeans" for o in result) <= 3
    assert O.recommend([]) == []
    assert O.recommend([item("x", BLUE, "t-shirt")]) == []
    broken = item("broken", BLUE, "pants")
    broken.colors = [None]
    assert O.recommend([item("t", BLUE, "t-shirt"), broken]) == []


def test_recommend_does_not_modify_items():
    wardrobe = [item("Blue tee", BLUE, "t-shirt"), item("Black jeans", BLACK, "pants")]
    before = [(i.name, i.category, i.pattern, list(i.colors)) for i in wardrobe]
    O.recommend(wardrobe)
    assert [(i.name, i.category, i.pattern, list(i.colors)) for i in wardrobe] == before
