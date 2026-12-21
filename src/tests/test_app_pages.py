"""Smoke tests: every screen runs headless without an exception."""

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import services  # noqa: E402  (the app's service layer, for the labels)

HOME = str(Path(__file__).resolve().parents[1] / "app" / "Home.py")
PAGES = ["views/home.py", "views/analyze.py", "views/wardrobe.py", "views/outfits.py",
         "views/lighting_lab.py"]


def state_items(app: AppTest) -> list:
    return app.session_state["wardrobe"].list()


def run(page: str | None = None, timeout: float = 120) -> AppTest:
    app = AppTest.from_file(HOME, default_timeout=timeout)
    app.run()
    if page:
        app.switch_page(page).run()
    assert not app.exception, [e.value for e in app.exception]
    return app


@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs(page):
    run(page)


def test_analyze_shows_the_empty_state_then_a_sample():
    app = run("views/analyze.py")
    assert any("Add a photo" in h.proto.body for h in app.get("html"))
    assert app.selectbox(key="sample-category-filter").value == "All categories"
    assert app.selectbox(key="sample-pattern-filter").value == "All patterns"
    app.button(key="sample-extra_3").click().run()
    assert not app.exception
    texts = " ".join(h.proto.body for h in app.get("html"))
    assert "White sheet" in texts and "Model coming soon" in texts
    add = next(b for b in app.button if b.label == "Add to wardrobe")
    add.click().run()
    assert not app.exception
    assert len(app.session_state["wardrobe"]) == 1


def test_sample_gallery_filters_by_category_and_pattern():
    app = run("views/analyze.py")
    app.selectbox(key="sample-category-filter").select("shirt").run()
    sample_keys = {button.key for button in app.button
                   if button.key and button.key.startswith("sample-")}
    assert sample_keys == {"sample-extra_3", "sample-extra_4"}
    app.selectbox(key="sample-pattern-filter").select("checked").run()
    sample_keys = {button.key for button in app.button
                   if button.key and button.key.startswith("sample-")}
    assert sample_keys == {"sample-extra_3", "sample-extra_4"}


def test_wardrobe_samples_get_their_true_labels_and_make_outfits():
    app = run("views/wardrobe.py")
    next(b for b in app.button if b.label == "Add our sample photos").click().run()
    assert not app.exception
    samples = {s.title: s for s in services.list_samples()}
    stored = state_items(app)
    assert len(stored) == len(samples)
    for item in stored:                   # the label, not the model's guess
        assert item.category == samples[item.name].category
        assert item.gender == samples[item.name].gender
        if samples[item.name].pattern:    # no pattern label (leopard): the model decides
            assert item.pattern == samples[item.name].pattern
    next(b for b in app.button if b.label == "Add our sample photos").click().run()
    assert len(state_items(app)) == len(samples)          # pressing twice adds nothing
    app.switch_page("views/outfits.py").run()
    assert not app.exception
    assert any("suggestion" in h.proto.body for h in app.get("html"))


def test_example_wardrobe_is_balanced_and_outfits_build_around_a_garment():
    examples = services.list_example_wardrobe()
    assert len(examples) == 23
    assert {gender: sum(e.gender == gender for e in examples)
            for gender in ("women", "men", "unisex")} == {"women": 10, "men": 8, "unisex": 5}
    for gender in ("women", "men"):
        garments = [e for e in examples if e.gender in (gender, "unisex")]
        assert any(e.category in ("t-shirt", "shirt", "sweater") for e in garments)
        assert any(e.category in ("pants", "shorts", "skirt") for e in garments)
    folder = services.EXAMPLE_WARDROBE_DIR
    entries = json.loads((folder / "items.json").read_text(encoding="utf-8"))
    assert {e["file"] for e in entries} == {p.name for p in folder.glob("*.jpg")}
    assert (folder / "CREDITS.md").exists()
    restored = [e for e in entries if e.get("source_type") == "original_dataset"]
    assert {e["key"] for e in restored} == {
        "product_29171", "product_13340", "product_22626", "product_15333",
        "product_14752", "product_12590", "product_31111", "product_13248",
        "product_9532", "product_13300"
    }
    assert all(e["labelled_by"] in ("dataset", "us (pattern)") and
               e["source_url"] == "https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small" and
               e["license"] == "Individual photo rights not independently verified"
               for e in restored)
    licensed = [e for e in entries if e.get("source_type") != "original_dataset"]
    assert len(licensed) == 13
    assert all(e["labelled_by"] == "manual" and e["photographer"] and
               e["license"] in ("Pexels License", "Unsplash License") and
               e["source_url"].startswith(("https://www.pexels.com/", "https://unsplash.com/"))
               for e in licensed)
    app = run("views/wardrobe.py")
    next(b for b in app.button if b.label == "Add our sample photos").click().run()
    next(b for b in app.button if b.label == "Add example wardrobe").click().run()
    assert not app.exception
    skirt = next(i for i in state_items(app) if i.category == "skirt")
    app.button(key=f"outfits-{skirt.id}").click().run()
    app.switch_page("views/outfits.py").run()
    assert not app.exception
    assert app.selectbox(key="outfit-anchor").value == skirt.id
    names = [h.proto.body for h in app.get("html") if "sm-caption" in h.proto.body]
    assert any(f"with {skirt.display_name}" in n for n in names)


def test_wardrobe_is_kept_after_restarting_the_app():
    app = run("views/analyze.py")
    app.button(key="sample-extra_3").click().run()
    next(b for b in app.button if b.label == "Add to wardrobe").click().run()
    restarted = run("views/wardrobe.py")                    # new session, same database
    assert not restarted.exception
    assert len(restarted.session_state["wardrobe"]) == 1


def test_grad_cam_section_runs_only_when_opened(monkeypatch):
    calls = []
    real = services.explain_bytes
    monkeypatch.setattr(services, "explain_bytes",
                        lambda *a: calls.append(1) or real(*a))
    app = run("views/analyze.py")
    app.button(key="sample-extra_3").click().run()
    assert not app.exception
    assert any(e.label == "Where the model looked" for e in app.expander)
    assert not calls
    app.session_state["gradcam-open"] = True
    app.run()
    assert not app.exception
    assert calls
    texts = " ".join(h.proto.body for h in app.get("html"))
    assert "heat maps need the trained" in texts      # no models in the tests
