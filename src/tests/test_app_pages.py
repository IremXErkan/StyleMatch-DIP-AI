"""Smoke tests: every screen runs headless without an exception."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

HOME = str(Path(__file__).resolve().parents[1] / "app" / "Home.py")
PAGES = ["views/home.py", "views/analyze.py", "views/wardrobe.py", "views/outfits.py",
         "views/lighting_lab.py"]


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


def test_wardrobe_samples_and_outfits_state():
    app = run("views/wardrobe.py")
    next(b for b in app.button if b.label == "Add our sample photos").click().run()
    assert not app.exception
    assert len(app.session_state["wardrobe"]) >= 4
    app.switch_page("views/outfits.py").run()
    assert not app.exception
    assert any("Garment types are needed" in h.proto.body for h in app.get("html"))


def test_wardrobe_is_kept_after_restarting_the_app():
    app = run("views/analyze.py")
    app.button(key="sample-extra_3").click().run()
    next(b for b in app.button if b.label == "Add to wardrobe").click().run()
    restarted = run("views/wardrobe.py")                    # new session, same database
    assert not restarted.exception
    assert len(restarted.session_state["wardrobe"]) == 1
