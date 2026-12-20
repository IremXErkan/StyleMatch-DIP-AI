"""Headless screenshots of the Streamlit app, to check the layout at projector sizes.

Starts ``streamlit run src/app/Home.py`` on a free port, opens every screen at
each viewport size and saves viewport and full-page PNGs. Also reports
Streamlit exception boxes, browser console errors and horizontal overflow.

Usage (from the repository root, needs requirements-dev.txt):
    python tools/screenshots.py                     # all screens, 1280x720 and 1920x1080
    python tools/screenshots.py --out .screenshots --only analyze_sample
    python tools/screenshots.py --dark              # the dark theme
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIEWPORTS = {"1280x720": (1280, 720), "1920x1080": (1920, 1080)}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_idle(page: Page, timeout: float = 60.0) -> None:
    """Wait until Streamlit has finished running the script."""
    page.wait_for_selector('[data-testid="stApp"]', timeout=timeout * 1000)
    time.sleep(0.5)
    page.wait_for_function(
        """() => {
            const app = document.querySelector('[data-testid="stApp"]');
            return app && app.getAttribute('data-test-script-state') === 'notRunning';
        }""", timeout=timeout * 1000)
    page.mouse.move(0, 0)                             # no hover tooltips in the shot
    time.sleep(0.8)                                   # let images and fonts settle


def click(page: Page, name: str) -> None:
    page.get_by_role("button", name=name, exact=True).first.click()
    wait_idle(page)


# Each scenario: name -> (url path, list of actions). Run the scenarios in this order:
# the wardrobe filled by "wardrobe_filled" is used by "outfits" and "outfits_around".
# Use a throw-away database: STYLEMATCH_DB=/tmp/shots.db python tools/screenshots.py
SCENARIOS = {
    "home": ("", []),
    "analyze_empty": ("analyze", []),
    "analyze_sample": ("analyze", [("click", "Burgundy checked shirt")]),
    "analyze_no_sheet": ("analyze", [("click", "Navy sweater, no sheet")]),
    "wardrobe_empty": ("wardrobe", []),
    "wardrobe_filled": ("wardrobe", [("click", "Add our sample photos"),
                                     ("click", "Add photos"),
                                     ("click", "Add example wardrobe")]),
    "outfits": ("outfits", []),
    "outfits_around": ("wardrobe", [("first_key", "outfits-")]),
    "lighting_lab": ("lighting-lab", []),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=".screenshots")
    parser.add_argument("--only", nargs="*", help="scenario names")
    parser.add_argument("--sizes", nargs="*", default=list(VIEWPORTS))
    parser.add_argument("--dark", action="store_true",
                        help="browser in dark mode, so the app opens in its dark theme")
    args = parser.parse_args()
    out = ROOT / args.out
    suffix = "_dark" if args.dark else ""
    out.mkdir(parents=True, exist_ok=True)

    port = free_port()
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "src/app/Home.py", "--server.headless",
         "true", "--server.port", str(port), "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    problems = []
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{base}/_stcore/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            for size in args.sizes:
                width, height = VIEWPORTS[size]
                for name, (path, actions) in SCENARIOS.items():
                    if args.only and name not in args.only:
                        continue
                    page = browser.new_page(viewport={"width": width, "height": height},
                                            color_scheme="dark" if args.dark else "light")
                    errors = []
                    page.on("console", lambda m: errors.append(m.text)
                            if m.type == "error" and "status of 404" not in m.text else None)
                    # Streamlit probes <page>/_stcore/health and host-config before falling
                    # back to the root when a page is opened at a sub-URL: harmless.
                    page.on("response", lambda r: errors.append(f"HTTP {r.status} {r.url}")
                            if r.status >= 400 and "/_stcore/" not in r.url else None)
                    page.goto(f"{base}/{path}")
                    wait_idle(page)
                    for action, target in actions:
                        if action == "click":
                            click(page, target)
                        elif action == "first_key":     # e.g. a card's icon button
                            page.locator(f'[class*="st-key-{target}"] button').first.click()
                            wait_idle(page)
                    page.screenshot(path=out / f"{name}_{size}{suffix}.png")
                    # Streamlit scrolls inside its main section, not the document, so a
                    # "full page" shot needs a viewport as tall as that section.
                    tall = page.evaluate(
                        "Math.max(...[...document.querySelectorAll("
                        "'[data-testid=\"stMain\"], [data-testid=\"stAppViewContainer\"]')]"
                        ".map(e => e.scrollHeight))")
                    page.set_viewport_size({"width": width, "height": max(height, tall)})
                    time.sleep(0.8)
                    page.screenshot(path=out / f"{name}_{size}{suffix}_full.png")
                    page.set_viewport_size({"width": width, "height": height})
                    exceptions = page.locator('[data-testid="stException"]').count()
                    overflow = page.evaluate(
                        "document.documentElement.scrollWidth > "
                        "document.documentElement.clientWidth + 1")
                    if exceptions or overflow or errors:
                        problems.append(f"{name} {size}: exceptions={exceptions} "
                                        f"overflow={overflow} console={errors[:3]}")
                    print(f"saved {name}_{size}")
                    page.close()
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
    print("\n".join(problems) if problems else "No exceptions, console errors or overflow.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
