"""Test the offline explorer on desktop and mobile, including the CE replay."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    url = (Path(__file__).resolve().parents[1] / "explorer.html").as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"), args=["--disable-gpu"])
        for width in (1310, 390):
            page = browser.new_page(viewport={"width": width, "height": 920}, offline=True)
            errors = []
            page.on("pageerror", lambda e, sink=errors: sink.append(str(e)))
            page.set_default_timeout(30000)
            page.set_default_navigation_timeout(180000)
            page.goto(url, wait_until="domcontentloaded")
            assert "81,57%" in page.locator("#detail").inner_text()
            page.locator("#metric").select_option("ce")
            page.get_by_role("button", name="C429").click()
            assert "83,50%" in page.locator("#detail").inner_text()
            page.locator("#slider").press("ArrowRight")
            assert "C430" in page.locator("#detail").inner_text()
            page.get_by_role("button", name="Откаты").click()
            assert "11 из 49" in page.locator("#replay").inner_text()
            page.locator("#ce").press("ArrowRight")
            page.locator("#ce").press("ArrowRight")
            assert "12 из 49" in page.locator("#replay").inner_text()
            assert "22 неполных" in page.locator("#replay").inner_text()
            page.get_by_role("button", name="Слои").click()
            assert page.locator("#layer option").count() == 218
            page.get_by_role("button", name="Самая редкая").click()
            assert "0,76%" in page.locator("#detail").inner_text()
            page.locator("#chart").click(position={"x": 60, "y": 54})
            for view in range(3):
                page.locator("nav button").nth(view).click()
                assert page.evaluate("document.body.scrollWidth <= innerWidth"), (width, view)
                assert page.locator("svg circle").count() >= 3
            if os.environ.get("PREVIEWS"):
                page.screenshot(path=Path(os.environ["PREVIEWS"]) / f"explorer-{width}.png", full_page=True)
            assert not errors, errors
            page.close()
            print(f"Explorer passed at {width}px")
        browser.close()


if __name__ == "__main__":
    main()
