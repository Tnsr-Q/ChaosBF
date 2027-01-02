"""Browser smoke checks for the standalone #53 report."""
import argparse
import json
from pathlib import Path
import re

from playwright.sync_api import expect, sync_playwright


def check(browser, path, options):
    context = browser.new_context(**options)
    errors, external = [], []

    def block(route):
        external.append(route.request.url)
        route.abort()

    context.route(re.compile("^https?://"), block)
    page = context.new_page()
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.resolve().as_uri())
    data = json.loads(page.locator("#data").text_content())
    rows = [r for r in data["records"] if r["trials"]]
    expect(page.locator(".strip button")).to_have_count(len(rows))
    if rows:
        for version in ("v1", "v2"):
            page.locator("#" + version).click()
            positive = sum(r["search"]["scores"][version]["winner"]["mean"] > 0 for r in rows)
            expect(page.locator("#overall")).to_have_text(f"{positive} / {len(rows)}")
            for i in (0, len(rows) - 1):
                page.locator(".strip button").nth(i).click()
                expect(page.locator("#pick")).to_have_value(str(i))
                trial = rows[i]["trials"][0]
                page.locator("#previous").click()
                expect(page.locator("#trial")).to_contain_text(f"Discovery seed {trial['seed']}")
                for j, role in enumerate(("parent", "child")):
                    encoded = trial["observed"][role]["buffer"]
                    text = page.locator(".side details code").nth(j).text_content().replace(" ", "")
                    assert text == (encoded or "Emptybuffer")
                page.locator("#next").click()
                expect(page.locator("#seed")).to_have_value("1")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert not errors, errors
    assert not external, external
    context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    with sync_playwright() as pw:
        for engine, profile in ((pw.chromium, {"viewport": {"width": 1440, "height": 1000}}),
                                (pw.webkit, pw.devices["iPhone 13"])):
            browser = engine.launch()
            check(browser, args.html, profile)
            browser.close()
