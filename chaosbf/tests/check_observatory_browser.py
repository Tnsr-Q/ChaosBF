#!/usr/bin/env python3
"""Interactive offline checks in desktop Chromium or WebKit with an iPhone profile."""

import argparse
import json
import os
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check_browser(playwright, engine, html, reference, secondary, output):
    mobile = engine == "webkit"
    browser_type = getattr(playwright, engine)
    executable = os.environ.get("OBSERVATORY_CHROMIUM") if not mobile else None
    launch = {"executable_path": executable} if executable else {}
    browser = browser_type.launch(**launch)
    profile = playwright.devices["iPhone 13"] if mobile else {"viewport": {"width": 1440, "height": 1050}}
    # WebKit's offline emulation can reject file:// navigation itself.
    # Block network destinations without interfering with local documents.
    context = browser.new_context(**profile, offline=not mobile, accept_downloads=True,
                                  reduced_motion="reduce")
    context.route(re.compile(r"^https?://"), lambda route: route.abort("internetdisconnected"))
    page = context.new_page()
    errors, remote_requests = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: remote_requests.append(request.url)
            if request.url.startswith(("https://", "http://")) else None)
    recording = json.loads(reference.read_text(encoding="utf-8"))
    events = recording["archive"]["evaluations"]
    alternate = json.loads(secondary.read_text(encoding="utf-8"))
    last = len(events) - 1

    def activate(name, **kwargs):
        button = page.locator("#" + name)
        if mobile:
            button.tap(**kwargs)
        else:
            button.click(**kwargs)

    def selected(id):
        expect(page.locator("#event-heading")).to_contain_text(f"#{id} ·")

    def cursor():
        return int(page.locator("#timeline").input_value())

    page.goto(html.resolve().as_uri())
    expect(page.locator("#total")).to_have_text(f"{len(events):,}")
    expect(page.locator("#notice")).to_be_hidden()
    expect(page.locator("#play")).to_have_text("Play")
    assert page.evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches")
    assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
    assert cursor() == len(events)
    selected(last)
    page.screenshot(path=output / f"{engine}-lineage.png", full_page=True)

    activate("first")
    assert cursor() == 1
    selected(0)
    expect(page.locator("#parent")).to_be_disabled()
    expect(page.locator("#source")).to_have_text(events[0]["genome"])

    # Actual canvas selection at the recorded founder location.
    activate("last")
    page.locator("#plot").scroll_into_view_if_needed()
    page.wait_for_function("points.length > 1 && points[0]")
    x, y = page.evaluate("points[0]")
    activate("plot", position={"x": x, "y": y})
    selected(0)
    assert cursor() == len(events)

    activate("previous")
    activate("last")
    parent = events[last]["parent_id"]
    while parent is not None:
        activate("parent")
        selected(parent)
        parent = events[parent]["parent_id"]
    expect(page.locator("#parent")).to_be_disabled()
    activate("best")
    best = max(range(len(events)), key=lambda id: events[id]["fitness"])
    selected(best)
    vm = recording["observations"][best]["vm"]
    tape = dict(vm["tape"])
    start = vm["pointer"] // 32 * 32
    expected_bytes = [f"{tape.get(address, 0):02X}"
                      for address in range(start, min(vm["tape_size"], start + 32))]
    expect(page.locator(".byte")).to_have_text(expected_bytes)
    pointer_byte = tape.get(vm["pointer"], 0)
    expect(page.locator(".byte.pointer")).to_have_text(f"{pointer_byte:02X}")
    activate("tape-next" if (vm["pointer"] // 32 + 1) * 32 < vm["tape_size"] else "tape-prev")
    activate("tape-pointer")
    expect(page.locator(".byte.pointer")).to_have_text(f"{pointer_byte:02X}")

    activate("fitness-view")
    expect(page.locator("#fitness-view")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#plot-title")).to_have_text("Fitness by evaluation")
    activate("zoom-in")
    page.wait_for_function("scale > 1")
    if not mobile:
        box = page.locator("#plot").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 35, y + 22, steps=8)
        page.mouse.up()
        page.wait_for_function("panX !== 0 && panY !== 0")
    activate("reset")
    page.wait_for_function("scale === 1 && panX === 0 && panY === 0")

    filter_button = page.locator("[data-family='0']")
    filter_button.tap() if mobile else filter_button.click()
    expect(filter_button).to_have_attribute("aria-pressed", "false")
    page.wait_for_function("!points[0]")
    filter_button.tap() if mobile else filter_button.click()
    page.wait_for_function("!!points[0]")

    activate("first")
    page.locator("#timeline").focus()
    page.keyboard.press("End")
    assert cursor() == len(events)
    page.locator("#plot").focus()
    page.keyboard.press("ArrowLeft")
    assert cursor() == len(events) - 1
    activate("first")
    activate("play")
    expect(page.locator("#play")).to_have_text("Pause")
    page.wait_for_function("Number(document.querySelector('#timeline').value) > 1")
    activate("play")
    expect(page.locator("#play")).to_have_text("Play")
    paused = cursor()
    page.wait_for_timeout(150)
    assert cursor() == paused

    activate("last")
    activate("best")
    page.screenshot(path=output / f"{engine}-fitness.png", full_page=True)
    with page.expect_download() as result:
        activate("download")
    downloaded = output / f"{engine}-download.json"
    result.value.save_as(downloaded)
    assert json.loads(downloaded.read_text(encoding="utf-8")) == recording

    page.locator("#open").set_input_files(secondary)
    expect(page.locator("#total")).to_have_text(f"{len(alternate['observations']):,}")
    expect(page.locator("#notice")).to_contain_text("Opened")
    assert cursor() == len(alternate["observations"])
    page.locator("#open").set_input_files(downloaded)
    expect(page.locator("#total")).to_have_text(f"{len(events):,}")
    page.locator("#open").set_input_files({
        "name": "invalid.json", "mimeType": "application/json", "buffer": b'{"schema_version":55}'
    })
    expect(page.locator("#notice")).to_contain_text("Could not open")
    expect(page.locator("#total")).to_have_text(f"{len(events):,}")
    assert not errors, errors
    assert not remote_requests, remote_requests
    result = {"engine": engine, "version": browser.version, "profile": "iPhone 13 emulation" if mobile else "desktop",
              "local_file": True, "network_blocked": True, "reduced_motion": True, "evaluations": len(events), "status": "passed"}
    context.close()
    browser.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", choices=("chromium", "webkit"), required=True)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--secondary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        result = check_browser(playwright, args.browser, args.html, args.recording, args.secondary, args.output)
    report = json.dumps(result, indent=2) + "\n"
    (args.output / f"{args.browser}-report.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
