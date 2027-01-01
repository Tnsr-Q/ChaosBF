#!/usr/bin/env python3
"""Interactive offline checks in desktop Chromium or WebKit with an iPhone profile."""

import argparse
from copy import deepcopy
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from playwright.sync_api import expect, sync_playwright


def check_replay(page, engine, activate, experiment, alternate, output):
    """Exercise the UI against the on-disk VM records, including unequal terminal ticks."""
    data = json.loads(experiment.read_text(encoding="utf-8"))
    other = json.loads(alternate.read_text(encoding="utf-8"))
    discovery, fresh, summary = data["discovery"], data["pairs"], data["summary"]
    edge = data["edge"]
    assert (edge["parent_id"], edge["child_id"]) == (539, 662)
    seed = page.locator("#pair-seed")
    tick = page.locator("#tick")
    upload = page.locator("#open")
    expect(page.locator("#edge")).to_have_value("662")
    expect(page.locator("#parent-code del")).to_have_text("+")
    expect(page.locator("#child-code mark")).to_have_text("?")
    expect(page.locator("#edits")).to_contain_text("Opcode 14")
    for role in ("parent", "child"):
        expect(page.locator(f"#{role}-code")).to_have_text(edge[role + "_genome"])
        expect(page.locator(f"#{role}-score")).to_have_text(f'{discovery[role]["fitness"]:.3f}')
    expect(page.locator("#prediction")).to_be_visible()
    expect(page.locator("#evidence")).to_be_hidden()
    expect(page.locator("#pair-play")).to_have_text("Play")
    assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
    page.screenshot(path=output / f"{engine}-prediction.png", full_page=True)

    page.locator('[data-choice="wins"]').press("Enter")
    activate("reveal")
    expect(page.locator("#verdict")).to_contain_text("predicted more wins")
    for field in ("wins", "ties", "losses"):
        expect(page.locator("#" + field)).to_have_text(str(summary[field]))
    for field in ("mean", "median"):
        assert abs(float(page.locator("#" + field).inner_text()) - summary[field + "_delta"]) < 0.00001
    low, high = summary["mean_delta_interval"]
    expect(page.locator("#interval")).to_have_text(f"[{low:+.5f}, {high:+.5f}]")
    assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
    page.screenshot(path=output / f"{engine}-evidence.png", full_page=True)

    # Use real range keys for the endpoints and check the earlier halt between samples.
    tick.press("Home")
    expect(tick).to_have_value("0")
    expect(page.locator("#child-value")).to_have_text("0.000")
    tick.press("ArrowRight")
    expect(tick).to_have_value("1")
    expect(page.locator("#child-time")).to_have_text("Tick 0")
    tick.press("End")
    assert discovery["child"]["ticks"] < discovery["parent"]["ticks"]
    expect(tick).to_have_value(str(discovery["parent"]["ticks"]))
    tick.fill(str(discovery["child"]["ticks"] + 1))
    expect(page.locator("#child-time")).to_have_text(f'Halted at {discovery["child"]["ticks"]}')
    expect(page.locator("#parent-time")).to_have_text("Tick 240")
    tick.press("Home")
    activate("pair-play")
    expect(page.locator("#pair-play")).to_have_text("Pause")
    page.wait_for_function("Number(document.querySelector('#tick').value) > 1")
    activate("pair-play")
    expect(page.locator("#pair-play")).to_have_text("Play")
    frozen = tick.input_value()
    page.wait_for_timeout(120)
    assert tick.input_value() == frozen

    # Drive each outcome button and every seed option. Batch the DOM reads for
    # all three metrics to avoid hundreds of round trips through Playwright.
    outcomes = page.locator("#outcomes button")
    expect(outcomes).to_have_count(len(fresh))
    if engine == "webkit":
        outcomes.first.tap()
    else:
        outcomes.first.press("Enter")
    expect(seed).to_have_value(str(fresh[0]["seed"]))
    selected = outcomes.evaluate_all("""buttons => buttons.map(button => {
        button.click();
        return [document.querySelector("#pair-seed").value, button.className, button.ariaPressed];
    })""")
    for pair, selection in zip(fresh, selected, strict=True):
        result = "win" if pair["delta"] > 0 else "loss" if pair["delta"] < 0 else "tie"
        assert selection == [str(pair["seed"]), result, "true"], selection
    expect(seed.locator("option")).to_have_count(len(fresh) + 1)
    endpoints = 0
    for pair in [discovery, *fresh]:
        seed.select_option(str(pair["seed"]))
        readings = page.evaluate("""() => {
            const values = {};
            for (const button of document.querySelectorAll("[data-metric]")) {
                button.click();
                values[button.dataset.metric] = ["parent", "child"].map(role => {
                    const value = document.getElementById(role + "-value");
                    return [value.textContent, value.title, document.getElementById(role + "-time").textContent];
                });
            }
            return values;
        }""")
        assert set(readings) == {"info_per_energy", "energy", "output_length"}
        for index, role in enumerate(("parent", "child")):
            terminal = pair[role]["path"][-1]
            for metric, values in readings.items():
                shown, precise, stamp = values[index]
                expected = terminal["stats"][metric]
                assert float(precise) == expected, (pair["seed"], role, metric)
                assert abs(float(shown.removesuffix(" B")) - expected) <= 0.000501
                assert stamp == f'Halted at {terminal["tick"]}'
            endpoints += 1

    tick.fill("17")
    with page.expect_download() as result:
        activate("download")
    saved = output / f"{engine}-selection.json"
    result.value.save_as(saved)
    exported = json.loads(saved.read_text(encoding="utf-8"))
    assert json.loads(exported["recording_text"]) == data
    assert exported["selection"] == dict(child=662, seed=fresh[-1]["seed"], tick=17,
                                         metric="output_length", revealed=True)

    activate("pair-play")
    # Exercise the old 40 MiB boundary with a legal JSON file. Reordering
    # protocol keys alone must not invalidate the embedded archive contract.
    reordered = deepcopy(other)
    contract = reordered["protocol"]["contract"]
    reordered["protocol"]["contract"] = dict(reversed(list(contract.items())))
    with TemporaryDirectory() as folder:
        padded = Path(folder) / "padded.json"
        padded.write_bytes(json.dumps(reordered).encode().ljust(41 * 1024 * 1024))
        upload.set_input_files(padded)
        expect(page.locator("#edge")).to_have_value(str(other["edge"]["child_id"]), timeout=30000)
    expect(page.locator("#pair-play")).to_have_text("Play")
    activate("reveal")
    expect(outcomes).to_have_count(len(other["pairs"]))
    expect(page.locator("#wins")).to_have_text(str(other["summary"]["wins"]))
    assert float(page.locator("#mean").inner_text()) == round(other["summary"]["mean_delta"], 5)
    upload.set_input_files(saved)
    expect(seed).to_have_value(str(fresh[-1]["seed"]), timeout=30000)
    expect(page.locator('[data-metric="output_length"]')).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#pair-play")).to_have_text("Play")
    expect(tick).to_have_value("17")
    page.wait_for_timeout(120)
    assert tick.input_value() == "17"

    def reject(bad, message):
        upload.set_input_files({"name": "invalid.json", "mimeType": "application/json",
                                "buffer": json.dumps(bad).encode()})
        expect(page.locator("#notice")).to_contain_text("Could not open recording. " + message)
        expect(seed).to_have_value(str(fresh[-1]["seed"]))
        expect(tick).to_have_value("17")

    bad = deepcopy(other)
    sample = bad["pairs"][0]["child"]["path"][1]
    sample["output"] = "A" * 1000
    sample["bytes_emitted"] = sample["stats"]["output_length"] = 1000
    reject(bad, "Impossible output history")
    bad = deepcopy(other)
    bad["discovery"]["child"]["path"][1]["tape_changes"] = [[65536, 400]]
    reject(bad, "Invalid tape changes")
    for field in ("pointer", "tape"):
        bad = deepcopy(other)
        vm = bad["recording"]["observations"][bad["edge"]["child_id"]]["vm"]
        if field == "pointer":
            vm["pointer"] = (vm["pointer"] + 1) % vm["tape_size"]
        else:
            vm["tape"] = [] if vm["tape"] else [[0, 1]]
        reject(bad, "Discovery differs from the archive")
    bad = deepcopy(other)
    for contract in (bad["protocol"]["contract"], bad["recording"]["archive"]["contract"]):
        contract["vm_options"]["use_pid"] = False
    reject(bad, "Unsupported paired replay protocol")

    other["summary"]["wins"] += 1
    reject(other, "Inconsistent paired summary")
    other["pairs"][0]["child"]["path"][1]["stats"]["info_per_energy"] += 1
    reject(other, "Invalid path score")
    other["pairs"][0]["child"]["path"][1]["stats"]["energy"] += 1
    reject(other, "Invalid seed, tick or measurement")
    other["edge"]["parent_id"] = -1
    reject(other, "Invalid lineage edge")
    exported["selection"]["tick"] = -1
    reject(exported, "Invalid replay selection")

    page.locator("#edge").select_option("4")
    expect(page.locator("#no-data")).to_be_visible()
    expect(page.locator("#player")).to_be_hidden()
    expect(page.locator("#fresh")).to_be_hidden()
    activate("recorded-edge")
    expect(page.locator("#edge")).to_have_value("662")
    activate("archive-view")
    activate("compare")
    expect(page.locator("#no-data")).to_be_visible()
    activate("recorded-edge")
    activate("archive-view")
    return {"seed_options": len(fresh) + 1, "outcome_buttons": len(fresh), "vm_endpoints": endpoints,
            "metrics_per_endpoint": 3, "experiment_bytes": experiment.stat().st_size,
            "revision": data["recording"]["provenance"]["revision"]}


def check_browser(playwright, engine, html, reference, secondary, output, experiment, alternate_pairs):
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

    start = perf_counter()
    page.goto(html.resolve().as_uri())
    page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))")
    load_ms = round((perf_counter() - start) * 1000)
    evidence = {}
    if experiment:
        evidence = check_replay(page, engine, activate, experiment, alternate_pairs, output)
        page.locator("#open").set_input_files(reference)
        expect(page.locator("#pages")).to_be_hidden()
        expect(page.locator("#notice")).to_contain_text("Opened")
    expect(page.locator("#total")).to_have_text(f"{len(events):,}")
    if not experiment:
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
    assert downloaded.read_bytes() == reference.read_bytes()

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
    result = {"html_bytes": html.stat().st_size, "load_ms": load_ms, **evidence,
              "engine": engine, "version": browser.version, "profile": "iPhone 13 emulation" if mobile else "desktop",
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
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--alternate-pairs", type=Path)
    args = parser.parse_args()
    if bool(args.experiment) != bool(args.alternate_pairs):
        parser.error("Supply both paired recordings or neither.")
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        result = check_browser(playwright, args.browser, args.html, args.recording, args.secondary, args.output,
                               args.experiment, args.alternate_pairs)
    report = json.dumps(result, indent=2) + "\n"
    (args.output / f"{args.browser}-report.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
