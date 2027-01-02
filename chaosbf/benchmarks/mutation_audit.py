"""Audit the frozen #53 bundle, including selection and both fitness calculations."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log2
from pathlib import Path
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from chaosbf_v3 import ChaosBFv3
from independent_mutations import PREREGISTRATION, analyze, estimate, frozen_protocol
from lineage_observatory import RunConfig, record_run


def equal(actual, expected, where):
    """Compare JSON strictly, including numeric types. Name the first differing field."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{where}: different fields {sorted(actual.keys() ^ expected.keys())}")
        for key in expected:
            equal(actual[key], expected[key], f"{where}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"{where}: different lengths")
        for i, (a, b) in enumerate(zip(actual, expected)):
            equal(a, b, f"{where}[{i}]")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{where}: expected {expected!r}, got {actual!r}")


def check_files(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    equal(manifest["preregistration"], PREREGISTRATION, "preregistration")
    plan = frozen_protocol(folder)
    for name in ("MUTATION_PROTOCOL.md", "mutation_protocol.json", "pairs.jsonl",
                 "selection.jsonl", "searches.jsonl", "summary.json", "gains.png", "contrasts.png"):
        data = (folder / name).read_bytes()
        equal(manifest["files"][name], {"sha256": sha256(data).hexdigest(), "bytes": len(data)}, name)
    return plan


def output_metrics(buf):
    counts = Counter(buf)
    entropy = -sum((n / len(buf)) * log2(n / len(buf)) for n in counts.values()) if buf else 0.0
    saving = max(0, len(buf) - len(zlib.compress(buf, 9)))
    return dict(byte_entropy=entropy, compression_savings=saving, output_length=len(buf),
                entropy_bits=entropy * len(buf), distinct_bytes=len(counts))


def replay(genome, seed, run):
    """Shared interpreter, independent scoring from output bytes and energy at tick boundaries."""
    vm = ChaosBFv3(genome, E=run["energy"], T=run["temperature"], seed=seed,
                   cost_policy=run["cost_policy"], use_metropolis=run["use_metropolis"],
                   grammar_aware=True, use_variance_shaping=True, use_pid=True)
    initial = vm.rng.getstate()
    previous = [0.0, 0.0]
    score = [0.0, 0.0]

    def sample():
        measures = output_metrics(vm.O.encode("latin1"))
        bits = measures["entropy_bits"]
        v1 = measures["compression_savings"]
        if len(vm.O) < 20:
            # v1 accumulates in encounter order. Python 3.12 sum (v2) can round differently.
            v1 = 0.0
            for count in Counter(vm.O).values():
                probability = count / len(vm.O)
                v1 -= probability * log2(probability)
            v1 *= len(vm.O)
        for j, value in enumerate((v1, bits)):
            score[j] = 0.8 * score[j] + 0.2 * (value - previous[j])
            previous[j] = value

    baseline = vm.E
    ticks = emitted = 0
    while vm.E > 0 and vm.code and ticks < run["steps"]:
        if ticks % 100 == 0:
            baseline = vm.E
        op = vm.code[vm.ip % len(vm.code)]
        if op == "%":
            sample()  # buffer immediately before clear, even at a ten-tick boundary
        emitted += int(op == ".")
        vm.step()
        ticks += 1
        if ticks % 10 == 0:
            sample()
    buf = vm.O.encode("latin1")
    spent = abs(baseline - vm.E)
    rate = max(1.0, spent / 100)
    halt = "energy_exhausted" if vm.E <= 0 else "empty_genome" if not vm.code else "step_cap"
    endpoint = dict(output_metrics(buf), bytes_emitted=emitted, energy_spent=run["energy"] - vm.E,
                    fitness_v1=score[0] / rate, fitness_v2=score[1] / rate,
                    halt=halt, ticks=ticks, window_energy_change=spent)
    return endpoint, {"buffer": buf.hex(), "rng_advanced": initial != vm.rng.getstate()}


def decisions(events, excluded, draw_seed):
    """Apply the written ordering and eligibility rules to regenerated admissions."""
    audit = []
    for child in events:
        if child["parent_id"] is None:
            continue
        parent = events[child["parent_id"]]
        a, b = parent["genome"], child["genome"]
        changes = [i + 1 for i, pair in enumerate(zip(a, b, strict=True)) if pair[0] != pair[1]]
        kind = {0: "unchanged", 1: "eligible"}.get(len(changes), "multiple")
        if a in excluded or b in excluded:
            kind = "demo"
        audit.append(dict(before=a, after=b, positions=changes, edits=len(changes), kind=kind,
                          family=child["family"], gain=child["fitness"] - parent["fitness"],
                          parent=parent["evaluation_id"], child=child["evaluation_id"], selected=None))
    audit.sort(key=lambda e: e["child"])
    eligible = [r for r in audit if r["kind"] == "eligible"]
    wins = sorted((r for r in eligible if r["gain"] > 0), key=lambda r: (-r["gain"], r["child"]))
    control = next((r for r in audit if r["kind"] == "unchanged"), None)
    if control:
        control["selected"] = "unchanged"
    status = "no_winner" if eligible else "no_eligible"
    candidates, matched = [], []
    if wins:
        winner = wins[0]
        winner["selected"] = "winner"
        candidates = [r for r in eligible if any(r[k] != winner[k] for k in ("before", "after"))]
        matched = [r for r in candidates if r["parent"] == winner["parent"]]
        pool = matched or candidates
        status = "no_comparator"
        if pool:
            pool[np.random.default_rng(draw_seed).integers(0, len(pool))]["selected"] = "comparator"
            status = "matched" if matched else "unmatched"
    kinds = Counter(r["kind"] for r in audit)
    counts = {k: kinds[k] for k in ("eligible", "unchanged", "multiple", "demo")}
    counts.update(wins=len(wins), losses=sum(r["gain"] < 0 for r in eligible),
                  ties=sum(r["gain"] == 0 for r in eligible), candidates=len(candidates),
                  same_parent=len(matched), tied_maxima=sum(r["gain"] == wins[0]["gain"] for r in wins))
    return audit, counts, status


def statistics(values):
    fresh = np.asarray(values[1:])
    mean, sd = float(fresh.mean()), float(fresh.std(ddof=1))
    wins, losses = sum(x > 0 for x in values[1:]), sum(x < 0 for x in values[1:])
    return dict(discovery=values[0], mean=mean, sd=sd, se=sd / len(fresh)**0.5,
                change=mean-values[0], wins=wins, losses=losses, ties=len(fresh)-wins-losses)


def verify_search(row, proposals, trials, plan, index):
    seed = plan["search_seed_start"] + index
    stratum = plan["strata"][index // plan["searches_per_stratum"]]
    count = plan["trials_per_search"]
    start = plan["fresh_seed_start"] + index * count
    fresh = list(range(start, start + count))
    draw = plan["comparator_seed_start"] + index
    run = plan["run"]
    config = RunConfig(seed=seed, founders=tuple(stratum["founders"]), **run)
    archive = record_run(config)["archive"]
    events = archive["evaluations"]
    audit, counts, status = decisions(events, plan["excluded_demo_genomes"], draw)
    equal(proposals, [dict(search=seed, **p) for p in audit], f"search {seed} selection")
    edges = {p["selected"]: p for p in audit if p["selected"]}
    equal(len(trials), len(edges) * (1 + count), f"search {seed} trials")
    scores = {"v1": {}, "v2": {}}
    ticks = 0
    details = []
    for role, edge in edges.items():
        for version in scores:
            scores[version][role] = []
        for s in [seed, *fresh]:
            key = (role, s)
            where = f"search {seed} {role} trial {s}"
            if key not in trials:
                raise ValueError(f"{where}: missing trial")
            pair = dict(search=seed, role=role, phase="discovery" if s == seed else "fresh", seed=s)
            extra = {}
            for side, genome in (("parent", "before"), ("child", "after")):
                obs, extra[side] = replay(edge[genome], s, run)
                ticks += obs["ticks"]
                pair[side] = obs
                if s == seed:
                    event = events[edge[side]]
                    equal(obs["fitness_v1"], event["fitness"], f"{where} {side} fitness")
                    equal(obs["ticks"], event["vm_ticks"], f"{where} {side} ticks")
            for version in scores:
                field = "fitness_" + version
                pair[version] = pair["child"][field] - pair["parent"][field]
                scores[version][role].append(pair[version])
            equal(trials[key], pair, where)
            if role == "winner":
                details.append(extra)
    for panels in scores.values():
        if "comparator" in panels:
            panels["contrast"] = [w - c for w, c in zip(panels["winner"], panels["comparator"], strict=True)]
        for key, values in panels.items():
            panels[key] = statistics(values)
    expected = dict(seed=seed, stratum=stratum["name"], fresh=fresh, comparator_seed=draw,
                    counts=counts, status=status, edges=edges, scores=scores, replay_ticks=ticks,
                    evaluations=len(events), search_ticks=sum(e["vm_ticks"] for e in events),
                    search_early_stops=sum(e["vm_ticks"] < run["steps"] for e in events))
    equal(row, expected, f"search {seed}")
    return details


def audit_bundle(folder):
    """Return data for the viewer only after every contributing row passes."""
    plan = check_files(folder)

    def table(name):
        return [json.loads(line) for line in (folder / f"{name}.jsonl").read_bytes().splitlines()]

    rows = table("searches")
    n = len(plan["strata"]) * plan["searches_per_stratum"]
    expected = list(range(plan["search_seed_start"], plan["search_seed_start"] + n))
    equal([r["seed"] for r in rows], expected, "search seeds")
    proposals = defaultdict(list)
    pairs = defaultdict(dict)
    for record in table("selection"):
        proposals[record["search"]].append(record)
    for pair in table("pairs"):
        panel = pairs[pair["search"]]
        key = (pair["role"], pair["seed"])
        if key in panel:
            raise ValueError(f"duplicate pair {pair['search']} {key}")
        panel[key] = pair
    if (set(proposals) | set(pairs)) - set(expected):
        raise ValueError("Unexpected search in selection or pairs")
    output = []
    for i, row in enumerate(rows):
        seed = row["seed"]
        observations = verify_search(row, proposals[seed], pairs[seed], plan, i)
        output.append((row, pairs[seed], observations))
        if (i + 1) % 12 == 0:
            print(f"Audited {i+1}/{n} searches", flush=True)
    summary = json.loads((folder / "summary.json").read_bytes())
    # Same registered clustering code, now using rows verified against the VM.
    equal(summary, analyze(rows, plan), "summary")
    return output, summary


def diagnostics(output, plan):
    """Post hoc views of the original panels, always one observation per search."""
    groups = defaultdict(list)
    majority_both = []
    same_byte = []
    for row, pairs, extra in output:
        if "winner" not in row["edges"]:
            continue
        draws = [any(t[k]["rng_advanced"] for k in ("parent", "child")) for t in extra[1:]]
        key = "rng_advanced" if any(draws) else "rng_unchanged"
        for group in ("all", key, row["stratum"]):
            groups[group].append(row)
        if all(pairs["winner", s]["child"]["distinct_bytes"] == 1 for s in row["fresh"]):
            same_byte.append(row["seed"])
        if all(row["scores"][v]["winner"]["wins"] * 2 > len(row["fresh"]) for v in ("v1", "v2")):
            majority_both.append(row["seed"])

    report = {}
    for key, group in groups.items():
        v1 = [r["scores"]["v1"]["winner"]["mean"] for r in group]
        v2 = [r["scores"]["v2"]["winner"]["mean"] for r in group]
        contrast = [r["scores"]["v1"]["contrast"]["mean"] for r in group
                    if "contrast" in r["scores"]["v1"]]
        report[key] = {
            "searches": [r["seed"] for r in group],
            "v1_gain": estimate(v1, plan), "v2_gain": estimate(v2, plan),
            "v1_minus_comparator": estimate(contrast, plan),
            "both_positive": sum(a > 0 and b > 0 for a, b in zip(v1, v2)),
            "opposite_signs": sum((a < 0 < b or b < 0 < a) for a, b in zip(v1, v2)),
            "positive_share_difference_v1_minus_v2": estimate(
                [int(a > 0) - int(b > 0) for a, b in zip(v1, v2)], plan),
        }
    return {"analysis": "exploratory", "scope": "fresh winner panels only",
            "rng_advanced": "either VM changed its RNG state on at least one fresh trial",
            "groups": report, "one_distinct_byte_in_every_child_buffer": same_byte,
            "strict_majority_wins_under_both_scores": majority_both}


def write_report(folder, destination, output, summary):
    from mutation_figure import draw

    manifest = json.loads((folder / "manifest.json").read_bytes())
    plan = frozen_protocol(folder)
    extra = diagnostics(output, plan)
    records = []
    for row, pairs, observations in output:
        trials = []
        for seed, detail in zip([row["seed"], *row["fresh"]], observations):
            trials.append(dict(pairs["winner", seed], observed=detail))
        records.append({"search": row, "trials": trials})
    meta = {"steps": plan["run"]["steps"], "revision": manifest["revision"], "preregistration": PREREGISTRATION,
            "files": manifest["files"], "registered": summary["primary"], "exploratory": extra}
    data = json.dumps(dict(meta, records=records), separators=(",", ":"), allow_nan=False)
    template = (HERE / "mutation_explorer.html").read_text(encoding="utf8")
    html = template.replace("/* EVIDENCE */", data.replace("<", "\\u003c"), 1)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "diagnostics.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    (destination / "index.html").write_text(html, encoding="utf8")
    draw(records, destination / "searches.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path, help="Write offline explorer and diagnostics to a new directory")
    args = parser.parse_args()
    try:
        verified, summary = audit_bundle(args.folder)
        if args.report:
            write_report(args.folder, args.report, verified, summary)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    print(f"Verified {len(verified)} searches and {sum(len(p) for _, p, _ in verified)} pairs")
