#!/usr/bin/env python3
"""Run the frozen #53 experiment. All inference uses independent search rows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from adaptive_search import git_revision, write_json
from fitness_analysis import ObservedVM
from grid_contracts import evaluation_contract
from lineage_observatory import RunConfig, record_run

PROTOCOL = HERE / "mutation_protocol.json"
PREREGISTRATION = "682c1cd20d4443560cbc9819819f218c0a6344e3"
ROLES = ("winner", "comparator", "unchanged")
SCORES = ("v1", "v2")


def schedule(plan):
    """Allocate fresh blocks before any selection, including searches without winners."""
    used = {42, *range(10000, 10064)}
    jobs = []
    count = plan["trials_per_search"]
    for stratum in plan["strata"]:
        for _ in range(plan["searches_per_stratum"]):
            i = len(jobs)
            seed = plan["search_seed_start"] + i
            start = plan["fresh_seed_start"] + count * i
            fresh = list(range(start, start + count))
            if seed in fresh or used.intersection([seed, *fresh]):
                raise ValueError("Overlapping or reserved seeds")
            used.update([seed, *fresh])
            jobs.append((stratum, seed, fresh, plan["comparator_seed_start"] + i))
    return jobs


def select(events, excluded, draw_seed):
    """Select from an evaluation-ordered, validated search without access to fresh scores."""
    audit = []
    for child in events:
        if child["parent_id"] is None:
            continue
        parent = events[child["parent_id"]]
        before, after = parent["genome"], child["genome"]
        positions = [i for i, (x, y) in enumerate(zip(before, after, strict=True), 1) if x != y]
        kind = ("demo" if before in excluded or after in excluded else
                "unchanged" if not positions else "eligible" if len(positions) == 1 else "multiple")
        audit.append({
            "child": child["evaluation_id"], "parent": child["parent_id"], "family": child["family"],
            "before": before, "after": after, "edits": len(positions), "positions": positions,
            "gain": child["fitness"] - parent["fitness"], "kind": kind, "selected": None,
        })

    eligible = [row for row in audit if row["kind"] == "eligible"]
    positive = [row for row in eligible if row["gain"] > 0]
    winner = max(positive, key=lambda row: row["gain"], default=None)
    control = next((row for row in audit if row["kind"] == "unchanged"), None)
    if control:
        control["selected"] = "unchanged"
    candidates, matched = [], []
    status = "no_winner" if eligible else "no_eligible"
    if winner:
        winner["selected"] = "winner"
        candidates = [row for row in eligible if (row["before"], row["after"]) !=
                      (winner["before"], winner["after"])]
        matched = [row for row in candidates if row["parent"] == winner["parent"]]
        pool = matched or candidates
        status = "no_comparator"
        if pool:
            rng = np.random.Generator(np.random.PCG64(draw_seed))
            pool[rng.integers(len(pool))]["selected"] = "comparator"
            status = "matched" if matched else "unmatched"

    counts = {kind: sum(row["kind"] == kind for row in audit)
              for kind in ("eligible", "unchanged", "multiple", "demo")}
    counts.update(wins=len(positive), ties=sum(r["gain"] == 0 for r in eligible),
                  losses=sum(r["gain"] < 0 for r in eligible),
                  tied_maxima=sum(r["gain"] == winner["gain"] for r in positive),
                  candidates=len(candidates), same_parent=len(matched))
    return audit, counts, status


def endpoint(event, seed, config):
    """Observe both scores in the same VM. Use the interpreter's actual stop reason."""
    vm = ObservedVM(event["genome"], E=config.energy, T=config.temperature, seed=seed,
                    cost_policy=config.cost_policy, use_metropolis=config.use_metropolis,
                    use_pid=True, use_variance_shaping=True, grammar_aware=True)
    halts = []

    def observe(_, reason):
        if reason is not None:
            halts.append(reason)

    vm.run(steps=config.steps, observe_tick=observe, stride=config.steps)
    halt, = halts
    result = dict(vm.observation(), halt=halt, bytes_emitted=vm.bytes_emitted)
    if seed == config.seed and (result["fitness_v1"] != event["fitness"] or result["ticks"] != event["vm_ticks"]):
        raise ValueError("Discovery replay differs from the selected evaluation")
    return result


def trial(events, edge, seed, config):
    parent = endpoint(events[edge["parent"]], seed, config)
    child = endpoint(events[edge["child"]], seed, config)
    if edge["selected"] == "unchanged" and parent != child:
        raise ValueError("Unchanged pair diverged")
    return {
        "seed": seed, "child": child, "parent": parent,
        **{v: child["fitness_" + v] - parent["fitness_" + v] for v in SCORES},
    }


def panel(gains):
    discovery, *fresh = gains
    x = np.asarray(fresh)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    return {"discovery": discovery, "mean": mean, "change": mean - discovery,
            "sd": sd, "se": sd / len(x)**0.5, "wins": int((x > 0).sum()),
            "ties": int((x == 0).sum()), "losses": int((x < 0).sum())}


def summarize_panels(edges, pairs, seeds):
    if set(edges) != set(pairs) or any([p["seed"] for p in rows] != seeds for rows in pairs.values()):
        raise ValueError("Incomplete or mismatched seed panel")
    scores = {}
    for v in SCORES:
        gains = {role: [p[v] for p in rows] for role, rows in pairs.items()}
        if "comparator" in gains:
            gains["contrast"] = [x - y for x, y in zip(gains["winner"], gains["comparator"], strict=True)]
        scores[v] = {role: panel(values) for role, values in gains.items()}
    return scores


def search(plan, job):
    stratum, seed, fresh, draw_seed = job
    config = RunConfig(seed=seed, founders=tuple(stratum["founders"]), **plan["run"])
    archive = record_run(config)["archive"]  # Includes ancestry, admission and VM checks.
    if archive["contract"] != evaluation_contract(None, use_metropolis=True, cost_policy=2):
        raise ValueError("Unexpected grid contract")
    events = archive["evaluations"]
    audit, counts, status = select(events, plan["excluded_demo_genomes"], draw_seed)
    edges = {e["selected"]: e for e in audit if e["selected"]}
    seeds = [seed, *fresh]
    pairs = {role: [trial(events, e, s, config) for s in seeds] for role, e in edges.items()}
    scores = summarize_panels(edges, pairs, seeds)
    row = {
        "seed": seed, "stratum": stratum["name"], "fresh": fresh, "comparator_seed": draw_seed,
        "counts": counts, "status": status, "edges": edges, "scores": scores,
        "search_ticks": archive["stats"]["vm_ticks"], "evaluations": len(events),
        "search_early_stops": sum(e["vm_ticks"] < config.steps for e in events),
        "replay_ticks": sum(t[r]["ticks"] for rows in pairs.values() for t in rows for r in ("parent", "child")),
    }
    return row, audit, pairs


def estimate(values, plan):
    """One value per contributing search, with all seed and role pairing already done."""
    x = np.asarray(values, dtype=float)
    interval = None
    if len(x) >= 2:
        rng = np.random.Generator(np.random.PCG64(plan["bootstrap_seed"]))
        means = rng.choice(x, (plan["bootstrap_draws"], len(x))).mean(axis=1)
        interval = np.quantile(means, [0.025, 0.975]).tolist()
    return {"n": len(x), "mean": float(x.mean()) if len(x) else None, "interval": interval,
            "positive": int((x > 0).sum()), "zero": int((x == 0).sum()), "negative": int((x < 0).sum())}


def aggregate(rows, plan):
    result = {"searches": len(rows)}
    for v in SCORES:
        scores = {}
        for name in (*ROLES, "contrast", "matched_contrast"):
            role = "contrast" if name == "matched_contrast" else name
            panels = [r["scores"][v][role] for r in rows if role in r["scores"][v]
                      and (name != "matched_contrast" or r["status"] == "matched")]
            scores[name] = {field: estimate([p[field] for p in panels], plan)
                            for field in ("discovery", "mean", "change")}
            scores[name]["positive_share"] = estimate([p["mean"] > 0 for p in panels], plan)
        result[v] = scores
    return result


def analyze(rows, plan):
    if [r["seed"] for r in rows] != [seed for _, seed, _, _ in schedule(plan)]:
        raise ValueError("Missing, duplicate or out-of-order searches")
    groups = {"all": aggregate(rows, plan)}
    for stratum in plan["strata"]:
        name = stratum["name"]
        subset = [r for r in rows if r["stratum"] == name]
        groups[name] = aggregate(subset, plan)
        for family in range(len(stratum["founders"])):
            winners = [r for r in subset if r["edges"].get("winner", {}).get("family") == family]
            groups[f"{name}/{family}"] = aggregate(winners, plan)
    return {"primary": groups["all"]["v1"]["winner"]["positive_share"], "groups": groups}


def write_line(stream, data):
    stream.write(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def frozen_protocol(folder=HERE):
    """The design and the machine-readable inputs are both preregistered."""
    raw = (folder / PROTOCOL.name).read_bytes()
    if sha256(raw).hexdigest() != "261551c8aea484be0f6278d5fb8e23d4797152476cd3e5e0c5e7a6b8c72a9b94":
        raise ValueError("Configuration differs from the preregistration")
    prose = (folder / "MUTATION_PROTOCOL.md").read_bytes()
    if sha256(prose).hexdigest() != "a0c479ec22203d48573658596a68183e38e9512be9c644d128534d6d29585f07":
        raise ValueError("Written protocol differs from the preregistration")
    return json.loads(raw)


def run(output):
    import matplotlib
    from mutation_plots import plot

    revision = git_revision()
    plan = frozen_protocol()
    jobs = schedule(plan)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty directory for a new run")
    (output / PROTOCOL.name).write_bytes(PROTOCOL.read_bytes())
    (output / "MUTATION_PROTOCOL.md").write_bytes((HERE / "MUTATION_PROTOCOL.md").read_bytes())
    rows = []
    with ((output / "searches.jsonl").open("w", encoding="utf-8") as searches,
          (output / "selection.jsonl").open("w", encoding="utf-8") as selection,
          (output / "pairs.jsonl").open("w", encoding="utf-8") as trials):
        for job in jobs:
            row, audit, pairs = search(plan, job)
            rows.append(row)
            write_line(searches, row)
            for proposal in audit:
                write_line(selection, {"search": row["seed"], **proposal})
            for role, panel_rows in pairs.items():
                for p in panel_rows:
                    write_line(trials, {"search": row["seed"], "role": role,
                                        "phase": "discovery" if p["seed"] == row["seed"] else "fresh", **p})
            print(f"Completed {len(rows)}/{len(jobs)} searches", flush=True)

    summary = analyze(rows, plan)
    write_json(output / "summary.json", summary)
    plot(output)
    files = {p.name: {"sha256": sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
             for p in sorted(output.iterdir())}
    write_json(output / "manifest.json", {
        "preregistration": PREREGISTRATION, "revision": revision, "files": files,
        "command": "python3 chaosbf/benchmarks/independent_mutations.py --output results/mutations",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "matplotlib": matplotlib.__version__, "zlib": zlib.ZLIB_RUNTIME_VERSION},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
