#!/usr/bin/env python3
"""Run the preregistered 530047 confirmation and the separate population study."""

import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import platform
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from adaptive_search import git_revision, write_json
from fitness_analysis import ObservedVM
from independent_mutations import select, write_line
from lineage_observatory import RunConfig, record_run

REGISTRATION = "4bedc5970d80910adc231d716faff632c88824fe"
FROZEN = {
    "CONFIRMATION_PROTOCOL.md": "7e2285d2022db5378ff999c8ee6fa6182b41dd721c830beedf21c8e75e8c0291",
    "confirmation_protocol.json": "a010c922419aa86406cabca76003e6b81053540423f314eb58760759689f9fa4",
}
PRIMARY = ("v1", "v2")
METRICS = (*PRIMARY, "diversity_rate", "lz78_rate", "counter_accuracy")


def protocol(folder=HERE):
    for name, digest in FROZEN.items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed preregistration: {name}")
    return json.loads((folder / "confirmation_protocol.json").read_bytes())


def probes(data, ticks):
    dictionary = {b""}
    phrase = b""
    for byte in data:
        phrase += bytes([byte])
        if phrase not in dictionary:
            dictionary.add(phrase)
            phrase = b""
    return {
        "diversity_rate": 100 * len(set(data)) / ticks if ticks else 0.0,
        "lz78_rate": 100 * (len(dictionary) - 1) / ticks if ticks else 0.0,
        "counter_accuracy": sum(b == i for i, b in enumerate(data[:32], 1)) / 32,
    }


def execute(genome, seed, run):
    vm = ObservedVM(genome, seed=seed, E=run["energy"], T=run["temperature"],
                    use_pid=True, use_variance_shaping=True, grammar_aware=True,
                    use_metropolis=run["use_metropolis"], cost_policy=run["cost_policy"])
    initial = vm.rng.getstate()
    emitted = bytearray()
    halts = []

    def observe(state, halt):
        if state.bytes_emitted > len(emitted):
            emitted.append(ord(state.O[-1]))
        if halt is not None:
            halts.append(halt)

    vm.run(steps=run["steps"], observe_tick=observe, stride=1)
    reason, = halts
    if len(emitted) != vm.bytes_emitted:
        raise ValueError("Missing emitted byte")
    ticks = vm.steps_executed
    scores = dict(v1=vm.get_stats()["info_per_energy"], v2=vm.candidate_score(), **probes(emitted, ticks))
    return dict(ticks=ticks, halt=reason, rng_advanced=initial != vm.rng.getstate(),
                emitted=emitted.hex(), final_buffer=vm.O.encode("latin1").hex(), scores=scores)


def compare(parent, child):
    return {key: child[key] - parent[key] for key in METRICS}


def binomial_tail(wins, n):
    """Exact upper tail at p=1/2, with nonwins (including ties) in the denominator."""
    return sum(comb(n, k) for k in range(wins, n + 1)) / (1 << n)


def estimate(values, plan):
    x = np.asarray(values, dtype=float)
    n = len(x)
    interval = None
    if n >= 2:
        rng = np.random.Generator(np.random.PCG64(plan["bootstrap_seed"]))
        means = np.empty(plan["bootstrap_draws"])
        for i in range(0, len(means), 256):
            batch = means[i:i + 256]
            batch[:] = rng.choice(x, (len(batch), n)).mean(axis=1)
        interval = np.quantile(means, [.025, .975]).tolist()
    return dict(n=n, mean=float(x.mean()) if n else None, interval=interval,
                wins=int((x > 0).sum()), ties=int((x == 0).sum()), losses=int((x < 0).sum()))


def role_summary(gains, plan=None):
    """Use trial-level intervals only for the single fixed candidate, never to pool searches."""
    summary = {}
    for key in METRICS:
        values = [r[key] for r in gains]
        if plan is not None:
            summary[key] = estimate(values, plan)
        else:
            summary[key] = dict(mean=float(np.mean(values)), wins=sum(x > 0 for x in values),
                                ties=values.count(0), losses=sum(x < 0 for x in values))
    summary["both_majorities"] = all(summary[k]["wins"] * 2 > len(gains) for k in PRIMARY)
    summary["same_seed_wins"] = sum(all(r[k] > 0 for k in PRIMARY) for r in gains)
    return summary


def confirmation(plan, stream):
    spec = plan["candidate"]
    panels = {k: [] for k in ("winner", "comparator", "contrast")}
    n = spec["trials"]
    for seed in range(spec["first_seed"], spec["first_seed"] + n):
        states = {k: execute(spec[k], seed, plan["run"]) for k in ("parent", "winner", "comparator")}
        gains = {role: compare(states["parent"]["scores"], states[role]["scores"])
                 for role in ("winner", "comparator")}
        gains["contrast"] = compare(gains["comparator"], gains["winner"])
        for role, delta in gains.items():
            panels[role].append(delta)
        write_line(stream, dict(seed=seed, states=states, gains=gains))
    result = {role: role_summary(rows, plan) for role, rows in panels.items()}
    tests = {k: binomial_tail(result["winner"][k]["wins"], n) for k in PRIMARY}
    result["primary"] = dict(one_sided=tests, p=max(tests.values()), confirmed=max(tests.values()) <= .05)
    return result


def population(plan, index, trials, proposals):
    spec, run = plan["replication"], plan["run"]
    search_seed = spec["discovery_start"] + index
    start = spec["first_seed"] + index * spec["trials"]
    founders = tuple(spec["populations"][index])
    archive = record_run(RunConfig(seed=search_seed, founders=founders, **run))["archive"]
    events = archive["evaluations"]
    audit, counts, status = select(events, (), spec["comparator_start"] + index)
    for row in audit:
        write_line(proposals, dict(search=search_seed, **row))
    edges = {e["selected"]: e for e in audit if e["selected"]}
    panels = {role: [] for role in edges}
    if "comparator" in edges:
        panels["contrast"] = []
    for seed in [search_seed, *range(start, start + spec["trials"])]:
        gains = {}
        for role, edge in edges.items():
            members = {}
            for which in ("parent", "child"):
                event = events[edge[which]]
                state = execute(event["genome"], seed, run)
                if seed == search_seed and (event["fitness"] != state["scores"]["v1"]
                                            or event["vm_ticks"] != state["ticks"]):
                    raise ValueError(f"Discovery mismatch at {seed}, evaluation {edge[which]}")
                members[which] = state
            if role == "unchanged" and members["parent"] != members["child"]:
                raise ValueError("Unchanged control diverged")
            gains[role] = compare(members["parent"]["scores"], members["child"]["scores"])
            write_line(trials, dict(search=search_seed, seed=seed, role=role, discovery=seed == search_seed,
                                    states=members, gains=gains[role]))
        if seed != search_seed:
            if "comparator" in gains:
                gains["contrast"] = compare(gains["comparator"], gains["winner"])
            for role, delta in gains.items():
                panels[role].append(delta)
    return dict(index=index, seed=search_seed, founders=founders, first_seed=start, status=status,
                counts=counts, edges=edges, search_ticks=archive["stats"]["vm_ticks"],
                fresh={k: role_summary(v) for k, v in panels.items()})


def population_summary(rows, plan):
    spec = plan["replication"]
    if [r["seed"] for r in rows] != list(range(spec["discovery_start"],
                                              spec["discovery_start"] + len(spec["populations"]))):
        raise ValueError("Missing or duplicate search")
    result = {"attempts": len(rows)}
    for status in ("matched", "unmatched", "no_eligible", "no_winner", "no_comparator"):
        result[status] = sum(r["status"] == status for r in rows)
    panels = [r["fresh"] for r in rows]
    result["pass_per_attempt"] = estimate(
        ["winner" in p and p["winner"]["both_majorities"] for p in panels], plan)
    for key in ("winner", "comparator", "unchanged", "contrast", "matched_contrast"):
        role = "contrast" if key == "matched_contrast" else key
        group = [r["fresh"] for r in rows if role in r["fresh"]
                 and (key != "matched_contrast" or r["status"] == "matched")]
        metrics = {m: estimate([p[role][m]["mean"] for p in group], plan) for m in METRICS}
        if role == "contrast":
            indicators = [int(p["winner"]["both_majorities"]) - int(p["comparator"]["both_majorities"])
                          for p in group]
        else:
            indicators = [p[role]["both_majorities"] for p in group]
        result[key] = dict(gains=metrics, pass_statistic=estimate(indicators, plan))
    return result


def run_study(output):
    plan = protocol()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output directory")
    for name in FROZEN:
        (output / name).write_bytes((HERE / name).read_bytes())
    revision = git_revision()
    with (output / "candidate.jsonl").open("w") as stream:
        fixed = confirmation(plan, stream)
    print("Completed the fixed candidate panel", flush=True)
    rows = []
    with ((output / "population_trials.jsonl").open("w") as trials,
          (output / "proposals.jsonl").open("w") as proposals,
          (output / "populations.jsonl").open("w") as searches):
        for index in range(len(plan["replication"]["populations"])):
            row = population(plan, index, trials, proposals)
            write_line(searches, row)
            rows.append(row)
            print(f"Completed population {index + 1}", flush=True)
    write_json(output / "summary.json", dict(candidate=fixed, populations=population_summary(rows, plan)))
    files = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}
    write_json(output / "manifest.json", dict(preregistration=REGISTRATION, revision=revision,
               python=platform.python_version(), numpy=np.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION,
               sha256=files, command="python3 chaosbf/benchmarks/cross_score.py --output results/confirmation"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run_study(parser.parse_args().output)
