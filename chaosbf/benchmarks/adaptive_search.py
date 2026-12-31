#!/usr/bin/env python3
"""Run the preregistered fixed-depth and adaptive-depth comparisons."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = HERE / "adaptive_search_protocol.json"
sys.path.insert(0, str(HERE.parent / "src"))

from grid_archive import validate_archive
from grid_contracts import evaluation_contract, MANUAL_AXES
from zoom_grid_map_elites import ZoomGridMAPElites


METRICS = (
    "coarse_occupancy", "occupied_leaves", "logical_coarse_capacity", "logical_leaf_capacity",
    "subdivisions", "unique_programs", "best_fitness", "evaluations", "offspring", "vm_ticks",
    "vm_proposals", "vm_accepted", "vm_acceptance_rate", "schedule_windows", "schedule_transitions",
    "pid_updates", "variance_correction_evaluations", "radius_updates", "radius_changes",
    "short_budget_caps", "budget_truncations", "early_vm_halts", "runtime_seconds",
)
GROUP = ("cohort", "budget", "policy")


def verify_protocol(config):
    current = evaluation_contract(None)
    for field in ("fitness_version", "feature_version", "cost_policy"):
        if current[field] != config[field]:
            raise ValueError(f"Benchmark protocol no longer matches {field}.")
    if (config["protocol_version"] != 1 or tuple(config["axes"]) != MANUAL_AXES
            or config["axis_bounds"] != [-3.0, 3.0]):
        raise ValueError("Benchmark protocol no longer matches the common descriptor grid.")


def conditions(protocol):
    for seed in protocol["exploratory_seeds"]:
        yield ("exploratory", "offspring_count", "exploratory_default", seed, protocol["exploratory_policy"])
    for seed in protocol["held_out_seeds"]:
        for policy, options in protocol["held_out_policies"].items():
            for budget in ("offspring_count", "vm_ticks"):
                yield ("held_out", budget, policy, seed, options)


def run_arm(protocol, condition, arm, depth):
    cohort, budget, policy, seed, options = condition
    edits = Counter()
    accepted_edits = Counter()
    snapshots = []
    radius_changes = 0

    def observe_mutation(size, accepted, radius_changed):
        nonlocal radius_changes
        edits[size] += 1
        if accepted:
            accepted_edits[size] += 1
        radius_changes += int(radius_changed)

    def observe_vm(vm, stats):
        nonlocal radius_changes
        limit = search.evaluation_step_limit
        can_continue = vm.E > 0 and bool(vm.code)
        snapshots.append({
            "evaluation_id": len(snapshots),
            "step_limit": limit,
            "vm_ticks": stats["steps"],
            "would_continue": can_continue,
            "proposal_sizes": dict(edits),
            "accepted_sizes": dict(accepted_edits),
            "vm_accepted": stats["metropolis_accepts"],
            "vm_rejected": stats["metropolis_rejects"],
            "branch_trials": stats["branch_trials"],
            "pid_updates": stats["pid_updates"],
            "had_variance_correction": stats["pid_variance"] != 0,
            "radius_updates": stats["mutation_radius_updates"],
            "radius_changes": radius_changes,
            "final_mutation_radius": stats["mutation_radius"],
        })
        if (sum(edits.values()) != stats["metropolis_accepts"] + stats["metropolis_rejects"]
                or sum(accepted_edits.values()) != stats["metropolis_accepts"]):
            raise ValueError("VM proposal telemetry disagrees with VM counters.")
        edits.clear()
        accepted_edits.clear()
        radius_changes = 0

    start = perf_counter()
    search = ZoomGridMAPElites(
        initial_bins=protocol["initial_bins"], max_depth=depth,
        occupancy_threshold=protocol["occupancy_threshold"],
        improvement_delta=protocol["improvement_delta"],
        steps_per_eval=protocol["steps_per_eval"], seed=seed,
        use_controller=options["controller"], use_metropolis=options["metropolis"],
        emitter_policy=options["emitter"], observe_vm=observe_vm,
        observe_mutation=observe_mutation,
    )
    requested = (protocol["offspring_budget"] if budget == "offspring_count" else protocol["vm_tick_budget"])
    search.run(
        protocol["founders"], iterations=requested if budget == "offspring_count" else None,
        vm_tick_budget=requested if budget == "vm_ticks" else None,
        E=protocol["initial_energy"], T=protocol["initial_temperature"], verbose=False,
    )
    runtime = perf_counter() - start
    archive = search.archive_data()
    validate_archive(archive)
    stats, records = archive["stats"], archive["evaluations"]
    actual = stats["offspring_evaluations"] if budget == "offspring_count" else stats["vm_ticks"]
    if (actual != requested or len(records) != len(protocol["founders"]) + stats["offspring_evaluations"]
            or len(records) != len(snapshots)
            or sum(snapshot["vm_ticks"] for snapshot in snapshots) != stats["vm_ticks"]):
        raise ValueError("Incomplete run or inconsistent evaluation totals.")
    vm_edits = Counter()
    vm_accepted_edits = Counter()
    outer_edits = Counter()
    for record, snapshot in zip(records, snapshots, strict=True):
        if record["evaluation_id"] != snapshot["evaluation_id"] or record["vm_ticks"] != snapshot["vm_ticks"]:
            raise ValueError("VM observation is out of evaluation order.")
        vm_edits.update(snapshot["proposal_sizes"])
        vm_accepted_edits.update(snapshot["accepted_sizes"])
        parent = record["parent_id"]
        if parent is not None:
            source = records[parent]["genome"]
            outer_edits[sum(a != b for a, b in zip(source, record["genome"], strict=True))] += 1
    accepted = sum(vm_accepted_edits.values())
    attempts = sum(vm_edits.values())
    transitions = [entry for entry in archive["schedule_updates"]
                   if entry["schedule"] != entry["next_schedule"]]
    row = {
        "cohort": cohort, "budget": budget, "policy": policy, "seed": seed, "arm": arm, "depth": depth,
        "requested_budget": requested, "evaluations": len(records), "offspring": stats["offspring_evaluations"],
        "vm_ticks": stats["vm_ticks"], "runtime_seconds": runtime,
        "coarse_occupancy": stats["occupied_coarse_bins"], "occupied_leaves": stats["occupied_adaptive_leaves"],
        "logical_coarse_capacity": stats["logical_coarse_capacity"], "logical_leaf_capacity": stats["logical_leaf_capacity"],
        "subdivisions": stats["subdivisions"], "unique_programs": len({record["genome"] for record in records}),
        "best_fitness": max(record["fitness"] for record in records),
        "vm_proposals": attempts, "vm_accepted": accepted, "vm_rejected": attempts - accepted,
        "vm_acceptance_rate": accepted / attempts if attempts else None,
        "vm_proposal_edit_sizes": dict(vm_edits), "vm_accepted_edit_sizes": dict(vm_accepted_edits),
        "outer_edit_sizes": dict(outer_edits),
        "branch_trials": sum(snapshot["branch_trials"] for snapshot in snapshots),
        "controller_enabled": options["controller"],
        "pid_updates": sum(snapshot["pid_updates"] for snapshot in snapshots),
        "variance_correction_evaluations": sum(snapshot["had_variance_correction"] for snapshot in snapshots),
        "metropolis_enabled": options["metropolis"],
        "radius_updates": sum(snapshot["radius_updates"] for snapshot in snapshots),
        "radius_changes": sum(snapshot["radius_changes"] for snapshot in snapshots),
        "emitter_policy": options["emitter"], "schedule_windows": len(archive["schedule_updates"]),
        "schedule_transitions": len(transitions), "transition_events": transitions,
        "short_budget_caps": sum(snapshot["step_limit"] < protocol["steps_per_eval"] for snapshot in snapshots),
        "budget_truncations": sum(snapshot["step_limit"] < protocol["steps_per_eval"]
                                  and snapshot["vm_ticks"] == snapshot["step_limit"]
                                  and snapshot["would_continue"] for snapshot in snapshots),
        "early_vm_halts": sum(snapshot["vm_ticks"] < snapshot["step_limit"] for snapshot in snapshots),
    }
    return row, {"row": row, "archive": archive, "vm_observations": snapshots}


def summarize(rows, bootstrap):
    by_pair = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in (*GROUP, "seed"))
        if row["arm"] in by_pair[key]:
            raise ValueError(f"Repeated arm for pair {key!r}.")
        by_pair[key][row["arm"]] = row

    paired = []
    samples = defaultdict(list)
    for key, arms in sorted(by_pair.items()):
        if set(arms) != {"fixed", "adaptive"}:
            raise ValueError(f"Incomplete seed pair {key!r}.")
        fixed, adaptive = arms["fixed"], arms["adaptive"]
        result = dict(zip((*GROUP, "seed"), key))
        for metric in METRICS:
            a, b = adaptive[metric], fixed[metric]
            difference = a - b if a is not None and b is not None else None
            result[metric] = difference
            samples[(*key[:-1], metric)].append(difference)
        paired.append(result)

    summaries = []
    for key, differences in samples.items():
        defined = np.array([value for value in differences if value is not None], dtype=float)
        low = high = None
        if len(defined) >= 2:
            rng = np.random.default_rng(bootstrap["seed"])
            means = rng.choice(defined, size=(bootstrap["draws"], len(defined)), replace=True).mean(axis=1)
            tail = (1 - bootstrap["confidence"]) / 2
            low, high = map(float, np.quantile(means, [tail, 1 - tail]))
        summaries.append({
            **dict(zip((*GROUP, "metric"), key)),
            "pairs": len(differences), "observed": len(defined), "unobserved": len(differences) - len(defined),
            "positive": int((defined > 0).sum()), "zero": int((defined == 0).sum()),
            "negative": int((defined < 0).sum()),
            "mean_delta": float(defined.mean()) if len(defined) else None,
            "interval_low": low, "interval_high": high,
        })
    return paired, summaries


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def git_revision():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_benchmark(output):
    protocol_bytes = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_bytes)
    verify_protocol(protocol)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output directory for a new benchmark bundle.")
    (output / "protocol.json").write_bytes(protocol_bytes)
    details = output / "runs"
    details.mkdir()
    rows = []
    for condition in conditions(protocol):
        for arm, depth in protocol["depths"].items():
            row, detail = run_arm(protocol, condition, arm, depth)
            filename = "-".join(str(row[field]) for field in (*GROUP, "seed", "arm")) + ".json"
            row["raw_run"] = str(Path("runs") / filename)
            write_json(details / filename, detail)
            rows.append(row)

    paired, summary = summarize(rows, protocol["bootstrap"])
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "paired_deltas.csv", paired)
    write_csv(output / "paired_summary.csv", summary)
    files = {path.relative_to(output).as_posix(): {"bytes": path.stat().st_size,
                                                   "sha256": sha256(path.read_bytes()).hexdigest()}
             for path in sorted(output.rglob("*")) if path.is_file()}
    write_json(output / "manifest.json", {
        "manifest_version": 1, "revision": git_revision(),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "platform": platform.platform(), "zlib": zlib.ZLIB_RUNTIME_VERSION},
        "protocol_sha256": sha256(protocol_bytes).hexdigest(),
        "command": "python3 chaosbf/benchmarks/adaptive_search.py --output <empty-directory>",
        "runs": len(rows), "pairs": len(paired), "files": files,
    })
    print(f"Recorded {len(rows)} runs and {len(paired)} matched seed pairs in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run_benchmark(args.output)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
