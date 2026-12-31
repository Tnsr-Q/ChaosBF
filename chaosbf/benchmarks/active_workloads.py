#!/usr/bin/env python3
"""Run preregistered active and inactive search workloads."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np

from adaptive_search import run_arm, summarize, write_csv, write_json, git_revision, verify_protocol

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "active_protocol.json"
BASE = HERE / "adaptive_search_protocol.json"


def build_config(protocol, family, horizon):
    base = json.loads(BASE.read_text())
    settings = protocol[horizon]
    base.update(founders=protocol["founders"][family], initial_energy=settings["energy"],
                initial_temperature=settings["temperature"], steps_per_eval=settings["steps"],
                offspring_budget=settings["offspring"], vm_tick_budget=settings["tick_budget"],
                initial_bins=protocol["initial_bins"], occupancy_threshold=protocol["occupancy_threshold"],
                improvement_delta=protocol["improvement_delta"])
    verify_protocol(base)
    return base


def experiments(protocol):
    for seed in protocol["exploratory_seeds"]:
        for controller in protocol["controller"]:
            yield ("exploratory", "branch_rich", "short", "offspring_count", seed, controller)
    for seed in protocol["held_out_seeds"]:
        for family in protocol["founders"]:
            for controller in protocol["controller"]:
                for budget in ("offspring_count", "vm_ticks"):
                    yield ("held_out", family, "short", budget, seed, controller)
        for controller in protocol["controller"]:
            for budget in ("offspring_count", "vm_ticks"):
                yield ("held_out", "mutation_rich", "long", budget, seed, controller)


def run(output):
    protocol = json.loads(PROTOCOL.read_text())
    if protocol["version"] != 1:
        raise ValueError("Unsupported active workload protocol.")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Output directory must be empty.")
    (output / "protocol.json").write_bytes(PROTOCOL.read_bytes())
    details = output / "runs"
    details.mkdir()
    rows = []
    for cohort, family, horizon, budget, seed, controller in experiments(protocol):
        config = build_config(protocol, family, horizon)
        options = {"controller": controller, "metropolis": protocol["metropolis"], "emitter": protocol["emitter"]}
        condition = (cohort, budget, f"{family}_{horizon}_{'controller_on' if controller else 'controller_off'}",
                     seed, options)
        for arm, depth in protocol["depths"].items():
            row, detail = run_arm(config, condition, arm, depth)
            records = detail["archive"]["evaluations"]
            offspring = [record for record in records if record["parent_id"] is not None]
            axis_bins = [set() for _ in range(4)]
            edges = np.linspace(-3, 3, protocol["initial_bins"] + 1)[1:-1]
            for record in records:
                bins = np.searchsorted(edges, np.clip(record["descriptors"], -3, 3), side="right")
                for axis, value in zip(axis_bins, bins, strict=True):
                    axis.add(int(value))
            row["family"] = family
            row["horizon"] = horizon
            row["axis_bin_occupancy"] = [len(axis) for axis in axis_bins]
            row["unchanged_outer"] = sum(record["genome"] == records[record["parent_id"]]["genome"]
                                         for record in offspring)
            row["founder_lengths"] = [len(genome) for genome in config["founders"]]
            founder_bins = set()
            for record in records[:len(config["founders"])]:
                founder_bins.add(tuple(np.searchsorted(edges, np.clip(record["descriptors"], -3, 3), side="right")))
            row["initial_occupied_bins"] = len(founder_bins)
            filename = "-".join(map(str, (cohort, family, horizon, budget, seed, int(controller), arm))) + ".json"
            row["raw_run"] = str(Path("runs") / filename)
            write_json(details / filename, detail)
            rows.append(row)
    audit = [row for row in rows if row["cohort"] == "exploratory" and row["controller_enabled"]]
    if (len(audit) != 10 or sum(row["branch_trials"] for row in audit) != 15583
            or sum(row["pid_updates"] for row in audit) != 2862):
        raise ValueError("Exploratory branch and PID audit did not reproduce.")
    inactive = [row for row in rows if row["family"] == "minimal"]
    if any(row["branch_trials"] or row["pid_updates"] for row in inactive):
        raise ValueError("Minimal founder inactive controller control changed.")
    long_runs = [row for row in rows if row["horizon"] == "long"]
    if not any(row["radius_changes"] and any(int(size) > 1 for size in row["vm_proposal_edit_sizes"])
               for row in long_runs):
        raise ValueError("Long mutation workload did not activate radius and multi-site edits.")
    bootstrap = {"seed": protocol["bootstrap_seed"], "draws": protocol["bootstrap_draws"], "confidence": 0.95}
    paired, summary = summarize(rows, bootstrap)
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "paired_deltas.csv", paired)
    write_csv(output / "paired_summary.csv", summary)
    files = {p.relative_to(output).as_posix(): {"sha256": sha256(p.read_bytes()).hexdigest(),
                                                   "bytes": p.stat().st_size}
             for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "manifest.json", {"revision": git_revision(), "python": platform.python_version(),
                                           "numpy": np.__version__, "runs": len(rows),
                                           "command": "python3 chaosbf/benchmarks/active_workloads.py --output <empty-directory>",
                                           "files": files})
    print(f"Completed {len(rows)} runs and {len(paired)} seed pairs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
