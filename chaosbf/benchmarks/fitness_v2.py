#!/usr/bin/env python3
"""Compare two frozen scorers on the same VM trajectories and legacy grid cells."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fitness_analysis import ObservedVM, output_metrics


def controls():
    result = []
    for program in ("+:."," ><.".strip()):
        vm = ObservedVM(program, seed=42, E=400, T=0.5, quiet=True)
        for tick in (50, 60, 300):
            vm.run(steps=tick - vm.steps_executed)
            result.append({"program": program, **vm.observation()})
    return result


def synthetic():
    rng = random.Random(42)
    values = {"empty": b"", "constant": b"A" * 21, "periodic": b"AB" * 10 + b"A",
              "counter": bytes(range(21)), "seeded_random": bytes(rng.randrange(256) for _ in range(21))}
    return [{"name": name, "length": length, **output_metrics(data[:length].decode("latin1"))}
            for name, data in values.items()
            for length in ([0] if name == "empty" else [19, 20, 21])]


def archive_comparison(path):
    archive = json.loads(path.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for cell, elite in archive["elites"].items():
        vm = ObservedVM(elite["genome"], seed=42, E=400, T=0.5, quiet=True)
        vm.run(steps=300)
        groups[cell].append({"genome": elite["genome"], **vm.observation()})
    rows = [dict(cell=cell, **record) for cell, records in groups.items() for record in records]
    for version in (1, 2):
        key = f"fitness_v{version}"
        ranking = sorted(range(len(rows)), key=lambda i: (-rows[i][key], rows[i]["cell"]))
        for rank, index in enumerate(ranking, 1):
            rows[index][f"rank_v{version}"] = rank
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "output/aurora_map_elites_grid.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"zlib": zlib.ZLIB_RUNTIME_VERSION, "controls": controls(),
              "synthetic": synthetic(), "archive": archive_comparison(args.archive),
              "archive_provenance": "provided legacy fixed-grid champion archive", "fitness_versions": [1, 2],
              "feature_versions": [1, 2]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(result['archive'])} rescored examples to {args.output}")


if __name__ == "__main__":
    main()
