"""Report fixed-temperature mutation decisions in 100-proposal windows."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chaosbf_v3 import ChaosBFv3


def sweep(temperature):
    vm = ChaosBFv3("+" * 48, seed=42, T=temperature, use_metropolis=True)
    windows = []
    for _ in range(10):
        before = vm.metropolis_accepts
        radius = vm.mutation_radius
        sizes = set()
        for _ in range(100):
            vm.mutate_one()
            sizes.add(vm.last_mutation_size)
        windows.append({
            "radius": radius,
            "edit_sizes": sorted(sizes),
            "accepted": vm.metropolis_accepts - before,
        })
    stats = vm.get_stats()
    return {
        "temperature": temperature,
        "cost_policy": stats["cost_policy"],
        "accepted": stats["metropolis_accepts"],
        "rejected": stats["metropolis_rejects"],
        "rate": stats["metropolis_acceptance_rate"],
        "updates": stats["mutation_radius_updates"],
        "final_radius": stats["mutation_radius"],
        "windows": windows,
    }


if __name__ == "__main__":
    print(json.dumps([sweep(t) for t in (0.1, 0.5, 1, 2)], indent=2, allow_nan=False))
