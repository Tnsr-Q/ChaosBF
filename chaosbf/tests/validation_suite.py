#!/usr/bin/env python3
"""Measured Python v3 fixtures. Historical reports remain in chaosbf/output/."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chaosbf_v3 import ChaosBFv3


class ValidationSuite:
    """Check observable VM behavior with deterministic inputs."""

    def __init__(self, verbose=True):
        self.verbose = verbose

    def test_free_energy_monotonicity(self, steps=3):
        """Isolate the accumulator instruction after actually sensing the tape."""
        vm = ChaosBFv3("+:;", seed=42, use_pid=False, use_variance_shaping=False)
        vm.run(steps=min(steps, 2))
        energy, entropy, free = vm.E, vm.S, vm.free_energy()
        if steps >= 3:
            vm.step()
        ds = vm.S - entropy
        df = vm.free_energy() - free
        return {
            "test": "free_energy_monotonicity",
            "passed": ds > 0 and vm.E == energy and isclose(df, -vm.T * ds),
            "delta_S": ds, "delta_F": df, "delta_E": vm.E - energy, "T": vm.T,
            "steps_executed": vm.steps_executed,
        }

    def test_learning_credit_limit(self, steps=1000):
        """A single large optimization should exhaust the first window's credit."""
        vm = ChaosBFv3("=" + "+-" * 20, E=200, seed=42, use_pid=False,
                       use_variance_shaping=False)
        limit = 0.05 * vm.E
        vm.run(steps=min(steps, 1000))
        stats = vm.get_stats()
        credits = stats["learning_credit_total"]
        return {
            "test": "learning_credit_limit",
            "passed": (credits == limit and vm.code == ["="]
                       and isclose(vm.E - vm.E_initial, credits)),
            "learn_credits": credits, "limit": limit, "cost_policy": stats["cost_policy"],
            "steps_executed": vm.steps_executed,
        }

    def test_pid_convergence(self, max_steps=6000, tolerance=0.05, genome="{"):
        """Check the observed tail frequency on a fixed seed and target."""
        vm = ChaosBFv3(genome, E=30000, T=0.1, seed=42, use_variance_shaping=False)
        warmup = max_steps * 4 // 5
        vm.run(steps=warmup)
        before = vm.get_stats()
        vm.run(steps=max_steps - warmup)
        after = vm.get_stats()
        trials = after["branch_trials"] - before["branch_trials"]
        hits = after["branch_hits"] - before["branch_hits"]
        rate = hits / trials if trials else None
        target = after["branch_target"]
        return {
            "test": "pid_convergence",
            "passed": (trials >= 200 and after["pid_updates"] > before["pid_updates"]
                       and abs(rate - target) <= tolerance),
            "tail_trials": trials, "tail_hits": hits, "tail_rate": rate,
            "target": target, "tolerance": tolerance, "total_steps": vm.steps_executed,
        }

    def test_metropolis_acceptance(self, steps=1000):
        """Check decision accounting without assuming a universal acceptance rate."""
        vm = ChaosBFv3("+" * 48, T=0.5, seed=42, use_metropolis=True)
        for _ in range(steps):
            vm.mutate_one()
        stats = vm.get_stats()
        accepts = stats["metropolis_accepts"]
        rejects = stats["metropolis_rejects"]
        rate = stats["metropolis_acceptance_rate"]
        return {
            "test": "metropolis_acceptance",
            "passed": (accepts > 0 and rejects > 0 and accepts + rejects == steps
                       and rate == accepts / steps),
            "accepts": accepts, "rejects": rejects, "acceptance_ratio": rate,
            "radius_updates": stats["mutation_radius_updates"],
        }

    def run_all_tests(self):
        results = {
            "test1_free_energy": self.test_free_energy_monotonicity(),
            "test2_learning_limit": self.test_learning_credit_limit(),
            "test3_pid_convergence": self.test_pid_convergence(),
            "test4_metropolis": self.test_metropolis_acceptance(),
        }
        if self.verbose:
            for name, result in results.items():
                print(name, "PASS" if result["passed"] else "FAIL", file=sys.stderr)
        passed = sum(r["passed"] for r in results.values())
        total = len(results)
        return {
            "seed": 42,
            "summary": {"total_tests": total, "passed": passed, "failed": total - passed,
                        "pass_rate": passed / total},
            "tests": results,
            "excluded": ["AURORA coverage", "Lyapunov edge-band analysis"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("--verbose", action="store_true")
    verbosity.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    report = ValidationSuite(verbose=args.verbose).run_all_tests()
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
    else:
        print(data)
    return int(report["summary"]["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
