"""Test the preregistered active and inactive mutation workloads."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "src"))

from active_workloads import PROTOCOL, build_config, experiments
from adaptive_search import run_arm
from chaosbf_v3 import ChaosBFv3


class ActiveWorkloads(unittest.TestCase):
    def test_held_out_seeds_and_preserved_controls(self):
        protocol = json.loads(PROTOCOL.read_text())
        self.assertFalse(set(protocol["held_out_seeds"]) & set(protocol["exploratory_seeds"]))
        self.assertEqual(len(list(experiments(protocol))), 138)
        self.assertEqual(build_config(protocol, "minimal", "short")["founders"], ["+.", "+.>.", ".+.++", "+++."])

    def test_positive_gated_radius_window(self):
        vm = ChaosBFv3("*" * 100, E=10000, T=0.5, seed=200, use_metropolis=True)
        observations = []
        vm.observe_mutation = lambda size, accepted, changed: observations.append((size, accepted, changed))
        vm.run(2000)
        self.assertGreaterEqual(vm.mutation_radius_updates, 1)
        self.assertGreater(sum(changed for _, _, changed in observations), 0)
        self.assertTrue(any(size > 1 for size, _, _ in observations))
        self.assertEqual(len(observations), vm.metropolis_accepts + vm.metropolis_rejects)
        ungated = ChaosBFv3("*" * 100, E=10000, T=0.5, seed=200, use_metropolis=False)
        ungated.run(2000)
        self.assertEqual(ungated.metropolis_rejects, 0)
        self.assertEqual(ungated.mutation_radius_updates, 0)

    def test_minimal_inactive_controller(self):
        protocol = json.loads(PROTOCOL.read_text())
        config = build_config(protocol, "minimal", "short")
        config["offspring_budget"] = 5
        row, _ = run_arm(config, ("held_out", "offspring_count", "minimal_short_controller_on",
                                 0, {"controller": True, "metropolis": True, "emitter": "curriculum"}),
                         "fixed", 0)
        self.assertEqual(row["branch_trials"], 0)
        self.assertEqual(row["pid_updates"], 0)


if __name__ == "__main__":
    unittest.main()
