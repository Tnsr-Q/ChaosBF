"""VM proposal, rollback and tuning checks for Python v3."""

import csv
from math import exp, nextafter
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chaosbf_v3 import ChaosBFv3, OPS


class MutationPolicy(unittest.TestCase):
    def test_empty_denominator(self):
        for program in ("", "[]{}", "[x]"):
            vm = ChaosBFv3(program, seed=0, use_metropolis=True)
            state = vm.rng.getstate()
            self.assertIsNone(vm.mutate_one())
            self.assertIsNone(vm.get_stats()["metropolis_acceptance_rate"])
            self.assertEqual((vm.metropolis_accepts, vm.metropolis_rejects), (0, 0))
            self.assertEqual(vm.rng.getstate(), state)
            self.assertEqual(vm.mutation_radius_updates, 0)

    def test_replay_and_edit_distance(self):
        program = "[{" + ";" * 40 + "}]"
        for radius, size in [(0.01, 1), (0.5, 20)]:
            vm = ChaosBFv3(program, seed=42, mutation_radius=radius, grammar_aware=False)
            replay = ChaosBFv3(program, seed=42, mutation_radius=radius)
            for _ in range(100):
                before = vm.code.copy()
                self.assertTrue(vm.mutate_one())
                replay.mutate_one()
                self.assertEqual(vm.code, replay.code)
                self.assertEqual(vm.last_mutation_size, size, "proposal radius sets edit count")
                self.assertEqual(sum(a != b for a, b in zip(before, vm.code)), size)
                self.assertEqual("".join(op for op in vm.code if op in "[]{}"), "[{}]")
                self.assertTrue(all(op in OPS for op in vm.code))
            self.assertEqual(vm.metropolis_accepts, 100)
            self.assertEqual(vm.metropolis_acceptance_rate, 1.0)
            self.assertEqual(vm.mutation_radius_updates, 0)

    def test_uphill_threshold_and_atomic_rollback(self):
        # Two edits from ':' to '>' cost one unit each at T=1.
        threshold = exp(-2)
        for gate, draw, expected in [(True, nextafter(threshold, 0), True),
                                     (True, threshold, False),
                                     (False, threshold, True)]:
            vm = ChaosBFv3("[::::]", T=1, seed=42, mutation_radius=0.5, use_metropolis=gate)
            vm.rng.choice = Mock(return_value=">")
            vm.rng.random = Mock(return_value=draw)
            initial = (vm.E, vm.T, vm.S, vm.M.copy())
            self.assertIs(vm.mutate_one(), expected, "uphill draw controls atomic acceptance")
            self.assertEqual(vm.code.count(">"), 2 if expected else 0)
            if not expected:
                self.assertEqual("".join(vm.code), "[::::]")
            self.assertEqual((vm.E, vm.T, vm.S, vm.M), initial)
            self.assertEqual(vm.last_mutation_size, 2)
            self.assertEqual(vm.mutations, int(expected))
            self.assertEqual((vm.metropolis_accepts, vm.metropolis_rejects),
                             (int(expected), int(not expected)))

    def test_shared_forced_proposals(self):
        fixture = Path(__file__).resolve().parents[2] / "chaosbf_wasm/tests/mutation_decisions.csv"
        with fixture.open(newline="") as source:
            cases = list(csv.DictReader(source))
        self.assertEqual(len(cases), 4)
        for case in cases:
            with self.subTest(case=case):
                accepted = case["accepted"] == "1"
                vm = ChaosBFv3("[::::]", T=float(case["temperature"]), seed=42,
                               mutation_radius=0.5, use_metropolis=case["gate"] == "1")
                vm.rng.sample = Mock(return_value=[1, 2])
                vm.rng.choice = Mock(return_value=">")
                vm.rng.random = Mock(return_value=float(case["draw"]))
                self.assertIs(vm.mutate_one(), accepted)
                self.assertEqual("".join(vm.code), "[>>::]" if accepted else "[::::]")

    def test_nonpositive_cost_skips_draw(self):
        for replacement in ("<", ":"):
            vm = ChaosBFv3(">", seed=0, use_metropolis=True)
            vm.rng.choice = Mock(return_value=replacement)
            vm.rng.random = Mock(side_effect=AssertionError("unexpected acceptance draw"))
            self.assertTrue(vm.mutate_one())
            self.assertEqual(vm.metropolis_accepts, 1)

    def test_tuning_uses_disjoint_windows_including_rejections(self):
        vm = ChaosBFv3(":", seed=42, T=1, use_metropolis=True)
        vm.rng.choice = Mock(return_value=">")
        for window, (accepts, radius) in enumerate([
                (22, 0.09), (23, 0.09), (30, 0.09), (31, 0.099), (0, 0.0891)]):
            for i in range(100):
                # Reset only the code to repeat the same uphill proposal.
                vm.code = [":"]
                vm.rng.random = Mock(return_value=0 if i < accepts else 0.9)
                self.assertEqual(vm.mutation_radius_updates, window)
                self.assertEqual(vm.mutate_one(), i < accepts)
            self.assertEqual(vm.mutation_radius_updates, window + 1)
            self.assertAlmostEqual(vm.mutation_radius, radius)
        self.assertEqual(vm.metropolis_accepts + vm.metropolis_rejects, 500)
        self.assertEqual(vm.metropolis_acceptance_rate, 106 / 500)

    def test_tuning_bounds(self):
        for radius, draw in [(0.01, 0.9), (0.5, 0)]:
            vm = ChaosBFv3(":", T=1, use_metropolis=True, mutation_radius=radius)
            vm.rng.choice = Mock(return_value=">")
            vm.rng.random = Mock(return_value=draw)
            for _ in range(100):
                vm.code = [":"]
                vm.mutate_one()
            self.assertEqual(vm.mutation_radius_updates, 1)
            self.assertEqual(vm.mutation_radius, radius)

    def test_replication_threshold_is_separate_from_burst(self):
        vm = ChaosBFv3(":", T=1, seed=42, use_metropolis=True)
        vm.rng.choice = Mock(return_value=">")
        vm.rng.random = Mock(return_value=0.9)
        vm.E = vm.theta
        self.assertIsNone(vm.replicate())
        self.assertIsNone(vm.metropolis_acceptance_rate)
        vm.E += 1
        self.assertEqual(vm.replicate(), ":")
        self.assertEqual(vm.G, [":"])
        self.assertEqual(vm.replications, 1)
        self.assertEqual(vm.metropolis_rejects, 3)
        self.assertEqual(vm.metropolis_acceptance_rate, 0)
        self.assertEqual(vm.code, [":"])


if __name__ == "__main__":
    unittest.main()
