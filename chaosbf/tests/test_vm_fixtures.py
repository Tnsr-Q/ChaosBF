"""Cross-check the measured fixtures, including the empty denominators."""

from math import isclose
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chaosbf_v3 import ChaosBFv3


class VMMeasurements:
    """Measured fixtures shared by the positive checks and observation controls."""

    def measure_free_energy_monotonicity(self, steps=3):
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

    def measure_learning_credit_limit(self, steps=1000):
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

    def measure_branch_counts(self, max_steps=6000, genome="{"):
        """Measure real branch events and controller activity on a fixed trace."""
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
            "test": "branch_counts",
            "passed": (trials == max_steps - warmup and trials >= 200 and 0 < hits < trials
                       and after["pid_updates"] > before["pid_updates"]),
            "tail_trials": trials, "tail_hits": hits, "tail_rate": rate,
            "target": target, "pid_updates": after["pid_updates"] - before["pid_updates"],
            "total_steps": vm.steps_executed,
        }

    def measure_metropolis_acceptance(self, steps=1000):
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


class VMFixtures(unittest.TestCase):
    def assert_measurement(self, observation):
        self.observation = observation
        self.assertTrue(observation["passed"], observation)

    def test_measured_entropy(self):
        self.assert_measurement(VMMeasurements().measure_free_energy_monotonicity())

    def test_measured_learning(self):
        self.assert_measurement(VMMeasurements().measure_learning_credit_limit())

    def test_measured_branch_counts(self):
        self.assert_measurement(VMMeasurements().measure_branch_counts())

    def test_measured_proposals(self):
        self.assert_measurement(VMMeasurements().measure_metropolis_acceptance())

    def test_observations_are_required(self):
        suite = VMMeasurements()
        self.assertFalse(suite.measure_free_energy_monotonicity(steps=2)["passed"])
        self.assertFalse(suite.measure_learning_credit_limit(steps=0)["passed"])

        # The previous fixture never executed a branch.
        result = suite.measure_branch_counts(genome="++[>+<-].#")
        self.assertFalse(result["passed"])
        self.assertEqual(result["tail_trials"], 0)
        self.assertIsNone(result["tail_rate"])

        result = suite.measure_metropolis_acceptance(steps=0)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["acceptance_ratio"])

    def test_proposals_use_the_selected_cost_policy(self):
        # Rewrite one move as a decrement. Policy 1 assigns both a static
        # cost of one. Policy 2 charges two for the decrement.
        for policy, accepted in [(1, True), (2, False)]:
            with self.subTest(policy=policy):
                vm = ChaosBFv3(">", seed=0, T=0.5, cost_policy=policy, use_metropolis=True)
                vm.rng.choice = lambda choices: "-"
                vm.rng.random = lambda: 0.5
                self.assertIs(vm.mutate_one(), accepted)
                self.assertEqual(vm.code, ["-" if accepted else ">"])
                stats = vm.get_stats()
                self.assertEqual(stats["metropolis_acceptance_rate"], float(accepted))
                self.assertEqual(stats["energy"], vm.E_initial)
                self.assertEqual(stats["learning_credit_total"], 0)


if __name__ == "__main__":
    unittest.main()
