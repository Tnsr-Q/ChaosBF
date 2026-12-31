"""Cross-check the measured fixtures, including the empty denominators."""

import unittest
from validation_suite import ValidationSuite, ChaosBFv3


class VMFixtures(unittest.TestCase):
    def test_observations_are_required(self):
        suite = ValidationSuite(verbose=False)
        self.assertFalse(suite.test_free_energy_monotonicity(steps=2)["passed"])
        self.assertFalse(suite.test_learning_credit_limit(steps=0)["passed"])

        # The previous fixture never executed a branch.
        result = suite.test_pid_convergence(genome="++[>+<-].#")
        self.assertFalse(result["passed"])
        self.assertEqual(result["tail_trials"], 0)
        self.assertIsNone(result["tail_rate"])

        result = suite.test_metropolis_acceptance(steps=0)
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
