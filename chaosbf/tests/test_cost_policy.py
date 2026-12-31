"""Energy and learning-credit regressions for Python v3 (#16)."""

from contextlib import redirect_stdout
import io
import json
from math import log2
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from chaosbf_v3 import ChaosBFv3
from repro_spine import ReproSpine, RunManifest


class CostPolicyTests(unittest.TestCase):
    def test_default_exhaustion_and_halt(self):
        for op, ticks in [("-", 100), ("~", 200)]:
            with self.subTest(op=op):
                direct = ChaosBFv3(op, E=200, seed=42)
                for _ in range(ticks):
                    self.assertTrue(direct.step())
                self.assertEqual(direct.E, 0)
                self.assertEqual(direct.get_stats()["cost_policy"], 2)
                before = direct.snapshot()
                self.assertFalse(direct.step())
                direct.run(1000)
                self.assertEqual(direct.snapshot(), before)
                batch = ChaosBFv3(op, E=200, seed=42)
                batch.run(1000)
                self.assertEqual(batch.snapshot(), before)

        for code, energy in [("", 200), ("~", 0), ("-", -1)]:
            vm = ChaosBFv3(code, E=energy, cost_policy=1)
            before = vm.snapshot()
            self.assertFalse(vm.step())
            vm.run(10)
            self.assertEqual(vm.snapshot(), before)

    def test_legacy_rewards_do_not_count_as_learning(self):
        # A decrement writes zero once per 256 ticks, costing 0.5 each time.
        for op, end in [("-", 200 + 1000 - 3 * 0.5), ("~", 200 + 5000)]:
            vm = ChaosBFv3(op, E=200, seed=42, cost_policy=1)
            vm.run(1000)
            self.assertEqual(vm.steps_executed, 1000)
            self.assertEqual(vm.E, end)
            self.assertEqual(vm.get_stats()["learning_credit_total"], 0)
            self.assertEqual(vm.learns, 0)

    def test_fixed_budget_and_boundary(self):
        # The first '+' spends 2 before the first '=' eliminates cancelling pairs.
        vm = ChaosBFv3("+=" + "+-" * 20, E=200, seed=42)
        vm.run(2)
        self.assertEqual("".join(vm.code), "+=")
        self.assertEqual(vm.E, 200 - 2 + 10)
        self.assertEqual(vm.learning_budget, 10)
        self.assertEqual(vm.learning_credit_total, 10)

        # Simulate a second optimization opportunity in the same window.
        vm.code = list("=" + "+-" * 20)
        vm.ip = 0
        vm.run(997)
        self.assertEqual(vm.steps_executed, 999)
        self.assertEqual(vm.learning_window_start, 0)
        self.assertEqual(vm.learning_energy_gained, 10)
        self.assertEqual(vm.E, 208)
        vm.step()
        self.assertEqual(vm.learning_window_start, 1000)
        self.assertEqual(vm.learning_energy_gained, 0)
        self.assertEqual(vm.learning_budget, 208 * 0.05)
        vm.code = list("=" + "+-" * 20)
        vm.ip = 0
        vm.step()
        self.assertAlmostEqual(vm.learning_credit_total, 10 + 208 * 0.05)
        self.assertAlmostEqual(vm.E, 208 + 208 * 0.05)

    def test_entropy_accumulation(self):
        vm = ChaosBFv3("+:;", E=200, T=0.5, tape_size=2, seed=0,
                       use_pid=False, use_variance_shaping=False)
        self.assertEqual(vm.sense_entropy(), 0)
        vm.run(2)
        self.assertEqual(vm.E, 198)
        self.assertEqual(vm.slocal, log2(2))
        energy, entropy, free = vm.E, vm.S, vm.free_energy()
        vm.step()
        self.assertEqual(vm.E, energy)
        self.assertEqual(vm.S - entropy, 1)
        self.assertEqual(vm.free_energy() - free, -vm.T * (vm.S - entropy))

    def test_manifest_and_cli(self):
        for policy in (1, 2):
            vm = ChaosBFv3("-", cost_policy=policy, seed=0, kp=0.4, ki=0.2,
                           kd=0.1, gamma=0.03)
            with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
                spine = ReproSpine(folder)
                manifest = spine.start_run(vm)
                data = json.loads(Path(spine.manifest_path).read_text())
            self.assertEqual(data["cost_policy"], policy)
            self.assertEqual(data, manifest.to_dict())
            self.assertEqual((manifest.pid_kp, manifest.pid_ki, manifest.pid_kd,
                              manifest.variance_gamma), (0.4, 0.2, 0.1, 0.03))
            del data["cost_policy"]
            self.assertEqual(RunManifest(**data).cost_policy, 1)
            cli = [sys.executable, str(SRC / "chaosbf_v3.py"), "-", "--steps", "1",
                   "--seed", "0", "--cost-policy", str(policy), "--json"]
            stats = json.loads(subprocess.check_output(cli))
            self.assertEqual(stats["cost_policy"], policy)
            self.assertEqual(stats["energy"], 201 if policy == 1 else 198)

    def test_invalid_policy_and_over_cap(self):
        for policy in (0, 4, True, "legacy"):
            with self.assertRaises(ValueError):
                ChaosBFv3("-", cost_policy=policy)
        with self.assertRaises(ValueError):
            ChaosBFv3("=", learning_rate_limit=0.06)


if __name__ == "__main__":
    unittest.main()
