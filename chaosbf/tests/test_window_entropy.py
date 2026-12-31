"""Controlled write fixtures for the opt-in window entropy policy."""
import csv
from math import log2
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from chaosbf_v3 import ChaosBFv3
from grid_archive import read_archive
from zoom_grid_map_elites import ZoomGridMAPElites
from aurora_map_elites import AURORAMAPElites


class WindowEntropy(unittest.TestCase):
    def vm(self, code, **options):
        return ChaosBFv3(code, cost_policy=3, E=200, T=1, seed=0, tape_size=2,
                         use_pid=False, use_variance_shaping=False, **options)

    def test_inverse_and_energy_ledger(self):
        writes = []
        vm = self.vm('+,', observe_write=writes.append)
        for energy, adjustment, base in ((198.5, 0.5, -2), (196.5, -1, -1)):
            before, credit, debit = vm.E, vm.write_energy_credit, vm.write_energy_debit
            vm.step()
            self.assertAlmostEqual(vm.E, energy, places=9)
            self.assertAlmostEqual(writes[-1]['adjustment'], adjustment, places=9)
            self.assertAlmostEqual(vm.E - before, base + vm.write_energy_credit - credit
                                   - (vm.write_energy_debit - debit), places=9)
        self.assertEqual((vm.write_energy_credit, vm.write_energy_debit), (0.5, 1.0))
        legacy = ChaosBFv3('+,', cost_policy=2, E=200, T=1, tape_size=2, seed=0, use_pid=False)
        legacy.step()
        self.assertEqual(legacy.E, 198)
        legacy.step()
        self.assertEqual(legacy.E, 196.5)

    def test_shared_per_tick_fixture(self):
        fixture = Path(__file__).parent / "fixtures" / "window_entropy.csv"
        with fixture.open(newline="") as source:
            cases = list(csv.DictReader(source))
        for policy in (2, 3):
            evidence = []
            vm = ChaosBFv3("+,", cost_policy=policy, E=200, T=1,
                           tape_size=2, seed=0, use_pid=False, use_variance_shaping=False,
                           observe_write=evidence.append)
            for row in (case for case in cases if int(case["policy"]) == policy):
                before = vm.E
                learning = vm.learning_credit_total
                vm.step()
                self.assertEqual(len(evidence), int(row["step"]), "missing write observation")
                write = evidence[-1]
                self.assertAlmostEqual(write["adjustment"], float(row["adjustment"]), places=9)
                if row["delta_entropy"]:
                    self.assertAlmostEqual(write["delta_entropy"], float(row["delta_entropy"]), places=9)
                self.assertAlmostEqual(vm.learning_credit_total - learning, float(row["learning"]), places=9)
                residual = vm.E - before - float(row["base_cost"]) - write["adjustment"]
                self.assertAlmostEqual(residual, float(row["residual"]), places=9)
                self.assertAlmostEqual(vm.E, float(row["energy"]), places=9)

    def test_edges_wrap_noop_branch_and_inverse(self):
        for address in (0, 1):
            vm = self.vm('-.')
            vm.p = address
            vm.step()
            self.assertEqual(vm.M[address], 255)
            vm.write_cell(0)
            self.assertLessEqual(vm.write_energy_credit - vm.write_energy_debit, 0)
        vm = ChaosBFv3('+', cost_policy=3, E=200, T=1, tape_size=1, use_pid=False)
        vm.step()
        self.assertEqual(vm.E, 198)
        events = []
        vm = self.vm(',.', observe_write=events.append)
        vm.step()
        self.assertEqual(events[0]['adjustment'], 0)
        vm.step()
        self.assertEqual(len(events), 1)
        for draw, expected in ((0.0, 1), (1.0, 0)):
            vm = self.vm('{')
            with patch.object(vm.rng, 'random', return_value=draw):
                vm.step()
            self.assertEqual(vm.M[0], expected)
            self.assertEqual(vm.write_energy_credit, 0.5 if expected else 0)

    def test_temperature_cap_and_negative_control(self):
        vm = self.vm('+')
        vm.T = 0.25
        vm.step()
        self.assertAlmostEqual(vm.write_energy_credit, 0.25)
        vm = self.vm('+')
        vm.T = 2
        vm.step()
        self.assertEqual(vm.write_energy_credit, 0.5)
        control = WindowEntropy('test_shared_per_tick_fixture')
        result = unittest.TestResult()
        with patch.object(ChaosBFv3, 'write_cell', return_value=None):
            control.run(result)
        self.assertEqual(len(result.failures), 1)
        self.assertFalse(result.errors)

    def test_fixed_radius_and_old_policy_branch_behavior(self):
        for address in (0, 9, 19):
            events = []
            vm = ChaosBFv3('+', cost_policy=3, E=200, T=1, tape_size=20,
                           seed=0, use_pid=False, w=1, observe_write=events.append)
            vm.p = address
            vm.step()
            length = min(20, address + 9) - max(0, address - 8)
            probability = 1 / length
            entropy = -probability * log2(probability) - (1 - probability) * log2(1 - probability)
            self.assertAlmostEqual(events[0]['delta_entropy'], entropy)
        for policy in (1, 2):
            vm = ChaosBFv3('{', cost_policy=policy, E=200, T=1,
                           tape_size=2, seed=0, use_pid=False)
            with patch.object(vm.rng, 'random', return_value=0):
                vm.step()
            self.assertEqual(vm.E, 197)

    def test_learning_and_sensing_have_separate_ledgers(self):
        vm = self.vm("+=" + "+-" * 20)
        vm.step()
        self.assertEqual(vm.E, 198.5)
        vm.step()
        self.assertEqual(vm.E, 208.5)
        self.assertEqual(vm.learning_credit_total, 10)
        self.assertEqual((vm.write_energy_credit, vm.write_energy_debit), (0.5, 0))

        vm = self.vm("+:;")
        vm.run(3)
        self.assertEqual(vm.S, 1)
        self.assertEqual(vm.E, 198.5)

    def test_grid_policy_roundtrip(self):
        for search in (ZoomGridMAPElites(seed=0, steps_per_eval=5, cost_policy=3),
                       AURORAMAPElites(seed=0, steps_per_eval=5, cost_policy=3)):
            search.run(['+.', '-.'], iterations=1, verbose=False)
            with TemporaryDirectory() as temporary:
                path = Path(temporary) / 'archive.json'
                search.export_grid(path)
                self.assertEqual(read_archive(path).data['contract']['cost_policy'], 3)


if __name__ == '__main__':
    unittest.main()
