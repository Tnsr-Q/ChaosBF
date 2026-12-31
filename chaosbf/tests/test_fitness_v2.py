"""Scorer controls and preservation of the v1 trajectory."""

from pathlib import Path
import random
import sys
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chaosbf_v3 import ChaosBFv3
from fitness_analysis import ObservedVM, output_metrics


class FitnessV2(unittest.TestCase):
    def test_boundary_controls(self):
        states = {}
        for program in ("+:.", "><."):
            vm = ObservedVM(program, seed=42, E=400, T=0.5, quiet=True)
            for tick in (50, 60, 300):
                vm.run(steps=tick - vm.steps_executed)
                states[program, tick] = vm.observation()
        for tick, expected in ((50, (9.318, 0)), (60, (-5.345, 1.800)), (300, (-0.025, 3.399))):
            self.assertEqual(states["+:.", tick]["energy_spent"], states["><.", tick]["energy_spent"])
            for program, value in zip(("+:.", "><."), expected):
                self.assertAlmostEqual(states[program, tick]["fitness_v1"], value, delta=0.001)
            self.assertGreater(states["+:.", tick]["fitness_v2"], states["><.", tick]["fitness_v2"])
        self.assertTrue(zlib.ZLIB_RUNTIME_VERSION)

    def test_metrics_and_length_boundary(self):
        rng = random.Random(42)
        examples = [b"A"*21, b"AB"*10+b"A", bytes(range(21)),
                    bytes(rng.randrange(256) for _ in range(21))]
        self.assertEqual(output_metrics("")["entropy_bits"], 0)
        for length in (19, 20, 21):
            measured = [output_metrics(value[:length].decode("latin1")) for value in examples]
            self.assertEqual(measured[0]["byte_entropy"], 0)
            self.assertGreater(measured[1]["byte_entropy"], 0.99)
            self.assertGreater(measured[2]["entropy_bits"], measured[1]["entropy_bits"])
            self.assertEqual(measured[2]["output_length"], length)
            self.assertEqual(measured[2]["distinct_bytes"], length)
            self.assertEqual(measured[2]["compression_savings"],
                             max(0, length-len(zlib.compress(examples[2][:length], 9))))

    def test_identical_trajectory_dump_and_partial_energy(self):
        plain = ChaosBFv3("+.+.%", seed=0, use_pid=False, quiet=True)
        vm = ObservedVM("+.+.%", seed=0, use_pid=False, quiet=True)
        for tick in range(1, 21):
            self.assertEqual(plain.step(), vm.step())
            self.assertEqual(plain.snapshot(), vm.snapshot())
            if tick == 5:
                self.assertEqual(vm.O, "")
                self.assertAlmostEqual(vm.candidate_score(), 0.4)
                self.assertEqual(vm.observation()["window_energy_change"], 7)
        self.assertNotEqual(vm._candidate_ema, 0)


if __name__ == "__main__":
    unittest.main()
