import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from chaosbf_v3 import ChaosBFv3
from trajectory import TrajectoryWriter
from trajectory_fixture import write_fixture


class TrajectoryTests(unittest.TestCase):
    def test_recording_neutrality(self):
        for seed in (0, 42):
            options = dict(seed=seed, verbose=False)
            baseline = ChaosBFv3("+.%?{}", **options)
            baseline.run(steps=23)
            for stride in (1, 10):
                with self.subTest(seed=seed, stride=stride):
                    vm = ChaosBFv3("+.%?{}", **options)
                    stream = io.StringIO()
                    vm.run(steps=23, observe_tick=TrajectoryWriter(stream, 'run', 0), stride=stride)
                    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
                    self.assertEqual([row['tick'] for row in rows], sorted(set(range(0, 24, stride)) | {23}))
                    self.assertEqual(rows[-1]['halt_reason'], 'step_cap')
                    self.assertIsNone(rows[0]['stats']['branch_rate'])
                    self.assertEqual(vm.snapshot(), baseline.snapshot())
                    self.assertEqual(vm.rng.getstate(), baseline.rng.getstate())

    def test_buffer_clear_and_early_halt(self):
        stream = io.StringIO()
        vm = ChaosBFv3(".%", seed=42, verbose=False)
        vm.run(steps=20, halt_at_end=True, observe_tick=TrajectoryWriter(stream, 'clear', 1))
        terminal = json.loads(stream.getvalue().splitlines()[-1])
        self.assertEqual((terminal['tick'], terminal['halt_reason']), (2, 'end_of_program'))
        self.assertEqual((terminal['output'], terminal['bytes_emitted']), ('', 1))

    def test_checked_fixture(self):
        stream = io.StringIO()
        write_fixture(stream)
        fixture = Path(__file__).parent / 'fixtures' / 'trajectory-v1.jsonl'
        self.assertEqual(stream.getvalue(), fixture.read_text())

    def test_observation_preserves_range_step_validation(self):
        for bad in (1.5, float("nan"), float("inf")):
            for enabled in (False, True):
                with self.subTest(steps=bad, recording=enabled):
                    vm = ChaosBFv3("+++", seed=0, tape_size=4)
                    out = io.StringIO()
                    writer = TrajectoryWriter(out, "limits", 0) if enabled else None
                    with self.assertRaises(TypeError):
                        vm.run(steps=bad, halt_at_end=True, observe_tick=writer)
                    self.assertEqual((vm.steps_executed, out.getvalue()), (0, ""))

    def test_cannot_splice_a_second_vm_into_an_evaluation(self):
        for seed, size in ((42, 8), (0, 8), (42, 16)):
            with self.subTest(seed=seed, size=size):
                first = ChaosBFv3("+", seed=0, tape_size=8)
                second = ChaosBFv3("+", seed=seed, tape_size=size)
                out = io.StringIO()
                writer = TrajectoryWriter(out, "splice", 0)
                writer(first, None)
                original = out.getvalue()
                second.step()
                with self.assertRaisesRegex(ValueError, "VM"):
                    writer(second, "step_cap")
                self.assertEqual(out.getvalue(), original)
                first.step()
                writer(first, "step_cap")
                self.assertEqual(len(out.getvalue().splitlines()), 2)

    def test_final_tape_and_terminal_annotation(self):
        for program, energy, cap, expected, ticks in (
                ("", 10, 5, "empty_genome", [0]),
                ("+", 10, 0, "step_cap", [0]),
                ("<-.>", 3, 10, "energy_exhausted", [0, 2]),
                ("<-.>", 50, 6, "step_cap", [0, 2, 4, 6])):
            with self.subTest(program=program, cap=cap):
                vm = ChaosBFv3(program, seed=0, E=energy, tape_size=256)
                out = io.StringIO()
                vm.run(steps=cap, stride=2, observe_tick=TrajectoryWriter(out, "end", 0))
                rows = list(map(json.loads, out.getvalue().splitlines()))
                self.assertEqual([r["tick"] for r in rows], ticks)
                self.assertEqual([r["halt_reason"] for r in rows],
                                 [None] * (len(rows) - 1) + [expected])
                tape = rows[0]["initial_tape"]
                for row in rows[1:]:
                    for i, value in row["tape_changes"]:
                        tape[i] = value
                self.assertEqual(tape, vm.M)
                self.assertEqual(rows[-1]["bytes_emitted"], vm.bytes_emitted)

    def test_sparse_tape_changes_include_edges_and_restored_cells(self):
        vm = ChaosBFv3('+', seed=0, tape_size=16)
        stream = io.StringIO()
        writer = TrajectoryWriter(stream, 'run', 0)
        writer(vm, None)
        vm.step()
        vm.M[-1] = 255
        vm.M[7] = 14
        writer(vm, None)
        vm.step()
        vm.M[-1] = 0
        writer(vm, 'step_cap')
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(rows[1]['tape_changes'], [[0, 1], [7, 14], [15, 255]])
        self.assertEqual(rows[2]['tape_changes'], [[0, 2], [15, 0]])
