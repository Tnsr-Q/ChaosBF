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

    def test_writer_binds_one_vm_even_for_identical_seeds(self):
        stream = io.StringIO()
        writer = TrajectoryWriter(stream, 'run', 0)
        first = ChaosBFv3('+', seed=0, tape_size=8)
        second = ChaosBFv3('+', seed=0, tape_size=8)
        writer(first, None)
        second.step()
        with self.assertRaisesRegex(ValueError, 'VM'):
            writer(second, 'step_cap')
        first.step()
        writer(first, 'step_cap')
        self.assertEqual(len(stream.getvalue().splitlines()), 2)

    def test_invalid_limits_fail_before_observation(self):
        for steps in (1.5, float('nan'), float('inf'), -float('inf'), None):
            for enabled in (False, True):
                with self.subTest(steps=steps, enabled=enabled):
                    vm = ChaosBFv3('+', seed=0)
                    stream = io.StringIO()
                    writer = TrajectoryWriter(stream, 'run', 0) if enabled else None
                    with self.assertRaises(TypeError):
                        vm.run(steps, observe_tick=writer)
                    self.assertEqual(vm.steps_executed, 0)
                    self.assertEqual(stream.getvalue(), '')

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
