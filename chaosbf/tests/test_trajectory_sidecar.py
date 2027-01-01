"""Integration and corruption controls for archive-bound trajectory recordings."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aurora import AURORADescriptors
from aurora_map_elites import AURORAMAPElites
from chaosbf_v3 import ChaosBFv3
from grid_archive import read_archive
from lineage_observatory import FOUNDERS, RunConfig, record_run
from rng_streams import Stream
from trajectory import read_trajectory, record_trajectories
from zoom_grid_map_elites import ZoomGridMAPElites


class SidecarTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.archive = Path(folder.name) / 'grid.json'
        self.trace = Path(folder.name) / 'trace.jsonl'

    def trial(self, runner, seed, policy, stride):
        states = []
        run = ChaosBFv3.run

        def capture(vm, *args, **kwargs):
            result = run(vm, *args, **kwargs)
            states.append((vm.snapshot(), bytes(vm.M), vm.bytes_emitted, vm.rng.getstate()))
            return result

        path = self.trace.with_suffix('.jsonl.gz') if stride == 10 else self.trace
        with record_trajectories(path if stride else None, stride=stride) as recorder:
            options = dict(seed=seed, steps_per_eval=35, cost_policy=policy, recorder=recorder)
            with patch.object(ChaosBFv3, 'run', capture):
                if runner is AURORAMAPElites:
                    grid = runner(**options)
                    grid.run(FOUNDERS, iterations=3, verbose=False)
                else:
                    grid = runner(**options, use_metropolis=True)
                    grid.run(FOUNDERS, vm_tick_budget=211, verbose=False)
            grid.export_grid(self.archive)
        archive = read_archive(self.archive).data
        self.assertEqual(len(states), len(archive['evaluations']))
        if stride:
            rows = list(read_trajectory(path, archive))
            starts = [row for row in rows if row['tick'] == 0]
            self.assertEqual([r['evaluation_id'] for r in starts], list(range(len(states))))
            self.assertEqual([r['family'] for r in starts], [r['family'] for r in archive['evaluations']])
            self.assertEqual(sum(r['halt_reason'] is not None for r in rows), len(states))
            if runner is ZoomGridMAPElites:
                self.assertEqual((starts[-1]['step_cap'], rows[-1]['tick']), (1, 1))
            for row in rows:
                if row['tick'] == 0:
                    tape = bytearray(row['initial_tape']['length'])
                for index, value in row.get('tape_changes', []):
                    tape[index] = value
                if row['halt_reason']:
                    snapshot, expected, emitted, _ = states[row['evaluation_id']]
                    self.assertEqual(bytes(tape), expected)
                    self.assertEqual(row['stats'], snapshot['stats'])
                    self.assertEqual(row['bytes_emitted'], emitted)
        return self.archive.read_bytes(), states, grid.rng.bit_generator.state, grid.mutation_rng.bit_generator.state

    def test_grid_neutrality(self):
        for runner in (AURORAMAPElites, ZoomGridMAPElites):
            for seed in (0, 42):
                for policy in (2, 3):
                    with self.subTest(runner=runner, seed=seed, policy=policy):
                        baseline = self.trial(runner, seed, policy, None)
                        for stride in (1, 10):
                            self.assertEqual(self.trial(runner, seed, policy, stride), baseline)

    def test_side_streams_and_observatory_are_independent(self):
        config = RunConfig(seed=0, steps=27, offspring=3)
        expected = record_run(config)
        draws = [stream.generator(0).bytes(64) for stream in Stream]
        self.assertEqual(len(set(draws)), len(Stream))
        with record_trajectories(self.trace) as recorder:
            observed = record_run(config, recorder=recorder)
        self.assertEqual(expected, observed)
        self.assertTrue(list(read_trajectory(self.trace, expected['archive'])))

    def test_aurora_reencoding_and_frozen_model(self):
        encoder = AURORADescriptors(trace_length=8, seed=0)
        baseline = encoder.collect_training_data(FOUNDERS, steps=21, verbose=False, cost_policy=3)
        with record_trajectories(self.trace) as recorder:
            recorded = encoder.collect_training_data(FOUNDERS, steps=21, verbose=False,
                                                     cost_policy=3, recorder=recorder)
        np.testing.assert_array_equal(baseline, recorded)
        finals = [row for row in read_trajectory(self.trace) if row['halt_reason']]
        self.assertEqual([row['seed'] for row in finals], list(range(len(FOUNDERS))))
        features = [encoder.features_from_observation(r['output'], r['stats']) for r in finals]
        np.testing.assert_array_equal(baseline, features)

        encoder.train(FOUNDERS, steps=21, epochs=1, verbose=False)
        with record_trajectories(self.trace) as recorder:
            grid = ZoomGridMAPElites(n_dims=6, model=encoder, steps_per_eval=21, seed=42,
                                     use_controller=False, recorder=recorder)
            grid.run(FOUNDERS, iterations=1, E=200, T=1, verbose=False)
        archive = grid.archive_data()
        self.assertTrue(list(read_trajectory(self.trace, archive)))
        archive['contract']['model']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'source archive'):
            next(read_trajectory(self.trace, archive))

    def test_early_halt_and_unarchived_probe(self):
        with record_trajectories(self.trace) as recorder:
            grid = ZoomGridMAPElites(seed=0, steps_per_eval=10, recorder=recorder)
            grid.evaluate('+.')
            grid.add_to_grid('+', E=1)
            grid.add_to_grid('')
            grid.run(['{'], iterations=0, verbose=False)
            grid.add_to_grid('{', E=1)
        rows = list(read_trajectory(self.trace, grid.archive_data()))
        self.assertEqual([(r['tick'], r['halt_reason']) for r in rows if r['halt_reason']],
                         [(1, 'energy_exhausted'), (0, 'empty_genome'), (10, 'step_cap'), (1, 'energy_exhausted')])
        self.assertTrue(all(r['output'] == '' and r['bytes_emitted'] == 0 for r in rows))
        self.assertIsNone(rows[1]['stats']['branch_rate'])
        self.assertEqual(rows[-1]['stats']['branch_trials'], 1)
        self.assertEqual(rows[-1]['stats']['branch_rate'], 0.0)

    def test_corruptions_fail_before_yield_even_with_recomputed_checksum(self):
        with record_trajectories(self.trace, run_id='trial') as recorder:
            grid = ZoomGridMAPElites(seed=0, steps_per_eval=12, recorder=recorder)
            grid.run(['+.%', '{.'], iterations=0, verbose=False)
        archive = grid.archive_data()
        *original, footer = [json.loads(line) for line in self.trace.read_bytes().splitlines()]
        manifest = json.dumps(footer['manifest'], sort_keys=True, separators=(',', ':')).encode()
        for name, change in {
            'cross-run': lambda r: r[-1].update(run='other'),
            'boolean ID': lambda r: r[0].update(evaluation_id=False),
            'seed': lambda r: r[1].update(seed=42),
            'duplicate': lambda r: r.insert(1, r[0]),
            'reordered': lambda r: r.reverse(),
            'missing terminal': lambda r: r.pop(),
            'post-halt': lambda r: r.append(dict(r[-1], tick=13)),
            'family': lambda r: r[0].update(family=1),
            'wrong cap': lambda r: r[0].update(step_cap=11),
            'changed tape': lambda r: r[1].update(tape_changes=[[0, 200]]),
            'nonfinite': lambda r: r[1]['stats'].update(energy=float('nan')),
            'changed score': lambda r: r[-1]['stats'].update(info_per_energy=1e7),
            'wrong genome': lambda r: r[0].update(genome='-'),
            'wrong reason': lambda r: r[-1].update(halt_reason=None),
        }.items():
            with self.subTest(name=name):
                rows = deepcopy(original)
                change(rows)
                body = b''.join(json.dumps(r, separators=(',', ':')).encode() + b'\n' for r in rows)
                footer['sha256'] = sha256(body + manifest).hexdigest()
                self.trace.write_bytes(body + json.dumps(footer).encode() + b'\n')
                with self.assertRaises(ValueError):
                    next(read_trajectory(self.trace, archive))

    def test_invalid_source_truncation_and_failed_publication(self):
        with record_trajectories(self.trace) as recorder:
            grid = ZoomGridMAPElites(seed=0, recorder=recorder, steps_per_eval=3)
            grid.add_to_grid('+')
        original = self.trace.read_bytes()
        snapshot = grid.archive_data()
        grid.run([], iterations=1, verbose=False)
        self.assertTrue(list(read_trajectory(self.trace, snapshot)))
        with self.assertRaisesRegex(ValueError, 'source archive'):
            next(read_trajectory(self.trace, grid.archive_data()))
        with self.assertRaises(ValueError):
            next(read_trajectory(self.trace))
        archive = grid.archive_data()
        archive['evaluations'][0]['evaluation_id'] = True
        with self.assertRaisesRegex(ValueError, 'evaluation_id'):
            next(read_trajectory(self.trace, archive))
        with self.assertRaises(ValueError):
            with record_trajectories(self.trace) as recorder:
                ZoomGridMAPElites(recorder=recorder)
                AURORAMAPElites(recorder=recorder)
        self.assertEqual(original, self.trace.read_bytes())
        self.trace.write_bytes(original[:-10])
        with self.assertRaises(ValueError):
            next(read_trajectory(self.trace, grid.archive_data()))

    def test_implementation_digest_mismatch_is_explicit(self):
        with record_trajectories(self.trace, run_id='digest') as recorder:
            grid = ZoomGridMAPElites(seed=0, recorder=recorder, steps_per_eval=2)
            grid.add_to_grid("+,")
        archive = grid.archive_data()
        expected = list(read_trajectory(self.trace, archive))
        # Simulate a valid earlier recording under a different installation.
        with patch("trajectory._source_digest", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "implementation digest"):
                next(read_trajectory(self.trace, archive))
            with self.assertWarnsRegex(RuntimeWarning, "implementation digest"):
                self.assertEqual(expected, list(read_trajectory(
                    self.trace, archive, allow_source_mismatch=True)))

    def test_collection_rejects_invalid_caps_before_publication(self):
        self.trace.write_bytes(b"previous")
        model = AURORADescriptors(seed=0)
        for cap in (-1, True, 1.5):
            with self.subTest(cap=cap), self.assertRaisesRegex(ValueError, "steps"):
                with record_trajectories(self.trace) as recorder:
                    model.collect_training_data(["+."], steps=cap, verbose=False, recorder=recorder)
            self.assertEqual(self.trace.read_bytes(), b"previous")
        with record_trajectories(self.trace) as recorder:
            model.collect_training_data(["+."], steps=0, verbose=False, recorder=recorder)
        rows = list(read_trajectory(self.trace))
        self.assertEqual([(row["tick"], row["halt_reason"]) for row in rows], [(0, "step_cap")])
