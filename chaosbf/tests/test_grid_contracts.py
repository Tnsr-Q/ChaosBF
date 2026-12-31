"""Numerical score, archive migration and model compatibility fixtures."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from aurora import AURORADescriptors
from aurora_map_elites import AURORAMAPElites
from chaosbf_v3 import ChaosBFv3, K
from grid_archive import read_archive, write_archive
from grid_contracts import DescriptorWhitener
from zoom_grid_map_elites import ZoomGridMAPElites


FOUNDERS = ['+.', '+.>.', '.+.++', '+++.']


class GridContracts(unittest.TestCase):
    def test_fitness_v1(self):
        for output, expected in [('', 0), ('a', 0), ('ab', 2),
                                 ('ab' * 9 + 'a', 18.962016793573692), ('ab' * 10, 8)]:
            self.assertAlmostEqual(K(output), expected)
        vm = ChaosBFv3('+.+.%', use_pid=False, quiet=True, seed=0)
        vm.run(steps=5)
        self.assertEqual(vm.O, '')
        self.assertEqual(vm.E_window_used, 7)
        self.assertAlmostEqual(vm.get_stats()['info_per_energy'], 0.4)
        vm = ChaosBFv3(':', use_pid=False, seed=0)
        vm.O = 'ab'
        vm.run(steps=10)
        self.assertEqual(vm.E_window_used, 0)
        self.assertAlmostEqual(vm.get_stats()['info_per_energy'], 0.4)
        vm = ChaosBFv3('+', use_pid=False, seed=0)
        vm.O = 'ab'
        vm.run(steps=60)
        self.assertEqual(vm.E_window_used, 120)
        self.assertAlmostEqual(vm.get_stats()['info_per_energy'], 0.4 * 0.8**5 / 1.2)

    def test_frozen_normalization(self):
        whitener = DescriptorWhitener(2)
        whitener.fit([[0, 3], [4, 3]])
        np.testing.assert_allclose(whitener.whiten([[0, 3], [4, 3], [6, 4]]),
                                   [[-1, 0], [1, 0], [2, 1]])
        with self.assertRaisesRegex(ValueError, 'already fitted'):
            whitener.fit([[0, 0], [4, 4]])

    def test_archive_round_trip_and_legacy_inspection(self):
        with TemporaryDirectory() as tmp:
            for search in (AURORAMAPElites(seed=0, steps_per_eval=60),
                           ZoomGridMAPElites(seed=0, steps_per_eval=60)):
                search.run(FOUNDERS, iterations=8, E=140, T=0.7, verbose=False)
                path = Path(tmp) / 'nested' / 'run.json'
                search.export_grid(path)
                archive = read_archive(path)
                self.assertFalse(archive.diagnostics)
                self.assertEqual(archive.data['contract']['cost_policy'], 2)
                self.assertIsNone(archive.data['contract']['model'])
                records = archive.data['evaluations']
                self.assertEqual([record['evaluation_id'] for record in records], list(range(12)))
                self.assertEqual([(r['initial_energy'], r['initial_temperature']) for r in records],
                                 [(140, 0.7)] * 12)
                self.assertTrue(all(r['parent_id'] is not None for r in records[4:]))
                self.assertTrue(list(archive.champions()))
                copy = path.with_name('copy.json')
                write_archive(copy, archive.data)
                self.assertEqual(read_archive(copy), archive)
        legacy = read_archive(ROOT / 'output' / 'aurora_map_elites_grid.json')
        self.assertEqual(len(list(legacy.champions())), 14)
        self.assertTrue(any('parentage' in diagnostic for diagnostic in legacy.diagnostics))

    def test_6d_model_identity_and_validation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'encoder.npz'
            model = AURORADescriptors(trace_length=8, seed=0)
            model.train(FOUNDERS, steps=60, epochs=1, verbose=False)
            model.save(path)
            search = AURORAMAPElites(path, steps_per_eval=60, seed=0)
            search.run(FOUNDERS, iterations=1, verbose=False)
            out = path.with_name('grid.json')
            search.export_grid(out)
            archive = read_archive(out, expected_model=model.reference())
            self.assertEqual(len(archive.data['evaluations'][0]['descriptors']), 6)
            model.ae.b_enc2[0] += 1
            with self.assertRaisesRegex(ValueError, 'does not match'):
                read_archive(out, expected_model=model.reference())
            sidecar = path.with_name('encoder_metadata.json')
            metadata = json.loads(sidecar.read_text())
            for field, value in [('version', 0), ('input_dim', 99), ('feature_order', []),
                                 ('transform', 'unknown'), ('sha256', 'unmatched'),
                                 ('is_trained', False)]:
                sidecar.write_text(json.dumps({**metadata, field: value}))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    AURORAMAPElites(path)
            sidecar.write_text(json.dumps(metadata))
            model.ae.save(path)
            with self.assertRaisesRegex(ValueError, 'sha256'):
                ZoomGridMAPElites(n_dims=6, model_path=path)

    def test_entry_points_from_other_working_directory(self):
        with TemporaryDirectory() as tmp:
            for runner in ('aurora_map_elites', 'zoom_grid_map_elites'):
                result = subprocess.run(
                    [sys.executable, str(ROOT / 'src' / f'{runner}.py'),
                     '--iterations', '2', '--steps', '60', '--output', f'nested/{runner}'],
                    cwd=tmp, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                archive = read_archive(Path(tmp) / 'nested' / f'{runner}_grid.json')
                self.assertEqual(len(archive.data['evaluations']), 6)


if __name__ == '__main__':
    unittest.main()
