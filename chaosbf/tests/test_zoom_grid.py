"""Regression checks for adaptive grid history and offspring selection."""

import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aurora import AURORADescriptors
from chaosbf_v3 import ChaosBFv3
from zoom_grid_map_elites import EmitterCurriculum, ZoomGridMAPElites


FOUNDERS = ['+.', '+.>.', '.+.++', '+++.']


def measured(fitness, coords):
    return fitness, np.array(coords, dtype=float), 2


class GridRefinement(unittest.TestCase):
    def assert_archive(self, search):
        ids = []
        for path, leaf in search.leaves.items():
            self.assertEqual(path, leaf.path)
            self.assertNotIn(path, search._splits)
            best = min(leaf.history, key=lambda e: (-e.fitness, e.evaluation_id))
            self.assertIs(leaf.champion, best)
            for record in leaf.history:
                ids.append(record.evaluation_id)
                point = search._index_coordinates(record.fitness, record.descriptors)
                located, _ = search._locate(search._coarse_coords(point), point)
                self.assertEqual(located, path)
        self.assertEqual(sorted(ids), list(range(search.evaluations)))

    def test_sparse_bins_edges_and_lossless_nested_splits(self):
        for bins in (1, 3, 4, 7):
            with self.subTest(bins=bins):
                search = ZoomGridMAPElites(initial_bins=bins, max_depth=2,
                                           occupancy_threshold=2, seed=0)
                records = [
                    measured(2, [-3] * 4),
                    measured(2, [-1e300] * 4),
                    measured(1, [-3] * 4),
                    measured(0, [3] * 4),
                    measured(-1, [1e300] * 4),
                    measured(0, [3] * 4),
                ]
                with patch.object(search, '_evaluate', side_effect=records):
                    for _ in records:
                        search.add_to_grid('+.')
                        self.assert_archive(search)
                self.assertEqual(search.get_best_elite().evaluation_id, 0)
                self.assertEqual(search.subdivisions, 3 if bins == 1 else 4)
                self.assertEqual(len(search.leaves), 2)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'grid.json'
                    search.export_grid(path)
                    data = json.loads(path.read_text())
                self.assertEqual(data['schema_version'], 3)
                self.assertEqual(data['stats']['vm_ticks'], 12)
                self.assertEqual(data['stats']['logical_coarse_capacity'], bins ** 4)
                self.assertEqual(data['stats']['occupied_coarse_bins'], min(bins, 2))
                self.assertEqual(data['stats']['occupied_adaptive_leaves'], 2)
                self.assertEqual(data['evaluations'][1]['descriptors'], [-1e300] * 4)

    def test_repeated_child_coordinates_do_not_collide(self):
        search = ZoomGridMAPElites(initial_bins=2, max_depth=2, occupancy_threshold=2)
        for value in (-3, 0):
            with patch.object(search, '_evaluate', return_value=measured(1, [value] * 4)):
                for _ in range(3):
                    search.add_to_grid('+.')
                    self.assert_archive(search)
        self.assertEqual(len(search.leaves), 2)
        paths = list(search.leaves)
        self.assertEqual(paths[0][1:], paths[1][1:])
        self.assertNotEqual(paths[0][0], paths[1][0])

    def test_nonfinite_results_leave_archive_unchanged(self):
        search = ZoomGridMAPElites()
        for bad in (measured(float('inf'), [0] * 4), measured(1, [0, 0, 0, float('nan')])):
            with patch.object(search, '_evaluate', return_value=bad):
                with self.assertRaisesRegex(ValueError, 'finite'):
                    search.add_to_grid('+.')
        self.assertEqual((search.evaluations, search.vm_ticks, search.leaves), (0, 0, {}))

    def test_frozen_aurora_coordinates_match_direct_inference(self):
        model = AURORADescriptors(trace_length=12, seed=42)
        with self.assertRaisesRegex(ValueError, 'trained'):
            ZoomGridMAPElites(n_dims=6, model=model)
        with self.assertRaisesRegex(ValueError, 'trained'):
            ZoomGridMAPElites(n_dims=6)
        model.train(FOUNDERS, steps=60, epochs=2, verbose=False)
        vm = ChaosBFv3(FOUNDERS[1], E=200, T=0.5, seed=0, use_pid=True,
                       use_variance_shaping=True, grammar_aware=True, verbose=False)
        vm.run(60)
        expected = model.ae.encode(model.extract_features(vm).reshape(1, -1))[0]
        search = ZoomGridMAPElites(n_dims=6, model=model, seed=0, steps_per_eval=60)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'model.npz')
            model.save(path)
            loaded = ZoomGridMAPElites(n_dims=6, model_path=path, seed=0, steps_per_eval=60)
            np.testing.assert_array_equal(loaded.evaluate(FOUNDERS[1])[1][-2:], expected,
                                          err_msg="frozen coordinates match direct encoder inference")
            with self.assertRaises(OSError):
                ZoomGridMAPElites(n_dims=6, model_path=str(Path(tmp) / 'missing.npz'))
        model.ae.b_enc2[:] = 1e10
        for _ in range(2):
            np.testing.assert_array_equal(search.evaluate(FOUNDERS[1])[1][-2:], expected)
        model.ae.b_enc2[:] = np.nan
        with self.assertRaisesRegex(ValueError, 'valid'):
            ZoomGridMAPElites(n_dims=6, model=model)

    def test_latent_goal_regions_project_away_manual_axes(self):
        model = AURORADescriptors(seed=0)
        model.train(FOUNDERS, steps=60, epochs=1, verbose=False)
        search = ZoomGridMAPElites(n_dims=6, model=model, initial_bins=2, max_depth=0)
        records = [measured(1, [-2] * 6), measured(1, [2] * 4 + [-2] * 2),
                   measured(1, [2] * 6)]
        with patch.object(search, '_evaluate', side_effect=records):
            for g in FOUNDERS[:3]:
                search.add_to_grid(g)
        self.assertEqual(search.region_visits, {(0, 0): 2, (1, 1): 1})
        self.assertEqual([e.evaluation_id for e in search._goal_pool()], [2])


class OffspringSelection(unittest.TestCase):
    def test_budget_reproducibility_and_lineage(self):
        def run(seed, external):
            random.seed(external)
            np.random.seed(external)
            search = ZoomGridMAPElites(seed=seed, steps_per_eval=60, occupancy_threshold=2,
                                       improvement_delta=0.01)
            search.run(FOUNDERS, iterations=300, verbose=False)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / 'grid.json'
                search.export_grid(path)
                return path.read_bytes()

        for seed in (0, 42):
            with self.subTest(seed=seed):
                export = run(seed, 7)
                self.assertEqual(export, run(seed, 8))
                data = json.loads(export)
                self.assertEqual(data['stats']['evaluations'], 304, 'every requested offspring is evaluated')
                self.assertEqual(len(data['schedule_updates']), 3)
                self.assertEqual(data['config']['goal_region_mode'], 'manual_coarse_fallback')
                records = data['evaluations']
                for record in records[4:]:
                    parent = records[record['parent_id']]
                    self.assertLess(parent['evaluation_id'], record['evaluation_id'])
                    self.assertEqual(parent['family'], record['family'])
                    self.assertEqual(record['schedule_window'], (record['evaluation_id'] - 4) // 100)

    def test_family_balance_sparse_density_and_ties(self):
        search = ZoomGridMAPElites(initial_bins=2, max_depth=0, seed=0)
        points = [[-2] * 4, [2, -2, -2, -2], [-2, 2, -2, -2], [2] * 4]
        with patch.object(search, '_evaluate', side_effect=[measured(1, p) for p in points]):
            search.add_to_grid('+.')
            parent = search.get_best_elite()
            self.assertIs(search._select_parent('goal_aware'), parent)
            search._insert('-.', 200, 0.5, parent, 'lineage', 0)
            search._insert('>.', 200, 0.5, parent, 'lineage', 0)
            search.add_to_grid('<.')

        self.assertEqual(len(search._goal_pool()), 4)
        total = sum(search._select_parent('lineage').family == parent.family for _ in range(4000))
        self.assertAlmostEqual(total / 4000, 0.5, delta=0.03)
        with patch.object(search, '_evaluate', return_value=measured(0, points[0])):
            for _ in range(20):
                search.add_to_grid('+.')
        self.assertEqual({e.evaluation_id for e in search._goal_pool()}, {1, 2, 3})

    def test_curriculum_hysteresis_and_real_mutation_input(self):
        curriculum = EmitterCurriculum()
        for discovery, schedule, mix in [
            (0.0, 'late', (0.2, 0.5, 0.3)),
            (0.05, 'late', (0.2, 0.5, 0.3)),
            (0.06, 'early', (0.4, 0.4, 0.2)),
            (0.01, 'early', (0.4, 0.4, 0.2)),
        ]:
            curriculum.update(discovery)
            self.assertEqual(curriculum.current_schedule, schedule, 'curriculum transitions on discovery rate')
            self.assertEqual(tuple(curriculum.schedules[schedule].values()), mix)

        search = ZoomGridMAPElites(seed=0, initial_bins=10, occupancy_threshold=2)
        genome = '[+]{-.}'
        result = search._mutate(genome, rate=1.0)
        for i, op in enumerate(genome):
            if op in '[]{}':
                self.assertEqual(result[i], op)
            else:
                self.assertNotEqual(result[i], op)

        def fake_evaluation(genome, E, T):
            tick = search.evaluations
            # First window sees replacements and splits. The second sees six new bins.
            coordinate = -3.0 + 0.6 * (tick - 100) if 101 <= tick <= 106 else -3.0
            return measured(tick, [coordinate] * 4)

        with patch.object(search, '_evaluate', side_effect=fake_evaluation):
            search.run([genome], iterations=0, verbose=False)
            parent = search.get_best_elite()
            with patch.object(search, '_mutate', return_value=result) as mutate:
                search.run([], iterations=1, verbose=False)
                mutate.assert_called_once_with(parent.genome)
                self.assertEqual(search.get_best_elite().parent_id, parent.evaluation_id)
            search.run([], iterations=199, verbose=False)
        self.assertGreater(search.subdivisions, 0)
        self.assertEqual([w['discoveries'] for w in search.schedule_updates], [0, 6])
        self.assertEqual([w['next_schedule'] for w in search.schedule_updates], ['late', 'early'])

    def test_empty_founders(self):
        search = ZoomGridMAPElites(seed=0)
        search.run([], iterations=0, verbose=False)
        self.assertIsNone(search.get_best_elite())
        with self.assertRaisesRegex(ValueError, 'founder'):
            search.run([], iterations=1, verbose=False)
        self.assertEqual(search.evaluations, 0)


if __name__ == '__main__':
    unittest.main()
