from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from counterfactual import experiment, verify
from lineage_observatory import RunConfig, record_run


class CounterfactualReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = record_run(RunConfig(seed=0, steps=100, offspring=12))
        cls.result = experiment(cls.source, 4, pair_count=3)

    def test_seeded_pair_paths_and_discovery(self):
        result = self.result
        verify(json.loads(json.dumps(result)))
        self.assertEqual(result['edge']['parent_id'], 0)
        self.assertEqual(result['edge']['edit_kind'], 'single')
        self.assertEqual(result['edge']['edits'], [{'position': 19, 'from': '*', 'to': '?'}])
        self.assertEqual(result['discovery']['seed'], 0)
        self.assertEqual([p['seed'] for p in result['pairs']], [10000, 10001, 10002])
        self.assertLess(result['discovery']['delta'], 0)
        self.assertGreater(result['summary']['mean_delta'], 0)
        ticks = 0
        for pair in result['pairs']:
            for role in ('parent', 'child'):
                member = pair[role]
                start, end = member['path'][0], member['path'][-1]
                self.assertEqual(start['genome'], result['edge'][role + '_genome'])
                self.assertEqual(start['seed'], pair['seed'])
                self.assertEqual(start['tick'], 0)
                self.assertEqual(end['tick'], member['ticks'])
                self.assertEqual(end['stats']['info_per_energy'], member['fitness'])
                self.assertIsNotNone(end['halt_reason'])
                ticks += member['ticks']
        self.assertEqual(ticks, result['summary']['vm_ticks'])

    def test_changed_selection_and_unchanged_genome(self):
        same = experiment(self.source, 5, pair_count=3)
        self.assertEqual(same['edge']['edit_kind'], 'unchanged')
        self.assertEqual(same['edge']['edits'], [])
        self.assertEqual(same['summary']['ties'], 3)
        self.assertEqual(same['summary']['mean_delta_interval'], [0, 0])
        multi = experiment(self.source, 7, pair_count=3)
        self.assertEqual(multi['edge']['edit_kind'], 'multiple')
        self.assertEqual(len(multi['edge']['edits']), 2)
        self.assertNotEqual(multi['summary'], self.result['summary'])

    def test_exclusions_and_unverified_ancestry(self):
        for child in (True, -1, 0, 99):
            with self.subTest(child=child), self.assertRaises(ValueError):
                experiment(self.source, child, pair_count=1)
        with self.assertRaisesRegex(ValueError, 'discovery seed'):
            experiment(self.source, 4, first_seed=0)
        altered = deepcopy(self.source)
        altered['archive']['evaluations'][4]['genome'] = '+.'
        with self.assertRaisesRegex(ValueError, 'discovery search'):
            experiment(altered, 4, pair_count=1)

    def test_reject_inconsistent_data(self):
        for key, change in (
            ('summary', lambda r: r['summary'].update(wins=99)),
            ('pairs', lambda r: r['pairs'][1]['child']['path'][1]['stats'].update(energy=1e7)),
            ('discovery', lambda r: r['discovery']['parent'].update(ticks=0)),
            ('recording_sha256', lambda r: r.update(recording_sha256='0' * 64)),
            ('edge', lambda r: r['edge'].update(parent_id=1)),
        ):
            altered = deepcopy(self.result)
            change(altered)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                verify(altered)

    def test_safe_fresh_seed_range(self):
        last = 2**53 - 1
        result = experiment(self.source, 4, first_seed=last, pair_count=1)
        verify(json.loads(json.dumps(result)))
        self.assertEqual(result['pairs'][0]['seed'], last)
        for first, count in ((last, 2), (last + 1, 1)):
            with self.subTest(first=first), self.assertRaisesRegex(ValueError, 'safe integer'):
                experiment(self.source, 4, first_seed=first, pair_count=count)
        result['protocol']['first_seed'] = last + 1
        with self.assertRaisesRegex(ValueError, 'safe integer'):
            verify(result)

    def test_recording_source_identity(self):
        altered = deepcopy(self.source)
        del altered['provenance']
        with self.assertRaisesRegex(ValueError, 'provenance'):
            experiment(altered, 4, pair_count=1)
        altered = deepcopy(self.source)
        altered['provenance']['source_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'source digest'):
            experiment(altered, 4, pair_count=1)
        altered = deepcopy(self.source)
        altered['provenance'].update(revision=None, numpy='different version')
        verify(experiment(altered, 4, pair_count=1))
