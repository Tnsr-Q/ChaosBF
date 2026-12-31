"""Regression checks for v3 measurements and isolated random streams (#13)."""

import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import unittest
from contextlib import redirect_stdout

import numpy as np

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
from aurora import AURORADescriptors, TinyAutoencoder
from chaosbf_v3 import ChaosBFv3
from controller_autotune import PIDAutotuner
from edge_band_router import EdgeBandRouter
from zoom_grid_map_elites import ZoomGridMAPElites


TICKS = (0, 20, 49, 50, 99, 100, 101, 200)


class PassiveReads(unittest.TestCase):
    def test_repeated_reads(self):
        for pid in (False, True):
            vm = ChaosBFv3('+.', E=500, seed=42, use_pid=pid)
            for tick in TICKS:
                with self.subTest(pid=pid, tick=tick):
                    vm.run(tick - vm.steps_executed)
                    before = vm.rng.getstate(), vm.E_window_start
                    stats = vm.get_stats()
                    descriptors = vm.compute_descriptors()
                    entropy = vm.sense_entropy()
                    self.assertEqual(stats, vm.snapshot()['stats'])
                    self.assertEqual(descriptors, vm.compute_descriptors())
                    self.assertEqual(entropy, vm.sense_entropy())
                    self.assertEqual(before, (vm.rng.getstate(), vm.E_window_start))
                    self.assertEqual(stats['steps'], tick)
                    missing = {'branching_factor', 'branch_rate', 'lambda_dev'}
                    if 'metropolis_acceptance_rate' in stats:
                        missing.add('metropolis_acceptance_rate')
                    for key, value in stats.items():
                        if key in missing:
                            self.assertIsNone(value, key)
                        else:
                            self.assertTrue(math.isfinite(value), key)
                    self.assertEqual(stats['pid_updates'], 0)
                    if not stats['pid_updates']:
                        for key in ('pid_p', 'pid_i', 'pid_d'):
                            self.assertEqual(stats[key], 0)

    def test_window_rolls_over_without_reads(self):
        vm = ChaosBFv3('+.', E=500, seed=42)
        # Each pair costs three units, so a completed window spends 150.
        vm.run(100)
        self.assertEqual(vm.E_window_start, 350)
        self.assertAlmostEqual(vm.get_stats()['info_per_energy'], -0.6473835075119178)
        vm.step()
        self.assertEqual(vm.get_stats()['info_per_energy'], vm.dK_dt_ema)
        vm.run(99)
        self.assertEqual(vm.E_window_start, 200)
        self.assertEqual(vm.get_stats()['info_per_energy'], vm.dK_dt_ema / 1.5)

    def test_read_frequency_does_not_change_execution(self):
        def simulate(program, seed, pid, reads):
            vm = ChaosBFv3(program, E=5000, seed=seed, use_pid=pid)
            for tick in range(237):
                if tick in reads:
                    vm.get_stats()
                    vm.compute_descriptors()
                    vm.snapshot()
                    vm.sense_entropy()
                vm.step()
            # Snapshot includes output, energy, fitness (info_per_energy) and descriptors.
            return vm.snapshot(), vm.M, vm.rng.getstate(), vm.E_window_start

        for program in ('+.', '{+:;.?!#%.'):
            for seed in (0, 42):
                for pid in (False, True):
                    with self.subTest(program=program, seed=seed, pid=pid):
                        reference = simulate(program, seed, pid, ())
                        for reads in (TICKS, range(237)):
                            self.assertEqual(reference, simulate(program, seed, pid, reads))

    def test_silent_dumps_preserve_instruction_effects(self):
        program = '+.+.#%.'
        silent = ChaosBFv3(program, seed=0)
        loud = ChaosBFv3(program, seed=0, verbose=True)
        output = io.StringIO()
        with redirect_stdout(output):
            silent.run(70)
        self.assertEqual(output.getvalue(), '')
        with redirect_stdout(output):
            loud.run(70)
        self.assertIn('HALT', output.getvalue())
        self.assertEqual(silent.snapshot(), loud.snapshot())
        self.assertEqual(len(silent.O), 1)
        self.assertNotEqual(silent.dK_dt_ema, 0)

        command = [sys.executable, str(SRC / 'chaosbf_v3.py'), program, '--seed', '0', '--steps', '70']
        self.assertEqual(subprocess.check_output(command + ['--quiet']), b'')
        self.assertEqual(json.loads(subprocess.check_output(command + ['--json'])), silent.get_stats())


def seeded_fixture(seed, external):
    """Exercise VM, model training and search in a fresh interpreter."""
    random.seed(external)
    np.random.seed(external)

    def unrelated_draws():
        random.random()
        np.random.random(10)

    unrelated_draws()
    vm = ChaosBFv3('{+:;.?#%', E=500, seed=seed, tape_size=64)
    vm.run(100)
    model = AURORADescriptors(seed=seed)
    unrelated_draws()
    genomes = ['{+:.#%', '{:;.', '+.{', '{.'] * 2
    X = model.collect_training_data(genomes, steps=20, verbose=False)
    model.train(genomes, steps=20, epochs=3, batch_size=2, verbose=False)
    unrelated_draws()
    # Keep this test independent of the grid's separate refinement policy.
    search = ZoomGridMAPElites(seed=seed, steps_per_eval=60, max_depth=0)
    search.run(genomes, iterations=20, verbose=False)
    router = EdgeBandRouter(seed=seed)
    elites = [router.add_elite(g, 1.0, 0.0, -1.0, 1.0, np.zeros(4)) for g in genomes]
    tuner = PIDAutotuner('{', steps_per_eval=60, seed=seed)
    return {
        'vm': vm.snapshot(), 'rng': vm.rng.getstate(),
        'features': X.tolist(), 'losses': model.ae.losses,
        'latent': model.compute_descriptors(vm),
        'search': [(node.champion.genome, node.champion.fitness, node.champion.descriptors.tolist())
                   for node in search.leaves.values()],
        'mutation': search._mutate('+' * 30, rate=0.8),
        'emitters': [search.emitter_curriculum.get_emitter_type() for _ in range(10)],
        'parents': [router.select_parent(elites).genome for _ in range(10)],
        'tuning': tuner.run(generations=2, verbose=False)
    }


class IsolatedStreams(unittest.TestCase):
    def test_evaluation_is_independent_of_search_draws(self):
        search = ZoomGridMAPElites(seed=0, steps_per_eval=100)
        reference = ZoomGridMAPElites(seed=0, steps_per_eval=100)
        first = search.evaluate('{+:;.')
        search._mutate('+' * 30, rate=0.8)
        second = search.evaluate('{+:;.')
        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(search.rng.bit_generator.state, reference.rng.bit_generator.state)

    def test_fresh_processes(self):
        def run(external):
            command = (
                'from test_passive_vm import seeded_fixture, json; '
                f'print(json.dumps([seeded_fixture(s, {external}) for s in (0, 42)], allow_nan=False))'
            )
            stdout = subprocess.check_output([sys.executable, '-c', command], cwd=Path(__file__).parent)
            return json.loads(stdout)

        first = run(7)
        self.assertEqual(first, run(8))
        self.assertNotEqual(first[0]['rng'], first[1]['rng'])
        self.assertNotEqual(first[0]['features'], first[1]['features'])

    def test_reconstruction_training_is_seeded_and_rejects_contrastive_mode(self):
        py_state, np_state = random.getstate(), np.random.get_state()
        models = [TinyAutoencoder(3, seed=0) for _ in range(2)]
        X = np.arange(24).reshape(8, 3) / 24
        with self.assertRaisesRegex(ValueError, 'Contrastive training'):
            models[0].fit(X, use_contrastive=True)
        for model in models:
            model.fit(X, epochs=3, batch_size=2, verbose=False)
        np.testing.assert_array_equal(models[0].encode(X), models[1].encode(X))
        self.assertEqual(py_state, random.getstate())
        np.testing.assert_equal(np_state, np.random.get_state())

    def test_learned_descriptor_reads_do_not_record_samples(self):
        model = AURORADescriptors(seed=0)
        model.train(['+.', '{.'], steps=20, epochs=1, verbose=False)
        vm = ChaosBFv3('{.', seed=0)
        vm.run(20)
        rng_state = vm.rng.getstate()
        self.assertEqual(model.compute_descriptors(vm), model.compute_descriptors(vm))
        self.assertEqual(model.latent_samples, [])
        self.assertEqual(rng_state, vm.rng.getstate())


if __name__ == '__main__':
    unittest.main()
