#!/usr/bin/env python3
"""Fixed-grid MAP-Elites with optional frozen AURORA coordinates."""

import argparse
from zipfile import BadZipFile

import numpy as np

from aurora import AURORADescriptors
from chaosbf_v3 import COST_POLICY, MUTATION_CHOICES, _COST_POLICIES
from grid_archive import ARCHIVE_VERSION, write_archive
from grid_contracts import (
    LATENT_AXES, MANUAL_AXES, DescriptorWhitener, Elite, champion_order,
    evaluate_genome, evaluation_contract,
)
from rng_streams import Stream
from trajectory import add_trajectory_arguments, record_trajectories


class AURORAMAPElites:
    def __init__(self, aurora_model_path=None, bins_per_dim=16, steps_per_eval=2000,
                 seed=None, use_whitening=True, use_adaptive_emitters=True, cost_policy=COST_POLICY,
                 *, recorder=None):
        if bins_per_dim < 1 or steps_per_eval < 1:
            raise ValueError("Grid bins and evaluation steps must be positive.")
        if type(cost_policy) is not int or cost_policy not in _COST_POLICIES:
            raise ValueError("Unknown cost policy.")
        self.cost_policy = cost_policy
        self.bins_per_dim = bins_per_dim
        self.steps_per_eval = steps_per_eval
        self.seed = seed if seed is not None else np.random.SeedSequence().entropy
        self.rng = Stream.SELECTION.generator(self.seed)
        self.mutation_rng = Stream.MUTATION.generator(self.seed)
        self.use_adaptive_emitters = use_adaptive_emitters
        self._model = None
        if aurora_model_path is not None:
            model = AURORADescriptors(seed=0)
            model.load(aurora_model_path)
            self._model = model.frozen_snapshot()
        self.axes = MANUAL_AXES + (LATENT_AXES if self._model else ())
        self.whitener = DescriptorWhitener(len(self.axes)) if use_whitening else None
        self.grid = {}
        self.history = {}
        self.evaluations = 0
        self.improvements = 0
        self.offspring_evaluations = 0
        self.window_improvements = 0
        self.mutation_radius = 0.1

        self.recorder = recorder
        if recorder is not None:
            recorder.bind_grid(self)

    def _evaluate(self, genome, E, T, evaluation_id=None, family=None):
        tracing = {}
        if self.recorder is not None and evaluation_id is not None:
            tracing = self.recorder.options(evaluation_id, family, self.steps_per_eval)
        return evaluate_genome(genome, E, T, self.seed, self.steps_per_eval, self._model,
                               cost_policy=self.cost_policy, **tracing)

    def evaluate(self, genome, E=200.0, T=0.5):
        """Measure a genome without inserting it into the grid."""
        fitness, descriptors, _ = self._evaluate(genome, E, T)
        return fitness, descriptors

    def _insert(self, genome, E, T, measurement, parent=None):
        fitness, descriptors, ticks = measurement
        if not np.isfinite(fitness) or not np.isfinite(descriptors).all():
            raise ValueError("Evaluation must produce finite fitness and coordinates.")
        point = self.whitener.whiten(descriptors) if self.whitener else descriptors
        indices = np.floor((np.clip(point, -3, 3) + 3) / 6 * self.bins_per_dim)
        cell = tuple(np.minimum(indices, self.bins_per_dim - 1).astype(int).tolist())
        evaluation_id = self.evaluations
        descriptors = descriptors.copy()
        descriptors.flags.writeable = False
        record = Elite(
            genome, float(fitness), descriptors, evaluation_id,
            parent.evaluation_id if parent else None,
            parent.family if parent else evaluation_id,
            'random' if parent else 'founder',
            self.offspring_evaluations // 100 if parent else None, ticks, float(E), float(T),
        )
        self.history.setdefault(cell, []).append(record)
        self.evaluations += 1
        if cell not in self.grid or champion_order(record) < champion_order(self.grid[cell]):
            self.grid[cell] = record
            self.improvements += 1
            return True
        return False

    def add_to_grid(self, genome, E=200.0, T=0.5):
        """Insert a founder after fitting calibration when whitening is enabled."""
        return self._insert(genome, E, T, self._evaluate(genome, E, T, self.evaluations))

    def run(self, initial_genomes, iterations=1000, E=200.0, T=0.5, verbose=True):
        if iterations < 0 or (iterations and not initial_genomes and not self.grid):
            raise ValueError("Use nonnegative iterations and supply a founder or existing champion.")
        # Whitening needs all founder measurements before the first insertion.
        founders = [(genome, self._evaluate(genome, E, T, eid))
                    for eid, genome in enumerate(initial_genomes, start=self.evaluations)]
        if self.whitener and not self.whitener.n_samples:
            self.whitener.fit([measurement[1] for _, measurement in founders])
        for genome, measurement in founders:
            self._insert(genome, E, T, measurement)
        for _ in range(iterations):
            champions = list(self.grid.values())
            parent = champions[self.rng.integers(len(champions))]
            genome = self._mutate(parent.genome, self.mutation_radius)
            measurement = self._evaluate(genome, E, T, self.evaluations, parent.family)
            self.window_improvements += self._insert(genome, E, T, measurement, parent)
            self.offspring_evaluations += 1
            if self.offspring_evaluations % 100 == 0:
                if self.use_adaptive_emitters:
                    rate = self.window_improvements / 100
                    if rate < 0.01:
                        self.mutation_radius = min(0.3, self.mutation_radius * 1.1)
                    elif rate > 0.05:
                        self.mutation_radius = max(0.05, self.mutation_radius * 0.9)
                self.window_improvements = 0
        if verbose:
            print(f"Evaluations: {self.evaluations}, occupied cells: {len(self.grid)}")

    def _mutate(self, genome, rate):
        code = list(genome)
        for index, op in enumerate(code):
            if op in MUTATION_CHOICES and self.mutation_rng.random() < rate:
                code[index] = self.mutation_rng.choice(list(MUTATION_CHOICES[op]))
        return ''.join(code)

    def get_best_elite(self):
        return min(self.grid.values(), key=champion_order, default=None)

    def archive_data(self):
        capacity = self.bins_per_dim ** len(self.axes)
        records = sorted((record for group in self.history.values() for record in group),
                         key=lambda record: record.evaluation_id)
        return {
            'schema_version': ARCHIVE_VERSION,
            'runner': 'fixed_grid',
            'contract': evaluation_contract(self._model, cost_policy=self.cost_policy),
            'config': {
                'axes': list(self.axes), 'axis_bounds': [-3.0, 3.0],
                'bins_per_dim': self.bins_per_dim, 'seed': self.seed,
                'steps_per_eval': self.steps_per_eval,
                'normalization': self.whitener.reference() if self.whitener else None,
                'adaptive_mutation_radius': self.use_adaptive_emitters,
            },
            'stats': {
                'evaluations': self.evaluations, 'offspring_evaluations': self.offspring_evaluations,
                'vm_ticks': sum(record.vm_ticks for record in records),
                'grid_size': len(self.grid), 'coverage': len(self.grid) / capacity,
                'logical_cell_capacity': capacity, 'improvements': self.improvements,
            },
            'leaves': [
                {'cell_id': [cell], 'champion_id': self.grid[cell].evaluation_id,
                 'evaluation_ids': [record.evaluation_id for record in self.history[cell]]}
                for cell in sorted(self.grid)
            ],
            'evaluations': [record.to_dict() for record in records],
        }

    def export_grid(self, filepath):
        write_archive(filepath, self.archive_data())


def main():
    parser = argparse.ArgumentParser(description='Fixed-grid MAP-Elites (4D manual or 6D with AURORA)')
    parser.add_argument('--aurora-model', help='Trained, versioned .npz AURORA model for 6D')
    parser.add_argument('--iterations', type=int, default=500)
    parser.add_argument('--bins', type=int, default=16)
    parser.add_argument('--cost-policy', type=int, choices=sorted(_COST_POLICIES), default=COST_POLICY)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='aurora_map_elites', help='Output prefix')
    add_trajectory_arguments(parser)
    args = parser.parse_args()
    try:
        with record_trajectories(args.trajectory, stride=args.trajectory_stride,
                                 output=f'{args.output}_grid.json') as recorder:
            search = AURORAMAPElites(args.aurora_model, args.bins, args.steps, args.seed,
                                     cost_policy=args.cost_policy, recorder=recorder)
            search.run(['++[>+<-].:{;}{?}^*=@=.#%', ':+[>+<-];.#', '{?}{?}{?}^=v=.#', '*=@=:{;}#%'],
                       iterations=args.iterations)
            search.export_grid(f'{args.output}_grid.json')
    except (OSError, ValueError, TypeError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    best = search.get_best_elite()
    if best:
        print(f"Best elite: {best.genome} (fitness {best.fitness:.4f})")


if __name__ == '__main__':
    main()
