#!/usr/bin/env python3
"""Sparse, coarse-to-fine MAP-Elites with lossless refinement."""

from dataclasses import dataclass, field
from typing import Dict, Optional
from zipfile import BadZipFile

import numpy as np

from aurora import AURORADescriptors
from chaosbf_v3 import COST_POLICY, MUTATION_CHOICES, _COST_POLICIES
from grid_archive import ARCHIVE_VERSION, write_archive
from grid_contracts import (
    LATENT_AXES, MANUAL_AXES, Elite, champion_order, evaluate_genome, evaluation_contract,
)
from rng_streams import Stream
from trajectory import add_trajectory_arguments, record_trajectories


SCHEDULE_WINDOW = 100
# The first tuple is the full coarse coordinate. Each subsequent tuple gives
# the lower/upper half on every axis at that subdivision.
CellPath = tuple[tuple[int, ...], ...]


@dataclass
class GridNode:
    path: CellPath
    bounds: np.ndarray
    history: list[Elite] = field(default_factory=list)
    champion: Optional[Elite] = None
    lowest_fitness: float = float('inf')

    def add(self, record: Elite) -> bool:
        self.history.append(record)
        self.lowest_fitness = min(self.lowest_fitness, record.fitness)
        if self.champion is None or champion_order(record) < champion_order(self.champion):
            self.champion = record
            return True
        return False


class EmitterCurriculum:
    """
    Emitter curriculum with novelty annealing.

    Early: random 40%, lineage 40%, goal-aware 20%
    Late: random 20%, lineage 50%, goal-aware 30%
    """

    def __init__(self, tau_low: float = 0.01, tau_high: float = 0.05,
                 rng: Optional[np.random.Generator] = None, *, policy: str = "curriculum"):
        if policy not in ("curriculum", "early_mix", "random"):
            raise ValueError("Unknown emitter policy.")
        self.policy = policy
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.rng = rng if rng is not None else np.random.default_rng()

        self.schedules = {
            'early': {'random': 0.4, 'lineage': 0.4, 'goal_aware': 0.2},
            'late': {'random': 0.2, 'lineage': 0.5, 'goal_aware': 0.3},
            'random': {'random': 1.0, 'lineage': 0.0, 'goal_aware': 0.0}
        }

        self.current_schedule = 'random' if policy == 'random' else 'early'

    def update(self, discovery_rate: float):
        """Update schedule based on discovery rate."""
        if self.policy != "curriculum":
            return
        if discovery_rate < self.tau_low:
            self.current_schedule = 'late'
        elif discovery_rate > self.tau_high:
            self.current_schedule = 'early'

    def get_emitter_type(self) -> str:
        """Sample emitter type from current schedule."""
        schedule = self.schedules[self.current_schedule]
        r = self.rng.random()

        if r < schedule['random']:
            return 'random'
        elif r < schedule['random'] + schedule['lineage']:
            return 'lineage'
        else:
            return 'goal_aware'

    def get_config(self) -> Dict:
        """Get current configuration."""
        return {
            'schedule': self.current_schedule,
            **self.schedules[self.current_schedule]
        }


class ZoomGridMAPElites:
    """Adaptive grid with a full coarse coordinate and sparse occupied leaves."""

    def __init__(
        self,
        n_dims: int = 4,
        initial_bins: int = 4,
        max_depth: int = 4,
        occupancy_threshold: int = 10,
        improvement_delta: float = 0.1,
        steps_per_eval: int = 2000,
        seed: Optional[int] = None,
        *,
        model: Optional[AURORADescriptors] = None,
        model_path: Optional[str] = None,
        use_metropolis: bool = False,
        cost_policy: int = COST_POLICY,
        use_controller: bool = True,
        emitter_policy: str = "curriculum",
        observe_vm=None,
        observe_mutation=None,
        observe_admission=None,
        recorder=None,
    ):
        if n_dims not in (4, 6):
            raise ValueError("Expected 4 manual dimensions or 6 with a trained model.")
        if (initial_bins < 1 or max_depth < 0 or occupancy_threshold < 1
                or steps_per_eval < 1 or not np.isfinite(improvement_delta)
                or improvement_delta < 0):
            raise ValueError("Invalid grid resolution, refinement threshold or evaluation budget.")
        if (model is not None and model_path is not None
                or n_dims == 4 and (model is not None or model_path is not None)):
            raise ValueError("Supply one AURORA model for 6D mode only.")

        self._model = None
        if n_dims == 6:
            if model_path is not None:
                model = AURORADescriptors(seed=0)
                model.load(model_path)
            if model is None:
                raise ValueError("6D mode requires a trained AURORA model.")
            self._model = model.frozen_snapshot()

        if type(cost_policy) is not int or cost_policy not in _COST_POLICIES:
            raise ValueError("Unknown cost policy.")
        self.cost_policy = cost_policy
        self.use_metropolis = use_metropolis
        self.use_controller = use_controller
        self.observe_mutation = observe_mutation
        self._tick_limit = None
        self.observe_vm = observe_vm
        self.observe_admission = observe_admission
        self.n_dims = n_dims
        self.initial_bins = initial_bins
        self.max_depth = max_depth
        self.occupancy_threshold = occupancy_threshold
        self.improvement_delta = improvement_delta
        self.steps_per_eval = steps_per_eval
        self.seed = seed if seed is not None else np.random.SeedSequence().entropy
        self.rng = Stream.SELECTION.generator(self.seed)
        self.mutation_rng = Stream.MUTATION.generator(self.seed)
        self.emitter_curriculum = EmitterCurriculum(rng=self.rng, policy=emitter_policy)

        self.axis_edges = np.linspace(-3.0, 3.0, initial_bins + 1)
        self.leaves: dict[CellPath, GridNode] = {}
        self._splits: set[CellPath] = set()
        self.region_visits: dict[tuple[int, ...], int] = {}
        self.evaluations = 0
        self.offspring_evaluations = 0
        self.vm_ticks = 0
        self.improvements = 0
        self.run_budgets = []
        self.schedule_updates = []
        self._window_discoveries = 0

        self.recorder = recorder
        if recorder is not None:
            recorder.bind_grid(self)

    def _evaluate(self, genome: str, E: float, T: float, **tracing) -> tuple[float, np.ndarray, int]:
        return evaluate_genome(genome, E, T, self.seed, self.evaluation_step_limit, self._model,
                               use_metropolis=self.use_metropolis, use_controller=self.use_controller,
                               observe_vm=self.observe_vm, observe_mutation=self.observe_mutation,
                               cost_policy=self.cost_policy, **tracing)

    @property
    def evaluation_step_limit(self):
        """Maximum VM ticks for the next evaluation."""
        if self._tick_limit is None:
            return self.steps_per_eval
        return min(self.steps_per_eval, self._tick_limit - self.vm_ticks)

    def evaluate(self, genome: str, E: float = 200.0, T: float = 0.5) -> tuple[float, np.ndarray]:
        """Measure a genome without adding an evaluation to the archive."""
        fitness, descriptors, _ = self._evaluate(genome, E, T)
        self._index_coordinates(fitness, descriptors)
        return fitness, descriptors

    def _index_coordinates(self, fitness: float, descriptors: np.ndarray) -> np.ndarray:
        if (descriptors.shape != (self.n_dims,) or not np.isfinite(descriptors).all()
                or not np.isfinite(fitness)):
            raise ValueError("Expected finite fitness and a finite descriptor on every axis.")
        return np.clip(descriptors, self.axis_edges[0], self.axis_edges[-1])

    def _coarse_coords(self, point: np.ndarray) -> tuple[int, ...]:
        # Searching interior edges makes both global endpoints indexable.
        return tuple(int(i) for i in np.searchsorted(self.axis_edges[1:-1], point, side='right'))

    def _region(self, coarse: tuple[int, ...]) -> tuple[int, ...]:
        return coarse[-2:] if self._model is not None else coarse

    @staticmethod
    def _child(path: CellPath, bounds: np.ndarray, point: np.ndarray):
        mid = bounds.mean(axis=1)
        upper = point >= mid
        child_bounds = np.column_stack((
            np.where(upper, mid, bounds[:, 0]),
            np.where(upper, bounds[:, 1], mid),
        ))
        return path + (tuple(int(bit) for bit in upper),), child_bounds

    def _locate(self, coarse: tuple[int, ...], point: np.ndarray):
        path = (coarse,)
        coords = np.asarray(coarse)
        bounds = np.column_stack((self.axis_edges[coords], self.axis_edges[coords + 1]))
        while path in self._splits:
            path, bounds = self._child(path, bounds, point)
        return path, bounds

    def _split(self, node: GridNode):
        children = {}
        for record in node.history:
            point = np.clip(record.descriptors, self.axis_edges[0], self.axis_edges[-1])
            path, bounds = self._child(node.path, node.bounds, point)
            if path not in children:
                children[path] = GridNode(path, bounds)
            children[path].add(record)

        del self.leaves[node.path]
        self.leaves.update(children)
        self._splits.add(node.path)

    @property
    def subdivisions(self) -> int:
        return len(self._splits)

    def add_to_grid(self, genome: str, E: float = 200.0, T: float = 0.5) -> bool:
        """Evaluate a founder and report whether it became a champion on insertion."""
        return self._insert(genome, E, T)

    def _insert(self, genome: str, E: float, T: float, parent: Optional[Elite] = None,
                emitter: str = 'founder', schedule_window: Optional[int] = None) -> bool:
        tracing = {}
        if self.recorder is not None:
            family = parent.family if parent is not None else self.evaluations
            tracing = self.recorder.options(self.evaluations, family, self.evaluation_step_limit)
        fitness, descriptors, ticks = self._evaluate(genome, E, T, **tracing)
        if self._tick_limit is not None and not 1 <= ticks <= self.evaluation_step_limit:
            raise ValueError("A tick-budget evaluation must progress within the remaining budget.")
        point = self._index_coordinates(fitness, descriptors)
        coarse = self._coarse_coords(point)
        path, bounds = self._locate(coarse, point)
        region = self._region(coarse)
        descriptors = descriptors.copy()
        descriptors.flags.writeable = False
        record = Elite(
            genome, float(fitness), descriptors, self.evaluations,
            parent.evaluation_id if parent is not None else None,
            parent.family if parent is not None else self.evaluations,
            emitter, schedule_window, ticks, float(E), float(T),
        )

        if path not in self.leaves:
            self.leaves[path] = GridNode(path, bounds)
        node = self.leaves[path]
        improved = node.add(record)
        if self.observe_admission is not None:
            self.observe_admission(record, path, improved)
        self.evaluations += 1
        self.vm_ticks += ticks
        self.improvements += improved
        self.region_visits[region] = self.region_visits.get(region, 0) + 1

        count = len(node.history)
        if len(path) - 1 < self.max_depth and (
            count >= self.occupancy_threshold
            or (count > 1 and node.champion.fitness - node.lowest_fitness >= self.improvement_delta)
        ):
            self._split(node)
        return improved

    def _goal_pool(self) -> list[Elite]:
        # Count visits on a fixed grid, independently of adaptive splits. The
        # percentile is over regions represented by the current champion pool.
        regions = {}
        for path, node in self.leaves.items():
            regions.setdefault(self._region(path[0]), []).append(node.champion)
        cutoff = np.percentile([self.region_visits[region] for region in regions], 20)
        return [record for region, records in regions.items()
                if self.region_visits[region] <= cutoff for record in records]

    def _select_parent(self, emitter: str) -> Elite:
        champions = [node.champion for node in self.leaves.values()]
        if not champions:
            raise ValueError("Parent selection requires at least one live champion.")
        if emitter == 'lineage':
            families = {}
            for champion in champions:
                families.setdefault(champion.family, []).append(champion)
            champions = list(families.values())[self.rng.integers(len(families))]
        elif emitter == 'goal_aware':
            champions = self._goal_pool()
        return champions[self.rng.integers(len(champions))]

    def run(self, initial_genomes: list[str], iterations: Optional[int] = None,
            E: float = 200.0, T: float = 0.5, verbose: bool = True, *,
            vm_tick_budget: Optional[int] = None):
        """Run to an offspring count or an exact VM tick budget including founders."""
        if vm_tick_budget is not None:
            if iterations is not None or type(vm_tick_budget) is not int or vm_tick_budget <= 0:
                raise ValueError("Use a positive tick budget in place of an iteration count.")
            if vm_tick_budget < len(initial_genomes) * self.steps_per_eval:
                raise ValueError("A tick budget must cover the full evaluation cap for every founder.")
            # Each tick-budget evaluation must execute at least one tick.
            iterations = vm_tick_budget
        elif iterations is None:
            iterations = 1000
        elif iterations < 0:
            raise ValueError("Iterations must be nonnegative.")
        self._tick_limit = self.vm_ticks + vm_tick_budget if vm_tick_budget is not None else None
        start_evaluations, start_ticks = self.evaluations, self.vm_ticks
        try:
            self._run(initial_genomes, iterations, E, T, verbose)
            self.run_budgets.append({
                'start_evaluation': start_evaluations, 'end_evaluation': self.evaluations,
                'start_ticks': start_ticks, 'end_ticks': self.vm_ticks,
                'tick_budget': vm_tick_budget,
            })
        finally:
            self._tick_limit = None

    def _run(self, initial_genomes, iterations, E, T, verbose):
        if iterations and not initial_genomes and not self.leaves:
            raise ValueError("An offspring run requires at least one founder or archived champion.")
        for genome in initial_genomes:
            self.add_to_grid(genome, E, T)

        for _ in range(iterations):
            if self._tick_limit is not None and self.evaluation_step_limit == 0:
                break
            window = self.offspring_evaluations // SCHEDULE_WINDOW
            emitter = self.emitter_curriculum.get_emitter_type()
            parent = self._select_parent(emitter)
            offspring = self._mutate(parent.genome)
            before = len(self.region_visits)
            self._insert(offspring, E, T, parent, emitter, window)
            self._window_discoveries += len(self.region_visits) - before
            self.offspring_evaluations += 1

            if self.offspring_evaluations % SCHEDULE_WINDOW == 0:
                rate = self._window_discoveries / SCHEDULE_WINDOW
                schedule = self.emitter_curriculum.current_schedule
                self.emitter_curriculum.update(rate)
                self.schedule_updates.append({
                    'window': window, 'discoveries': self._window_discoveries,
                    'discovery_rate': rate, 'schedule': schedule,
                    'next_schedule': self.emitter_curriculum.current_schedule,
                })
                self._window_discoveries = 0
                if verbose:
                    print(f"Offspring: {self.offspring_evaluations}, occupied leaves: "
                          f"{len(self.leaves)}, discovery rate: {rate:.2f}")

        if verbose:
            print(f"Evaluations: {self.evaluations}, VM ticks: {self.vm_ticks}, "
                  f"subdivisions: {self.subdivisions}")

    def _mutate(self, genome: str, rate: float = 0.1) -> str:
        """Replace eligible instructions while preserving structural positions."""
        code = list(genome)
        for i, op in enumerate(code):
            if op in MUTATION_CHOICES and self.mutation_rng.random() < rate:
                choices = MUTATION_CHOICES[op]
                code[i] = choices[self.mutation_rng.integers(len(choices))]
        return ''.join(code)

    def get_best_elite(self) -> Optional[Elite]:
        return min((node.champion for node in self.leaves.values()),
                   key=champion_order, default=None)

    def archive_data(self):
        """Return the full archive before serialization."""
        records = sorted((record for node in self.leaves.values() for record in node.history),
                         key=lambda record: record.evaluation_id)
        coarse_capacity = self.initial_bins ** self.n_dims
        return {
            'schema_version': ARCHIVE_VERSION,
            'runner': 'zoom_grid',
            'contract': evaluation_contract(self._model, use_metropolis=self.use_metropolis,
                                            use_controller=self.use_controller, cost_policy=self.cost_policy),
            'config': {
                'n_dims': self.n_dims,
                'axes': list(MANUAL_AXES + (LATENT_AXES if self._model else ())),
                'axis_bounds': [float(self.axis_edges[0]), float(self.axis_edges[-1])],
                'initial_bins': self.initial_bins,
                'max_depth': self.max_depth,
                'occupancy_threshold': self.occupancy_threshold,
                'improvement_delta': self.improvement_delta,
                'steps_per_eval': self.steps_per_eval,
                'seed': self.seed,
                'goal_region_mode': 'frozen_latent' if self._model else 'manual_coarse_fallback',
                'schedule_window_size': SCHEDULE_WINDOW,
                'emitter_policy': self.emitter_curriculum.policy,
                'run_budgets': [budget.copy() for budget in self.run_budgets],
            },
            'stats': {
                'evaluations': self.evaluations,
                'offspring_evaluations': self.offspring_evaluations,
                'vm_ticks': self.vm_ticks,
                'occupied_coarse_bins': len({path[0] for path in self.leaves}),
                'occupied_adaptive_leaves': len(self.leaves),
                'logical_coarse_capacity': coarse_capacity,
                'logical_leaf_capacity': coarse_capacity + self.subdivisions * (2 ** self.n_dims - 1),
                'improvements': self.improvements,
                'subdivisions': self.subdivisions,
                'n_leaves': len(self.leaves),
                'n_elites': len(self.leaves),
            },
            'schedule_updates': [update.copy() for update in self.schedule_updates],
            'region_visits': [
                {'region': region, 'visits': visits}
                for region, visits in sorted(self.region_visits.items())
            ],
            'leaves': [
                {
                    'level': len(path) - 1,
                    'cell_id': path,
                    'bounds': leaf.bounds.tolist(),
                    'n_elites': 1,
                    'best_fitness': leaf.champion.fitness,
                    'champion_id': leaf.champion.evaluation_id,
                    'evaluation_ids': [record.evaluation_id for record in leaf.history],
                }
                for path, leaf in sorted(self.leaves.items())
            ],
            'evaluations': [record.to_dict() for record in records],
        }
    def export_grid(self, filepath: str):
        """Export the complete archive, including original descriptor values."""
        write_archive(filepath, self.archive_data())


def main():
    """Command-line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Zoom-Grid MAP-Elites')
    parser.add_argument('--iterations', type=int, default=500,
                       help='Number of iterations')
    parser.add_argument('--initial-bins', type=int, default=4,
                       help='Initial bins per dimension')
    parser.add_argument('--max-depth', type=int, default=4,
                       help='Maximum subdivision depth')
    parser.add_argument('--seed', type=int, default=42,
                       help='RNG seed')
    parser.add_argument('--steps', type=int, default=2000, help='VM ticks per evaluation')
    parser.add_argument('--cost-policy', type=int, choices=sorted(_COST_POLICIES), default=COST_POLICY)
    parser.add_argument('--metropolis', action='store_true', help='Gate VM mutation proposals')
    parser.add_argument('--n-dims', type=int, choices=(4, 6), default=4)
    parser.add_argument('--model', help='Trained AURORA .npz model for 6D mode')
    parser.add_argument('--output', default='zoom_grid',
                       help='Output prefix')
    
    add_trajectory_arguments(parser)
    args = parser.parse_args()
    
    # Seed genomes
    seeds = [
        '++[>+<-].:{;}{?}^*=@=.#%',
        ':+[>+<-];.#',
        '{?}{?}{?}^=v=.#',
        '*=@=:{;}#%'
    ]
    
    # Run
    try:
        if args.iterations < 0:
            raise ValueError("Iterations must be nonnegative.")
        output = f'{args.output}_grid.json'
        with record_trajectories(args.trajectory, stride=args.trajectory_stride, output=output) as recorder:
            zgme = ZoomGridMAPElites(
                n_dims=args.n_dims, initial_bins=args.initial_bins, max_depth=args.max_depth,
                steps_per_eval=args.steps, seed=args.seed, model_path=args.model,
                use_metropolis=args.metropolis, cost_policy=args.cost_policy, recorder=recorder,
            )
            zgme.run(initial_genomes=seeds, iterations=args.iterations, verbose=True)
            zgme.export_grid(output)
    except (OSError, TypeError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))

    # Print best
    best = zgme.get_best_elite()
    if best:
        print(f"\nBest elite:")
        print(f"  Genome: {best.genome}")
        print(f"  Fitness: {best.fitness:.4f}")


if __name__ == '__main__':
    main()

