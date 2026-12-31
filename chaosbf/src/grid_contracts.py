"""Shared evaluation and normalization contracts for the active grid runners."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from chaosbf_v3 import COST_POLICY, FITNESS_VERSION, ChaosBFv3

MANUAL_AXES = ('branch_target_error', 'info_per_energy', 'entropy_slope', 'volatility')
LATENT_AXES = ('aurora_1', 'aurora_2')
GRID_FEATURE_VERSION = 1


@dataclass(frozen=True)
class Elite:
    genome: str
    fitness: float
    descriptors: np.ndarray
    evaluation_id: int
    parent_id: Optional[int]
    family: int
    emitter: str
    schedule_window: Optional[int]
    vm_ticks: int
    initial_energy: float = 200.0
    initial_temperature: float = 0.5

    def to_dict(self):
        return {**vars(self), 'descriptors': self.descriptors.tolist()}


def champion_order(record: Elite) -> tuple[float, int]:
    return (-record.fitness, record.evaluation_id)


def manual_descriptors(stats):
    fitness = stats['info_per_energy']
    return [
        (stats['branch_rate'] - stats['branch_target']) / 0.3 if stats['branch_count'] else -2.5,
        fitness * 2 - 1,
        stats['entropy_slope'] * 2,
        stats['volatility'] * 10,
    ]


def evaluate_genome(genome, energy, temperature, seed, steps, model, *,
                    use_metropolis=False, use_controller=True, observe_vm=None, observe_mutation=None,
                    cost_policy=COST_POLICY, observe_tick=None, trajectory_stride=10):
    vm = ChaosBFv3(
        genome, E=energy, T=temperature, seed=seed, use_pid=use_controller,
        use_variance_shaping=use_controller, grammar_aware=True, verbose=False,
        cost_policy=cost_policy, use_metropolis=use_metropolis, observe_mutation=observe_mutation,
    )
    vm.run(steps=steps, observe_tick=observe_tick, stride=trajectory_stride)
    stats = vm.get_stats()
    fitness = stats['info_per_energy']
    axes = manual_descriptors(stats)
    if model is not None:
        axes.extend(model.compute_descriptors(vm))
    if observe_vm is not None:
        observe_vm(vm, stats)
    return fitness, np.array(axes), stats['steps']


def evaluation_contract(model, *, use_metropolis=False, use_controller=True, cost_policy=COST_POLICY):
    return {
        'fitness_version': FITNESS_VERSION,
        'feature_version': GRID_FEATURE_VERSION,
        'cost_policy': cost_policy,
        'model': model.reference() if model is not None else None,
        'vm_options': {'use_pid': use_controller, 'use_variance_shaping': use_controller,
                       'grammar_aware': True,
                       'use_metropolis': use_metropolis},
    }


class DescriptorWhitener:
    """Fit population z-scores once; keep cell boundaries fixed for the run."""

    def __init__(self, n_dims: int):
        self.n_dims = n_dims
        self.n_samples = 0

    def fit(self, samples):
        if self.n_samples:
            raise ValueError("Descriptor normalization is already fitted.")
        samples = np.asarray(samples, dtype=float)
        if (samples.ndim != 2 or samples.shape[1] != self.n_dims
                or len(samples) < 2 or not np.isfinite(samples).all()):
            raise ValueError("Provide at least two finite calibration samples with the grid's dimensions.")
        mean = samples.mean(axis=0)
        scale = samples.std(axis=0)
        constant = np.all(samples == samples[0], axis=0)
        mean[constant] = samples[0, constant]
        scale[constant | (scale < 1e-8)] = 1.0
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("Nonfinite descriptor normalization parameters.")
        self.mean, self.scale, self.n_samples = mean, scale, len(samples)

    def whiten(self, descriptors):
        if not self.n_samples:
            raise ValueError("Fit descriptor normalization before inserting evaluations.")
        return (descriptors - self.mean) / self.scale

    def reference(self):
        if not self.n_samples:
            raise ValueError("Descriptor normalization has not been fitted.")
        return {
            'version': 1, 'kind': 'population_zscore', 'samples': self.n_samples,
            'mean': self.mean.tolist(), 'scale': self.scale.tolist(),
        }
