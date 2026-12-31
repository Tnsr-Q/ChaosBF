"""Opt-in fitness v2 candidate for analysis of unchanged v1 VM trajectories."""

from collections import Counter
from math import log2
import zlib

from chaosbf_v3 import ChaosBFv3, K, ema

FITNESS_V2 = 2
FEATURE_V2 = 2


def output_metrics(output):
    """Measure the current Latin-1 output buffer without changing VM state."""
    raw = output.encode("latin1")
    counts = Counter(raw)
    entropy = -sum((count / len(raw)) * log2(count / len(raw))
                   for count in counts.values()) if raw else 0.0
    savings = max(0, len(raw) - len(zlib.compress(raw, level=9))) if raw else 0
    return {"output_length": len(raw), "distinct_bytes": len(counts), "byte_entropy": entropy,
            "compression_savings": savings, "entropy_bits": entropy * len(raw)}


class ObservedVM(ChaosBFv3):
    """Collect v2 samples at the same points as the unchanged v1 VM."""

    def __init__(self, *args, **kwargs):
        self._candidate_previous = 0.0
        self._candidate_ema = 0.0
        super().__init__(*args, **kwargs)

    def update_temporal_derivatives(self):
        current = output_metrics(self.O)["entropy_bits"]
        self._candidate_ema = ema(current - self._candidate_previous, self._candidate_ema,
                                  self.entropy_slope_alpha)
        self._candidate_previous = current
        super().update_temporal_derivatives()

    def candidate_score(self):
        return self._candidate_ema / max(1.0, self.E_window_used / self.E_window_steps)

    def observation(self):
        return {**output_metrics(self.O), "energy_spent": self.E_initial - self.E,
                "window_energy_change": self.E_window_used,
                "fitness_v1": self.compute_descriptors()["info_per_energy"],
                "fitness_v2": self.candidate_score(), "ticks": self.steps_executed}


def evaluate(genome, *, seed=42, energy=400.0, temperature=0.5, steps=300):
    vm = ObservedVM(genome, E=energy, T=temperature, seed=seed, quiet=True)
    vm.run(steps=steps)
    return vm.observation()
