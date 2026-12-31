"""Random streams for v3 experiments, separate from VM and model state."""

from enum import IntEnum
from typing import Optional

import numpy as np


class Stream(IntEnum):
    # Stable child IDs let callers construct streams in any order.
    SELECTION = 0
    MUTATION = 1
    DIAGNOSTICS = 2
    TUNING = 3
    ROUTING = 4
    PAIR_GENERATION = 5
    SHUFFLING = 6
    BOOTSTRAP = 7

    def generator(self, seed: Optional[int]) -> np.random.Generator:
        child = np.random.SeedSequence(seed, spawn_key=(self.value,))
        return np.random.default_rng(child)
