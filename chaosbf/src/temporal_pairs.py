"""Construct train-only temporal pairs from verified v1 trajectory rows."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
from typing import NamedTuple

import numpy as np

from rng_streams import Stream


class TemporalPair(NamedTuple):
    """Global row indices in TemporalDataset.X, including auxiliary examples."""

    anchor: int
    positive: int
    negatives: tuple[int, ...]


def _split(families, genomes, fraction, rng):
    """Join founder families transitively through identical initial genomes."""
    roots = {}

    def root(family):
        while roots[family] != family:
            roots[family] = roots[roots[family]]
            family = roots[family]
        return family

    owners = {}
    for family, genome in zip(families, genomes, strict=True):
        roots.setdefault(family, family)
        other = owners.setdefault(genome, family)
        roots[root(family)] = root(other)

    components = sorted({root(f) for f in roots})
    if fraction and len(components) < 2:
        raise ValueError("Cannot hold out a family: all families are linked by repeated inputs "
                         "or there is only one family. Use holdout_fraction=0 for training only.")
    count = min(len(components) - 1, math.ceil(len(components) * fraction))
    held = {components[i] for i in rng.permutation(len(components))[:count]}
    mask = np.array([root(f) in held for f in families])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def _positives(row_ids, train, stride):
    """Only consecutive observations from one evaluation can be neighbors."""
    for index in train:
        i = int(index)
        if i + 1 < len(row_ids):
            left, right = row_ids[i:i + 2]
            if left[:3] == right[:3] and right[3] - left[3] == stride:
                yield i


def _sample(anchors, genomes, train, rng):
    # Draw genomes first so long trajectories do not dominate the negative pool.
    rows = defaultdict(list)
    for i in train:
        rows[genomes[i]].append(int(i))
    pool = sorted(rows)
    if len(pool) < 2:
        return
    indices = {g: i for i, g in enumerate(pool)}
    count = min(5, len(pool) - 1)
    for i in anchors:
        own = indices[genomes[i]]
        # Sample without replacement from the pool with one slot removed.
        chosen = rng.choice(len(pool) - 1, size=count, replace=False)
        negatives = []
        for j in chosen:
            candidates = rows[pool[j if j < own else j + 1]]
            negatives.append(candidates[rng.integers(len(candidates))])
        yield TemporalPair(i, i + 1, tuple(negatives))


@dataclass(frozen=True)
class TemporalDataset:
    X: np.ndarray
    row_ids: tuple[tuple[str, int, int, int], ...]
    families: tuple[tuple[str, int], ...]
    genomes: tuple[str, ...]
    train_indices: np.ndarray
    held_out_indices: np.ndarray
    pairs: tuple[TemporalPair, ...]
    skipped_no_negative: int
    seed: int
    stride: int
    trace_length: int
    holdout_fraction: float

    def validate(self):
        """Detect split leakage and corrupted pair indices before training."""
        for indices in (self.train_indices, self.held_out_indices):
            if indices.ndim != 1 or indices.dtype.kind not in "iu":
                raise ValueError("Expected integer row index vectors")
        train, held = set(self.train_indices), set(self.held_out_indices)
        n = len(self.row_ids)
        if (not train or train & held or train | held != set(range(n))
                or len(self.train_indices) + len(self.held_out_indices) != n):
            raise ValueError("Invalid train and held-out row partition")
        for name, values in (("family", self.families), ("genome", self.genomes)):
            if {values[i] for i in train} & {values[i] for i in held}:
                raise ValueError(f"A {name} is shared across splits")
        if self.X.shape != (n, self.trace_length + 10) or not np.isfinite(self.X).all():
            raise ValueError("Invalid temporal feature matrix")
        anchors = set(_positives(self.row_ids, self.train_indices, self.stride))
        n_negatives = min(5, len({self.genomes[i] for i in train}) - 1)
        for i, j, negatives in self.pairs:
            if any(type(k) is not int for k in (i, j, *negatives)):
                raise ValueError("Expected integer pair indices")
            if i not in anchors or j != i + 1 or j not in train:
                raise ValueError("Positive must be the next training observation in the same evaluation")
            anchors.remove(i)
            if (not negatives or len(negatives) != n_negatives or not train.issuperset(negatives)
                    or len({self.genomes[k] for k in (i, *negatives)}) != n_negatives + 1):
                raise ValueError("Negatives must come from distinct other training genomes")
        if (anchors and n_negatives) or self.skipped_no_negative != len(anchors):
            raise ValueError("Incorrect usable or skipped temporal pair count")

    def batches(self, batch_size, *, epoch=0):
        """Shuffle training rows, keeping pairs with their anchor, including the tail."""
        if type(batch_size) is not int or batch_size < 1 or type(epoch) is not int or epoch < 0:
            raise ValueError("Expected a positive batch size and a nonnegative epoch")
        shuffle = Stream.SHUFFLING.generator(self.seed)
        rng = np.random.Generator(shuffle.bit_generator.jumped(epoch))
        order = rng.permutation(self.train_indices)
        by_anchor = {p.anchor: p for p in self.pairs}
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            yield batch, tuple(by_anchor[i] for i in batch if i in by_anchor)

    def manifest(self):
        """Return JSON-ready identities and assigned indices in the unshuffled matrix."""
        from aurora import STATE_FEATURE_ORDER

        self.validate()
        train = set(self.train_indices)
        return {
            "sampler_version": 1, "seed": self.seed, "stride": self.stride,
            "holdout_fraction": self.holdout_fraction,
            "features": {"transform": "aurora_raw_v1", "trace_length": self.trace_length,
                         "order": ["output_tail_bytes", *STATE_FEATURE_ORDER],
                         "float64_le_sha256": sha256(self.X.astype("<f8", copy=False).tobytes()).hexdigest()},
            "row_ids": [list(key) for key in self.row_ids],
            "evaluations": [{"start": i, "family": self.families[i][1], "genome": self.genomes[i],
                             "split": "train" if i in train else "held_out"}
                            for i, key in enumerate(self.row_ids) if key[3] == 0],
            "pairs": [{"anchor": i, "positive": j, "negatives": list(k)} for i, j, k in self.pairs],
            "counts": {"rows": len(self.X), "train_rows": len(train),
                       "held_out_rows": len(self.held_out_indices),
                       "positives": len(self.pairs) + self.skipped_no_negative,
                       "usable_pairs": len(self.pairs), "skipped_no_negative": self.skipped_no_negative,
                       "negative_samples": sum(len(p.negatives) for p in self.pairs)},
        }


def build_dataset(rows, *, stride=10, seed=0, trace_length=50, holdout_fraction=0.2, strict=False):
    """Consume complete ordered evaluations from trajectory.read_trajectory.

    The v1 transform has fixed constants and fits nothing. No model training,
    pair sampling or shuffling occurs before partitioning whole families.
    """
    from aurora import AURORADescriptors

    if type(seed) is not int or seed < 0 or type(stride) is not int or stride < 1:
        raise ValueError("Expected a nonnegative seed and positive stride")
    if type(trace_length) is not int or trace_length < 1:
        raise ValueError("Expected a positive trace length")
    if type(holdout_fraction) not in (float, int) or not 0 <= holdout_fraction < 1:
        raise ValueError("holdout_fraction must be in [0, 1)")

    encoder = AURORADescriptors(trace_length=trace_length, seed=0)
    row_ids, families, genomes, features = [], [], [], []
    seen = set()
    active = None
    for row in rows:
        key = row["run"], row["evaluation_id"], row["seed"]
        tick = row["tick"]
        if tick == 0:
            if active is not None or key in seen:
                raise ValueError("Duplicate or incomplete trajectory evaluation")
            active = key
            seen.add(key)
            family, genome = (row["run"], row["family"]), row["genome"]
        elif active != key or tick <= row_ids[-1][3]:
            raise ValueError("Expected ordered observations from the same trajectory evaluation")
        row_ids.append((*key, tick))
        families.append(family)
        genomes.append(genome)
        features.append(encoder.features_from_observation(row["output"], row["stats"]))
        if row["halt_reason"] is not None:
            active = None

    if not row_ids or active is not None:
        raise ValueError("Expected at least one complete trajectory and no incomplete evaluations")
    rng = Stream.PAIR_GENERATION.generator(seed)
    train, held = _split(families, genomes, holdout_fraction, rng)
    anchors = list(_positives(row_ids, train, stride))
    pairs = tuple(_sample(anchors, genomes, train, rng))
    if strict and not pairs:
        raise ValueError("Strict contrastive mode requires a temporal pair and another training genome")
    data = TemporalDataset(np.stack(features), tuple(row_ids), tuple(families), tuple(genomes),
                           train, held, pairs, len(anchors) - len(pairs), seed, stride, trace_length,
                           holdout_fraction)
    data.validate()
    return data
