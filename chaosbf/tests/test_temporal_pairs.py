"""Check #43 pairing on replay-verified sidecars and adversarial row assignments."""

from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from aurora import AURORADescriptors
from chaosbf_v3 import ChaosBFv3
from rng_streams import Stream
from temporal_pairs import build_dataset
from trajectory import read_trajectory, record_trajectories, TrajectoryWriter


def observations(genome, family, eid, *, steps=20, run="grid", seed=0, energy=200.0):
    out = StringIO()
    writer = TrajectoryWriter(out, run, eid, start={"family": family, "step_cap": steps})
    vm = ChaosBFv3(genome, seed=seed, E=energy, tape_size=16)
    vm.run(steps=steps, observe_tick=writer, stride=10)
    return [json.loads(s) for s in out.getvalue().splitlines()]


def example():
    with TemporaryDirectory() as folder:
        sidecar = Path(folder) / "demo.jsonl.gz"
        encoder = AURORADescriptors(trace_length=4, seed=0)
        with record_trajectories(sidecar, run_id="demo") as recorder:
            encoder.collect_training_data(["+.", ">.", "-.", "<.", "+."], steps=15,
                                          verbose=False, recorder=recorder)
        return build_dataset(read_trajectory(sidecar), trace_length=4, seed=0, strict=True)


class TemporalPairs(unittest.TestCase):
    def test_only_full_strides_and_exact_feature_layout(self):
        rows = (observations(".", 0, 0, steps=0) + observations("+.", 1, 1, steps=10)
                + observations("{.", 2, 2) + observations(">", 3, 3, energy=3.0))
        data = build_dataset(rows, holdout_fraction=0)
        self.assertEqual([(p.anchor, p.positive) for p in data.pairs], [(1, 2), (3, 4), (4, 5)])
        self.assertEqual(data.row_ids[-1][-1], 3)
        expected = AURORADescriptors(seed=0)
        for row, features in zip(rows, data.X, strict=True):
            np.testing.assert_array_equal(expected.features_from_observation(row["output"], row["stats"]),
                                          features)
        self.assertEqual(data.X[0, 53], -1)
        self.assertTrue(np.all(data.X[2, :5] == np.arange(1, 6) / 255.0))

    def test_repeats_and_transitive_family_overlap(self):
        rows = (observations("+.", 0, 0) + observations("-.", 0, 1)
                + observations("-.", 7, 0, run="other", seed=3)
                + observations(">.", 7, 1, run="other", seed=3)
                + observations(">.", 1, 2))
        with self.assertRaisesRegex(ValueError, "Cannot hold out"):
            build_dataset(rows)
        rows += observations("<.", 2, 3)
        data = build_dataset(rows)
        self.assertEqual(sorted([len(data.held_out_indices), len(data.train_indices)]), [3, 15])
        self.assertIn(set(range(15)), [set(data.train_indices), set(data.held_out_indices)])
        families = list(data.families)
        for i in range(15, 18):
            families[i] = families[0]
        with self.assertRaisesRegex(ValueError, "family is shared"):
            replace(data, families=tuple(families)).validate()
        genomes = list(data.genomes)
        genomes[-3:] = [genomes[0]] * 3
        with self.assertRaisesRegex(ValueError, "genome is shared"):
            replace(data, genomes=tuple(genomes)).validate()

    def test_no_usable_pairs(self):
        with self.assertRaisesRegex(ValueError, "complete trajectory"):
            build_dataset([])
        for rows, skipped in [(observations("+.", 0, 0), 2),
                              (observations("+.", 0, 0) + observations("+.", 0, 1, seed=1), 4),
                              (observations("+.", 0, 0, steps=5) + observations("-", 1, 1, steps=0), 0)]:
            data = build_dataset(rows, holdout_fraction=0)
            self.assertEqual(data.pairs, ())
            self.assertEqual(data.manifest()["counts"]["skipped_no_negative"], skipped)
            with self.assertRaisesRegex(ValueError, "Strict contrastive"):
                build_dataset(rows, holdout_fraction=0, strict=True)

    def test_distinct_negatives_and_invalid_members(self):
        rows = [row for i, genome in enumerate("+-><.%,?:+")
                for row in observations(genome, i, i)]
        data = build_dataset(rows, strict=True)
        for p in data.pairs:
            self.assertEqual(len(p.negatives), 5)
            self.assertEqual(len({data.genomes[i] for i in (p.anchor, *p.negatives)}), 6)
            self.assertTrue(set(p.negatives) <= set(data.train_indices))
        p = data.pairs[0]
        for bad in [p.anchor, p.positive, p.negatives[-1], int(data.held_out_indices[0])]:
            altered = p._replace(negatives=(bad, *p.negatives[1:]))
            with self.assertRaisesRegex(ValueError, "Negatives"):
                replace(data, pairs=(altered, *data.pairs[1:])).validate()

    def test_shuffled_cross_run_positive_is_rejected(self):
        rows = observations("+.", 0, 0) + observations("-.", 0, 0, run="other")
        data = build_dataset(rows, holdout_fraction=0)
        a, b, c, d = data.pairs
        with self.assertRaisesRegex(ValueError, "Positive"):
            replace(data, pairs=(a._replace(positive=c.positive), b, c._replace(positive=a.positive), d)).validate()
        for malformed in (rows[:-1], rows + rows, [rows[0], rows[4], *rows[1:]]):
            with self.assertRaises(ValueError):
                build_dataset(malformed, holdout_fraction=0)

    def test_batch_order_stream_isolation_and_remainder(self):
        rows = observations("{+?.", 0, 0) + observations(".-", 1, 1)
        data = build_dataset(rows, holdout_fraction=0)
        orders = []
        for epoch in (0, 1):
            batches = list(data.batches(4, epoch=epoch))
            self.assertEqual([len(idx) for idx, _ in batches], [4, 2])
            orders.append(np.concatenate([idx for idx, _ in batches]).tolist())
            self.assertEqual(sorted(orders[-1]), data.train_indices.tolist())
            self.assertEqual(sorted(p for _, pairs in batches for p in pairs), list(data.pairs))
            for idx, pairs in batches:
                self.assertTrue(all(p.anchor in idx for p in pairs))
        self.assertNotEqual(*orders)
        Stream.BOOTSTRAP.generator(0).random(10000)
        self.assertEqual(rows, observations("{+?.", 0, 0) + observations(".-", 1, 1))
        self.assertEqual(data.manifest(), build_dataset(rows, holdout_fraction=0).manifest())

    def test_verified_fixture_repeats_in_fresh_processes(self):
        expected = (HERE / "fixtures" / "temporal-pairs-v1.json").read_bytes()
        for _ in range(2):
            current = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--manifest"])
            self.assertEqual(current, expected)


if __name__ == "__main__":
    if sys.argv[1:] == ["--manifest"]:
        print(json.dumps(example().manifest(), indent=2, sort_keys=True))
    else:
        unittest.main()
