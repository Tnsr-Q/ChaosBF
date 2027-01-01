"""Selection, pairing and search-level inference for the frozen mutation experiment."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from independent_mutations import (
    PROTOCOL, aggregate, analyze, endpoint, estimate, schedule, search, select, summarize_panels,
)
from lineage_observatory import RunConfig


def events(*rows):
    return [{"evaluation_id": i, "family": 0, "parent_id": parent, "genome": genome, "fitness": score}
            for i, (parent, genome, score) in enumerate(rows)]


class IndependentMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads(PROTOCOL.read_text())

    def test_seed_reservations_and_no_reuse(self):
        jobs = schedule(self.plan)
        self.assertEqual(len(jobs), 72)
        all_seeds = [s for _, seed, trials, _ in jobs for s in [seed, *trials]]
        self.assertEqual(len(set(all_seeds)), 72 * 33)
        self.assertFalse(set(all_seeds).intersection({42, *range(10000, 10064)}))
        for field, value in [("fresh_seed_start", 10000), ("search_seed_start", 42),
                             ("fresh_seed_start", self.plan["search_seed_start"])]:
            with self.assertRaisesRegex(ValueError, "reserved"):
                schedule({**self.plan, field: value})

    def test_ties_parent_preference_and_negative_control(self):
        rows = events((None, "++", 0), (None, ">>", 1), (0, "+.", 4), (1, ">.", 5),
                      (0, "+.", 4), (0, "+-", -2), (0, "++", 0), (0, "--", 99), (0, "+?", 100))
        audit, counts, status = select(rows, ["+?"], 1)
        self.assertEqual(status, "matched")
        self.assertEqual(counts["tied_maxima"], 3)
        self.assertEqual((counts["candidates"], counts["same_parent"]), (2, 1))
        self.assertEqual((counts["multiple"], counts["demo"]), (1, 1))
        self.assertEqual({r["selected"]: r["child"] for r in audit if r["selected"]},
                         {"winner": 2, "comparator": 5, "unchanged": 6})

    def test_unmatched_and_missing_edges(self):
        rows = events((None, "++", 0), (None, ">>", 1), (0, "++", 0), (0, "+.", 2),
                      (1, ">.", 1), (1, ">+", -3))
        self.assertEqual(select(rows[:3], [], 0)[2], "no_eligible")
        self.assertEqual(select(rows[:4], [], 0)[2], "no_comparator")
        for seed in range(6):
            audit, counts, status = select(rows, [], seed)
            self.assertEqual(status, "unmatched")
            picked = next(e["child"] for e in audit if e["selected"] == "comparator")
            self.assertEqual(picked, 4 + np.random.default_rng(seed).integers(2))
            self.assertEqual(counts["ties"], 1)
        rows[3]["fitness"] = 0
        self.assertEqual(select(rows, [], 0)[2], "no_winner")

    def test_contrast_is_paired_before_averaging(self):
        seeds = [4, 8, 9]
        pairs = {role: [dict(seed=seed, v1=x, v2=-x) for seed, x in zip(seeds, gains)]
                 for role, gains in [("winner", [10, 3, -1]), ("comparator", [1, 2, -2])]}
        scores = summarize_panels(pairs.keys(), pairs, seeds)
        contrast = scores["v1"]["contrast"]
        self.assertEqual((contrast["discovery"], contrast["mean"], contrast["change"]), (9, 1, -8))
        self.assertEqual(contrast["se"], 0.0)
        self.assertEqual(scores["v2"]["contrast"]["mean"], -1)
        pairs["comparator"].reverse()
        with self.assertRaisesRegex(ValueError, "mismatched"):
            summarize_panels(pairs.keys(), pairs, seeds)

    def test_selective_denominators_and_whole_search_bootstrap(self):
        rows = []
        for i, gain in enumerate((1, 0, -2)):
            pairs = {"winner": [dict(seed=s, v1=x, v2=x) for s, x in enumerate([2, gain, gain])]}
            rows.append({"scores": summarize_panels(pairs.keys(), pairs, [0, 1, 2]), "status": "no_comparator"})
        rows.append({"scores": {"v1": {}, "v2": {}}, "status": "no_winner"})
        group = aggregate(rows, self.plan)
        primary = group["v1"]["winner"]["positive_share"]
        self.assertEqual((group["searches"], primary["n"], primary["mean"]), (4, 3, 1/3))
        self.assertEqual(primary["interval"], [0, 1])
        self.assertIsNone(group["v1"]["contrast"]["mean"]["mean"])
        self.assertIsNone(estimate([2], self.plan)["interval"])
        with self.assertRaisesRegex(ValueError, "Missing"):
            analyze([], self.plan)

    def test_real_search_and_replay_guards(self):
        plan = {**self.plan, "run": {**self.plan["run"], "steps": 60, "offspring": 24}}
        row, audit, pairs = search(plan, (plan["strata"][1], 7, [700, 701], 8))
        self.assertEqual((len(audit), row["evaluations"]), (24, 28))
        self.assertIn("winner", pairs)
        for role, trials in pairs.items():
            self.assertEqual([p["seed"] for p in trials], [7, 700, 701])
            self.assertEqual(trials[0]["v1"], row["edges"][role]["gain"])
            for p in trials:
                self.assertEqual(p["child"]["halt"], "step_cap")
                self.assertEqual(p["child"]["ticks"], 60)
        event = {"genome": ".", "fitness": 1e9, "vm_ticks": 1}
        with self.assertRaisesRegex(ValueError, "Discovery"):
            endpoint(event, 7, RunConfig(seed=7))
        self.assertEqual(endpoint(event, 8, RunConfig(seed=7, energy=0.5))["halt"], "energy_exhausted")
