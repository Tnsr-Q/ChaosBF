"""Regression tests for the 530047 protocol and its independent units."""

import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(HERE))

from cross_score import (
    FROZEN, METRICS, binomial_tail, execute, population, population_summary, probes, protocol, role_summary,
)
from independent_mutations import schedule
from mutation_audit import replay


class CrossScore(unittest.TestCase):
    def test_preregistered_arms_are_disjoint(self):
        plan = protocol()
        a, b = plan["candidate"], plan["replication"]
        original = json.loads((HERE / "mutation_protocol.json").read_text())
        used = {42, *range(10000, 10064)}
        for _, discovery, trials, _ in schedule(original):
            used.update([discovery, *trials])
        inputs = set()
        alphabet = "<>+-.,:;?*=~"
        seeds = list(range(a["first_seed"], a["first_seed"] + a["trials"]))
        self.assertEqual(len(b["populations"]), 48)
        for i, founders in enumerate(b["populations"]):
            seeds.append(b["discovery_start"] + i)
            start = b["first_seed"] + i * b["trials"]
            seeds.extend(range(start, start + b["trials"]))
            rng = random.Random(698000 + i)
            for genome, source in zip(founders, original["strata"][1]["founders"], strict=True):
                code = list(source)
                positions = [j for j, op in enumerate(code) if op not in "[]{}"]
                for j in rng.sample(positions, 2):
                    code[j] = rng.choice(alphabet.replace(source[j], ""))
                self.assertEqual(genome, "".join(code) + "".join(rng.choice(alphabet) for _ in range(6)))
                inputs.add(genome)
        self.assertFalse(used.intersection(seeds))
        self.assertEqual(len(set(seeds)), 1024 + 48 * 65)
        self.assertEqual(len(inputs), 192)

    def test_frozen_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in FROZEN:
                (folder / name).write_bytes((HERE / name).read_bytes())
            for path in folder.iterdir():
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "preregistration"):
                    protocol(folder)
                path.write_bytes(original)

    def test_all_emitted_bytes_even_across_clear(self):
        run = {**protocol()["run"], "steps": 10}
        result = execute("+.%", 7, run)
        self.assertEqual(result["emitted"], "010203")
        self.assertEqual(result["final_buffer"], "")
        self.assertEqual(result["scores"]["counter_accuracy"], 3 / 32)
        self.assertEqual(probes(bytes(range(1, 40)), 39)["counter_accuracy"], 1)
        self.assertEqual(probes(b"AAAA", 10)["lz78_rate"], 20)  # A, AA and a known suffix
        self.assertFalse(any(probes(b"", 0).values()))

    def test_agreement_with_independent_scorer(self):
        run = protocol()["run"]
        for genome in ("..", "+.", "{+?.}%", "*=?;.:^"):
            result = execute(genome, 73, run)
            endpoint, extra = replay(genome, 73, run)
            self.assertEqual(result["final_buffer"], extra["buffer"])
            self.assertEqual(result["rng_advanced"], extra["rng_advanced"])
            self.assertEqual(len(bytes.fromhex(result["emitted"])), endpoint["bytes_emitted"])
            for v in ("v1", "v2"):
                self.assertEqual(result["scores"][v], endpoint["fitness_" + v])

    def test_marginal_vs_joint_majority_and_exact_tail(self):
        self.assertEqual(binomial_tail(3, 4), 5 / 16)
        self.assertEqual(binomial_tail(0, 4), 1)
        observations = [dict.fromkeys(METRICS, 1) for _ in range(5)]
        observations[0]["v1"] = observations[1]["v1"] = 0
        observations[2]["v2"] = observations[3]["v2"] = -1
        stats = role_summary(observations)
        self.assertTrue(stats["both_majorities"])
        self.assertEqual(stats["same_seed_wins"], 1)
        self.assertFalse(role_summary(observations[:4])["both_majorities"])

    def test_no_winner_and_nonmatching_panels(self):
        plan = protocol()
        b = {**plan["replication"], "populations": [["[]"]], "discovery_start": 7,
             "first_seed": 800, "trials": 3}
        plan.update(replication=b, run={**plan["run"], "offspring": 3, "steps": 10})
        trials = io.StringIO()
        row = population(plan, 0, trials, io.StringIO())
        self.assertEqual(row["status"], "no_eligible")
        self.assertEqual(len(trials.getvalue().splitlines()), 4)
        summary = population_summary([row], plan)
        self.assertEqual(summary["pass_per_attempt"]["mean"], 0)
        self.assertIsNone(summary["winner"]["pass_statistic"]["mean"])
        with self.assertRaisesRegex(ValueError, "Missing"):
            population_summary([row, row], plan)
