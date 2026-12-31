"""Check budget stopping, common bins, policy controls and paired reporting."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from adaptive_search import METRICS, PROTOCOL, conditions, run_arm, summarize, verify_protocol
from zoom_grid_map_elites import ZoomGridMAPElites


class AdaptiveBenchmark(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))

    def test_protocol_and_complete_budget_pairs(self):
        verify_protocol(self.protocol)
        plan = list(conditions(self.protocol))
        self.assertEqual(len(plan), 125)
        self.assertEqual({row[3] for row in plan if row[0] == "exploratory"}, {0, 1, 2, 3, 42})
        self.assertFalse(set(self.protocol["exploratory_seeds"]) & set(self.protocol["held_out_seeds"]))

    def test_tick_budget_keeps_terminal_evaluation_and_resets(self):
        limits = []
        search = ZoomGridMAPElites(seed=0, steps_per_eval=60,
                                   observe_vm=lambda *_: limits.append(search.evaluation_step_limit))
        search.run(["+."], vm_tick_budget=121, verbose=False)
        archive = search.archive_data()
        self.assertEqual(limits, [60, 60, 1])
        self.assertEqual([r["vm_ticks"] for r in archive["evaluations"]], limits)
        self.assertEqual(search.vm_ticks, 121)
        self.assertEqual(search.offspring_evaluations, 2)
        search.run([], iterations=1, verbose=False)
        self.assertEqual(limits[-1], 60)
        with self.assertRaisesRegex(ValueError, "progress"):
            ZoomGridMAPElites(seed=0, steps_per_eval=60).run([""], vm_tick_budget=60)

    def test_coarse_occupancy_is_projected_onto_the_same_bins(self):
        self.protocol.update(offspring_budget=20)
        condition = ("exploratory", "offspring_count", "exploratory_default", 42,
                     self.protocol["exploratory_policy"])
        for arm, depth in self.protocol["depths"].items():
            row, detail = run_arm(self.protocol, condition, arm, depth)
            records = detail["archive"]["evaluations"]
            edges = np.linspace(-3, 3, self.protocol["initial_bins"] + 1)[1:-1]
            projected = {tuple(np.searchsorted(edges, np.clip(record["descriptors"], -3, 3), side="right"))
                         for record in records}
            self.assertEqual(len(projected), row["coarse_occupancy"])
            self.assertEqual(sum(record["vm_ticks"] for record in records), row["vm_ticks"])
            self.assertEqual(sum(row["outer_edit_sizes"].values()), 20)
            self.assertEqual(sum(row["vm_proposal_edit_sizes"].values()), row["vm_proposals"])
            if depth == 0:
                self.assertEqual(row["occupied_leaves"], row["coarse_occupancy"])
                self.assertEqual(row["subdivisions"], 0)

    def test_disabled_mechanisms_and_undefined_acceptance(self):
        self.protocol.update(offspring_budget=105, founders=["."], steps_per_eval=1)
        condition = ("held_out", "offspring_count", "test", 0,
                     {"controller": False, "metropolis": False, "emitter": "random"})
        row, detail = run_arm(self.protocol, condition, "fixed", 0)
        self.assertEqual(row["pid_updates"], 0)
        self.assertEqual(row["radius_updates"], 0)
        self.assertEqual(row["schedule_windows"], 1)
        self.assertEqual(row["schedule_transitions"], 0)
        self.assertEqual({r["emitter"] for r in detail["archive"]["evaluations"][1:]}, {"random"})
        self.assertEqual(row["vm_accepted"], row["vm_proposals"])
        # With no evaluations after the founder there are no eligible VM proposals.
        self.protocol["offspring_budget"] = 0
        row, _ = run_arm(self.protocol, condition, "fixed", 0)
        self.assertIsNone(row["vm_acceptance_rate"])

    def test_paired_effects_include_adverse_zero_and_unobserved(self):
        rows = []
        for seed, change in enumerate((-2, 0, 2)):
            for arm in ("fixed", "adaptive"):
                row = dict.fromkeys(METRICS, 0)
                row.update(cohort="held_out", budget="vm_ticks", policy="baseline", seed=seed, arm=arm,
                           coarse_occupancy=5 + (change if arm == "adaptive" else 0),
                           vm_acceptance_rate=None)
                rows.append(row)
        pairs, summary = summarize(rows, self.protocol["bootstrap"])
        effects = {entry["metric"]: entry for entry in summary}
        self.assertEqual([entry["coarse_occupancy"] for entry in pairs], [-2, 0, 2])
        occupancy = effects["coarse_occupancy"]
        self.assertEqual([occupancy[key] for key in ("positive", "zero", "negative")], [1, 1, 1])
        self.assertEqual(occupancy["mean_delta"], 0)
        self.assertLess(occupancy["interval_low"], 0)
        self.assertGreater(occupancy["interval_high"], 0)
        self.assertIsNone(effects["vm_acceptance_rate"]["mean_delta"])
        self.assertIsNone(effects["vm_acceptance_rate"]["interval_high"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(rows[1:], self.protocol["bootstrap"])


if __name__ == "__main__":
    unittest.main()
