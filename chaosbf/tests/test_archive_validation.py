"""Regression checks for independently corrupted archive fields."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grid_archive import validate_archive, read_archive
from aurora import AURORADescriptors
from aurora_map_elites import AURORAMAPElites
from zoom_grid_map_elites import ZoomGridMAPElites
from lineage_observatory import RunConfig, record_run


class StrictArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = record_run(RunConfig(offspring=670, steps=60))["archive"]

    def test_independent_corruptions(self):
        cases = [
            (lambda a: a["evaluations"][0].update(vm_ticks=-10), r"evaluations\[0\].vm_ticks"),
            (lambda a: a["stats"].update(occupied_coarse_bins=9999999), r"stats.occupied_coarse_bins"),
            (lambda a: a["contract"].pop("vm_options"), r"contract.vm_options"),
            (lambda a: a["leaves"][0]["cell_id"][0].__setitem__(0, 10000), r"leaves\[0\].cell_id"),
            (lambda a: a["evaluations"][662].update(fitness=10000000), r"evaluations\[662\].fitness"),
        ]
        for corrupt, path in cases:
            archive = deepcopy(self.archive)
            # The generated archive uses tuples for paths before JSON serialization.
            import json
            archive = json.loads(json.dumps(archive))
            corrupt(archive)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, path):
                validate_archive(archive)

    def test_invalid_types_and_totals(self):
        for field, value in (("vm_ticks", True), ("vm_ticks", 61),
                             ("fitness", float("nan")), ("initial_energy", False)):
            archive = deepcopy(self.archive)
            archive["evaluations"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_archive(archive)
        archive = deepcopy(self.archive)
        archive["stats"]["offspring_evaluations"] += 1
        with self.assertRaisesRegex(ValueError, "stats.offspring_evaluations"):
            validate_archive(archive)

    def test_learned_and_manual_archive_round_trips(self):
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.npz"
            model = AURORADescriptors(trace_length=8, seed=0)
            model.train(["+.", "+.>.", ".+.++", "+++."], steps=60, epochs=1, verbose=False)
            model.save(model_path)
            for learned in (False, True):
                for runner in ("fixed", "zoom"):
                    if runner == "fixed":
                        search = AURORAMAPElites(model_path if learned else None,
                                                 seed=0, steps_per_eval=60)
                    else:
                        search = ZoomGridMAPElites(n_dims=6 if learned else 4,
                                                   model_path=str(model_path) if learned else None,
                                                   seed=0, steps_per_eval=60)
                    search.run(["+.", "+.>.", ".+.++", "+++."], iterations=4, verbose=False)
                    archive_path = Path(directory) / "archive.json"
                    search.export_grid(archive_path)
                    archive = read_archive(archive_path, expected_model=model.reference() if learned else None)
                    self.assertEqual(len(archive.data["evaluations"]), 8)
                    if learned:
                        wrong = dict(model.reference())
                        wrong["sha256"] = "0" * 64
                        with self.assertRaisesRegex(ValueError, "does not match"):
                            read_archive(archive_path, expected_model=wrong)

    def test_budget_metadata_reconciles_partial_terminal_run(self):
        search = ZoomGridMAPElites(seed=0, steps_per_eval=60)
        search.run(["+."], vm_tick_budget=121, verbose=False)
        archive = search.archive_data()
        validate_archive(archive)
        self.assertEqual(archive["evaluations"][-1]["vm_ticks"], 1)
        archive["config"]["run_budgets"][0]["tick_budget"] = 120
        with self.assertRaisesRegex(ValueError, r"config.run_budgets\[0\].tick_budget"):
            validate_archive(archive)


class ArchiveBoundaries(unittest.TestCase):
    def setUp(self):
        self.search = ZoomGridMAPElites(seed=0, steps_per_eval=60)
        self.search.run(["+."], iterations=2, verbose=False)
        self.snapshot = self.search.archive_data()

    def test_v3_cannot_shadow_validated_champions_with_legacy_elites(self):
        import json
        legacy = {"elites": {"imaginary": {"genome": "+++", "fitness": 1e7}}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "archive.json"
            path.write_text(json.dumps(legacy))
            self.assertEqual(list(read_archive(path).champions()), list(legacy["elites"].items()))
            path.write_text(json.dumps({**self.snapshot, **legacy}))
            with self.assertRaisesRegex(ValueError, "elites"):
                read_archive(path)

    def test_export_does_not_change_when_search_continues(self):
        saved = deepcopy(self.snapshot)
        self.search.run([], iterations=100, verbose=False)
        self.assertEqual(self.snapshot["config"], saved["config"])
        self.assertEqual(self.snapshot["schedule_updates"], saved["schedule_updates"])
        validate_archive(self.snapshot)
        validate_archive(self.search.archive_data())

    def test_summary_fields_are_consistent_and_typed(self):
        for key, value in (("best_fitness", 1e7), ("n_elites", 7), ("champion_id", False)):
            data = deepcopy(self.snapshot)
            leaf = next(leaf for leaf in data["leaves"] if leaf["champion_id"] == 0)
            leaf[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_archive(data)
        for key in ("n_leaves", "n_elites"):
            data = deepcopy(self.snapshot)
            data["stats"][key] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_archive(data)

    def test_current_run_provenance_and_older_v3(self):
        data = deepcopy(self.snapshot)
        del data["config"]["seed"]
        with self.assertRaisesRegex(ValueError, "config.seed"):
            validate_archive(data)
        del self.snapshot["contract"]["vm_options"]["use_metropolis"]
        with self.assertRaisesRegex(ValueError, "use_metropolis"):
            validate_archive(self.snapshot)
        # Earlier v3 exports predate both budget metadata and the gate flag.
        del self.snapshot["config"]["run_budgets"]
        validate_archive(self.snapshot)


if __name__ == "__main__":
    unittest.main()
