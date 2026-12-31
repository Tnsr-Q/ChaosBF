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


if __name__ == "__main__":
    unittest.main()
