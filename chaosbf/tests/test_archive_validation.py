"""Regression checks for independently corrupted archive fields."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grid_archive import validate_archive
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


if __name__ == "__main__":
    unittest.main()
