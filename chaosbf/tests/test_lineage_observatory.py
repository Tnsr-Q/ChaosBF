"""Verify recorded grid ancestry, admissions, VM tape and offline embedding."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chaosbf_v3 import ChaosBFv3
from counterfactual import experiment
from lineage_observatory import RunConfig, build_html, canonical_json, record_run, validate_recording


class LineageRecording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = RunConfig(seed=0, offspring=20, steps=60, occupancy_threshold=2)
        cls.recording = record_run(cls.config)

    def test_repeat_and_compare_every_vm(self):
        recording = self.recording
        self.assertEqual(canonical_json(recording), canonical_json(record_run(self.config)))
        self.assertEqual(len(recording["observations"]), len(self.config.founders) + self.config.offspring)
        self.assertTrue(any(entry["vm"]["copies_banked"] for entry in recording["observations"]))
        self.assertTrue(any(entry["vm"]["mutation_rejects"] for entry in recording["observations"]))
        for event, observation in zip(recording["archive"]["evaluations"], recording["observations"]):
            vm = ChaosBFv3(event["genome"], E=self.config.energy, T=self.config.temperature,
                           seed=self.config.seed, use_metropolis=True)
            vm.run(steps=self.config.steps)
            expected = {index: byte for index, byte in enumerate(vm.M) if byte}
            self.assertEqual(dict(observation["vm"]["tape"]), expected)
            self.assertEqual(observation["vm"]["pointer"], vm.p)
            self.assertEqual(event["fitness"], vm.get_stats()["info_per_energy"])
            self.assertEqual(event["vm_ticks"], vm.steps_executed)

    def test_refuse_inconsistent_events(self):
        recording = deepcopy(self.recording)
        recording["archive"]["evaluations"][len(self.config.founders)]["parent_id"] = len(self.config.founders)
        with self.assertRaisesRegex(ValueError, "parent"):
            validate_recording(recording)

        recording = deepcopy(self.recording)
        first = recording["observations"][0]
        first["champion_on_admission"] = not first["champion_on_admission"]
        with self.assertRaisesRegex(ValueError, "admission"):
            validate_recording(recording)

        recording = deepcopy(self.recording)
        vm = recording["observations"][0]["vm"]
        vm["tape"] = [(vm["tape_size"], 1)]
        with self.assertRaisesRegex(ValueError, "tape byte"):
            validate_recording(recording)

        recording = deepcopy(self.recording)
        recording["archive"]["stats"]["vm_ticks"] += 1
        with self.assertRaisesRegex(ValueError, "stats.vm_ticks"):
            validate_recording(recording)

        recording = deepcopy(self.recording)
        recording["observations"][0]["vm"]["complexity_ema"] += 1
        with self.assertRaisesRegex(ValueError, "fitness"):
            validate_recording(recording)

    def test_embed_verified_pair_and_refuse_tampered_sample(self):
        pack = experiment(self.recording, 4, pair_count=3)
        html = build_html(pack)
        embedded = html.split('id="embedded" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(embedded), canonical_json(pack))
        pack["pairs"][1]["child"]["path"][1]["stats"]["energy"] += 1
        with self.assertRaisesRegex(ValueError, "pairs"):
            build_html(pack)

    def test_embedded_json_reloads_and_is_inert(self):
        recording = record_run(RunConfig(offspring=0, steps=5, founders=("x</script><hr>",)))
        html = build_html(recording)
        embedded = html.split('id="embedded" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("<", embedded)
        self.assertEqual(json.loads(embedded), canonical_json(recording))
        self.assertNotIn("/* RECORDING */", html)


if __name__ == "__main__":
    unittest.main()
