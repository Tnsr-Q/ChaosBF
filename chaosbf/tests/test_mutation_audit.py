"""Controls for the independent #53 artifact reader."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from mutation_audit import audit_bundle, diagnostics, frozen_protocol, replay, verify_search
from independent_mutations import HERE, PREREGISTRATION, endpoint, schedule, search
from lineage_observatory import RunConfig


class MutationAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = frozen_protocol()
        cls.plan.update(searches_per_stratum=1, trials_per_search=3)
        cls.plan["run"].update(offspring=24, steps=90)
        cls.data = []
        for job in schedule(cls.plan):
            row, audit, panels = search(cls.plan, job)
            seed = row["seed"]
            proposals = [dict(p, search=seed) for p in audit]
            trials = {(role, t["seed"]): dict(t, search=seed, role=role,
                      phase="discovery" if t["seed"] == seed else "fresh")
                      for role, arr in panels.items() for t in arr}
            cls.data.append((row, proposals, trials))

    def test_verify_three_workloads(self):
        for i, bundle in enumerate(self.data):
            verify_search(*bundle, self.plan, i)

    def test_reject_inconsistent_exports(self):
        def damage(rows, proposals, pairs):
            pairs["winner", rows["fresh"][0]]["child"]["bytes_emitted"] += 1

        for name, edit in (
            ("bytes_emitted", damage),
            ("trials", lambda r, a, p: p.pop(next(iter(p)))),
            ("selection", lambda r, a, p: a[0].update(child=-1)),
            ("selection", lambda r, a, p: a[0].update(selected="invented")),
            ("stratum", lambda r, a, p: r.update(stratum="other")),
            ("fresh", lambda r, a, p: r["fresh"].reverse()),
            ("scores", lambda r, a, p: r["scores"]["v2"]["winner"].update(mean=8.0)),
        ):
            data = deepcopy(self.data[0])
            edit(*data)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                verify_search(*data, self.plan, 0)

    def test_both_protocol_files_are_frozen(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for path in ("mutation_protocol.json", "MUTATION_PROTOCOL.md"):
                (root / path).write_bytes((HERE / path).read_bytes())
            for path in root.iterdir():
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "preregistration"):
                    frozen_protocol(root)
                path.write_bytes(original)

    def test_duplicate_trial_even_when_manifest_matches(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            files = {}
            trial = {"role": "winner", "search": self.data[0][0]["seed"], "seed": 10}
            searches = "".join(json.dumps({"seed": s}) + "\n" for _, s, _, _ in schedule(frozen_protocol()))
            for filename, content in {
                "mutation_protocol.json": (HERE / "mutation_protocol.json").read_bytes(),
                "MUTATION_PROTOCOL.md": (HERE / "MUTATION_PROTOCOL.md").read_bytes(),
                "searches.jsonl": searches.encode(),
                "pairs.jsonl": ((json.dumps(trial) + "\n") * 2).encode(),
                "selection.jsonl": b"", "summary.json": b"{}", "gains.png": b"", "contrasts.png": b"",
            }.items():
                (root / filename).write_bytes(content)
                files[filename] = {"sha256": sha256(content).hexdigest(), "bytes": len(content)}
            manifest = dict(files=files, preregistration=PREREGISTRATION)
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "duplicate pair"):
                audit_bundle(root)
            (root / "searches.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "searches.jsonl"):
                audit_bundle(root)

    def test_rng_split_excludes_discovery(self):
        row, _, pairs = self.data[0]
        def state(changed):
            return {"parent": {"rng_advanced": changed}, "child": {"rng_advanced": False}}

        observed = [state(True)] + [state(False) for _ in row["fresh"]]
        data = [(row, pairs, observed)]
        self.assertIn(row["seed"], diagnostics(data, self.plan)["groups"]["rng_unchanged"]["searches"])
        observed[-1] = state(True)
        self.assertIn(row["seed"], diagnostics(data, self.plan)["groups"]["rng_advanced"]["searches"])

    def test_scores_and_rng_observation(self):
        for genome, used in (("..", False), ("+.++.....%", False), ("{.+?}", True)):
            for steps in (10, 19, 20, 100, 101, 360):
                with self.subTest(genome=genome, steps=steps):
                    run = dict(self.plan["run"], steps=steps)
                    result, info = replay(genome, 101, run)
                    self.assertEqual(endpoint({"genome": genome}, 101, RunConfig(**run)), result)
                    self.assertEqual(info["rng_advanced"], used)
                    self.assertEqual(len(bytes.fromhex(info["buffer"])), result["output_length"])
