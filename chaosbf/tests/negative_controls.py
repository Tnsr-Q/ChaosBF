#!/usr/bin/env python3
"""Verify six regressions trigger their expected assertions in disposable copies."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from validation_suite import ROOT, revision


@dataclass(frozen=True)
class Control:
    name: str
    source: str
    before: str
    after: str
    test: str
    assertion: str


CONTROLS = (
    Control("disable_gain_guard", "chaosbf_v3.py",
            'if self.ki < 0 and (self.gamma >= 0.4 or not self.anti_windup):',
            'if False:',
            "test_pid_controller.ControllerTests.test_active_gain_guard",
            "active integral gain guard"),
    Control("always_accept_edits", "chaosbf_v3.py",
            "accepted = self.T > 0 and self.rng.random() < exp(-delta / self.T)",
            "accepted = True",
            "test_mutation_policy.MutationPolicy.test_uphill_threshold_and_atomic_rollback",
            "uphill draw controls atomic acceptance"),
    Control("ignore_radius", "chaosbf_v3.py",
            "k = max(1, round(len(eligible) * self.mutation_radius))",
            "k = 1",
            "test_mutation_policy.MutationPolicy.test_replay_and_edit_distance",
            "proposal radius sets edit count"),
    Control("omit_one_offspring", "zoom_grid_map_elites.py",
            "for _ in range(iterations):",
            "for _ in range(iterations - 1):",
            "test_zoom_grid.OffspringSelection.test_budget_reproducibility_and_lineage",
            "every requested offspring is evaluated"),
    Control("freeze_curriculum", "zoom_grid_map_elites.py",
            "self.current_schedule = 'late'",
            "pass",
            "test_zoom_grid.OffspringSelection.test_curriculum_hysteresis_and_real_mutation_input",
            "curriculum transitions on discovery rate"),
    Control("constant_latent_coordinates", "aurora.py",
            "return float(latent[0, 0]), float(latent[0, 1])",
            "return 0.0, 0.0",
            "test_zoom_grid.GridRefinement.test_frozen_aurora_coordinates_match_direct_inference",
            "frozen coordinates match direct encoder inference"),
)

WORKER = """
from contextlib import redirect_stdout
import json
import sys
from validation_suite import run_checks

with redirect_stdout(sys.stderr):
    result = run_checks([sys.argv[1]])
print(json.dumps(result[sys.argv[1]], allow_nan=False))
"""


def run_isolated(case, test_dir):
    try:
        process = subprocess.run(
            [sys.executable, "-B", "-c", WORKER, case.test], cwd=test_dir,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "error", "message": str(exc)}
    if process.returncode == 0:
        try:
            return json.loads(process.stdout)
        except json.JSONDecodeError:
            pass
    return {"status": "error", "returncode": process.returncode,
            "stdout": process.stdout, "stderr": process.stderr}


def verify(case):
    result = {"control": case.name, "test": case.test, "expected_assertion": case.assertion}
    with TemporaryDirectory(prefix=f"phase1-{case.name}-") as temporary:
        project = Path(temporary)
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        for directory in ("src", "tests"):
            shutil.copytree(ROOT / "chaosbf" / directory, project / directory, ignore=ignore)
        result["baseline"] = run_isolated(case, project / "tests")
        source = project / "src" / case.source
        text = source.read_text(encoding="utf-8")
        if text.count(case.before) == 1:
            source.write_text(text.replace(case.before, case.after), encoding="utf-8")
            mutant = run_isolated(case, project / "tests")
        else:
            mutant = {"status": "error", "message": "Mutation must match exactly one source line."}
        result["mutant"] = mutant
        details = mutant.get("details", [])
        caught = (mutant["status"] == "failed" and bool(details)
                  and all(detail.get("exception") == "AssertionError"
                          and case.assertion in detail["message"] for detail in details))
        result["status"] = "passed" if result["baseline"]["status"] == "passed" and caught else "failed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON to this path instead of stdout")
    args = parser.parse_args()
    results = []
    for case in CONTROLS:
        result = verify(case)
        results.append(result)
        print(f"{result['status'].upper()} {result['control']}", file=sys.stderr)
    passed = all(result["status"] == "passed" for result in results)
    report = {"schema_version": 1, "suite": "phase1_python_negative_controls",
              "revision": revision(), "status": "passed" if passed else "failed", "controls": results}
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data, end="")
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
