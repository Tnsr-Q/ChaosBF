#!/usr/bin/env python3
"""Run the required Phase 1 Python v3 regression checks and emit JSON."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("phase1_checks.txt")
EXCLUSIONS = [
    "AURORA coverage improvement and temporal stability (contrastive training is unsupported)",
    "Lyapunov edge-band claims and other research outcomes",
    "Legacy Python v1/v2 and browser UI verification",
    "Rust and Node WASM checks (reported by a separate workflow)",
]


class CheckResult(unittest.TestResult):
    """Keep required test outcomes, including setup and subtest failures."""

    def __init__(self):
        super().__init__()
        self.outcomes = {}

    def record(self, test, status, detail=None):
        entry = self.outcomes.setdefault(test.id(), {"status": status})
        if status == "error" or (entry["status"] == "skipped" and status == "failed"):
            entry["status"] = status
        if detail:
            entry.setdefault("details", []).append(detail)
        if hasattr(test, "observation"):
            entry["observation"] = test.observation

    def addSuccess(self, test):
        self.record(test, "passed")

    def addFailure(self, test, err):
        self.record(test, "failed", self.error_detail(err))

    def addError(self, test, err):
        self.record(test, "error", self.error_detail(err))

    def addSkip(self, test, reason):
        self.record(getattr(test, "test_case", test), "skipped", {"message": reason})

    def addExpectedFailure(self, test, err):
        self.record(test, "expected_failure", self.error_detail(err))

    def addUnexpectedSuccess(self, test):
        self.record(test, "unexpected_success")

    def addSubTest(self, test, subtest, err):
        if err is not None:
            status = "failed" if issubclass(err[0], test.failureException) else "error"
            self.record(test, status, self.error_detail(err))

    @staticmethod
    def error_detail(err):
        return {"exception": err[0].__name__, "message": str(err[1]),
                "traceback": "".join(traceback.format_exception(*err))}


def run_checks(required):
    """Resolve the exact required test IDs, then run them in one unittest suite."""
    suite = unittest.TestSuite()
    result = CheckResult()
    for name in required:
        loader = unittest.TestLoader()
        try:
            tests = loader.loadTestsFromName(name)
        except unittest.SkipTest as exc:
            result.outcomes[name] = {"status": "skipped", "details": [{"message": str(exc)}]}
            continue
        except Exception:
            result.outcomes[name] = {"status": "error", "details": [{"traceback": traceback.format_exc()}]}
            continue
        loaded_ids = [case.id() for case in tests if isinstance(case, unittest.TestCase)]
        if loader.errors or loaded_ids != [name]:
            detail = "\n".join(loader.errors) or f"Expected {name}, resolved {loaded_ids!r}."
            result.outcomes[name] = {
                "status": "error" if loader.errors else "missing",
                "details": [{"message": detail}],
            }
        else:
            suite.addTests(tests)
    suite.run(result)
    for name in required:
        result.outcomes.setdefault(name, {"status": "not_run"})
    return result.outcomes


def revision():
    try:
        def git(*args):
            return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        if Path(git("rev-parse", "--show-toplevel")) == ROOT:
            return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain",
                                                                        "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"commit": None, "dirty": None}


def build_report(manifest=MANIFEST):
    problems = []
    try:
        required = tuple(manifest.read_text(encoding="utf-8").split())
    except (OSError, UnicodeError) as exc:
        problems.append(str(exc))
        required = ()
    if not required:
        problems.append("The Phase 1 check manifest is empty or unavailable.")
    if len(set(required)) != len(required):
        problems.append("The Phase 1 check manifest contains duplicate IDs.")

    with redirect_stdout(sys.stderr):
        checks = run_checks(dict.fromkeys(required))
    counts = Counter(test["status"] for test in checks.values())
    status = "passed" if not problems and counts["passed"] == len(required) else "failed"
    try:
        numpy = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        numpy = None
    return {
        "schema_version": 1, "suite": "phase1_python_v3", "status": status,
        "revision": revision(),
        "environment": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                        "platform": platform.platform(), "numpy": numpy},
        "exclusions": EXCLUSIONS, "problems": problems,
        "summary": {"required": len(required), "by_status": dict(counts)},
        "tests": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON to this path instead of stdout")
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("--verbose", action="store_true")
    verbosity.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    report = build_report()
    if not args.quiet:
        for name, check in report["tests"].items():
            if args.verbose or check["status"] != "passed":
                print(f"{check['status'].upper():>18} {name}", file=sys.stderr)
        for problem in report["problems"]:
            print(problem, file=sys.stderr)

    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data, end="")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
