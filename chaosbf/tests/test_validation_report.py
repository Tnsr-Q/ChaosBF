"""The Phase 1 runner fails closed on incomplete or broken checks."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from validation_suite import build_report


class ReportStatus(unittest.TestCase):
    def test_empty_and_missing_manifest_fail(self):
        with TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "checks.txt"
            missing = build_report(manifest)
            manifest.touch()
            empty = build_report(manifest)
        for report in (missing, empty):
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["problems"])
            self.assertEqual(report["summary"]["required"], 0)

    def test_required_outcomes_cannot_be_averaged_away(self):
        def failed(self):
            with self.subTest(example="reject"):
                self.fail("expected failure detail")

        def error(self):
            raise RuntimeError("unexpected fixture error")

        def skipped(self):
            self.skipTest("missing sample")

        cases = type("SyntheticChecks", (unittest.TestCase,), {
            "__module__": __name__,
            "test_passed": lambda self: None,
            "test_failed": failed,
            "test_error": error,
            "test_skipped": skipped,
        })
        expected = {
            "test_passed": "passed",
            "test_failed": "failed",
            "test_error": "error",
            "test_skipped": "skipped",
            "test_missing": "error",
        }
        prefix = f"{__name__}.SyntheticChecks."
        with TemporaryDirectory() as temporary, patch.object(sys.modules[__name__], "SyntheticChecks",
                                                              cases, create=True):
            manifest = Path(temporary) / "checks.txt"
            manifest.write_text("\n".join(prefix + name for name in expected), encoding="utf-8")
            report = build_report(manifest)
            manifest.write_text(prefix + "test_passed\n", encoding="utf-8")
            passing = build_report(manifest)
        self.assertEqual({name: report["tests"][prefix + name]["status"] for name in expected}, expected)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(passing["status"], "passed")


if __name__ == "__main__":
    unittest.main()
