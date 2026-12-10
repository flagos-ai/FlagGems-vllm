# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "run_a100_screen.py"
_SPEC = importlib.util.spec_from_file_location("run_a100_screen", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
screen = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(screen)


class A100ScreenTest(unittest.TestCase):
    def test_build_pytest_args_respects_mode_and_kind(self):
        self.assertEqual(
            screen.build_pytest_args("tests/test_x.py", "tests", "quick"),
            [sys.executable, "-m", "pytest", "-q", "--quick", "tests/test_x.py"],
        )
        self.assertEqual(
            screen.build_pytest_args("tests/test_x.py", "tests", "first_param"),
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--quick",
                "--first-parameter-only",
                "tests/test_x.py",
            ],
        )
        self.assertEqual(
            screen.build_pytest_args("tests/test_x.py", "tests", "full"),
            [sys.executable, "-m", "pytest", "-q", "tests/test_x.py"],
        )
        self.assertEqual(
            screen.build_pytest_args("benchmark/test_x.py", "benchmarks", "quick"),
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--level",
                "core",
                "--warmup",
                "1",
                "--iter",
                "1",
                "benchmark/test_x.py",
            ],
        )

    def test_parse_junit_report_and_classify_failures(self):
        xml = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" errors="1" failures="1" skipped="1" tests="4">
    <testcase classname="tests.test_fp8" name="test_ok" time="0.1"/>
    <testcase classname="tests.test_fp8" name="test_skip" time="0.0">
      <skipped message="Hopper only"/>
    </testcase>
    <testcase classname="tests.test_fp8" name="test_fail" time="0.2">
      <failure message="triton.runtime.errors.OutOfResources: shared memory exceeded">
        traceback line
      </failure>
    </testcase>
    <testcase classname="tests.test_fp8" name="test_err" time="0.0">
      <error message="ImportError: missing module"/>
    </testcase>
  </testsuite>
</testsuites>
"""
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "junit.xml"
            xml_path.write_text(xml, encoding="utf-8")
            parsed = screen.parse_junit_report(xml_path)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(
            parsed["counts"],
            {"total": 4, "passed": 1, "failed": 1, "errors": 1, "skipped": 1},
        )
        status, _, failures = screen.classify_result(1, False, parsed, "", "")
        self.assertEqual(status, "failed")
        self.assertEqual(len(failures), 2)
        self.assertIn("OutOfResources", failures[0]["message"])

    def test_classify_crash_and_timeout_without_xml(self):
        status, _, failures = screen.classify_result(
            139, False, None, "", "Fatal Python error: Segmentation fault"
        )
        self.assertEqual(status, "crashed")
        self.assertIn("Segmentation fault", failures[0]["message"])

        status_to, _, failures_to = screen.classify_result(None, True, None, "", "")
        self.assertEqual(status_to, "timeout")
        self.assertEqual(failures_to[0]["kind"], "timeout")

        status_skip, _, _ = screen.classify_result(5, False, None, "", "")
        self.assertEqual(status_skip, "skipped")

    def test_summarize_directory_aggregates_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = root / "shards"
            out = root / "out"
            shards.mkdir()
            (shards / "shard-0.json").write_text(
                json.dumps(
                    {
                        "records": [
                            {
                                "kind": "tests",
                                "file": "tests/test_a.py",
                                "status": "passed",
                                "duration_s": 1.2,
                                "counts": {
                                    "total": 3,
                                    "passed": 3,
                                    "failed": 0,
                                    "errors": 0,
                                    "skipped": 0,
                                },
                                "failures": [],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (shards / "shard-1.json").write_text(
                json.dumps(
                    {
                        "records": [
                            {
                                "kind": "tests",
                                "file": "tests/test_b.py",
                                "status": "failed",
                                "duration_s": 2.4,
                                "counts": {
                                    "total": 2,
                                    "passed": 1,
                                    "failed": 1,
                                    "errors": 0,
                                    "skipped": 0,
                                },
                                "failures": [
                                    {
                                        "test": "tests.test_b::test_x",
                                        "kind": "failure",
                                        "message": "OutOfResources: shared memory",
                                    }
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            rc_strict = screen.summarize_directory(shards, out, fail_on_errors=True)
            self.assertEqual(rc_strict, 1)
            rc_allow = screen.summarize_directory(shards, out, fail_on_errors=False)
            self.assertEqual(rc_allow, 0)

            report = json.loads((out / "a100-screen-report.json").read_text())
            self.assertEqual(report["file_counts"]["passed"], 1)
            self.assertEqual(report["file_counts"]["failed"], 1)
            md = (out / "a100-screen-report.md").read_text(encoding="utf-8")
            self.assertIn("tests/test_b.py", md)
            self.assertIn("OutOfResources", md)


if __name__ == "__main__":
    unittest.main()
