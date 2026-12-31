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
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "ci_checks" / "check_operators_yaml.py"
_SPEC = importlib.util.spec_from_file_location("check_operators_yaml", SCRIPT_PATH)
check_operators_yaml = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_operators_yaml)


class CheckOperatorsYamlStageVersionTest(unittest.TestCase):
    def test_parse_version_normalizes_and_validates(self):
        self.assertEqual(check_operators_yaml._parse_version("0.4"), (0, 4, 0))
        self.assertEqual(check_operators_yaml._parse_version("0.4.0"), (0, 4, 0))
        self.assertEqual(check_operators_yaml._parse_version("0.4.1"), (0, 4, 1))
        self.assertEqual(check_operators_yaml._parse_version("0.10"), (0, 10, 0))
        self.assertIsNone(check_operators_yaml._parse_version(""))
        self.assertIsNone(check_operators_yaml._parse_version("v0.4.0"))
        self.assertIsNone(check_operators_yaml._parse_version("-0.4"))
        self.assertIsNone(check_operators_yaml._parse_version("0..4"))

    def test_check_new_op_stages_enforces_minimum_0_4_0(self):
        valid_ops = [
            {"id": "op_two_part", "stages": [{"beta": "0.4"}]},
            {"id": "op_three_part", "stages": [{"alpha": "0.4.0"}, {"beta": "0.4.1"}]},
            {"id": "op_ten", "stages": [{"stable": "0.10.0"}]},
        ]
        self.assertEqual(check_operators_yaml.check_new_op_stages(valid_ops), [])

        invalid_ops = [
            {"id": "op_low_two", "stages": [{"beta": "0.3"}]},
            {"id": "op_low_three", "stages": [{"alpha": "0.3.9"}]},
            {
                "id": "op_mixed",
                "stages": [{"alpha": "0.3.9"}, {"beta": "0.4.0"}],
            },
            {"id": "op_bad_ver", "stages": [{"beta": "v0.4.0"}]},
            {"id": "op_bad_entry", "stages": ["0.4.0"]},
        ]
        errors = check_operators_yaml.check_new_op_stages(invalid_ops)
        self.assertEqual(len(errors), 5)
        self.assertIn("op_low_two", errors[0])
        self.assertIn("0.4.0", errors[0])
        self.assertIn("op_low_three", errors[1])
        self.assertIn("op_mixed", errors[2])
        self.assertIn("invalid version", errors[3])
        self.assertIn("must be a mapping", errors[4])

    def test_cli_base_checks_only_newly_added_operators(self):
        script = REPO_ROOT / "tools" / "ci_checks" / "check_operators_yaml.py"
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            conf = repo / "conf"
            conf.mkdir()
            yaml_path = conf / "operators.yaml"

            def git(*args):
                return subprocess.run(
                    ["git", *args],
                    cwd=repo,
                    check=True,
                    capture_output=True,
                    text=True,
                )

            git("init")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "Tester")

            base_yaml = (
                "ops:\n"
                "- id: legacy_op\n"
                "  description: legacy\n"
                "  for: [legacy_op]\n"
                "  labels: [fused]\n"
                "  kind: [Math]\n"
                "  stages:\n"
                "  - beta: '0.3'\n"
            )
            yaml_path.write_text(base_yaml, encoding="utf-8")
            git("add", "conf/operators.yaml")
            git("commit", "-m", "base")
            base_sha = git("rev-parse", "HEAD").stdout.strip()

            # Adding a new op with 0.3 fails, while legacy_op with 0.3 is ignored.
            bad_yaml = base_yaml + (
                "- id: new_op\n"
                "  description: new\n"
                "  for: [new_op]\n"
                "  labels: [fused]\n"
                "  kind: [Math]\n"
                "  stages:\n"
                "  - alpha: '0.3.9'\n"
            )
            yaml_path.write_text(bad_yaml, encoding="utf-8")
            res_bad = subprocess.run(
                [sys.executable, str(script), "--base", base_sha],
                cwd=repo,
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONUTF8": "1"},
            )
            self.assertEqual(res_bad.returncode, 1, res_bad.stdout + res_bad.stderr)
            self.assertIn("new_op", res_bad.stdout)
            self.assertNotIn("legacy_op", res_bad.stdout)

            # Updating new_op to 0.4 / 0.4.0 passes.
            good_yaml = base_yaml + (
                "- id: new_op\n"
                "  description: new\n"
                "  for: [new_op]\n"
                "  labels: [fused]\n"
                "  kind: [Math]\n"
                "  stages:\n"
                "  - alpha: '0.4'\n"
                "  - beta: '0.4.0'\n"
            )
            yaml_path.write_text(good_yaml, encoding="utf-8")
            res_good = subprocess.run(
                [sys.executable, str(script), "--base", base_sha],
                cwd=repo,
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONUTF8": "1"},
            )
            self.assertEqual(res_good.returncode, 0, res_good.stdout + res_good.stderr)


if __name__ == "__main__":
    unittest.main()
