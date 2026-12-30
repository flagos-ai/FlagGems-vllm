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

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_exported_symbols.py"
INVENTORY = (
    "ops:\n- id: configured_export\n- id: legacy_missing\n  for: [_legacy_missing]\n"
)
MISSING_EXPORTS = "conf/operators_without_exports.yaml"


class ExportedSymbolsTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)
        conf = self.root / "conf"
        conf.mkdir()
        (conf / "operators.yaml").write_text(INVENTORY, encoding="utf-8")
        (conf / "unrecognized_operators.yaml").write_text(
            "ops:\n- id: _legacy_missing\n", encoding="utf-8"
        )
        (self.root / MISSING_EXPORTS).write_text("- legacy_missing\n", encoding="utf-8")
        generic = self.root / "src/flaggems_vllm/ops"
        generic.mkdir(parents=True)
        (generic / "__init__.py").write_text(
            '__all__ = ["_legacy_missing"]\n', encoding="utf-8"
        )
        backend = self.root / "src/flaggems_vllm/runtime/backend/_vendor/model/ops"
        backend.mkdir(parents=True)
        self.init = backend / "__init__.py"
        self.init.write_text('__all__ = ["configured_export"]\n', encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(
            ["git", "config", "core.autocrlf", "false"], cwd=self.root, check=True
        )
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "Base exports",
            ],
            cwd=self.root,
            check=True,
        )

    def run_check(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_full_audit_requires_exact_id(self):
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Operator id 'legacy_missing' has no same-named __all__ export",
            result.stdout,
        )
        self.assertNotIn("Operator id 'configured_export'", result.stdout)
        self.assertIn("0 undeclared export(s)", result.stdout)

    def test_pr_checks_selected_operator_with_existing_missing_export(self):
        self.assertEqual(self.run_check("--base", "HEAD").returncode, 0)
        result = self.run_check("--base", "HEAD", "--operators", '["legacy_missing"]')
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Operator id 'legacy_missing' has no same-named __all__ export",
            result.stdout,
        )

    def test_pr_checks_new_and_modified_metadata(self):
        (self.root / "conf/operators.yaml").write_text(
            INVENTORY + "  description: Updated description\n- id: new_operator\n",
            encoding="utf-8",
        )
        self.init.write_text(
            '__all__ = ["configured_export", "new_operator"]\n', encoding="utf-8"
        )
        result = self.run_check("--base", "HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Operator id 'legacy_missing' has no same-named __all__ export",
            result.stdout,
        )
        self.assertNotIn("Operator id 'new_operator'", result.stdout)

        self.init.write_text('__all__ = ["configured_export"]\n', encoding="utf-8")
        (self.root / MISSING_EXPORTS).write_text(
            "- legacy_missing\n- new_operator\n", encoding="utf-8"
        )
        result = self.run_check("--base", "HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Operator id 'new_operator' has no same-named __all__ export",
            result.stdout,
        )

    def test_pr_checks_removal_of_last_export(self):
        self.init.unlink()
        result = self.run_check("--base", "HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Operator id 'configured_export' has no same-named __all__ export",
            result.stdout,
        )
        self.assertNotIn("Operator id 'legacy_missing'", result.stdout)

        (self.root / "src/flaggems_vllm/ops/__init__.py").write_text(
            '__all__ = ["_legacy_missing", "configured_export"]\n', encoding="utf-8"
        )
        self.assertEqual(self.run_check("--base", "HEAD").returncode, 0)

    def test_pr_checks_list_of_existing_missing_exports(self):
        (self.root / MISSING_EXPORTS).write_text("[]\n", encoding="utf-8")
        result = self.run_check("--base", "HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Operator id 'legacy_missing' has no same-named __all__ export",
            result.stdout,
        )

        self.init.write_text(
            '__all__ = ["configured_export", "legacy_missing"]\n', encoding="utf-8"
        )
        (self.root / MISSING_EXPORTS).write_text("- legacy_missing\n", encoding="utf-8")
        result = self.run_check("--base", "HEAD")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "Remove 'legacy_missing' from conf/operators_without_exports.yaml",
            result.stdout,
        )

        (self.root / MISSING_EXPORTS).write_text("[]\n", encoding="utf-8")
        self.assertEqual(self.run_check("--base", "HEAD").returncode, 0)


if __name__ == "__main__":
    unittest.main()
