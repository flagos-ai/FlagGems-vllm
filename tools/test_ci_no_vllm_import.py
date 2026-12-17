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
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "ci_checks" / "check_no_vllm_import.py"
_SPEC = importlib.util.spec_from_file_location("check_no_vllm_import", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checker)


class CheckNoVllmImportTest(unittest.TestCase):
    def test_detects_static_dynamic_and_aliased_vllm_usage(self):
        code = "\n".join(
            [
                "import flaggems_vllm",
                "import vllm",
                "from vllm.platforms import current_platform as cp",
                "from importlib import import_module",
                "_VLLM_KDA_MODULE = 'vllm.model_executor.layers.fla.ops.kda'",
                "kda = import_module('vllm.model_executor.layers.fla.ops.kda')",
                "kda2 = import_module(_VLLM_KDA_MODULE)",
                "x = cp()",
                "y = vllm.envs.VLLM_USE_V1",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "src" / "flaggems_vllm" / "ops" / "demo.py"
            path.parent.mkdir(parents=True)
            path.write_text(code, encoding="utf-8")
            violations = checker.check_file(path)

        joined = "\n".join(violations)
        self.assertIn("import vllm", joined)
        self.assertIn("from vllm.platforms import", joined)
        self.assertIn("import_module('vllm.model_executor.layers.fla.ops.kda')", joined)
        self.assertEqual(joined.count("forbidden dynamic vllm import"), 2)
        self.assertIn("cp()", joined)
        self.assertIn("vllm.envs.VLLM_USE_V1", joined)

    def test_allows_flaggems_vllm_and_comments(self):
        code = "\n".join(
            [
                "# Do not import vllm here",
                "import flaggems_vllm",
                "from flaggems_vllm.ops import grouped_topk",
                "DOC = 'vllm.platforms'",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "src" / "flaggems_vllm" / "ops" / "ok.py"
            path.parent.mkdir(parents=True)
            path.write_text(code, encoding="utf-8")
            self.assertEqual(checker.check_file(path), [])

    def test_diff_mode_flags_only_added_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            src_file = repo / "src" / "flaggems_vllm" / "ops" / "legacy.py"
            test_file = repo / "tests" / "test_legacy.py"
            src_file.parent.mkdir(parents=True)
            test_file.parent.mkdir(parents=True)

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

            src_file.write_text(
                "from vllm.platforms import current_platform\n\n"
                "def foo():\n"
                "    return 1\n",
                encoding="utf-8",
            )
            test_file.write_text("import vllm\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "base")
            base_sha = git("rev-parse", "HEAD").stdout.strip()

            # Editing an unrelated line in a legacy file must pass in diff mode.
            src_file.write_text(
                "from vllm.platforms import current_platform\n\n"
                "def foo():\n"
                "    return 2\n",
                encoding="utf-8",
            )
            # Adding `import vllm` under tests/ must also pass (only src/ is restricted).
            test_file.write_text(
                "import vllm\nfrom vllm import LLM\n", encoding="utf-8"
            )
            res_ok = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--root",
                    str(repo),
                    "--base",
                    base_sha,
                    "src/flaggems_vllm/ops/legacy.py",
                    "tests/test_legacy.py",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)

            # Adding a new vllm import/call under src/ must fail in diff mode.
            src_file.write_text(
                "from vllm.platforms import current_platform\n"
                "from vllm.envs import VLLM_USE_V1\n\n"
                "def foo():\n"
                "    return current_platform()\n",
                encoding="utf-8",
            )
            res_bad = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--root",
                    str(repo),
                    "--base",
                    base_sha,
                    "src/flaggems_vllm/ops/legacy.py",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_bad.returncode, 1, res_bad.stdout + res_bad.stderr)
            self.assertIn("from vllm.envs import", res_bad.stdout)
            self.assertIn("current_platform()", res_bad.stdout)
            self.assertNotIn("from vllm.platforms", res_bad.stdout)


if __name__ == "__main__":
    unittest.main()
