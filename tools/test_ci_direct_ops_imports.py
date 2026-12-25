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
SCRIPT_PATH = REPO_ROOT / "tools" / "ci_checks" / "check_direct_ops_imports.py"
_SPEC = importlib.util.spec_from_file_location("check_direct_ops_imports", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checker)


class CheckDirectOpsImportsTest(unittest.TestCase):
    def _scan(self, code: str) -> list[tuple[int, str, str]]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tests" / "test_demo.py"
            path.parent.mkdir(parents=True)
            path.write_text(code, encoding="utf-8")
            return checker._scan_file(path)

    def test_detects_static_ops_and_backend_imports(self):
        code = "\n".join(
            [
                "from flaggems_vllm.ops import grouped_topk",
                "from flaggems_vllm.ops.ihc import ihc_post",
                "from flaggems_vllm import ops",
                "import flaggems_vllm.ops.moe_align_block_size",
                "from flaggems_vllm.runtime.backend._mthreads.ops.fused_moe import foo",
                "from flaggems_vllm.runtime.backend import _hygon",
                "import flaggems_vllm.runtime.backend._ascend.a5.FLA",
            ]
        )
        violations = self._scan(code)
        lines = [line for line, _, _ in violations]
        self.assertEqual(lines, [1, 2, 3, 4, 5, 6, 7])

    def test_detects_dynamic_imports(self):
        code = "\n".join(
            [
                "import importlib",
                "import importlib as il",
                "from importlib import import_module",
                "from importlib import import_module as im",
                "from importlib.util import find_spec",
                "_MOD = 'flaggems_vllm.runtime.backend._ascend.ops.unpack_seq'",
                "vendor = 'mthreads'",
                "m1 = import_module('flaggems_vllm.runtime.backend._mthreads.ops.fused_moe')",
                "m2 = importlib.import_module('flaggems_vllm.ops.reshape_and_cache_flash')",
                "m3 = il.import_module(f'flaggems_vllm.runtime.backend._{vendor}.ops.foo')",
                "m4 = im(_MOD)",
                "m5 = __import__('flaggems_vllm.runtime.backend._metax.ops.top_k_top_p')",
                "m6 = find_spec('flaggems_vllm.ops.ihc')",
                "m7 = import_module('.fused_moe', package='flaggems_vllm.runtime.backend._mthreads.ops')",
                "m8 = import_module(name='flaggems_vllm.ops.' + vendor)",
            ]
        )
        violations = self._scan(code)
        lines = [line for line, _, _ in violations]
        self.assertEqual(lines, [8, 9, 10, 11, 12, 13, 14, 15])

    def test_allows_public_api_runtime_helpers_and_noqa(self):
        code = "\n".join(
            [
                "import flaggems_vllm",
                "from importlib import import_module",
                "from flaggems_vllm.runtime import torch_device_fn",
                "from flaggems_vllm.runtime.backend import BackendArchEvent",
                "ops_dict = dict(flaggems_vllm.runtime.backend.get_customized_ops())",
                "assert op.__module__.startswith(f'flaggems_vllm.runtime.backend.{b}.')",
                "from flaggems_vllm.ops import foo  # noqa: flaggems_vllm_dispatch",
                "m = import_module(",
                "    'flaggems_vllm.runtime.backend._mthreads.ops.fused_moe'",
                ")  # noqa: flaggems_vllm_dispatch",
                "v = import_module('vllm.model_executor.layers.mhc')",
                "x = flaggems_vllm.grouped_topk",
            ]
        )
        self.assertEqual(self._scan(code), [])

    def test_diff_mode_catches_new_dynamic_backend_import_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            test_file = repo / "tests" / "test_demo.py"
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

            test_file.write_text(
                "from importlib import import_module\n"
                "old = import_module('flaggems_vllm.runtime.backend._hygon.ops.old')\n",
                encoding="utf-8",
            )
            git("add", ".")
            git("commit", "-m", "base")
            base_sha = git("rev-parse", "HEAD").stdout.strip()

            # Unchanged legacy line must not fail incremental check.
            test_file.write_text(
                "from importlib import import_module\n"
                "old = import_module('flaggems_vllm.runtime.backend._hygon.ops.old')\n"
                "ok = 1\n",
                encoding="utf-8",
            )
            res_ok = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--base", base_sha],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)

            # Adding PR #2022 style import_module must fail incremental check.
            test_file.write_text(
                "from importlib import import_module\n"
                "old = import_module('flaggems_vllm.runtime.backend._hygon.ops.old')\n"
                "backend = import_module('flaggems_vllm.runtime.backend._mthreads.ops.fused_moe')\n",
                encoding="utf-8",
            )
            res_bad = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--base", base_sha],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_bad.returncode, 1)
            self.assertIn("import_module", res_bad.stderr)
            self.assertIn("fused_moe", res_bad.stderr)


if __name__ == "__main__":
    unittest.main()
