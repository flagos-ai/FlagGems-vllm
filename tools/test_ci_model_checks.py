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

import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from ci_checks import (
    check_api_logs,
    check_direct_ops_imports,
    check_exported_symbols,
    check_init_exports,
    check_no_torch_fallback,
    check_operator_markers,
    check_operator_paths,
    check_performance_reference,
    derive_changed_operators,
    sort_exports,
)
from ci_checks.model_paths import MODELS_ROOT


class ModelChecksTest(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(tmp))

    def write(self, path, source):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return path

    def test_shared_operator_coverage(self):
        op = "moe_align_block_size_small_fused"
        pkg = MODELS_ROOT / "common/ops"
        source = self.write(pkg / f"{op}.py", "def op(): return torch.add(x, y)")
        init = self.write(
            pkg / "__init__.py",
            f'from flaggems_vllm.models.common.ops.{op} import {op}\n__all__ = ["{op}"]',
        )
        test = self.write(
            Path(f"tests/test_models/common/test_{op}.py"),
            f"@pytest.mark.{op}\ndef test_op(): pass",
        )
        for path in (source, test):
            self.assertEqual(
                derive_changed_operators.derive_operators([str(path)], {op: {}}), [op]
            )
        self.assertIn(source, check_no_torch_fallback.default_files(Path(".")))
        self.assertTrue(check_no_torch_fallback.in_scope(source))
        self.assertFalse(check_no_torch_fallback.in_scope(test))
        self.assertEqual(len(check_no_torch_fallback.check_file(source)), 1)
        self.assertIn(init, check_init_exports.discover_init_files())
        self.assertIn(init, sort_exports.discover_init_files())
        exports = {
            path: check_exported_symbols.read_all(path.read_text(encoding="utf-8"))
            for path in check_exported_symbols.collect_inits()
        }
        self.assertEqual(
            check_exported_symbols.find_violations(exports, set()), [(init, op, 2)]
        )
        self.assertEqual(check_exported_symbols.find_violations(exports, {op}), [])
        self.assertEqual(check_operator_markers.find_test_file(op, {}), test)
        self.assertTrue(check_operator_markers.check_marker_in_file(test, op))

    def test_model_export_paths_are_recognized_even_after_deletion(self):
        for subdir in (
            "common",
            "common/metax/ops",
            "demo/common/ops",
            "demo/ascend/ops",
        ):
            pkg = MODELS_ROOT / subdir
            self.assertTrue(
                check_exported_symbols.is_operator_init(pkg / "__init__.py")
            )
            self.assertFalse(check_exported_symbols.is_operator_init(pkg / "foo.py"))

    def test_metax_moe_uses_exported_operator_id(self):
        path = "src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py"
        operators = {"fused_moe": {}, "fused_experts_impl": {}}
        self.assertEqual(
            derive_changed_operators.derive_operators([path], operators),
            ["fused_experts_impl"],
        )
        bench = self.write(Path("benchmark/test_fused_moe.py"), "")
        self.assertEqual(
            check_performance_reference.find_benchmark_file("fused_experts_impl"), bench
        )

    def test_model_uses_exported_id_but_tests_follow_filename(self):
        self.write(
            MODELS_ROOT / "demo/common/ops/__init__.py",
            'from .gather import gather_fp8\n__all__ = ["gather_fp8"]',
        )
        test = self.write(Path("tests/test_models/demo/test_gather.py"), "")
        bench = self.write(Path("benchmark/test_models/demo/test_gather.py"), "")
        for path in (
            MODELS_ROOT / "demo/common/ops/gather.py",
            MODELS_ROOT / "demo/metax/ops/gather.py",
            test,
            bench,
        ):
            self.assertEqual(
                derive_changed_operators.derive_operators([str(path)], {}),
                ["gather_fp8"],
            )
        self.assertEqual(check_operator_markers.find_test_file("gather_fp8", {}), test)
        self.assertEqual(
            check_performance_reference.find_benchmark_file("gather_fp8"), bench
        )
        self.assertEqual(
            derive_changed_operators.derive_operators(
                [
                    "tests/test_models/demo/__init__.py",
                    "benchmark/test_models/README.md",
                ],
                {},
            ),
            [],
        )

    def test_model_paths_and_log_prefixes(self):
        for subdir, prefix in (
            ("common/ops", "GEMS"),
            ("common/metax/ops", "GEMS_METAX"),
            ("demo/common/ops", "GEMS"),
            ("demo/ascend/ops", "GEMS_ASCEND"),
        ):
            path = MODELS_ROOT / subdir / "foo.py"
            self.assertTrue(check_operator_paths.valid_operator_path(path))
            self.assertTrue(check_api_logs.is_op_source(path))
            self.assertEqual(check_api_logs.expected_log_prefix(path), prefix)
        for subdir in (
            "demo/ops",
            "common/metax",
            "demo/_metax/ops",
            "common/common/ops",
        ):
            path = MODELS_ROOT / subdir / "foo.py"
            self.assertFalse(check_operator_paths.valid_operator_path(path))
            self.assertFalse(check_api_logs.is_op_source(path))

    def test_model_imports_go_through_public_packages(self):
        test = self.write(
            Path("tests/test_models/demo/test_foo.py"),
            "from flaggems_vllm.models.common import foo\n"
            "from flaggems_vllm.models.demo import bar\n"
            "from flaggems_vllm.models.common.ops import foo\n"
            "from flaggems_vllm.models.demo.common import ops\n"
            "importlib.import_module('flaggems_vllm.models.demo.metax.ops.bar')\n",
        )
        violations = check_direct_ops_imports._scan_file(test)
        self.assertEqual([line for line, _, _ in violations], [3, 4, 5])
