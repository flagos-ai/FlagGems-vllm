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
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import run_ci_targets
import select_backends
import select_tests


class TemporaryRepositoryTestCase(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.repo_root = Path(self.temporary_directory.name)
        (self.repo_root / "tests/deep/nested").mkdir(parents=True)
        (self.repo_root / "benchmark/deep/nested").mkdir(parents=True)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def make_file(self, relative_path: str) -> None:
        path = self.repo_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


class SelectTestsTest(TemporaryRepositoryTestCase):
    def test_model_operator_selection_is_scoped_to_its_model(self):
        op = "gather_nvfp4_index_k"
        model = "test_models/minimax_m3"
        for root in ("tests", "benchmark"):
            for directory in (root, f"{root}/{model}", f"{root}/test_models/other"):
                self.make_file(f"{directory}/test_{op}.py")
            self.make_file(f"{root}/{model}/test_unrelated.py")

        expected = (
            "selected",
            [f"tests/{model}/test_{op}.py"],
            [f"benchmark/{model}/test_{op}.py"],
        )
        for backend in ("common", "ascend", "hygon", "metax", "mthreads", "thead"):
            with self.subTest(backend=backend):
                path = f"src/flaggems_vllm/models/minimax_m3/{backend}/ops/{op}.py"
                self.assertEqual(
                    select_tests.select_targets(self.repo_root, [path]), expected
                )
        self.assertEqual(
            select_tests.select_targets(self.repo_root, expected[2]), expected
        )
        for path in (f"src/flaggems_vllm/ops/{op}.py", f"benchmark/test_{op}.py"):
            with self.subTest(path=path):
                self.assertEqual(
                    select_tests.select_targets(self.repo_root, [path]),
                    ("selected", [f"tests/test_{op}.py"], [f"benchmark/test_{op}.py"]),
                )

    def test_model_exports_and_shared_code_select_affected_suites(self):
        files = ["m1/test_x.py", "m1/test_y.py", "m2/test_x.py"]
        for root in ("tests", "benchmark"):
            self.make_file(f"{root}/test_legacy.py")
            for name in files:
                self.make_file(f"{root}/test_models/{name}")

        for path, affected in (
            ("m1/__init__.py", files[:2]),
            ("m1/common/ops/__init__.py", files[:2]),
            ("m1/ascend/ops/helpers.py", files[:2]),
            ("common/ops/shared.py", files),
            ("__init__.py", files),
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    select_tests.select_targets(
                        self.repo_root, [f"src/flaggems_vllm/models/{path}"]
                    ),
                    (
                        "selected",
                        [f"tests/test_models/{name}" for name in affected],
                        [f"benchmark/test_models/{name}" for name in affected],
                    ),
                )

    def test_model_tuning_key_uses_source_model_scope(self):
        path = "src/flaggems_vllm/models/m1/common/ops/x.py"
        self.make_file(path)
        (self.repo_root / path).write_text(
            'get_tuned_config("x_key")', encoding="utf-8"
        )
        for root in ("tests", "benchmark"):
            self.make_file(f"{root}/test_x.py")
            self.make_file(f"{root}/test_models/m1/test_x.py")
        self.assertEqual(
            select_tests._targets_for_tuning_keys(
                self.repo_root,
                {"x_key"},
                set(select_tests.existing_tests(self.repo_root)),
                set(select_tests.existing_benchmarks(self.repo_root)),
            ),
            (
                {"tests/test_models/m1/test_x.py"},
                {"benchmark/test_models/m1/test_x.py"},
                set(),
            ),
        )

    def test_lightning_attention_and_linear_decode_select_separate_suites(self):
        prefill, decode = "lightning_attention", "linear_decode_forward"
        for op in (prefill, decode):
            self.make_file(f"tests/test_{op}.py")
            self.make_file(f"benchmark/test_{op}.py")

        def check(source, *expected):
            with self.subTest(source=source):
                _, tests, benchmarks = select_tests.select_targets(
                    self.repo_root, [source]
                )
                self.assertEqual(tests, [f"tests/test_{op}.py" for op in expected])
                self.assertEqual(
                    benchmarks, [f"benchmark/test_{op}.py" for op in expected]
                )

        root = "src/flaggems_vllm/runtime/backend"
        check(f"{root}/_enflame/ops/{prefill}.py", prefill, decode)
        for op in (prefill, decode):
            check(f"src/flaggems_vllm/ops/{op}.py", op)
            for backend in ("_hygon", "_metax", "_mthreads"):
                check(f"{root}/{backend}/ops/{op}.py", op)

            # These prefill files also define helpers used by decode.
            affected = (prefill, decode) if op == prefill else (decode,)
            check(f"tests/test_{op}.py", *affected)
            check(f"benchmark/test_{op}.py", *affected)
            for backend in ("_ascend", "_nvidia/hopper", "_thead"):
                check(f"{root}/{backend}/ops/{op}.py", *affected)

    def test_megamhc_helpers_select_operator_tests_and_benchmarks(self):
        self.make_file("tests/test_megamhc.py")
        self.make_file("benchmark/test_megamhc.py")
        for source in (
            "megamhc.py",
            "megamhc_kernel.py",
            "megamhc_post_async.py",
            "megamhc_tle.py",
        ):
            with self.subTest(source=source):
                self.assertEqual(
                    select_tests.select_targets(
                        self.repo_root,
                        [f"src/flaggems_vllm/runtime/backend/_thead/ops/{source}"],
                    ),
                    (
                        "smoke",
                        ["tests/test_megamhc.py"],
                        ["benchmark/test_megamhc.py"],
                    ),
                )

    def test_environment_and_operator_changes_are_combined(self):
        self.make_file("tests/test_mul.py")

        mode, tests, benchmarks = select_tests.select_targets(
            self.repo_root,
            ["pyproject.toml", "src/flaggems_vllm/ops/mul.py"],
        )

        self.assertEqual(mode, "smoke")
        self.assertEqual(tests, ["tests/test_mul.py"])
        self.assertEqual(benchmarks, [])

    def test_flaggems_environment_helper_triggers_preflight(self):
        for path in ("tools/install_flag_gems.sh", "tools/prepare-flaggems-ci-env.sh"):
            with self.subTest(path=path):
                self.assertEqual(
                    select_tests.select_targets(self.repo_root, [path]),
                    ("smoke", [], []),
                )

    def test_unknown_operator_change_selects_all_tests(self):
        self.make_file("tests/test_first.py")
        self.make_file("tests/deep/nested/test_second.py")

        mode, tests, _ = select_tests.select_targets(
            self.repo_root,
            ["src/flaggems_vllm/ops/unknown_operator.py"],
        )

        self.assertEqual(mode, "selected")
        self.assertEqual(
            tests,
            ["tests/deep/nested/test_second.py", "tests/test_first.py"],
        )

    def test_nvidia_tuning_changes_select_all_functional_tests(self):
        self.make_file("tests/test_first.py")
        self.make_file("tests/deep/nested/test_second.py")
        self.make_file("benchmark/test_first.py")

        for directory in ("_nvidia", "_nvidia/hopper"):
            with self.subTest(directory=directory):
                mode, tests, benchmarks = select_tests.select_targets(
                    self.repo_root,
                    [
                        f"src/flaggems_vllm/runtime/backend/{directory}/tune_configs.yaml"
                    ],
                )
                self.assertEqual(mode, "smoke")
                self.assertEqual(
                    tests,
                    ["tests/deep/nested/test_second.py", "tests/test_first.py"],
                )
                self.assertEqual(benchmarks, [])

    def test_new_operator_with_init_and_tuning_selects_only_target_test(self):
        def git(*args: str) -> str:
            return subprocess.check_output(
                ["git", *args], cwd=self.repo_root, text=True
            ).strip()

        def write(rel: str, content: str) -> None:
            target = self.repo_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        git("init")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.invalid")
        write("tests/test_unrelated.py", "def test_ok(): pass\n")
        write("tests/test_min_p.py", "def test_min_p(): pass\n")
        write(
            "src/flaggems_vllm/ops/min_p.py",
            'def f(): return get_tuned_config("min_p_single_tile")\n',
        )
        write(
            "src/flaggems_vllm/ops/__init__.py",
            'from flaggems_vllm.ops.min_p import min_p\n__all__ = ["min_p"]\n',
        )
        write(
            "src/flaggems_vllm/__init__.py",
            '_COMPAT_OP_ALIASES = {}\n__all__ = [\n    "min_p",\n]\n',
        )
        write(
            "src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml",
            "min_p_single_tile:\n  - META: {WARPS: 2}\n",
        )
        git("add", ".")
        git("commit", "-m", "base")
        base_sha = git("rev-parse", "HEAD")

        # Simulate adding a brand-new operator (like PR #1808).
        write(
            "src/flaggems_vllm/ops/apply_grammar_bitmask.py",
            'def op(): return get_tuned_config("apply_grammar_bitmask")\n',
        )
        write("tests/test_apply_grammar_bitmask.py", "def test_new(): pass\n")
        write(
            "src/flaggems_vllm/ops/__init__.py",
            "from flaggems_vllm.ops.apply_grammar_bitmask import apply_grammar_bitmask\n"
            "from flaggems_vllm.ops.min_p import min_p\n"
            '__all__ = ["apply_grammar_bitmask", "min_p"]\n',
        )
        write(
            "src/flaggems_vllm/__init__.py",
            '_COMPAT_OP_ALIASES = {}\n__all__ = [\n    "apply_grammar_bitmask",\n    "min_p",\n]\n',
        )
        write(
            "src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml",
            "min_p_single_tile:\n  - META: {WARPS: 2}\n"
            "apply_grammar_bitmask:\n  - META: {BLOCK_SIZE: 128}\n",
        )
        git("add", ".")
        git("commit", "-m", "add op")
        head_sha = git("rev-parse", "HEAD")

        mode, tests, _ = select_tests.select_targets(
            self.repo_root,
            [
                "src/flaggems_vllm/__init__.py",
                "src/flaggems_vllm/ops/__init__.py",
                "src/flaggems_vllm/ops/apply_grammar_bitmask.py",
                "src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml",
                "tests/test_apply_grammar_bitmask.py",
            ],
            diff_range=f"{base_sha}...{head_sha}",
        )
        self.assertEqual(mode, "smoke")
        self.assertEqual(tests, ["tests/test_apply_grammar_bitmask.py"])

        # Tuning-only edit selects only the op using that tuning key.
        write(
            "src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml",
            "min_p_single_tile:\n  - META: {WARPS: 4}\n"
            "apply_grammar_bitmask:\n  - META: {BLOCK_SIZE: 128}\n",
        )
        git("add", ".")
        git("commit", "-m", "tune min_p")
        tune_sha = git("rev-parse", "HEAD")
        mode, tests, _ = select_tests.select_targets(
            self.repo_root,
            ["src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml"],
            diff_range=f"{head_sha}...{tune_sha}",
        )
        self.assertEqual(mode, "smoke")
        self.assertEqual(tests, ["tests/test_min_p.py"])

        # Core init logic change outside __all__ still fails closed.
        write(
            "src/flaggems_vllm/__init__.py",
            '_COMPAT_OP_ALIASES = {"x": "y"}\n__all__ = [\n    "apply_grammar_bitmask",\n    "min_p",\n]\n',
        )
        git("add", ".")
        git("commit", "-m", "edit init alias")
        alias_sha = git("rev-parse", "HEAD")
        mode, tests, _ = select_tests.select_targets(
            self.repo_root,
            ["src/flaggems_vllm/__init__.py"],
            diff_range=f"{tune_sha}...{alias_sha}",
        )
        self.assertEqual(mode, "smoke")
        self.assertEqual(
            tests,
            [
                "tests/test_apply_grammar_bitmask.py",
                "tests/test_min_p.py",
                "tests/test_unrelated.py",
            ],
        )

    def test_marlin_kernels_select_their_backend_entry_targets(self):
        self.make_file("tests/test_fused_marlin_moe.py")
        self.make_file("tests/test_unrelated.py")
        for filename in select_tests.MARLIN_BENCHMARKS.values():
            self.make_file(filename)
        for backend, module, count in (
            ("nvidia", "fp8_launcher", 3),
            ("metax", "quant", 2),
            ("thead", "dense", 4),
        ):
            with self.subTest(backend=backend):
                root = f"src/flaggems_vllm/runtime/backend/_{backend}/ops"
                targets = select_tests.select_targets(
                    self.repo_root, [f"{root}/marlin_moe/{module}.py"]
                )
                self.assertEqual(
                    targets,
                    select_tests.select_targets(
                        self.repo_root, [f"{root}/fused_marlin_moe.py"]
                    ),
                )
                self.assertEqual(targets[1], ["tests/test_fused_marlin_moe.py"])
                self.assertEqual(len(targets[2]), count)

    def test_benchmark_changes_keep_functional_tests_without_benchmarks(self):
        cases = (
            ("deep/nested/test_mul.py", "tests/deep/nested/test_mul.py"),
            ("test_models/m1/test_mul.py", "tests/test_models/m1/test_mul.py"),
            ("test_fused_marlin_moe_w8a16_fp8.py", "tests/test_fused_marlin_moe.py"),
            ("test_fused_marlin_moe_w8a16_int8.py", "tests/test_fused_marlin_moe.py"),
        )
        changed_files = self.repo_root / "changed.txt"
        for benchmark, target in cases:
            with self.subTest(benchmark=benchmark):
                self.make_file(f"benchmark/{benchmark}")
                self.make_file(target)
                changed_files.write_text(f"benchmark/{benchmark}\n", encoding="utf-8")
                result = subprocess.run(
                    [
                        sys.executable,
                        str(Path(select_tests.__file__).resolve()),
                        "--repo-root",
                        str(self.repo_root),
                        "--changed-files",
                        str(changed_files),
                        "--no-benchmarks",
                        "--format",
                        "json",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                payload = json.loads(result.stdout)
                self.assertEqual(payload["mode"], "selected")
                self.assertEqual(payload["tests"], [target])
                self.assertEqual(payload["benchmarks"], [])

    def test_docs_and_environment_changes_keep_zero_operator_targets(self):
        self.make_file("tests/test_mul.py")
        self.make_file("benchmark/test_mul.py")
        cases = (
            ("docs/guide.md", "skip"),
            ("pyproject.toml", "smoke"),
            ("src/flaggems_vllm/runtime/backend/_nvidia/__init__.py", "smoke"),
            ("src/flaggems_vllm/runtime/backend/_metax/tune_configs.yaml", "smoke"),
        )
        for path, mode in cases:
            with self.subTest(path=path):
                self.assertEqual(
                    select_tests.select_targets(self.repo_root, [path]),
                    (mode, [], []),
                )

    def test_backend_operator_change_selects_matching_test(self):
        self.make_file("tests/test_mul.py")

        mode, tests, benchmarks = select_tests.select_targets(
            self.repo_root,
            ["src/flaggems_vllm/runtime/backend/_iluvatar/ops/mul.py"],
        )

        self.assertEqual(mode, "smoke")
        self.assertEqual(tests, ["tests/test_mul.py"])
        self.assertEqual(benchmarks, [])

    def test_documentation_change_is_skipped(self):
        self.assertEqual(
            select_tests.select_targets(self.repo_root, ["docs/guide.md"]),
            ("skip", [], []),
        )

    def test_nested_target_with_spaces_is_preserved(self):
        target = "tests/deep/nested/test_space name.py"
        self.make_file(target)

        mode, tests, _ = select_tests.select_targets(self.repo_root, [target])

        self.assertEqual(mode, "selected")
        self.assertEqual(tests, [target])

    def test_reads_null_delimited_unicode_paths(self):
        changed_files = self.repo_root / "changed.bin"
        changed_files.write_bytes("tests/test 空格.py\0docs/a.md\0".encode())
        self.assertEqual(
            select_tests.read_changed_files(str(changed_files)),
            ["tests/test 空格.py", "docs/a.md"],
        )

    def test_missing_changed_files_input_fails(self):
        with self.assertRaises(FileNotFoundError):
            select_tests.read_changed_files(str(self.repo_root / "missing"))

    def test_shard_targets_round_robin_covers_all_without_overlap(self):
        items = [f"tests/test_{i}.py" for i in range(10)]
        shards = [select_tests.shard_targets(items, i, 4) for i in range(4)]

        self.assertEqual([len(s) for s in shards], [3, 3, 2, 2])
        flattened = sorted(item for shard in shards for item in shard)
        self.assertEqual(flattened, sorted(items))

    def test_shard_targets_rejects_invalid_bounds(self):
        with self.assertRaises(ValueError):
            select_tests.shard_targets(["a"], 0, 0)
        with self.assertRaises(ValueError):
            select_tests.shard_targets(["a"], 2, 2)
        with self.assertRaises(ValueError):
            select_tests.shard_targets(["a"], -1, 2)

    def test_cli_all_benchmarks_and_sharding(self):
        for i in range(5):
            self.make_file(f"benchmark/test_op_{i}.py")
        self.make_file("benchmark/test_FLA/test_nested.py")

        collected = []
        for idx in range(3):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parent / "select_tests.py"),
                    "--repo-root",
                    str(self.repo_root),
                    "--all-benchmarks",
                    "--shard-index",
                    str(idx),
                    "--total-shards",
                    "3",
                    "--format",
                    "json",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "all")
            self.assertEqual(payload["tests"], [])
            collected.extend(payload["benchmarks"])

        self.assertEqual(
            sorted(collected),
            [
                "benchmark/test_FLA/test_nested.py",
                *(f"benchmark/test_op_{i}.py" for i in range(5)),
            ],
        )

    def test_cli_empty_shard_sets_skip_mode(self):
        self.make_file("benchmark/test_only_one.py")
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "select_tests.py"),
                "--repo-root",
                str(self.repo_root),
                "--all-benchmarks",
                "--shard-index",
                "1",
                "--total-shards",
                "2",
                "--format",
                "github",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("mode=skip", proc.stdout)
        self.assertIn("should_run=false", proc.stdout)

    def test_cli_blacklist_excludes_targets_before_sharding(self):
        for i in range(4):
            self.make_file(f"tests/test_op_{i}.py")
        blacklist = self.repo_root / "blacklist.txt"
        blacklist.write_text(
            "# comment line\n\ntests/test_op_1.py # inline reason\n",
            encoding="utf-8",
        )

        collected = []
        for idx in range(2):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parent / "select_tests.py"),
                    "--repo-root",
                    str(self.repo_root),
                    "--all-tests",
                    "--blacklist",
                    str(blacklist),
                    "--shard-index",
                    str(idx),
                    "--total-shards",
                    "2",
                    "--format",
                    "json",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(proc.stdout)
            collected.extend(payload["tests"])

        self.assertEqual(
            sorted(collected),
            ["tests/test_op_0.py", "tests/test_op_2.py", "tests/test_op_3.py"],
        )


class SelectBackendsTest(unittest.TestCase):
    registry = [
        {
            "backend": "ascend-cann900",
            "runner_label": "ascend",
            "label": "vendor/Ascend",
            "gpu_check": "tools/gpu_check_ascend.sh",
            "enabled": True,
        },
        {
            "backend": "kunlunxin",
            "runner_label": "kunlunxin",
            "label": "vendor/Kunlunxin",
            "gpu_check": "tools/gpu_check_kunlunxin.sh",
            "enabled": True,
        },
        {
            "backend": "nvidia-cuda133",
            "runner_label": "h20",
            "label": "vendor/NVIDIA",
            "gpu_check": "tools/gpu_check_nvidia.sh",
            "enabled": True,
            "run_by_default": True,
            "timeout_minutes": 60,
            "uv_refresh": "1",
        },
    ]

    def test_pr_label_selects_only_matching_backend(self):
        selected = select_backends.select_backends(
            self.registry,
            {"vendor/Ascend"},
            all_enabled=False,
            auto_selected_backends=set(),
        )
        self.assertEqual([entry["backend"] for entry in selected], ["ascend-cann900"])

    def test_all_enabled_includes_nvidia_h20(self):
        selected = select_backends.select_backends(
            self.registry,
            set(),
            all_enabled=True,
            auto_selected_backends=set(),
        )
        self.assertEqual(
            [entry["backend"] for entry in selected],
            ["ascend-cann900", "kunlunxin", "nvidia-cuda133"],
        )

    def test_include_defaults_selects_run_by_default_backends(self):
        selected_without_defaults = select_backends.select_backends(
            self.registry,
            set(),
            all_enabled=False,
            auto_selected_backends=set(),
            include_defaults=False,
        )
        self.assertEqual(selected_without_defaults, [])

        selected = select_backends.select_backends(
            self.registry,
            set(),
            all_enabled=False,
            auto_selected_backends=set(),
            include_defaults=True,
        )
        self.assertEqual(
            selected,
            [
                {
                    "backend": "nvidia-cuda133",
                    "runner_label": "h20",
                    "gpu_check": "tools/gpu_check_nvidia.sh",
                    "timeout_minutes": 60,
                    "uv_refresh": "1",
                }
            ],
        )

    def test_backend_source_change_selects_vendor_without_a_label(self):
        selected = select_backends.select_backends(
            self.registry,
            set(),
            all_enabled=False,
            changed_files={"src/flaggems_vllm/runtime/backend/_kunlunxin/ops/mul.py"},
            auto_selected_backends={"kunlunxin"},
        )
        self.assertEqual(
            [entry["backend"] for entry in selected],
            ["kunlunxin"],
        )

    def test_path_inference_selects_only_preflight_verified_backends(self):
        selected = select_backends.select_backends(
            self.registry,
            set(),
            all_enabled=False,
            changed_files={
                "src/flaggems_vllm/runtime/backend/_ascend/ops/mul.py",
                "src/flaggems_vllm/runtime/backend/_kunlunxin/ops/mul.py",
            },
            auto_selected_backends={"ascend-cann900"},
        )
        self.assertEqual(
            [entry["backend"] for entry in selected],
            ["ascend-cann900"],
        )

    def test_exact_label_overrides_automatic_selection_readiness(self):
        selected = select_backends.select_backends(
            self.registry,
            {"vendor/Kunlunxin"},
            all_enabled=False,
            auto_selected_backends=set(),
        )
        self.assertEqual(
            [entry["backend"] for entry in selected],
            ["kunlunxin"],
        )

    def test_all_enabled_overrides_automatic_selection_readiness(self):
        selected = select_backends.select_backends(
            self.registry,
            set(),
            all_enabled=True,
            auto_selected_backends=set(),
        )
        self.assertEqual(
            [entry["backend"] for entry in selected],
            ["ascend-cann900", "kunlunxin", "nvidia-cuda133"],
        )

    def test_loads_auto_selected_backends_from_capabilities(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "capabilities.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "defaults": {"auto_select": False},
                        "backends": {
                            "ascend-cann900": {"auto_select": True},
                            "kunlunxin": {},
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                select_backends.load_auto_selected_backends(path),
                {"ascend-cann900"},
            )

    def test_capabilities_must_default_to_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "capabilities.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "defaults": {"auto_select": True},
                        "backends": {},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must be false"):
                select_backends.load_auto_selected_backends(path)

    def test_capabilities_reject_non_boolean_backend_override(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "capabilities.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "defaults": {"auto_select": False},
                        "backends": {"kunlunxin": {"auto_select": "yes"}},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must be a boolean"):
                select_backends.load_auto_selected_backends(path)

    def test_unknown_auto_selected_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing from registry"):
            select_backends.select_backends(
                self.registry,
                set(),
                all_enabled=False,
                auto_selected_backends={"misspelled-backend"},
            )

    def test_explicit_selection_cannot_enable_disabled_backends(self):
        registry = [
            {
                "backend": "disabled-vendor",
                "runner_label": "disabled",
                "label": "vendor/Disabled",
                "gpu_check": "",
                "enabled": False,
                "run_by_default": True,
            },
            self.registry[2],
        ]
        selected = select_backends.select_backends(
            registry,
            {"vendor/Disabled", "vendor/NVIDIA"},
            all_enabled=True,
            auto_selected_backends=set(),
            include_defaults=True,
        )
        self.assertEqual([entry["backend"] for entry in selected], ["nvidia-cuda133"])

    def test_repository_registry_selects_h20_by_default(self):
        repo_root = Path(__file__).resolve().parents[1]
        registry = select_backends.load_registry(repo_root / ".github/backends.json")
        capabilities = select_backends.load_auto_selected_backends(
            repo_root / ".github/backend-capabilities.json"
        )
        selected = select_backends.select_backends(
            registry,
            set(),
            all_enabled=False,
            auto_selected_backends=capabilities,
            include_defaults=True,
        )
        self.assertEqual(
            selected,
            [
                {
                    "backend": "nvidia-cuda133",
                    "runner_label": "h20",
                    "gpu_check": "tools/gpu_check_nvidia.sh",
                    "timeout_minutes": 60,
                    "uv_refresh": "1",
                }
            ],
        )

    def test_unrelated_source_change_does_not_select_a_vendor(self):
        selected = select_backends.select_backends(
            self.registry,
            set(),
            all_enabled=False,
            changed_files={"src/flaggems_vllm/ops/mul.py"},
            auto_selected_backends=set(),
        )
        self.assertEqual(selected, [])

    def test_label_json_requires_string_array(self):
        with self.assertRaises(ValueError):
            select_backends.parse_labels('{"vendor": "Ascend"}')


class RunCiTargetsTest(TemporaryRepositoryTestCase):
    def test_json_round_trip_and_safe_argv(self):
        target = "tests/deep/nested/test_$(touch pwned) 空格.py"
        self.make_file(target)
        raw = json.dumps(
            {
                "schema_version": 1,
                "mode": "selected",
                "tests": [target],
                "benchmarks": [],
            }
        )

        targets = run_ci_targets.load_targets(raw)
        validated = run_ci_targets.validate_target(self.repo_root, target, "tests")
        command = run_ci_targets.build_commands(targets)[0]

        self.assertEqual(validated, target)
        self.assertEqual(command[-1], target)
        self.assertNotIn("touch", command)

    def test_policy_is_fail_closed_by_default(self):
        targets = {"tests": ["tests/test_op.py"], "benchmarks": []}
        policy = {
            "allow_all_tests": False,
            "tests_allow": [],
            "benchmarks_enabled": False,
            "allow_all_benchmarks": False,
            "benchmarks_allow": [],
        }
        self.assertEqual(
            run_ci_targets.apply_policy(targets, policy),
            {"tests": [], "benchmarks": []},
        )

    def test_primary_backends_allow_all_selected_tests_and_allowlist_smoke(self):
        repo_root = Path(__file__).resolve().parents[1]
        targets = {
            "mode": "smoke",
            "tests": ["tests/test_apply_grammar_bitmask.py", "tests/test_flash_mla.py"],
            "benchmarks": ["benchmark/test_apply_grammar_bitmask.py"],
        }
        for backend in (
            "ascend-cann900",
            "hygon",
            "iluvatar",
            "metax-maca3810",
            "mthreads-musa520",
            "thead",
        ):
            with self.subTest(backend=backend):
                policy = run_ci_targets.load_policy(
                    repo_root / ".github/backend-capabilities.json", backend
                )
                self.assertEqual(
                    run_ci_targets.apply_policy(targets, policy)["tests"],
                    targets["tests"],
                )
                smoke_only = run_ci_targets.apply_policy(
                    {"mode": "smoke", "tests": [], "benchmarks": []}, policy
                )
                self.assertEqual(smoke_only["tests"], policy["smoke_tests"])
                self.assertTrue(len(smoke_only["tests"]) > 0)

    def test_smoke_whitelist_ignored_outside_smoke_mode(self):
        policy = {
            "allow_all_tests": True,
            "tests_allow": [],
            "smoke_tests": ["tests/test_smoke.py"],
            "benchmarks_enabled": False,
            "allow_all_benchmarks": False,
            "benchmarks_allow": [],
        }
        self.assertEqual(
            run_ci_targets.apply_policy(
                {"mode": "skip", "tests": [], "benchmarks": []}, policy
            ),
            {"tests": [], "benchmarks": []},
        )
        self.assertEqual(
            run_ci_targets.apply_policy(
                {"mode": "smoke", "tests": [], "benchmarks": []}, policy
            ),
            {"tests": ["tests/test_smoke.py"], "benchmarks": []},
        )

    def test_benchmark_command_uses_bounded_iterations(self):
        commands = run_ci_targets.build_commands(
            {"tests": [], "benchmarks": ["benchmark/test_op.py"]}
        )
        self.assertIn("--warmup", commands[0])
        self.assertEqual(commands[0][commands[0].index("--warmup") + 1], "1")
        self.assertIn("--iter", commands[0])
        self.assertEqual(commands[0][commands[0].index("--iter") + 1], "1")

    def test_benchmark_command_places_targets_before_conftest_options(self):
        commands = run_ci_targets.build_commands(
            {
                "tests": [],
                "benchmarks": [
                    "benchmark/test_a.py",
                    "benchmark/test_b.py",
                ],
            }
        )
        cmd = commands[0]
        self.assertLess(cmd.index("benchmark/test_a.py"), cmd.index("--level"))
        self.assertLess(cmd.index("benchmark/test_b.py"), cmd.index("--level"))

    def test_rejects_unsafe_or_malformed_targets(self):
        with self.assertRaises(ValueError):
            run_ci_targets.load_targets(
                '{"schema_version":1,"tests":"tests/test_op.py","benchmarks":[]}'
            )
        with self.assertRaises(ValueError):
            run_ci_targets.validate_target(
                self.repo_root, "tests/../secrets.py", "tests"
            )


class IluvatarForkSelectionIntegrationTest(TemporaryRepositoryTestCase):
    def test_pr50_like_change_runs_only_mul_correctness(self):
        self.make_file("tests/test_mul.py")
        self.make_file("tests/test_flash_mla.py")
        self.make_file("benchmark/test_mul.py")
        changed_files = [
            "benchmark/core_shapes.yaml",
            "benchmark/test_mul.py",
            "conf/operators.yaml",
            "src/flaggems_vllm/runtime/backend/_iluvatar/ops/__init__.py",
            "src/flaggems_vllm/runtime/backend/_iluvatar/ops/mul.py",
            "tests/test_mul.py",
        ]
        registry = [
            {
                "backend": "iluvatar",
                "runner_label": "iluvatar",
                "label": "vendor/Iluvatar",
                "gpu_check": "tools/gpu_check_iluvatar.sh",
                "enabled": True,
            }
        ]

        selected_backends = select_backends.select_backends(
            registry,
            {"vendor/Iluvatar"},
            all_enabled=False,
            changed_files=set(changed_files),
            auto_selected_backends=set(),
        )
        _, selected_tests, _ = select_tests.select_targets(
            self.repo_root, changed_files
        )
        policy = run_ci_targets.load_policy(
            Path(__file__).resolve().parents[1] / ".github/backend-capabilities.json",
            "iluvatar",
        )
        approved = run_ci_targets.apply_policy(
            # Normal pull requests pass --no-benchmarks in unittest.yaml.
            {"mode": "smoke", "tests": selected_tests, "benchmarks": []},
            policy,
        )

        self.assertEqual(
            [entry["backend"] for entry in selected_backends], ["iluvatar"]
        )
        self.assertEqual(
            approved,
            {"tests": ["tests/test_mul.py"], "benchmarks": []},
        )


class BenchmarkWorkflowPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parents[1]
        cls.workflow = (repo_root / ".github/workflows/unittest.yaml").read_text(
            encoding="utf-8"
        )

    def test_pull_requests_cannot_enable_benchmarks(self):
        marker = "          RUN_BENCHMARKS: >-\n"
        start = self.workflow.index(marker)
        end = self.workflow.index("        run: |\n", start)
        expression = " ".join(self.workflow[start:end].split())

        self.assertEqual(
            expression,
            "RUN_BENCHMARKS: >- "
            "${{ github.event_name == 'push' || "
            "(github.event_name == 'workflow_dispatch' && "
            "inputs.run_benchmarks == true) }}",
        )

    def test_disabled_benchmarks_are_removed_from_selected_targets(self):
        self.assertIn(
            'if [[ "${RUN_BENCHMARKS}" != "true" ]]; then\n'
            "            args+=(--no-benchmarks)",
            self.workflow,
        )


class NoFlagGemsSourceDependencyTest(unittest.TestCase):
    """CI must not fetch or call anything from the FlagGems repository."""

    def test_ci_files_do_not_reference_the_flaggems_repository(self):
        import re

        repo_root = Path(__file__).resolve().parents[1]
        # `flagos-ai/FlagGems` not followed by `-vllm`.
        pattern = re.compile(r"flagos-ai/FlagGems(?!-vllm)", re.IGNORECASE)
        paths = [
            *(repo_root / ".github/workflows").glob("*.y*ml"),
            *(repo_root / ".github/actions").rglob("*.y*ml"),
        ]
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                self.assertIsNone(
                    pattern.search(path.read_text(encoding="utf-8")),
                    f"{path} references the FlagGems repository",
                )

    def test_container_backends_are_not_in_the_bare_runner_registry(self):
        import yaml

        repo_root = Path(__file__).resolve().parents[1]
        registry = select_backends.load_registry(repo_root / ".github/backends.json")
        platforms = yaml.safe_load(
            (repo_root / ".github/configs/ci-backends.yaml").read_text(encoding="utf-8")
        )["platforms"]
        # Enabled container platforms must not overlap with bare-runner
        # backends. `platforms.nvidia` (A100 NGC image) is `enabled: false` and
        # used only by `triton-test`, while H20 (`nvidia-cuda133`) runs on the
        # bare runner lane in `backends.json`.
        containerized = {
            entry["backend"]
            for entry in platforms.values()
            if entry.get("enabled", True)
        }
        bare = {entry["backend"] for entry in registry}
        self.assertEqual(containerized & bare, set())

    def test_backend_registry_is_local(self):
        repo_root = Path(__file__).resolve().parents[1]
        registry = select_backends.load_registry(repo_root / ".github/backends.json")
        capabilities = select_backends.load_auto_selected_backends(
            repo_root / ".github/backend-capabilities.json"
        )
        self.assertTrue(capabilities <= {entry["backend"] for entry in registry})


class BackendTuneConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parents[1]
        module_path = repo_root / "src/flaggems_vllm/runtime/backend/backend_utils.py"
        cls.module_name = "_flaggems_backend_utils_ci_test"
        spec = importlib.util.spec_from_file_location(cls.module_name, module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load backend utils from {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[cls.module_name] = module
        spec.loader.exec_module(module)
        cls.backend_utils = module

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop(cls.module_name, None)

    def write_config(self, content: str) -> str:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        path = Path(temporary_directory.name) / "tune_configs.yaml"
        path.write_text(content, encoding="utf-8")
        return temporary_directory.name

    def test_comment_only_tune_config_is_an_empty_mapping(self):
        directory = self.write_config("# This backend has no tuned kernels yet.\n")
        self.assertEqual(
            self.backend_utils.get_tune_config(file_path=directory),
            {},
        )

    def test_iluvatar_tune_config_loads(self):
        import yaml

        config_path = (
            Path(self.backend_utils.__file__).parent / "_iluvatar/tune_configs.yaml"
        )
        expected = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        self.assertEqual(self.backend_utils.get_tune_config("iluvatar"), expected)

    def test_non_empty_tune_config_is_preserved(self):
        directory = self.write_config("mul:\n  BLOCK_SIZE: 128\n")
        self.assertEqual(
            self.backend_utils.get_tune_config(file_path=directory),
            {"mul": {"BLOCK_SIZE": 128}},
        )

    def test_malformed_tune_config_is_rejected(self):
        directory = self.write_config("mul: [\n")
        with self.assertRaises(ValueError):
            self.backend_utils.get_tune_config(file_path=directory)

    def test_non_mapping_tune_config_is_rejected(self):
        directory = self.write_config("- mul\n")
        with self.assertRaises(ValueError):
            self.backend_utils.get_tune_config(file_path=directory)


class PrepareFlagGemsCiEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parents[1]
        cls.helper = cls.repo_root / "tools/prepare-flaggems-ci-env.sh"

    def run_helper(
        self,
        backend: str,
        *,
        inherited_home_is_valid: bool = True,
        passwd_home_is_valid: bool = True,
        uv_overrides_are_invalid: bool = False,
        uv_http_retries: str | None = None,
        uv_http_timeout: str | None = None,
    ):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        root = Path(temporary_directory.name)
        workspace = root / "FlagGems-vllm"
        runner_temp = root / "runner-temp"
        github_env = root / "github-env"
        workspace.mkdir()
        runner_temp.mkdir()
        inherited_home = root / "runner-home"
        if inherited_home_is_valid:
            inherited_home.mkdir()
        else:
            inherited_home.write_text("not a directory", encoding="utf-8")

        passwd_home = root / "passwd-home"
        if passwd_home_is_valid:
            passwd_home.mkdir()

        fake_bin = root / "fake-bin"
        fake_bin.mkdir()
        fake_getent = fake_bin / "getent"
        fake_getent.write_text(
            "#!/usr/bin/env bash\n"
            f"printf '%s\\n' 'runner:x:1000:1000::{passwd_home}:/bin/bash'\n",
            encoding="utf-8",
        )
        fake_getent.chmod(0o755)

        environment = {
            **os.environ,
            "HOME": str(inherited_home),
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "GITHUB_WORKSPACE": str(workspace),
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_ENV": str(github_env),
            "GITHUB_RUN_ID": "12345",
            "GITHUB_RUN_ATTEMPT": "2",
        }
        for name in (
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "UV_CACHE_DIR",
            "UV_PYTHON_INSTALL_DIR",
            "UV_HTTP_RETRIES",
            "UV_HTTP_TIMEOUT",
        ):
            environment.pop(name, None)
        if uv_http_retries is not None:
            environment["UV_HTTP_RETRIES"] = uv_http_retries
        if uv_http_timeout is not None:
            environment["UV_HTTP_TIMEOUT"] = uv_http_timeout
        if uv_overrides_are_invalid:
            invalid_cache = root / "invalid-uv-cache"
            invalid_python = root / "invalid-uv-python"
            invalid_cache.write_text("not a directory", encoding="utf-8")
            invalid_python.write_text("not a directory", encoding="utf-8")
            environment["UV_CACHE_DIR"] = str(invalid_cache)
            environment["UV_PYTHON_INSTALL_DIR"] = str(invalid_python)

        result = subprocess.run(
            ["bash", str(self.helper), backend],
            cwd=self.repo_root,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        values = {}
        if github_env.exists():
            for line in github_env.read_text(encoding="utf-8").splitlines():
                key, value = line.split("=", maxsplit=1)
                values[key] = value
        return (
            result,
            values,
            workspace.resolve(),
            runner_temp.resolve(),
            inherited_home.resolve(),
            passwd_home.resolve(),
        )

    def test_preserves_a_writable_runner_home_and_uv_defaults(self):
        result, values, workspace, _, inherited_home, _ = self.run_helper("iluvatar")
        self.assertEqual(result.returncode, 0, result.stderr)

        expected = {
            "HOME": inherited_home,
            "FLAGGEMS_VENV": workspace / ".venv",
        }
        self.assertEqual(
            set(values),
            {*expected, "UV_HTTP_RETRIES", "UV_HTTP_TIMEOUT"},
        )
        for name, path in expected.items():
            self.assertEqual(Path(values[name]), path)
        self.assertEqual(values["UV_HTTP_RETRIES"], "5")
        self.assertEqual(values["UV_HTTP_TIMEOUT"], "60")
        self.assertTrue((inherited_home / ".local/bin").is_dir())
        self.assertTrue((inherited_home / ".cache/uv").is_dir())
        self.assertTrue((inherited_home / ".local/share/uv/python").is_dir())
        self.assertEqual(list(inherited_home.rglob(".flaggems-ci-write.*")), [])
        self.assertNotIn("UV_CACHE_DIR", values)
        self.assertNotIn("UV_PYTHON_INSTALL_DIR", values)

    def test_replaces_only_unusable_uv_overrides(self):
        result, values, _, _, inherited_home, _ = self.run_helper(
            "iluvatar", uv_overrides_are_invalid=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(values["UV_CACHE_DIR"]), inherited_home / ".cache/uv")
        self.assertEqual(
            Path(values["UV_PYTHON_INSTALL_DIR"]),
            inherited_home / ".local/share/uv/python",
        )

    def test_preserves_explicit_uv_http_settings(self):
        result, values, *_ = self.run_helper(
            "iluvatar",
            uv_http_retries="7",
            uv_http_timeout="90",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(values["UV_HTTP_RETRIES"], "7")
        self.assertEqual(values["UV_HTTP_TIMEOUT"], "90")

    def test_rejects_invalid_uv_http_settings(self):
        result, values, *_ = self.run_helper(
            "iluvatar",
            uv_http_retries="not-a-number",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid UV_HTTP_RETRIES", result.stderr)
        self.assertEqual(values, {})

    def test_uses_passwd_home_when_inherited_home_is_invalid(self):
        result, values, _, _, _, passwd_home = self.run_helper(
            "iluvatar", inherited_home_is_valid=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(values["HOME"]), passwd_home)
        self.assertIn("Using passwd FlagGems CI HOME", result.stdout)
        self.assertNotIn("UV_CACHE_DIR", values)
        self.assertNotIn("UV_PYTHON_INSTALL_DIR", values)

    def test_uses_job_local_home_only_as_last_resort(self):
        result, values, _, runner_temp, _, _ = self.run_helper(
            "iluvatar",
            inherited_home_is_valid=False,
            passwd_home_is_valid=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        expected_home = runner_temp / "flaggems-vllm-12345-2-iluvatar" / "home"
        self.assertEqual(Path(values["HOME"]), expected_home)
        self.assertIn("Using job-local fallback FlagGems CI HOME", result.stdout)

    def test_rejects_an_unsafe_backend_path(self):
        result, values, _, _, _, _ = self.run_helper("../../iluvatar")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid FlagGems backend profile", result.stderr)
        self.assertEqual(values, {})


class SetupFlagGemsActionContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parents[1]
        cls.action = (
            repo_root / ".github/actions/setup-flaggems/action.yml"
        ).read_text(encoding="utf-8")
        cls.test_script = (repo_root / "tools/run-multi-backend-tests.sh").read_text(
            encoding="utf-8"
        )

    def test_uses_explicit_caller_checkout_and_vendor_venv_paths(self):
        self.assertIn("tools/prepare-flaggems-ci-env.sh", self.action)
        self.assertIn('bash tools/setup.sh "${BACKEND}"', self.action)
        self.assertIn('source "${FLAGGEMS_VENV}/bin/activate"', self.action)
        self.assertIn('script="${GITHUB_WORKSPACE:?}/${GPU_CHECK_SCRIPT}"', self.action)
        self.assertNotIn("FLAGGEMS_DIR", self.action)
        self.assertNotIn(".ci/flaggems", self.action)

    def test_backend_test_prefers_the_physical_vendor_venv(self):
        self.assertIn('VENV_PATH="${FLAGGEMS_VENV:-.venv}"', self.test_script)
        self.assertIn('source "${VENV_PATH}/bin/activate"', self.test_script)

    def test_uv_diagnostic_uses_the_selected_backend_python(self):
        self.assertIn('uv python find "${backend_python}"', self.action)
        self.assertIn("--managed-python --no-python-downloads", self.action)
        self.assertNotIn("uv python find 3.10", self.action)

    def test_each_composite_phase_emits_a_specific_failure_annotation(self):
        for title in (
            "Persistent runner cleanup failed",
            "Runner environment preparation failed",
            "FlagGems vendor setup failed",
            "FlagGems-vllm installation failed",
            "Accelerator availability check failed",
            "Portable backend preflight failed",
        ):
            with self.subTest(title=title):
                self.assertIn(f"::error title={title}::", self.action)


class CiWorkflowPolicyTest(unittest.TestCase):
    def test_backend_path_routing_uses_local_preflight_readiness(self):
        repo_root = Path(__file__).resolve().parents[1]
        workflow = (repo_root / ".github/workflows/unittest.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "--capabilities .github/backend-capabilities.json",
            workflow,
        )

    def test_all_backend_fanout_requires_an_explicit_request(self):
        repo_root = Path(__file__).resolve().parents[1]
        workflow = (repo_root / ".github/workflows/unittest.yaml").read_text(
            encoding="utf-8"
        )
        all_enabled = workflow.split("ALL_ENABLED: >-", maxsplit=1)[1].split(
            "run: |", maxsplit=1
        )[0]

        self.assertNotIn("github.event_name == 'push'", all_enabled)
        self.assertIn("inputs.run_non_nvidia == true", all_enabled)
        self.assertIn("'ci/all-vendors'", all_enabled)

    def test_triton_test_on_a100_and_h20_backend_allow_forks(self):
        repo_root = Path(__file__).resolve().parents[1]
        workflow = (repo_root / ".github/workflows/unittest.yaml").read_text(
            encoding="utf-8"
        )
        matrix_workflow = (
            repo_root / ".github/workflows/backend-test-matrix.yaml"
        ).read_text(encoding="utf-8")
        author_guard = "github.event.pull_request.user.login != 'dependabot[bot]'"
        repository_guard = (
            "github.event.pull_request.head.repo.full_name == github.repository"
        )

        # H20 must not live under `python-op` or skip fork PRs without `ci/nvidia`.
        self.assertNotIn("  python-op:", workflow)
        self.assertNotIn(repository_guard, workflow)
        self.assertNotIn("ci/nvidia", workflow)

        triton_job = workflow.split("  triton-test:", maxsplit=1)[1].split(
            "  backend-tests:", maxsplit=1
        )[0]
        backend_job = workflow.split("  backend-tests:", maxsplit=1)[1].split(
            "  unittest-required:", maxsplit=1
        )[0]

        self.assertIn(author_guard, triton_job)
        self.assertIn(author_guard, backend_job)
        self.assertIn("triton_runner_labels_json", triton_job)
        self.assertIn("triton_container_json", triton_job)
        self.assertIn("uses: ./.github/workflows/backend-test.yaml", triton_job)
        self.assertIn("uses: ./.github/workflows/backend-test-matrix.yaml", backend_job)
        self.assertIn("uv_refresh: ${{ matrix.uv_refresh }}", matrix_workflow)
        self.assertNotIn("github.actor != 'dependabot[bot]'", workflow)

    def test_labels_are_computed_from_base_and_api_without_waiting(self):
        repo_root = Path(__file__).resolve().parents[1]
        workflow = (repo_root / ".github/workflows/unittest.yaml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("id: wait-for-triage", workflow)
        self.assertIn("baseSha = context.payload.pull_request.base.sha", workflow)
        self.assertIn("ref: baseSha", workflow)
        self.assertLess(
            workflow.index("id: get-labels"), workflow.index("id: select-backends")
        )
        self.assertNotIn("github.event.pull_request.labels.*.name, '", workflow)


class CiSummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parents[1]
        workflow = (repo_root / ".github/workflows/unittest.yaml").read_text(
            encoding="utf-8"
        )
        summary = workflow.split("  unittest-required:", maxsplit=1)[1]
        cls.script = textwrap.dedent(
            summary.split("        run: |\n", maxsplit=1)[1]
        ).strip()

    def run_summary(self, **overrides):
        values = {
            "PREPROCESS_RESULT": "success",
            "TRITON_RESULT": "skipped",
            "BACKEND_RESULT": "skipped",
            "SHOULD_RUN": "false",
            "HAS_BACKENDS": "false",
            "TRITON_LABELED": "false",
            "EVENT_NAME": "push",
            "RUN_ALLOWED": "true",
        }
        values.update(overrides)
        return subprocess.run(
            ["bash", "-c", self.script],
            env={**os.environ, **values},
            text=True,
            capture_output=True,
            check=False,
        )

    def test_expected_results_succeed(self):
        cases = {
            "triton_only_by_label": {
                "EVENT_NAME": "pull_request",
                "TRITON_LABELED": "true",
                "TRITON_RESULT": "success",
            },
            "full_matrix_including_h20": {
                "SHOULD_RUN": "true",
                "HAS_BACKENDS": "true",
                "TRITON_RESULT": "success",
                "BACKEND_RESULT": "success",
            },
            "fork_pr_runs_triton_and_h20_backends": {
                "SHOULD_RUN": "true",
                "HAS_BACKENDS": "true",
                "EVENT_NAME": "pull_request",
                "TRITON_RESULT": "success",
                "BACKEND_RESULT": "success",
            },
            "pr_backend_preflight_only": {
                "HAS_BACKENDS": "true",
                "EVENT_NAME": "pull_request",
                "BACKEND_RESULT": "success",
            },
            "dependabot_fork": {
                "SHOULD_RUN": "true",
                "HAS_BACKENDS": "true",
                "EVENT_NAME": "pull_request",
                "RUN_ALLOWED": "false",
            },
            "no_targets": {},
        }

        for name, values in cases.items():
            with self.subTest(name=name):
                result = self.run_summary(**values)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_or_unexpected_results_fail(self):
        cases = {
            "preparation_failed": {"PREPROCESS_RESULT": "failure"},
            "expected_triton_skipped": {
                "SHOULD_RUN": "true",
                "TRITON_RESULT": "skipped",
            },
            "expected_backend_skipped": {
                "SHOULD_RUN": "true",
                "HAS_BACKENDS": "true",
                "TRITON_RESULT": "success",
                "BACKEND_RESULT": "skipped",
            },
            "expected_backend_failed": {
                "SHOULD_RUN": "true",
                "HAS_BACKENDS": "true",
                "TRITON_RESULT": "success",
                "BACKEND_RESULT": "failure",
            },
            "unexpected_backend_run": {"BACKEND_RESULT": "success"},
            "unexpected_triton_run": {"TRITON_RESULT": "success"},
        }

        for name, values in cases.items():
            with self.subTest(name=name):
                result = self.run_summary(**values)
                self.assertNotEqual(result.returncode, 0)


class ConftestDeviceProbeTest(unittest.TestCase):
    REPO_ROOT = Path(__file__).resolve().parents[1]
    CONFTEST_PATH = REPO_ROOT / "tests" / "conftest.py"

    def _load_conftest_with_stubs(self, synchronize_fn):
        import types

        stub_torch_device_fn = types.SimpleNamespace(
            is_available=lambda: True,
            synchronize=synchronize_fn,
        )
        stub_runtime = types.ModuleType("flaggems_vllm.runtime")
        stub_runtime.device = types.SimpleNamespace(name="cuda", vendor_name="nvidia")
        stub_runtime.torch_device_fn = stub_torch_device_fn

        stub_flaggems = types.ModuleType("flaggems_vllm")
        stub_flaggems.device = "cuda"
        stub_flaggems.runtime = stub_runtime

        stub_fcntl = types.ModuleType("fcntl")
        stub_fcntl.LOCK_EX = 2
        stub_fcntl.flock = lambda *args, **kwargs: None

        stub_pytest = types.ModuleType("pytest")

        def hookimpl(**kwargs):
            def decorator(fn):
                fn._hookimpl_kwargs = kwargs
                return fn

            return decorator

        class Skipped(Exception):
            pass

        def skip(msg=""):
            raise Skipped(msg)

        class Failed(Exception):
            pass

        def fail(msg=""):
            raise Failed(msg)

        stub_pytest.hookimpl = hookimpl
        stub_pytest.skip = skip
        stub_pytest.Skipped = Skipped
        stub_pytest.fail = fail
        stub_pytest.Failed = Failed

        saved = {}
        overrides = {
            "fcntl": stub_fcntl,
            "pytest": stub_pytest,
            "flaggems_vllm": stub_flaggems,
            "flaggems_vllm.runtime": stub_runtime,
        }
        for key, value in overrides.items():
            saved[key] = sys.modules.get(key)
            sys.modules[key] = value

        try:
            spec = importlib.util.spec_from_file_location(
                "_test_conftest_probe", self.CONFTEST_PATH
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            for key, prev in saved.items():
                if prev is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = prev

        return module, stub_flaggems, stub_pytest

    def test_teardown_hook_is_hookwrapper_and_survives_stub_runtime(self):
        import types

        sync_calls = []
        conftest, stub_flaggems, stub_pytest = self._load_conftest_with_stubs(
            lambda: sync_calls.append("sync")
        )

        hook_kwargs = getattr(conftest.pytest_runtest_teardown, "_hookimpl_kwargs", {})
        self.assertTrue(hook_kwargs.get("hookwrapper"))

        # Simulate a test replacing flaggems_vllm.runtime without torch_device_fn
        # (like tests/flagtune/test_offline_binding.py::runtime_binding).
        real_runtime = stub_flaggems.runtime
        stub_flaggems.runtime = types.ModuleType("flaggems_vllm.runtime")

        item = types.SimpleNamespace(nodeid="tests/test_dummy.py::test_stub")
        gen = conftest.pytest_runtest_teardown(item, None)
        next(gen)
        # No probe has happened before yield (fixture teardown happens during yield).
        self.assertEqual(sync_calls, [])

        # Even if runtime still lacks torch_device_fn after yield, probe falls back
        # without raising AttributeError or poisoning _DEVICE_CONTEXT_DEAD.
        with self.assertRaises(StopIteration):
            next(gen)
        self.assertEqual(sync_calls, ["sync"])
        self.assertFalse(conftest._DEVICE_CONTEXT_DEAD)

        stub_flaggems.runtime = real_runtime
        conftest.pytest_runtest_setup(item)
        self.assertNotIsInstance(stub_pytest.Skipped, type(None))

    def test_device_fault_poisons_context_and_skips_next_test(self):
        import types

        def failing_sync():
            raise RuntimeError("cudaErrorIllegalInstruction")

        conftest, _, stub_pytest = self._load_conftest_with_stubs(failing_sync)
        item = types.SimpleNamespace(
            nodeid="tests/test_fault.py::test_kernel",
            get_closest_marker=lambda name: None,
        )
        gen = conftest.pytest_runtest_teardown(item, None)
        next(gen)
        with self.assertRaisesRegex(stub_pytest.Failed, "device context poisoned"):
            next(gen)
        self.assertTrue(conftest._DEVICE_CONTEXT_DEAD)
        with self.assertRaises(stub_pytest.Skipped):
            conftest.pytest_runtest_setup(item)

    @unittest.skipUnless(
        importlib.util.find_spec("pytest") is not None, "requires pytest"
    )
    def test_pytest_subprocess_teardown_after_runtime_monkeypatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pkg = tmp / "flaggems_vllm"
            pkg.mkdir()
            (pkg / "__init__.py").write_text(
                textwrap.dedent(
                    """\
                    from types import SimpleNamespace
                    from flaggems_vllm import runtime
                    device = "cuda"
                    """
                ),
                encoding="utf-8",
            )
            (pkg / "runtime.py").write_text(
                textwrap.dedent(
                    """\
                    from types import SimpleNamespace
                    device = SimpleNamespace(name="cuda", vendor_name="nvidia")
                    class _Dev:
                        @staticmethod
                        def is_available():
                            return True
                        @staticmethod
                        def synchronize():
                            return None
                    torch_device_fn = _Dev()
                    """
                ),
                encoding="utf-8",
            )
            (tmp / "fcntl.py").write_text(
                "LOCK_EX = 2\ndef flock(*args, **kwargs):\n    return None\n",
                encoding="utf-8",
            )
            tests_dir = tmp / "tests"
            tests_dir.mkdir()
            (tests_dir / "conftest.py").write_text(
                self.CONFTEST_PATH.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (tests_dir / "test_regression.py").write_text(
                textwrap.dedent(
                    """\
                    import sys
                    from types import ModuleType
                    import flaggems_vllm

                    def test_monkeypatch_runtime_without_torch_device_fn(monkeypatch):
                        fake_runtime = ModuleType("flaggems_vllm.runtime")
                        monkeypatch.setitem(sys.modules, "flaggems_vllm.runtime", fake_runtime)
                        monkeypatch.setattr(flaggems_vllm, "runtime", fake_runtime, raising=False)
                        assert not hasattr(flaggems_vllm.runtime, "torch_device_fn")

                    def test_subsequent_test_runs_cleanly():
                        assert hasattr(flaggems_vllm.runtime, "torch_device_fn")
                    """
                ),
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "PYTHONPATH": str(tmp),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(tests_dir)],
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("2 passed", proc.stdout)

    @unittest.skipUnless(
        importlib.util.find_spec("pytest") is not None, "requires pytest"
    )
    def test_pytest_subprocess_async_fault_fails_and_records_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pkg = tmp / "flaggems_vllm"
            pkg.mkdir()
            (pkg / "__init__.py").write_text(
                'from flaggems_vllm import runtime\ndevice = "cuda"\n',
                encoding="utf-8",
            )
            (pkg / "runtime.py").write_text(
                textwrap.dedent(
                    """\
                    from types import SimpleNamespace
                    device = SimpleNamespace(name="cuda", vendor_name="nvidia")
                    fault = False
                    class _Dev:
                        @staticmethod
                        def is_available():
                            return True
                        @staticmethod
                        def synchronize():
                            if fault:
                                raise RuntimeError("asynchronous device fault")
                    torch_device_fn = _Dev()
                    """
                ),
                encoding="utf-8",
            )
            (tmp / "fcntl.py").write_text(
                "LOCK_EX = 2\ndef flock(*args, **kwargs):\n    return None\n",
                encoding="utf-8",
            )
            tests_dir = tmp / "tests"
            tests_dir.mkdir()
            (tests_dir / "conftest.py").write_text(
                self.CONFTEST_PATH.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (tests_dir / "test_async_fault.py").write_text(
                textwrap.dedent(
                    """\
                    from pathlib import Path
                    from flaggems_vllm import runtime

                    def test_call_passes_before_fault_surfaces():
                        runtime.fault = True
                        assert True

                    def test_later_call_must_not_execute():
                        Path("unexpected-later-call").touch()
                    """
                ),
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "PYTHONPATH": str(tmp),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(tests_dir)],
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("device context poisoned", proc.stdout)
            self.assertIn("1 passed", proc.stdout)
            self.assertIn("1 skipped", proc.stdout)
            self.assertFalse((tmp / "unexpected-later-call").exists())
            results = json.loads((tmp / "accuracy_result.json").read_text())
            first = next(v for k, v in results.items() if "test_call_passes" in k)
            later = next(v for k, v in results.items() if "test_later_call" in k)
            self.assertEqual(first["result"], "failed")
            self.assertIn("device context poisoned", first["reason"])
            self.assertEqual(later["result"], "skipped")


class InstallFlagGemsTest(TemporaryRepositoryTestCase):
    def test_installers_use_only_daily_and_propagate_failure(self):
        import yaml

        root = Path(__file__).resolve().parents[1]
        registry = yaml.safe_load(
            (root / "src/flaggems_vllm/backends.yaml").read_text(encoding="utf-8")
        )
        daily = "https://resource.flagos.net/repository/flagos-pypi-daily/simple/"
        for mode, index_arg, env_vars in (
            (
                "pip",
                "--index-url",
                ("PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "PIP_NO_INDEX"),
            ),
            ("uv", "--default-index", ("UV_INDEX", "UV_FIND_LINKS", "UV_NO_INDEX")),
        ):
            with self.subTest(mode=mode):
                fake_installer = self.repo_root / mode
                fake_installer.write_text(
                    '#!/bin/bash\nprintf "%s\\n" "$@"\n'
                    + "env | grep -E '^({})=' || true\n".format("|".join(env_vars))
                    + "exit 42\n",
                    encoding="utf-8",
                )
                fake_installer.chmod(0o755)
                env = {
                    **os.environ,
                    **dict.fromkeys(env_vars, "https://mirror.invalid/simple"),
                    "BASH_ENV": os.devnull,
                    "PATH": str(self.repo_root) + os.pathsep + os.environ["PATH"],
                    "DRY_RUN": "0",
                    "FLAG_GEMS_VERSION": "",
                }
                proc = subprocess.run(
                    [
                        "bash",
                        str(root / "tools/install_flag_gems.sh"),
                        mode,
                        str(fake_installer),
                    ],
                    env=env,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 42, proc.stderr)
                args = proc.stdout.splitlines()
                self.assertEqual(args.count("install"), 1)
                self.assertEqual(args[args.index(index_arg) + 1], daily)
                self.assertIn("--no-deps", args)
                self.assertIn(f"flag-gems=={registry['flag_gems_version']}", args)
                self.assertNotIn("mirror.invalid", proc.stdout)
                if mode == "pip":
                    self.assertIn("--timeout", args)
                    self.assertIn("--retries", args)


class VendorContainerSetupContractTest(unittest.TestCase):
    def test_no_venv_compiler_selection(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sitecustomize.py").write_text(
                textwrap.dedent(
                    """\
                    import importlib.metadata as metadata
                    import os

                    original_version = metadata.version

                    def version(name):
                        if name != "flagtree":
                            return original_version(name)
                        installed = os.environ["TEST_FLAGTREE_VERSION"]
                        if not installed:
                            raise metadata.PackageNotFoundError(name)
                        return installed

                    metadata.version = version
                    """
                ),
                encoding="utf-8",
            )
            for backend, version, compiler, expected in (
                ("hygon", "", "", "FlagTree"),
                ("hygon", "0.6.0", "", "FlagTree"),
                ("hygon", "0.7.1a1+hcu3.6", "", "keep"),
                ("amd-rocm", "", "", "keep"),
                ("nvidia-cuda133", "", "triton", "Triton"),
                ("nvidia-cuda133", "", "keep", "keep"),
            ):
                with self.subTest(backend=backend, version=version, compiler=compiler):
                    proc = subprocess.run(
                        [
                            "bash",
                            str(root / "tools/setup.sh"),
                            backend,
                            "--no-venv",
                            "--dry-run",
                            "--skip-smoke",
                        ],
                        env={
                            **os.environ,
                            "BASH_ENV": os.devnull,
                            "PYTHON": sys.executable,
                            "PYTHONPATH": tmp,
                            "TEST_FLAGTREE_VERSION": version,
                            "SKIP_BACKEND_DEPS": "1",
                            "SKIP_FLAGGEMS": "1",
                            "SKIP_PROJECT": "1",
                            "SKIP_VLLM": "1",
                            "SKIP_COMPILER": "0",
                            "STRICT_TRITON_IMPORT": "0",
                            "USE_FLAGTREE": "",
                            "COMPILER": compiler,
                        },
                        text=True,
                        capture_output=True,
                        timeout=30,
                        check=True,
                    )
                    self.assertEqual(
                        "Installing FlagTree" in proc.stdout, expected == "FlagTree"
                    )
                    self.assertEqual(
                        "Installing Triton" in proc.stdout, expected == "Triton"
                    )
                    self.assertEqual("COMPILER=keep" in proc.stdout, expected == "keep")

    def test_setup_installs_ascend_shmem_before_compiler_in_both_modes(self):
        root = Path(__file__).resolve().parents[1]
        for backend, no_venv, skip_backend_deps in (
            ("ascend-cann900", "1", ""),
            ("ascend-cann900", "0", "0"),
            ("ascend-cann900", "0", "1"),
            ("ascend-cann850", "1", ""),
            ("nvidia-cuda128", "1", ""),
        ):
            with self.subTest(
                backend=backend, no_venv=no_venv, skip_backend_deps=skip_backend_deps
            ):
                proc = subprocess.run(
                    ["bash", str(root / "tools/setup.sh"), backend, "--dry-run"],
                    env={
                        **os.environ,
                        "BASH_ENV": os.devnull,
                        "PYTHON": sys.executable,
                        "NO_VENV": no_venv,
                        "SKIP_BACKEND_DEPS": skip_backend_deps,
                        "SKIP_FLAGGEMS": "1",
                        "SKIP_PROJECT": "1",
                        "SKIP_VLLM": "1",
                        "SKIP_SMOKE": "1",
                        "SKIP_COMPILER": "0",
                        "COMPILER": "flagtree",
                        "STRICT_TRITON_IMPORT": "0",
                    },
                    text=True,
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                installs = [
                    line for line in proc.stdout.splitlines() if "cann-shmem" in line
                ]
                if backend != "ascend-cann900":
                    self.assertEqual(installs, [])
                    continue
                self.assertEqual(len(installs), 1)
                self.assertIn("install (flagos index)", installs[0])
                self.assertIn("cann-shmem==1.6.0", installs[0])
                self.assertEqual("--no-deps" in installs[0], no_venv == "1")
                self.assertNotIn("torch", installs[0])
                self.assertLess(
                    proc.stdout.index("cann-shmem==1.6.0"),
                    proc.stdout.index("Installing FlagTree"),
                )

    def test_runtime_deps_keep_sqlalchemy_compatible_with_flag_gems(self):
        import yaml

        root = Path(__file__).resolve().parents[1]
        registry = yaml.safe_load(
            (root / "src/flaggems_vllm/backends.yaml").read_text(encoding="utf-8")
        )
        runtime_deps = registry["runtime_deps"]
        self.assertIn("sqlalchemy>=1.4.31,<2.1", runtime_deps)

    def test_setup_sh_no_venv_compiler_install_uninstalls_vendor_packages_and_uses_no_deps(
        self,
    ):
        root = Path(__file__).resolve().parents[1]
        setup_sh = (root / "tools/setup.sh").read_text(encoding="utf-8")
        self.assertIn(
            "uninstall_packages flagtree triton triton-ascend triton-gcu", setup_sh
        )
        self.assertIn("--no-deps --only-binary=:all:", setup_sh)
        self.assertIn("probe_flagos_index", setup_sh)

    def test_filter_missing_no_venv_deps_skips_preinstalled_modules(self):
        import re

        root = Path(__file__).resolve().parents[1]
        setup_sh = (root / "tools/setup.sh").read_text(encoding="utf-8")
        match = re.search(
            r"filter_missing_no_venv_deps\(\)\s*\{.*?<<'PY'.*?\n(.*?)\nPY\n\}",
            setup_sh,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        proc = subprocess.run(
            [
                sys.executable,
                "-",
                "PyYAML>=6.0",
                "definitely-missing-pkg-xyz>=1.0",
            ],
            input=match.group(1),
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(proc.stdout.splitlines(), ["definitely-missing-pkg-xyz>=1.0"])

    def test_setup_sh_probes_flagos_index_before_backend_runtime_deps(self):
        root = Path(__file__).resolve().parents[1]
        setup_sh = (root / "tools/setup.sh").read_text(encoding="utf-8")
        probe_idx = setup_sh.index('probe_flagos_index "${FLAGOS_PYPI%/}/"')
        install_idx = setup_sh.index(
            'install_packages "${backend_runtime_args[@]}" "${BACKEND_RUNTIME_DEPS[@]}"'
        )
        self.assertLess(probe_idx, install_idx)

    def test_ascend_cann850_disabled_in_bare_runner_registry(self):
        repo_root = Path(__file__).resolve().parents[1]
        registry = select_backends.load_registry(repo_root / ".github/backends.json")
        entries = {entry["backend"]: entry for entry in registry}
        self.assertIn("ascend-cann850", entries)
        self.assertFalse(entries["ascend-cann850"]["enabled"])
        selected = select_backends.select_backends(
            registry,
            labels={"vendor/Ascend"},
            all_enabled=True,
            changed_files={"src/flaggems_vllm/runtime/backend/_ascend/ops/add.py"},
            auto_selected_backends=select_backends.load_auto_selected_backends(
                repo_root / ".github/backend-capabilities.json"
            ),
        )
        self.assertNotIn("ascend-cann850", {entry["backend"] for entry in selected})

    def test_verify_triton_install_verifies_flagtree_without_tle(self):
        import re

        root = Path(__file__).resolve().parents[1]
        setup_sh = (root / "tools/setup.sh").read_text(encoding="utf-8")
        match = re.search(
            r"verify_triton_install\(\)\s*\{.*?<<'PY'\n(.*?)\nPY\n\}",
            setup_sh,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        py_body = match.group(1)
        self.assertNotIn("triton.experimental.tle", py_body)
        self.assertNotIn("verify_ascend_tle_install", setup_sh)

        def _write_dist(
            site_dir: Path, name: str, version: str, files: dict[str, str | None]
        ):
            dist_dir = site_dir / f"{name}-{version}.dist-info"
            dist_dir.mkdir(parents=True, exist_ok=True)
            (dist_dir / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
                encoding="utf-8",
            )
            records = []
            for rel, content in files.items():
                records.append(f"{rel},,")
                if content is not None:
                    target = site_dir / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
            (dist_dir / "RECORD").write_text(
                "\n".join(records) + "\n", encoding="utf-8"
            )

        def _run_verify(site_dir: Path, compiler: str):
            runner = textwrap.dedent(
                """\
                import site, sys
                _site_dir = sys.argv[1]
                site.getsitepackages = lambda: [_site_dir]
                sys.path.insert(0, _site_dir)
                sys.argv = ["verify_triton_install", sys.argv[2]]
                exec(compile(sys.stdin.read(), "verify_triton_install", "exec"))
                """
            )
            return subprocess.run(
                [sys.executable, "-c", runner, str(site_dir), compiler],
                input=py_body,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            site_dir = Path(tmpdir)
            (site_dir / "torch.py").write_text("", encoding="utf-8")
            _write_dist(
                site_dir,
                "triton",
                "3.5.0",
                {"triton/__init__.py": "class Config: pass\n"},
            )
            # COMPILER=triton accepts plain triton distribution.
            triton_ok = _run_verify(site_dir, "triton")
            self.assertEqual(
                triton_ok.returncode, 0, triton_ok.stdout + triton_ok.stderr
            )
            self.assertIn("triton install verified OK", triton_ok.stdout)

            # COMPILER=flagtree must fail when only stock triton is present.
            missing_ft = _run_verify(site_dir, "flagtree")
            self.assertNotEqual(missing_ft.returncode, 0)
            self.assertIn("flagtree distribution not found", missing_ft.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            site_dir = Path(tmpdir)
            (site_dir / "torch.py").write_text("", encoding="utf-8")
            _write_dist(
                site_dir,
                "flagtree",
                "0.7.0",
                {
                    "flagtree/__init__.py": "__version__ = '0.7.0'\n",
                    "triton/__init__.py": None,  # recorded but missing on disk
                },
            )
            broken_ft = _run_verify(site_dir, "flagtree")
            self.assertNotEqual(broken_ft.returncode, 0)
            self.assertIn("recorded file(s) missing", broken_ft.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            site_dir = Path(tmpdir)
            (site_dir / "torch.py").write_text("", encoding="utf-8")
            _write_dist(
                site_dir,
                "flagtree",
                "0.7.0",
                {
                    "flagtree/__init__.py": "__version__ = '0.7.0'\n",
                    "triton/__init__.py": "class Config: pass\n",
                },
            )
            # COMPILER=flagtree passes with intact flagtree+triton, without tle.
            ft_ok = _run_verify(site_dir, "flagtree")
            self.assertEqual(ft_ok.returncode, 0, ft_ok.stdout + ft_ok.stderr)
            self.assertIn("flagtree install verified OK", ft_ok.stdout)


class RandomTestWorkflowTest(unittest.TestCase):
    def test_resolve_random_test_targets_container_and_bare_runners(self):
        import resolve_random_test

        root = Path(__file__).resolve().parents[1]
        ci_backends = root / ".github/configs/ci-backends.yaml"
        bare_registry = root / ".github/backends.json"

        cases = [
            ("h20", "bare", "h20", "nvidia-cuda133"),
            ("a100", "container", "nvidia-a100-1", "nvidia-cuda133"),
            ("ascend", "container", "flagcicd-910c", "ascend-cann900"),
            ("cann9", "container", "flagcicd-910c", "ascend-cann900"),
            ("metax", "container", "metax-mxc550-1", "metax-maca3810"),
            ("hygon", "container", "hygon-bw1000-1", "hygon"),
            ("mthreads", "container", "mthreads-s5000-1", "mthreads-musa520"),
            ("thead", "container", "flagcicd-810e", "thead"),
            ("iluvatar", "container", "iluvatar-bi-v150-1", "iluvatar"),
            ("kunlunxin", "bare", "kunlunxin", "kunlunxin"),
            ("custom-gpu-box", "bare", "custom-gpu-box", "custom-gpu-box"),
        ]
        for runner, mode, expected_label, expected_backend in cases:
            with self.subTest(runner=runner):
                resolved = resolve_random_test.resolve_target(
                    runner,
                    ci_backends_path=ci_backends,
                    bare_registry_path=bare_registry,
                )
                self.assertEqual(resolved["mode"], mode)
                self.assertEqual(resolved["runner_label"], expected_label)
                self.assertEqual(resolved["backend"], expected_backend)
                if mode == "container":
                    self.assertTrue(resolved["container_image"])

    def test_resolve_random_test_normalizes_csv_and_base_ref(self):
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [
                sys.executable,
                str(root / "tools/resolve_random_test.py"),
                "--runner",
                "h20",
                "--operators",
                " grouped_topk , moe_align_block_size ",
                "--gpus",
                " 0, 1 ",
                "--base-ref",
                " main ",
                "--format",
                "json",
            ],
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["ops"], "grouped_topk,moe_align_block_size")
        self.assertEqual(payload["gpus"], "0,1")
        self.assertEqual(payload["base_ref"], "main")
        self.assertEqual(payload["fetch_depth"], "0")

    def test_generate_summary_supports_single_compare_and_multi_op(self):
        import run_random_test

        root = Path(__file__).resolve().parents[1]
        sample = {
            "timestamp": "2026-12-17 13:00:00",
            "env": {"architecture": "x86_64", "python": "3.12"},
            "result": {
                "grouped_topk": {
                    "accuracy": {
                        "status": "Passed",
                        "duration": 1.0,
                        "total": 2,
                        "passed": 2,
                        "skipped": 0,
                        "failed": 0,
                    },
                    "performance": {
                        "status": "OK",
                        "duration": 2.0,
                        "data": {
                            "fp16": {
                                "speedup": 1.25,
                                "details": {
                                    "(4,8)": {
                                        "speedup": 1.25,
                                        "base": 10.0,
                                        "gems": 8.0,
                                    }
                                },
                            }
                        },
                    },
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            results_dir = Path(tmpdir)
            for sub in ("before", "after"):
                (results_dir / sub).mkdir()
                (results_dir / sub / "summary.json").write_text(
                    json.dumps(sample), encoding="utf-8"
                )
            single_cmp = run_random_test.generate_summary(
                root, results_dir=results_dir, ops="grouped_topk", compare=True
            )
            self.assertIn("Before", single_cmp)
            self.assertIn("After", single_cmp)

            multi_cmp = run_random_test.generate_summary(
                root,
                results_dir=results_dir,
                ops="grouped_topk,moe_align_block_size",
                compare=True,
            )
            self.assertIn("### Before", multi_cmp)
            self.assertIn("### After", multi_cmp)


if __name__ == "__main__":
    unittest.main()
