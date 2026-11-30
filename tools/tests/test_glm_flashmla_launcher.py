# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for experiment selection, honest reporting and schedule lifecycle."""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "glm_launcher", ROOT / "tools/run_glm_flashmla_benchmark.py"
)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class SelectionTests(unittest.TestCase):
    def args(self, **kwargs):
        defaults = dict(
            shape_file=None,
            pages=None,
            batches=None,
            cases=ROOT / "benchmark/glm52_flashmla_cases.json",
        )
        return argparse.Namespace(**dict(defaults, **kwargs))

    def test_describe_is_cpu_only_and_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "must-not-exist"
            code = (
                "import runpy,sys; sys.argv="
                + repr(
                    [
                        str(ROOT / "tools/run_glm_flashmla_benchmark.py"),
                        "--describe",
                        "--output-dir",
                        str(output),
                    ]
                )
                + "; "
            )
            code += (
                "\ntry: runpy.run_path(sys.argv[0],run_name='__main__')"
                "\nexcept SystemExit as e: assert e.code == 0"
                "\nassert 'torch' not in sys.modules\n"
            )
            run = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=True
            )
            self.assertFalse(json.loads(run.stdout)["gpu_started"])
            self.assertFalse(output.exists())

    def test_main_fp8_fake_pr_comparison_is_rejected(self):
        run = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/run_glm_flashmla_benchmark.py"),
                "--describe",
                "--kv-format",
                "fp8",
                "--implementation",
                "compare",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("does not contain the PR911 FP8 candidate", run.stderr)

    def test_bf16_default_is_explicit_development_compare(self):
        run = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/run_glm_flashmla_benchmark.py"),
                "--describe",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        spec = json.loads(run.stdout)
        self.assertEqual(spec["implementation"], "compare")
        self.assertEqual(spec["candidate_kind"], "ppu_v32_bf16_pr_derived")
        self.assertFalse(spec["gpu_started"])

    def test_fp8_defaults_native_and_bf16_native_is_retained(self):
        for args in (
            ("--kv-format", "fp8"),
            ("--kv-format", "bf16", "--implementation", "native"),
        ):
            run = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/run_glm_flashmla_benchmark.py"),
                    "--describe",
                    *args,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            spec = json.loads(run.stdout)
            self.assertEqual(spec["implementation"], "native")
            self.assertIsNone(spec["candidate_kind"])

    def test_nonnegative_device_and_optional_runtime_are_portable(self):
        for extra in (
            [],
            ["--compiler-runtime", "/optional/compiler"],
            ["--runtime", "/alias/compiler"],
        ):
            run = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/run_glm_flashmla_benchmark.py"),
                    "--describe",
                    "--device",
                    "3",
                    *extra,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            spec = json.loads(run.stdout)
            self.assertEqual(spec["physical_device"], 3)
            self.assertEqual(spec["compiler_runtime"], extra[-1] if extra else None)
            self.assertFalse(spec["gpu_started"])
        run = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/run_glm_flashmla_benchmark.py"),
                "--describe",
                "--device",
                "-1",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("nonnegative", run.stderr)

    def test_txt_requires_pool_and_filters_the_correct_operator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shapes.txt"
            path.write_text(
                "flag_gems.flash_mla_sparse_fwd, [shape info]: [1,2,3], [count]: 9\n"
                "flash_mla.flash_mla_with_kvcache, [shape info]: [8,1,64,576,512,2048,64](fields), [count]: 1\n"
                "flash_mla.flash_mla_with_kvcache, [shape info]: [4,1,64,576,512,2048,64](fields), [count]: 2\n"
            )
            helper = launcher.load_inputs_helper()
            with self.assertRaisesRegex(ValueError, "--pages"):
                launcher.select_cases(self.args(shape_file=path), helper)
            cases = launcher.select_cases(
                self.args(shape_file=path, pages=3296, batches="8"), helper
            )
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0]["batch"], 8)
            self.assertEqual(cases[0]["heads"], 64)

    def test_write_refuses_existing_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            launcher.write_new(path, {"original": True})
            with self.assertRaises(FileExistsError):
                launcher.write_new(path, {"original": False})
            self.assertTrue(json.loads(path.read_text())["original"])

    def test_baseline_only_report_has_no_candidate_speedup(self):
        with tempfile.TemporaryDirectory() as directory:
            result = {
                "scope": {"kv_format": "bf16", "schedule": "fresh"},
                "cases": [
                    {
                        "case": {"id": "native-only"},
                        "native_equivalence": None,
                        "speedup": None,
                        "timings": {"native": {"median_ms": 0.123}},
                        "fp32_reference": {"native": {"passed": False}},
                    }
                ],
            }
            launcher.markdown_report(Path(directory), result)
            text = (Path(directory) / "summary.md").read_text()
            self.assertIn("123.000 | — | —", text)
            self.assertIn("native: 失败", text)
            self.assertIn("仅原生，无候选", text)


class SourceFreezeTests(unittest.TestCase):
    def checkout(self, directory):
        root = Path(directory)
        paths = launcher.FRAMEWORK_PATHS + [
            "conf/operators.yaml",
            "benchmark/flashmla_glm_inputs.py",
            "benchmark/glm52_flashmla_cases.json",
            "benchmark/test_glm_flash_mla_with_kvcache.py",
            "tools/run_glm_flashmla_benchmark.py",
            launcher.PUBLIC_SOURCE,
            launcher.KERNEL_SOURCE,
        ]
        for relative in paths:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("original")
        return root

    def test_current_revision_and_changes_are_recorded_without_old_pins(self):
        with patch.object(
            launcher, "command", side_effect=["current-head", " M src/new_op.py"]
        ):
            self.assertEqual(
                launcher.verify_checkout(),
                {"head": "current-head", "status": [" M src/new_op.py"]},
            )

    def test_snapshot_detects_candidate_config_timer_and_new_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.checkout(directory)
            compiler_path = root / "libtriton.so"
            compiler_path.write_bytes(b"compiler")
            native_path = root / "native.so"
            native_path.write_bytes(b"native")
            compiler = launcher.file_ref(compiler_path)
            native = {"native": launcher.file_ref(native_path)}
            with patch.object(
                launcher,
                "verify_checkout",
                return_value={"head": "current-head", "status": []},
            ):
                snapshot = launcher.source_snapshot(compiler, native, root)
                self.assertEqual(snapshot["base_commit"], "current-head")
                self.assertTrue(
                    launcher.snapshot_unchanged(snapshot, compiler, native, root)
                )
                for relative in (
                    launcher.KERNEL_SOURCE,
                    "conf/operators.yaml",
                    "benchmark/base.py",
                ):
                    with self.subTest(relative=relative):
                        path = root / relative
                        path.write_text("changed during measurement")
                        self.assertFalse(
                            launcher.snapshot_unchanged(
                                snapshot, compiler, native, root
                            )
                        )
                        path.write_text("original")
                compiler_path.write_bytes(b"changed compiler")
                self.assertFalse(
                    launcher.snapshot_unchanged(snapshot, compiler, native, root)
                )
                compiler_path.write_bytes(b"compiler")
                new_path = root / "src/new_source.py"
                new_path.write_text("new source")
                self.assertFalse(
                    launcher.snapshot_unchanged(snapshot, compiler, native, root)
                )

    def test_native_modules_are_fingerprinted_from_imported_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            interface = root / "editable_interface.py"
            extension = root / "custom_native.so"
            interface.write_bytes(b"native interface")
            extension.write_bytes(b"native binary")
            modules = {
                "flash_mla.flash_mla_interface": SimpleNamespace(
                    __file__=str(interface)
                ),
                "flash_mla_cuda": SimpleNamespace(__file__=str(extension)),
            }
            with patch.object(
                launcher.importlib, "import_module", side_effect=modules.__getitem__
            ):
                refs = launcher.native_fingerprints()
                self.assertEqual(refs["native"], launcher.file_ref(interface))
                self.assertEqual(refs["native_extension"], launcher.file_ref(extension))
                extension.write_bytes(b"different native wheel")
                self.assertNotEqual(refs, launcher.native_fingerprints())

    def test_missing_native_baseline_is_not_substituted(self):
        with patch.object(
            launcher.importlib, "import_module", side_effect=ImportError("missing")
        ):
            with self.assertRaisesRegex(RuntimeError, "native FlashMLA baseline"):
                launcher.native_fingerprints()


class CompilerTests(unittest.TestCase):
    def compiler(self, ring="asm"):
        compiler = SimpleNamespace()
        for path in launcher.PIPELINE_COMPILER_SYMBOLS + (
            launcher.PIPE_COMPILER_SYMBOLS if ring == "pipe" else ()
        ):
            owner = compiler
            parts = path.split(".")
            for part in parts[:-1]:
                if not hasattr(owner, part):
                    setattr(owner, part, SimpleNamespace())
                owner = getattr(owner, part)
            setattr(owner, parts[-1], lambda: None)
        return compiler

    def pipeline(self, ring="asm", supported=True, enabled=True):
        return SimpleNamespace(
            _flash_mla_sparse_ring=lambda: ring,
            _tle_ring_supported=lambda ring: supported,
            _flash_mla_sparse_tle_enabled=lambda ring: enabled,
        )

    def test_native_lowering_hooks_required_even_with_positive_python_whitelist(self):
        compiler = self.compiler()
        report = launcher.compiler_capabilities(compiler, self.pipeline())
        self.assertTrue(report["supported"])
        del compiler.ppu.passes.ttgpuir.add_warp_specialize_to_llvm
        with self.assertRaisesRegex(RuntimeError, "add_warp_specialize_to_llvm"):
            launcher.compiler_capabilities(compiler, self.pipeline())

    def test_ring_support_and_environment_switch_are_required(self):
        for kwargs in ({"supported": False}, {"enabled": False}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(
                RuntimeError, "complete PPU TLE"
            ):
                launcher.compiler_capabilities(self.compiler(), self.pipeline(**kwargs))

    def test_pipe_ring_checks_additional_native_hooks(self):
        with self.assertRaisesRegex(RuntimeError, "create_pipe_writer_commit"):
            launcher.compiler_capabilities(self.compiler(), self.pipeline("pipe"))
        report = launcher.compiler_capabilities(
            self.compiler("pipe"), self.pipeline("pipe")
        )
        self.assertTrue(report["supported"])

    def test_active_runtime_remains_default_and_existing_pythonpath_is_preserved(self):
        with patch.object(launcher.sys, "path", ["existing-path"]), patch.dict(
            os.environ, {"PYTHONPATH": "existing-env"}
        ):
            launcher.configure_import_paths(None)
            self.assertEqual(launcher.sys.path[-1], "existing-path")
            self.assertEqual(
                os.environ["PYTHONPATH"].split(os.pathsep)[-1], "existing-env"
            )
            self.assertNotIn("compiler-pr1502", os.environ["PYTHONPATH"])

    def test_requested_runtime_must_contain_triton(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            with self.assertRaisesRegex(ValueError, "triton/__init__.py"):
                launcher.configure_import_paths(runtime)


class ScheduleTests(unittest.TestCase):
    def invocation_class(self):
        source = ast.parse(
            (ROOT / "benchmark/test_glm_flash_mla_with_kvcache.py").read_text()
        )
        node = next(
            node
            for node in source.body
            if isinstance(node, ast.ClassDef) and node.name == "Invocation"
        )
        scope = {}
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                "Invocation",
                "exec",
            ),
            scope,
        )
        return scope["Invocation"]

    def test_fresh_and_reuse_metadata_are_explicit(self):
        class API:
            def __init__(self):
                self.seen = []

            def get_mla_metadata(self):
                return object(), None

            def flash_mla_with_kvcache(self, *args, **kwargs):
                self.seen.append(args[5])
                return kwargs

        invoke = self.invocation_class()
        inputs = {"q": None, "kv": None, "indices": None}
        for mode in ("fresh", "reuse"):
            native, candidate = API(), API()
            a = invoke(native, inputs, {"softmax_scale": 0.0625}, "fp8", mode)
            b = invoke(candidate, inputs, {"softmax_scale": 0.0625}, "fp8", mode)
            self.assertTrue(a()["is_fp8_kvcache"])
            a()
            b()
            b()
            self.assertEqual(native.seen[0] is native.seen[1], mode == "reuse")
            self.assertEqual(candidate.seen[0] is candidate.seen[1], mode == "reuse")
            self.assertIsNot(native.seen[0], candidate.seen[0])

    def test_public_package_can_use_generic_metadata_factory(self):
        native_meta = object()
        candidate_meta = object()
        seen = []
        public = SimpleNamespace(
            flash_mla_with_kvcache=lambda *args, **kwargs: seen.append(args[5])
        )
        call = self.invocation_class()(
            public,
            {"q": None, "kv": None, "indices": None},
            {"softmax_scale": 0.0625},
            "bf16",
            "reuse",
            metadata_factory=lambda: (candidate_meta, None),
        )
        call()
        call()
        self.assertEqual(seen, [candidate_meta, candidate_meta])
        self.assertNotIn(native_meta, seen)


class StaticScheduleCounterTests(unittest.TestCase):
    def functions(self):
        source = ast.parse(
            (ROOT / "benchmark/test_glm_flash_mla_with_kvcache.py").read_text()
        )
        names = {
            "Invocation",
            "KernelCounter",
            "describe_schedule_strategy",
            "validate_candidate_counts",
            "candidate_preflight",
            "file_ref",
        }
        nodes = [
            node
            for node in source.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        ]
        scope = {
            "Counter": Counter,
            "Path": Path,
            "hashlib": hashlib,
            "torch": SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)),
        }
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                "schedule_counter",
                "exec",
            ),
            scope,
        )
        return scope

    def vendor(self, static=True, **changes):
        attrs = {
            "uses_static_b8_schedule": lambda batch, topk: static
            and (batch, topk) == (8, 2048),
            "PARTS": 20,
            "BLOCK_N": SimpleNamespace(value=64),
            "SCHEDULE_OVERHEAD": 1,
        }
        return SimpleNamespace(**dict(attrs, **changes))

    def test_static_b8_requires_zero_schedule_two_attention_and_two_combine(self):
        functions = self.functions()
        for lifecycle in ("fresh", "reuse"):
            strategy = functions["describe_schedule_strategy"](
                self.vendor(), {"batch": 8, "topk": 2048}, lifecycle
            )
            self.assertEqual(strategy["candidate"], "static_b8_constexpr")
            self.assertEqual(
                strategy["candidate_schedule_launches_expected_preflight"], 0
            )
            functions["validate_candidate_counts"](
                {"_schedule": 0, "_attention": 2, "_combine": 2}, strategy
            )
            for changed in ({"_schedule": 1}, {"_attention": 1}, {"_combine": 0}):
                with self.subTest(
                    lifecycle=lifecycle, changed=changed
                ), self.assertRaises(RuntimeError):
                    functions["validate_candidate_counts"](
                        dict(
                            {"_schedule": 0, "_attention": 2, "_combine": 2}, **changed
                        ),
                        strategy,
                    )

    def test_other_batches_keep_original_schedule_lifecycle(self):
        functions = self.functions()
        for batch in (4, 16, 40):
            for lifecycle, count in (("fresh", 2), ("reuse", 1)):
                strategy = functions["describe_schedule_strategy"](
                    self.vendor(), {"batch": batch, "topk": 2048}, lifecycle
                )
                self.assertEqual(strategy["candidate"], "runtime_schedule")
                functions["validate_candidate_counts"](
                    {"_schedule": count, "_attention": 2, "_combine": 0}, strategy
                )
                with self.assertRaises(RuntimeError):
                    functions["validate_candidate_counts"](
                        {"_schedule": 0, "_attention": 2}, strategy
                    )

    def test_legacy_candidate_without_predicate_stays_dynamic(self):
        vendor = self.vendor()
        del vendor.uses_static_b8_schedule
        strategy = self.functions()["describe_schedule_strategy"](
            vendor, {"batch": 8, "topk": 2048}, "fresh"
        )
        self.assertEqual(strategy["candidate"], "runtime_schedule")
        self.assertIsNone(strategy["candidate_static_predicate"])

    def test_false_static_scope_claim_is_rejected(self):
        functions = self.functions()
        for changes in ({"PARTS": 16}, {"BLOCK_N": 128}, {"SCHEDULE_OVERHEAD": 2}):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                functions["describe_schedule_strategy"](
                    self.vendor(**changes), {"batch": 8, "topk": 2048}, "fresh"
                )
        with self.assertRaises(RuntimeError):
            functions["describe_schedule_strategy"](
                self.vendor(uses_static_b8_schedule=lambda b, k: 1),
                {"batch": 8, "topk": 2048},
                "fresh",
            )

    def test_native_only_never_claims_candidate_elimination(self):
        strategy = self.functions()["describe_schedule_strategy"](
            None, {"batch": 8, "topk": 2048}, "fresh"
        )
        self.assertEqual(strategy["native"], "runtime_schedule")
        self.assertIsNone(strategy["candidate"])
        self.assertIsNone(strategy["candidate_schedule_launches_expected_preflight"])

    def preflight_fixture(self, static=True, omit_combine=False):
        functions = self.functions()
        vendor = self.vendor(static)

        class Kernel:
            def __getitem__(self, grid):
                return lambda: None

        for name in ("_schedule", "_attention", "_combine"):
            setattr(vendor, name, Kernel())
        vendor.can_use_v32_bf16_thead = lambda *args: True
        vendor.sparse_decode_v32_bf16_thead = lambda *args: None

        def invoke(*args, **kwargs):
            metadata = args[5]
            if not static and not metadata.ready:
                vendor._schedule[(1,)]()
                metadata.ready = True
            vendor._attention[(20,)]()
            if not omit_combine:
                vendor._combine[(8, 64)]()
            return "answer"

        module = SimpleNamespace(
            _usable=lambda: True,
            can_use_v32_bf16_thead=vendor.can_use_v32_bf16_thead,
            sparse_decode_v32_bf16_thead=vendor.sparse_decode_v32_bf16_thead,
            get_mla_metadata=lambda: (SimpleNamespace(ready=False), None),
            flash_mla_with_kvcache=invoke,
        )
        return functions, vendor, module

    def test_real_preflight_wrapper_counts_and_restores_both_paths(self):
        for static in (True, False):
            for lifecycle in ("fresh", "reuse"):
                functions, vendor, module = self.preflight_fixture(static)
                original = {
                    name: getattr(vendor, name)
                    for name in ("_schedule", "_attention", "_combine")
                }
                answer, counts = functions["candidate_preflight"](
                    module,
                    vendor,
                    {"q": None, "kv": None, "indices": None},
                    {"batch": 8, "topk": 2048, "softmax_scale": 0.0625},
                    "bf16",
                    lifecycle,
                    dispatch=module,
                    metadata_factory=module.get_mla_metadata,
                )
                self.assertEqual(answer, "answer")
                self.assertEqual(
                    counts,
                    {
                        "_schedule": 0 if static else 2 if lifecycle == "fresh" else 1,
                        "_attention": 2,
                        "_combine": 2,
                    },
                )
                for name, kernel in original.items():
                    self.assertIs(getattr(vendor, name), kernel)

    def test_preflight_failure_restores_all_kernel_objects(self):
        functions, vendor, module = self.preflight_fixture(omit_combine=True)
        original = {
            name: getattr(vendor, name)
            for name in ("_schedule", "_attention", "_combine")
        }
        with self.assertRaises(RuntimeError):
            functions["candidate_preflight"](
                module,
                vendor,
                {"q": None, "kv": None, "indices": None},
                {"batch": 8, "topk": 2048, "softmax_scale": 0.0625},
                "bf16",
                "fresh",
                dispatch=module,
                metadata_factory=module.get_mla_metadata,
            )
        for name, kernel in original.items():
            self.assertIs(getattr(vendor, name), kernel)

    def test_unregistered_public_function_is_rejected(self):
        functions, vendor, dispatch = self.preflight_fixture()
        public = SimpleNamespace(flash_mla_with_kvcache=lambda *args: None)
        with self.assertRaisesRegex(RuntimeError, "Registered public dispatch"):
            functions["candidate_preflight"](
                public,
                vendor,
                {"q": None, "kv": None, "indices": None},
                {"batch": 8, "topk": 2048},
                "bf16",
                "fresh",
                dispatch=dispatch,
                metadata_factory=dispatch.get_mla_metadata,
            )

    def test_aligned_b8_and_large_batches_count_the_actual_pipeline(self):
        for batch in (8, 16, 40):
            for lifecycle in ("fresh", "reuse"):
                for ring in ("asm", "pipe"):
                    with self.subTest(batch=batch, lifecycle=lifecycle, ring=ring):
                        self.check_pipeline_counts(batch, lifecycle, ring)

    def check_pipeline_counts(self, batch, lifecycle, ring):
        functions, vendor, dispatch = self.preflight_fixture()

        class Kernel:
            def __getitem__(self, grid):
                return lambda: None

        with tempfile.TemporaryDirectory() as directory:
            pipeline_path = Path(directory) / "pr1049_safe_pipeline.py"
            pipeline_path.write_text("# synthetic counter fixture\n")
            pipeline = SimpleNamespace(
                __file__=str(pipeline_path),
                _flash_mla_sparse_ring=lambda: ring,
                _mma_sm_count=lambda index: 20,
                _plan=lambda *args: (4, 8, 32),
            )
            for name in (
                "_mla_kernel",
                "_mla_kernel_pipe",
                "_combine_kernel",
                "_triton_fwd_kernel",
            ):
                setattr(pipeline, name, Kernel())
            vendor.__file__ = str(Path(directory) / "bf16.py")
            vendor._PR1049_PIPELINE_FILE = pipeline_path.name
            vendor._PR1049_PIPELINE_SHA256 = hashlib.sha256(
                pipeline_path.read_bytes()
            ).hexdigest()
            vendor._load_pr1049_pipeline = lambda: pipeline
            vendor.uses_pr1049_pipeline = lambda q, kv, out: True

            def public_call(*args, **kwargs):
                pipeline._plan(batch, 64, 576, 2048, 20)
                kernel = (
                    pipeline._mla_kernel_pipe
                    if ring == "pipe"
                    else pipeline._mla_kernel
                )
                kernel[(20,)]()
                pipeline._combine_kernel[(batch, 64)]()
                return object(), object()

            dispatch.flash_mla_with_kvcache = public_call
            public = SimpleNamespace(flash_mla_with_kvcache=public_call)
            strategy = functions["describe_schedule_strategy"](
                vendor, {"batch": batch, "topk": 2048}, lifecycle
            )
            _, counts = functions["candidate_preflight"](
                public,
                vendor,
                {
                    "q": SimpleNamespace(device=SimpleNamespace(index=0)),
                    "kv": None,
                    "indices": None,
                },
                {"batch": batch, "topk": 2048, "softmax_scale": 0.0625},
                "bf16",
                lifecycle,
                strategy,
                dispatch=dispatch,
                metadata_factory=dispatch.get_mla_metadata,
            )
            self.assertEqual(strategy["candidate"], "pr1049_host_plan")
            self.assertEqual(strategy["candidate_pipeline_ring"], ring)
            self.assertEqual(counts["_schedule"], 0)
            self.assertEqual(counts["_attention"], 0)
            self.assertEqual(counts["pr1049_safe_pipeline._plan"], 2)
            self.assertEqual(counts["pr1049_safe_pipeline._combine_kernel"], 2)
            self.assertEqual(counts[strategy["candidate_attention_kernel"]], 2)


class NumericalCriteriaTests(unittest.TestCase):
    def comparator(self):
        import torch

        source = ast.parse(
            (ROOT / "benchmark/test_glm_flash_mla_with_kvcache.py").read_text()
        )
        nodes = [
            node
            for node in source.body
            if (isinstance(node, ast.FunctionDef) and node.name == "compare_pair")
            or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "CRITERIA" for t in node.targets
                )
            )
        ]
        scope = {"torch": torch}
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                "comparison",
                "exec",
            ),
            scope,
        )
        return scope["compare_pair"], scope["CRITERIA"]

    def test_magnitude_error_is_not_hidden_by_cosine(self):
        import torch

        compare, _ = self.comparator()
        reference = torch.ones(16)
        answer = reference * 1.01
        result = compare((answer, reference), (reference, reference))
        self.assertEqual(result["out"]["bad_finite_elements"], 0)
        self.assertGreater(result["out"]["cosine_diff"], 5e-6)
        self.assertFalse(result["passed"])

    def test_nonfinite_masks_and_near_zero_rule(self):
        import torch

        compare, _ = self.comparator()
        a = torch.tensor([0.0, float("inf")])
        self.assertTrue(compare((a, a), (a, a))["passed"])
        b = torch.tensor([0.0, float("-inf")])
        self.assertFalse(compare((a, a), (b, a))["passed"])
        zero = torch.zeros(4)
        tiny = torch.full((4,), 1e-8)
        self.assertEqual(compare((tiny, zero), (zero, zero))["out"]["cosine_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
