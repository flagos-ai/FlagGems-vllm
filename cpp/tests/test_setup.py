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

"""Packaging checks that run without an accelerator or an installed Torch."""

import inspect
import json
import os
import platform
import sys
import tempfile
import types
import unittest
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import setup_cpp
import smoke


def _populate_jit_tree(prefix, backend, with_fmt=True):
    items = [
        "include/triton_jit/triton_jit_function.h",
        f"include/triton_jit/backends/{backend.lower()}_backend.h",
        "lib/libtriton_jit.so",
        "share/triton_jit/scripts/standalone_compile.py",
    ]
    if with_fmt:
        items.extend(["include/fmt/core.h", "include/fmt/format-inl.h"])
    for rel in items:
        target = prefix / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()


class BuildTest(unittest.TestCase):
    def test_backend_override_is_independent(self):
        with patch.dict(os.environ, {"FLAGGEMS_BACKEND": "cambricon"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "FLAGGEMS_VLLM_CPP_BACKEND"):
                setup_cpp.selected_backend()
            os.environ["FLAGGEMS_VLLM_CPP_BACKEND"] = "cuda"
            self.assertEqual(setup_cpp.selected_backend(), "CUDA")
            os.environ["FLAGGEMS_VLLM_CPP_BACKEND"] = "mlu"
            self.assertEqual(setup_cpp.selected_backend(), "MLU")
            self.assertEqual(os.environ["FLAGGEMS_BACKEND"], "cambricon")

    def test_triton_parse(self):
        self.assertFalse(setup_cpp.triton_ge_3p5("3.4.0+mlu2.1.1"))
        self.assertTrue(setup_cpp.triton_ge_3p5("3.5.0-flagtree"))
        self.assertTrue(setup_cpp.triton_ge_3p5("3.6.1"))
        with self.assertRaisesRegex(RuntimeError, "Cannot parse Triton version"):
            setup_cpp.triton_ge_3p5("invalid")

    def test_incomplete_native_wheel(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {}, clear=True):
                root = Path(folder) / "flag_gems"
                with patch.object(metadata, "distribution") as lookup:
                    lookup.return_value.locate_file.return_value = root
                    lookup.return_value.version = "1.2.3+local1"
                    with self.assertRaisesRegex(RuntimeError, "backend_utils.h"):
                        setup_cpp.native_package("MLU")
                    lookup.assert_called_once_with("flag-gems-cpp-mlu")

                    header = root / "include/flag_gems/backend_utils.h"
                    header.parent.mkdir(parents=True, exist_ok=True)
                    header.touch()
                    with self.assertRaisesRegex(RuntimeError, "libtriton_jit.so"):
                        setup_cpp.native_package("MLU")

                    _populate_jit_tree(root, "CUDA")
                    with self.assertRaisesRegex(RuntimeError, "mlu_backend.h"):
                        setup_cpp.native_package("MLU")

                    (root / "include/triton_jit/backends/mlu_backend.h").touch()
                    self.assertEqual(
                        setup_cpp.native_package("MLU"),
                        (root.resolve(), "flag-gems-cpp-mlu==1.2.3+local1"),
                    )

    def test_missing_bundled_fmt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "include/flag_gems").mkdir(parents=True)
            (root / "include/flag_gems/backend_utils.h").touch()
            _populate_jit_tree(root, "IX", with_fmt=False)
            with patch.object(metadata, "distribution") as lookup:
                lookup.return_value.locate_file.return_value = root
                with self.assertRaisesRegex(RuntimeError, "include/fmt/core.h"):
                    setup_cpp.native_package("IX")

    def test_cuda_development_sdk(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            sdk = root / "cuda"
            for subdir in ("lib", "include", "cuda/include/crt", "cuda/lib64/stubs"):
                (root / subdir).mkdir(parents=True)
            for name in ("cuda.h", "cuda_runtime_api.h", "crt/host_defines.h"):
                (sdk / "include" / name).touch()
            (sdk / "lib64/libcudart.so").touch()
            (sdk / "lib64/stubs/libcuda.so").touch()
            with patch.dict(os.environ, {"CUDA_PATH": str(sdk)}, clear=True):
                _, inc, libs, rpath = setup_cpp.resolve_build_paths("CUDA", root)
            self.assertEqual(inc, [root / "include", sdk / "include"])
            self.assertIn(sdk / "lib64/stubs", libs)
            self.assertEqual(rpath, "$ORIGIN/../flag_gems/lib")
            self.assertEqual(
                setup_cpp._cuda_libraries(sdk, libs, "13.0"), ["cudart", "cuda"]
            )

    def test_cuda_runtime_image(self):
        with tempfile.TemporaryDirectory() as folder:
            sdk = Path(folder).resolve()
            headers = sdk / "triton/backends/nvidia/include"
            (headers / "crt").mkdir(parents=True)
            for name in ("cuda.h", "cuda_runtime_api.h", "crt/host_defines.h"):
                (headers / name).touch()
            spec = types.SimpleNamespace(origin=str(sdk / "triton/__init__.py"))
            with patch.object(setup_cpp, "find_spec", return_value=spec):
                self.assertEqual(setup_cpp._cuda_include(sdk), headers)
            libs = [sdk / "lib64"]
            libs[0].mkdir()
            (sdk / "compat").mkdir()
            (sdk / "compat/libcuda.so.1").touch()
            (libs[0] / "libcudart.so.13").touch()
            self.assertEqual(
                setup_cpp._cuda_libraries(sdk, libs, "13.0"),
                [":libcudart.so.13", ":libcuda.so.1"],
            )
            self.assertIn(sdk / "compat", libs)
            with self.assertRaisesRegex(RuntimeError, "libcudart.so.12"):
                setup_cpp._cuda_libraries(sdk, [libs[0]], "12.9")

    def test_reject_wrong_stream(self):
        smoke.check_stream(17, 17)
        with self.assertRaisesRegex(RuntimeError, "Stream mismatch"):
            smoke.check_stream(17, 0)

    def test_preload_compatibility(self):
        native = types.SimpleNamespace(version="5.4.0.dev0+musa520")
        versions = {"torch": "2.9.1+musa5.2.0", "flaggems-vllm": "0.3.0.dev1"}
        info = {
            "backend": "MUSA",
            "torch": versions["torch"],
            "flaggems_vllm": versions["flaggems-vllm"],
            "native": "flag-gems-cpp-musa==5.4.0.dev0+musa520",
            "cxx11_abi": 1,
        }
        with patch.object(smoke, "version", side_effect=versions.__getitem__):
            smoke.check_build(info, "MUSA", native, 1)
            with self.assertRaisesRegex(RuntimeError, "cxx11_abi mismatch"):
                smoke.check_build(info, "MUSA", native, 0)
            with self.assertRaisesRegex(RuntimeError, "torch mismatch"):
                smoke.check_build(dict(info, torch="2.9.1+cpu"), "MUSA", native, 1)
            native.version = "5.4.0.dev0+musa434compat"
            with self.assertRaisesRegex(RuntimeError, "native mismatch"):
                smoke.check_build(info, "MUSA", native, 1)

    def test_mlu_and_npu_path_fallbacks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = (Path(folder) / "flag_gems").resolve()
            (root / "include").mkdir(parents=True)
            (root / "lib").mkdir(parents=True)

            mlu_sdk = Path(folder) / "neuware"
            (mlu_sdk / "include").mkdir(parents=True)
            (mlu_sdk / "lib64").mkdir(parents=True)
            mlu_pkg = Path(folder) / "site-packages/torch_mlu"
            nested_mlu = (mlu_pkg / "csrc/include/torch_mlu").resolve()
            nested_mlu.mkdir(parents=True)
            (mlu_pkg / "csrc/lib").mkdir(parents=True)
            fake_spec = types.SimpleNamespace(origin=str(mlu_pkg / "__init__.py"))

            with patch.dict(os.environ, {"NEUWARE_HOME": str(mlu_sdk)}, clear=True):
                with patch.object(setup_cpp, "find_spec", return_value=fake_spec):
                    _, includes, _, rpath = setup_cpp.resolve_build_paths(
                        "MLU",
                        root,
                    )
                    self.assertIn(nested_mlu, includes)
                    self.assertEqual(rpath, "$ORIGIN/../flag_gems/lib")

            npu_sdk = Path(folder) / "ascend"
            cann_home = Path(folder) / "cann"
            arch = f"{platform.machine()}-linux"
            (npu_sdk / "include").mkdir(parents=True)
            (npu_sdk / "lib64").mkdir(parents=True)
            cann_rt = (cann_home / arch / "pkg_inc/runtime/runtime").resolve()
            cann_rt.mkdir(parents=True)
            npu_pkg = Path(folder) / "site-packages/torch_npu"
            (npu_pkg / "include").mkdir(parents=True)
            (npu_pkg / "lib").mkdir(parents=True)
            npu_spec = types.SimpleNamespace(origin=str(npu_pkg / "__init__.py"))

            npu_env = {
                "ASCEND_TOOLKIT_HOME": str(npu_sdk),
                "CANN_HOME": str(cann_home),
            }
            with patch.dict(os.environ, npu_env, clear=True):
                with patch.object(setup_cpp, "find_spec", return_value=npu_spec):
                    _, includes, _, _ = setup_cpp.resolve_build_paths(
                        "NPU",
                        root,
                    )
                    self.assertIn(cann_rt, includes)

    def test_hcu_uses_dtk_and_the_hip_torch_build(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            sdk = root / "dtk"
            (root / "include").mkdir()
            (root / "lib").mkdir()
            (sdk / "include/hip").mkdir(parents=True)
            (sdk / "lib").mkdir()
            env = {"DTK_PATH": str(sdk), "FLAGGEMS_VLLM_CPP_BACKEND": "hcu"}
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(setup_cpp.selected_backend(), "HCU")
                with self.assertRaisesRegex(RuntimeError, "HIP headers"):
                    setup_cpp.resolve_build_paths("HCU", root)
                (sdk / "include/hip/hip_runtime.h").touch()
                with self.assertRaisesRegex(RuntimeError, "libamdhip64"):
                    setup_cpp.resolve_build_paths("HCU", root)
                (sdk / "lib/libamdhip64.so").touch()
                with patch.object(setup_cpp, "find_spec") as find:
                    actual = setup_cpp.resolve_build_paths("HCU", root)
                    find.assert_not_called()
                self.assertEqual(
                    actual,
                    (
                        sdk,
                        [root / "include", sdk / "include"],
                        [root / "lib", sdk / "lib"],
                        "$ORIGIN/../flag_gems/lib",
                    ),
                )
                self.assertEqual(smoke._DEVICES["HCU"], ("cuda", "hygon"))
            for name in ("ROCM_PATH", "HIP_PATH"):
                with patch.dict(os.environ, {name: str(sdk)}, clear=True):
                    self.assertEqual(setup_cpp.resolve_build_paths("HCU", root)[0], sdk)

    def test_hcu_checks_native_jit_support(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / "flag_gems"
            _populate_jit_tree(root, "HCU")
            (root / "include/flag_gems").mkdir()
            (root / "include/flag_gems/backend_utils.h").touch()
            with patch.object(metadata, "distribution") as lookup:
                lookup.return_value.locate_file.return_value = root
                lookup.return_value.version = "1.2.3"
                for item in (
                    "include/triton_jit/freeze.h",
                    "share/triton_jit/scripts/gen_ssig.py",
                ):
                    with self.assertRaisesRegex(RuntimeError, Path(item).name):
                        setup_cpp.native_package("HCU")
                    (root / item).touch()
                self.assertEqual(
                    setup_cpp.native_package("HCU"), (root, "flag-gems-cpp-hcu==1.2.3")
                )

    def test_stale_backend_cache_is_not_a_package(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            package = root / "python/flaggems_vllm_cpp/mlu"
            (package / "__pycache__").mkdir(parents=True)
            with patch.object(setup_cpp, "_CPP", root):
                self.assertEqual(
                    setup_cpp.wrapper_packages("MLU"), ["flaggems_vllm_cpp"]
                )

    def test_backend_matrix(self):
        # Exercise the real source, macro and package selection without an SDK.
        stub = types.SimpleNamespace
        modules = {
            "torch": stub(
                version=stub(cuda="13.0", hip="6.0"),
                __version__="mock",
                _C=stub(_GLIBCXX_USE_CXX11_ABI=True),
            ),
            "torch.utils.cpp_extension": stub(CppExtension=lambda name, **kw: kw),
            "triton": stub(__version__="3.5.0"),
        }
        registry = setup_cpp._REGISTRY
        enabled = registry["ENABLED_OPS"]
        self.assertEqual(set(enabled), set(setup_cpp._BACKENDS))
        self.assertEqual(set(enabled), set(smoke._DEVICES))
        self.assertEqual(registry["BACKENDS"]["hygon"], "HCU")
        self.assertEqual(set(registry["BACKENDS"].values()), set(enabled))
        self.assertEqual(enabled["MLU"], registry["COMMON_OPS"])
        self.assertTrue(
            {
                "add_rms_norm",
                "apply_rotary_pos_emb",
                "cp_gather_indexer_k_quant_cache",
                "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
                "fused_kda_gate",
            }.issubset(enabled["MLU"])
        )
        paths = (Path("."), [Path("jit"), Path("sdk")], [], "$ORIGIN/../flag_gems/lib")
        with patch.dict(sys.modules, modules), patch.object(
            setup_cpp, "resolve_build_paths", return_value=paths
        ), patch.object(setup_cpp, "_cuda_libraries", return_value=["cudart", "cuda"]):
            for backend, ops in enabled.items():
                with self.subTest(backend=backend), patch.dict(
                    os.environ, FLAGGEMS_VLLM_CPP_BACKEND=backend
                ):
                    config = setup_cpp.build_extension(
                        setup_cpp.selected_backend(), Path(".")
                    )
                    macros = dict(config["define_macros"])
                    self.assertIn(f"BACKEND_{backend}", macros)
                    self.assertIn(f"FLAGGEMS_USE_{backend}", macros)
                    self.assertIn("csrc/bindings.cpp", config["sources"])
                    hcu_source = "csrc/hcu/mega/megamhc_shifted/host.cpp"
                    self.assertEqual(
                        config["sources"].count(hcu_source), int(backend == "HCU")
                    )
                    self.assertEqual("__HIP_PLATFORM_AMD__" in macros, backend == "HCU")
                    self.assertEqual("CAFFE2_LOG_THRESHOLD" in macros, backend == "HCU")
                    if backend == "HCU":
                        self.assertEqual(
                            config["sources"], ["csrc/bindings.cpp", hcu_source]
                        )
                        self.assertIn("torch_hip", config["libraries"])
                        with patch.object(modules["torch"].version, "hip", None):
                            with self.assertRaisesRegex(RuntimeError, "HIP-enabled"):
                                setup_cpp.build_extension(backend, Path("."))
                    self.assertIn("triton_jit", config["libraries"])
                    packages = setup_cpp.wrapper_packages(backend)
                    self.assertIn("flaggems_vllm_cpp", packages)
                    self.assertNotIn("flaggems_vllm_cpp.mlu", packages)
                    self.assertEqual("FGV_WITH_WRAPPERS" in macros, bool(ops))
                    self.assertEqual(len(ops), 40 if backend == "MLU" else 0)
                    self.assertEqual(
                        "csrc/dispatch.cpp" in config["sources"], bool(ops)
                    )
                    for directory, expected in [
                        ("common", bool(ops)),
                        ("mlu", False),
                    ]:
                        self.assertEqual(
                            any(
                                p.startswith(f"lib/{directory}/")
                                for p in config["sources"]
                            ),
                            expected,
                        )

    def test_public_wrapper_contract(self):
        def original(x, scale=1):
            return x * scale

        def native(x, scale=1):
            return x * scale + 1

        registry = setup_cpp._REGISTRY
        wrapped = registry["_public_entry"](original, native)
        self.assertEqual(inspect.signature(wrapped), inspect.signature(original))
        self.assertIs(wrapped.__wrapped__, original)
        self.assertIs(wrapped.__cpp_impl__, native)
        self.assertEqual(wrapped(4, scale=2), 9)
        for vendor in ("nvidia", "hygon", "iluvatar", "mthreads", "ascend", "unknown"):
            namespace = {"cast_sigmoid": original}
            with patch.dict(
                registry["install_cpp_ops"].__globals__,
                _load_extension=lambda *_: self.fail("unexpected load"),
            ):
                registry["install_cpp_ops"](namespace, vendor)
            self.assertEqual(namespace, {"cast_sigmoid": original})

    def test_extension_manifest_and_operator_set(self):
        load = setup_cpp._REGISTRY["_load_extension"]
        torch = types.SimpleNamespace(
            _C=types.SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True)
        )
        abi = setup_cpp.WRAPPER_ABI
        names = setup_cpp._REGISTRY["ENABLED_OPS"]["MLU"]
        ext = types.SimpleNamespace(
            backend="MLU",
            cxx11_abi=1,
            _wrapper_abi=abi,
            _modules=dict.fromkeys(names),
            **dict.fromkeys(names, lambda: None),
        )
        info = dict(
            backend="MLU",
            wrapper_abi=abi,
            torch="1",
            cxx11_abi=1,
            native="flag-gems-cpp-mlu==1",
            flaggems_vllm="1",
        )
        with tempfile.TemporaryDirectory() as tmp:
            spec = types.SimpleNamespace(origin=str(Path(tmp) / "_cpp_ops.so"))
            manifest = Path(tmp) / "_cpp_build.json"
            with patch.dict(sys.modules, torch=torch), patch.dict(
                load.__globals__,
                find_spec=lambda _: spec,
                version=lambda _: "1",
                import_module=lambda _: ext,
            ):
                manifest.write_text(json.dumps(info))
                self.assertIs(load("MLU"), ext)
                del ext.cast_sigmoid
                with self.assertRaisesRegex(ImportError, "operator bindings"):
                    load("MLU")
                manifest.write_text(json.dumps(dict(info, wrapper_abi=abi - 1)))
                with self.assertRaisesRegex(ImportError, "native build"):
                    load("MLU")
