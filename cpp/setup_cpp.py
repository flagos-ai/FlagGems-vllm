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

"""Build the optional extension against the installed FlagGems native wheel."""

import os
import platform
import re
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path

# Candidate SDK environment variables, primary SDK library directory, and
# required device/driver libraries.
_BACKENDS = {
    "CUDA": (
        ("CUDA_HOME", "CUDA_PATH"),
        "lib64",
        ["c10_cuda", "torch_cuda"],
    ),
    "HCU": (
        ("DTK_PATH", "ROCM_PATH", "HIP_PATH"),
        "lib",
        ["c10_hip", "torch_hip", "amdhip64"],
    ),
    "IX": (("COREX_HOME",), "lib64", ["c10_cuda", "torch_cuda", "cudart", "cuda"]),
    "MUSA": (("MUSA_HOME",), "lib", ["musa_python", "musart", "musa"]),
    "MLU": (("NEUWARE_HOME",), "lib64", ["torch_mlu", "cnrt", "cndrv"]),
    "NPU": (
        ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"),
        "lib64",
        ["torch_npu", "ascendcl", "runtime"],
    ),
}

_CPP = Path(__file__).resolve().parent
_REGISTRY = run_path(str(_CPP / "python/flaggems_vllm_cpp/dispatch.py"))
WRAPPER_ABI = _REGISTRY["WRAPPER_ABI"]


def wrapper_packages(backend):
    packages = ["flaggems_vllm_cpp"]
    # A previous checkout may leave an empty directory with only __pycache__.
    if any((_CPP / "python/flaggems_vllm_cpp" / backend.lower()).glob("*.py")):
        packages.append(f"flaggems_vllm_cpp.{backend.lower()}")
    return packages


def wrapper_sources(backend):
    sources = ["csrc/bindings.cpp"]
    if backend == "HCU":
        sources.append("csrc/hcu/mega/megamhc_shifted/host.cpp")
    if _REGISTRY["ENABLED_OPS"][backend]:
        sources.append("csrc/dispatch.cpp")
        for directory in ("common", backend.lower()):
            sources.extend(
                sorted(
                    str(p.relative_to(_CPP))
                    for p in (_CPP / "lib" / directory).glob("*.cpp")
                )
            )
    return sources


_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)")


def triton_ge_3p5(raw_version):
    """Return True when Triton's major.minor version is at least 3.5."""
    match = _VERSION_RE.match(raw_version or "")
    if not match:
        raise RuntimeError(f"Cannot parse Triton version: {raw_version!r}")
    return (int(match.group(1)), int(match.group(2))) >= (3, 5)


def _resolve_sdk(backend):
    envs, _, _ = _BACKENDS[backend]
    for env in envs:
        value = os.environ.get(env)
        if value:
            return Path(value).resolve()
    names = " or ".join(envs)
    raise RuntimeError(f"Set {names} to the {backend} SDK directory")


def _npu_optional_includes(base_dir):
    arch = base_dir / f"{platform.machine()}-linux"
    candidates = [
        base_dir / "include/aclnn",
        base_dir / "include/experiment",
        base_dir / "include/experiment/runtime",
        arch / "include",
        arch / "include/experiment",
        arch / "include/experiment/msprof",
        arch / "pkg_inc",
        arch / "pkg_inc/runtime/runtime",
    ]
    return [path for path in candidates if path.is_dir()]


def native_package(backend):
    name = f"flag-gems-cpp-{backend.lower()}"
    dist = metadata.distribution(name)
    root = Path(dist.locate_file("flag_gems")).resolve()
    required = [
        "include/flag_gems/backend_utils.h",
        "include/triton_jit/triton_jit_function.h",
        f"include/triton_jit/backends/{backend.lower()}_backend.h",
        "include/fmt/core.h",
        "include/fmt/format-inl.h",
        "lib/libtriton_jit.so",
        "share/triton_jit/scripts/standalone_compile.py",
    ]
    if backend == "HCU":
        required.extend(
            ["include/triton_jit/freeze.h", "share/triton_jit/scripts/gen_ssig.py"]
        )
    missing = [item for item in required if not (root / item).is_file()]
    if missing:
        raise RuntimeError(f"{name} at {root} is missing {', '.join(missing)}")
    return root, f"{name}=={dist.version}"


def _cuda_include(sdk):
    # Runtime images may ship only a partial set of toolkit headers.
    candidates = [sdk / "include"]
    triton = find_spec("triton")
    if triton and triton.origin:
        candidates.append(Path(triton.origin).parent / "backends/nvidia/include")
    candidates.append(Path("/opt/triton/triton/backends/nvidia/include"))
    required = ("cuda.h", "cuda_runtime_api.h", "crt/host_defines.h")
    for folder in candidates:
        if all((folder / header).is_file() for header in required):
            return folder
    raise RuntimeError(
        f"Missing complete CUDA headers ({', '.join(required)}) in {candidates}. "
        "Set CUDA_HOME to a development toolkit or install matching Triton headers."
    )


def _cuda_libraries(sdk, library_dirs, cuda_version):
    # GNU ld's -l:filename supports runtime-only images without linker symlinks.
    # Keep the driver stub and compatibility directories out of RUNPATH.
    if (sdk / "compat").is_dir():
        library_dirs.append(sdk / "compat")

    def available(name):
        return any((folder / name).is_file() for folder in library_dirs)

    runtime = "cudart"
    if not available("libcudart.so"):
        major = cuda_version.split(".")[0]
        soname = "libcudart.so.11.0" if major == "11" else f"libcudart.so.{major}"
        if not available(soname):
            raise RuntimeError(f"Missing libcudart.so or {soname} under {sdk}")
        runtime = f":{soname}"
    # Drivers may also live in the system linker's default search paths.
    driver = "cuda" if available("libcuda.so") else ":libcuda.so.1"
    return [runtime, driver]


def resolve_build_paths(backend, root):
    _, libdir, _ = _BACKENDS[backend]
    sdk = _resolve_sdk(backend)
    headers = _cuda_include(sdk) if backend == "CUDA" else sdk / "include"
    includes = [root / "include", headers]

    sdk_lib = sdk / libdir
    if not sdk_lib.is_dir() and (sdk / "lib").is_dir():
        sdk_lib = sdk / "lib"
    libraries = [root / "lib", sdk_lib]

    if backend == "HCU":
        # DTK uses the HIP build of torch with the torch.cuda device API.
        if not (headers / "hip/hip_runtime.h").is_file():
            raise RuntimeError(f"Missing HIP headers under {headers}")
        if not (sdk_lib / "libamdhip64.so").is_file():
            raise RuntimeError(f"Missing libamdhip64.so under {sdk_lib}")
    elif backend not in ("CUDA", "IX"):
        plugin = f"torch_{backend.lower()}"
        spec = find_spec(plugin)
        if spec is None or not spec.origin:
            raise RuntimeError(f"Install {plugin} for the selected Torch build")
        package = Path(spec.origin).resolve().parent
        if backend == "MLU":
            package = package / "csrc"
        if backend == "MUSA":
            # MUSA 5.2 ships torch_musa/csrc headers directly in the package.
            includes.append(package.parent)
        if backend != "MUSA" or (package / "include").is_dir():
            includes.append(package / "include")
        if backend == "MLU" and (package / "include/torch_mlu").is_dir():
            includes.append(package / "include/torch_mlu")
        libraries.append(package / "lib")

    for path in includes + libraries:
        if not path.is_dir():
            raise RuntimeError(f"Missing {backend} development directory: {path}")

    if backend in ("CUDA", "IX"):
        # CoreX 4.x places libcuda/libcudart under lib/ alongside lib64/;
        # CUDA build containers without mounted GPUs expose driver stubs.
        if sdk_lib != sdk / "lib" and (sdk / "lib").is_dir():
            libraries.append(sdk / "lib")
        stubs = sdk_lib / "stubs"
        if stubs.is_dir():
            libraries.append(stubs)

    if backend == "NPU":
        includes.extend(_npu_optional_includes(sdk))
        cann_home = os.environ.get("CANN_HOME")
        if cann_home:
            cann_dir = Path(cann_home).resolve()
            if cann_dir != sdk:
                for extra in _npu_optional_includes(cann_dir):
                    if extra not in includes:
                        includes.append(extra)

    return sdk, includes, libraries, "$ORIGIN/../flag_gems/lib"


def build_extension(backend, root):
    import torch
    import triton
    from torch.utils.cpp_extension import CppExtension

    _, _, libs = _BACKENDS[backend]
    sdk, includes, libraries, rpath = resolve_build_paths(backend, root)
    if backend == "CUDA":
        if not torch.version.cuda:
            raise RuntimeError("CUDA backend requires a CUDA-enabled Torch build")
        libs = libs + _cuda_libraries(sdk, libraries, torch.version.cuda)

    macros = [
        (f"FLAGGEMS_USE_{backend}", "1"),
        (f"BACKEND_{backend}", "1"),
        ("FMT_HEADER_ONLY", "1"),
    ]
    if backend == "HCU":
        if not torch.version.hip:
            raise RuntimeError("HCU backend requires a HIP-enabled Torch build")
        # HcuBackend emits an INFO message for every kernel submission.
        # Elide that formatting in this extension while retaining warnings.
        macros.extend([("__HIP_PLATFORM_AMD__", "1"), ("CAFFE2_LOG_THRESHOLD", "1")])
    if _REGISTRY["ENABLED_OPS"][backend]:
        macros.append(("FGV_WITH_WRAPPERS", "1"))
    macros.append(("FGV_WRAPPER_ABI", str(WRAPPER_ABI)))
    if triton_ge_3p5(triton.__version__):
        macros.append(("TRITON_GE_3P5", "1"))
    print(
        f"FlagGems-vllm backend={backend} native={root} sdk={sdk} "
        f"torch={torch.__version__} ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)} "
        f"triton={triton.__version__} headers={includes[1]} libs={libs}"
    )
    return CppExtension(
        "flaggems_vllm._cpp_ops",
        sources=wrapper_sources(backend),
        include_dirs=[str(_CPP / "csrc"), *map(str, includes)],
        library_dirs=list(map(str, libraries)),
        libraries=["triton_jit", *libs],
        define_macros=macros,
        extra_compile_args=["-std=c++20", "-O2", "-g0", "-fvisibility=hidden"],
        extra_link_args=[f"-Wl,-rpath,{rpath}"],
    )


def selected_backend():
    backend = os.environ.get("FLAGGEMS_VLLM_CPP_BACKEND", "").upper()
    if backend not in _BACKENDS:
        raise RuntimeError(
            f"Set FLAGGEMS_VLLM_CPP_BACKEND to one of {', '.join(_BACKENDS)}"
        )
    return backend
