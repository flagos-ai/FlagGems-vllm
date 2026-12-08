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


"""Build and launch the native single-kernel MP31 MegaGate operators."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import torch

from flaggems_vllm.runtime import torch_device_fn

_build_lock = Lock()
_libraries = {}
_build_dirs = []


def _host_cxx_flags():
    """Recover standard-library paths if MCC picked an incomplete GCC install."""
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        return []
    try:
        includes = subprocess.check_output(
            [compiler, "-E", "-x", "c++", "-v", "-"],
            input="",
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "LC_ALL": "C"},
        )
        libstdcxx = Path(
            subprocess.check_output(
                [compiler, "-print-file-name=libstdc++.so"], text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    start = "#include <...> search starts here:"
    end = "End of search list."
    _, _, paths = includes.partition(start)
    paths, _, _ = paths.partition(end)
    flags = []
    for line in paths.splitlines():
        path = Path(line.strip())
        if "c++" in path.parts and path.is_dir():
            flags.extend(("-isystem", os.fspath(path)))
    if flags and libstdcxx.is_absolute() and libstdcxx.is_file():
        flags.extend(("-L", os.fspath(libstdcxx.parent)))
    return flags


def _compile(command):
    options = dict(
        check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        subprocess.run(command, **options)
    except subprocess.CalledProcessError as error:
        if "'cmath' file not found" not in error.stdout:
            raise
        flags = _host_cxx_flags()
        if not flags:
            raise
        subprocess.run([command[0], *flags, *command[1:]], **options)


def _mutlass_root():
    configured = os.getenv("MUTLASS_HOME")
    if configured:
        root = Path(configured)
    else:
        mate = importlib.util.find_spec("mate")
        if mate is None or mate.origin is None:
            raise NotImplementedError(
                "Set MUTLASS_HOME to the MP31 MUTLASS source tree"
            )
        root = Path(mate.origin).parent / "data" / "mutlass"
    if not (root / "include" / "mutlass" / "gemm").is_dir():
        raise NotImplementedError(f"MP31 MUTLASS headers were not found at {root}")
    return root


def _load_library(source_name):
    with _build_lock:
        if source_name in _libraries:
            return _libraries[source_name]
        sdk = Path(os.getenv("MUSA_HOME", "/usr/local/musa"))
        compiler = sdk / "bin" / "mcc"
        if not compiler.is_file():
            raise NotImplementedError(f"MP31 MegaGate requires mcc at {compiler}")
        mutlass = _mutlass_root()
        source = Path(__file__).with_name(source_name)
        build_dir = TemporaryDirectory(prefix="flaggems-megagate-")
        target = Path(build_dir.name) / "megagate.so"
        if source_name in ("_megagate_dsv32.mu", "_megagate_qwen2048.mu"):
            options = ("-O3",)
        else:
            options = (
                "-Od3",
                "-O2",
                "-DNDEBUG",
                "-fno-strict-aliasing",
                "--prec-sqrt=false",
            )
        try:
            _compile(
                [
                    str(compiler),
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "--offload-arch=mp_31",
                    *options,
                    f"-I{mutlass / 'include'}",
                    f"-I{mutlass / 'tools/util/include'}",
                    "-x",
                    "musa",
                    str(source),
                    f"-L{sdk / 'lib'}",
                    "-lmusart",
                    "-lmusa",
                    "-o",
                    str(target),
                ]
            )
            library = ctypes.CDLL(str(target))
        except subprocess.CalledProcessError as error:
            build_dir.cleanup()
            raise RuntimeError(
                f"MUSA MegaGate build failed:\n{error.stdout}"
            ) from error
        except Exception:
            build_dir.cleanup()
            raise
        _build_dirs.append(build_dir)
        _libraries[source_name] = library
        return library


class Prepared:
    def __init__(self, x, weight, bias, topk):
        tokens = x.shape[0]
        self._shape = (tokens, topk)
        self._device = x.device
        self._lock = Lock()
        self._plan = None
        self._config = None
        ptr = ctypes.c_void_p
        if bias is None:
            self._ids_dtype = torch.int32
            symbol = "qwen4096" if topk == 10 else "qwen2048"
            lib = _load_library(f"_megagate_{symbol}.mu")
            self._prepare = getattr(lib, f"{symbol}_create")
            self._prepare.argtypes = (ptr, ptr, ctypes.c_int)
            self._launch = getattr(lib, f"{symbol}_launch")
            self._launch.argtypes = (ptr,) * 4
            self._close = getattr(lib, f"{symbol}_destroy")
        elif topk == 8:
            self._ids_dtype = torch.int32
            self._config = 0 if tokens < 2048 else 1 if tokens <= 3805 else 5
            lib = _load_library("_megagate_dsv32.mu")
            self._prepare = lib.dsv32_create
            self._prepare.argtypes = (ctypes.c_int, ptr, ptr, ptr, ctypes.c_int)
            self._launch = lib.dsv32_launch
            self._launch.argtypes = (ptr,) * 4
            self._close = lib.dsv32_destroy
        else:
            self._ids_dtype = torch.int64
            lib = _load_library("_megagate_dsv4.mu")
            self._prepare = lib.dsv4_prepare
            self._prepare.argtypes = (ptr, ptr, ctypes.c_int)
            self._launch = lib.dsv4_launch
            self._launch.argtypes = (ptr,) * 5
            self._close = lib.dsv4_close
        self._prepare.restype = ptr
        self._launch.restype = ctypes.c_int
        self._close.argtypes = (ptr,)
        self._close.restype = None
        self._bind(x, weight, bias)

    def _bind(self, x, weight, bias):
        pointers = (
            x.data_ptr(),
            weight.data_ptr(),
            bias.data_ptr() if self._config is not None else None,
        )
        if self._plan and self._pointers == pointers:
            return
        if self._config is not None:
            plan = self._prepare(self._config, *pointers, self._shape[0])
        else:
            plan = self._prepare(*pointers[:2], self._shape[0])
        if not plan:
            raise RuntimeError(
                "MUSA MegaGate could not prepare the single-kernel descriptors"
            )
        self._drop_plan()
        self._plan = plan
        self._pointers = pointers

    def _drop_plan(self):
        # The launch copies descriptor arguments by value before it returns.
        if self._plan:
            self._close(self._plan)
            self._plan = None

    def clear_cached_descriptors(self):
        with self._lock:
            self._drop_plan()

    def __del__(self):
        if getattr(self, "_plan", None):
            self._close(self._plan)

    def __call__(self, x, weight, bias):
        weights = torch.empty(self._shape, device=self._device, dtype=torch.float32)
        ids = torch.empty(self._shape, device=self._device, dtype=self._ids_dtype)
        stream = torch_device_fn.current_stream().musa_stream
        with self._lock:
            self._bind(x, weight, bias)
            args = (weights.data_ptr(), ids.data_ptr())
            if self._ids_dtype == torch.int64:
                args = (bias.data_ptr(), *args)
            status = self._launch(self._plan, stream, *args)
        if status:
            raise RuntimeError(
                f"MUSA MegaGate single-kernel launch failed with status {status}"
            )
        return weights, ids
