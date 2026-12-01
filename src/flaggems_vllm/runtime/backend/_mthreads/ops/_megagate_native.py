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


"""Prepare the native MP31 MegaGate runtime and bind it to PyTorch streams."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from weakref import finalize

import torch

from flaggems_vllm.runtime import torch_device_fn


class Route(IntEnum):
    """Match the discriminants in _megagate_native.mu."""

    QWEN_2048 = 0
    QWEN_4096 = 1
    DEEPSEEK_V32 = 2
    DEEPSEEK_V4 = 3


_library_lock = Lock()
_library = None
_build_dir = None


def _configure_library(path):
    lib = ctypes.CDLL(os.fspath(path))
    pointer = ctypes.c_void_p
    lib.megagate_create.argtypes = (ctypes.c_int,) * 4
    lib.megagate_create.restype = pointer
    lib.megagate_destroy.argtypes = (pointer,)
    lib.megagate_destroy.restype = None
    lib.megagate_workspace.argtypes = (pointer,) * 5 + (
        ctypes.POINTER(ctypes.c_size_t),
    )
    lib.megagate_workspace.restype = ctypes.c_int
    lib.megagate_launch.argtypes = (pointer,) * 9 + (ctypes.c_size_t,)
    lib.megagate_launch.restype = ctypes.c_int
    return lib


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


def _load_library():
    global _library, _build_dir
    with _library_lock:
        if _library is not None:
            return _library

        prebuilt = os.environ.get("FLAGGEMS_VLLM_MEGAGATE_MUSA_LIBRARY")
        if prebuilt:
            _library = _configure_library(Path(prebuilt).resolve(strict=True))
            return _library

        sdk = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
        compiler = sdk / "bin" / "mcc"
        if not compiler.is_file():
            raise NotImplementedError(
                "Native MUSA MegaGate requires mcc or FLAGGEMS_VLLM_MEGAGATE_MUSA_LIBRARY"
            )
        source = Path(__file__).with_suffix(".mu")
        build_dir = TemporaryDirectory(prefix="flaggems-vllm-megagate-")
        library_path = Path(build_dir.name) / "megagate_musa.so"
        try:
            _compile(
                [
                    os.fspath(compiler),
                    "-std=c++17",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "--offload-arch=mp_31",
                    os.fspath(source),
                    "-L",
                    os.fspath(sdk / "lib"),
                    "-lmudnncxx",
                    "-o",
                    os.fspath(library_path),
                ]
            )
            _library = _configure_library(library_path)
        except subprocess.CalledProcessError as error:
            build_dir.cleanup()
            raise RuntimeError(
                f"MUSA MegaGate build failed:\n{error.stdout}"
            ) from error
        except Exception:
            build_dir.cleanup()
            raise
        _build_dir = build_dir
        return _library


def _check(status, operation):
    if status != 0:
        raise RuntimeError(f"MUSA MegaGate {operation} failed with status {status}")


def _destroy(lib, state, device):
    with torch_device_fn.device(device):
        # A context may be dropped immediately after asynchronous launches.
        torch_device_fn.synchronize(device)
        lib.megagate_destroy(state)


class Prepared:
    """Own descriptor metadata for one shape, with call-local GPU buffers."""

    def __init__(self, x, weight, topk, route):
        self._lib = _load_library()
        self._device = x.device
        self._lock = Lock()
        tokens, hidden = x.shape
        experts = weight.shape[0]
        self._logits_shape = (tokens, experts)
        self._output_shape = (tokens, topk)
        self._logits_dtype = (
            torch.float32 if route == Route.DEEPSEEK_V4 else torch.bfloat16
        )
        self._ids_dtype = torch.int64 if route == Route.DEEPSEEK_V4 else torch.int32

        state = self._lib.megagate_create(tokens, hidden, experts, route)
        if not state:
            raise RuntimeError("MUSA MegaGate could not prepare muDNN descriptors")
        self._state = state
        self._destroy = finalize(self, _destroy, self._lib, state, self._device)
        self._destroy.atexit = False
        logits = torch.empty(
            self._logits_shape, dtype=self._logits_dtype, device=self._device
        )
        stream = torch_device_fn.current_stream().musa_stream
        x_ptr, weight_ptr = x.data_ptr(), weight.data_ptr()
        self._alignment = self._buffer_alignment(x_ptr, weight_ptr)
        self._capacity = self._workspace_size(stream, x_ptr, weight_ptr, logits)

    @staticmethod
    def _buffer_alignment(x_ptr, weight_ptr):
        pointers = x_ptr | weight_ptr
        return min(pointers & -pointers, 256)

    def _workspace_size(self, stream, x_ptr, weight_ptr, logits):
        capacity = ctypes.c_size_t()
        _check(
            self._lib.megagate_workspace(
                self._state,
                stream,
                x_ptr,
                weight_ptr,
                logits.data_ptr(),
                ctypes.byref(capacity),
            ),
            "workspace query",
        )
        return capacity.value

    def clear_cached_descriptors(self) -> None:
        """Native descriptors keep shape metadata and bind pointers on every call."""

    def __call__(self, x, gate_weight, correction_bias):
        device = self._device
        logits = torch.empty(
            self._logits_shape, dtype=self._logits_dtype, device=device
        )
        weights = torch.empty(self._output_shape, dtype=torch.float32, device=device)
        ids = torch.empty(self._output_shape, dtype=self._ids_dtype, device=device)
        stream = torch_device_fn.current_stream().musa_stream
        x_ptr, weight_ptr = x.data_ptr(), gate_weight.data_ptr()
        alignment = self._buffer_alignment(x_ptr, weight_ptr)
        # The native API binds pointers synchronously. Give each call its own
        # workspace so concurrent streams can execute without sharing scratch.
        with self._lock:
            if alignment < self._alignment:
                self._capacity = max(
                    self._capacity,
                    self._workspace_size(stream, x_ptr, weight_ptr, logits),
                )
                self._alignment = alignment
            scratch = (
                torch.empty(self._capacity, dtype=torch.uint8, device=device)
                if self._capacity
                else None
            )
            status = self._lib.megagate_launch(
                self._state,
                stream,
                x_ptr,
                weight_ptr,
                correction_bias.data_ptr() if correction_bias is not None else None,
                logits.data_ptr(),
                weights.data_ptr(),
                ids.data_ptr(),
                scratch.data_ptr() if scratch is not None else None,
                self._capacity,
            )
        _check(status, "launch")
        return weights, ids
