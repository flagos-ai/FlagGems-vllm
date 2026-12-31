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

"""Check both native library load orders and stream launch in fresh Linux processes."""

import argparse
import ctypes
import importlib
import json
import subprocess
import sys
import tempfile
from importlib.metadata import distribution, version
from pathlib import Path

_DEVICES = {
    "CUDA": ("cuda", "nvidia"),
    "HCU": ("cuda", "hygon"),
    "IX": ("cuda", "iluvatar"),
    "MLU": ("mlu", "cambricon"),
    "MUSA": ("musa", "mthreads"),
    "NPU": ("npu", "ascend"),
}

_SMOKE_KERNEL_SRC = """import triton
import triton.language as tl


@triton.jit
def _smoke_copy_kernel(src_ptr, dst_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    vals = tl.load(src_ptr + offs, mask=mask, other=0.0)
    tl.store(dst_ptr + offs, vals, mask=mask)
"""


def check_build(info, backend, native, abi):
    expected = {
        "backend": backend,
        "native": f"flag-gems-cpp-{backend.lower()}=={native.version}",
        "flaggems_vllm": version("flaggems-vllm"),
        "torch": version("torch"),
        "cxx11_abi": abi,
    }
    for key, current in expected.items():
        if info.get(key) != current:
            raise RuntimeError(
                f"{key} mismatch: built with {info.get(key)!r}, running {current!r}"
            )


def check_stream(expected, launched):
    if launched != expected:
        raise RuntimeError(f"Stream mismatch: expected {expected}, launched {launched}")


def check_jit(root):
    mapped = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libtriton_jit.so"):
            mapped[tuple(fields[3:5])] = Path(fields[5])
    expected = root / "lib/libtriton_jit.so"
    if len(mapped) != 1 or not expected.samefile(next(iter(mapped.values()))):
        raise RuntimeError(f"Expected only {expected}, got {mapped}")
    print("JIT", expected, flush=True)


def check(backend, first):
    import torch

    device, vendor = _DEVICES[backend]
    if device != "cuda":
        importlib.import_module(f"torch_{device}")
    api = getattr(torch, device)
    native = distribution(f"flag-gems-cpp-{backend.lower()}")
    root = Path(native.locate_file("flag_gems")).resolve()
    wheel = distribution(f"flaggems-vllm-cpp-{backend.lower()}")
    (library,) = [
        wheel.locate_file(file)
        for file in wheel.files
        if str(file).startswith("flaggems_vllm/_cpp_ops.") and file.suffix == ".so"
    ]
    # Check the exact builds before either shared object is loaded.
    info = json.loads(library.with_name("_cpp_build.json").read_text(encoding="utf-8"))
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    check_build(info, backend, native, abi)
    print(first, info, library, flush=True)
    if first == "extension":
        # Importing the parent Python package can eagerly import FlagGems.
        # Load the DSO first so a missing dependency cannot hide behind it.
        handle = ctypes.CDLL(str(library))
        assert handle._handle
    else:
        importlib.import_module("flag_gems.c_operators")
    check_jit(root)

    import flaggems_vllm
    from flaggems_vllm import _cpp_ops as ext

    main = importlib.import_module("flag_gems.c_operators")
    assert Path(main.__file__).parent.samefile(root)
    assert library.samefile(ext.__file__)
    assert ext.backend == backend and flaggems_vllm.vendor_name == vendor
    assert ext.cxx11_abi == abi
    assert Path(ext._jit_script_dir()).samefile(root / "share/triton_jit/scripts")
    check_jit(root)

    x = torch.arange(1, 17, dtype=torch.float32, device=device)
    y = torch.zeros_like(x)
    before = ext._current_stream(x)
    producer = api.current_stream()
    other = api.Stream()
    # Both x and y were initialized on the producer stream.
    other.wait_stream(producer)
    done = api.Event()
    with tempfile.TemporaryDirectory() as tmpdir:
        kernel_file = Path(tmpdir) / "smoke_kernel.py"
        kernel_file.write_text(_SMOKE_KERNEL_SRC, encoding="utf-8")
        with api.stream(other):
            inside = ext._current_stream(x)
            if inside == before:
                raise RuntimeError("Stream context did not switch")
            launched = ext._smoke_copy(x, y, str(kernel_file))
            done.record(other)
        done.synchronize()
        check_stream(inside, launched)
        check_stream(before, ext._current_stream(x))
    if not torch.equal(y, x):
        raise RuntimeError("Triton copy returned incorrect data")
    print(
        "PASS",
        backend,
        first,
        "streams",
        before,
        inside,
        "launch",
        launched,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=_DEVICES)
    parser.add_argument("--first", choices=["extension", "main"])
    args = parser.parse_args()
    if args.first:
        check(args.backend, args.first)
    else:
        script = str(Path(__file__).resolve())
        for order in ("extension", "main"):
            subprocess.run(
                [sys.executable, script, args.backend, "--first", order],
                cwd=tempfile.gettempdir(),
                check=True,
            )
