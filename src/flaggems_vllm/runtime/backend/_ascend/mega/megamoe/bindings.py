# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register the two c220 bitcode modules for FlagTree's named Ascend Raw API."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import triton.language.extra.cann.extension as cann
from triton.runtime.cache import get_cache_manager

_SOURCES = {
    "vec": Path(__file__).with_name("vector.cpp"),
    "cube": Path(__file__).with_name("cube.cpp"),
}
REVISION = hashlib.sha256(
    Path(__file__).read_bytes()
    + Path(__file__).with_name("memref.h").read_bytes()
    + b"".join(p.read_bytes() for p in _SOURCES.values())
).hexdigest()


@lru_cache(maxsize=2)
def _bitcode(core):
    # Ascend 3.6 accepts registered bitcode, not a C++ source as a raw.call
    # target. Match FlagTree's custom_ops build for both plain and mixed cores.
    compiler = os.getenv("CCEC") or shutil.which("ccec")
    if not compiler:
        raise RuntimeError("source the CANN environment or set CCEC")
    compiler = Path(compiler).resolve()
    linker = os.getenv("LLVM_LINK") or compiler.with_name("llvm-link")
    version = subprocess.check_output([compiler, "--version"])
    key = hashlib.sha256(f"{REVISION}:{core}:{compiler}".encode() + version).hexdigest()
    cache = get_cache_manager(key)
    filename = "megamoe.bc"
    cached = cache.get_file(filename)
    if cached:
        return cached
    flags = [
        compiler,
        "-O2",
        "-x",
        "cce",
        "--cce-auto-sync=off",
        "--cce-aicore-only",
        "--cce-generic-addrspace=off",
        "-mllvm",
        "-disable-llvm-optzns",
        f"--cce-aicore-arch=dav-c220-{core}",
        "--cce-enable-print",
        "--cce-enable-sanitizer",
        "-std=c++17",
        "-emit-llvm",
        "-c",
    ]
    with tempfile.TemporaryDirectory() as directory:
        plain, mixed, linked = (
            Path(directory) / name for name in ("plain.bc", "mixed.bc", filename)
        )
        mix = ["-cce-enable-mix", "-mllvm", "-enable-mix=true"]
        for options, output in (([], plain), (mix, mixed)):
            subprocess.run([*flags, *options, _SOURCES[core], "-o", output], check=True)
        subprocess.run([linker, plain, mixed, "-o", linked], check=True)
        return cache.put(linked.read_bytes(), filename)


def _register(symbol_name, pipeline=cann.PIPE.PIPE_S, *, cube=False):
    # An empty signature preserves the positional C ABI. GM pointers are
    # inputs (including side effects), trailing UB results are passed via out=.
    @cann.register_custom_op
    class Primitive:
        name = "megamoe_" + symbol_name.removeprefix("moe_")
        symbol = symbol_name
        core = cann.CORE.CUBE if cube else cann.CORE.VECTOR
        pipe = pipeline
        mode = cann.MODE.SIMD

        @property
        def bitcode(self):
            return _bitcode("cube" if cube else "vec")


_register("moe_cube_read_epoch", cube=True)
_register("ready_wait_cube", cube=True)
_register("queue_acquire_cube", cube=True)
_register("moe_scatter_rows", cann.PIPE.PIPE_MTE3)
_register("moe_prepare_memory", cann.PIPE.PIPE_MTE3)
_register("moe_prepare_weights16", cann.PIPE.PIPE_MTE3)
_register("direct_dispatch", cann.PIPE.PIPE_V)
_register("moe_read_epoch")
_register("moe_begin")
_register("moe_wait_many")
_register("moe_signal")
_register("moe_wait")
_register("publish_plan")
_register("queue_schedule")
_register("queue_acquire_vector")
_register("stream_dispatch_output")
_register("stream_wait_assignment")
_register("stream_advance_chunk")
_register("stream_wait_chunk")
