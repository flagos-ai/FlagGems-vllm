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

"""Hygon TopK: packed bitonic tiles, parallel merge and exact radix selection."""

import hashlib
import importlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
import tempfile
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl


def _get_version():
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError(
            "GET_FLAGGEMS_VERSION must be v0, v1 or v2; got " + repr(version)
        )
    return "v1" if version == "v2" else version


@lru_cache(None)
def _load_tle():
    return importlib.import_module("triton.experimental.tle.language")


def _launch_options(*, num_warps=4):
    return {"num_warps": num_warps, "num_stages": 1}


_BATCH_DISPATCH_C_SOURCE = r"""#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <dlfcn.h>
#include <stdint.h>

typedef int (*launch_t)(
    void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef const char *(*err_t)(int);
typedef int (*memset_t)(void *, int, size_t, void *);
static memset_t hip_memset = NULL;
static void *lib_handle = NULL;
static launch_t hip_launch = NULL;
static err_t hip_error = NULL;

static PyObject *batch_launch(PyObject *self, PyObject *args) {
  (void)self;
  const char *path;
  unsigned long long stream;
  PyObject *commands;
  if (!PyArg_ParseTuple(args, "sKO", &path, &stream, &commands)) return NULL;
  if (!hip_launch) {
    lib_handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib_handle) return PyErr_Format(PyExc_RuntimeError, "HIP runtime load failed: %s", dlerror());
    hip_launch = (launch_t)dlsym(lib_handle, "hipModuleLaunchKernel");
    hip_error = (err_t)dlsym(lib_handle, "hipGetErrorString");
    hip_memset = (memset_t)dlsym(lib_handle, "hipMemsetAsync");
    if (!hip_launch || !hip_memset)
      return PyErr_Format(PyExc_RuntimeError, "HIP launch or memset symbol unavailable");
  }
  PyObject *seq = PySequence_Fast(commands, "expected launch sequence");
  if (!seq) return NULL;
  Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
  for (Py_ssize_t i = 0; i < count; ++i) {
    PyObject *entry = PySequence_Fast(PySequence_Fast_GET_ITEM(seq, i), "expected launch tuple");
    if (!entry) {
      Py_DECREF(seq);
      return NULL;
    }
    if (PySequence_Fast_GET_SIZE(entry) != 7 && PySequence_Fast_GET_SIZE(entry) != 8) {
      Py_DECREF(entry);
      Py_DECREF(seq);
      return PyErr_Format(PyExc_ValueError, "invalid launch entry %zd", i);
    }
    PyObject **e = PySequence_Fast_ITEMS(entry);
    uint64_t fun = PyLong_AsUnsignedLongLong(e[0]);
    unsigned gx = (unsigned)PyLong_AsUnsignedLong(e[1]);
    unsigned gy = (unsigned)PyLong_AsUnsignedLong(e[2]);
    unsigned gz = (unsigned)PyLong_AsUnsignedLong(e[3]);
    unsigned threads = (unsigned)PyLong_AsUnsignedLong(e[4]);
    unsigned shared = (unsigned)PyLong_AsUnsignedLong(e[5]);
    PyObject *values = PySequence_Fast(e[6], "expected packed kernel arguments");
    if (!values || PyErr_Occurred()) {
      Py_XDECREF(values);
      Py_DECREF(entry);
      Py_DECREF(seq);
      return NULL;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(values);
    if (n > 24) {
      Py_DECREF(values);
      Py_DECREF(entry);
      Py_DECREF(seq);
      return PyErr_Format(PyExc_ValueError, "too many kernel arguments");
    }
    uint64_t storage[26] = {0};
    void *params[26];
    for (Py_ssize_t j = 0; j < n; ++j) {
      storage[j] = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(values, j));
      params[j] = &storage[j];
    }
    params[n] = &storage[n];
    params[n + 1] = &storage[n + 1];
    if (PyErr_Occurred()) {
      Py_DECREF(values);
      Py_DECREF(entry);
      Py_DECREF(seq);
      return NULL;
    }
    int status;
    if (fun == 0) {
      if (n != 1) {
        Py_DECREF(values);
        Py_DECREF(entry);
        Py_DECREF(seq);
        return PyErr_Format(PyExc_ValueError, "invalid memset entry");
      }
      status = hip_memset((void *)(uintptr_t)storage[0], 0, (size_t)gx, (void *)(uintptr_t)stream);
    } else {
      status = hip_launch((void *)(uintptr_t)fun,
                          gx,
                          gy,
                          gz,
                          threads,
                          1,
                          1,
                          shared,
                          (void *)(uintptr_t)stream,
                          params,
                          NULL);
    }
    Py_DECREF(values);
    Py_DECREF(entry);
    if (status != 0) {
      const char *message = hip_error ? hip_error(status) : "unknown HIP error";
      Py_DECREF(seq);
      return PyErr_Format(PyExc_RuntimeError, "HIP launch %zd failed (%d): %s", i, status, message);
    }
  }
  Py_DECREF(seq);
  Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"launch", batch_launch, METH_VARARGS, "Launch one TopK kernel sequence."},
    {    NULL,         NULL,            0,                               NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_topk_hcu_batch_dispatch", NULL, -1, methods};
PyMODINIT_FUNC PyInit__topk_hcu_batch_dispatch(void) {
  return PyModule_Create(&module);
}
"""

_BATCH_DISPATCH_MODULE = None
_BATCH_DISPATCH_LIBRARY = None
_BATCH_KERNELS = OrderedDict()
_BATCH_DISPATCH_LOCK = threading.RLock()
_INT_KINDS = ("i32", "u32", "i64", "u64")
_INT_MASK = (1 << 64) - 1


def _load_batch_dispatch():
    global _BATCH_DISPATCH_MODULE, _BATCH_DISPATCH_LIBRARY
    with _BATCH_DISPATCH_LOCK:
        if _BATCH_DISPATCH_MODULE is not None:
            return _BATCH_DISPATCH_MODULE, _BATCH_DISPATCH_LIBRARY
        from triton.backends.hcu.driver import _get_path_to_hip_runtime_dylib

        # Bind the compiled helper to its source and Python ABI, including
        # across independent jobs sharing a Triton cache directory.
        abi = sysconfig.get_config_var("SOABI") or ""
        digest = hashlib.sha256(
            _BATCH_DISPATCH_C_SOURCE.encode("utf-8") + abi.encode("utf-8")
        ).hexdigest()[:16]
        default_cache = os.path.expanduser("~/.triton/cache")
        cache = (
            Path(os.environ.get("TRITON_CACHE_DIR", default_cache))
            / "topk_batch_dispatch"
        )
        cache.mkdir(parents=True, exist_ok=True)
        output = cache / (
            "_topk_hcu_batch_dispatch_"
            + digest
            + sysconfig.get_config_var("EXT_SUFFIX")
        )
        if not output.is_file():
            src_fd, src_temp = tempfile.mkstemp(
                prefix="topk_batch_", suffix=".c", dir=cache
            )
            os.close(src_fd)
            out_fd, out_temp = tempfile.mkstemp(prefix="topk_batch_", dir=cache)
            os.close(out_fd)
            try:
                Path(src_temp).write_text(_BATCH_DISPATCH_C_SOURCE, encoding="utf-8")
                command = [
                    "cc",
                    "-x",
                    "c",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "-I" + sysconfig.get_path("include"),
                    src_temp,
                    "-ldl",
                    "-o",
                    out_temp,
                ]
                subprocess.run(command, check=True, capture_output=True, text=True)
                os.replace(out_temp, output)
            finally:
                if os.path.exists(src_temp):
                    os.unlink(src_temp)
                if os.path.exists(out_temp):
                    os.unlink(out_temp)
        spec = importlib.util.spec_from_file_location(
            "_topk_hcu_batch_dispatch", output
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot load HCU TopK dispatch module")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BATCH_DISPATCH_MODULE = module
        _BATCH_DISPATCH_LIBRARY = _get_path_to_hip_runtime_dylib()
        return _BATCH_DISPATCH_MODULE, _BATCH_DISPATCH_LIBRARY


def _argument_key(arg):
    if isinstance(arg, torch.Tensor):
        return ("tensor", str(arg.dtype), int(arg.data_ptr()) % 16)
    return arg


def _argument_layout(compiled, args):
    """Runtime argument positions in launch order, each paired with a pointer flag.

    The layout depends only on the kernel signature, so a launch plan computes
    it once instead of re-reading the signature on every call.
    """
    signature = compiled.src.signature.values()
    if len(signature) != len(args):
        raise RuntimeError(
            "HCU launch requires every kernel argument in signature order"
        )
    layout = []
    for position, kind in enumerate(signature):
        if kind == "constexpr":
            continue
        arg = args[position]
        if kind.startswith("*") and isinstance(arg, torch.Tensor):
            layout.append((position, True))
        elif kind in _INT_KINDS and isinstance(arg, int) and sys.byteorder == "little":
            layout.append((position, False))
        else:
            raise RuntimeError(f"unsupported HCU kernel argument: {kind}")
    return tuple(layout)


def _pack_arguments(layout, args):
    # Native dispatch uses a uint64_t slot per argument. HIP reads the width
    # declared by the compiled kernel from that slot.
    return [
        args[position].data_ptr() if pointer else args[position] & _INT_MASK
        for position, pointer in layout
    ]


def _prepare_batch_kernel(fn, grid, args, options):
    # The caller selects the tensor's device before both preparation and launch.
    device = torch.cuda.current_device()
    key = (
        device,
        fn,
        tuple(grid),
        tuple(_argument_key(a) for a in args),
        tuple(sorted(options.items())),
    )
    with _BATCH_DISPATCH_LOCK:
        compiled = _BATCH_KERNELS.get(key)
        if compiled is None:
            compiled = fn.run(*args, grid=grid, warmup=True, **options)
            if hasattr(compiled, "result"):
                compiled = compiled.result()
            compiled._init_handles()
            md = compiled.metadata
            if (
                getattr(md, "num_ctas", 1) != 1
                or getattr(md, "launch_cooperative_grid", False)
                or getattr(md, "profile_scratch_size", 0)
                or getattr(md, "global_scratch_size", 0)
            ):
                raise RuntimeError("unsupported HCU launch metadata")
            _BATCH_KERNELS[key] = compiled
            if len(_BATCH_KERNELS) > 128:
                _BATCH_KERNELS.popitem(last=False)
        else:
            _BATCH_KERNELS.move_to_end(key)
    md = compiled.metadata
    grid3 = tuple(grid) + (1,) * (3 - len(grid))
    # The returned module keeps the function handle valid until dispatch, even
    # if another thread evicts the kernel from the cache above.
    return (
        (
            int(compiled.function),
            *grid3,
            int(md.num_warps * md.warp_size),
            int(md.shared),
        ),
        _argument_layout(compiled, args),
        compiled,
    )


def _launch_batch(commands, device):
    module, library = _load_batch_dispatch()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    module.launch(library, stream, commands)


@triton.jit
def _pack_strided(
    src_ptr,
    dst_ptr,
    num_cols: tl.constexpr,
    row_stride: tl.constexpr,
    col_stride: tl.constexpr,
    start_offset: tl.constexpr,
    end_offset: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offset = start_offset + (
        tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    ).to(tl.int64)
    value = tl.load(
        src_ptr + (offset // num_cols) * row_stride + (offset % num_cols) * col_stride,
        mask=offset < end_offset,
        other=0,
    )
    tl.store(dst_ptr + offset, value, mask=offset < end_offset)


def _pack_contiguous(x):
    """Copy a strided input with Triton, keeping the operator free of torch compute."""
    rows, num_cols = x.shape
    output = torch.empty((rows, num_cols), dtype=x.dtype, device=x.device)
    block_size = 1024
    max_chunk = 65535 * block_size
    options = _launch_options()
    for start_offset in range(0, rows * num_cols, max_chunk):
        end_offset = min(start_offset + max_chunk, rows * num_cols)
        _pack_strided[(triton.cdiv(end_offset - start_offset, block_size),)](
            x,
            output,
            num_cols,
            x.stride(0),
            x.stride(1),
            start_offset,
            end_offset,
            block_size,
            **options,
        )
    return output


tle = None


@triton.jit
def _key_topk(key, KEEP: tl.constexpr, USE_TLE: tl.constexpr):
    if KEEP == 1:
        return tl.full([1], tl.max(key, 0), tl.uint64)
    elif USE_TLE:
        ordered = tl.sort(key, descending=True)
        # A real prefix extraction keeps only the local TopK before GM writeback.
        return tle.extract_tile(ordered, [0], [KEEP])
    else:
        return tl.topk(key, KEEP)


@triton.jit
def _key_topk_prefix(key, KEEP: tl.constexpr):
    # First gather a small sorted prefix; the final TLE extraction is bounded.
    ordered = tl.sort(key, descending=True)
    count: tl.constexpr = min(2 * KEEP, key.shape[0])
    prefix = tl.gather(ordered, tl.arange(0, count), axis=0)
    return tle.extract_tile(prefix, [0], [KEEP])


@triton.jit
def _decode_values_from_ordered(input_row_ptr, ordered_bits, col_indices, valid_mask):
    raw_bits = ordered_bits ^ tl.where(
        (ordered_bits >> 31) != 0, 0x80000000, 0xFFFFFFFF
    ).to(tl.uint32)
    decoded_values = raw_bits.to(tl.float32, bitcast=True)
    needs_reload = valid_mask & (
        (ordered_bits == 0x80000000) | (ordered_bits == 0xFFFFFFFF)
    )
    if tl.max(needs_reload.to(tl.int32), axis=0) != 0:
        reloaded = tl.load(input_row_ptr + col_indices, mask=needs_reload, other=0.0)
        decoded_values = tl.where(needs_reload, reloaded, decoded_values)
    return decoded_values


@triton.jit
def _pack_key(value, index, valid):
    bits = value.to(tl.uint32, bitcast=True)
    # Normalize signed zero for tie ordering; decode values from X to retain bits.
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    ordered = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0xFFFFFFFF, ordered)
    key = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - index.to(tl.uint32)).to(
        tl.uint64
    )
    return tl.where(valid, key, 0)


@triton.jit(do_not_specialize=["N"])
def _gpu_tile(
    X,
    P,
    V,
    I,
    N,
    XS,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
    K: tl.constexpr,
    FINAL: tl.constexpr,
    USE_TLE: tl.constexpr,
    FAST_PREFIX: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    col = group * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(X + row * XS + col, col < N, other=0)
    key = _pack_key(val, col, col < N)
    if FAST_PREFIX:
        key = _key_topk_prefix(key, KEEP)
    else:
        key = _key_topk(key, KEEP, USE_TLE)
    out = tl.arange(0, KEEP)
    if FINAL:
        out_valid = out < K
        ids = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
        ordered_bits = (key >> 32).to(tl.uint32)
        values = _decode_values_from_ordered(X + row * XS, ordered_bits, ids, out_valid)
        tl.store(V + row * K + out, values, out_valid)
        tl.store(I + row * K + out, ids, out_valid)
    else:
        tl.store(P + (row * GROUPS + group) * KEEP + out, key)


@triton.jit
def _gpu_merge(
    X,
    P,
    O,
    V,
    I,
    XS,
    GROUPS: tl.constexpr,
    NEXT_GROUPS: tl.constexpr,
    IN_KEEP: tl.constexpr,
    KEEP: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WAYS: tl.constexpr,
    FINAL: tl.constexpr,
    FAST_PREFIX: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    sg = group * WAYS + lane // IN_KEEP
    key = tl.load(
        P + (row * GROUPS + sg) * IN_KEEP + lane % IN_KEEP,
        (sg < GROUPS) & (lane < WAYS * IN_KEEP),
        other=0,
    )
    if FAST_PREFIX:
        key = _key_topk_prefix(key, KEEP)
    else:
        key = _key_topk(key, KEEP, False)
    out = tl.arange(0, KEEP)
    if FINAL:
        ids = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
        values = tl.load(X + row * XS + ids, out < K, other=0)
        tl.store(V + row * K + out, values, out < K)
        tl.store(I + row * K + out, ids, out < K)
    else:
        tl.store(O + (row * NEXT_GROUPS + group) * KEEP + out, key)


def _gpu_topk(x, k, values, indices, use_tle):
    global tle
    if use_tle:
        tle = _load_tle()
    rows, n = x.shape
    padded = triton.next_power_of_2(k)
    if use_tle and padded >= 2048:
        with torch.cuda.device(x.device):
            return _gpu_topk_batched(x, k, values, indices)
    tile = 256 if use_tle else 2048
    # Small grids leave the GPU idle during a wide local sort. More short runs
    # expose parallelism; rank merging then distributes the long sorted output.
    if (
        padded >= 512
        and rows * triton.cdiv(n, 2048)
        < torch.cuda.get_device_properties(x.device).multi_processor_count
    ):
        tile = 256
    block = min(tile, triton.next_power_of_2(n))
    # A whole-row tile removes the merge tree when a small output fits the
    # bounded sort network. Wider tiles are limited by the available row work.
    fast_prefix = (
        use_tle
        and 1 < padded < 512
        and 256 < n <= 8192
        and (
            n <= 4096
            or rows
            <= 4 * torch.cuda.get_device_properties(x.device).multi_processor_count
        )
    )
    if fast_prefix:
        block = triton.next_power_of_2(n)
    keep = min(padded, block)
    groups = triton.cdiv(n, block)
    opts = _launch_options(num_warps=8 if fast_prefix and block >= 4096 else 4)
    keys = (
        values
        if fast_prefix
        else torch.empty((rows, groups, keep), dtype=torch.uint64, device=x.device)
    )
    _gpu_tile[(rows, groups)](
        x,
        keys,
        values,
        indices,
        n,
        x.stride(0),
        groups,
        block,
        keep,
        k,
        groups == 1,
        use_tle,
        fast_prefix,
        **opts,
    )
    span = block
    while groups > 1:
        if use_tle or padded > 512 or (block == 256 and padded >= 512):
            ng = triton.cdiv(groups, 2)
            nk = min(padded, 2 * keep)
            out = (
                keys
                if ng == 1
                else torch.empty((rows, ng, nk), dtype=torch.uint64, device=x.device)
            )
            _gpu_rank_merge[(rows, groups, triton.cdiv(keep, 128))](
                x,
                keys,
                out,
                values,
                indices,
                n,
                x.stride(0),
                groups,
                ng,
                keep,
                nk,
                span,
                k,
                128,
                2,
                ng == 1,
                True,
                **opts,
            )
            groups, keep, span, keys = ng, nk, 2 * span, out
            continue
        ways = max(2, min(16, 8192 // keep))
        ways = min(ways, triton.next_power_of_2(groups))
        ng = triton.cdiv(groups, ways)
        nk = min(padded, ways * keep)
        out = (
            keys
            if ng == 1
            else torch.empty((rows, ng, nk), dtype=torch.uint64, device=x.device)
        )
        _gpu_merge[(rows, ng)](
            x,
            keys,
            out,
            values,
            indices,
            x.stride(0),
            groups,
            ng,
            keep,
            nk,
            k,
            ways * keep,
            ways,
            ng == 1,
            False,
            **opts,
        )
        groups, keep, keys = ng, nk, out
    return values, indices


def _gpu_topk_whole_row(x, k, values, indices):
    global tle
    tle = _load_tle()
    rows, n = x.shape
    block = triton.next_power_of_2(n)
    keep = triton.next_power_of_2(k)
    _gpu_tile[(rows, 1)](
        x,
        values,
        values,
        indices,
        n,
        x.stride(0),
        1,
        block,
        keep,
        k,
        True,
        True,
        True,
        **_launch_options(num_warps=8),
    )
    return values, indices


def _gpu_topk_many(x, k, values, indices):
    with torch.cuda.device(x.device):
        return _gpu_topk_many_batched(x, k, values, indices)


def _gpu_topk_many_batched(x, k, values, indices):
    # A bounded local prefix and a multiway merge reduce launch depth for
    # medium-length rows with a small output. Each retained key is exact.
    global tle
    tle = _load_tle()
    rows, n = x.shape
    padded = triton.next_power_of_2(k)
    block = min(2048, triton.next_power_of_2(n))
    if (
        padded >= 512
        and rows * triton.cdiv(n, 2048)
        < torch.cuda.get_device_properties(x.device).multi_processor_count
    ):
        block = min(block, 256)
    keep = min(padded, block)
    groups = triton.cdiv(n, block)
    opts = _launch_options(num_warps=4)
    keys = (
        values
        if groups == 1
        else torch.empty((rows, groups, keep), dtype=torch.uint64, device=x.device)
    )
    tensors = [keys]
    args = (
        x,
        keys,
        values,
        indices,
        n,
        x.stride(0),
        groups,
        block,
        keep,
        k,
        groups == 1,
        True,
        True,
    )
    tasks = [(_gpu_tile, (rows, groups), args, opts)]
    span = block
    while groups > 1:
        ways = min(4, triton.next_power_of_2(groups))
        ng = triton.cdiv(groups, ways)
        nk = min(padded, ways * keep)
        out = (
            keys
            if ng == 1
            else torch.empty((rows, ng, nk), dtype=torch.uint64, device=x.device)
        )
        tensors.append(out)
        args = (
            x,
            keys,
            out,
            values,
            indices,
            n,
            x.stride(0),
            groups,
            ng,
            keep,
            nk,
            span,
            k,
            128,
            ways,
            ng == 1,
            False,
        )
        tasks.append(
            (_gpu_rank_merge, (rows, groups, triton.cdiv(keep, 128)), args, opts)
        )
        groups, keep, span, keys = ng, nk, span * ways, out
    key = (torch.cuda.current_device(), rows, n, k, x.stride(0), block)
    _launch_batch(_batch(key, tasks), x.device)
    return values, indices


@triton.jit
def _rank_in_run(P, key, valid, length, BLOCK: tl.constexpr):
    lo = tl.full([BLOCK], 0, tl.int32)
    hi = tl.full([BLOCK], length, tl.int32)
    bound, steps = length, 0
    while bound > 0:
        steps += 1
        bound = bound >> 1
    for _ in range(steps):
        mid = (lo + hi) // 2
        active = valid & (lo < hi)
        other = tl.load(P + mid, active, other=0)
        before = other > key
        lo = tl.where(active & before, mid + 1, lo)
        hi = tl.where(active & ~before, mid, hi)
    return lo


@triton.jit
def _merge_rank(
    X,
    P,
    O,
    V,
    I,
    n,
    XS,
    GROUPS: tl.constexpr,
    NEXT_GROUPS: tl.constexpr,
    IN_KEEP: tl.constexpr,
    KEEP: tl.constexpr,
    SPAN: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WAYS: tl.constexpr,
    FINAL: tl.constexpr,
    PAIRWISE: tl.constexpr,
):
    row, group, chunk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lane = chunk * BLOCK + tl.arange(0, BLOCK)
    length = tl.minimum(IN_KEEP, tl.maximum(0, n - group * SPAN))
    if chunk * BLOCK < length:
        valid = lane < length
        key = tl.load(P + (row * GROUPS + group) * IN_KEEP + lane, valid, other=0)
        rank = lane
        if PAIRWISE:
            mate = group ^ 1
            mate_length = tl.minimum(IN_KEEP, tl.maximum(0, n - mate * SPAN))
            mate_ptr = P + (row * GROUPS + mate) * IN_KEEP
            rank += _rank_in_run(mate_ptr, key, valid, mate_length, BLOCK)
        else:
            for w in range(WAYS):
                mate = (group // WAYS) * WAYS + w
                if mate != group:
                    mate_length = tl.minimum(IN_KEEP, tl.maximum(0, n - mate * SPAN))
                    mate_ptr = P + (row * GROUPS + mate) * IN_KEEP
                    rank += _rank_in_run(mate_ptr, key, valid, mate_length, BLOCK)
        if FINAL:
            out_valid = valid & (rank < K)
            ids = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
            ordered_bits = (key >> 32).to(tl.uint32)
            value = _decode_values_from_ordered(
                X + row * XS, ordered_bits, ids, out_valid
            )
            tl.store(V + row * K + rank, value, out_valid)
            tl.store(I + row * K + rank, ids, out_valid)
        else:
            tl.store(
                O + (row * NEXT_GROUPS + group // WAYS) * KEEP + rank,
                key,
                valid & (rank < KEEP),
            )


@triton.jit(do_not_specialize=["N"])
def _gpu_rank_merge(
    X,
    P,
    O,
    V,
    I,
    N,
    XS,
    GROUPS: tl.constexpr,
    NEXT_GROUPS: tl.constexpr,
    IN_KEEP: tl.constexpr,
    KEEP: tl.constexpr,
    SPAN: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WAYS: tl.constexpr,
    FINAL: tl.constexpr,
    PAIRWISE: tl.constexpr,
):
    _merge_rank(
        X,
        P,
        O,
        V,
        I,
        N,
        XS,
        GROUPS,
        NEXT_GROUPS,
        IN_KEEP,
        KEEP,
        SPAN,
        K,
        BLOCK,
        WAYS,
        FINAL,
        PAIRWISE,
    )


@triton.jit
def _ordered_score(value):
    bits = value.to(tl.uint32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    return tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0xFFFFFFFF, ordered)


@triton.jit(do_not_specialize=["N"])
def _radix_hist(
    X,
    H,
    S,
    N,
    XS,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    PASS: tl.constexpr,
    SHIFT: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    run = True
    if PASS >= 2:
        run = tl.load(S + row * 12 + 8) > CAPACITY
    if run:
        lane = group * BLOCK + tl.arange(0, BLOCK)
        val = tl.load(X + row * XS + lane, lane < N, other=0)
        score = _ordered_score(val)
        valid = lane < N
        if PASS > 0:
            prefix = tl.load(S + row * 12 + 2 * (PASS - 1))
            valid = valid & ((score >> (SHIFT + 8)) == prefix)
        bucket = ((score >> SHIFT) & 255).to(tl.int32)
        hist = tl.histogram(bucket, 256, mask=valid)
        tl.store(H + (row * GROUPS + group) * 256 + tl.arange(0, 256), hist)


@triton.jit
def _radix_choose(
    H,
    S,
    C,
    GROUPS: tl.constexpr,
    PAD_GROUPS: tl.constexpr,
    K: tl.constexpr,
    PASS: tl.constexpr,
    USE_TLE: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    run = True
    if PASS >= 2:
        run = tl.load(S + row * 12 + 8) > CAPACITY
    if run:
        group = tl.arange(0, PAD_GROUPS)
        bucket = tl.arange(0, 256)
        counts = tl.load(
            H + (row * GROUPS + group[:, None]) * 256 + bucket[None, :],
            group[:, None] < GROUPS,
            other=0,
        )
        if USE_TLE:
            # Split the bucket dimension before reducing across input tiles.
            # This bounds each live reduction tile to half the full histogram.
            lower = tle.extract_tile(counts, [0, 0], [PAD_GROUPS, 128])
            upper = tle.extract_tile(counts, [0, 1], [PAD_GROUPS, 128])
            hist = tl.reshape(
                tl.trans(tl.join(tl.sum(lower, 0), tl.sum(upper, 0))), [256]
            )
        else:
            hist = tl.sum(counts, 0)
        cumulative = tl.cumsum(hist, 0)
        if PASS == 0:
            remaining, prefix = K, tl.full((), 0, tl.uint32)
        else:
            prefix = tl.load(S + row * 12 + 2 * (PASS - 1))
            remaining = tl.load(S + row * 12 + 2 * (PASS - 1) + 1).to(tl.int32)
        cutoff = tl.sum(hist, 0) - remaining
        chosen = tl.min(tl.where(cumulative > cutoff, bucket, 256), 0)
        per_group_greater = tl.sum(tl.where(bucket[None, :] > chosen, counts, 0), 1)
        per_group_equal = tl.sum(tl.where(bucket[None, :] == chosen, counts, 0), 1)
        greater = tl.sum(per_group_greater, 0)
        next_remaining = remaining - greater
        if PASS > 0:
            previous = tl.load(C + (row * GROUPS + group) * 2, group < GROUPS, other=0)
            per_group_greater += previous
        tl.store(C + (row * GROUPS + group) * 2, per_group_greater, group < GROUPS)
        tl.store(C + (row * GROUPS + group) * 2 + 1, per_group_equal, group < GROUPS)
        tl.store(S + row * 12 + 2 * PASS, (prefix << 8) | chosen.to(tl.uint32))
        tl.store(S + row * 12 + 2 * PASS + 1, next_remaining)
        if PASS == 1:
            selected_count = K + tl.sum(per_group_equal, 0) - next_remaining
            tl.store(S + row * 12 + 8, selected_count)
            tl.store(S + row * 12 + 10, 0)
        if PASS == 3:
            tl.store(S + row * 12 + 8, K)
            tl.store(S + row * 12 + 10, 1)


@triton.jit(do_not_specialize=["N"])
def _radix_hist_choose(
    X,
    H,
    S,
    C,
    O,
    Counter,
    N,
    XS,
    GROUPS: tl.constexpr,
    PAD_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    PASS: tl.constexpr,
    SHIFT: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    run = True
    if PASS >= 2:
        run = tl.load(S + row * 12 + 8) > CAPACITY
    if run:
        lane = group * BLOCK + tl.arange(0, BLOCK)
        val = tl.load(X + row * XS + lane, lane < N, other=0)
        score = _ordered_score(val)
        valid = lane < N
        if PASS > 0:
            prefix = tl.load(S + row * 12 + 2 * (PASS - 1))
            valid = valid & ((score >> (SHIFT + 8)) == prefix)
        bucket = ((score >> SHIFT) & 255).to(tl.int32)
        hist = tl.histogram(bucket, 256, mask=valid)
        tl.store(H + (row * GROUPS + group) * 256 + tl.arange(0, 256), hist)
        # Each producer publishes its histogram before a GPU-scoped arrival.
        # The last producer reduces the completed row without a grid barrier.
        tl.debug_barrier()
        old = tl.atomic_add(Counter + row * 2 + PASS, 1, sem="acq_rel", scope="gpu")
        if old == GROUPS - 1:
            tl.debug_barrier()
            _radix_choose(H, S, C, GROUPS, PAD_GROUPS, K, PASS, True, CAPACITY)
            if PASS == 1:
                tl.debug_barrier()
                count = tl.load(S + row * 12 + 8)
                if count > CAPACITY:
                    # Rare overflow: one workgroup refines the remaining two
                    # digits exactly, then reconstructs per-group counts.
                    prefix = tl.load(S + row * 12 + 2)
                    remaining = tl.load(S + row * 12 + 3).to(tl.int32)
                    prefix, remaining, _ = _radix_row_digit(
                        X, row, prefix, remaining, N, XS, GROUPS, BLOCK, 2
                    )
                    prefix, remaining, _ = _radix_row_digit(
                        X, row, prefix, remaining, N, XS, GROUPS, BLOCK, 3
                    )
                    tl.store(S + row * 12 + 6, prefix)
                    tl.store(S + row * 12 + 7, remaining)
                    tl.store(S + row * 12 + 8, K)
                    tl.store(S + row * 12 + 10, 1)
                    for g in range(GROUPS):
                        col = g * BLOCK + tl.arange(0, BLOCK)
                        value = tl.load(X + row * XS + col, col < N, other=0)
                        score = _ordered_score(value)
                        valid = col < N
                        greater = tl.sum((valid & (score > prefix)).to(tl.int32), 0)
                        equal = tl.sum((valid & (score == prefix)).to(tl.int32), 0)
                        tl.store(C + (row * GROUPS + g) * 2, greater)
                        tl.store(C + (row * GROUPS + g) * 2 + 1, equal)
                tl.debug_barrier()
                _radix_offsets(C, O, GROUPS, PAD_GROUPS)


@triton.jit
def _radix_offsets(
    C,
    O,
    GROUPS: tl.constexpr,
    PAD_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.arange(0, PAD_GROUPS)
    greater = tl.load(C + (row * GROUPS + group) * 2, group < GROUPS, other=0)
    equal = tl.load(C + (row * GROUPS + group) * 2 + 1, group < GROUPS, other=0)
    pg = tl.cumsum(greater, 0) - greater
    pe = tl.cumsum(equal, 0) - equal
    tl.store(O + (row * GROUPS + group) * 2, pg, group < GROUPS)
    tl.store(O + (row * GROUPS + group) * 2 + 1, pe, group < GROUPS)


@triton.jit(do_not_specialize=["N"])
def _radix_compact(
    X,
    S,
    O,
    Selected,
    N,
    XS,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    lane = group * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(X + row * XS + lane, lane < N, other=0)
    score = _ordered_score(val)
    exact = tl.load(S + row * 12 + 10) != 0
    if exact:
        threshold = tl.load(S + row * 12 + 6)
        ties = tl.load(S + row * 12 + 7).to(tl.int32)
    else:
        threshold = tl.load(S + row * 12 + 2)
        score = score >> 16
        ties = N
    pg = tl.load(O + (row * GROUPS + group) * 2)
    pe = tl.load(O + (row * GROUPS + group) * 2 + 1)
    equal = (lane < N) & (score == threshold)
    eq_rank = tl.cumsum(equal.to(tl.int32), 0)
    keep_mask = (lane < N) & ((score > threshold) | (equal & (pe + eq_rank <= ties)))
    pos = pg + tl.minimum(pe, ties) + tl.cumsum(keep_mask.to(tl.int32), 0) - 1
    key = _pack_key(val, lane, lane < N)
    tl.store(Selected + row * CAPACITY + pos, key, keep_mask)


@triton.jit
def _sort_selected(
    Selected, P, S, CAPACITY: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr
):
    row, group = tl.program_id(0), tl.program_id(1)
    lane = group * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(S + row * 12 + 8)
    key = tl.load(Selected + row * CAPACITY + lane, lane < count, other=0)
    key = tl.sort(key, descending=True)
    tl.store(P + (row * GROUPS + group) * BLOCK + tl.arange(0, BLOCK), key)


@triton.jit
def _radix_rank_merge(
    X,
    P,
    O,
    V,
    I,
    S,
    XS,
    GROUPS: tl.constexpr,
    NEXT_GROUPS: tl.constexpr,
    IN_KEEP: tl.constexpr,
    KEEP: tl.constexpr,
    SPAN: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WAYS: tl.constexpr,
    FINAL: tl.constexpr,
    PAIRWISE: tl.constexpr,
):
    n = tl.load(S + tl.program_id(0) * 12 + 8).to(tl.int32)
    _merge_rank(
        X,
        P,
        O,
        V,
        I,
        n,
        XS,
        GROUPS,
        NEXT_GROUPS,
        IN_KEEP,
        KEEP,
        SPAN,
        K,
        BLOCK,
        WAYS,
        FINAL,
        PAIRWISE,
    )


@triton.jit
def _radix_row_digit(
    X,
    row,
    prefix,
    remaining,
    N,
    XS,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    PASS: tl.constexpr,
):
    bucket = tl.arange(0, 256)
    hist = tl.zeros([256], tl.int32)
    for group in range(GROUPS):
        col = group * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + row * XS + col, col < N, other=0)
        score = _ordered_score(value)
        valid = col < N
        if PASS > 0:
            valid = valid & ((score >> (32 - 8 * PASS)) == prefix)
        digit = ((score >> (24 - 8 * PASS)) & 255).to(tl.int32)
        hist += tl.histogram(digit, 256, mask=valid)
    lower = tle.extract_tile(hist, [0], [128])
    upper = tle.extract_tile(hist, [1], [128])
    low_cumulative = tl.cumsum(lower, 0)
    high_cumulative = tl.cumsum(upper, 0) + tl.sum(lower, 0)
    cutoff = tl.sum(hist, 0) - remaining
    half = tl.arange(0, 128)
    low_choice = tl.min(tl.where(low_cumulative > cutoff, half, 256), 0)
    high_choice = tl.min(tl.where(high_cumulative > cutoff, half + 128, 256), 0)
    chosen = tl.minimum(low_choice, high_choice)
    greater = tl.sum(tl.where(bucket > chosen, hist, 0), 0)
    equal = tl.sum(tl.where(bucket == chosen, hist, 0), 0)
    return (prefix << 8) | chosen.to(tl.uint32), remaining - greater, equal


@triton.jit
def _radix_row_threshold(
    X,
    S,
    row,
    N,
    XS,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    prefix = tl.full((), 0, tl.uint32)
    remaining = tl.full((), K, tl.int32)
    prefix, remaining, equal = _radix_row_digit(
        X, row, prefix, remaining, N, XS, GROUPS, BLOCK, 0
    )
    prefix, remaining, equal = _radix_row_digit(
        X, row, prefix, remaining, N, XS, GROUPS, BLOCK, 1
    )
    selected_count = K + equal - remaining
    exact = selected_count > CAPACITY
    threshold = prefix
    if exact:
        threshold, remaining, equal = _radix_row_digit(
            X, row, threshold, remaining, N, XS, GROUPS, BLOCK, 2
        )
        threshold, remaining, equal = _radix_row_digit(
            X, row, threshold, remaining, N, XS, GROUPS, BLOCK, 3
        )
        tl.store(S + row * 12 + 6, threshold)
        tl.store(S + row * 12 + 7, remaining)
        tl.store(S + row * 12 + 8, K)
        tl.store(S + row * 12 + 10, 1)
    else:
        tl.store(S + row * 12 + 2, threshold)
        tl.store(S + row * 12 + 8, selected_count)
        tl.store(S + row * 12 + 10, 0)
    return threshold, remaining, exact, selected_count


@triton.jit(do_not_specialize=["N"])
def _radix_row_select(
    X,
    S,
    C,
    N,
    XS,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    threshold, _, exact, _ = _radix_row_threshold(
        X, S, row, N, XS, GROUPS, BLOCK, K, CAPACITY
    )
    for group in range(GROUPS):
        col = group * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + row * XS + col, col < N, other=0)
        score = _ordered_score(value)
        if not exact:
            score = score >> 16
        valid = col < N
        greater = tl.sum((valid & (score > threshold)).to(tl.int32), 0)
        equal = tl.sum((valid & (score == threshold)).to(tl.int32), 0)
        tl.store(C + (row * GROUPS + group) * 2, greater)
        tl.store(C + (row * GROUPS + group) * 2 + 1, equal)


@triton.jit(do_not_specialize=["N"])
def _radix_row_select_compact(
    X,
    S,
    Selected,
    N,
    XS,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    threshold, remaining, exact, _ = _radix_row_threshold(
        X, S, row, N, XS, GROUPS, BLOCK, K, CAPACITY
    )
    prior_greater = tl.full((), 0, tl.int32)
    prior_equal = tl.full((), 0, tl.int32)
    prior_selected = tl.full((), 0, tl.int32)
    for group in range(GROUPS):
        col = group * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + row * XS + col, col < N, other=0)
        score = _ordered_score(value)
        valid = col < N
        key = _pack_key(value, col, valid)
        if exact:
            greater = valid & (score > threshold)
            equal_mask = valid & (score == threshold)
            equal_rank = tl.cumsum(equal_mask.to(tl.int32), 0)
            selected_exact = greater | (
                equal_mask & (prior_equal + equal_rank <= remaining)
            )
            position_exact = (
                prior_greater
                + tl.minimum(prior_equal, remaining)
                + tl.cumsum(selected_exact.to(tl.int32), 0)
                - 1
            )
            tl.store(Selected + row * CAPACITY + position_exact, key, selected_exact)
            prior_greater += tl.sum(greater.to(tl.int32), 0)
            prior_equal += tl.sum(equal_mask.to(tl.int32), 0)
        else:
            selected_fast = valid & ((score >> 16) >= threshold)
            position_fast = (
                prior_selected + tl.cumsum(selected_fast.to(tl.int32), 0) - 1
            )
            tl.store(Selected + row * CAPACITY + position_fast, key, selected_fast)
            prior_selected += tl.sum(selected_fast.to(tl.int32), 0)


@triton.jit(do_not_specialize=["N"])
def _radix_row_select_finish(
    X,
    S,
    Selected,
    V,
    I,
    N,
    XS,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    CAPACITY: tl.constexpr,
    FINISH_BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
):
    row = tl.program_id(0)
    threshold, remaining, exact, selected_count = _radix_row_threshold(
        X, S, row, N, XS, GROUPS, BLOCK, K, CAPACITY
    )
    prior_greater = tl.full((), 0, tl.int32)
    prior_equal = tl.full((), 0, tl.int32)
    ties = remaining if exact else N
    for group in range(GROUPS):
        col = group * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + row * XS + col, col < N, other=0)
        score = _ordered_score(value)
        if not exact:
            score = score >> 16
        valid = col < N
        greater = valid & (score > threshold)
        equal_mask = valid & (score == threshold)
        equal_rank = tl.cumsum(equal_mask.to(tl.int32), 0)
        keep_mask = greater | (equal_mask & (prior_equal + equal_rank <= ties))
        position = (
            prior_greater
            + tl.minimum(prior_equal, ties)
            + tl.cumsum(keep_mask.to(tl.int32), 0)
            - 1
        )
        key = _pack_key(value, col, valid)
        tl.store(Selected + row * CAPACITY + position, key, keep_mask)
        prior_greater += tl.sum(greater.to(tl.int32), 0)
        prior_equal += tl.sum(equal_mask.to(tl.int32), 0)

    # One workgroup owns the row, so the barrier completes compact writes
    # before the same workgroup reads its scratch for the final ordering.
    tl.debug_barrier()
    count = tl.where(exact, K, selected_count)
    lane = tl.arange(0, FINISH_BLOCK)
    key = tl.load(Selected + row * CAPACITY + lane, lane < count, other=0)
    if KEEP >= 1024:
        key = tl.topk(key, KEEP)
    else:
        key = _key_topk(key, KEEP, True)
    out = tl.arange(0, KEEP)
    ids = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
    value = tl.load(X + row * XS + ids, out < K, other=0)
    tl.store(V + row * K + out, value, out < K)
    tl.store(I + row * K + out, ids, out < K)


@triton.jit
def _radix_finish_rank(
    X,
    Selected,
    S,
    V,
    I,
    XS,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
):
    row, item = tl.program_id(0), tl.program_id(1)
    count = tl.load(S + row * 12 + 8).to(tl.int32)
    if item < count:
        key = tl.load(Selected + row * CAPACITY + item)
        lane = tl.arange(0, BLOCK)
        other = tl.load(Selected + row * CAPACITY + lane, lane < count, other=0)
        rank = tl.sum((other > key).to(tl.int32), 0)
        if rank < K:
            index = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
            value = tl.load(X + row * XS + index)
            tl.store(V + row * K + rank, value)
            tl.store(I + row * K + rank, index)


def _gpu_radix_topk(x, k, values, indices, use_tle):
    global tle
    if use_tle:
        tle = _load_tle()
    rows, n = x.shape
    block = 8192
    groups = triton.cdiv(n, block)
    padded = triton.next_power_of_2(k)
    if use_tle and (
        (1024 < padded <= 4096 and 4 <= groups <= 16)
        or (32 <= padded <= 1024 and 8 <= groups <= 16)
    ):
        with torch.cuda.device(x.device):
            return _gpu_radix_topk_batched(x, k, values, indices)
    if use_tle and groups > 16:
        with torch.cuda.device(x.device):
            return _gpu_radix_general_batched(x, k, values, indices)
    # Two radix digits usually isolate a short boundary bucket. The exact
    # remaining digits run on-device whenever this bounded shortlist overflows.
    capacity = k + max(32, triton.cdiv(k, 16))
    state = torch.empty((rows, 12), dtype=torch.uint32, device=x.device)
    counts = torch.empty((rows, groups, 2), dtype=torch.int32, device=x.device)
    offsets = torch.empty_like(counts)
    selected = torch.empty((rows, capacity), dtype=torch.uint64, device=x.device)
    opts = _launch_options(num_warps=8)
    cores = torch.cuda.get_device_properties(x.device).multi_processor_count
    fused_hist = use_tle and 8 <= groups <= 16
    fused_row = use_tle and groups < 8 and rows <= cores // 4
    # Fuse compacting only when a row fits a small bounded number of tiles.
    compact_row = fused_row and groups <= 4
    finish_block = triton.next_power_of_2(capacity)
    # A bounded final network fits in the row owner; wider outputs use
    # parallel ranking instead of a large per-row sorting network.
    if compact_row and finish_block <= 2048:
        fused_opts = opts if finish_block <= 512 else _launch_options(num_warps=16)
        _radix_row_select_finish[(rows,)](
            x,
            state,
            selected,
            values,
            indices,
            n,
            x.stride(0),
            groups,
            block,
            k,
            capacity,
            finish_block,
            triton.next_power_of_2(k),
            **fused_opts,
        )
        return values, indices
    if compact_row:
        _radix_row_select_compact[(rows,)](
            x, state, selected, n, x.stride(0), groups, block, k, capacity, **opts
        )
    elif fused_row:
        _radix_row_select[(rows,)](
            x, state, counts, n, x.stride(0), groups, block, k, capacity, **opts
        )
    else:
        hist = torch.empty((rows, groups, 256), dtype=torch.int32, device=x.device)
        if fused_hist:
            # The histogram kernels count arrivals on the device; start from a
            # zeroed buffer. A fill op costs less host time than a Triton launch.
            counters = torch.zeros((rows, 2), dtype=torch.int32, device=x.device)
            for digit in range(2):
                _radix_hist_choose[(rows, groups)](
                    x,
                    hist,
                    state,
                    counts,
                    offsets,
                    counters,
                    n,
                    x.stride(0),
                    groups,
                    triton.next_power_of_2(groups),
                    block,
                    k,
                    digit,
                    24 - 8 * digit,
                    capacity,
                    **opts,
                )
        else:
            for digit in range(4):
                _radix_hist[(rows, groups)](
                    x,
                    hist,
                    state,
                    n,
                    x.stride(0),
                    groups,
                    block,
                    digit,
                    24 - 8 * digit,
                    capacity,
                    **opts,
                )
                _radix_choose[(rows,)](
                    hist,
                    state,
                    counts,
                    groups,
                    triton.next_power_of_2(groups),
                    k,
                    digit,
                    use_tle,
                    capacity,
                    **opts,
                )
    if not compact_row:
        if not fused_hist:
            _radix_offsets[(rows,)](
                counts, offsets, groups, triton.next_power_of_2(groups), **opts
            )
        _radix_compact[(rows, groups)](
            x, state, offsets, selected, n, x.stride(0), groups, block, capacity, **opts
        )
    if compact_row and finish_block <= 4096:
        _radix_finish_rank[(rows, capacity)](
            x,
            selected,
            state,
            values,
            indices,
            x.stride(0),
            capacity,
            finish_block,
            k,
            **_launch_options(num_warps=4),
        )
        return values, indices
    keep, span = 256, 256
    groups = triton.cdiv(capacity, keep)
    keys = torch.empty((rows, groups, keep), dtype=torch.uint64, device=x.device)
    _sort_selected[(rows, groups)](
        selected, keys, state, capacity, groups, keep, **_launch_options(num_warps=4)
    )
    if groups == 1:
        _emit_keys[(rows,)](
            x,
            keys,
            values,
            indices,
            x.stride(0),
            k,
            keep,
            **_launch_options(num_warps=4),
        )
    while groups > 1:
        ways = min(4, triton.next_power_of_2(groups)) if use_tle else 2
        ng = triton.cdiv(groups, ways)
        nk = min(triton.next_power_of_2(k), ways * keep)
        out = (
            keys
            if ng == 1
            else torch.empty((rows, ng, nk), dtype=torch.uint64, device=x.device)
        )
        _radix_rank_merge[(rows, groups, triton.cdiv(keep, 128))](
            x,
            keys,
            out,
            values,
            indices,
            state,
            x.stride(0),
            groups,
            ng,
            keep,
            nk,
            span,
            k,
            128,
            ways,
            ng == 1,
            not use_tle,
            **_launch_options(num_warps=4),
        )
        groups, keep, span, keys = ng, nk, span * ways, out
    return values, indices


@triton.jit
def _emit_keys(X, P, V, Indices, XS, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    key = tl.load(P + row * BLOCK + lane)
    ids = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
    value = tl.load(X + row * XS + ids, lane < K, other=0)
    tl.store(V + row * K + lane, value, lane < K)
    tl.store(Indices + row * K + lane, ids, lane < K)


@triton.jit(do_not_specialize=["N"])
def _gpu_cluster_tile(
    X,
    P,
    Q,
    Counter,
    N,
    XS,
    GROUPS: tl.constexpr,
    CLUSTERS: tl.constexpr,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
    WAYS: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    cluster = group // WAYS
    col = group * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + row * XS + col, col < N, other=0)
    key = _pack_key(value, col, col < N)
    key = _key_topk_prefix(key, KEEP)
    out = tl.arange(0, KEEP)
    tl.store(P + (row * GROUPS + group) * KEEP + out, key)
    # Every producer publishes its complete run before incrementing the GPU
    # counter. The last arrival acquires all earlier publications; nobody spins.
    tl.debug_barrier()
    old = tl.atomic_add(
        Counter + row * CLUSTERS + cluster, 1, sem="acq_rel", scope="gpu"
    )
    expected = tl.minimum(WAYS, GROUPS - cluster * WAYS)
    if old == expected - 1:
        tl.debug_barrier()
        lane = tl.arange(0, WAYS * KEEP)
        source_group = cluster * WAYS + lane // KEEP
        keys = tl.load(
            P + (row * GROUPS + source_group) * KEEP + lane % KEEP,
            source_group < GROUPS,
            other=0,
        )
        merged = _key_topk_prefix(keys, KEEP)
        tl.store(Q + (row * CLUSTERS + cluster) * KEEP + out, merged)


def _gpu_topk_cluster(x, k, values, indices):
    global tle
    tle = _load_tle()
    rows, n = x.shape
    block = 2048
    keep = triton.next_power_of_2(k)
    # Bound the local merge network as K grows.
    ways = min(16, max(4, 1024 // keep))
    groups = triton.cdiv(n, block)
    clusters = triton.cdiv(groups, ways)
    partial = torch.empty((rows, groups, keep), dtype=torch.uint64, device=x.device)
    merged = torch.empty((rows, clusters, keep), dtype=torch.uint64, device=x.device)
    counters = torch.zeros((rows, clusters), dtype=torch.int32, device=x.device)
    opts = _launch_options(num_warps=4)
    _gpu_cluster_tile[(rows, groups)](
        x,
        partial,
        merged,
        counters,
        n,
        x.stride(0),
        groups,
        clusters,
        block,
        keep,
        ways,
        **opts,
    )
    if clusters == 1:
        _emit_keys[(rows,)](x, merged, values, indices, x.stride(0), k, keep, **opts)
    else:
        final_ways = triton.next_power_of_2(clusters)
        _gpu_merge[(rows, 1)](
            x,
            merged,
            merged,
            values,
            indices,
            x.stride(0),
            clusters,
            1,
            keep,
            keep,
            k,
            final_ways * keep,
            final_ways,
            True,
            True,
            **opts,
        )
    return values, indices


_BATCH_PLANS = OrderedDict()
_BATCH_PLANS_LOCK = threading.RLock()


def _batch(key, tasks):
    """Launch commands for (kernel, grid, args, options) tasks, in task order.

    The plan caches compiled descriptors and argument layouts only. Every call
    binds its own pointers, so no input, output or scratch tensor is retained.
    """
    # Kernels specialize on 16-byte pointer alignment.
    alignment = tuple(
        int(a.data_ptr()) % 16
        for _, _, args, _ in tasks
        for a in args
        if isinstance(a, torch.Tensor)
    )
    key = (*key, alignment)
    with _BATCH_PLANS_LOCK:
        plan = _BATCH_PLANS.get(key)
        if plan is None:
            plan = tuple(
                _prepare_batch_kernel(fn, grid, args, opts)
                for fn, grid, args, opts in tasks
            )
            _BATCH_PLANS[key] = plan
            if len(_BATCH_PLANS) > 128:
                _BATCH_PLANS.popitem(last=False)
        else:
            _BATCH_PLANS.move_to_end(key)
    return [
        (*metadata, _pack_arguments(layout, args), compiled)
        for (metadata, layout, compiled), (_, _, args, _) in zip(plan, tasks)
    ]


def _gpu_topk_batched(x, k, values, indices):
    # Each invocation allocates its own scratch and binds its current
    # pointers to the cached compiled descriptors.
    rows, n = x.shape
    padded = triton.next_power_of_2(k)
    cores = torch.cuda.get_device_properties(x.device).multi_processor_count
    tile = 1024 if rows * triton.cdiv(n, 1024) >= cores // 2 else 512
    block = min(tile, triton.next_power_of_2(n))
    keep = min(padded, block)
    groups = triton.cdiv(n, block)
    opts = _launch_options(num_warps=4)
    keys = torch.empty((rows, groups, keep), dtype=torch.uint64, device=x.device)
    tensors = [keys]
    args = (
        x,
        keys,
        values,
        indices,
        n,
        x.stride(0),
        groups,
        block,
        keep,
        k,
        groups == 1,
        True,
        False,
    )
    tasks = [(_gpu_tile, (rows, groups), args, opts)]
    span = block
    while groups > 1:
        ways = min(8, triton.next_power_of_2(groups))
        next_groups = triton.cdiv(groups, ways)
        next_keep = min(padded, ways * keep)
        out = (
            keys
            if next_groups == 1
            else torch.empty(
                (rows, next_groups, next_keep), dtype=torch.uint64, device=x.device
            )
        )
        tensors.append(out)
        grid = (rows, groups, triton.cdiv(keep, 128))
        args = (
            x,
            keys,
            out,
            values,
            indices,
            n,
            x.stride(0),
            groups,
            next_groups,
            keep,
            next_keep,
            span,
            k,
            128,
            ways,
            next_groups == 1,
            ways == 2,
        )
        tasks.append((_gpu_rank_merge, grid, args, opts))
        groups, keep, span, keys = next_groups, next_keep, span * ways, out
    key = (torch.cuda.current_device(), rows, n, k, x.stride(0), block)
    _launch_batch(_batch(key, tasks), x.device)
    return values, indices


def _gpu_radix_topk_batched(x, k, values, indices):
    rows, n = x.shape
    block = 8192
    groups = triton.cdiv(n, block)
    capacity = k + max(32, triton.cdiv(k, 16))
    state = torch.empty((rows, 12), dtype=torch.uint32, device=x.device)
    counts = torch.empty((rows, groups, 2), dtype=torch.int32, device=x.device)
    offsets = torch.empty_like(counts)
    selected = torch.empty((rows, capacity), dtype=torch.uint64, device=x.device)
    hist = torch.empty((rows, groups, 256), dtype=torch.int32, device=x.device)
    counters = torch.empty((rows, 2), dtype=torch.int32, device=x.device)
    tile = min(1024, triton.next_power_of_2(capacity))
    final_groups = triton.cdiv(capacity, tile)
    keys = torch.empty((rows, final_groups, tile), dtype=torch.uint64, device=x.device)
    opts8 = _launch_options(num_warps=8)
    opts4 = _launch_options(num_warps=4)
    tasks = []
    for digit in range(2):
        args = (
            x,
            hist,
            state,
            counts,
            offsets,
            counters,
            n,
            x.stride(0),
            groups,
            triton.next_power_of_2(groups),
            block,
            k,
            digit,
            24 - 8 * digit,
            capacity,
        )
        tasks.append((_radix_hist_choose, (rows, groups), args, opts8))
    args = (x, state, offsets, selected, n, x.stride(0), groups, block, capacity)
    tasks.append((_radix_compact, (rows, groups), args, opts8))
    args = (selected, keys, state, capacity, final_groups, tile)
    tasks.append((_sort_selected, (rows, final_groups), args, opts4))
    ways = triton.next_power_of_2(final_groups)
    args = (
        x,
        keys,
        keys,
        values,
        indices,
        state,
        x.stride(0),
        final_groups,
        1,
        tile,
        triton.next_power_of_2(k),
        tile,
        k,
        128,
        ways,
        True,
        False,
    )
    grid = (rows, final_groups, triton.cdiv(tile, 128))
    tasks.append((_radix_rank_merge, grid, args, opts4))
    key = (torch.cuda.current_device(), rows, n, k, x.stride(0))
    # A zero function handle encodes a same-stream asynchronous memset.
    size = counters.numel() * counters.element_size()
    commands = [(0, size, 1, 1, 0, 0, [counters.data_ptr()]), *_batch(key, tasks)]
    _launch_batch(commands, x.device)
    return values, indices


def _gpu_radix_general_batched(x, k, values, indices):
    # Keep the same histogram, selection, compaction, and merge stages as the
    # generic radix path while submitting the dependent sequence together.
    rows, n = x.shape
    block = 8192
    input_groups = triton.cdiv(n, block)
    capacity = k + max(32, triton.cdiv(k, 16))
    state = torch.empty((rows, 12), dtype=torch.uint32, device=x.device)
    counts = torch.empty((rows, input_groups, 2), dtype=torch.int32, device=x.device)
    offsets = torch.empty_like(counts)
    selected = torch.empty((rows, capacity), dtype=torch.uint64, device=x.device)
    hist = torch.empty((rows, input_groups, 256), dtype=torch.int32, device=x.device)
    tensors = [state, counts, offsets, selected, hist]
    opts8 = _launch_options(num_warps=8)
    opts4 = _launch_options(num_warps=4)
    tasks = []
    for digit in range(4):
        args = (
            x,
            hist,
            state,
            n,
            x.stride(0),
            input_groups,
            block,
            digit,
            24 - 8 * digit,
            capacity,
        )
        tasks.append((_radix_hist, (rows, input_groups), args, opts8))
        args = (
            hist,
            state,
            counts,
            input_groups,
            triton.next_power_of_2(input_groups),
            k,
            digit,
            True,
            capacity,
        )
        tasks.append((_radix_choose, (rows,), args, opts8))
    args = (counts, offsets, input_groups, triton.next_power_of_2(input_groups))
    tasks.append((_radix_offsets, (rows,), args, opts8))
    args = (x, state, offsets, selected, n, x.stride(0), input_groups, block, capacity)
    tasks.append((_radix_compact, (rows, input_groups), args, opts8))
    keep = span = 256
    groups = triton.cdiv(capacity, keep)
    keys = torch.empty((rows, groups, keep), dtype=torch.uint64, device=x.device)
    tensors.append(keys)
    args = (selected, keys, state, capacity, groups, keep)
    tasks.append((_sort_selected, (rows, groups), args, opts4))
    if groups == 1:
        args = (x, keys, values, indices, x.stride(0), k, keep)
        tasks.append((_emit_keys, (rows,), args, opts4))
    while groups > 1:
        ways = min(4, triton.next_power_of_2(groups))
        ng = triton.cdiv(groups, ways)
        nk = min(triton.next_power_of_2(k), ways * keep)
        out = (
            keys
            if ng == 1
            else torch.empty((rows, ng, nk), dtype=torch.uint64, device=x.device)
        )
        tensors.append(out)
        args = (
            x,
            keys,
            out,
            values,
            indices,
            state,
            x.stride(0),
            groups,
            ng,
            keep,
            nk,
            span,
            k,
            128,
            ways,
            ng == 1,
            False,
        )
        tasks.append(
            (_radix_rank_merge, (rows, groups, triton.cdiv(keep, 128)), args, opts4)
        )
        groups, keep, span, keys = ng, nk, span * ways, out
    key = (torch.cuda.current_device(), rows, n, k, x.stride(0))
    _launch_batch(_batch(key, tasks), x.device)
    return values, indices


@triton.jit
def _ordered_desc_sort_key(value):
    return 0xFFFFFFFF ^ _ordered_score(value)


@triton.jit
def _max_combine(lhs, rhs):
    return tl.maximum(lhs, rhs)


@triton.jit(do_not_specialize=["num_cols"])
def _whole_row_sort_kernel(
    input_ptr,
    values_ptr,
    indices_ptr,
    num_cols,
    row_stride,
    K_VAL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    valid = col < num_cols
    input_row_ptr = input_ptr + row.to(tl.int64) * row_stride
    val = tl.load(input_row_ptr + col, mask=valid, other=0.0)
    sort_key = _ordered_desc_sort_key(val)
    packed = (sort_key.to(tl.uint64) << 32) | col.to(tl.uint64)
    packed = tl.where(valid, packed, 0xFFFFFFFFFFFFFFFF)
    ordered = tl.sort(packed, descending=False)
    out_valid = col < K_VAL
    ordered_bits = 0xFFFFFFFF ^ (ordered >> 32).to(tl.uint32)
    col_ids = (ordered & 0xFFFFFFFF).to(tl.int32)
    decoded_vals = _decode_values_from_ordered(
        input_row_ptr, ordered_bits, col_ids, out_valid
    )
    out_base = row.to(tl.int64) * K_VAL
    tl.store(values_ptr + out_base + col, decoded_vals, mask=out_valid)
    tl.store(indices_ptr + out_base + col, col_ids.to(tl.int64), mask=out_valid)


def _gpu_whole_row_sort(x, k, values, indices):
    rows, num_cols = x.shape
    block_size = triton.next_power_of_2(num_cols)
    num_warps = 16 if block_size >= 4096 else (8 if block_size >= 2048 else 4)
    _whole_row_sort_kernel[(rows,)](
        x,
        values,
        indices,
        num_cols,
        x.stride(0),
        K_VAL=k,
        BLOCK_SIZE=block_size,
        **_launch_options(num_warps=num_warps),
    )
    return values, indices


@triton.jit(do_not_specialize=["num_cols"])
def _radix_sort_hist_pass0_kernel(
    input_ptr,
    hist_ptr,
    num_cols,
    row_stride,
    NUM_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    col = group * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = col < num_cols
    val = tl.load(
        input_ptr + row.to(tl.int64) * row_stride + col, mask=valid, other=0.0
    )
    sort_key = _ordered_desc_sort_key(val)
    digit = (sort_key & 0xFF).to(tl.int32)
    hist = tl.histogram(digit, 256, mask=valid)
    tl.store(
        hist_ptr + (row.to(tl.int64) * NUM_GROUPS + group) * 256 + tl.arange(0, 256),
        hist,
    )


@triton.jit(do_not_specialize=["num_cols"])
def _radix_sort_hist_pass_kernel(
    keys_ptr,
    hist_ptr,
    num_cols,
    NUM_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SHIFT_BITS: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    col = group * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = col < num_cols
    sort_key = tl.load(
        keys_ptr + row.to(tl.int64) * num_cols + col, mask=valid, other=0
    )
    digit = ((sort_key >> SHIFT_BITS) & 0xFF).to(tl.int32)
    hist = tl.histogram(digit, 256, mask=valid)
    tl.store(
        hist_ptr + (row.to(tl.int64) * NUM_GROUPS + group) * 256 + tl.arange(0, 256),
        hist,
    )


@triton.jit
def _radix_sort_scan_fused_row_kernel(
    hist_ptr,
    offsets_ptr,
    NUM_GROUPS: tl.constexpr,
    CHUNK_GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    bins = tl.arange(0, 256)[None, :]
    running = tl.zeros([1, 256], dtype=tl.int32)
    for start in range(0, NUM_GROUPS, CHUNK_GROUPS):
        grp = start + tl.arange(0, CHUNK_GROUPS)[:, None]
        valid = grp < NUM_GROUPS
        base_off = (row * NUM_GROUPS + grp.to(tl.int64)) * 256 + bins
        cnt = tl.load(hist_ptr + base_off, mask=valid, other=0)
        inc = tl.cumsum(cnt, axis=0)
        exc = inc - cnt + running
        tl.store(offsets_ptr + base_off, exc, mask=valid)
        running += tl.sum(cnt, axis=0, keep_dims=True)
    tot_1d = tl.reshape(running, [256])
    bin_base_2d = (tl.cumsum(tot_1d, axis=0) - tot_1d)[None, :]
    for start in range(0, NUM_GROUPS, CHUNK_GROUPS):
        grp = start + tl.arange(0, CHUNK_GROUPS)[:, None]
        valid = grp < NUM_GROUPS
        base_off = (row * NUM_GROUPS + grp.to(tl.int64)) * 256 + bins
        exc = tl.load(offsets_ptr + base_off, mask=valid, other=0)
        tl.store(offsets_ptr + base_off, exc + bin_base_2d, mask=valid)


@triton.jit
def _radix_sort_scan_groups_tiled_kernel(
    hist_ptr,
    offsets_ptr,
    totals_ptr,
    NUM_GROUPS: tl.constexpr,
    CHUNK_GROUPS: tl.constexpr,
    BIN_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    bin_tile_id = tl.program_id(1)
    bins = (bin_tile_id * BIN_TILE + tl.arange(0, BIN_TILE))[None, :]
    running = tl.zeros([1, BIN_TILE], dtype=tl.int32)
    for start in range(0, NUM_GROUPS, CHUNK_GROUPS):
        grp = start + tl.arange(0, CHUNK_GROUPS)[:, None]
        valid = grp < NUM_GROUPS
        base_off = (row * NUM_GROUPS + grp.to(tl.int64)) * 256 + bins
        cnt = tl.load(hist_ptr + base_off, mask=valid, other=0)
        inc = tl.cumsum(cnt, axis=0)
        exc = inc - cnt + running
        tl.store(offsets_ptr + base_off, exc, mask=valid)
        running += tl.sum(cnt, axis=0, keep_dims=True)
    tl.store(
        totals_ptr + row * 256 + bin_tile_id * BIN_TILE + tl.arange(0, BIN_TILE),
        tl.reshape(running, [BIN_TILE]),
    )


@triton.jit
def _radix_sort_scan_bins_kernel(totals_ptr, bin_base_ptr):
    row = tl.program_id(0).to(tl.int64)
    bins = tl.arange(0, 256)
    cnt = tl.load(totals_ptr + row * 256 + bins)
    base = tl.cumsum(cnt, axis=0) - cnt
    tl.store(bin_base_ptr + row * 256 + bins, base)


@triton.jit(do_not_specialize=["num_cols"])
def _radix_sort_scatter_kernel(
    input_ptr,
    keys_in_ptr,
    idx_in_ptr,
    keys_out_ptr,
    idx_out_ptr,
    values_ptr,
    indices_ptr,
    offsets_ptr,
    bin_base_ptr,
    num_cols,
    row_stride,
    NUM_GROUPS: tl.constexpr,
    K_VAL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SHIFT_BITS: tl.constexpr,
    PASS_INDEX: tl.constexpr,
    HAS_BIN_BASE: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    lane = tl.arange(0, BLOCK_SIZE)
    col = group * BLOCK_SIZE + lane
    valid = col < num_cols
    input_row_ptr = input_ptr + row_i64 * row_stride
    if PASS_INDEX == 0:
        val = tl.load(input_row_ptr + col, mask=valid, other=0.0)
        sort_key = _ordered_desc_sort_key(val)
        col_idx = col.to(tl.int32)
    else:
        row_keys_off = row_i64 * num_cols
        sort_key = tl.load(keys_in_ptr + row_keys_off + col, mask=valid, other=0)
        col_idx = tl.load(idx_in_ptr + row_keys_off + col, mask=valid, other=0)

    digit = ((sort_key >> SHIFT_BITS) & 0xFF).to(tl.int32)
    # Out-of-bounds lanes receive digit 256 so they sort after all valid bins.
    tag = (tl.where(valid, digit, 256) << 11) | lane
    sorted_tag = tl.sort(tag, descending=False)
    sorted_digit = sorted_tag >> 11
    perm = sorted_tag & 0x7FF
    sorted_valid = sorted_digit < 256

    sorted_key = tl.gather(sort_key, perm, axis=0)
    sorted_idx = tl.gather(col_idx, perm, axis=0)

    prev_digit = tl.gather(sorted_digit, tl.maximum(0, lane - 1), axis=0)
    is_new_bin = (lane == 0) | (sorted_digit != prev_digit)
    bin_start = tl.associative_scan(
        tl.where(is_new_bin, lane, 0), axis=0, combine_fn=_max_combine
    )
    local_rank = lane - bin_start

    safe_digit = tl.where(sorted_valid, sorted_digit, 0)
    dst = (
        tl.load(
            offsets_ptr + (row_i64 * NUM_GROUPS + group) * 256 + safe_digit,
            mask=sorted_valid,
            other=0,
        )
        + local_rank
    )
    if HAS_BIN_BASE:
        dst += tl.load(
            bin_base_ptr + row_i64 * 256 + safe_digit, mask=sorted_valid, other=0
        )

    if PASS_INDEX == 3:
        out_valid = sorted_valid & (dst < K_VAL)
        ordered_bits = 0xFFFFFFFF ^ sorted_key
        decoded_vals = _decode_values_from_ordered(
            input_row_ptr, ordered_bits, sorted_idx, out_valid
        )
        out_base = row_i64 * K_VAL
        tl.store(values_ptr + out_base + dst, decoded_vals, mask=out_valid)
        tl.store(
            indices_ptr + out_base + dst,
            sorted_idx.to(tl.int64),
            mask=out_valid,
        )
    else:
        out_keys_off = row_i64 * num_cols
        tl.store(keys_out_ptr + out_keys_off + dst, sorted_key, mask=sorted_valid)
        tl.store(idx_out_ptr + out_keys_off + dst, sorted_idx, mask=sorted_valid)


def _gpu_radix_sort_topk(x, k, values, indices):
    rows, num_cols = x.shape
    block_size = 512
    num_groups = triton.cdiv(num_cols, block_size)
    hist = torch.empty((rows, num_groups, 256), dtype=torch.int32, device=x.device)
    offsets = torch.empty_like(hist)
    keys_a = torch.empty((rows, num_cols), dtype=torch.uint32, device=x.device)
    idx_a = torch.empty((rows, num_cols), dtype=torch.int32, device=x.device)
    keys_b = torch.empty((rows, num_cols), dtype=torch.uint32, device=x.device)
    idx_b = torch.empty((rows, num_cols), dtype=torch.int32, device=x.device)
    use_fused_scan = rows >= 32 and num_groups <= 32
    totals = torch.empty((rows, 256), dtype=torch.int32, device=x.device)
    bin_base = torch.empty_like(totals)
    pass_opts = _launch_options(num_warps=4)
    fused_scan_opts = _launch_options(num_warps=8)
    tasks = []
    keys_in, idx_in, keys_out, idx_out = keys_a, idx_a, keys_b, idx_b
    for pass_index in range(4):
        shift_bits = pass_index * 8
        if pass_index == 0:
            tasks.append(
                (
                    _radix_sort_hist_pass0_kernel,
                    (rows, num_groups),
                    (x, hist, num_cols, x.stride(0), num_groups, block_size),
                    pass_opts,
                )
            )
        else:
            tasks.append(
                (
                    _radix_sort_hist_pass_kernel,
                    (rows, num_groups),
                    (keys_in, hist, num_cols, num_groups, block_size, shift_bits),
                    pass_opts,
                )
            )
        if use_fused_scan:
            chunk_groups = min(16, triton.next_power_of_2(num_groups))
            tasks.append(
                (
                    _radix_sort_scan_fused_row_kernel,
                    (rows,),
                    (hist, offsets, num_groups, chunk_groups),
                    fused_scan_opts,
                )
            )
        else:
            bin_tile = 16 if rows >= 16 else 8
            chunk_groups = min(64, triton.next_power_of_2(num_groups))
            tasks.append(
                (
                    _radix_sort_scan_groups_tiled_kernel,
                    (rows, 256 // bin_tile),
                    (hist, offsets, totals, num_groups, chunk_groups, bin_tile),
                    pass_opts,
                )
            )
            tasks.append(
                (
                    _radix_sort_scan_bins_kernel,
                    (rows,),
                    (totals, bin_base),
                    pass_opts,
                )
            )
        tasks.append(
            (
                _radix_sort_scatter_kernel,
                (rows, num_groups),
                (
                    x,
                    keys_in,
                    idx_in,
                    keys_out,
                    idx_out,
                    values,
                    indices,
                    offsets,
                    bin_base,
                    num_cols,
                    x.stride(0),
                    num_groups,
                    k,
                    block_size,
                    shift_bits,
                    pass_index,
                    not use_fused_scan,
                ),
                pass_opts,
            )
        )
        keys_in, idx_in, keys_out, idx_out = keys_out, idx_out, keys_in, idx_in
    plan_key = (
        "radix_sort",
        torch.cuda.current_device(),
        rows,
        num_cols,
        k,
        x.stride(0),
        use_fused_scan,
    )
    _launch_batch(_batch(plan_key, tasks), x.device)
    return values, indices


def _hygon_topk_impl(x, k, values, indices, use_tle):
    # Triton launches on the current device, so guard non-current inputs.
    if torch.cuda.current_device() != x.device.index:
        with torch.cuda.device(x.device):
            return _hygon_topk_impl(x, k, values, indices, use_tle)
    # The extra histogram and compaction launches need at least 1 MiB of
    # input work. Deep small-K merge trees benefit once input/output >=1024.
    rows, n = x.shape
    padded = triton.next_power_of_2(k)
    cores = torch.cuda.get_device_properties(x.device).multi_processor_count
    # High k/n ratios (including k == n) cannot shrink via shortlist radix
    # selection; use single-block whole-row sort or 4-pass 8-bit LSD radix sort.
    if use_tle and 4 * k >= n:
        if n <= 2048 and padded >= 1024 and rows > max(1, cores // 4):
            return _gpu_whole_row_sort(x, k, values, indices)
        if 2048 < n <= 8192 and rows >= max(1, cores // 2):
            return _gpu_whole_row_sort(x, k, values, indices)
        if n >= 131072 or (n >= 8192 and rows * n >= 262144):
            return _gpu_radix_sort_topk(x, k, values, indices)
    groups = triton.cdiv(n, 2048)
    if (
        use_tle
        and 32 <= padded <= 128
        and n >= 32768
        and n >= 256 * padded
        and groups <= 256
        and rows <= max(1, cores // 8)
    ):
        return _gpu_topk_cluster(x, k, values, indices)
    # A parallel radix pass can occupy the device before total input reaches
    # the broad byte-volume threshold used for the generic radix path.
    radix_groups = triton.cdiv(n, 8192)
    if (
        use_tle
        and 1024 < padded <= 4096
        and n >= 4 * k
        and 4 <= radix_groups <= 16
        and rows * radix_groups >= max(1, cores // 4)
    ):
        return _gpu_radix_topk(x, k, values, indices, use_tle)
    # When few radix tiles leave the device underfilled, sort smaller tiles
    # in parallel and reuse the compiled merge launch plan.
    if (
        use_tle
        and 1024 < padded <= 4096
        and n >= 4 * k
        and 2 <= triton.cdiv(n, 8192) <= 3
        and rows * triton.cdiv(n, 1024) < max(1, cores // 2)
    ):
        return _gpu_topk(x, k, values, indices, use_tle)
    small_compact_work = (
        use_tle
        and k >= 32
        and n >= max(1024, 4 * k)
        and triton.cdiv(n, 8192) <= 4
        and rows <= cores // 4
    )
    if small_compact_work:
        return _gpu_radix_topk(x, k, values, indices, use_tle)
    # The row-wide network is limited by shared memory and row parallelism.
    if use_tle and 512 <= padded <= 2048 and triton.next_power_of_2(n) <= 8192:
        if rows <= cores // 4 and (padded >= 1024 or rows * 8 <= cores):
            return _gpu_topk_whole_row(x, k, values, indices)
    # With few rows, avoid a long radix launch sequence for a tiny output.
    prefer_many = (
        use_tle and rows <= cores // 8 and k <= 512 and n >= 131072 and n >= 1024 * k
    )
    if prefer_many:
        return _gpu_topk_many(x, k, values, indices)
    enough_work = rows * n >= 262144
    if enough_work and ((k >= 1024 and n >= 16 * k) or (n >= 131072 and n >= 1024 * k)):
        return _gpu_radix_topk(x, k, values, indices, use_tle)
    padded = triton.next_power_of_2(k)
    if use_tle and 1 < padded <= 1024 and (n > 8192 or padded >= 512):
        return _gpu_topk_many(x, k, values, indices)
    return _gpu_topk(x, k, values, indices, use_tle)


def _hygon_optimized_topk(x, k):
    version = _get_version()
    rows, _ = x.shape
    values = torch.empty((rows, k), dtype=x.dtype, device=x.device)
    indices = torch.empty((rows, k), dtype=torch.int64, device=x.device)
    if rows == 0 or k == 0:
        return values, indices
    if x.stride(1) != 1:
        with torch.cuda.device(x.device):
            x = _pack_contiguous(x)
    return _hygon_topk_impl(x, k, values, indices, version == "v1")


def topk(x, k, dim=-1, largest=True, sorted=True):
    # The optimized algorithm implements sorted, largest-first FP32 rows.
    # Other combinations continue through the existing generic TopK.
    if (
        x.ndim == 2
        and x.dtype == torch.float32
        and dim in (-1, 1)
        and largest
        and sorted
        and isinstance(k, int)
        and 0 <= k <= x.shape[1]
        and x.shape[1] <= 2147483647
    ):
        return _hygon_optimized_topk(x, k)
    from flag_gems.ops.topk import topk as generic_topk

    return generic_topk(x, k, dim=dim, largest=largest, sorted=sorted)
