# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import subprocess
from functools import lru_cache, reduce
from operator import or_
from threading import RLock, local
from typing import Callable, NamedTuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    _decode_checked,
    _decode_four_heads_kernel,
    _decode_kernel,
    _write_pe,
)
from flaggems_vllm.utils import libentry

try:
    from flagtree import _flagprism
except ImportError:
    _flagprism = None

logger = logging.getLogger(__name__)
_tensor_guard = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_get_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_get_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_knobs = getattr(triton, "knobs", None)
_hook_chain = getattr(_knobs, "HookChain", None)
_runtime = getattr(_knobs, "runtime", None)
_compilation = getattr(_knobs, "compilation", None)
_MAX_PLANS = 8
_state = local()
_build_lock = RLock()
_enter = getattr(_runtime, "launch_enter_hook", None)
_exit = getattr(_runtime, "launch_exit_hook", None)


def _can_reuse(kernel):
    # The hook chains can be replaced or updated after binding.
    try:
        jit = kernel.jit_function
        return not (
            jit.pre_run_hooks
            or jit.debug
            or _runtime.debug
            or _compilation.instrumentation_mode
            or _runtime.add_stages_inspection_hook
            or _runtime.launch_enter_hook is not _enter
            or _runtime.launch_exit_hook is not _exit
            or _enter.calls
            or _exit.calls
            or (_flagprism is not None and _flagprism._components)
        )
    except AttributeError:
        return False


@libentry()
@triton.jit
def _decode_heads_kernel(
    QL,
    QPE,
    KV,
    KPE,
    Q,
    CACHE,
    SLOTS,
    POS,
    TABLE,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    KS0,
    CS0,
    CS1,
    SLOT_STRIDE,
    POS_STRIDE,
    HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROPE: tl.constexpr,
    TILE: tl.constexpr,
):
    # Consecutive programs access adjacent heads of the same token. The final
    # program alone owns the key rotation and the paged cache store.
    token = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0)
    if i == HEADS // TILE:
        slot = tl.load(SLOTS + token * SLOT_STRIDE)
        if slot >= 0:
            dst = CACHE + slot // PAGE_SIZE * CS0 + slot % PAGE_SIZE * CS1
            col = tl.arange(0, 512)
            tl.store(dst + col, tl.load(KV + token * 512 + col))
            _write_pe(
                KPE + token * KS0, dst + 512, POS, TABLE, token * POS_STRIDE, ROPE
            )
    else:
        h = i * TILE + tl.arange(0, TILE)
        col = tl.arange(0, 512)[None, :]
        lanes = tl.arange(0, 64)[None, :]
        x = tl.load(QL + token * QS0 + h[:, None] * QS1 + col)
        y = tl.load(QPE + token * PS0 + h[:, None] * PS1 + lanes)
        out = Q + (token * HEADS + h[:, None]) * 576
        if ROPE:
            row = TABLE + tl.load(POS + token * POS_STRIDE) * 64
            pair = tl.arange(0, 32)
            cos = tl.load(row + pair)[None, :]
            sin = tl.load(row + 32 + pair)[None, :]
            even, odd = tl.split(tl.reshape(y.to(tl.float32), (TILE, 32, 2)))
            y = tl.interleave(even * cos - odd * sin, odd * cos + even * sin)
        tl.store(out + col, x)
        tl.store(out + 512 + lanes, y)


_LAUNCH_SOURCE = r"""// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FlagOS Contributors
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <mcr/mc_runtime.h>

// MacaLauncher's plain ABI: nine device pointers, runtime strides/work base,
// and two unused scratch pointers. The Python caller owns the loaded kernel.
typedef struct {
    mcFunction_t fn;
    int count, x, y, threads, shared, n;
    int64_t page;
    int32_t scalars[16];
    PyObject *guard, *address;
} Plan;

static PyObject *submit(PyObject *self, PyObject *const *a, Py_ssize_t n) {
    Plan *p = PyCapsule_GetPointer(self, "kimi.decode");
    if (!p) return NULL;
    if (n != 11 || !PyLong_CheckExact(a[7]) || !PyLong_CheckExact(a[10]) ||
        (a[8] == Py_None) != (p->count == 7) ||
        (a[9] == Py_None) != (p->count == 7)) Py_RETURN_FALSE;
    int overflow;
    if (PyLong_AsLongLongAndOverflow(a[7], &overflow) != p->page || overflow)
        Py_RETURN_FALSE;
    PyObject *t[] = {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[8], a[9]};
    PyObject *matched = PyObject_Vectorcall(p->guard, t, p->count, NULL);
    if (!matched) return NULL;
    int ok = matched == Py_True;
    Py_DECREF(matched);
    if (!ok) Py_RETURN_FALSE;
    mcStream_t stream = (mcStream_t)PyLong_AsVoidPtr(a[10]);
    if (PyErr_Occurred()) return NULL;

    // TensorGuards checks metadata, but set_() may change storage alignment.
    void *ptr[9];
    for (int i = 0; i < p->count; ++i) {
        PyObject *v = PyObject_CallOneArg(p->address, t[i]);
        if (!v) return NULL;
        ptr[i] = PyLong_AsVoidPtr(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return NULL;
        if (!ptr[i] || ((uintptr_t)ptr[i] & 15)) Py_RETURN_FALSE;
    }
    if (p->count == 7) { ptr[7] = ptr[6]; ptr[8] = ptr[3]; }
    void *args[27];
    for (int i = 0; i < 9; ++i) args[i] = ptr + i;
    for (int i = 0; i < p->n; ++i) args[9 + i] = p->scalars + i;
    mcDeviceptr_t scratch = 0;
    args[9 + p->n] = args[10 + p->n] = &scratch;
    mcError_t status;
    Py_BEGIN_ALLOW_THREADS
    status = mcModuleLaunchKernel(p->fn, p->x, p->y, 1, p->threads, 1, 1,
                                  p->shared, stream, args, NULL);
    Py_END_ALLOW_THREADS
    if (status != mcSuccess)
        return PyErr_Format(PyExc_RuntimeError, "MACA launch: %s", mcGetErrorString(status));
    Py_RETURN_TRUE;
}

static void destroy(PyObject *capsule) {
    Plan *p = PyCapsule_GetPointer(capsule, "kimi.decode");
    if (p) {
        Py_DECREF(p->guard);
        Py_DECREF(p->address);
        PyMem_Free(p);
    }
}

static PyObject *bind_plan(PyObject *self, PyObject *args) {
    Plan data = {0};
    long long page;
    unsigned long long function;
    PyObject *values;
    if (!PyArg_ParseTuple(args, "KLiiiiiOOO", &function, &page, &data.count, &data.x,
                          &data.y, &data.threads, &data.shared, &values, &data.guard,
                          &data.address))
        return NULL;
    if ((data.count != 7 && data.count != 9) || !PyTuple_CheckExact(values) ||
        PyTuple_GET_SIZE(values) > 16) Py_RETURN_NONE;
    data.page = page;
    data.fn = (mcFunction_t)function;
    data.n = PyTuple_GET_SIZE(values);
    for (int i = 0; i < data.n; ++i) {
        long v = PyLong_AsLong(PyTuple_GET_ITEM(values, i));
        if (PyErr_Occurred()) return NULL;
        if (v < 0 || v > INT32_MAX) Py_RETURN_NONE;
        data.scalars[i] = v;
    }
    Plan *p = PyMem_Malloc(sizeof(Plan));
    if (!p) return PyErr_NoMemory();
    *p = data;
    PyObject *capsule = PyCapsule_New(p, "kimi.decode", destroy);
    if (!capsule) { PyMem_Free(p); return NULL; }
    Py_INCREF(p->guard);
    Py_INCREF(p->address);
    static PyMethodDef def = {"submit", (PyCFunction)submit, METH_FASTCALL, NULL};
    PyObject *fn = PyCFunction_NewEx(&def, capsule, NULL);
    Py_DECREF(capsule);
    return fn;
}

static PyMethodDef methods[] = {{"bind", bind_plan, METH_VARARGS, NULL}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_fg_kimi_decode_maca", NULL, -1, methods};
PyMODINIT_FUNC PyInit__fg_kimi_decode_maca(void) { return PyModule_Create(&mod); }
"""


@lru_cache(maxsize=1)
def _load_binder():
    # Use the same host compiler and runtime as the installed MACA launcher.
    try:
        from triton.backends.metax.driver import hdrmaca_dirs, library_dirs
        from triton.runtime.build import compile_module_from_src

        return compile_module_from_src(
            _LAUNCH_SOURCE,
            "_fg_kimi_decode_maca",
            library_dirs=library_dirs(),
            include_dirs=hdrmaca_dirs(),
            libraries=["mcruntime"],
        ).bind
    except (
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        logger.warning("Using standard Triton launch (%s)", exc)
        return None


class _Plan(NamedTuple):
    kernel: object
    compiled: object  # Keeps the loaded module alive for the bound function.
    device: int
    elements: int
    run: Callable


def _bind(compiled, grid, page, tensors, guard, scalars):
    # The direct MACA path only accepts the plain, single-CTA ABI with
    # nine pointers, optional i32 arguments and two null scratch buffers.
    launcher = compiled.run
    attrs = getattr(getattr(compiled, "src", None), "attrs", None)
    if not (
        triton.__version__ == "3.6.0"
        and type(launcher).__module__ == "triton.backends.metax.driver"
        and type(launcher).__name__ == "MacaLauncher"
        and getattr(launcher, "_debug_enabled", None) is False
        and not getattr(compiled.metadata, "debug_launch_hidden_arg", False)
        and not getattr(compiled.metadata, "tensordesc_meta", None)
        and not getattr(compiled.metadata, "instrumentation_mode", "")
        and not getattr(compiled.metadata, "debug", False)
        and getattr(launcher, "num_ctas", None) == 1
        and getattr(launcher, "global_scratch_size", None) == 0
        and getattr(launcher, "profile_scratch_size", None) == 0
        and callable(getattr(launcher, "launch", None))
        and isinstance(attrs, dict)
        and all(
            isinstance(index, tuple)
            and len(index) == 1
            and (
                index[0] >= 9
                or all(tuple(a) == ("tt.divisibility", 16) for a in values)
            )
            for index, values in attrs.items()
        )
    ):
        return None
    signature = tuple(compiled.src.signature.values())
    metadata = getattr(compiled, "packed_metadata", None)
    if (
        len(signature) != 9 + len(scalars)
        or not all(isinstance(t, str) and t.startswith("*") for t in signature[:9])
        or any(t not in ("constexpr", "i32") for t in signature[9:])
        or not isinstance(metadata, tuple)
        or len(metadata) != 6
        or grid[2] != 1
    ):
        return None
    warps, ctas, shared, cx, cy, cz = metadata
    if ctas != 1 or (cx, cy, cz) != (1, 1, 1):
        return None
    dynamic = tuple(v for t, v in zip(signature[9:], scalars) if t == "i32")
    device = tensors[0].get_device()
    props = triton.runtime.driver.active.utils.get_device_properties(device)
    if (
        props.get("warpSize") != 64
        or not 0 < page < 2**63
        or not 0 < grid[0] < 2**31
        or not isinstance(compiled.function, int)
    ):
        return None
    # The lru_cache may otherwise build the same host extension concurrently.
    with _build_lock:
        bind = _load_binder()
    if bind is None:
        return None
    return bind(
        compiled.function,
        page,
        len(tensors),
        grid[0],
        grid[1],
        64 * warps,
        shared,
        dynamic,
        guard,
        torch.Tensor.data_ptr,
    )


def _standard_launch(compiled, grid, page, rope, guard, scalars, alignment):
    # Keep the compiled Triton path for other launcher ABIs and toolchains.
    launch = compiled[grid]

    def run(ql, qp, kv, kp, out, cache, slot, size, pos, table, stream):
        if (
            type(size) is not int
            or size != page
            or (pos is not None) != rope
            or (table is not None) != rope
        ):
            return False
        tensors = (ql, qp, kv, kp, out, cache, slot)
        if rope:
            tensors += (pos, table)
        if (
            not guard(*tensors)
            or reduce(or_, map(torch.Tensor.data_ptr, tensors)) % alignment
        ):
            return False
        pointers = tensors if rope else (*tensors, slot, kp)
        launch(*pointers, *scalars)
        return True

    return run


def _launch(grid, pointers, scalars):
    heads, page_size, rope = scalars[9:12]
    batch = pointers[0].shape[0]
    kernel = _decode_kernel
    options = {}
    if (
        1 < batch <= 65535
        and heads >= 32
        and heads % 2 == 0
        and heads < 65535
        and heads * max(scalars[1], scalars[3]) < 2**31
    ):
        # One wavefront copies two latent rows with vectorized loads.
        kernel = _decode_heads_kernel
        grid = (heads // 2 + 1, batch, 1)
        scalars = (*scalars[:12], 2)
        options = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    elif batch > 1 and heads >= 32 and heads % 4 == 0 and heads // 4 < 65535:
        kernel = _decode_four_heads_kernel
        grid = (batch, heads // 4 + 1, 1)
        scalars = scalars[:12]
    elif heads < 65535:
        grid = (batch, heads + 1, 1)
        scalars = (*scalars[:12], False, 0, False)
    compiled, _ = kernel[grid](*pointers, *scalars, **options)
    tensors = pointers if rope else pointers[:7]
    if (
        _tensor_guard is None
        or _get_stream is None
        or _hook_chain is None
        or type(_enter) is not _hook_chain
        or type(_exit) is not _hook_chain
        or kernel._has_flagtune_tuner
        or getattr(kernel.fn, "shared_config_pre_hook", None)
        or any(cfg.pre_hook is not None for cfg in getattr(kernel.fn, "configs", ()))
        or any(type(t) is not torch.Tensor for t in tensors)
        or reduce(or_, map(torch.Tensor.data_ptr, tensors)) % kernel.divisibility
    ):
        return
    try:
        guard = _tensor_guard(
            *tensors,
            dynamic_dims_sizes=[list(t.shape) for t in tensors],
            dynamic_dims_strides=[list(t.stride()) for t in tensors],
        ).check
    except (TypeError, RuntimeError):
        return
    if guard(*tensors) and _can_reuse(kernel):
        run = None
        if kernel.divisibility == 16:
            run = _bind(compiled, grid, page_size, tensors, guard, scalars)
        if run is None:
            run = _standard_launch(
                compiled, grid, page_size, rope, guard, scalars, kernel.divisibility
            )
        # Batch sizes and layouts may alternate during decode. These plans
        # own their module and guard, never tensor addresses or streams.
        plan = _Plan(kernel, compiled, tensors[0].get_device(), tensors[0].numel(), run)
        _state.plans = (plan, *getattr(_state, "plans", ())[: _MAX_PLANS - 1])


def fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    mqa_q: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_block_size: int,
    position_ids: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
) -> None:
    """Write decode queries and one 576-element cache row per valid slot.

    Outputs must be disjoint from inputs and each other. Nonnegative slots
    must be unique and in range, and positions must index the RoPE table.
    """
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("GEMS_METAX FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_KV_CACHE_INSERT")
    plans = getattr(_state, "plans", ())
    if plans and type(ql_nope) is torch.Tensor:
        # The size only filters candidates. Every launch still requires a
        # full metadata match and fresh address and stream checks.
        elements = ql_nope.numel()
        device = _get_device()
        for plan in plans:
            if (
                elements == plan.elements
                and device == plan.device
                and _can_reuse(plan.kernel)
                and plan.run(
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    mqa_q,
                    k_cache,
                    slot_mapping,
                    cache_block_size,
                    position_ids,
                    cos_sin_cache,
                    _get_stream(device),
                )
            ):
                return
    _decode_checked(
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        mqa_q,
        k_cache,
        slot_mapping,
        cache_block_size,
        position_ids,
        cos_sin_cache,
        _launch,
    )


__all__ = ["fused_kimi_k3_mla_decode_q_concat_kv_cache_insert"]
