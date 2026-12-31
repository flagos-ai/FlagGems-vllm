# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Paged overlapping C4 compression and insertion for Ascend."""

from __future__ import annotations

import ctypes
import inspect
import logging
import os
import re
import subprocess
import sys
import sysconfig
from functools import lru_cache, partial, reduce
from operator import or_
from pathlib import Path
from threading import RLock
from types import FunctionType, SimpleNamespace

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    _C4LaunchCache,
    _dispatch_c4,
)
from flaggems_vllm.runtime.backend._ascend import IS_ASCEND_910_TRITON_35

try:
    from torch_npu._C import _npu_getCurrentRawStreamNoWait, _npu_getDevice
except ImportError:
    _npu_getCurrentRawStreamNoWait = _npu_getDevice = None


logger = logging.getLogger(__name__)
_HOOK_CHAIN = getattr(getattr(triton, "knobs", None), "HookChain", None)


@triton.jit
def _bank(State, base, col, ROW: tl.constexpr, COL: tl.constexpr):
    # Contiguous feature vectors let the compiler issue row DMAs without
    # forming the four-by-head gather or its transposed reduction buffer.
    values = State + base + col
    scores = values + 1024 * COL
    s0 = tl.load(scores)
    s1 = tl.load(scores + ROW)
    s2 = tl.load(scores + 2 * ROW)
    s3 = tl.load(scores + 3 * ROW)
    peak = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
    w0 = tl.exp(s0 - peak)
    w1 = tl.exp(s1 - peak)
    w2 = tl.exp(s2 - peak)
    w3 = tl.exp(s3 - peak)
    mass = (w0 + w1) + (w2 + w3)
    weighted = (tl.load(values) * w0 + tl.load(values + ROW) * w1) + (
        tl.load(values + 2 * ROW) * w2 + tl.load(values + 3 * ROW) * w3
    )
    return peak, mass, weighted


@triton.jit
def _window(
    State,
    table,
    pos,
    BLOCK: tl.constexpr,
    TABLE_COL: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE: tl.constexpr,
    ROW: tl.constexpr,
    COL: tl.constexpr,
):
    col = tl.arange(0, 512)
    if BLOCK % 4 == 0:
        first = pos - 7
        second = pos - 3
        has_first = first >= 0
        a = tl.load(table + (tl.maximum(first, 0) // BLOCK) * TABLE_COL)
        b = tl.load(table + (second // BLOCK) * TABLE_COL)
        valid = (~has_first | ((a >= 0) & (a < PAGES))) & (b >= 0) & (b < PAGES)
        a = tl.where((a >= 0) & (a < PAGES), a, 0)
        b = tl.where((b >= 0) & (b < PAGES), b, 0)
        x = tl.full((512,), 0, tl.float32)
        if valid:
            if 511 * COL > 2147483647:
                features = col.to(tl.int64) * COL
            else:
                features = col * COL
            base = b.to(tl.int64) * PAGE + (second % BLOCK) * ROW + 512 * COL
            peak, mass, weighted = _bank(State, base, features, ROW, COL)
            if has_first:
                base = a.to(tl.int64) * PAGE + (first % BLOCK) * ROW
                older_peak, older_mass, older_weighted = _bank(
                    State, base, features, ROW, COL
                )
                high = tl.maximum(older_peak, peak)
                old_scale = tl.exp(older_peak - high)
                new_scale = tl.exp(peak - high)
                mass = older_mass * old_scale + mass * new_scale
                weighted = older_weighted * old_scale + weighted * new_scale
            x = weighted / mass
    else:
        # A four-row group can cross pages when the physical page is not a
        # multiple of four. Resolve every present row independently.
        valid = tl.full((), True, tl.int1)
        maximum = tl.full((512,), -float("inf"), tl.float32)
        weighted = tl.full((512,), 0.0, tl.float32)
        mass = tl.full((512,), 0.0, tl.float32)
        for j in range(8):
            t = pos - 7 + j
            if t >= 0:
                page = tl.load(table + (t // BLOCK) * TABLE_COL)
                present = (page >= 0) & (page < PAGES)
                valid &= present
                safe_page = tl.where(present, page, 0)
                ptr = State + safe_page.to(tl.int64) * PAGE + t % BLOCK * ROW
                ptr += (j // 4 * 512 + col.to(tl.int64)) * COL
                score = tl.load(ptr + 1024 * COL, present, 0.0)
                value = tl.load(ptr, present, 0.0)
                peak = tl.maximum(maximum, score)
                old = tl.exp(maximum - peak)
                new = tl.exp(score - peak)
                mass = mass * old + new
                weighted = weighted * old + value * new
                maximum = peak
        x = weighted / mass
    return x, valid


@triton.jit
def _f32_to_fp8_e4m3fn(y):
    """Bit-exact f32 -> e4m3fn conversion (RNE); `y` must be finite and
    pre-clamped to [-448, 448].

    Ascend has no native fp8 conversion instruction and BiShengHIR cannot
    lower ``.to(float8_e4m3fn)`` at all, so this branchless sequence needs
    only a few integer ops per element:
      * normals (|y| >= 2^-6): rebias the exponent (127 -> 7) and RNE-round
        the mantissa from 23 to 3 bits via ``t += 0x7FFFF + lsb_of_result``;
      * subnormals: ``k = RNE(|y| / 2**-9)`` with the magic-number add
        ``|y| * 512 + 2**23`` (an f32 add rounds to-nearest-even, leaving k
        in the low mantissa bits).

    int32 stands in for uint32 because the Ascend compiler rejects
    ``tl.where`` on uint32 (it would widen it to uint64 with rint mode).
    The result is identical: ``a`` is always non-negative so signed
    compares match unsigned ones, ``r_norm`` is only selected where ``t``
    is positive (arithmetic shift == logical shift there), and the
    ``& 1`` / ``& 0x80`` bit extractions read the same two's-complement
    bits under either shift semantics.
    """
    b = y.to(tl.int32, bitcast=True)
    a = b & 0x7FFFFFFF
    t = a - 0x3C000000
    t += 0x0007FFFF + ((t >> 20) & 1)
    r_norm = t >> 20
    r_sub = (a.to(tl.float32, bitcast=True) * 512.0 + 8388608.0).to(
        tl.int32, bitcast=True
    ) - 0x4B000000
    r = tl.where(a >= 0x3C800000, r_norm, r_sub)
    return (r | ((b >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _fp8(x, LIMIT: tl.constexpr):
    if LIMIT < 448.0:
        x = tl.minimum(tl.maximum(x, 0.0 - LIMIT), LIMIT)
    else:
        x = tl.minimum(tl.maximum(x, -448.0), 448.0)
    return _f32_to_fp8_e4m3fn(x)


@triton.jit
def _store(
    x,
    rrms,
    group,
    Weight,
    rotary,
    page,
    row,
    Scale,
    W_COL: tl.constexpr,
    R_COL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_DIM: tl.constexpr,
    FULL: tl.constexpr,
    FP8: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    lane = tl.arange(0, 64)
    col = group * 64 + lane
    _vals_s = al.extract_slice(x, (group * 64,), (64,), (1,))
    if IS_ASCEND_910_TRITON_35:
        tl.compile_hint(_vals_s, "disable_bubble_up")
    values = _vals_s * rrms
    values *= tl.load(Weight + col.to(tl.int64) * W_COL).to(tl.float32)
    if group == 7:
        pair = tl.arange(0, 32).to(tl.int64)
        cosine = tl.load(rotary + pair * R_COL)
        sine = tl.load(rotary + (32 + pair) * R_COL)
        even, odd = tl.split(tl.reshape(values, (32, 2)))
        values = tl.interleave(even * cosine - odd * sine, even * sine + odd * cosine)
    rounded = values.to(tl.bfloat16)
    payload = page + row * ROW_BYTES
    if FULL:
        if FP8:
            f32 = rounded.to(tl.float32)
            if HAS_SCALE:
                f32 *= 1.0 / tl.load(Scale)
            tl.store(payload + col, _fp8(f32, FP8_MAX))
        else:
            bits = rounded.to(tl.uint16, bitcast=True)
            encoded = tl.interleave(bits.to(tl.uint8), (bits >> 8).to(tl.uint8))
            tl.store(payload + 128 * group + tl.arange(0, 128), encoded)
    else:
        scales = page + PAGE_SIZE * ROW_BYTES + row * SCALE_DIM
        if group == 7:
            bits = rounded.to(tl.uint16, bitcast=True)
            encoded = tl.interleave(bits.to(tl.uint8), (bits >> 8).to(tl.uint8))
            tl.store(payload + 448 + tl.arange(0, 128), encoded)
            tl.store(scales + 7, 0)
        else:
            f32 = rounded.to(tl.float32)
            raw = tl.maximum(tl.max(tl.abs(f32), 0) / FP8_MAX, 1.0e-4)
            code = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23) & 255
            inv = ((254 - code) << 23).to(tl.float32, bitcast=True)
            tl.store(payload + col, _fp8(f32 * inv, FP8_MAX))
            tl.store(scales + group, code.to(tl.uint8))


@triton.jit
def _store_words(
    x,
    Weight,
    rotary,
    payload,
    Scale,
    eps,
    W_COL: tl.constexpr,
    R_COL: tl.constexpr,
    FP8: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    col = tl.arange(0, 512)
    rrms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 512.0) + eps)
    values = x * rrms * tl.load(Weight + col.to(tl.int64) * W_COL).to(tl.float32)
    pair = tl.arange(0, 32).to(tl.int64)
    cosine = tl.load(rotary + pair * R_COL)
    sine = tl.load(rotary + (pair + 32) * R_COL)
    tail = al.extract_slice(values, (448,), (64,), (1,))
    if IS_ASCEND_910_TRITON_35:
        tl.compile_hint(tail, "disable_bubble_up")
    even, odd = tl.split(tl.reshape(tail, (32, 2)))
    tail = tl.interleave(even * cosine - odd * sine, even * sine + odd * cosine)
    rounded = al.insert_slice(
        values.to(tl.bfloat16), tail.to(tl.bfloat16), (448,), (64,), (1,)
    )
    if FP8:
        f32 = rounded.to(tl.float32)
        if HAS_SCALE:
            f32 *= 1.0 / tl.load(Scale)
        bits = _fp8(f32, FP8_MAX).to(tl.int8, bitcast=True)
        word = tl.arange(0, 256)
        lo = tl.gather(bits, 2 * word, 0).to(tl.int32) & 255
        hi = tl.gather(bits, 2 * word + 1, 0).to(tl.int32)
        packed = (lo | (hi << 8)).to(tl.int16).to(tl.bfloat16, bitcast=True)
        tl.store(payload + word, packed)
    else:
        tl.store(payload + col, rounded)


@triton.jit
def _process_sparse_row(
    token,
    pos,
    group,
    CHECKED: tl.constexpr,
    State,
    Request,
    Position,
    Slot,
    Table,
    Weight,
    Rotary,
    Cache,
    Destination,
    Scale,
    eps,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    DEST_STRIDE: tl.constexpr,
    N_REQ: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    TABLE_COL: tl.constexpr,
    STATE_PAGES: tl.constexpr,
    STATE_PAGE: tl.constexpr,
    STATE_ROW: tl.constexpr,
    STATE_COL: tl.constexpr,
    WEIGHT_COL: tl.constexpr,
    ROTARY_LEN: tl.constexpr,
    ROTARY_ROW: tl.constexpr,
    ROTARY_COL: tl.constexpr,
    KV_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_DIM: tl.constexpr,
    FULL: tl.constexpr,
    FP8: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    dst = tl.load(Destination + token * DEST_STRIDE)
    req = tl.load(Request + token * REQUEST_STRIDE).to(tl.int64)
    active = (dst >= 0) & (dst < KV_PAGES * PAGE_SIZE)
    if not CHECKED:
        slot = tl.load(Slot + token * SLOT_STRIDE)
        active &= (slot >= 0) & (pos >= 3) & ((pos & 3) == 3) & (pos - 3 < ROTARY_LEN)
    active &= (req >= 0) & (req < N_REQ) & (pos // BLOCK_SIZE < TABLE_WIDTH)
    if active:
        x, valid = _window(
            State,
            Table + req * TABLE_ROW,
            pos,
            BLOCK_SIZE,
            TABLE_COL,
            STATE_PAGES,
            STATE_PAGE,
            STATE_ROW,
            STATE_COL,
        )
        if valid:
            if Cache.dtype.element_ty == tl.bfloat16:
                offset = (dst // PAGE_SIZE) * PAGE_BYTES + (dst % PAGE_SIZE) * ROW_BYTES
                _store_words(
                    x,
                    Weight,
                    Rotary + (pos - 3) * ROTARY_ROW,
                    Cache + offset // 2,
                    Scale,
                    eps,
                    WEIGHT_COL,
                    ROTARY_COL,
                    FP8,
                    HAS_SCALE,
                    FP8_MAX,
                )
            else:
                per_task: tl.constexpr = 2 if not FULL and N >= 16 else 1
                rrms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 512.0) + eps)
                for lane in tl.static_range(per_task):
                    _store(
                        x,
                        rrms,
                        group + lane,
                        Weight,
                        Rotary + (pos - 3) * ROTARY_ROW,
                        Cache + (dst // PAGE_SIZE) * PAGE_BYTES,
                        dst % PAGE_SIZE,
                        Scale,
                        WEIGHT_COL,
                        ROTARY_COL,
                        PAGE_SIZE,
                        ROW_BYTES,
                        SCALE_DIM,
                        FULL,
                        FP8,
                        HAS_SCALE,
                        FP8_MAX,
                    )


@triton.jit
def _c4_kernel(
    State,
    Request,
    Position,
    Slot,
    Table,
    Weight,
    Rotary,
    Cache,
    Destination,
    Scale,
    eps,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    DEST_STRIDE: tl.constexpr,
    N_REQ: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    TABLE_COL: tl.constexpr,
    STATE_PAGES: tl.constexpr,
    STATE_PAGE: tl.constexpr,
    STATE_ROW: tl.constexpr,
    STATE_COL: tl.constexpr,
    WEIGHT_COL: tl.constexpr,
    ROTARY_LEN: tl.constexpr,
    ROTARY_ROW: tl.constexpr,
    ROTARY_COL: tl.constexpr,
    KV_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_DIM: tl.constexpr,
    FULL: tl.constexpr,
    FP8: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # A packed CTA filters four potential token rows before reading their
    # windows. The two adjacent output groups share the same FP32 RMS.
    pair_tile: tl.constexpr = not FULL and N >= 16
    per_task: tl.constexpr = 2 if pair_tile else 1
    rows: tl.constexpr = 4 if pair_tile else 1
    groups: tl.constexpr = 1 if Cache.dtype.element_ty == tl.bfloat16 else 8 // per_task
    chunks: tl.constexpr = (N + rows - 1) // rows
    for task in range(
        tl.program_id(0).to(tl.int64), chunks * groups, tl.num_programs(0)
    ):
        if pair_tile:
            begin = (task % chunks) * rows
            group = (task // chunks).to(tl.int32) * per_task
        else:
            begin = task // groups
            group = (task % groups).to(tl.int32)
        if rows == 1:
            pos = tl.load(Position + begin * POSITION_STRIDE)
            _process_sparse_row(
                begin,
                pos,
                group,
                False,
                State,
                Request,
                Position,
                Slot,
                Table,
                Weight,
                Rotary,
                Cache,
                Destination,
                Scale,
                eps,
                N,
                BLOCK_SIZE,
                REQUEST_STRIDE,
                POSITION_STRIDE,
                SLOT_STRIDE,
                DEST_STRIDE,
                N_REQ,
                TABLE_WIDTH,
                TABLE_ROW,
                TABLE_COL,
                STATE_PAGES,
                STATE_PAGE,
                STATE_ROW,
                STATE_COL,
                WEIGHT_COL,
                ROTARY_LEN,
                ROTARY_ROW,
                ROTARY_COL,
                KV_PAGES,
                PAGE_SIZE,
                PAGE_BYTES,
                ROW_BYTES,
                SCALE_DIM,
                FULL,
                FP8,
                HAS_SCALE,
                FP8_MAX,
            )
        else:
            lane = tl.arange(0, rows)
            idx = begin + lane.to(tl.int64)
            safe = tl.where(idx < N, idx, begin)
            positions = tl.load(Position + safe * POSITION_STRIDE)
            slots = tl.load(Slot + safe * SLOT_STRIDE)
            live = (idx < N) & (slots >= 0) & (positions >= 3)
            live &= ((positions & 3) == 3) & (positions - 3 < ROTARY_LEN)
            bits = tl.sum(tl.where(live, 1 << lane, 0), 0)
            while bits != 0:
                offset = tl.where(
                    (bits & 1) != 0,
                    0,
                    tl.where((bits & 2) != 0, 1, tl.where((bits & 4) != 0, 2, 3)),
                )
                token = begin + offset
                position = tl.load(Position + token * POSITION_STRIDE)
                _process_sparse_row(
                    token,
                    position,
                    group,
                    True,
                    State,
                    Request,
                    Position,
                    Slot,
                    Table,
                    Weight,
                    Rotary,
                    Cache,
                    Destination,
                    Scale,
                    eps,
                    N,
                    BLOCK_SIZE,
                    REQUEST_STRIDE,
                    POSITION_STRIDE,
                    SLOT_STRIDE,
                    DEST_STRIDE,
                    N_REQ,
                    TABLE_WIDTH,
                    TABLE_ROW,
                    TABLE_COL,
                    STATE_PAGES,
                    STATE_PAGE,
                    STATE_ROW,
                    STATE_COL,
                    WEIGHT_COL,
                    ROTARY_LEN,
                    ROTARY_ROW,
                    ROTARY_COL,
                    KV_PAGES,
                    PAGE_SIZE,
                    PAGE_BYTES,
                    ROW_BYTES,
                    SCALE_DIM,
                    FULL,
                    FP8,
                    HAS_SCALE,
                    FP8_MAX,
                )
                bits = bits & (bits - 1)


def _launch_blocks(n, words, full):
    if words:
        return min(n, 65535)
    if not full and n >= 16:
        return min(((n + 3) // 4) * 4, 65535)
    return min(n * 8, 65535)


_C4_INIT_LOCK = RLock()

_C4_BINDING_SOURCE = r"""
// The caller verifies the actual compiler-emitted _launch signature before
// this block is inserted. Only the compiler owns the device argument packet.
namespace c4_bound {
namespace py = pybind11;
using Shapes = std::vector<std::vector<int64_t>>;
constexpr int input_count = 9, pointer_count = 10, option_count = 14;
static constexpr char capsule_name[] = "flaggems.ascend.c4.bound";
struct Layout {
    explicit Layout(const at::Tensor &tensor)
        : device(tensor.device()), dtype(tensor.scalar_type()), keys(tensor.key_set()),
          requires_grad(tensor.requires_grad()), sizes(tensor.sizes().vec()),
          strides(tensor.strides().vec()) {}
    c10::Device device;
    at::ScalarType dtype;
    c10::DispatchKeySet keys;
    bool requires_grad;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
};

struct Layouts {
    c10::impl::LocalDispatchKeySet tls = c10::impl::tls_local_dispatch_key_set();
    bool grad_mode = at::GradMode::is_enabled();
    std::vector<Layout> tensors;
};

static bool concrete(const at::Tensor &t) {
    return t.layout() == c10::kStrided && !t.unsafeGetTensorImpl()->has_symbolic_sizes_strides();
}
static bool matches(const Layout &layout, const at::Tensor &tensor) {
    return concrete(tensor) && tensor.device() == layout.device &&
           tensor.scalar_type() == layout.dtype && tensor.key_set() == layout.keys &&
           tensor.requires_grad() == layout.requires_grad && tensor.sizes().equals(layout.sizes) &&
           tensor.strides().equals(layout.strides);
}

struct Plan {
    const py::str registered{"TRITON_PROFILER_REGISTERED"};
    py::object owner, options, profiler_state;
    Layouts layouts;
    bool typed_cache = false;
    const void *function = nullptr;
    std::array<int, 3> grid{};
    int64_t device = -1;
    float eps = 0.f;
    std::string kernel_name;
    std::vector<int> kinds;
};

static void destroy(PyObject *capsule) {
    delete static_cast<Plan *>(PyCapsule_GetPointer(capsule, capsule_name));
}

static PyObject *attempt(PyObject *capsule, PyObject *const *args, Py_ssize_t argc) {
    if (argc != pointer_count + option_count) {
        PyErr_SetString(PyExc_TypeError, "invalid C4 argument count");
        return nullptr;
    }
    Plan *plan = static_cast<Plan *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!plan) return nullptr;
    try {
        for (int i = 0; i < option_count; ++i) {
            PyObject *a = args[pointer_count + i], *b = PyTuple_GET_ITEM(plan->options.ptr(), i);
            if (a == b) continue;
            if (Py_TYPE(a) != Py_TYPE(b)) Py_RETURN_FALSE;
            const int equal = PyObject_RichCompareBool(a, b, Py_EQ);
            if (equal < 0) return nullptr;
            if (!equal) Py_RETURN_FALSE;
        }
        const bool scale = PyTuple_GET_ITEM(plan->options.ptr(), option_count - 1) == Py_True &&
                           args[input_count] != Py_None;
        if (scale != (PyTuple_GET_ITEM(plan->options.ptr(), option_count) == Py_True))
            Py_RETURN_FALSE;
        const int n = input_count + scale;
        const auto tls = c10::impl::tls_local_dispatch_key_set();
        const Layouts &layouts = plan->layouts;
        if (layouts.tensors.size() != static_cast<size_t>(n) ||
            tls.included_ != layouts.tls.included_ || tls.excluded_ != layouts.tls.excluded_ ||
            at::GradMode::is_enabled() != layouts.grad_mode)
            Py_RETURN_FALSE;
        auto registered =
            PyDict_GetItemWithError(plan->profiler_state.ptr(), plan->registered.ptr());
        if (!registered && PyErr_Occurred()) return nullptr;
        if (registered != Py_False) Py_RETURN_FALSE;
        std::array<void *, pointer_count> ptrs{};
        for (int i = 0; i < n; ++i) {
            if (reinterpret_cast<PyObject *>(Py_TYPE(args[i])) != THPVariableClass) Py_RETURN_FALSE;
            for (int j = 0; j < i; ++j) {
                if (args[i] == args[j]) Py_RETURN_FALSE;
            }
            const at::Tensor &tensor = THPVariable_Unpack(args[i]);
            if (!matches(layouts.tensors[i], tensor)) Py_RETURN_FALSE;
            // A BF16 cache word view needs an even byte offset even for a freshly
            // wrapped storage whose allocation address itself is not naturally aligned.
            if (i == 7 && plan->typed_cache && (tensor.element_size() & 1) &&
                (tensor.storage_offset() & 1))
                Py_RETURN_FALSE;
            ptrs[i] = const_cast<void *>(tensor.const_data_ptr());
            if (!ptrs[i] || (reinterpret_cast<uintptr_t>(ptrs[i]) & 15u)) Py_RETURN_FALSE;
        }
        if (!scale) ptrs[input_count] = ptrs[0];
        // These predicates run before any submission. A guard query failure lets
        // the public path call the unmodified launcher and report its normal error.
        rtStream_t stream{};
        std::optional<c10_npu::NPUStream> current;
        try {
            if (__MsprofFlagL0 || __MsprofFlagL1 || torch::profiler::impl::profilerEnabled())
                Py_RETURN_FALSE;
            current.emplace(c10_npu::getCurrentNPUStream());
            if (current->device_index() != plan->device || current->isSyncLaunchStream() ||
                !OpApiGetTaskQueueEnable())
                Py_RETURN_FALSE;
            stream = current->stream(false);
        } catch (const std::exception &) {
            Py_RETURN_FALSE;
        }
        // FlagTree snapshots tensorShapes only when its L1 flag was active on
        // the submitting thread. This branch just observed both flags inactive.
        // The queued [=] closure copies the empty vector exactly as in launch().
        Shapes empty_shapes;
        _launch(&*current, plan->kernel_name.c_str(), plan->function, stream, plan->grid[0],
                plan->grid[1], plan->grid[2], empty_shapes, plan->kinds, ptrs[0], ptrs[1], ptrs[2],
                ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7], ptrs[8], ptrs[9], plan->eps);
        if (PyErr_Occurred()) return nullptr;
        // Setter in the vendor __call__ maps this generator's Py_RETURN_NONE to False.
        if (PyDict_SetItem(plan->profiler_state.ptr(), plan->registered.ptr(), Py_False) < 0)
            return nullptr;
        Py_RETURN_TRUE;
    } catch (py::error_already_set &err) {
        err.restore();
    } catch (const std::exception &err) {
        PyErr_SetString(PyExc_RuntimeError, err.what());
    }
    return nullptr;
}

static PyMethodDef method = {"attempt", reinterpret_cast<PyCFunction>(attempt), METH_FASTCALL,
                             nullptr};

static PyObject *bind(PyObject *module, PyObject *args) {
    if (PyTuple_GET_SIZE(args) != 8) Py_RETURN_NONE;
    auto item = [args](int i) {
        return py::reinterpret_borrow<py::object>(PyTuple_GET_ITEM(args, i));
    };
    try {
        auto owner = item(0), grid = item(1), eps = item(2), device = item(3), examples = item(4);
        auto options = item(5), prof = item(6), typed = item(7);
        auto runner = owner.attr("run");
        if (runner.attr("launch").attr("__self__").ptr() != module ||
            !PyTuple_CheckExact(examples.ptr()) || !PyBool_Check(typed.ptr()) ||
            !PyLong_CheckExact(device.ptr()) || !PyFloat_CheckExact(eps.ptr()) ||
            !PyTuple_CheckExact(options.ptr()) ||
            PyTuple_GET_SIZE(options.ptr()) != option_count + 1 ||
            !PyTuple_CheckExact(grid.ptr()) || PyTuple_GET_SIZE(grid.ptr()) != 3 ||
            !PyDict_CheckExact(prof.ptr()))
            Py_RETURN_NONE;
        for (int i = 0; i < option_count; ++i) {
            auto v = PyTuple_GET_ITEM(options.ptr(), i);
            if (!PyBool_Check(v) && !PyLong_CheckExact(v) && !PyFloat_CheckExact(v)) Py_RETURN_NONE;
        }
        if (!PyBool_Check(PyTuple_GET_ITEM(options.ptr(), option_count - 1)) ||
            !PyBool_Check(PyTuple_GET_ITEM(options.ptr(), option_count)))
            Py_RETURN_NONE;
        auto meta = owner.attr("packed_metadata");
        if (!PyDict_CheckExact(meta.ptr())) Py_RETURN_NONE;
        auto name = PyDict_GetItemString(meta.ptr(), "kernel_name");
        if (!name || !PyUnicode_CheckExact(name)) Py_RETURN_NONE;
        auto p = std::make_unique<Plan>();
        p->owner = owner;
        p->options = options;
        p->profiler_state = prof;
        p->typed_cache = (typed.ptr() == Py_True);
        const Py_ssize_t n = PyTuple_GET_SIZE(examples.ptr());
        if (n != input_count + (PyTuple_GET_ITEM(options.ptr(), option_count) == Py_True))
            Py_RETURN_NONE;
        p->layouts.tensors.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            auto t = PyTuple_GET_ITEM(examples.ptr(), i);
            if (reinterpret_cast<PyObject *>(Py_TYPE(t)) != THPVariableClass) Py_RETURN_NONE;
            const auto &tensor = THPVariable_Unpack(t);
            if (!concrete(tensor)) Py_RETURN_NONE;
            p->layouts.tensors.emplace_back(tensor);
        }
        auto fn = owner.attr("function");
        if (!PyLong_CheckExact(fn.ptr())) Py_RETURN_NONE;
        p->function = PyLong_AsVoidPtr(fn.ptr());
        if (PyErr_Occurred()) return nullptr;
        if (!p->function) Py_RETURN_NONE;
        p->kernel_name = py::cast<std::string>(py::handle(name));
        p->device = py::cast<int64_t>(device);
        p->eps = static_cast<float>(PyFloat_AS_DOUBLE(eps.ptr()));
        for (int i = 0; i < 3; ++i) {
            auto dim = PyTuple_GET_ITEM(grid.ptr(), i);
            if (!PyLong_CheckExact(dim)) Py_RETURN_NONE;
            p->grid[i] = py::cast<int>(py::handle(dim));
            if (p->grid[i] <= 0) Py_RETURN_NONE;
        }
        // The original launcher copies tensor_kinds unconditionally, even when
        // profiling is disabled on submission. Keep the compiler's full list.
        auto k = PyDict_GetItemString(meta.ptr(), "tensor_kinds");
        if (k && k != Py_None) {
            if (!PyList_CheckExact(k) && !PyTuple_CheckExact(k)) Py_RETURN_NONE;
            for (auto x : py::reinterpret_borrow<py::sequence>(k)) {
                if (!PyLong_CheckExact(x.ptr())) Py_RETURN_NONE;
                p->kinds.push_back(py::cast<int>(x));
            }
        }
        py::object capsule =
            py::reinterpret_steal<py::object>(PyCapsule_New(p.get(), capsule_name, destroy));
        if (!capsule) return nullptr;
        p.release();
        return PyCFunction_New(&method, capsule.ptr());
    } catch (py::error_already_set &err) {
        err.restore();
    } catch (const std::exception &err) {
        PyErr_SetString(PyExc_RuntimeError, err.what());
    }
    return nullptr;
}
} // namespace c4_bound
"""


_C4_QUEUE_ABI = r"""
#include <functional>
#include <type_traits>
using C4Submit = void (*)(const std::string&, const std::function<int()>&,
                          bool, c10_npu::NPUStream*);
static_assert(std::is_same_v<decltype(&at_npu::native::OpCommand::RunOpApiV3), C4Submit>);
static_assert(std::is_same_v<decltype(c10_npu::getCurrentNPUStream().stream(false)), rtStream_t>);
"""


def _queue_source(source):
    """Extend only the known C4 stub, preserving its launch closure and regular entry."""
    pointers = ", ".join(f"void* arg{i}" for i in range(10))
    sig = (
        "static void _launch(const char* kernelName, const void* func, "
        "rtStream_t stream, int gridX, int gridY, int gridZ, "
        "std::vector<std::vector<int64_t>> &tensorShapes, std::vector<int> &tensorKinds, "
        + pointers
        + ", float arg10) {"
    )
    header = '#include "precompiled.h"'
    methods = "static PyMethodDef ModuleMethods[] = {"
    py_entry = "static PyObject* launch(PyObject* self, PyObject* args) {"
    forwarded = ", ".join(f"ptr_info{i}.dev_ptr" for i in range(10))
    py_submit = (
        "  _launch(kernelName, function, stream, gridX, gridY, gridZ, "
        f"tensorShapes, tensorKinds, {forwarded}, _arg10);"
    )
    cmd = "at_npu::native::OpCommand cmd;\n    cmd.Name(name.c_str()).SetCustomHandler(launch_call).Run();"
    required = (
        sig,
        header,
        methods,
        py_entry,
        py_submit,
        "Py_RETURN_NONE;",
        cmd,
        "MsprofRegisterCallback(8, ProfCtrlHandle);",
        "auto launch_call = [=]() -> rtError_t",
    )
    if "#define __CCE_ENABLE_PRINT__" in source or any(
        source.count(s) != 1 for s in required
    ):
        return None
    source = source.replace(
        header,
        header + "\n#include <array>\n#include <memory>\n#include <optional>\n"
        "#include <ATen/core/grad_mode.h>\n#include <c10/core/impl/LocalDispatchKeySet.h>\n"
        "#include <torch/csrc/autograd/python_variable.h>\n"
        "#include <torch/csrc/profiler/api.h>\n"
        "#include <torch_npu/csrc/core/npu/NPUStream.h>\n",
    )
    source = source.replace(
        sig,
        "extern uint32_t OpApiGetTaskQueueEnable();\n"
        + sig.replace(
            "static void _launch(",
            "static void _launch(c10_npu::NPUStream* c4_stream, ",
        ),
    )
    source = source.replace(
        cmd,
        "if (c4_stream && !__MsprofFlagL0 && !__MsprofFlagL1 && "
        "!torch::profiler::impl::profilerEnabled()) {\n"
        "    at_npu::native::OpCommand::RunOpApiV3(name, std::move(launch_call), false, c4_stream);\n"
        "    return;\n"
        "}\n" + cmd,
    )
    source = source.replace(
        py_submit,
        py_submit.replace("_launch(", "_launch(nullptr, "),
    )
    return source.replace(
        methods,
        _C4_BINDING_SOURCE
        + "\n"
        + methods
        + '\n  {"c4_bind", c4_bound::bind, METH_VARARGS, nullptr},',
    )


def _scoped_function(fn, **bindings):
    scoped = FunctionType(
        fn.__code__,
        dict(fn.__globals__, **bindings),
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    scoped.__kwdefaults__ = fn.__kwdefaults__
    return scoped


@lru_cache(maxsize=1)
def _forwards_launch(call):
    """Probe the ordinary launcher branch without submitting work or setting profiler state."""

    class Forwarded(Exception):
        pass

    def stop(*args):
        raise Forwarded(*args)

    # Grid, stream, function, metadata, launch metadata and two hooks precede
    # the C4 arguments. A different calling convention must use Triton.
    args = tuple(object() for _ in range(9 + len(_c4_kernel.arg_names)))
    probe = SimpleNamespace(
        compile_only=False,
        enable_msprof_register_tensor=False,
        metadata=SimpleNamespace(debug_enabled=False),
        launch=stop,
    )
    try:
        call(probe, *args)
    except Forwarded as forwarded:
        actual = forwarded.args
        return len(actual) == len(args) and all(a is b for a, b in zip(actual, args))
    except Exception:
        return False
    return False


@lru_cache(maxsize=1)
def _owned_initializer():
    """Scope the optional host optimization to this JIT function.

    The launcher and compiler interfaces are private. Unknown implementations
    keep the original Triton initialization and submission paths.
    """
    try:
        from _xxsubinterpreters import get_current, get_main

        if (
            sys.implementation.name != "cpython"
            or sys.version_info < (3, 10)
            or get_current() != get_main()
            or sysconfig.get_config_var("Py_GIL_DISABLED")
        ):
            return None
        import torch_npu
        from triton.backends.ascend import driver as npu_driver
        from triton.compiler.compiler import CompiledKernel
        from triton.runtime import driver
        from triton.runtime.jit import JITFunction

        launcher_cls = npu_driver.NPULauncher
        if (
            driver.active.launcher_cls is not launcher_cls
            or type(_c4_kernel) is not JITFunction
            or not callable(_c4_kernel._do_compile)
            or launcher_cls.__new__ is not object.__new__
        ):
            return None

        # Only substitute dependencies actually resolved by these functions.
        # Keep the compiler and launcher in charge of their own initialization.
        canonical = npu_driver.make_npu_launcher_stub
        native_build = npu_driver._build_npu_ext
        get_backend = npu_driver.get_backend_func
        dependencies = (
            (CompiledKernel._init_handles, "driver", driver),
            (launcher_cls.__init__, "make_npu_launcher_stub", canonical),
            (canonical, "_build_npu_ext", native_build),
            (native_build, "get_backend_func", get_backend),
        )
        for fn, name, value in dependencies:
            if (
                name not in fn.__code__.co_names
                or fn.__globals__.get(name) is not value
            ):
                return None

        inspect.signature(CompiledKernel._init_handles).bind(None)
        inspect.signature(launcher_cls.__init__).bind(None, None, None)
        inspect.signature(canonical).bind(None, None, False)
        inspect.signature(native_build).bind(
            None, None, None, kernel_launcher="torch", precompile=False
        )
        call = launcher_cls.__call__
        if not _forwards_launch(call):
            return None

        # FlagTree keys the extension by wrapper text. Versions namespace the
        # binary cache only. The installed headers determine ABI compatibility.
        stack = tuple(
            getattr(pkg, "__version__", None) for pkg in (torch, torch_npu, triton)
        )
        # The plugin header also pulls in unrelated ATen APIs that may be
        # absent. Verify the one forward declaration used by the wrapper.
        include = Path(torch_npu.__file__).parent / "include"
        header = include / "third_party/op-plugin/op_plugin/utils/op_api_common_base.h"
        if not re.search(
            r"^\s*TORCH_NPU_API\s+uint32_t\s+OpApiGetTaskQueueEnable\s*\(\s*\)\s*;",
            header.read_text(encoding="utf-8"),
            re.MULTILINE,
        ):
            return None
    except (AttributeError, ImportError, KeyError, OSError, ValueError, TypeError):
        return None

    def make_launcher(*args, **kwargs):
        if len(args) != 2 or kwargs or launcher_cls.__call__ is not call:
            return launcher_cls(*args, **kwargs)
        src, metadata = args
        probe_handles = []

        def choose_stub(*args, **kwargs):
            if len(args) != 3 or kwargs:
                return canonical(*args, **kwargs)
            header, source, debug = args
            modified = (
                _queue_source(source)
                if isinstance(source, str)
                and not (debug or getattr(metadata, "debug_enabled", False))
                else None
            )
            if modified is not None:
                modified += _C4_QUEUE_ABI + f"\n// C4 dependencies {stack!a}\n"
                try:
                    # Keep compiler options local to the C4 host wrapper.
                    def backend(key, *a, **kw):
                        result = get_backend(key, *a, **kw)
                        if key == "get_cc_cmd" and not kw.get("build_pch", True):
                            return [*result, "-O3", "-g0"]
                        return result

                    local_build = _scoped_function(
                        native_build, get_backend_func=backend
                    )

                    def build(*a, **kw):
                        kw["precompile"] = False
                        return local_build(*a, **kw)

                    private = _scoped_function(canonical, _build_npu_ext=build)
                    path = private(header, modified, debug)
                    # Resolve dynamic symbols without calling PyInit or installing
                    # a profiler callback. Only the original initializer imports.
                    probe_handles.append(
                        ctypes.CDLL(path, mode=os.RTLD_NOW | os.RTLD_LOCAL)
                    )
                    return path
                except (
                    AttributeError,
                    KeyError,
                    TypeError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    subprocess.SubprocessError,
                ) as exc:
                    logger.debug("Optional C4 queue launcher unavailable: %s", exc)
            return canonical(header, source, debug)

        launcher = launcher_cls.__new__(launcher_cls)
        init = _scoped_function(
            launcher_cls.__init__, make_npu_launcher_stub=choose_stub
        )
        init(launcher, src, metadata)
        return launcher

    class Active:
        launcher_cls = staticmethod(make_launcher)

        def __getattr__(self, key):
            return getattr(driver.active, key)

    scoped_init = _scoped_function(
        CompiledKernel._init_handles, driver=SimpleNamespace(active=Active())
    )

    def attach(kernel):
        if (
            type(kernel) is CompiledKernel
            and getattr(kernel, "module", True) is None
            and getattr(kernel, "_run", True) is None
            and getattr(getattr(kernel, "src", None), "fn", None) is _c4_kernel
            and "_init_handles" not in vars(kernel)
            and _cache.enabled()
        ):
            kernel._init_handles = partial(scoped_init, kernel)

    return attach


class _OwnedDispatch:
    def __init__(self, inner):
        self.inner = inner

    compile_hook_installed = False

    def __getitem__(self, grid):

        def run(*args, **kwargs):
            # Only cold dispatch reaches this wrapper. Serialize first use
            # across threads and keep Triton's original run and hook ordering.
            with _C4_INIT_LOCK:
                if not self.compile_hook_installed:
                    attach = _owned_initializer()
                    if attach is not None and "_do_compile" not in vars(_c4_kernel):
                        compile_kernel = _c4_kernel._do_compile

                        def compile_and_attach(*args, **kwargs):
                            kernel = compile_kernel(*args, **kwargs)
                            attach(kernel)
                            return kernel

                        _c4_kernel._do_compile = compile_and_attach
                    self.compile_hook_installed = True
                return self.inner[grid](*args, **kwargs)

        return run


class _C4Kernel:
    def __getitem__(self, grid):
        def submit(*args):
            cache = args[7]
            full = args[-4]
            use_words = (
                full
                and grid[0] >= 32
                and cache.shape[-1] % 2 == 0
                and cache.stride(-1) == 1
                and cache.storage_offset() % 2 == 0
                and all(s % 2 == 0 for s in cache.stride()[:-1])
                and not ((args[-7] | args[-6]) & 1)
            )
            if use_words:
                args = (*args[:7], cache.view(torch.bfloat16), *args[8:])
            return _c4_kernel[(_launch_blocks(grid[0], use_words, full),)](
                *args, num_stages=1, num_warps=4, multibuffer=False
            )

        return submit


def _profiled_address(shape):
    # CANN's launcher asks pointer arguments for their shape if a profiler is
    # attached after compilation. Preserve that metadata without holding tensors.
    class Address(int):
        __slots__ = ()

        def size(self):
            return shape

    return Address


class _AscendCompiled:
    def __init__(self, compiled, tensors, full):
        self.full = full
        self.compiled = compiled
        self.src = compiled.src
        self.device = tensors[0].get_device()
        shapes = [t.shape for t in tensors]
        self.words = compiled.src.signature["Cache"] == "*bf16"
        raw_cache = tensors[7].view(torch.uint8)
        shapes[7] = (raw_cache.view(torch.bfloat16) if self.words else raw_cache).shape
        if len(shapes) == 9:
            shapes.append(shapes[0])
        self.address_types = tuple(map(_profiled_address, shapes))

    def __getitem__(self, grid):
        grid = (_launch_blocks(grid[0], self.words, self.full), 1, 1)
        compiled = self.compiled
        run = compiled.run
        function = compiled.function
        metadata = compiled.packed_metadata
        device = self.device
        types = self.address_types

        last_arguments = None

        def launch(*args):
            nonlocal last_arguments
            # Only pointer values and shape carriers are cached. The caller
            # rechecks current data pointers, type, layout and device each time.
            addresses = args[: len(types)]
            previous = last_arguments
            if previous is None or addresses != previous[0]:
                carriers = tuple(t(ptr) for t, ptr in zip(types, addresses))
                previous = (addresses, carriers + args[len(types) :])
                last_arguments = previous
            run(
                *grid,
                _npu_getCurrentRawStreamNoWait(device),
                function,
                metadata,
                None,
                None,
                None,
                *previous[1],
            )

        launch.grid = grid
        return launch


def _bind_owned_plan(compiled, tensors, grid, options, spec, device):
    src = compiled.src
    signature = tuple(src.signature.values())
    if (
        src.fn is not _c4_kernel
        or tuple(src.signature) != tuple(_c4_kernel.arg_names)
        or len(signature) != 38
        or any(not isinstance(x, str) or not x.startswith("*") for x in signature[:10])
        or signature[10] != "fp32"
        or any(x != "constexpr" for x in signature[11:])
        or len(spec) != 28
        or type(spec[0]) is not float
    ):
        return None
    runner = compiled.run
    module = getattr(runner.launch, "__self__", None)
    binder = getattr(module, "c4_bind", None)
    if (
        binder is None
        or not _forwards_launch(type(runner).__call__)
        or runner.metadata is not compiled.metadata
        or getattr(runner.metadata, "debug_enabled", False)
    ):
        return None
    from triton.backends.ascend import utils

    submit = binder(
        compiled,
        grid,
        spec[0],
        device,
        tensors,
        options,
        vars(utils),
        src.signature["Cache"] == "*bf16",
    )
    if submit is None:
        return None
    return (
        submit,
        compiled,
        runner,
        runner.launch,
        runner.metadata,
        type(runner).__call__,
    )


class _AscendCache(_C4LaunchCache):
    host_plan = None

    def enabled(self):
        try:
            knobs = triton.knobs
            hooks = knobs.runtime
            enter = hooks.launch_enter_hook
            end = hooks.launch_exit_hook
            prism = sys.modules.get("flagtree._flagprism")
            return (
                self.guards is not None
                and _npu_getCurrentRawStreamNoWait is not None
                and not (prism is not None and getattr(prism, "_components", True))
                and not _c4_kernel.pre_run_hooks
                and not _c4_kernel.debug
                and not hooks.debug
                and not hooks.jit_cache_hook
                and not hooks.jit_post_compile_hook
                and type(enter) is _HOOK_CHAIN
                and type(end) is _HOOK_CHAIN
                and not enter.calls
                and not end.calls
                and not getattr(hooks, "add_stages_inspection_hook", False)
                and not getattr(knobs.compilation, "instrumentation_mode", False)
            )
        except AttributeError:
            return False

    def remember(self, tensors, options, compiled, grid, args):
        runner = getattr(compiled, "run", None)
        if (
            getattr(runner, "compile_only", True)
            or getattr(runner, "enable_msprof_register_tensor", True)
            or getattr(compiled.metadata, "debug_enabled", False)
        ):
            return
        previous = self.plan
        super().remember(
            tensors, options, _AscendCompiled(compiled, tensors, args[-4]), grid, args
        )
        plan = self.plan
        if plan is previous or plan is None or self.pointer_range_32:
            return
        saved, guard, device, launch, spec = plan
        # A DLPack view can have an odd storage base but an aligned effective
        # pointer. TensorGuards checks sizes and strides, while dtype-view
        # eligibility also depends on the cache's byte offset.
        parity = (tensors[7].element_size() * tensors[7].storage_offset()) & 1

        def guard_cache_layout(*current):
            cache = current[7]
            byte_parity = (cache.element_size() * cache.storage_offset()) & 1
            return byte_parity == parity and guard(*current)

        checked_plan = (saved, guard_cache_layout, device, launch, spec)
        if self.plan is not plan:
            return
        self.plan = plan = checked_plan
        try:
            host = _bind_owned_plan(
                compiled, tensors, launch.grid, saved[1], spec, device
            )
        except (
            AttributeError,
            ImportError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            subprocess.SubprocessError,
        ) as exc:
            # The first validated C4 launch has already been submitted.
            logger.debug("Optional Ascend C4 host module unavailable: %s", exc)
            host = None
        if self.plan is plan:
            self.host_plan = host


_entry = _OwnedDispatch(_C4Kernel())
_cache = _AscendCache()


def fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl(
    state_cache: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    kv_cache_block_size: int,
    kv_block_stride: int,
    head_size: int = 512,
    state_width: int = 1024,
    rope_head_dim: int = 64,
    fp8_max: float = 448.0,
    quant_block: int = 64,
    token_stride: int = 576,
    scale_dim: int = 8,
    compress_ratio: int = 4,
    overlap: bool = True,
    store_full_kv: bool = False,
    store_full_fp8: bool = False,
    fp8_scale: torch.Tensor | None = None,
) -> None:
    """Compress C4 windows and insert the packed or full cache row on Ascend."""
    logger.debug("GEMS_ASCEND FUSED_KV_COMPRESS_NORM_ROPE_INSERT_SPARSE_ATTN_CUTEDSL")

    plan = _cache.plan
    if plan is not None and _cache.enabled():
        bound = _cache.host_plan
        if bound is not None:
            # Check live launcher attributes in Python, where attribute loads
            # specialize. The capsule owns the kernel and validates each tensor.
            host, compiled, runner, launcher, metadata, forward = bound
            if (
                compiled.run is runner
                and type(runner).__call__ is forward
                and runner.launch is launcher
                and runner.compile_only is False
                and runner.enable_msprof_register_tensor is False
                and runner.metadata is metadata
                and not getattr(metadata, "debug_enabled", False)
                and host(
                    state_cache,
                    token_to_req_indices,
                    positions,
                    slot_mapping,
                    block_table,
                    rms_norm_weight,
                    cos_sin_cache,
                    k_cache,
                    kv_slot_mapping,
                    fp8_scale,
                    block_size,
                    rms_norm_eps,
                    kv_cache_block_size,
                    head_size,
                    state_width,
                    rope_head_dim,
                    fp8_max,
                    quant_block,
                    token_stride,
                    scale_dim,
                    compress_ratio,
                    overlap,
                    store_full_kv,
                    store_full_fp8,
                )
            ):
                return
        else:
            has_scale = store_full_fp8 and fp8_scale is not None
            options = (
                block_size,
                rms_norm_eps,
                kv_cache_block_size,
                head_size,
                state_width,
                rope_head_dim,
                fp8_max,
                quant_block,
                token_stride,
                scale_dim,
                compress_ratio,
                overlap,
                store_full_kv,
                store_full_fp8,
                has_scale,
            )
            tensors = (
                state_cache,
                token_to_req_indices,
                positions,
                slot_mapping,
                block_table,
                rms_norm_weight,
                cos_sin_cache,
                k_cache,
                kv_slot_mapping,
            )
            if has_scale:
                tensors += (fp8_scale,)
            (types, saved), guard, device, launch, args = plan
            if (
                tuple(map(type, options)) == types
                and options == saved
                and tuple(map(type, tensors)) == (torch.Tensor,) * len(tensors)
                and guard(*tensors)
                and _npu_getDevice() == device
            ):
                pointers = tuple(map(torch.Tensor.data_ptr, tensors))
                if reduce(or_, pointers) % 16 == 0:
                    if not has_scale:
                        pointers += (pointers[0],)
                    launch(*pointers, *args)
                    return

    _dispatch_c4(
        state_cache,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        rms_norm_weight,
        rms_norm_eps,
        cos_sin_cache,
        k_cache,
        kv_slot_mapping,
        kv_cache_block_size,
        head_size,
        state_width,
        rope_head_dim,
        fp8_max,
        quant_block,
        token_stride,
        scale_dim,
        compress_ratio,
        overlap,
        store_full_kv,
        store_full_fp8,
        fp8_scale,
        tuned_kernel=_entry,
        launch_cache=_cache,
    )


__all__ = ["fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl"]
