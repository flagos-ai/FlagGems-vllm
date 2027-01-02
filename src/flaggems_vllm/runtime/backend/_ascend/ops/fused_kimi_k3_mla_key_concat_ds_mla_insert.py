# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import os
import subprocess
from functools import lru_cache, partial, reduce
from operator import or_
from pathlib import Path
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    _ascend_fma,
    _ascend_rotated_tail_bytes,
    _fixed_kernel,
    _prefill,
    _prefill_kernel,
)
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

if has_triton_tle_attrs(("dsa.insert_slice", "dsa.extract_slice")):
    import triton.experimental.tle.language as tle
else:
    tle = None

logger = logging.getLogger(__name__)


@triton.jit
def _cache_fp8(x, raw):
    # Encode a power-of-two-scaled FP16 or BF16 group. Retain the sign
    # of zeros and input NaNs even on targets that canonicalize BF16.
    bits = x.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    if raw.dtype == tl.bfloat16:
        # Conversion and division may canonicalize a NaN. Recover the
        # original sign of a negative BF16 NaN before narrowing the byte.
        word = raw.to(tl.int16, bitcast=True).to(tl.int32) << 16
        neg_nan = word & (0x7F800000 - (word & 0x7FFFFFFF))
        sign = bits | neg_nan
    else:
        sign = bits
    # The positive scale is at least peak / 448. Finite results never
    # exceed 448 and an infinite peak yields only signed zeros or NaNs.
    # Use the next FP8 code (127) as the sentinel for every NaN.
    clamped = tl.minimum(mag, 0x43F00000)
    # Subnormals round at a fixed spacing of 2**-9. For normals,
    # the distance of the IEEE word from 2**-7 gives the FP8 index
    # in units of 2**20. The word difference is exact in FP32 for
    # power-of-two-scaled FP16 or BF16 (>=13 trailing zero bits).
    value = clamped.to(tl.float32, bitcast=True)
    normal = (clamped - 0x3C000000).to(tl.float32)
    sub = value * 536870912.0  # 2**(20 + 9)
    # The two linear functions agree in the first normal bin.
    # Below it sub <= 8 units. Above it normal is the smaller one.
    units = tl.minimum(tl.maximum(normal, 8388608.0), sub)
    # FP32 spacing at 2**43 is 2**20. Round once, to nearest even.
    # The sign offset is even, so it does not affect ties to even.
    bias = (0x55000000 | ((sign >> 24) & 0x80)).to(tl.float32, bitcast=True)
    payload = (units + bias).to(tl.int32, bitcast=True)
    return payload.to(tl.uint8)


@triton.jit
def _write_cache_prefix(latent, payload, row):
    col = tl.arange(0, 512)
    raw = tl.reshape(tl.load(latent + col), (4, 128))
    if latent.dtype.element_ty == tl.bfloat16:
        word = raw.to(tl.int16, bitcast=True).to(tl.int32) << 16
        groups = word.to(tl.float32, bitcast=True)
    else:
        groups = raw.to(tl.float32)
    # Magnitude words are monotone and expand to exact FP32 integers
    # (at least 13 trailing zeros). A NaN outranks infinity even when
    # the floating-point maximum would ignore NaNs.
    mag = groups.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    peak = tl.max(mag.to(tl.float32), 1).to(tl.int32)
    # Subtract the exponent contribution of 2**8 and carry only for
    # a mantissa strictly greater than 1.75. Avoid signed overflow.
    # 448 is 1.75 * 2**8. The smallest power above 1e-4 is 2**-13.
    rounded = tl.maximum(peak - (0x04000000 - 0x1FFFFF), 0x39000000) & 0x7F800000
    # An all-finite group has a normal scale. Propagate an infinite
    # maximum and store the canonical quiet NaN for any NaN maximum.
    special = ((0x7F7FFFFF - peak) >> 31) & 0x7F800000
    quiet = ((0x7F800000 - peak) >> 31) & 0x00400000
    scale_bits = rounded | special | quiet
    scale = scale_bits.to(tl.float32, bitcast=True)
    fp8 = _cache_fp8(groups / scale[:, None], raw)
    tl.store(payload + col, tl.reshape(fp8, (512,)))
    if row.dtype.element_ty == tl.uint8:
        shifts = 8 * tl.arange(0, 4)
        little = (scale_bits[:, None] >> shifts[None, :]).to(tl.uint8)
        tl.store(row + 512 + tl.arange(0, 16), tl.reshape(little, (16,)))
    else:
        tl.store(row + 128 + tl.arange(0, 4), scale_bits.to(tl.int32))


@triton.jit
def _two_sum(a, b):
    # Knuth's error-free transform. Each operation must round separately.
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


@triton.jit
def _outside(x):
    bits = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    # Code zero for either signed zero and for [2**-32, 2**32).
    # After biasing, these 64 consecutive exponents have zero in their
    # high three bits. This also distinguishes subnormals from zero.
    return tl.minimum(bits, ((bits - 0x2F800000) >> 29) & 7)


@triton.jit
def _bounded_fma(x, a, c):
    # With nonzero magnitudes in [2**-32, 2**32), the least possible
    # product bit is 2**-97, so every nonzero intermediate is normal.
    # Split a into 13 and 11 significant bits so both products are exact.
    high = (a.to(tl.int32, bitcast=True) & -2048).to(tl.float32, bitcast=True)
    p = x * a
    pe = x * (a - high) - (p - x * high)
    sh, sl = _two_sum(p, c)
    eh, el = _two_sum(sl, pe)
    # Round the exact residual to odd before the final RN32 addition.
    # A nonzero error on an even word moves one ULP toward the exact value.
    eb = eh.to(tl.int32, bitcast=True)
    delta = tl.where((eh < 0) == (el < 0), 1, -1)
    eo = tl.where((el != 0) & ((eb & 1) == 0), eb + delta, eb)
    result = sh + eo.to(tl.float32, bitcast=True)
    # With a zero product and a zero addend, only -0 + -0 gives -0.
    product_sign = x.to(tl.int32, bitcast=True) ^ a.to(tl.int32, bitcast=True)
    zero = (product_sign & c.to(tl.int32, bitcast=True) & -2147483648).to(
        tl.float32, bitcast=True
    )
    result = tl.where((p == 0) & (c == 0), zero, result)
    return result


@triton.jit
def _xy(bits, DT: tl.constexpr):
    if DT == tl.bfloat16:
        x = (bits << 16).to(tl.float32, bitcast=True)
        y = (bits & -65536).to(tl.float32, bitcast=True)
    else:
        x = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        y = (bits >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    return x, y


@triton.jit
def _pack(ev, od, DT: tl.constexpr):
    if DT == tl.bfloat16:
        # Mask the shifted low half before combining the two BF16 words.
        lo = ev.to(DT).to(tl.float32).to(tl.int32, bitcast=True)
        hi = od.to(DT).to(tl.float32).to(tl.int32, bitcast=True)
        return ((lo >> 16) & 65535) | (hi & -65536)
    a = ev.to(DT).to(tl.uint16, bitcast=True).to(tl.int32)
    b = od.to(DT).to(tl.uint16, bitcast=True).to(tl.int32)
    return (a & 65535) | (b << 16)


@triton.jit
def _pack_rotations(even, odd, DT: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr):
    R: tl.constexpr = H + 1
    words = tl.reshape(_pack(even, odd, DT), (ROWS, R, 32))
    query = tl.reshape(
        tle.dsa.extract_slice(words, (0, 0, 0), (ROWS, H, 32), (1, 1, 1)),
        (ROWS * H, 32),
    )
    rotated_key = tl.reshape(
        tle.dsa.extract_slice(words, (0, H, 0), (ROWS, 1, 32), (1, 1, 1)), (ROWS, 32)
    )
    return query, rotated_key


@triton.jit
def _rotate_block(
    q, key, cos, sin, DT: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr
):
    # Keep each shared K next to its H query rows in local memory.
    R: tl.constexpr = H + 1
    N: tl.constexpr = ROWS * R * 32
    values = tl.full((ROWS, R, 32), 0, tl.int32)
    values = tle.dsa.insert_slice(
        values, tl.reshape(q, (ROWS, H, 32)), (0, 0, 0), (ROWS, H, 32), (1, 1, 1)
    )
    values = tle.dsa.insert_slice(
        values, key[:, None, :], (0, H, 0), (ROWS, 1, 32), (1, 1, 1)
    )
    x, y = _xy(tl.reshape(values, (N,)), DT)

    # One reduction selects the rounding path. The phase can have
    # 16 significant bits with BF16 (8 + 16), or 13 with FP16
    # (11 + 13). Products are then exact in the bounded FP32 range.
    mask: tl.constexpr = 0xFF if DT == tl.bfloat16 else 0x7FF
    coeff = cos.to(tl.int32, bitcast=True) | sin.to(tl.int32, bitcast=True)
    phase = ((_outside(cos) | _outside(sin)) << 11) | (coeff & mask)
    data = tl.reshape((_outside(x) | _outside(y)) << 11, (ROWS, R, 32))
    # Every flag is in [0, 16383], exactly representable as FP32.
    mode = tl.max(tl.reshape(data | phase[:, None, :], (N,)).to(tl.float32), 0)
    cs = tl.reshape(tl.broadcast_to(cos[:, None, :], (ROWS, R, 32)), (N,))
    sn = tl.reshape(tl.broadcast_to(sin[:, None, :], (ROWS, R, 32)), (N,))
    neg = ((y * sn).to(tl.int32, bitcast=True) ^ -2147483648).to(
        tl.float32, bitcast=True
    )
    yc = y * cs
    if mode == 0:
        even = x * cs + neg
        odd = x * sn + yc
        query, rotated_key = _pack_rotations(even, odd, DT, H, ROWS)
        # Both products are exact, so K and the cache share the same tail.
        cached = rotated_key
    else:
        kx, ky = _xy(key, DT)
        if mode >= 2048:
            even = _ascend_fma(x, cs, neg)
            odd = _ascend_fma(x, sn, yc)
            cache_odd = _ascend_fma(ky, cos, kx * sin)
        else:
            even = _bounded_fma(x, cs, neg)
            odd = _bounded_fma(x, sn, yc)
            cache_odd = _bounded_fma(ky, cos, kx * sin)
        query, rotated_key = _pack_rotations(even, odd, DT, H, ROWS)
        # The cache writer contracts y*cos, the Q/K writer x*sin.
        high = cache_odd.to(DT).to(tl.uint16, bitcast=True).to(tl.int32)
        cached = (rotated_key & 65535) | (high << 16)
    return query, rotated_key, cached


@triton.jit(do_not_specialize=["work"])
def _ascend_prefill_kernel(
    Q,
    K_NOPE,
    K_PE,
    LATENT,
    OUT,
    CACHE,
    SLOTS,
    POS,
    TABLE,
    CACHE32,
    Q_S0: tl.constexpr,
    Q_S1: tl.constexpr,
    KN_S0: tl.constexpr,
    KN_S1: tl.constexpr,
    PE_S0: tl.constexpr,
    CACHE_S0: tl.constexpr,
    CACHE_S1: tl.constexpr,
    SLOT_S0: tl.constexpr,
    POS_S0: tl.constexpr,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    ROPE: tl.constexpr,
    ROWS: tl.constexpr,  # adjacent tokens per iteration
    HEAD_TILE: tl.constexpr,
    work,
):
    # Group zero also broadcasts the key and writes the cache. A negative
    # slot suppresses only cache stores. The Q and K writes are disjoint.
    DT: tl.constexpr = LATENT.dtype.element_ty
    groups: tl.constexpr = HEADS // HEAD_TILE
    tl.static_assert(groups > 0 and HEAD_TILE * groups == HEADS)
    tl.static_assert(ROWS == 1 or (ROWS == 2 and groups == 1 and ROPE))
    tl.static_assert((HEAD_TILE + 1) * ROWS <= 33)
    # Divide the iterations into contiguous ranges of near-equal size.
    n = tl.num_programs(0)
    pid = tl.program_id(0)
    start = pid * work // n
    end = (pid + 1) * work // n
    for item in range(start, end):
        if groups == 1:
            token = item.to(tl.int64) * ROWS
            group: tl.constexpr = 0
        else:
            t = item // groups
            group = item - t * groups
            token = t.to(tl.int64)
        d = tl.arange(0, 32)
        c = tl.arange(0, 64)[None, :]
        # ROWS == 2 requires consecutive token rows with no gap at a token boundary.
        h = group * HEAD_TILE + tl.arange(0, ROWS * HEAD_TILE)
        source = K_NOPE + token * (KN_S0 // 2) + h[:, None] * (KN_S1 // 2)
        out = OUT + (token * HEADS + h[:, None]) * 96

        if ROPE:
            ptr = Q + token * (Q_S0 // 2) + h[:, None] * (Q_S1 // 2) + 64 + d[None, :]
            q = tl.load(ptr)
        # Include the actual shared keys in the first group only.
        if group == 0:
            rows = token + tl.arange(0, ROWS)
            key = tl.load(K_PE + rows[:, None] * (PE_S0 // 2) + d[None, :])
        else:
            key = tl.full((ROWS, 32), 0, tl.int32)
        if ROPE:
            cos = tl.full((ROWS, 32), 0.0, tl.float32)
            sin = tl.full((ROWS, 32), 0.0, tl.float32)
            for j in tl.static_range(ROWS):
                pos = tl.load(POS + (token + j) * POS_S0)
                cj = tl.load(TABLE + pos * 64 + d)
                sj = tl.load(TABLE + pos * 64 + 32 + d)
                cos = tle.dsa.insert_slice(cos, cj[None, :], (j, 0), (1, 32), (1, 1))
                sin = tle.dsa.insert_slice(sin, sj[None, :], (j, 0), (1, 32), (1, 1))
            rotated, tail, cached = _rotate_block(q, key, cos, sin, DT, HEAD_TILE, ROWS)
            tl.store(ptr, rotated)
        else:
            tail = key
            cached = key
        # Overlap the plain K copy with the cache work.
        tl.store(out + c, tl.load(source + c))
        if group == 0:
            tail_rows = tl.reshape(
                tl.broadcast_to(tail[:, None, :], (ROWS, HEAD_TILE, 32)),
                (ROWS * HEAD_TILE, 32),
            )
            for block in range(groups):
                idx = block * HEAD_TILE + tl.arange(0, ROWS * HEAD_TILE)
                dst = OUT + (token * HEADS + idx[:, None]) * 96 + 64
                tl.store(dst + d[None, :], tail_rows)
            for z in tl.static_range(ROWS):
                slot = tl.load(SLOTS + (token + z) * SLOT_S0)
                # Test before address arithmetic, including for INT64_MIN.
                # CACHE_S0 accounts for the padding after each page.
                if (slot >> 63).to(tl.int32) == 0:
                    offset = slot * CACHE_S1 + slot // PAGE * (
                        CACHE_S0 - PAGE * CACHE_S1
                    )
                    row = CACHE32 + offset // 4
                    _write_cache_prefix(LATENT + (token + z) * 512, CACHE + offset, row)
                    # The tail starts after 512 payload and 16 scale bytes.
                    val = tle.dsa.extract_slice(cached, (z, 0), (1, 32), (1, 1))
                    tl.store(row + 132 + d, tl.reshape(val, (32,)))


prefill_kernel = libentry()(_ascend_prefill_kernel)


@triton.jit
def _byte_prefill_kernel(
    Q,
    K_NOPE,
    K_PE,
    LATENT,
    OUT,
    CACHE,
    SLOTS,
    POS,
    TABLE,
    Q_S0: tl.constexpr,
    Q_S1: tl.constexpr,
    KN_S0: tl.constexpr,
    KN_S1: tl.constexpr,
    PE_S0: tl.constexpr,
    CACHE_S0: tl.constexpr,
    CACHE_S1: tl.constexpr,
    SLOT_S0: tl.constexpr,
    POS_S0: tl.constexpr,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    ROPE: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    base,
):
    # Retain the generic Q/K work and its original grid, including split
    # launches and zero heads. Its cache task is replaced below so that
    # unaligned rows also preserve non-finite scales and signed NaNs.
    _prefill_kernel(
        Q,
        K_NOPE,
        K_PE,
        LATENT,
        OUT,
        CACHE,
        SLOTS,
        POS,
        TABLE,
        Q_S0,
        Q_S1,
        KN_S0,
        KN_S1,
        PE_S0,
        CACHE_S0,
        CACHE_S1,
        SLOT_S0,
        POS_S0,
        HEADS,
        PAGE,
        ROPE,
        False,
        HEAD_TILE,
        base,
    )
    tl.static_assert(HAS_CACHE)
    tasks: tl.constexpr = HEADS // HEAD_TILE + 1
    item = tl.program_id(0).to(tl.int64) + base
    token = item // tasks
    if item - token * tasks == tasks - 1:
        slot = tl.load(SLOTS + token * SLOT_S0)
        if (slot >> 63).to(tl.int32) == 0:
            page = slot // PAGE
            row = CACHE + page * CACHE_S0 + (slot - page * PAGE) * CACHE_S1
            _write_cache_prefix(LATENT + token * 512, row, row)
            key = K_PE + token * PE_S0
            if ROPE:
                tail = _ascend_rotated_tail_bytes(key, POS + token * POS_S0, TABLE)
            else:
                k = tl.load(key + tl.arange(0, 64)).to(tl.uint16, bitcast=True)
                tail = tl.interleave(k.to(tl.uint8), (k >> 8).to(tl.uint8))
            tl.store(row + 528 + tl.arange(0, 128), tail)


_byte_kernel = libentry()(_byte_prefill_kernel)


def _word_pointers(tensors):
    q, nope, pe, latent, out, cache, slots, pos, table = tensors
    # Metadata-only views. Keep a byte alias for the FP8 payload, and a word
    # alias for the four scales and 64-element tail in the same allocation.
    return (
        q.view(torch.int32),
        nope.view(torch.int32),
        pe.view(torch.int32),
        latent,
        out.view(torch.int32),
        cache,
        slots,
        pos,
        table,
        cache.view(torch.int32),
    )


def _word_aligned(tensor):
    # view(dtype) checks storage offsets and outer strides in source elements.
    step = 4 // tensor.element_size()
    return (
        tensor.data_ptr() % 4 == 0
        and tensor.storage_offset() % step == 0
        and all(s % step == 0 for s in tensor.stride()[:-1])
    )


class _PackedPrefill:
    """Adapt the validated _prefill launch to one persistent grid."""

    def __init__(self, tensors, cores):
        self.tensors = tensors
        self.cores = cores
        self.programs = 0

    def select(self, q, default):
        # _prefill has checked the input contract before this callback.
        tokens, heads = q.shape[:2]
        cache = self.tensors[5]
        if (
            not heads
            or not cache.size(0)
            or heads * max(q.stride(1), self.tensors[1].stride(1)) >= 2**31
            or not all(_word_aligned(self.tensors[i]) for i in (0, 1, 2, 4, 5))
        ):
            return default, dict(DISABLE_AUTO_BLOCKIFY)
        # Use complete tiles. A larger tile reuses one phase lookup
        # across more heads. Limit the tile to 32 queries plus a key
        # to bound local storage for the software FMA. Keep whole
        # groups of four heads when widening the generic tile.
        tile = default
        for width in range(32, 7, -4):
            if heads % width == 0:
                tile = width
                break
        work = tokens * (heads // tile)
        # The generic dispatcher counts one extra cache task per token and
        # splits large grids. Leave split launches to the original kernel.
        if work + tokens > 65535:
            return default, dict(DISABLE_AUTO_BLOCKIFY)
        # Batch adjacent tokens only when the projection rows can
        # be traversed as one longer sequence of heads.
        nope = self.tensors[1]
        self.batch = 1
        if (
            len(self.tensors) == 9
            and heads == tile
            and 2 * (heads + 1) <= 33
            and tokens >= 2 * self.cores
            and tokens % 2 == 0
            and q.stride(0) == heads * q.stride(1)
            and nope.stride(0) == heads * nope.stride(1)
        ):
            self.batch = 2
        self.work = work // self.batch
        self.programs = min(self.work, self.cores)
        return tile, {
            "compile_mode": "simd",
            "enable_fp_fusion": False,
            "num_stages": 1,
            "multibuffer": False,
            **DISABLE_AUTO_BLOCKIFY,
        }

    def __getitem__(self, grid):
        # A rejected layout still uses the grid and arguments from _prefill.
        if self.programs:
            return self.run
        return _byte_kernel[grid] if self.tensors[5].size(0) else _fixed_kernel[grid]

    def _constants(self, scalars):
        # The validated grid has a nonempty cache and no split. Replace
        # HAS_CACHE with ROWS and the zero base offset with the work count.
        return (*scalars[:-3], self.batch, scalars[-2], self.work)

    def run(self, *args, **options):
        return prefill_kernel[(self.programs,)](
            *_word_pointers(args[:9]), *self._constants(args[9:]), **options
        )

    def record(self, compiled, programs, tensors, scalars, page, rope):
        if self.programs:
            _record(
                compiled, self.programs, tensors, self._constants(scalars), page, rope
            )


# A coarse key finds a likely plan. Every reuse checks all live layouts,
# tensor types, addresses, device and stream before submitting any work.
_plans = {}
_last = None
_guards = None
_knobs = None
_supports_prefill = False
if triton.__version__ == "3.5.1":
    try:
        from triton.backends.ascend.compiler import NPUOptions
    except ImportError:
        pass
    else:
        # The error-free transforms require separately rounded FP32 operations.
        # Non-power-of-two head tiles require the SIMD arange lowering.
        _supports_prefill = (
            getattr(NPUOptions, "compile_mode", None) == "simd"
            and hasattr(NPUOptions, "enable_fp_fusion")
            and hasattr(NPUOptions, "multibuffer")
            and tle is not None
        )

    try:
        from torch._C._dynamo.guards import TensorGuards
        from torch_npu._C import _npu_getCurrentRawStreamNoWait, _npu_getDevice
        from triton import knobs
        from triton.backends.ascend import utils as backend_utils
        from triton.backends.ascend.driver import NPULauncher
    except ImportError:
        pass
    else:
        _knobs = getattr(knobs, "runtime", None)
        if (
            _knobs is not None
            and hasattr(knobs, "HookChain")
            and hasattr(torch._C, "_len_torch_dispatch_stack")
            and hasattr(torch._C, "_is_torch_function_mode_enabled")
        ):
            _guards = TensorGuards


# The kernel ABI below is the SIMD layout generated by the FlagTree NPU
# launcher. Only submission is moved into the host queue, never tensor math.
_QUEUE_SOURCE = r"""
#include <ATen/PythonTorchFunctionTLS.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <torch/csrc/profiler/orchestration/observer.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <runtime/runtime/rt.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <memory>
#include <pybind11/pybind11.h>

namespace py = pybind11;
struct Shape {
    int64_t sizes[3], strides[3];
    uint64_t keys;
    int dims;
    at::ScalarType dtype;
    bool grad;

    void save(const at::Tensor& a) {
        dims = a.dim();
        TORCH_CHECK(dims <= 3);
        for (int i = 0; i < dims; ++i) {
            sizes[i] = a.size(i);
            strides[i] = a.stride(i);
        }
        dtype = a.scalar_type();
        keys = a.key_set().raw_repr();
        grad = a.requires_grad();
    }
    bool match(const at::Tensor& a) const {
        if (a.key_set().raw_repr() != keys || a.scalar_type() != dtype ||
            a.dim() != dims || a.requires_grad() != grad) return false;
        for (int i = 0; i < dims; ++i) {
            if (sizes[i] != a.size(i) || strides[i] != a.stride(i)) return false;
        }
        return true;
    }
};

struct Args {
    uint64_t ctrl{}, lock{}, workspace{};
    const void* pointers[10]{};
    uint32_t work{}, grid_x{}, grid_y{1}, grid_z{1};
};
// FFTS control, lock, workspace, ten pointers, work count and grid.
static_assert(offsetof(Args, work) == 104 && sizeof(Args) == 120);

// CANN records the byte count of the launch arguments in the device ELF.
// Cross-check it against this host build, even for a supported JIT version.
// Missing or different metadata leaves the standard launcher in charge.
static bool matches_layout(py::bytes image) {
    const auto bytes = PyBytes_AS_STRING(image.ptr());
    const size_t size = PyBytes_GET_SIZE(image.ptr());
    Elf64_Ehdr h;
    if (size < sizeof(h)) return false;
    std::memcpy(&h, bytes, sizeof(h));
    if (std::memcmp(h.e_ident, ELFMAG, SELFMAG) ||
        h.e_ident[EI_CLASS] != ELFCLASS64 || h.e_ident[EI_DATA] != ELFDATA2LSB ||
        h.e_shentsize != sizeof(Elf64_Shdr) || h.e_shstrndx >= h.e_shnum ||
        h.e_shoff > size || h.e_shnum > (size - h.e_shoff) / sizeof(Elf64_Shdr))
        return false;
    auto section = [&](size_t index) {
        Elf64_Shdr s;
        std::memcpy(&s, bytes + h.e_shoff + index * sizeof(s), sizeof(s));
        return s;
    };
    auto strings = section(h.e_shstrndx);
    if (strings.sh_offset > size || strings.sh_size > size - strings.sh_offset)
        return false;
    constexpr char field[] = "__CCE_KernelArgSize";
    for (size_t i = 0; i < h.e_shnum; ++i) {
        auto s = section(i);
        if (s.sh_type != SHT_NOTE || s.sh_size != sizeof(uint32_t) ||
            s.sh_offset > size - sizeof(uint32_t) ||
            s.sh_name + sizeof(field) > strings.sh_size ||
            std::memcmp(bytes + strings.sh_offset + s.sh_name, field, sizeof(field)))
            continue;
        uint32_t count;
        std::memcpy(&count, bytes + s.sh_offset, sizeof(count));
        return count == sizeof(Args);
    }
    return false;
}

struct Plan {
    Shape shape[9];
    Args layout;
    const void* function;
    int device;
    unsigned alignment;
    int count;
    py::object runtime, hook_type, page;
    py::object enter_name, leave_name, calls_name;

    bool active(PyObject* name) const {
        PyObject* hook = PyObject_GetAttr(runtime.ptr(), name);
        if (!hook) throw py::error_already_set();
        bool valid = reinterpret_cast<PyObject*>(Py_TYPE(hook)) == hook_type.ptr();
        if (!valid) {
            Py_DECREF(hook);
            return true;
        }
        PyObject* calls = PyObject_GetAttr(hook, calls_name.ptr());
        Py_DECREF(hook);
        if (!calls) throw py::error_already_set();
        bool result = !PyList_CheckExact(calls) || PyList_GET_SIZE(calls);
        Py_DECREF(calls);
        return result;
    }
};

static bool submit(const Plan& plan, PyObject* const* args, Py_ssize_t n) {
    // The public call includes the Python page size and optional tensors.
    // A dictionary hit has already checked the page and passes only tensors.
    const bool full = n == 10;
    if (full) {
        if (args[7] != plan.page.ptr() ||
            (plan.count == 7 && (args[8] != Py_None || args[9] != Py_None)))
            return false;
    } else if (n != plan.count) return false;
    // Resolve the Python tensors first so their shape data can be fetched
    // while checking dispatch state. Every reference is local to this call.
    const at::Tensor* live[9];
    for (int i = 0; i < plan.count; ++i) {
        PyObject* value = args[i + (full && i >= 7)];
        if (Py_TYPE(value) != reinterpret_cast<PyTypeObject*>(THPVariableClass))
            return false;
        live[i] = &THPVariable_Unpack(value);
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(live[i]->unsafeGetTensorImpl());
#endif
    }
    if (at::impl::torch_function_mode_enabled() ||
        c10::impl::TorchDispatchModeTLS::stack_len() ||
        torch::profiler::impl::profilerEnabled() ||
        plan.active(plan.enter_name.ptr()) || plan.active(plan.leave_name.ptr())) return false;
    // Fill a fresh packet even when shapes repeat. No tensor, storage
    // address or stream is retained by the host plan.
    Args packet = plan.layout;
    uintptr_t bits = 0;
    for (int i = 0; i < plan.count; ++i) {
        const auto& t = *live[i];
        if (t.get_device() != plan.device || !plan.shape[i].match(t)) return false;
        const void* ptr = t.const_data_ptr();
        if (!ptr) return false;
        packet.pointers[i] = ptr;
        bits |= reinterpret_cast<uintptr_t>(ptr);
    }
    if (bits & (plan.alignment - 1)) return false;
    if (plan.count == 7) {
        packet.pointers[7] = packet.pointers[6];
        packet.pointers[8] = packet.pointers[2];
    }
    packet.pointers[9] = packet.pointers[5];
    auto stream = c10_npu::getCurrentNPUStream();
    if (stream.device_index() != plan.device) return false;
    const auto raw = stream.stream(false);
    const auto fn = plan.function;
    const auto blocks = packet.grid_x;
    static const std::string name("GemsKimiKey");
    at_npu::native::OpCommand::RunOpApiV3(name,
        [packet, fn, blocks, raw]() mutable -> int {
            uint32_t size = 0;
            auto status = rtGetC2cCtrlAddr(&packet.ctrl, &size);
            if (status != RT_ERROR_NONE) return status;
            return rtKernelLaunch(fn, blocks, &packet, sizeof(packet), nullptr, raw);
        }, false, &stream);
    return true;
}

static PyObject* call(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    auto p = static_cast<Plan*>(PyCapsule_GetPointer(self, "kimi_key.plan"));
    if (!p) return nullptr;
    try {
        return PyBool_FromLong(submit(*p, args, n));
    } catch (py::error_already_set& e) {
        e.restore();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "Ascend key submission failed");
    }
    return nullptr;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    static PyMethodDef method = {"submit", reinterpret_cast<PyCFunction>(call),
                                 METH_FASTCALL, nullptr};
    m.def("matches_layout", &matches_layout);
    m.def("bind", [](uintptr_t fn, unsigned blocks, unsigned work, unsigned align,
                     py::tuple tensors, py::object page, py::object runtime, py::object hooks) {
        auto p = std::make_unique<Plan>();
        const auto count = tensors.size();
        TORCH_CHECK((count == 7 || count == 9) && blocks && work >= blocks);
        TORCH_CHECK(align && !(align & (align-1)));
        p->layout.work = work;
        p->function = reinterpret_cast<const void*>(fn);
        p->alignment = align;
        p->layout.grid_x = blocks;
        p->count = count;
        auto key = [](const char* name) {
            PyObject* obj = PyUnicode_InternFromString(name);
            if (!obj) throw py::error_already_set();
            return py::reinterpret_steal<py::object>(obj);
        };
        p->enter_name = key("launch_enter_hook");
        p->leave_name = key("launch_exit_hook");
        p->calls_name = key("calls");
        p->runtime = runtime;
        p->hook_type = hooks;
        p->page = page;
        for (size_t i = 0; i < count; ++i) {
            TORCH_CHECK(THPVariable_CheckExact(tensors[i].ptr()));
            const auto& t = THPVariable_Unpack(tensors[i].ptr());
            TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1);
            p->device = t.get_device();
            p->shape[i].save(t);
        }
        py::capsule owner(p.get(), "kimi_key.plan", [](void* ptr) {
            delete static_cast<Plan*>(ptr);
        });
        p.release();
        auto fn_obj = PyCFunction_NewEx(&method, owner.ptr(), nullptr);
        if (!fn_obj) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(fn_obj);
    });
}
"""


@lru_cache(maxsize=1)
def _queue_submit():
    try:
        import torch_npu
        from torch.utils.cpp_extension import load_inline

        cann = Path(
            os.environ.get(
                "ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"
            )
        )
        npu = Path(torch_npu.__file__).parent
        if not (
            (cann / "pkg_inc/runtime/runtime/rt.h").is_file()
            and (npu / "include/torch_npu/csrc/framework/OpCommand.h").is_file()
        ):
            return None
        return load_inline(
            name="_fg_kimi_key_prefill",
            cpp_sources=_QUEUE_SOURCE,
            extra_cflags=["-O3", "-DNDEBUG"],
            extra_include_paths=[
                str(cann / "include"),
                str(cann / "pkg_inc"),
                str(cann / "pkg_inc/profiling"),
                str(npu / "include"),
            ],
            extra_ldflags=[
                f"-L{npu}/lib",
                f"-L{cann}/lib64",
                "-ltorch_npu",
                "-lruntime",
            ],
            with_cuda=False,
            no_implicit_headers=True,
        )
    except (
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        logger.warning("Using standard FlagTree dispatch: %s", exc)
        return None


def _bind_queue(compiled, programs, scalars, alignment, tensors):
    # Only uninstrumented, single-grid AIV launches without workspace.
    # Other compilers and launch configurations use the FlagTree launcher.
    m = compiled.metadata
    if (
        m.mix_mode != "aiv"
        or m.compile_mode != "simd"
        or m.force_simt_only
        or m.enable_fp_fusion
        or m.enable_sync_block_lock
        or m.num_ctas != 1
        or tuple(m.cluster_dims) != (1, 1, 1)
        or m.debug
        or getattr(m, "debug_launch_hidden_arg", False)
        or getattr(m, "lock_num", 0)
        or getattr(m, "workspace_size", 0)
        or not backend_utils.triton_support_ffts()
        or backend_utils._is_auto_map_parallel_blocks_enabled(m.enable_auto_blockify)
        or os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() not in ("1", "true")
        or any(
            os.getenv(k, "").lower() in ("1", "true")
            for k in (
                "TRITON_DEVICE_PRINT",
                "TRITON_ENABLE_SANITIZER",
                "TRITON_INTERPRET",
            )
        )
        or not hasattr(torch.autograd, "_profiler_enabled")
    ):
        return None
    signature = tuple(compiled.src.signature.values())
    if len(signature) != 25 or not all(t.startswith("*") for t in signature[:10]):
        return None
    # All strides and flags are compile-time constants. Only the work count
    # and three grid dimensions follow the pointer array.
    if signature[10:] != ("constexpr",) * 14 + ("i32",) or compiled.src.constants != {
        (index,): value for index, value in enumerate(scalars[:-1], start=10)
    }:
        return None
    extension = _queue_submit()
    if extension is None or not extension.matches_layout(compiled.kernel):
        return None
    return extension.bind(
        compiled.function,
        programs,
        scalars[-1],
        alignment,
        tensors,
        scalars[10],
        _knobs,
        knobs.HookChain,
    )


class _Launch(NamedTuple):
    guard: object
    device: int
    compiled: object
    alignment: int
    launch: object
    scalars: tuple
    queue: object


def _hooks_active():
    enter, leave = _knobs.launch_enter_hook, _knobs.launch_exit_hook
    return (
        type(enter) is not knobs.HookChain
        or type(leave) is not knobs.HookChain
        or torch._C._is_torch_function_mode_enabled()
        or torch._C._len_torch_dispatch_stack()
        or enter.calls
        or leave.calls
    )


def _record(compiled, programs, tensors, scalars, page, rope):
    try:
        if (
            not _guards
            or _hooks_active()
            or any(type(t) is not torch.Tensor for t in tensors)
        ):
            return
        launcher = compiled.run
        if (
            compiled.metadata.target.backend != "npu"
            or type(launcher) is not NPULauncher
            or launcher.compile_only
            or launcher.enable_msprof_register_tensor
            or getattr(compiled.metadata, "debug_enabled", False)
            or getattr(compiled.metadata, "instrumentation_mode", "")
        ):
            return
        # Word views require alignment. Respect any stronger assumption
        # made by the compiler on any of the ten pointer arguments.
        alignment = 4
        for index in range(10):
            attrs = dict(compiled.src.attrs.get((index,), ()))
            if attrs.keys() - {"tt.divisibility"}:
                return
            required = attrs.get("tt.divisibility", 1)
            if required not in (1, _fixed_kernel.divisibility):
                return
            alignment = max(alignment, required)
        if (
            alignment > 1
            and reduce(or_, map(torch.Tensor.data_ptr, tensors)) % alignment
        ):
            return
        check = _guards(
            *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
        if not check(*tensors):
            return
        plan = _Launch(
            check,
            tensors[0].device.index,
            compiled,
            alignment,
            partial(launcher.launch, programs, 1, 1),
            scalars,
            _bind_queue(compiled, programs, scalars, alignment, tensors),
        )
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError) as exc:
        # The validated call was already submitted. Never repeat a write.
        logger.debug("Cannot cache Ascend key launch: %s", exc)
        return
    if len(_plans) >= 64:
        _plans.clear()
    global _last
    _plans[tensors[0].numel(), page, rope] = plan
    _last = plan if plan.queue is not None else None


def _launch(tensors, page, rope, attempted):
    plan = _plans.get((tensors[0].numel(), page, rope))
    global _last
    if plan is None or plan is attempted:
        return False
    if plan.queue is not None:
        if not plan.queue(*tensors):
            return False
        _last = plan
        return True
    if _hooks_active():
        return False
    try:
        if (
            any(type(t) is not torch.Tensor for t in tensors)
            or not plan.guard(*tensors)
            or not all(_word_aligned(tensors[i]) for i in (0, 1, 2, 4, 5))
            or _npu_getDevice() != plan.device
            or (
                plan.alignment > 1
                and reduce(or_, map(torch.Tensor.data_ptr, tensors)) % plan.alignment
            )
        ):
            return False
        stream = _npu_getCurrentRawStreamNoWait(plan.device)
    except (AttributeError, RuntimeError, TypeError):
        return False
    if not rope:
        tensors = (*tensors, tensors[6], tensors[2])
    tensors = _word_pointers(tensors)
    # Use the kernel-specific FlagTree launcher with live tensors and stream.
    # Preserve NPULauncher's profiler registration and never retry a write.
    module = plan.compiled
    registered = plan.launch(
        stream,
        module.function,
        module.packed_metadata,
        None,
        None,
        None,
        *tensors,
        *plan.scalars,
    )
    backend_utils.TRITON_PROFILER_REGISTERED = registered == 1
    return True


def fused_kimi_k3_mla_key_concat_ds_mla_insert(
    q: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_out: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_block_size: int,
    position_ids: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
) -> None:
    """Write full keys, optionally rotate Q in place, and insert 656-byte cache rows.

    Negative slots skip the cache write only. Nonnegative slots must be
    distinct and in range. Positions index the FP32 table. Writable elements
    must be disjoint from the other arguments. The cache tail uses Q's dtype.
    """
    logger.debug("GEMS_ASCEND FUSED_KIMI_K3_MLA_KEY_CONCAT_DS_MLA_INSERT")
    # Bypass tuple and dictionary construction on consecutive compatible
    # calls. Retain the tested generic validation for every guard miss.
    last = _last
    if (
        _plans
        and last is not None
        and last.queue(
            q,
            k_nope,
            k_pe,
            kv_c_normed,
            k_out,
            k_cache,
            slot_mapping,
            cache_block_size,
            position_ids,
            cos_sin_cache,
        )
    ):
        return
    rope = position_ids is not None
    if rope != (cos_sin_cache is not None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    if rope:
        tensors += (position_ids, cos_sin_cache)
    if (
        _plans
        and type(q) is torch.Tensor
        and type(cache_block_size) is int
        and _launch(tensors, cache_block_size, rope, last)
    ):
        return
    if (
        not _supports_prefill
        or any(type(t) is not torch.Tensor for t in tensors)
        or q.device.type != "npu"
    ):
        return _prefill(tensors, cache_block_size, rope)
    try:
        _, cores = get_device_core_counts(q.device)
    except RuntimeError:
        return _prefill(tensors, cache_block_size, rope)
    packed = _PackedPrefill(tensors, cores)
    _prefill(tensors, cache_block_size, rope, packed.record, packed.select, packed)
