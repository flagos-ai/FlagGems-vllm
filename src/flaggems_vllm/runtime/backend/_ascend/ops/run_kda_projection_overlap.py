# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Kimi-K3 local KDA projections on the caller and auxiliary NPU streams."""

from contextlib import contextmanager, nullcontext
from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch._functorch.pyfunctorch import retrieve_all_functorch_interpreters
from torch.sparse import SparseSemiStructuredTensor
from torch.utils._python_dispatch import _get_current_dispatch_mode

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _two_sum,
)

__all__ = ["compress_2_4", "run_kda_projection_overlap"]


def _cube_math_type():
    mode = getattr(torch.npu.matmul, "cube_math_type", None)
    return int(mode) if mode is not None else (3 if torch.npu.matmul.allow_hf32 else 0)


@triton.jit
def _cube_projection(
    X,
    W,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XB: tl.constexpr,
    WB: tl.constexpr,
    XM: tl.constexpr,
    XK: tl.constexpr,
    WN: tl.constexpr,
    WK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SKINNY: tl.constexpr,
    MODE: tl.constexpr,
    GROUP_N: tl.constexpr,
):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN
    batch = tl.program_id(2).to(tl.int64)
    x_order: tl.constexpr = (1, 0) if XK == 1 else (0, 1)
    w_order: tl.constexpr = (1, 0) if WK == 1 else (0, 1)
    precision: tl.constexpr = "hf32" if MODE == 1 or MODE == 3 else "ieee"
    xp = tl.make_block_ptr(
        X + batch * XB, (M, K), (XM, XK), (row, 0), (BM, BK), x_order
    )
    wp = tl.make_block_ptr(
        W + batch * WB, (N, K), (WN, WK), (col, 0), (BN, BK), w_order
    )
    acc = tl.full((BM, BN), 0, tl.float32)
    total = tl.full((BM, BN), 0, tl.float32)
    if GROUP_N:
        # Adjacent 910B4 core groups traverse the L1 K tiles in opposite
        # directions. Overlapping tail groups use the unshifted order.
        groups: tl.constexpr = tl.cdiv(N, GROUP_N)
        padded_n: tl.constexpr = tl.cdiv(N, 16) * 16
        tiles: tl.constexpr = tl.cdiv(K, BK)
        group = col // GROUP_N
        if padded_n % GROUP_N:
            group = tl.where((group + 2) * GROUP_N > padded_n, 0, group)
        group = group % (2 * (groups // 2))
        pivot = group // 2 * (tiles // (groups // 2))
    for i in range(tl.cdiv(K, BK)):
        if GROUP_N:
            k = (pivot + tl.where(group % 2 == 0, i, tiles - 1 - i)) % tiles * BK
            ap = tl.advance(xp, (0, k))
            bp = tl.advance(wp, (0, k))
        else:
            ap, bp = xp, wp
        a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
        b = tl.load(bp, boundary_check=(0, 1), padding_option="zero")
        if SKINNY:
            a, b = a.to(tl.float32), b.to(tl.float32)
        if MODE == 2:
            a, b = a.to(tl.float16), b.to(tl.float16)
        acc = tl.dot(a, tl.trans(b), acc, input_precision=precision)
        if MODE == 4 and K > 2048:
            if (i + 1) * BK % 2048 == 0:
                total += acc
                acc = tl.full((BM, BN), 0, tl.float32)
        if not GROUP_N:
            xp = tl.advance(xp, (0, BK))
            wp = tl.advance(wp, (0, BK))
    if MODE == 4 and K > 2048:
        acc = total + acc
    op = tl.make_block_ptr(
        Out + batch * M * N, (M, N), (N, 1), (row, col), (BM, BN), (1, 0)
    )
    tl.store(op, acc.to(Out.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _reduce_split_k(
    Parts,
    Out,
    SIZE: tl.constexpr,
    PANELS: tl.constexpr,
    CORES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    short: tl.constexpr = PANELS // CORES
    extra: tl.constexpr = PANELS % CORES
    total = tl.full((BLOCK,), 0, tl.float32)
    for core in range(CORES):
        start = core * short + tl.minimum(core, extra)
        part = tl.load(Parts + start * SIZE + i, i < SIZE, 0)
        for j in tl.static_range(1, short):
            part += tl.load(Parts + (start + j) * SIZE + i, i < SIZE, 0)
        if core < extra:
            part += tl.load(Parts + (start + short) * SIZE + i, i < SIZE, 0)
        total = tl.where(core == 0, part, total + part)
    tl.store(Out + i, total, i < SIZE)


# Native 910B4 FP32 reduction groups by (K, N) for M=16. With shared
# hidden states, vmap folds two QKVG weights into K=2*6144 in backward.
_SPLIT_K_CORES = {
    (6144, 8): 10,
    (6144, 16): 10,
    (6144, 32): 11,
    (12288, 32): 17,
}


def _split_k_projection(x, weight, out, mode, cores):
    # The 910B4 rounds each 192-column cube product to FP32, then adds
    # consecutive panels within each core before summing the cores in order.
    m, k = x.shape
    n = weight.size(0)
    width = 192
    panels = k // width
    partials = x.new_empty((panels, m, n))
    _cube_projection[(1, triton.cdiv(n, 16), panels)](
        x,
        weight,
        partials,
        m,
        n,
        width,
        width * x.stride(1),
        width * weight.stride(1),
        *x.stride(),
        *weight.stride(),
        16,
        16,
        64,
        False,
        mode,
        0,
    )
    _reduce_split_k[(triton.cdiv(m * n, 128),)](
        partials, out, m * n, panels, cores, 128
    )
    return out


# 910B has no FP64 arithmetic on its vector or cube cores. Work on the IEEE
# binary64 bit patterns for the double and complex-double projection paths.
_F64_UNIT = tl.constexpr(1 << 52)
_F64_ABS = tl.constexpr(0x7FFFFFFFFFFFFFFF)
_F64_INF = tl.constexpr(0x7FF0000000000000)
_F64_NAN = tl.constexpr(0x7FF8000000000000)


@triton.jit
def _shift_right_sticky(value, distance):
    shift = tl.minimum(distance, 60)
    high = value >> shift
    return high | ((high << shift) != value).to(tl.int64)


@triton.jit
def _normalize_significand(value, exponent, TOP: tl.constexpr):
    for i in tl.static_range(6):
        step = 32 >> i
        shift = tl.where((value >> (TOP + 1 - step)) == 0, step, 0)
        value = value << shift
        exponent -= shift
    return value, exponent


@triton.jit
def _f64_parts(magnitude):
    field = (magnitude >> 52).to(tl.int32)
    mantissa = (magnitude & (_F64_UNIT - 1)) | tl.where(field == 0, 0, _F64_UNIT)
    return mantissa, tl.maximum(field, 1)


@triton.jit
def _f64_round(sign, exponent, significand):
    # The top bit is at position 55. Keep guard, round and sticky bits until
    # after shifting into the subnormal range, so underflow rounds only once.
    value = _shift_right_sticky(significand, tl.maximum(1 - exponent, 0))
    mantissa, tail = value >> 3, value & 7
    mantissa += ((tail > 4) | ((tail == 4) & ((mantissa & 1) != 0))).to(tl.int64)
    biased = tl.minimum(tl.maximum(exponent, 1), 2046).to(tl.int64)
    bits = ((biased - 1) << 52) + mantissa
    bits = tl.where(exponent > 2046, _F64_INF, bits)
    return sign | tl.where(significand == 0, 0, bits)


@triton.jit
def _f64_mul(a, b):
    am, bm = a & _F64_ABS, b & _F64_ABS
    ax, ae = _f64_parts(am)
    bx, be = _f64_parts(bm)
    ax, ae = _normalize_significand(ax, ae, 52)
    bx, be = _normalize_significand(bx, be, 52)

    # Two base-2^27 limbs per operand give the full 106-bit product.
    mask: tl.constexpr = (1 << 27) - 1
    al, bl = ax & mask, bx & mask
    ah, bh = ax >> 27, bx >> 27
    low = al * bl
    cross = ah * bl + al * bh + (low >> 27)
    high = ah * bh + (cross >> 27)
    low = ((cross & mask) << 27) | (low & mask)
    carry = (high >= (1 << 51)).to(tl.int32)
    sig = (high << (5 - carry)) | _shift_right_sticky(low, 49 + carry)
    sign = (a ^ b) & ~_F64_ABS
    out = _f64_round(sign, ae + be - 1023 + carry, sig)
    out = tl.where((am == _F64_INF) | (bm == _F64_INF), sign | _F64_INF, out)
    invalid = (tl.maximum(am, bm) >= _F64_INF) & (tl.minimum(am, bm) == 0)
    return tl.where(invalid | (am > _F64_INF) | (bm > _F64_INF), _F64_NAN, out)


@triton.jit
def _f64_add(a, b):
    am, bm = a & _F64_ABS, b & _F64_ABS
    large, small = tl.maximum(am, bm), tl.minimum(am, bm)
    ax, ae = _f64_parts(large)
    bx, be = _f64_parts(small)
    aligned = _shift_right_sticky(bx << 3, ae - be)
    opposite = (a ^ b) < 0
    sig = (ax << 3) + tl.where(opposite, -aligned, aligned)
    carry = (sig >= (1 << 56)).to(tl.int32)
    sig = _shift_right_sticky(sig, carry)
    sig, exponent = _normalize_significand(sig, ae + carry, 55)
    sign = tl.where(am >= bm, a, b) & ~_F64_ABS
    sign = tl.where(opposite & (sig == 0), 0, sign)
    result = _f64_round(sign, exponent, sig)
    result = tl.where(large == _F64_INF, sign | _F64_INF, result)
    return tl.where(
        (large > _F64_INF) | (opposite & (small == _F64_INF)), _F64_NAN, result
    )


@triton.jit(do_not_specialize=["M", "N", "K", "XB", "WB", "XM", "XK", "WN", "WK"])
def _double_projection(
    X,
    W,
    Out,
    M,
    N,
    K,
    XB,
    WB,
    XM,
    XK,
    WN,
    WK,
    BN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    batch = tl.program_id(2).to(tl.int64)
    xp = X + batch * XB + row * XM
    wp = W + batch * WB + col * WN
    acc = tl.full((BN,), 0, tl.int64)
    # Accumulate each 512-wide panel independently before combining panels.
    for panel in range(tl.cdiv(K, 512)):
        partial = tl.full((BN,), 0, tl.int64)
        for _ in range(tl.minimum(512, K - panel * 512)):
            a = tl.load(xp)
            b = tl.load(wp, col < N, 0)
            partial = _f64_add(partial, _f64_mul(a, b))
            xp += XK
            wp += WK
        acc = _f64_add(acc, partial)
    tl.store(Out + (batch * M + row) * N + col, acc, col < N)


def _matrix_operand(t, *, rhs=False):
    import torch_npu

    if torch_npu.get_npu_format(t) not in (0, 2):
        return torch.empty(t.shape, device=t.device, dtype=t.dtype).copy_(t)
    if t.is_neg() or t.is_conj():
        return t.clone(memory_format=torch.contiguous_format)
    if min(t.stride()[-2:]) != 1:
        # Materialize the matrix in multiplication order. For the RHS that
        # is K by N, including the interleaved components of complex weights.
        return t.mT.contiguous().mT if rhs else t.contiguous()
    return t


@lru_cache(maxsize=None)
def _is_910b4(device):
    return torch.npu.get_device_name(device).strip() == "Ascend910B4-1"


def _real_projection(x, weight, *, skinny=False):
    m, k = x.shape[-2:]
    n = weight.size(-2)
    if not k:
        return x.new_zeros((*x.shape[:-1], n))
    out = x.new_empty((*x.shape[:-1], n))
    if not out.numel():
        return out
    x, weight = _matrix_operand(x), _matrix_operand(weight, rhs=True)
    batch = x.size(0) if x.ndim == 3 else 1
    xb = x.stride(0) if x.ndim == 3 else 0
    wb = weight.stride(0) if weight.ndim == 3 else 0
    strides = (xb, wb, *x.stride()[-2:], *weight.stride()[-2:])
    if x.dtype == torch.float64:
        _double_projection[(m, triton.cdiv(n, 64), batch)](
            x.view(torch.int64),
            weight.view(torch.int64),
            out.view(torch.int64),
            m,
            n,
            k,
            *strides,
            64,
        )
        return out

    mode = _cube_math_type() if skinny or x.dtype == torch.float32 else 0
    if (
        x.ndim == 2
        and x.dtype == torch.bfloat16
        and mode in (0, 3)
        and weight.stride() == (k, 1)
        and x.stride(1) == 1
        and _is_910b4(x.device)
    ):
        if skinny and k == 7168 and x.stride(0) == k and n in (140, 144, 6144):
            bn, bk = (64, 1024) if n == 6144 else (16, 512)
            _skinny_projection[(triton.cdiv(n, bn),)](
                x, weight, out, m, n, bn, bk, multibuffer=n != 6144
            )
            return out
        if k == 128 and n == 1536 and m <= 128:
            _gate_output[(24,)](
                x,
                weight,
                out,
                m,
                x.stride(0),
                max(16, triton.next_power_of_2(m)),
                64,
                skinny,
                multibuffer=True,
            )
            return out
    bm = min(64, max(16, triton.next_power_of_2(m)))
    bn = 16 if n <= 144 else 64
    bk = min(128, max(16, triton.next_power_of_2(k)))
    group_n = 0
    if x.ndim == 2 and _is_910b4(x.device):
        if skinny and k == 3584:
            if n == 6144:
                group_n, bk = 384, 128
            elif n in (140, 144):
                group_n, bk = 16, 256
        elif x.dtype == torch.bfloat16 and k == 7168 and (m <= 32 or m in (64, 128)):
            if n == 6144:
                group_n, bk, bn = 336, (512 if m < 16 else 256), 16
            elif n == 144:
                group_n, bk = (32 if m == 64 else 16), (512 if m < 16 else 256)
        elif (
            x.dtype == torch.float32
            and weight.stride(-2) == 1
            and (triton.cdiv(m, 16), triton.cdiv(n, 16), triton.cdiv(k, 8)) == (2, 9, 5)
        ):
            # This small K-by-N RHS fits in L1. The 18 output tiles traverse
            # eight-element FP32 cube blocks in staggered column-pair order.
            group_n, bn, bk = 16, 16, 8
        elif m == 128 and k == 1024:
            if x.dtype == torch.float32 and n == 6144:
                group_n, bk = 384, 64
            elif x.dtype == torch.float32 and n == 144 and weight.stride(-2) == 1:
                group_n, bk = 16, 64
            elif x.dtype == torch.float16 and n == 144:
                group_n, bk = 16, 256
        elif (
            x.dtype == torch.float32
            and m == 16
            and weight.stride(-2) == 1
            and mode in (0, 3)
        ):
            cores = _SPLIT_K_CORES.get((k, n))
            if cores is not None:
                return _split_k_projection(x, weight, out, mode, cores)
    _cube_projection[(triton.cdiv(m, bm), triton.cdiv(n, bn), batch)](
        x,
        weight,
        out,
        m,
        n,
        k,
        *strides,
        bm,
        bn,
        bk,
        skinny,
        mode,
        group_n,
    )
    return out


@triton.jit
def _complex_combine(A, B, Out, size, SUB: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i, i < size, 0)
    b = tl.load(B + i, i < size, 0)
    if A.dtype.element_ty == tl.int64:
        value = _f64_add(a, b ^ ~_F64_ABS if SUB else b)
    else:
        value = a - b if SUB else a + b
    tl.store(Out + 2 * i, value, i < size)


def _combine(a, b, out, subtract):
    if a.dtype == torch.float64:
        a, b, out = a.view(torch.int64), b.view(torch.int64), out.view(torch.int64)
    _complex_combine[(triton.cdiv(a.numel(), 128),)](
        a, b, out, a.numel(), subtract, 128
    )


def _device_guard(device):
    if not torch.compiler.is_compiling() and torch.npu.current_device() != device.index:
        return torch.npu.device(device)
    return nullcontext()


def _dense_projection(x, weight):
    if x.shape[-1] != weight.shape[-1] or x.dtype != weight.dtype:
        raise RuntimeError(
            "KDA projection requires matching inner dimensions and dtypes"
        )
    if not x.numel() or not weight.numel():
        return x.new_zeros((*x.shape[:-1], weight.size(-2)))
    with _device_guard(x.device):
        if x.is_complex():
            a, b = x.real, x.imag
            c, d = weight.real, weight.imag
            out = x.new_empty((*x.shape[:-1], weight.size(-2)))
            _combine(_real_projection(a, c), _real_projection(b, d), out.real, True)
            _combine(_real_projection(a, d), _real_projection(b, c), out.imag, False)
            return out
        if x.dtype not in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            raise NotImplementedError(
                f"Ascend KDA dense projection does not support {x.dtype}"
            )
        return _real_projection(x, weight)


@triton.jit
def _decode_e4m3fn(X, Out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(X + i, i < n, 0).to(tl.int32)
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    scale = ((exponent + 120) << 23).to(tl.float32, bitcast=True)
    v = tl.where(exponent == 0, mantissa * (1 / 512), (1 + mantissa * 0.125) * scale)
    v = tl.where((bits & 127) == 127, float("nan"), v)
    tl.store(Out + i, tl.where(bits & 128 != 0, -v, v), i < n)


def _amp_cache_token(token):
    # A one-operand identity on the empty token only creates a view. Its base
    # lives in the current AMP cache until clear_autocast_cache or context exit.
    return torch.einsum("i->i", token)._base  # allow-torch-compute


def _amp_copy(tensor, dtype):
    from flaggems_vllm.ops.run_kda_projection_overlap import _amp_copy as shared_copy

    if tensor.dtype == torch.float8_e4m3fn:
        out = torch.empty(tensor.shape, dtype=dtype, device=tensor.device)
        if out.numel():
            _decode_e4m3fn[(triton.cdiv(out.numel(), 256),)](
                tensor.contiguous().view(torch.uint8), out, out.numel(), 256
            )
        return out
    return shared_copy(tensor, dtype)


def _autocast_projection(x, weight):
    from flaggems_vllm.ops.run_kda_projection_overlap import _amp_op, _dense_op

    dtype = torch.get_autocast_dtype("npu")  # allow-torch-compute
    if x.is_floating_point() and x.dtype not in (dtype, torch.float64):
        x = _amp_op(x, dtype)
    if weight.is_floating_point() and weight.dtype not in (dtype, torch.float64):
        weight = _amp_op(weight.mT, dtype).mT
    with torch.amp.autocast("npu", enabled=False):
        return _dense_op(x, weight)


def _record_caller_stream(tensor):
    tensor.record_stream(torch.npu.current_stream(tensor.device))


# Reuse the shared operator's fake, AD, batching and graph-replay rules.
if runtime.device.vendor_name == "ascend":
    _library = torch.library.Library("flaggems_vllm", "IMPL", "PrivateUse1")
    _library.impl("kda_dense_projection", _dense_projection)
    _library.impl("kda_amp_copy", _amp_copy)
    _library.impl("kda_record_caller_stream", _record_caller_stream)
    _autocast_library = torch.library.Library(
        "flaggems_vllm", "IMPL", "AutocastPrivateUse1"
    )
    _autocast_library.impl("kda_dense_projection", _autocast_projection)


def _project(x, weight):
    from flaggems_vllm.ops.run_kda_projection_overlap import _mm_projection

    if (
        x.layout != torch.strided
        or weight.layout != torch.strided
        or isinstance(x, SparseSemiStructuredTensor)
        or isinstance(weight, SparseSemiStructuredTensor)
    ):
        return sparse_projection(x, weight, _dense_projection)
    return _mm_projection(x, weight)


def _skinny(x, weight, *, logical_weight=False):
    if any(
        t.layout != torch.strided
        or t.dtype != torch.bfloat16
        or t.stride(1) != 1
        or t.stride(0) % 8
        or t.data_ptr() % 16
        for t in (x, weight)
    ) or x.size(1) != weight.size(1):
        raise ValueError("Small-M KDA kernels require aligned dense BF16 storage")
    with torch.no_grad(), torch.amp.autocast("npu", enabled=False):
        # The small-M kernels read physical BF16 storage and have no AD edge.
        # Only the single-token F_B projection uses the logical weight value.
        x, weight = x.detach(), weight.detach()
        if x.is_neg():
            x = torch._neg_view(x)
        if weight.is_neg() and not logical_weight:
            weight = torch._neg_view(weight)
        return _real_projection(x, weight, skinny=True)


@contextmanager
def _gate_stream(aux, start, done):
    if aux is None:
        yield
        return
    try:
        with torch.npu.stream(aux):
            start.wait()
            try:
                yield
            finally:
                done.record()
    finally:
        done.wait()


def run_kda_projection_overlap(
    hidden_states, packed_weight, f_b_weight, aux_stream, events
):
    x, weight, fb = hidden_states, packed_weight, f_b_weight
    if x.device.type != "npu":
        raise NotImplementedError("Ascend KDA projection requires NPU inputs")
    if x.ndim != 2 or weight.ndim != 2 or fb.ndim != 2:
        raise ValueError("KDA projection expects three matrices")
    if x.device != weight.device or x.device != fb.device:
        raise ValueError("KDA projection inputs must share a device")
    if aux_stream is not None and aux_stream.device != x.device:
        raise ValueError("aux_stream must belong to the input device")
    m = x.size(0)
    if (
        not torch.compiler.is_compiling()
        and 0 < m <= 128
        and x.size(1) == 7168
        and torch.npu.current_device() == x.device.index
        and _is_910b4(x.device)
        and not torch.npu.is_current_stream_capturing()
        and (aux_stream is None or aux_stream.query())
        and _can_use_tp8(x, weight, fb)
    ):
        return _tp8(x, weight, fb, aux_stream, *events)
    if not m:
        raise ValueError("skinny-N requires a positive token count")
    if weight.layout != torch.strided or isinstance(weight, SparseSemiStructuredTensor):
        raise RuntimeError("KDA packed weights must support row slicing")
    if m <= 14:
        if isinstance(x, SparseSemiStructuredTensor) or isinstance(
            fb, SparseSemiStructuredTensor
        ):
            raise ValueError("Small-M KDA kernels require dense BF16 storage")
        if (
            fb.shape != (1536, 128)
            or (m == 1 and weight.size(0) < 6284)
            or (m > 1 and weight.size(0) != 6288)
        ):
            raise ValueError("Invalid small-M KDA gate geometry")

    with _device_guard(x.device):
        start, done = events
        if aux_stream is not None:
            start.record()
        q = _skinny(x, weight[:6144]) if m <= 2 else _project(x, weight[:6144])
        with _gate_stream(aux_stream, start, done):
            if m <= 14:
                fab = _skinny(x, weight[6144:6284] if m == 1 else weight[6144:])
                fa = fab[:, :128]
                if m == 1:
                    fa = fa.as_strided((1, 128), (128, 1))
                g = _skinny(fa, fb, logical_weight=m == 1)
            else:
                fab = _project(x, weight[6144:])
                g = _project(fab[:, :128], fb)
        if aux_stream is not None:
            from flaggems_vllm.ops.run_kda_projection_overlap import (
                _record_projection_stream,
            )

            for tensor in (fab, g):
                _record_projection_stream(tensor)
        return q, g, fab[:, 128:140]


# TP8 kernels for aligned BF16 inference on the 910B4.
@triton.jit
def _skinny_step(xp, wp, acc, xx, ww, MASK_W: tl.constexpr, BK: tl.constexpr):
    x = tl.load(xp, boundary_check=(0,), padding_option="zero")
    if MASK_W:
        w = tl.load(wp, boundary_check=(0,), padding_option="zero")
    else:
        w = tl.load(wp)
    acc = tl.dot(x, tl.trans(w), acc)
    xx = tl.dot(x, tl.trans(x), xx)
    ww = tl.dot(w, tl.trans(w), ww)
    return tl.advance(xp, (0, BK)), tl.advance(wp, (0, BK)), acc, xx, ww


@triton.jit
def _skinny_projection(
    X,
    W,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    tile=None,
):
    col = (tl.program_id(0) if tile is None else tile) * BN
    out_bounds: tl.constexpr = (0, 1) if N % BN else (0,)
    xp = tl.make_block_ptr(X, (M, 7168), (7168, 1), (0, 0), (16, BK), (1, 0))
    wp = tl.make_block_ptr(W, (N, 7168), (7168, 1), (col, 0), (BN, BK), (1, 0))
    op = tl.make_block_ptr(Out, (M, N), (N, 1), (0, col), (16, BN), (1, 0))
    acc = tl.full((16, BN), 0, tl.float32)
    xx = tl.full((16, 16), 0, tl.float32)
    ww = tl.full((BN, BN), 0, tl.float32)
    if N == 6144:
        # Seven K tiles. Unrolling overlaps the next weight load with the
        # current cube products on the wide Q projection.
        for _ in tl.static_range(7168 // BK):
            xp, wp, acc, xx, ww = _skinny_step(xp, wp, acc, xx, ww, False, BK)
    else:
        for _ in range(7168 // BK):
            xp, wp, acc, xx, ww = _skinny_step(xp, wp, acc, xx, ww, N % BN, BK)
    tl.store(op, acc.to(tl.bfloat16), boundary_check=out_bounds)

    # The largest Gram-matrix entry is a diagonal squared row norm.
    # Cauchy-Schwarz bounds the absolute sum of products in the entire tile.
    # At high condition numbers use the native skinny FP32 reduction order.
    bound = tl.sqrt(tl.max(tl.max(xx, 1), 0)) * tl.sqrt(tl.max(tl.max(ww, 1), 0))
    peak = tl.max(tl.max(tl.abs(acc), 1), 0)
    if (bound > 256 * peak) | (bound == float("inf")) | (bound != bound):
        if N == 6144:
            group = col // 384
            pivot = (group // 2) * 7
        else:
            group = col // 16
            pivot = (group // 2) * 14
        ordered = tl.full((16, BN), 0, tl.float32)
        for i in range(56):
            # The 910B4 skinny GEMM staggers column pairs over K. Odd
            # groups visit the 128-element tiles in reverse order.
            k = (pivot + tl.where(group % 2 == 0, i, 55 - i)) % 56 * 128
            a = tl.make_block_ptr(X, (M, 7168), (7168, 1), (0, k), (16, 128), (1, 0))
            b = tl.make_block_ptr(W, (N, 7168), (7168, 1), (col, k), (BN, 128), (1, 0))
            x32 = tl.load(a, boundary_check=(0,), padding_option="zero").to(tl.float32)
            if N % BN:
                w32 = tl.load(b, boundary_check=(0,), padding_option="zero").to(
                    tl.float32
                )
            else:
                w32 = tl.load(b).to(tl.float32)
            ordered = tl.dot(x32, tl.trans(w32), ordered, input_precision="ieee")
        # Store from the cube accumulator inside the branch on this backend.
        tl.store(op, ordered.to(tl.bfloat16), boundary_check=out_bounds)


@triton.jit
def _gate_output(
    Fab,
    Weight,
    G,
    M: tl.constexpr,
    STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SKINNY: tl.constexpr,
    tile=None,
):
    # Both F_A paths round to BF16 before F_B reads the strided gate slice.
    col = (tl.program_id(0) if tile is None else tile) * BN
    ap = tl.make_block_ptr(Fab, (M, 128), (STRIDE, 1), (0, 0), (BM, 128), (1, 0))
    wp = tl.make_block_ptr(Weight, (1536, 128), (128, 1), (col, 0), (BN, 128), (1, 0))
    a = tl.load(ap, boundary_check=(0,), padding_option="zero")
    b = tl.load(wp)
    if SKINNY:
        g = tl.dot(a.to(tl.float32), tl.trans(b.to(tl.float32)), input_precision="ieee")
    else:
        g = tl.dot(a, tl.trans(b))
    gp = tl.make_block_ptr(G, (M, 1536), (1536, 1), (0, col), (BM, BN), (1, 0))
    tl.store(gp, g.to(tl.bfloat16), boundary_check=(0,))


@triton.jit
def _tp8_dense(
    X,
    W,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    tile,
):
    if GROUP:
        group = tile // tl.cdiv(GROUP, BN)
        col = group * GROUP + tile % tl.cdiv(GROUP, BN) * BN
        end = tl.minimum((group + 1) * GROUP, N)
        groups: tl.constexpr = tl.cdiv(N, GROUP)
        tiles: tl.constexpr = 7168 // BK
        if N % GROUP:
            group = tl.where((group + 2) * GROUP > N, 0, group)
        group = group % (2 * (groups // 2))
        pivot = group // 2 * (tiles // (groups // 2))
    else:
        col = tile * BN
        end = N
    ap = tl.make_block_ptr(X, (M, 7168), (7168, 1), (0, 0), (BM, BK), (1, 0))
    wp = tl.make_block_ptr(W, (N, 7168), (7168, 1), (col, 0), (BN, BK), (1, 0))
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(7168 // BK):
        if GROUP:
            k = (pivot + tl.where(group % 2 == 0, i, tiles - 1 - i)) % tiles * BK
        else:
            k = i * BK
        a = tl.load(tl.advance(ap, (0, k)), boundary_check=(0,), padding_option="zero")
        b = tl.load(tl.advance(wp, (0, k)), boundary_check=(0,), padding_option="zero")
        acc = tl.dot(a, tl.trans(b), acc)
    rows = tl.arange(0, BM)
    cols = col + tl.arange(0, BN)
    tl.store(
        Out + rows[:, None] * N + cols[None, :],
        acc.to(tl.bfloat16),
        (rows[:, None] < M) & (cols[None, :] < end),
    )


@triton.jit
def _gate_from_hidden(X, W, Fb, Fab, G, tile, M: tl.constexpr, BM: tl.constexpr):
    n: tl.constexpr = 140 if M == 1 else 144
    gn: tl.constexpr = 64
    rows = tl.arange(0, BM)
    x0 = tl.make_block_ptr(X, (M, 7168), (7168, 1), (0, 0), (BM, 128), (1, 0))
    w0 = tl.make_block_ptr(W, (128, 7168), (7168, 1), (0, 0), (128, 128), (1, 0))
    fa = tl.full((BM, 128), 0, tl.float32)
    magnitude = tl.full((BM, 128), 0, tl.float32)
    for _ in range(56):
        a = tl.load(x0, boundary_check=(0,), padding_option="zero")
        b = tl.load(w0)
        fa = tl.dot(a, tl.trans(b), fa)
        magnitude = tl.dot(tl.abs(a), tl.trans(tl.abs(b)), magnitude)
        x0 = tl.advance(x0, (0, 128))
        w0 = tl.advance(w0, (0, 128))
    bound = tl.max(tl.max(magnitude, 1), 0)
    peak = tl.max(tl.max(tl.abs(fa), 1), 0)
    if (bound > 256 * peak) | (bound == float("inf")) | (bound != bound):
        # With strong cancellation, reproduce the ordered gate projection
        # sixteen F_A columns at a time before narrowing and applying F_B.
        bk: tl.constexpr = 128 if M <= 14 else (512 if M == 15 else 256)
        steps: tl.constexpr = 7168 // bk
        ordered = tl.full((BM, 128), 0, tl.bfloat16)
        for part in range(8):
            a = tl.make_block_ptr(X, (M, 7168), (7168, 1), (0, 0), (BM, bk), (1, 0))
            b = tl.make_block_ptr(
                W, (128, 7168), (7168, 1), (part * 16, 0), (16, bk), (1, 0)
            )
            sub = tl.full((BM, 16), 0, tl.float32)
            for i in range(steps):
                k = (
                    (
                        part // 2 * (steps // 4)
                        + tl.where(part % 2 == 0, i, steps - 1 - i)
                    )
                    % steps
                    * bk
                )
                x = tl.load(
                    tl.advance(a, (0, k)), boundary_check=(0,), padding_option="zero"
                )
                w = tl.load(tl.advance(b, (0, k)))
                if M <= 14:
                    x, w = x.to(tl.float32), w.to(tl.float32)
                sub = tl.dot(x, tl.trans(w), sub, input_precision="ieee")
            repeated = tl.broadcast_to(sub.to(tl.bfloat16)[:, None, :], (BM, 8, 16))
            ordered = tl.where(
                tl.arange(0, 128)[None, :] // 16 == part,
                tl.reshape(repeated, (BM, 128)),
                ordered,
            )
        narrow = ordered
    else:
        narrow = fa.to(tl.bfloat16)
    if tile == 0:
        tl.store(
            Fab + rows[:, None] * n + tl.arange(0, 128)[None, :],
            narrow,
            rows[:, None] < M,
        )
    for i in range(8):
        col = (tile * 8 + i) * gn
        v = tl.make_block_ptr(Fb, (1536, 128), (128, 1), (col, 0), (gn, 128), (1, 0))
        weight = tl.load(v)
        if M <= 14:
            g = tl.dot(
                narrow.to(tl.float32),
                tl.trans(weight.to(tl.float32)),
                input_precision="ieee",
            )
        else:
            g = tl.dot(narrow, tl.trans(weight))
        gp = tl.make_block_ptr(G, (M, 1536), (1536, 1), (0, col), (BM, gn), (1, 0))
        tl.store(gp, g.to(tl.bfloat16), boundary_check=(0,))


@triton.jit
def _decode_projection(X, Weight, Fb, Q, Fab, G, M: tl.constexpr, BM: tl.constexpr):
    tile = tl.program_id(0)
    w = Weight + 6144 * 7168
    if tile < 3:
        _gate_from_hidden(X, w, Fb, Fab, G, tile, M, BM)
    elif tile == 3:
        if M <= 14:
            _skinny_projection(X, w, Fab, M, 140 if M == 1 else 144, 16, 512, 8)
        else:
            _tp8_dense(X, w, Fab, M, 144, 16, BM, 16, 512 if M == 15 else 256, 8)
    elif M <= 2:
        _skinny_projection(X, Weight, Q, M, 6144, 64, 1024, tile - 4)
    else:
        _tp8_dense(
            X, Weight, Q, M, 6144, 336, BM, 128, 512 if M < 16 else 256, tile - 4
        )


@triton.jit
def _packed_projection(X, Weight, Q, Fab, M: tl.constexpr, BM: tl.constexpr):
    tile = tl.program_id(0)
    if tile < 9:
        w = Weight + 6144 * 7168
        _tp8_dense(X, w, Fab, M, 144, 32 if M == 64 else 16, BM, 16, 256, tile)
    else:
        _tp8_dense(X, Weight, Q, M, 6144, 336, BM, 128, 256, tile - 9)


@lru_cache(maxsize=128)
def _tp8_kernels(device, m):
    dtype = torch.bfloat16
    bm = max(16, triton.next_power_of_2(m))
    tiles = 96 if m <= 2 else 55  # 18 full groups of 336 columns, then 96 columns.
    if m <= 32:
        grid = (4 + tiles, 1, 1)
        program = _decode_projection.warmup(
            dtype,
            dtype,
            dtype,
            dtype,
            dtype,
            dtype,
            m,
            bm,
            grid=grid,
            multibuffer=False,
        )
        return program[grid], (m, bm), None, ()
    grid = (9 + tiles, 1, 1)
    packed = _packed_projection.warmup(
        dtype, dtype, dtype, dtype, m, bm, grid=grid, multibuffer=False
    )[grid]
    gate_args = (m, 144, bm, 64, False, None)
    grid = (24, 1, 1)
    gate = _gate_output.warmup(
        dtype, dtype, dtype, *gate_args, grid=grid, multibuffer=True
    )[grid]
    return packed, (m, bm), gate, gate_args


@lru_cache(maxsize=32)
def _caller_stream(device_index, handle):
    # The current raw handle selects the matching Python stream for event APIs.
    return torch.npu.current_stream(device_index)


def _can_use_tp8(x, weight, fb):
    import torch_npu

    if (
        weight.shape == (6288, 7168)
        and fb.shape == (1536, 128)
        and not torch.is_autocast_enabled("npu")  # allow-torch-compute
        and not torch.jit.is_tracing()
        and _get_current_dispatch_mode() is None
        and not retrieve_all_functorch_interpreters()
        and torch.autograd.forward_ad._current_level < 0
        and _cube_math_type() in (0, 3)
        and all(
            type(t) in (torch.Tensor, torch.nn.Parameter)
            and t.layout == torch.strided
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and not t.is_neg()
            and not (torch.is_grad_enabled() and t.requires_grad)
            and torch_npu.get_npu_format(t) in (0, 2)
            for t in (x, weight, fb)
        )
    ):
        return (x.data_ptr() | weight.data_ptr() | fb.data_ptr()) % 16 == 0
    return False


def _tp8(x, weight, fb, aux, start, done):
    m = x.size(0)
    n = 140 if m == 1 else 144
    device = x.device.index
    packed, packed_args, gate, gate_args = _tp8_kernels(device, m)
    stream = triton.runtime.driver.active.get_current_stream(device)
    empty = x.new_empty
    q, fab = empty((m, 6144)), empty((m, n))
    if aux is not None:
        caller = _caller_stream(device, stream)
        start.record(caller)
    if gate is None:
        g = empty((m, 1536))
        packed(x, weight, fb, q, fab, g, *packed_args, stream=stream)
    else:
        packed(x, weight, q, fab, *packed_args, stream=stream)
        g = empty((m, 1536))
        gate(fab, fb, g, *gate_args, stream=stream)
    if aux is not None:
        done.record(caller)
        done.wait(aux)
    return q, g, fab.as_strided((m, 12), (n, 1), 128)


# Sparse projections and compressed 2:4 storage.
@triton.jit
def _pack(X, Values, Meta, groups, BLOCK: tl.constexpr):
    g = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lanes = tl.arange(0, 4)
    x = tl.load(X + 4 * g[:, None] + lanes[None, :], g[:, None] < groups, 0)
    first = tl.min(tl.where(x != 0, lanes[None, :], 4), 1)
    first = tl.where(first == 4, 0, first)
    second = tl.min(
        tl.where((x != 0) & (lanes[None, :] != first[:, None]), lanes[None, :], 4), 1
    )
    second = tl.where(second == 4, tl.where(first == 0, 1, 0), second)
    tl.store(Values + 2 * g, tl.load(X + 4 * g + first, g < groups, 0), g < groups)
    tl.store(Values + 2 * g + 1, tl.load(X + 4 * g + second, g < groups, 0), g < groups)
    tl.store(Meta + g, first | (second << 2), g < groups)


@triton.jit
def _unpack(Values, Meta, Out, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group = i // 4
    indices = tl.load(Meta + group, i < size, 0).to(tl.int32)
    a = tl.load(Values + 2 * group, i < size, 0)
    b = tl.load(Values + 2 * group + 1, i < size, 0)
    value = tl.where(i % 4 == (indices & 3), a, tl.where(i % 4 == indices >> 2, b, 0))
    tl.store(Out + i, value, i < size)


class _AscendSemiStructuredTensor(SparseSemiStructuredTensor):
    @staticmethod
    def __new__(cls, shape, packed, meta):
        result = torch.Tensor._make_wrapper_subclass(
            cls, shape, device=packed.device, dtype=packed.dtype
        )
        result.packed, result.meta = packed, meta
        return result

    def __init__(self, shape, packed, meta):
        pass

    def to_dense(self):
        out = self.packed.new_empty(self.shape)
        if out.numel():
            _unpack[(triton.cdiv(out.numel(), 256),)](
                self.packed, self.meta, out, out.numel(), 256
            )
        return out


def compress_2_4(tensor):
    if tensor.device.type != "npu" or tensor.ndim != 2 or tensor.size(1) % 4:
        raise ValueError(
            "Ascend 2:4 storage requires an NPU matrix with K divisible by four"
        )
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.int8):
        raise NotImplementedError(
            f"Unsupported Ascend 2:4 storage dtype {tensor.dtype}"
        )
    m, k = tensor.shape
    values = tensor.new_empty((m, k // 2))
    meta = tensor.new_empty((m, k // 4), dtype=torch.uint8)
    if meta.numel():
        _pack[(triton.cdiv(meta.numel(), 128),)](
            tensor.contiguous(), values, meta, meta.numel(), 128
        )
    return _AscendSemiStructuredTensor(tensor.shape, values, meta)


@triton.jit
def _expand(
    V,
    P,
    I,
    Out,
    size,
    cols: tl.constexpr,
    nnz,
    COO: tl.constexpr,
    ROW: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    PARTS: tl.constexpr,
    COPY_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = (i // PARTS) // cols, (i // PARTS) % cols
    v = tl.full((BLOCK,), 0, Out.dtype.element_ty)
    if COO:
        # Equal coordinates must accumulate in input order, including when
        # duplicates straddle tiles; an atomic scatter changes cancellation.
        for e in range(nnz):
            hit = (row == tl.load(P + e)) & (col == tl.load(I + e))
            term = tl.load(V + e * PARTS + i % PARTS)
            if COPY_BITS:
                v = tl.where(hit, term, v)
            else:
                v = tl.where(hit, v + term, v)
    else:
        index = row // BR if ROW else col // BC
        first = tl.load(P + index, i < size, 0)
        last = tl.load(P + index + 1, i < size, 0)
        for k in range(tl.max(last - first, 0)):
            e = first + k
            other = tl.load(I + e, e < last, -1)
            hit = other == (col // BC if ROW else row // BR)
            pos = (e * BR + row % BR) * BC + col % BC
            valid = (e < last) & hit
            term = tl.load(V + pos * PARTS + i % PARTS, valid, 0)
            if COPY_BITS:
                v = tl.where(valid, term, v)
            else:
                v += term
    tl.store(Out + i, v, i < size)


def _expand_sparse(s):
    coo = s.layout == torch.sparse_coo
    row = s.layout in (torch.sparse_csr, torch.sparse_bsr)
    if coo:
        ptr, index = s._indices().unbind()
        values = s._values()
    else:
        ptr = s.crow_indices() if row else s.ccol_indices()
        index = s.col_indices() if row else s.row_indices()
        values = s.values().detach()
    br, bc = values.shape[1:] if values.ndim == 3 else (1, 1)
    values = values.contiguous()
    out = values.new_empty(s.shape)
    dst = torch.view_as_real(out) if out.is_complex() else out
    src = torch.view_as_real(values) if out.is_complex() else values
    # Canonical compressed indices (and coalesced COO) have one value per
    # coordinate. Move the two 32-bit words verbatim on vector cores without FP64.
    bits = dst.dtype == torch.float64
    if bits:
        if coo and not s.is_coalesced():
            raise NotImplementedError("Ascend KDA requires coalesced FP64 COO storage")
        src, dst = src.view(torch.int32), dst.view(torch.int32)
    _expand[(triton.cdiv(dst.numel(), 128),)](
        src,
        ptr,
        index,
        dst,
        dst.numel(),
        s.size(1),
        s._nnz(),
        coo,
        row,
        br,
        bc,
        dst.numel() // out.numel(),
        bits,
        128,
    )
    return out


@triton.jit
def _narrow_mm(
    X,
    W,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    XS: tl.constexpr,
    XK: tl.constexpr,
    WS: tl.constexpr,
    WK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if Out.dtype.element_ty == tl.int32:
        total = tl.full((BLOCK,), 0, tl.int32)
        for k in range(K):
            a = tl.load(X + row * XS + k * XK).to(tl.int32)
            b = tl.load(W + col * WS + k * WK, col < N, 0).to(tl.int32)
            total += a * b
        value = total
    else:
        total = tl.full((BLOCK,), 0, tl.float32)
        error = tl.full((BLOCK,), 0, tl.float32)
        for k in range(K):
            a = tl.load(X + row * XS + k * XK).to(tl.float32)
            b = tl.load(W + col * WS + k * WK, col < N, 0).to(tl.float32)
            # FP32 represents each BF16/FP16 product exactly. Recover the
            # addition residual before the final narrow rounding.
            term = a * b
            new = total + term
            delta = new - total
            error += (total - (new - delta)) + (term - delta)
            total = new
        value = total + error
    tl.store(Out + row * N + col, value, col < N)


@triton.jit
def _split_fp32(x):
    # Round the upper 12 significand bits so that both halves multiply exactly.
    hi = ((x.to(tl.int32, bitcast=True) + 2048) & -4096).to(tl.float32, bitcast=True)
    return hi, x - hi


@triton.jit
def _fp32_fma(x, y, z):
    # 910B vector FMA rounds the product before adding. Recover the exact
    # product (Dekker) and addition (TwoSum) residuals for ordered BSR blocks.
    xh, xl = _split_fp32(x)
    yh, yl = _split_fp32(y)
    p = x * y
    error = xl * yl - (((p - xh * yh) - xl * yh) - xh * yl)
    total, add_error = _two_sum(p, z)
    correction, residual = _two_sum(error, add_error)
    bits = correction.to(tl.int32, bitcast=True)
    step = tl.where((correction < 0) == (residual < 0), 1, -1)
    bits = tl.where(((bits & 1) == 0) & (residual != 0), bits + step, bits)
    rounded = total + bits.to(tl.float32, bitcast=True)
    return tl.where(tl.abs(total) < float("inf"), rounded, tl.fma(x, y, z))


@triton.jit
def _ordered_bsr(
    V,
    P,
    I,
    D,
    Out,
    N: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    DS: tl.constexpr,
    DK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for e in range(tl.load(P + row // BR), tl.load(P + row // BR + 1)):
        acc = tl.full((BLOCK,), 0, tl.float32)
        at = tl.load(I + e)
        for k in tl.static_range(BC):
            a = tl.load(V + (e * BR + row % BR) * BC + k).to(tl.float32)
            b = tl.load(D + col * DS + (at * BC + k) * DK, col < N, 0).to(tl.float32)
            acc = _fp32_fma(a, b, acc)
        total += acc
    tl.store(Out + row * N + col, total, col < N)


def sparse_projection(x, weight, dense_projection):
    if x.dtype != weight.dtype or x.size(-1) != weight.size(-1):
        raise RuntimeError("KDA projection requires matching dimensions and dtypes")
    if isinstance(x, SparseSemiStructuredTensor) or isinstance(
        weight, SparseSemiStructuredTensor
    ):
        if any(
            isinstance(t, SparseSemiStructuredTensor)
            and not isinstance(t, _AscendSemiStructuredTensor)
            for t in (x, weight)
        ):
            raise NotImplementedError(
                "KDA requires Ascend 2:4 packed values and indices"
            )
        if x.dtype == torch.int8 and x.stride(0) % 16:
            raise RuntimeError("INT8 compressed gate layout is not supported")
        a = x.to_dense() if isinstance(x, _AscendSemiStructuredTensor) else x
        b = (
            weight.to_dense()
            if isinstance(weight, _AscendSemiStructuredTensor)
            else weight
        )
        integer = a.dtype == torch.int8
        if integer:
            # Use aligned word gathers for strided INT8 operands on 910B.
            a = a.new_empty(a.shape, dtype=torch.int32).copy_(a)
            b = b.new_empty(b.shape, dtype=torch.int32).copy_(b)
        out = a.new_empty((a.size(0), b.size(0)))
        if out.numel():
            _narrow_mm[(a.size(0), triton.cdiv(b.size(0), 32))](
                a,
                b,
                out,
                b.size(0),
                a.size(1),
                *a.stride(),
                *b.stride(),
                32,
                enable_fp_fusion=False,
            )
        # The INT8 projection wraps modulo 256. A direct NPU cast saturates.
        return out.view(torch.int8)[:, ::4].contiguous() if integer else out
    right = weight.layout != torch.strided
    sparse = weight if right else x
    transposed = right and sparse.layout == torch.sparse_coo
    if not sparse._nnz():
        m, n = x.size(0), weight.size(0)
        out = torch.empty(
            (n, m) if transposed else (m, n), dtype=x.dtype, device=x.device
        )
        out.view(torch.uint8).zero_()
        return out.mT if transposed else out
    if sparse.layout == torch.sparse_bsr and sparse.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        dense = x if right else weight
        values = sparse.values().detach().contiguous()
        out = dense.new_empty((sparse.size(0), dense.size(0)))
        if out.numel():
            _ordered_bsr[(out.size(0), triton.cdiv(out.size(1), 64))](
                values,
                sparse.crow_indices(),
                sparse.col_indices(),
                dense,
                out,
                out.size(1),
                *values.shape[1:],
                *dense.stride(),
                64,
                enable_fp_fusion=False,
            )
        return out.mT.contiguous() if right else out
    dense = _expand_sparse(sparse)
    out = dense_projection(x, dense) if right else dense_projection(dense, weight)
    return out.mT.contiguous().mT if transposed else out
