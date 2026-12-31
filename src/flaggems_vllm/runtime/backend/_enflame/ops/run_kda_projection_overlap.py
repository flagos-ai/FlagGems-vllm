# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Enflame GCU KDA projection overlap built on Triton kernels."""

from contextlib import contextmanager
from functools import lru_cache
from math import prod
from threading import RLock
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from torch.autograd import forward_ad
from torch.sparse import SparseSemiStructuredTensor

from flaggems_vllm.utils import libentry

__all__ = ["compress_2_4", "run_kda_projection_overlap"]


@libentry()
@triton.jit
def _projection_kernel(
    X,
    W,
    OUT,
    M,
    N,
    K,
    XS,
    XK,
    WS,
    WK,
    OS,
    OK,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IEEE: tl.constexpr,
    UPCAST: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    MASK_A: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for base in range(tl.cdiv(K, BK)):
        k = base * BK + kk
        if EVEN_K:
            if MASK_A:
                a = tl.load(
                    X + rows[:, None] * XS + k[None, :] * XK,
                    rows[:, None] < M,
                    other=0,
                )
            else:
                a = tl.load(X + rows[:, None] * XS + k[None, :] * XK)
        else:
            if MASK_A:
                a = tl.load(
                    X + rows[:, None] * XS + k[None, :] * XK,
                    (rows[:, None] < M) & (k[None, :] < K),
                    other=0,
                )
            else:
                a = tl.load(
                    X + rows[:, None] * XS + k[None, :] * XK,
                    k[None, :] < K,
                    other=0,
                )
        if EVEN_N:
            if EVEN_K:
                b = tl.load(W + k[:, None] * WK + cols[None, :] * WS)
            else:
                b = tl.load(
                    W + k[:, None] * WK + cols[None, :] * WS,
                    k[:, None] < K,
                    other=0,
                )
        else:
            if EVEN_K:
                b = tl.load(
                    W + k[:, None] * WK + cols[None, :] * WS,
                    cols[None, :] < N,
                    other=0,
                )
            else:
                b = tl.load(
                    W + k[:, None] * WK + cols[None, :] * WS,
                    (k[:, None] < K) & (cols[None, :] < N),
                    other=0,
                )
        if UPCAST:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        if IEEE:
            acc = tl.dot(a, b, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)
    out = acc.to(OUT.dtype.element_ty)
    if EVEN_M:
        if EVEN_N:
            tl.store(OUT + rows[:, None] * OS + cols[None, :] * OK, out)
        else:
            tl.store(
                OUT + rows[:, None] * OS + cols[None, :] * OK,
                out,
                cols[None, :] < N,
            )
    else:
        if EVEN_N:
            tl.store(
                OUT + rows[:, None] * OS + cols[None, :] * OK,
                out,
                rows[:, None] < M,
            )
        else:
            tl.store(
                OUT + rows[:, None] * OS + cols[None, :] * OK,
                out,
                (rows[:, None] < M) & (cols[None, :] < N),
            )


@libentry()
@triton.jit
def _precise_projection_kernel(
    X,
    W,
    OUT,
    M,
    N,
    K,
    XS,
    XK,
    WS,
    WK,
    OS,
    OK,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Compensated FP32 accumulation matches CPU FP64 rounding for 2:4 inputs.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    hi = tl.zeros((BM, BN), dtype=tl.float32)
    lo = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(K):
        a = tl.load(X + rows * XS + k * XK, rows < M, other=0).to(tl.float32)
        b = tl.load(W + cols * WS + k * WK, cols < N, other=0).to(tl.float32)
        term = a[:, None] * b[None, :]
        total = hi + term
        big = tl.abs(hi) >= tl.abs(term)
        err = tl.where(big, (hi - total) + term, (term - total) + hi)
        lo += err
        hi = total
    value = hi + lo
    tl.store(
        OUT + rows[:, None] * OS + cols[None, :] * OK,
        value.to(OUT.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@libentry()
@triton.jit
def _int8_projection_kernel(
    X,
    W,
    OUT,
    M,
    N,
    K,
    XS,
    XK,
    WS,
    WK,
    OS,
    OK,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(K):
        a = tl.load(X + rows * XS + k * XK, rows < M, other=0).to(tl.int32)
        b = tl.load(W + cols * WS + k * WK, cols < N, other=0).to(tl.int32)
        acc += a[:, None] * b[None, :]
    tl.store(
        OUT + rows[:, None] * OS + cols[None, :] * OK,
        acc.to(tl.int8),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@libentry()
@triton.jit
def _sparse_expand(
    V,
    P,
    I,
    OUT,
    TOTAL,
    COLS,
    NNZ,
    PS: tl.constexpr,
    IS: tl.constexpr,
    COO: tl.constexpr,
    ROW: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = flat // COLS
    col = flat % COLS
    valid = flat < TOTAL
    value = tl.zeros((BLOCK,), dtype=OUT.dtype.element_ty)
    if COO:
        for entry in range(NNZ):
            rr = tl.load(P + entry * PS)
            cc = tl.load(I + entry * IS)
            v = tl.load(V + entry)
            same = valid & (row == rr) & (col == cc)
            value = tl.where(same, value + v, value)
    else:
        if ROW:
            entity = row // BR
        else:
            entity = col // BC
        first = tl.load(P + entity * PS, valid, 0)
        last = tl.load(P + (entity + 1) * PS, valid, 0)
        span = tl.max(last - first, 0)
        for offset in range(span):
            entry = first + offset
            active = valid & (entry < last)
            index = tl.load(I + entry * IS, active, -1)
            if ROW:
                selected = index == (col // BC)
            else:
                selected = index == (row // BR)
            pos = entry * (BR * BC) + (row % BR) * BC + (col % BC)
            v = tl.load(V + pos, active & selected, 0)
            value += v
    tl.store(OUT + flat, value, valid)


@libentry()
@triton.jit
def _pack24(X, V, META, GROUPS, BLOCK: tl.constexpr):
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = group < GROUPS
    lane = tl.arange(0, 4)
    values = tl.load(X + group[:, None] * 4 + lane[None, :], valid[:, None], 0)
    first4 = tl.min(tl.where(values != 0, lane[None, :], 4), 1)
    first = tl.where(first4 == 4, 0, first4)
    second4 = tl.min(
        tl.where((values != 0) & (lane[None, :] != first[:, None]), lane[None, :], 4),
        1,
    )
    second = tl.where(second4 == 4, tl.where(first == 1, 0, 1), second4)
    a = tl.load(X + group * 4 + first, valid, 0)
    b = tl.load(X + group * 4 + second, valid, 0)
    tl.store(V + group * 2, a, valid)
    tl.store(V + group * 2 + 1, b, valid)
    tl.store(META + group, first | (second << 2), valid)


@libentry()
@triton.jit
def _unpack24(V, META, OUT, TOTAL, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group = pos // 4
    lane = pos % 4
    valid = pos < TOTAL
    bits = tl.load(META + group, valid, 0).to(tl.int32)
    a = tl.load(V + group * 2, valid, 0)
    b = tl.load(V + group * 2 + 1, valid, 0)
    value = tl.where(lane == (bits & 3), a, tl.where(lane == (bits >> 2), b, 0))
    tl.store(OUT + pos, value, valid)


@libentry()
@triton.jit
def _cast_kernel(X, OUT, N, NEG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    for block in range(pid, tl.cdiv(N, BLOCK), programs):
        offs = block * BLOCK + tl.arange(0, BLOCK)
        valid = offs < N
        value = tl.load(X + offs, valid).to(tl.float32)
        if NEG:
            value = -value
        tl.store(OUT + offs, value.to(OUT.dtype.element_ty), valid)


@libentry()
@triton.jit
def _add_kernel(A, B, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    for block in range(pid, tl.cdiv(N, BLOCK), programs):
        offs = block * BLOCK + tl.arange(0, BLOCK)
        valid = offs < N
        a = tl.load(A + offs, valid, 0)
        b = tl.load(B + offs, valid, 0)
        tl.store(OUT + offs, a + b, valid)


@libentry()
@triton.jit
def _bsr_projection(
    V,
    P,
    I,
    DENSE,
    OUT,
    WIDTH,
    PS: tl.constexpr,
    IS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    DS: tl.constexpr,
    DK: tl.constexpr,
    OS: tl.constexpr,
    OK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    first = tl.load(P + (row // BR) * PS)
    last = tl.load(P + (row // BR + 1) * PS)
    for entry in range(first, last):
        block = tl.zeros((BLOCK,), dtype=tl.float32)
        index = tl.load(I + entry * IS)
        for k in tl.static_range(BC):
            v = tl.load(V + entry * (BR * BC) + (row % BR) * BC + k).to(tl.float32)
            d = tl.load(
                DENSE + cols * DS + (index * BC + k) * DK,
                cols < WIDTH,
                other=0,
            ).to(tl.float32)
            block = tl.fma(v, d, block)
        acc += block
    tl.store(
        OUT + row * OS + cols * OK,
        acc.to(OUT.dtype.element_ty),
        cols < WIDTH,
    )


class EnflameSemiStructuredTensor(SparseSemiStructuredTensor):
    """Enflame 2:4 storage: two values and four index bits per group of four."""

    @staticmethod
    def __new__(cls, shape, packed, meta):
        value = torch.Tensor._make_wrapper_subclass(
            cls,
            shape,
            device=packed.device,
            dtype=packed.dtype,
            layout=torch.strided,
        )
        value.packed, value.meta = packed, meta
        return value

    def __init__(self, shape, packed, meta):
        pass

    def to_dense(self):
        out = torch.empty(self.shape, device=self.device, dtype=self.dtype)
        _unpack24[(triton.cdiv(out.numel(), 256),)](
            self.packed, self.meta, out, out.numel(), 256
        )
        return out


def compress_2_4(tensor):
    """Pack an already 2:4-masked matrix without a cuSPARSELt dependency."""
    if tensor.ndim != 2 or tensor.size(1) % 4:
        raise ValueError(
            "Enflame 2:4 storage requires a matrix with K divisible by four"
        )
    tensor = tensor.contiguous()
    m, k = tensor.shape
    packed = torch.empty((m, k // 2), device=tensor.device, dtype=tensor.dtype)
    meta = torch.empty((m, k // 4), device=tensor.device, dtype=torch.uint8)
    _pack24[(triton.cdiv(meta.numel(), 128),)](tensor, packed, meta, meta.numel(), 128)
    return EnflameSemiStructuredTensor(tensor.shape, packed, meta)


def _physical(tensor):
    tensor = tensor.detach()
    return torch._neg_view(tensor) if tensor.is_neg() else tensor


def _logical_copy(tensor):
    tensor = tensor.detach()
    return tensor.clone() if tensor.is_neg() else tensor


def _index_words(tensor):
    tensor = tensor.contiguous()
    if tensor.dtype == torch.int64:
        return tensor.view(torch.int32), 2
    return tensor, 1


def _materialize(tensor):
    if not tensor.numel() or tensor.is_contiguous():
        return tensor
    if tensor.is_neg():
        tensor = torch._neg_view(tensor)
    out = torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    out.copy_(tensor)
    return out


def _needs_materialize(tensor, bk):
    if tensor.is_contiguous():
        return False
    if tensor.ndim != 2 or tensor.is_neg():
        return True
    xs, xk = tensor.stride()
    if xk != 1:
        return True
    if tensor.size(0) > 1 and (xs <= 0 or xs < bk):
        return True
    return False


def _projection_tiles(m, n, k, dtype, upcast):
    if upcast or dtype == torch.float32:
        if dtype == torch.float32:
            return 32, 64, 32, 4, 2
        if n >= 1024:
            bn = 256
            if k >= 512 and k % 512 == 0:
                bk = 512
            elif k >= 256 and k % 256 == 0:
                bk = 256
            elif k >= 128 and k % 128 == 0:
                bk = 128
            elif k >= 64 and k % 64 == 0:
                bk = 64
            else:
                bk = 32
        else:
            bn = 64
            if k >= 1024 and k % 1024 == 0:
                bk = 1024
            elif k >= 512 and k % 512 == 0:
                bk = 512
            elif k >= 256 and k % 256 == 0:
                bk = 256
            elif k >= 128 and k % 128 == 0:
                bk = 128
            elif k >= 64 and k % 64 == 0:
                bk = 64
            else:
                bk = 32
        return 32, bn, bk, 2, 2
    if m <= 14:
        bm = 16
    elif m <= 32:
        bm = 32 if n >= 4096 else 16
    elif m <= 64:
        bm = 64 if n >= 4096 else 32
    else:
        bm = 128 if n >= 4096 else 64
    bn = 64 if n <= 2048 else 128
    if k <= 256 and bm <= 16 and n >= 1024 and m > 16:
        bn = 128
    if bm <= 64 and bn <= 64:
        cap = 1024
    elif bm <= 64:
        cap = 512
    else:
        cap = 256
    if cap >= 1024 and k >= 1024 and k % 1024 == 0:
        bk = 1024
    elif cap >= 512 and k >= 512 and k % 512 == 0:
        bk = 512
    elif k >= 256 and k % 256 == 0:
        bk = 256
    elif k >= 128 and k % 128 == 0:
        bk = 128
    elif k >= 64 and k % 64 == 0:
        bk = 64
    else:
        bk = 32
    nw = 4 if k <= 256 else 2
    ns = 1 if bm >= 128 else 2
    return bm, bn, bk, nw, ns


_launch_cache = {}
_raw_stream_fn = None


def _current_stream(device_index):
    global _raw_stream_fn
    if _raw_stream_fn is None:
        from triton.runtime import driver

        _raw_stream_fn = driver.active.get_current_stream
    return _raw_stream_fn(device_index)


def _launch_projection(
    x,
    weight,
    out,
    m,
    n,
    k,
    x0,
    x1,
    w0,
    w1,
    o0,
    o1,
    bm,
    bn,
    bk,
    ieee,
    upcast,
    even_m,
    even_n,
    even_k,
    mask_a,
    nw,
    ns,
):
    key = (
        x.dtype,
        weight.dtype,
        out.dtype,
        x.data_ptr() % 16 == 0,
        weight.data_ptr() % 16 == 0,
        out.data_ptr() % 16 == 0,
        x.device.index,
        m,
        n,
        k,
        x0,
        x1,
        w0,
        w1,
        o0,
        o1,
        bm,
        bn,
        bk,
        ieee,
        upcast,
        even_m,
        even_n,
        even_k,
        mask_a,
        nw,
        ns,
    )
    grid_x = (m + bm - 1) // bm
    grid_y = (n + bn - 1) // bn
    entry = _launch_cache.get(key)
    if entry is None:
        kernel, _ = _projection_kernel[(grid_x, grid_y)](
            x,
            weight,
            out,
            m,
            n,
            k,
            x0,
            x1,
            w0,
            w1,
            o0,
            o1,
            bm,
            bn,
            bk,
            ieee,
            upcast,
            even_m,
            even_n,
            even_k,
            mask_a,
            num_warps=nw,
            num_stages=ns,
        )
        if kernel is None:
            return
        launcher = kernel.run
        make_prebound = getattr(launcher, "make_prebound_launcher", None)
        prebound = (
            make_prebound(kernel.function, kernel.packed_metadata)
            if make_prebound is not None
            else None
        )
        _launch_cache[key] = (
            prebound,
            launcher,
            kernel.function,
            kernel.packed_metadata,
        )
        return
    prebound, launcher, function, metadata = entry
    args = (
        x,
        weight,
        out,
        m,
        n,
        k,
        x0,
        x1,
        w0,
        w1,
        o0,
        o1,
        bm,
        bn,
        bk,
        ieee,
        upcast,
        even_m,
        even_n,
        even_k,
        mask_a,
    )
    index = x.device.index
    stream = _current_stream(0 if index is None else index)
    if prebound is not None:
        prebound(grid_x, grid_y, 1, stream, *args)
    else:
        launcher(
            grid_x,
            grid_y,
            1,
            stream,
            function,
            metadata,
            None,
            None,
            None,
            *args,
        )


def _densify(tensor):
    if isinstance(tensor, EnflameSemiStructuredTensor):
        return tensor.to_dense()
    if isinstance(tensor, SparseSemiStructuredTensor):
        raise NotImplementedError("Expected Enflame 2:4 compressed storage")
    out = torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    if not tensor._nnz():
        return torch.zeros(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    coo = tensor.layout == torch.sparse_coo
    row = tensor.layout in (torch.sparse_csr, torch.sparse_bsr)
    if coo:
        indices = tensor._indices().unbind(0)
        p_base, p_step = _index_words(indices[0])
        i_base, i_step = _index_words(indices[1])
        values = tensor._values()
    else:
        p_base, p_step = _index_words(
            tensor.crow_indices() if row else tensor.ccol_indices()
        )
        i_base, i_step = _index_words(
            tensor.col_indices() if row else tensor.row_indices()
        )
        values = tensor.values().detach()
    br, bc = values.shape[1:] if values.ndim == 3 else (1, 1)
    values = values.contiguous()
    total = out.numel()
    _sparse_expand[(triton.cdiv(total, 128),)](
        values,
        p_base,
        i_base,
        out,
        total,
        tensor.size(1),
        tensor._nnz(),
        p_step,
        i_step,
        coo,
        row,
        br,
        bc,
        128,
        num_warps=4,
    )
    return out


def _float_projection(
    x, weight, out_dtype=None, *, precise=False, upcast=False, k=None
):
    m = x.size(0)
    if k is None:
        k = x.size(1)
    n = weight.size(0)
    out_dtype = x.dtype if out_dtype is None else out_dtype
    if not m or not n or not k:
        return torch.zeros((m, n), device=x.device, dtype=out_dtype)
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(f"KDA dense mm does not support {x.dtype}")
    if precise:
        x = _materialize(x)
        weight = _materialize(weight)
        out = torch.empty((m, n), device=x.device, dtype=out_dtype)
        _precise_projection_kernel[(triton.cdiv(m, 8), triton.cdiv(n, 32))](
            x,
            weight,
            out,
            m,
            n,
            k,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            8,
            32,
            num_warps=4,
        )
        return out
    bm, bn, bk, nw, ns = _projection_tiles(m, n, k, x.dtype, upcast)
    mask_a = m % bm != 0
    if not x.is_contiguous() and _needs_materialize(x, bk):
        x = _materialize(x)
    if not weight.is_contiguous():
        weight = _materialize(weight)
    out = torch.empty((m, n), device=x.device, dtype=out_dtype)
    _launch_projection(
        x,
        weight,
        out,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        bm,
        bn,
        bk,
        upcast or x.dtype == torch.float32,
        upcast,
        not mask_a,
        n % bn == 0,
        k % bk == 0,
        mask_a,
        nw,
        ns,
    )
    return out


def _int8_projection(x, weight):
    m, k = x.size(0), x.size(1)
    n = weight.size(0)
    if not m or not n or not k:
        return torch.zeros((m, n), device=x.device, dtype=x.dtype)
    x = _materialize(x)
    weight = _materialize(weight)
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    _int8_projection_kernel[(triton.cdiv(m, 16), triton.cdiv(n, 128))](
        x,
        weight,
        out,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        16,
        128,
        num_warps=4,
    )
    return out


def _ordered_bsr(sparse, dense, right):
    rows = sparse.size(0)
    width = dense.size(0)
    values = sparse.values().detach().contiguous()
    p_base, p_step = _index_words(sparse.crow_indices())
    i_base, i_step = _index_words(sparse.col_indices())
    dense = _materialize(dense)
    out = torch.empty((rows, width), device=dense.device, dtype=dense.dtype)
    _bsr_projection[(rows, triton.cdiv(width, 64))](
        values,
        p_base,
        i_base,
        dense,
        out,
        width,
        p_step,
        i_step,
        values.shape[1],
        values.shape[2],
        dense.stride(0),
        dense.stride(1),
        out.stride(0),
        out.stride(1),
        64,
        num_warps=4,
    )
    return out.mT.contiguous() if right else out


def _sparse_projection(x, weight):
    right = weight.layout != torch.strided
    sparse = weight if right else x
    m, n = x.size(0), weight.size(0)
    transpose = right and sparse.layout == torch.sparse_coo
    if sparse._nnz() == 0 or not m or not n or not weight.size(1):
        out = torch.zeros(
            (n, m) if transpose else (m, n), device=x.device, dtype=x.dtype
        )
        return out.mT if transpose else out
    if sparse.layout == torch.sparse_bsr and x.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        dense = x if right else weight
        return _ordered_bsr(sparse, dense, right)
    left = _densify(x) if x.layout != torch.strided else x
    right_dense = _densify(weight) if weight.layout != torch.strided else weight
    out = _float_projection(left, right_dense)
    if transpose:
        return out.mT.contiguous().mT
    return out


def general_projection(x, weight):
    if x.size(-1) != weight.size(-1) or x.dtype != weight.dtype:
        raise RuntimeError("KDA projection requires matching dimensions and dtypes")
    if x.ndim == 3:
        if weight.ndim != 3 or x.size(0) != weight.size(0):
            raise ValueError("Expected matching batches for KDA projection")
        if not x.numel() or not weight.numel():
            return x.new_zeros((*x.shape[:-1], weight.size(-2)))
        if x.size(0) == 1:
            return general_projection(x[0], weight[0]).unsqueeze(0)
        out = torch.empty(
            (x.size(0), x.size(-2), weight.size(-2)),
            device=x.device,
            dtype=x.dtype,
        )
        for index in range(x.size(0)):
            out[index].copy_(general_projection(x[index], weight[index]))
        return out
    m, k = x.shape
    n = weight.size(0)
    compressed = isinstance(x, SparseSemiStructuredTensor) or isinstance(
        weight, SparseSemiStructuredTensor
    )
    if compressed:
        if x.dtype == torch.int8 and x.stride(0) % 16:
            raise RuntimeError("KDA INT8 compressed gate layout is not supported")
        left = _densify(x) if isinstance(x, SparseSemiStructuredTensor) else x
        right = (
            _densify(weight)
            if isinstance(weight, SparseSemiStructuredTensor)
            else weight
        )
        if x.dtype == torch.int8:
            return _int8_projection(left, right)
        return _float_projection(left, right, precise=True)
    if x.layout != torch.strided or weight.layout != torch.strided:
        return _sparse_projection(x, weight)
    if not m or not n or not k:
        return torch.zeros((m, n), device=x.device, dtype=x.dtype)
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(f"KDA dense mm does not support {x.dtype}")
    return _float_projection(x, weight)


@torch.library.custom_op("flaggems_vllm::enflame_kda_dense_projection", mutates_args=())
def _enflame_kda_dense_projection(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return general_projection(x, weight)


@_enflame_kda_dense_projection.register_fake
def _enflame_kda_dense_projection_fake(x, weight):
    torch._check(
        x.ndim in (2, 3)
        and x.ndim == weight.ndim
        and x.dtype == weight.dtype
        and x.device == weight.device
    )
    torch._check(x.size(-1) == weight.size(-1))
    if x.ndim == 3:
        torch._check(x.size(0) == weight.size(0))
    return x.new_empty((*x.shape[:-1], weight.size(-2)))


def _dense_setup(ctx, inputs, output):
    x, weight = inputs
    ctx.save_for_backward(
        weight if ctx.needs_input_grad[0] else None,
        x if ctx.needs_input_grad[1] else None,
    )


def _dense_backward(ctx, grad):
    weight, x = ctx.saved_tensors
    dx = _enflame_kda_dense_projection(grad, weight.mH) if weight is not None else None
    dw = _enflame_kda_dense_projection(grad.mT, x.mH) if x is not None else None
    return dx, dw


torch.library.register_autograd(
    _enflame_kda_dense_projection,
    _dense_backward,
    setup_context=_dense_setup,
)


def _cast_tensor(tensor, dtype):
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    negate = tensor.is_neg()
    if negate:
        tensor = torch._neg_view(tensor)
    out = torch.empty(tensor.shape, device=tensor.device, dtype=dtype)
    count = out.numel()
    if count:
        _cast_kernel[(min(triton.cdiv(count, 256), 65535),)](
            tensor, out, count, negate, 256
        )
    return out


_autocast_lock = RLock()


@lru_cache(maxsize=None)
def _autocast_token(device):
    return torch.empty(0, device=device, dtype=torch.float32, requires_grad=True)


def _cache_token(device):
    key = torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastPrivateUse1)
    # Empty zero-size token cache, not an op output computation.
    return torch.ops.aten.einsum.default.redispatch(  # allow-torch-compute
        key, "i->i", [_autocast_token(device)]
    )._base


def _amp_copy(tensor, dtype):
    if (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.layout == torch.strided
        and tensor.dtype == torch.float32
        and tensor.requires_grad
        and tensor.is_leaf
        and not tensor._is_view()
        # read autocast / inference-mode flags only, no kernel launch
        and torch.is_autocast_cache_enabled()  # allow-torch-compute
        and not torch.is_inference_mode_enabled()  # allow-torch-compute
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._is_cached_tensor(tensor)
    ):
        with _autocast_lock:
            token = _cache_token(tensor.device)
            if not hasattr(token, "_kda_casts"):
                token._kda_casts = {}
            key = tensor._cdata
            stream = getattr(torch, tensor.device.type).current_stream(tensor.device)
            if key not in token._kda_casts:
                with torch.set_grad_enabled(True):
                    converted = torch.empty_like(tensor, dtype=dtype).copy_(tensor)
                ready = stream.record_event()
                token._kda_casts[key] = (tensor, converted, stream, ready)
            _, converted, producer, ready = token._kda_casts[key]
            if producer != stream:
                stream.wait_event(ready)
                converted.record_stream(stream)
            return converted
    return _cast_tensor(tensor, dtype)


@torch.library.custom_op("flaggems_vllm::enflame_kda_amp_copy", mutates_args=())
def _enflame_kda_amp_copy(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return _amp_copy(x, dtype)


@_enflame_kda_amp_copy.register_fake
def _enflame_kda_amp_copy_fake(x, dtype):
    return torch.empty_like(x, dtype=dtype)


def _amp_setup(ctx, inputs, output):
    ctx.input_dtype = inputs[0].dtype


def _amp_backward(ctx, grad):
    return _enflame_kda_amp_copy(grad, ctx.input_dtype), None


torch.library.register_autograd(
    _enflame_kda_amp_copy, _amp_backward, setup_context=_amp_setup
)


def _autocast_operand(tensor, dtype):
    if not tensor.is_floating_point() or tensor.dtype in (torch.float64, dtype):
        return tensor
    if torch.compiler.is_compiling():
        return _enflame_kda_amp_copy(tensor, dtype)
    return _amp_copy(tensor, dtype)


@torch.library.custom_op("flaggems_vllm::enflame_kda_add_tangents", mutates_args=())
def _add_tangents(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left, right = left.contiguous(), right.contiguous()
    out = torch.empty_like(left)
    count = out.numel()
    if count:
        _add_kernel[(min(triton.cdiv(count, 1024), 65535),)](
            left, right, out, count, 1024
        )
    return out


@_add_tangents.register_fake
def _add_tangents_fake(left, right):
    return left.new_empty(left.shape)


def _apply_projection_function(function, left, right):
    from flaggems_vllm.ops.run_kda_projection_overlap import (
        _apply_projection_function as apply_shared,
    )

    return apply_shared(function, left, right)


class _AddTangents(torch.autograd.Function):
    @staticmethod
    def forward(left, right):
        return _add_tangents(left, right)

    @staticmethod
    def jvp(ctx, left, right):
        if left is None:
            return right
        if right is None:
            return left
        return _apply_projection_function(_AddTangents, left, right)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def vmap(info, in_dims, left, right):
        left_dim, right_dim = in_dims
        batch = info.batch_size
        left = (
            left.expand(batch, *left.shape)
            if left_dim is None
            else left.movedim(left_dim, 0)
        )
        right = (
            right.expand(batch, *right.shape)
            if right_dim is None
            else right.movedim(right_dim, 0)
        )
        return _apply_projection_function(_AddTangents, left, right), 0

    @staticmethod
    def backward(ctx, grad):
        return grad, grad


def _conjugate_operand(tensor):
    from flaggems_vllm.ops.run_kda_projection_overlap import (
        _conjugate_operand as conjugate_shared,
    )

    return conjugate_shared(tensor)


def _projection(x, weight):
    if (
        x.layout == weight.layout == torch.strided
        and not isinstance(x, SparseSemiStructuredTensor)
        and not isinstance(weight, SparseSemiStructuredTensor)
    ):
        return _enflame_kda_dense_projection(x, weight)
    return general_projection(x, weight)


class _EnflameProjection(torch.autograd.Function):
    """Match the autograd edge on native mm branches only."""

    @staticmethod
    def forward(x, wt):
        return _projection(x, wt.mT)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, wt = inputs
        ctx.save_for_backward(
            wt if ctx.needs_input_grad[0] else None,
            x if ctx.needs_input_grad[1] else None,
        )
        ctx.x_column_major = (
            x.layout == torch.strided
            and x.stride(-2) == 1
            and x.stride(-1) == x.size(-2)
        )
        ctx.w_row_major = (
            wt.layout == torch.strided
            and wt.stride(-2) == 1
            and wt.stride(-1) == wt.size(-2)
        )
        ctx.save_for_forward(*inputs)
        ctx.set_materialize_grads(False)

    @staticmethod
    def vmap(info, in_dims, x, wt):
        x_dim, weight_dim = in_dims
        batch = info.batch_size
        if weight_dim is not None:
            weight = wt.movedim(weight_dim, 0).mT
            if x_dim is None and x.ndim == 2 and x.requires_grad:
                n, k = weight.shape[-2:]
                out = _mm_projection(weight.reshape(batch * n, k), x)
                return out.reshape(batch, n, x.size(0)).mT.contiguous(), 0
        else:
            weight = wt.mT
        x = x.expand(batch, *x.shape) if x_dim is None else x.movedim(x_dim, 0)
        prefix, m, k = x.shape[:-2], x.size(-2), x.size(-1)
        if weight_dim is None:
            if weight.ndim == 2 and (
                not x.numel() or weight.requires_grad or x.stride(0) == m * x.stride(1)
            ):
                rows = x.reshape(prod(prefix) * m, k)
                return (
                    _mm_projection(rows, weight).reshape(*prefix, m, weight.size(0)),
                    0,
                )
            weight = weight.expand(batch, *weight.shape)
        n = weight.size(-2)
        count = prod(prefix)
        out = _mm_projection(x.reshape(count, m, k), weight.reshape(count, n, k))
        return out.reshape(*prefix, m, n), 0

    @staticmethod
    def jvp(ctx, dx, dwt):
        x, wt = ctx.saved_tensors
        weight = wt.mT
        dw = dwt.mT if dwt is not None else None
        if dx is None:
            return _mm_projection(x, dw)
        if dw is None:
            return _mm_projection(dx, weight)
        return _apply_projection_function(
            _AddTangents, _mm_projection(dx, weight), _mm_projection(x, dw)
        )

    @staticmethod
    def backward(ctx, grad):
        wt, x = ctx.saved_tensors
        dx = dw = None
        if wt is not None:
            dx = (
                _mm_projection(_conjugate_operand(wt), grad).mT
                if ctx.x_column_major
                else _mm_projection(grad, _conjugate_operand(wt))
            )
        if x is not None:
            if ctx.w_row_major:
                dw = _mm_projection(grad.mT, _conjugate_operand(x).mT).mT
            else:
                dw = _mm_projection(_conjugate_operand(x).mT, grad.mT)
        return dx, dw


def _legacy_batch_level(tensor):
    level = 0
    while torch._C._functorch.is_legacy_batchedtensor(tensor):
        level += 1
        tensor = torch._remove_batch_dim(tensor, level, 1, 0)
    return level


def _legacy_projection(x, weight):
    x_level, weight_level = _legacy_batch_level(x), _legacy_batch_level(weight)
    level = max(x_level, weight_level)

    def unwrap(tensor, tensor_level):
        if tensor_level != level:
            return tensor, None
        return torch._remove_batch_dim(tensor, level, 1, 0), 0

    x, xd = unwrap(x, x_level)
    weight, wd = unwrap(weight, weight_level)
    batch = x.size(0) if xd is not None else weight.size(0)
    out, dim = _EnflameProjection.vmap(
        SimpleNamespace(batch_size=batch), (xd, wd), x, weight.mT
    )
    return torch._add_batch_dim(out, dim, level)


def _mm_projection(x, weight):
    if (
        torch.compiler.is_compiling()
        and x.layout == weight.layout == torch.strided
        and not (
            isinstance(x, SparseSemiStructuredTensor)
            or isinstance(weight, SparseSemiStructuredTensor)
        )
    ):
        return _projection(x, weight)
    ft = torch._C._functorch
    if ft.is_legacy_batchedtensor(x) or ft.is_legacy_batchedtensor(weight):
        return _legacy_projection(x, weight)
    if (
        torch._C._are_functorch_transforms_active()
        or forward_ad._current_level >= 0
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        return _apply_projection_function(_EnflameProjection, x, weight.mT)
    if (
        not torch.compiler.is_compiling()
        and not torch._C._len_torch_dispatch_stack()
        and not torch.jit.is_tracing()
        and x.layout == weight.layout == torch.strided
        and not isinstance(x, SparseSemiStructuredTensor)
        and not isinstance(weight, SparseSemiStructuredTensor)
    ):
        return general_projection(x, weight)
    return _projection(x, weight)


def _record_projection_stream(tensor, stream=None):
    if torch.compiler.is_compiling():
        from flaggems_vllm.ops.run_kda_projection_overlap import (
            _record_projection_stream as record_shared,
        )

        return record_shared(tensor)
    transforms = torch._C._functorch
    while transforms.is_functorch_wrapped_tensor(tensor):
        tensor = transforms.get_unwrapped(tensor)
    if hasattr(tensor, "record_stream"):
        if stream is None:
            stream = torch.cuda.current_stream(tensor.device)
        tensor.record_stream(stream)


@contextmanager
def _gate_stream(aux, start, done, caller=None):
    if aux is None:
        yield
        return
    prev = caller if caller is not None else torch.cuda.current_stream()
    torch.cuda.set_stream(aux)
    try:
        start.wait(aux)
        try:
            yield
        finally:
            done.record(aux)
    finally:
        torch.cuda.set_stream(prev)
        done.wait(prev)


def _skinny(x, weight):
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.layout != torch.strided
        or weight.layout != torch.strided
        or x.size(1) != weight.size(1)
        or x.stride(1) != 1
        or weight.stride(1) != 1
        or x.stride(0) % 8
        or weight.stride(0) % 8
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        raise ValueError("Small-M KDA kernels require aligned dense BF16 storage")
    return _float_projection(
        _physical(x),
        _physical(weight),
        out_dtype=torch.bfloat16,
        upcast=x.size(0) <= 2,
    )


def _small_gate(fab, fb, *, logical_fb):
    a = _physical(fab)
    if logical_fb:
        b = _logical_copy(fb)
    else:
        b = _physical(fb)
    return _float_projection(a, b, out_dtype=torch.bfloat16, upcast=False, k=128)


def run_kda_projection_overlap(
    hidden_states,
    packed_weight,
    f_b_weight,
    aux_stream,
    events,
):
    x, weight, fb = hidden_states, packed_weight, f_b_weight
    if x.ndim != 2 or weight.ndim != 2 or fb.ndim != 2:
        raise ValueError("KDA projection expects three matrices")
    if weight.device != x.device or fb.device != x.device:
        raise ValueError("KDA projection inputs must share a device")
    if (
        aux_stream is not None
        and not torch.compiler.is_compiling()
        and aux_stream.device != x.device
    ):
        raise ValueError("aux_stream must belong to the input device")
    m = x.size(0)
    if m == 0:
        raise ValueError("skinny-N requires a positive token count")
    if weight.layout != torch.strided or isinstance(weight, SparseSemiStructuredTensor):
        raise RuntimeError("KDA packed weights must support row slicing")
    if m <= 14 and (
        isinstance(x, SparseSemiStructuredTensor)
        or isinstance(fb, SparseSemiStructuredTensor)
    ):
        raise ValueError("Small-M KDA kernels require dense BF16 storage")

    if torch.is_autocast_enabled(x.device.type):  # allow-torch-compute
        amp_dtype = torch.get_autocast_dtype(x.device.type)  # allow-torch-compute
    else:
        amp_dtype = None
    plain = (
        amp_dtype is None
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and not torch.jit.is_tracing()
        and forward_ad._current_level < 0
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or weight.requires_grad or fb.requires_grad)
        )
    )

    def project(a, b):
        if amp_dtype is not None:
            a = _autocast_operand(a, amp_dtype)
            b = _autocast_operand(b.mT, amp_dtype).mT
        return _mm_projection(a, b)

    start, done = events
    caller = None
    if aux_stream is not None:
        caller = torch.cuda.current_stream(x.device)
        start.record(caller)
    q = _skinny(x, weight[:6144]) if m <= 2 else project(x, weight[:6144])
    with _gate_stream(aux_stream, start, done, caller):
        if m == 1:
            fab = _skinny(x, weight[6144:6284])
            if fab.size(1) != 140 or fb.shape != (1536, 128):
                raise ValueError("Invalid single-token KDA gate geometry")
            g = _small_gate(fab, fb, logical_fb=True)
        elif m <= 14:
            if weight.size(0) != 6288 or fb.shape != (1536, 128):
                raise ValueError("Invalid small-M KDA gate geometry")
            fab = _skinny(x, weight[6144:])
            g = _small_gate(fab, fb, logical_fb=False)
        else:
            fab = project(x, weight[6144:])
            if (
                plain
                and type(fab) is torch.Tensor
                and type(fb) is torch.Tensor
                and fab.layout == torch.strided
                and fb.layout == torch.strided
                and fab.dtype == torch.bfloat16
                and fb.dtype == torch.bfloat16
                and fab.size(1) >= 128
                and fb.size(1) == 128
            ):
                g = _float_projection(
                    fab, _physical(fb), out_dtype=torch.bfloat16, k=128
                )
            else:
                g = project(fab[:, :128], fb)
    if aux_stream is not None:
        for value in (fab, g):
            _record_projection_stream(value, caller)
    return q, g, fab[:, 128:140]
