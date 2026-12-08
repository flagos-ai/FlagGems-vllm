# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Kimi-K3 KDA projection on MACA (mcBLAS and Triton).

The C550 skinny projections load BF16 operands and accumulate in FP32.
For 2 to 14 tokens, F_A uses split-K for even batches and an ordered
reduction for odd batches. The gate rounds F_A to BF16 before F_B.
"""

import ctypes
import logging
import os
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.sparse import SparseSemiStructuredTensor

from flaggems_vllm.utils import libentry


@libentry()
@triton.jit
def _projection_kernel(
    X,
    W,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XS: tl.constexpr,
    XK: tl.constexpr,
    WS: tl.constexpr,
    WK: tl.constexpr,
    OS: tl.constexpr,
    OK: tl.constexpr,
    COMPLEX: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    real = tl.full((BN,), 0, tl.float64)
    imag = tl.full((BN,), 0, tl.float64)
    for base in range(tl.cdiv(K, BK)):
        k = base * BK + kk
        a = tl.load(X + row * XS + k * XK, k < K, 0).to(tl.float64)
        b = tl.load(
            W + col[:, None] * WS + k[None, :] * WK,
            (col[:, None] < N) & (k[None, :] < K),
            0,
        ).to(tl.float64)
        if COMPLEX:
            ai = tl.load(X + row * XS + k * XK + 1, k < K, 0).to(tl.float64)
            bi = tl.load(
                W + col[:, None] * WS + k[None, :] * WK + 1,
                (col[:, None] < N) & (k[None, :] < K),
                0,
            ).to(tl.float64)
            real += tl.sum(a[None, :] * b - ai[None, :] * bi, 1)
            imag += tl.sum(a[None, :] * bi + ai[None, :] * b, 1)
        else:
            real += tl.sum(a[None, :] * b, 1)
    if OUT.dtype.element_ty == tl.float16 or OUT.dtype.element_ty == tl.bfloat16:
        real = real.to(tl.float32)
    tl.store(OUT + row * OS + col * OK, real, col < N)
    if COMPLEX:
        tl.store(OUT + row * OS + col * OK + 1, imag, col < N)


def _triton_projection(x, weight):
    x = x.clone() if x.is_neg() or x.is_conj() else x
    weight = weight.clone() if weight.is_neg() or weight.is_conj() else weight
    out = torch.empty((x.size(0), weight.size(0)), device=x.device, dtype=x.dtype)
    complex_input = x.is_complex()
    a = torch.view_as_real(x) if complex_input else x
    b = torch.view_as_real(weight) if complex_input else weight
    c = torch.view_as_real(out) if complex_input else out
    _projection_kernel[(x.size(0), triton.cdiv(weight.size(0), 16))](
        a,
        b,
        c,
        x.size(0),
        weight.size(0),
        x.size(1),
        *a.stride()[:2],
        *b.stride()[:2],
        *c.stride()[:2],
        complex_input,
        16,
        32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@libentry()
@triton.jit
def _float_copy(
    X,
    OUT,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + (i // COLS) * RS + (i % COLS) * CS, i < ROWS * COLS, 0)
    tl.store(OUT + i, value.to(tl.float32), i < ROWS * COLS)


def _fp32_projection(x, weight, *, physical=True):
    operands = []
    for tensor in (x, weight):
        if not physical and (tensor.is_neg() or tensor.is_conj()):
            tensor = tensor.clone()
        value = torch.empty(tensor.shape, device=tensor.device, dtype=torch.float32)
        _float_copy[(triton.cdiv(tensor.numel(), 256),)](
            tensor,
            value,
            *tensor.shape,
            *tensor.stride(),
            256,
        )
        operands.append(value)
    result = _real_projection(*operands)
    return torch.empty(result.shape, device=x.device, dtype=x.dtype).copy_(result)


@lru_cache(maxsize=1)
def _mcblas_gemm():
    gemm = ctypes.CDLL("libmcblas.so").mcblasGemmEx
    p, i = ctypes.c_void_p, ctypes.c_int
    gemm.argtypes = (p, i, i, i, i, i, p, p, i, i, p, i, i, p, p, i, i, i, i)
    gemm.restype = i
    return gemm


@lru_cache(maxsize=1)
def _mcblaslt():
    return ctypes.CDLL("libmcblasLt.so")


def _real_projection(x, weight):
    from flaggems_vllm.ops.run_kda_projection_overlap import (
        _blas_operand,
        _lt_projection,
    )

    x = x.clone() if x.is_neg() else x
    weight = weight.clone() if weight.is_neg() else weight
    m, k = x.shape
    n = weight.size(0)
    out = x.new_empty((m, n))
    a, ta, lda = _blas_operand(weight, transpose=False)
    b, tb, ldb = _blas_operand(x, transpose=True)
    # MACA uses the legacy handle's TF32 math mode for reduced-precision FP32.
    if (
        x.dtype == torch.float32
        and not torch.backends.cuda.matmul.allow_tf32
        and torch.backends.cuda.preferred_blas_library()  # allow-torch-compute
        == torch._C._BlasBackend.Cublaslt
    ):
        if _lt_projection(
            a,
            b,
            out,
            ta,
            tb,
            lda,
            ldb,
            k,
            workspace_size=1024 * 1024,
            library=_mcblaslt(),
            prefix="mcblasLt",
        ):
            return out
    # macaDataType and mcblasComputeType from the MACA mcblas.h ABI.
    element = {
        torch.float16: 2,
        torch.bfloat16: 14,
        torch.float32: 0,
        torch.float64: 1,
    }[x.dtype]
    compute = 70 if x.dtype == torch.float64 else 68
    scalar = ctypes.c_double if x.dtype == torch.float64 else ctypes.c_float
    alpha, beta = scalar(1), scalar(0)
    status = _mcblas_gemm()(
        torch.cuda.current_blas_handle(),
        ta,
        tb,
        n,
        m,
        k,
        ctypes.byref(alpha),
        a.data_ptr(),
        element,
        lda,
        b.data_ptr(),
        element,
        ldb,
        ctypes.byref(beta),
        out.data_ptr(),
        element,
        n,
        compute,
        -1,
    )
    if status:
        raise RuntimeError(
            f"KDA mcblasGemmEx failed for {x.dtype} with status {status}"
        )
    return out


@lru_cache(None)
def autocast_cache():
    # A zero-element token tracks the native cache lifetime. Only copies and
    # allocations are involved; no target input is computed by PyTorch.
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="_fg_kda_metax_cache",
        cpp_sources=r"""
#include <ATen/autocast_mode.h>
#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cache_token", [](const at::Tensor& t) {
        TORCH_CHECK(t.numel() == 0 && t.is_cuda());
        return at::autocast::cached_cast(at::autocast::get_autocast_dtype(at::kCUDA), t);
    });
}
""",
        no_implicit_headers=True,
        extra_cflags=["-O0"],
    )


@libentry()
@triton.jit
def _complex_combine(A, B, C, D, OUT, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    real = tl.load(A + i, i < SIZE, 0) - tl.load(B + i, i < SIZE, 0)
    imag = tl.load(C + i, i < SIZE, 0) + tl.load(D + i, i < SIZE, 0)
    tl.store(OUT + 2 * i, real, i < SIZE)
    tl.store(OUT + 2 * i + 1, imag, i < SIZE)


def _complex_projection(x, weight):
    x = x.clone() if x.is_neg() or x.is_conj() else x
    weight = weight.clone() if weight.is_neg() or weight.is_conj() else weight
    a, b = torch.view_as_real(x), torch.view_as_real(weight)
    rr = _real_projection(a[..., 0], b[..., 0])
    ii = _real_projection(a[..., 1], b[..., 1])
    ri = _real_projection(a[..., 0], b[..., 1])
    ir = _real_projection(a[..., 1], b[..., 0])
    out = torch.empty(rr.shape, device=x.device, dtype=x.dtype)
    _complex_combine[(triton.cdiv(out.numel(), 256),)](
        rr,
        ii,
        ri,
        ir,
        torch.view_as_real(out),
        out.numel(),
        256,
    )
    return out


@libentry()
@triton.jit
def _bsr_projection(
    V,
    P,
    I,
    DENSE,
    OUT,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    DS: tl.constexpr,
    DK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    first, last = tl.load(P + row // BR), tl.load(P + row // BR + 1)
    for entry in range(first, last):
        block = tl.full((BLOCK,), 0, tl.float32)
        index = tl.load(I + entry)
        for k in tl.static_range(BC):
            v = tl.load(V + entry * BR * BC + (row % BR) * BC + k).to(tl.float32)
            d = tl.load(DENSE + col * DS + (index * BC + k) * DK, col < WIDTH, 0).to(
                tl.float32
            )
            block = tl.fma(v, d, block)
        acc += block
    tl.store(OUT + row * WIDTH + col, acc, col < WIDTH)


def _ordered_bsr(sparse, dense, right):
    rows, width = sparse.size(0), dense.size(0)
    values = sparse.values().contiguous()
    out = torch.empty((rows, width), device=dense.device, dtype=dense.dtype)
    _bsr_projection[(rows, triton.cdiv(width, 64))](
        values,
        sparse.crow_indices(),
        sparse.col_indices(),
        dense,
        out,
        rows,
        width,
        *values.shape[1:],
        *dense.stride(),
        64,
        num_warps=4,
    )
    return out.mT.contiguous() if right else out


@libentry()
@triton.jit
def _sparse_expand(
    V,
    P,
    I,
    OUT,
    TOTAL: tl.constexpr,
    COLS: tl.constexpr,
    NNZ,
    COO: tl.constexpr,
    ROW: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    element = flat // PARTS
    component = flat % PARTS
    row, col = element // COLS, element % COLS
    value = tl.full((BLOCK,), 0, OUT.dtype.element_ty)
    if COO:
        for entry in range(NNZ):
            rr, cc = tl.load(P + entry), tl.load(I + entry)
            v = tl.load(V + entry * PARTS + component)
            value = tl.where((row == rr) & (col == cc), value + v, value)
    else:
        entity = row // BR if ROW else col // BC
        first = tl.load(P + entity, flat < TOTAL, 0)
        last = tl.load(P + entity + 1, flat < TOTAL, 0)
        for offset in range(tl.max(last - first, 0)):
            entry = first + offset
            index = tl.load(I + entry, entry < last, -1)
            selected = index == (col // BC if ROW else row // BR)
            pos = entry * BR * BC + (row % BR) * BC + col % BC
            v = tl.load(V + pos * PARTS + component, (entry < last) & selected, 0)
            value += v
    tl.store(OUT + flat, value, flat < TOTAL)


@libentry()
@triton.jit
def _pack24(X, V, META, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, 4)
    values = tl.load(X + group[:, None] * 4 + lane[None, :], group[:, None] < GROUPS, 0)
    first = tl.min(tl.where(values != 0, lane[None, :], 4), 1)
    first = tl.where(first == 4, 0, first)
    second = tl.min(
        tl.where((values != 0) & (lane[None, :] != first[:, None]), lane[None, :], 4), 1
    )
    second = tl.where(second == 4, tl.where(first == 1, 0, 1), second)
    a = tl.load(X + group * 4 + first, group < GROUPS, 0)
    b = tl.load(X + group * 4 + second, group < GROUPS, 0)
    tl.store(V + group * 2, a, group < GROUPS)
    tl.store(V + group * 2 + 1, b, group < GROUPS)
    tl.store(META + group, first | (second << 2), group < GROUPS)


@libentry()
@triton.jit
def _unpack24(V, META, OUT, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group, lane = pos // 4, pos % 4
    bits = tl.load(META + group, pos < TOTAL, 0).to(tl.int32)
    a = tl.load(V + group * 2, pos < TOTAL, 0)
    b = tl.load(V + group * 2 + 1, pos < TOTAL, 0)
    tl.store(
        OUT + pos,
        tl.where(lane == (bits & 3), a, tl.where(lane == (bits >> 2), b, 0)),
        pos < TOTAL,
    )


class MetaXSemiStructuredTensor(SparseSemiStructuredTensor):
    """MetaX 2:4 storage: two values and four index bits per group of four."""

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
        raise ValueError("MetaX 2:4 storage requires a matrix with K divisible by four")
    tensor = tensor.contiguous()
    m, k = tensor.shape
    packed = torch.empty((m, k // 2), device=tensor.device, dtype=tensor.dtype)
    meta = torch.empty((m, k // 4), device=tensor.device, dtype=torch.uint8)
    _pack24[(triton.cdiv(meta.numel(), 128),)](tensor, packed, meta, meta.numel(), 128)
    return MetaXSemiStructuredTensor(tensor.shape, packed, meta)


def _densify(tensor):
    if isinstance(tensor, MetaXSemiStructuredTensor):
        return tensor.to_dense()
    if isinstance(tensor, SparseSemiStructuredTensor):
        raise NotImplementedError("Expected MetaX 2:4 compressed storage")
    out = torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    coo = tensor.layout == torch.sparse_coo
    row = tensor.layout in (torch.sparse_csr, torch.sparse_bsr)
    if coo:
        ptr, index = tensor._indices().unbind(0)
        values = tensor._values()
    else:
        ptr = tensor.crow_indices() if row else tensor.ccol_indices()
        index = tensor.col_indices() if row else tensor.row_indices()
        values = tensor.values().detach()
    br, bc = values.shape[1:] if values.ndim == 3 else (1, 1)
    values = values.contiguous()
    parts = 2 if tensor.is_complex() else 1
    source = torch.view_as_real(values) if parts == 2 else values
    target = torch.view_as_real(out) if parts == 2 else out
    total = out.numel() * parts
    _sparse_expand[(triton.cdiv(total, 128),)](
        source,
        ptr,
        index,
        target,
        total,
        tensor.size(1),
        tensor._nnz(),
        coo,
        row,
        br,
        bc,
        parts,
        128,
        num_warps=4,
    )
    return out


def general_projection(x, weight):
    if x.size(-1) != weight.size(-1) or x.dtype != weight.dtype:
        raise RuntimeError(
            "KDA projection requires matching inner dimensions and dtypes"
        )
    if x.ndim == 3:
        out = torch.empty(
            (*x.shape[:-1], weight.size(-2)), device=x.device, dtype=x.dtype
        )
        for batch in range(x.size(0)):
            out[batch].copy_(general_projection(x[batch], weight[batch]))
        return out
    m, k = x.shape
    n = weight.size(0)
    compressed = isinstance(x, SparseSemiStructuredTensor) or isinstance(
        weight, SparseSemiStructuredTensor
    )
    if compressed:
        if x.dtype == torch.int8 and x.stride(0) % 16:
            raise RuntimeError("MetaX INT8 compressed gate layout is not supported")
        left = _densify(x) if isinstance(x, SparseSemiStructuredTensor) else x
        right = (
            _densify(weight)
            if isinstance(weight, SparseSemiStructuredTensor)
            else weight
        )
        return _triton_projection(left, right)
    if x.layout != torch.strided or weight.layout != torch.strided:
        sparse, dense = (weight, x) if weight.layout != torch.strided else (x, weight)
        if not sparse._nnz() or not m or not n or not k:
            if weight.layout == torch.sparse_coo:
                return torch.zeros((n, m), device=x.device, dtype=x.dtype).mT
            return torch.zeros((m, n), device=x.device, dtype=x.dtype)
        if sparse.layout == torch.sparse_bsr and dense.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return _ordered_bsr(sparse, dense, weight.layout != torch.strided)
        left = _densify(x) if x.layout != torch.strided else x
        right = _densify(weight) if weight.layout != torch.strided else weight
        out = _triton_projection(left, right)
        return out.mT.contiguous().mT if weight.layout == torch.sparse_coo else out
    if not m or not n or not k:
        return torch.zeros((m, n), device=x.device, dtype=x.dtype)
    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        raise NotImplementedError(f"MetaX dense mm does not support {x.dtype}")
    if x.is_complex():
        return _complex_projection(x, weight)
    return _real_projection(x, weight)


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
    return _fp32_projection(x, weight)


@triton.jit
def _single_token(X, W, Q, FA, BK: tl.constexpr):
    # Stream the packed rows once, accumulating the BF16 products in FP32.
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    kk = tl.arange(0, BK)
    acc = tl.full((4, BK), 0, tl.float32)
    for block in range(7168 // BK):
        k = block * BK + kk
        a = tl.load(X + k).to(tl.float32)
        b = tl.load(W + rows[:, None] * 7168 + k[None, :]).to(tl.float32)
        acc = tl.fma(a[None, :], b, acc)
    value = tl.sum(acc, 1)
    if tl.program_id(0) < 1536:
        tl.store(Q + rows, value)
    else:
        tl.store(FA + rows - 6144, value)


@triton.jit
def _skinny_gemm(
    X, W, OUT, M: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((16, BN), 0, tl.float32)
    for block in range(7168 // BK):
        k = block * BK + kk
        a = tl.load(X + rows[:, None] * 7168 + k[None, :], rows[:, None] < M, 0)
        b = tl.load(W + cols[:, None] * 7168 + k[None, :])
        acc = tl.dot(
            a.to(tl.float32), tl.trans(b.to(tl.float32)), acc, input_precision="ieee"
        )
    tl.store(OUT + rows[:, None] * N + cols[None, :], acc, rows[:, None] < M)


@triton.jit
def _split_gate(X, W, P, M: tl.constexpr, BK: tl.constexpr):
    # Distribute the narrow GEMM over K to fill the C550, writing FP32 partials.
    part = tl.program_id(1)
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * 16 + tl.arange(0, 16)
    kk = part * 512 + tl.arange(0, BK)
    acc = tl.full((16, 16), 0, tl.float32)
    for block in tl.static_range(512 // BK):
        k = block * BK + kk
        a = tl.load(X + rows[:, None] * 7168 + k[None, :], rows[:, None] < M, 0)
        b = tl.load(W + cols[:, None] * 7168 + k[None, :])
        acc = tl.dot(
            a.to(tl.float32), tl.trans(b.to(tl.float32)), acc, input_precision="ieee"
        )
    out = P + (part * M + rows[:, None]) * 144 + cols[None, :]
    tl.store(out, acc, rows[:, None] < M)


@triton.jit
def _load_fa(P, i, valid, M: tl.constexpr, SPLIT: tl.constexpr):
    a = tl.load(P + i, valid, 0)
    if SPLIT:
        for part in tl.static_range(1, 7168 // 512):
            a += tl.load(P + part * M * 144 + i, valid, 0)
    return a.to(tl.bfloat16)


@triton.jit
def _gate_output(
    P, FB, G, FA, M: tl.constexpr, STRIDE: tl.constexpr, SPLIT: tl.constexpr
):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 128)
    a = _load_fa(P, rows[:, None] * STRIDE + k[None, :], rows[:, None] < M, M, SPLIT)
    b = tl.load(FB + cols[:, None] * 128 + k[None, :])
    if M <= 14:
        g = tl.dot(a.to(tl.float32), tl.trans(b.to(tl.float32)), input_precision="ieee")
    else:
        g = tl.dot(a, tl.trans(b))
    tl.store(G + rows[:, None] * 1536 + cols[None, :], g, rows[:, None] < M)
    if SPLIT and tl.program_id(1) < 3:
        i = rows[:, None] * STRIDE + cols[None, :]
        valid = (rows[:, None] < M) & (cols[None, :] < STRIDE)
        tl.store(FA + i, _load_fa(P, i, valid, M, SPLIT), valid)


@lru_cache(maxsize=256)
def _launchers(device, m):
    # The compiled runners specialize only dtype, alignment and geometry.
    bf, fp = torch.bfloat16, torch.float32
    stride = 140 if m == 1 else 144

    def prepare(kernel, types, constants, grid, **options):
        compiled = kernel.warmup(*types, *constants, grid=grid, **options)
        launch = compiled[grid]

        def run(stream, *addresses):
            launch(*addresses, *constants, stream=stream)

        return run

    q = gate = None
    if m == 1:
        q = prepare(_single_token, (bf,) * 4, (512,), (6284 // 4, 1, 1))
    elif m == 2:
        q = prepare(
            _skinny_gemm,
            (bf,) * 3,
            (2, 6144, 16, 128),
            (6144 // 16, 1, 1),
            num_warps=1,
            num_stages=2,
        )
    split = 1 < m <= 14 and m % 2 == 0
    if split:
        gate = prepare(
            _split_gate,
            (bf, bf, fp),
            (m, 128),
            (144 // 16, 7168 // 512, 1),
            num_warps=2,
            num_stages=1,
        )
    elif 2 < m <= 14:
        gate = prepare(
            _skinny_gemm,
            (bf,) * 3,
            (m, 144, 16, 256),
            (144 // 16, 1, 1),
            num_warps=4,
            num_stages=1,
        )
    finish = prepare(
        _gate_output,
        (fp if split else bf, bf, bf, bf),
        (m, stride, split),
        (triton.cdiv(m, 16), 1536 // 64, 1),
    )
    return q, gate, finish


@lru_cache(maxsize=1)
def _host():
    try:
        from torch.utils.cpp_extension import load_inline

        root = Path(os.environ.get("MACA_PATH", "/opt/maca"))
        return load_inline(
            name="_flaggems_metax_kda",
            cpp_sources=_HOST_SOURCE,
            no_implicit_headers=True,
            with_cuda=False,
            extra_include_paths=[
                str(root / "tools/cu-bridge/include"),
                str(root / "include"),
            ],
            extra_cflags=["-O2"],
            extra_ldflags=[
                "-lc10_cuda",
                "-ltorch_cuda",
                f"-L{root / 'lib'}",
                "-lmcblas",
                "-lmcruntime",
            ],
        )
    except (ImportError, OSError, RuntimeError) as error:
        logging.getLogger(__name__).warning(
            "MetaX KDA host launcher unavailable: %s", error
        )
        return None


def decode(x, w, fb, aux, events):
    host = _host()
    if host is not None:
        return host.decode(x, w, fb, aux, events, _launchers)
    return None


_HOST_SOURCE = r"""
#include <ATen/Context.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/EmptyTensor.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/cuda/Event.h>
#include <c10/cuda/CUDAGuard.h>
#include <mcblas/mcblas.h>
namespace py = pybind11;

static PyTypeObject* event_type = nullptr;

static py::object decode(const at::Tensor& x, const at::Tensor& w, const at::Tensor& fb,
                        py::object aux, py::sequence events, py::object prepare) {
    if (!x.is_cuda() || x.dim() != 2 || x.size(0) < 1 || x.size(0) > 128 || x.size(1) != 7168 ||
        w.sizes() != at::IntArrayRef({6288, 7168}) || fb.sizes() != at::IntArrayRef({1536, 128}) ||
        events.size() != 2 || (!aux.is_none() && (Py_TYPE(events[0].ptr()) != event_type ||
                                                  Py_TYPE(events[1].ptr()) != event_type)))
        return py::none();
    for (const auto* t : {&x, &w, &fb}) {
        if (t->device() != x.device() || t->layout() != at::kStrided ||
            t->scalar_type() != at::kBFloat16 || !t->is_contiguous() || t->is_neg() ||
            reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 ||
            (at::GradMode::is_enabled() && t->requires_grad())) return py::none();
    }
    if (x.stride(0) % 8) return py::none();
    const int m = x.size(0), stride = m == 1 ? 140 : 144;
    // Skinny GEMMs follow the caller's FP32 BLAS precision and backend selection.
    if (m <= 14 && (at::globalContext().allowTF32CuBLAS() ||
                   at::globalContext().blasPreferredBackend() == at::BlasBackend::Cublaslt))
        return py::none();
    const c10::cuda::CUDAGuard device_guard(x.device());
    const auto kernels = prepare(x.get_device(), m).cast<py::tuple>();
    auto q_kernel = kernels[0], gate_kernel = kernels[1], finish = kernels[2];
    const bool split = m > 1 && m <= 14 && m % 2 == 0;
    const auto allocate = [&](int width, at::ScalarType dtype, int height) {
        return at::Tensor(at::detail::empty_cuda({height, width}, dtype, x.device(),
                                                c10::MemoryFormat::Contiguous));
    };
    auto q = allocate(6144, at::kBFloat16, m);
    auto fa = allocate(stride, at::kBFloat16, m);
    auto g = allocate(1536, at::kBFloat16, m);
    auto p = split ? allocate(144, at::kFloat, 14 * m) : fa;
    const auto caller = c10::cuda::getCurrentCUDAStream(x.get_device());
    const auto gate = aux.is_none() ? caller : c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(aux.attr("cuda_stream").cast<uintptr_t>()), x.get_device());
    const auto raw = [](const at::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()); };
    const auto main_stream = reinterpret_cast<uintptr_t>(caller.stream());
    const auto gate_stream = reinterpret_cast<uintptr_t>(gate.stream());
    const auto gates = raw(w) + 2LL * 6144 * 7168;
    auto gemm = [&](int n, uintptr_t weight, const at::Tensor& out) {
        const float one = 1, zero = 0;
        auto handle = reinterpret_cast<mcblasHandle_t>(at::cuda::getCurrentCUDABlasHandle());
        auto status = mcblasGemmEx(handle, MCBLAS_OP_T, MCBLAS_OP_N, n, m, 7168, &one,
            reinterpret_cast<void*>(weight), MACA_R_16BF, 7168, x.const_data_ptr(), MACA_R_16BF,
            7168, &zero, out.data_ptr(), MACA_R_16BF, n, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT);
        TORCH_CHECK(status == MCBLAS_STATUS_SUCCESS, "KDA mcblasGemmEx failed: ", int(status));
    };
    if (m == 1) q_kernel(main_stream, raw(x), raw(w), raw(q), raw(fa));
    at::cuda::CUDAEvent *done = nullptr;
    if (!aux.is_none()) {
        auto& start = reinterpret_cast<THCPEvent*>(events[0].ptr())->cuda_event;
        done = &reinterpret_cast<THCPEvent*>(events[1].ptr())->cuda_event;
        start.record(caller);
        start.block(gate);
    }
    try {
        // Enqueue both independent first projections before issuing the gate consumer.
        if (m == 2) q_kernel(main_stream, raw(x), raw(w), raw(q));
        if (m > 2 && m <= 14) gemm(6144, raw(w), q);
        if (m > 1 && m <= 14) {
            gate_kernel(gate_stream, raw(x), gates, raw(p));
        } else if (m > 14) {
            const c10::cuda::CUDAStreamGuard guard(gate);
            gemm(144, gates, fa);
        }
        if (m > 14) gemm(6144, raw(w), q);
        finish(gate_stream, raw(p), raw(fb), raw(g), raw(fa));
    } catch (...) {
        if (done) { done->record(gate); done->block(caller); }
        throw;
    }
    if (done) { done->record(gate); done->block(caller); }
    return py::make_tuple(q, g, fa.as_strided({m, 12}, {stride, 1}, 128));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    auto type = py::module_::import("torch").attr("cuda").attr("Event");
    event_type = reinterpret_cast<PyTypeObject*>(type.ptr());
    module.attr("_event_class") = type;
    module.def("decode", &decode);
}
"""


def run_kda_projection_overlap(
    hidden_states, packed_weight, f_b_weight, aux_stream, events
):
    x, weight, fb = hidden_states, packed_weight, f_b_weight
    if x.device.type != "cuda":
        raise NotImplementedError("KDA projection requires a MetaX device")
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
    if (
        not torch.compiler.is_compiling()
        and 1 <= m <= 128
        and x.size(1) == 7168
        and type(x) is torch.Tensor
        and type(weight) is torch.Tensor
        and type(fb) is torch.Tensor
        and x.dtype == torch.bfloat16
        and not torch.jit.is_tracing()
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and torch.autograd.forward_ad._current_level < 0
        and not torch.is_autocast_enabled("cuda")  # allow-torch-compute
    ):
        result = decode(x, weight, fb, aux_stream, events)
        if result is not None:
            return result
    if m == 0:
        raise ValueError("skinny-N requires a positive token count")
    if weight.layout != torch.strided or isinstance(weight, SparseSemiStructuredTensor):
        raise RuntimeError("KDA packed weights must support row slicing")
    if m <= 14 and (
        isinstance(x, SparseSemiStructuredTensor)
        or isinstance(fb, SparseSemiStructuredTensor)
    ):
        raise ValueError("Small-M KDA kernels require dense BF16 storage")

    from flaggems_vllm.ops.run_kda_projection_overlap import (
        _autocast_operand,
        _gate_stream,
        _mm_projection,
        _record_projection_stream,
    )

    def project(a, b):
        if torch.is_autocast_enabled("cuda"):  # allow-torch-compute
            dtype = torch.get_autocast_dtype("cuda")  # allow-torch-compute
            a, b = _autocast_operand(a, dtype), _autocast_operand(b.mT, dtype).mT
        return _mm_projection(a, b)

    guard = nullcontext()
    if (
        not torch.compiler.is_compiling()
        and torch.cuda.current_device() != x.device.index
    ):
        guard = torch.cuda.device(x.device)
    with guard:
        start, done = events
        if aux_stream is not None:
            start.record()
        q = _skinny(x, weight[:6144]) if m <= 2 else project(x, weight[:6144])
        with _gate_stream(aux_stream, start, done):
            if m == 1:
                fab = _skinny(x, weight[6144:6284])
                if fab.size(1) != 140 or fb.shape != (1536, 128):
                    raise ValueError("Invalid single-token KDA gate geometry")
                g = _fp32_projection(fab[:, :128], fb, physical=False)
            elif m <= 14:
                if weight.size(0) != 6288 or fb.shape != (1536, 128):
                    raise ValueError("Invalid small-M KDA gate geometry")
                fab = _skinny(x, weight[6144:])
                g = _fp32_projection(fab[:, :128], fb)
            else:
                fab = project(x, weight[6144:])
                g = project(fab[:, :128], fb)
        if aux_stream is not None:
            for value in (fab, g):
                _record_projection_stream(value)
        return q, g, fab[:, 128:140]
