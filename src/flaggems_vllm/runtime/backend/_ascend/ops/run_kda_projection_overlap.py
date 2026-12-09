# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Kimi-K3 local KDA projections on the caller and auxiliary NPU streams."""

import logging
import os
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.sparse import SparseSemiStructuredTensor

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _two_sum,
)

__all__ = ["compress_2_4", "run_kda_projection_overlap"]


def _cube_math_type():
    mode = getattr(torch.npu.matmul, "cube_math_type", None)
    return int(mode) if mode is not None else (3 if torch.npu.matmul.allow_hf32 else 0)


def _real_projection(x, weight):
    out = x.new_empty((*x.shape[:-1], weight.size(-2)))

    # CANN uses the RHS strides to select its reduction order, including the
    # interleaved real and imaginary views of a complex weight.
    def operand(t):
        if t.is_neg() or t.is_conj():
            return t.clone(memory_format=torch.contiguous_format)
        if t.dtype == torch.float64 or 0 in t.stride():
            return t.contiguous()
        return t

    x, weight = operand(x), operand(weight)
    if x.dtype == torch.float64:
        if x.ndim == 3:
            for a, w, c in zip(x, weight, out):
                c.copy_(_real_projection(a, w))
            return out
        # Bound the broadcast product workspace to 16 MiB per tile.
        rows = min(x.size(0), 32)
        cols = max(1, (2**21) // (rows * x.size(1)))
        for i in range(0, x.size(0), rows):
            for j in range(0, weight.size(0), cols):
                projection_host().project_double_tile(
                    x[i : i + rows],
                    weight[j : j + cols],
                    out[i : i + rows, j : j + cols],
                )
        return out
    projection_host().project(x, weight.mT, out, _cube_math_type())
    return out


def _dense_projection(x, weight):
    if x.shape[-1] != weight.shape[-1] or x.dtype != weight.dtype:
        raise RuntimeError(
            "KDA projection requires matching inner dimensions and dtypes"
        )
    if not x.numel() or not weight.numel():
        return x.new_zeros((*x.shape[:-1], weight.size(-2)))
    if x.is_complex():
        a, b = x.real, x.imag
        c, d = weight.real, weight.imag
        out = x.new_empty((*x.shape[:-1], weight.size(-2)))
        projection_host().combine(
            _real_projection(a, c), _real_projection(b, d), out.real, True
        )
        projection_host().combine(
            _real_projection(a, d), _real_projection(b, c), out.imag, False
        )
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


def _amp_copy(tensor, dtype):
    if tensor.dtype == torch.float32:
        return projection_host().cached_cast(tensor, dtype)
    if tensor.dtype == torch.float8_e4m3fn:
        out = torch.empty(tensor.shape, dtype=dtype, device=tensor.device)
        if out.numel():
            _decode_e4m3fn[(triton.cdiv(out.numel(), 256),)](
                tensor.contiguous().view(torch.uint8), out, out.numel(), 256
            )
        return out
    return torch.empty_like(tensor, dtype=dtype).copy_(tensor)


def _autocast_projection(x, weight):
    from flaggems_vllm.ops.run_kda_projection_overlap import _amp_op, _dense_op

    dtype = torch.get_autocast_dtype("npu")  # allow-torch-compute
    with torch.amp.autocast("npu", enabled=False):
        if x.is_floating_point() and x.dtype not in (dtype, torch.float64):
            x = _amp_op(x, dtype)
        if weight.is_floating_point() and weight.dtype not in (dtype, torch.float64):
            weight = _amp_op(weight.mT, dtype).mT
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


@triton.jit
def _read_bf16(
    X, Out, size, width: tl.constexpr, stride: tl.constexpr, BLOCK: tl.constexpr
):
    for tile in range(tl.program_id(0), tl.cdiv(size, BLOCK), tl.num_programs(0)):
        i = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + (i // width) * stride + i % width, i < size, 0)
        tl.store(Out + i, value.to(tl.float32), i < size)


def _physical_fp32(tensor):
    out = torch.empty(tensor.shape, dtype=torch.float32, device=tensor.device)
    size = tensor.numel()
    if size:
        # Bound the physical grid even when the compiler does not map logical tiles.
        block = 1024
        cores = torch.npu.get_device_properties(tensor.device).vector_core_num
        grid = (min(cores, triton.cdiv(size, block)),)
        _read_bf16[grid](
            tensor.detach(), out, size, tensor.size(1), tensor.stride(0), block
        )
    return out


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
    if logical_weight and weight.is_neg():
        weight = weight.clone()
    with torch.no_grad(), torch.amp.autocast("npu", enabled=False):
        result = _real_projection(_physical_fp32(x), _physical_fp32(weight))
        return torch.empty_like(result, dtype=torch.bfloat16).copy_(result)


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
    if (
        not torch.compiler.is_compiling()
        and x.ndim == 2
        and x.size(1) == 7168
        and x.dtype == torch.bfloat16
        and x.device.type == "npu"
        and not torch.jit.is_tracing()
        and not torch._C._len_torch_dispatch_stack()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
        and not torch.is_autocast_enabled("npu")  # allow-torch-compute
    ):
        host = tp8_host(x.device.index)
        if host is not None:
            result = host.tp8(
                x, weight, fb, aux_stream, events, _cube_math_type(), tp8_schedule
            )
            if result is not None:
                return result
    from flaggems_vllm.ops.run_kda_projection_overlap import _record_projection_stream

    if x.device.type != "npu":
        raise NotImplementedError("Ascend KDA projection requires NPU inputs")
    if x.ndim != 2 or weight.ndim != 2 or fb.ndim != 2:
        raise ValueError("KDA projection expects three matrices")
    if x.device != weight.device or x.device != fb.device:
        raise ValueError("KDA projection inputs must share a device")
    if aux_stream is not None and aux_stream.device != x.device:
        raise ValueError("aux_stream must belong to the input device")
    m = x.size(0)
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

    guard = nullcontext()
    if (
        not torch.compiler.is_compiling()
        and torch.npu.current_device() != x.device.index
    ):
        guard = torch.npu.device(x.device)
    with guard:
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
    X, W, Out, M: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    col = tl.program_id(0) * BN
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
):
    # Both F_A paths round to BF16 before F_B reads the strided gate slice.
    col = tl.program_id(0) * BN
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


@lru_cache(maxsize=None)
def tp8_schedule(device, m):
    from triton.backends.ascend.utils import _is_auto_map_parallel_blocks_enabled

    # Retain the compiled owners of the raw functions used by queued launches.
    bf = torch.bfloat16
    cube_cores = torch.npu.get_device_properties(device).cube_core_num
    parallel = _is_auto_map_parallel_blocks_enabled()
    plans = []
    if m <= 2:
        plans.append((_skinny_projection, 96, (m, 6144, 64, 1024), False))
    stride = 140 if m == 1 else 144
    if m <= 14:
        plans.append((_skinny_projection, 9, (m, stride, 16, 512), True))
    bm = max(16, triton.next_power_of_2(m))
    plans.append((_gate_output, 24, (m, stride, bm, 64, m <= 14), True))
    entries = []
    for kernel, grid, constants, multibuffer in plans:
        if not hasattr(kernel, "warmup"):
            return None
        # FlagTree's 910B bytecode compiler maps virtual blocks onto physical
        # cores when parallel blocks are enabled. Keep the full logical grid
        # in the kernel arguments and cap the hardware launch as its driver does.
        map_blocks = parallel and grid > cube_cores
        compiled = kernel.warmup(
            bf,
            bf,
            bf,
            *constants,
            grid=(grid,),
            enable_auto_blockify=map_blocks,
            multibuffer=multibuffer,
        )
        launch, md = compiled.run, compiled.metadata
        if (
            type(launch).__module__ != "triton.backends.ascend.driver"
            or not md.arch.startswith("Ascend910B")
            or md.force_simt_only
            or md.debug
            or launch.compile_only
            or launch.enable_msprof_register_tensor
            or getattr(md, "debug_enabled", False)
            or getattr(md, "debug_launch_hidden_arg", False)
            or getattr(md, "instrumentation_mode", "")
            or getattr(md, "lock_num", 0)
            or md.enable_auto_blockify != map_blocks
            or [v for v in compiled.src.signature.values() if v != "constexpr"]
            != ["*bf16"] * 3
        ):
            return None
        blocks = cube_cores if map_blocks else grid
        workspace_bytes = getattr(md, "workspace_size", 0)
        entries.append((compiled, compiled.function, grid, workspace_bytes, blocks))
    return tuple(entries)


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


def _build_options(*, tp8=False):
    import torch_npu

    package = Path(torch_npu.__file__).resolve().parent
    include = package / "include"
    cann = Path(
        os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    )
    includes = [
        include,
        include / "third_party/acl/inc",
        include / "third_party/hccl/inc",
        cann / "include",
    ]
    libraries = [
        f"-L{package / 'lib'}",
        "-ltorch_npu",
        f"-L{cann / 'lib64'}",
        "-lopapi",
        "-lnnopbase",
    ]
    if tp8:
        includes.extend((cann / "pkg_inc", cann / "pkg_inc/profiling"))
        libraries.append("-lruntime")
    return dict(
        extra_include_paths=list(map(str, includes)),
        extra_cflags=["-O2"],
        extra_ldflags=libraries,
    )


@lru_cache(maxsize=1)
def projection_host():
    """Build the general CANN projection extension on first use."""
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="_flaggems_vllm_kda_ascend",
        cpp_sources=_PROJECTION_HOST_CPP,
        no_implicit_headers=True,
        **_build_options(),
    )


@lru_cache(maxsize=16)
def tp8_host(device):
    """Load the optional 910B4 TP8 launcher for a compatible device."""
    from torch.utils.cpp_extension import load_inline

    # The FFTS launch ABI and the ordered skinny reduction were measured together.
    if (
        triton.__version__ != "3.5.1"
        or getattr(torch.version, "cann", None) != "9.0.0"
        or torch.npu.get_device_name(device).strip() != "Ascend910B4-1"
    ):
        return None
    try:
        from triton.backends.ascend import utils

        if utils.triton_support_ffts():
            return load_inline(
                name="_flaggems_vllm_kda_tp8_ascend",
                cpp_sources=_TP8_HOST_CPP,
                no_implicit_headers=True,
                **_build_options(tp8=True),
            )
    except (ImportError, OSError, RuntimeError) as exc:
        logging.getLogger(__name__).warning(
            "Ascend KDA TP8 launcher unavailable: %s", exc
        )
    return None


_PROJECTION_HOST_CPP = r"""
#include <ATen/autocast_mode.h>
#include <torch/csrc/utils/pybind.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_matmul.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_sub.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

// torch-npu exports its tensor-to-ACL descriptor converter. It preserves
// storage format, view dimensions, strides and offset.
extern aclTensor* ConvertType(const at::Tensor&);
using Descriptor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

static Descriptor descriptor(const at::Tensor& t) {
    return Descriptor(ConvertType(t), aclDestroyTensor);
}

template<typename Query, typename Launch, typename... Args>
static void run(const char* name, const at::Tensor& like, aclrtStream stream,
                Query query, Launch launch, Args... args) {
    uint64_t size = 0;
    aclOpExecutor* executor = nullptr;
    auto status = query(args..., &size, &executor);
    TORCH_CHECK(status == 0, name, " workspace query failed: ", status);
    auto scratch = at::empty({static_cast<int64_t>(size)}, like.options().dtype(at::kByte));
    status = launch(scratch.data_ptr(), size, executor, stream);
    TORCH_CHECK(status == 0, name, " launch failed: ", status);
}

static void project(const at::Tensor& x, const at::Tensor& wt,
                    at::Tensor out, int8_t math_type) {
    auto stream = c10_npu::getCurrentNPUStream(x.device().index()).stream(true);
    auto a = descriptor(x), b = descriptor(wt), c = descriptor(out);
    run("aclnnMatmul", x, stream, aclnnMatmulGetWorkspaceSize, aclnnMatmul,
        a.get(), b.get(), c.get(), math_type);
}

// 910B's cube Matmul excludes FP64. The general projection can still use
// native double-precision multiplication and reduction on NPU storage.
static void project_double_tile(const at::Tensor& x, const at::Tensor& w,
                                at::Tensor out) {
    auto stream = c10_npu::getCurrentNPUStream(x.device().index()).stream(true);
    auto product = at::empty({x.size(0), w.size(0), x.size(1)}, x.options());
    auto a = descriptor(x.unsqueeze(1)), b = descriptor(w.unsqueeze(0));
    auto p = descriptor(product), c = descriptor(out);
    run("aclnnMul", x, stream, aclnnMulGetWorkspaceSize, aclnnMul, a.get(), b.get(), p.get());
    int64_t axis = 2;
    std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> dims(
        aclCreateIntArray(&axis, 1), aclDestroyIntArray);
    run("aclnnReduceSum", x, stream, aclnnReduceSumGetWorkspaceSize, aclnnReduceSum,
        p.get(), dims.get(), false, ACL_DOUBLE, c.get());
}

static void combine(const at::Tensor& x, const at::Tensor& y, at::Tensor out, bool subtract) {
    auto stream = c10_npu::getCurrentNPUStream(x.device().index()).stream(true);
    auto a = descriptor(x), b = descriptor(y), c = descriptor(out);
    int64_t one = 1;
    std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(aclCreateScalar(&one, ACL_INT64), aclDestroyScalar);
    if (subtract) {
        run("aclnnSub", x, stream, aclnnSubGetWorkspaceSize, aclnnSub, a.get(), b.get(), alpha.get(), c.get());
    } else {
        run("aclnnAdd", x, stream, aclnnAddGetWorkspaceSize, aclnnAdd, a.get(), b.get(), alpha.get(), c.get());
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("project", &project);
    m.def("project_double_tile", &project_double_tile);
    m.def("combine", &combine);
    m.def("cached_cast", [](const at::Tensor& x, at::ScalarType dtype) {
        return at::autocast::cached_cast(dtype, x, at::kPrivateUse1);
    });
}
"""


_TP8_HOST_CPP = r"""
#include <ATen/core/grad_mode.h>
#include <aclnnop/aclnn_matmul.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/npu/Event.h>
#include <torch_npu/csrc/npu/Stream.h>

#include <array>
#include <memory>
#include <tuple>

// torch-npu's converter includes the view offset and physical storage format.
extern aclTensor *ConvertType(const at::Tensor &);

namespace {
namespace py = pybind11;
using Stream = c10_npu::NPUStream;
using Event = c10_npu::NPUEvent;
using at_npu::native::OpCommand;
using Descriptor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using Executor = std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)>;
thread_local bool used_tp8 = false;

at::Tensor scratch(const at::Tensor &like, int64_t bytes) {
    return bytes ? at::empty({bytes}, like.options().dtype(at::kByte)) : at::Tensor();
}

void *address(const at::Tensor &t) {
    return t.defined() ? t.data_ptr() : nullptr;
}

struct RepeatUnavailable {};

struct Matmul {
    Descriptor a, b, c;
    Executor executor{nullptr, aclDestroyAclOpExecutor};
    at::Tensor workspace;
    uint64_t bytes = 0;

    Matmul(const at::Tensor &x, const at::Tensor &w, const at::Tensor &out, int8_t mode)
        : a(ConvertType(x), aclDestroyTensor),
          b(ConvertType(w.transpose(0, 1)), aclDestroyTensor),
          c(ConvertType(out), aclDestroyTensor) {
        aclOpExecutor *raw = nullptr;
        auto rc = aclnnMatmulGetWorkspaceSize(a.get(), b.get(), c.get(), mode, &bytes, &raw);
        executor.reset(raw);
        TORCH_CHECK(rc == 0, "KDA Matmul workspace query failed: ", rc);
        rc = aclSetAclOpExecutorRepeatable(raw);
        if (rc != 0) throw RepeatUnavailable{};
        workspace = scratch(x, bytes);
    }

    int launch(void *x, void *packed, void *output, aclrtStream stream) const {
        // The packed descriptor already includes the row offset for F_A.
        auto exec = executor.get();
        int rc = aclSetInputTensorAddr(exec, 0, a.get(), x);
        if (!rc) rc = aclSetInputTensorAddr(exec, 1, b.get(), packed);
        if (!rc) rc = aclSetOutputTensorAddr(exec, 0, c.get(), output);
        return rc ? rc : aclnnMatmul(address(workspace), bytes, exec, stream);
    }
};

struct Kernel {
    const void *function = nullptr;
    uint32_t grid = 0;
    uint32_t blocks = 0;
    at::Tensor workspace;

    Kernel() = default;
    Kernel(py::handle entry, const at::Tensor &x) {
        auto desc = py::reinterpret_borrow<py::tuple>(entry);
        function = reinterpret_cast<const void *>(desc[1].cast<uintptr_t>());
        grid = desc[2].cast<uint32_t>();
        blocks = desc[4].cast<uint32_t>();
        workspace = scratch(x, int64_t(grid) * desc[3].cast<int64_t>());
    }

    template<typename... Pointers>
    int launch(aclrtStream stream, Pointers... pointers) const {
        // The scheduler verifies the FlagTree FFTS ABI before exposing a kernel.
        constexpr std::size_t n = sizeof...(Pointers);
        struct {
            uint64_t control{};
            void *lock{}, *workspace{};
            std::array<void *, n> data{};
            uint32_t gx{}, gy{1}, gz{1};
        } args;
        static_assert(offsetof(decltype(args), gx) == (3 + n) * sizeof(uint64_t));
        args.data = {pointers...};
        args.workspace = address(workspace);
        args.gx = grid;
        uint32_t len = 0;
        int rc = rtGetC2cCtrlAddr(&args.control, &len);
        return rc ? rc : rtKernelLaunch(function, blocks, &args, sizeof(args), nullptr, stream);
    }
};

using Key = std::tuple<int, int64_t, int64_t, int64_t, int>;

struct Plan {
    Key key;
    std::unique_ptr<Matmul> q, fa;
    Kernel q_projection, gate_projection, finish;

    Plan(const Key &key, const at::Tensor &x, const at::Tensor &w, const at::Tensor &out,
         const at::Tensor &fab, int8_t mode, const py::tuple &entries)
        : key(key), finish(entries[entries.size() - 1], x) {
        if (x.size(0) <= 2) {
            q_projection = Kernel(entries[0], x);
        } else {
            q = std::make_unique<Matmul>(x, w.narrow(0, 0, 6144), out, mode);
        }
        if (x.size(0) <= 14) {
            gate_projection = Kernel(entries[entries.size() - 2], x);
        } else {
            fa = std::make_unique<Matmul>(x, w.narrow(0, 6144, fab.size(1)), fab, mode);
        }
    }
};

bool plain_bf16(const at::Tensor &t, const at::Device &device) {
    if (t.device() != device || t.layout() != at::kStrided || t.scalar_type() != at::kBFloat16 ||
        !t.is_contiguous() || t.storage_offset() != 0 || t.is_neg() ||
        (at::GradMode::is_enabled() && t.requires_grad()) ||
        t.storage().nbytes() != t.nbytes() || reinterpret_cast<uintptr_t>(t.data_ptr()) % 32)
        return false;
    auto fmt = at_npu::native::get_npu_format(t);
    return fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW;
}

py::object decode(py::handle hx, py::handle hw, py::handle hf, py::handle aux, py::handle events,
                  int8_t mode, py::handle schedule, const py::object &stream_type, const py::object &event_type) {
    used_tp8 = false;
    if (mode != 0 && mode != 3) return py::none();
    if (!THPVariable_CheckExact(hx.ptr()) || !THPVariable_CheckExact(hw.ptr()) ||
        !THPVariable_CheckExact(hf.ptr()) || !py::isinstance<py::tuple>(events) || py::len(events) != 2)
        return py::none();
    auto &x = THPVariable_Unpack(hx.ptr()), &w = THPVariable_Unpack(hw.ptr()), &fb = THPVariable_Unpack(hf.ptr());
    if (x.dim() != 2 || x.size(1) != 7168 || x.size(0) < 1 || x.size(0) > 128 ||
        w.sizes() != at::IntArrayRef({6288, 7168}) || fb.sizes() != at::IntArrayRef({1536, 128}) ||
        x.device().type() != at::kPrivateUse1 || !plain_bf16(x, x.device()) ||
        !plain_bf16(w, x.device()) || !plain_bf16(fb, x.device())) return py::none();
    auto caller = c10_npu::getCurrentNPUStream(), gate = caller;
    if (caller.device_index() != x.get_device() ||
        c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None) return py::none();
    Event *start = nullptr, *done = nullptr;
    if (!aux.is_none()) {
        auto pair = py::reinterpret_borrow<py::tuple>(events);
        // Subclasses may override the public record/wait methods.
        if (!py::type::of(aux).is(stream_type) || !py::type::of(pair[0]).is(event_type) ||
            !py::type::of(pair[1]).is(event_type)) return py::none();
        gate = reinterpret_cast<THNPStream *>(aux.ptr())->npu_stream;
        TORCH_CHECK(gate.device_index() == x.get_device(), "aux_stream must belong to the input device");
        start = &reinterpret_cast<THNPEvent *>(pair[0].ptr())->npu_event;
        done = &reinterpret_cast<THNPEvent *>(pair[1].ptr())->npu_event;
    }

    auto m = x.size(0);
    auto q = at::empty({m, 6144}, x.options());
    auto fab = at::empty({m, m == 1 ? 140 : 144}, x.options());
    auto g = at::empty({m, 1536}, x.options());
    // One plan per host thread bounds retained scratch. Its two streams fork
    // and rejoin on each call, so their next use is ordered after this call.
    // Only descriptors and workspaces are reused. All inputs are read anew.
    static thread_local std::shared_ptr<Plan> last;
    Key key{x.get_device(), caller.id(), gate.id(), m, mode};
    if (!last || last->key != key) {
        auto entries = schedule(x.get_device(), m);
        if (entries.is_none()) return py::none();
        try {
            last = std::make_shared<Plan>(key, x, w, q, fab, mode, entries.cast<py::tuple>());
        } catch (const RepeatUnavailable &) {
            // CANN can return a single-use executor for the same descriptors.
            // Select the general implementation before enqueuing either stream.
            return py::none();
        }
    }
    auto plan = last;
    auto qs = caller.stream(false), gs = gate.stream(false);
    void *xp = x.data_ptr(), *wp = w.data_ptr(), *fbp = fb.data_ptr();
    void *qp = q.data_ptr(), *ap = fab.data_ptr(), *gp = g.data_ptr();
    if (start) {
        start->record(caller);
        start->block(gate);
    }
    auto join = [&]() {
        if (done) {
            done->record(gate);
            done->block(caller);
        }
    };
    auto submit_q = [&]() {
        OpCommand::RunOpApiV3("KdaQ", [=]() {
            return plan->q ? plan->q->launch(xp, wp, qp, qs) : plan->q_projection.launch(qs, xp, wp, qp);
        }, false, &caller);
    };
    auto submit_gate = [&]() {
        OpCommand::RunOpApiV3("KdaGate", [=]() {
            int rc;
            if (plan->gate_projection.function) {
                auto *wa = static_cast<at::BFloat16 *>(wp) + 6144 * 7168;
                rc = plan->gate_projection.launch(gs, xp, wa, ap);
            } else {
                rc = plan->fa->launch(xp, wp, ap, gs);
            }
            return rc ? rc : plan->finish.launch(gs, ap, fbp, gp);
        }, false, &gate);
    };
    try {
        if (m <= 2) {
            submit_gate();
            submit_q();
        } else {
            submit_q();
            submit_gate();
        }
    } catch (...) {
        join();
        throw;
    }
    join();
    used_tp8 = true;
    return py::make_tuple(q, g, fab.narrow(1, 128, 12));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    auto npu = py::module_::import("torch").attr("npu");
    m.def("used_tp8", []() { return used_tp8; });
    m.def("tp8", [st = py::object(npu.attr("Stream")), et = py::object(npu.attr("Event"))](
        py::handle x, py::handle w, py::handle fb, py::handle aux, py::handle events,
        int8_t mode, py::handle schedule) {
        return decode(x, w, fb, aux, events, mode, schedule, st, et);
    });
}
"""
