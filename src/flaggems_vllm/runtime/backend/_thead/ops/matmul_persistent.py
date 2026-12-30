# Copyright 2026 FlagOS Contributors
# Copyright contributors to the vLLM project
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

"""T-Head PPU backend for vLLM batch-invariant matmul.

The public contract matches ``vllm.model_executor.determinism.batch_invariant``:
every output element is reduced over K in one CTA in a fixed order, so a row is
bitwise identical regardless of the batch it is computed with.

PPU differences from the generic implementation:

* ``BLOCK_K`` stays at the frozen vLLM value (64 for FP16/BF16, 32 for FP32).
  Triton compiles the same per-element K reduction order for any M/N tile, and
  measurements on ZW810E confirm bitwise equality against the frozen baseline.
* Tiles are chosen from (dtype, M, N, K) only. BLOCK_K and the K order never
  depend on batch size, which keeps row/batch invariance.
* Only the bounded small-matrix path specializes M, N and K. General
  matmuls keep runtime dimensions to limit the number of compiled kernels.
* Batched inputs that cannot be flattened without a copy use the broadcast
  kernel on expanded views, so broadcast batches never materialize operands.
* ``num_stages`` is capped at 2: the benchmark shapes have one or two K tiles,
  and deeper pipelines only add shared-memory traffic on PPU.

No runtime autotune is used: batch invariance requires the audited static
configs below, and the shape policy is deterministic per (dtype, M, N, K).
"""

import logging
import math
from functools import cache

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


__all__ = ["matmul_persistent"]

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _block_k(dtype):
    return 32 if dtype == torch.float32 else 64


@cache
def _device_policy(index):
    """Resolve once per input device; never query the driver at import time."""
    props = torch.cuda.get_device_properties(index)
    return dict(
        sms=props.multi_processor_count,
        supported=props.major >= 8,
        small_matrix=True,
    )


def _tile_config(dtype, M, N, K, *, small, batched):
    """Pick static launch parameters from shape and dtype only."""
    block_k = _block_k(dtype)
    if small:
        cfg = dict(
            BLOCK_SIZE_M=16,
            BLOCK_SIZE_N=16,
            BLOCK_SIZE_K=block_k,
            num_warps=2,
            num_stages=2,
        )
    else:
        block_m = 128 if M >= 128 else max(16, triton.next_power_of_2(M))
        block_n = 128 if N >= 128 else max(16, triton.next_power_of_2(N))
        cfg = dict(
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            num_warps=4 if block_m * block_n <= 64 * 64 else 8,
            num_stages=2,
        )
    if not batched:
        cfg["GROUP_SIZE_M"] = 1 if small else 8
    return cfg


def _small_scope(dtype, M, N, K):
    """Bounded domain that uses the PPU small-matrix path."""
    return (
        dtype in _SUPPORTED_DTYPES
        and 0 < M <= 128
        and N in (16, 32)
        and K in (16, 32, 64)
    )


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def _mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    tile_id_c = start_pid - NUM_SMS
    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            if A_LARGE or B_LARGE:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
            else:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
            )
            a = tl.load(
                a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            b = tl.load(
                b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, b, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(
            tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M
        )
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        c = accumulator.to(c_ptr.dtype.element_ty)
        tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def _bmm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    B,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid = tl.program_id(1)

    if pid_b >= B:
        return

    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m >= num_pid_m or pid_n >= num_pid_n:
        return

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    if A_LARGE or B_LARGE or C_LARGE:
        offs_m = offs_m.to(tl.int64)
        offs_n = offs_n.to(tl.int64)
    offs_m = tl.where(mask_m, offs_m, 0)
    offs_n = tl.where(mask_n, offs_n, 0)
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_SIZE_M), BLOCK_SIZE_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_SIZE_N), BLOCK_SIZE_N)

    a_batch_ptr = a_ptr + pid_b * stride_ab
    b_batch_ptr = b_ptr + pid_b * stride_bb
    c_batch_ptr = c_ptr + pid_b * stride_cb

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    offs_k_mask = tl.arange(0, BLOCK_SIZE_K)
    for ki in range(k_tiles):
        if A_LARGE or B_LARGE:
            offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
        else:
            offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = a_batch_ptr + (
            offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        )
        b_ptrs = b_batch_ptr + (
            offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        )
        k_valid = offs_k_mask < (K - ki * BLOCK_SIZE_K)
        a_mask = mask_m[:, None] & k_valid[None, :]
        b_mask = k_valid[:, None] & mask_n[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        accumulator = tl.dot(a, b, accumulator)

    c_m = offs_m
    c_n = offs_n
    if C_LARGE:
        c_m = c_m.to(tl.int64)
        c_n = c_n.to(tl.int64)
    c_ptrs = c_batch_ptr + stride_cm * c_m[:, None] + stride_cn * c_n[None, :]
    c_mask = mask_m[:, None] & mask_n[None, :]
    c = accumulator.to(c_ptr.dtype.element_ty)
    tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def _small_bmm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
):
    # Inline the shared implementation with constant tile counts and masks.
    _bmm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        B,
        M,
        N,
        K,
        stride_ab,
        stride_am,
        stride_ak,
        stride_bb,
        stride_bk,
        stride_bn,
        stride_cb,
        stride_cm,
        stride_cn,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        A_LARGE,
        B_LARGE,
        C_LARGE,
    )


@triton.jit
def _bmm_broadcast_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BATCH_SHAPE: tl.constexpr,
    A_BATCH_STRIDES: tl.constexpr,
    B_BATCH_STRIDES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid = tl.program_id(1)

    if pid_b >= B:
        return

    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m >= num_pid_m or pid_n >= num_pid_n:
        return

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    if A_LARGE or B_LARGE or C_LARGE:
        offs_m = offs_m.to(tl.int64)
        offs_n = offs_n.to(tl.int64)
    offs_m = tl.where(mask_m, offs_m, 0)
    offs_n = tl.where(mask_n, offs_n, 0)
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_SIZE_M), BLOCK_SIZE_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_SIZE_N), BLOCK_SIZE_N)

    remaining = pid_b.to(tl.int64)
    offset_a = tl.full((), 0, tl.int64)
    offset_b = tl.full((), 0, tl.int64)
    for dim in tl.static_range(len(BATCH_SHAPE) - 1, -1, -1):
        coordinate = remaining % BATCH_SHAPE[dim]
        remaining = remaining // BATCH_SHAPE[dim]
        offset_a += coordinate * A_BATCH_STRIDES[dim]
        offset_b += coordinate * B_BATCH_STRIDES[dim]
    a_batch_ptr = a_ptr + offset_a
    b_batch_ptr = b_ptr + offset_b
    c_batch_ptr = c_ptr + pid_b * stride_cb

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    offs_k_mask = tl.arange(0, BLOCK_SIZE_K)
    for ki in range(k_tiles):
        if A_LARGE or B_LARGE:
            offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
        else:
            offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = a_batch_ptr + (
            offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        )
        b_ptrs = b_batch_ptr + (
            offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        )
        k_valid = offs_k_mask < (K - ki * BLOCK_SIZE_K)
        a_mask = mask_m[:, None] & k_valid[None, :]
        b_mask = k_valid[:, None] & mask_n[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        accumulator = tl.dot(a, b, accumulator)

    c_m = offs_m
    c_n = offs_n
    if C_LARGE:
        c_m = c_m.to(tl.int64)
        c_n = c_n.to(tl.int64)
    c_ptrs = c_batch_ptr + stride_cm * c_m[:, None] + stride_cn * c_n[None, :]
    c_mask = mask_m[:, None] & mask_n[None, :]
    c = accumulator.to(c_ptr.dtype.element_ty)
    tl.store(c_ptrs, c, mask=c_mask)


def _broadcast_shape(left, right):
    rank = max(len(left), len(right))
    left = (1,) * (rank - len(left)) + tuple(left)
    right = (1,) * (rank - len(right)) + tuple(right)
    result = []
    for a, b in zip(left, right):
        if a != b and a != 1 and b != 1:
            raise RuntimeError(f"Batch shapes do not broadcast: {left}, {right}")
        result.append(b if a == 1 else a)
    return tuple(result)


def _batch_flatten_requires_copy(value):
    """Test batch-stride affine layout without constructing per-axis lists."""
    expected_stride = None
    for size, stride in zip(reversed(value.shape[:-2]), reversed(value.stride()[:-2])):
        if size <= 1:
            continue
        if expected_stride is not None and stride != expected_stride:
            return True
        expected_stride = stride * size
    return False


def _prepare_batch_operand(
    value, source_shape, batch_shape, batch, source_batch, expanded
):
    m, k = source_shape[-2:]
    if source_batch == batch:
        return value if value.ndim == 3 else value.reshape(batch, m, k)
    if source_batch == 1:
        return value.as_strided(
            (batch, m, k),
            (0, value.stride(-2), value.stride(-1)),
            storage_offset=value.storage_offset(),
        )
    if expanded is None:
        expanded = value.expand(tuple(batch_shape) + source_shape[-2:])
    return expanded.reshape(batch, m, k)


def _validate(a, b, out):
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError("Both inputs must have rank at least two")
    if a.device != b.device:
        raise ValueError("Inputs must be on the same device")
    if a.dtype != b.dtype:
        raise ValueError("Inputs must have identical dtypes")
    if a.layout != torch.strided or b.layout != torch.strided:
        raise NotImplementedError("Only strided tensors are supported")
    if a.device.type != "cuda":
        raise NotImplementedError("This port supports CUDA or HIP accelerators only")
    if a.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError("Supported dtypes are FP16, BF16 and FP32")
    if a.requires_grad or b.requires_grad:
        raise NotImplementedError("This operator supports forward inference only")
    if a.shape[-1] != b.shape[-2]:
        raise ValueError("Incompatible inner dimensions")
    shape = _broadcast_shape(a.shape[:-2], b.shape[:-2]) + (a.shape[-2], b.shape[-1])
    if out is not None:
        if tuple(out.shape) != shape or out.dtype != a.dtype or out.device != a.device:
            raise ValueError("out must match output shape, dtype and device")
        if out.layout != torch.strided or out.requires_grad:
            raise ValueError("out must be a strided inference tensor")
        span = 1
        for stride, size in sorted(zip(out.stride(), out.shape)):
            if size <= 1:
                continue
            if stride < span:
                raise ValueError("out must have a provably non-overlapping layout")
            span += (size - 1) * stride
        if out.numel() and any(
            out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
            for x in (a, b)
        ):
            raise ValueError("out must not share input storage")
    return shape


def _mm(a, b, policy):
    M, K = a.shape
    N = b.shape[1]
    small = _small_scope(a.dtype, M, N, K)
    cfg = _tile_config(a.dtype, M, N, K, small=small, batched=True)
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    if small:
        # One CTA per output tile is cheaper than the persistent loop on PPU:
        # the benchmark matrices fit in one to eight 16x16 tiles.
        grid = (
            1,
            triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),
        )
        _small_bmm_kernel[grid](
            a,
            b,
            c,
            1,
            M,
            N,
            K,
            0,
            *a.stride(),
            0,
            *b.stride(),
            0,
            *c.stride(),
            A_LARGE=a.numel() > 2**31,
            B_LARGE=b.numel() > 2**31,
            C_LARGE=c.numel() > 2**31,
            **cfg,
        )
        return c
    cfg = _tile_config(a.dtype, M, N, K, small=False, batched=False)
    grid = (
        min(
            policy["sms"],
            triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),
        ),
    )
    _mm_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        *a.stride(),
        *b.stride(),
        *c.stride(),
        NUM_SMS=policy["sms"],
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        **cfg,
    )
    return c


def _bmm(a, b, policy):
    B, M, K = a.shape
    N = b.shape[-1]
    c = torch.empty((B, M, N), device=a.device, dtype=a.dtype)
    small = _small_scope(a.dtype, M, N, K)
    cfg = _tile_config(a.dtype, M, N, K, small=small, batched=True)
    grid = (
        B,
        triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),
    )
    kernel = _small_bmm_kernel if small else _bmm_kernel
    kernel[grid](
        a,
        b,
        c,
        B,
        M,
        N,
        K,
        *a.stride(),
        *b.stride(),
        *c.stride(),
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        **cfg,
    )
    return c


def _broadcast_bmm(a, b, shape, policy):
    B = math.prod(shape)
    M, K = a.shape[-2:]
    N = b.shape[-1]
    c = torch.empty((B, M, N), device=a.device, dtype=a.dtype)
    cfg = _tile_config(
        a.dtype, M, N, K, small=_small_scope(a.dtype, M, N, K), batched=True
    )
    grid = (
        B,
        triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),
    )
    _bmm_broadcast_kernel[grid](
        a,
        b,
        c,
        B,
        M,
        N,
        K,
        a.stride(-2),
        a.stride(-1),
        b.stride(-2),
        b.stride(-1),
        *c.stride(),
        BATCH_SHAPE=tuple(shape),
        A_BATCH_STRIDES=tuple(a.stride()[:-2]),
        B_BATCH_STRIDES=tuple(b.stride()[:-2]),
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        **cfg,
    )
    return c.reshape(tuple(shape) + (M, N))


def _optimized_bmm(a, b, shape, policy):
    batch = math.prod(shape)
    a_shape, b_shape = tuple(a.shape), tuple(b.shape)
    a_batch, b_batch = math.prod(a_shape[:-2]), math.prod(b_shape[:-2])
    a_expanded = b_expanded = None
    a_copies = b_copies = False
    if a_batch > 1:
        if a_batch != batch:
            a_expanded = a.expand(shape + a_shape[-2:])
            a_copies = not a_expanded.is_contiguous() and _batch_flatten_requires_copy(
                a_expanded
            )
        elif a.ndim > 3 and not a.is_contiguous():
            a_copies = _batch_flatten_requires_copy(a)
    if b_batch > 1:
        if b_batch != batch:
            b_expanded = b.expand(shape + b_shape[-2:])
            b_copies = not b_expanded.is_contiguous() and _batch_flatten_requires_copy(
                b_expanded
            )
        elif b.ndim > 3 and not b.is_contiguous():
            b_copies = _batch_flatten_requires_copy(b)
    if a_copies or b_copies:
        if a_expanded is None:
            a_expanded = (
                a if a_shape == shape + a_shape[-2:] else a.expand(shape + a_shape[-2:])
            )
        if b_expanded is None:
            b_expanded = (
                b if b_shape == shape + b_shape[-2:] else b.expand(shape + b_shape[-2:])
            )
        return _broadcast_bmm(a_expanded, b_expanded, shape, policy)
    a3 = _prepare_batch_operand(a, a_shape, shape, batch, a_batch, a_expanded)
    b3 = _prepare_batch_operand(b, b_shape, shape, batch, b_batch, b_expanded)
    return _bmm(a3, b3, policy).reshape(shape + (a.shape[-2], b.shape[-1]))


def _matmul(a, b, shape):
    if math.prod(shape) == 0:
        return torch.empty(shape, device=a.device, dtype=a.dtype)
    if a.shape[-1] == 0:
        return torch.zeros(shape, device=a.device, dtype=a.dtype)
    policy = _device_policy(a.device.index)
    if not policy["supported"]:
        raise NotImplementedError("T-Head PPU compute capability is unsupported")
    if b.ndim == 2:
        flat = a.reshape(-1, a.shape[-1])
        return _mm(flat, b, policy).reshape(shape)
    batch_shape = shape[:-2]
    M, K, N = a.shape[-2], a.shape[-1], b.shape[-1]
    if _small_scope(a.dtype, M, N, K):
        return _optimized_bmm(a, b, batch_shape, policy)
    batch = math.prod(batch_shape)
    a3 = a.expand(batch_shape + tuple(a.shape[-2:])).reshape(batch, M, K)
    b3 = b.expand(batch_shape + tuple(b.shape[-2:])).reshape(batch, K, N)
    return _bmm(a3, b3, policy).reshape(shape)


def matmul_persistent(a, b, *, out=None):
    """vLLM matmul_batch_invariant(a, b, *, out=None), T-Head PPU port."""
    logger.debug("GEMS_THEAD MATMUL_PERSISTENT")
    shape = _validate(a, b, out)
    if torch.cuda.current_device() != a.device.index:
        with torch.cuda.device(a.device):
            result = _matmul(a, b, shape)
    else:
        result = _matmul(a, b, shape)
    if out is not None:
        out.copy_(result)
        return out
    return result
