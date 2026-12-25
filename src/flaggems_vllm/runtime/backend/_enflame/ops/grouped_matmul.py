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

"""Enflame GCU Grouped MatMul, selected by GET_FLAGGEMS_VERSION.

One persistent tiled Triton kernel computes ``Y_i = X_i @ W_i`` (or
``X_i @ W_i^T``) for every group in FP32 accumulation and casts the result back
to the FP16/BF16 input dtype. ``group_list`` holds cumulative row boundaries
(type 0) or per-group row counts (type 1) as int32 or int64; int64 lists are
read through an int32 word view because in-kernel int64 index loads miscompile
on GCU. v0 and v1 share the plain Triton kernel; v2 is reserved and raises
NotImplementedError.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BLOCK_M = 64
_BLOCK_N = 128
_BLOCK_K = 128
_NUM_PROGS = 48


def _grouped_matmul_version(default: str = "v0") -> str:
    """Read GET_FLAGGEMS_VERSION; runs before examining tensor inputs."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", default)
    if version == "v2":
        raise NotImplementedError("Grouped MatMul v2 is reserved")
    if version not in ("v0", "v1"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    return version


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return half-open ``[start, end)`` device byte span accessed by ``tensor``."""
    if tensor.numel() == 0:
        return (0, 0)
    start = tensor.data_ptr()
    max_offset = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return (start, start + (max_offset + 1) * tensor.element_size())


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start, a_end = _storage_byte_range(a)
    b_start, b_end = _storage_byte_range(b)
    return a_start < b_end and b_start < a_end


def _group_list_words(group_list: torch.Tensor):
    """Int32 word view of a group list plus the stride between its entries."""
    if group_list.dtype == torch.int32:
        return group_list, 1
    # With the int64 switch on, each entry sits in the low word of an 8-byte slot.
    if os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64", "") in ("1", "true"):
        return group_list.view(torch.int32), 2
    return group_list.view(torch.int32), 1


def _validate_grouped_matmul_inputs(
    x,
    weight,
    group_list,
    group_list_type,
    trans_weight: bool = False,
    out=None,
):
    """Validate Grouped MatMul arguments and allocate ``out`` when None."""
    version = _grouped_matmul_version()
    if not isinstance(trans_weight, bool):
        raise TypeError("trans_weight must be a bool")
    if not all(isinstance(t, torch.Tensor) for t in (x, weight, group_list)):
        raise TypeError("x, weight and group_list must be tensors")
    if x.ndim != 2 or weight.ndim != 3 or group_list.ndim != 1:
        expected_w = "Weight[G,N,K]" if trans_weight else "Weight[G,K,N]"
        raise ValueError(f"expected X[M,K], {expected_w}, group_list[G]")
    if weight.device != x.device or group_list.device != x.device:
        raise ValueError("all inputs must be on the same device")
    if x.device.type == "cpu":
        raise NotImplementedError("grouped_matmul needs an accelerator device")
    if x.dtype not in (torch.float16, torch.bfloat16) or weight.dtype != x.dtype:
        raise TypeError("X and Weight must have the same FP16/BF16 dtype")
    if group_list.dtype not in (torch.int32, torch.int64):
        raise TypeError("group_list must be int32 or int64")
    if not all(t.is_contiguous() for t in (x, weight, group_list)):
        raise ValueError("all inputs must be contiguous")
    if group_list_type not in (0, 1):
        raise ValueError("group_list_type must be 0 or 1")
    m, k = x.shape
    if trans_weight:
        groups, n, weight_k = weight.shape
    else:
        groups, weight_k, n = weight.shape
    if weight_k != k or group_list.numel() != groups or (groups == 0 and m != 0):
        raise ValueError("incompatible K, group count or empty-group dimensions")
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    elif (
        not isinstance(out, torch.Tensor)
        or out.shape != (m, n)
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must be contiguous [M,N], matching input dtype/device")
    else:
        for operand in (x, weight, group_list):
            if _tensors_overlap(out, operand):
                raise ValueError(
                    "out must not share overlapping storage with x, weight, or group_list"
                )
    return version, m, k, n, groups, out


@triton.jit(
    do_not_specialize=[
        "M_DIM",
        "N_DIM",
        "K_DIM",
        "GROUPS",
        "stride_wg",
        "stride_wk",
        "stride_wn",
    ]
)
def _grouped_matmul_kernel(
    X,
    W,
    Y,
    GroupList,
    M_DIM,
    N_DIM,
    K_DIM,
    stride_wg,
    stride_wk,
    stride_wn,
    GROUPS,
    GROUP_LIST_TYPE: tl.constexpr,
    WORD_STRIDE: tl.constexpr,
    HAS_K_TAIL: tl.constexpr,
    EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    workers = tl.num_programs(0).to(tl.int64)
    zero = tl.full((), 0, tl.int64)
    m_i64 = zero + M_DIM
    n_i64 = zero + N_DIM
    k_i64 = zero + K_DIM
    sw_g_i64 = zero + stride_wg
    n_tiles = tl.cdiv(n_i64, BLOCK_N)
    k_blocks = K_DIM // BLOCK_K
    k_full = k_blocks * BLOCK_K

    first_task = zero
    prev_end = zero
    group = zero
    while group < GROUPS:
        raw = tl.load(GroupList + group * WORD_STRIDE).to(tl.int64)
        if GROUP_LIST_TYPE == 1:
            end = tl.minimum(prev_end + tl.maximum(raw, zero), m_i64)
        else:
            end = tl.minimum(tl.maximum(raw, prev_end), m_i64)
        start = prev_end
        prev_end = end
        rows_len = end - start
        m_tiles = tl.cdiv(rows_len, BLOCK_M)
        end_task = first_task + m_tiles * n_tiles
        group_base = group * sw_g_i64
        task = first_task + pid
        while task < end_task:
            local = task - first_task
            tile_m = local // n_tiles
            tile_n = local % n_tiles
            rows_base = start + tile_m * BLOCK_M
            a_base = X + rows_base * k_i64
            b_base = W + group_base
            c_base = Y + rows_base * n_i64
            rows = tl.arange(0, BLOCK_M)
            cols = (tile_n * BLOCK_N).to(tl.int32) + tl.arange(0, BLOCK_N)
            row_end = (rows_len - tile_m * BLOCK_M).to(tl.int32)
            row_mask = rows < row_end
            col_mask = cols < N_DIM
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kb in range(k_blocks):
                ks = kb * BLOCK_K + tl.arange(0, BLOCK_K)
                a = tl.load(
                    a_base + rows[:, None] * K_DIM + ks[None, :],
                    mask=row_mask[:, None],
                    other=0.0,
                )
                if EVEN_N:
                    b = tl.load(
                        b_base + ks[:, None] * stride_wk + cols[None, :] * stride_wn
                    )
                else:
                    b = tl.load(
                        b_base + ks[:, None] * stride_wk + cols[None, :] * stride_wn,
                        mask=col_mask[None, :],
                        other=0.0,
                    )
                acc = tl.dot(a, b, acc)
            if HAS_K_TAIL:
                ks = k_full + tl.arange(0, BLOCK_K)
                k_mask = ks < K_DIM
                a = tl.load(
                    a_base + rows[:, None] * K_DIM + ks[None, :],
                    mask=row_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                if EVEN_N:
                    b = tl.load(
                        b_base + ks[:, None] * stride_wk + cols[None, :] * stride_wn,
                        mask=k_mask[:, None],
                        other=0.0,
                    )
                else:
                    b = tl.load(
                        b_base + ks[:, None] * stride_wk + cols[None, :] * stride_wn,
                        mask=k_mask[:, None] & col_mask[None, :],
                        other=0.0,
                    )
                acc = tl.dot(a, b, acc)
            if EVEN_N:
                c_mask = row_mask[:, None]
            else:
                c_mask = row_mask[:, None] & col_mask[None, :]
            tl.store(
                c_base + rows[:, None] * N_DIM + cols[None, :],
                acc.to(Y.dtype.element_ty),
                mask=c_mask,
            )
            task += workers
        first_task = end_task
        group += 1


def grouped_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 0,
    trans_weight: bool = False,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute each ``Y_i = X_i @ W_i`` (or ``X_i @ W_i^T``) on Enflame GCU.

    FP16/BF16 inputs with FP32 accumulation. ``weight`` is contiguous
    ``[G, K, N]`` when ``trans_weight=False`` or ``[G, N, K]`` when
    ``trans_weight=True``. ``group_list`` is int32 or int64 with one entry per
    group (type 0: cumulative boundaries, type 1: group counts). ``out``, if
    provided, must be contiguous ``[M, N]`` and must not share overlapping
    storage with ``x``, ``weight``, or ``group_list``.
    """
    logger.debug("GEMS_ENFLAME GROUPED_MATMUL")
    _, m, k, n, groups, out = _validate_grouped_matmul_inputs(
        x,
        weight,
        group_list,
        group_list_type,
        trans_weight=trans_weight,
        out=out,
    )
    if m == 0 or n == 0:
        return out
    if k == 0:
        out.zero_()
        return out
    word_list, word_stride = _group_list_words(group_list)
    if trans_weight:
        stride_g, stride_n, stride_k = weight.stride()
    else:
        stride_g, stride_k, stride_n = weight.stride()
    has_k_tail = (k % _BLOCK_K) != 0
    even_n = (n % _BLOCK_N) == 0
    with torch_device_fn.device(x.device):
        _grouped_matmul_kernel[(_NUM_PROGS,)](
            x,
            weight,
            out,
            word_list,
            m,
            n,
            k,
            stride_g,
            stride_k,
            stride_n,
            groups,
            GROUP_LIST_TYPE=group_list_type,
            WORD_STRIDE=word_stride,
            HAS_K_TAIL=has_k_tail,
            EVEN_N=even_n,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_K=_BLOCK_K,
            num_warps=4,
        )
    return out


__all__ = ["grouped_matmul"]
