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

"""MetaX (MC550) fused MoE: self-contained vendor implementation.

Owns the kernels, dispatch and expert loop instead of patching the generic
op, and inlines the generic non-TLE ``moe_align_block_size`` orchestration
(the generic entry point tries a TLE cooperative kernel whose
``tle.distributed_barrier`` cannot compile on the MetaX backend). Follows
the Hygon/PPU pattern established in PR #761.
"""

import functools
import logging
import math
import os
from enum import Enum
from typing import Any, Optional

import flag_gems
import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
except Exception:  # Optional TLE builds can fail during backend initialization.
    tle_api = None
    tle = None
import yaml
from triton.language.extra import libdevice

from flaggems_vllm.models.common import moe_align_block_size_small_fused
from flaggems_vllm.ops.fused_moe import (
    _get_config_dtype_str,
    _get_config_quant_dtype,
    _int8_quantize_per_token_triton,
    _round_to_int8_even,
    _silu_and_mul_kernel,
    get_moe_wna16_block_config,
    write_zeros_to_output,
)
from flaggems_vllm.ops.moe_align_block_size import (
    moe_align_block_size_no_tle,
    moe_align_block_size_small_grouped,
)
from flaggems_vllm.runtime import device, torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops.moe_sum import moe_sum

logger = logging.getLogger(__name__)

# Small-route single-kernel alignment for plain half MetaX MoE. Rollback:
# VLLM_FL_MOE_SMALL_ALIGN=0 restores the 4-stage alignment path.
_METAX_MOE_SMALL_ALIGN = os.environ.get("VLLM_FL_MOE_SMALL_ALIGN", "1").lower() not in (
    "0",
    "false",
    "no",
)
# Route counts <= 64 are faster with the one-CTA fused histogram/scatter kernel.
# Rollback: VLLM_FL_MOE_SMALL_FUSED_ALIGN=0 falls back to the grouped helper.
_METAX_MOE_SMALL_FUSED_ALIGN = os.environ.get(
    "VLLM_FL_MOE_SMALL_FUSED_ALIGN", "1"
).lower() not in ("0", "false", "no")


@functools.lru_cache(maxsize=1)
def _metax_layout_tune_available() -> bool:
    if not hasattr(triton, "layout_tune"):
        return False
    try:
        from triton._common_ir import ENABLED
    except ImportError:
        return False
    return bool(ENABLED)


@functools.lru_cache(maxsize=None)
def _metax_layout_tuned_kernel(kernel):
    return triton.layout_tune()(kernel)


# TLE primitives actually used by the MetaX TLE GEMM kernels.
_METAX_TLE_FEATURES = (
    "gpu.alloc",
    "gpu.buffered_tensor.slot",
    "gpu.buffered_tensor.load",
    "gpu.copy",
    "gpu.async_commit_group",
    "gpu.async_wait_group",
    "gpu.metax.barrier",
    "gpu.metax.barrier_shared",
    "gpu.metax.iglp",
    "gpu.metax.sched_bound",
)


@functools.lru_cache(maxsize=1)
def fused_moe_tle_available() -> bool:
    try:
        return _metax_layout_tune_available() and bool(
            tle_api.is_tle_supported(_METAX_TLE_FEATURES)
        )
    except Exception:  # Optional TLE builds can fail during backend initialization.
        return False


@triton.jit
def _metax_tle_dot(a, b, acc):
    return tl.dot(a, b, acc, input_precision="tf32")


@triton.jit
def _metax_tle_join_columns(left, right):
    return tl.permute(tl.join(left, right), (0, 2, 1)).reshape(
        left.shape[0], 2 * left.shape[1]
    )


@triton.jit
def _metax_tle_join_rows(top, bottom):
    return tl.permute(tl.join(top, bottom), (2, 0, 1)).reshape(
        2 * top.shape[0], top.shape[1]
    )


@triton.jit
def _metax_tle_gemm2(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_be,
    stride_bn,
    stride_cm,
    expert_begin,
    expert_end,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    FILTER_EXPERTS: tl.constexpr,
):
    BLOCK_M: tl.constexpr = 128
    BLOCK_N: tl.constexpr = 128
    BLOCK_K: tl.constexpr = 128
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_M >= num_tokens_post_padded:
        return
    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + offs_m).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if FILTER_EXPERTS:
        if off_expert >= 0:
            if off_expert < expert_begin or off_expert >= expert_end:
                return
            off_expert -= expert_begin
    if off_expert == -1:
        offs_zero = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        zero_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_zero[None, :]
        tl.store(
            zero_ptrs,
            tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty),
            mask=token_mask[:, None],
        )
        return

    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    offs_32 = tl.arange(0, 32)

    tok0 = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + offs_32).to(tl.int64)
    tok1 = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + 32 + offs_32).to(tl.int64)
    tok2 = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + 64 + offs_32).to(tl.int64)
    tok3 = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + 96 + offs_32).to(tl.int64)
    load0 = tl.minimum(tok0, num_valid_tokens - 1)
    load1 = tl.minimum(tok1, num_valid_tokens - 1)
    load2 = tl.minimum(tok2, num_valid_tokens - 1)
    load3 = tl.minimum(tok3, num_valid_tokens - 1)
    a_ptrs0 = a_ptr + load0[:, None] * stride_am + offs_k[None, :]
    a_ptrs1 = a_ptr + load1[:, None] * stride_am + offs_k[None, :]
    a_ptrs2 = a_ptr + load2[:, None] * stride_am + offs_k[None, :]
    a_ptrs3 = a_ptr + load3[:, None] * stride_am + offs_k[None, :]

    b_cols0 = pid_n * BLOCK_N + offs_32
    b_base = b_ptr + off_expert * stride_be + offs_k[:, None]
    b_ptrs0 = b_base + b_cols0[None, :] * stride_bn
    b_ptrs1 = b_base + (b_cols0 + 32)[None, :] * stride_bn
    b_ptrs2 = b_base + (b_cols0 + 64)[None, :] * stride_bn
    b_ptrs3 = b_base + (b_cols0 + 96)[None, :] * stride_bn

    a_smem = tle.gpu.alloc((4, 32, BLOCK_K), a_ptr.dtype.element_ty)
    b_smem = tle.gpu.alloc((4, BLOCK_K, 32), b_ptr.dtype.element_ty)

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    has_first = num_k_tiles > 0
    a_load_mask = tl.full((32, BLOCK_K), has_first, tl.int1)
    b_load_mask = tl.full((BLOCK_K, 32), has_first, tl.int1)
    tle.gpu.copy(
        a_ptrs0, a_smem.slot(0), [32, BLOCK_K], mask=a_load_mask, is_async=True
    )
    tle.gpu.copy(
        b_ptrs0, b_smem.slot(0), [BLOCK_K, 32], mask=b_load_mask, is_async=True
    )
    tle.gpu.async_commit_group()
    tle.gpu.copy(
        a_ptrs1, a_smem.slot(1), [32, BLOCK_K], mask=a_load_mask, is_async=True
    )
    tle.gpu.copy(
        b_ptrs1, b_smem.slot(1), [BLOCK_K, 32], mask=b_load_mask, is_async=True
    )
    tle.gpu.async_commit_group()
    tle.gpu.copy(
        a_ptrs2, a_smem.slot(2), [32, BLOCK_K], mask=a_load_mask, is_async=True
    )
    tle.gpu.copy(
        b_ptrs2, b_smem.slot(2), [BLOCK_K, 32], mask=b_load_mask, is_async=True
    )
    tle.gpu.async_commit_group()
    tle.gpu.copy(
        a_ptrs3, a_smem.slot(3), [32, BLOCK_K], mask=a_load_mask, is_async=True
    )
    tle.gpu.copy(
        b_ptrs3, b_smem.slot(3), [BLOCK_K, 32], mask=b_load_mask, is_async=True
    )
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(3)
    tle.gpu.metax.barrier()
    a0 = a_smem.slot(0).load()
    b0 = b_smem.slot(0).load()
    tle.gpu.async_wait_group(2)
    tle.gpu.metax.barrier_shared()
    a1 = a_smem.slot(1).load()
    b1 = b_smem.slot(1).load()

    a_next0 = a_ptrs0 + BLOCK_K
    a_next1 = a_ptrs1 + BLOCK_K
    a_next2 = a_ptrs2 + BLOCK_K
    a_next3 = a_ptrs3 + BLOCK_K
    b_next0 = b_ptrs0 + BLOCK_K
    b_next1 = b_ptrs1 + BLOCK_K
    b_next2 = b_ptrs2 + BLOCK_K
    b_next3 = b_ptrs3 + BLOCK_K
    has_second = 1 < num_k_tiles
    first_next_a_mask = tl.full((32, BLOCK_K), has_second, tl.int1)
    tle.gpu.copy(
        a_next0, a_smem.slot(0), [32, BLOCK_K], mask=first_next_a_mask, is_async=True
    )

    c00 = tl.full((32, 32), 0, tl.float32)
    c01 = tl.full((32, 32), 0, tl.float32)
    c02 = tl.full((32, 32), 0, tl.float32)
    c03 = tl.full((32, 32), 0, tl.float32)
    c10 = tl.full((32, 32), 0, tl.float32)
    c11 = tl.full((32, 32), 0, tl.float32)
    c12 = tl.full((32, 32), 0, tl.float32)
    c13 = tl.full((32, 32), 0, tl.float32)
    c20 = tl.full((32, 32), 0, tl.float32)
    c21 = tl.full((32, 32), 0, tl.float32)
    c22 = tl.full((32, 32), 0, tl.float32)
    c23 = tl.full((32, 32), 0, tl.float32)
    c30 = tl.full((32, 32), 0, tl.float32)
    c31 = tl.full((32, 32), 0, tl.float32)
    c32 = tl.full((32, 32), 0, tl.float32)
    c33 = tl.full((32, 32), 0, tl.float32)

    loop_a0 = a0
    loop_b0 = b0
    loop_a1 = a1
    loop_b1 = b1
    loop_counter = 0
    for _ in range(0, num_k_tiles):
        next_k = loop_counter + 1
        has_next = next_k < num_k_tiles
        next_a_mask = tl.full((32, BLOCK_K), has_next, tl.int1)
        next_b_mask = tl.full((BLOCK_K, 32), has_next, tl.int1)

        tle.gpu.copy(
            b_next0, b_smem.slot(0), [BLOCK_K, 32], mask=next_b_mask, is_async=True
        )
        tle.gpu.async_commit_group()

        c00 = _metax_tle_dot(loop_a0, loop_b0, c00)
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=2)
        tle.gpu.async_wait_group(2)
        tle.gpu.metax.barrier_shared()
        b2 = b_smem.slot(2).load()
        a2 = a_smem.slot(2).load()

        tle.gpu.copy(
            a_next1, a_smem.slot(1), [32, BLOCK_K], mask=next_a_mask, is_async=True
        )
        tle.gpu.copy(
            b_next1, b_smem.slot(1), [BLOCK_K, 32], mask=next_b_mask, is_async=True
        )
        tle.gpu.async_commit_group()

        c10 = _metax_tle_dot(loop_a1, loop_b0, c10)
        c01 = _metax_tle_dot(loop_a0, loop_b1, c01)
        c11 = _metax_tle_dot(loop_a1, loop_b1, c11)
        tle.gpu.metax.iglp(config_0=2, config_2=2, config_5=1, config_6=7, config_7=8)
        tle.gpu.async_wait_group(2)
        tle.gpu.metax.barrier_shared()
        a3 = a_smem.slot(3).load()
        b3 = b_smem.slot(3).load()

        tle.gpu.copy(
            a_next2, a_smem.slot(2), [32, BLOCK_K], mask=next_a_mask, is_async=True
        )
        tle.gpu.copy(
            b_next2, b_smem.slot(2), [BLOCK_K, 32], mask=next_b_mask, is_async=True
        )
        tle.gpu.async_commit_group()

        c20 = _metax_tle_dot(a2, loop_b0, c20)
        c21 = _metax_tle_dot(a2, loop_b1, c21)
        c02 = _metax_tle_dot(loop_a0, b2, c02)
        c12 = _metax_tle_dot(loop_a1, b2, c12)
        c22 = _metax_tle_dot(a2, b2, c22)
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=5)
        tle.gpu.async_wait_group(2)
        tle.gpu.metax.barrier_shared()
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=5)

        tle.gpu.copy(
            a_next3, a_smem.slot(3), [32, BLOCK_K], mask=next_a_mask, is_async=True
        )
        c30 = _metax_tle_dot(a3, loop_b0, c30)
        c03 = _metax_tle_dot(loop_a0, b3, c03)
        tle.gpu.metax.sched_bound()
        a0_next = a_smem.slot(0).load()
        b0_next = b_smem.slot(0).load()
        c31 = _metax_tle_dot(a3, loop_b1, c31)
        c13 = _metax_tle_dot(loop_a1, b3, c13)
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=5)
        tle.gpu.copy(
            b_next3, b_smem.slot(3), [BLOCK_K, 32], mask=next_b_mask, is_async=True
        )
        tle.gpu.async_commit_group()

        c32 = _metax_tle_dot(a3, b2, c32)
        tle.gpu.async_wait_group(2)
        tle.gpu.metax.barrier_shared()
        a1_next = a_smem.slot(1).load()
        b1_next = b_smem.slot(1).load()

        next_next_k = loop_counter + 2
        has_next_next = next_next_k < num_k_tiles
        next_next_a_mask = tl.full((32, BLOCK_K), has_next_next, tl.int1)
        tle.gpu.copy(
            a_next0 + BLOCK_K,
            a_smem.slot(0),
            [32, BLOCK_K],
            mask=next_next_a_mask,
            is_async=True,
        )

        c23 = _metax_tle_dot(a2, b3, c23)
        tle.gpu.metax.iglp(config_0=2, config_2=2, config_5=1, config_6=5, config_7=0)
        c33 = _metax_tle_dot(a3, b3, c33)

        loop_a0 = a0_next
        loop_b0 = b0_next
        loop_a1 = a1_next
        loop_b1 = b1_next
        a_next0 = a_next0 + BLOCK_K
        a_next1 = a_next1 + BLOCK_K
        a_next2 = a_next2 + BLOCK_K
        a_next3 = a_next3 + BLOCK_K
        b_next0 = b_next0 + BLOCK_K
        b_next1 = b_next1 + BLOCK_K
        b_next2 = b_next2 + BLOCK_K
        b_next3 = b_next3 + BLOCK_K
        loop_counter = next_k

    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier_shared()
    row0 = _metax_tle_join_columns(
        _metax_tle_join_columns(c00, c01), _metax_tle_join_columns(c02, c03)
    )
    row1 = _metax_tle_join_columns(
        _metax_tle_join_columns(c10, c11), _metax_tle_join_columns(c12, c13)
    )
    row2 = _metax_tle_join_columns(
        _metax_tle_join_columns(c20, c21), _metax_tle_join_columns(c22, c23)
    )
    row3 = _metax_tle_join_columns(
        _metax_tle_join_columns(c30, c31), _metax_tle_join_columns(c32, c33)
    )
    acc = _metax_tle_join_rows(
        _metax_tle_join_rows(row0, row1), _metax_tle_join_rows(row2, row3)
    )

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        acc *= moe_weight[:, None]
    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=token_mask[:, None])


@functools.lru_cache(maxsize=1)
def _tuned_gemm2():
    return triton.layout_tune()(_metax_tle_gemm2)


def launch_metax_tle_gemm2(
    a,
    b,
    c,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    group_m,
    expert_chunk_size=None,
):
    grid = (triton.cdiv(sorted_token_ids.numel(), 128) * triton.cdiv(b.size(1), 128),)
    if expert_chunk_size is not None:
        _prewarm_large_tensor_layout(
            2,
            128,
            group_m,
            mul_routed_weight,
            c.size(1),
            4,
            4,
            "cpasync",
            expert_chunk_size,
            sorted_token_ids.numel(),
            topk_weights is not None,
        )
    chunks = (
        ((0, b.size(0)),)
        if expert_chunk_size is None
        else tuple(
            (begin, min(begin + expert_chunk_size, b.size(0)))
            for begin in range(0, b.size(0), expert_chunk_size)
        )
    )
    for expert_begin, expert_end in chunks:
        b_chunk = b if expert_chunk_size is None else b[expert_begin:expert_end]
        _tuned_gemm2()[grid](
            a,
            b_chunk,
            c,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            b.size(1),
            b.size(2),
            sorted_token_ids.numel(),
            a.size(0),
            a.stride(0),
            b.stride(0),
            b.stride(1),
            c.stride(1),
            expert_begin,
            expert_end,
            GROUP_SIZE_M=group_m,
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            FILTER_EXPERTS=expert_chunk_size is not None,
            num_warps=4,
            num_stages=4,
            pipeline="cpasync",
        )


@triton.jit
def _metax_tle_gemm1(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_be,
    stride_bn,
    stride_cm,
    expert_begin,
    expert_end,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    FILTER_EXPERTS: tl.constexpr,
):
    BLOCK_N: tl.constexpr = 64
    pid = tl.program_id(axis=0)
    N_out = N // 2
    num_pid_m = tl.cdiv(EM, BLOCK_M)
    num_pid_n = tl.cdiv(N_out, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_M >= num_tokens_post_padded:
        return
    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + offs_m).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if FILTER_EXPERTS:
        if off_expert >= 0:
            if off_expert < expert_begin or off_expert >= expert_end:
                return
            off_expert -= expert_begin
    if off_expert == -1:
        offs_zero = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        zero_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_zero[None, :]
        tl.store(
            zero_ptrs,
            tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty),
            mask=token_mask[:, None],
        )
        return

    offs_k = tl.arange(0, BLOCK_K)
    offs_32 = tl.arange(0, 32)
    tok0 = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + offs_32).to(tl.int64)
    tok1 = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + 32 + offs_32).to(tl.int64)
    load0 = tl.minimum(tok0, num_valid_tokens - 1)
    load1 = tl.minimum(tok1, num_valid_tokens - 1)
    a_ptrs0 = a_ptr + (load0[:, None] // top_k * stride_am) + offs_k[None, :]
    a_ptrs1 = a_ptr + (load1[:, None] // top_k * stride_am) + offs_k[None, :]
    a_ptrs2 = a_ptrs0
    a_ptrs3 = a_ptrs0
    if BLOCK_M == 128:
        tok2 = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + 64 + offs_32).to(
            tl.int64
        )
        tok3 = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_M + 96 + offs_32).to(
            tl.int64
        )
        load2 = tl.minimum(tok2, num_valid_tokens - 1)
        load3 = tl.minimum(tok3, num_valid_tokens - 1)
        a_ptrs2 = a_ptr + (load2[:, None] // top_k * stride_am) + offs_k[None, :]
        a_ptrs3 = a_ptr + (load3[:, None] // top_k * stride_am) + offs_k[None, :]

    b_base = b_ptr + off_expert * stride_be + offs_k[:, None]
    b_ptrs0 = b_base + (pid_n * BLOCK_N + offs_32)[None, :] * stride_bn
    b_ptrs1 = b_base + (pid_n * BLOCK_N + 32 + offs_32)[None, :] * stride_bn
    b_ptrs2 = b_base + (N_out + pid_n * BLOCK_N + offs_32)[None, :] * stride_bn
    b_ptrs3 = b_base + (N_out + pid_n * BLOCK_N + 32 + offs_32)[None, :] * stride_bn

    a_smem = tle.gpu.alloc((BLOCK_M // 32, 32, BLOCK_K), a_ptr.dtype.element_ty)
    b_smem = tle.gpu.alloc((4, BLOCK_K, 32), b_ptr.dtype.element_ty)

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    has_first = num_k_tiles > 0
    a_load_mask = tl.full((32, BLOCK_K), has_first, tl.int1)
    b_load_mask = tl.full((BLOCK_K, 32), has_first, tl.int1)
    tle.gpu.copy(
        a_ptrs0, a_smem.slot(0), [32, BLOCK_K], mask=a_load_mask, is_async=True
    )
    tle.gpu.copy(
        b_ptrs0, b_smem.slot(0), [BLOCK_K, 32], mask=b_load_mask, is_async=True
    )
    tle.gpu.async_commit_group()
    tle.gpu.copy(
        a_ptrs1, a_smem.slot(1), [32, BLOCK_K], mask=a_load_mask, is_async=True
    )
    tle.gpu.copy(
        b_ptrs1, b_smem.slot(1), [BLOCK_K, 32], mask=b_load_mask, is_async=True
    )
    tle.gpu.async_commit_group()
    if BLOCK_M == 128:
        tle.gpu.copy(
            a_ptrs2, a_smem.slot(2), [32, BLOCK_K], mask=a_load_mask, is_async=True
        )
        tle.gpu.copy(
            b_ptrs2, b_smem.slot(2), [BLOCK_K, 32], mask=b_load_mask, is_async=True
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            a_ptrs3, a_smem.slot(3), [32, BLOCK_K], mask=a_load_mask, is_async=True
        )
        tle.gpu.copy(
            b_ptrs3, b_smem.slot(3), [BLOCK_K, 32], mask=b_load_mask, is_async=True
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(3)
        tle.gpu.metax.barrier()
    else:
        tle.gpu.copy(
            b_ptrs2, b_smem.slot(2), [BLOCK_K, 32], mask=b_load_mask, is_async=True
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            b_ptrs3, b_smem.slot(3), [BLOCK_K, 32], mask=b_load_mask, is_async=True
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
    a0 = a_smem.slot(0).load()
    b0 = b_smem.slot(0).load()
    if BLOCK_M == 128:
        tle.gpu.async_wait_group(2)
    else:
        tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier_shared()
    a1 = a_smem.slot(1).load()
    b1 = b_smem.slot(1).load()

    a_next0 = a_ptrs0 + BLOCK_K
    a_next1 = a_ptrs1 + BLOCK_K
    a_next2 = a_ptrs2 + BLOCK_K
    a_next3 = a_ptrs3 + BLOCK_K
    b_next0 = b_ptrs0 + BLOCK_K
    b_next1 = b_ptrs1 + BLOCK_K
    b_next2 = b_ptrs2 + BLOCK_K
    b_next3 = b_ptrs3 + BLOCK_K
    has_second = 1 < num_k_tiles
    first_next_a_mask = tl.full((32, BLOCK_K), has_second, tl.int1)
    tle.gpu.copy(
        a_next0, a_smem.slot(0), [32, BLOCK_K], mask=first_next_a_mask, is_async=True
    )

    c00 = tl.full((32, 32), 0, tl.float32)
    c01 = tl.full((32, 32), 0, tl.float32)
    c02 = tl.full((32, 32), 0, tl.float32)
    c03 = tl.full((32, 32), 0, tl.float32)
    c10 = tl.full((32, 32), 0, tl.float32)
    c11 = tl.full((32, 32), 0, tl.float32)
    c12 = tl.full((32, 32), 0, tl.float32)
    c13 = tl.full((32, 32), 0, tl.float32)
    if BLOCK_M == 128:
        c20 = tl.full((32, 32), 0, tl.float32)
        c21 = tl.full((32, 32), 0, tl.float32)
        c22 = tl.full((32, 32), 0, tl.float32)
        c23 = tl.full((32, 32), 0, tl.float32)
        c30 = tl.full((32, 32), 0, tl.float32)
        c31 = tl.full((32, 32), 0, tl.float32)
        c32 = tl.full((32, 32), 0, tl.float32)
        c33 = tl.full((32, 32), 0, tl.float32)

    loop_a0 = a0
    loop_b0 = b0
    loop_a1 = a1
    loop_b1 = b1
    loop_counter = 0
    for _ in range(0, num_k_tiles):
        next_k = loop_counter + 1
        has_next = next_k < num_k_tiles
        next_a_mask = tl.full((32, BLOCK_K), has_next, tl.int1)
        next_b_mask = tl.full((BLOCK_K, 32), has_next, tl.int1)

        tle.gpu.copy(
            b_next0, b_smem.slot(0), [BLOCK_K, 32], mask=next_b_mask, is_async=True
        )
        tle.gpu.async_commit_group()

        c00 = _metax_tle_dot(loop_a0, loop_b0, c00)
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=2)
        if BLOCK_M == 128:
            tle.gpu.async_wait_group(2)
        else:
            tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier_shared()
        b2 = b_smem.slot(2).load()
        if BLOCK_M == 128:
            a2 = a_smem.slot(2).load()

        tle.gpu.copy(
            a_next1, a_smem.slot(1), [32, BLOCK_K], mask=next_a_mask, is_async=True
        )
        tle.gpu.copy(
            b_next1, b_smem.slot(1), [BLOCK_K, 32], mask=next_b_mask, is_async=True
        )
        tle.gpu.async_commit_group()

        c10 = _metax_tle_dot(loop_a1, loop_b0, c10)
        c01 = _metax_tle_dot(loop_a0, loop_b1, c01)
        c11 = _metax_tle_dot(loop_a1, loop_b1, c11)
        tle.gpu.metax.iglp(config_0=2, config_2=2, config_5=1, config_6=7, config_7=8)
        if BLOCK_M == 128:
            tle.gpu.async_wait_group(2)
        else:
            tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier_shared()
        if BLOCK_M == 128:
            a3 = a_smem.slot(3).load()
        b3 = b_smem.slot(3).load()

        if BLOCK_M == 128:
            tle.gpu.copy(
                a_next2, a_smem.slot(2), [32, BLOCK_K], mask=next_a_mask, is_async=True
            )
        tle.gpu.copy(
            b_next2, b_smem.slot(2), [BLOCK_K, 32], mask=next_b_mask, is_async=True
        )
        tle.gpu.async_commit_group()

        if BLOCK_M == 128:
            c20 = _metax_tle_dot(a2, loop_b0, c20)
            c21 = _metax_tle_dot(a2, loop_b1, c21)
        c02 = _metax_tle_dot(loop_a0, b2, c02)
        c12 = _metax_tle_dot(loop_a1, b2, c12)
        if BLOCK_M == 128:
            c22 = _metax_tle_dot(a2, b2, c22)
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=5)
        if BLOCK_M == 128:
            tle.gpu.async_wait_group(2)
        else:
            tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier_shared()
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=5)

        if BLOCK_M == 128:
            tle.gpu.copy(
                a_next3, a_smem.slot(3), [32, BLOCK_K], mask=next_a_mask, is_async=True
            )
            c30 = _metax_tle_dot(a3, loop_b0, c30)
        c03 = _metax_tle_dot(loop_a0, b3, c03)
        tle.gpu.metax.sched_bound()
        a0_next = a_smem.slot(0).load()
        b0_next = b_smem.slot(0).load()
        if BLOCK_M == 128:
            c31 = _metax_tle_dot(a3, loop_b1, c31)
        c13 = _metax_tle_dot(loop_a1, b3, c13)
        tle.gpu.metax.iglp(config_2=2, config_5=1, config_6=5)
        tle.gpu.copy(
            b_next3, b_smem.slot(3), [BLOCK_K, 32], mask=next_b_mask, is_async=True
        )
        tle.gpu.async_commit_group()

        if BLOCK_M == 128:
            c32 = _metax_tle_dot(a3, b2, c32)
        if BLOCK_M == 128:
            tle.gpu.async_wait_group(2)
        else:
            tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier_shared()
        a1_next = a_smem.slot(1).load()
        b1_next = b_smem.slot(1).load()

        next_next_k = loop_counter + 2
        has_next_next = next_next_k < num_k_tiles
        next_next_a_mask = tl.full((32, BLOCK_K), has_next_next, tl.int1)
        tle.gpu.copy(
            a_next0 + BLOCK_K,
            a_smem.slot(0),
            [32, BLOCK_K],
            mask=next_next_a_mask,
            is_async=True,
        )

        if BLOCK_M == 128:
            c23 = _metax_tle_dot(a2, b3, c23)
        tle.gpu.metax.iglp(config_0=2, config_2=2, config_5=1, config_6=5, config_7=0)
        if BLOCK_M == 128:
            c33 = _metax_tle_dot(a3, b3, c33)

        loop_a0 = a0_next
        loop_b0 = b0_next
        loop_a1 = a1_next
        loop_b1 = b1_next
        a_next0 = a_next0 + BLOCK_K
        a_next1 = a_next1 + BLOCK_K
        a_next2 = a_next2 + BLOCK_K
        a_next3 = a_next3 + BLOCK_K
        b_next0 = b_next0 + BLOCK_K
        b_next1 = b_next1 + BLOCK_K
        b_next2 = b_next2 + BLOCK_K
        b_next3 = b_next3 + BLOCK_K
        loop_counter = next_k

    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier_shared()
    row0 = _metax_tle_join_columns(
        _metax_tle_join_columns(c00, c01), _metax_tle_join_columns(c02, c03)
    )
    row1 = _metax_tle_join_columns(
        _metax_tle_join_columns(c10, c11), _metax_tle_join_columns(c12, c13)
    )
    if BLOCK_M == 128:
        row2 = _metax_tle_join_columns(
            _metax_tle_join_columns(c20, c21), _metax_tle_join_columns(c22, c23)
        )
        row3 = _metax_tle_join_columns(
            _metax_tle_join_columns(c30, c31), _metax_tle_join_columns(c32, c33)
        )
        acc = _metax_tle_join_rows(
            _metax_tle_join_rows(row0, row1), _metax_tle_join_rows(row2, row3)
        )
    else:
        acc = _metax_tle_join_rows(row0, row1)

    gate_up = tl.trans(tl.reshape(acc, (BLOCK_M, 2, BLOCK_N)), 0, 2, 1)
    gate, up = tl.split(gate_up)
    gate_sig = tl.sigmoid(gate)
    output = gate * gate_sig * up
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        output *= moe_weight[:, None]
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :]
    tl.store(c_ptrs, output.to(c_ptr.dtype.element_ty), mask=token_mask[:, None])


@functools.lru_cache(maxsize=1)
def _tuned_gemm1():
    return triton.layout_tune()(_metax_tle_gemm1)


@functools.lru_cache(maxsize=None)
def _prewarm_large_tensor_layout(
    gemm_stage,
    block_m,
    group_m,
    mul_routed_weight,
    top_k,
    num_warps,
    num_stages,
    pipeline,
    expert_chunk_size,
    em,
    has_topk_weights,
):
    device = torch.cuda.current_device()
    a_rows = 128 if gemm_stage == 1 else 1024
    a = torch.empty(a_rows, 128, dtype=torch.bfloat16, device=device)
    b = torch.empty(expert_chunk_size, 128, 128, dtype=torch.bfloat16, device=device)
    c = torch.empty(
        128,
        top_k,
        64 if gemm_stage == 1 else 128,
        dtype=torch.bfloat16,
        device=device,
    )
    topk_weights = (
        torch.zeros(128, top_k, dtype=torch.float32, device=device)
        if has_topk_weights
        else None
    )
    sorted_token_ids = torch.full((128,), 1024, dtype=torch.int32, device=device)
    flag_gems.zero_(sorted_token_ids[:1])
    expert_ids = torch.zeros(1, dtype=torch.int32, device=device)
    num_tokens_post_padded = torch.full((1,), 128, dtype=torch.int32, device=device)
    common = (
        num_tokens_post_padded,
        128,
        128,
        em,
        1024,
        a.stride(0),
        b.stride(0),
        b.stride(1),
        c.stride(1),
        0,
        expert_chunk_size,
    )
    options = dict(
        GROUP_SIZE_M=group_m,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        FILTER_EXPERTS=True,
        num_warps=num_warps,
        num_stages=num_stages,
        pipeline=pipeline,
    )
    if gemm_stage == 1:
        _tuned_gemm1()[(1,)](
            a,
            b,
            c,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            *common,
            BLOCK_M=block_m,
            BLOCK_K=128,
            top_k=top_k,
            **options,
        )
    else:
        _tuned_gemm2()[(1,)](
            a,
            b,
            c,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            *common,
            **options,
        )


def launch_metax_tle_gemm1(
    a,
    b,
    c,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    top_k,
    group_m,
    block_m=128,
    block_k=128,
    num_warps=4,
    num_stages=4,
    pipeline="cpasync",
    layout_tune=True,
    expert_chunk_size=None,
):
    grid = (
        triton.cdiv(sorted_token_ids.numel(), block_m)
        * triton.cdiv(b.size(1) // 2, 64),
    )
    kernel = _tuned_gemm1() if layout_tune else _metax_tle_gemm1
    if expert_chunk_size is not None and layout_tune:
        _prewarm_large_tensor_layout(
            1,
            block_m,
            group_m,
            mul_routed_weight,
            c.size(1),
            num_warps,
            num_stages,
            pipeline,
            expert_chunk_size,
            sorted_token_ids.numel(),
            topk_weights is not None,
        )
    chunks = (
        ((0, b.size(0)),)
        if expert_chunk_size is None
        else tuple(
            (begin, min(begin + expert_chunk_size, b.size(0)))
            for begin in range(0, b.size(0), expert_chunk_size)
        )
    )
    for expert_begin, expert_end in chunks:
        b_chunk = b if expert_chunk_size is None else b[expert_begin:expert_end]
        kernel[grid](
            a,
            b_chunk,
            c,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            b.size(1),
            b.size(2),
            sorted_token_ids.numel(),
            a.size(0) * top_k,
            a.stride(0),
            b.stride(0),
            b.stride(1),
            c.stride(1),
            expert_begin,
            expert_end,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            GROUP_SIZE_M=group_m,
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            top_k=top_k,
            FILTER_EXPERTS=expert_chunk_size is not None,
            num_warps=num_warps,
            num_stages=num_stages,
            pipeline=pipeline,
        )


@triton.jit
def _metax_pair_fused_moe_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bbe,
    stride_bbn,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SWAP_AB: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    PAIR_GATE_UP_DOT: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr = False,
    INT8_ACCUMULATOR: tl.constexpr = False,
):
    """MC550 GEMM1 kernel for paired gate/up projection."""
    pid = tl.program_id(axis=0)
    N_out = N // 2
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N_out, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    if not naive_block_assignment:
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    else:
        offs_token = tl.where(offs == 0, pid_m, num_valid_tokens)
    offs_token = offs_token.to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    if off_experts == -1:
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N_out,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_pair = tl.arange(0, BLOCK_SIZE_N * 2).to(tl.int64)
    offs_pair_bn = tl.where(
        offs_pair < BLOCK_SIZE_N,
        pid_n * BLOCK_SIZE_N + offs_pair,
        N_out + pid_n * BLOCK_SIZE_N + offs_pair - BLOCK_SIZE_N,
    )
    a_ptrs = (
        a_ptr + (offs_token[:, None] // top_k * stride_am) + offs_k[None, :] * stride_ak
    )
    b_pair_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_k[:, None] * stride_bk
        + offs_pair_bn[None, :] * stride_bn
    )
    pair_acc = tl.zeros(
        (BLOCK_SIZE_M, BLOCK_SIZE_N * 2),
        dtype=tl.int32 if INT8_ACCUMULATOR else tl.float32,
    )
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), warp_specialize=WARP_SPECIALIZE):
        if K_DIVISIBLE_BY_BLOCK_K:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            if N_DIVISIBLE_BY_BLOCK_N:
                b_pair = tl.load(b_pair_ptrs)
            else:
                b_pair = tl.load(
                    b_pair_ptrs,
                    mask=offs_pair_bn[None, :] < N,
                    other=0.0,
                )
        else:
            k_remaining = K - k * BLOCK_SIZE_K
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                other=0.0,
            )
            b_pair = tl.load(
                b_pair_ptrs,
                mask=(offs_k[:, None] < k_remaining) & (offs_pair_bn[None, :] < N),
                other=0.0,
            )
        pair_acc += tl.dot(a, b_pair)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_pair_ptrs += BLOCK_SIZE_K * stride_bk

    if use_int8_w8a8:
        a_scale = tl.load(
            a_scale_ptr + (offs_token // top_k) * stride_asm,
            mask=token_mask,
            other=0.0,
        )
        b_scale_pair = tl.load(
            b_scale_ptr + off_experts * stride_bse + offs_pair_bn * stride_bsn,
            mask=offs_pair_bn < N,
            other=0.0,
        )
        pair_acc = pair_acc * a_scale[:, None] * b_scale_pair[None, :]

    if HAS_BIAS:
        pair_bias_ptrs = (
            b_bias_ptr + off_experts * stride_bbe + offs_pair_bn * stride_bbn
        )
        pair_bias = tl.load(pair_bias_ptrs, mask=offs_pair_bn < N, other=0.0)
        pair_acc += pair_bias[None, :]

    # FlagTree Triton requires permutation dimensions as positional arguments.
    gate_up = tl.trans(
        tl.reshape(pair_acc, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N)),
        0,
        2,
        1,
    )
    gate_acc, up_acc = tl.split(gate_up)
    gate_sig = tl.sigmoid(gate_acc)
    accumulator = (
        gate_acc.to(compute_type) * gate_sig.to(compute_type) * up_acc.to(compute_type)
    )

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(
            topk_weights_ptr + offs_token,
            mask=token_mask,
            other=0,
        )
        accumulator *= moe_weight[:, None]
    accumulator = accumulator.to(compute_type)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None]
    if not N_DIVISIBLE_BY_BLOCK_N:
        c_mask = c_mask & (offs_cn[None, :] < N_out)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def _is_qwen_tp2_moe_shape(
    E: int,
    N: int,
    K: int,
    topk: int,
    dtype: str | None,
    gemm_stage: str,
) -> bool:
    if dtype not in _PLAIN_HALF_CONFIG_DTYPES:
        return False
    if E == 256 and topk == 8:
        if gemm_stage == "gemm1":
            return (N, K) == (512, 2048)
        return (N, K) == (2048, 256)
    return False


def _qwen_tp2_config(
    M: int,
    gemm_stage: str,
    enable_gemm_fast_path: bool = False,
) -> dict[str, Any]:
    """MC550 autotuned configs for Qwen3.6 MoE at TP2 (per-rank intermediate 256).

    Separate from _is_qwen_moe_shape because the shared body's M-keyed overrides
    (num_warps=4 at M=4096/8192/16384) are a large regression on these shapes.
    """
    is_gemm1 = gemm_stage == "gemm1"

    if M <= 8:
        block_m, block_n, block_k = (16, 64, 128) if is_gemm1 else (16, 64, 64)
        group_m, num_warps, num_stages = (1, 4, 4) if is_gemm1 else (1, 4, 3)
    elif M <= 384:
        block_m, block_n, block_k = 16, 64, 64
        group_m, num_warps, num_stages = 1, 4, 3
    elif M <= 896:
        # Ported from the vendor's own E=256,N=256 MXC550 table.
        block_m, block_n, block_k = 32, 64, 64
        group_m, num_warps, num_stages = (1, 8, 4) if is_gemm1 else (32, 4, 4)
    elif M <= 1152:
        block_m, block_n, block_k = (64, 64, 64) if is_gemm1 else (64, 64, 32)
        group_m, num_warps, num_stages = (1, 8, 3) if is_gemm1 else (1, 4, 2)
    elif M <= 1664:
        block_m, block_n, block_k = (64, 128, 64) if is_gemm1 else (64, 128, 32)
        group_m, num_warps, num_stages = 1, 8, 3
    elif M <= 4096:
        block_m, block_n, block_k = 128, 128, 64
        group_m, num_warps, num_stages = (1, 8, 4) if is_gemm1 else (2, 4, 1)
    elif M <= 8192:
        block_m, block_n, block_k = 128, 128, 64
        group_m, num_warps, num_stages = (1, 8, 4) if is_gemm1 else (8, 4, 1)
    else:
        block_m, block_n, block_k = 128, 128, 64
        group_m, num_warps, num_stages = (1, 8, 4) if is_gemm1 else (4, 8, 1)

    config = {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": group_m,
        "num_warps": num_warps,
        "num_stages": num_stages,
    }

    # MC550 FlagTree pipeline selections retained from real-shape tuning.
    if M > 384 and M <= 896:
        config["pipeline"] = "basic" if is_gemm1 else "cpasync"
    if 1152 < M <= 1664 and not is_gemm1:
        config["pipeline"] = "basic"
        config["pipeline_load_num"] = 1
    if 2048 < M <= 4096 and not is_gemm1:
        config["pipeline"] = "basic"
        config["pipeline_load_num"] = -1
    if M > 8192:
        config["pipeline"] = "basic"
        config["pipeline_load_num"] = -1 if is_gemm1 else 1

    if 8 < M <= 384 and not is_gemm1:
        config["SWAP_AB"] = True

    # Unfuse the activation at large M to buy BLOCK_SIZE_K=128: pairing the
    # gate/up tiles caps BK at 64, which costs more than a standalone activation.
    # BLOCK_SIZE_M must stay at the plain config's -- that also sets the M floor.
    if is_gemm1 and enable_gemm_fast_path and M >= 2048:
        config.update(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 4,
                "pipeline": "cpasync",
                "UNFUSE_SILU": True,
            }
        )
        config.pop("pipeline_load_num", None)

    return config


def _is_qwen_moe_shape(
    E: int,
    N: int,
    K: int,
    topk: int,
    dtype: str | None,
    gemm_stage: str,
) -> bool:
    if dtype not in _PLAIN_HALF_CONFIG_DTYPES:
        return False
    if E == 512 and topk == 10:
        return (N, K) == ((2048, 4096) if gemm_stage == "gemm1" else (4096, 1024))
    if E == 256 and topk == 8:
        if gemm_stage == "gemm1":
            return (N, K) in ((1024, 2048), (256, 2048))
        return (N, K) in ((2048, 512), (2048, 128))
    return False


def _is_qwenvl_tp2_moe_shape(
    E: int,
    N: int,
    K: int,
    topk: int,
    dtype: str | None,
    gemm_stage: str,
    block_shape: list[int] | None = None,
    use_int8_w8a8: bool = False,
) -> bool:
    return (
        dtype in _PLAIN_HALF_CONFIG_DTYPES
        and E == 128
        and topk == 8
        and (gemm_stage, N, K) in (("gemm1", 768, 2048), ("gemm2", 2048, 384))
        and block_shape is None
        and not use_int8_w8a8
        and _get_device_name() == "MetaX_C550"
        and not bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0")))
    )


def _qwenvl_tp2_config(M: int, gemm_stage: str) -> dict[str, Any]:
    """Retained C550 TP2 configs for the matching Qwen-VL E128 geometry."""
    # Both stages share one token alignment and must use the same block M.
    if M <= 7:
        block_m, block_n, block_k = 16, 128, 64
        group_m, num_warps, num_stages = 1, 4, 1
    elif M <= 64:
        block_m, block_n, block_k = 16, 64, 128
        group_m, num_warps = 1, 4
        num_stages = 3 if gemm_stage == "gemm1" else 1
    elif M <= 544:
        block_m, block_n, block_k = 16, 128, 32
        group_m, num_warps, num_stages = 4, 2, 3
    else:
        block_m, block_n, block_k = 128, 128, 64
        group_m, num_warps, num_stages = 1, 4, 1
        if gemm_stage == "gemm1":
            if 4096 <= M <= 8192:
                num_warps = 8
            elif M >= 8193:
                group_m = 8
        elif M >= 4209:
            group_m = 8
    # Preserve nearest-M selection, including ties at 544 and 4208.
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": group_m,
        "num_warps": num_warps,
        "num_stages": num_stages,
    }


def _apply_metax_measured_config(
    config: dict[str, Any],
    M: int,
    E: int,
    N: int,
    K: int,
    topk: int,
    dtype: str | None,
    gemm_stage: str,
    w1_shape: tuple[int, ...] | None,
    w2_shape: tuple[int, ...] | None,
) -> dict[str, Any]:
    # A single (N, K) is ambiguous: (2048, 512) can be a gate/up
    # projection or the measured Qwen down projection. Match both slabs.
    if not w1_shape or not w2_shape or gemm_stage not in ("gemm1", "gemm2"):
        return config
    if gemm_stage == "gemm1":
        hidden, intermediate = K, N // 2
    else:
        hidden, intermediate = N, K
    if (
        tuple(w1_shape) != (E, 2 * intermediate, hidden)
        or tuple(w2_shape) != (E, hidden, intermediate)
        or (E, topk, hidden, intermediate)
        not in (
            (8, 2, 4096, 14336),
            (256, 8, 7168, 2048),
            (256, 8, 2048, 128),
            (256, 8, 2048, 512),
            (256, 8, 4096, 4096),
        )
    ):
        return config
    # Pure-Triton stage configs measured on MC550 in November 2026.
    selection = None
    if dtype == "bf16":
        if E == 8 and topk == 2 and (N, K) in ((28672, 4096), (4096, 14336)):
            if M == 1:
                selection = (16, 64, 128, 4, 1)
            elif 2 <= M <= 16:
                selection = (16, 64, 64, 4, 1)
            elif 64 <= M <= 128:
                selection = (64, 64, 64, 4, 2)
            elif 256 <= M < 512:
                selection = (128, 128, 64, 8, 2)
            elif M == 512:
                if (N, K) == (28672, 4096):
                    selection = (64, 64, 64, 4, 2)
                else:
                    selection = (64, 128, 64, 8, 2)
        elif E == 256 and topk == 8:
            if (N, K) in ((4096, 7168), (7168, 2048)):
                if M == 1 or 16 <= M <= 64:
                    selection = (16, 64, 64, 4, 1)
                elif M == 4 or M == 256:
                    selection = (32, 64, 64, 4, 1)
            elif (N, K) in (
                (256, 2048),
                (2048, 128),
                (1024, 2048),
                (2048, 512),
            ):
                if 1025 <= M <= 2048:
                    selection = (64, 64, 64, 4, 2)
                elif (N, K) in ((256, 2048), (2048, 128)):
                    if M in (4108, 4435):
                        if (N, K) == (256, 2048):
                            selection = (128, 64, 64, 4, 2)
                        else:
                            selection = (128, 128, 64, 8, 1)
                    elif 4097 <= M <= 8191:
                        selection = (64, 64, 64, 4, 2)
            elif (N, K) in ((8192, 4096), (4096, 4096)):
                if M == 1:
                    selection = (32, 64, 64, 4, 1)
                elif M == 8192:
                    selection = (128, 128, 64, 8, 2)

    if selection is not None:
        block_m, block_n, block_k, num_warps, num_stages = selection
        config.update(
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            GROUP_SIZE_M=1,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        if (
            dtype == "bf16"
            and E == 256
            and topk == 8
            and (N, K) == (2048, 128)
            and M in (4108, 4435)
        ):
            config["pipeline"] = "basic"
            config["pipeline_load_num"] = 1
    if dtype == "bf16" and E == 256 and topk == 8:
        if M == 1036 and (N, K) == (2048, 512):
            config["SWAP_AB"] = True
        elif M in (4108, 4435) and (N, K) == (1024, 2048):
            config.update(
                BLOCK_SIZE_M=128,
                BLOCK_SIZE_N=128,
                BLOCK_SIZE_K=64,
                GROUP_SIZE_M=1,
                num_warps=8,
                num_stages=2,
                PAIR_GATE_UP_DOT=False,
            )
        elif M in (4108, 4435) and (N, K) == (2048, 512):
            config.update(
                BLOCK_SIZE_M=128,
                BLOCK_SIZE_N=128,
                BLOCK_SIZE_K=64,
                GROUP_SIZE_M=1,
                num_warps=4,
                num_stages=2,
            )
    if (
        dtype == "bf16"
        and E == 256
        and topk == 8
        and M in (1036, 4108, 4435, 13422, 16384)
        and (
            (N, K) in ((256, 2048), (2048, 128))
            or ((N, K) == (2048, 512) and M == 1036)
        )
        and _metax_layout_tune_available()
    ):
        config["LAYOUT_TUNE"] = True
        if (N, K) == (2048, 128):
            config["SWAP_AB"] = True
    if (
        dtype == "bf16"
        and E == 256
        and topk == 8
        and M in (1036, 4108, 4435, 13422, 16384)
        and (N, K) in ((256, 2048), (2048, 128), (1024, 2048), (2048, 512))
    ):
        if fused_moe_tle_available():
            if (N, K) in ((256, 2048), (1024, 2048)):
                config.update(
                    BLOCK_SIZE_M=(64 if M == 1036 and (N, K) == (256, 2048) else 128),
                    BLOCK_SIZE_N=64,
                    BLOCK_SIZE_K=128,
                    GROUP_SIZE_M=1,
                    num_warps=4,
                    num_stages=4,
                    pipeline="cpasync",
                    PAIR_GATE_UP_DOT=True,
                    METAX_TLE_GEMM1=True,
                )
            if (N, K) == (2048, 512):
                config["BLOCK_SIZE_M"] = 128
                config["METAX_TLE_GEMM2"] = True
            if (N, K) == (256, 2048) and M == 13422:
                config["GROUP_SIZE_M"] = 8
            elif (N, K) == (2048, 128) and M in (13422, 16384):
                config["GROUP_SIZE_M"] = 4
    if dtype == "bf16" and E == 8 and topk == 2:
        is_mixtral_gemm1 = (N, K) == (28672, 4096) and M in (64, 128, 256, 512)
        is_mixtral_gemm2 = (N, K) == (4096, 14336) and M in (4, 64, 128, 256, 512)
        if is_mixtral_gemm1 or is_mixtral_gemm2:
            if fused_moe_tle_available():
                config.update(
                    BLOCK_SIZE_M=128,
                    BLOCK_SIZE_N=64,
                    BLOCK_SIZE_K=128,
                    GROUP_SIZE_M=1,
                    num_warps=4,
                    num_stages=4,
                    pipeline="cpasync",
                )
                if is_mixtral_gemm1:
                    config["PAIR_GATE_UP_DOT"] = True
                    config["METAX_TLE_GEMM1"] = True
                else:
                    config["METAX_TLE_GEMM2"] = True
    if (
        dtype == "bf16"
        and E == 256
        and topk == 8
        and M == 8192
        and (N, K) in ((8192, 4096), (4096, 4096))
    ):
        if fused_moe_tle_available():
            config.update(
                BLOCK_SIZE_M=128,
                BLOCK_SIZE_N=64,
                BLOCK_SIZE_K=128,
                GROUP_SIZE_M=1,
                num_warps=4,
                num_stages=4,
                pipeline="cpasync",
            )
            if (N, K) == (8192, 4096):
                config["PAIR_GATE_UP_DOT"] = True
                config["METAX_TLE_GEMM1"] = True
                config["METAX_EXPERT_CHUNK_SIZE"] = 64
            else:
                config["METAX_TLE_GEMM2"] = True
                config["METAX_EXPERT_CHUNK_SIZE"] = 128
    return config


def get_default_config(
    M: int,
    E: int,
    N: int,
    K: int,
    topk: int,
    dtype: str | None,
    block_shape: list[int] | None = None,
    gemm_stage: str = "gemm1",
    enable_gemm_fast_path: bool = False,
    use_int8_w8a8: bool = False,
    w1_shape: tuple[int, ...] | None = None,
    w2_shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    if _is_qwenvl_tp2_moe_shape(
        E,
        N,
        K,
        topk,
        dtype,
        gemm_stage,
        block_shape=block_shape,
        use_int8_w8a8=use_int8_w8a8,
    ):
        return _qwenvl_tp2_config(M, gemm_stage)

    if _is_qwen_tp2_moe_shape(E, N, K, topk, dtype, gemm_stage):
        return _qwen_tp2_config(M, gemm_stage, enable_gemm_fast_path)

    if not _is_qwen_moe_shape(E, N, K, topk, dtype, gemm_stage):
        config = _generic_get_default_config(
            M,
            E,
            N,
            K,
            topk,
            dtype,
            block_shape,
            gemm_stage,
            enable_gemm_fast_path,
        )
        return _apply_metax_measured_config(
            config, M, E, N, K, topk, dtype, gemm_stage, w1_shape, w2_shape
        )

    if M <= 1024:
        block_m, block_n, block_k = 16, 128, 64
        group_m, num_warps, num_stages = 1, 4, 2
    elif M <= 2048:
        block_m, block_n, block_k = 64, 128, 64
        group_m, num_warps, num_stages = 1, 8, 2
    elif M <= 4096:
        block_m, block_n, block_k = 64, 256, 32
        group_m, num_warps, num_stages = 1, 8, 2
    else:
        block_m, block_k = 128, 32
        block_n = 256 if gemm_stage == "gemm2" else 128
        group_m, num_warps = (1, 8) if M <= 16384 else (8, 8)
        num_stages = 2 if gemm_stage == "gemm2" else 3

    if gemm_stage == "gemm1" and (E, N, K, topk) == (256, 256, 2048, 8):
        block_n = min(block_n, 128)

    config = {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": group_m,
        "num_warps": num_warps,
        "num_stages": num_stages,
    }
    # PAIR ranges retained from the measured MC550 configuration snapshot.
    if gemm_stage == "gemm1" and (
        (E == 512 and topk == 10 and M >= 8192)
        or (E, N, K, topk, M) == (256, 256, 2048, 8, 4096)
    ):
        config["PAIR_GATE_UP_DOT"] = True

    shape = (E, N, K, topk)
    if gemm_stage == "gemm1" and M <= 8 and shape == (512, 2048, 4096, 10):
        config["SWAP_AB"] = True
    elif gemm_stage == "gemm2" and M <= 1024:
        config["SWAP_AB"] = True

    if E == 512:
        if M in (8192, 16384):
            config["BLOCK_SIZE_K"] = 16
        elif M == 32768 and gemm_stage == "gemm1":
            config["num_stages"] = 2
    elif M == 4096:
        config["num_warps"] = 4
    elif M in (8192, 16384):
        config["num_warps"] = 4
        config["num_stages"] = 2
    elif M == 32768:
        if (N, K) in ((256, 2048), (2048, 128)):
            config["BLOCK_SIZE_K"] = 16
        else:
            config["num_warps"] = 4
            config["num_stages"] = 2

    if 4096 <= M < 8192:
        if shape == (256, 1024, 2048, 8) and gemm_stage == "gemm1":
            config.update(
                BLOCK_SIZE_M=64, BLOCK_SIZE_N=256, BLOCK_SIZE_K=32, num_stages=2
            )
        elif shape == (256, 2048, 512, 8) and gemm_stage == "gemm2":
            config.update(
                BLOCK_SIZE_M=64, BLOCK_SIZE_N=256, BLOCK_SIZE_K=32, num_stages=2
            )
    if M >= 8192 and E == 256 and topk == 8:
        if (gemm_stage, N, K) in (
            ("gemm1", 1024, 2048),
            ("gemm2", 2048, 512),
            ("gemm1", 256, 2048),
            ("gemm2", 2048, 128),
        ):
            config.update(
                {
                    "BLOCK_SIZE_M": 128,
                    "BLOCK_SIZE_N": 128,
                    "BLOCK_SIZE_K": 64,
                    "GROUP_SIZE_M": 1,
                    "SPLIT_K": 1,
                    "num_warps": 8,
                    "num_stages": 2,
                    "PAIR_GATE_UP_DOT": False,
                }
            )

    # A 4-stage GEMM1 pipeline is faster for the Qwen I=512 prefill
    # geometry at large M; the I=128 variant regresses.
    if (
        M >= 8192
        and E == 256
        and topk == 8
        and gemm_stage == "gemm1"
        and (N, K) == (1024, 2048)
    ):
        config["num_stages"] = 4

    # MC550 FlagTree pipeline selections retained from real-shape tuning.
    if (
        M >= 8192
        and E == 256
        and topk == 8
        and gemm_stage == "gemm2"
        and (N, K) == (2048, 512)
    ):
        config.update(
            {
                "pipeline": "basic",
                "num_stages": 1,
                "pipeline_load_num": -1,
            }
        )
    if (
        M >= 8192
        and E == 256
        and topk == 8
        and gemm_stage == "gemm1"
        and (N, K) == (256, 2048)
    ):
        config.update(
            {
                "pipeline": "basic",
                "num_stages": 3,
                "pipeline_load_num": -1,
            }
        )
    if (
        M >= 8192
        and E == 256
        and topk == 8
        and gemm_stage == "gemm2"
        and (N, K) == (2048, 128)
    ):
        config.update(
            {
                "pipeline": "basic",
                "num_stages": 1,
                "pipeline_load_num": 1,
            }
        )

    # MC550 autotuned range: four_k_i128/pair_bm64_bn64.
    if 4097 <= M <= 8191 and E == 256 and topk == 8:
        if gemm_stage == "gemm1" and (N, K) == (256, 2048):
            config["BLOCK_SIZE_M"] = 64
            config["BLOCK_SIZE_N"] = 64
            config["BLOCK_SIZE_K"] = 32
            config["GROUP_SIZE_M"] = 1
            config["num_warps"] = 8
            config["num_stages"] = 2
            config["PAIR_GATE_UP_DOT"] = True
        elif gemm_stage == "gemm2" and (N, K) == (2048, 128):
            config["BLOCK_SIZE_M"] = 64
            config["BLOCK_SIZE_N"] = 128
            config["BLOCK_SIZE_K"] = 32
            config["GROUP_SIZE_M"] = 1
            config["num_warps"] = 8
            config["num_stages"] = 2
            config.pop("SWAP_AB", None)

    # MC550 autotuned range: four_k_i512/no_pair_bm64_bk64.
    if 4097 <= M <= 8191 and E == 256 and topk == 8:
        if gemm_stage == "gemm1" and (N, K) == (1024, 2048):
            config["BLOCK_SIZE_M"] = 64
            config["BLOCK_SIZE_N"] = 128
            config["BLOCK_SIZE_K"] = 64
            config["GROUP_SIZE_M"] = 1
            config["num_warps"] = 8
            config["num_stages"] = 2
            config.pop("PAIR_GATE_UP_DOT", None)
        elif gemm_stage == "gemm2" and (N, K) == (2048, 512):
            config["BLOCK_SIZE_M"] = 64
            config["BLOCK_SIZE_N"] = 256
            config["BLOCK_SIZE_K"] = 32
            config["GROUP_SIZE_M"] = 1
            config["num_warps"] = 8
            config["num_stages"] = 2
            config.pop("SWAP_AB", None)

    # MC550 autotuned range: small_i512/bm32_bn128_bk64.
    if 448 <= M <= 1024 and E == 256 and topk == 8:
        if gemm_stage == "gemm1" and (N, K) == (1024, 2048):
            config["BLOCK_SIZE_M"] = 32
            config["BLOCK_SIZE_N"] = 128
            config["BLOCK_SIZE_K"] = 64
            config["GROUP_SIZE_M"] = 1
            config["num_warps"] = 4
            config["num_stages"] = 2
            config.pop("PAIR_GATE_UP_DOT", None)
        elif gemm_stage == "gemm2" and (N, K) == (2048, 512):
            config["BLOCK_SIZE_M"] = 32
            config["BLOCK_SIZE_N"] = 128
            config["BLOCK_SIZE_K"] = 64
            config["GROUP_SIZE_M"] = 1
            config["num_warps"] = 4
            config["num_stages"] = 2
            config["SWAP_AB"] = True

    return _apply_metax_measured_config(
        config, M, E, N, K, topk, dtype, gemm_stage, w1_shape, w2_shape
    )


def _is_qwen_plain_half_shape(hidden_states, w1, w2, topk_ids) -> bool:
    if str(hidden_states.dtype) not in ("torch.float16", "torch.bfloat16"):
        return False
    if topk_ids.ndim != 2:
        return False
    return (tuple(w1.shape), tuple(w2.shape), topk_ids.size(1)) in (
        ((512, 2048, 4096), (512, 4096, 1024), 10),
        ((256, 1024, 2048), (256, 2048, 512), 8),
        ((256, 256, 2048), (256, 2048, 128), 8),
        # Qwen3.6 MoE at TP2 (local intermediate 256).
        ((256, 512, 2048), (256, 2048, 256), 8),
    )


def _should_defer_router_weight(
    w1, num_tokens, apply_router_weight_on_input, is_qwen_half
) -> bool:
    """Select when router weighting is deferred from GEMM2 to moe_sum."""
    if not is_qwen_half or apply_router_weight_on_input or w1.dtype == torch.float16:
        return False
    w1_shape = tuple(w1.shape)
    if w1_shape == (512, 2048, 4096):
        return 16 <= num_tokens <= 4096
    if w1_shape == (256, 1024, 2048):
        return num_tokens >= 8
    return num_tokens >= 8


# OCP MX quantization helpers (requires amd-quark)

OCP_MX_BLOCK_SIZE = 32
# H100/Qwen-style MoE tuning threshold. GEMM tile changes become reliably
# positive from 4096 tokens.
MOE_GEMM_TUNING_MIN_TOKENS = 4096
_HALF_GEMM_TILE_M = 128
_HALF_GEMM_TILE_K = 64
_HALF_GEMM2_TILE_N = 256
_PLAIN_HALF_CONFIG_DTYPES = ("fp16", "bf16")


@functools.lru_cache(maxsize=1)
def get_embedded_moe_configs():
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "utils", "configs", "fused_moe_config.yaml"
    )
    if not os.path.exists(config_path):
        return {}, {}
    with open(config_path, "r") as f:
        # JSON keys are strings, values are dicts where keys are M and values are configs
        data = yaml.safe_load(f)

        fallback = data.get("_FALLBACK", {})

        # We need to convert the innermost keys (which are stringified integers for M) back to integers.
        # Ensure we map the lists back to config dicts.
        keys_order = [
            "BLOCK_SIZE_M",
            "BLOCK_SIZE_N",
            "BLOCK_SIZE_K",
            "GROUP_SIZE_M",
            "num_warps",
            "num_stages",
        ]
        parsed_data = {}
        for dev, configs in data.items():
            if dev == "_FALLBACK":
                continue
            parsed_data[dev] = {}
            for k, m_dict in configs.items():
                parsed_dict = {}
                for m, v in m_dict.items():
                    if isinstance(v, list):
                        parsed_dict[int(m)] = dict(zip(keys_order, v))
                    else:
                        parsed_dict[int(m)] = v
                parsed_data[dev][k] = parsed_dict

        return parsed_data, fallback


def dequant_mxfp4(
    x: torch.Tensor,
    scale: torch.Tensor,
    float_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize MXFP4 tensor via quark.torch.kernel.mx.dq_mxfp4."""
    try:
        from quark.torch.kernel import mx
    except ImportError as err:
        raise ImportError("amd-quark is required for MX-FP4") from err

    return mx.dq_mxfp4(x, scale, float_dtype)


def dequant_mxfp6(
    x: torch.Tensor,
    scale: torch.Tensor,
    float_dtype: torch.dtype,
    quant_dtype: str,
) -> torch.Tensor:
    """Dequantize MXFP6 tensor via quark hw_emulation."""
    try:
        from quark.torch.kernel.hw_emulation.hw_emulation_interface import (
            dequantize_fp4_fp6_per_group,
        )
        from quark.torch.utils.pack import create_pack_method
    except ImportError as err:
        raise ImportError("amd-quark is required for MX-FP6") from err

    pack_method = create_pack_method(None, dtype=quant_dtype)
    unpacked_x = pack_method.unpack(x, reorder=False)

    scale = 2 ** (scale.view(torch.uint8).to(torch.int16) - 127).to(float_dtype)

    return dequantize_fp4_fp6_per_group(
        unpacked_x,
        scale,
        axis=-1,
        group_size=OCP_MX_BLOCK_SIZE,
        quant_dtype=quant_dtype,
    ).to(float_dtype)


# Activation quantization helpers


@functools.lru_cache(maxsize=8)
def _get_shared_memory_limit(device_index: int) -> int:
    """Cache the actual per-block shared-memory limit for each MetaX device."""
    return torch_device_fn.get_device_properties(device_index).shared_memory_per_block


@functools.lru_cache(maxsize=1)
def _get_device_name() -> str:
    """Return the normalised device name (spaces replaced by underscores).

    Matches the naming convention used by vLLM for its per-device config files.
    H800 falls back to H100_80GB_HBM3 (same SM 9.0 architecture).
    """
    try:
        name = torch_device_fn.get_device_name().replace(" ", "_")
    except AttributeError:
        name = device.name
    # Normalise the H200 product family to a single key, following vLLM.
    if "H200" in name.split("_"):
        name = "NVIDIA_H200"
    # H800 has the same SM 9.0 as H100; use H100 configs as fallback.
    embedded_configs, fallback_mapping = get_embedded_moe_configs()
    if name in embedded_configs:
        return name
    # Fallback mapping for devices whose tuning profiles are equivalent.
    fallback = fallback_mapping.get(name)
    if fallback and fallback in embedded_configs:
        logger.info("Device %s not in config table, falling back to %s", name, fallback)
        return fallback
    return name


@functools.lru_cache(maxsize=1)
def _is_h20() -> bool:
    """Whether the current device is an NVIDIA H20 (gates the FP8 MoE swap_ab default)."""
    return "H20" in _get_device_name().split("_")


def get_moe_configs(
    E: int,
    N: int,
    dtype: str | None,
    block_n: int | None = None,
    block_k: int | None = None,
) -> dict[int, Any] | None:
    """
    Return optimized configurations for the fused MoE kernel.

    Looks up pre-tuned configs from the embedded table (ported from vLLM)
    for the current GPU device. Returns None if no matching config is found.
    """
    device_name = _get_device_name()
    embedded_configs, _ = get_embedded_moe_configs()
    device_table = embedded_configs.get(device_name)
    if device_table is None:
        logger.debug(
            "No embedded MoE configs for device %s. Will use default config.",
            device_name,
        )
        return None

    _block_n = block_n if block_n else 0
    _block_k = block_k if block_k else 0
    key = f"{E},{N},{dtype},{_block_n},{_block_k}"
    configs = device_table.get(key)
    if configs is not None:
        logger.debug(
            "Using embedded MoE config for device=%s, key=%s", device_name, key
        )
        return configs
    logger.debug(
        "No embedded MoE config for device=%s, key=%s. Will use default config.",
        device_name,
        key,
    )
    return None


def try_get_optimal_moe_config(
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
    E: int,
    block_shape: list[int] | None = None,
    gemm_stage: str = "gemm1",
    enable_gemm_fast_path: bool = False,
    return_is_embedded: bool = False,
    use_int8_w8a8: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], bool]:
    if gemm_stage not in ("gemm1", "gemm2"):
        raise ValueError(f"Unsupported MoE GEMM stage: {gemm_stage}")
    _, _, config_n = w2_shape
    if dtype == "int4_w4a16":
        config_n = config_n * 2
    block_n = block_shape[0] if block_shape else 0
    block_k = block_shape[1] if block_shape else 0
    configs = get_moe_configs(E, config_n, dtype, block_n, block_k)
    if configs:
        config = configs[min(configs.keys(), key=lambda x: abs(x - M))].copy()
        is_embedded = True
    else:
        if gemm_stage == "gemm1":
            _, N, K = w1_shape
        else:
            _, N, K = w2_shape
        config = get_default_config(
            M,
            E,
            N,
            K,
            top_k,
            dtype,
            block_shape,
            gemm_stage=gemm_stage,
            enable_gemm_fast_path=enable_gemm_fast_path,
            use_int8_w8a8=use_int8_w8a8,
            w1_shape=w1_shape,
            w2_shape=w2_shape,
        )
        is_embedded = False
    if return_is_embedded:
        return config, is_embedded
    return config


_METAX_INT8_CONFIGS = {
    (1036, 256, 256, 2048, 8, "gemm1"): (128, 128, 4, 4, 4, "cpasync", False),
    (1036, 256, 2048, 128, 8, "gemm2"): (128, 64, 4, 4, 4, "cpasync", False),
    (4108, 256, 256, 2048, 8, "gemm1"): (128, 256, 4, 4, 4, "cpasync", False),
    (4108, 256, 2048, 128, 8, "gemm2"): (128, 64, 4, 4, 4, "cpasync", False),
    (4435, 256, 256, 2048, 8, "gemm1"): (128, 128, 1, 4, 4, "cpasync", False),
    (4435, 256, 2048, 128, 8, "gemm2"): (128, 64, 4, 4, 4, "cpasync", False),
    (13422, 256, 256, 2048, 8, "gemm1"): (128, 128, 1, 4, 4, "cpasync", False),
    (13422, 256, 2048, 128, 8, "gemm2"): (128, 64, 4, 4, 4, "cpasync", False),
    (16384, 256, 256, 2048, 8, "gemm1"): (128, 256, 4, 4, 4, "cpasync", False),
    (16384, 256, 2048, 128, 8, "gemm2"): (128, 64, 8, 4, 4, "cpasync", False),
    (1036, 256, 1024, 2048, 8, "gemm1"): (128, 128, 1, 4, 4, "cpasync", False),
    (1036, 256, 2048, 512, 8, "gemm2"): (128, 128, 4, 4, 4, "cpasync", False),
    (4108, 256, 1024, 2048, 8, "gemm1"): (128, 256, 4, 4, 4, "cpasync", False),
    (4108, 256, 2048, 512, 8, "gemm2"): (128, 128, 4, 4, 4, "cpasync", False),
    (4435, 256, 1024, 2048, 8, "gemm1"): (128, 256, 4, 4, 4, "cpasync", False),
    (4435, 256, 2048, 512, 8, "gemm2"): (128, 128, 4, 4, 4, "cpasync", False),
    (13422, 256, 1024, 2048, 8, "gemm1"): (128, 256, 4, 4, 4, "cpasync", False),
    (13422, 256, 2048, 512, 8, "gemm2"): (128, 128, 4, 4, 4, "cpasync", False),
    (16384, 256, 1024, 2048, 8, "gemm1"): (128, 256, 4, 4, 4, "cpasync", False),
    (16384, 256, 2048, 512, 8, "gemm2"): (128, 128, 4, 4, 4, "cpasync", False),
    (4, 8, 28672, 4096, 2, "gemm1"): (64, 128, 1, 4, 4, "cpasync", False),
    (4, 8, 4096, 14336, 2, "gemm2"): (64, 128, 1, 4, 4, "cpasync", False),
    (16, 8, 28672, 4096, 2, "gemm1"): (64, 128, 1, 4, 4, "cpasync", False),
    (16, 8, 4096, 14336, 2, "gemm2"): (64, 128, 1, 4, 4, "cpasync", False),
    (128, 8, 28672, 4096, 2, "gemm1"): (128, 128, 1, 4, 4, "cpasync", False),
    (128, 8, 4096, 14336, 2, "gemm2"): (64, 128, 4, 4, 4, "cpasync", False),
    (256, 8, 28672, 4096, 2, "gemm1"): (128, 128, 1, 4, 4, "cpasync", False),
    (256, 8, 4096, 14336, 2, "gemm2"): (128, 128, 4, 4, 4, "cpasync", False),
    (512, 8, 28672, 4096, 2, "gemm1"): (128, 128, 1, 4, 4, "cpasync", False),
    (512, 8, 4096, 14336, 2, "gemm2"): (128, 128, 1, 8, 2, "basic", False),
    (64, 8, 28672, 4096, 2, "gemm1"): (128, 128, 4, 4, 4, "cpasync", False),
    (64, 8, 4096, 14336, 2, "gemm2"): (64, 128, 8, 4, 4, "cpasync", False),
    (16, 256, 4096, 7168, 8, "gemm1"): (64, 128, 1, 4, 4, "basic", False),
    (16, 256, 7168, 2048, 8, "gemm2"): (64, 128, 1, 4, 2, "cpasync", False),
    (64, 256, 4096, 7168, 8, "gemm1"): (64, 128, 1, 4, 4, "basic", False),
    (64, 256, 7168, 2048, 8, "gemm2"): (64, 128, 1, 4, 2, "cpasync", False),
    (128, 256, 4096, 7168, 8, "gemm1"): (64, 128, 1, 4, 4, "basic", False),
    (128, 256, 7168, 2048, 8, "gemm2"): (64, 128, 1, 4, 2, "cpasync", False),
    (256, 256, 4096, 7168, 8, "gemm1"): (64, 128, 1, 4, 4, "basic", False),
    (256, 256, 7168, 2048, 8, "gemm2"): (64, 128, 1, 4, 2, "cpasync", False),
    (8192, 256, 8192, 4096, 8, "gemm1"): (128, 128, 8, 8, 2, "basic", False),
    (8192, 256, 4096, 4096, 8, "gemm2"): (128, 256, 8, 4, 4, "cpasync", False),
}


def _get_metax_int8_config(M, E, N, K, topk, gemm_stage):
    key = (M, E, N, K, topk, gemm_stage)
    selection = _METAX_INT8_CONFIGS.get(key)
    if selection is None:
        return {}
    block_n, block_k, group_m, warps, stages, pipeline, pair = selection
    config = {
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": group_m,
        "num_warps": warps,
        "num_stages": stages,
        "pipeline": pipeline,
        "PAIR_GATE_UP_DOT": pair,
    }
    if key in (
        (16, 256, 7168, 2048, 8, "gemm2"),
        (64, 256, 7168, 2048, 8, "gemm2"),
        (128, 256, 7168, 2048, 8, "gemm2"),
        (256, 256, 7168, 2048, 8, "gemm2"),
    ):
        config["SWAP_AB"] = True
    if key in (
        (16, 256, 7168, 2048, 8, "gemm2"),
        (64, 256, 7168, 2048, 8, "gemm2"),
        (128, 256, 7168, 2048, 8, "gemm2"),
        (256, 256, 7168, 2048, 8, "gemm2"),
    ):
        config["scenario"] = "unroll"
    elif key in (
        (4435, 256, 2048, 128, 8, "gemm2"),
        (512, 8, 28672, 4096, 2, "gemm1"),
        (512, 8, 4096, 14336, 2, "gemm2"),
        (16, 256, 4096, 7168, 8, "gemm1"),
        (64, 256, 4096, 7168, 8, "gemm1"),
        (128, 256, 4096, 7168, 8, "gemm1"),
        (256, 256, 4096, 7168, 8, "gemm1"),
    ):
        config["scenario"] = "storeCoalesce"
    return config


def _generic_get_default_config(
    M: int,
    E: int,
    N: int,
    K: int,
    topk: int,
    dtype: str | None,
    block_shape: list[int] | None = None,
    gemm_stage: str = "gemm1",
    enable_gemm_fast_path: bool = False,
) -> dict[str, Any]:
    """Default Triton config for fused MoE kernel.

    Heuristic selection aligned with vLLM v0.17.0 defaults, tuned on H20/H100.
    Key insight: for high-expert-count MoE (e.g. DeepSeek-V3 E=256), each
    expert sees very few tokens, so small BLOCK_SIZE_M (16) is critical.
    """
    is_fp8_blockwise = dtype == "fp8_w8a8" and block_shape is not None
    if gemm_stage not in ("gemm1", "gemm2"):
        raise ValueError(f"Unsupported MoE GEMM stage: {gemm_stage}")

    if is_fp8_blockwise:
        avg_tokens_per_expert = M * max(topk, 1) // max(E, 1)
        is_large_m = M >= 16384
        if avg_tokens_per_expert <= 16:
            block_m = 16
        elif avg_tokens_per_expert <= 32:
            block_m = 32
        elif avg_tokens_per_expert <= 64 or not is_large_m:
            block_m = 64
        else:
            block_m = 128

        config = {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_shape[0],
            "BLOCK_SIZE_K": block_shape[1],
            "GROUP_SIZE_M": 8 if (is_large_m and avg_tokens_per_expert > 16) else 1,
            "num_warps": 8 if (is_large_m and block_m > 32) else 4,
            "num_stages": 4 if M >= 1024 else 3,
            # H20: swap_ab puts the larger N dim on the wgmma M-axis, a measured
            # win on H20 for small token tiles (block_m<=32) but a regression for
            # large tiles (e.g. 16k/32k-token prefill), so gate on both.
            "SWAP_AB": _is_h20() and block_m <= 32,
        }
    elif dtype in _PLAIN_HALF_CONFIG_DTYPES:
        # Routed rows per expert drives block_m.  Each token contributes topk
        # rows to the expert-sorted GEMM input, so M * topk / E is the relevant
        # density for high-expert-count MoE routing.
        routed_tokens_per_expert = M * max(topk, 1) // max(E, 1)
        tokens_per_expert = M // max(E, 1)

        if routed_tokens_per_expert <= 16:
            block_m = 16
        elif routed_tokens_per_expert <= 64:
            block_m = 64
        else:
            block_m = 128

        if tokens_per_expert > 128:
            group_m = 16
        elif tokens_per_expert > 32:
            group_m = 8
        else:
            group_m = 1

        block_k = 128 if M <= 64 else 64

        if N >= 4096:
            block_n = 128 if M <= 128 else 256
        else:
            block_n = 64 if M <= 64 else 128

        can_use_gemm_fast_path = (
            enable_gemm_fast_path
            and M >= MOE_GEMM_TUNING_MIN_TOKENS
            and block_m == _HALF_GEMM_TILE_M
            and block_k == _HALF_GEMM_TILE_K
        )

        use_gemm2_fast_path = (
            gemm_stage == "gemm2"
            and can_use_gemm_fast_path
            and N % _HALF_GEMM2_TILE_N == 0
        )
        use_gemm1_fast_path = (
            gemm_stage == "gemm1" and can_use_gemm_fast_path and N % block_n == 0
        )

        if gemm_stage == "gemm2" and enable_gemm_fast_path:
            block_n = (
                _HALF_GEMM2_TILE_N if use_gemm2_fast_path else (64 if M <= 64 else 128)
            )

        # Prefer 4 warps for small tiles; only use 8 for large M
        num_warps = 4 if M <= 128 else 8
        num_stages = 3

        if use_gemm1_fast_path:
            group_m = 1
            num_stages = 4
        elif use_gemm2_fast_path:
            group_m = 2
            num_stages = 4

        smem_limit = _get_shared_memory_limit(torch_device_fn.current_device())
        # Select the actual layout before estimating its shared-memory footprint.
        # The paired layout needs over 64 KiB even with one stage.
        pair_gate_up_dot = use_gemm1_fast_path and smem_limit > 64 * 1024
        weight_tiles = 2 if pair_gate_up_dot else 1
        smem_per_stage = (block_m * block_k + weight_tiles * block_k * block_n) * 2
        while num_stages > 1 and smem_per_stage * num_stages > smem_limit:
            num_stages -= 1

        config = {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": group_m,
            "num_warps": num_warps,
            "num_stages": num_stages,
        }
        if use_gemm1_fast_path:
            config["PAIR_GATE_UP_DOT"] = pair_gate_up_dot
    else:
        tokens_per_expert = M // max(E, 1)

        if tokens_per_expert <= 2:
            block_m = 16
        elif tokens_per_expert <= 4:
            block_m = 32
        elif tokens_per_expert <= 16:
            block_m = 64
        else:
            block_m = 128

        # Tile sizing
        if N >= 4096:
            block_n = 128 if M <= 128 else 256
        elif N >= 1024:
            block_n = 64 if M <= 64 else 128
        else:
            block_n = 64 if M <= 64 else 128

        if dtype == "fp8_w8a8":
            block_k = 128
        elif M <= 64:
            block_k = 128
        else:
            block_k = 64

        if tokens_per_expert > 128:
            group_m = 16
        elif tokens_per_expert > 32:
            group_m = 8
        else:
            group_m = 1

        # Prefer 4 warps for small tiles; only use 8 for large M
        num_warps = 4 if M <= 128 else 8
        num_stages = 3

        element_bytes = 4 if dtype == "float32" else 2
        smem_per_stage = (block_m * block_k + block_k * block_n) * element_bytes
        smem_limit = _get_shared_memory_limit(torch_device_fn.current_device())
        while num_stages > 1 and smem_per_stage * num_stages > smem_limit:
            num_stages -= 1

        config = {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": group_m,
            "num_warps": num_warps,
            "num_stages": num_stages,
        }
    if dtype == "int8_w8a8":
        config.update(_get_metax_int8_config(M, E, N, K, topk, gemm_stage))
    return config


class MoEActivation(Enum):
    """Activation functions for MoE layers."""

    # Gated: gate * activation(up), input [..., 2*d] -> output [..., d]
    SILU = "silu"
    GELU = "gelu"
    RELU2 = "relu2"
    SWIGLUOAI = "swigluoai"
    SWIGLUSTEP = "swiglustep"

    # Non-gated: input [..., d] -> output [..., d]
    SILU_NO_MUL = "silu_no_mul"
    GELU_NO_MUL = "gelu_no_mul"
    RELU2_NO_MUL = "relu2_no_mul"

    @property
    def is_gated(self) -> bool:
        return not self.value.endswith("_no_mul")

    def without_mul(self) -> "MoEActivation":
        """Return the non-gated variant."""
        _without_mul: dict[MoEActivation, MoEActivation] = {
            MoEActivation.SILU: MoEActivation.SILU_NO_MUL,
            MoEActivation.GELU: MoEActivation.GELU_NO_MUL,
            MoEActivation.RELU2: MoEActivation.RELU2_NO_MUL,
        }
        return _without_mul.get(self, self)

    @classmethod
    def from_str(cls, s: str) -> "MoEActivation":
        for member in cls:
            if member.value == s:
                return member
        valid = [m.value for m in cls]
        raise ValueError(f"Unknown MoE activation: {s!r}. Valid activations: {valid}")

    @staticmethod
    def adjust_N_for_activation(N: int, activation: "MoEActivation") -> int:
        """Return N for non-gated, N // 2 for gated activations."""
        return N if not activation.is_gated else N // 2


def apply_moe_activation(
    activation: MoEActivation,
    output: torch.Tensor,
    input: torch.Tensor,
) -> torch.Tensor:
    """Apply MoE activation (pure PyTorch / FlagGems Triton)."""
    assert input.dim() == 2, "Input must be 2D"
    assert output.dim() == 2, "Output must be 2D"
    if activation.is_gated:
        assert output.size(-1) * 2 == input.size(-1), (
            f"{activation.value} expects 2x ratio: "
            f"{output.size(-1) * 2} vs {input.size(-1)}"
        )
    else:
        assert output.size(-1) == input.size(-1), (
            f"{activation.value} expects equal sizes: "
            f"{output.size(-1)} vs {input.size(-1)}"
        )

    if activation in (MoEActivation.SILU, MoEActivation.SWIGLUOAI):
        N = output.size(-1)
        x, y = input[:, :N], input[:, N:]
        _silu_and_mul_kernel(x, y, out0=output)
    elif activation == MoEActivation.GELU:
        N = output.size(-1)
        gate, up = input[:, :N], input[:, N:]
        output.copy_(flag_gems.gelu(gate, approximate="none") * up)
    elif activation == MoEActivation.SWIGLUSTEP:
        N = output.size(-1)
        gate, up = input[:, :N], input[:, N:]
        output.copy_(flag_gems.sigmoid(gate) * up)
    elif activation == MoEActivation.RELU2:
        N = output.size(-1)
        gate, up = input[:, :N], input[:, N:]
        output.copy_(flag_gems.relu(gate).square() * up)

    elif activation == MoEActivation.SILU_NO_MUL:
        output.copy_(flag_gems.silu(input))
    elif activation == MoEActivation.GELU_NO_MUL:
        output.copy_(flag_gems.gelu(input, approximate="none"))
    elif activation == MoEActivation.RELU2_NO_MUL:
        output.copy_(flag_gems.square(flag_gems.relu(input)))
    else:
        raise ValueError(f"Unsupported FusedMoe activation: {activation}")

    return output


def _fp8_quantize(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    per_act_token: bool,
    block_shape: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 E4M3 quantization: per-tensor, per-token, or block-wise."""
    fp8_dtype = torch.float8_e4m3fn
    finfo = torch.finfo(fp8_dtype)
    fp8_max = finfo.max
    fp8_min = finfo.min
    eps = 1e-10

    if block_shape is not None:
        assert not per_act_token
        assert len(block_shape) == 2
        block_k = block_shape[1]
        assert A.size(-1) % block_k == 0
        if A.ndim == 2 and A.stride(-1) == 1:
            from flaggems_vllm.ops.per_token_group_quant_fp8 import (
                per_token_group_quant_fp8,
            )

            return per_token_group_quant_fp8(
                A,
                group_size=block_k,
                eps=eps,
                dtype=fp8_dtype,
                column_major_scales=False,
                scale_ue8m0=False,
            )
        orig_shape = A.shape
        A_flat = A.reshape(-1, A.size(-1))
        M, K = A_flat.shape
        A_groups = A_flat.reshape(M * (K // block_k), block_k)
        amax = (
            A_groups.abs().amax(dim=-1, keepdim=True).clamp(min=eps).to(torch.float32)
        )
        scale = amax / fp8_max
        A_q = (A_groups.float() / scale).clamp(fp8_min, fp8_max).to(fp8_dtype)
        A_q = A_q.reshape(orig_shape)
        scale = scale.reshape(M, K // block_k)
        return A_q, scale

    elif per_act_token:
        A_flat = A.reshape(-1, A.size(-1))
        amax = A_flat.abs().amax(dim=-1, keepdim=True).clamp(min=eps).to(torch.float32)
        scale = amax / fp8_max
        min_scale = torch.tensor(
            1.0 / (fp8_max * 512.0), dtype=torch.float32, device=A.device
        )
        scale = scale.clamp(min=min_scale)
        A_q = (A_flat.float() / scale).clamp(fp8_min, fp8_max).to(fp8_dtype)
        A_q = A_q.reshape(A.shape)
        scale = scale.reshape(A.shape[:-1] + (1,))
        return A_q, scale

    else:
        if A_scale is not None:
            scale = (
                A_scale.float().view(1, 1) if A_scale.numel() == 1 else A_scale.float()
            )
            A_q = (A.float() / scale).clamp(fp8_min, fp8_max).to(fp8_dtype)
            return A_q, A_scale
        else:
            amax = A.abs().amax().clamp(min=eps).to(torch.float32)
            scale = amax / fp8_max
            iscale = 1.0 / scale
            A_q = (A.float() * iscale).clamp(fp8_min, fp8_max).to(fp8_dtype)
            return A_q, scale.view(1)


@triton.jit
def _metax_int8_quantize_rows_kernel(
    input_ptr,
    output_ptr,
    scale_ptr,
    M,
    K: tl.constexpr,
    stride_im: tl.constexpr,
    stride_ik: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = (pid * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tl.arange(0, BLOCK_K).to(tl.int64)
    row_mask = rows < M
    x = tl.load(
        input_ptr + rows[:, None] * stride_im + cols[None, :] * stride_ik,
        mask=row_mask[:, None] & (cols[None, :] < K),
        other=0.0,
    ).to(tl.float32)
    valid = row_mask[:, None] & (cols[None, :] < K)
    eps = tl.full((), 1e-10, tl.float32).to(input_ptr.dtype.element_ty).to(tl.float32)
    if input_ptr.dtype.element_ty == tl.bfloat16:
        # Nonnegative FP32 bit patterns sort numerically, with NaNs above
        # infinity. One integer max therefore propagates NaNs without a
        # second reduction. Masked lanes were already loaded as zero.
        bits = tl.max(tl.abs(x).to(tl.int32, bitcast=True), axis=1)
        peak = bits.to(tl.float32, bitcast=True)
        scale = tl.where(peak < eps, eps, peak) * (1.0 / 127.0)
        quotient = tl.div_rn(x, scale[:, None])
        # The row scale bounds finite quotients to [-127, 127].
        q = libdevice.rint(tl.where(quotient == quotient, quotient, 0.0)).to(tl.int8)
    else:
        amax = tl.max(tl.where(valid, tl.abs(x), 0.0), axis=1)
        nan_term = tl.sum(tl.where(valid & (x != x), x, 0.0), axis=1)
        amax = tl.maximum(amax, eps) + nan_term
        scale = amax * tl.full((), 1.0 / 127.0, tl.float32)
        q = _round_to_int8_even(tl.div_rn(x, scale[:, None]))
    tl.store(
        output_ptr + rows[:, None] * K + cols[None, :],
        q,
        mask=valid,
    )
    tl.store(scale_ptr + rows, scale, mask=row_mask)


def _metax_int8_quantize_rows(A: torch.Tensor):
    M, K = A.shape
    A_q = torch.empty((M, K), device=A.device, dtype=torch.int8)
    scale = torch.empty((M, 1), device=A.device, dtype=torch.float32)
    block_k = triton.next_power_of_2(K)
    block_m = max(1, 2048 // block_k)
    warps = 4
    if A.dtype == torch.bfloat16:
        warps = max(2, block_k // 1024)
    _metax_int8_quantize_rows_kernel[(triton.cdiv(M, block_m),)](
        A,
        A_q,
        scale,
        M,
        K,
        A.stride(0),
        A.stride(1),
        BLOCK_K=block_k,
        BLOCK_M=block_m,
        num_warps=warps,
    )
    return A_q, scale


def _int8_quantize(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    per_act_token: bool,
    block_shape: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8 quantization: per-tensor, per-token, or block-wise."""
    iinfo = torch.iinfo(torch.int8)
    int8_max = iinfo.max
    int8_min = iinfo.min
    eps = 1e-10

    if block_shape is not None:
        assert not per_act_token
        assert len(block_shape) == 2
        block_k = block_shape[1]
        assert A.size(-1) % block_k == 0
        orig_shape = A.shape
        A_flat = A.reshape(-1, A.size(-1))
        M, K = A_flat.shape
        A_groups = A_flat.reshape(M * (K // block_k), block_k)
        amax = (
            A_groups.abs().amax(dim=-1, keepdim=True).clamp(min=eps).to(torch.float32)
        )
        scale = amax / int8_max
        A_q = (
            (A_groups.float() / scale).round().clamp(int8_min, int8_max).to(torch.int8)
        )
        A_q = A_q.reshape(orig_shape)
        scale = scale.reshape(M, K // block_k)
        return A_q, scale

    elif per_act_token:
        A_flat = A.reshape(-1, A.size(-1))
        if A_flat.size(1) <= 512 or (
            A_flat.dtype == torch.bfloat16
            and A_flat.size(0) >= 1024
            and A_flat.size(1) in (2048, 4096)
        ):
            A_q, scale = _metax_int8_quantize_rows(A_flat)
        else:
            A_q, scale = _int8_quantize_per_token_triton(A_flat)
        return A_q.reshape(A.shape), scale.reshape(A.shape[:-1] + (1,))

    else:
        assert A_scale is not None, "int8 per-tensor requires A_scale"
        scale = A_scale.float().view(1, 1) if A_scale.numel() == 1 else A_scale.float()
        A_q = (A.float() / scale).round().clamp(int8_min, int8_max).to(torch.int8)
        return A_q, A_scale


def moe_kernel_quantize_input(
    A: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    quant_dtype: None | torch.dtype | str,
    per_act_token_quant: bool,
    block_shape: Optional[list[int]] = None,
    ocp_mx_scheme: str | None = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Quantize MoE input activations before GEMM."""
    if ocp_mx_scheme is not None:
        if ocp_mx_scheme in {"w_mxfp4", "w_mxfp4_a_mxfp4"}:
            pass
        elif ocp_mx_scheme.endswith("a_fp8"):
            qA, qA_scale = _fp8_quantize(A, A_scale, per_act_token=False)
            A = (qA.float() * qA_scale.float()).to(A.dtype)
            return A, None

    if quant_dtype is None:
        return A, A_scale
    elif quant_dtype == torch.float8_e4m3fn:
        return _fp8_quantize(A, A_scale, per_act_token_quant, block_shape)
    elif quant_dtype == torch.int8:
        return _int8_quantize(A, A_scale, per_act_token_quant, block_shape)
    else:
        return A, A_scale


def _resize_workspace(x: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """View the leading elements of a flat buffer as ``shape``, no copy."""
    size = math.prod(shape)
    if size > x.numel():
        raise ValueError(
            f"workspace with {x.numel()} elements is too small for {shape}"
        )
    return x.view(-1)[:size].view(*shape)


@triton.jit
def _normalize_expert_ids_kernel(
    ids_ptr,
    out_ptr,
    numel,
    num_experts,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    ids = tl.load(ids_ptr + offsets, mask=mask, other=-1).to(tl.int64)
    valid = (ids >= 0) & (ids < num_experts)
    tl.store(
        out_ptr + offsets,
        tl.where(valid, ids, -1).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _normalize_expert_ids(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Map out-of-range expert ids to -1 for the naive GEMM path."""
    out = torch.empty_like(ids)
    numel = ids.numel()
    if numel == 0:
        return out
    grid = (triton.cdiv(numel, 256),)
    with torch_device_fn.device(ids.device):
        _normalize_expert_ids_kernel[grid](
            ids, out, numel, num_experts, BLOCK=256, num_warps=4
        )
    return out


@triton.jit
def fused_moe_kernel_gptq_awq(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    b_zp_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bze,
    stride_bzk,
    stride_bzn,
    block_k_diviable: tl.constexpr,
    group_size: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    has_zp: tl.constexpr,
    use_int4_w4a16: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
):
    """Fused MoE kernel for GPTQ/AWQ (WNA16) quantized weights."""
    # Map pid to C block (grouped ordering for L2 reuse)
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Create pointers for first blocks of A and B
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    # Cast to int64 to prevent overflow in stride*offset products
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        # -----------------------------------------------------------
        # Write back zeros to the output when the expert is not
        # in the current expert parallel rank.
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )

    if use_int4_w4a16:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] // 2) * stride_bk
            + offs_bn[None, :] * stride_bn
        )
        b_shifter = (offs_k[:, None] % 2) * 4
    elif use_int8_w8a16:
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + offs_k[:, None] * stride_bk
            + offs_bn[None, :] * stride_bn
        )

    if not has_zp and use_int4_w4a16:
        b_zp_num = 8
    if not has_zp and use_int8_w8a16:
        b_zp_num = 128
    elif has_zp and use_int4_w4a16:
        b_zp_shifter = (offs_bn[None, :] % 2) * 4

    # Accumulate C block in fp32
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if not block_k_diviable:
            k_mask = offs_k[:, None] < K - k * BLOCK_SIZE_K
            k_other = 0.0
        else:
            k_mask = None
            k_other = None

        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(b_ptrs)
        if use_int4_w4a16:
            b = (b >> b_shifter) & 0xF

        b_scale_ptrs = (
            b_scale_ptr
            + off_experts * stride_bse
            + offs_bn[None, :] * stride_bsn
            + ((offs_k[:, None] + BLOCK_SIZE_K * k) // group_size) * stride_bsk
        )
        b_scale = tl.load(b_scale_ptrs, mask=k_mask, other=k_other)
        b_scale = b_scale.to(tl.float32)

        if has_zp and use_int4_w4a16:
            offs_k_true = (offs_k[:, None] + BLOCK_SIZE_K * k) // group_size
            b_zp_ptrs = (
                b_zp_ptr
                + off_experts * stride_bze
                + (offs_bn[None, :] // 2) * stride_bzn
                + offs_k_true * stride_bzk
            )
            b_zp = tl.load(b_zp_ptrs, mask=k_mask, other=k_other)
            b_zp = (b_zp >> b_zp_shifter) & 0xF
            b_zp = b_zp.to(tl.float32)
        elif has_zp and use_int8_w8a16:
            offs_k_true = (offs_k[:, None] + BLOCK_SIZE_K * k) // group_size
            b_zp_ptrs = (
                b_zp_ptr
                + off_experts * stride_bze
                + offs_bn[None, :] * stride_bzn
                + offs_k_true * stride_bzk
            )
            b_zp = tl.load(b_zp_ptrs, mask=k_mask, other=k_other)
            b_zp = b_zp.to(tl.float32)

        if has_zp:
            b = ((b.to(tl.float32) - b_zp) * b_scale).to(compute_type)
        else:
            b = ((b.to(tl.float32) - b_zp_num) * b_scale).to(compute_type)
        accumulator = tl.dot(a, b, acc=accumulator)

        a_ptrs += BLOCK_SIZE_K * stride_ak
        if use_int4_w4a16:
            b_ptrs += (BLOCK_SIZE_K // 2) * stride_bk
        else:
            b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)
    # Write back output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def _metax_fused_moe_gemv_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    expert_ids_ptr,
    num_valid_tokens,
    N,
    K,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    N_out = N // 2 if FUSE_SILU else N
    num_pid_n = tl.cdiv(N_out, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m >= num_valid_tokens:
        return
    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    token = pid_m // top_k
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_bn_m = offs_bn < N_out
    if not N_DIVISIBLE_BY_BLOCK_N:
        offs_bn = offs_bn % N_out

    if off_expert < 0:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        tl.store(
            c_ptr + pid_m * stride_cm + offs_bn * stride_cn,
            acc.to(compute_type),
            mask=offs_bn_m,
        )
        return

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if FUSE_SILU:
        acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)
    a_ptrs = a_ptr + token * stride_am + tl.arange(0, BLOCK_K) * stride_ak
    b_ptrs = (
        b_ptr
        + off_expert * stride_be
        + tl.arange(0, BLOCK_K)[:, None] * stride_bk
        + offs_bn[None, :] * stride_bn
    )
    if FUSE_SILU:
        b_up_ptrs = b_ptrs + N_out * stride_bn
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        if K_DIVISIBLE_BY_BLOCK_K:
            a = tl.load(a_ptrs)
            if N_DIVISIBLE_BY_BLOCK_N:
                b = tl.load(b_ptrs)
                if FUSE_SILU:
                    b_up = tl.load(b_up_ptrs)
            else:
                b = tl.load(b_ptrs, mask=offs_bn_m[None, :], other=0.0)
                if FUSE_SILU:
                    b_up = tl.load(b_up_ptrs, mask=offs_bn_m[None, :], other=0.0)
        else:
            offs_k = tl.arange(0, BLOCK_K) + _ * BLOCK_K
            a = tl.load(a_ptrs, mask=offs_k < K, other=0.0)
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K) & offs_bn_m[None, :],
                other=0.0,
            )
            if FUSE_SILU:
                b_up = tl.load(
                    b_up_ptrs,
                    mask=(offs_k[:, None] < K) & offs_bn_m[None, :],
                    other=0.0,
                )
        acc += tl.sum(a.to(tl.float32)[:, None] * b.to(tl.float32), axis=0)
        if FUSE_SILU:
            acc_up += tl.sum(a.to(tl.float32)[:, None] * b_up.to(tl.float32), axis=0)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        if FUSE_SILU:
            b_up_ptrs += BLOCK_K * stride_bk

    if FUSE_SILU:
        acc = acc * tl.sigmoid(acc) * acc_up
    if MUL_ROUTED_WEIGHT:
        acc *= tl.load(topk_weights_ptr + pid_m)
    tl.store(
        c_ptr + pid_m * stride_cm + offs_bn * stride_cn,
        acc.to(compute_type),
        mask=offs_bn_m,
    )


@triton.jit
def fused_moe_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    b_bias_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bbe,  # bias expert stride
    stride_bbn,  # bias N stride
    # Block size for block-wise quantization
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    use_fp8_w8a8: tl.constexpr,
    use_int8_w8a8: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    per_channel_quant: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SWAP_AB: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    PAIR_GATE_UP_DOT: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr = False,
    INT8_ACCUMULATOR: tl.constexpr = False,
    QWEN_GATE_UP: tl.constexpr = False,
):
    """Fused MoE kernel: token × expert GEMM with quantization support and optional SiLU fusion."""
    # Static strides let the C550 mixed pipeline specialize the two K loops.
    # The launcher verifies the packed Qwen layout before enabling this.
    if QWEN_GATE_UP:
        N = 1024
        K = 2048
        stride_am = 2048
        stride_bn = 2048
        stride_be = 1024 * 2048
        stride_cm = 512
        stride_bse = 1024
    pid = tl.program_id(axis=0)
    # Adjust N for FUSE_SILU. If fused, the actual output dimension is N // 2
    N_out = N // 2 if FUSE_SILU else N
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N_out, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Create pointers for first blocks of A and B
    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    if not naive_block_assignment:
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    else:
        offs_token = tl.where(
            offs == 0,
            pid_m,  # first element = pid_m
            num_valid_tokens,  # remaining elements = constant
        )
    offs_token = offs_token.to(tl.int64)  # prevent int32 overflow

    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    if not N_DIVISIBLE_BY_BLOCK_N:
        offs_bn = offs_bn % N_out
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_base = a_ptr + (offs_token[:, None] // top_k * stride_am)

    if FUSE_SILU and PAIR_GATE_UP_DOT:
        if off_experts == -1:
            write_zeros_to_output(
                c_ptr,
                stride_cm,
                stride_cn,
                pid_n,
                N_out,
                offs_token,
                token_mask,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                compute_type,
            )
            return

        offs_pair = tl.arange(0, BLOCK_SIZE_N * 2).to(tl.int64)
        offs_pair_bn = tl.where(
            offs_pair < BLOCK_SIZE_N,
            pid_n * BLOCK_SIZE_N + offs_pair,
            N_out + pid_n * BLOCK_SIZE_N + offs_pair - BLOCK_SIZE_N,
        )
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        b_pair_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] * stride_bk + offs_pair_bn[None, :] * stride_bn)
        )
        pair_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N * 2), dtype=tl.float32)
        for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), warp_specialize=WARP_SPECIALIZE):
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                if N_DIVISIBLE_BY_BLOCK_N:
                    b_pair = tl.load(b_pair_ptrs)
                else:
                    b_pair = tl.load(
                        b_pair_ptrs, mask=offs_pair_bn[None, :] < N, other=0.0
                    )
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_pair = tl.load(
                    b_pair_ptrs,
                    mask=(offs_k[:, None] < k_remaining) & (offs_pair_bn[None, :] < N),
                    other=0.0,
                )
            pair_acc += tl.dot(a, b_pair)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_pair_ptrs += BLOCK_SIZE_K * stride_bk

        if HAS_BIAS:
            pair_bias_ptrs = (
                b_bias_ptr + off_experts * stride_bbe + (offs_pair_bn * stride_bbn)
            )
            pair_bias = tl.load(pair_bias_ptrs, mask=offs_pair_bn < N, other=0.0)
            pair_acc += pair_bias[None, :]

        gate_up = tl.trans(
            tl.reshape(pair_acc, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N)),
            (0, 2, 1),
        )
        gate_acc, up_acc = tl.split(gate_up)
        gate_sig = tl.sigmoid(gate_acc)
        accumulator = (
            gate_acc.to(compute_type)
            * gate_sig.to(compute_type)
            * up_acc.to(compute_type)
        )

    elif FUSE_SILU:
        offs_bn_gate = offs_bn
        offs_bn_up = offs_bn + N_out

        b_expert_base = b_ptr + off_experts * stride_be
        b_ptrs_gate = b_expert_base + (
            offs_k[:, None] * stride_bk + offs_bn_gate[None, :] * stride_bn
        )
        b_ptrs_up = b_expert_base + (
            offs_k[:, None] * stride_bk + offs_bn_up[None, :] * stride_bn
        )

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:  # block-wise
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                # Use scalar scale load for hardware broadcast when block size fits within quantization group.
                if BLOCK_SIZE_N <= group_n:
                    offs_bsn_gate_idx = (pid_n * BLOCK_SIZE_N) % N_out // group_n
                    offs_bsn_up_idx = (
                        (pid_n * BLOCK_SIZE_N) % N_out + N_out
                    ) // group_n
                else:
                    offs_bsn_gate_idx = offs_bn_gate // group_n
                    offs_bsn_up_idx = offs_bn_up // group_n
                b_scale_gate_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bsn_gate_idx * stride_bsn
                )
                b_scale_up_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bsn_up_idx * stride_bsn
                )
            elif per_channel_quant:  # channel-wise
                b_scale_gate_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn_gate[None, :] * stride_bsn
                )
                b_scale_gate = tl.load(b_scale_gate_ptrs)
                b_scale_up_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn_up[None, :] * stride_bsn
                )
                b_scale_up = tl.load(b_scale_up_ptrs)
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
            else:  # tensor-wise
                a_scale = tl.load(a_scale_ptr)
                b_scale_gate = tl.load(b_scale_ptr + off_experts)
                b_scale_up = b_scale_gate

        # Pass 1: Sequential execution of gate projection to minimize peak register pressure.
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        acc_gate = tl.zeros(
            (BLOCK_SIZE_M, BLOCK_SIZE_N),
            dtype=tl.int32 if INT8_ACCUMULATOR else tl.float32,
        )
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Eliminate masking overhead when K is perfectly aligned with BLOCK_SIZE_K.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b_gate = tl.load(b_ptrs_gate)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_gate = tl.load(
                    b_ptrs_gate, mask=offs_k[:, None] < k_remaining, other=0.0
                )

            if use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    b_scale_val = tl.load(b_scale_gate_ptrs + offs_ks * stride_bsk)

                    # Pre-compute combined scale to reduce arithmetic overhead via the associative property.
                    if BLOCK_SIZE_N <= group_n:
                        combined_scale = a_scale[:, None] * b_scale_val
                    else:
                        combined_scale = a_scale[:, None] * b_scale_val[None, :]
                    acc_gate += tl.dot(a, b_gate) * combined_scale
                else:
                    if use_fp8_w8a8:
                        acc_gate = tl.dot(a, b_gate, acc=acc_gate)
                    else:
                        acc_gate += tl.dot(a, b_gate)
            else:
                acc_gate += tl.dot(a, b_gate)

            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs_gate += BLOCK_SIZE_K * stride_bk

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                pass
            elif per_channel_quant:
                acc_gate = acc_gate * a_scale * b_scale_gate
            else:
                acc_gate = acc_gate * a_scale * b_scale_gate

        # Pass 2: Sequential up projection; operand A is reloaded with high L1 hit rate.
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        acc_up = tl.zeros(
            (BLOCK_SIZE_M, BLOCK_SIZE_N),
            dtype=tl.int32 if INT8_ACCUMULATOR else tl.float32,
        )
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Apply mask elimination during the up projection stage.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b_up = tl.load(b_ptrs_up)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b_up = tl.load(b_ptrs_up, mask=offs_k[:, None] < k_remaining, other=0.0)

            if use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    b_scale_val = tl.load(b_scale_up_ptrs + offs_ks * stride_bsk)

                    # Apply pre-computed scale merging to reduce multiplication overhead.
                    if BLOCK_SIZE_N <= group_n:
                        combined_scale = a_scale[:, None] * b_scale_val
                    else:
                        combined_scale = a_scale[:, None] * b_scale_val[None, :]
                    acc_up += tl.dot(a, b_up) * combined_scale
                else:
                    if use_fp8_w8a8:
                        acc_up = tl.dot(a, b_up, acc=acc_up)
                    else:
                        acc_up += tl.dot(a, b_up)
            else:
                acc_up += tl.dot(a, b_up)

            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs_up += BLOCK_SIZE_K * stride_bk

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:
                pass
            elif per_channel_quant:
                acc_up = acc_up * a_scale * b_scale_up
            else:
                acc_up = acc_up * a_scale * b_scale_up

        # SiLU activation fusion
        accumulator = tl.fdiv(acc_gate, (1.0 + tl.exp(-acc_gate))) * acc_up

    else:
        if off_experts == -1:
            # Expert not in current EP rank, write zeros
            write_zeros_to_output(
                c_ptr,
                stride_cm,
                stride_cn,
                pid_n,
                N_out,
                offs_token,
                token_mask,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                compute_type,
            )
            return
        a_ptrs = a_base + offs_k[None, :] * stride_ak
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
        )

        if use_int8_w8a16:
            b_scale_ptrs = (
                b_scale_ptr + off_experts * stride_bse + offs_bn[None, :] * stride_bsn
            )
            b_scale = tl.load(b_scale_ptrs)

        if use_fp8_w8a8 or use_int8_w8a8:
            if group_k > 0 and group_n > 0:  # block-wise
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                # Use scalar scale load for hardware broadcast when block size fits within quantization group.
                if BLOCK_SIZE_N <= group_n:
                    offs_bsn = (pid_n * BLOCK_SIZE_N) % N_out // group_n
                else:
                    offs_bsn = offs_bn // group_n
                b_scale_ptrs = (
                    b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn
                )
            elif per_channel_quant:  # channel-wise
                b_scale_ptrs = (
                    b_scale_ptr
                    + off_experts * stride_bse
                    + offs_bn[None, :] * stride_bsn
                )
                b_scale = tl.load(b_scale_ptrs)
                a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
                a_scale = tl.load(a_scale_ptrs, mask=token_mask, other=0.0)[:, None]
            else:  # tensor-wise
                a_scale = tl.load(a_scale_ptr)
                b_scale = tl.load(b_scale_ptr + off_experts)

        if HAS_BIAS:
            bias_ptrs = b_bias_ptr + off_experts * stride_bbe + offs_bn * stride_bbn
            bias = tl.load(bias_ptrs, mask=(offs_bn < N_out), other=0.0)

        # Accumulate C block in the native dot accumulator type.
        accumulator = tl.zeros(
            (BLOCK_SIZE_M, BLOCK_SIZE_N),
            dtype=tl.int32 if INT8_ACCUMULATOR else tl.float32,
        )
        if SWAP_AB:
            accumulator_nm = tl.zeros(
                (BLOCK_SIZE_N, BLOCK_SIZE_M),
                dtype=tl.int32 if INT8_ACCUMULATOR else tl.float32,
            )

        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            # Eliminate masking overhead when K is perfectly aligned with BLOCK_SIZE_K.
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b = tl.load(b_ptrs)
            else:
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)

            if use_int8_w8a16:
                accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)
            elif use_fp8_w8a8 or use_int8_w8a8:
                if group_k > 0 and group_n > 0:
                    k_start = k * BLOCK_SIZE_K
                    offs_ks = k_start // group_k
                    a_scale = tl.load(
                        a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
                    )
                    if SWAP_AB:
                        b_scale_val = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
                        if BLOCK_SIZE_N <= group_n:
                            combined_scale_nm = b_scale_val * a_scale[None, :]
                        else:
                            combined_scale_nm = b_scale_val[:, None] * a_scale[None, :]
                        accumulator_nm += (
                            tl.dot(tl.trans(b), tl.trans(a)) * combined_scale_nm
                        )
                    else:
                        b_scale_val = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
                        # Pre-compute combined scale to reduce arithmetic overhead via the associative property.
                        if BLOCK_SIZE_N <= group_n:
                            combined_scale = a_scale[:, None] * b_scale_val
                        else:
                            combined_scale = a_scale[:, None] * b_scale_val[None, :]
                        accumulator += tl.dot(a, b) * combined_scale
                else:
                    if use_fp8_w8a8:
                        if SWAP_AB:
                            accumulator_nm = tl.dot(
                                tl.trans(b), tl.trans(a), acc=accumulator_nm
                            )
                        else:
                            accumulator = tl.dot(a, b, acc=accumulator)
                    else:
                        if SWAP_AB:
                            accumulator_nm += tl.dot(tl.trans(b), tl.trans(a))
                        else:
                            accumulator += tl.dot(a, b)
            else:
                if SWAP_AB:
                    accumulator_nm += tl.dot(tl.trans(b), tl.trans(a))
                else:
                    accumulator += tl.dot(a, b)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        if SWAP_AB:
            accumulator = tl.trans(accumulator_nm)

        # Dequantization
        if use_int8_w8a16:
            accumulator = accumulator * b_scale
        elif (use_fp8_w8a8 or use_int8_w8a8) and not (group_k > 0 and group_n > 0):
            accumulator = accumulator * a_scale * b_scale

        if HAS_BIAS:
            accumulator += bias[None, :]

    # Router weight multiplication (must be in fp32)
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(
            topk_weights_ptr + offs_token,
            mask=token_mask,
            other=0,
        )
        accumulator *= moe_weight[:, None]

    accumulator = accumulator.to(compute_type)

    # Write back output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None]
    if not N_DIVISIBLE_BY_BLOCK_N:
        c_mask = c_mask & (offs_cn[None, :] < N_out)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def _metax_int8_adaptive_tile_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    pid_m,
    pid_n,
    expert,
    N,
    K,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_bse,
    stride_bsn,
    ALIGN_SIZE_M: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    FUSE_SILU: tl.constexpr,
):
    N_out = N // 2 if FUSE_SILU else N
    offs_m = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + pid_m * ALIGN_SIZE_M + offs_m).to(
        tl.int64
    )
    token_mask = offs_token < num_valid_tokens
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    n_mask = offs_n < N_out
    if expert == -1:
        value = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    else:
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = (
            a_ptr
            + (offs_token[:, None] // top_k) * stride_am
            + offs_k[None, :] * stride_ak
        )
        b_base = b_ptr + expert * stride_be
        b_gate_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        if FUSE_SILU:
            b_up_ptrs = (
                b_base
                + offs_k[:, None] * stride_bk
                + (offs_n[None, :] + N_out) * stride_bn
            )
        acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
        if FUSE_SILU:
            acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            k_remaining = K - k * BLOCK_SIZE_K
            if K_DIVISIBLE_BY_BLOCK_K:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0)
                b_gate = tl.load(b_gate_ptrs, mask=n_mask[None, :], other=0)
                if FUSE_SILU:
                    b_up = tl.load(b_up_ptrs, mask=n_mask[None, :], other=0)
            else:
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0,
                )
                b_gate = tl.load(
                    b_gate_ptrs,
                    mask=(offs_k[:, None] < k_remaining) & n_mask[None, :],
                    other=0,
                )
                if FUSE_SILU:
                    b_up = tl.load(
                        b_up_ptrs,
                        mask=(offs_k[:, None] < k_remaining) & n_mask[None, :],
                        other=0,
                    )
            acc_gate = tl.dot(a, b_gate, acc_gate, out_dtype=tl.int32)
            if FUSE_SILU:
                acc_up = tl.dot(a, b_up, acc_up, out_dtype=tl.int32)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_gate_ptrs += BLOCK_SIZE_K * stride_bk
            if FUSE_SILU:
                b_up_ptrs += BLOCK_SIZE_K * stride_bk

        a_scale = tl.load(
            a_scale_ptr + (offs_token // top_k) * stride_asm,
            mask=token_mask,
            other=0.0,
        )
        b_scale_gate = tl.load(
            b_scale_ptr + expert * stride_bse + offs_n * stride_bsn,
            mask=n_mask,
            other=0.0,
        )
        gate = acc_gate.to(tl.float32) * a_scale[:, None] * b_scale_gate[None, :]
        if FUSE_SILU:
            b_scale_up = tl.load(
                b_scale_ptr + expert * stride_bse + (offs_n + N_out) * stride_bsn,
                mask=n_mask,
                other=0.0,
            )
            up = acc_up.to(tl.float32) * a_scale[:, None] * b_scale_up[None, :]
            value = gate * tl.sigmoid(gate) * up
        else:
            value = gate
        if MUL_ROUTED_WEIGHT:
            moe_weight = tl.load(
                topk_weights_ptr + offs_token, mask=token_mask, other=0.0
            )
            value *= moe_weight[:, None]
    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, value.to(compute_type), mask=token_mask[:, None] & n_mask[None, :])


@triton.jit
def _metax_int8_adaptive_moe_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_bse,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    FUSE_SILU: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    N_out = N // 2 if FUSE_SILU else N
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N_out, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_m = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs_m).to(
        tl.int64
    )
    valid_count = tl.sum((offs_token < num_valid_tokens).to(tl.int32), axis=0)
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if BLOCK_SIZE_M > 32 and valid_count <= 32:
        if valid_count <= 16:
            _metax_int8_adaptive_tile_kernel(
                a_ptr,
                b_ptr,
                c_ptr,
                a_scale_ptr,
                b_scale_ptr,
                topk_weights_ptr,
                sorted_token_ids_ptr,
                pid_m,
                pid_n,
                expert,
                N,
                K,
                num_valid_tokens,
                stride_am,
                stride_ak,
                stride_be,
                stride_bk,
                stride_bn,
                stride_cm,
                stride_cn,
                stride_asm,
                stride_bse,
                stride_bsn,
                BLOCK_SIZE_M,
                16,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                MUL_ROUTED_WEIGHT,
                top_k,
                compute_type,
                K_DIVISIBLE_BY_BLOCK_K,
                N_DIVISIBLE_BY_BLOCK_N,
                FUSE_SILU,
            )
        else:
            _metax_int8_adaptive_tile_kernel(
                a_ptr,
                b_ptr,
                c_ptr,
                a_scale_ptr,
                b_scale_ptr,
                topk_weights_ptr,
                sorted_token_ids_ptr,
                pid_m,
                pid_n,
                expert,
                N,
                K,
                num_valid_tokens,
                stride_am,
                stride_ak,
                stride_be,
                stride_bk,
                stride_bn,
                stride_cm,
                stride_cn,
                stride_asm,
                stride_bse,
                stride_bsn,
                BLOCK_SIZE_M,
                32,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                MUL_ROUTED_WEIGHT,
                top_k,
                compute_type,
                K_DIVISIBLE_BY_BLOCK_K,
                N_DIVISIBLE_BY_BLOCK_N,
                FUSE_SILU,
            )
    elif BLOCK_SIZE_M > 64 and valid_count <= 64:
        _metax_int8_adaptive_tile_kernel(
            a_ptr,
            b_ptr,
            c_ptr,
            a_scale_ptr,
            b_scale_ptr,
            topk_weights_ptr,
            sorted_token_ids_ptr,
            pid_m,
            pid_n,
            expert,
            N,
            K,
            num_valid_tokens,
            stride_am,
            stride_ak,
            stride_be,
            stride_bk,
            stride_bn,
            stride_cm,
            stride_cn,
            stride_asm,
            stride_bse,
            stride_bsn,
            BLOCK_SIZE_M,
            64,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            MUL_ROUTED_WEIGHT,
            top_k,
            compute_type,
            K_DIVISIBLE_BY_BLOCK_K,
            N_DIVISIBLE_BY_BLOCK_N,
            FUSE_SILU,
        )
    else:
        _metax_int8_adaptive_tile_kernel(
            a_ptr,
            b_ptr,
            c_ptr,
            a_scale_ptr,
            b_scale_ptr,
            topk_weights_ptr,
            sorted_token_ids_ptr,
            pid_m,
            pid_n,
            expert,
            N,
            K,
            num_valid_tokens,
            stride_am,
            stride_ak,
            stride_be,
            stride_bk,
            stride_bn,
            stride_cm,
            stride_cn,
            stride_asm,
            stride_bse,
            stride_bsn,
            BLOCK_SIZE_M,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            MUL_ROUTED_WEIGHT,
            top_k,
            compute_type,
            K_DIVISIBLE_BY_BLOCK_K,
            N_DIVISIBLE_BY_BLOCK_N,
            FUSE_SILU,
        )


@triton.jit
def _metax_int8_routed_gemv_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    expert_ids_ptr,
    N,
    K,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_bse,
    stride_bsn,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    K_DIVISIBLE_BY_BLOCK_K: tl.constexpr,
    N_DIVISIBLE_BY_BLOCK_N: tl.constexpr,
    FUSE_SILU: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    N_out = N // 2 if FUSE_SILU else N
    num_pid_n = tl.cdiv(N_out, BLOCK_SIZE_N)
    token = pid // num_pid_n
    pid_n = pid % num_pid_n
    if token >= num_valid_tokens:
        return

    expert = tl.load(expert_ids_ptr + token).to(tl.int64)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    n_mask = offs_n < N_out
    if expert == -1:
        c_ptrs = c_ptr + token * stride_cm + offs_n * stride_cn
        tl.store(
            c_ptrs,
            tl.zeros((BLOCK_SIZE_N,), dtype=compute_type),
            mask=n_mask,
        )
        return

    a_row = token // top_k
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + a_row * stride_am + offs_k * stride_ak
    b_base = b_ptr + expert * stride_be
    acc_gate = tl.zeros((BLOCK_SIZE_N,), dtype=tl.int32)
    if FUSE_SILU:
        acc_up = tl.zeros((BLOCK_SIZE_N,), dtype=tl.int32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_remaining = K - k * BLOCK_SIZE_K
        if K_DIVISIBLE_BY_BLOCK_K:
            a = tl.load(a_ptrs).to(tl.int32)
            b_gate = tl.load(
                b_base + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk,
                mask=n_mask[:, None],
                other=0,
            ).to(tl.int32)
            if FUSE_SILU:
                b_up = tl.load(
                    b_base
                    + (offs_n[:, None] + N_out) * stride_bn
                    + offs_k[None, :] * stride_bk,
                    mask=n_mask[:, None],
                    other=0,
                ).to(tl.int32)
        else:
            a = tl.load(a_ptrs, mask=offs_k < k_remaining, other=0).to(tl.int32)
            b_gate = tl.load(
                b_base + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk,
                mask=n_mask[:, None] & (offs_k[None, :] < k_remaining),
                other=0,
            ).to(tl.int32)
            if FUSE_SILU:
                b_up = tl.load(
                    b_base
                    + (offs_n[:, None] + N_out) * stride_bn
                    + offs_k[None, :] * stride_bk,
                    mask=n_mask[:, None] & (offs_k[None, :] < k_remaining),
                    other=0,
                ).to(tl.int32)
        acc_gate += tl.sum(a[None, :] * b_gate, axis=1)
        if FUSE_SILU:
            acc_up += tl.sum(a[None, :] * b_up, axis=1)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_base += BLOCK_SIZE_K * stride_bk

    a_scale = tl.load(a_scale_ptr + a_row * stride_asm)
    b_scale_gate = tl.load(
        b_scale_ptr + expert * stride_bse + offs_n * stride_bsn,
        mask=n_mask,
        other=0.0,
    )
    gate = acc_gate.to(tl.float32) * a_scale * b_scale_gate
    if FUSE_SILU:
        b_scale_up = tl.load(
            b_scale_ptr + expert * stride_bse + (offs_n + N_out) * stride_bsn,
            mask=n_mask,
            other=0.0,
        )
        up = acc_up.to(tl.float32) * a_scale * b_scale_up
        value = gate * tl.sigmoid(gate) * up
    else:
        value = gate
    if MUL_ROUTED_WEIGHT:
        value *= tl.load(topk_weights_ptr + token)

    c_ptrs = c_ptr + token * stride_cm + offs_n * stride_cn
    tl.store(c_ptrs, value.to(compute_type), mask=n_mask)


def invoke_fused_moe_wna16_triton_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    B_scale: torch.Tensor | None,
    B_zp: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    block_shape: list[int] | None,
):
    assert B_scale is not None and B_scale.ndim == 3
    assert B_zp is None or B_zp.ndim == 3
    assert block_shape is not None and block_shape[0] == 0

    M = A.size(0)
    num_tokens = M * top_k

    EM = sorted_token_ids.size(0)
    if A.size(0) < config["BLOCK_SIZE_M"]:
        # optimize for small batch_size.
        # We assume that top_ids of each token is unique,
        # so num_valid_experts <= batch_size <= BLOCK_SIZE_M,
        # and we can skip some invalid blocks.
        EM = min(sorted_token_ids.size(0), A.size(0) * top_k * config["BLOCK_SIZE_M"])
    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(B.size(1), META["BLOCK_SIZE_N"]),
    )
    config = config.copy()
    config.update(
        get_moe_wna16_block_config(
            config=config,
            use_moe_wna16_cuda=False,
            num_valid_tokens=num_tokens,
            size_k=A.size(1),
            size_n=B.size(1),
            num_experts=B.size(1),
            group_size=block_shape[1],
            real_top_k=top_k,
            block_size_m=config["BLOCK_SIZE_M"],
        )
    )

    fused_moe_kernel_gptq_awq[grid](
        A,
        B,
        C,
        B_scale,
        B_zp,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.size(1),
        A.size(1),
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        B_zp.stride(0) if B_zp is not None else 0,
        B_zp.stride(2) if B_zp is not None else 0,
        B_zp.stride(1) if B_zp is not None else 0,
        block_k_diviable=A.size(1) % config["BLOCK_SIZE_K"] == 0,
        group_size=block_shape[1],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        has_zp=B_zp is not None,
        use_int4_w4a16=use_int4_w4a16,
        use_int8_w8a16=use_int8_w8a16,
        **config,
    )


def invoke_fused_moe_triton_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    block_shape: Optional[list[int]] = None,
    B_bias: torch.Tensor | None = None,
    FUSE_SILU: bool = False,
    gemm_stage: str = "gemm1",
) -> None:
    """Launch the fused_moe_kernel Triton kernel."""
    assert topk_weights is not None or not mul_routed_weight
    assert topk_weights is None or topk_weights.stride(1) == 1
    assert sorted_token_ids is None or sorted_token_ids.stride(0) == 1

    if use_fp8_w8a8 or use_int8_w8a8:
        assert B_scale is not None
        assert block_shape is None or triton.cdiv(
            B.size(-2), block_shape[0]
        ) == B_scale.size(-2)
        assert block_shape is None or triton.cdiv(
            B.size(-1), block_shape[1]
        ) == B_scale.size(-1)
    elif use_int8_w8a16 or use_int4_w4a16:
        assert B_scale is not None
        assert block_shape is None or block_shape[0] == 0
    else:
        assert A_scale is None
        assert B_scale is None

    M = A.size(0)
    num_tokens = M * top_k
    if sorted_token_ids is not None:
        EM = sorted_token_ids.size(0)
        if A.size(0) < config["BLOCK_SIZE_M"]:
            EM = min(
                sorted_token_ids.size(0), A.size(0) * top_k * config["BLOCK_SIZE_M"]
            )
    else:
        EM = num_tokens * config["BLOCK_SIZE_M"]

    #  FUSE_SILU means B.size(1) contains both Gate and Up. N is halved.
    actual_N = B.size(1) // 2 if FUSE_SILU else B.size(1)
    HAS_BIAS = B_bias is not None
    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(actual_N, META["BLOCK_SIZE_N"]),
    )

    config = config.copy()
    config["SPLIT_K"] = 1
    tle_gemm1 = (
        config.pop("METAX_TLE_GEMM1", False)
        and gemm_stage == "gemm1"
        and FUSE_SILU
        and B_bias is None
        and sorted_token_ids is not None
        and not (use_fp8_w8a8 or use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16)
    )
    tle_gemm2 = (
        config.pop("METAX_TLE_GEMM2", False)
        and gemm_stage == "gemm2"
        and not FUSE_SILU
        and top_k == 1
        and sorted_token_ids is not None
        and B_bias is None
        and A_scale is None
        and B_scale is None
        and A.dtype == B.dtype == C.dtype == torch.bfloat16
        and C.size(-1) == B.size(1)
        and A.size(1) == B.size(2)
        and A.size(0) == C.size(0) * C.size(1)
    )
    decode_gemv = config.pop("METAX_DECODE_GEMV", False)
    expert_chunk_size = config.pop("METAX_EXPERT_CHUNK_SIZE", None)
    BLOCK_SIZE_K = config.pop("BLOCK_SIZE_K")
    if block_shape is not None:
        BLOCK_SIZE_K = min(BLOCK_SIZE_K, min(block_shape[0], block_shape[1]))

    swap_AB = config.pop("SWAP_AB", False)
    pair_gate_up_dot = config.pop("PAIR_GATE_UP_DOT", False) and FUSE_SILU
    if use_int8_w8a8:
        pair_gate_up_dot = (
            pair_gate_up_dot and per_channel_quant and block_shape is None
        )
    layout_tune = config.pop("LAYOUT_TUNE", False)
    config["WARP_SPECIALIZE"] = config.get("WARP_SPECIALIZE", False)
    # Force disable SWAP_AB in fusion mode
    if FUSE_SILU:
        swap_AB = False

    if tle_gemm1:
        launch_metax_tle_gemm1(
            A,
            B,
            C,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            top_k,
            config.get("GROUP_SIZE_M", 1),
            config["BLOCK_SIZE_M"],
            BLOCK_SIZE_K,
            config["num_warps"],
            config["num_stages"],
            config.get("pipeline", "cpasync"),
            expert_chunk_size=expert_chunk_size,
        )
        return

    if tle_gemm2:
        launch_metax_tle_gemm2(
            A,
            B,
            C,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            config.get("GROUP_SIZE_M", 1),
            expert_chunk_size=expert_chunk_size,
        )
        return

    if (
        decode_gemv
        and actual_N >= 1024
        and sorted_token_ids is None
        and B_bias is None
        and A_scale is None
        and B_scale is None
        and not (use_fp8_w8a8 or use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16)
    ):
        # C550 BF16 decode. Narrower output tiles leave more independent
        # programs in flight, especially for the down projection.
        if (
            A.dtype == B.dtype == torch.bfloat16
            and _get_device_name() == "MetaX_C550"
            and (
                (num_tokens == 2 and B.shape in ((8, 28672, 4096), (8, 4096, 14336)))
                or (
                    num_tokens in (8, 32)
                    and B.shape in ((256, 4096, 7168), (256, 7168, 2048))
                )
                or (
                    num_tokens == 8
                    and B.shape in ((256, 8192, 4096), (256, 4096, 4096))
                )
            )
        ):
            if FUSE_SILU and num_tokens <= 8:
                config.update(BLOCK_SIZE_N=32, num_warps=4, num_stages=1)
                BLOCK_SIZE_K = 128
            else:
                config.update(BLOCK_SIZE_N=8, num_warps=2, num_stages=1)
                BLOCK_SIZE_K = 256
        grid_gemv = (num_tokens * triton.cdiv(actual_N, config["BLOCK_SIZE_N"]),)
        _metax_fused_moe_gemv_kernel[grid_gemv](
            A,
            B,
            C,
            topk_weights,
            expert_ids,
            num_tokens,
            B.size(1),
            B.size(2),
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(2),
            B.stride(1),
            C.stride(1),
            C.stride(2),
            MUL_ROUTED_WEIGHT=mul_routed_weight,
            FUSE_SILU=FUSE_SILU,
            top_k=top_k,
            compute_type=compute_type,
            BLOCK_N=config["BLOCK_SIZE_N"],
            BLOCK_K=BLOCK_SIZE_K,
            K_DIVISIBLE_BY_BLOCK_K=(B.size(2) % BLOCK_SIZE_K == 0),
            N_DIVISIBLE_BY_BLOCK_N=(actual_N % config["BLOCK_SIZE_N"] == 0),
            num_warps=config["num_warps"],
            num_stages=config["num_stages"],
        )
        return

    _selected_kernel = (
        _metax_pair_fused_moe_kernel if pair_gate_up_dot else fused_moe_kernel
    )
    if layout_tune and not pair_gate_up_dot:
        _selected_kernel = _metax_layout_tuned_kernel(_selected_kernel)
    _selected_kernel[grid](
        A,
        B,
        C,
        B_bias,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.size(1),  # N
        B.size(2),  # K
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0) if A_scale is not None and A_scale.ndim == 2 else 0,
        A_scale.stride(1) if A_scale is not None and A_scale.ndim == 2 else 0,
        B_scale.stride(0) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_scale.stride(2) if B_scale is not None and B_scale.ndim == 3 else 0,
        B_scale.stride(1) if B_scale is not None and B_scale.ndim >= 2 else 0,
        B_bias.stride(0) if B_bias is not None else 0,
        B_bias.stride(1) if B_bias is not None else 0,
        0 if block_shape is None else block_shape[0],
        0 if block_shape is None else block_shape[1],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        per_channel_quant=per_channel_quant,
        naive_block_assignment=(sorted_token_ids is None),
        HAS_BIAS=HAS_BIAS,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        SWAP_AB=swap_AB,
        K_DIVISIBLE_BY_BLOCK_K=(B.size(2) % BLOCK_SIZE_K == 0),
        N_DIVISIBLE_BY_BLOCK_N=(actual_N % config["BLOCK_SIZE_N"] == 0),
        PAIR_GATE_UP_DOT=pair_gate_up_dot,
        FUSE_SILU=FUSE_SILU,
        INT8_ACCUMULATOR=(
            use_int8_w8a8
            and per_channel_quant
            and block_shape is None
            and B.size(2) * 128 * 128 <= 2**31 - 1
        ),
        **config,
    )


def invoke_metax_int8_adaptive_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    FUSE_SILU: bool,
) -> None:
    block_m = config["BLOCK_SIZE_M"]
    block_n = config["BLOCK_SIZE_N"]
    block_k = config["BLOCK_SIZE_K"]
    actual_N = B.size(1) // 2 if FUSE_SILU else B.size(1)
    EM = sorted_token_ids.size(0)
    if A.size(0) < block_m:
        EM = min(EM, A.size(0) * top_k * block_m)
    grid = (triton.cdiv(EM, block_m) * triton.cdiv(actual_N, block_n),)
    _metax_int8_adaptive_moe_kernel[grid](
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.size(1),
        B.size(2),
        EM,
        A.size(0) * top_k,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0),
        B_scale.stride(0),
        B_scale.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        K_DIVISIBLE_BY_BLOCK_K=(B.size(2) % block_k == 0),
        N_DIVISIBLE_BY_BLOCK_N=(actual_N % block_n == 0),
        FUSE_SILU=FUSE_SILU,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
        pipeline=config.get("pipeline", "basic"),
        scenario=config.get("scenario", ""),
    )


def invoke_metax_int8_routed_gemv_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    expert_ids: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    compute_type: tl.dtype,
    FUSE_SILU: bool,
) -> None:
    N, K = B.size(1), B.size(2)
    actual_N = N // 2 if FUSE_SILU else N
    block_n = 64
    block_k = 128
    grid = (A.size(0) * top_k * triton.cdiv(actual_N, block_n),)
    _metax_int8_routed_gemv_kernel[grid](
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        expert_ids,
        N,
        K,
        A.size(0) * top_k,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0),
        B_scale.stride(0),
        B_scale.stride(1),
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        K_DIVISIBLE_BY_BLOCK_K=(K % block_k == 0),
        N_DIVISIBLE_BY_BLOCK_N=(actual_N % block_n == 0),
        FUSE_SILU=FUSE_SILU,
        num_warps=4,
        num_stages=2,
        pipeline="cpasync",
    )


@triton.jit
def _metax_gate_up_tile(
    A, B, C, SA, SB, PERM, group, panel, expert, BM: tl.constexpr, ROWS: tl.constexpr
):
    ids = tl.load(PERM + group * BM + tl.arange(0, ROWS))
    valid = (ids >= 0) & (ids < 6144)
    row = tl.where(valid, ids, 0)
    token = row // 6
    # Interleave each gate with its up projection to share the A tile.
    lane = tl.arange(0, 128)
    cols = panel * 64 + lane // 2 + (lane % 2) * 384
    ks = tl.arange(0, 128)
    ap = A + token[:, None] * 7168 + ks[None, :]
    bp = B + (expert * 768 + cols[:, None]) * 7168 + ks[None, :]
    acc = tl.zeros((ROWS, 128), tl.int32)
    for k in range(7168 // 128):
        x = tl.load(ap + k * 128)
        w = tl.load(bp + k * 128)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
    sa = tl.load(SA + token)
    sb = tl.load(SB + expert * 768 + cols)
    values = acc.to(tl.float32) * sa[:, None] * sb[None, :]
    gate, up = tl.split(tl.reshape(values, (ROWS, 64, 2)))
    # Match the activation order used by each original dispatcher.
    if BM == 16:
        value = tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up
    else:
        value = gate * tl.sigmoid(gate) * up
    n = panel * 64 + tl.arange(0, 64)
    tl.store(C + row[:, None] * 384 + n[None, :], value.to(tl.bfloat16), valid[:, None])


@triton.jit
def _metax_int8_w13_paired(
    A, B, C, SA, SB, PERM, EXPERTS, USED, CAPACITY: tl.constexpr, BM: tl.constexpr
):
    tl.static_assert(384 * 768 * 7168 < 2**31)
    pid = tl.program_id(0)
    group = pid // 6
    panel = pid % 6
    used = tl.minimum(tl.load(USED), CAPACITY)
    if (group + 1) * BM > used:
        return
    e = tl.load(EXPERTS + group)
    if (e < 0) | (e >= 384):
        return
    # Pair the first two blocks of each run, even at an odd start.
    # Pair the rest on even boundaries without a prefix sum or host read.
    same1 = tl.load(EXPERTS + group - 1, mask=group >= 1, other=-1) == e
    same2 = tl.load(EXPERTS + group - 2, mask=group >= 2, other=-1) == e
    same3 = tl.load(EXPERTS + group - 3, mask=group >= 3, other=-1) == e
    next_same = (
        tl.load(EXPERTS + group + 1, mask=(group + 2) * BM <= used, other=-1) == e
    )
    if same1 & ((same2 == 0) | ((group % 2 == 1) & same3)):
        return
    if next_same & ((same1 == 0) | ((group % 2 == 0) & same2)):
        _metax_gate_up_tile(A, B, C, SA, SB, PERM, group, panel, e, BM, 2 * BM)
    else:
        _metax_gate_up_tile(A, B, C, SA, SB, PERM, group, panel, e, BM, BM)


def _try_paired_w13(a, b, c, sa, sb, perm, experts, used, bm):
    if (
        a.shape != (1024, 7168)
        or b.shape != (384, 768, 7168)
        or c.shape != (1024, 6, 384)
        or bm not in (16, 32)
        or sa is None
        or sa.shape != (1024, 1)
        or sb is None
        or sb.shape not in ((384, 768), (384, 768, 1))
        or perm is None
        or perm.ndim != 1
        or perm.numel() < 6144
        or perm.numel() > 6144 + 384 * bm
        or perm.numel() % bm
        or experts is None
        or experts.ndim != 1
        or experts.numel() < perm.numel() // bm
        or used is None
        or used.numel() != 1
        or a.dtype != torch.int8
        or b.dtype != torch.int8
        or c.dtype != torch.bfloat16
        or sa.dtype != torch.float32
        or sb.dtype != torch.float32
        or any(t.dtype != torch.int32 for t in (perm, experts, used))
        or any(
            t.device != a.device or not t.is_contiguous()
            for t in (a, b, c, sa, sb, perm, experts, used)
        )
        or _get_device_name() != "MetaX_C550"
    ):
        return False
    _metax_int8_w13_paired[(perm.numel() // bm * 6,)](
        a,
        b,
        c,
        sa,
        sb,
        perm,
        experts,
        used,
        perm.numel(),
        bm,
        num_warps=4,
        num_stages=2,
    )
    return True


def dispatch_fused_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: Optional[torch.Tensor],
    B_zp: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    block_shape: Optional[list[int]] = None,
    B_bias: Optional[torch.Tensor] = None,
    FUSE_SILU: bool = False,
    direct_sum: bool = False,
    gemm_stage: str = "gemm1",
) -> None:
    """Dispatch to the appropriate fused MoE kernel based on quantization flags."""
    assert topk_weights is not None or not mul_routed_weight
    assert topk_weights is None or topk_weights.stride(1) == 1
    assert sorted_token_ids is None or sorted_token_ids.stride(0) == 1

    if (use_int8_w8a16 or use_int4_w4a16) and (
        block_shape is not None and block_shape[1] > 0
    ):
        assert B_bias is None
        invoke_fused_moe_wna16_triton_kernel(
            A,
            B,
            C,
            B_scale,
            B_zp,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            top_k,
            config,
            compute_type,
            use_int8_w8a16,
            use_int4_w4a16,
            block_shape,
        )
    elif (
        use_int8_w8a8
        and per_channel_quant
        and FUSE_SILU
        and gemm_stage == "gemm1"
        and block_shape is None
        and B_bias is None
        and B_zp is None
        and not mul_routed_weight
        and not direct_sum
        and top_k == 6
        and compute_type == tl.bfloat16
        and not config.get("PAIR_GATE_UP_DOT", False)
        and _try_paired_w13(
            A,
            B,
            C,
            A_scale,
            B_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            config["BLOCK_SIZE_M"],
        )
    ):
        return
    elif (
        use_int8_w8a8
        and per_channel_quant
        and block_shape is None
        and B_bias is None
        and not direct_sum
        and sorted_token_ids is not None
        and config["BLOCK_SIZE_M"] > 16
        and not (B.size(0) == 8 and A.size(0) == 64)
        and A.size(0) * top_k <= 16 * B.size(0)
        and not config.get("SWAP_AB", False)
        and B.size(2) * 128 * 128 <= 2**31 - 1
    ):
        invoke_metax_int8_adaptive_moe_kernel(
            A,
            B,
            C,
            A_scale,
            B_scale,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            top_k,
            config,
            compute_type,
            FUSE_SILU,
        )
    elif (
        use_int8_w8a8
        and per_channel_quant
        and block_shape is None
        and B_bias is None
        and not direct_sum
        and sorted_token_ids is None
        and B.size(0) == 256
        and A.size(0) <= 4
        and (B.size(1), B.size(2)) in ((4096, 7168), (7168, 2048))
        and B.size(2) * 128 * 128 <= 2**31 - 1
    ):
        invoke_metax_int8_routed_gemv_kernel(
            A,
            B,
            C,
            A_scale,
            B_scale,
            topk_weights,
            expert_ids,
            mul_routed_weight,
            top_k,
            compute_type,
            FUSE_SILU,
        )
    else:
        invoke_fused_moe_triton_kernel(
            A,
            B,
            C,
            A_scale,
            B_scale,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            top_k,
            config,
            compute_type,
            use_fp8_w8a8,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
            per_channel_quant,
            block_shape,
            B_bias,
            FUSE_SILU=FUSE_SILU,
            gemm_stage=gemm_stage,
        )


@triton.jit
def _metax_bf16_down_k128(
    a, b, c, sorted_ids, expert_ids, padded, routes, GROUP_M: tl.constexpr
):
    # One K tile. Swap operands so the contiguous weight rows feed the lhs.
    pid = tl.program_id(0)
    tile_m = pid // (16 * GROUP_M) * GROUP_M + pid % GROUP_M
    if tile_m * 128 >= tl.load(padded):
        return
    tile_n = pid // GROUP_M % 16
    expert = tl.load(expert_ids + tile_m)
    rows = tl.load(sorted_ids + tile_m * 128 + tl.arange(0, 128))
    cols = tile_n * 128 + tl.arange(0, 128)
    k = tl.arange(0, 128)
    # Padded lanes reuse the last valid input row but never write output.
    src = tl.minimum(rows, routes - 1)
    x = tl.load(a + src[:, None] * 128 + k[None, :])
    w = tl.load(b + expert * 2048 * 128 + cols[:, None] * 128 + k[None, :])
    acc = tl.trans(tl.dot(w, tl.trans(x)))
    dst = c + rows[:, None] * 2048 + cols[None, :]
    tl.store(dst, acc, mask=rows[:, None] < routes)


@triton.jit
def _metax_qwen_int8_down_kernel(
    a,
    b,
    c,
    a_scale,
    b_scale,
    sorted_ids,
    expert_ids,
    padded,
    routes,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    K: tl.constexpr = 128
    # The grid is rounded to whole groups. The padded count bounds the
    # active tiles even when the last group contains fewer than GROUP_M.
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = 2048 // BLOCK_N
    tile_m = pid // (tiles_n * GROUP_M) * GROUP_M + pid % GROUP_M
    if tile_m * BLOCK_M >= tl.load(padded):
        return
    tile_n = pid // GROUP_M % tiles_n
    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, K)
    expert = tl.load(expert_ids + tile_m)
    rows = tl.load(sorted_ids + tile_m * BLOCK_M + tl.arange(0, BLOCK_M))
    valid = rows < routes
    # With 256 local experts, K = 128 and at most 32768 tokens,
    # all three contiguous tensor offsets fit in signed 32 bits.
    ap = a + rows[:, None] * K + ks[None, :]
    bp = b + expert * 2048 * K + cols[:, None] * K + ks[None, :]
    x = tl.load(ap, mask=valid[:, None], other=0)
    w = tl.load(bp)
    acc = tl.dot(x, tl.trans(w), out_dtype=tl.int32)
    scale = tl.load(a_scale + rows, mask=valid, other=0.0)
    channels = tl.load(b_scale + expert * 2048 + cols)
    result = acc.to(tl.float32) * scale[:, None] * channels[None, :]
    dst = c + rows[:, None] * 2048 + cols[None, :]
    tl.store(dst, result, mask=valid[:, None])


@triton.jit
def _metax_int8_decode_kernel(
    a,
    b,
    c,
    a_scale,
    b_scale,
    expert_ids,
    router_weights,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One routed row per program. Broadcast the activation in registers to
    # use the minimum matrix instruction tile without reading padded rows.
    route = tl.program_id(1)
    expert = tl.load(expert_ids + route).to(tl.int64)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    if expert == -1:
        tl.store(c + route * N + cols, tl.zeros((BLOCK_N,), tl.float32))
        return
    offsets = tl.arange(0, BLOCK_K)
    row = route // TOP_K
    a_ptrs = a + row * K + offsets
    b_ptrs = b + expert * N * K + cols[:, None] * K + offsets[None, :]
    acc = tl.zeros((16, BLOCK_N), tl.int32)
    for _ in range(K // BLOCK_K):
        x = tl.load(a_ptrs)
        w = tl.load(b_ptrs)
        tile = tl.broadcast_to(x[None, :], (16, BLOCK_K))
        acc = tl.dot(tile, tl.trans(w), acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    scale = tl.load(a_scale + row)
    channels = tl.load(b_scale + expert * N + cols)
    result = acc.to(tl.float32) * scale * channels[None, :]
    if router_weights is not None:
        result *= tl.load(router_weights + route)
    rows = tl.arange(0, 16)
    dst = c + route * N + cols[None, :] + rows[:, None] * N
    tl.store(dst, result, mask=rows[:, None] == 0)


def _metax_int8_decode(x, w1, w2, weights, ids, w1_scale, w2_scale):
    """Contiguous per-channel W8A8 decode without sorting or padding."""
    tokens, hidden = x.shape
    intermediate = w2.size(2)
    routes = ids.numel()
    topk = ids.size(1)
    num_experts = w1.size(0)
    # The public M=1 decode path bypasses alignment/normalization. Map padding
    # and out-of-range routes to -1 before indexing weights, and mask the
    # reduction with the same ids (same invariant as the standard path).
    ids = _normalize_expert_ids(ids.reshape(-1), num_experts).view_as(ids)
    # Projections have disjoint lifetimes. Keep the same BF16 rounding
    # boundaries as the unfused single-token path.
    buf = x.new_empty((routes * max(2 * intermediate, hidden),))
    gate_up = buf[: routes * 2 * intermediate].view(routes, 2 * intermediate)
    projected = buf[: routes * hidden].view(tokens, topk, hidden)
    act = x.new_empty((routes, intermediate))
    out = torch.empty_like(x)
    block_n, block_k = 32, 256
    q, scale = _int8_quantize_per_token_triton(x)
    _metax_int8_decode_kernel[(2 * intermediate // block_n, routes)](
        q,
        w1,
        gate_up,
        scale,
        w1_scale,
        ids,
        None,
        2 * intermediate,
        hidden,
        topk,
        block_n,
        block_k,
        num_warps=2,
        num_stages=2,
        pipeline="basic",
    )
    apply_moe_activation(MoEActivation.SILU, act, gate_up)
    q, scale = _int8_quantize_per_token_triton(act)
    _metax_int8_decode_kernel[(hidden // block_n, routes)](
        q,
        w2,
        projected,
        scale,
        w2_scale,
        ids,
        weights,
        hidden,
        intermediate,
        1,
        block_n,
        block_k,
        num_warps=2,
        num_stages=2,
        pipeline="basic",
    )
    moe_sum(projected, out, None, ids, num_experts)
    return out


def _fused_experts_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    workspace13: Optional[torch.Tensor] = None,
    workspace2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    logger.debug("GEMS FUSED MOE")
    assert (
        activation == "silu"
    ), f"Only 'silu' activation is supported, got {activation}"

    activation_enum = MoEActivation.from_str(activation)

    # Check constraints
    if use_int4_w4a16:
        # INT4 stored unpacked in INT8 containers (full K dim)
        assert hidden_states.size(1) == w1.size(
            2
        ), f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2)}"
    elif ocp_mx_scheme is not None:
        if ocp_mx_scheme.startswith("w_mxfp4"):
            assert hidden_states.size(1) == w1.size(2) * 2, "hidden size mismatch"
        elif ocp_mx_scheme.startswith("w_mxfp6"):
            assert (
                hidden_states.size(1) == (w1.size(2) * 4) // 3
            ), "hidden size mismatch"
        else:
            raise NotImplementedError(f"Unsupported ocp_mx_scheme={ocp_mx_scheme}")
    else:
        assert hidden_states.size(1) == w1.size(
            2
        ), f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2)}"

    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
    assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]

    num_tokens = hidden_states.size(0)
    is_qwen_half = _is_qwen_plain_half_shape(hidden_states, w1, w2, topk_ids)
    defer_router_weight = _should_defer_router_weight(
        w1, num_tokens, apply_router_weight_on_input, is_qwen_half
    )
    E, N, _ = w1.size()
    K = w2.size(1)
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)

    # vLLM's modular MoE aliases the output onto workspace13 (cache2 here) and
    # documents "there is only one chunk", so don't chunk: a later chunk's
    # activation would overwrite finished output rows with no error.
    supplied_workspaces = (
        out is not None or workspace13 is not None or workspace2 is not None
    )
    if supplied_workspaces and not (
        out is not None and workspace13 is not None and workspace2 is not None
    ):
        raise ValueError("out, workspace13 and workspace2 must be provided together")

    if (
        use_int8_w8a8
        and num_tokens == 1
        and per_channel_quant
        and not supplied_workspaces
        and not apply_router_weight_on_input
        and not (use_fp8_w8a8 or use_int8_w8a16 or use_int4_w4a16)
        and block_shape is None
        and ocp_mx_scheme is None
        and w1_bias is None
        and w2_bias is None
        and expert_map is None
        and global_num_experts == E
        and top_k_num in (2, 8)
        and 4 * top_k_num <= E
        and hidden_states.dtype == torch.bfloat16
        and w1.dtype == w2.dtype == torch.int8
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.dtype == w2_scale.dtype == topk_weights.dtype == torch.float32
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_ids.shape == (1, top_k_num)
        and K == w1.size(2) == hidden_states.size(1)
        and w2.shape == (E, K, N // 2)
        and 2048 <= K <= 16384
        and 2048 <= N // 2 <= 16384
        and K % 256 == 0
        and N % 512 == 0
        and w1_scale.shape in ((E, N), (E, N, 1))
        and w2_scale.shape in ((E, K), (E, K, 1))
        and all(
            t.is_contiguous() and t.device == hidden_states.device
            for t in (w1, w2, w1_scale, w2_scale, topk_ids, topk_weights)
        )
        and _get_device_name() == "MetaX_C550"
    ):
        return _metax_int8_decode(
            hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
        )

    CHUNK_SIZE: int = max(num_tokens, 1) if supplied_workspaces else 32 * 1024
    M = min(num_tokens, CHUNK_SIZE)

    config_dtype = _get_config_dtype_str(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        dtype=hidden_states.dtype,
    )
    is_plain_half_config = config_dtype in _PLAIN_HALF_CONFIG_DTYPES

    quant_dtype = _get_config_quant_dtype(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        ocp_mx_scheme=ocp_mx_scheme,
    )

    get_moe_config = functools.partial(
        try_get_optimal_moe_config,
        w1.size(),
        w2.size(),
        top_k_num,
        config_dtype,
        block_shape=block_shape,
        E=E,
        return_is_embedded=True,
        use_int8_w8a8=use_int8_w8a8,
    )

    base_config, is_embedded_config = get_moe_config(M)
    use_int8_bm64 = (
        use_int8_w8a8
        and _get_device_name() == "MetaX_C550"
        and per_channel_quant
        and block_shape is None
        and w1_bias is None
        and w2_bias is None
        and expert_map is None
        and E == 256
        and top_k_num == 8
        and N in (256, 1024)
        and w1.size(2) == 2048
    )
    use_int8_mixtral64 = (
        use_int8_w8a8
        and per_channel_quant
        and block_shape is None
        and w1_bias is None
        and w2_bias is None
        and expert_map is None
        and (E, M, N, w1.size(2), top_k_num) == (8, 64, 28672, 4096, 2)
    )
    if use_int8_bm64:
        base_config["BLOCK_SIZE_M"] = 64
    elif use_int8_mixtral64:
        base_config["BLOCK_SIZE_M"] = 32

    activation_out_dim = MoEActivation.adjust_N_for_activation(N, activation_enum)

    if supplied_workspaces:
        for name, ws in (("workspace13", workspace13), ("workspace2", workspace2)):
            if ws.dtype != hidden_states.dtype or ws.device != hidden_states.device:
                raise ValueError(f"{name} must match hidden_states dtype and device")
        # Same mapping vLLM's own TritonExperts.apply uses.
        cache13 = workspace2
        cache2_buffer = workspace13
    else:
        # cache1 and cache3 share memory (non-overlapping lifetime)
        cache13 = torch.empty(
            M * top_k_num * max(N, K),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        # cache2 needs separate memory (concurrent with cache1)
        cache2_buffer = torch.empty(
            M * top_k_num * activation_out_dim,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    intermediate_cache1 = _resize_workspace(cache13, (M, top_k_num, N))
    intermediate_cache3 = _resize_workspace(cache13, (M, top_k_num, K))
    intermediate_cache2 = _resize_workspace(
        cache2_buffer, (M * top_k_num, activation_out_dim)
    )

    if hidden_states.dtype == torch.bfloat16:
        compute_type = tl.bfloat16
    elif hidden_states.dtype == torch.float16:
        compute_type = tl.float16
    elif hidden_states.dtype == torch.float32:
        compute_type = tl.float32
    else:
        raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

    if out is not None:
        if out.shape != hidden_states.shape:
            raise ValueError(
                f"out shape {tuple(out.shape)} != hidden_states shape "
                f"{tuple(hidden_states.shape)}"
            )
        if out.dtype != hidden_states.dtype or out.device != hidden_states.device:
            raise ValueError("out must match hidden_states dtype and device")
        out_hidden_states = out
    else:
        out_hidden_states = torch.empty_like(hidden_states)

    if ocp_mx_scheme is not None:
        # Dequantize OCP MX weights (TODO: skip on platforms with native MX)
        if ocp_mx_scheme.startswith("w_mxfp4"):
            w1 = dequant_mxfp4(w1, w1_scale, hidden_states.dtype)
            w1_scale = None
            w2 = dequant_mxfp4(w2, w2_scale, hidden_states.dtype)
            w2_scale = None
        elif ocp_mx_scheme.startswith("w_mxfp6_e3m2"):
            w1 = dequant_mxfp6(
                w1, w1_scale, quant_dtype="fp6_e3m2", float_dtype=hidden_states.dtype
            )
            w1_scale = None
            w2 = dequant_mxfp6(
                w2, w2_scale, quant_dtype="fp6_e3m2", float_dtype=hidden_states.dtype
            )
            w2_scale = None
        elif ocp_mx_scheme.startswith("w_mxfp6_e2m3"):
            w1 = dequant_mxfp6(
                w1, w1_scale, quant_dtype="fp6_e2m3", float_dtype=hidden_states.dtype
            )
            w1_scale = None
            w2 = dequant_mxfp6(
                w2, w2_scale, quant_dtype="fp6_e2m3", float_dtype=hidden_states.dtype
            )
            w2_scale = None
        else:
            raise NotImplementedError(f"Unsupported ocp_mx_scheme={ocp_mx_scheme}")

    # Dequant INT8/INT4 weights (Triton can't do mixed-dtype dot)
    if use_int8_w8a16 or use_int4_w4a16:
        w1 = w1.to(hidden_states.dtype) * w1_scale.unsqueeze(-1).to(hidden_states.dtype)
        w1_scale = None
        w2 = w2.to(hidden_states.dtype) * w2_scale.unsqueeze(-1).to(hidden_states.dtype)
        w2_scale = None
        use_int8_w8a16 = False
        use_int4_w4a16 = False

    # Check if we can safely fuse the activation with the first GEMM pass
    can_use_fused_silu = (
        activation_enum in (MoEActivation.SILU, MoEActivation.SWIGLUOAI)
        and not apply_router_weight_on_input  # scale both projections before SiLU
        and w1_bias is None
        and expert_map is None  # Fused kernel doesn't handle EP -1 experts
    )

    for chunk in range((num_tokens // CHUNK_SIZE) + 1):
        begin_chunk_idx, end_chunk_idx = (
            chunk * CHUNK_SIZE,
            min((chunk + 1) * CHUNK_SIZE, num_tokens),
        )
        curr_hidden_states = hidden_states[begin_chunk_idx:end_chunk_idx]
        tokens_in_chunk, _ = curr_hidden_states.size()

        if tokens_in_chunk == 0:
            break

        if tokens_in_chunk < CHUNK_SIZE and chunk > 0:
            # Adjust cache size for last chunk
            intermediate_cache1 = intermediate_cache1[:tokens_in_chunk]
            intermediate_cache2 = intermediate_cache2[
                : tokens_in_chunk * topk_ids.size(1)
            ]
            intermediate_cache3 = intermediate_cache3[:tokens_in_chunk]
            base_config, is_embedded_config = get_moe_config(tokens_in_chunk)

        curr_topk_ids = topk_ids[begin_chunk_idx:end_chunk_idx]
        curr_topk_weights = topk_weights[begin_chunk_idx:end_chunk_idx]
        qcurr_hidden_states, a1q_scale = moe_kernel_quantize_input(
            A=curr_hidden_states,
            A_scale=a1_scale,
            quant_dtype=quant_dtype,
            per_act_token_quant=per_channel_quant,
            block_shape=block_shape,
            ocp_mx_scheme=ocp_mx_scheme,
        )

        SPARSITY_FACTOR = 4
        small_m_gemv_candidate = (
            tokens_in_chunk <= 4
            and is_plain_half_config
            and quant_dtype is None
            and activation_out_dim >= 1024
        )
        # On MetaX, moe_align_block_size_small_grouped scales linearly with the
        # number of routes (0.019ms at 8 routes vs 0.206ms at 128 routes), while
        # moe_align_block_size_no_tle stays flat at ~0.025ms. Use small_grouped
        # only up to 16 routes, preserve the sparse GEMV fast path for
        # small_m_gemv_candidate on C550 BF16, and keep sorted token ids for
        # plain-half decode instead of falling into slower naive_block_assignment.
        max_num_routes = 16
        max_num_small_fused_routes = 32
        if (
            is_plain_half_config
            and hidden_states.dtype == torch.bfloat16
            and _get_device_name() == "MetaX_C550"
            and small_m_gemv_candidate
            and can_use_fused_silu
            and w2_bias is None
        ):
            max_num_routes = 0
            max_num_small_fused_routes = 0
        use_small_fused_align = (
            _METAX_MOE_SMALL_ALIGN
            and _METAX_MOE_SMALL_FUSED_ALIGN
            and is_plain_half_config
            and expert_map is None
            and 0 < curr_topk_ids.numel() <= max_num_small_fused_routes
        )
        use_small_grouped_align = (
            _METAX_MOE_SMALL_ALIGN
            and not use_small_fused_align
            and is_plain_half_config
            and expert_map is None
            and 0 < curr_topk_ids.numel() <= max_num_routes
        )
        naive_block_assignment = (
            expert_map is None
            and not use_small_fused_align
            and not use_small_grouped_align
            and (not is_plain_half_config or small_m_gemv_candidate)
            and tokens_in_chunk * top_k_num * SPARSITY_FACTOR <= global_num_experts
            and not (
                (use_int8_w8a16 or use_int4_w4a16)
                and block_shape is not None
                and block_shape[1] > 0
            )
        )
        use_small_m_gemv = small_m_gemv_candidate and naive_block_assignment

        if use_small_fused_align:
            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                moe_align_block_size_small_fused(
                    curr_topk_ids,
                    global_num_experts,
                    base_config["BLOCK_SIZE_M"],
                )
            )
        elif use_small_grouped_align:
            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                moe_align_block_size_small_grouped(
                    curr_topk_ids,
                    global_num_experts,
                    base_config["BLOCK_SIZE_M"],
                )
            )
        elif not naive_block_assignment:
            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                moe_align_block_size_no_tle(
                    curr_topk_ids,
                    base_config["BLOCK_SIZE_M"],
                    global_num_experts,
                    expert_map,
                    # ignore_invalid_experts=True,
                )
            )
        else:
            max_num_tokens_padded = topk_ids.numel() * base_config["BLOCK_SIZE_M"]
            # The naive GEMM path treats -1 as a skipped route; normalize any
            # out-of-range expert id without mutating the router's tensor.
            expert_ids = _normalize_expert_ids(
                curr_topk_ids.view(-1), global_num_experts
            )
            num_tokens_post_padded = torch.empty(
                (1), dtype=torch.int32, device=topk_ids.device
            )
            num_tokens_post_padded.fill_(max_num_tokens_padded)
            sorted_token_ids = None

        # 1. Extract a unified boolean flag for GEMM1 fusion and select config
        do_fuse_silu = can_use_fused_silu and (
            not naive_block_assignment or use_small_m_gemv
        )
        use_stage_gemm_configs = not is_embedded_config and (
            is_plain_half_config or use_int8_w8a8
        )

        gemm1_config = base_config
        if do_fuse_silu and use_stage_gemm_configs:
            gemm1_config, _ = get_moe_config(
                tokens_in_chunk,
                gemm_stage="gemm1",
                enable_gemm_fast_path=True,
            )
            if use_int8_bm64:
                gemm1_config["BLOCK_SIZE_M"] = 64
            elif use_int8_mixtral64:
                gemm1_config["BLOCK_SIZE_M"] = 32
            if (
                use_int8_bm64
                and N == 1024
                and 8192 <= tokens_in_chunk <= 32768
                and not apply_router_weight_on_input
                and hidden_states.dtype == torch.bfloat16
                and w1.dtype == torch.int8
                and qcurr_hidden_states.shape == (tokens_in_chunk, 2048)
                and qcurr_hidden_states.is_contiguous()
                and w1.is_contiguous()
                and w1_scale is not None
                and w1_scale.dtype == torch.float32
                and w1_scale.is_contiguous()
                and w1_scale.shape in ((256, 1024), (256, 1024, 1))
                and intermediate_cache2.is_contiguous()
                and not gemm1_config.get("UNFUSE_SILU")
                and not gemm1_config.get("PAIR_GATE_UP_DOT")
            ):
                gemm1_config.update(
                    QWEN_GATE_UP=True,
                    BLOCK_SIZE_N=128,
                    BLOCK_SIZE_K=128,
                    GROUP_SIZE_M=4,
                    num_warps=4,
                    num_stages=4,
                    pipeline="cpasync-mixed",
                )
            # A tuned config may ask to give the fusion back to widen BK.
            if gemm1_config.pop("UNFUSE_SILU", False):
                do_fuse_silu = False
            # Mismatched tile heights silently misread the token sort.
            if gemm1_config["BLOCK_SIZE_M"] != base_config["BLOCK_SIZE_M"]:
                raise ValueError(
                    "gemm1 BLOCK_SIZE_M "
                    f"{gemm1_config['BLOCK_SIZE_M']} must match the base config's "
                    f"{base_config['BLOCK_SIZE_M']}: both read the same token sort"
                )

        if use_small_m_gemv:
            gemm1_config = dict(gemm1_config)
            gemm1_config["METAX_DECODE_GEMV"] = True

        # 2. Dynamically determine the differing parameters based on the fusion flag
        if do_fuse_silu:
            # Output goes directly to cache 2 with adjusted dimensions
            out_cache = intermediate_cache2.view(
                tokens_in_chunk, top_k_num, activation_out_dim
            )
            weights_arg = None
        else:
            # Standard path outputs to cache 1
            out_cache = intermediate_cache1
            # Standard path always passes the weights
            weights_arg = curr_topk_weights

        # 3. Dispatch GEMM1
        dispatch_fused_moe_kernel(
            qcurr_hidden_states,
            w1,
            out_cache,
            a1q_scale,
            w1_scale,
            w1_zp,
            weights_arg,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            apply_router_weight_on_input,
            top_k_num,
            gemm1_config,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            B_bias=w1_bias,
            FUSE_SILU=do_fuse_silu,
        )

        # 4. Apply activation separately if the fused path was not taken
        if not do_fuse_silu:
            apply_moe_activation(
                activation_enum, intermediate_cache2, intermediate_cache1.view(-1, N)
            )

        # 5. Quantize activated intermediate for GEMM2
        qintermediate_cache2, a2q_scale = moe_kernel_quantize_input(
            A=intermediate_cache2,
            A_scale=a2_scale,
            quant_dtype=quant_dtype,
            per_act_token_quant=per_channel_quant,
            block_shape=block_shape,
            ocp_mx_scheme=ocp_mx_scheme,
        )

        if expert_map is not None:
            intermediate_cache3.zero_()

        # Qwen down projection with the existing FP32 weighted reduction.
        # Skip general GEMM2 configuration only for locally sorted routes.
        if (
            use_int8_bm64
            and N == 256
            and defer_router_weight
            and 1024 <= tokens_in_chunk <= 32768
            and global_num_experts == E
            and base_config["BLOCK_SIZE_M"] == 64
            and sorted_token_ids is not None
            and hidden_states.dtype == torch.bfloat16
            and w2.dtype == torch.int8
            and w2.shape == (256, 2048, 128)
            and w2.is_contiguous()
            and w2_scale is not None
            and w2_scale.dtype == torch.float32
            and w2_scale.shape in ((256, 2048), (256, 2048, 1))
            and w2_scale.is_contiguous()
            and qintermediate_cache2.dtype == torch.int8
            and qintermediate_cache2.is_contiguous()
            and a2q_scale.is_contiguous()
            and intermediate_cache3.is_contiguous()
        ):
            block_m, block_n, group_m = 64, 128, 4
            groups = triton.cdiv(sorted_token_ids.numel(), block_m * group_m)
            grid = (groups * group_m * (2048 // block_n),)
            _metax_qwen_int8_down_kernel[grid](
                qintermediate_cache2,
                w2,
                intermediate_cache3,
                a2q_scale,
                w2_scale,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                tokens_in_chunk * top_k_num,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                GROUP_M=group_m,
                num_warps=4,
                num_stages=4,
                pipeline="cpasync",
            )
            moe_sum(
                intermediate_cache3,
                out_hidden_states[begin_chunk_idx:end_chunk_idx],
                curr_topk_weights,
                curr_topk_ids,
                global_num_experts,
            )
            continue

        # 6. Select GEMM2 config and output buffer/reduction path
        gemm2_config = base_config
        if use_stage_gemm_configs:
            gemm2_config, _ = get_moe_config(
                tokens_in_chunk,
                gemm_stage="gemm2",
                enable_gemm_fast_path=True,
            )
        if use_int8_bm64:
            gemm2_config["BLOCK_SIZE_M"] = 64
        elif use_int8_mixtral64:
            gemm2_config["BLOCK_SIZE_M"] = 32
        if use_small_m_gemv:
            gemm2_config = dict(gemm2_config)
            gemm2_config["METAX_DECODE_GEMV"] = True
        defer_router_weight_for_sum = defer_router_weight
        gemm2_output = intermediate_cache3

        gemm2_sorted_token_ids = sorted_token_ids
        gemm2_expert_ids = expert_ids
        gemm2_num_tokens_post_padded = num_tokens_post_padded
        if (
            sorted_token_ids is not None
            and gemm2_config["BLOCK_SIZE_M"] != base_config["BLOCK_SIZE_M"]
        ):
            # Preserve each GEMM's tile choice when they need different sorts.
            (
                gemm2_sorted_token_ids,
                gemm2_expert_ids,
                gemm2_num_tokens_post_padded,
            ) = moe_align_block_size_no_tle(
                curr_topk_ids,
                gemm2_config["BLOCK_SIZE_M"],
                global_num_experts,
                expert_map,
            )

        # 7. Dispatch GEMM2. The contiguous local K=128 down projection
        # fits one dot and signed 32-bit offsets, including padded rows.
        if (
            is_plain_half_config
            and defer_router_weight_for_sum
            and w2_bias is None
            and expert_map is None
            and global_num_experts == E == 256
            and 4096 <= tokens_in_chunk <= 32768
            and top_k_num == 8
            and gemm2_sorted_token_ids is not None
            and gemm2_config["BLOCK_SIZE_M"] == 128
            and qintermediate_cache2.dtype == w2.dtype == torch.bfloat16
            and w2.shape == (256, 2048, 128)
            and w2.is_contiguous()
            and qintermediate_cache2.is_contiguous()
            and gemm2_output.is_contiguous()
            and _get_device_name() == "MetaX_C550"
        ):
            group_m = 8
            groups = triton.cdiv(gemm2_sorted_token_ids.numel(), 128 * group_m)
            # CommonIR layout tuning removes the blocked<->dot operand
            # conversions on this single-K gather/store kernel.
            down_kernel = (
                _metax_layout_tuned_kernel(_metax_bf16_down_k128)
                if _metax_layout_tune_available()
                else _metax_bf16_down_k128
            )
            down_kernel[(groups * group_m * 16,)](
                qintermediate_cache2,
                w2,
                gemm2_output,
                gemm2_sorted_token_ids,
                gemm2_expert_ids,
                gemm2_num_tokens_post_padded,
                tokens_in_chunk * top_k_num,
                GROUP_M=group_m,
                num_warps=4,
                num_stages=1,
            )
        else:
            dispatch_fused_moe_kernel(
                qintermediate_cache2,
                w2,
                gemm2_output,
                a2q_scale,
                w2_scale,
                w2_zp,
                curr_topk_weights,
                gemm2_sorted_token_ids,
                gemm2_expert_ids,
                gemm2_num_tokens_post_padded,
                not apply_router_weight_on_input and not defer_router_weight_for_sum,
                1,
                gemm2_config,
                compute_type=compute_type,
                use_fp8_w8a8=use_fp8_w8a8,
                use_int8_w8a8=use_int8_w8a8,
                use_int8_w8a16=use_int8_w8a16,
                use_int4_w4a16=use_int4_w4a16,
                per_channel_quant=per_channel_quant,
                block_shape=block_shape,
                B_bias=w2_bias,
                FUSE_SILU=False,
                gemm_stage="gemm2",
            )

        # 8. Reduce GEMM2 top-k outputs
        moe_sum(
            intermediate_cache3.view(*intermediate_cache3.size()),
            out_hidden_states[begin_chunk_idx:end_chunk_idx],
            curr_topk_weights if defer_router_weight_for_sum else None,
            curr_topk_ids,
            global_num_experts,
            full_row=bool(
                is_plain_half_config
                and defer_router_weight_for_sum
                and top_k_num == 8
                and K == 2048
                and tokens_in_chunk >= 1024
                and _get_device_name() == "MetaX_C550"
            ),
        )

    return out_hidden_states


def fused_experts_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    ocp_mx_scheme: str | None = None,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused MoE forward with the vLLM fused_experts_impl signature.

    Always allocates and returns a new output tensor.
    """
    return _fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        ocp_mx_scheme=ocp_mx_scheme,
        per_channel_quant=per_channel_quant,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    )
