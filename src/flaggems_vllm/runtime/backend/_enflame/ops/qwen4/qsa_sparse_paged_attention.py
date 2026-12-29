# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

"""Paged sparse QSA attention with packed indices and BF16/FP8 caches."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._enflame.ops.qwen4.qsa import _is_triton_device
from flaggems_vllm.runtime.backend._enflame.ops.qwen4.qsa_attention import (
    _QSA_MIN_BLOCK_M,
)
from flaggems_vllm.runtime.backend._enflame.ops.qwen4.qsa_attention import (
    qsa_sparse_paged_attention as _qsa_sparse_paged_attention_legacy,
)
from flaggems_vllm.runtime.backend._enflame.ops.qwen4.qsa_attention import (
    qsa_sparse_triton_launch_config,
)


@triton.jit
def _qsa_sparse_paged_gqa_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    gate_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_k_dim,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_v_dim,
    stride_indices_row,
    stride_indices_column,
    stride_table_req,
    stride_table_page,
    stride_token_to_req,
    stride_gate_row,
    stride_gate_head,
    stride_gate_dim,
    stride_output_row,
    stride_output_head,
    stride_output_dim,
    num_rows,
    num_cache_blocks,
    num_requests,
    softmax_scale,
    output_scale,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_FP8: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    request = tl.load(token_to_req_ptr + row * stride_token_to_req)
    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, BLOCK_D)
    first_head = kv_head * GROUP_SIZE
    # Packed selection buffer: column TOPK holds the row's valid-entry count.
    valid_count = tl.load(
        indices_ptr + row * stride_indices_row + TOPK * stride_indices_column
    )
    safe_count = tl.minimum(tl.maximum(valid_count, 0), TOPK)
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    column_offsets = tl.arange(0, BLOCK_N)
    score_scale = softmax_scale * 1.4426950408889634

    for start in tl.range(0, TOPK, BLOCK_N):
        columns = start + column_offsets
        valid_column = columns < safe_count
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns * stride_indices_column,
            mask=valid_column,
            other=-1,
        )
        logical_page = tl.maximum(logical_token, 0) // PAGE_SIZE
        page_offset = tl.maximum(logical_token, 0) % PAGE_SIZE
        valid = (
            (row < num_rows)
            & (request >= 0)
            & (request < num_requests)
            & valid_column
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + tl.minimum(tl.maximum(request, 0), num_requests - 1) * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.minimum(tl.maximum(physical_page, 0), num_cache_blocks - 1).to(
            tl.int64
        )
        k_offsets = (
            safe_page[:, None] * stride_k_block
            + page_offset[:, None] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[None, :] * stride_k_dim
        )
        if IS_FP8:
            # uint8 view + native e4m3 bitcast avoids fp8 scalar-other loads.
            k_raw = tl.load(k_cache_ptr + k_offsets)
            keys = k_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        else:
            keys = tl.load(k_cache_ptr + k_offsets).to(tl.float32)
        keys = tl.where(valid[:, None], keys, 0.0)
        scores = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for head in tl.range(0, GROUP_SIZE):
            query = tl.load(
                q_ptr
                + row * stride_q_row
                + (first_head + head) * stride_q_head
                + dim_offsets * stride_q_dim
            ).to(tl.float32)
            head_scores = tl.sum(keys * query[None, :], axis=1)
            scores = tl.where(
                head_offsets[:, None] == head, head_scores[None, :], scores
            )
        scores = scores * score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        v_offsets = (
            safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :] * stride_v_dim
        )
        if IS_FP8:
            v_raw = tl.load(v_cache_ptr + v_offsets)
            values = v_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32).to(tl.float16)
        else:
            values = tl.load(v_cache_ptr + v_offsets)
        values = tl.where(valid[:, None], values, 0.0).to(values.dtype)
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    gate_mask = (
        (row < num_rows)
        & (head_offsets[:, None] < GROUP_SIZE)
        & (dim_offsets[None, :] < HEAD_DIM)
    )
    gate = tl.load(
        gate_ptr
        + row * stride_gate_row
        + (first_head + head_offsets[:, None]) * stride_gate_head
        + dim_offsets[None, :] * stride_gate_dim,
        mask=gate_mask,
        other=0.0,
    ).to(tl.float32)
    # Match the unfused path: round attention output to BF16, gate in FP32.
    output = output.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(gate)
    tl.store(
        output_ptr
        + row * stride_output_row
        + (first_head + head_offsets[:, None]) * stride_output_head
        + dim_offsets[None, :] * stride_output_dim,
        output,
        mask=gate_mask,
    )


def _qsa_sparse_paged_attention_packed(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
) -> torch.Tensor:
    """Run sparse GQA directly over paged BF16 or FP8-e4m3 K/V caches."""
    if not _is_triton_device(q):
        raise NotImplementedError(
            "paged QSA sparse attention requires an accelerator Triton backend"
        )
    q_shape = q.shape
    k_shape = k_cache.shape
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q_shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q_shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] < 2:
        raise ValueError(
            "QSA packed indices need selection columns plus the count column"
        )
    if q_shape[2] != k_shape[3] or q_shape[1] % k_shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q_shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert q.dtype == torch.bfloat16
    assert k_cache.dtype == v_cache.dtype
    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    if is_fp8:
        assert k_scale is not None and v_scale is not None
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
    else:
        assert k_cache.dtype == torch.bfloat16
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    device = q.device
    assert (
        k_cache.device == v_cache.device == device
        and logical_indices.device == block_table.device == device
        and token_to_req.device == device
    )
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if output_gate.numel() != q.numel():
        raise ValueError("QSA output gate must have one value per query element")
    if output_gate.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("QSA output gate must be bfloat16 or float32")
    assert output_gate.device == device
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)

    out_is_caller_provided = out is not None
    if out is None:
        out = torch.empty_like(q)
    else:
        if out.shape != q_shape:
            raise ValueError("QSA sparse output must match its query")
        assert out.dtype == q.dtype and out.device == device
        assert out.stride(2) == 1
    num_rows = q_shape[0]
    if not num_rows:
        return out
    if out_is_caller_provided and out.numel():
        out_storage = out.untyped_storage().data_ptr()
        for tensor in (
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            output_gate,
        ):
            if tensor.untyped_storage().data_ptr() == out_storage:
                raise ValueError(
                    "QSA sparse attention out must not share storage with an input"
                )

    group_size = q_shape[1] // k_shape[2]
    block_m = max(_QSA_MIN_BLOCK_M, triton.next_power_of_2(group_size))
    block_d = max(16, triton.next_power_of_2(head_dim))
    block_n, num_warps, num_stages = qsa_sparse_triton_launch_config(q.device)
    selection_width = logical_indices.shape[1] - 1  # trailing column is the count
    k_arg = k_cache.view(torch.uint8) if is_fp8 else k_cache
    v_arg = v_cache.view(torch.uint8) if is_fp8 else v_cache

    _qsa_sparse_paged_gqa_kernel[(num_rows, k_shape[2])](
        q,
        k_arg,
        v_arg,
        logical_indices,
        block_table,
        token_to_req,
        output_gate_view,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        logical_indices.stride(0),
        logical_indices.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        token_to_req.stride(0),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        output_gate_view.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_rows,
        k_shape[0],
        block_table.shape[0],
        float(softmax_scale),
        float(output_scale),
        TOPK=selection_width,
        PAGE_SIZE=k_shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        IS_FP8=is_fp8,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def qsa_sparse_paged_attention(*args, **kwargs):
    """Dispatch the packed-count ABI and the legacy gate/split ABI."""
    if "output_gate" in kwargs:
        return _qsa_sparse_paged_attention_packed(*args, **kwargs)
    return _qsa_sparse_paged_attention_legacy(*args, **kwargs)


__all__ = ["qsa_sparse_paged_attention"]
