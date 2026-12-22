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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from copy import copy
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops import logprob as _generic_logprob
from flaggems_vllm.runtime.backend._enflame.ops.top_k_per_row_prefill import (
    top_k_per_row_prefill,
)
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.device_info import get_device_capability
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

_TLE_CLUSTER_SUPPORTED = (
    runtime.device.vendor_name == "nvidia"
    and bool(getattr(runtime.device.info, "tle_enabled", False))
    and get_device_capability() >= (9, 0)
    and has_triton_tle_attrs(
        (
            "device_mesh",
            "shard_id",
            "distributed_barrier",
            "remote",
            "gpu.alloc",
            "gpu.local_ptr",
            "gpu.smem",
        ),
        3,
        6,
        0,
    )
)
if _TLE_CLUSTER_SUPPORTED:
    import triton.experimental.tle.language as tle
else:
    tle = None

MAX_LOGPROB_TOKEN_IDS = _generic_logprob.MAX_LOGPROB_TOKEN_IDS
SamplingParams = _generic_logprob.SamplingParams
LogprobsTensors = _generic_logprob.LogprobsTensors
_HAS_TENSOR_LOGPROBS_METADATA = _generic_logprob._HAS_TENSOR_LOGPROBS_METADATA
HAS_VLLM_BUFFERS = _generic_logprob.HAS_VLLM_BUFFERS
StagedWriteTensor = getattr(_generic_logprob, "StagedWriteTensor", None)
UvaBackedTensor = getattr(_generic_logprob, "UvaBackedTensor", None)


class _DeviceBackedTensor:
    def __init__(self, shape, dtype, device):
        self.np = np.zeros(shape, dtype=np.int32)
        self.gpu = torch.empty(shape, dtype=dtype, device=device)

    def stage_write(self, row, offset, values):
        self.np[row, offset : offset + len(values)] = values

    def apply_write(self):
        self.gpu.copy_(torch.from_numpy(self.np))

    def copy_to_uva(self):
        self.apply_write()


HAS_TLE = _TLE_CLUSTER_SUPPORTED

# Upper bound on the topk kernel's per-iteration gather width.
_MAX_TOPK_BLOCK = 1024
ORIGINAL_RANK_BLOCK_SIZE = tl.constexpr(8192)
_BATCH_CLUSTER_THRESHOLD = 59
# SM90 guarantees portable clusters of up to eight blocks.
_SMALL_BATCH_CLUSTER_SIZE = 8
_LARGE_BATCH_CLUSTER_SIZE = 8
_SMALL_BATCH_MESH = (
    tle.device_mesh({"block_cluster": [("cluster_x", _SMALL_BATCH_CLUSTER_SIZE)]})
    if HAS_TLE
    else None
)
_LARGE_BATCH_MESH = (
    tle.device_mesh({"block_cluster": [("cluster_x", _LARGE_BATCH_CLUSTER_SIZE)]})
    if HAS_TLE
    else None
)


def _tuning_configs(name: str):
    configs = runtime.get_tuned_config(name)
    if configs:
        return configs
    meta = {} if name == "logprob_fill_ids" else {"BLOCK_SIZE": 1024}
    return [triton.Config(meta, num_warps=4, num_stages=3)]


@triton.jit
def _topk_log_softmax_kernel(
    output_ptr,
    ranks_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk_ids_stride,
    sampled_token_ids_ptr,
    valid_mask_ptr,
    valid_mask_stride,
    topk,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
    COMPUTE_RANK: tl.constexpr,
    HAS_MASK: tl.constexpr,
    mesh: tl.constexpr,
    CLUSTER_SIZE: tl.constexpr,
):
    req_idx = (tl.program_id(0) // CLUSTER_SIZE).to(tl.int64)
    cluster_rank = tle.shard_id(mesh, "cluster_x")
    row_ptr = logits_ptr + req_idx * logits_stride

    if COMPUTE_RANK:
        sampled_token_id = tl.load(sampled_token_ids_ptr + req_idx)
        sampled_logit = tl.load(row_ptr + sampled_token_id)
        rank = 0

    max_val = float("-inf")
    se = 0.0
    for i in range(cluster_rank * BLOCK_SIZE, vocab_size, CLUSTER_SIZE * BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        valid = block < vocab_size
        logits = tl.load(row_ptr + block, mask=valid, other=float("-inf"))
        if COMPUTE_RANK:
            rank += tl.sum((valid & (logits >= sampled_logit)).to(tl.int32))
        logits = logits.to(tl.float32)
        next_max = tl.maximum(max_val, tl.max(logits))
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        se = se * tl.exp(max_val - safe_max) + tl.sum(
            tl.where(valid, tl.exp(logits - safe_max), 0.0)
        )
        max_val = next_max

    partial_lse = tle.gpu.alloc([2], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    tl.store(tle.gpu.local_ptr(partial_lse, (0,)), max_val)
    tl.store(tle.gpu.local_ptr(partial_lse, (1,)), se)
    if COMPUTE_RANK:
        partial_rank = tle.gpu.alloc(
            [1], dtype=tl.int32, layout=None, scope=tle.gpu.smem
        )
        tl.store(tle.gpu.local_ptr(partial_rank, (0,)), rank)
    tle.distributed_barrier(mesh)

    if cluster_rank == 0:
        merged_max = float("-inf")
        for peer in tl.static_range(CLUSTER_SIZE):
            remote_lse = tle.remote(partial_lse, peer, scope=mesh)
            peer_max = tl.load(tle.gpu.local_ptr(remote_lse, (0,)))
            merged_max = tl.maximum(merged_max, peer_max)

        safe_max = tl.where(merged_max == float("-inf"), 0.0, merged_max)
        merged_se = 0.0
        merged_rank = 0
        for peer in tl.static_range(CLUSTER_SIZE):
            remote_lse = tle.remote(partial_lse, peer, scope=mesh)
            peer_max = tl.load(tle.gpu.local_ptr(remote_lse, (0,)))
            peer_se = tl.load(tle.gpu.local_ptr(remote_lse, (1,)))
            merged_se += peer_se * tl.exp(peer_max - safe_max)
            if COMPUTE_RANK:
                remote_rank = tle.remote(partial_rank, peer, scope=mesh)
                merged_rank += tl.load(tle.gpu.local_ptr(remote_rank, (0,)))
        lse = tl.log(merged_se)

        for j in range(0, topk, TOPK_BLOCK_SIZE):
            k_offset = j + tl.arange(0, TOPK_BLOCK_SIZE)
            k_mask = k_offset < topk
            topk_ids = tl.load(
                topk_ids_ptr + req_idx * topk_ids_stride + k_offset,
                mask=k_mask,
                other=0,
            )
            logits = tl.load(row_ptr + topk_ids, mask=k_mask).to(tl.float32)
            o = logits - merged_max - lse
            if HAS_MASK:
                valid = tl.load(
                    valid_mask_ptr + req_idx * valid_mask_stride + k_offset,
                    mask=k_mask,
                    other=False,
                )
                o = tl.where(valid, o, float("-inf"))
            tl.store(output_ptr + req_idx * topk + k_offset, o, mask=k_mask)

        if COMPUTE_RANK:
            # Match the original rank kernel's padded -inf comparisons.
            padded_tail = (
                vocab_size + ORIGINAL_RANK_BLOCK_SIZE - 1
            ) // ORIGINAL_RANK_BLOCK_SIZE * ORIGINAL_RANK_BLOCK_SIZE - vocab_size
            merged_rank += tl.where(sampled_logit == float("-inf"), padded_tail, 0)
            tl.store(ranks_ptr + req_idx, merged_rank)
    tle.distributed_barrier(mesh)


@triton.jit
def _logits_scores_and_ranks_kernel(
    output_ptr,
    ranks_ptr,
    logits_ptr,
    logits_stride,
    token_ids_ptr,
    token_ids_stride,
    sampled_token_ids_ptr,
    valid_mask_ptr,
    valid_mask_stride,
    num_scores,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    SCORES_BLOCK_SIZE: tl.constexpr,
    HAS_MASK: tl.constexpr,
    mesh: tl.constexpr,
    CLUSTER_SIZE: tl.constexpr,
):
    req_idx = (tl.program_id(0) // CLUSTER_SIZE).to(tl.int64)
    cluster_rank = tle.shard_id(mesh, "cluster_x")
    row_ptr = logits_ptr + req_idx * logits_stride
    sampled_token_id = tl.load(sampled_token_ids_ptr + req_idx)
    sampled_logit = tl.load(row_ptr + sampled_token_id)

    for j in range(
        cluster_rank * SCORES_BLOCK_SIZE,
        num_scores,
        CLUSTER_SIZE * SCORES_BLOCK_SIZE,
    ):
        col = j + tl.arange(0, SCORES_BLOCK_SIZE)
        col_mask = col < num_scores
        token_ids = tl.load(
            token_ids_ptr + req_idx * token_ids_stride + col,
            mask=col_mask,
            other=0,
        )
        scores = tl.load(row_ptr + token_ids, mask=col_mask).to(tl.float32)
        if HAS_MASK:
            valid = tl.load(
                valid_mask_ptr + req_idx * valid_mask_stride + col,
                mask=col_mask,
                other=False,
            )
            scores = tl.where(valid, scores, float("-inf"))
        tl.store(output_ptr + req_idx * num_scores + col, scores, mask=col_mask)

    rank = 0
    for i in range(cluster_rank * BLOCK_SIZE, vocab_size, CLUSTER_SIZE * BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        valid = block < vocab_size
        logits = tl.load(row_ptr + block, mask=valid, other=float("-inf"))
        rank += tl.sum((valid & (logits >= sampled_logit)).to(tl.int32))

    partial_rank = tle.gpu.alloc([1], dtype=tl.int32, layout=None, scope=tle.gpu.smem)
    tl.store(tle.gpu.local_ptr(partial_rank, (0,)), rank)
    tle.distributed_barrier(mesh)
    if cluster_rank == 0:
        merged_rank = 0
        for peer in tl.static_range(CLUSTER_SIZE):
            remote_rank = tle.remote(partial_rank, peer, scope=mesh)
            merged_rank += tl.load(tle.gpu.local_ptr(remote_rank, (0,)))
        # Match the original rank kernel's padded -inf comparisons.
        padded_tail = (
            vocab_size + ORIGINAL_RANK_BLOCK_SIZE - 1
        ) // ORIGINAL_RANK_BLOCK_SIZE * ORIGINAL_RANK_BLOCK_SIZE - vocab_size
        merged_rank += tl.where(sampled_logit == float("-inf"), padded_tail, 0)
        tl.store(ranks_ptr + req_idx, merged_rank)
    tle.distributed_barrier(mesh)


@triton.jit
def _triton_scores_and_ranks_kernel(
    output_ptr,
    ranks_ptr,
    logits_ptr,
    logits_stride,
    token_ids_ptr,
    token_ids_stride,
    sampled_token_ids_ptr,
    valid_mask_ptr,
    valid_mask_stride,
    partials_ptr,
    num_scores,
    vocab_size,
    splits,
    BLOCK_SIZE: tl.constexpr,
    SCORES_BLOCK_SIZE: tl.constexpr,
    COMPUTE_RANK: tl.constexpr,
    COMPUTE_LOGPROBS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    MODE: tl.constexpr,
):
    if MODE == 0:
        req_idx = tl.program_id(0).to(tl.int64)
        split = tl.program_id(1)
        row_ptr = logits_ptr + req_idx * logits_stride

        if COMPUTE_RANK:
            sampled_token_id = tl.load(sampled_token_ids_ptr + req_idx)
            sampled_logit = tl.load(row_ptr + sampled_token_id)
            rank_vec = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

        if COMPUTE_LOGPROBS:
            max_vec = tl.full([BLOCK_SIZE], float("-inf"), tl.float32)
            sum_vec = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        lane = tl.arange(0, BLOCK_SIZE)
        num_blocks = tl.cdiv(vocab_size, BLOCK_SIZE)
        num_iters = (num_blocks - split + splits - 1) // splits
        for it in range(0, num_iters):
            block_idx = split + it * splits
            block = block_idx * BLOCK_SIZE + lane
            valid = block < vocab_size
            logits = tl.load(row_ptr + block, mask=valid, other=float("-inf"))
            if COMPUTE_RANK:
                rank_vec += (valid & (logits >= sampled_logit)).to(tl.int32)
            if COMPUTE_LOGPROBS:
                logits = logits.to(tl.float32)
                next_max = tl.maximum(max_vec, logits)
                safe_next = tl.where(next_max == float("-inf"), 0.0, next_max)
                rescale = tl.where(max_vec == next_max, 1.0, tl.exp(max_vec - next_max))
                sum_vec = sum_vec * rescale + tl.where(
                    valid, tl.exp(logits - safe_next), 0.0
                )
                max_vec = next_max

        if COMPUTE_LOGPROBS:
            part_max = tl.max(max_vec, axis=0)
            safe_part = tl.where(part_max == float("-inf"), 0.0, part_max)
            part_sum = tl.sum(sum_vec * tl.exp(max_vec - safe_part), axis=0)
        else:
            part_max = 0.0
            part_sum = 0.0
        if COMPUTE_RANK:
            part_rank = tl.sum(rank_vec, axis=0).to(tl.float32)
        else:
            part_rank = 0.0
        base = partials_ptr + req_idx * 3 * splits
        tl.store(base + split, part_max)
        tl.store(base + splits + split, part_sum)
        tl.store(base + 2 * splits + split, part_rank)
    elif MODE == 1:
        req_idx = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + req_idx * logits_stride
        base = partials_ptr + req_idx * 3 * splits
        cols = tl.arange(0, 64)
        col_mask = cols < splits

        if COMPUTE_LOGPROBS:
            p_max = tl.load(base + cols, mask=col_mask, other=float("-inf"))
            p_sum = tl.load(base + splits + cols, mask=col_mask, other=0.0)
            global_max = tl.max(p_max, axis=0)
            safe_max = tl.where(global_max == float("-inf"), 0.0, global_max)
            total = tl.sum(p_sum * tl.exp(p_max - safe_max), axis=0)
            lse = tl.log(total)

        for j in range(0, num_scores, SCORES_BLOCK_SIZE):
            offsets = j + tl.arange(0, SCORES_BLOCK_SIZE)
            score_mask = offsets < num_scores
            ids = tl.load(
                token_ids_ptr + req_idx * token_ids_stride + offsets,
                mask=score_mask,
                other=0,
            )
            scores = tl.load(row_ptr + ids, mask=score_mask).to(tl.float32)
            if COMPUTE_LOGPROBS:
                scores = scores - global_max - lse
            if HAS_MASK:
                valid = tl.load(
                    valid_mask_ptr + req_idx * valid_mask_stride + offsets,
                    mask=score_mask,
                    other=False,
                )
                scores = tl.where(valid, scores, float("-inf"))
            tl.store(
                output_ptr + req_idx * num_scores + offsets, scores, mask=score_mask
            )

        if COMPUTE_RANK:
            sampled_token_id = tl.load(sampled_token_ids_ptr + req_idx)
            sampled_logit = tl.load(row_ptr + sampled_token_id)
            p_rank = tl.load(base + 2 * splits + cols, mask=col_mask, other=0.0)
            rank = tl.sum(p_rank, axis=0).to(tl.int64)
            padded_tail = (
                vocab_size + ORIGINAL_RANK_BLOCK_SIZE - 1
            ) // ORIGINAL_RANK_BLOCK_SIZE * ORIGINAL_RANK_BLOCK_SIZE - vocab_size
            rank += tl.where(sampled_logit == float("-inf"), padded_tail, 0)
            tl.store(ranks_ptr + req_idx, rank)
    else:
        req_idx = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + req_idx * logits_stride

        if COMPUTE_RANK:
            sampled_token_id = tl.load(sampled_token_ids_ptr + req_idx)
            sampled_logit = tl.load(row_ptr + sampled_token_id)
            rank_vec = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

        if COMPUTE_LOGPROBS:
            max_vec = tl.full([BLOCK_SIZE], float("-inf"), tl.float32)
            sum_vec = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        lane = tl.arange(0, BLOCK_SIZE)
        for i in range(0, vocab_size, BLOCK_SIZE):
            block = i + lane
            valid = block < vocab_size
            logits = tl.load(row_ptr + block, mask=valid, other=float("-inf"))
            if COMPUTE_RANK:
                rank_vec += (valid & (logits >= sampled_logit)).to(tl.int32)
            if COMPUTE_LOGPROBS:
                logits = logits.to(tl.float32)
                next_max = tl.maximum(max_vec, logits)
                safe_next = tl.where(next_max == float("-inf"), 0.0, next_max)
                rescale = tl.where(max_vec == next_max, 1.0, tl.exp(max_vec - next_max))
                sum_vec = sum_vec * rescale + tl.where(
                    valid, tl.exp(logits - safe_next), 0.0
                )
                max_vec = next_max

        if COMPUTE_LOGPROBS:
            global_max = tl.max(max_vec, axis=0)
            safe_max = tl.where(global_max == float("-inf"), 0.0, global_max)
            total = tl.sum(sum_vec * tl.exp(max_vec - safe_max), axis=0)
            lse = tl.log(total)

        for j in range(0, num_scores, SCORES_BLOCK_SIZE):
            offsets = j + tl.arange(0, SCORES_BLOCK_SIZE)
            score_mask = offsets < num_scores
            ids = tl.load(
                token_ids_ptr + req_idx * token_ids_stride + offsets,
                mask=score_mask,
                other=0,
            )
            scores = tl.load(row_ptr + ids, mask=score_mask).to(tl.float32)
            if COMPUTE_LOGPROBS:
                scores = scores - global_max - lse
            if HAS_MASK:
                valid = tl.load(
                    valid_mask_ptr + req_idx * valid_mask_stride + offsets,
                    mask=score_mask,
                    other=False,
                )
                scores = tl.where(valid, scores, float("-inf"))
            tl.store(
                output_ptr + req_idx * num_scores + offsets, scores, mask=score_mask
            )

        if COMPUTE_RANK:
            rank = tl.sum(rank_vec, axis=0).to(tl.int64)
            padded_tail = (
                vocab_size + ORIGINAL_RANK_BLOCK_SIZE - 1
            ) // ORIGINAL_RANK_BLOCK_SIZE * ORIGINAL_RANK_BLOCK_SIZE - vocab_size
            rank += tl.where(sampled_logit == float("-inf"), padded_tail, 0)
            tl.store(ranks_ptr + req_idx, rank)


def _compute_scores_and_ranks(
    logits,
    token_ids,
    sampled_token_ids,
    token_ranks,
    valid_mask,
    logits_mode,
):
    batch_size, vocab_size = logits.shape
    num_scores = token_ids.shape[1]
    compute_rank = token_ranks is not None
    scores = logits.new_empty((batch_size, num_scores), dtype=torch.float32)
    scores_block_size = min(triton.next_power_of_2(num_scores), _MAX_TOPK_BLOCK)
    block_size = 4096
    num_blocks = triton.cdiv(vocab_size, block_size)
    splits = min(num_blocks, max(1, 48 // max(batch_size, 1)))
    if not logits_mode and batch_size >= 64 and splits == 1 and num_blocks >= 16:
        splits = 3
    partials = (
        logits.new_empty((batch_size, 3, splits), dtype=torch.float32)
        if splits > 1
        else scores
    )
    args = (
        scores,
        token_ranks if compute_rank else scores,
        logits,
        logits.stride(0),
        token_ids,
        token_ids.stride(0),
        sampled_token_ids if compute_rank else token_ids,
        valid_mask if valid_mask is not None else token_ids,
        valid_mask.stride(0) if valid_mask is not None else 0,
        partials,
        num_scores,
        vocab_size,
        splits,
    )
    common = dict(
        BLOCK_SIZE=block_size,
        SCORES_BLOCK_SIZE=scores_block_size,
        COMPUTE_RANK=compute_rank,
        COMPUTE_LOGPROBS=not logits_mode,
        HAS_MASK=valid_mask is not None,
    )
    if splits > 1:
        _triton_scores_and_ranks_kernel[(batch_size, splits)](
            *args,
            MODE=0,
            num_warps=4,
            num_stages=1,
            **common,
        )
        _triton_scores_and_ranks_kernel[(batch_size,)](
            *args,
            MODE=1,
            num_warps=4,
            num_stages=1,
            **common,
        )
    else:
        _triton_scores_and_ranks_kernel[(batch_size,)](
            *args,
            MODE=2,
            num_warps=4,
            num_stages=1,
            **common,
        )
    return scores


def compute_token_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor | None = None,
    token_ranks: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    # NOTE(woosuk): To save GPU memory, we do not materialize the full
    # [batch_size, vocab_size] logprobs tensor. The kernel computes
    # max + logsumexp per row and only emits logprobs at `token_ids`.
    batch_size, vocab_size = logits.shape
    assert (sampled_token_ids is None) == (token_ranks is None)
    num_logprobs = token_ids.shape[1]
    if not HAS_TLE:
        return _compute_scores_and_ranks(
            logits,
            token_ids,
            sampled_token_ids,
            token_ranks,
            valid_mask,
            logits_mode=False,
        )
    logprobs = logits.new_empty((batch_size, num_logprobs), dtype=torch.float32)
    # Cap the kernel's per-iteration width so very large num_logprobs requests
    # stream the gather in bounded-size chunks, avoiding excessive mem use.
    topk_block_size = min(triton.next_power_of_2(num_logprobs), _MAX_TOPK_BLOCK)
    if batch_size < _BATCH_CLUSTER_THRESHOLD:
        cluster_size = _SMALL_BATCH_CLUSTER_SIZE
        mesh = _SMALL_BATCH_MESH
    else:
        cluster_size = _LARGE_BATCH_CLUSTER_SIZE
        mesh = _LARGE_BATCH_MESH
    _tuned_logprob_kernel("logprob_tle_log_softmax", topk_block_size)[(batch_size,)](
        logprobs,
        token_ranks if token_ranks is not None else logprobs,
        logits,
        logits.stride(0),
        token_ids,
        token_ids.stride(0),
        sampled_token_ids if sampled_token_ids is not None else token_ids,
        valid_mask if valid_mask is not None else token_ids,
        valid_mask.stride(0) if valid_mask is not None else 0,
        num_logprobs,
        vocab_size,
        COMPUTE_RANK=token_ranks is not None,
        HAS_MASK=valid_mask is not None,
        mesh=mesh,
        CLUSTER_SIZE=cluster_size,
    )
    return logprobs


@triton.jit
def _pack_descending_sort_key(values, token_ids):
    value_bits: tl.constexpr = 32
    value_mask = tl.full((), (1 << value_bits) - 1, tl.uint32)
    sign_bit = tl.full((), 1 << (value_bits - 1), tl.uint32)
    bits = values.to(tl.uint32, bitcast=True)
    flip = tl.where(bits & sign_bit != 0, value_mask, sign_bit)
    value_key = bits ^ flip
    token_key = value_mask - token_ids.to(tl.uint32)
    return (value_key.to(tl.uint64) << value_bits) | token_key.to(tl.uint64)


@triton.jit
def _token_id_from_sort_key(key):
    value_bits: tl.constexpr = 32
    token_mask = tl.full((), (1 << value_bits) - 1, tl.uint64)
    return (token_mask - (key & token_mask)).to(tl.int64)


@triton.jit
def _value_from_sort_key(key):
    value_bits: tl.constexpr = 32
    value_mask = tl.full((), (1 << value_bits) - 1, tl.uint32)
    sign_bit = tl.full((), 1 << (value_bits - 1), tl.uint32)
    value_key = (key >> value_bits).to(tl.uint32)
    bits = value_key ^ tl.where(value_key & sign_bit != 0, sign_bit, value_mask)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _topk_chunk_candidates_kernel(
    logits_ptr,
    logits_stride,
    candidates_ptr,
    num_chunks,
    vocab_size,
    num_topk,
    sampled_ptr,
    partials_ptr,
    FUSED: tl.constexpr,
    COMPUTE_LOGPROBS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    lane = tl.arange(0, BLOCK_SIZE)
    offsets = chunk * BLOCK_SIZE + lane
    valid = offsets < vocab_size
    values = tl.load(
        logits_ptr + row * logits_stride + offsets,
        mask=valid,
        other=float("-inf"),
    ).to(tl.float32)
    if FUSED:
        row_ptr = logits_ptr + row.to(tl.int64) * logits_stride
        sampled_id = tl.load(sampled_ptr + row)
        sampled_logit = tl.load(row_ptr + sampled_id).to(tl.float32)
        chunk_rank = tl.sum((valid & (values >= sampled_logit)).to(tl.int32), axis=0)
        base = partials_ptr + row * 3 * num_chunks
        tl.store(base + 2 * num_chunks + chunk, chunk_rank.to(tl.float32))
        if COMPUTE_LOGPROBS:
            chunk_max = tl.max(tl.where(valid, values, float("-inf")), axis=0)
            safe_max = tl.where(chunk_max == float("-inf"), 0.0, chunk_max)
            chunk_sum = tl.sum(tl.where(valid, tl.exp(values - safe_max), 0.0), axis=0)
            tl.store(base + chunk, chunk_max)
            tl.store(base + num_chunks + chunk, chunk_sum)
    value_bits: tl.constexpr = 32
    value_mask = tl.full((), (1 << value_bits) - 1, tl.uint32)
    sign_bit = tl.full((), 1 << (value_bits - 1), tl.uint32)
    bits = values.to(tl.uint32, bitcast=True)
    flip = tl.where(bits & sign_bit != 0, value_mask, sign_bit)
    value_key = bits ^ flip
    active = valid
    out_base = candidates_ptr + (row * num_chunks + chunk) * num_topk
    for j in range(0, num_topk):
        active_keys = tl.where(active, value_key, 0)
        best_key = tl.max(active_keys, axis=0)
        best_tok = tl.min(
            tl.where(active & (value_key == best_key), offsets, 2147483647),
            axis=0,
        )
        token_key = value_mask - best_tok.to(tl.uint32)
        packed = (best_key.to(tl.uint64) << value_bits) | token_key.to(tl.uint64)
        tl.store(out_base + j, packed)
        active = active & (offsets != best_tok)


@triton.jit
def _topk_merge_candidates_kernel(
    candidates_ptr,
    output_ptr,
    sampled_ptr,
    logits_ptr,
    logits_stride,
    partials_ptr,
    scores_ptr,
    ranks_ptr,
    num_candidates,
    num_topk,
    vocab_size,
    num_chunks,
    MERGE_SIZE: tl.constexpr,
    PARTIAL_PAD: tl.constexpr,
    PACK_SAMPLED: tl.constexpr,
    FUSED: tl.constexpr,
    COMPUTE_LOGPROBS: tl.constexpr,
):
    row = tl.program_id(0)
    if PACK_SAMPLED:
        tl.store(
            output_ptr + row * (num_topk + 1),
            tl.load(sampled_ptr + row),
        )
    if FUSED:
        row_ptr = logits_ptr + row.to(tl.int64) * logits_stride
        sampled_id = tl.load(sampled_ptr + row)
        sampled_logit = tl.load(row_ptr + sampled_id).to(tl.float32)
        base = partials_ptr + row * 3 * num_chunks
        cols = tl.arange(0, PARTIAL_PAD)
        col_mask = cols < num_chunks
        p_rank = tl.load(base + 2 * num_chunks + cols, mask=col_mask, other=0.0)
        rank = tl.sum(p_rank, axis=0).to(tl.int64)
        padded_tail = (
            vocab_size + ORIGINAL_RANK_BLOCK_SIZE - 1
        ) // ORIGINAL_RANK_BLOCK_SIZE * ORIGINAL_RANK_BLOCK_SIZE - vocab_size
        rank += tl.where(sampled_logit == float("-inf"), padded_tail, 0)
        tl.store(ranks_ptr + row, rank)
        global_max = 0.0
        lse = 0.0
        if COMPUTE_LOGPROBS:
            p_max = tl.load(base + cols, mask=col_mask, other=float("-inf"))
            p_sum = tl.load(base + num_chunks + cols, mask=col_mask, other=0.0)
            global_max = tl.max(p_max, axis=0)
            safe_max = tl.where(global_max == float("-inf"), 0.0, global_max)
            total = tl.sum(p_sum * tl.exp(p_max - safe_max), axis=0)
            lse = tl.log(total)
            sampled_score = sampled_logit - global_max - lse
        else:
            sampled_score = sampled_logit
        tl.store(scores_ptr + row * (num_topk + 1), sampled_score)
    positions = tl.arange(0, MERGE_SIZE)
    candidates = tl.load(
        candidates_ptr + row * num_candidates + positions,
        mask=positions < num_candidates,
        other=0,
    )
    out_base = output_ptr + row * (num_topk + PACK_SAMPLED) + PACK_SAMPLED
    for j in range(0, num_topk):
        selected = tl.max(candidates, axis=0)
        token_id = _token_id_from_sort_key(selected)
        tl.store(out_base + j, token_id)
        if FUSED:
            score = _value_from_sort_key(selected)
            if COMPUTE_LOGPROBS:
                score = score - global_max - lse
            tl.store(scores_ptr + row * (num_topk + 1) + 1 + j, score)
        candidates = tl.where(candidates == selected, 0, candidates)


@triton.jit
def _sort_token_chunks_kernel(
    logits_ptr,
    sampled_ptr,
    logits_stride,
    sorted_keys_ptr,
    partial_lse_ptr,
    sorted_stride,
    vocab_size,
    NUM_CHUNKS: tl.constexpr,
    SORT_CHUNK: tl.constexpr,
    COMPUTE_LSE: tl.constexpr,
    COMPUTE_RANK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * SORT_CHUNK + tl.arange(0, SORT_CHUNK)
    values = tl.load(
        logits_ptr + row * logits_stride + offsets,
        mask=offsets < vocab_size,
        other=float("-inf"),
    ).to(tl.float32)
    if COMPUTE_RANK:
        sampled_id = tl.load(sampled_ptr + row)
        sampled_value = tl.load(logits_ptr + row * logits_stride + sampled_id).to(
            tl.float32
        )
        chunk_rank = tl.sum(
            ((offsets < vocab_size) & (values >= sampled_value)).to(tl.int32)
        )
        tl.store(
            partial_lse_ptr + (row * 3 + 2) * NUM_CHUNKS + chunk,
            chunk_rank,
            mask=chunk < NUM_CHUNKS,
        )
    if COMPUTE_LSE:
        chunk_max = tl.max(values)
        chunk_sum = tl.sum(tl.exp(values - chunk_max))
        tl.store(
            partial_lse_ptr + row * 3 * NUM_CHUNKS + chunk,
            chunk_max,
            mask=chunk < NUM_CHUNKS,
        )
        tl.store(
            partial_lse_ptr + (row * 3 + 1) * NUM_CHUNKS + chunk,
            chunk_sum,
            mask=chunk < NUM_CHUNKS,
        )
    packed = _pack_descending_sort_key(values, offsets)
    packed = tl.where(offsets < vocab_size, packed, 0)
    ordered = tl.sort(packed, descending=True)
    tl.store(
        sorted_keys_ptr + row * sorted_stride + offsets,
        ordered,
    )


@triton.jit
def _merge_four_sorted_runs_kernel(
    source_ptr,
    destination_ptr,
    sorted_stride,
    RUN_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    offsets = tl.arange(0, 4 * RUN_SIZE)
    keys = tl.load(source_ptr + row * sorted_stride + group * 4 * RUN_SIZE + offsets)
    # GCU rejects tt.gather; sort the four runs directly instead of a gather merge.
    merged = tl.sort(keys, descending=True)
    tl.store(
        destination_ptr + row * sorted_stride + group * 4 * RUN_SIZE + offsets,
        merged,
    )


@triton.jit
def _merge_sorted_token_runs_kernel(
    source_ptr,
    destination_ptr,
    output_ptr,
    sampled_ptr,
    logits_ptr,
    logits_stride,
    scores_ptr,
    ranks_ptr,
    partial_lse_ptr,
    sorted_stride,
    vocab_size,
    num_topk,
    RUN_SIZE: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PACK_SAMPLED: tl.constexpr,
    FINAL: tl.constexpr,
    FUSED_LOGITS: tl.constexpr,
    FUSED_LOGPROBS: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    LSE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    positions = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = positions < vocab_size
    pair_start = (positions // (2 * RUN_SIZE)) * (2 * RUN_SIZE)
    first_run = positions - pair_start < RUN_SIZE
    own_start = tl.where(first_run, pair_start, pair_start + RUN_SIZE)
    other_start = tl.where(first_run, pair_start + RUN_SIZE, pair_start)
    own_position = positions - own_start
    other_count = tl.minimum(RUN_SIZE, tl.maximum(vocab_size - other_start, 0))
    key = tl.load(source_ptr + row * sorted_stride + positions, mask=valid, other=0)
    lower = tl.full([BLOCK_SIZE], 0, tl.int32)
    upper = other_count
    for _ in tl.static_range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        other_key = tl.load(
            source_ptr + row * sorted_stride + other_start + middle,
            mask=valid & (middle < other_count),
            other=0,
        )
        greater = (middle < other_count) & (other_key > key)
        lower = tl.where(greater, middle + 1, lower)
        upper = tl.where(greater, upper, middle)
    result_position = pair_start + own_position + lower
    if FINAL:
        token_id = _token_id_from_sort_key(key)
        tl.store(
            output_ptr
            + row * (num_topk + PACK_SAMPLED)
            + PACK_SAMPLED
            + result_position,
            token_id.to(tl.int64),
            mask=valid & (result_position < num_topk),
        )
        if FUSED_LOGITS or FUSED_LOGPROBS:
            score = _value_from_sort_key(key)
            if FUSED_LOGPROBS:
                chunks = tl.arange(0, LSE_BLOCK)
                maxima = tl.load(
                    partial_lse_ptr + row * 3 * NUM_CHUNKS + chunks,
                    mask=chunks < NUM_CHUNKS,
                    other=float("-inf"),
                )
                sums = tl.load(
                    partial_lse_ptr + (row * 3 + 1) * NUM_CHUNKS + chunks,
                    mask=chunks < NUM_CHUNKS,
                    other=0,
                )
                global_max = tl.max(maxima)
                logsumexp = global_max + tl.log(
                    tl.sum(sums * tl.exp(maxima - global_max))
                )
                score -= logsumexp
            tl.store(
                scores_ptr + row * (vocab_size + 1) + 1 + result_position,
                score,
                mask=valid,
            )
        if tl.program_id(1) == 0 and PACK_SAMPLED:
            sampled_id = tl.load(sampled_ptr + row)
            tl.store(output_ptr + row * (num_topk + 1), sampled_id)
            if FUSED_LOGITS or FUSED_LOGPROBS:
                sampled_value = tl.load(
                    logits_ptr + row * logits_stride + sampled_id
                ).to(tl.float32)
                if FUSED_LOGPROBS:
                    tl.store(
                        scores_ptr + row * (vocab_size + 1),
                        sampled_value - logsumexp,
                    )
                else:
                    tl.store(scores_ptr + row * (vocab_size + 1), sampled_value)
                chunks = tl.arange(0, LSE_BLOCK)
                partial_ranks = tl.load(
                    partial_lse_ptr + (row * 3 + 2) * NUM_CHUNKS + chunks,
                    mask=chunks < NUM_CHUNKS,
                    other=0,
                )
                rank = tl.sum(partial_ranks)
                padded_tail = (
                    ORIGINAL_RANK_BLOCK_SIZE - vocab_size % ORIGINAL_RANK_BLOCK_SIZE
                ) % ORIGINAL_RANK_BLOCK_SIZE
                rank += tl.where(sampled_value == float("-inf"), padded_tail, 0)
                tl.store(ranks_ptr + row, rank.to(tl.int64))
    else:
        tl.store(
            destination_ptr + row * sorted_stride + result_position,
            key,
            mask=valid,
        )


@triton.jit
def _unpack_sorted_token_indices_kernel(
    sorted_keys_ptr,
    sorted_stride,
    output_ptr,
    sampled_ptr,
    vocab_size,
    num_topk,
    BLOCK_SIZE: tl.constexpr,
    PACK_SAMPLED: tl.constexpr,
):
    row = tl.program_id(0)
    if PACK_SAMPLED and tl.program_id(1) == 0:
        tl.store(
            output_ptr + row * (num_topk + 1),
            tl.load(sampled_ptr + row),
        )
    offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    keys = tl.load(
        sorted_keys_ptr + row * sorted_stride + offsets,
        mask=offsets < num_topk,
        other=0,
    )
    ids = _token_id_from_sort_key(keys)
    tl.store(
        output_ptr + row * (num_topk + PACK_SAMPLED) + PACK_SAMPLED + offsets,
        ids.to(tl.int64),
        mask=offsets < num_topk,
    )


@triton.jit
def _init_topk_ranges_kernel(
    starts_ptr,
    ends_ptr,
    batch_size,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    rows = tl.arange(0, BLOCK_SIZE)
    tl.store(starts_ptr + rows, 0, mask=rows < batch_size)
    tl.store(ends_ptr + rows, vocab_size, mask=rows < batch_size)


@triton.jit
def _cast_topk_logits_kernel(
    input_ptr,
    output_ptr,
    input_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    values = tl.load(
        input_ptr + row * input_stride + offsets,
        mask=offsets < vocab_size,
        other=0,
    )
    tl.store(
        output_ptr + row * vocab_size + offsets,
        values.to(tl.float32),
        mask=offsets < vocab_size,
    )


@triton.jit
def _sort_selected_topk_indices_kernel(
    logits_ptr,
    logits_stride,
    selected_ptr,
    output_ptr,
    sampled_ptr,
    num_topk,
    SORT_SIZE: tl.constexpr,
    PACK_SAMPLED: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    if SORT_SIZE <= 2048:
        if PACK_SAMPLED and tile_id == 0:
            tl.store(
                output_ptr + row * (num_topk + 1),
                tl.load(sampled_ptr + row),
            )
        positions = tl.arange(0, SORT_SIZE)
        pos_mask = positions < num_topk
        ids = tl.load(
            selected_ptr + row * num_topk + positions,
            mask=pos_mask,
            other=0,
        )
        values = tl.load(
            logits_ptr + row * logits_stride + ids,
            mask=pos_mask,
            other=float("-inf"),
        ).to(tl.float32)
        keys = _pack_descending_sort_key(values, ids)
        keys = tl.where(pos_mask, keys, 0)
        my_positions = tile_id * TILE + tl.arange(0, TILE)
        my_mask = my_positions < num_topk
        my_ids = tl.load(
            selected_ptr + row * num_topk + my_positions,
            mask=my_mask,
            other=0,
        )
        my_values = tl.load(
            logits_ptr + row * logits_stride + my_ids,
            mask=my_mask,
            other=float("-inf"),
        ).to(tl.float32)
        my_keys = _pack_descending_sort_key(my_values, my_ids)
        greater = (keys[None, :] > my_keys[:, None]) & pos_mask[None, :]
        ranks = tl.sum(greater.to(tl.int32), axis=1)
        token_ids = _token_id_from_sort_key(my_keys)
        tl.store(
            output_ptr + row * (num_topk + PACK_SAMPLED) + PACK_SAMPLED + ranks,
            token_ids,
            mask=my_mask,
        )
    else:
        if PACK_SAMPLED:
            tl.store(
                output_ptr + row * (num_topk + 1),
                tl.load(sampled_ptr + row),
            )
        positions = tl.arange(0, SORT_SIZE)
        ids = tl.load(
            selected_ptr + row * num_topk + positions,
            mask=positions < num_topk,
            other=0,
        )
        values = tl.load(
            logits_ptr + row * logits_stride + ids,
            mask=positions < num_topk,
            other=float("-inf"),
        ).to(tl.float32)
        packed = _pack_descending_sort_key(values, ids)
        packed = tl.where(positions < num_topk, packed, 0)
        ordered = tl.sort(packed, descending=True)
        token_ids = _token_id_from_sort_key(ordered)
        tl.store(
            output_ptr + row * (num_topk + PACK_SAMPLED) + PACK_SAMPLED + positions,
            token_ids.to(tl.int64),
            mask=positions < num_topk,
        )


def _topk_indices(
    logits: torch.Tensor,
    k: int,
    sampled_token_ids: torch.Tensor | None = None,
    fused_scores: torch.Tensor | None = None,
    fused_ranks: torch.Tensor | None = None,
    fused_logprobs: bool = False,
) -> torch.Tensor:
    vocab_size = logits.shape[-1]
    if k > vocab_size:
        raise RuntimeError("selected index k out of range")
    pack_sampled = sampled_token_ids is not None
    if k <= 32:
        batch_size = logits.shape[0]
        block_size = (
            4096 if vocab_size > 2048 else max(1024, triton.next_power_of_2(vocab_size))
        )
        num_chunks = triton.cdiv(vocab_size, block_size)
        num_candidates = num_chunks * k
        fused = fused_scores is not None and fused_ranks is not None and pack_sampled
        compute_logprobs = fused and fused_logprobs
        candidates = torch.empty(
            (batch_size, num_candidates),
            dtype=torch.uint64,
            device=logits.device,
        )
        indices = torch.empty(
            (batch_size, k + pack_sampled), dtype=torch.int64, device=logits.device
        )
        sampled_arg = sampled_token_ids if pack_sampled else indices
        partials = (
            torch.empty(
                (batch_size, 3, num_chunks),
                dtype=torch.float32,
                device=logits.device,
            )
            if fused
            else candidates
        )
        scores_arg = fused_scores if fused else indices
        ranks_arg = fused_ranks if fused else indices
        _topk_chunk_candidates_kernel[(batch_size, num_chunks)](
            logits,
            logits.stride(0),
            candidates,
            num_chunks,
            vocab_size,
            k,
            sampled_arg,
            partials,
            FUSED=fused,
            COMPUTE_LOGPROBS=compute_logprobs,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
        _topk_merge_candidates_kernel[(batch_size,)](
            candidates,
            indices,
            sampled_arg,
            logits,
            logits.stride(0),
            partials,
            scores_arg,
            ranks_arg,
            num_candidates,
            k,
            vocab_size,
            num_chunks,
            MERGE_SIZE=triton.next_power_of_2(max(2, num_candidates)),
            PARTIAL_PAD=triton.next_power_of_2(max(2, num_chunks)),
            PACK_SAMPLED=pack_sampled,
            FUSED=fused,
            COMPUTE_LOGPROBS=compute_logprobs,
            num_warps=4,
        )
        return indices
    if k < vocab_size and k <= 16384:
        batch_size = logits.shape[0]
        if logits.dtype == torch.float32:
            selection_logits = logits
        else:
            selection_logits = torch.empty(
                (batch_size, vocab_size), dtype=torch.float32, device=logits.device
            )
            _cast_topk_logits_kernel[(batch_size, triton.cdiv(vocab_size, 1024))](
                logits,
                selection_logits,
                logits.stride(0),
                vocab_size,
                BLOCK_SIZE=1024,
            )
        starts = torch.empty((batch_size,), dtype=torch.int32, device=logits.device)
        ends = torch.empty_like(starts)
        _init_topk_ranges_kernel[(1,)](
            starts,
            ends,
            batch_size,
            vocab_size,
            BLOCK_SIZE=triton.next_power_of_2(batch_size),
        )
        selected = torch.empty((batch_size, k), dtype=torch.int32, device=logits.device)
        indices = torch.empty(
            (batch_size, k + pack_sampled), dtype=torch.int64, device=logits.device
        )
        top_k_per_row_prefill(
            selection_logits,
            starts,
            ends,
            selected,
            batch_size,
            selection_logits.stride(0),
            selection_logits.stride(1),
            k,
        )
        sort_size = triton.next_power_of_2(k)
        rank_tile = 32
        rank_tiles = triton.cdiv(k, rank_tile) if sort_size <= 2048 else 1
        _sort_selected_topk_indices_kernel[(batch_size, rank_tiles)](
            selection_logits,
            selection_logits.stride(0),
            selected,
            indices,
            sampled_token_ids if pack_sampled else indices,
            k,
            SORT_SIZE=sort_size,
            PACK_SAMPLED=pack_sampled,
            TILE=rank_tile,
            num_warps=4 if sort_size <= 2048 else 8,
        )
        return indices
    if k <= vocab_size:
        batch_size = logits.shape[0]
        sort_chunk = 512
        num_chunks = triton.cdiv(vocab_size, sort_chunk)
        padded_chunks = triton.next_power_of_2(num_chunks)
        sorted_stride = padded_chunks * sort_chunk
        partial_lse = (
            torch.empty(
                (batch_size, 3, num_chunks),
                dtype=torch.float32,
                device=logits.device,
            )
            if fused_scores is not None
            else None
        )
        source = torch.empty(
            (batch_size, sorted_stride), dtype=torch.uint64, device=logits.device
        )
        destination = torch.empty_like(source)
        indices = torch.empty(
            (batch_size, k + pack_sampled), dtype=torch.int64, device=logits.device
        )
        _sort_token_chunks_kernel[(batch_size, padded_chunks)](
            logits,
            sampled_token_ids if pack_sampled else logits,
            logits.stride(0),
            source,
            partial_lse if fused_scores is not None else source,
            sorted_stride,
            vocab_size,
            NUM_CHUNKS=num_chunks,
            SORT_CHUNK=sort_chunk,
            COMPUTE_LSE=fused_logprobs,
            COMPUTE_RANK=fused_scores is not None,
            num_warps=8,
        )
        run_size = sort_chunk
        while run_size < sorted_stride:
            final = run_size * 2 >= sorted_stride
            _merge_sorted_token_runs_kernel[(batch_size, triton.cdiv(vocab_size, 256))](
                source,
                destination,
                indices,
                sampled_token_ids if pack_sampled else indices,
                logits,
                logits.stride(0),
                fused_scores if fused_scores is not None else indices,
                fused_ranks if fused_ranks is not None else indices,
                partial_lse if fused_scores is not None else source,
                sorted_stride,
                vocab_size,
                k,
                RUN_SIZE=run_size,
                SEARCH_STEPS=run_size.bit_length() + 1,
                BLOCK_SIZE=256,
                PACK_SAMPLED=pack_sampled,
                FINAL=final,
                FUSED_LOGITS=fused_scores is not None and not fused_logprobs,
                FUSED_LOGPROBS=fused_logprobs,
                NUM_CHUNKS=num_chunks,
                LSE_BLOCK=triton.next_power_of_2(num_chunks),
                num_warps=2,
            )
            if not final:
                source, destination = destination, source
            run_size *= 2
        if sorted_stride == sort_chunk:
            _unpack_sorted_token_indices_kernel[(batch_size, 1)](
                source,
                sorted_stride,
                indices,
                sampled_token_ids if pack_sampled else indices,
                vocab_size,
                k,
                BLOCK_SIZE=sort_chunk,
                PACK_SAMPLED=pack_sampled,
            )
        return indices


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state: "LogprobTokenIdsState | None" = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    if is_tensor and not _HAS_TENSOR_LOGPROBS_METADATA:
        raise NotImplementedError(
            "Tensor cu_num_logits requires vLLM LogprobsTensors with "
            "cu_num_generated_tokens_tensor support"
        )
    assert num_logprobs >= 0
    batch_size, vocab_size = logits.shape
    token_ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
    fused_full = (
        max_per_req_token_ids == 0
        and num_logprobs == vocab_size
        and vocab_size > (1024 if batch_size < _BATCH_CLUSTER_THRESHOLD else 512)
    )
    fused_small = (
        max_per_req_token_ids == 0
        and not fused_full
        and 0 < num_logprobs <= 32
        and batch_size <= 4
    )
    if fused_full:
        scores = logits.new_empty((batch_size, vocab_size + 1), dtype=torch.float32)
    elif fused_small:
        scores = logits.new_empty((batch_size, num_logprobs + 1), dtype=torch.float32)

    if max_per_req_token_ids == 0:
        # Fast path: no request asked for custom logprob_token_ids.
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            fused = fused_full or fused_small
            logprob_token_ids = _topk_indices(
                logits,
                num_logprobs,
                sampled_token_ids,
                scores if fused else None,
                token_ranks if fused else None,
                fused_logprobs=(not logits_mode) if fused else False,
            )
        if not logits_mode and not fused_full and not fused_small:
            scores = compute_token_logprobs(
                logits, logprob_token_ids, sampled_token_ids, token_ranks
            )
    else:
        # Some requests specified logprob_token_ids. Build the [batch_size,
        # 1 + max_cols] token_ids matrix and validity mask on the GPU via a
        # single triton kernel, overriding the topk columns with per-request
        # tokens where applicable.
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None

        if num_logprobs > 0:
            topk_token_ids = _topk_indices(logits, num_logprobs)
        else:
            # This tensor just used as an int32 pointer, data not accessed.
            topk_token_ids = logprob_token_ids_state.token_ids.gpu

        num_cols = max(num_logprobs, max_per_req_token_ids)
        logprob_token_ids = sampled_token_ids.new_empty((batch_size, 1 + num_cols))
        valid_mask = torch.empty_like(logprob_token_ids, dtype=torch.bool)
        _tuned_logprob_kernel("logprob_fill_ids", triton.next_power_of_2(num_cols))[
            (batch_size,)
        ](
            logprob_token_ids,
            logprob_token_ids.stride(0),
            valid_mask,
            valid_mask.stride(0),
            sampled_token_ids,
            topk_token_ids,
            topk_token_ids.stride(0),
            expanded_idx_mapping,
            logprob_token_ids_state.num_token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu.stride(0),
            NUM_TOPK=num_logprobs,
            NUM_COLS=num_cols,
        )
        if not logits_mode:
            scores = compute_token_logprobs(
                logits,
                logprob_token_ids,
                sampled_token_ids,
                token_ranks,
                valid_mask,
            )
    if logits_mode and not fused_full and not fused_small:
        if not HAS_TLE:
            scores = _compute_scores_and_ranks(
                logits,
                logprob_token_ids,
                sampled_token_ids,
                token_ranks,
                valid_mask if max_per_req_token_ids else None,
                logits_mode=True,
            )
        else:
            num_scores = logprob_token_ids.shape[1]
            scores = logits.new_empty((batch_size, num_scores), dtype=torch.float32)
            scores_block_size = min(triton.next_power_of_2(num_scores), _MAX_TOPK_BLOCK)
            if batch_size < _BATCH_CLUSTER_THRESHOLD:
                cluster_size = _SMALL_BATCH_CLUSTER_SIZE
                mesh = _SMALL_BATCH_MESH
            else:
                cluster_size = _LARGE_BATCH_CLUSTER_SIZE
                mesh = _LARGE_BATCH_MESH
            _tuned_logprob_kernel("logprob_tle_logits_ranks", scores_block_size)[
                (batch_size,)
            ](
                scores,
                token_ranks,
                logits,
                logits.stride(0),
                logprob_token_ids,
                logprob_token_ids.stride(0),
                sampled_token_ids,
                valid_mask if max_per_req_token_ids else logprob_token_ids,
                valid_mask.stride(0) if max_per_req_token_ids else 0,
                num_scores,
                vocab_size,
                HAS_MASK=max_per_req_token_ids > 0,
                mesh=mesh,
                CLUSTER_SIZE=cluster_size,
            )
    output_fields = dict(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
    )
    if _HAS_TENSOR_LOGPROBS_METADATA:
        output_fields["cu_num_generated_tokens_tensor"] = (
            cu_num_logits if is_tensor else None
        )
    return LogprobsTensors(**output_fields)


@triton.jit
def _fill_logprob_token_ids_kernel(
    # [batch_size, 1 + num_cols]
    out_token_ids_ptr,
    out_token_ids_stride,
    # [batch_size, 1 + num_cols]
    out_valid_mask_ptr,
    out_valid_mask_stride,
    sampled_token_ids_ptr,  # [batch_size]
    topk_indices_ptr,  # [batch_size, NUM_TOPK] (unused when NUM_TOPK == 0)
    topk_indices_stride,
    expanded_idx_mapping_ptr,  # [batch_size] -> req_state_idx
    num_per_req_token_ids_ptr,  # [max_num_reqs]
    per_req_token_ids_ptr,  # [max_num_reqs, MAX_LOGPROB_TOKEN_IDS]
    per_req_token_ids_stride,
    NUM_TOPK: tl.constexpr,
    NUM_COLS: tl.constexpr,
    PADDED_COLS: tl.constexpr,
):
    batch_idx = tl.program_id(0)

    # Column 0: always the sampled token, always valid.
    sampled = tl.load(sampled_token_ids_ptr + batch_idx)
    tl.store(out_token_ids_ptr + batch_idx * out_token_ids_stride, sampled)
    tl.store(out_valid_mask_ptr + batch_idx * out_valid_mask_stride, 1)

    req_state_idx = tl.load(expanded_idx_mapping_ptr + batch_idx)
    num_custom = tl.load(num_per_req_token_ids_ptr + req_state_idx)

    col = tl.arange(0, PADDED_COLS)
    tid_base = out_token_ids_ptr + batch_idx * out_token_ids_stride + 1
    mask_base = out_valid_mask_ptr + batch_idx * out_valid_mask_stride + 1

    if num_custom > 0:
        # Override topk with per-request custom tokens.
        valid = col < num_custom
        tokens = tl.load(
            per_req_token_ids_ptr + req_state_idx * per_req_token_ids_stride + col,
            mask=valid,
            other=0,
        ).to(tl.int64)
    else:
        # Fill with topk indices (no-op when NUM_TOPK == 0).
        valid = col < NUM_TOPK
        tokens = tl.load(
            topk_indices_ptr + batch_idx * topk_indices_stride + col,
            mask=valid,
            other=0,
        ).to(tl.int64)

    tl.store(tid_base + col, tokens, mask=col < NUM_COLS)
    tl.store(mask_base + col, valid, mask=col < NUM_COLS)


@lru_cache(maxsize=64)
def _tuned_logprob_kernel(name: str, tile_size: int):
    kernel, tile_name, key = {
        "logprob_tle_log_softmax": (
            _topk_log_softmax_kernel,
            "TOPK_BLOCK_SIZE",
            ["vocab_size", "topk", "CLUSTER_SIZE"],
        ),
        "logprob_tle_logits_ranks": (
            _logits_scores_and_ranks_kernel,
            "SCORES_BLOCK_SIZE",
            ["vocab_size", "num_scores", "CLUSTER_SIZE"],
        ),
        "logprob_triton_scores_ranks": (
            _triton_scores_and_ranks_kernel,
            "SCORES_BLOCK_SIZE",
            ["vocab_size", "num_scores", "COMPUTE_LOGPROBS"],
        ),
        "logprob_fill_ids": (
            _fill_logprob_token_ids_kernel,
            "PADDED_COLS",
            ["NUM_COLS", "NUM_TOPK"],
        ),
    }[name]
    configs = []
    for base_config in _tuning_configs(name):
        config = copy(base_config)
        config.kwargs = {**base_config.kwargs, tile_name: tile_size}
        configs.append(config)
    return libentry()(libtuner(configs=configs, key=key)(kernel))


class LogprobTokenIdsState:
    """Per-request override of which token ids' logprobs to return.

    See `SamplingParams.logprob_token_ids`.
    """

    def __init__(self, max_num_reqs: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        if HAS_VLLM_BUFFERS and runtime.device.vendor_name == "nvidia":
            self.num_token_ids = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
            self.token_ids = StagedWriteTensor(
                (max_num_reqs, MAX_LOGPROB_TOKEN_IDS),
                dtype=torch.int32,
                device=device,
            )
        else:
            self.num_token_ids = _DeviceBackedTensor(
                (max_num_reqs,), torch.int32, device
            )
            self.token_ids = _DeviceBackedTensor(
                (max_num_reqs, MAX_LOGPROB_TOKEN_IDS), torch.int32, device
            )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        token_ids = sampling_params.logprob_token_ids
        if not token_ids:
            self.num_token_ids.np[req_idx] = 0
            return
        n = len(token_ids)
        if n > MAX_LOGPROB_TOKEN_IDS:
            raise ValueError(
                f"Too many logprob_token_ids: {n}. The max is {MAX_LOGPROB_TOKEN_IDS}."
            )
        self.num_token_ids.np[req_idx] = n
        self.token_ids.stage_write(req_idx, 0, token_ids)

    def apply_staged_writes(self) -> None:
        self.num_token_ids.copy_to_uva()
        self.token_ids.apply_write()

    def max_num_token_ids(self, idx_mapping_np: np.ndarray) -> int:
        return int(self.num_token_ids.np[idx_mapping_np].max(initial=0))
