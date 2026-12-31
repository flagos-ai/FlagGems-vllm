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

"""Flattened exact-shape Qwen H4096 MegaGate TLE leaf."""

from __future__ import annotations

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from .routing_primitives import subwarp8_sum_f32 as routing__subwarp8_sum_f32
from .routing_primitives import warp_bf16_topk
from .routing_primitives import warp_broadcast_f32 as routing__warp_broadcast_f32

large_common__HIDDEN = 4096
large_common__EXPERTS_PER_CTA = 64
large_common__BLOCK_K = 128
large_common__NUM_K_TILES = large_common__HIDDEN // large_common__BLOCK_K
large_common__JIT_EXPERTS_PER_CTA = tl.constexpr(large_common__EXPERTS_PER_CTA)
large_common__JIT_BLOCK_K = tl.constexpr(large_common__BLOCK_K)
large_common__JIT_NUM_K_TILES = tl.constexpr(large_common__NUM_K_TILES)


@triton.jit
def large_common__stage4_loader_role(
    writer,
    weight_desc,
    x_desc,
    expert_base,
    token_base,
    block_tokens: tl.constexpr,
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    rank,
    tokens: tl.constexpr,
):
    """v164/v196 serial loader specialized from H5120 to H4096."""
    for ticket in tl.range(0, large_common__JIT_NUM_K_TILES):
        slot = writer.acquire(ticket)
        k_offset = ticket * large_common__JIT_BLOCK_K
        tle.gpu.copy(
            weight_desc,
            slot.weight,
            [large_common__JIT_EXPERTS_PER_CTA, large_common__JIT_BLOCK_K],
            [expert_base, k_offset],
        )
        tle.gpu.copy(
            x_desc,
            slot.x,
            [block_tokens, large_common__JIT_BLOCK_K],
            [token_base, k_offset],
        )
        writer.commit(ticket)
    tle.distributed_barrier()
    # Both warpgroups see the same published rows. The loader takes
    # the second half of each round after it retires the final TMA.
    v371__v014_route_packed_runtime_owner_masked(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        token_base,
        rank + v371__JIT_V014_CLUSTER_SIZE,
        tokens,
    )


v371__EXPERTS = 512
v371__TOPK = 10
v371__BLOCK_TOKENS = 128
v371__EXPERTS_PER_CTA = 64
v371__BLOCK_K = 128
v371__NUM_K_TILES = 32
v371__PIPE_STAGES = 4
v371__V014_CLUSTER_SIZE = 8
v371__V014_MATH_MAXNREG = 240
v371__V014_KERNEL_MAXNREG = v371__V014_MATH_MAXNREG
v371__V014_ROUTING_WARPS = 4
v371__V014_TOKENS_PER_OWNER_ROUND = (
    2 * v371__V014_CLUSTER_SIZE * v371__V014_ROUTING_WARPS
)
v371__V014_OWNER_ROUNDS = v371__BLOCK_TOKENS // v371__V014_TOKENS_PER_OWNER_ROUND
v371__JIT_EXPERTS = tl.constexpr(v371__EXPERTS)
v371__JIT_TOPK = tl.constexpr(v371__TOPK)
v371__JIT_BLOCK_TOKENS = tl.constexpr(v371__BLOCK_TOKENS)
v371__JIT_EXPERTS_PER_CTA = tl.constexpr(v371__EXPERTS_PER_CTA)
v371__JIT_BLOCK_K = tl.constexpr(v371__BLOCK_K)
v371__JIT_NUM_K_TILES = tl.constexpr(v371__NUM_K_TILES)
v371__JIT_PIPE_STAGES = tl.constexpr(v371__PIPE_STAGES)
v371__JIT_V014_CLUSTER_SIZE = tl.constexpr(v371__V014_CLUSTER_SIZE)
v371__JIT_V014_ROUTING_WARPS = tl.constexpr(v371__V014_ROUTING_WARPS)
v371__JIT_V014_TOKENS_PER_OWNER_ROUND = tl.constexpr(v371__V014_TOKENS_PER_OWNER_ROUND)
v371__JIT_V014_OWNER_ROUNDS = tl.constexpr(v371__V014_OWNER_ROUNDS)
v371__JIT_V014_MATH_MAXNREG = tl.constexpr(v371__V014_MATH_MAXNREG)


@triton.jit
def v371__v014_route_packed_runtime_owner_masked(
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    token_base,
    rank,
    tokens: tl.constexpr,
):
    """CUDA-v014 cluster8 packed owner with a masked residue tile."""
    route = tl.arange(0, 128)
    routing_warp = route // 32
    lane = route % 32
    first_owned_token = token_base + rank * v371__JIT_V014_ROUTING_WARPS
    remaining_owned_tokens = tl.maximum(tokens - first_owned_token, 0)
    active_owner_rounds = tl.minimum(
        (remaining_owned_tokens + v371__JIT_V014_TOKENS_PER_OWNER_ROUND - 1)
        // v371__JIT_V014_TOKENS_PER_OWNER_ROUND,
        v371__JIT_V014_OWNER_ROUNDS,
    )
    for owner_round in tl.range(0, active_owner_rounds):
        local_token = (
            rank * v371__JIT_V014_ROUTING_WARPS
            + routing_warp
            + owner_round * v371__JIT_V014_TOKENS_PER_OWNER_ROUND
        )
        global_token = token_base + local_token
        valid_token = global_token < tokens
        safe_token = tl.where(valid_token, global_token, token_base)
        score_row = safe_token * v371__JIT_EXPERTS
        selected_for_lane, selected_logit = warp_bf16_topk(
            logits_ptr + score_row, lane, v371__JIT_EXPERTS, v371__JIT_TOPK
        )
        valid_output = lane < v371__JIT_TOPK
        top1 = routing__warp_broadcast_f32(
            selected_logit, tl.zeros((128,), dtype=tl.uint32)
        )
        has_finite_input = top1 != -float("inf")
        selected_exp = tl.where(
            valid_output & has_finite_input, libdevice.exp(selected_logit - top1), 0.0
        )
        partial = routing__subwarp8_sum_f32(selected_exp)
        denominator = routing__warp_broadcast_f32(
            partial, tl.zeros((128,), dtype=tl.uint32)
        )
        denominator += routing__warp_broadcast_f32(
            partial, tl.full((128,), 8, dtype=tl.uint32)
        )
        denominator += 1e-20
        output_offset = safe_token * v371__JIT_TOPK + lane
        store_mask = valid_token & valid_output
        tl.store(topk_indices_ptr + output_offset, selected_for_lane, mask=store_mask)
        tl.store(
            topk_weights_ptr + output_offset,
            selected_exp / denominator,
            mask=store_mask,
        )


@triton.jit
def v371__v014_math_and_route_role(
    reader,
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    token_base,
    expert_base,
    rank,
    tokens: tl.constexpr,
):
    """Retain the v014 B128/E64 producer and share routing with the loader."""
    accumulator = tl.zeros(
        (v371__JIT_EXPERTS_PER_CTA, v371__JIT_BLOCK_TOKENS), dtype=tl.float32
    )
    first = reader.wait(0)
    accumulator = tle.gpu.wgmma(
        first.slot.weight, first.slot.x, accumulator, trans_b=True
    )
    for ticket in tl.range(1, v371__JIT_NUM_K_TILES):
        stage = reader.wait(ticket)
        accumulator = tle.gpu.wgmma(
            stage.slot.weight, stage.slot.x, accumulator, trans_b=True
        )
        accumulator = tle.gpu.wgmma_wait(1, accumulator)
        reader.release(ticket - 1)
    accumulator = tle.gpu.wgmma_wait(0, accumulator)
    reader.release(v371__JIT_NUM_K_TILES - 1)
    token = token_base + tl.arange(0, v371__JIT_BLOCK_TOKENS)[:, None]
    expert = expert_base + tl.arange(0, v371__JIT_EXPERTS_PER_CTA)[None, :]
    bounded = tl.trans(accumulator).to(tl.bfloat16)
    tl.store(
        logits_ptr + token * v371__JIT_EXPERTS + expert, bounded, mask=token < tokens
    )
    tle.distributed_barrier()
    v371__v014_route_packed_runtime_owner_masked(
        logits_ptr, topk_indices_ptr, topk_weights_ptr, token_base, rank, tokens
    )


@triton.jit
def v371__fused_qwen_h4096_b128_e64_v014_cluster8_kernel(
    weight_desc,
    x_desc,
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    mesh: tl.constexpr,
    tokens: tl.constexpr,
):
    pid = tl.program_id(0)
    rank = tle.shard_id(mesh, "cluster_x")
    token_tile = pid // v371__JIT_V014_CLUSTER_SIZE
    token_base = token_tile * v371__JIT_BLOCK_TOKENS
    expert_base = rank * v371__JIT_EXPERTS_PER_CTA
    weight = tle.gpu.alloc(
        [v371__JIT_PIPE_STAGES, v371__JIT_EXPERTS_PER_CTA, v371__JIT_BLOCK_K],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    x_smem = tle.gpu.alloc(
        [v371__JIT_PIPE_STAGES, v371__JIT_BLOCK_TOKENS, v371__JIT_BLOCK_K],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    pipe = tle.pipe(
        capacity=v371__JIT_PIPE_STAGES,
        scope="cta",
        name="qwen_h4096_b128_e64_v014_cluster8_v371",
        readers=("math",),
        weight=weight,
        x=x_smem,
    )
    tle.gpu.warp_specialize(
        [
            (
                large_common__stage4_loader_role,
                (
                    pipe.writer(),
                    weight_desc,
                    x_desc,
                    expert_base,
                    token_base,
                    v371__JIT_BLOCK_TOKENS,
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    rank,
                    tokens,
                ),
            ),
            (
                v371__v014_math_and_route_role,
                (
                    pipe.reader(name="math", fields=("weight", "x")),
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    token_base,
                    expert_base,
                    rank,
                    tokens,
                ),
            ),
        ],
        [4],
        [v371__JIT_V014_MATH_MAXNREG],
    )


KERNEL = v371__fused_qwen_h4096_b128_e64_v014_cluster8_kernel
MAXNREG = v371__V014_KERNEL_MAXNREG
MESH = tle.device_mesh(tle.MeshConfig(block_cluster=[("cluster_x", 8)]))
SOURCE_LEAF = "v371"
__all__ = ["KERNEL", "MAXNREG", "MESH", "SOURCE_LEAF"]
