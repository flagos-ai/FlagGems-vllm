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

"""Qwen-H2048 small-token E64/S4 cluster-4 kernels.

The five shapes through T=2048 use the prepared-generic direct leaf: one TMA
role and one WGMMA role, with the math role routing its share of rows after
a four-producer cluster barrier.  T=3104 is
the CUDA heuristic boundary and uses a distinct compile-time pipeline leaf
with one dedicated routing role.  The two JIT definitions intentionally do
not share a runtime device branch.

Both leaves materialize FP32 accumulators, apply Qwen's BF16 producer boundary
when storing logits for the shared stable softmax/top-8 row helper, and launch
exactly one fused device kernel.  No padding, arbitrary-T admission, or
fallback is provided.
"""

from __future__ import annotations

from typing import Final

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from .sm90_softmax_e256_routing_helpers import route_rows

HIDDEN: Final = 2048
EXPERTS: Final = 256
TOPK: Final = 8
# The pipelined leaf always uses B128. Direct launches read the TMA tile.
BLOCK_TOKENS: Final = 128
EXPERTS_PER_CTA: Final = 64
CLUSTER_SIZE: Final = 4
BLOCK_K: Final = 128
NUM_K_TILES: Final = HIDDEN // BLOCK_K
PIPE_STAGES: Final = 4
STATE_WORDS_PER_TILE: Final = 16
TICKET_WORD: Final = 4
READY_WORD: Final = 12
NUM_PRODUCERS_PER_TILE: Final = CLUSTER_SIZE
DIRECT_TOKENS: Final = (1034, 1035, 1036, 1352, 2048)
PIPELINE_TOKENS: Final = (3104,)
SUPPORTED_TOKENS: Final = DIRECT_TOKENS + PIPELINE_TOKENS
OWNER_TOKENS_PER_RANK: Final = BLOCK_TOKENS // CLUSTER_SIZE

THREADS_PER_ROLE: Final = 128
PHYSICAL_WARPS_PER_ROLE: Final = THREADS_PER_ROLE // 32
TOKENS_PER_ROUTE_ROUND: Final = CLUSTER_SIZE * PHYSICAL_WARPS_PER_ROLE
NUM_ROUTE_ROUNDS: Final = BLOCK_TOKENS // TOKENS_PER_ROUTE_ROUND
DIRECT_ROLES: Final = 2
PIPELINE_ROLES: Final = 3
DIRECT_THREADS: Final = DIRECT_ROLES * THREADS_PER_ROLE
PIPELINE_THREADS: Final = PIPELINE_ROLES * THREADS_PER_ROLE
MATH_MAXNREG: Final = 224
ROUTE_MAXNREG: Final = 96
KERNEL_MAXNREG: Final = 128
DIRECT_REGISTER_BUDGET: Final = THREADS_PER_ROLE * (32 + MATH_MAXNREG)
PIPELINE_REGISTER_BUDGET: Final = THREADS_PER_ROLE * (64 + MATH_MAXNREG + ROUTE_MAXNREG)
PIPE_BYTES_PER_STAGE: Final = EXPERTS_PER_CTA * BLOCK_K * 2 + BLOCK_TOKENS * BLOCK_K * 2
NOMINAL_PIPE_BYTES: Final = PIPE_STAGES * PIPE_BYTES_PER_STAGE

assert SUPPORTED_TOKENS == (1034, 1035, 1036, 1352, 2048, 3104)
assert (HIDDEN, EXPERTS, TOPK) == (2048, 256, 8)
assert (BLOCK_TOKENS, EXPERTS_PER_CTA, CLUSTER_SIZE) == (128, 64, 4)
assert (BLOCK_K, NUM_K_TILES, PIPE_STAGES) == (128, 16, 4)
assert OWNER_TOKENS_PER_RANK == 32
assert (PHYSICAL_WARPS_PER_ROLE, TOKENS_PER_ROUTE_ROUND) == (4, 16)
assert NUM_ROUTE_ROUNDS == 8
assert (DIRECT_THREADS, PIPELINE_THREADS) == (256, 384)
assert NOMINAL_PIPE_BYTES == 196_608
assert STATE_WORDS_PER_TILE * 8 == 128

JIT_EXPERTS = tl.constexpr(EXPERTS)
JIT_BLOCK_TOKENS = tl.constexpr(BLOCK_TOKENS)
JIT_EXPERTS_PER_CTA = tl.constexpr(EXPERTS_PER_CTA)
JIT_CLUSTER_SIZE = tl.constexpr(CLUSTER_SIZE)
JIT_BLOCK_K = tl.constexpr(BLOCK_K)
JIT_NUM_K_TILES = tl.constexpr(NUM_K_TILES)
JIT_PIPE_STAGES = tl.constexpr(PIPE_STAGES)
JIT_STATE_WORDS_PER_TILE = tl.constexpr(STATE_WORDS_PER_TILE)
JIT_TICKET_WORD = tl.constexpr(TICKET_WORD)
JIT_READY_WORD = tl.constexpr(READY_WORD)
JIT_NUM_PRODUCERS_PER_TILE = tl.constexpr(NUM_PRODUCERS_PER_TILE)
JIT_TOKENS_PER_ROUTE_ROUND = tl.constexpr(TOKENS_PER_ROUTE_ROUND)
JIT_MATH_MAXNREG = tl.constexpr(MATH_MAXNREG)
JIT_ROUTE_MAXNREG = tl.constexpr(ROUTE_MAXNREG)

CLUSTER4_MESH = tle.device_mesh(
    tle.MeshConfig(block_cluster=[("cluster_x", CLUSTER_SIZE)])
)


@triton.jit
def _loader_role(writer, weight_desc, x_desc, expert_base, token_base):
    for ticket in tl.range(0, JIT_NUM_K_TILES):
        slot = writer.acquire(ticket)
        k_base = ticket * JIT_BLOCK_K
        tle.gpu.copy(
            weight_desc,
            slot.weight,
            [JIT_EXPERTS_PER_CTA, JIT_BLOCK_K],
            [expert_base, k_base],
        )
        tle.gpu.copy(
            x_desc,
            slot.x,
            [x_desc.block_shape[0], JIT_BLOCK_K],
            [token_base, k_base],
        )
        writer.commit(ticket)


@triton.jit
def _loader_direct_role(
    writer,
    weight_desc,
    x_desc,
    expert_base,
    token_base,
):
    _loader_role(writer, weight_desc, x_desc, expert_base, token_base)
    # CUDA v014c's direct leaf has both resident roles participate in the
    # hardware cluster barrier after the final score slice is published.
    tle.distributed_barrier()


@triton.jit
def _gemm_store(
    reader,
    logits_ptr,
    expert_base,
    token_base,
    tokens: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    accumulator = tl.zeros((JIT_EXPERTS_PER_CTA, BLOCK_M), dtype=tl.float32)
    first = reader.wait(0)
    accumulator = tle.gpu.wgmma(
        first.slot.weight,
        first.slot.x,
        accumulator,
        trans_b=True,
    )
    for ticket in tl.range(1, JIT_NUM_K_TILES):
        stage = reader.wait(ticket)
        accumulator = tle.gpu.wgmma(
            stage.slot.weight,
            stage.slot.x,
            accumulator,
            trans_b=True,
        )
        accumulator = tle.gpu.wgmma_wait(1, accumulator)
        reader.release(ticket - 1)
    accumulator = tle.gpu.wgmma_wait(0, accumulator)
    reader.release(JIT_NUM_K_TILES - 1)

    token = token_base + tl.arange(0, BLOCK_M)[:, None]
    expert = expert_base + tl.arange(0, JIT_EXPERTS_PER_CTA)[None, :]
    tl.store(
        logits_ptr + token * JIT_EXPERTS + expert,
        tl.trans(accumulator),
        mask=token < tokens,
    )


@triton.jit
def _publish_ticket_target(
    state_ptr,
    token_tile,
):
    state_base = token_tile * JIT_STATE_WORDS_PER_TILE
    ticket_ptr = state_ptr + state_base + JIT_TICKET_WORD
    ready_ptr = state_ptr + state_base + JIT_READY_WORD
    old_ticket = tl.atomic_add(ticket_ptr, 1, sem="release", scope="gpu")
    epoch_offset = old_ticket % JIT_NUM_PRODUCERS_PER_TILE
    target = old_ticket + (JIT_NUM_PRODUCERS_PER_TILE - epoch_offset)
    published_ticket = old_ticket + 1
    if epoch_offset + 1 == JIT_NUM_PRODUCERS_PER_TILE:
        acquired = tl.atomic_add(ticket_ptr, 0, sem="acquire", scope="gpu")
        while acquired != published_ticket:
            acquired = tl.atomic_add(ticket_ptr, 0, sem="acquire", scope="gpu")
        tl.atomic_xchg(ready_ptr, acquired, sem="release", scope="gpu")
    return target


@triton.jit
def _wait_target(
    state_ptr,
    token_tile,
    target,
):
    ready_ptr = state_ptr + token_tile * JIT_STATE_WORDS_PER_TILE + JIT_READY_WORD
    observed = tl.atomic_add(ready_ptr, 0, sem="acquire", scope="gpu")
    while observed != target:
        observed = tl.atomic_add(ready_ptr, 0, sem="acquire", scope="gpu")


@triton.jit
def _math_direct_role(
    reader,
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    rank,
    expert_base,
    token_base,
    tokens: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    _gemm_store(reader, logits_ptr, expert_base, token_base, tokens, BLOCK_M)
    tle.distributed_barrier()
    route_rows(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        rank,
        token_base,
        tokens,
        BLOCK_M,
        JIT_TOKENS_PER_ROUTE_ROUND,
    )


@triton.jit
def _math_pipeline_role(
    reader,
    logits_ptr,
    state_ptr,
    target_smem,
    publish_barrier,
    route_start_barrier,
    token_tile,
    expert_base,
    token_base,
    tokens: tl.constexpr,
):
    _gemm_store(reader, logits_ptr, expert_base, token_base, tokens, JIT_BLOCK_TOKENS)
    tle.gpu.barrier_wait(publish_barrier)
    target = _publish_ticket_target(state_ptr, token_tile)
    tl.store(tle.gpu.local_ptr(target_smem, (0,)), target)
    tle.gpu.barrier_wait(route_start_barrier)


@triton.jit
def _pipeline_route_role(
    logits_ptr,
    state_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    target_smem,
    route_start_barrier,
    token_tile,
    rank,
    token_base,
    tokens: tl.constexpr,
):
    tle.gpu.barrier_wait(route_start_barrier)
    target = tl.load(tle.gpu.local_ptr(target_smem, (0,)))
    _wait_target(state_ptr, token_tile, target)
    route_rows(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        rank,
        token_base,
        tokens,
        JIT_BLOCK_TOKENS,
        JIT_TOKENS_PER_ROUTE_ROUND,
    )


@triton.jit
def _fused_qwen_h2048_v014c_direct_kernel(
    weight_desc,
    x_desc,
    logits_ptr,
    state_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    tokens: tl.constexpr,
    mesh: tl.constexpr,
):
    BLOCK_M: tl.constexpr = x_desc.block_shape[0]
    pid = tl.program_id(0)
    rank = tle.shard_id(mesh, "cluster_x")
    token_tile = pid // JIT_CLUSTER_SIZE
    expert_base = rank * JIT_EXPERTS_PER_CTA
    token_base = token_tile * BLOCK_M

    weight_smem = tle.gpu.alloc(
        [JIT_PIPE_STAGES, JIT_EXPERTS_PER_CTA, JIT_BLOCK_K],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    x_smem = tle.gpu.alloc(
        [JIT_PIPE_STAGES, BLOCK_M, JIT_BLOCK_K],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    pipe = tle.pipe(
        capacity=JIT_PIPE_STAGES,
        scope="cta",
        name="qwen_h2048_v014c_b128_e64_direct_v366",
        weight=weight_smem,
        x=x_smem,
    )
    tle.gpu.warp_specialize(
        [
            (
                _loader_direct_role,
                (pipe.writer(), weight_desc, x_desc, expert_base, token_base),
            ),
            (
                _math_direct_role,
                (
                    pipe.reader(),
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    rank,
                    expert_base,
                    token_base,
                    tokens,
                    BLOCK_M,
                ),
            ),
        ],
        [4],
        [JIT_MATH_MAXNREG],
    )


@triton.jit
def _fused_qwen_h2048_v014c_pipeline_kernel(
    weight_desc,
    x_desc,
    logits_ptr,
    state_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    tokens: tl.constexpr,
    mesh: tl.constexpr,
):
    pid = tl.program_id(0)
    rank = tle.shard_id(mesh, "cluster_x")
    token_tile = pid // JIT_CLUSTER_SIZE
    expert_base = rank * JIT_EXPERTS_PER_CTA
    token_base = token_tile * JIT_BLOCK_TOKENS

    weight_smem = tle.gpu.alloc(
        [JIT_PIPE_STAGES, JIT_EXPERTS_PER_CTA, JIT_BLOCK_K],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    x_smem = tle.gpu.alloc(
        [JIT_PIPE_STAGES, JIT_BLOCK_TOKENS, JIT_BLOCK_K],
        dtype=tl.bfloat16,
        layout=None,
        scope=tle.gpu.smem,
    )
    pipe = tle.pipe(
        capacity=JIT_PIPE_STAGES,
        scope="cta",
        name="qwen_h2048_v014c_b128_e64_pipeline_v366",
        weight=weight_smem,
        x=x_smem,
    )
    target_smem = tle.gpu.alloc(
        [1],
        dtype=tl.int64,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    publish_barrier = tle.gpu.alloc_barrier(arrive_count=128)
    route_start_barrier = tle.gpu.alloc_barrier(arrive_count=256)
    tle.gpu.warp_specialize(
        [
            (
                _loader_role,
                (pipe.writer(), weight_desc, x_desc, expert_base, token_base),
            ),
            (
                _math_pipeline_role,
                (
                    pipe.reader(),
                    logits_ptr,
                    state_ptr,
                    target_smem,
                    publish_barrier,
                    route_start_barrier,
                    token_tile,
                    expert_base,
                    token_base,
                    tokens,
                ),
            ),
            (
                _pipeline_route_role,
                (
                    logits_ptr,
                    state_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    target_smem,
                    route_start_barrier,
                    token_tile,
                    rank,
                    token_base,
                    tokens,
                ),
            ),
        ],
        [4, 4],
        [JIT_MATH_MAXNREG, JIT_ROUTE_MAXNREG],
    )
