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

"""SM90 B128 E64 clusterless Qwen H2048 projection and top-8.

Each producer publishes one expert shard to a BF16 logits workspace.
The last CTA to arrive for a tile has acquired all shards and splits the
complete rows among its warpgroups. Other CTAs exit without a grid wait.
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
BLOCK_TOKENS: Final = 128
EXPERTS_PER_CTA: Final = 64
LOGICAL_EXPERT_CTAS: Final = 4
BLOCK_K: Final = 128
NUM_K_TILES: Final = HIDDEN // BLOCK_K
PIPE_STAGES: Final = 4
LOGICAL_ROLES: Final = 3
PHYSICAL_WARPS_PER_ROLE: Final = 4
TOKENS_PER_ROUTE_ROUND: Final = LOGICAL_ROLES * PHYSICAL_WARPS_PER_ROLE
NUM_ROUTE_ROUNDS: Final = (
    BLOCK_TOKENS + TOKENS_PER_ROUTE_ROUND - 1
) // TOKENS_PER_ROUTE_ROUND
THREADS_PER_ROLE: Final = 128
TOTAL_THREADS: Final = LOGICAL_ROLES * THREADS_PER_ROLE
LOADER_MAXNREG: Final = 64
MATH_MAXNREG: Final = 224
ROUTE_MAXNREG: Final = 96
KERNEL_MAXNREG: Final = 128
REGISTER_BUDGET: Final = THREADS_PER_ROLE * (
    LOADER_MAXNREG + MATH_MAXNREG + ROUTE_MAXNREG
)
STATE_WORDS_PER_TILE: Final = 16
TICKET_WORD: Final = 4
NUM_PRODUCERS_PER_TILE: Final = LOGICAL_EXPERT_CTAS
SUPPORTED_TOKENS: Final = (4107, 4108, 4138)


PIPE_BYTES_PER_STAGE: Final = EXPERTS_PER_CTA * BLOCK_K * 2 + BLOCK_TOKENS * BLOCK_K * 2
NOMINAL_PIPE_BYTES: Final = PIPE_STAGES * PIPE_BYTES_PER_STAGE

assert (HIDDEN, EXPERTS, TOPK) == (2048, 256, 8)
assert (BLOCK_TOKENS, EXPERTS_PER_CTA, LOGICAL_EXPERT_CTAS) == (128, 64, 4)
assert (BLOCK_K, NUM_K_TILES, PIPE_STAGES) == (128, 16, 4)
assert TOTAL_THREADS == 384
assert (PHYSICAL_WARPS_PER_ROLE, TOKENS_PER_ROUTE_ROUND) == (4, 12)
assert NUM_ROUTE_ROUNDS == 11
assert REGISTER_BUDGET == KERNEL_MAXNREG * TOTAL_THREADS == 49_152
assert STATE_WORDS_PER_TILE * 8 == 128
assert NOMINAL_PIPE_BYTES == 196_608

JIT_EXPERTS = tl.constexpr(EXPERTS)
JIT_BLOCK_TOKENS = tl.constexpr(BLOCK_TOKENS)
JIT_EXPERTS_PER_CTA = tl.constexpr(EXPERTS_PER_CTA)
JIT_LOGICAL_EXPERT_CTAS = tl.constexpr(LOGICAL_EXPERT_CTAS)
JIT_BLOCK_K = tl.constexpr(BLOCK_K)
JIT_NUM_K_TILES = tl.constexpr(NUM_K_TILES)
JIT_PIPE_STAGES = tl.constexpr(PIPE_STAGES)
JIT_TOKENS_PER_ROUTE_ROUND = tl.constexpr(TOKENS_PER_ROUTE_ROUND)
JIT_TOTAL_THREADS = tl.constexpr(TOTAL_THREADS)
JIT_MATH_MAXNREG = tl.constexpr(MATH_MAXNREG)
JIT_ROUTE_MAXNREG = tl.constexpr(ROUTE_MAXNREG)
JIT_STATE_WORDS_PER_TILE = tl.constexpr(STATE_WORDS_PER_TILE)
JIT_TICKET_WORD = tl.constexpr(TICKET_WORD)
JIT_NUM_PRODUCERS_PER_TILE = tl.constexpr(NUM_PRODUCERS_PER_TILE)


@triton.jit
def _route_if_terminal(
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    terminal_smem,
    token_base,
    tokens: tl.constexpr,
    role_id: tl.constexpr,
):
    terminal = tl.load(tle.gpu.local_ptr(terminal_smem, (0,)))
    if terminal != 0:
        route_rows(
            logits_ptr,
            topk_indices_ptr,
            topk_weights_ptr,
            role_id,
            token_base,
            tokens,
            JIT_BLOCK_TOKENS,
            JIT_TOKENS_PER_ROUTE_ROUND,
        )


@triton.jit
def _loader_route(
    writer,
    weight_desc,
    x_desc,
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    terminal_smem,
    logits_ready_barrier,
    route_handoff_barrier,
    expert_base,
    token_base,
    tokens: tl.constexpr,
):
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
            [JIT_BLOCK_TOKENS, JIT_BLOCK_K],
            [token_base, k_base],
        )
        writer.commit(ticket)

    tle.gpu.barrier_wait(logits_ready_barrier)
    tle.gpu.barrier_wait(route_handoff_barrier)
    _route_if_terminal(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        terminal_smem,
        token_base,
        tokens,
        0,
    )


@triton.jit
def _math_arrive_route(
    reader,
    logits_ptr,
    state_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    terminal_smem,
    logits_ready_barrier,
    route_handoff_barrier,
    expert_base,
    token_base,
    token_tile,
    tokens: tl.constexpr,
):
    accumulator = tl.zeros((JIT_EXPERTS_PER_CTA, JIT_BLOCK_TOKENS), dtype=tl.float32)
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

    token = token_base + tl.arange(0, JIT_BLOCK_TOKENS)[:, None]
    expert = expert_base + tl.arange(0, JIT_EXPERTS_PER_CTA)[None, :]
    tl.store(
        logits_ptr + token * JIT_EXPERTS + expert,
        tl.trans(accumulator),
        mask=token < tokens,
    )

    tle.gpu.barrier_wait(logits_ready_barrier)

    ticket_ptr = state_ptr + token_tile * JIT_STATE_WORDS_PER_TILE + JIT_TICKET_WORD
    old_ticket = tl.atomic_add(
        ticket_ptr,
        1,
        sem="acq_rel",
        scope="gpu",
    )
    terminal = (old_ticket % JIT_NUM_PRODUCERS_PER_TILE) + 1 == (
        JIT_NUM_PRODUCERS_PER_TILE
    )
    tl.store(
        tle.gpu.local_ptr(terminal_smem, (0,)),
        terminal.to(tl.int32),
    )
    tle.gpu.barrier_wait(route_handoff_barrier)
    _route_if_terminal(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        terminal_smem,
        token_base,
        tokens,
        1,
    )


@triton.jit
def _route_only(
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    terminal_smem,
    logits_ready_barrier,
    route_handoff_barrier,
    token_base,
    tokens: tl.constexpr,
):
    tle.gpu.barrier_wait(logits_ready_barrier)
    tle.gpu.barrier_wait(route_handoff_barrier)
    _route_if_terminal(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        terminal_smem,
        token_base,
        tokens,
        2,
    )


@triton.jit
def _fused_qwen_h2048_b128_e64_clusterless_kernel(
    weight_desc,
    x_desc,
    logits_ptr,
    state_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    tokens: tl.constexpr,
):
    pid = tl.program_id(0)
    logical_rank = pid % JIT_LOGICAL_EXPERT_CTAS
    token_tile = pid // JIT_LOGICAL_EXPERT_CTAS
    expert_base = logical_rank * JIT_EXPERTS_PER_CTA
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
        name="qwen_h2048_b128_e64_v365",
        weight=weight_smem,
        x=x_smem,
    )
    terminal_smem = tle.gpu.alloc(
        [1],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    logits_ready_barrier = tle.gpu.alloc_barrier(arrive_count=JIT_TOTAL_THREADS)
    route_handoff_barrier = tle.gpu.alloc_barrier(arrive_count=JIT_TOTAL_THREADS)

    tle.gpu.warp_specialize(
        [
            (
                _loader_route,
                (
                    pipe.writer(),
                    weight_desc,
                    x_desc,
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    terminal_smem,
                    logits_ready_barrier,
                    route_handoff_barrier,
                    expert_base,
                    token_base,
                    tokens,
                ),
            ),
            (
                _math_arrive_route,
                (
                    pipe.reader(),
                    logits_ptr,
                    state_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    terminal_smem,
                    logits_ready_barrier,
                    route_handoff_barrier,
                    expert_base,
                    token_base,
                    token_tile,
                    tokens,
                ),
            ),
            (
                _route_only,
                (
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    terminal_smem,
                    logits_ready_barrier,
                    route_handoff_barrier,
                    token_base,
                    tokens,
                ),
            ),
        ],
        [4, 4],
        [JIT_MATH_MAXNREG, JIT_ROUTE_MAXNREG],
    )
