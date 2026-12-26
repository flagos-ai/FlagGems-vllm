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

"""SM90 B80 E128 clusterless Qwen H2048 projection and top-8.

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
BLOCK_TOKENS: Final = 80
EXPERTS_PER_CTA: Final = 128
EXPERTS_PER_MATH: Final = 64
LOGICAL_EXPERT_CTAS: Final = 2
BLOCK_K: Final = 128
NUM_K_TILES: Final = HIDDEN // BLOCK_K
PIPE_STAGES: Final = 4
LOGICAL_ROLES: Final = 4
THREADS_PER_ROLE: Final = 128
TOTAL_THREADS: Final = 512
PHYSICAL_WARPS_PER_ROLE: Final = THREADS_PER_ROLE // 32
TOKENS_PER_ROUTE_ROUND: Final = LOGICAL_ROLES * PHYSICAL_WARPS_PER_ROLE
NUM_ROUTE_ROUNDS: Final = (
    BLOCK_TOKENS + TOKENS_PER_ROUTE_ROUND - 1
) // TOKENS_PER_ROUTE_ROUND
# TLE owns register redistribution. Inline setmaxnreg would assume a
# starting budget that the compiler need not assign to that warpgroup.
LOADER_MAXNREG: Final = 96
MATH_MAXNREG: Final = 160
ROUTE_MAXNREG: Final = 96
KERNEL_MAXNREG: Final = 128
REGISTER_BUDGET: Final = THREADS_PER_ROLE * (
    LOADER_MAXNREG + 2 * MATH_MAXNREG + ROUTE_MAXNREG
)
STATE_WORDS_PER_TILE: Final = 16
TICKET_WORD: Final = 4
NUM_PRODUCERS_PER_TILE: Final = LOGICAL_EXPERT_CTAS
SUPPORTED_TOKENS: Final = (4434, 4435, 4436)

PIPE_BYTES_PER_STAGE: Final = EXPERTS_PER_CTA * BLOCK_K * 2 + BLOCK_TOKENS * BLOCK_K * 2
NOMINAL_PIPE_BYTES: Final = PIPE_STAGES * PIPE_BYTES_PER_STAGE

assert (HIDDEN, EXPERTS, TOPK) == (2048, 256, 8)
assert BLOCK_TOKENS == 80
assert EXPERTS_PER_CTA == 2 * EXPERTS_PER_MATH
assert EXPERTS == LOGICAL_EXPERT_CTAS * EXPERTS_PER_CTA
assert NUM_K_TILES == 16
assert TOTAL_THREADS == LOGICAL_ROLES * THREADS_PER_ROLE
assert TOTAL_THREADS == 512
assert PHYSICAL_WARPS_PER_ROLE == 4
assert TOKENS_PER_ROUTE_ROUND == 16
assert NUM_ROUTE_ROUNDS == 5
assert REGISTER_BUDGET == 65_536
assert PIPE_BYTES_PER_STAGE == 53_248
assert NOMINAL_PIPE_BYTES == 212_992

JIT_EXPERTS = tl.constexpr(EXPERTS)
JIT_HIDDEN = tl.constexpr(HIDDEN)
JIT_BLOCK_TOKENS = tl.constexpr(BLOCK_TOKENS)
JIT_EXPERTS_PER_CTA = tl.constexpr(EXPERTS_PER_CTA)
JIT_EXPERTS_PER_MATH = tl.constexpr(EXPERTS_PER_MATH)
JIT_LOGICAL_EXPERT_CTAS = tl.constexpr(LOGICAL_EXPERT_CTAS)
JIT_BLOCK_K = tl.constexpr(BLOCK_K)
JIT_NUM_K_TILES = tl.constexpr(NUM_K_TILES)
JIT_PIPE_STAGES = tl.constexpr(PIPE_STAGES)
JIT_TOTAL_THREADS = tl.constexpr(TOTAL_THREADS)
JIT_TOKENS_PER_ROUTE_ROUND = tl.constexpr(TOKENS_PER_ROUTE_ROUND)
JIT_MATH_MAXNREG = tl.constexpr(MATH_MAXNREG)
JIT_ROUTE_MAXNREG = tl.constexpr(ROUTE_MAXNREG)
JIT_STATE_WORDS_PER_TILE = tl.constexpr(STATE_WORDS_PER_TILE)
JIT_TICKET_WORD = tl.constexpr(TICKET_WORD)
JIT_NUM_PRODUCERS_PER_TILE = tl.constexpr(NUM_PRODUCERS_PER_TILE)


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
    token_base,
    expert_base,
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
def _gemm_native_n80(
    reader,
    logits_ptr,
    token_base,
    expert_base,
    tokens: tl.constexpr,
    math_id: tl.constexpr,
):
    first = reader.wait(0)
    weight_half = first.slot.weight.subslice(
        math_id * JIT_EXPERTS_PER_MATH,
        JIT_EXPERTS_PER_MATH,
        0,
    )
    acc = tle.gpu.wgmma(weight_half, first.slot.x, trans_b=True, out_dtype=tl.float32)
    acc = tle.gpu.wgmma_wait(0, acc)
    reader.release(0)
    for ticket in tl.range(1, JIT_NUM_K_TILES):
        stage = reader.wait(ticket)
        weight_half = stage.slot.weight.subslice(
            math_id * JIT_EXPERTS_PER_MATH,
            JIT_EXPERTS_PER_MATH,
            0,
        )
        acc = tle.gpu.wgmma(weight_half, stage.slot.x, acc, trans_b=True)
        acc = tle.gpu.wgmma_wait(0, acc)
        reader.release(ticket)

    expert = (
        expert_base
        + math_id * JIT_EXPERTS_PER_MATH
        + tl.arange(0, JIT_EXPERTS_PER_MATH)[:, None]
    )
    token_lane = tl.arange(0, 128)[None, :]
    token = token_base + token_lane
    # Preserve the native [expert, token] layout. The BF16 logits
    # workspace applies the model's rounding boundary on store.
    tl.store(
        logits_ptr + token * JIT_EXPERTS + expert,
        acc,
        mask=(token_lane < JIT_BLOCK_TOKENS) & (token < tokens),
    )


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
def _ticket_arrive_release_inc2(ticket_ptr, active):
    """CUDA-v030's wrapping two-producer u32 release ticket."""

    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred p;
            mov.u32 $0, 0;
            setp.ne.u32 p, $2, 0;
            @p atom.release.gpu.global.inc.u32 $0, [$1], 1;
        }
        """,
        "=r,l,r,~{memory}",
        [ticket_ptr.to(tl.uint64), active.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _terminal_acquire_fence(active):
    """Acquire producer writes only in the last-arriving CTA."""

    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred p;
            setp.ne.u32 p, $1, 0;
            @p fence.acquire.gpu;
            mov.u32 $0, $1;
        }
        """,
        "=r,r,~{memory}",
        [active.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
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
    token_base,
    expert_base,
    token_tile,
    tokens: tl.constexpr,
    math_id: tl.constexpr,
    role_id: tl.constexpr,
):
    _gemm_native_n80(
        reader,
        logits_ptr,
        token_base,
        expert_base,
        tokens,
        math_id,
    )
    tle.gpu.barrier_wait(logits_ready_barrier)
    if math_id == 1:
        arrival_lane = tl.arange(0, 128)
        arrival_active = arrival_lane == 0
        ticket_ptr = state_ptr + token_tile * JIT_STATE_WORDS_PER_TILE + JIT_TICKET_WORD
        old_ticket = _ticket_arrive_release_inc2(ticket_ptr, arrival_active)
        terminal = arrival_active & (old_ticket == JIT_NUM_PRODUCERS_PER_TILE - 1)
        _ = _terminal_acquire_fence(terminal)
        terminal_index = tl.zeros((128,), dtype=tl.int32)
        tl.store(
            tle.gpu.local_ptr(terminal_smem, (terminal_index,)),
            terminal.to(tl.int32),
            mask=arrival_active,
        )
    tle.gpu.barrier_wait(route_handoff_barrier)
    _route_if_terminal(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        terminal_smem,
        token_base,
        tokens,
        role_id,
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
        3,
    )


@triton.jit
def _fused_qwen_h2048_b80_e128_clusterless_kernel(
    weight_desc,
    x_ptr,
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

    x_desc = tl.make_tensor_descriptor(
        x_ptr,
        [tokens, JIT_HIDDEN],
        [JIT_HIDDEN, 1],
        [JIT_BLOCK_TOKENS, JIT_BLOCK_K],
    )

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
        name="qwen_h2048_b80_e128_clusterless_v364",
        readers=("math0", "math1"),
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
                    token_base,
                    expert_base,
                    tokens,
                ),
            ),
            (
                _math_arrive_route,
                (
                    pipe.reader(name="math0", fields=("weight", "x")),
                    logits_ptr,
                    state_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    terminal_smem,
                    logits_ready_barrier,
                    route_handoff_barrier,
                    token_base,
                    expert_base,
                    token_tile,
                    tokens,
                    0,
                    1,
                ),
            ),
            (
                _math_arrive_route,
                (
                    pipe.reader(name="math1", fields=("weight", "x")),
                    logits_ptr,
                    state_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    terminal_smem,
                    logits_ready_barrier,
                    route_handoff_barrier,
                    token_base,
                    expert_base,
                    token_tile,
                    tokens,
                    1,
                    2,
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
        [4, 4, 4],
        [JIT_MATH_MAXNREG, JIT_MATH_MAXNREG, JIT_ROUTE_MAXNREG],
    )
