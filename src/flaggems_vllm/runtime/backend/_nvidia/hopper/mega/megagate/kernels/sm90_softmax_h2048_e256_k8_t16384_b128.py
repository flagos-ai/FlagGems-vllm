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

"""Compile-light exact T16384/B128 Qwen H2048 E256 migration.

This leaf isolates the power-of-two CUDA-v032 schedule from v363's
non-power token-fragment machinery.  It keeps one native N128 accumulator per
math warpgroup and one N128 TensorDescriptor, so the TLE compiler does not
clone the 64+8/32/16 fragment graph or its per-fragment softmax tail.

One CTA owns E256.  The resource-fixed schedule mirrors the GPU-closed v369
topology: an independent loader plus four balanced single-E64 math
warpgroups.  A single packed E256 weight field replaces four E64 pipe fields
and avoids the split-field descriptor lowering defect observed in the old
dual+single topology.  Accumulators are stored in their native
``[expert, token]`` layout, avoiding the MMA-to-blocked transpose scratch.
All five roles join one CTA-local logits barrier and then reuse their twenty
physical warps to route disjoint token rows.
This leaf retains the CUDA-v032/v369 schedule provenance.  The profile entry
and operator tests own SM90 correctness, lifecycle, resource, and performance
admission for the exact shape dispatched here.
"""

from __future__ import annotations

from typing import Final

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from . import sm90_softmax_h2048_e256_k8_fragmented_direct as _v363
from .sm90_softmax_e256_routing_helpers import route_rows

TOKENS: Final = 16384
HIDDEN: Final = 2048
EXPERTS: Final = 256
TOPK: Final = 8
BLOCK_TOKENS: Final = 128
EXPERTS_PER_MATH: Final = 64
BLOCK_K: Final = 128
# Packing the four E64 weight fields into one E256 field prevents the SM90
# backend from dropping the first B descriptor initialization in later math
# roles.  Keep the same proven two-stage SPMC topology as v369; native-layout
# stores remove the old 29 KB transpose scratch from this footprint.
PIPE_STAGES: Final = 2
NUM_K_TILES: Final = HIDDEN // BLOCK_K
EXPERT_ATOMS: Final = 4
PHYSICAL_MATH_ROLES: Final = 4
LOGICAL_ROLES: Final = 1 + PHYSICAL_MATH_ROLES
TOTAL_THREADS: Final = LOGICAL_ROLES * 128
LOADER_MAXNREG: Final = 32
MATH_MAXNREG: Final = 112
KERNEL_MAXNREG: Final = 96
PHYSICAL_WARPS_PER_ROLE: Final = 4
TOKENS_PER_ROUTE_ROUND: Final = LOGICAL_ROLES * PHYSICAL_WARPS_PER_ROLE
NUM_ROUTE_ROUNDS: Final = (
    BLOCK_TOKENS + TOKENS_PER_ROUTE_ROUND - 1
) // TOKENS_PER_ROUTE_ROUND

assert (HIDDEN, EXPERTS, TOPK) == (2048, 256, 8)
assert EXPERTS == EXPERT_ATOMS * EXPERTS_PER_MATH
assert NUM_K_TILES == 16
assert TOTAL_THREADS == 640
assert TOKENS_PER_ROUTE_ROUND == 20
assert NUM_ROUTE_ROUNDS == 7
assert _v363.TOKEN_TO_BLOCK[TOKENS] == BLOCK_TOKENS

JIT_TOKENS = tl.constexpr(TOKENS)
JIT_EXPERTS = tl.constexpr(EXPERTS)
JIT_BLOCK_TOKENS = tl.constexpr(BLOCK_TOKENS)
JIT_EXPERTS_PER_MATH = tl.constexpr(EXPERTS_PER_MATH)
JIT_BLOCK_K = tl.constexpr(BLOCK_K)
JIT_PIPE_STAGES = tl.constexpr(PIPE_STAGES)
JIT_NUM_K_TILES = tl.constexpr(NUM_K_TILES)
JIT_TOTAL_THREADS = tl.constexpr(TOTAL_THREADS)
JIT_MATH_MAXNREG = tl.constexpr(MATH_MAXNREG)
JIT_TOKENS_PER_ROUTE_ROUND = tl.constexpr(TOKENS_PER_ROUTE_ROUND)


@triton.jit
def _load_ticket_b128(
    writer,
    weight_desc,
    x_desc,
    token_base,
    ticket,
):
    slot = writer.acquire(ticket)
    k_base = ticket * JIT_BLOCK_K
    tle.gpu.copy(
        weight_desc,
        slot.weight,
        [JIT_EXPERTS, JIT_BLOCK_K],
        [0, k_base],
    )
    tle.gpu.copy(
        x_desc,
        slot.x,
        [JIT_BLOCK_TOKENS, JIT_BLOCK_K],
        [token_base, k_base],
    )
    writer.commit(ticket)


@triton.jit
def _load_b128(writer, weight_desc, x_desc, token_base):
    for ticket in tl.range(0, JIT_NUM_K_TILES):
        _load_ticket_b128(writer, weight_desc, x_desc, token_base, ticket)


@triton.jit
def _issue_native_b128(
    stage,
    accumulator,
    MATH_ID: tl.constexpr,
):
    weight_atom = stage.slot.weight.subslice(
        MATH_ID * JIT_EXPERTS_PER_MATH,
        JIT_EXPERTS_PER_MATH,
        0,
    )
    accumulator = tle.gpu.wgmma(weight_atom, stage.slot.x, accumulator, trans_b=True)
    return accumulator


@triton.jit
def _gemm_native_b128(
    reader,
    logits_ptr,
    token_base,
    expert_base,
    MATH_ID: tl.constexpr,
):
    accumulator = tl.zeros((JIT_EXPERTS_PER_MATH, JIT_BLOCK_TOKENS), dtype=tl.float32)
    for ticket in tl.range(0, JIT_NUM_K_TILES):
        stage = reader.wait(ticket)
        accumulator = _issue_native_b128(stage, accumulator, MATH_ID)
        accumulator = tle.gpu.wgmma_wait(0, accumulator)
        reader.release(ticket)

    token = token_base + tl.arange(0, JIT_BLOCK_TOKENS)[None, :]
    expert = expert_base + tl.arange(0, JIT_EXPERTS_PER_MATH)[:, None]
    # Preserve the WGMMA accumulator's native [expert, token] layout.  A
    # transpose here forces an MMA-to-blocked conversion through shared
    # memory.  Apply the production BF16 logits boundary before publication.
    bounded = accumulator.to(tl.bfloat16)
    tl.store(
        logits_ptr + token * JIT_EXPERTS + expert,
        bounded,
    )


@triton.jit
def _route_rows(
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    logits_barrier,
    token_base,
    ROLE_ID: tl.constexpr,
):
    tle.gpu.barrier_wait(logits_barrier)
    route_rows(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        ROLE_ID,
        token_base,
        JIT_TOKENS,
        JIT_BLOCK_TOKENS,
        JIT_TOKENS_PER_ROUTE_ROUND,
    )


@triton.jit
def _loader_route0(
    writer,
    weight_desc,
    x_desc,
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    logits_barrier,
    token_base,
):
    _load_b128(writer, weight_desc, x_desc, token_base)
    _route_rows(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        logits_barrier,
        token_base,
        0,
    )


@triton.jit
def _math_route(
    reader,
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    logits_barrier,
    token_base,
    expert_base,
    MATH_ID: tl.constexpr,
    ROLE_ID: tl.constexpr,
):
    _gemm_native_b128(reader, logits_ptr, token_base, expert_base, MATH_ID)
    _route_rows(
        logits_ptr,
        topk_indices_ptr,
        topk_weights_ptr,
        logits_barrier,
        token_base,
        ROLE_ID,
    )


@triton.jit
def _fused_t16384_b128_kernel(
    weight_desc,
    x_desc,
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
):
    token_base = tl.program_id(0) * JIT_BLOCK_TOKENS

    weight_smem = tle.gpu.alloc(
        [JIT_PIPE_STAGES, JIT_EXPERTS, JIT_BLOCK_K],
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
        name="v367_qwen_h2048_e256_t16384_b128",
        readers=("math0", "math1", "math2", "math3"),
        weight=weight_smem,
        x=x_smem,
    )
    logits_barrier = tle.gpu.alloc_barrier(arrive_count=JIT_TOTAL_THREADS)

    tle.gpu.warp_specialize(
        [
            (
                _loader_route0,
                (
                    pipe.writer(),
                    weight_desc,
                    x_desc,
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    logits_barrier,
                    token_base,
                ),
            ),
            (
                _math_route,
                (
                    pipe.reader(name="math0", fields=("weight", "x")),
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    logits_barrier,
                    token_base,
                    0,
                    0,
                    1,
                ),
            ),
            (
                _math_route,
                (
                    pipe.reader(name="math1", fields=("weight", "x")),
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    logits_barrier,
                    token_base,
                    JIT_EXPERTS_PER_MATH,
                    1,
                    2,
                ),
            ),
            (
                _math_route,
                (
                    pipe.reader(name="math2", fields=("weight", "x")),
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    logits_barrier,
                    token_base,
                    2 * JIT_EXPERTS_PER_MATH,
                    2,
                    3,
                ),
            ),
            (
                _math_route,
                (
                    pipe.reader(name="math3", fields=("weight", "x")),
                    logits_ptr,
                    topk_indices_ptr,
                    topk_weights_ptr,
                    logits_barrier,
                    token_base,
                    3 * JIT_EXPERTS_PER_MATH,
                    3,
                    4,
                ),
            ),
        ],
        [4, 4, 4, 4],
        [
            JIT_MATH_MAXNREG,
            JIT_MATH_MAXNREG,
            JIT_MATH_MAXNREG,
            JIT_MATH_MAXNREG,
        ],
    )
