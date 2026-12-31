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

"""Stable, renormalized softmax routing for the Qwen E256 K8 kernels."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from .routing_primitives import subwarp8_sum_f32, warp_bf16_topk, warp_broadcast_f32


@triton.jit
def route_rows(
    logits_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    rank,
    token_base,
    tokens,
    BLOCK_M: tl.constexpr,
    ROWS_PER_ROUND: tl.constexpr,
):
    """Assign one token per warp across all participating four-warp roles."""
    tl.static_assert(ROWS_PER_ROUND % 4 == 0)
    route = tl.arange(0, 128)
    routing_warp = route // 32
    lane = route % 32
    rounds: tl.constexpr = (BLOCK_M + ROWS_PER_ROUND - 1) // ROWS_PER_ROUND
    for owner_round in tl.range(0, rounds, loop_unroll_factor=1):
        local_token = rank * 4 + routing_warp + owner_round * ROWS_PER_ROUND
        token = token_base + local_token
        valid_token = (local_token < BLOCK_M) & (token < tokens)
        # Masked lanes still participate in the warp reductions. Read a
        # valid, already published row for any partial round or tail tile.
        score_row = tl.where(valid_token, token, token_base) * 256
        selected_expert, selected_score = warp_bf16_topk(
            logits_ptr + score_row, lane, 256, 8
        )
        top1 = warp_broadcast_f32(selected_score, tl.zeros((128,), dtype=tl.uint32))
        active_output = valid_token & (lane < 8)
        selected_exp = tl.where(
            active_output & (top1 != -float("inf")),
            libdevice.exp(selected_score - top1),
            0.0,
        )
        partial = subwarp8_sum_f32(selected_exp)
        denominator = (
            warp_broadcast_f32(partial, tl.zeros((128,), dtype=tl.uint32)) + 1.0e-20
        )
        output_offset = token * 8 + lane
        tl.store(
            topk_indices_ptr + output_offset,
            selected_expert.to(tl.int32),
            mask=active_output,
        )
        tl.store(
            topk_weights_ptr + output_offset,
            selected_exp / denominator,
            mask=active_output,
        )
