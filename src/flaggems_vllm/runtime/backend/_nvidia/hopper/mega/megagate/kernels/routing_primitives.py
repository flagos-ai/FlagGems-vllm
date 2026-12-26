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

"""Small SM90 routing primitives shared by TLE MegaGate variants.

The functions deliberately preserve the instruction-level behavior used by
the validated routing selectors: an ordered unsigned score key, warp-wide
integer reductions, one-lane broadcast, and an eight-lane FP32 sum.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def ordered_score_key(score):
    score = tl.where(score == score, score, -float("inf"))
    bits = score.to(tl.uint32, bitcast=True)
    bits = tl.where(score == 0.0, 0, bits)
    return tl.where(
        (bits & 0x80000000) != 0,
        ~bits,
        bits ^ 0x80000000,
    )


@triton.jit
def subwarp8_sum_f32(value):
    """Reduce four independent eight-lane groups in one physical warp."""
    return tl.inline_asm_elementwise(
        """
        {
            .reg .f32 current, peer;
            .reg .b32 current_bits, peer_bits;
            mov.f32 current, $1;

            mov.b32 current_bits, current;
            shfl.sync.down.b32 peer_bits, current_bits, 4, 0x1807, 0xffffffff;
            mov.b32 peer, peer_bits;
            add.rn.f32 current, current, peer;

            mov.b32 current_bits, current;
            shfl.sync.down.b32 peer_bits, current_bits, 2, 0x1807, 0xffffffff;
            mov.b32 peer, peer_bits;
            add.rn.f32 current, current, peer;

            mov.b32 current_bits, current;
            shfl.sync.down.b32 peer_bits, current_bits, 1, 0x1807, 0xffffffff;
            mov.b32 peer, peer_bits;
            add.rn.f32 $0, current, peer;
        }
        """,
        "=f,f",
        [value],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def warp_max_u32(value):
    return tl.inline_asm_elementwise(
        "redux.sync.max.u32 $0, $1, 0xffffffff;",
        "=r,r",
        [value.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def warp_min_u32(value):
    return tl.inline_asm_elementwise(
        "redux.sync.min.u32 $0, $1, 0xffffffff;",
        "=r,r",
        [value.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def warp_broadcast_f32(value, source_lane):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 input_bits, output_bits;
            mov.b32 input_bits, $1;
            shfl.sync.idx.b32 output_bits, input_bits, $2, 0x1f, 0xffffffff;
            mov.b32 $0, output_bits;
        }
        """,
        "=f,f,r",
        [value, source_lane.to(tl.uint32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def warp_bf16_topk(row_ptr, lane, EXPERTS: tl.constexpr, TOPK: tl.constexpr):
    """Rank a row by BF16 logit, breaking ties in favor of smaller IDs."""
    tl.static_assert(EXPERTS % 32 == 0 and EXPERTS <= 65536)
    tl.static_assert(TOPK > 0 and TOPK <= 32)
    # BF16 scores occupy the high half of an ordered FP32 key. The low
    # half holds an inverted expert ID, so a single unsigned max is stable.
    keys = ()
    for i in tl.static_range(EXPERTS // 32):
        expert = lane + i * 32
        score = tl.load(row_ptr + expert).to(tl.bfloat16).to(tl.float32)
        rank = ordered_score_key(score).to(tl.uint32)
        key = (rank & 0xFFFF0000) | (0xFFFF - expert).to(tl.uint32)
        keys += (key.to(tl.uint32),)

    selected = tl.full(lane.shape, 0, tl.uint32)
    for output in tl.static_range(TOPK):
        local = keys[0]
        for i in tl.static_range(1, EXPERTS // 32):
            local = tl.maximum(local, keys[i])
        winner = warp_max_u32(local)
        selected = tl.where(lane == output, winner, selected).to(tl.uint32)
        # Zero is below the key for -inf, including masked NaNs.
        remaining = ()
        for i in tl.static_range(EXPERTS // 32):
            remaining += (tl.where(keys[i] == winner, 0, keys[i]).to(tl.uint32),)
        keys = remaining

    index = (0xFFFF - (selected & 0xFFFF)).to(tl.int32)
    bits = tl.where((selected & 0x80000000) != 0, selected ^ 0x80000000, ~selected)
    score = (bits & 0xFFFF0000).to(tl.uint32).to(tl.float32, bitcast=True)
    return index, score
