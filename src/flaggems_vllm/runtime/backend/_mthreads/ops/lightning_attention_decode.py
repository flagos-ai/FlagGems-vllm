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

import os

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

_HAS_DECODE_LAYOUT = has_triton_tle_attrs(
    ("gpu.BlockEncoding", "gpu.SlicedEncoding", "gpu.set_layout"), major=3, minor=6
)
_HAS_DECODE_SHARED = _HAS_DECODE_LAYOUT and has_triton_tle_attrs(
    ("gpu.alloc", "gpu.local_ptr", "gpu.smem"), major=3, minor=6
)
if _HAS_DECODE_LAYOUT:
    import triton.experimental.tle.language as tle

try:
    from triton.backends.mthreads.compiler import MUSAOptions

    _HAS_BF16_CAST_PACKING = (
        "enable_bf16_cast_packing" in MUSAOptions.__dataclass_fields__
    )
except (ImportError, AttributeError):
    _HAS_BF16_CAST_PACKING = False


@triton.jit
def _decode_kernel(
    Q,
    K,
    V,
    Cache,
    Slope,
    Slots,
    Out,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    ROW_STEP: tl.constexpr,
    WIDE_OFFSET: tl.constexpr,
    BATCH_FIRST: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    Q_BATCH: tl.constexpr,
    Q_HEAD: tl.constexpr,
    Q_DIM: tl.constexpr,
    K_BATCH: tl.constexpr,
    K_HEAD: tl.constexpr,
    K_DIM: tl.constexpr,
    V_BATCH: tl.constexpr,
    V_HEAD: tl.constexpr,
    V_DIM: tl.constexpr,
    CACHE_SLOT: tl.constexpr,
    CACHE_HEAD: tl.constexpr,
    CACHE_KEY: tl.constexpr,
    CACHE_VALUE: tl.constexpr,
    SLOPE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
):
    if BATCH_FIRST:
        batch = tl.program_id(0)
        head = tl.program_id(1)
        tile = tl.program_id(2)
        if WIDE_OFFSET:
            batch = batch.to(tl.int64)
            head = head.to(tl.int64)
        sequence_head = batch * HEADS + head
    else:
        tile = tl.program_id(0)
        sequence_head = tl.program_id(1)
        batch = sequence_head // HEADS
        head = sequence_head % HEADS
    if WIDE_OFFSET:
        batch = batch.to(tl.int64)
        head = head.to(tl.int64)
        sequence_head = sequence_head.to(tl.int64)

    cols = tile * COLS + tl.arange(0, COLS)
    output = Out + sequence_head * DIM + cols
    slot = tl.load(Slots + batch * SLOT_STRIDE)
    tl.device_assert(slot < CACHE_ROWS, "slot exceeds KV cache capacity")
    live = (slot >= 0) & (slot < CACHE_ROWS)
    if (DIM * V_DIM >= 2**31) | (DIM * CACHE_VALUE >= 2**31):
        cols = cols.to(tl.int64)

    col_mask = cols < DIM
    query_base = Q + batch * Q_BATCH + head * Q_HEAD
    key_base = K + batch * K_BATCH + head * K_HEAD
    value_base = V + batch * V_BATCH + head * V_HEAD
    value = tl.load(value_base + cols * V_DIM, col_mask, 0).to(tl.float32)
    decay = tl.exp(-tl.load(Slope + head * SLOPE_STRIDE).to(tl.float32))

    # Cache pools can reach beyond a 32-bit address offset.
    state_base = Cache + slot.to(tl.int64) * CACHE_SLOT + head.to(tl.int64) * CACHE_HEAD
    row_idx = tl.arange(0, ROW_STEP)
    partial = tl.full((ROW_STEP, COLS), 0.0, tl.float32)
    for offset in range(0, ROWS, ROW_STEP):
        rows = row_idx + offset
        if (DIM * Q_DIM >= 2**31) | (DIM * K_DIM >= 2**31) | (DIM * CACHE_KEY >= 2**31):
            rows = rows.to(tl.int64)
        row_mask = rows < DIM
        state_ptr = state_base + rows[:, None] * CACHE_KEY + cols[None, :] * CACHE_VALUE
        state_mask = live & row_mask[:, None] & col_mask[None, :]
        previous = tl.load(state_ptr, state_mask, 0)
        query = tl.load(query_base + rows * Q_DIM, row_mask, 0).to(tl.float32)
        key = tl.load(key_base + rows * K_DIM, row_mask, 0).to(tl.float32)

        updated = decay * previous.to(tl.float32) + key[:, None] * value[None, :]
        tl.store(state_ptr, updated, state_mask)
        product = query[:, None] * updated
        if DIM != ROWS:
            product = tl.where(row_mask[:, None], product, 0.0)
        partial += product

    result = tl.sum(partial, axis=0)
    tl.store(output, tl.where(live, result, 0.0), col_mask)


@triton.jit
def _qkv_row_starts(batch, heads, dense_start, QKV_STRIDES: tl.constexpr):
    if QKV_STRIDES is None:
        q_start = dense_start
        k_start = dense_start
        v_start = dense_start
    else:
        q_start = batch * QKV_STRIDES[0] + heads * QKV_STRIDES[1]
        k_start = batch * QKV_STRIDES[2] + heads * QKV_STRIDES[3]
        v_start = batch * QKV_STRIDES[4] + heads * QKV_STRIDES[5]
    return q_start, k_start, v_start


@triton.jit
def _decode_narrow_warp_reduction(
    Q,
    K,
    V,
    Cache,
    Slope,
    Slots,
    Out,
    HEADS: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    QKV_STRIDES: tl.constexpr = None,
):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    vector_start = (batch * HEADS + head) * 128
    column_start = tl.program_id(2) * 8
    slot = tl.load(Slots + batch)
    tl.device_assert(slot < CACHE_ROWS, "slot exceeds KV cache capacity")
    live = (slot >= 0) & (slot < CACHE_ROWS)
    state_base = Cache + (slot.to(tl.int64) * HEADS + head) * (128 * 128)

    state_layout: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 1, 8], [1, 32, 1], [4, 1, 1], [2, 1, 0]
    )
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(2, state_layout)
    column_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, state_layout)
    warp = tle.gpu.set_layout(tl.arange(0, 4), tle.gpu.SlicedEncoding(1, row_layout))
    lane_rows = tle.gpu.set_layout(
        tl.arange(0, 32), tle.gpu.SlicedEncoding(0, row_layout)
    )
    rows = warp[:, None] * 32 + lane_rows[None, :]
    column_offsets = tl.arange(0, 8)
    cols = column_start + tle.gpu.set_layout(
        column_offsets, tle.gpu.SlicedEncoding(0, column_layout)
    )
    ptr = tle.gpu.set_layout(
        state_base + rows[:, :, None] * 128 + cols[None, None, :], state_layout
    )
    previous = tl.load(ptr, live, 0, cache_modifier=".cg").to(tl.float32)
    q_start, k_start, v_start = _qkv_row_starts(batch, head, vector_start, QKV_STRIDES)
    value = tl.load(V + v_start + cols)
    query = tl.load(tle.gpu.set_layout(Q + q_start + rows, row_layout))
    key = tl.load(tle.gpu.set_layout(K + k_start + rows, row_layout))
    decay = tl.exp(-tl.load(Slope + head))
    updated = tl.fma(decay, previous, key[:, :, None] * value[None, None, :])
    tl.store(ptr, updated, live)

    # Cache I/O uses eight neighboring columns per lane. Redistribute
    # the products within each warp to shorten the row reduction.
    reduction_layout: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 1, 2], [1, 8, 4], [4, 1, 1], [2, 1, 0]
    )
    products = tle.gpu.set_layout(query[:, :, None] * updated, state_layout)
    products = tle.gpu.set_layout(products, reduction_layout)
    warp_partial = tl.sum(products, axis=1)
    output_layout: tl.constexpr = tle.gpu.BlockEncoding([4, 8], [1, 32], [1, 4], [1, 0])
    result = tl.sum(tle.gpu.set_layout(warp_partial, output_layout), axis=0)
    output_cols = column_start + tle.gpu.set_layout(
        column_offsets, tle.gpu.SlicedEncoding(0, output_layout)
    )
    tl.store(Out + vector_start + output_cols, tl.where(live, result, 0.0))


@triton.jit
def _decode_warp_reduction(
    Q,
    K,
    V,
    Cache,
    Slope,
    Slots,
    Out,
    HEADS: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    USE_SHARED_REDUCTION: tl.constexpr,
    USE_REDUCE_SCATTER: tl.constexpr = False,
    QKV_STRIDES: tl.constexpr = None,
    COLS: tl.constexpr = 32,
    STAGGER_STATE: tl.constexpr = False,
    ADJACENT_STATE: tl.constexpr = False,
    EARLY_KV_LOADS: tl.constexpr = False,
):
    if STAGGER_STATE or ADJACENT_STATE:
        tl.static_assert(not (STAGGER_STATE and ADJACENT_STATE))
        tl.static_assert(COLS == 32 and USE_SHARED_REDUCTION and USE_REDUCE_SCATTER)
        tl.static_assert(CACHE_ROWS < 2**31)
    if COLS == 16:
        batch = tl.program_id(0)
        head = tl.program_id(1)
        sequence_head = batch * HEADS + head
        column_start = tl.program_id(2) * COLS
        vector_start = sequence_head * 128
    else:
        sequence_head = tl.program_id(1)
        if EARLY_KV_LOADS:
            tl.static_assert(HEADS == 8 and COLS == 32)
            unsigned_head = sequence_head.to(tl.uint32, bitcast=True)
            batch = (unsigned_head // HEADS).to(tl.int32)
            head = (unsigned_head % HEADS).to(tl.int32)
        else:
            batch = sequence_head // HEADS
            head = sequence_head % HEADS
        vector_start = sequence_head * 128
        column_start = tl.program_id(0) * COLS
    COLUMN_GROUPS: tl.constexpr = COLS // 8
    ROWS_PER_WARP: tl.constexpr = 32 // COLUMN_GROUPS
    slot = tl.load(Slots + batch)
    tl.device_assert(slot < CACHE_ROWS, "slot exceeds KV cache capacity")
    live = (slot >= 0) & (slot < CACHE_ROWS)
    if STAGGER_STATE or ADJACENT_STATE:
        # Keep the bounded slot in a register before widening. MP31 can
        # otherwise lower large, valid byte offsets to a signed 32-bit add.
        address_slot = tl.inline_asm_elementwise(
            "",
            constraints="=R,0",
            args=[slot.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        address_slot = slot
    state_base = Cache + (address_slot.to(tl.int64) * HEADS + head) * (128 * 128)

    # The first dimension identifies the warp. Each lane owns eight
    # consecutive BF16 columns in each of the two 64-row halves.
    state_layout: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 1, 8], [1, ROWS_PER_WARP, COLUMN_GROUPS], [4, 1, 1], [2, 1, 0]
    )
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(2, state_layout)
    column_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, state_layout)
    warp = tle.gpu.set_layout(tl.arange(0, 4), tle.gpu.SlicedEncoding(1, row_layout))
    PACKET_ROWS: tl.constexpr = ROWS_PER_WARP if STAGGER_STATE else 16
    lane_rows = tle.gpu.set_layout(
        tl.arange(0, PACKET_ROWS), tle.gpu.SlicedEncoding(0, row_layout)
    )
    rows = warp[:, None] * ROWS_PER_WARP + lane_rows[None, :] % ROWS_PER_WARP
    if not STAGGER_STATE:
        rows += lane_rows[None, :] // ROWS_PER_WARP * (4 * ROWS_PER_WARP)
    cols = column_start + tle.gpu.set_layout(
        tl.arange(0, COLS), tle.gpu.SlicedEncoding(0, column_layout)
    )
    q_start, k_start, v_start = _qkv_row_starts(batch, head, vector_start, QKV_STRIDES)
    if not EARLY_KV_LOADS:
        value = tl.load(V + v_start + cols)
        decay = tl.exp(-tl.load(Slope + head))
    ptr = tle.gpu.set_layout(
        state_base + rows[:, :, None] * 128 + cols[None, None, :], state_layout
    )
    row_packets: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 1, 1, 8],
        [1, 1, ROWS_PER_WARP, COLUMN_GROUPS],
        [4, 1, 1, 1],
        [3, 2, 1, 0],
    )
    if STAGGER_STATE:
        # Update one pair of row packets before requesting the final packet.
        # Pairing rows 64 apart keeps the original FP32 reduction order.
        row32_ptr = ptr + 32 * 128
        row64_ptr = ptr + 64 * 128
        row96_ptr = ptr + 96 * 128
        if live:
            old0 = tl.load(ptr, cache_modifier=".cg")
            old64 = tl.load(row64_ptr, cache_modifier=".cg")
            old32 = tl.load(row32_ptr, cache_modifier=".cg")
            if EARLY_KV_LOADS:
                value = tl.load(V + v_start + cols)
                decay = tl.exp(-tl.load(Slope + head))
            qrow = q_start + rows
            krow = k_start + rows
            q0 = tl.load(tle.gpu.set_layout(Q + qrow, row_layout))
            q64 = tl.load(tle.gpu.set_layout(Q + qrow + 64, row_layout))
            q32 = tl.load(tle.gpu.set_layout(Q + qrow + 32, row_layout))
            q96 = tl.load(tle.gpu.set_layout(Q + qrow + 96, row_layout))
            k0 = tl.load(tle.gpu.set_layout(K + krow, row_layout))
            k64 = tl.load(tle.gpu.set_layout(K + krow + 64, row_layout))
            k32 = tl.load(tle.gpu.set_layout(K + krow + 32, row_layout))
            k96 = tl.load(tle.gpu.set_layout(K + krow + 96, row_layout))
            vcols = value[None, None, :]
            updated0 = tl.fma(decay, old0.to(tl.float32), k0[:, :, None] * vcols)
            updated64 = tl.fma(decay, old64.to(tl.float32), k64[:, :, None] * vcols)
            tl.store(ptr, updated0)
            tl.store(row64_ptr, updated64)
            old96 = tl.load(row96_ptr, cache_modifier=".cg")
            first_pair = tl.fma(q64[:, :, None], updated64, q0[:, :, None] * updated0)
            updated32 = tl.fma(decay, old32.to(tl.float32), k32[:, :, None] * vcols)
            updated96 = tl.fma(decay, old96.to(tl.float32), k96[:, :, None] * vcols)
            tl.store(row32_ptr, updated32)
            tl.store(row96_ptr, updated96)
            second_pair = tl.fma(
                q96[:, :, None], updated96, q32[:, :, None] * updated32
            )
            folded = first_pair + second_pair
        else:
            folded = tle.gpu.set_layout(
                tl.full((4, ROWS_PER_WARP, COLS), 0.0, tl.float32), state_layout
            )
    elif ADJACENT_STATE:
        # Complete the first 64 rows before requesting the second half.
        next_ptr = ptr + 64 * 128
        if live:
            previous = tl.load(ptr, cache_modifier=".cg").to(tl.float32)
            if EARLY_KV_LOADS:
                value = tl.load(V + v_start + cols)
                decay = tl.exp(-tl.load(Slope + head))
            q_offsets = q_start + rows
            k_offsets = k_start + rows
            query = tl.load(tle.gpu.set_layout(Q + q_offsets, row_layout))
            next_query = tl.load(tle.gpu.set_layout(Q + q_offsets + 64, row_layout))
            key = tl.load(tle.gpu.set_layout(K + k_offsets, row_layout))
            next_key = tl.load(tle.gpu.set_layout(K + k_offsets + 64, row_layout))
            updated = tl.fma(decay, previous, key[:, :, None] * value[None, None, :])
            tl.store(ptr, updated)
            next_previous = tl.load(next_ptr, cache_modifier=".cg").to(tl.float32)
            products = query[:, :, None] * updated
            next_updated = tl.fma(
                decay, next_previous, next_key[:, :, None] * value[None, None, :]
            )
            tl.store(next_ptr, next_updated)
            products = tl.fma(next_query[:, :, None], next_updated, products)
            packets = tle.gpu.set_layout(
                tl.reshape(products, (4, 2, ROWS_PER_WARP, COLS)), row_packets
            )
            folded = tle.gpu.set_layout(tl.sum(packets, axis=1), state_layout)
        else:
            folded = tle.gpu.set_layout(
                tl.full((4, ROWS_PER_WARP, COLS), 0.0, tl.float32), state_layout
            )
    else:
        next_ptr = ptr + 64 * 128
        previous = tl.load(ptr, live, 0, cache_modifier=".cg").to(tl.float32)
        next_previous = tl.load(next_ptr, live, 0, cache_modifier=".cg").to(tl.float32)
        if EARLY_KV_LOADS:
            value = tl.load(V + v_start + cols)
            decay = tl.exp(-tl.load(Slope + head))
        q_offsets = q_start + rows
        k_offsets = k_start + rows
        query = tl.load(tle.gpu.set_layout(Q + q_offsets, row_layout))
        next_query = tl.load(tle.gpu.set_layout(Q + q_offsets + 64, row_layout))
        key = tl.load(tle.gpu.set_layout(K + k_offsets, row_layout))
        next_key = tl.load(tle.gpu.set_layout(K + k_offsets + 64, row_layout))
        updated = tl.fma(decay, previous, key[:, :, None] * value[None, None, :])
        next_updated = tl.fma(
            decay, next_previous, next_key[:, :, None] * value[None, None, :]
        )
        tl.store(ptr, updated, live)
        tl.store(next_ptr, next_updated, live)

        products = query[:, :, None] * updated
        products = tl.fma(next_query[:, :, None], next_updated, products)
    if USE_SHARED_REDUCTION:
        if not STAGGER_STATE and not ADJACENT_STATE:
            # Fold rows held in the same lane before distributing columns across lanes.
            packets = tle.gpu.set_layout(
                tl.reshape(products, (4, 16 // ROWS_PER_WARP, ROWS_PER_WARP, COLS)),
                row_packets,
            )
        if USE_REDUCE_SCATTER:
            # Exchange successively smaller column groups within each warp.
            # Each exchange halves the registers needed for that row reduction.
            if not STAGGER_STATE and not ADJACENT_STATE:
                folded = tl.sum(packets, axis=1)
            packets0: tl.constexpr = tle.gpu.BlockEncoding(
                [1, 1, 1, 2, 4],
                [1, ROWS_PER_WARP, COLUMN_GROUPS, 1, 1],
                [4, 1, 1, 1, 1],
                [4, 3, 2, 1, 0],
            )
            staged0 = tle.gpu.set_layout(
                tl.reshape(folded, (4, ROWS_PER_WARP, COLUMN_GROUPS, 2, 4)), packets0
            )
            even0, odd0 = tl.split(tl.permute(staged0, (0, 1, 2, 4, 3)))
            lane_layout0: tl.constexpr = tle.gpu.BlockEncoding(
                [1, 1, 1, 4],
                [1, ROWS_PER_WARP, COLUMN_GROUPS, 1],
                [4, 1, 1, 1],
                [3, 2, 1, 0],
            )
            ROW_XOR0: tl.constexpr = ROWS_PER_WARP >> 1
            second_half0 = (
                tl.arange(0, ROWS_PER_WARP)[None, :, None, None] & ROW_XOR0
            ) != 0
            second_half0 = tle.gpu.set_layout(
                tl.broadcast_to(second_half0, (4, ROWS_PER_WARP, COLUMN_GROUPS, 4)),
                lane_layout0,
            )
            first0 = tle.gpu.set_layout(even0, lane_layout0)
            second0 = tle.gpu.set_layout(odd0, lane_layout0)
            keep0 = tl.where(second_half0, second0, first0)
            send0 = tl.where(second_half0, first0, second0)
            partner0 = tl.arange(0, ROWS_PER_WARP)[None, :, None, None] ^ ROW_XOR0
            partner0 = tle.gpu.set_layout(
                tl.broadcast_to(partner0, (4, ROWS_PER_WARP, COLUMN_GROUPS, 4)),
                lane_layout0,
            )
            value0 = keep0 + tl.gather(send0, partner0, axis=1)
            packets1: tl.constexpr = tle.gpu.BlockEncoding(
                [1, 1, 1, 2, 2],
                [1, ROWS_PER_WARP, COLUMN_GROUPS, 1, 1],
                [4, 1, 1, 1, 1],
                [4, 3, 2, 1, 0],
            )
            staged1 = tle.gpu.set_layout(
                tl.reshape(value0, (4, ROWS_PER_WARP, COLUMN_GROUPS, 2, 2)), packets1
            )
            even1, odd1 = tl.split(tl.permute(staged1, (0, 1, 2, 4, 3)))
            lane_layout1: tl.constexpr = tle.gpu.BlockEncoding(
                [1, 1, 1, 2],
                [1, ROWS_PER_WARP, COLUMN_GROUPS, 1],
                [4, 1, 1, 1],
                [3, 2, 1, 0],
            )
            ROW_XOR1: tl.constexpr = ROWS_PER_WARP >> 2
            second_half1 = (
                tl.arange(0, ROWS_PER_WARP)[None, :, None, None] & ROW_XOR1
            ) != 0
            second_half1 = tle.gpu.set_layout(
                tl.broadcast_to(second_half1, (4, ROWS_PER_WARP, COLUMN_GROUPS, 2)),
                lane_layout1,
            )
            first1 = tle.gpu.set_layout(even1, lane_layout1)
            second1 = tle.gpu.set_layout(odd1, lane_layout1)
            keep1 = tl.where(second_half1, second1, first1)
            send1 = tl.where(second_half1, first1, second1)
            partner1 = tl.arange(0, ROWS_PER_WARP)[None, :, None, None] ^ ROW_XOR1
            partner1 = tle.gpu.set_layout(
                tl.broadcast_to(partner1, (4, ROWS_PER_WARP, COLUMN_GROUPS, 2)),
                lane_layout1,
            )
            value1 = keep1 + tl.gather(send1, partner1, axis=1)
            even2, odd2 = tl.split(value1)
            lane_layout2: tl.constexpr = tle.gpu.BlockEncoding(
                [1, 1, 1], [1, ROWS_PER_WARP, COLUMN_GROUPS], [4, 1, 1], [2, 1, 0]
            )
            ROW_XOR2: tl.constexpr = ROWS_PER_WARP >> 3
            second_half2 = (tl.arange(0, ROWS_PER_WARP)[None, :, None] & ROW_XOR2) != 0
            second_half2 = tle.gpu.set_layout(
                tl.broadcast_to(second_half2, (4, ROWS_PER_WARP, COLUMN_GROUPS)),
                lane_layout2,
            )
            first2 = tle.gpu.set_layout(even2, lane_layout2)
            second2 = tle.gpu.set_layout(odd2, lane_layout2)
            keep2 = tl.where(second_half2, second2, first2)
            send2 = tl.where(second_half2, first2, second2)
            partner2 = tl.arange(0, ROWS_PER_WARP)[None, :, None] ^ ROW_XOR2
            partner2 = tle.gpu.set_layout(
                tl.broadcast_to(partner2, (4, ROWS_PER_WARP, COLUMN_GROUPS)),
                lane_layout2,
            )
            value2 = keep2 + tl.gather(send2, partner2, axis=1)
            # Each column gathers all four warp partials in one shared load.
            if COLS == 16:
                # Two rows per column remain after the three exchanges.
                lanes: tl.constexpr = tle.gpu.BlockEncoding(
                    [1, 1, 1, 1], [1, 8, 2, 2], [4, 1, 1, 1], [3, 2, 1, 0]
                )
                value2 = tl.sum(
                    tle.gpu.set_layout(tl.reshape(value2, (4, 8, 2, 2)), lanes),
                    axis=2,
                )
            by_column = tl.reshape(tl.permute(value2, (2, 1, 0)), (COLS, 4))
            partials = tle.gpu.alloc(
                (COLS, 4),
                tl.float32,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                init_value=by_column,
            )
            output_layout: tl.constexpr = tle.gpu.BlockEncoding(
                [1, 4], [32, 1], [4, 1], [1, 0]
            )
            output_cols = tle.gpu.set_layout(
                tl.arange(0, COLS), tle.gpu.SlicedEncoding(1, output_layout)
            )
            output_warps = tle.gpu.set_layout(
                tl.arange(0, 4), tle.gpu.SlicedEncoding(0, output_layout)
            )
            column_idx = tle.gpu.set_layout(
                tl.broadcast_to(output_cols[:, None], (COLS, 4)), output_layout
            )
            warp_idx = tle.gpu.set_layout(
                tl.broadcast_to(output_warps[None, :], (COLS, 4)), output_layout
            )
            loaded = tl.load(tle.gpu.local_ptr(partials, (column_idx, warp_idx)))
            result = tl.sum(loaded, axis=1)
            tl.store(
                Out + vector_start + column_start + output_cols,
                tl.where(live, result, 0.0),
            )
        else:
            reduction_layout: tl.constexpr = tle.gpu.BlockEncoding(
                [1, 1, 4], [1, 4, 8], [4, 1, 1], [2, 1, 0]
            )
            folded = tle.gpu.set_layout(tl.sum(packets, axis=1), reduction_layout)
            warp_partial = tl.sum(folded, axis=1)

            # Transfer one FP32 partial per warp and column through shared memory.
            partials = tle.gpu.alloc(
                (4, 32),
                tl.float32,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
                init_value=warp_partial,
            )
            output_layout: tl.constexpr = tle.gpu.BlockEncoding(
                [4, 8], [1, 32], [1, 4], [1, 0]
            )
            output_warps = tle.gpu.set_layout(
                tl.arange(0, 4), tle.gpu.SlicedEncoding(1, output_layout)
            )
            output_cols = tle.gpu.set_layout(
                tl.arange(0, COLS), tle.gpu.SlicedEncoding(0, output_layout)
            )
            warp_idx = tl.broadcast_to(output_warps[:, None], (4, 32))
            column_idx = tl.broadcast_to(output_cols[None, :], (4, 32))
            warp_partial = tl.load(tle.gpu.local_ptr(partials, (warp_idx, column_idx)))
            result = tl.sum(warp_partial, axis=0)
            tl.store(
                Out + vector_start + column_start + output_cols,
                tl.where(live, result, 0.0),
            )
    else:
        warp_partial = tl.sum(products, axis=1)
        output_layout: tl.constexpr = tle.gpu.BlockEncoding(
            [4, 8], [1, 32], [1, 4], [1, 0]
        )
        warp_partial = tle.gpu.set_layout(warp_partial, output_layout)
        result = tl.sum(warp_partial, axis=0)
        output_cols = column_start + tle.gpu.set_layout(
            tl.arange(0, COLS), tle.gpu.SlicedEncoding(0, output_layout)
        )
        tl.store(Out + vector_start + output_cols, tl.where(live, result, 0.0))


@triton.jit
def _decode_head_pair_warp_reduction(
    Q,
    K,
    V,
    Cache,
    Slope,
    Slots,
    Out,
    HEADS: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    QKV_STRIDES: tl.constexpr = None,
    STAGGER_STATE: tl.constexpr = False,
):
    group = tl.program_id(1)
    batch = group // (HEADS // 2)
    heads = group % (HEADS // 2) * 2 + tl.arange(0, 2)
    cols = tl.program_id(0) * 32 + tl.arange(0, 32)
    PACKET_ROWS: tl.constexpr = 8 if STAGGER_STATE else 16
    lane_rows = tl.arange(0, PACKET_ROWS)
    warp_rows = tl.arange(0, 2)
    slot = tl.load(Slots + batch)
    tl.device_assert(slot < CACHE_ROWS, "slot exceeds KV cache capacity")
    live = (slot >= 0) & (slot < CACHE_ROWS)

    # Two warps share each head. Only their FP32 partials cross warps.
    state_layout: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 1, 1, 8], [1, 1, 8, 4], [2, 2, 1, 1], [3, 2, 1, 0]
    )
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(3, state_layout)
    partial_layout: tl.constexpr = tle.gpu.SlicedEncoding(2, state_layout)
    column_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, partial_layout)
    output_layout: tl.constexpr = tle.gpu.BlockEncoding(
        [1, 2, 4], [1, 1, 32], [2, 1, 2], [2, 1, 0]
    )

    rows = warp_rows[None, :, None] * 8 + lane_rows[None, None, :] % 8
    if not STAGGER_STATE:
        rows += lane_rows[None, None, :] // 8 * 16
    rows = tle.gpu.set_layout(tl.broadcast_to(rows, (2, 2, PACKET_ROWS)), row_layout)
    vector_start = (batch * HEADS + heads) * 128
    q_start, k_start, v_start = _qkv_row_starts(batch, heads, vector_start, QKV_STRIDES)
    q_offsets = tle.gpu.set_layout(q_start[:, None, None] + rows, row_layout)
    k_offsets = tle.gpu.set_layout(k_start[:, None, None] + rows, row_layout)
    col_offsets = vector_start[:, None] + cols[None, :]
    value_offsets = v_start[:, None] + cols[None, :]
    value = tl.load(V + tle.gpu.set_layout(value_offsets, column_layout))
    decay = tl.exp(-tl.load(Slope + heads))
    if STAGGER_STATE:
        tl.static_assert(CACHE_ROWS < 2**31)
        # Keep valid cache byte offsets above 2 GiB in the wide address path.
        address_slot = tl.inline_asm_elementwise(
            "",
            constraints="=R,0",
            args=[slot.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        address_slot = slot
    state_start = (address_slot.to(tl.int64) * HEADS + heads.to(tl.int64)) * (128 * 128)
    state_base = (
        Cache
        + state_start[:, None, None, None]
        + rows[:, :, :, None] * 128
        + cols[None, None, None, :]
    )
    state_base = tle.gpu.set_layout(state_base, state_layout)
    if STAGGER_STATE:
        # Advance two row packets at a time. Each accumulator keeps the
        # original FMA order over its own rows before the two are combined.
        products_low = tle.gpu.set_layout(
            tl.zeros((2, 2, 8, 32), tl.float32), state_layout
        )
        products_high = products_low
        decay = decay[:, None, None, None]
        value = value[:, None, None, :]
        if live:
            for offset in tl.range(0, 128, 64, num_stages=1):
                ptr0 = state_base + offset * 128
                ptr16 = ptr0 + 16 * 128
                ptr32 = ptr0 + 32 * 128
                ptr48 = ptr0 + 48 * 128
                old0 = tl.load(ptr0, cache_modifier=".cg")
                old16 = tl.load(ptr16, cache_modifier=".cg")
                q0 = tl.load(tle.gpu.set_layout(Q + q_offsets + offset, row_layout))
                q16 = tl.load(
                    tle.gpu.set_layout(Q + q_offsets + offset + 16, row_layout)
                )
                k0 = tl.load(tle.gpu.set_layout(K + k_offsets + offset, row_layout))
                k16 = tl.load(
                    tle.gpu.set_layout(K + k_offsets + offset + 16, row_layout)
                )
                # Capture both pairs of Q/K rows before writing either KV pair.
                q32 = tl.load(
                    tle.gpu.set_layout(Q + q_offsets + offset + 32, row_layout)
                )
                q48 = tl.load(
                    tle.gpu.set_layout(Q + q_offsets + offset + 48, row_layout)
                )
                k32 = tl.load(
                    tle.gpu.set_layout(K + k_offsets + offset + 32, row_layout)
                )
                k48 = tl.load(
                    tle.gpu.set_layout(K + k_offsets + offset + 48, row_layout)
                )
                update0 = tl.fma(decay, old0.to(tl.float32), k0[:, :, :, None] * value)
                update16 = tl.fma(
                    decay, old16.to(tl.float32), k16[:, :, :, None] * value
                )
                tl.store(ptr0, update0)
                tl.store(ptr16, update16)
                old32 = tl.load(ptr32, cache_modifier=".cg")
                old48 = tl.load(ptr48, cache_modifier=".cg")
                products_low = tl.fma(q0[:, :, :, None], update0, products_low)
                products_high = tl.fma(q16[:, :, :, None], update16, products_high)
                update32 = tl.fma(
                    decay, old32.to(tl.float32), k32[:, :, :, None] * value
                )
                update48 = tl.fma(
                    decay, old48.to(tl.float32), k48[:, :, :, None] * value
                )
                tl.store(ptr32, update32)
                tl.store(ptr48, update48)
                products_low = tl.fma(q32[:, :, :, None], update32, products_low)
                products_high = tl.fma(q48[:, :, :, None], update48, products_high)
        products = products_low + products_high
    else:
        products = tle.gpu.set_layout(
            tl.zeros((2, 2, 16, 32), tl.float32), state_layout
        )
        for offset in tl.range(0, 128, 64, num_stages=1):
            tiles = ()
            for packet in tl.static_range(2):
                start = offset + packet * 32
                ptr = state_base + start * 128
                previous = tl.load(ptr, live, 0, cache_modifier=".cg")
                query = tl.load(tle.gpu.set_layout(Q + q_offsets + start, row_layout))
                key = tl.load(tle.gpu.set_layout(K + k_offsets + start, row_layout))
                tiles += ((ptr, previous, query, key),)
            for packet in tl.static_range(2):
                ptr, previous, query, key = tiles[packet]
                updated = tl.fma(
                    decay[:, None, None, None],
                    previous.to(tl.float32),
                    key[:, :, :, None] * value[:, None, None, :],
                )
                tl.store(ptr, updated, live)
                products = tl.fma(query[:, :, :, None], updated, products)

    if STAGGER_STATE:
        ROWS_PER_WARP: tl.constexpr = 8
        COLUMN_GROUPS: tl.constexpr = 4
        flattened: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 8], [1, 8, 4], [4, 1, 1], [2, 1, 0]
        )
        folded = tle.gpu.set_layout(tl.reshape(products, (4, 8, 32)), flattened)
        packets0: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 1, 2, 4],
            [1, ROWS_PER_WARP, COLUMN_GROUPS, 1, 1],
            [4, 1, 1, 1, 1],
            [4, 3, 2, 1, 0],
        )
        staged0 = tle.gpu.set_layout(
            tl.reshape(folded, (4, ROWS_PER_WARP, COLUMN_GROUPS, 2, 4)), packets0
        )
        even0, odd0 = tl.split(tl.permute(staged0, (0, 1, 2, 4, 3)))
        lane_layout0: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 1, 4],
            [1, ROWS_PER_WARP, COLUMN_GROUPS, 1],
            [4, 1, 1, 1],
            [3, 2, 1, 0],
        )
        ROW_XOR0: tl.constexpr = ROWS_PER_WARP >> 1
        second_half0 = (
            tl.arange(0, ROWS_PER_WARP)[None, :, None, None] & ROW_XOR0
        ) != 0
        second_half0 = tle.gpu.set_layout(
            tl.broadcast_to(second_half0, (4, ROWS_PER_WARP, COLUMN_GROUPS, 4)),
            lane_layout0,
        )
        first0 = tle.gpu.set_layout(even0, lane_layout0)
        second0 = tle.gpu.set_layout(odd0, lane_layout0)
        keep0 = tl.where(second_half0, second0, first0)
        send0 = tl.where(second_half0, first0, second0)
        partner0 = tl.arange(0, ROWS_PER_WARP)[None, :, None, None] ^ ROW_XOR0
        partner0 = tle.gpu.set_layout(
            tl.broadcast_to(partner0, (4, ROWS_PER_WARP, COLUMN_GROUPS, 4)),
            lane_layout0,
        )
        value0 = keep0 + tl.gather(send0, partner0, axis=1)
        packets1: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 1, 2, 2],
            [1, ROWS_PER_WARP, COLUMN_GROUPS, 1, 1],
            [4, 1, 1, 1, 1],
            [4, 3, 2, 1, 0],
        )
        staged1 = tle.gpu.set_layout(
            tl.reshape(value0, (4, ROWS_PER_WARP, COLUMN_GROUPS, 2, 2)), packets1
        )
        even1, odd1 = tl.split(tl.permute(staged1, (0, 1, 2, 4, 3)))
        lane_layout1: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 1, 2],
            [1, ROWS_PER_WARP, COLUMN_GROUPS, 1],
            [4, 1, 1, 1],
            [3, 2, 1, 0],
        )
        ROW_XOR1: tl.constexpr = ROWS_PER_WARP >> 2
        second_half1 = (
            tl.arange(0, ROWS_PER_WARP)[None, :, None, None] & ROW_XOR1
        ) != 0
        second_half1 = tle.gpu.set_layout(
            tl.broadcast_to(second_half1, (4, ROWS_PER_WARP, COLUMN_GROUPS, 2)),
            lane_layout1,
        )
        first1 = tle.gpu.set_layout(even1, lane_layout1)
        second1 = tle.gpu.set_layout(odd1, lane_layout1)
        keep1 = tl.where(second_half1, second1, first1)
        send1 = tl.where(second_half1, first1, second1)
        partner1 = tl.arange(0, ROWS_PER_WARP)[None, :, None, None] ^ ROW_XOR1
        partner1 = tle.gpu.set_layout(
            tl.broadcast_to(partner1, (4, ROWS_PER_WARP, COLUMN_GROUPS, 2)),
            lane_layout1,
        )
        value1 = keep1 + tl.gather(send1, partner1, axis=1)
        even2, odd2 = tl.split(value1)
        lane_layout2: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 1], [1, ROWS_PER_WARP, COLUMN_GROUPS], [4, 1, 1], [2, 1, 0]
        )
        ROW_XOR2: tl.constexpr = ROWS_PER_WARP >> 3
        second_half2 = (tl.arange(0, ROWS_PER_WARP)[None, :, None] & ROW_XOR2) != 0
        second_half2 = tle.gpu.set_layout(
            tl.broadcast_to(second_half2, (4, ROWS_PER_WARP, COLUMN_GROUPS)),
            lane_layout2,
        )
        first2 = tle.gpu.set_layout(even2, lane_layout2)
        second2 = tle.gpu.set_layout(odd2, lane_layout2)
        keep2 = tl.where(second_half2, second2, first2)
        send2 = tl.where(second_half2, first2, second2)
        partner2 = tl.arange(0, ROWS_PER_WARP)[None, :, None] ^ ROW_XOR2
        partner2 = tle.gpu.set_layout(
            tl.broadcast_to(partner2, (4, ROWS_PER_WARP, COLUMN_GROUPS)),
            lane_layout2,
        )
        value2 = keep2 + tl.gather(send2, partner2, axis=1)
        head_warp_column = tl.reshape(value2, (2, 2, 8, 4))
        by_column = tl.reshape(tl.permute(head_warp_column, (0, 3, 2, 1)), (2, 32, 2))
        partials = tle.gpu.alloc(
            (2, 32, 2),
            tl.float32,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
            init_value=by_column,
        )
        scatter_writer: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 2], [1, 32, 1], [2, 2, 1], [2, 1, 0]
        )
        head_idx = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, 2)[:, None, None], (2, 32, 2)), scatter_writer
        )
        col_idx = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, 32)[None, :, None], (2, 32, 2)), scatter_writer
        )
        warp_idx = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, 2)[None, None, :], (2, 32, 2)), scatter_writer
        )
        votes = tl.load(tle.gpu.local_ptr(partials, (head_idx, col_idx, warp_idx)))
        result = tl.sum(votes, axis=2)
        output_cols = tle.gpu.set_layout(
            col_offsets, tle.gpu.SlicedEncoding(2, scatter_writer)
        )
        tl.store(Out + output_cols, tl.where(live, result, 0.0))
    else:
        warp_partial = tle.gpu.set_layout(tl.sum(products, axis=2), output_layout)
        result = tl.sum(warp_partial, axis=1)
        output_cols = tle.gpu.set_layout(
            col_offsets, tle.gpu.SlicedEncoding(1, output_layout)
        )
        tl.store(Out + output_cols, tl.where(live, result, 0.0))


@triton.jit
def _decode_head_pair(
    Q,
    K,
    V,
    Cache,
    Slope,
    Slots,
    Out,
    HEADS: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    COLS: tl.constexpr,
    ROW_STEP: tl.constexpr,
    USE_INTERLEAVED_REDUCTION: tl.constexpr = False,
    QKV_STRIDES: tl.constexpr = None,
):
    group = tl.program_id(1)
    batch = group // (HEADS // 2)
    heads = group * 2 % HEADS + tl.arange(0, 2)
    cols = tl.program_id(0) * COLS + tl.arange(0, COLS)
    rows = tl.arange(0, ROW_STEP)
    if COLS >= 64:
        # The two warps per head own separate column segments. Their row
        # reductions stay within a warp.
        state_layout: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 8], [1, ROW_STEP, 32 // ROW_STEP], [2, 1, 2], [2, 1, 0]
        )
        head_rows: tl.constexpr = tle.gpu.SlicedEncoding(2, state_layout)
        head_cols: tl.constexpr = tle.gpu.SlicedEncoding(1, state_layout)
        row_cols: tl.constexpr = tle.gpu.SlicedEncoding(0, state_layout)
        heads = tle.gpu.set_layout(heads, tle.gpu.SlicedEncoding(1, head_rows))
        rows = tle.gpu.set_layout(rows, tle.gpu.SlicedEncoding(0, head_rows))
        cols = tle.gpu.set_layout(cols, tle.gpu.SlicedEncoding(0, row_cols))
    row_base = (batch * HEADS + heads) * 128
    q_base, k_base, v_base = _qkv_row_starts(batch, heads, row_base, QKV_STRIDES)

    slot = tl.load(Slots + batch)
    tl.device_assert(slot < CACHE_ROWS, "slot exceeds KV cache capacity")
    live = (slot >= 0) & (slot < CACHE_ROWS)
    # Consecutive heads share the slot lookup. Each head owns its cache
    # tiles and output elements.
    cache_head = slot.to(tl.int64) * (HEADS * 128 * 128) + heads * (128 * 128)
    cache_columns = Cache + cache_head[:, None, None] + cols[None, None, :]
    value_ptr = V + v_base[:, None] + cols[None, :]
    if COLS >= 64:
        value_ptr = tle.gpu.set_layout(value_ptr, head_cols)
    value = tl.load(value_ptr)
    decay = tl.exp(-tl.load(Slope + heads))
    partial = tl.full((2, ROW_STEP, COLS), 0.0, tl.float32)
    if COLS >= 64:
        partial = tle.gpu.set_layout(partial, state_layout)
    # Issue adjacent row loads together on the wide path before writing
    # either tile. The two tiles cover disjoint cache addresses.
    ROW_TILES: tl.constexpr = 2 if COLS >= 64 else 1
    for offset in range(0, 128, ROW_STEP * ROW_TILES):
        tiles = ()
        for tile in tl.static_range(ROW_TILES):
            tile_rows = rows + offset + tile * ROW_STEP
            key_ptr = K + (k_base[:, None] + tile_rows[None, :])
            query_ptr = Q + (q_base[:, None] + tile_rows[None, :])
            ptr = cache_columns + tile_rows[None, :, None] * 128
            if COLS >= 64:
                key_ptr = tle.gpu.set_layout(key_ptr, head_rows)
                query_ptr = tle.gpu.set_layout(query_ptr, head_rows)
                ptr = tle.gpu.set_layout(ptr, state_layout)
            key = tl.load(key_ptr)
            query = tl.load(query_ptr)
            previous = tl.load(ptr, live, 0)
            tiles += ((ptr, previous, key, query),)
        for tile in tl.static_range(ROW_TILES):
            ptr, previous, key, query = tiles[tile]
            updated = (
                decay[:, None, None] * previous.to(tl.float32)
                + key[:, :, None] * value[:, None, :]
            )
            tl.store(ptr, updated, live)
            partial += query[:, :, None] * updated

    if COLS >= 64 and USE_INTERLEAVED_REDUCTION:
        # Move high row bits to the registers of lanes that own the
        # corresponding subpacket of contiguous columns.
        HIGH_ROWS: tl.constexpr = 2
        LOW_ROWS: tl.constexpr = ROW_STEP // HIGH_ROWS
        COLUMN_LANES: tl.constexpr = 32 // ROW_STEP
        PACKETS: tl.constexpr = COLS // 8
        original: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 1, 1, 8],
            [1, HIGH_ROWS, LOW_ROWS, COLUMN_LANES, 1],
            [2, 1, 1, 2, 1],
            [4, 3, 2, 1, 0],
        )
        interleaved: tl.constexpr = tle.gpu.BlockEncoding(
            [1, HIGH_ROWS, 1, 1, 8 // HIGH_ROWS],
            [1, 1, LOW_ROWS, COLUMN_LANES, HIGH_ROWS],
            [2, 1, 1, 2, 1],
            [3, 2, 4, 1, 0],
        )
        rank5 = tle.gpu.set_layout(
            tl.reshape(partial, (2, HIGH_ROWS, LOW_ROWS, PACKETS, 8)), original
        )
        rank5 = tle.gpu.set_layout(rank5, interleaved)
        folded = tl.sum(rank5, axis=1)
        FINAL_ROWS: tl.constexpr = ROW_STEP // 4
        stage_two_source: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 1, 1, 4],
            [1, 2, FINAL_ROWS, COLUMN_LANES, 2],
            [2, 1, 1, 2, 1],
            [3, 2, 1, 4, 0],
        )
        stage_two_dest: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 2, 1, 1, 2],
            [1, 1, FINAL_ROWS, COLUMN_LANES, 4],
            [2, 1, 1, 2, 1],
            [3, 2, 4, 1, 0],
        )
        middle = tl.reshape(folded, (2, 2, FINAL_ROWS, PACKETS, 8))
        middle = tle.gpu.set_layout(middle, stage_two_source)
        middle = tle.gpu.set_layout(middle, stage_two_dest)
        folded = tl.sum(tl.sum(middle, axis=1), axis=1)
        rank4: tl.constexpr = tle.gpu.SlicedEncoding(1, stage_two_dest)
        rank3: tl.constexpr = tle.gpu.SlicedEncoding(1, rank4)
        head_packet: tl.constexpr = tle.gpu.SlicedEncoding(2, rank3)
        packet_col: tl.constexpr = tle.gpu.SlicedEncoding(0, rank3)
        output_heads = tle.gpu.set_layout(
            row_base, tle.gpu.SlicedEncoding(1, head_packet)
        )
        pack = tle.gpu.set_layout(
            tl.arange(0, PACKETS), tle.gpu.SlicedEncoding(0, head_packet)
        )
        subcolumn = tle.gpu.set_layout(
            tl.arange(0, 8), tle.gpu.SlicedEncoding(0, packet_col)
        )
        offset = (
            output_heads[:, None, None]
            + tl.program_id(0) * COLS
            + pack[None, :, None] * 8
            + subcolumn[None, None, :]
        )
        output_ptr = tle.gpu.set_layout(Out + offset, rank3)
        result = tle.gpu.set_layout(folded, rank3)
        tl.store(output_ptr, tl.where(live, result, 0.0))
    else:
        result = tl.sum(partial, axis=1)
        output_ptr = Out + row_base[:, None] + cols[None, :]
        if COLS >= 64:
            output_ptr = tle.gpu.set_layout(output_ptr, head_cols)
        tl.store(output_ptr, tl.where(live, result, 0.0))


def _decode_tile(sequence_heads, dim, cache_value_stride):
    width = triton.next_power_of_2(dim)
    if cache_value_stride == 1 and width == 128:
        # Narrow column tiles expose more CTAs on small batches.
        if sequence_heads <= 8:
            return 8, 128, True
        if sequence_heads <= 40:
            return 16, 128, True
        # Small decode grids keep all reduction rows in one tile. Folding
        # smaller row tiles lowers register pressure once many heads are live.
        if sequence_heads <= 136:
            return 32, 128, False
        if 224 <= sequence_heads <= 320 or sequence_heads >= 896:
            return 64, 32, False
    return min(32, width), min(64, width), False


def lightning_attention_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update distinct valid slots in-place and return a [batch, heads * dim] tensor.

    Negative slots are padding with zero output. ``BLOCK_SIZE`` is accepted
    for vLLM compatibility. The launch tiles depend on the workload.
    """
    if q.ndim != 4 or q.shape[2] != 1 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("decode expects matching [batch, heads, 1, dim] q, k and v")
    batch, heads, _, dim = q.shape
    if kv_caches.ndim != 4 or kv_caches.shape[1:] != (heads, dim, dim):
        raise ValueError("cache must have shape [slots, heads, dim, dim]")
    if slot_idx.ndim != 1 or slot_idx.numel() != batch or slope_rate.numel() != heads:
        raise ValueError("decode requires one slot per sequence and one slope per head")
    if any(x.device != q.device for x in (k, v, kv_caches, slope_rate, slot_idx)):
        raise ValueError("decode tensors must share a device")
    if q.device.type != "musa":
        raise NotImplementedError("MThreads Lightning Attention decode requires MUSA")
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if any(x.dtype not in supported for x in (q, k, v, kv_caches, slope_rate)):
        raise NotImplementedError("decode supports float16, bfloat16 and float32")
    if slot_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError("slot indices must be int32 or int64")
    if BLOCK_SIZE <= 0:
        raise ValueError("BLOCK_SIZE must be positive")
    if dim > 512:
        raise NotImplementedError("MThreads decode supports head dimensions up to 512")

    output = torch.empty((batch, heads * dim), dtype=q.dtype, device=q.device)
    if batch == 0 or heads == 0 or dim == 0:
        return output

    slope = slope_rate.reshape(-1)
    wide_offset = (
        max(
            batch * heads * dim,
            batch * slot_idx.stride(0),
            heads * slope.stride(0),
            *(batch * x.stride(0) + heads * x.stride(1) for x in (q, k, v)),
        )
        >= 2**31
    )
    sequence_heads = batch * heads
    use_vector_layout = (
        _HAS_DECODE_LAYOUT
        and dim == 128
        and not wide_offset
        and q.dtype == k.dtype == v.dtype == slope.dtype == torch.float32
        and kv_caches.dtype == torch.bfloat16
        and all(x.stride(-1) == 1 for x in (q, k, v))
        and all(x.is_contiguous() for x in (kv_caches, slope, slot_idx))
    )
    use_head_pair = use_vector_layout and sequence_heads >= 200 and heads % 2 == 0
    use_packed_bf16 = (
        use_vector_layout
        and _HAS_DECODE_SHARED
        and _HAS_BF16_CAST_PACKING
        and torch_device_fn.get_device_capability(q.device) == (3, 1)
        and os.environ.get("TRITON_MUSA_ENABLE_LLVM_SLP", "").strip().lower()
        not in {"0", "false", "off"}
    )
    launch_options = {"enable_bf16_cast_packing": True} if use_packed_bf16 else {}
    if use_vector_layout and not all(x.is_contiguous() for x in (q, k, v)):
        launch_options["QKV_STRIDES"] = tuple(
            x.stride(axis) for x in (q, k, v) for axis in (0, 1)
        )
    with torch_device_fn.device(q.device):
        if use_packed_bf16 and heads == 8 and batch == 3:
            # Fewer CTAs than the eight-column tile, with the same 128-bit cache transactions.
            _decode_warp_reduction[(batch, heads, 8)](
                q,
                k,
                v,
                kv_caches,
                slope,
                slot_idx,
                output,
                heads,
                kv_caches.size(0),
                True,
                True,
                COLS=16,
                num_warps=4,
                **launch_options,
            )
            return output
        if use_vector_layout and sequence_heads <= 24:
            _decode_narrow_warp_reduction[(batch, heads, 16)](
                q,
                k,
                v,
                kv_caches,
                slope,
                slot_idx,
                output,
                heads,
                kv_caches.size(0),
                num_warps=4,
                **launch_options,
            )
            return output
        if use_vector_layout and sequence_heads <= 200 and not use_head_pair:
            _decode_warp_reduction[(4, sequence_heads)](
                q,
                k,
                v,
                kv_caches,
                slope,
                slot_idx,
                output,
                heads,
                kv_caches.size(0),
                _HAS_DECODE_SHARED and sequence_heads <= 192,
                use_packed_bf16,
                STAGGER_STATE=(
                    use_packed_bf16
                    and heads == 8
                    and 16 <= batch <= 24
                    and kv_caches.size(0) < 2**31
                ),
                # Issue cache reads ahead of V and decay for this tile.
                EARLY_KV_LOADS=use_packed_bf16 and heads == 8 and 4 <= batch <= 24,
                ADJACENT_STATE=(
                    use_packed_bf16
                    and heads == 8
                    and 14 <= batch <= 15
                    and kv_caches.size(0) < 2**31
                ),
                num_warps=4,
                **launch_options,
            )
            return output

        if use_head_pair:
            # This layout trades register pressure for fewer instructions.
            # The lower-register layout retains higher occupancy at larger grids.
            if sequence_heads <= 264:
                _decode_head_pair_warp_reduction[(4, sequence_heads // 2)](
                    q,
                    k,
                    v,
                    kv_caches,
                    slope,
                    slot_idx,
                    output,
                    heads,
                    kv_caches.size(0),
                    STAGGER_STATE=(
                        use_packed_bf16 and heads == 8 and kv_caches.size(0) < 2**31
                    ),
                    num_warps=4,
                    **launch_options,
                )
                return output
            # Packed casts make the 64-column tile profitable at smaller grids.
            wide_start = 384 if use_packed_bf16 else 488
            if wide_start <= sequence_heads < 968:
                cols, row_step = 64, 8
            elif 968 <= sequence_heads < 1480:
                cols, row_step = 128, 4
            else:
                cols, row_step = 32, 16
            _decode_head_pair[(128 // cols, sequence_heads // 2)](
                q,
                k,
                v,
                kv_caches,
                slope,
                slot_idx,
                output,
                heads,
                kv_caches.size(0),
                cols,
                row_step,
                use_packed_bf16,
                num_warps=4,
                **launch_options,
            )
            return output

        cols, row_step, batch_first = _decode_tile(
            sequence_heads, dim, kv_caches.stride(3)
        )
        tiles = triton.cdiv(dim, cols)
        grid = (batch, heads, tiles) if batch_first else (tiles, sequence_heads)
        _decode_kernel[grid](
            q,
            k,
            v,
            kv_caches,
            slope,
            slot_idx,
            output,
            heads,
            dim,
            triton.next_power_of_2(dim),
            cols,
            row_step,
            wide_offset,
            batch_first,
            kv_caches.size(0),
            q.stride(0),
            q.stride(1),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(3),
            *kv_caches.stride(),
            slope.stride(0),
            slot_idx.stride(0),
            num_warps=4,
        )
    return output
