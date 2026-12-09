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

"""PPU raw grouped W4/W8 square, narrow, wide64, and wide128 Marlin MoE kernels."""

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe.primitives import (
    _TL_QUANT_TYPE_FP4_E2M1,
    _TL_QUANT_TYPE_FP8_E4M3,
    _TL_QUANT_TYPE_UINT4B8,
    _TL_QUANT_TYPE_UINT8B128,
    EXPERT_ID_MASK,
    SHORT_TILE_FLAG,
    W8_HALF_TILE_BYTES,
    W8_TILE_BYTES,
    apply_fp8_nan_mask,
    commit_copy_group,
    copy_tile_async,
    decode_fp8_7op_qnan,
    decode_i4_register,
    decode_int8_fragments,
    decode_mx_register,
    decode_w4_fragment_pair,
    load_activation_fragment_x2,
    load_matrix_x4,
    load_w8_packed_scales,
    mma_bf16_m16n8,
    mma_bf16_square,
    mma_wide_subtile,
    mx_scale_fragment,
    mx_scale_source,
    prefetch_quantized_tile,
    prefetch_w4_square,
    reduce_fp8_quad_nan,
    store_narrow8_tile,
    store_wide_tile_direct,
    w8_scale_fragment,
    w8_slot_address,
    wait_w8_tile,
)
from flaggems_vllm.utils import libentry

try:
    from triton.experimental.tle import language as tle_async
except ImportError:
    tle_async = None


@triton.jit
def square_accumulate(
    qmem,
    amem,
    weight_bytes,
    activations,
    scales,
    QN,
    reduction_size: tl.constexpr,
    row_tile,
    expert,
    n0,
    warp,
    SE,
    SG,
    SN,
    FP8: tl.constexpr,
    FAST: tl.constexpr,
    initial_dep=None,
    SCALE_PAIR: tl.constexpr = False,
):
    if initial_dep is None:
        copy_token = tl.full((256,), 0, tl.int32)
        copy_token = prefetch_quantized_tile(
            w8_slot_address(qmem, 0),
            w8_slot_address(amem, 0),
            weight_bytes,
            activations,
            QN,
            reduction_size,
            row_tile,
            0,
            copy_token,
            16,
            IS_SPLIT_Q=True,
        )
    else:
        copy_token = initial_dep
    c0 = tl.full((256,), 0.0, tl.float32)
    c1 = c0
    c2 = c0
    c3 = c0
    c4 = c0
    c5 = c0
    c6 = c0
    c7 = c0
    na0 = tl.full((256,), 0, tl.uint32)
    na1 = na0
    # One packed BF16 load covers two successive K128 groups.
    tiles_per_scale_load: tl.constexpr = 2 if SCALE_PAIR else 1
    unroll: tl.constexpr = (
        2 if FP8 and reduction_size % 256 == 0 and not SCALE_PAIR else 1
    )
    for chunk in tl.range(
        reduction_size // (tiles_per_scale_load * 128), loop_unroll_factor=unroll
    ):
        if SCALE_PAIR:
            scale0, scale1 = load_w8_packed_scales(
                scales + expert * SE + n0 * SN + chunk * 2 * SG, SN, FAST
            )
        for inner_k in tl.static_range(tiles_per_scale_load):
            k_tile = chunk * tiles_per_scale_load + inner_k
            if not SCALE_PAIR:
                scale0 = tl.load(scales + expert * SE + k_tile * SG + n0 * SN)
                scale1 = tl.load(scales + expert * SE + k_tile * SG + (n0 + 8) * SN)
            if k_tile + 1 < reduction_size // 128:
                copy_token = prefetch_quantized_tile(
                    w8_slot_address(qmem, (k_tile + 1) % 2),
                    w8_slot_address(amem, (k_tile + 1) % 2),
                    weight_bytes,
                    activations,
                    QN,
                    reduction_size,
                    row_tile,
                    k_tile + 1,
                    copy_token,
                    16,
                    IS_SPLIT_Q=True,
                )
                copy_token = wait_w8_tile(copy_token, True)
            else:
                copy_token = wait_w8_tile(copy_token, False)
            s0 = w8_scale_fragment(scale0, inner_k, SCALE_PAIR, FP8 and FAST)
            s1 = w8_scale_fragment(scale1, inner_k, SCALE_PAIR, FP8 and FAST)
            qhere = w8_slot_address(qmem, k_tile % 2)
            ahere = w8_slot_address(amem, k_tile % 2)
            for group in tl.static_range(4):
                r0, r1, r2, r3 = load_matrix_x4(
                    qhere + (warp // 4) * W8_HALF_TILE_BYTES,
                    (warp % 4) * 16,
                    64,
                    group * 32,
                    copy_token,
                )
                for part in tl.static_range(2):
                    q0 = r0 if part == 0 else r1
                    q8 = r2 if part == 0 else r3
                    sub = group * 2 + part
                    if FP8:
                        a0, a1, na0 = decode_fp8_7op_qnan(q0, s0, na0, FAST)
                        a2, a3, na1 = decode_fp8_7op_qnan(q8, s1, na1, FAST)
                        b0, b1, b2, b3 = load_matrix_x4(
                            ahere + sub // 4 * 2048, 0, 16, sub % 4 * 32, copy_token
                        )
                    else:
                        b0, b1, b2, b3 = load_matrix_x4(
                            ahere + sub // 4 * 2048, 0, 16, sub % 4 * 32, copy_token
                        )
                        a0, a1, a2, a3 = decode_int8_fragments(q0, q8, s0, s1)
                    c0, c1, c2, c3, c4, c5, c6, c7 = mma_bf16_square(
                        a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, c4, c5, c6, c7
                    )
            tl.debug_barrier()
    acc = (c0, c1, c2, c3, c4, c5, c6, c7)
    return apply_fp8_nan_mask(acc, na0, na1, 16) if FP8 else acc


@triton.jit
def marlin_moe_gemm_grouped_square_kernel(
    activations,
    weight_bytes,
    output_tile,
    scales,
    router_weights,
    route_ids,
    block_experts,
    padded_count,
    num_columns: tl.constexpr,
    reduction_size: tl.constexpr,
    VALID,
    QE,
    QN,
    SE,
    SG,
    SN,
    CM,
    CN,
    MUL: tl.constexpr,
    scale_flags,
    FP8: tl.constexpr,
    USE32: tl.constexpr = False,
    PAIRED_DOWN: tl.constexpr = False,
    SCALE_PAIR: tl.constexpr = False,
    PREFETCH_ROUTES: tl.constexpr = False,
    PACK_WIDTH: tl.constexpr = False,
):
    tl.static_assert(num_columns % 128 == 0 and reduction_size % 128 == 0)
    pid = tl.program_id(0)
    row_tile = pid // (num_columns // 128)
    col_tile = pid % (num_columns // 128)
    if row_tile * 16 >= tl.load(padded_count):
        return
    offset_type: tl.constexpr = tl.int32 if USE32 else tl.int64
    expert_word = tl.load(block_experts + row_tile)
    if PACK_WIDTH:
        expert = (expert_word & EXPERT_ID_MASK).to(offset_type)
        short_tile = (expert_word & SHORT_TILE_FLAG) != 0
    else:
        expert = expert_word.to(offset_type)
    thread = tl.arange(0, 256)
    lane = thread % 32
    warp = thread // 32
    lane_group = lane // 4
    lane_in_group = lane % 4
    n0 = col_tile * 128 + warp * 16 + lane_group
    qmem = tle_async.gpu.alloc(
        [2, W8_TILE_BYTES],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    amem = tle_async.gpu.alloc(
        [2, 16 * 128 * 2],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    weight_smem = w8_slot_address(qmem, 0)
    activation_smem = w8_slot_address(amem, 0)
    weight_base = weight_bytes + expert * QE + col_tile * 128 * QN
    inner_n = warp * 16 + lane_group
    if not PACK_WIDTH:
        short_tile = tl.load(route_ids + row_tile * 16 + 8) >= VALID
    if short_tile:
        if PAIRED_DOWN:
            copy_token = tl.full((256,), 0, tl.int32)
            copy_token = prefetch_quantized_tile(
                weight_smem,
                activation_smem,
                weight_base,
                activations,
                QN,
                reduction_size,
                row_tile * 2,
                0,
                copy_token,
                8,
                True,
                PAIRED_ROWS=True,
            )
        else:
            copy_token = None
        if PREFETCH_ROUTES:
            early0 = tl.load(route_ids + row_tile * 16 + 2 * lane_in_group)
            early1 = tl.load(route_ids + row_tile * 16 + 2 * lane_in_group + 1)
            if MUL:
                w0 = tl.load(
                    router_weights + early0.to(offset_type), early0 < VALID, other=0
                ).to(tl.float32)
                w1 = tl.load(
                    router_weights + early1.to(offset_type), early1 < VALID, other=0
                ).to(tl.float32)
        tile_inputs = (
            weight_smem,
            activation_smem,
            weight_base,
            activations,
            scales,
            QN,
        )
        tile_coordinates = (row_tile * 2, expert, n0, inner_n, SE, SG, SN)
        if FP8:
            can_fold = (
                tl.load(scale_flags + expert) != 0 if scale_flags is not None else False
            )
            if can_fold:
                c0, c1, c2, c3 = w8_narrow_accumulate(
                    *tile_inputs,
                    reduction_size,
                    *tile_coordinates,
                    True,
                    True,
                    IS_SPLIT_Q=True,
                    initial_dep=copy_token,
                    PAIRED_ROWS=PAIRED_DOWN,
                    SCALE_PAIR=SCALE_PAIR,
                )
            else:
                c0, c1, c2, c3 = w8_narrow_accumulate(
                    *tile_inputs,
                    reduction_size,
                    *tile_coordinates,
                    True,
                    False,
                    IS_SPLIT_Q=True,
                    initial_dep=copy_token,
                    PAIRED_ROWS=PAIRED_DOWN,
                    SCALE_PAIR=SCALE_PAIR,
                )
        else:
            c0, c1, c2, c3 = w8_narrow_accumulate(
                *tile_inputs,
                reduction_size,
                *tile_coordinates,
                False,
                False,
                IS_SPLIT_Q=True,
                initial_dep=copy_token,
                PAIRED_ROWS=PAIRED_DOWN,
            )
        if PREFETCH_ROUTES:
            token0 = early0.to(offset_type)
            token1 = early1.to(offset_type)
        else:
            token0 = tl.load(route_ids + row_tile * 16 + 2 * lane_in_group).to(
                offset_type
            )
            token1 = tl.load(route_ids + row_tile * 16 + 2 * lane_in_group + 1).to(
                offset_type
            )
        store_narrow8_tile(
            c0,
            c1,
            c2,
            c3,
            output_tile,
            router_weights,
            token0,
            token1,
            VALID,
            n0,
            CM,
            CN,
            MUL,
            w0=w0 if (MUL and PREFETCH_ROUTES) else None,
            w1=w1 if (MUL and PREFETCH_ROUTES) else None,
        )
        return
    if PAIRED_DOWN:
        copy_token = tl.full((256,), 0, tl.int32)
        copy_token = prefetch_quantized_tile(
            weight_smem,
            activation_smem,
            weight_base,
            activations,
            QN,
            reduction_size,
            row_tile,
            0,
            copy_token,
            16,
            IS_SPLIT_Q=True,
        )
    else:
        copy_token = None
    if PREFETCH_ROUTES:
        tokens = ()
        weights = ()
        for j in tl.static_range(4):
            token = tl.load(route_ids + row_tile * 16 + lane_in_group + 4 * j)
            tokens += (token,)
            if MUL:
                weight = tl.load(
                    router_weights + token.to(offset_type), token < VALID, other=0
                ).to(tl.float32)
                weights += (weight,)
    tile_inputs = (qmem, amem, weight_base, activations, scales, QN)
    tile_coordinates = (row_tile, expert, n0, warp, SE, SG, SN)
    if FP8:
        can_fold = (
            tl.load(scale_flags + expert) != 0 if scale_flags is not None else False
        )
        if can_fold:
            c = square_accumulate(
                *tile_inputs,
                reduction_size,
                *tile_coordinates,
                True,
                True,
                initial_dep=copy_token,
                SCALE_PAIR=SCALE_PAIR,
            )
        else:
            c = square_accumulate(
                *tile_inputs,
                reduction_size,
                *tile_coordinates,
                True,
                False,
                initial_dep=copy_token,
                SCALE_PAIR=SCALE_PAIR,
            )
    else:
        c = square_accumulate(
            *tile_inputs,
            reduction_size,
            *tile_coordinates,
            False,
            False,
            initial_dep=copy_token,
        )
    if PREFETCH_ROUTES:
        for j in tl.static_range(4):
            token = tokens[j].to(offset_type)
            v0 = c[j]
            v1 = c[j + 4]
            if MUL:
                w = weights[j]
                v0 *= w
                v1 *= w
            tl.store(
                output_tile + token * CM + n0 * CN,
                v0.to(output_tile.dtype.element_ty),
                token < VALID,
            )
            tl.store(
                output_tile + token * CM + (n0 + 8) * CN,
                v1.to(output_tile.dtype.element_ty),
                token < VALID,
            )
    else:
        store_wide_tile_direct(
            c,
            output_tile,
            router_weights,
            route_ids,
            row_tile * 16,
            VALID,
            n0,
            lane_in_group,
            CM,
            CN,
            16,
            MUL,
            offset_type,
        )


@libentry()
@triton.jit
def raw_w4_square_kernel(
    activations,
    weight_bytes,
    output_tile,
    scales,
    router_weights,
    route_ids,
    block_experts,
    padded_count,
    num_columns: tl.constexpr,
    reduction_size: tl.constexpr,
    VALID,
    QE,
    QN,
    SE,
    SG,
    SN,
    CM,
    CN,
    MUL: tl.constexpr,
    MX: tl.constexpr,
    PACKED_SCALE: tl.constexpr,
    ROWS: tl.constexpr = 16,
    USE32: tl.constexpr = False,
):
    tl.static_assert(num_columns % 64 == 0 and reduction_size % 128 == 0)
    tl.static_assert(ROWS == 8 or ROWS == 16)
    pid = tl.program_id(0)
    row_tile = pid // (num_columns // 64)
    col_tile = pid % (num_columns // 64)
    if row_tile * ROWS >= tl.load(padded_count):
        return
    offset_type: tl.constexpr = tl.int32 if USE32 else tl.int64
    expert = tl.load(block_experts + row_tile).to(offset_type)
    thread = tl.arange(0, 128)
    lane = thread % 32
    warp = thread // 32
    lane_group = lane // 4
    lane_in_group = lane % 4
    n0 = col_tile * 64 + warp * 16 + lane_group
    qm = tle_async.gpu.alloc(
        [2 * 64 * 64],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    am = tle_async.gpu.alloc(
        [ROWS * 512],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    weight_smem = tle_async.gpu.local_ptr(qm, (0,)).to(tl.int64).to(tl.int32)
    activation_smem = tle_async.gpu.local_ptr(am, (0,)).to(tl.int64).to(tl.int32)
    weight_base = weight_bytes + expert * QE + col_tile * 64 * QN
    copy_token = tl.full((128,), 0, tl.int32)
    copy_token = prefetch_w4_square(
        weight_smem,
        activation_smem,
        weight_base,
        activations,
        QN,
        reduction_size,
        row_tile,
        0,
        copy_token,
        ROWS,
    )
    c0 = tl.full((128,), 0.0, tl.float32)
    c1 = c0
    c2 = c0
    c3 = c0
    c4 = c0
    c5 = c0
    c6 = c0
    c7 = c0
    for k_tile in range(reduction_size // 128):
        if MX:
            scale_ptr = scales + expert * SE + (k_tile * 4) * SG + n0 * SN
            src0 = mx_scale_source(scale_ptr, PACKED_SCALE)
            src1 = mx_scale_source(scale_ptr + 8 * SN, PACKED_SCALE)
        if not MX and ROWS == 16:
            scale0 = tl.load(scales + expert * SE + k_tile * SG + n0 * SN)
            scale1 = tl.load(scales + expert * SE + k_tile * SG + (n0 + 8) * SN)
        if k_tile + 1 < reduction_size // 128:
            copy_token = prefetch_w4_square(
                weight_smem + ((k_tile + 1) % 2) * 4096,
                activation_smem + ((k_tile + 1) % 2) * (ROWS * 256),
                weight_base,
                activations,
                QN,
                reduction_size,
                row_tile,
                k_tile + 1,
                copy_token,
                ROWS,
            )
            copy_token = wait_w8_tile(copy_token, True)
        else:
            copy_token = wait_w8_tile(copy_token, False)
        qhere = weight_smem + (k_tile % 2) * 4096
        ahere = activation_smem + (k_tile % 2) * (ROWS * 256)
        if not MX:
            if ROWS == 8:
                scale0 = tl.load(scales + expert * SE + k_tile * SG + n0 * SN)
                scale1 = tl.load(scales + expert * SE + k_tile * SG + (n0 + 8) * SN)
            s0 = scale0.to(tl.uint16, bitcast=True).to(tl.uint32)
            s1 = scale1.to(tl.uint16, bitcast=True).to(tl.uint32)
            s0 = s0 | (s0 << 16)
            s1 = s1 | (s1 << 16)
        for group in tl.static_range(2):
            r0, r1, r2, r3 = load_matrix_x4(
                qhere, warp * 16, 64, group * 32, copy_token
            )
            for chunk in tl.static_range(2):
                if MX:
                    s0 = mx_scale_fragment(src0, SG, group * 2 + chunk, PACKED_SCALE)
                    s1 = mx_scale_fragment(src1, SG, group * 2 + chunk, PACKED_SCALE)
                q0 = r0 if chunk == 0 else r1
                q8 = r2 if chunk == 0 else r3
                for part in tl.static_range(2):
                    a0, a1, a2, a3 = decode_w4_fragment_pair(q0, q8, s0, s1, part, MX)
                    sub = group * 4 + chunk * 2 + part
                    if ROWS == 8:
                        b0, b1 = load_activation_fragment_x2(
                            ahere + (sub // 4) * 1024, (sub % 4) * 32, lane
                        )
                        c0, c1, c2, c3 = mma_bf16_m16n8(
                            a0, a2, a1, a3, b0, b1, c0, c1, c2, c3
                        )
                    else:
                        b0, b1, b2, b3 = load_matrix_x4(
                            ahere + (sub // 4) * 2048, 0, 16, (sub % 4) * 32, copy_token
                        )
                        c0, c1, c2, c3, c4, c5, c6, c7 = mma_bf16_square(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            b2,
                            b3,
                            c0,
                            c1,
                            c2,
                            c3,
                            c4,
                            c5,
                            c6,
                            c7,
                        )
        tl.debug_barrier()
    if ROWS == 8:
        token0 = tl.load(route_ids + row_tile * 8 + 2 * lane_in_group).to(offset_type)
        token1 = tl.load(route_ids + row_tile * 8 + 2 * lane_in_group + 1).to(
            offset_type
        )
        store_narrow8_tile(
            c0,
            c1,
            c2,
            c3,
            output_tile,
            router_weights,
            token0,
            token1,
            VALID,
            n0,
            CM,
            CN,
            MUL,
        )
    else:
        store_wide_tile_direct(
            (c0, c1, c2, c3, c4, c5, c6, c7),
            output_tile,
            router_weights,
            route_ids,
            row_tile * 16,
            VALID,
            n0,
            lane_in_group,
            CM,
            CN,
            16,
            MUL,
            offset_type,
        )


@triton.jit
def w8_narrow_accumulate(
    shared,
    ashared,
    qbase,
    activations,
    scales,
    QN,
    reduction_size: tl.constexpr,
    row_tile,
    expert,
    n0,
    inner_n,
    SE,
    SG,
    SN,
    FP8: tl.constexpr,
    FAST: tl.constexpr,
    IS_SPLIT_Q: tl.constexpr = False,
    initial_dep=None,
    PAIRED_ROWS: tl.constexpr = False,
    SCALE_PAIR: tl.constexpr = False,
):
    # Two K=128 buffers overlap AIU transfer and eight 16-K MMAs.
    lane = tl.arange(0, 256) % 32
    if initial_dep is None:
        copy_token = tl.full((256,), 0, tl.int32)
        copy_token = prefetch_quantized_tile(
            shared,
            ashared,
            qbase,
            activations,
            QN,
            reduction_size,
            row_tile,
            0,
            copy_token,
            8,
            IS_SPLIT_Q,
            PAIRED_ROWS=PAIRED_ROWS,
        )
    else:
        copy_token = initial_dep
    c0 = tl.full((256,), 0.0, tl.float32)
    c1 = c0
    c2 = c0
    c3 = c0
    na0 = tl.full((256,), 0, tl.uint32)
    na1 = na0
    # One packed BF16 load covers two successive K128 groups.
    tiles_per_scale_load: tl.constexpr = 2 if SCALE_PAIR else 1
    unroll: tl.constexpr = (
        2 if FP8 and reduction_size % 256 == 0 and not SCALE_PAIR else 1
    )
    for chunk in tl.range(
        reduction_size // (tiles_per_scale_load * 128), loop_unroll_factor=unroll
    ):
        if SCALE_PAIR:
            scale0, scale1 = load_w8_packed_scales(
                scales + expert * SE + n0 * SN + chunk * 2 * SG, SN, FAST
            )
        for inner_k in tl.static_range(tiles_per_scale_load):
            k_tile = chunk * tiles_per_scale_load + inner_k
            if not SCALE_PAIR:
                scale0 = tl.load(scales + expert * SE + k_tile * SG + n0 * SN)
                scale1 = tl.load(scales + expert * SE + k_tile * SG + (n0 + 8) * SN)
            if k_tile + 1 < reduction_size // 128:
                copy_token = prefetch_quantized_tile(
                    shared + (k_tile + 1) % 2 * W8_TILE_BYTES,
                    ashared + (k_tile + 1) % 2 * 2048,
                    qbase,
                    activations,
                    QN,
                    reduction_size,
                    row_tile,
                    k_tile + 1,
                    copy_token,
                    8,
                    IS_SPLIT_Q,
                    PAIRED_ROWS=PAIRED_ROWS,
                )
                copy_token = wait_w8_tile(copy_token, True)
            else:
                copy_token = wait_w8_tile(copy_token, False)
            s0 = w8_scale_fragment(scale0, inner_k, SCALE_PAIR, FP8 and FAST)
            s1 = w8_scale_fragment(scale1, inner_k, SCALE_PAIR, FP8 and FAST)
            here = shared + k_tile % 2 * W8_TILE_BYTES
            ahere = ashared + k_tile % 2 * 2048
            warp = inner_n // 16
            for group in tl.static_range(4):
                if IS_SPLIT_Q:
                    r0, r1, r2, r3 = load_matrix_x4(
                        here + (warp // 4) * W8_HALF_TILE_BYTES,
                        (warp % 4) * 16,
                        64,
                        group * 32,
                        copy_token,
                    )
                else:
                    r0, r1, r2, r3 = load_matrix_x4(
                        here, warp * 16, 128, group * 32, copy_token
                    )
                if PAIRED_ROWS:
                    first0, first1, second0, second1 = load_matrix_x4(
                        ahere, 0, 16, group * 32, copy_token
                    )
                for part in tl.static_range(2):
                    q0 = r0 if part == 0 else r1
                    q8 = r2 if part == 0 else r3
                    sub = group * 2 + part
                    if FP8:
                        a0, a2, na0 = decode_fp8_7op_qnan(q0, s0, na0, FAST)
                        a1, a3, na1 = decode_fp8_7op_qnan(q8, s1, na1, FAST)
                    else:
                        a0, a2, a1, a3 = decode_int8_fragments(q0, q8, s0, s1)
                    if PAIRED_ROWS:
                        b0 = first0 if part == 0 else second0
                        b1 = first1 if part == 0 else second1
                    else:
                        b0, b1 = load_activation_fragment_x2(
                            ahere + sub // 4 * 1024, sub % 4 * 32, lane
                        )
                    c0, c1, c2, c3 = mma_bf16_m16n8(
                        a0, a1, a2, a3, b0, b1, c0, c1, c2, c3
                    )
            tl.debug_barrier()
    if FP8:
        m0 = reduce_fp8_quad_nan(na0)
        m1 = reduce_fp8_quad_nan(na1)
        c0 = tl.where(m0, float("nan"), c0)
        c1 = tl.where(m0, float("nan"), c1)
        c2 = tl.where(m1, float("nan"), c2)
        c3 = tl.where(m1, float("nan"), c3)
    return (c0, c1, c2, c3)


@triton.jit
def marlin_moe_gemm_grouped_narrow_kernel(
    activations,
    weight_bytes,
    output_tile,
    scales,
    router_weights,
    route_ids,
    block_experts,
    padded_count,
    num_columns: tl.constexpr,
    reduction_size: tl.constexpr,
    VALID,
    QE,
    QN,
    SE,
    SG,
    SN,
    CM,
    CN,
    MUL: tl.constexpr,
    scale_flags,
    FP8: tl.constexpr,
    USE32: tl.constexpr = False,
    PAIRED_DOWN: tl.constexpr = False,
    SCALE_PAIR: tl.constexpr = False,
):
    # Each warp computes 16 output channels for eight routed rows.
    tl.static_assert(num_columns % 128 == 0 and reduction_size % 128 == 0)
    pid = tl.program_id(0)
    row_tile = pid // (num_columns // 128)
    col_tile = pid % (num_columns // 128)
    if row_tile * 8 >= tl.load(padded_count):
        return
    offset_type: tl.constexpr = tl.int32 if USE32 else tl.int64
    expert = tl.load(block_experts + row_tile).to(offset_type)
    thread = tl.arange(0, 256)
    lane = thread % 32
    warp = thread // 32
    lane_group = lane // 4
    lane_in_group = lane % 4
    inner_n = warp * 16 + lane_group
    n0 = col_tile * 128 + inner_n
    smem = tle_async.gpu.alloc(
        [32768],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    act = tle_async.gpu.alloc(
        [4096],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    shared = tle_async.gpu.local_ptr(smem, (0,)).to(tl.int64).to(tl.int32)
    ashared = tle_async.gpu.local_ptr(act, (0,)).to(tl.int64).to(tl.int32)
    qbase = weight_bytes + expert * QE + col_tile * 128 * QN
    tile_inputs = (shared, ashared, qbase, activations, scales, QN)
    tile_coordinates = (row_tile, expert, n0, inner_n, SE, SG, SN)
    if FP8:
        if PAIRED_DOWN:
            copy_token = tl.full((256,), 0, tl.int32)
            copy_token = prefetch_quantized_tile(
                shared,
                ashared,
                qbase,
                activations,
                QN,
                reduction_size,
                row_tile,
                0,
                copy_token,
                8,
                PAIRED_ROWS=True,
            )
        else:
            copy_token = None
        can_fold = (
            tl.load(scale_flags + expert) != 0 if scale_flags is not None else False
        )
        if can_fold:
            c0, c1, c2, c3 = w8_narrow_accumulate(
                *tile_inputs,
                reduction_size,
                *tile_coordinates,
                True,
                True,
                initial_dep=copy_token,
                PAIRED_ROWS=PAIRED_DOWN,
                SCALE_PAIR=SCALE_PAIR,
            )
        else:
            c0, c1, c2, c3 = w8_narrow_accumulate(
                *tile_inputs,
                reduction_size,
                *tile_coordinates,
                True,
                False,
                initial_dep=copy_token,
                PAIRED_ROWS=PAIRED_DOWN,
                SCALE_PAIR=SCALE_PAIR,
            )
    else:
        c0, c1, c2, c3 = w8_narrow_accumulate(
            *tile_inputs,
            reduction_size,
            *tile_coordinates,
            False,
            False,
            PAIRED_ROWS=PAIRED_DOWN,
        )
    token0 = tl.load(route_ids + row_tile * 8 + 2 * lane_in_group).to(offset_type)
    token1 = tl.load(route_ids + row_tile * 8 + 2 * lane_in_group + 1).to(offset_type)
    store_narrow8_tile(
        c0,
        c1,
        c2,
        c3,
        output_tile,
        router_weights,
        token0,
        token1,
        VALID,
        n0,
        CM,
        CN,
        MUL,
    )


@triton.jit
def accumulate_quantized_wide_tile(
    weight_smem,
    activation_smem,
    weight_base,
    activations,
    scales,
    QN,
    reduction_size: tl.constexpr,
    row_tile,
    expert,
    n0,
    warp,
    SE,
    SG,
    SN,
    QTYPE: tl.constexpr,
    PACKED_SCALE: tl.constexpr,
    FAST: tl.constexpr,
    LIVE: tl.constexpr,
    SCALE_PAIR: tl.constexpr = False,
):
    MX: tl.constexpr = QTYPE == _TL_QUANT_TYPE_FP4_E2M1
    W4: tl.constexpr = MX or QTYPE == _TL_QUANT_TYPE_UINT4B8
    IS_FP8: tl.constexpr = QTYPE == _TL_QUANT_TYPE_FP8_E4M3
    WEIGHT_K_BYTES: tl.constexpr = 64 if W4 else 128
    copy_token = tl.full((256,), 0, tl.int32)
    copy_token = prefetch_quantized_tile(
        weight_smem,
        activation_smem,
        weight_base,
        activations,
        QN,
        reduction_size,
        row_tile,
        0,
        copy_token,
        ROWS=64,
        WEIGHT_K_BYTES=WEIGHT_K_BYTES,
    )
    zero = tl.full((256,), 0.0, tl.float32)
    acc = ()
    for j in tl.static_range(LIVE // 2):
        acc += (zero,)
    na0 = tl.full((256,), 0, tl.uint32)
    na1 = na0
    tiles_per_scale: tl.constexpr = 2 if (IS_FP8 and SCALE_PAIR) else 1
    for chunk in range(reduction_size // (tiles_per_scale * 128)):
        if IS_FP8 and SCALE_PAIR:
            scale0, scale1 = load_w8_packed_scales(
                scales + expert * SE + n0 * SN + chunk * 2 * SG, SN, FAST
            )
        for inner_k in tl.static_range(tiles_per_scale):
            k_tile = chunk * tiles_per_scale + inner_k
            if not MX and not (IS_FP8 and SCALE_PAIR):
                scale0 = tl.load(scales + expert * SE + k_tile * SG + n0 * SN)
                scale1 = tl.load(scales + expert * SE + k_tile * SG + (n0 + 8) * SN)
            elif MX:
                scale_ptr = scales + expert * SE + (k_tile * 4) * SG + n0 * SN
                src0 = mx_scale_source(scale_ptr, PACKED_SCALE)
                src1 = mx_scale_source(scale_ptr + 8 * SN, PACKED_SCALE)
            if k_tile + 1 < reduction_size // 128:
                next_offset = (k_tile + 1) % 2 * W8_TILE_BYTES
                copy_token = prefetch_quantized_tile(
                    weight_smem + (k_tile + 1) % 2 * 128 * WEIGHT_K_BYTES,
                    activation_smem + next_offset,
                    weight_base,
                    activations,
                    QN,
                    reduction_size,
                    row_tile,
                    k_tile + 1,
                    copy_token,
                    ROWS=64,
                    WEIGHT_K_BYTES=WEIGHT_K_BYTES,
                )
                copy_token = wait_w8_tile(copy_token, True)
            else:
                copy_token = wait_w8_tile(copy_token, False)
            if not MX:
                s0 = w8_scale_fragment(scale0, inner_k, IS_FP8 and SCALE_PAIR, FAST)
                s1 = w8_scale_fragment(scale1, inner_k, IS_FP8 and SCALE_PAIR, FAST)
            current_offset = k_tile % 2 * W8_TILE_BYTES
            qhere = weight_smem + k_tile % 2 * 128 * WEIGHT_K_BYTES
            ahere = activation_smem + current_offset
            for group in tl.static_range(WEIGHT_K_BYTES // 32):
                r0, r1, r2, r3 = load_matrix_x4(
                    qhere, warp * 16, 128, group * 32, copy_token
                )
                for part in tl.static_range(2):
                    q0 = r0 if part == 0 else r1
                    q8 = r2 if part == 0 else r3
                    if MX:
                        s0 = mx_scale_fragment(src0, SG, group * 2 + part, PACKED_SCALE)
                        s1 = mx_scale_fragment(src1, SG, group * 2 + part, PACKED_SCALE)
                    for half in tl.static_range(2 if W4 else 1):
                        if W4:
                            sub = group * 4 + part * 2 + half
                            lo, hi = q0 >> (half * 16), q8 >> (half * 16)
                            if MX:
                                a0, a1 = decode_mx_register(lo, s0, s0, WIDE=True)
                                a2, a3 = decode_mx_register(hi, s1, s1, WIDE=True)
                            else:
                                a2, a3 = decode_i4_register(hi, s1, s1)
                                a0, a1 = decode_i4_register(lo, s0, s0)
                        else:
                            sub = group * 2 + part
                            if QTYPE == _TL_QUANT_TYPE_UINT8B128:
                                a0, a1, a2, a3 = decode_int8_fragments(q0, q8, s0, s1)
                            else:
                                a0, a1, na0 = decode_fp8_7op_qnan(q0, s0, na0, FAST)
                                a2, a3, na1 = decode_fp8_7op_qnan(q8, s1, na1, FAST)
                        # Reuse the decoded fragment for each live group of 16 routes.
                        acc = mma_wide_subtile(
                            acc,
                            a0,
                            a1,
                            a2,
                            a3,
                            ahere,
                            sub,
                            W8_HALF_TILE_BYTES,
                            64,
                            LIVE,
                            copy_token,
                        )
            tl.debug_barrier()
    return apply_fp8_nan_mask(acc, na0, na1, LIVE) if IS_FP8 else acc


@triton.jit
def project_quantized_wide_tile(
    weight_smem,
    activation_smem,
    weight_base,
    activations,
    output_tile,
    scales,
    router_weights,
    route_ids,
    scale_flags,
    QTYPE: tl.constexpr,
    PACKED_SCALE: tl.constexpr,
    reduction_size: tl.constexpr,
    QN,
    SE,
    SG,
    SN,
    CM,
    CN,
    VALID,
    MUL: tl.constexpr,
    LIVE: tl.constexpr,
    offset_type: tl.constexpr,
    expert,
    n0,
    warp,
    row_tile,
    lane_in_group,
    amem,
    col_tile,
    SCALE_PAIR: tl.constexpr = False,
):
    can_fold = tl.load(scale_flags + expert) != 0 if scale_flags is not None else False
    tile_inputs = (weight_smem, activation_smem, weight_base, activations, scales, QN)
    tile_coordinates = (row_tile, expert, n0, warp, SE, SG, SN)
    if can_fold:
        acc = accumulate_quantized_wide_tile(
            *tile_inputs,
            reduction_size,
            *tile_coordinates,
            QTYPE,
            PACKED_SCALE,
            True,
            LIVE,
            SCALE_PAIR=SCALE_PAIR,
        )
    else:
        acc = accumulate_quantized_wide_tile(
            *tile_inputs,
            reduction_size,
            *tile_coordinates,
            QTYPE,
            PACKED_SCALE,
            False,
            LIVE,
            SCALE_PAIR=SCALE_PAIR,
        )
    if reduction_size == 256:
        for chunk in tl.static_range(LIVE // 16):
            for j in tl.static_range(4):
                row = chunk * 16 + lane_in_group + 4 * j
                col = n0 % 128
                # Separate lanes that write the same column into distinct banks.
                bank = (row % 4) * 8
                tl.store(
                    tle_async.gpu.local_ptr(amem, (row * 128 + (col ^ bank),)),
                    acc[chunk * 8 + j],
                )
                tl.store(
                    tle_async.gpu.local_ptr(amem, (row * 128 + ((col + 8) ^ bank),)),
                    acc[chunk * 8 + j + 4],
                )
        tl.debug_barrier()
        rows = tl.arange(0, 64)
        cols = tl.arange(0, 128)
        bank = (rows[:, None] % 4) * 8
        indices = rows[:, None] * 128 + (cols[None, :] ^ bank)
        acc_output = tl.load(
            tle_async.gpu.local_ptr(amem, (indices,)), rows[:, None] < LIVE, other=0
        )
        tokens = tl.load(route_ids + row_tile * 64 + rows).to(offset_type)
        valid = tokens < VALID
        if MUL:
            weights = tl.load(router_weights + tokens, valid, other=0).to(tl.float32)
            acc_output *= weights[:, None]
        tl.store(
            output_tile + tokens[:, None] * CM + (col_tile * 128 + cols[None, :]) * CN,
            acc_output.to(output_tile.dtype.element_ty),
            valid[:, None],
        )
    else:
        store_wide_tile_direct(
            acc,
            output_tile,
            router_weights,
            route_ids,
            row_tile * 64,
            VALID,
            n0,
            lane_in_group,
            CM,
            CN,
            LIVE,
            MUL,
            offset_type,
        )


@libentry()
@triton.jit
def quantized_wide_grouped_kernel(
    activations,
    weight_bytes,
    output_tile,
    scales,
    router_weights,
    route_ids,
    block_experts,
    padded_count,
    num_columns: tl.constexpr,
    reduction_size: tl.constexpr,
    VALID,
    QE,
    QN,
    SE,
    SG,
    SN,
    CM,
    CN,
    MUL: tl.constexpr,
    scale_flags,
    QTYPE: tl.constexpr,
    PACKED_SCALE: tl.constexpr,
    USE32: tl.constexpr,
    SCALE_PAIR: tl.constexpr = False,
):
    pid = tl.program_id(0)
    row_tile = pid // (num_columns // 128)
    col_tile = pid % (num_columns // 128)
    if row_tile * 64 >= tl.load(padded_count):
        return
    offset_type: tl.constexpr = tl.int32 if USE32 else tl.int64
    expert = tl.load(block_experts + row_tile).to(offset_type)
    thread = tl.arange(0, 256)
    lane = thread % 32
    warp = thread // 32
    n0 = col_tile * 128 + warp * 16 + lane // 4
    lane_in_group = lane % 4
    W4: tl.constexpr = (
        QTYPE == _TL_QUANT_TYPE_UINT4B8 or QTYPE == _TL_QUANT_TYPE_FP4_E2M1
    )
    qmem = tle_async.gpu.alloc(
        [W8_TILE_BYTES if W4 else 2 * W8_TILE_BYTES],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    if reduction_size == 256:
        # Reuse the activation buffer to assemble contiguous FP32 output rows.
        amem = tle_async.gpu.alloc(
            [64 * 128],
            tl.float32,
            layout=None,
            scope=tle_async.gpu.smem,
            nv_mma_shared_layout=False,
        )
    else:
        amem = tle_async.gpu.alloc(
            [32768],
            tl.uint8,
            layout=None,
            scope=tle_async.gpu.smem,
            nv_mma_shared_layout=False,
        )
    weight_smem = tle_async.gpu.local_ptr(qmem, (0,)).to(tl.int64).to(tl.int32)
    activation_smem = tle_async.gpu.local_ptr(amem, (0,)).to(tl.int64).to(tl.int32)
    weight_base = weight_bytes + expert * QE + col_tile * 128 * QN
    # Padding is contiguous at the end of each expert tile.
    base_route = route_ids + row_tile * 64
    ptrs = (
        weight_smem,
        activation_smem,
        weight_base,
        activations,
        output_tile,
        scales,
        router_weights,
        route_ids,
        scale_flags,
    )
    strides = (QN, SE, SG, SN, CM, CN, VALID)
    coords = (expert, n0, warp, row_tile, lane_in_group)
    if tl.load(base_route + 16) >= VALID:
        project_quantized_wide_tile(
            *ptrs,
            QTYPE,
            PACKED_SCALE,
            reduction_size,
            *strides,
            MUL,
            16,
            offset_type,
            *coords,
            amem,
            col_tile,
            SCALE_PAIR=SCALE_PAIR,
        )
    elif tl.load(base_route + 32) >= VALID:
        project_quantized_wide_tile(
            *ptrs,
            QTYPE,
            PACKED_SCALE,
            reduction_size,
            *strides,
            MUL,
            32,
            offset_type,
            *coords,
            amem,
            col_tile,
            SCALE_PAIR=SCALE_PAIR,
        )
    elif tl.load(base_route + 48) >= VALID:
        project_quantized_wide_tile(
            *ptrs,
            QTYPE,
            PACKED_SCALE,
            reduction_size,
            *strides,
            MUL,
            48,
            offset_type,
            *coords,
            amem,
            col_tile,
            SCALE_PAIR=SCALE_PAIR,
        )
    else:
        project_quantized_wide_tile(
            *ptrs,
            QTYPE,
            PACKED_SCALE,
            reduction_size,
            *strides,
            MUL,
            64,
            offset_type,
            *coords,
            amem,
            col_tile,
            SCALE_PAIR=SCALE_PAIR,
        )


@triton.jit
def accumulate_wide128_fp8_tile(
    weight_smem,
    activation_smem,
    weight_base,
    activations,
    scales,
    QN,
    reduction_size: tl.constexpr,
    row_tile,
    expert,
    n0,
    warp,
    SE,
    SG,
    SN,
    FAST: tl.constexpr,
    LIVE: tl.constexpr,
    SCALE_PAIR: tl.constexpr = False,
):
    # Overlap double-buffered weight copies with single-buffered activation tiles
    # to keep shared memory at 64 KB and sustain two CTAs per SM.
    abase = (
        activations.to(tl.pointer_type(tl.uint8))
        + row_tile.to(tl.int64) * 128 * reduction_size * 2
    )
    half_bytes: tl.constexpr = LIVE * 128
    copy_token = tl.full((256,), 0, tl.int32)
    copy_token = copy_tile_async(weight_smem, weight_base, 128, QN, 128, 0, copy_token)
    for half in tl.static_range(2):
        copy_token = copy_tile_async(
            activation_smem + half * half_bytes,
            abase,
            LIVE,
            reduction_size * 2,
            128,
            half * 128,
            copy_token,
        )
    copy_token = commit_copy_group(copy_token)
    zero = tl.full((256,), 0.0, tl.float32)
    acc = ()
    for _ in tl.static_range(LIVE // 2):
        acc += (zero,)
    na0 = tl.full((256,), 0, tl.uint32)
    na1 = na0
    total_k_tiles: tl.constexpr = reduction_size // 128
    tiles_per_scale: tl.constexpr = 2 if SCALE_PAIR else 1
    for chunk in range(total_k_tiles // tiles_per_scale):
        if SCALE_PAIR:
            scale0, scale1 = load_w8_packed_scales(
                scales + expert * SE + n0 * SN + chunk * 2 * SG, SN, FAST
            )
        for inner_k in tl.static_range(tiles_per_scale):
            k_tile = chunk * tiles_per_scale + inner_k
            if not SCALE_PAIR:
                scale0 = tl.load(scales + expert * SE + k_tile * SG + n0 * SN)
                scale1 = tl.load(scales + expert * SE + k_tile * SG + (n0 + 8) * SN)
            if k_tile + 1 < total_k_tiles:
                next_slot = (k_tile + 1) % 2
                copy_token = copy_tile_async(
                    weight_smem + next_slot * W8_TILE_BYTES,
                    weight_base,
                    128,
                    QN,
                    128,
                    (k_tile + 1) * 128,
                    copy_token,
                )
                copy_token = commit_copy_group(copy_token)
                copy_token = wait_w8_tile(copy_token, True)
            else:
                copy_token = wait_w8_tile(copy_token, False)
            s0 = w8_scale_fragment(scale0, inner_k, SCALE_PAIR, FAST)
            s1 = w8_scale_fragment(scale1, inner_k, SCALE_PAIR, FAST)
            qhere = weight_smem + (k_tile % 2) * W8_TILE_BYTES
            for group in tl.static_range(4):
                r0, r1, r2, r3 = load_matrix_x4(
                    qhere, warp * 16, 128, group * 32, copy_token
                )
                for part in tl.static_range(2):
                    q0 = r0 if part == 0 else r1
                    q8 = r2 if part == 0 else r3
                    sub = group * 2 + part
                    a0, a1, na0 = decode_fp8_7op_qnan(q0, s0, na0, FAST)
                    a2, a3, na1 = decode_fp8_7op_qnan(q8, s1, na1, FAST)
                    acc = mma_wide_subtile(
                        acc,
                        a0,
                        a1,
                        a2,
                        a3,
                        activation_smem,
                        sub,
                        half_bytes,
                        LIVE,
                        LIVE,
                        copy_token,
                    )
            tl.debug_barrier()
            if k_tile + 1 < total_k_tiles:
                for half in tl.static_range(2):
                    copy_token = copy_tile_async(
                        activation_smem + half * half_bytes,
                        abase,
                        LIVE,
                        reduction_size * 2,
                        128,
                        (k_tile + 1) * 256 + half * 128,
                        copy_token,
                    )
                copy_token = commit_copy_group(copy_token)
    return apply_fp8_nan_mask(acc, na0, na1, LIVE)


@triton.jit
def project_wide128_fp8_tile(
    weight_smem,
    activation_smem,
    weight_base,
    activations,
    output_tile,
    scales,
    router_weights,
    route_ids,
    scale_flags,
    reduction_size: tl.constexpr,
    QN,
    SE,
    SG,
    SN,
    CM,
    CN,
    VALID,
    MUL: tl.constexpr,
    LIVE: tl.constexpr,
    offset_type: tl.constexpr,
    expert,
    n0,
    warp,
    row_tile,
    lane_in_group,
    SCALE_PAIR: tl.constexpr = False,
):
    can_fold = tl.load(scale_flags + expert) != 0 if scale_flags is not None else False
    tile_inputs = (weight_smem, activation_smem, weight_base, activations, scales, QN)
    tile_coords = (row_tile, expert, n0, warp, SE, SG, SN)
    if can_fold:
        acc = accumulate_wide128_fp8_tile(
            *tile_inputs,
            reduction_size,
            *tile_coords,
            True,
            LIVE,
            SCALE_PAIR=SCALE_PAIR,
        )
    else:
        acc = accumulate_wide128_fp8_tile(
            *tile_inputs,
            reduction_size,
            *tile_coords,
            False,
            LIVE,
            SCALE_PAIR=SCALE_PAIR,
        )
    store_wide_tile_direct(
        acc,
        output_tile,
        router_weights,
        route_ids,
        row_tile * 128,
        VALID,
        n0,
        lane_in_group,
        CM,
        CN,
        LIVE,
        MUL,
        offset_type,
    )


@libentry()
@triton.jit
def quantized_wide128_fp8_kernel(
    activations,
    weight_bytes,
    output_tile,
    scales,
    router_weights,
    route_ids,
    block_experts,
    padded_count,
    num_columns: tl.constexpr,
    reduction_size: tl.constexpr,
    VALID,
    QE,
    QN,
    SE,
    SG,
    SN,
    CM,
    CN,
    MUL: tl.constexpr,
    scale_flags,
    USE32: tl.constexpr,
    SCALE_PAIR: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_n: tl.constexpr = num_columns // 128
    row_tile = pid // num_n
    col_tile = pid % num_n
    if row_tile * 128 >= tl.load(padded_count):
        return
    offset_type: tl.constexpr = tl.int32 if USE32 else tl.int64
    expert = tl.load(block_experts + row_tile).to(offset_type)
    thread = tl.arange(0, 256)
    lane = thread % 32
    warp = thread // 32
    n0 = col_tile * 128 + warp * 16 + lane // 4
    lane_in_group = lane % 4
    qmem = tle_async.gpu.alloc(
        [2 * W8_TILE_BYTES],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    amem = tle_async.gpu.alloc(
        [32768],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    weight_smem = tle_async.gpu.local_ptr(qmem, (0,)).to(tl.int64).to(tl.int32)
    activation_smem = tle_async.gpu.local_ptr(amem, (0,)).to(tl.int64).to(tl.int32)
    weight_base = weight_bytes + expert * QE + col_tile * 128 * QN
    base_route = route_ids + row_tile * 128
    ptrs = (
        weight_smem,
        activation_smem,
        weight_base,
        activations,
        output_tile,
        scales,
        router_weights,
        route_ids,
        scale_flags,
    )
    strides = (QN, SE, SG, SN, CM, CN, VALID)
    coords = (expert, n0, warp, row_tile, lane_in_group)
    if tl.load(base_route + 32) >= VALID:
        project_wide128_fp8_tile(
            *ptrs,
            reduction_size,
            *strides,
            MUL,
            32,
            offset_type,
            *coords,
            SCALE_PAIR=SCALE_PAIR,
        )
    elif tl.load(base_route + 64) >= VALID:
        project_wide128_fp8_tile(
            *ptrs,
            reduction_size,
            *strides,
            MUL,
            64,
            offset_type,
            *coords,
            SCALE_PAIR=SCALE_PAIR,
        )
    elif tl.load(base_route + 80) >= VALID:
        project_wide128_fp8_tile(
            *ptrs,
            reduction_size,
            *strides,
            MUL,
            80,
            offset_type,
            *coords,
            SCALE_PAIR=SCALE_PAIR,
        )
    elif tl.load(base_route + 96) >= VALID:
        project_wide128_fp8_tile(
            *ptrs,
            reduction_size,
            *strides,
            MUL,
            96,
            offset_type,
            *coords,
            SCALE_PAIR=SCALE_PAIR,
        )
    elif tl.load(base_route + 112) >= VALID:
        project_wide128_fp8_tile(
            *ptrs,
            reduction_size,
            *strides,
            MUL,
            112,
            offset_type,
            *coords,
            SCALE_PAIR=SCALE_PAIR,
        )
    else:
        project_wide128_fp8_tile(
            *ptrs,
            reduction_size,
            *strides,
            MUL,
            128,
            offset_type,
            *coords,
            SCALE_PAIR=SCALE_PAIR,
        )
