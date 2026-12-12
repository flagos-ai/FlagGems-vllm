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

"""PPU MXFP4 SIMT GEMV/BM2 and BK256/K256-NTILE Marlin MoE kernels."""

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe.primitives import (
    EXPERT_ID_MASK,
    SHORT_TILE_FLAG,
    W8_HALF_TILE_BYTES,
    W8_TILE_BYTES,
    byte_permute,
    commit_copy_group,
    copy_tile_async,
    decode_mx_mul_4,
    decode_mx_mul_pair,
    dot4_bf16x2_to_f32,
    e8m0_to_f32,
    load_activation_fragment_x2,
    load_matrix_x4,
    mma_bf16_m16n8,
    mma_wide_subtile,
    mx_packed_scale_pair,
    store_narrow8_tile,
    store_wide_tile_direct,
    w8_slot_address,
    wait_w8_tile,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe.raw_kernels import (
    load_can_fold,
    smem_base_ptr,
    thread_tile_coords,
)
from flaggems_vllm.utils import libentry

try:
    from triton.experimental.tle import language as tle_async
except ImportError:
    tle_async = None


@triton.jit
def _unpack_mx_gemv_act(
    a_base, step_offset, c_idx, ROWS_PER_CTA: tl.constexpr, COLS_U32: tl.constexpr
):
    ap = a_base + step_offset + c_idx * 4
    a01 = tl.load(ap + 0)
    a23 = tl.load(ap + 1)
    a45 = tl.load(ap + 2)
    a67 = tl.load(ap + 3)
    b0 = tl.broadcast_to(
        byte_permute(a01, a45, 0x5410)[None, :], (ROWS_PER_CTA, COLS_U32)
    )
    b1 = tl.broadcast_to(
        byte_permute(a01, a45, 0x7632)[None, :], (ROWS_PER_CTA, COLS_U32)
    )
    b2 = tl.broadcast_to(
        byte_permute(a23, a67, 0x5410)[None, :], (ROWS_PER_CTA, COLS_U32)
    )
    b3 = tl.broadcast_to(
        byte_permute(a23, a67, 0x7632)[None, :], (ROWS_PER_CTA, COLS_U32)
    )
    return b0, b1, b2, b3


@libentry()
@triton.jit
def mxfp4_gemv_reg_kernel(
    activations,
    weight_bytes,
    output_tile,
    scales,
    topk_weights,
    topk_ids,
    reduction_size: tl.constexpr,
    AM,
    QE,
    QN,
    SE,
    SG,
    SN,
    CM,
    A_DIV: tl.constexpr,
    MUL: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    GROUPS_PER_STEP: tl.constexpr,
):
    # Non-MMA single-warp MXFP4 GEMV avoids the MMA VALU throttle on PPU and
    # decodes exact E8M0 exponents across [0, 255] without a scale safety scan.
    pid_n = tl.program_id(0)
    route = tl.program_id(1)
    expert = tl.load(topk_ids + route).to(tl.int64)
    a_row = route // A_DIV

    row_offs = pid_n * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    COLS_U32: tl.constexpr = 4 * GROUPS_PER_STEP
    k_steps: tl.constexpr = reduction_size // (32 * GROUPS_PER_STEP)

    w_u32 = weight_bytes.to(tl.pointer_type(tl.uint32))
    a_u32 = activations.to(tl.pointer_type(tl.uint32))
    c_idx = tl.arange(0, COLS_U32)
    w_base = (
        w_u32
        + expert * (QE // 4)
        + row_offs[:, None].to(tl.int64) * (QN // 4)
        + c_idx[None, :]
    )
    s_base = (
        scales
        + expert * SE
        + row_offs[:, None].to(tl.int64) * SN
        + (c_idx // 4)[None, :] * SG
    )
    a_base = a_u32 + a_row.to(tl.int64) * (AM // 2)

    acc = tl.zeros((ROWS_PER_CTA, COLS_U32), dtype=tl.float32)
    bias = tl.full((ROWS_PER_CTA, COLS_U32), 0x7E807E80, dtype=tl.uint32)
    for st in tl.range(k_steps):
        b0, b1, b2, b3 = _unpack_mx_gemv_act(
            a_base, st * (4 * COLS_U32), c_idx, ROWS_PER_CTA, COLS_U32
        )
        q = tl.load(w_base + st * COLS_U32)
        exp_byte = tl.load(s_base + st * GROUPS_PER_STEP * SG).to(tl.uint32)
        w0, w1, w2, w3 = decode_mx_mul_4(q, bias)
        acc += dot4_bf16x2_to_f32(w0, w1, w2, w3, b0, b1, b2, b3) * e8m0_to_f32(
            exp_byte
        )

    out_val = tl.sum(acc, axis=1)
    if MUL:
        out_val *= tl.load(topk_weights + route).to(tl.float32)
    tl.store(
        output_tile + route.to(tl.int64) * CM + row_offs,
        out_val.to(output_tile.dtype.element_ty),
    )


@libentry()
@triton.jit
def mxfp4_gemv_gate_up_silu_kernel(
    activations,
    weight_bytes,
    output_tile,
    scales,
    topk_weights,
    topk_ids,
    intermediate: tl.constexpr,
    reduction_size: tl.constexpr,
    AM,
    QE,
    QN,
    SE,
    SG,
    SN,
    A_DIV: tl.constexpr,
    MUL: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    GROUPS_PER_STEP: tl.constexpr,
):
    # Fused gate/up + SiLU*mul register MXFP4 GEMV avoids the intermediate c1 buffer.
    pid_n = tl.program_id(0)
    route = tl.program_id(1)
    expert = tl.load(topk_ids + route).to(tl.int64)
    a_row = route // A_DIV

    row_offs = pid_n * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    COLS_U32: tl.constexpr = 4 * GROUPS_PER_STEP
    k_steps: tl.constexpr = reduction_size // (32 * GROUPS_PER_STEP)

    w_u32 = weight_bytes.to(tl.pointer_type(tl.uint32))
    a_u32 = activations.to(tl.pointer_type(tl.uint32))
    c_idx = tl.arange(0, COLS_U32)
    wg_base = (
        w_u32
        + expert * (QE // 4)
        + row_offs[:, None].to(tl.int64) * (QN // 4)
        + c_idx[None, :]
    )
    wu_base = wg_base + intermediate * (QN // 4)
    sg_base = (
        scales
        + expert * SE
        + row_offs[:, None].to(tl.int64) * SN
        + (c_idx // 4)[None, :] * SG
    )
    su_base = sg_base + intermediate * SN
    a_base = a_u32 + a_row.to(tl.int64) * (AM // 2)

    acc_g = tl.zeros((ROWS_PER_CTA, COLS_U32), dtype=tl.float32)
    acc_u = tl.zeros((ROWS_PER_CTA, COLS_U32), dtype=tl.float32)
    bias = tl.full((ROWS_PER_CTA, COLS_U32), 0x7E807E80, dtype=tl.uint32)
    for st in tl.range(k_steps):
        b0, b1, b2, b3 = _unpack_mx_gemv_act(
            a_base, st * (4 * COLS_U32), c_idx, ROWS_PER_CTA, COLS_U32
        )
        qg = tl.load(wg_base + st * COLS_U32)
        eg = tl.load(sg_base + st * GROUPS_PER_STEP * SG).to(tl.uint32)
        wg0, wg1, wg2, wg3 = decode_mx_mul_4(qg, bias)
        acc_g += dot4_bf16x2_to_f32(wg0, wg1, wg2, wg3, b0, b1, b2, b3) * e8m0_to_f32(
            eg
        )
        qu = tl.load(wu_base + st * COLS_U32)
        eu = tl.load(su_base + st * GROUPS_PER_STEP * SG).to(tl.uint32)
        wu0, wu1, wu2, wu3 = decode_mx_mul_4(qu, bias)
        acc_u += dot4_bf16x2_to_f32(wu0, wu1, wu2, wu3, b0, b1, b2, b3) * e8m0_to_f32(
            eu
        )

    gate = tl.sum(acc_g, axis=1)
    up = tl.sum(acc_u, axis=1)
    if MUL:
        rw = tl.load(topk_weights + route).to(tl.float32)
        gate *= rw
        up *= rw
    dtype: tl.constexpr = output_tile.dtype.element_ty
    gate = gate.to(dtype).to(tl.float32)
    up = up.to(dtype).to(tl.float32)
    act = (gate * tl.sigmoid(gate)) * up
    tl.store(output_tile + route.to(tl.int64) * intermediate + row_offs, act.to(dtype))


@libentry()
@triton.jit
def mxfp4_simt_bm2_kernel(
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
    AM,
    QE,
    QN,
    SE,
    SG,
    SN,
    CM,
    A_DIV: tl.constexpr,
    MUL: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Two-route zero-MMA SIMT kernel reuses decoded MXFP4 weights across paired
    # routes at full VALU rate while skipping activation staging completely.
    pid = tl.program_id(0)
    num_n: tl.constexpr = num_columns // ROWS
    row_tile = pid // num_n
    pid_n = pid % num_n
    if row_tile * 2 >= tl.load(padded_count):
        return
    expert = tl.load(block_experts + row_tile).to(tl.int64)
    row_offs = pid_n * ROWS + tl.arange(0, ROWS)
    c_idx = tl.arange(0, 32)
    k_steps: tl.constexpr = reduction_size // 256

    w_u32 = weight_bytes.to(tl.pointer_type(tl.uint32))
    a_u32 = activations.to(tl.pointer_type(tl.uint32))
    w_base = (
        w_u32
        + expert * (QE // 4)
        + row_offs[:, None].to(tl.int64) * (QN // 4)
        + c_idx[None, :]
    )
    s_base = (
        scales
        + expert * SE
        + row_offs[:, None].to(tl.int64) * SN
        + (c_idx // 4)[None, :] * SG
    )
    base_route = route_ids + row_tile * 2
    t0 = tl.load(base_route + 0).to(tl.int64)
    t1 = tl.load(base_route + 1).to(tl.int64)
    a0_ptr = a_u32 + (t0 // A_DIV) * (AM // 2)
    bias = tl.full((ROWS, 32), 0x7E807E80, dtype=tl.uint32)

    if t1 >= VALID:
        acc0 = tl.zeros((ROWS, 32), dtype=tl.float32)
        for st in tl.range(k_steps):
            q = tl.load(w_base + st * 32)
            exp_byte = tl.load(s_base + st * 8 * SG).to(tl.uint32)
            w0, w1, w2, w3 = decode_mx_mul_4(q, bias)
            b0, b1, b2, b3 = _unpack_mx_gemv_act(a0_ptr, st * 128, c_idx, ROWS, 32)
            acc0 += dot4_bf16x2_to_f32(w0, w1, w2, w3, b0, b1, b2, b3) * e8m0_to_f32(
                exp_byte
            )
        v0 = tl.sum(acc0, axis=1)
        if MUL:
            v0 *= tl.load(router_weights + t0).to(tl.float32)
        tl.store(output_tile + t0 * CM + row_offs, v0.to(output_tile.dtype.element_ty))
    else:
        a1_ptr = a_u32 + (t1 // A_DIV) * (AM // 2)
        acc0 = tl.zeros((ROWS, 32), dtype=tl.float32)
        acc1 = tl.zeros((ROWS, 32), dtype=tl.float32)
        for st in tl.range(k_steps):
            q = tl.load(w_base + st * 32)
            exp_byte = tl.load(s_base + st * 8 * SG).to(tl.uint32)
            sc = e8m0_to_f32(exp_byte)
            w0, w1, w2, w3 = decode_mx_mul_4(q, bias)
            b0, b1, b2, b3 = _unpack_mx_gemv_act(a0_ptr, st * 128, c_idx, ROWS, 32)
            acc0 += dot4_bf16x2_to_f32(w0, w1, w2, w3, b0, b1, b2, b3) * sc
            b0, b1, b2, b3 = _unpack_mx_gemv_act(a1_ptr, st * 128, c_idx, ROWS, 32)
            acc1 += dot4_bf16x2_to_f32(w0, w1, w2, w3, b0, b1, b2, b3) * sc
        v0 = tl.sum(acc0, axis=1)
        v1 = tl.sum(acc1, axis=1)
        if MUL:
            v0 *= tl.load(router_weights + t0).to(tl.float32)
            v1 *= tl.load(router_weights + t1).to(tl.float32)
        tl.store(output_tile + t0 * CM + row_offs, v0.to(output_tile.dtype.element_ty))
        tl.store(output_tile + t1 * CM + row_offs, v1.to(output_tile.dtype.element_ty))


@triton.jit
def _load_mx_bk256_scales(sptr0, sptr1, word_offset, FAST: tl.constexpr):
    f0_lo = tl.load(sptr0 + word_offset)
    f0_hi = tl.load(sptr0 + word_offset + 1)
    f1_lo = tl.load(sptr1 + word_offset)
    f1_hi = tl.load(sptr1 + word_offset + 1)
    if FAST:
        f0_lo += 0x7E7E7E7E
        f0_hi += 0x7E7E7E7E
        f1_lo += 0x7E7E7E7E
        f1_hi += 0x7E7E7E7E
    return f0_lo, f0_hi, f1_lo, f1_hi


@triton.jit
def _mx_bk256_mma_step(
    acc,
    qhere,
    ahere,
    warp,
    lane,
    f0_lo,
    f0_hi,
    f1_lo,
    f1_hi,
    copy_token,
    LIVE: tl.constexpr,
    FAST: tl.constexpr,
):
    half_bytes: tl.constexpr = LIVE * 128
    if LIVE == 8:
        c0, c1, c2, c3 = acc
    for group in tl.static_range(4):
        r0, r1, r2, r3 = load_matrix_x4(
            qhere + (warp // 4) * W8_HALF_TILE_BYTES,
            (warp % 4) * 16,
            64,
            group * 32,
            copy_token,
        )
        f0w = f0_lo if group < 2 else f0_hi
        f1w = f1_lo if group < 2 else f1_hi
        for chunk in tl.static_range(2):
            idx = (group % 2) * 2 + chunk
            s0 = mx_packed_scale_pair(f0w, idx, FAST)
            s1 = mx_packed_scale_pair(f1w, idx, FAST)
            q0 = r0 if chunk == 0 else r1
            q8 = r2 if chunk == 0 else r3
            for part in tl.static_range(2):
                a0, a1 = decode_mx_mul_pair(q0, s0, part, FAST)
                a2, a3 = decode_mx_mul_pair(q8, s1, part, FAST)
                sub = group * 4 + chunk * 2 + part
                if LIVE == 8:
                    b0, b1 = load_activation_fragment_x2(
                        ahere + (sub // 4) * 1024, (sub % 4) * 32, lane
                    )
                    c0, c1, c2, c3 = mma_bf16_m16n8(
                        a0, a2, a1, a3, b0, b1, c0, c1, c2, c3
                    )
                else:
                    acc = mma_wide_subtile(
                        acc,
                        a0,
                        a1,
                        a2,
                        a3,
                        ahere,
                        sub,
                        half_bytes,
                        LIVE,
                        LIVE,
                        copy_token,
                    )
    return (c0, c1, c2, c3) if LIVE == 8 else acc


@triton.jit
def _mx_bk256_accum(
    q_smem,
    a_smem,
    w_base,
    a_base,
    scales,
    QN,
    reduction_size: tl.constexpr,
    expert,
    n0,
    warp,
    lane,
    SE,
    SN,
    LIVE: tl.constexpr,
    FAST: tl.constexpr,
):
    half_bytes: tl.constexpr = LIVE * 128
    copy_token = tl.full((256,), 0, tl.int32)
    copy_token = copy_tile_async(q_smem, w_base, 64, QN, 128, 0, copy_token)
    copy_token = copy_tile_async(
        q_smem + W8_HALF_TILE_BYTES, w_base + 64 * QN, 64, QN, 128, 0, copy_token
    )
    for half in tl.static_range(4):
        copy_token = copy_tile_async(
            a_smem + half * half_bytes,
            a_base,
            LIVE,
            reduction_size * 2,
            128,
            half * 128,
            copy_token,
        )
    copy_token = commit_copy_group(copy_token)

    zero = tl.full((256,), 0.0, tl.float32)
    if LIVE == 8:
        acc = (zero, zero, zero, zero)
    else:
        acc = ()
        for _ in tl.static_range(LIVE // 2):
            acc += (zero,)

    n_k_tiles: tl.constexpr = reduction_size // 256
    sptr0 = (scales + expert * SE + n0 * SN).to(tl.pointer_type(tl.uint32))
    sptr1 = (scales + expert * SE + (n0 + 8) * SN).to(tl.pointer_type(tl.uint32))
    next_f0_lo, next_f0_hi, next_f1_lo, next_f1_hi = _load_mx_bk256_scales(
        sptr0, sptr1, 0, FAST
    )
    for k_tile in range(n_k_tiles):
        f0_lo, f0_hi, f1_lo, f1_hi = next_f0_lo, next_f0_hi, next_f1_lo, next_f1_hi
        if k_tile + 1 < n_k_tiles:
            nxt = (k_tile + 1) % 2
            qn = q_smem + nxt * W8_TILE_BYTES
            an = a_smem + nxt * (LIVE * 512)
            copy_token = copy_tile_async(
                qn, w_base, 64, QN, 128, (k_tile + 1) * 128, copy_token
            )
            copy_token = copy_tile_async(
                qn + W8_HALF_TILE_BYTES,
                w_base + 64 * QN,
                64,
                QN,
                128,
                (k_tile + 1) * 128,
                copy_token,
            )
            for half in tl.static_range(4):
                copy_token = copy_tile_async(
                    an + half * half_bytes,
                    a_base,
                    LIVE,
                    reduction_size * 2,
                    128,
                    (k_tile + 1) * 512 + half * 128,
                    copy_token,
                )
            copy_token = commit_copy_group(copy_token)
            next_f0_lo, next_f0_hi, next_f1_lo, next_f1_hi = _load_mx_bk256_scales(
                sptr0, sptr1, (k_tile + 1) * 2, FAST
            )
            copy_token = wait_w8_tile(copy_token, True)
        else:
            copy_token = wait_w8_tile(copy_token, False)
        qhere = q_smem + (k_tile % 2) * W8_TILE_BYTES
        ahere = a_smem + (k_tile % 2) * (LIVE * 512)
        acc = _mx_bk256_mma_step(
            acc,
            qhere,
            ahere,
            warp,
            lane,
            f0_lo,
            f0_hi,
            f1_lo,
            f1_hi,
            copy_token,
            LIVE,
            FAST,
        )
        tl.debug_barrier()
    return acc


@triton.jit
def _project_mx_bk256_tile(
    q_smem,
    a_smem,
    w_base,
    a_base,
    scales,
    scale_flags,
    output_tile,
    router_weights,
    route_ids,
    QN,
    reduction_size: tl.constexpr,
    expert,
    n0,
    warp,
    lane,
    row_tile,
    lane_in_group,
    SE,
    SN,
    CM,
    CN,
    VALID,
    MUL: tl.constexpr,
    BM: tl.constexpr,
    LIVE: tl.constexpr,
    offset_type: tl.constexpr,
):
    if load_can_fold(scale_flags, expert):
        acc = _mx_bk256_accum(
            q_smem,
            a_smem,
            w_base,
            a_base,
            scales,
            QN,
            reduction_size,
            expert,
            n0,
            warp,
            lane,
            SE,
            SN,
            LIVE,
            True,
        )
    else:
        acc = _mx_bk256_accum(
            q_smem,
            a_smem,
            w_base,
            a_base,
            scales,
            QN,
            reduction_size,
            expert,
            n0,
            warp,
            lane,
            SE,
            SN,
            LIVE,
            False,
        )
    if LIVE == 8:
        t0 = tl.load(route_ids + row_tile * BM + 2 * lane_in_group).to(offset_type)
        t1 = tl.load(route_ids + row_tile * BM + 2 * lane_in_group + 1).to(offset_type)
        store_narrow8_tile(
            acc[0],
            acc[1],
            acc[2],
            acc[3],
            output_tile,
            router_weights,
            t0,
            t1,
            VALID,
            n0,
            CM,
            CN,
            MUL,
        )
    else:
        store_wide_tile_direct(
            acc,
            output_tile,
            router_weights,
            route_ids,
            row_tile * BM,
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
def raw_mxfp4_bk256_kernel(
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
    BM: tl.constexpr,
    USE32: tl.constexpr,
    PACK_WIDTH: tl.constexpr = False,
):
    # 128-byte AIU copies (BN=128, BK=256) with packed u32 E8M0 scale folding.
    tl.static_assert(num_columns % 128 == 0 and reduction_size % 256 == 0)
    pid = tl.program_id(0)
    num_n: tl.constexpr = num_columns // 128
    row_tile = pid // num_n
    col_tile = pid % num_n
    if row_tile * BM >= tl.load(padded_count):
        return
    offset_type: tl.constexpr = tl.int32 if USE32 else tl.int64
    expert_word = tl.load(block_experts + row_tile)
    if PACK_WIDTH:
        expert = (expert_word & EXPERT_ID_MASK).to(offset_type)
        short_tile = (expert_word & SHORT_TILE_FLAG) != 0
    else:
        expert = expert_word.to(offset_type)
    lane, warp, _, lane_in_group, _, n0 = thread_tile_coords(col_tile, 256, 128)
    qm = tle_async.gpu.alloc(
        [2, W8_TILE_BYTES],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    am = tle_async.gpu.alloc(
        [2, BM * 512],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    q_smem = w8_slot_address(qm, 0)
    a_smem = w8_slot_address(am, 0)
    w_base = weight_bytes + expert * QE + col_tile * 128 * QN
    a_base = (
        activations.to(tl.pointer_type(tl.uint8))
        + row_tile.to(tl.int64) * BM * reduction_size * 2
    )
    common_head = (
        q_smem,
        a_smem,
        w_base,
        a_base,
        scales,
        scale_flags,
        output_tile,
        router_weights,
        route_ids,
        QN,
    )
    common_tail = (
        expert,
        n0,
        warp,
        lane,
        row_tile,
        lane_in_group,
        SE,
        SN,
        CM,
        CN,
        VALID,
    )
    if BM == 8:
        _project_mx_bk256_tile(
            *common_head, reduction_size, *common_tail, MUL, BM, 8, offset_type
        )
    elif BM == 16:
        if not PACK_WIDTH:
            short_tile = tl.load(route_ids + row_tile * 16 + 8) >= VALID
        if short_tile:
            _project_mx_bk256_tile(
                *common_head, reduction_size, *common_tail, MUL, BM, 8, offset_type
            )
        else:
            _project_mx_bk256_tile(
                *common_head, reduction_size, *common_tail, MUL, BM, 16, offset_type
            )
    elif BM == 32:
        if tl.load(route_ids + row_tile * 32 + 16) >= VALID:
            _project_mx_bk256_tile(
                *common_head, reduction_size, *common_tail, MUL, BM, 16, offset_type
            )
        else:
            _project_mx_bk256_tile(
                *common_head, reduction_size, *common_tail, MUL, BM, 32, offset_type
            )
    else:
        base_route = route_ids + row_tile * 64
        if tl.load(base_route + 16) >= VALID:
            _project_mx_bk256_tile(
                *common_head, reduction_size, *common_tail, MUL, BM, 16, offset_type
            )
        elif tl.load(base_route + 32) >= VALID:
            _project_mx_bk256_tile(
                *common_head, reduction_size, *common_tail, MUL, BM, 32, offset_type
            )
        elif tl.load(base_route + 48) >= VALID:
            _project_mx_bk256_tile(
                *common_head, reduction_size, *common_tail, MUL, BM, 48, offset_type
            )
        else:
            _project_mx_bk256_tile(
                *common_head, reduction_size, *common_tail, MUL, BM, 64, offset_type
            )


@triton.jit
def _mx_k256_ntile_run(
    q_smem,
    a_smem,
    w_exp_base,
    a_base,
    scales,
    output_tile,
    router_weights,
    route_ids,
    base_col,
    expert,
    warp,
    lane,
    lane_group,
    lane_in_group,
    row_tile,
    QN,
    SE,
    SN,
    CM,
    CN,
    VALID,
    MUL: tl.constexpr,
    BM: tl.constexpr,
    LIVE: tl.constexpr,
    NTILES: tl.constexpr,
    FAST: tl.constexpr,
    offset_type: tl.constexpr,
):
    out_dt: tl.constexpr = output_tile.dtype.element_ty
    half_bytes: tl.constexpr = LIVE * 128
    copy_token = tl.full((256,), 0, tl.int32)
    for half in tl.static_range(4):
        copy_token = copy_tile_async(
            a_smem + half * half_bytes,
            a_base,
            LIVE,
            512,
            128,
            half * 128,
            copy_token,
        )
    w0_base = w_exp_base + base_col * QN
    copy_token = copy_tile_async(q_smem, w0_base, 64, QN, 128, 0, copy_token)
    copy_token = copy_tile_async(
        q_smem + W8_HALF_TILE_BYTES, w0_base + 64 * QN, 64, QN, 128, 0, copy_token
    )
    copy_token = commit_copy_group(copy_token)

    if LIVE == 8:
        t0 = tl.load(route_ids + row_tile * BM + 2 * lane_in_group).to(offset_type)
        t1 = tl.load(route_ids + row_tile * BM + 2 * lane_in_group + 1).to(offset_type)
        if MUL:
            rw0 = tl.load(router_weights + t0, t0 < VALID, other=0).to(tl.float32)
            rw1 = tl.load(router_weights + t1, t1 < VALID, other=0).to(tl.float32)
        else:
            rw0 = None
            rw1 = None
    elif LIVE == 16:
        toks = ()
        rws = ()
        for j in tl.static_range(4):
            tk = tl.load(route_ids + row_tile * BM + lane_in_group + 4 * j).to(
                offset_type
            )
            toks += (tk,)
            if MUL:
                rws += (
                    tl.load(router_weights + tk, tk < VALID, other=0).to(tl.float32),
                )

    n0_0 = base_col + warp * 16 + lane_group
    sptr0 = (scales + expert * SE + n0_0 * SN).to(tl.pointer_type(tl.uint32))
    sptr1 = (scales + expert * SE + (n0_0 + 8) * SN).to(tl.pointer_type(tl.uint32))
    next_f0_lo, next_f0_hi, next_f1_lo, next_f1_hi = _load_mx_bk256_scales(
        sptr0, sptr1, 0, FAST
    )
    for nt in range(NTILES):
        f0_lo, f0_hi, f1_lo, f1_hi = next_f0_lo, next_f0_hi, next_f1_lo, next_f1_hi
        if nt + 1 < NTILES:
            qn = q_smem + ((nt + 1) % 2) * W8_TILE_BYTES
            wn = w_exp_base + (base_col + (nt + 1) * 128) * QN
            copy_token = copy_tile_async(qn, wn, 64, QN, 128, 0, copy_token)
            copy_token = copy_tile_async(
                qn + W8_HALF_TILE_BYTES, wn + 64 * QN, 64, QN, 128, 0, copy_token
            )
            copy_token = commit_copy_group(copy_token)
            n0_nxt = base_col + (nt + 1) * 128 + warp * 16 + lane_group
            sp0 = (scales + expert * SE + n0_nxt * SN).to(tl.pointer_type(tl.uint32))
            sp1 = (scales + expert * SE + (n0_nxt + 8) * SN).to(
                tl.pointer_type(tl.uint32)
            )
            next_f0_lo, next_f0_hi, next_f1_lo, next_f1_hi = _load_mx_bk256_scales(
                sp0, sp1, 0, FAST
            )
            copy_token = wait_w8_tile(copy_token, True)
        else:
            copy_token = wait_w8_tile(copy_token, False)
        qhere = q_smem + (nt % 2) * W8_TILE_BYTES
        zero = tl.full((256,), 0.0, tl.float32)
        if LIVE == 8:
            acc = (zero, zero, zero, zero)
        else:
            acc = ()
            for _ in tl.static_range(LIVE // 2):
                acc += (zero,)
        acc = _mx_bk256_mma_step(
            acc,
            qhere,
            a_smem,
            warp,
            lane,
            f0_lo,
            f0_hi,
            f1_lo,
            f1_hi,
            copy_token,
            LIVE,
            FAST,
        )
        n0_cur = base_col + nt * 128 + warp * 16 + lane_group
        if LIVE == 8:
            store_narrow8_tile(
                acc[0],
                acc[1],
                acc[2],
                acc[3],
                output_tile,
                router_weights,
                t0,
                t1,
                VALID,
                n0_cur,
                CM,
                CN,
                MUL,
                w0=rw0,
                w1=rw1,
            )
        elif LIVE == 16:
            for j in tl.static_range(4):
                tk = toks[j]
                v0 = acc[j]
                v1 = acc[j + 4]
                if MUL:
                    w = rws[j]
                    v0 *= w
                    v1 *= w
                tl.store(output_tile + tk * CM + n0_cur * CN, v0.to(out_dt), tk < VALID)
                tl.store(
                    output_tile + tk * CM + (n0_cur + 8) * CN, v1.to(out_dt), tk < VALID
                )
        else:
            store_wide_tile_direct(
                acc,
                output_tile,
                router_weights,
                route_ids,
                row_tile * BM,
                VALID,
                n0_cur,
                lane_in_group,
                CM,
                CN,
                LIVE,
                MUL,
                offset_type,
            )
        tl.debug_barrier()


@triton.jit
def _dispatch_mx_k256_ntile(
    q_smem,
    a_smem,
    w_exp_base,
    a_base,
    scales,
    scale_flags,
    output_tile,
    router_weights,
    route_ids,
    base_col,
    expert,
    warp,
    lane,
    lane_group,
    lane_in_group,
    row_tile,
    QN,
    SE,
    SN,
    CM,
    CN,
    VALID,
    MUL: tl.constexpr,
    BM: tl.constexpr,
    LIVE: tl.constexpr,
    NTILES: tl.constexpr,
    offset_type: tl.constexpr,
):
    args = (
        q_smem,
        a_smem,
        w_exp_base,
        a_base,
        scales,
        output_tile,
        router_weights,
        route_ids,
        base_col,
        expert,
        warp,
        lane,
        lane_group,
        lane_in_group,
        row_tile,
        QN,
        SE,
        SN,
        CM,
        CN,
        VALID,
    )
    if load_can_fold(scale_flags, expert):
        _mx_k256_ntile_run(*args, MUL, BM, LIVE, NTILES, True, offset_type)
    else:
        _mx_k256_ntile_run(*args, MUL, BM, LIVE, NTILES, False, offset_type)


@libentry()
@triton.jit
def raw_mxfp4_k256_ntile_kernel(
    activations,
    weight_bytes,
    output_tile,
    scales,
    router_weights,
    route_ids,
    block_experts,
    padded_count,
    num_columns: tl.constexpr,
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
    BM: tl.constexpr,
    NTILES: tl.constexpr,
    USE32: tl.constexpr,
    PACK_WIDTH: tl.constexpr = False,
):
    # When K=256 (one BK=256 tile), keep activations resident in SMEM and
    # software-pipeline NTILES weight tiles per CTA to hide HBM latency.
    tl.static_assert(num_columns % (128 * NTILES) == 0)
    pid = tl.program_id(0)
    num_ng: tl.constexpr = num_columns // (128 * NTILES)
    row_tile = pid // num_ng
    ng_tile = pid % num_ng
    if row_tile * BM >= tl.load(padded_count):
        return
    offset_type: tl.constexpr = tl.int32 if USE32 else tl.int64
    expert_word = tl.load(block_experts + row_tile)
    if PACK_WIDTH:
        expert = (expert_word & EXPERT_ID_MASK).to(offset_type)
        short_tile = (expert_word & SHORT_TILE_FLAG) != 0
    else:
        expert = expert_word.to(offset_type)
    lane, warp, lane_group, lane_in_group, _, _ = thread_tile_coords(0, 256, 128)
    base_col = ng_tile * (128 * NTILES)
    qm = tle_async.gpu.alloc(
        [2, W8_TILE_BYTES],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    am = tle_async.gpu.alloc(
        [BM * 512],
        tl.uint8,
        layout=None,
        scope=tle_async.gpu.smem,
        nv_mma_shared_layout=False,
    )
    q_smem = w8_slot_address(qm, 0)
    a_smem = smem_base_ptr(am)
    w_exp_base = weight_bytes + expert * QE
    a_base = (
        activations.to(tl.pointer_type(tl.uint8)) + row_tile.to(tl.int64) * BM * 512
    )
    common = (
        q_smem,
        a_smem,
        w_exp_base,
        a_base,
        scales,
        scale_flags,
        output_tile,
        router_weights,
        route_ids,
        base_col,
        expert,
        warp,
        lane,
        lane_group,
        lane_in_group,
        row_tile,
        QN,
        SE,
        SN,
        CM,
        CN,
        VALID,
    )
    if BM == 8:
        _dispatch_mx_k256_ntile(*common, MUL, BM, 8, NTILES, offset_type)
    elif BM == 16:
        if not PACK_WIDTH:
            short_tile = tl.load(route_ids + row_tile * 16 + 8) >= VALID
        if short_tile:
            _dispatch_mx_k256_ntile(*common, MUL, BM, 8, NTILES, offset_type)
        else:
            _dispatch_mx_k256_ntile(*common, MUL, BM, 16, NTILES, offset_type)
    elif BM == 32:
        if tl.load(route_ids + row_tile * 32 + 16) >= VALID:
            _dispatch_mx_k256_ntile(*common, MUL, BM, 16, NTILES, offset_type)
        else:
            _dispatch_mx_k256_ntile(*common, MUL, BM, 32, NTILES, offset_type)
    else:
        base_route = route_ids + row_tile * 64
        if tl.load(base_route + 32) >= VALID:
            _dispatch_mx_k256_ntile(*common, MUL, BM, 32, NTILES, offset_type)
        else:
            _dispatch_mx_k256_ntile(*common, MUL, BM, 64, NTILES, offset_type)
