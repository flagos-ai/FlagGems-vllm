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

"""EVAS FlashMLA with local compute bodies and head-sharded dual-die dispatch."""

import logging
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import (
    copy_to_die,
    is_double_die_enabled,
)
from flag_gems.runtime.backend._evas.utils.readonly_data import prepare_shared_readonly

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _gather_raw_v32_kernel(
    k_bytes_ptr,
    indices_ptr,
    kv_nope_u8_ptr,
    kv_scales_u8_ptr,
    kv_rope_u8_ptr,
    stride_kv_block,
    stride_i_bsq,
    stride_dn_bsq,
    stride_ds_bsq,
    stride_dr_bsq,
    PAGE_SIZE: tl.constexpr,
    NUM_BLOCKS,
    TOKENS_PER_PROG: tl.constexpr,
):
    """Gather raw V3.2 656B KV rows via pure 1D visa.line_copy DMA (zero compute)."""
    t_base = tl.program_id(0) * TOKENS_PER_PROG
    i_bsq = tl.program_id(1)

    offs_512 = tl.arange(0, 512)
    offs_16 = tl.arange(0, 16)
    offs_128 = tl.arange(0, 128)
    zero_512 = tl.zeros((512,), dtype=tl.uint8)
    zero_16 = tl.zeros((16,), dtype=tl.uint8)
    zero_128 = tl.zeros((128,), dtype=tl.uint8)

    idx_row = indices_ptr + i_bsq * stride_i_bsq
    dn_row = kv_nope_u8_ptr + i_bsq.to(tl.int64) * stride_dn_bsq
    ds_row = kv_scales_u8_ptr + i_bsq.to(tl.int64) * stride_ds_bsq
    dr_row = kv_rope_u8_ptr + i_bsq.to(tl.int64) * stride_dr_bsq

    for k in range(TOKENS_PER_PROG):
        t = t_base + k
        kv_id = tl.load(idx_row + t)
        block_id = kv_id // PAGE_SIZE
        rel_id = kv_id - block_id * PAGE_SIZE
        is_valid = (kv_id >= 0).to(tl.int32) + (block_id >= 0).to(tl.int32) + (
            block_id < NUM_BLOCKS
        ).to(tl.int32) + (rel_id >= 0).to(tl.int32) + (rel_id < PAGE_SIZE).to(
            tl.int32
        ) == 5
        t64 = t.to(tl.int64)
        dst_nope = dn_row + t64 * 512
        dst_scales = ds_row + t64 * 16
        dst_rope = dr_row + t64 * 128
        if is_valid:
            tok_base = (
                k_bytes_ptr
                + block_id.to(tl.int64) * stride_kv_block
                + rel_id.to(tl.int64) * 656
            )
            tl.store(dst_nope + offs_512, tl.load(tok_base + offs_512))
            tl.store(dst_scales + offs_16, tl.load(tok_base + 512 + offs_16))
            tl.store(dst_rope + offs_128, tl.load(tok_base + 528 + offs_128))
        else:
            tl.store(dst_nope + offs_512, zero_512)
            tl.store(dst_scales + offs_16, zero_16)
            tl.store(dst_rope + offs_128, zero_128)


@triton.jit
def _gather_raw_model1_kernel(
    k_bytes_ptr,
    indices_ptr,
    topk_length_ptr,
    kv_nope_u8_ptr,
    kv_scales_u8_ptr,
    kv_rope_u8_ptr,
    stride_kv_block,
    stride_i_bsq,
    stride_dn_bsq,
    stride_ds_bsq,
    stride_dr_bsq,
    bsq_start,
    dst_t_offset,
    SQ,
    PAGE_SIZE: tl.constexpr,
    NUM_BLOCKS,
    HAVE_TOPK_LENGTH: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    """Gather raw Model1 584B KV rows via pure 1D visa.line_copy DMA (zero compute)."""
    t_base = tl.program_id(0) * TOKENS_PER_PROG
    i_bsq = tl.program_id(1)

    if HAVE_TOPK_LENGTH:
        i_b = (bsq_start + i_bsq) // SQ
        topk_len = tl.load(topk_length_ptr + i_b)
    else:
        topk_len = 0

    offs_512 = tl.arange(0, 512)
    offs_8 = tl.arange(0, 8)
    offs_128 = tl.arange(0, 128)
    zero_512 = tl.zeros((512,), dtype=tl.uint8)
    zero_8 = tl.zeros((8,), dtype=tl.uint8)
    zero_128 = tl.zeros((128,), dtype=tl.uint8)

    idx_row = indices_ptr + i_bsq * stride_i_bsq
    dn_row = kv_nope_u8_ptr + i_bsq.to(tl.int64) * stride_dn_bsq
    ds_row = kv_scales_u8_ptr + i_bsq.to(tl.int64) * stride_ds_bsq
    dr_row = kv_rope_u8_ptr + i_bsq.to(tl.int64) * stride_dr_bsq

    for k in range(TOKENS_PER_PROG):
        t = t_base + k
        kv_id = tl.load(idx_row + t)
        if HAVE_TOPK_LENGTH:
            in_len = (t < topk_len).to(tl.int32)
        else:
            in_len = 1

        block_id = kv_id // PAGE_SIZE
        rel_id = kv_id - block_id * PAGE_SIZE
        is_valid = (
            in_len
            + (kv_id >= 0).to(tl.int32)
            + (block_id >= 0).to(tl.int32)
            + (block_id < NUM_BLOCKS).to(tl.int32)
            + (rel_id >= 0).to(tl.int32)
            + (rel_id < PAGE_SIZE).to(tl.int32)
            == 6
        )

        dt = (dst_t_offset + t).to(tl.int64)
        dst_nope = dn_row + dt * 512
        dst_scales = ds_row + dt * 8
        dst_rope = dr_row + dt * 128
        if is_valid:
            tok_base = (
                k_bytes_ptr
                + block_id.to(tl.int64) * stride_kv_block
                + rel_id.to(tl.int64) * 576
            )
            scale_base = (
                k_bytes_ptr
                + block_id.to(tl.int64) * stride_kv_block
                + PAGE_SIZE * 576
                + rel_id.to(tl.int64) * 8
            )
            tl.store(dst_nope + offs_512, tl.load(tok_base + offs_512))
            tl.store(dst_scales + offs_8, tl.load(scale_base + offs_8))
            tl.store(dst_rope + offs_128, tl.load(tok_base + 448 + offs_128))
        else:
            tl.store(dst_nope + offs_512, zero_512)
            tl.store(dst_scales + offs_8, zero_8)
            tl.store(dst_rope + offs_128, zero_128)


@triton.jit
def _dequant_dense_v32_kernel(
    kv_nope_u8,
    kv_scales_f32,
    kv_nope_bf16,
    stride_u8_bsq,
    stride_sc_bsq,
    stride_bf_bsq,
    ROWS: tl.constexpr,
):
    """32-core local-mode 2D RVV bit-unpack FP8->BF16 dequant for V3.2 656B KV."""
    i_blk = tl.program_id(0)
    i_bsq = tl.program_id(1)
    g_offs = i_blk * (ROWS * 4) + tl.arange(0, ROWS * 4)
    c_offs = tl.arange(0, 128)

    u = tl.load(
        kv_nope_u8 + i_bsq * stride_u8_bsq + g_offs[:, None] * 128 + c_offs[None, :]
    ).to(tl.int32)
    s = tl.load(kv_scales_f32 + i_bsq * stride_sc_bsq + g_offs)

    # Bit-exact IEEE-754 FP8 E4M3FN -> FP32 bit unpack (avoids slow scalar cast_m).
    sign = (u & 0x80) << 24
    abs_u = u & 0x7F
    norm_f32 = (sign | ((abs_u << 20) + (120 << 23))).to(tl.float32, bitcast=True)
    sub_mag = abs_u.to(tl.float32) * (1.0 / 512.0)
    sub_f32 = (sub_mag.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    val_f32 = tl.where(abs_u >= 8, norm_f32, sub_f32)
    bf16_2d = (val_f32 * s[:, None]).to(tl.bfloat16)

    tl.store(
        kv_nope_bf16 + i_bsq * stride_bf_bsq + g_offs[:, None] * 128 + c_offs[None, :],
        bf16_2d,
    )


@triton.jit
def _dequant_dense_model1_kernel(
    kv_nope_u8,
    kv_scales_u8,
    kv_rope_bf16,
    kv_dense_bf16,
    stride_u8_bsq,
    stride_sc_bsq,
    stride_r_bsq,
    stride_bf_bsq,
    ROWS: tl.constexpr,
):
    """32-core local-mode 2D RVV bit-unpack UE8M0 FP8->BF16 dequant for Model1."""
    i_blk = tl.program_id(0)
    i_bsq = tl.program_id(1)
    g_offs = i_blk * (ROWS * 8) + tl.arange(0, ROWS * 8)
    r_offs = i_blk * ROWS + tl.arange(0, ROWS)
    c_offs = tl.arange(0, 64)

    u = tl.load(
        kv_nope_u8 + i_bsq * stride_u8_bsq + g_offs[:, None] * 64 + c_offs[None, :]
    ).to(tl.int32)
    s_u8 = tl.load(kv_scales_u8 + i_bsq * stride_sc_bsq + g_offs)
    rope_2d = tl.load(
        kv_rope_bf16 + i_bsq * stride_r_bsq + r_offs[:, None] * 64 + c_offs[None, :]
    )

    s_f32 = (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    sign = (u & 0x80) << 24
    abs_u = u & 0x7F
    norm_f32 = (sign | ((abs_u << 20) + (120 << 23))).to(tl.float32, bitcast=True)
    sub_mag = abs_u.to(tl.float32) * (1.0 / 512.0)
    sub_f32 = (sub_mag.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    val_f32 = tl.where(abs_u >= 8, norm_f32, sub_f32)
    nope_bf16 = (val_f32 * s_f32[:, None]).to(tl.bfloat16)

    dst_base = kv_dense_bf16 + i_bsq * stride_bf_bsq
    tl.store(dst_base + g_offs[:, None] * 64 + c_offs[None, :], nope_bf16)
    tl.store(dst_base + r_offs[:, None] * 512 + 448 + c_offs[None, :], rope_2d)


@triton.jit
def _dense_mla_decode_kernel(
    q,
    kv_nope,
    kv_rope,
    indices,
    extra_indices,
    attn_sink,
    topk_length,
    extra_topk_length,
    sm_scale: tl.constexpr,
    output,
    lse,
    stride_qb,
    stride_qsq,
    stride_qh,
    stride_dn_bsq,
    stride_dr_bsq,
    stride_i_bsq,
    stride_ei_bsq,
    stride_ob,
    stride_osq,
    stride_oh,
    stride_lseb,
    stride_lseh,
    bsq_start,
    SQ,
    TOPK,
    EXTRA_TOPK,
    MAX_MAIN_TOKENS,
    MAX_EXTRA_TOKENS,
    HQ: tl.constexpr,
    HAS_ROPE_EXTRA: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
    HAVE_EXTRA: tl.constexpr,
    HAVE_EXTRA_TOPK_LENGTH: tl.constexpr,
    SINGLE_SQ: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
):
    """Unified 32-core dense 2D-DMA BF16 sparse-decode attention."""
    i_gbh = tl.program_id(0)
    i_bsq = tl.program_id(1)
    gbh_base = i_gbh * BH
    global_bsq = bsq_start + i_bsq
    if SINGLE_SQ:
        i_b = global_bsq
        i_sq = 0
    else:
        i_b = global_bsq // SQ
        i_sq = global_bsq % SQ

    DP: tl.constexpr = 512
    BDP: tl.constexpr = 256

    q_base = q + i_b * stride_qb + i_sq * stride_qsq + gbh_base * stride_qh
    kv_nope_base = kv_nope + i_bsq * stride_dn_bsq
    if HAS_ROPE_EXTRA:
        kv_rope_base = kv_rope + i_bsq * stride_dr_bsq
    t_base = indices + i_bsq * stride_i_bsq
    if HAVE_EXTRA:
        et_base = extra_indices + i_bsq * stride_ei_bsq
    o_base = output + i_b * stride_ob + i_sq * stride_osq + gbh_base * stride_oh
    l_base = lse + i_b * stride_lseb + gbh_base * stride_lseh + i_sq

    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, BDP)
    offs_t = tl.arange(0, BK)
    if HAS_ROPE_EXTRA:
        offs_td = tl.arange(0, 64)

    q_ptr = q_base + offs_h[:, None] * stride_qh + offs_d[None, :]
    q_blk0 = tl.load(q_ptr, eviction_policy="evict_first")
    q_blk1 = tl.load(q_ptr + BDP, eviction_policy="evict_first")
    if HAS_ROPE_EXTRA:
        tq_ptr = q_base + DP + offs_h[:, None] * stride_qh + offs_td[None, :]
        tq_blk = tl.load(tq_ptr, eviction_policy="evict_first")

    max_log = tl.full([BH], float("-inf"), dtype=tl.float32)
    sum_exp = tl.full([BH], 0.0, dtype=tl.float32)
    acc0 = tl.zeros([BH, BDP], dtype=tl.float32)
    acc1 = tl.zeros([BH, BDP], dtype=tl.float32)

    if HAVE_TOPK_LENGTH:
        topk_len = tl.load(topk_length + i_b)

    for ck in range(0, TOPK, BK):
        t_offs = ck + offs_t
        kv_ids = tl.load(t_base + t_offs)
        if HAVE_TOPK_LENGTH:
            valid_ids = (t_offs < topk_len) & (kv_ids >= 0) & (kv_ids < MAX_MAIN_TOKENS)
        else:
            valid_ids = (kv_ids >= 0) & (kv_ids < MAX_MAIN_TOKENS)

        kv_ptr0 = kv_nope_base + t_offs[:, None] * DP + offs_d[None, :]
        kv_blk0 = tl.load(kv_ptr0)
        kv_blk1 = tl.load(kv_ptr0 + BDP)

        qk = tl.dot(q_blk0, tl.trans(kv_blk0), out_dtype=tl.float32)
        qk = tl.dot(q_blk1, tl.trans(kv_blk1), qk, out_dtype=tl.float32)
        if HAS_ROPE_EXTRA:
            tkv_ptr = kv_rope_base + t_offs[:, None] * 64 + offs_td[None, :]
            tkv_blk = tl.load(tkv_ptr)
            qk = tl.dot(tq_blk, tl.trans(tkv_blk), qk, out_dtype=tl.float32)
        qk *= sm_scale
        qk = tl.where(valid_ids[None, :], qk, float("-inf"))

        new_max = tl.maximum(max_log, tl.max(qk, axis=1))
        safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
        exp_qk = tl.math.exp(qk - safe_max[:, None])
        sum_qk = tl.sum(exp_qk, axis=1)
        alpha = tl.math.exp(max_log - safe_max)
        sum_exp = sum_exp * alpha + sum_qk
        p_bf16 = exp_qk.to(tl.bfloat16)
        acc0 = tl.dot(p_bf16, kv_blk0, acc0 * alpha[:, None], out_dtype=tl.float32)
        acc1 = tl.dot(p_bf16, kv_blk1, acc1 * alpha[:, None], out_dtype=tl.float32)
        max_log = new_max

    if HAVE_EXTRA:
        if HAVE_EXTRA_TOPK_LENGTH:
            extra_topk_len = tl.load(extra_topk_length + i_b)
        for ck in range(0, EXTRA_TOPK, BK):
            t_offs = ck + offs_t
            kv_ids = tl.load(et_base + t_offs)
            if HAVE_EXTRA_TOPK_LENGTH:
                valid_ids = (
                    (t_offs < extra_topk_len)
                    & (kv_ids >= 0)
                    & (kv_ids < MAX_EXTRA_TOKENS)
                )
            else:
                valid_ids = (kv_ids >= 0) & (kv_ids < MAX_EXTRA_TOKENS)

            kv_ptr0 = kv_nope_base + (TOPK + t_offs)[:, None] * DP + offs_d[None, :]
            kv_blk0 = tl.load(kv_ptr0)
            kv_blk1 = tl.load(kv_ptr0 + BDP)

            qk = tl.dot(q_blk0, tl.trans(kv_blk0), out_dtype=tl.float32)
            qk = tl.dot(q_blk1, tl.trans(kv_blk1), qk, out_dtype=tl.float32)
            qk *= sm_scale
            qk = tl.where(valid_ids[None, :], qk, float("-inf"))

            new_max = tl.maximum(max_log, tl.max(qk, axis=1))
            safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
            exp_qk = tl.math.exp(qk - safe_max[:, None])
            sum_qk = tl.sum(exp_qk, axis=1)
            alpha = tl.math.exp(max_log - safe_max)
            sum_exp = sum_exp * alpha + sum_qk
            p_bf16 = exp_qk.to(tl.bfloat16)
            acc0 = tl.dot(p_bf16, kv_blk0, acc0 * alpha[:, None], out_dtype=tl.float32)
            acc1 = tl.dot(p_bf16, kv_blk1, acc1 * alpha[:, None], out_dtype=tl.float32)
            max_log = new_max

    valid_mask = max_log != float("-inf")
    orig_lse = max_log + tl.math.log(sum_exp)
    lse_out = tl.where(valid_mask, orig_lse, float("inf"))
    tl.store(l_base + offs_h * stride_lseh, lse_out)

    if HAVE_ATTN_SINK:
        sink = tl.load(attn_sink + gbh_base + offs_h)
        sum_exp_new_lse = tl.math.exp(orig_lse) + tl.math.exp(sink)
        factor = tl.math.exp(max_log) / sum_exp_new_lse
    else:
        factor = 1.0 / sum_exp

    out_vals0 = tl.where(valid_mask[:, None], acc0 * factor[:, None], 0.0)
    out_vals1 = tl.where(valid_mask[:, None], acc1 * factor[:, None], 0.0)
    o_ptr = o_base + offs_h[:, None] * stride_oh + offs_d[None, :]
    tl.store(o_ptr, out_vals0.to(tl.bfloat16))
    tl.store(o_ptr + BDP, out_vals1.to(tl.bfloat16))


if TYPE_CHECKING:
    from flaggems_vllm.ops.flash_mla_with_kvcache import FlashMLASchedMeta


@triton.jit
def _dense_decode_kernel(
    Q_ptr,
    stride_q_b,
    stride_q_sq,
    stride_q_h,
    KV_cache,
    stride_kv_bs,
    Block_table,
    stride_bt_b,
    Seq_lens,
    Out,
    stride_o_b,
    stride_o_sq,
    stride_o_h,
    LSE,
    stride_lse_b,
    stride_lse_h,
    sm_scale,
    SQ,
    HQ: tl.constexpr,
    DQK: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAVE_CAUSAL: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    local_pid=None,
):
    """
    Dense decode kernel with paged attention and online softmax.
    Grid: (ceil(HQ / BLOCK_H), batch_size * seq_q)
    """
    # A caller may map a die-local tile onto this unchanged compute body.
    pid_h_block = tl.program_id(0) if local_pid is None else local_pid
    pid_b_sq = tl.program_id(1)
    i_b = pid_b_sq // SQ
    i_sq = pid_b_sq % SQ

    cur_head = pid_h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_head = cur_head < HQ

    # Load Q: NoPE part [BLOCK_H, HEAD_DIM_V] and RoPE part [BLOCK_H, DQK-HEAD_DIM_V]
    offs_d_nope = tl.arange(0, HEAD_DIM_V)
    offs_q_nope = (
        i_b * stride_q_b
        + i_sq * stride_q_sq
        + cur_head[:, None] * stride_q_h
        + offs_d_nope[None, :]
    )
    q_nope = tl.load(Q_ptr + offs_q_nope, mask=mask_head[:, None], other=0.0)

    offs_d_pe = tl.arange(HEAD_DIM_V, DQK)
    offs_q_pe = (
        i_b * stride_q_b
        + i_sq * stride_q_sq
        + cur_head[:, None] * stride_q_h
        + offs_d_pe[None, :]
    )
    q_pe = tl.load(Q_ptr + offs_q_pe, mask=mask_head[:, None], other=0.0)

    # Online softmax accumulators
    e_max = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM_V], dtype=tl.float32)

    cur_batch_seq_len = tl.load(Seq_lens + i_b)
    Block_table += i_b * stride_bt_b

    offs_n = tl.arange(0, BLOCK_N)
    loop_time = cur_batch_seq_len // BLOCK_N
    remainder = cur_batch_seq_len % BLOCK_N

    for i in range(0, loop_time):
        kv_page_number = tl.load(Block_table + offs_n // PAGE_SIZE)
        kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE

        # Load V (NoPE part)
        offs_v_c = kv_loc[:, None] * stride_kv_bs + offs_d_nope[None, :]
        v_c = tl.load(KV_cache + offs_v_c)
        k_c = tl.trans(v_c)

        # QK = q_nope @ k_nope^T
        qk = tl.dot(q_nope, k_c)

        # Add RoPE contribution
        offs_k_pe = kv_loc[None, :] * stride_kv_bs + offs_d_pe[:, None]
        k_pe = tl.load(KV_cache + offs_k_pe)
        qk = tl.dot(q_pe, k_pe, acc=qk)
        qk *= sm_scale

        # Online softmax update
        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        acc *= re_scale[:, None]
        acc = tl.dot(p.to(v_c.dtype), v_c, acc=acc)
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max
        offs_n += BLOCK_N

    if remainder:
        mask_kvsplit = offs_n < cur_batch_seq_len
        kv_page_number = tl.load(
            Block_table + offs_n // PAGE_SIZE, mask=mask_kvsplit, other=0
        )
        kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE

        offs_v_c = kv_loc[:, None] * stride_kv_bs + offs_d_nope[None, :]
        v_c = tl.load(KV_cache + offs_v_c, mask=mask_kvsplit[:, None], other=0.0)
        k_c = tl.trans(v_c)

        qk = tl.dot(q_nope, k_c)

        offs_k_pe = kv_loc[None, :] * stride_kv_bs + offs_d_pe[:, None]
        k_pe = tl.load(KV_cache + offs_k_pe, mask=mask_kvsplit[None, :], other=0.0)
        qk = tl.dot(q_pe, k_pe, acc=qk)
        qk *= sm_scale

        qk = tl.where(mask_kvsplit[None, :], qk, float("-inf"))

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        acc *= re_scale[:, None]
        acc = tl.dot(p.to(v_c.dtype), v_c, acc=acc)
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    # Store output
    offs_o = (
        i_b * stride_o_b
        + i_sq * stride_o_sq
        + cur_head[:, None] * stride_o_h
        + offs_d_nope[None, :]
    )
    tl.store(
        Out + offs_o,
        (acc / e_sum[:, None]).to(Out.dtype.element_ty),
        mask=mask_head[:, None],
    )

    # Store LSE
    lse_val = e_max + tl.math.log(e_sum)
    lse_offset = i_b * stride_lse_b + cur_head * stride_lse_h + i_sq
    tl.store(LSE + lse_offset, lse_val, mask=mask_head)


def _validate_flash_mla_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    tile_scheduler_metadata: "FlashMLASchedMeta",
    num_splits: None = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> float:
    """Validate the logical API contract before selecting a device layout."""
    # Preserve the public metadata class identity without an import cycle.
    from flaggems_vllm.ops.flash_mla_with_kvcache import FlashMLASchedMeta

    sched_meta = tile_scheduler_metadata
    # vLLM and FlagGems use distinct metadata classes with the same mutable
    # protocol. Validate the protocol rather than requiring class identity.
    required_meta_attrs = (
        "have_initialized",
        "config",
        "tile_scheduler_metadata",
        "num_splits",
    )
    missing_meta_attrs = tuple(
        attr for attr in required_meta_attrs if not hasattr(sched_meta, attr)
    )
    assert not missing_meta_attrs, (
        "tile_scheduler_metadata must implement the FlashMLASchedMeta "
        f"protocol; missing attributes: {missing_meta_attrs}"
    )
    assert num_splits is None
    assert q.ndim == 4
    assert k_cache.ndim == 4

    topk = indices.shape[-1] if indices is not None else None
    extra_k_page_block_size = (
        extra_k_cache.shape[1] if extra_k_cache is not None else None
    )
    extra_topk_val = (
        extra_indices_in_kvcache.shape[-1]
        if extra_indices_in_kvcache is not None
        else None
    )

    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    if not sched_meta.have_initialized:
        if indices is not None:
            assert not causal, "causal must be False when sparse attention is enabled"
        sched_meta.have_initialized = True
        sched_meta.config = FlashMLASchedMeta.Config(
            q.shape[0],
            q.shape[1],
            q.shape[2],
            q.shape[3],
            k_cache.shape[1],
            k_cache.shape[2],
            causal,
            is_fp8_kvcache,
            topk,
            extra_k_page_block_size,
            extra_topk_val,
        )
    else:
        helper_msg = (
            " Your input arguments are inconsistent with sched_meta. Please make "
            "sure the input arguments are consistent across different invocations "
            "of flash_mla_with_kvcache on the same sched_meta."
        )
        assert sched_meta.config is not None
        assert sched_meta.config.b == q.shape[0], (
            "sched_meta.config.b must be equal to batch_size." + helper_msg
        )
        assert sched_meta.config.s_q == q.shape[1], (
            "sched_meta.config.s_q must be equal to seq_len_q." + helper_msg
        )
        assert sched_meta.config.h_q == q.shape[2], (
            "sched_meta.config.h_q must be equal to num_heads_q." + helper_msg
        )
        assert sched_meta.config.head_dim_k == q.shape[3], (
            "sched_meta.config.head_dim_k must be equal to head_dim_k." + helper_msg
        )
        assert sched_meta.config.page_block_size == k_cache.shape[1], (
            "sched_meta.config.page_block_size must be equal to page_block_size."
            + helper_msg
        )
        assert sched_meta.config.h_k == k_cache.shape[2], (
            "sched_meta.config.h_k must be equal to num_heads_k." + helper_msg
        )
        assert sched_meta.config.causal == causal, (
            "sched_meta.config.causal must be equal to causal." + helper_msg
        )
        assert sched_meta.config.is_fp8_kvcache == is_fp8_kvcache, (
            "sched_meta.config.is_fp8_kvcache must be equal to is_fp8_kvcache."
            + helper_msg
        )
        assert sched_meta.config.topk == topk, (
            "sched_meta.config.topk must be equal to the last dim of indices."
            + helper_msg
        )
        assert sched_meta.config.extra_page_block_size == extra_k_page_block_size, (
            "sched_meta.config.extra_page_block_size must be equal to the "
            "page_block_size of extra_k_cache." + helper_msg
        )
        assert sched_meta.config.extra_topk == extra_topk_val, (
            "sched_meta.config.extra_topk must be equal to the last dim of "
            "extra_indices_in_kvcache." + helper_msg
        )

    batch_size, seq_q, num_heads_q, head_dim_k = q.shape
    num_heads_k = k_cache.shape[2]

    if out is not None:
        assert out.shape == (batch_size, seq_q, num_heads_q, head_dim_v)
        assert out.dtype == q.dtype
        assert out.device == q.device
        assert out.stride(-1) == 1

    if indices is not None:
        assert not causal, "causal must be False when sparse attention is enabled"
        assert is_fp8_kvcache, "is_fp8_kvcache must be True for sparse attention"
        assert (
            num_heads_k == 1
        ), "Currently only MQA (h_kv == 1) is supported for sparse decoding"
        assert head_dim_v == 512, "Only head_size_v == 512 is supported"
        assert num_heads_q in (64, 128), "Only h_q == 64 or 128 is supported"
        assert head_dim_k in (
            512,
            576,
        ), "Only head_size_k == 512 or 576 is supported for sparse decoding"
        assert q.dtype == torch.bfloat16
        assert k_cache.dtype in (torch.float8_e4m3fn, torch.int8, torch.uint8)
        assert topk is not None and topk > 0
        assert topk % 64 == 0, "topk must be divisible by 64"
        assert indices.ndim == 3 and indices.shape[:2] == (batch_size, seq_q)
        assert indices.dtype == torch.int32
        assert indices.stride(-1) == 1
        if topk_length is not None:
            assert topk_length.shape == (batch_size,)
            assert topk_length.dtype == torch.int32
            if not topk_length.is_contiguous():
                topk_length = topk_length.contiguous()
        if attn_sink is not None:
            assert attn_sink.shape == (num_heads_q,)
            assert attn_sink.dtype == torch.float32
        if extra_k_cache is not None:
            assert extra_indices_in_kvcache is not None, (
                "extra_indices_in_kvcache must be provided when extra_k_cache "
                "is provided"
            )
            assert extra_k_cache.dtype in (
                torch.float8_e4m3fn,
                torch.int8,
                torch.uint8,
            )
        else:
            assert extra_indices_in_kvcache is None, (
                "extra_indices_in_kvcache must not be provided when extra_k_cache "
                "is not provided"
            )
            assert extra_topk_length is None, (
                "extra_topk_length must not be provided when extra_k_cache is "
                "not provided"
            )
        if extra_indices_in_kvcache is not None:
            assert extra_indices_in_kvcache.ndim == 3
            assert extra_indices_in_kvcache.shape[:2] == (batch_size, seq_q)
            assert extra_indices_in_kvcache.dtype == torch.int32
            assert extra_indices_in_kvcache.stride(-1) == 1
            assert extra_indices_in_kvcache.shape[-1] % 64 == 0
        if extra_topk_length is not None:
            assert extra_topk_length.shape == (batch_size,)
            assert extra_topk_length.dtype == torch.int32
            if not extra_topk_length.is_contiguous():
                extra_topk_length = extra_topk_length.contiguous()
        if head_dim_k == 576:
            assert (
                k_cache.shape[-1] == 656
            ), "V32 sparse FP8 cache must use 656 bytes per token"
            assert (
                k_cache.stride(1) == 656
            ), "The whole block must be contiguous for V32 KV cache"
            assert topk_length is None, "V3.2/V32 does not support dynamic topk length"
            assert extra_k_cache is None, "V3.2/V32 does not support extra KV cache"
            assert (
                extra_indices_in_kvcache is None
            ), "V3.2/V32 does not support extra indices"
            assert (
                extra_topk_length is None
            ), "V3.2/V32 does not support extra topk length"
        else:
            assert (
                k_cache.shape[-1] == 584
            ), "MODEL1 sparse FP8 cache must use 584 bytes per token"
            assert (
                k_cache.stride(1) == 584
            ), "The whole block must be contiguous for MODEL1 KV cache"
            if extra_k_cache is not None:
                assert extra_k_cache.ndim == 4
                assert extra_k_cache.shape[2] == 1
                assert extra_k_cache.shape[-1] == 584
                assert extra_k_cache.stride(1) == 584
    else:
        assert (
            attn_sink is None
            and extra_k_cache is None
            and extra_indices_in_kvcache is None
            and topk_length is None
            and extra_topk_length is None
        ), (
            "indices, attn_sink, extra_k_cache, extra_indices_in_kvcache, "
            "topk_length and extra_topk_length must be None when dense "
            "attention is used."
        )
        assert block_table is not None and cache_seqlens is not None, (
            "block_table and cache_seqlens must be provided when dense attention "
            "is used."
        )
        assert num_heads_k == 1, "Only num_heads_k == 1 is supported for dense MLA"
        if seq_q > 1 and causal:
            raise NotImplementedError(
                "causal dense attention with seq_q > 1 is not implemented"
            )
    return softmax_scale


def flash_mla_with_kvcache(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None,
    causal=False,
    is_fp8_kvcache=False,
    indices=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    topk_length=None,
    extra_topk_length=None,
    out=None,
    scale_fmt=None,
):
    logger.debug("GEMS_EVAS FLASH_MLA_WITH_KVCACHE")
    arguments = (
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_scheduler_metadata,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        attn_sink,
        extra_k_cache,
        extra_indices_in_kvcache,
        topk_length,
        extra_topk_length,
        out,
    )
    scale = _validate_flash_mla_inputs(*arguments)
    attn_sink = prepare_shared_readonly(attn_sink, out=out, name="attn_sink")
    batch, sq, heads, dim = q.shape

    output = (
        out
        if out is not None
        else torch.empty((batch, sq, heads, head_dim_v), dtype=q.dtype, device=q.device)
    )
    lse = torch.empty((batch, heads, sq), dtype=torch.float32, device=q.device)
    if output.numel() == 0:
        return output, lse

    bh = min(64, max(16, triton.next_power_of_2(heads)))
    with torch_device_fn.device(q.device):
        if indices is None:
            kv = k_cache.contiguous().view(-1, dim)
            _dense_decode_kernel[(triton.cdiv(heads, bh), batch * sq)](
                q,
                *q.stride()[:3],
                kv,
                kv.stride(0),
                block_table,
                block_table.stride(0),
                cache_seqlens,
                output,
                *output.stride()[:3],
                lse,
                *lse.stride()[:2],
                scale,
                sq,
                heads,
                dim,
                head_dim_v,
                k_cache.shape[1],
                causal,
                BLOCK_H=bh,
                BLOCK_N=64,
                num_warps=1,
                num_stages=1,
            )
        elif dim == 512:
            dual = is_double_die_enabled()
            total_bsq = batch * sq
            topk = indices.shape[-1]
            have_extra = extra_k_cache is not None
            extra_topk = extra_indices_in_kvcache.shape[-1] if have_extra else 0
            total_topk = topk + extra_topk
            bytes_per_bsq = total_topk * (512 + 8 + 128 + 1024)
            chunk_bsq = max(
                1, min(total_bsq, (128 * 1024 * 1024) // max(1, bytes_per_bsq))
            )

            k_bytes = k_cache.view(torch.uint8)
            idx_2d = indices.contiguous().view(total_bsq, topk)
            eidx_2d = (
                extra_indices_in_kvcache.contiguous().view(total_bsq, extra_topk)
                if have_extra
                else idx_2d
            )
            ek_bytes = extra_k_cache.view(torch.uint8) if have_extra else k_bytes
            tl_1d = topk_length.contiguous() if topk_length is not None else None
            etl_1d = (
                extra_topk_length.contiguous()
                if extra_topk_length is not None
                else None
            )

            # Allocate dense BF16 output split on dim 0 so Stage 1.5 (32-core
            # dequant) writes directly into both dies' local shards and Stage 2
            # (32-core attention) borrows them with zero D2D copy.
            kv_dense_bf16 = torch.empty(
                (chunk_bsq, total_topk, 512), dtype=q.dtype, device=q.device
            )
            if dual:
                kv_nope_u8 = torch.ops.lpu.empty_with_format(
                    (chunk_bsq, total_topk, 512),
                    dtype=torch.uint8,
                    device=q.device,
                    split_dim=None,
                    die_affinity=0,
                )
                kv_scales_u8 = torch.ops.lpu.empty_with_format(
                    (chunk_bsq, total_topk, 8),
                    dtype=torch.uint8,
                    device=q.device,
                    split_dim=None,
                    die_affinity=0,
                )
                kv_rope_bf16 = torch.ops.lpu.empty_with_format(
                    (chunk_bsq, total_topk, 64),
                    dtype=q.dtype,
                    device=q.device,
                    split_dim=None,
                    die_affinity=0,
                )
                k_bytes_0 = copy_to_die(k_bytes, 0)
                idx_0 = copy_to_die(idx_2d, 0)
                ek_bytes_0 = copy_to_die(ek_bytes, 0) if have_extra else k_bytes_0
                eidx_0 = copy_to_die(eidx_2d, 0) if have_extra else idx_0
                tl_0 = copy_to_die(tl_1d, 0) if tl_1d is not None else idx_0
                etl_0 = copy_to_die(etl_1d, 0) if etl_1d is not None else idx_0
            else:
                kv_nope_u8 = torch.empty(
                    (chunk_bsq, total_topk, 512),
                    dtype=torch.uint8,
                    device=q.device,
                )
                kv_scales_u8 = torch.empty(
                    (chunk_bsq, total_topk, 8),
                    dtype=torch.uint8,
                    device=q.device,
                )
                kv_rope_bf16 = torch.empty(
                    (chunk_bsq, total_topk, 64),
                    dtype=q.dtype,
                    device=q.device,
                )
                k_bytes_0 = k_bytes
                idx_0 = idx_2d
                ek_bytes_0 = ek_bytes
                eidx_0 = eidx_2d
                tl_0 = tl_1d if tl_1d is not None else idx_0
                etl_0 = etl_1d if etl_1d is not None else idx_0

            kv_rope_u8 = kv_rope_bf16.view(torch.uint8)
            num_head_blocks = triton.cdiv(heads, bh)
            have_sink = attn_sink is not None
            dummy_sink = attn_sink if have_sink else lse
            max_main_tokens = k_cache.shape[0] * k_cache.shape[1]
            max_extra_tokens = (
                extra_k_cache.shape[0] * extra_k_cache.shape[1] if have_extra else 0
            )

            tokens_per_prog = 16
            dequant_rows = 32
            for bsq_start in range(0, total_bsq, chunk_bsq):
                cur_bsq = min(chunk_bsq, total_bsq - bsq_start)
                dn_c = kv_nope_u8[:cur_bsq]
                ds_c = kv_scales_u8[:cur_bsq]
                dr_u8_c = kv_rope_u8[:cur_bsq]
                dr_c = kv_rope_bf16[:cur_bsq]
                kd_c = kv_dense_bf16[:cur_bsq]
                idx_c = idx_0[bsq_start : bsq_start + cur_bsq]
                eidx_c = (
                    eidx_0[bsq_start : bsq_start + cur_bsq] if have_extra else idx_c
                )
                _gather_raw_model1_kernel[(topk // tokens_per_prog, cur_bsq)](
                    k_bytes_0,
                    idx_c,
                    tl_0,
                    dn_c,
                    ds_c,
                    dr_u8_c,
                    k_bytes_0.stride(0),
                    idx_c.stride(0),
                    dn_c.stride(0),
                    ds_c.stride(0),
                    dr_u8_c.stride(0),
                    bsq_start,
                    0,
                    sq,
                    PAGE_SIZE=k_cache.shape[1],
                    NUM_BLOCKS=k_cache.shape[0],
                    HAVE_TOPK_LENGTH=tl_1d is not None,
                    TOKENS_PER_PROG=tokens_per_prog,
                    num_warps=1,
                    num_stages=1,
                )
                if have_extra:
                    _gather_raw_model1_kernel[(extra_topk // tokens_per_prog, cur_bsq)](
                        ek_bytes_0,
                        eidx_c,
                        etl_0,
                        dn_c,
                        ds_c,
                        dr_u8_c,
                        ek_bytes_0.stride(0),
                        eidx_c.stride(0),
                        dn_c.stride(0),
                        ds_c.stride(0),
                        dr_u8_c.stride(0),
                        bsq_start,
                        topk,
                        sq,
                        PAGE_SIZE=extra_k_cache.shape[1],
                        NUM_BLOCKS=extra_k_cache.shape[0],
                        HAVE_TOPK_LENGTH=etl_1d is not None,
                        TOKENS_PER_PROG=tokens_per_prog,
                        num_warps=1,
                        num_stages=1,
                    )
                _dequant_dense_model1_kernel[(total_topk // dequant_rows, cur_bsq)](
                    dn_c,
                    ds_c,
                    dr_c,
                    kd_c,
                    dn_c.stride(0),
                    ds_c.stride(0),
                    dr_c.stride(0),
                    kd_c.stride(0),
                    ROWS=dequant_rows,
                    num_warps=1,
                    num_stages=1,
                )
                _dense_mla_decode_kernel[(num_head_blocks, cur_bsq)](
                    q,
                    kd_c,
                    kd_c,
                    idx_c,
                    eidx_c,
                    dummy_sink,
                    tl_0,
                    etl_0,
                    scale,
                    output,
                    lse,
                    *q.stride()[:3],
                    kd_c.stride(0),
                    0,
                    idx_c.stride(0),
                    eidx_c.stride(0),
                    *output.stride()[:3],
                    *lse.stride()[:2],
                    bsq_start,
                    sq,
                    topk,
                    extra_topk,
                    max_main_tokens,
                    max_extra_tokens,
                    HQ=heads,
                    HAS_ROPE_EXTRA=False,
                    HAVE_ATTN_SINK=have_sink,
                    HAVE_TOPK_LENGTH=tl_1d is not None,
                    HAVE_EXTRA=have_extra,
                    HAVE_EXTRA_TOPK_LENGTH=etl_1d is not None,
                    SINGLE_SQ=(sq == 1),
                    BK=64,
                    BH=bh,
                    num_warps=1,
                    num_stages=1,
                )
        else:
            dual = is_double_die_enabled()
            total_bsq = batch * sq
            topk = indices.shape[-1]
            bytes_per_bsq = topk * (656 + 1024)
            chunk_bsq = max(
                1, min(total_bsq, (128 * 1024 * 1024) // max(1, bytes_per_bsq))
            )

            k_bytes = k_cache.view(torch.uint8)
            idx_2d = indices.contiguous().view(total_bsq, topk)

            # Allocate dense BF16 output split on dim 0 so Stage 1.5 (32-core
            # dequant) writes directly to both dies and Stage 2 borrows locally.
            kv_nope_bf16 = torch.empty(
                (chunk_bsq, topk, 512), dtype=q.dtype, device=q.device
            )
            if dual:
                kv_nope_u8 = torch.ops.lpu.empty_with_format(
                    (chunk_bsq, topk, 512),
                    dtype=torch.uint8,
                    device=q.device,
                    split_dim=None,
                    die_affinity=0,
                )
                kv_scales_f32 = torch.ops.lpu.empty_with_format(
                    (chunk_bsq, topk, 4),
                    dtype=torch.float32,
                    device=q.device,
                    split_dim=None,
                    die_affinity=0,
                )
                kv_rope_bf16 = torch.ops.lpu.empty_with_format(
                    (chunk_bsq, topk, 64),
                    dtype=q.dtype,
                    device=q.device,
                    split_dim=None,
                    die_affinity=0,
                )
                k_bytes_0 = copy_to_die(k_bytes, 0)
                idx_0 = copy_to_die(idx_2d, 0)
            else:
                kv_nope_u8 = torch.empty(
                    (chunk_bsq, topk, 512), dtype=torch.uint8, device=q.device
                )
                kv_scales_f32 = torch.empty(
                    (chunk_bsq, topk, 4), dtype=torch.float32, device=q.device
                )
                kv_rope_bf16 = torch.empty(
                    (chunk_bsq, topk, 64), dtype=q.dtype, device=q.device
                )
                k_bytes_0 = k_bytes
                idx_0 = idx_2d

            kv_scales_u8 = kv_scales_f32.view(torch.uint8)
            kv_rope_u8 = kv_rope_bf16.view(torch.uint8)
            num_head_blocks = triton.cdiv(heads, bh)
            have_sink = attn_sink is not None
            dummy_sink = attn_sink if have_sink else lse
            max_main_tokens = k_cache.shape[0] * k_cache.shape[1]

            tokens_per_prog = 16
            dequant_rows = 32
            for bsq_start in range(0, total_bsq, chunk_bsq):
                cur_bsq = min(chunk_bsq, total_bsq - bsq_start)
                dn_u8_c = kv_nope_u8[:cur_bsq]
                ds_u8_c = kv_scales_u8[:cur_bsq]
                ds_f32_c = kv_scales_f32[:cur_bsq]
                dr_u8_c = kv_rope_u8[:cur_bsq]
                dr_c = kv_rope_bf16[:cur_bsq]
                dn_bf_c = kv_nope_bf16[:cur_bsq]
                idx_c = idx_0[bsq_start : bsq_start + cur_bsq]

                _gather_raw_v32_kernel[(topk // tokens_per_prog, cur_bsq)](
                    k_bytes_0,
                    idx_c,
                    dn_u8_c,
                    ds_u8_c,
                    dr_u8_c,
                    k_bytes_0.stride(0),
                    idx_c.stride(0),
                    dn_u8_c.stride(0),
                    ds_u8_c.stride(0),
                    dr_u8_c.stride(0),
                    PAGE_SIZE=k_cache.shape[1],
                    NUM_BLOCKS=k_cache.shape[0],
                    TOKENS_PER_PROG=tokens_per_prog,
                    num_warps=1,
                    num_stages=1,
                )
                _dequant_dense_v32_kernel[(topk // dequant_rows, cur_bsq)](
                    dn_u8_c,
                    ds_f32_c,
                    dn_bf_c,
                    dn_u8_c.stride(0),
                    ds_f32_c.stride(0),
                    dn_bf_c.stride(0),
                    ROWS=dequant_rows,
                    num_warps=1,
                    num_stages=1,
                )
                _dense_mla_decode_kernel[(num_head_blocks, cur_bsq)](
                    q,
                    dn_bf_c,
                    dr_c,
                    idx_c,
                    idx_c,
                    dummy_sink,
                    idx_c,
                    idx_c,
                    scale,
                    output,
                    lse,
                    *q.stride()[:3],
                    dn_bf_c.stride(0),
                    dr_c.stride(0),
                    idx_c.stride(0),
                    idx_c.stride(0),
                    *output.stride()[:3],
                    *lse.stride()[:2],
                    bsq_start,
                    sq,
                    topk,
                    0,
                    max_main_tokens,
                    0,
                    HQ=heads,
                    HAS_ROPE_EXTRA=True,
                    HAVE_ATTN_SINK=have_sink,
                    HAVE_TOPK_LENGTH=False,
                    HAVE_EXTRA=False,
                    HAVE_EXTRA_TOPK_LENGTH=False,
                    SINGLE_SQ=(sq == 1),
                    BK=64,
                    BH=bh,
                    num_warps=1,
                    num_stages=1,
                )
    return output, lse
