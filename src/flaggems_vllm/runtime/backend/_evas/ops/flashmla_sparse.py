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

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import (
    copy_to_die,
    is_double_die_enabled,
)
from flag_gems.runtime.backend._evas.utils.readonly_data import prepare_shared_readonly

logger = logging.getLogger(__name__)


@triton.jit
def _gather_sparse_kv_rows_kernel(
    kv_ptr,
    indices_ptr,
    topk_length_ptr,
    kv_nope_ptr,
    kv_rope_ptr,
    stride_kvn,
    stride_tm,
    stride_dn_sq,
    stride_dr_sq,
    SKV,
    TOPK,
    DQK: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    """Gather selected KV rows via scalar index + pure 1D visa.line_copy DMA."""
    t_base = tl.program_id(0) * TOKENS_PER_PROG
    i_sq = tl.program_id(1)

    if HAVE_TOPK_LENGTH:
        topk_len = tl.load(topk_length_ptr + i_sq)
    else:
        topk_len = TOPK

    offs_512 = tl.arange(0, 512)
    zero_512 = tl.zeros((512,), dtype=tl.bfloat16)
    if DQK == 576:
        offs_64 = tl.arange(0, 64)
        zero_64 = tl.zeros((64,), dtype=tl.bfloat16)

    idx_row = indices_ptr + i_sq * stride_tm
    dn_row = kv_nope_ptr + i_sq.to(tl.int64) * stride_dn_sq
    if DQK == 576:
        dr_row = kv_rope_ptr + i_sq.to(tl.int64) * stride_dr_sq

    for k in range(TOKENS_PER_PROG):
        t = t_base + k
        if t < TOPK:
            kv_id = tl.load(idx_row + t)
            # Avoid bitwise '&' chains that trigger clang -Wbitwise-conditional-parentheses.
            is_valid = (t < topk_len).to(tl.int32) + (kv_id >= 0).to(tl.int32) + (
                kv_id < SKV
            ).to(tl.int32) == 3
            dst_nope_base = dn_row + t.to(tl.int64) * 512
            if is_valid:
                src_base = kv_ptr + kv_id.to(tl.int64) * stride_kvn
                nope_vals = tl.load(src_base + offs_512)
                tl.store(dst_nope_base + offs_512, nope_vals)
                if DQK == 576:
                    rope_vals = tl.load(src_base + 512 + offs_64)
                    tl.store(dr_row + t.to(tl.int64) * 64 + offs_64, rope_vals)
            else:
                tl.store(dst_nope_base + offs_512, zero_512)
                if DQK == 576:
                    tl.store(dr_row + t.to(tl.int64) * 64 + offs_64, zero_64)


@triton.jit
def _dense_mla_sparse_fwd_kernel(
    q,
    kv_nope,
    kv_rope,
    indices,
    attn_sink,
    topk_length,
    sm_scale: tl.constexpr,
    output,
    max_logits,
    lse,
    stride_qh,
    stride_qm,
    stride_dn_sq,
    stride_dr_sq,
    stride_tm,
    stride_oh,
    stride_om,
    stride_mm,
    stride_lm,
    SKV,
    TOPK,
    HQ: tl.constexpr,
    DQK: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
    TOPK_DIVISIBLE: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
):
    """Dense 2D-DMA sparse MLA forward over pre-gathered KV (GATHER_MD = 0)."""
    i_gbh = tl.program_id(0)
    i_sq = tl.program_id(1)
    gbh_base = i_gbh * BH
    DP: tl.constexpr = 512
    BDP: tl.constexpr = 256

    q_base = q + i_sq * stride_qm + gbh_base * stride_qh
    kv_nope_base = kv_nope + i_sq * stride_dn_sq
    if DQK == 576:
        kv_rope_base = kv_rope + i_sq * stride_dr_sq
    t_base = indices + i_sq * stride_tm
    o_base = output + i_sq * stride_om + gbh_base * stride_oh
    max_log_base = max_logits + i_sq * stride_mm + gbh_base
    l_base = lse + i_sq * stride_lm + gbh_base

    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, BDP)
    if DQK == 576:
        offs_td = tl.arange(0, 64)
    offs_t = tl.arange(0, BK)

    q_ptr = q_base + offs_h[:, None] * stride_qh + offs_d[None, :]
    q_blk0 = tl.load(q_ptr, eviction_policy="evict_first")
    q_blk1 = tl.load(q_ptr + BDP, eviction_policy="evict_first")
    if DQK == 576:
        tq_ptr = q_base + DP + offs_h[:, None] * stride_qh + offs_td[None, :]
        tq_blk = tl.load(tq_ptr, eviction_policy="evict_first")

    max_log = tl.full([BH], float("-inf"), dtype=tl.float32)
    sum_exp = tl.full([BH], 0.0, dtype=tl.float32)
    acc0 = tl.zeros([BH, BDP], dtype=tl.float32)
    acc1 = tl.zeros([BH, BDP], dtype=tl.float32)

    if HAVE_TOPK_LENGTH:
        topk_len = tl.load(topk_length + i_sq)

    for ck in range(0, TOPK, BK):
        t_offs = ck + offs_t
        if TOPK_DIVISIBLE:
            kv_ids = tl.load(t_base + t_offs)
            if HAVE_TOPK_LENGTH:
                mask_ids = (t_offs < topk_len) & (kv_ids >= 0) & (kv_ids < SKV)
            else:
                mask_ids = (kv_ids >= 0) & (kv_ids < SKV)

            # Static-shape, static-stride affine 2D DMA loads.
            kv_ptr0 = kv_nope_base + t_offs[:, None] * DP + offs_d[None, :]
            kv_blk0 = tl.load(kv_ptr0)
            kv_blk1 = tl.load(kv_ptr0 + BDP)
            qk = tl.dot(q_blk0, tl.trans(kv_blk0), out_dtype=tl.float32)
            qk = tl.dot(q_blk1, tl.trans(kv_blk1), qk, out_dtype=tl.float32)
            if DQK == 576:
                tkv_ptr = kv_rope_base + t_offs[:, None] * 64 + offs_td[None, :]
                tkv_blk = tl.load(tkv_ptr)
                qk = tl.dot(tq_blk, tl.trans(tkv_blk), qk, out_dtype=tl.float32)
        else:
            t_in_bounds = t_offs < TOPK
            kv_ids = tl.load(t_base + t_offs, mask=t_in_bounds, other=-1)
            if HAVE_TOPK_LENGTH:
                mask_ids = (
                    t_in_bounds & (t_offs < topk_len) & (kv_ids >= 0) & (kv_ids < SKV)
                )
            else:
                mask_ids = t_in_bounds & (kv_ids >= 0) & (kv_ids < SKV)

            kv_ptr0 = kv_nope_base + t_offs[:, None] * DP + offs_d[None, :]
            kv_blk0 = tl.load(kv_ptr0, mask=t_in_bounds[:, None], other=0.0)
            kv_blk1 = tl.load(kv_ptr0 + BDP, mask=t_in_bounds[:, None], other=0.0)
            qk = tl.dot(q_blk0, tl.trans(kv_blk0), out_dtype=tl.float32)
            qk = tl.dot(q_blk1, tl.trans(kv_blk1), qk, out_dtype=tl.float32)
            if DQK == 576:
                tkv_ptr = kv_rope_base + t_offs[:, None] * 64 + offs_td[None, :]
                tkv_blk = tl.load(tkv_ptr, mask=t_in_bounds[:, None], other=0.0)
                qk = tl.dot(tq_blk, tl.trans(tkv_blk), qk, out_dtype=tl.float32)
        qk *= sm_scale

        qk = tl.where(mask_ids[None, :], qk, float("-inf"))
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
    max_log = tl.where(valid_mask, max_log, float("-inf"))
    tl.store(max_log_base + offs_h, max_log)

    orig_lse = max_log + tl.math.log(sum_exp)
    lse_out = tl.where(valid_mask, orig_lse, float("inf"))
    tl.store(l_base + offs_h, lse_out)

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


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse attention prefill kernel for EVAS."""

    logger.debug("GEMS_EVAS FLASH_MLA_SPARSE_FWD")
    if not q.is_contiguous():
        q = q.contiguous()
    if not kv.is_contiguous():
        kv = kv.contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()

    assert (
        q.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
    )
    SQ, HQ, DQK = q.shape
    SKV, HKV, _ = kv.shape

    assert d_v == 512, "Unsupported d_v"
    DV = d_v
    assert kv.shape[-1] == DQK
    _, _, TOPK = indices.shape
    assert indices.shape == (SQ, HKV, TOPK)
    if attn_sink is not None:
        attn_sink = prepare_shared_readonly(attn_sink, name="attn_sink")
        if not attn_sink.is_contiguous():
            attn_sink = attn_sink.contiguous()
        assert attn_sink.dtype == torch.float32
        assert attn_sink.shape == (HQ,), "attn_sink error shape"
    if topk_length is not None:
        if not topk_length.is_contiguous():
            topk_length = topk_length.contiguous()
        assert topk_length.dtype == torch.int32
        assert topk_length.shape == (SQ,), "topk_length error shape"

    assert HKV == 1, "h_kv is expected to be 1"
    assert HQ == 64 or HQ == 128, "Unsupported h_q"
    assert DQK == 576 or DQK == 512, "Unsupported d_qk"

    output = torch.empty((SQ, HQ, DV), dtype=q.dtype, device=q.device)
    max_logits = torch.empty((SQ, HQ), dtype=torch.float32, device=q.device)
    lse = torch.empty((SQ, HQ), dtype=torch.float32, device=q.device)
    if SQ == 0 or TOPK == 0:
        if SQ > 0:
            output.zero_()
            max_logits.fill_(float("-inf"))
            lse.fill_(float("inf"))
        return output, max_logits, lse

    dual = is_double_die_enabled()
    # Cap pre-gathered dense KV workspace at <= 128 MiB by chunking along SQ.
    bytes_per_sq = TOPK * DQK * 2
    max_ws_bytes = 128 * 1024 * 1024
    chunk_sq = max(1, min(SQ, max_ws_bytes // max(1, bytes_per_sq)))

    # Keep gathered buffers and small index/length metadata on Die 0 so Stage 1
    # (shared_auto gather) incurs zero staging or write-back of dense KV.
    if dual:
        kv_nope = torch.ops.lpu.empty_with_format(
            (chunk_sq, TOPK, DV),
            dtype=q.dtype,
            device=q.device,
            split_dim=None,
            die_affinity=0,
        )
        kv_rope = (
            torch.ops.lpu.empty_with_format(
                (chunk_sq, TOPK, 64),
                dtype=q.dtype,
                device=q.device,
                split_dim=None,
                die_affinity=0,
            )
            if DQK == 576
            else kv_nope
        )
        kv_for_gather = copy_to_die(kv, 0)
        indices_0 = copy_to_die(indices, 0)
        topk_len_0 = copy_to_die(topk_length, 0) if topk_length is not None else None
    else:
        kv_nope = torch.empty((chunk_sq, TOPK, DV), dtype=q.dtype, device=q.device)
        kv_rope = (
            torch.empty((chunk_sq, TOPK, 64), dtype=q.dtype, device=q.device)
            if DQK == 576
            else kv_nope
        )
        kv_for_gather = kv
        indices_0 = indices
        topk_len_0 = topk_length

    bh = 64
    num_head_blocks = triton.cdiv(HQ, bh)
    have_sink = attn_sink is not None
    have_tl = topk_len_0 is not None
    dummy_tl = topk_len_0 if have_tl else indices_0
    dummy_sink = attn_sink if have_sink else max_logits

    for sq_start in range(0, SQ, chunk_sq):
        cur_sq = min(chunk_sq, SQ - sq_start)
        if cur_sq == SQ:
            q_c = q
            idx_c = indices_0
            tl_c = dummy_tl
            out_c = output
            ml_c = max_logits
            lse_c = lse
        else:
            sq_end = sq_start + cur_sq
            q_c = q[sq_start:sq_end]
            idx_c = indices_0[sq_start:sq_end]
            tl_c = topk_len_0[sq_start:sq_end] if have_tl else dummy_tl
            out_c = output[sq_start:sq_end]
            ml_c = max_logits[sq_start:sq_end]
            lse_c = lse[sq_start:sq_end]
        dn_c = kv_nope[:cur_sq]
        dr_c = kv_rope[:cur_sq] if DQK == 576 else dn_c

        tokens_per_prog = 16
        _gather_sparse_kv_rows_kernel[(triton.cdiv(TOPK, tokens_per_prog), cur_sq)](
            kv_for_gather,
            idx_c,
            tl_c,
            dn_c,
            dr_c,
            kv_for_gather.stride(0),
            idx_c.stride(0),
            dn_c.stride(0),
            dr_c.stride(0),
            SKV,
            TOPK,
            DQK=DQK,
            HAVE_TOPK_LENGTH=have_tl,
            TOKENS_PER_PROG=tokens_per_prog,
            num_warps=1,
            num_stages=1,
        )

        _dense_mla_sparse_fwd_kernel[(num_head_blocks, cur_sq)](
            q_c,
            dn_c,
            dr_c,
            idx_c,
            dummy_sink,
            tl_c,
            sm_scale,
            out_c,
            ml_c,
            lse_c,
            q_c.stride(1),
            q_c.stride(0),
            dn_c.stride(0),
            dr_c.stride(0),
            idx_c.stride(0),
            out_c.stride(1),
            out_c.stride(0),
            ml_c.stride(0),
            lse_c.stride(0),
            SKV,
            TOPK,
            HQ=HQ,
            DQK=DQK,
            HAVE_ATTN_SINK=have_sink,
            HAVE_TOPK_LENGTH=have_tl,
            TOPK_DIVISIBLE=(TOPK % 64 == 0),
            BK=64,
            BH=bh,
            num_warps=1,
            num_stages=1,
        )

    return output, max_logits, lse
