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

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Triton kernel: sparse attention with attention-sink
# grid = (m, b)  — one program per (seq_pos, batch), handles ALL heads
# Aligned with tilelang version: uses tl.dot (GEMM) instead of vector dot
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["scale", "topk", "H_ACTUAL"])
def sparse_attn_triton_kernel(
    Q,  # (b, m, h, d)  bf16
    KV,  # (b, n, d)     bf16
    O,  # (b, m, h, d)  bf16
    attn_sink,  # (h,)          fp32
    topk_idxs,  # (b, m, topk)  int32
    partial_o,
    partial_ml,
    stride_qb,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kvb,
    stride_kvn,
    stride_kvd,
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    stride_idxb,
    stride_idxm,
    stride_idxk,
    scale,
    topk,
    H_ACTUAL,
    M_LEN,
    ROWS_PER_SPLIT,
    BLOCK: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    COMBINE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)
    h_mask = offs_h < H_ACTUAL

    if COMBINE:
        row = pid_b * M_LEN + pid_m
        m_all = tl.full([H], float("-inf"), dtype=tl.float32)
        l_all = tl.zeros([H], dtype=tl.float32)
        o_all = tl.zeros([H, D], dtype=tl.float32)
        for s in tl.static_range(NUM_SPLITS):
            base = s * ROWS_PER_SPLIT + row
            m_s = tl.load(
                partial_ml + base * (2 * H_ACTUAL) + offs_h,
                mask=h_mask,
                other=0.0,
            )
            l_s = tl.load(
                partial_ml + base * (2 * H_ACTUAL) + H_ACTUAL + offs_h,
                mask=h_mask,
                other=0.0,
            )
            o_s = tl.load(
                partial_o
                + base * (H_ACTUAL * D)
                + offs_h[:, None] * D
                + offs_d[None, :],
                mask=h_mask[:, None],
                other=0.0,
            )
            new_max = tl.maximum(m_all, m_s)
            corr_all = tl.exp(m_all - new_max)
            corr_s = tl.exp(m_s - new_max)
            o_all = o_all * corr_all[:, None] + o_s * corr_s[:, None]
            l_all = l_all * corr_all + l_s * corr_s
            m_all = new_max
        sink_vals = tl.load(attn_sink + offs_h, mask=h_mask, other=0.0)
        l_all = l_all + tl.exp(sink_vals - m_all)
        o_all = o_all / l_all[:, None]
        o_base = O + pid_b * stride_ob + pid_m * stride_om
        o_ptrs = o_base + offs_h[:, None] * stride_oh + offs_d[None, :] * stride_od
        tl.store(o_ptrs, o_all.to(tl.bfloat16), mask=h_mask[:, None])
        return

    # ---- load Q matrix: (H, D) - all heads at once ----
    q_base = Q + pid_b * stride_qb + pid_m * stride_qm
    q_ptrs = q_base + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_block = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)  # (H, D) bf16

    # ---- base pointers ----
    kv_base = KV + pid_b * stride_kvb
    idx_base = topk_idxs + pid_b * stride_idxb + pid_m * stride_idxm

    # ---- online softmax state ----
    acc_o = tl.zeros([H, D], dtype=tl.float32)
    scores_max = tl.full([H], float("-inf"), dtype=tl.float32)
    sum_exp = tl.zeros([H], dtype=tl.float32)

    num_blocks = (topk + BLOCK - 1) // BLOCK
    offs_blk = tl.arange(0, BLOCK)

    for t in range(pid_s, num_blocks, NUM_SPLITS):
        # -- gather indices --
        raw_offs = t * BLOCK + offs_blk  # (BLOCK,)
        idx_mask = raw_offs < topk
        idxs = tl.load(
            idx_base + raw_offs * stride_idxk, mask=idx_mask, other=-1
        )  # (BLOCK,)
        valid_mask = idxs != -1  # (BLOCK,)

        # -- gather KV block: (BLOCK, D) --
        idxs_safe = tl.where(valid_mask, idxs, 0)
        kv_ptrs = (
            kv_base + idxs_safe[:, None] * stride_kvn + offs_d[None, :] * stride_kvd
        )
        kv_block = tl.load(kv_ptrs)  # (BLOCK, D) bf16

        # -- scores: Q @ KV^T -> (H, BLOCK) via GEMM --
        acc_s = tl.dot(q_block, tl.trans(kv_block))  # (H, D) @ (D, BLOCK) = (H, BLOCK)
        acc_s = acc_s * scale
        # mask invalid positions to -inf (apply on 2D tensor to avoid layout mismatch)
        acc_s = tl.where(valid_mask[None, :], acc_s, float("-inf"))

        # -- online softmax update --
        scores_max_prev = scores_max
        block_max = tl.max(acc_s, axis=1)  # (H,)
        scores_max = tl.maximum(scores_max, block_max)

        correction = tl.exp(scores_max_prev - scores_max)  # (H,)
        p = tl.exp(acc_s - scores_max[:, None])  # (H, BLOCK)

        # -- accumulate output: acc_o = acc_o * correction + P @ KV --
        acc_o = tl.dot(
            p.to(tl.bfloat16), kv_block, acc_o * correction[:, None]
        )  # (H, BLOCK) @ (BLOCK, D) = (H, D)

        scores_sum = tl.sum(p, axis=1)  # (H,)
        sum_exp = sum_exp * correction + scores_sum

    if NUM_SPLITS == 1:
        # ---- incorporate attn_sink ----
        sink_vals = tl.load(attn_sink + offs_h, mask=h_mask, other=0.0)  # (H,)
        sum_exp = sum_exp + tl.exp(sink_vals - scores_max)

        # ---- normalize ----
        acc_o = acc_o / sum_exp[:, None]

        # ---- store output: (H, D) ----
        o_base = O + pid_b * stride_ob + pid_m * stride_om
        o_ptrs = o_base + offs_h[:, None] * stride_oh + offs_d[None, :] * stride_od
        tl.store(o_ptrs, acc_o.to(tl.bfloat16), mask=h_mask[:, None])
    else:
        row = pid_s * ROWS_PER_SPLIT + pid_b * M_LEN + pid_m
        tl.store(
            partial_o + row * (H_ACTUAL * D) + offs_h[:, None] * D + offs_d[None, :],
            acc_o,
            mask=h_mask[:, None],
        )
        tl.store(partial_ml + row * (2 * H_ACTUAL) + offs_h, scores_max, mask=h_mask)
        tl.store(
            partial_ml + row * (2 * H_ACTUAL) + H_ACTUAL + offs_h,
            sum_exp,
            mask=h_mask,
        )


# ---------------------------------------------------------------------------
# Python wrapper
# ---------------------------------------------------------------------------
def sparse_attn_triton(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    b, m, h, d = q.shape
    topk = topk_idxs.shape[-1]
    o = torch.empty_like(q)
    BLOCK = 128
    h_padded = max(16, triton.next_power_of_2(h))
    rows = m * b
    num_blocks = (topk + BLOCK - 1) // BLOCK
    if rows <= 16 and num_blocks >= 4:
        splits = 4
    elif rows < 48 and num_blocks >= 2:
        splits = 2
    else:
        splits = 1
    if splits > 1:
        partial_o = torch.empty(
            (splits * rows, h, d), dtype=torch.float32, device=q.device
        )
        partial_ml = torch.empty(
            (splits * rows, 2, h), dtype=torch.float32, device=q.device
        )
    else:
        partial_o = o
        partial_ml = o

    def _launch(grid, combine):
        sparse_attn_triton_kernel[grid](
            q,
            kv,
            o,
            attn_sink,
            topk_idxs,
            partial_o,
            partial_ml,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            kv.stride(0),
            kv.stride(1),
            kv.stride(2),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            topk_idxs.stride(0),
            topk_idxs.stride(1),
            topk_idxs.stride(2),
            softmax_scale,
            topk,
            h,
            m,
            rows,
            BLOCK=BLOCK,
            D=d,
            H=h_padded,
            NUM_SPLITS=splits,
            COMBINE=combine,
            num_warps=1,
        )

    if splits > 1:
        _launch((m, b, splits), False)
        _launch((m, b), True)
    else:
        _launch((m, b), False)
    return o
