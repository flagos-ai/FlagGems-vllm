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

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

__all__ = ["flash_mla_with_kvcache_w8a8"]

D_CKV = 512
D_ROPE = 64
D_QK = D_CKV + D_ROPE
PAGE_SIZE = 64

BH = 32
BK = 32


@triton.jit
def _dense_mla_fwd_w8a8_kernel(
    Q,
    QR,
    QS,
    KV,
    KR,
    KS,
    BlockTable,
    Lengths,
    Output,
    LSE,
    stride_qb,
    stride_qq,
    stride_qh,
    stride_qrb,
    stride_qrq,
    stride_qrh,
    stride_qsb,
    stride_qsq,
    stride_qsh,
    stride_knp,
    stride_knt,
    stride_krp,
    stride_krt,
    stride_ksp,
    stride_kst,
    stride_bt_b,
    stride_bt_p,
    stride_ob,
    stride_oq,
    stride_oh,
    stride_lb,
    stride_lh,
    stride_lq,
    stride_ls,
    H_Q,
    QLEN,
    MAX_PAGES,
    SM_SCALE,
    CAUSAL: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    b = tl.program_id(0)
    qi = tl.program_id(1)
    hb = tl.program_id(2)
    heads = hb * BH + tl.arange(0, BH)
    mask_h = heads < H_Q
    offs_d = tl.arange(0, 256)
    offs_r = tl.arange(0, 64)
    offs_k = tl.arange(0, BK)

    seqlen = tl.load(Lengths + b * stride_ls)
    if CAUSAL:
        limit = seqlen - QLEN + qi + 1
    else:
        limit = seqlen
    limit = tl.minimum(limit, MAX_PAGES * 64)
    limit = tl.maximum(limit, 0)

    qs = tl.load(
        QS + b * stride_qsb + qi * stride_qsq + heads * stride_qsh,
        mask=mask_h,
        other=0.0,
    )
    mask_hc = tl.broadcast_to(mask_h[:, None], (BH, 256))
    mask_hr = tl.broadcast_to(mask_h[:, None], (BH, 64))
    q_row = b * stride_qb + qi * stride_qq + heads[:, None] * stride_qh
    q0 = tl.load(Q + q_row + offs_d[None, :], mask=mask_hc, other=0)
    q0 = (q0.to(tl.float8e4nv, bitcast=True).to(tl.float32) * qs[:, None]).to(
        tl.bfloat16
    )
    q1 = tl.load(Q + q_row + (256 + offs_d)[None, :], mask=mask_hc, other=0)
    q1 = (q1.to(tl.float8e4nv, bitcast=True).to(tl.float32) * qs[:, None]).to(
        tl.bfloat16
    )
    qr_row = b * stride_qrb + qi * stride_qrq + heads[:, None] * stride_qrh
    qr = tl.load(QR + qr_row + offs_r[None, :], mask=mask_hr, other=0.0)
    qr = (qr.to(tl.float32) * qs[:, None]).to(tl.bfloat16)

    max_log = tl.full([BH], float("-inf"), dtype=tl.float32)
    sum_exp = tl.zeros([BH], dtype=tl.float32)
    acc0 = tl.zeros([BH, 256], dtype=tl.float32)
    acc1 = tl.zeros([BH, 256], dtype=tl.float32)

    for blk in range(0, tl.cdiv(limit, BK)):
        page = blk >> 1
        half = (blk & 1) * BK
        phys = tl.load(BlockTable + b * stride_bt_b + page * stride_bt_p)
        positions = blk * BK + offs_k
        valid = positions < limit
        valid_k = tl.broadcast_to(valid[None, :], (256, BK))
        valid_r = tl.broadcast_to(valid[None, :], (64, BK))
        krow = phys * stride_knp + (half + offs_k) * stride_knt
        ks = tl.load(
            KS + phys * stride_ksp + (half + offs_k) * stride_kst,
            mask=valid,
            other=0.0,
        )
        k0 = tl.load(KV + krow[None, :] + offs_d[:, None], mask=valid_k, other=0)
        k0 = (k0.to(tl.float8e4nv, bitcast=True).to(tl.float32) * ks[None, :]).to(
            tl.bfloat16
        )
        k1 = tl.load(
            KV + krow[None, :] + (256 + offs_d)[:, None], mask=valid_k, other=0
        )
        k1 = (k1.to(tl.float8e4nv, bitcast=True).to(tl.float32) * ks[None, :]).to(
            tl.bfloat16
        )
        kr_row = phys * stride_krp + (half + offs_k) * stride_krt
        kr = tl.load(KR + kr_row[None, :] + offs_r[:, None], mask=valid_r, other=0.0)
        kr = (kr.to(tl.float32) * ks[None, :]).to(tl.bfloat16)

        # GCU dot operands derived from ALU casts need a warp sync around each dot.
        tl.debug_barrier()
        qk = tl.dot(q0, k0, out_dtype=tl.float32)
        tl.debug_barrier()
        qk = tl.dot(q1, k1, qk, out_dtype=tl.float32)
        tl.debug_barrier()
        qk = tl.dot(qr, kr, qk, out_dtype=tl.float32)
        tl.debug_barrier()
        scores = qk * SM_SCALE
        valid_score = tl.broadcast_to(valid[None, :], (BH, BK))
        scores = tl.where(valid_score, scores, float("-inf"))

        block_max = tl.max(scores, axis=1)
        next_max = tl.maximum(max_log, block_max)
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        alpha = tl.exp(max_log - safe_max)
        probabilities = tl.exp(scores - safe_max[:, None])
        probabilities = tl.where(valid_score, probabilities, 0.0)
        sum_exp = sum_exp * alpha + tl.sum(probabilities, axis=1)
        weighted = probabilities.to(tl.bfloat16)
        tl.debug_barrier()
        acc0 = tl.dot(weighted, k0.trans(), acc0 * alpha[:, None], out_dtype=tl.float32)
        tl.debug_barrier()
        acc1 = tl.dot(weighted, k1.trans(), acc1 * alpha[:, None], out_dtype=tl.float32)
        tl.debug_barrier()
        max_log = next_max

    valid_row = max_log != float("-inf")
    safe_sum = tl.where(sum_exp > 0.0, sum_exp, 1.0)
    logsum = tl.where(valid_row, max_log + tl.log(safe_sum), float("-inf"))
    inv = tl.where(valid_row & (sum_exp > 0.0), 1.0 / safe_sum, 0.0)
    out_base = Output + b * stride_ob + qi * stride_oq + heads[:, None] * stride_oh
    tl.store(
        out_base + offs_d[None, :],
        (acc0 * inv[:, None]).to(tl.bfloat16),
        mask=mask_hc,
    )
    tl.store(
        out_base + (256 + offs_d)[None, :],
        (acc1 * inv[:, None]).to(tl.bfloat16),
        mask=mask_hc,
    )
    tl.store(
        LSE + b * stride_lb + heads * stride_lh + qi * stride_lq,
        logsum,
        mask=mask_h,
    )


def flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata=None,
    num_splits: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if q_nope.dtype != torch.float8_e4m3fn or k_cache_lora.dtype != torch.float8_e4m3fn:
        raise TypeError("NoPE tensors must be float8_e4m3fn")
    if q_rope.dtype != torch.bfloat16 or k_cache_rope.dtype != torch.bfloat16:
        raise TypeError("RoPE tensors must be bfloat16")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise TypeError("scales must be float32")
    if cache_seqlens.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise TypeError("lengths and block table must be int32")
    if q_nope.ndim != 4 or q_nope.shape[1] not in (1, 2) or q_nope.shape[-1] != D_CKV:
        raise NotImplementedError("requires Q [batch, 1 or 2, heads, 512]")
    batch, queries, heads, _ = q_nope.shape
    if head_dim_v != D_CKV:
        raise NotImplementedError("requires head_dim_v=512")
    if k_cache_lora.ndim not in (3, 4):
        raise NotImplementedError(
            "requires 64-token KV pages with 512 content dimensions"
        )
    if k_cache_lora.ndim == 4 and k_cache_lora.shape[2] != 1:
        raise NotImplementedError("requires one KV head")
    if k_cache_lora.shape[1] != PAGE_SIZE or k_cache_lora.shape[-1] != D_CKV:
        raise NotImplementedError(
            "requires 64-token KV pages with 512 content dimensions"
        )
    if tuple(q_rope.shape) != (batch, queries, heads, D_ROPE):
        raise ValueError("q_rope shape must match the query layout")
    if tuple(q_scale.shape) != (batch, queries, heads, 1):
        raise ValueError("q_scale shape must be [batch, queries, heads, 1]")
    cache_prefix = tuple(k_cache_lora.shape[:-1])
    if tuple(k_cache_rope.shape) != cache_prefix + (D_ROPE,):
        raise ValueError("k_cache_rope shape must match the KV cache layout")
    if tuple(k_scale.shape) != cache_prefix + (1,):
        raise ValueError("k_scale shape must match the KV cache layout")
    if block_table.ndim != 2 or block_table.shape[0] != batch:
        raise ValueError("block table must be [batch, pages]")
    if tuple(cache_seqlens.shape) != (batch,):
        raise ValueError("cache_seqlens must be [batch]")
    for tensor in (
        q_rope,
        q_scale,
        k_cache_lora,
        k_cache_rope,
        k_scale,
        block_table,
        cache_seqlens,
    ):
        if tensor.device != q_nope.device:
            raise ValueError("all inputs must share the query device")
    for tensor in (q_nope, q_rope, k_cache_lora, k_cache_rope):
        if tensor.stride(-1) != 1:
            raise ValueError("NoPE and RoPE must be contiguous in the last dimension")

    if out is None:
        out = torch.empty(
            (batch, queries, heads, head_dim_v),
            dtype=q_rope.dtype,
            device=q_nope.device,
        )
    else:
        if tuple(out.shape) != (batch, queries, heads, head_dim_v):
            raise ValueError("out shape does not match the query layout")
        if out.dtype != q_rope.dtype or out.device != q_nope.device:
            raise ValueError("out dtype or device mismatch")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
    if lse is None:
        lse = torch.empty(
            (batch, heads, queries), dtype=torch.float32, device=q_nope.device
        )
    else:
        if tuple(lse.shape) != (batch, heads, queries):
            raise ValueError("lse shape must be [batch, heads, queries]")
        if lse.dtype != torch.float32 or lse.device != q_nope.device:
            raise ValueError("lse dtype or device mismatch")
        if not lse.is_contiguous():
            raise ValueError("lse must be contiguous")

    if batch == 0 or heads == 0:
        return out, lse

    scale = D_QK**-0.5 if softmax_scale is None else float(softmax_scale)
    max_pages = block_table.shape[1]
    grid = (batch, queries, (heads + BH - 1) // BH)
    _dense_mla_fwd_w8a8_kernel[grid](
        q_nope.view(torch.uint8),
        q_rope,
        q_scale,
        k_cache_lora.view(torch.uint8),
        k_cache_rope,
        k_scale,
        block_table,
        cache_seqlens,
        out,
        lse,
        q_nope.stride(0),
        q_nope.stride(1),
        q_nope.stride(2),
        q_rope.stride(0),
        q_rope.stride(1),
        q_rope.stride(2),
        q_scale.stride(0),
        q_scale.stride(1),
        q_scale.stride(2),
        k_cache_lora.stride(0),
        k_cache_lora.stride(1),
        k_cache_rope.stride(0),
        k_cache_rope.stride(1),
        k_scale.stride(0),
        k_scale.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        cache_seqlens.stride(0),
        heads,
        queries,
        max_pages,
        scale,
        CAUSAL=bool(causal),
        BH=BH,
        BK=BK,
    )
    return out, lse
