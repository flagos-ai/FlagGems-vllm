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

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _sparse_mla_empty_kernel(
    Output,
    LSE,
    ROWS,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Output + offsets, 0.0, offsets < ROWS * D)
    tl.store(LSE + offsets, float("inf"), offsets < ROWS)


@triton.jit
def _sparse_mla_fwd_w8a8_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Indices,
    Length,
    Sink,
    Output,
    LSE,
    stride_qb,
    stride_qh,
    stride_qrb,
    stride_qrh,
    stride_kvp,
    stride_kvt,
    stride_krp,
    stride_krt,
    stride_qsb,
    stride_qsh,
    stride_ksp,
    stride_kst,
    stride_ib,
    stride_ik,
    stride_ob,
    stride_oh,
    stride_lb,
    N,
    TOPK,
    SM_SCALE,
    TOTAL,
    HAS_ROPE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_LENGTH: tl.constexpr,
    HEAD_BLOCKS: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    start = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_d = tl.arange(0, 256)
    offs_k = tl.arange(0, BK)
    trips = (TOTAL - start + num_progs - 1) // num_progs
    for trip in range(trips):
        task = start + trip * num_progs
        batch = task // HEAD_BLOCKS
        head_block = task % HEAD_BLOCKS
        heads = head_block * BH + tl.arange(0, BH)

        q_base = Q + batch * stride_qb + heads[:, None] * stride_qh + offs_d[None, :]
        q_raw0 = (
            tl.load(q_base)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
            .to(tl.bfloat16)
        )
        q_raw1 = (
            tl.load(q_base + 256)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
            .to(tl.bfloat16)
        )
        q_scale = tl.load(QS + batch * stride_qsb + heads * stride_qsh) * SM_SCALE
        if HAS_ROPE:
            offs_r = tl.arange(0, 64)
            qr = tl.load(
                QR + batch * stride_qrb + heads[:, None] * stride_qrh + offs_r[None, :]
            )

        if HAS_LENGTH:
            length = tl.load(Length + batch)
            length = tl.minimum(tl.maximum(length, 0), TOPK)
        else:
            length = TOPK

        max_log = tl.full([BH], float("-inf"), dtype=tl.float32)
        sum_exp = tl.zeros([BH], dtype=tl.float32)
        acc0 = tl.zeros([BH, 256], dtype=tl.float32)
        acc1 = tl.zeros([BH, 256], dtype=tl.float32)

        for block in range(tl.cdiv(length, BK)):
            positions = block * BK + offs_k
            in_range = positions < length
            ids = tl.load(
                Indices + batch * stride_ib + positions * stride_ik, in_range, other=-1
            )
            valid = in_range & (ids >= 0) & (ids < N)
            ids_safe = tl.where(valid, ids, 0)
            pages = ids_safe // 64
            slots = ids_safe % 64
            kv_ptrs = KV + pages[None, :] * stride_kvp + slots[None, :] * stride_kvt
            k0 = (
                tl.load(kv_ptrs + offs_d[:, None])
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float32)
                .to(tl.bfloat16)
            )
            k1 = (
                tl.load(kv_ptrs + (256 + offs_d)[:, None])
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float32)
                .to(tl.bfloat16)
            )
            if HAS_ROPE:
                kr = tl.load(
                    KR
                    + pages[None, :] * stride_krp
                    + slots[None, :] * stride_krt
                    + offs_r[:, None]
                )
            ks = tl.load(
                KS + pages * stride_ksp + slots * stride_kst, mask=valid, other=0.0
            )

            qk = tl.dot(q_raw0, k0, out_dtype=tl.float32)
            qk = tl.dot(q_raw1, k1, qk, out_dtype=tl.float32)
            if HAS_ROPE:
                qk = tl.dot(qr, kr, qk, out_dtype=tl.float32)
            scores = qk * q_scale[:, None] * ks[None, :]
            scores = tl.where(valid[None, :], scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            next_max = tl.maximum(max_log, block_max)
            safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
            alpha = tl.exp(max_log - safe_max)
            probabilities = tl.exp(scores - safe_max[:, None])
            sum_exp = sum_exp * alpha + tl.sum(probabilities, axis=1)
            weighted = (probabilities * ks[None, :]).to(tl.bfloat16)
            acc0 = tl.dot(
                weighted, k0.trans(), acc0 * alpha[:, None], out_dtype=tl.float32
            )
            acc1 = tl.dot(
                weighted, k1.trans(), acc1 * alpha[:, None], out_dtype=tl.float32
            )
            max_log = next_max

        valid_row = max_log != float("-inf")
        safe_sum = tl.where(sum_exp > 0.0, sum_exp, 1.0)
        logsum = tl.where(valid_row, max_log + tl.log(safe_sum), float("inf"))
        inverse = tl.where(valid_row, 1.0 / safe_sum, 0.0)
        if HAS_SINK:
            sink = tl.load(Sink + heads)
            inverse = inverse * tl.where(
                sink == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink - logsum))
            )
        out_base = (
            Output + batch * stride_ob + heads[:, None] * stride_oh + offs_d[None, :]
        )
        tl.store(out_base, (acc0 * inverse[:, None]).to(tl.bfloat16))
        tl.store(out_base + 256, (acc1 * inverse[:, None]).to(tl.bfloat16))
        tl.store(LSE + batch * stride_lb + heads, logsum)


def flash_mla_sparse_fwd_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: Optional[float] = None,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sparse FP8 MLA decode on GCU with the per-token cache format."""
    logger.debug("GEMS_ENFLAME FLASH_MLA_SPARSE_FWD_W8A8")
    if q_nope.dtype != torch.float8_e4m3fn or k_cache_lora.dtype != torch.float8_e4m3fn:
        raise TypeError("NoPE tensors must have dtype float8_e4m3fn")
    if q_rope.dtype != torch.bfloat16 or k_cache_rope.dtype != torch.bfloat16:
        raise TypeError("RoPE tensors must have dtype bfloat16")
    if q_nope.ndim != 4 or k_cache_lora.ndim != 3 or indices.ndim != 3:
        raise ValueError("q_nope, cache and indices must have ranks 4, 3 and 3")
    batch, query_length, heads, dim = q_nope.shape
    pages = k_cache_lora.shape[0]
    topk = indices.shape[-1]
    if query_length != 1 or heads not in (64, 128) or dim != 512:
        raise NotImplementedError(
            "Requires one query, 64/128 heads and 512 NoPE dimensions"
        )
    if (
        q_rope.ndim != 4
        or q_rope.shape[:3] != (batch, 1, heads)
        or q_rope.shape[-1] not in (0, 64)
    ):
        raise ValueError("q_rope must have shape [batch, 1, heads, 0 or 64]")
    rope_dim = q_rope.shape[-1]
    has_rope = rope_dim != 0
    if k_cache_lora.shape != (pages, 64, 512) or k_cache_rope.shape != (
        pages,
        64,
        rope_dim,
    ):
        raise ValueError(
            "Caches require page size 64 and the matching query RoPE dimension"
        )
    if indices.shape != (batch, 1, topk) or indices.dtype != torch.int32:
        raise ValueError("indices must be int32 [batch, 1, topk]")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise TypeError("q_scale and k_scale must have dtype float32")
    if q_scale.shape != (batch, 1, heads, 1) or k_scale.shape != (pages, 64, 1):
        raise ValueError("Scale shapes must be [batch, 1, heads, 1] and [pages, 64, 1]")
    for tensor in (q_nope, q_rope, k_cache_lora, k_cache_rope):
        if tensor.stride(-1) != 1:
            raise ValueError("NoPE and RoPE must be contiguous in the last dimension")
    for tensor in (
        q_rope,
        k_cache_lora,
        k_cache_rope,
        indices,
        q_scale,
        k_scale,
        attn_sink,
        topk_length,
    ):
        if tensor is not None and tensor.device != q_nope.device:
            raise ValueError("All tensors must be on the same device")
    if attn_sink is not None and (
        attn_sink.shape != (heads,)
        or attn_sink.dtype != torch.float32
        or not attn_sink.is_contiguous()
    ):
        raise ValueError("attn_sink must be contiguous float32 [heads]")
    if topk_length is not None and (
        topk_length.shape != (batch,)
        or topk_length.dtype != torch.int32
        or not topk_length.is_contiguous()
    ):
        raise ValueError("topk_length must be contiguous int32 [batch]")

    output = torch.empty(
        (batch, 1, heads, 512), device=q_nope.device, dtype=torch.bfloat16
    )
    lse = torch.empty((batch, heads, 1), device=q_nope.device, dtype=torch.float32)
    if batch == 0:
        return output, lse
    if pages == 0 or topk == 0:
        rows = batch * heads
        block = 1024
        _sparse_mla_empty_kernel[(triton.cdiv(rows * 512, block),)](
            output, lse, rows, D=512, BLOCK=block, num_warps=4
        )
        return output, lse
    softmax_scale = (
        (512 + rope_dim) ** -0.5 if softmax_scale is None else float(softmax_scale)
    )
    BH = 32
    BK = 32
    head_blocks = heads // BH
    total = batch * head_blocks
    # GCU400 has 24 SIPs; more than one program per SIP leaks on-chip state.
    grid = (min(total, 24),)
    _sparse_mla_fwd_w8a8_kernel[grid](
        q_nope.view(torch.uint8),
        q_rope,
        k_cache_lora.view(torch.uint8),
        k_cache_rope,
        q_scale,
        k_scale,
        indices,
        indices if topk_length is None else topk_length,
        q_scale if attn_sink is None else attn_sink,
        output,
        lse,
        q_nope.stride(0),
        q_nope.stride(2),
        q_rope.stride(0),
        q_rope.stride(2),
        k_cache_lora.stride(0),
        k_cache_lora.stride(1),
        k_cache_rope.stride(0),
        k_cache_rope.stride(1),
        q_scale.stride(0),
        q_scale.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        indices.stride(0),
        indices.stride(2),
        output.stride(0),
        output.stride(2),
        lse.stride(0),
        pages * 64,
        topk,
        softmax_scale,
        total,
        HAS_ROPE=has_rope,
        HAS_SINK=attn_sink is not None,
        HAS_LENGTH=topk_length is not None,
        HEAD_BLOCKS=head_blocks,
        BH=BH,
        BK=BK,
    )
    return output, lse
