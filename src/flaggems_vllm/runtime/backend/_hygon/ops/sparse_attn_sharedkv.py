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
"""Hygon DCU DeepSeek-V4 sparse shared-KV attention aligned with ``vllm-das``.

Exports all fine-grained/composite interfaces and end-to-end fused operators
required by Hygon's ``vllm`` + ``vllm-plugin-das`` DeepSeek-V4 runtime
(``vllm.models.deepseek_v4.amd.rocm`` and ``vllm_hcu.v1.attention.ops.*``),
supporting Plain BF16/FP16 paged KV caches (``[P, bs, 512]``) and Packed FP8
DS-MLA UE8M0 584-byte paged KV caches (``[P, bs, 584]``, ``uint8``).

Version dispatch via ``GET_FLAGGEMS_VERSION``:
- ``v0``: Pure standard Triton (never touches FlagTree TLE; runs cleanly even when TLE is absent).
- ``v1`` (default): FlagTree-HCU TLE (``extract_tile``) + ``gfx936`` MFMA kernels.
- ``v2``: Reserved on DCU (raises ``NotImplementedError``).
"""

from __future__ import annotations

import functools
import inspect
import logging
import math
import os
from typing import Any

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

extract_tile = None

_LOG2E = 1.4426950408889634
_TL_LOG2E = tl.constexpr(1.4426950408889634)
_TL_LN2 = tl.constexpr(0.6931471805599453)
_FP8_TOK_B = tl.constexpr(576)
_FP8_SC_B = tl.constexpr(8)
_FP8_TOTAL_B = 584
_TOPK_ALIGN = 128


def _np2(x: int) -> int:
    return 1 if x <= 1 else triton.next_power_of_2(x)


def _resolve_version() -> str:
    """Validate ``GET_FLAGGEMS_VERSION`` (``v0``, ``v1`` default, ``v2`` reserved)."""
    global extract_tile
    ver = os.getenv("GET_FLAGGEMS_VERSION", "v1")
    if ver == "v2":
        raise NotImplementedError("DCU SparseAttnSharedKV v2 is reserved")
    if ver not in ("v0", "v1"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    if ver == "v1":
        try:
            from triton.experimental.tle.language import extract_tile as _extract_tile
        except ImportError as err:
            raise NotImplementedError(
                "DCU SparseAttnSharedKV v1 requires FlagTree TLE"
            ) from err
        if _extract_tile is None:
            raise NotImplementedError("DCU SparseAttnSharedKV v1 requires FlagTree TLE")
        extract_tile = _extract_tile
    return ver


def _check_hip(t: torch.Tensor) -> None:
    if t.device.type != "cuda" or torch.version.hip is None:
        raise NotImplementedError("DCU SparseAttnSharedKV requires a HIP/DCU device")


def _as_3d_cache(cache: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Normalize ``[P, bs, W]`` or ``[P, bs, 1, W]`` cache and detect 584B FP8."""
    if cache.ndim == 4 and cache.shape[2] == 1:
        cache = cache.squeeze(2)
    if cache.ndim != 3:
        raise ValueError(f"KV cache must be 3D or [P,bs,1,W], got {tuple(cache.shape)}")
    is_fp8 = cache.dtype == torch.uint8 and cache.shape[-1] == _FP8_TOTAL_B
    if not is_fp8 and cache.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            f"Unsupported KV cache dtype={cache.dtype}, width={cache.shape[-1]}"
        )
    return cache, is_fp8


def _prep_sink(
    attn_sink: torch.Tensor | None, H: int, ref: torch.Tensor
) -> tuple[torch.Tensor, bool]:
    """Slice optional ``attn_sink`` to ``[:H]`` contiguous FP32 without host sync."""
    if attn_sink is None:
        return ref.new_empty((1,), dtype=torch.float32), False
    if attn_sink.ndim != 1 or attn_sink.shape[0] < H:
        raise ValueError(
            f"attn_sink must be 1D with length >= {H}, got {tuple(attn_sink.shape)}"
        )
    s = attn_sink[:H]
    return (
        s
        if (s.dtype == torch.float32 and s.is_contiguous())
        else s.to(torch.float32).contiguous()
    ), True


# ---------------------------------------------------------------------------
# Shared Triton device primitives (reused by both v0 pure Triton and v1 TLE)
# ---------------------------------------------------------------------------


@triton.jit
def _upper_bound(offsets_ptr, row, base, BATCH):
    """Find first request index ``b`` in ``[0, BATCH]`` with ``offsets[b+1]-base > row``."""
    lo, hi = tl.full((), 0, tl.int32), BATCH
    while lo < hi:
        mid = (lo + hi) >> 1
        if tl.load(offsets_ptr + mid + 1) - base <= row:
            lo = mid + 1
        else:
            hi = mid
    return lo


@triton.jit
def _find_batch(offsets_ptr, row, base, BATCH, SINGLE: tl.constexpr):
    if SINGLE:
        return tl.full((), 0, tl.int32)
    else:
        b = _upper_bound(offsets_ptr, row, base, BATCH)
        bs = tl.load(offsets_ptr + b, b < BATCH, 0) - base
        return tl.where((b < BATCH) & (row >= bs), b, BATCH)


@triton.jit
def _resolve_paged_slots(
    table_ptr, batch, tokens, valid, tbl_s0, tbl_cols, pages, bs, SINGLE: tl.constexpr
):
    """Translate logical positions to ``(block_id, pos_in_block, valid)`` without modulo."""
    lp = tokens // bs
    ok = valid & (tokens >= 0) & (lp >= 0) & (lp < tbl_cols)
    blk = tl.load(
        table_ptr + (0 if SINGLE else batch.to(tl.int64) * tbl_s0) + lp,
        mask=ok,
        other=-1,
    )
    ok = ok & (blk >= 0) & (blk < pages)
    return tl.where(ok, blk, 0), tl.where(ok, tokens - lp * bs, 0), ok


@triton.jit
def _load_fp8_chunk_584(
    tok_base, sc_base, valid, ch, d64, USE_FNUZ: tl.constexpr = False
):
    """Load one 64-dim FP8 NoPE chunk ``[K, 64]`` as BF16 and its UE8M0 power-of-2 scale ``[K]``."""
    u8 = tl.load(tok_base[:, None] + ch * 64 + d64[None, :], mask=valid[:, None])
    if USE_FNUZ:
        k_bf = (
            tl.where(valid[:, None] & (u8 != 0x80), u8, 0)
            .to(tl.float8e4b8, bitcast=True)
            .to(tl.bfloat16)
        )
    else:
        k_bf = (
            tl.where(valid[:, None] & ((u8 & 0x7F) != 0x7F), u8, 0)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.bfloat16)
        )
    sc_raw = tl.load(sc_base + ch, mask=valid).to(tl.int32)
    sc_u8 = tl.where(valid, sc_raw, 0)
    sc_f = tl.where(sc_u8 == 255, 0.0, (sc_u8 << 23).to(tl.float32, bitcast=True))
    return k_bf, sc_f


@triton.jit
def _load_fp8_rope_584(tok_base, valid, d64, NAN_SAFE: tl.constexpr = False):
    """Load the 64-dim unquantized BF16 RoPE tail [448:512] with post-load masking."""
    # Post-load tl.where (without tl.load other=) emits v_cndmask after s_waitcnt,
    # avoiding DTK/ROCm LLVM folded-reload waitcnt races on high-bit (>=0x7f80) pointers.
    raw = tl.load(
        (tok_base + 448).to(tl.pointer_type(tl.uint16))[:, None] + d64[None, :],
        mask=valid[:, None],
    )
    vr = tl.where(valid[:, None], raw, tl.zeros_like(raw)).to(tl.bfloat16, bitcast=True)
    return _zero_nan(vr) if NAN_SAFE else vr


@triton.jit
def _zero_nan(x):
    """Replace NaN lanes with typed zeros using native 16-bit integer ops (no FP32 unpack)."""
    bits = x.to(tl.uint16, bitcast=True)
    exp_mask = 0x7F80 if x.dtype == tl.bfloat16 else 0x7C00
    return tl.where((bits & 0x7FFF) > exp_mask, tl.zeros_like(bits), bits).to(
        x.dtype, bitcast=True
    )


@triton.jit
def _qk_dot_paged(
    q_base,
    cache_ptr,
    blk,
    pos,
    valid,
    q_mask,
    c_s0,
    c_s1,
    c_bs,
    acc,
    IS_FP8: tl.constexpr,
    BD: tl.constexpr,
    UNROLL: tl.constexpr,
    NAN_SAFE: tl.constexpr = False,
    COALESCED: tl.constexpr = False,
):
    """Accumulate ``Q @ K^T`` across ``D=512`` for Plain BF16/FP16 or FP8 584B (factored UE8M0)."""
    if IS_FP8:
        bb = cache_ptr + blk.to(tl.int64) * c_s0
        tb = bb + pos.to(tl.int64) * _FP8_TOK_B
        sb = bb + c_bs.to(tl.int64) * _FP8_TOK_B + pos.to(tl.int64) * _FP8_SC_B
        d64 = tl.arange(0, 64)
        for ch in tl.range(0, 7, loop_unroll_factor=1):
            qc = tl.load(
                q_base + ch * 64 + d64[None, :], mask=q_mask[:, None], other=0.0
            ).to(tl.bfloat16)
            k_bf, sc_f = _load_fp8_chunk_584(tb, sb, valid, ch, d64)
            acc += tl.dot(qc, tl.trans(k_bf)) * sc_f[None, :]
            tl.debug_barrier()
        qr = tl.load(q_base + 448 + d64[None, :], mask=q_mask[:, None], other=0.0).to(
            tl.bfloat16
        )
        kr = _load_fp8_rope_584(tb, valid, d64, NAN_SAFE)
        acc = tl.dot(qr, tl.trans(kr), acc)
        tl.debug_barrier()
        return acc
    else:
        kv_ptrs = cache_ptr + blk.to(tl.int64) * c_s0 + pos.to(tl.int64) * c_s1
        for off in tl.range(0, 512, BD, loop_unroll_factor=UNROLL):
            d = off + tl.arange(0, BD)
            qc = tl.load(q_base + d[None, :], mask=q_mask[:, None], other=0.0)
            if COALESCED:
                kc = tl.load(
                    kv_ptrs[:, None] + d[None, :], mask=valid[:, None], other=0.0
                )
                if NAN_SAFE:
                    kc = _zero_nan(kc)
                acc = tl.dot(qc, tl.trans(kc), acc)
            else:
                kc = tl.load(
                    kv_ptrs[None, :] + d[:, None], mask=valid[None, :], other=0.0
                )
                if NAN_SAFE:
                    kc = _zero_nan(kc)
                acc = tl.dot(qc, kc, acc)
            tl.debug_barrier()
        return acc


@triton.jit
def _pv_step_fp8_64(
    tok_base,
    sc_base,
    valid,
    prob_f32,
    ch,
    d64,
    acc,
    INIT: tl.constexpr,
    NAN_SAFE: tl.constexpr = True,
):
    """Accumulate one 64-dim ``P @ V`` chunk for FP8 584B (UE8M0 scale factored into ``P``)."""
    if ch < 7:
        v_bf, sc_f = _load_fp8_chunk_584(tok_base, sc_base, valid, ch, d64)
        p_s = (prob_f32 * sc_f[None, :]).to(tl.bfloat16)
    else:
        v_bf = _load_fp8_rope_584(tok_base, valid, d64, NAN_SAFE)
        p_s = prob_f32.to(tl.bfloat16)
    return tl.dot(p_s, v_bf) if INIT else tl.dot(p_s, v_bf, acc)


@triton.jit(do_not_specialize=["H_Q", "SPLITS", "out_s0", "out_s1", "lse_s0", "lse_s1"])
def _merge_split_attention(
    p_val,
    p_max,
    p_sum,
    sink_ptr,
    out_ptr,
    lse_ptr,
    out_s0,
    out_s1,
    lse_s0,
    lse_s1,
    H_Q,
    SPLITS,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    B_SP: tl.constexpr,
    BD: tl.constexpr,
):
    """Merge split-KV partial accumulators with optional sink and pre-sink natural LSE."""
    row, head, d_blk = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    dims = d_blk * BD + tl.arange(0, BD)
    sp = tl.arange(0, B_SP)
    stat = (row * SPLITS + sp) * H_Q + head
    maxima = tl.load(p_max + stat, mask=sp < SPLITS, other=-float("inf"))
    sums = tl.load(p_sum + stat, mask=sp < SPLITS, other=0.0)
    active = (sp < SPLITS) & (sums > 0.0)
    has_kv = tl.max(active.to(tl.int32), axis=0) != 0
    m_kv = tl.max(maxima, axis=0)
    m_s = tl.where(has_kv, m_kv, 0.0)
    w_kv = tl.where(active, tl.exp2(maxima - m_s), 0.0)
    sum_kv = tl.sum(w_kv * sums, axis=0)
    if WRITE_LSE and d_blk == 0:
        tl.store(
            lse_ptr + row * lse_s0 + head * lse_s1,
            tl.where(
                has_kv,
                (m_s + tl.log2(tl.maximum(sum_kv, 1e-30))) * _TL_LN2,
                -float("inf"),
            ),
        )
    if HAS_SINK:
        sink = tl.load(sink_ptr + head).to(tl.float32) * _TL_LOG2E
        m_all = tl.maximum(m_kv, sink)
        w = tl.where(active, tl.exp2(maxima - m_all), 0.0)
        denom = tl.sum(w * sums, axis=0) + tl.exp2(sink - m_all)
    else:
        w, denom = w_kv, tl.maximum(sum_kv, 1e-30)
    vals = tl.load(
        p_val + stat[:, None] * 512 + dims[None, :], mask=active[:, None], other=0.0
    )
    tl.store(
        out_ptr + row * out_s0 + head * out_s1 + dims,
        tl.where(has_kv, tl.sum(w[:, None] * vals, axis=0) / denom, 0.0).to(
            out_ptr.dtype.element_ty
        ),
    )


# ---------------------------------------------------------------------------
# Composite vllm-das helper kernels (gather/dequant, combine, global top-k)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "out_s0",
        "out_s1",
        "cache_s0",
        "cache_s1",
        "bt_s0",
        "num_pages",
        "table_cols",
        "offset",
    ]
)
def _gather_k_cache_kernel(
    out_ptr,
    out_s0,
    out_s1,
    cache_ptr,
    cache_s0,
    cache_s1,
    seq_lens_ptr,
    gather_lens_ptr,
    bt_ptr,
    bt_s0,
    num_pages,
    table_cols,
    offset,
    bs: tl.constexpr,
    head_dim: tl.constexpr,
    padded_d: tl.constexpr,
    HAS_GATHER_LENS: tl.constexpr,
    IS_FP8: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    """Gather plain BF16/FP16 or dequantize 584B UE8M0 FP8 paged K cache into ``out``."""
    req, worker, n_w = (
        tl.program_id(0).to(tl.int64),
        tl.program_id(1),
        tl.num_programs(1),
    )
    seq_len = tl.load(seq_lens_ptr + req)
    g_len = tl.load(gather_lens_ptr + req) if HAS_GATHER_LENS else seq_len
    start = seq_len - g_len
    dims = tl.arange(0, 64 if IS_FP8 else padded_d)
    dmask = dims < head_dim

    for i in range(worker, g_len, n_w):
        pos = start + i
        l_blk = pos // bs
        p_in = pos - l_blk * bs
        in_table = (pos >= 0) & (l_blk >= 0) & (l_blk < table_cols)
        p_blk = tl.load(bt_ptr + req * bt_s0 + l_blk, mask=in_table, other=-1)
        valid_blk = in_table & (p_blk >= 0) & (p_blk < num_pages)
        dst = out_ptr + req * out_s0 + (offset + i).to(tl.int64) * out_s1
        if IS_FP8:
            if valid_blk:
                bb = cache_ptr + p_blk.to(tl.int64) * cache_s0
                tb = bb + p_in.to(tl.int64) * _FP8_TOK_B
                sb = bb + bs * _FP8_TOK_B + p_in.to(tl.int64) * _FP8_SC_B
                for ch in tl.static_range(0, 7):
                    u8 = tl.load(tb + ch * 64 + dims)
                    if USE_FNUZ:
                        fp8 = (
                            tl.where(u8 == 0x80, 0, u8)
                            .to(tl.float8e4b8, bitcast=True)
                            .to(tl.float32)
                        )
                    else:
                        fp8 = (
                            tl.where((u8 & 0x7F) == 0x7F, 0, u8)
                            .to(tl.float8e4nv, bitcast=True)
                            .to(tl.float32)
                        )
                    sc_u8 = tl.load(sb + ch).to(tl.int32)
                    sc = tl.where(
                        sc_u8 == 255, 0.0, (sc_u8 << 23).to(tl.float32, bitcast=True)
                    )
                    tl.store(
                        dst + ch * 64 + dims, (fp8 * sc).to(out_ptr.dtype.element_ty)
                    )
                tl.store(
                    dst + 448 + dims,
                    tl.load((tb + 448).to(tl.pointer_type(tl.bfloat16)) + dims).to(
                        out_ptr.dtype.element_ty
                    ),
                )
            else:
                zero64 = tl.zeros((64,), dtype=out_ptr.dtype.element_ty)
                for ch in tl.static_range(0, 8):
                    tl.store(dst + ch * 64 + dims, zero64)
        else:
            if valid_blk:
                src = (
                    cache_ptr
                    + p_blk.to(tl.int64) * cache_s0
                    + p_in.to(tl.int64) * cache_s1
                )
                tl.store(
                    dst + dims, tl.load(src + dims, mask=dmask, other=0.0), mask=dmask
                )
            else:
                tl.store(
                    dst + dims,
                    tl.zeros((padded_d,), dtype=out_ptr.dtype.element_ty),
                    mask=dmask,
                )


@triton.jit(do_not_specialize=["combined_s0", "topk_s0", "M", "N", "topk_w"])
def _combine_topk_swa_indices_kernel(
    combined_ptr,
    combined_s0,
    lens_ptr,
    topk_ptr,
    topk_s0,
    qsl_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    M,
    N,
    topk_w,
    TOP_K: tl.constexpr,
    RATIO: tl.constexpr,
    WIN: tl.constexpr,
    P_TOPK: tl.constexpr,
    P_WIN: tl.constexpr,
    C_TOPK: tl.constexpr,
    P_COMB: tl.constexpr,
):
    """Build combined ``[topk || swa || -1_pad]`` indices in one pass (zero separate memset)."""
    b, worker, n_w = tl.program_id(0), tl.program_id(1), tl.num_programs(1)
    base = tl.load(qsl_ptr)
    qs, qe = tl.load(qsl_ptr + b) - base, tl.load(qsl_ptr + b + 1) - base
    sl, gl = tl.load(seq_lens_ptr + b), tl.load(gather_lens_ptr + b)
    s_pos, g_start = sl - (qe - qs), sl - gl

    for tok in range(qs + worker, qe, n_w):
        pos = s_pos + (tok - qs)
        t_len = tl.minimum((pos + 1) // RATIO, TOP_K) if TOP_K > 0 else 0
        s_len = tl.minimum(pos + 1, WIN)
        v_len = t_len + s_len
        dst = combined_ptr + tok.to(tl.int64) * combined_s0
        tail = tl.arange(0, P_COMB)
        tl.store(dst + tail, -1, mask=(tail >= v_len) & (tail < C_TOPK))
        if TOP_K > 0:
            offs = tl.arange(0, P_TOPK)
            in_t = offs < t_len
            vals = tl.load(
                topk_ptr + tok.to(tl.int64) * topk_s0 + offs,
                mask=in_t & (offs < topk_w),
                other=-1,
            )
            tl.store(dst + offs, tl.where(vals >= 0, vals + M * b, -1), mask=in_t)
        wo = tl.arange(0, P_WIN)
        tl.store(
            dst + t_len + wo,
            M * b + N + wo + pos - s_len + 1 - g_start,
            mask=(wo < s_len) & (wo < WIN),
        )
        tl.store(lens_ptr + tok, v_len)


@triton.jit(do_not_specialize=["out_s0", "loc_s0", "bt_s0", "bs", "topk", "num_tokens"])
def _compute_global_topk_kernel(
    out_ptr,
    out_s0,
    lens_ptr,
    loc_ptr,
    loc_s0,
    tok_to_req,
    bt_ptr,
    bt_s0,
    is_valid,
    bs,
    topk,
    num_tokens,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    v_tok = tl.load(is_valid + tok) != 0
    req = tl.load(tok_to_req + tok).to(tl.int64)
    cnt = tl.full((), 0, tl.int32)
    for st in range(0, topk, BLOCK):
        offs = st + tl.arange(0, BLOCK)
        in_r = offs < topk
        loc = tl.load(loc_ptr + tok * loc_s0 + offs, mask=in_r, other=-1)
        ok = in_r & v_tok & (loc >= 0)
        lb = loc // bs
        pb = tl.load(bt_ptr + req * bt_s0 + lb, mask=ok, other=0)
        tl.store(
            out_ptr + tok * out_s0 + offs,
            tl.where(ok, pb * bs + (loc - lb * bs), -1),
            mask=in_r,
        )
        cnt += tl.sum(ok.to(tl.int32), axis=0)
    tl.store(lens_ptr + tok, tl.where(v_tok, cnt, 0))


@triton.jit(do_not_specialize=["local_stride0", "bt_stride0", "block_size", "topk"])
def _pack_global_ragged_kernel(
    ragged_ptr,
    indptr_ptr,
    local_indices_ptr,
    local_stride0,
    token_to_req_ptr,
    block_table_ptr,
    bt_stride0,
    block_size,
    topk,
    BLOCK: tl.constexpr,
):
    """Stream-compact valid (``local_idx >= 0``) global top-k slots per row into CSR ``ragged_ptr``."""
    token_idx = tl.program_id(0).to(tl.int64)
    row_start = tl.load(indptr_ptr + token_idx)
    row_end = tl.load(indptr_ptr + token_idx + 1)
    row_valid_count = row_end - row_start
    if row_valid_count <= 0:
        return
    req_idx = tl.load(token_to_req_ptr + token_idx).to(tl.int64)
    write_offset = tl.full((), 0, tl.int32)
    for chunk_start in range(0, topk, BLOCK):
        col_offsets = chunk_start + tl.arange(0, BLOCK)
        in_bounds = col_offsets < topk
        local_pos = tl.load(
            local_indices_ptr + token_idx * local_stride0 + col_offsets,
            mask=in_bounds,
            other=-1,
        )
        is_valid = in_bounds & (local_pos >= 0)
        logical_block = local_pos // block_size
        phys_block = tl.load(
            block_table_ptr + req_idx * bt_stride0 + logical_block,
            mask=is_valid,
            other=0,
        )
        global_pos = phys_block * block_size + (local_pos - logical_block * block_size)
        compact_pos = write_offset + tl.cumsum(is_valid.to(tl.int32), axis=0) - 1
        tl.store(
            ragged_ptr + (row_start + compact_pos).to(tl.int64),
            global_pos,
            mask=is_valid & (compact_pos < row_valid_count),
        )
        write_offset += tl.sum(is_valid.to(tl.int32), axis=0)


@triton.jit(do_not_specialize=["n"])
def _prefix_sum_i32_kernel(lens_ptr, indptr_ptr, n, BLOCK: tl.constexpr):
    """Single-CTA inclusive prefix sum writing indptr[0]=0 and indptr[1..n]=cumsum(lens)."""
    offs = tl.arange(0, BLOCK)
    tl.store(indptr_ptr + offs, 0, mask=offs == 0)
    carry = tl.zeros((), dtype=tl.int32)
    for base in range(0, n, BLOCK):
        idx = base + offs
        mask = idx < n
        vals = tl.load(lens_ptr + idx, mask=mask, other=0).to(tl.int32)
        cs = tl.cumsum(vals, axis=0) + carry
        tl.store(indptr_ptr + 1 + idx, cs, mask=mask)
        carry += tl.sum(vals, axis=0)


def gather_bf16_k_cache(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
) -> None:
    """Gather the tail of each paged BF16/FP16 sequence into contiguous ``out``."""
    _resolve_version()
    _check_hip(out)
    cache, is_fp8 = _as_3d_cache(k_cache)
    if is_fp8:
        raise TypeError(
            "gather_bf16_k_cache expects plain BF16/FP16 cache, got uint8 FP8"
        )
    if seq_lens.numel() == 0:
        return
    hd = cache.shape[-1]
    _gather_k_cache_kernel[(seq_lens.shape[0], 128)](
        out,
        out.stride(0),
        out.stride(1),
        cache,
        cache.stride(0),
        cache.stride(1),
        seq_lens,
        gather_lens if gather_lens is not None else seq_lens,
        block_table,
        block_table.stride(0),
        cache.shape[0],
        block_table.shape[1],
        offset,
        bs=block_size,
        head_dim=hd,
        padded_d=_np2(hd),
        HAS_GATHER_LENS=gather_lens is not None,
        IS_FP8=False,
        USE_FNUZ=False,
        num_warps=4,
    )


def dequantize_and_gather_k_cache(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
    use_fnuz: bool = False,
) -> None:
    logger.debug("GEMS_HYGON DEQUANTIZE_AND_GATHER_K_CACHE")
    """Dequantize (584B FP8 UE8M0) or gather (Plain BF16/FP16) a paged DS-V4 K cache."""
    _resolve_version()
    _check_hip(out)
    cache, is_fp8 = _as_3d_cache(k_cache)
    if seq_lens.numel() == 0:
        return
    if not is_fp8:
        gather_bf16_k_cache(
            out, cache, seq_lens, gather_lens, block_table, block_size, offset
        )
        return
    c2d = cache.contiguous().view(cache.shape[0], -1)
    _gather_k_cache_kernel[(seq_lens.shape[0], 128)](
        out,
        out.stride(0),
        out.stride(1),
        c2d,
        c2d.stride(0),
        0,
        seq_lens,
        gather_lens if gather_lens is not None else seq_lens,
        block_table,
        block_table.stride(0),
        cache.shape[0],
        block_table.shape[1],
        offset,
        bs=block_size,
        head_dim=512,
        padded_d=512,
        HAS_GATHER_LENS=gather_lens is not None,
        IS_FP8=True,
        USE_FNUZ=bool(use_fnuz),
        num_warps=4,
    )


def combine_topk_swa_indices(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int,
    N: int,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    left_visible: torch.Tensor | None = None,
    right_visible: torch.Tensor | None = None,
    max_image_tokens: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_HYGON COMBINE_TOPK_SWA_INDICES")
    """Combine per-query compressed top-k indices with causal SWA indices for gathered KV."""
    _resolve_version()
    _check_hip(topk_indices)
    if left_visible is not None or right_visible is not None or max_image_tokens != 0:
        raise NotImplementedError(
            "combine_topk_swa_indices does not support image-token visibility windows"
        )
    t2d = topk_indices.reshape(topk_indices.shape[0], -1).contiguous()
    T, R = t2d.shape[0], seq_lens.shape[0]
    c_topk = triton.cdiv(max(topk + window_size, 1), _TOPK_ALIGN) * _TOPK_ALIGN
    if out is not None:
        combined, lens = out
    else:
        combined = torch.empty((T, c_topk), device=t2d.device, dtype=torch.int32)
        lens = torch.empty((T,), device=t2d.device, dtype=torch.int32)
    if T == 0 or R == 0:
        return combined, lens
    _combine_topk_swa_indices_kernel[(R, 128)](
        combined,
        combined.stride(0),
        lens,
        t2d,
        t2d.stride(0),
        query_start_loc,
        seq_lens,
        gather_lens,
        M,
        N,
        t2d.shape[-1],
        TOP_K=topk,
        RATIO=max(compress_ratio, 1),
        WIN=window_size,
        P_TOPK=_np2(max(topk, t2d.shape[-1], 1)),
        P_WIN=_np2(window_size),
        C_TOPK=c_topk,
        P_COMB=_np2(c_topk),
        num_warps=4,
    )
    return combined, lens


def compute_global_topk_indices_and_lens(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_HYGON COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS")
    """Translate local compressed top-k indices into global paged KV cache slot IDs."""
    _resolve_version()
    _check_hip(topk_indices)
    loc = topk_indices.reshape(topk_indices.shape[0], -1).contiguous()
    T, topk = loc.shape
    valid = (
        torch.ones((T,), device=loc.device, dtype=torch.int32)
        if is_valid_token is None
        else is_valid_token
    )
    out = torch.empty_like(loc, dtype=torch.int32)
    lens = torch.empty((T,), device=loc.device, dtype=torch.int32)
    if T > 0:
        _compute_global_topk_kernel[(T,)](
            out,
            out.stride(0),
            lens,
            loc,
            loc.stride(0),
            token_to_req_indices,
            block_table,
            block_table.stride(0),
            valid,
            block_size,
            topk,
            T,
            BLOCK=min(1024, _np2(max(topk, 16))),
            num_warps=4,
        )
    return out, lens


def compute_global_topk_ragged_indices_and_indptr(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack global compressed top-k slots into CSR ragged buffers (``rocm.py`` C4A decode)."""
    _, lens = compute_global_topk_indices_and_lens(
        topk_indices, token_to_req_indices, block_table, block_size, is_valid_token
    )
    loc = topk_indices.reshape(topk_indices.shape[0], -1).contiguous()
    T, topk = loc.shape
    if T > 0:
        indptr = torch.empty((T + 1,), dtype=torch.int32, device=loc.device)
        _prefix_sum_i32_kernel[(1,)](lens, indptr, T, BLOCK=1024, num_warps=4)
    else:
        indptr = torch.zeros((1,), dtype=torch.int32, device=loc.device)
    rag = torch.empty((T * topk,), dtype=torch.int32, device=loc.device)
    if rag.numel() > 0:
        _pack_global_ragged_kernel[(T,)](
            rag,
            indptr,
            loc,
            loc.stride(0),
            token_to_req_indices,
            block_table,
            block_table.stride(0),
            block_size,
            topk,
            BLOCK=min(1024, _np2(max(topk, 16))),
            num_warps=4,
        )
    return rag, indptr, lens


# ---------------------------------------------------------------------------
# Pure standard Triton v0 kernels (zero TLE imports; compact D-tiled FP8/BF16)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "swa_rows",
        "ext_rows",
        "swa_w",
        "ext_w",
        "scale_log2",
        "H_Q",
        "SPLITS",
    ]
)
def _v0_decode_split_kernel(
    q_ptr,
    swa_ptr,
    ext_ptr,
    swa_idx_ptr,
    swa_len_ptr,
    swa_indptr,
    ext_idx_ptr,
    ext_len_ptr,
    ext_indptr,
    p_val,
    p_max,
    p_sum,
    q_s0,
    q_s1,
    swa_s0,
    swa_s1,
    ext_s0,
    ext_s1,
    swa_idx_s0,
    ext_idx_s0,
    swa_bs,
    ext_bs,
    swa_rows,
    ext_rows,
    swa_w,
    ext_w,
    scale_log2,
    H_Q,
    SPLITS,
    HAS_EXT: tl.constexpr,
    IS_FP8: tl.constexpr,
    SWA_RAG: tl.constexpr,
    EXT_RAG: tl.constexpr,
    NAN_SAFE: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    """Pure standard Triton v0 split-KV decode (Plain BF16/FP16 & FP8 584B, dense/ragged)."""
    row, hb, sp = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    h_offs = hb * BH + tl.arange(0, BH)
    h_mask = h_offs < H_Q
    k_lanes = tl.arange(0, BK)

    s_st = tl.load(swa_indptr + row) if SWA_RAG else 0
    s_len = (
        (tl.load(swa_indptr + row + 1) - s_st)
        if SWA_RAG
        else tl.minimum(tl.load(swa_len_ptr + row), swa_w)
    )
    e_st = (tl.load(ext_indptr + row) if EXT_RAG else 0) if HAS_EXT else 0
    e_len = (
        (
            (tl.load(ext_indptr + row + 1) - e_st)
            if EXT_RAG
            else tl.minimum(tl.load(ext_len_ptr + row), ext_w)
        )
        if HAS_EXT
        else 0
    )

    swa_t = tl.cdiv(s_len, BK)
    tot_t = swa_t + (tl.cdiv(e_len, BK) if HAS_EXT else 0)
    tps = tl.cdiv(tot_t, SPLITS)
    t_st, t_ed = sp * tps, tl.minimum(tot_t, (sp + 1) * tps)
    stat_base = (row * SPLITS + sp) * H_Q
    if t_st >= t_ed:
        tl.store(p_max + stat_base + h_offs, -float("inf"), mask=h_mask)
        tl.store(p_sum + stat_base + h_offs, 0.0, mask=h_mask)
        return

    q_base = q_ptr + row * q_s0 + h_offs[:, None] * q_s1
    pv_base = p_val + (stat_base + h_offs)[:, None] * 512
    row_max = tl.full((BH,), -float("inf"), tl.float32)
    row_sum = tl.zeros((BH,), tl.float32)
    d64, d256 = tl.arange(0, 64), tl.arange(0, 256)

    for t in range(t_st, t_ed):
        is_ext = HAS_EXT & (t >= swa_t)
        kp = tl.where(is_ext, t - swa_t, t) * BK + k_lanes
        in_r = kp < tl.where(is_ext, e_len, s_len)
        si = tl.load(
            swa_idx_ptr
            + ((s_st + kp).to(tl.int64) if SWA_RAG else row * swa_idx_s0 + kp),
            mask=in_r & (~is_ext),
            other=-1,
        )
        if HAS_EXT:
            ei = tl.load(
                ext_idx_ptr
                + ((e_st + kp).to(tl.int64) if EXT_RAG else row * ext_idx_s0 + kp),
                mask=in_r & is_ext,
                other=-1,
            )
            slot = tl.where(is_ext, ei, si)
        else:
            slot = si
        valid = in_r & (slot >= 0) & (slot < tl.where(is_ext, ext_rows, swa_rows))
        safe = tl.where(valid, slot, 0)
        c_bs = tl.where(is_ext, ext_bs, swa_bs)
        c_s0, c_s1 = tl.where(is_ext, ext_s0, swa_s0), tl.where(is_ext, ext_s1, swa_s1)
        c_ptr = tl.where(is_ext, ext_ptr, swa_ptr)
        blk = safe // c_bs
        pos = safe - blk * c_bs

        dot = _qk_dot_paged(
            q_base,
            c_ptr,
            blk,
            pos,
            valid,
            h_mask,
            c_s0,
            c_s1,
            c_bs,
            tl.zeros((BH, BK), tl.float32),
            IS_FP8,
            64,
            1,
            NAN_SAFE,
            True,
        )
        scores = tl.where(valid[None, :], dot * scale_log2, -float("inf"))
        m_new = tl.maximum(row_max, tl.max(scores, axis=1))
        sh = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha, prob = tl.exp2(row_max - sh), tl.exp2(scores - sh[:, None])
        row_sum = row_sum * alpha + tl.sum(prob, axis=1)
        first = t == t_st
        if IS_FP8:
            bb = c_ptr + blk.to(tl.int64) * c_s0
            tb = bb + pos.to(tl.int64) * _FP8_TOK_B
            sb = bb + c_bs.to(tl.int64) * _FP8_TOK_B + pos.to(tl.int64) * _FP8_SC_B
            for ch in tl.static_range(0, 8):
                acc = _pv_step_fp8_64(tb, sb, valid, prob, ch, d64, 0, True, NAN_SAFE)
                if not first:
                    acc += (
                        tl.load(
                            pv_base + ch * 64 + d64[None, :],
                            mask=h_mask[:, None],
                            other=0.0,
                        )
                        * alpha[:, None]
                    )
                tl.store(pv_base + ch * 64 + d64[None, :], acc, mask=h_mask[:, None])
        else:
            pc = prob.to(q_ptr.dtype.element_ty)
            ptrs = c_ptr + blk.to(tl.int64) * c_s0 + pos.to(tl.int64) * c_s1
            for feat in tl.static_range(0, 512, 256):
                v = tl.load(
                    ptrs[:, None] + feat + d256[None, :], mask=valid[:, None], other=0.0
                )
                acc = tl.dot(pc, _zero_nan(v) if NAN_SAFE else v)
                if not first:
                    acc += (
                        tl.load(
                            pv_base + feat + d256[None, :],
                            mask=h_mask[:, None],
                            other=0.0,
                        )
                        * alpha[:, None]
                    )
                tl.store(pv_base + feat + d256[None, :], acc, mask=h_mask[:, None])
        row_max = m_new

    tl.store(p_max + stat_base + h_offs, row_max, mask=h_mask)
    tl.store(p_sum + stat_base + h_offs, row_sum, mask=h_mask)


@triton.jit(do_not_specialize=["scale_log2", "S_KV", "H_Q", "TOPK"])
def _v0_prefill_gathered_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    indptr,
    sink_ptr,
    out_ptr,
    max_ptr,
    lse_ptr,
    q_s0,
    q_s1,
    kv_s0,
    idx_s0,
    o_s0,
    o_s1,
    m_s0,
    l_s0,
    scale_log2,
    S_KV,
    H_Q,
    TOPK,
    HAS_LEN: tl.constexpr,
    IS_RAG: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_STATS: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    """Pure standard Triton v0 gathered sparse prefill (arbitrary H, dense/ragged)."""
    row, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    h_offs = hb * BH + tl.arange(0, BH)
    h_mask = h_offs < H_Q
    d256, k_lanes = tl.arange(0, 256), tl.arange(0, BK)

    q_base = q_ptr + row * q_s0 + h_offs[:, None] * q_s1
    q0 = tl.load(q_base + d256[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_base + 256 + d256[None, :], mask=h_mask[:, None], other=0.0)
    if IS_RAG:
        ks = tl.load(indptr + row)
        k_len, idx_base = tl.load(indptr + row + 1) - ks, idx_ptr + ks.to(tl.int64)
    else:
        k_len = tl.minimum(tl.load(len_ptr + row), TOPK) if HAS_LEN else TOPK
        idx_base = idx_ptr + row * idx_s0

    m_i, l_i = tl.full((BH,), -float("inf"), tl.float32), tl.zeros((BH,), tl.float32)
    acc0, acc1 = tl.zeros((BH, 256), tl.float32), tl.zeros((BH, 256), tl.float32)
    for ks_i in range(0, k_len, BK):
        kp = ks_i + k_lanes
        slot = tl.load(idx_base + kp, mask=kp < k_len, other=-1)
        valid = (kp < k_len) & (slot >= 0) & (slot < S_KV)
        ptrs = kv_ptr + tl.where(valid, slot, 0).to(tl.int64)[:, None] * kv_s0
        v0 = tl.load(ptrs + d256[None, :], mask=valid[:, None], other=0.0)
        v1 = tl.load(ptrs + 256 + d256[None, :], mask=valid[:, None], other=0.0)
        sc = tl.where(
            valid[None, :],
            (tl.dot(q0, tl.trans(v0)) + tl.dot(q1, tl.trans(v1))) * scale_log2,
            -float("inf"),
        )
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        sh = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha, prob = tl.exp2(m_i - sh), tl.exp2(sc - sh[:, None])
        l_i = l_i * alpha + tl.sum(prob, axis=1)
        pc = prob.to(v0.dtype)
        acc0, acc1 = tl.dot(pc, v0, acc0 * alpha[:, None]), tl.dot(
            pc, v1, acc1 * alpha[:, None]
        )
        m_i = m_new

    has_kv = (m_i != -float("inf")) & (l_i > 0.0)
    if WRITE_STATS:
        tl.store(
            max_ptr + row * m_s0 + h_offs,
            tl.where(has_kv, m_i * _TL_LN2, -float("inf")),
            mask=h_mask,
        )
        tl.store(
            lse_ptr + row * l_s0 + h_offs,
            tl.where(
                has_kv, (m_i + tl.log2(tl.maximum(l_i, 1e-30))) * _TL_LN2, float("inf")
            ),
            mask=h_mask,
        )
    if HAS_SINK:
        sink = (
            tl.load(sink_ptr + h_offs, mask=h_mask, other=-float("inf")).to(tl.float32)
            * _TL_LOG2E
        )
        mf = tl.maximum(m_i, sink)
        al = tl.exp2(m_i - mf)
        inv = tl.where(has_kv, al / (l_i * al + tl.exp2(sink - mf)), 0.0)
    else:
        inv = tl.where(has_kv, 1.0 / tl.maximum(l_i, 1e-30), 0.0)
    o_base = out_ptr + row * o_s0 + h_offs[:, None] * o_s1
    tl.store(
        o_base + d256[None, :],
        (acc0 * inv[:, None]).to(out_ptr.dtype.element_ty),
        mask=h_mask[:, None],
    )
    tl.store(
        o_base + 256 + d256[None, :],
        (acc1 * inv[:, None]).to(out_ptr.dtype.element_ty),
        mask=h_mask[:, None],
    )


@triton.jit(
    do_not_specialize=[
        "swa_bt_s0",
        "cmp_bt_s0",
        "scale_log2",
        "BATCH",
        "H_Q",
        "SWA_COLS",
        "SWA_PAGES",
        "CMP_COLS",
        "CMP_PAGES",
        "SWA_BS",
        "CMP_BS",
        "TOPK_W",
    ]
)
def _v0_prefill_paged_kernel(
    q_ptr,
    swa_ptr,
    cmp_ptr,
    swa_bt,
    cmp_bt,
    topk_ptr,
    qsl_ptr,
    seq_lens,
    sink_ptr,
    out_ptr,
    q_s0,
    q_s1,
    swa_s0,
    swa_s1,
    cmp_s0,
    cmp_s1,
    swa_bt_s0,
    cmp_bt_s0,
    topk_s0,
    o_s0,
    o_s1,
    scale_log2,
    BATCH,
    H_Q,
    SWA_COLS,
    SWA_PAGES,
    CMP_COLS,
    CMP_PAGES,
    SWA_BS,
    CMP_BS,
    TOPK_W,
    SINGLE: tl.constexpr,
    MODE: tl.constexpr,
    RATIO: tl.constexpr,
    WIN: tl.constexpr,
    IS_FP8: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    """Pure standard Triton v0 fused paged prefill (SWA/C128A/C4A, BF16/FP16 & FP8 584B)."""
    row, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    h_offs = hb * BH + tl.arange(0, BH)
    h_mask = h_offs < H_Q
    d64, d256, k_lanes = tl.arange(0, 64), tl.arange(0, 256), tl.arange(0, BK)

    base = tl.load(qsl_ptr)
    b = _find_batch(qsl_ptr, row, base, BATCH, SINGLE)
    bs_q, be_q = (
        tl.load(qsl_ptr + b, b < BATCH, 0) - base,
        tl.load(qsl_ptr + b + 1, b < BATCH, 0) - base,
    )
    sl = tl.load(seq_lens + b, b < BATCH, 0)
    vis = tl.where((b < BATCH) & (row >= bs_q) & (row < be_q), sl - (be_q - row) + 1, 0)
    win_st = tl.maximum(0, vis - WIN)
    win_cnt = vis - win_st
    cmp_lim = tl.minimum(vis // RATIO, CMP_COLS * CMP_BS) if MODE > 0 else 0
    cmp_cnt = (cmp_lim if MODE == 1 else TOPK_W) if MODE > 0 else 0
    swa_t = tl.cdiv(win_cnt, BK)
    tot_t = swa_t + (tl.cdiv(cmp_cnt, BK) if MODE > 0 else 0)

    q_base = q_ptr + row * q_s0 + h_offs[:, None] * q_s1
    o_base = out_ptr + row * o_s0 + h_offs[:, None] * o_s1
    if HAS_SINK:
        run_lse = (
            tl.load(sink_ptr + h_offs, mask=h_mask, other=-float("inf")).to(tl.float32)
            * _TL_LOG2E
        )
    else:
        run_lse = tl.full((BH,), -float("inf"), tl.float32)
    written = tl.full((BH,), False, tl.int1)

    for t in range(0, tot_t):
        is_cmp = (MODE > 0) & (t >= swa_t)
        kp = tl.where(is_cmp, t - swa_t, t) * BK + k_lanes
        if MODE == 0:
            blk, pos, valid = _resolve_paged_slots(
                swa_bt,
                b,
                win_st + kp,
                kp < win_cnt,
                swa_bt_s0,
                SWA_COLS,
                SWA_PAGES,
                SWA_BS,
                SINGLE,
            )
            c_ptr, c_s0, c_s1, c_bs = swa_ptr, swa_s0, swa_s1, SWA_BS
        else:
            c_tok = (
                tl.load(
                    topk_ptr + row * topk_s0 + kp,
                    mask=is_cmp & (kp < cmp_cnt),
                    other=-1,
                )
                if MODE == 2
                else kp
            )
            c_ok = (
                is_cmp
                & (kp < cmp_cnt)
                & ((c_tok >= 0) & (c_tok < cmp_lim) if MODE == 2 else True)
            )
            tok, in_r = tl.where(is_cmp, c_tok, win_st + kp), tl.where(
                is_cmp, c_ok, kp < win_cnt
            )
            c_bs = tl.where(is_cmp, CMP_BS, SWA_BS)
            blk, pos, valid = _resolve_paged_slots(
                tl.where(is_cmp, cmp_bt, swa_bt),
                b,
                tok,
                in_r,
                tl.where(is_cmp, cmp_bt_s0, swa_bt_s0),
                tl.where(is_cmp, CMP_COLS, SWA_COLS),
                tl.where(is_cmp, CMP_PAGES, SWA_PAGES),
                c_bs,
                SINGLE,
            )
            c_ptr, c_s0, c_s1 = (
                tl.where(is_cmp, cmp_ptr, swa_ptr),
                tl.where(is_cmp, cmp_s0, swa_s0),
                tl.where(is_cmp, cmp_s1, swa_s1),
            )

        if tl.max(valid.to(tl.int32), axis=0) != 0:
            dot = _qk_dot_paged(
                q_base,
                c_ptr,
                blk,
                pos,
                valid,
                h_mask,
                c_s0,
                c_s1,
                c_bs,
                tl.zeros((BH, BK), tl.float32),
                IS_FP8,
                64,
                1,
                False,
                True,
            )
            sc = tl.where(valid[None, :], dot * scale_log2, -float("inf"))
            mx = tl.max(sc, axis=1)
            sh = tl.where(mx == -float("inf"), 0.0, mx)
            ex = tl.exp2(sc - sh[:, None])
            den = tl.sum(ex, axis=1)
            c_ok_r = den > 0.0
            sd = tl.where(c_ok_r, den, 1.0)
            c_lse = tl.where(c_ok_r, mx + tl.log2(sd), -float("inf"))
            nl = tl.maximum(run_lse, c_lse)
            nl_s = tl.where(nl == -float("inf"), 0.0, nl)
            al, bt = tl.exp2(run_lse - nl_s), tl.exp2(c_lse - nl_s)
            st = tl.where(al + bt > 0.0, al + bt, 1.0)
            aw, bw = al / st, bt / st
            run_lse = tl.where(nl != -float("inf"), nl_s + tl.log2(st), -float("inf"))
            pf = ex / sd[:, None]
            if IS_FP8:
                bb = c_ptr + blk.to(tl.int64) * c_s0
                tb = bb + pos.to(tl.int64) * _FP8_TOK_B
                sb = bb + c_bs.to(tl.int64) * _FP8_TOK_B + pos.to(tl.int64) * _FP8_SC_B
                for ch in tl.static_range(0, 8):
                    acc = (
                        _pv_step_fp8_64(tb, sb, valid, pf, ch, d64, 0, True)
                        * bw[:, None]
                    )
                    old = tl.load(
                        o_base + ch * 64 + d64[None, :], mask=h_mask[:, None], other=0.0
                    ).to(tl.float32)
                    res = tl.where(written[:, None], old * aw[:, None], 0.0) + acc
                    tl.store(
                        o_base + ch * 64 + d64[None, :],
                        res.to(out_ptr.dtype.element_ty),
                        mask=h_mask[:, None],
                    )
            else:
                pc = pf.to(q_ptr.dtype.element_ty)
                ptrs = c_ptr + blk.to(tl.int64) * c_s0 + pos.to(tl.int64) * c_s1
                for feat in tl.static_range(0, 512, 256):
                    v = tl.load(
                        ptrs[:, None] + feat + d256[None, :],
                        mask=valid[:, None],
                        other=0.0,
                    )
                    acc = tl.dot(pc, v) * bw[:, None]
                    old = tl.load(
                        o_base + feat + d256[None, :], mask=h_mask[:, None], other=0.0
                    ).to(tl.float32)
                    res = tl.where(written[:, None], old * aw[:, None], 0.0) + acc
                    tl.store(
                        o_base + feat + d256[None, :],
                        res.to(out_ptr.dtype.element_ty),
                        mask=h_mask[:, None],
                    )
            written = written | c_ok_r

    if tl.min(written.to(tl.int32), axis=0) == 0:
        for feat in tl.static_range(0, 512, 256):
            tl.store(
                o_base + feat + d256[None, :], 0.0, mask=(h_mask & (~written))[:, None]
            )


# ---------------------------------------------------------------------------
# Shared v1 primitives: 5-block coalesced QK+softmax & unified Shared-V PV
# ---------------------------------------------------------------------------


@triton.jit
def _qk_5blk_softmax_store(
    q_base,
    weight_base,
    sink_ptr,
    max_ptr,
    lse_ptr,
    row,
    head_offs,
    head_mask,
    key_ptrs_0,
    key_valid_0,
    blk_active_0,
    key_ptrs_1,
    key_valid_1,
    blk_active_1,
    key_ptrs_2,
    key_valid_2,
    blk_active_2,
    key_ptrs_3,
    key_valid_3,
    blk_active_3,
    key_ptrs_4,
    key_valid_4,
    blk_active_4,
    max_stride0,
    lse_stride0,
    lse_stride1,
    scale_log2,
    main_key_limit,
    extra_key_offset,
    total_key_limit,
    key_lanes_128,
    BH: tl.constexpr,
    N_EXT: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    WRITE_MAX: tl.constexpr,
    EXT_NAN_SAFE: tl.constexpr,
):
    """Shared 1-pass coalesced D=64 QK + in-register FP32 softmax -> BF16 weight store (up to 5x128 keys)."""
    scores_0 = tl.zeros((BH, 128), tl.float32)
    scores_1 = tl.zeros((BH, 128), tl.float32)
    scores_2 = tl.zeros((BH, 128), tl.float32)
    scores_3 = tl.zeros((BH, 128), tl.float32)
    scores_4 = tl.zeros((BH, 128), tl.float32)
    for dim_start in range(0, 512, 64):
        dim_offs = dim_start + tl.arange(0, 64)
        q_chunk = tl.load(
            q_base + dim_offs[None, :], mask=head_mask[:, None], other=0.0
        )
        if blk_active_0:
            scores_0 = tl.dot(
                q_chunk,
                tl.trans(
                    tl.load(
                        key_ptrs_0[:, None] + dim_offs[None, :],
                        mask=key_valid_0[:, None],
                        other=0.0,
                    )
                ),
                scores_0,
            )
            tl.debug_barrier()
        if N_EXT > 0 and blk_active_1:
            key_chunk_1 = tl.load(
                key_ptrs_1[:, None] + dim_offs[None, :],
                mask=key_valid_1[:, None],
                other=0.0,
            )
            scores_1 = tl.dot(
                q_chunk,
                tl.trans(_zero_nan(key_chunk_1) if EXT_NAN_SAFE else key_chunk_1),
                scores_1,
            )
            tl.debug_barrier()
        if N_EXT > 1 and blk_active_2:
            key_chunk_2 = tl.load(
                key_ptrs_2[:, None] + dim_offs[None, :],
                mask=key_valid_2[:, None],
                other=0.0,
            )
            scores_2 = tl.dot(
                q_chunk,
                tl.trans(_zero_nan(key_chunk_2) if EXT_NAN_SAFE else key_chunk_2),
                scores_2,
            )
            tl.debug_barrier()
        if N_EXT > 2 and blk_active_3:
            key_chunk_3 = tl.load(
                key_ptrs_3[:, None] + dim_offs[None, :],
                mask=key_valid_3[:, None],
                other=0.0,
            )
            scores_3 = tl.dot(
                q_chunk,
                tl.trans(_zero_nan(key_chunk_3) if EXT_NAN_SAFE else key_chunk_3),
                scores_3,
            )
            tl.debug_barrier()
        if N_EXT > 3 and blk_active_4:
            key_chunk_4 = tl.load(
                key_ptrs_4[:, None] + dim_offs[None, :],
                mask=key_valid_4[:, None],
                other=0.0,
            )
            scores_4 = tl.dot(
                q_chunk,
                tl.trans(_zero_nan(key_chunk_4) if EXT_NAN_SAFE else key_chunk_4),
                scores_4,
            )
            tl.debug_barrier()

    scores_0 = tl.where(key_valid_0[None, :], scores_0 * scale_log2, -float("inf"))
    max_kv = tl.max(scores_0, axis=1)
    if N_EXT > 0:
        scores_1 = tl.where(key_valid_1[None, :], scores_1 * scale_log2, -float("inf"))
        max_kv = tl.maximum(max_kv, tl.max(scores_1, axis=1))
    if N_EXT > 1:
        scores_2 = tl.where(key_valid_2[None, :], scores_2 * scale_log2, -float("inf"))
        max_kv = tl.maximum(max_kv, tl.max(scores_2, axis=1))
    if N_EXT > 2:
        scores_3 = tl.where(key_valid_3[None, :], scores_3 * scale_log2, -float("inf"))
        max_kv = tl.maximum(max_kv, tl.max(scores_3, axis=1))
    if N_EXT > 3:
        scores_4 = tl.where(key_valid_4[None, :], scores_4 * scale_log2, -float("inf"))
        max_kv = tl.maximum(max_kv, tl.max(scores_4, axis=1))

    has_kv = max_kv != -float("inf")
    safe_max = tl.where(has_kv, max_kv, 0.0)
    exp_0 = tl.exp2(scores_0 - safe_max[:, None])
    sum_kv = tl.sum(exp_0, axis=1)
    if N_EXT > 0:
        exp_1 = tl.exp2(scores_1 - safe_max[:, None])
        sum_kv += tl.sum(exp_1, axis=1)
    if N_EXT > 1:
        exp_2 = tl.exp2(scores_2 - safe_max[:, None])
        sum_kv += tl.sum(exp_2, axis=1)
    if N_EXT > 2:
        exp_3 = tl.exp2(scores_3 - safe_max[:, None])
        sum_kv += tl.sum(exp_3, axis=1)
    if N_EXT > 3:
        exp_4 = tl.exp2(scores_4 - safe_max[:, None])
        sum_kv += tl.sum(exp_4, axis=1)

    if WRITE_MAX:
        tl.store(
            max_ptr + row * max_stride0 + head_offs,
            tl.where(has_kv, max_kv * _TL_LN2, -float("inf")),
            mask=head_mask,
        )
    if WRITE_LSE:
        empty_lse = float("inf") if WRITE_MAX else -float("inf")
        tl.store(
            lse_ptr + row * lse_stride0 + head_offs * lse_stride1,
            tl.where(
                has_kv,
                (safe_max + tl.log2(tl.maximum(sum_kv, 1e-30))) * _TL_LN2,
                empty_lse,
            ),
            mask=head_mask,
        )

    if HAS_SINK:
        sink_log2 = (
            tl.load(sink_ptr + head_offs, mask=head_mask, other=-float("inf")).to(
                tl.float32
            )
            * _TL_LOG2E
        )
        max_all = tl.maximum(max_kv, sink_log2)
        kv_scale = tl.exp2(safe_max - max_all)
        inv_denom = tl.where(
            has_kv,
            kv_scale / (sum_kv * kv_scale + tl.exp2(sink_log2 - max_all)),
            0.0,
        )
    else:
        inv_denom = tl.where(has_kv, 1.0 / tl.maximum(sum_kv, 1e-30), 0.0)

    weight_dtype = weight_base.dtype.element_ty
    tl.store(
        weight_base + key_lanes_128[None, :],
        (exp_0 * inv_denom[:, None]).to(weight_dtype),
        mask=head_mask[:, None] & (key_lanes_128[None, :] < main_key_limit),
    )
    if N_EXT > 0:
        tl.store(
            weight_base + extra_key_offset + key_lanes_128[None, :],
            (exp_1 * inv_denom[:, None]).to(weight_dtype),
            mask=head_mask[:, None]
            & ((extra_key_offset + key_lanes_128)[None, :] < total_key_limit),
        )
    if N_EXT > 1:
        tl.store(
            weight_base + extra_key_offset + 128 + key_lanes_128[None, :],
            (exp_2 * inv_denom[:, None]).to(weight_dtype),
            mask=head_mask[:, None]
            & ((extra_key_offset + 128 + key_lanes_128)[None, :] < total_key_limit),
        )
    if N_EXT > 2:
        tl.store(
            weight_base + extra_key_offset + 256 + key_lanes_128[None, :],
            (exp_3 * inv_denom[:, None]).to(weight_dtype),
            mask=head_mask[:, None]
            & ((extra_key_offset + 256 + key_lanes_128)[None, :] < total_key_limit),
        )
    if N_EXT > 3:
        tl.store(
            weight_base + extra_key_offset + 384 + key_lanes_128[None, :],
            (exp_4 * inv_denom[:, None]).to(weight_dtype),
            mask=head_mask[:, None]
            & ((extra_key_offset + 384 + key_lanes_128)[None, :] < total_key_limit),
        )


@triton.jit(
    do_not_specialize=[
        "row_start",
        "H_Q",
        "SWA_BS",
        "CMP_BS",
        "SWA_ROWS",
        "WIN",
        "TOTAL_K",
    ]
)
def _sharedv_pv_v1(
    swa_ptr,
    cmp_ptr,
    phys_ptr,
    len_ptr,
    indptr,
    w_ptr,
    out_ptr,
    swa_s0,
    swa_s1,
    cmp_s0,
    cmp_s1,
    phys_s0,
    w_s0,
    w_s1,
    o_s0,
    o_s1,
    row_start,
    H_Q,
    SWA_BS,
    CMP_BS,
    SWA_ROWS,
    WIN,
    TOTAL_K,
    TWO_POOL: tl.constexpr,
    IS_RAG: tl.constexpr,
    HAS_LEN: tl.constexpr,
    IS_FP8: tl.constexpr,
    FLAT_BF16: tl.constexpr,
    EXT_NAN_SAFE: tl.constexpr,
    H_GRP: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
):
    """Unified Shared-V D-tiled PV serving batched C4A decode, gathered prefill, and paged C4A prefill.

    Loads each ``V[BK, BD]`` tile ONCE (with flat ``*512`` addressing when contiguous) before
    loading weights across 1 or 2 head halves (``3.34ms`` on 8K H=64 C4A).
    """
    db, lrow, hb = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2)
    row = row_start + lrow
    d_offs, k_lanes = db * BD + tl.arange(0, BD), tl.arange(0, BK)
    h0 = hb * (H_GRP * BH) + tl.arange(0, BH)
    hm0 = h0 < H_Q
    w0_base = w_ptr + lrow * w_s0 + h0[:, None] * w_s1
    a0 = tl.zeros((BH, BD), tl.float32)
    if H_GRP == 2:
        h1 = h0 + BH
        hm1 = h1 < H_Q
        w1_base = w_ptr + lrow * w_s0 + h1[:, None] * w_s1
        a1 = tl.zeros((BH, BD), tl.float32)

    if TWO_POOL:
        p_row = phys_ptr + lrow * phys_s0
        for pool in tl.static_range(2):
            c_ptr = swa_ptr if pool == 0 else cmp_ptr
            c_s0, c_s1, c_bs = (
                (swa_s0, swa_s1, SWA_BS) if pool == 0 else (cmp_s0, cmp_s1, CMP_BS)
            )
            k_st, k_ed = (0, WIN) if pool == 0 else (WIN, TOTAL_K)
            for ks in range(k_st, k_ed, BK):
                kp = ks + k_lanes
                in_r = kp < k_ed
                tok = tl.load(p_row + kp, mask=in_r, other=-1)
                valid = in_r & (tok >= 0)
                if IS_FP8:
                    safe = tl.where(valid, tok, 0)
                    blk = safe // c_bs
                    pos = safe - blk * c_bs
                    d64 = tl.arange(0, 64)
                    bb = c_ptr + blk.to(tl.int64) * c_s0
                    tb, sb = (
                        bb + pos.to(tl.int64) * _FP8_TOK_B,
                        bb + c_bs * _FP8_TOK_B + pos.to(tl.int64) * _FP8_SC_B,
                    )
                    w0_f = tl.load(
                        w0_base + kp[None, :],
                        mask=hm0[:, None] & in_r[None, :],
                        other=0.0,
                    )
                    if db < 7:
                        v_bf, sc_f = _load_fp8_chunk_584(tb, sb, valid, db, d64)
                        a0 = tl.dot((w0_f * sc_f[None, :]).to(tl.bfloat16), v_bf, a0)
                        if H_GRP == 2:
                            w1_f = tl.load(
                                w1_base + kp[None, :],
                                mask=hm1[:, None] & in_r[None, :],
                                other=0.0,
                            )
                            a1 = tl.dot(
                                (w1_f * sc_f[None, :]).to(tl.bfloat16), v_bf, a1
                            )
                    else:
                        vr = _load_fp8_rope_584(
                            tb, valid, d64, EXT_NAN_SAFE and (pool == 1)
                        )
                        a0 = tl.dot(w0_f.to(tl.bfloat16), vr, a0)
                        if H_GRP == 2:
                            w1_f = tl.load(
                                w1_base + kp[None, :],
                                mask=hm1[:, None] & in_r[None, :],
                                other=0.0,
                            )
                            a1 = tl.dot(w1_f.to(tl.bfloat16), vr, a1)
                else:
                    if FLAT_BF16:
                        v = tl.load(
                            c_ptr + tok[:, None].to(tl.int64) * 512 + d_offs[None, :],
                            mask=tok[:, None] >= 0,
                            other=0.0,
                        )
                    else:
                        safe = tl.where(valid, tok, 0)
                        blk = safe // c_bs
                        v = tl.load(
                            c_ptr
                            + blk.to(tl.int64)[:, None] * c_s0
                            + (safe - blk * c_bs).to(tl.int64)[:, None] * c_s1
                            + d_offs[None, :],
                            mask=valid[:, None],
                            other=0.0,
                        )
                    if EXT_NAN_SAFE and (pool == 1):
                        v = _zero_nan(v)
                    w0 = tl.load(
                        w0_base + kp[None, :],
                        mask=hm0[:, None] & in_r[None, :],
                        other=0.0,
                    ).to(c_ptr.dtype.element_ty)
                    a0 = tl.dot(w0, v, a0)
                    if H_GRP == 2:
                        w1 = tl.load(
                            w1_base + kp[None, :],
                            mask=hm1[:, None] & in_r[None, :],
                            other=0.0,
                        ).to(c_ptr.dtype.element_ty)
                        a1 = tl.dot(w1, v, a1)
                tl.debug_barrier()
    else:
        if IS_RAG:
            ks_r = tl.load(indptr + row)
            k_len, idx_base = tl.load(indptr + row + 1) - ks_r, phys_ptr + ks_r.to(
                tl.int64
            )
        else:
            k_len = tl.minimum(tl.load(len_ptr + row), TOTAL_K) if HAS_LEN else TOTAL_K
            idx_base = phys_ptr + row * phys_s0
        for ks in range(0, k_len, BK):
            kp = ks + k_lanes
            in_r = kp < k_len
            tok = tl.load(idx_base + kp, mask=in_r, other=-1)
            valid = in_r & (tok >= 0) & (tok < SWA_ROWS)
            v = tl.load(
                swa_ptr
                + tl.where(valid, tok, 0).to(tl.int64)[:, None] * swa_s0
                + d_offs[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            w0 = tl.load(
                w0_base + kp[None, :], mask=hm0[:, None] & in_r[None, :], other=0.0
            ).to(swa_ptr.dtype.element_ty)
            a0 = tl.dot(w0, v, a0)
            if H_GRP == 2:
                w1 = tl.load(
                    w1_base + kp[None, :], mask=hm1[:, None] & in_r[None, :], other=0.0
                ).to(swa_ptr.dtype.element_ty)
                a1 = tl.dot(w1, v, a1)
            tl.debug_barrier()

    tl.store(
        out_ptr + row * o_s0 + h0[:, None] * o_s1 + d_offs[None, :],
        a0.to(out_ptr.dtype.element_ty),
        mask=hm0[:, None],
    )
    if H_GRP == 2:
        tl.store(
            out_ptr + row * o_s0 + h1[:, None] * o_s1 + d_offs[None, :],
            a1.to(out_ptr.dtype.element_ty),
            mask=hm1[:, None],
        )


def _launch_sharedv_pv(
    swa_c,
    cmp_c,
    phys,
    len_t,
    indptr,
    w_buf,
    out,
    rs,
    nr,
    H,
    swa_bs,
    cmp_bs,
    swa_rows,
    win,
    total_k,
    two_pool,
    is_rag,
    has_len,
    is_fp8,
    ext_nan,
    mma,
):
    bd = 64 if is_fp8 else 128
    h_grp, bh = (2, 32) if H >= 64 else (1, min(32, max(16, _np2(H))))
    flat = two_pool and (not is_fp8) and swa_c.is_contiguous() and cmp_c.is_contiguous()
    p_s0 = 0 if is_rag else phys.stride(0)
    _sharedv_pv_v1[(512 // bd, nr, triton.cdiv(H, h_grp * bh))](
        swa_c,
        cmp_c,
        phys,
        len_t,
        indptr,
        w_buf,
        out,
        swa_c.stride(0),
        swa_c.stride(1) if swa_c.ndim >= 2 else 0,
        cmp_c.stride(0),
        cmp_c.stride(1) if cmp_c.ndim >= 2 else 0,
        p_s0,
        w_buf.stride(0),
        w_buf.stride(1),
        out.stride(0),
        out.stride(1),
        rs,
        H,
        swa_bs,
        cmp_bs,
        swa_rows,
        win,
        total_k,
        TWO_POOL=two_pool,
        IS_RAG=is_rag,
        HAS_LEN=has_len,
        IS_FP8=is_fp8,
        FLAT_BF16=flat,
        EXT_NAN_SAFE=ext_nan,
        H_GRP=h_grp,
        BH=bh,
        BK=32,
        BD=bd,
        num_warps=4,
        **mma,
    )


# ---------------------------------------------------------------------------
# Engine 1: Decode (Direct batched + 2-stage C4A batched + TLE split-KV)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=["swa_rows", "ext_rows", "swa_w", "ext_w", "scale_log2", "H_Q"]
)
def _decode_direct_v1_kernel(
    q_ptr,
    swa_ptr,
    ext_ptr,
    swa_idx_ptr,
    swa_len_ptr,
    ext_idx_ptr,
    ext_len_ptr,
    sink_ptr,
    out_ptr,
    lse_ptr,
    q_s0,
    q_s1,
    swa_s0,
    swa_s1,
    ext_s0,
    ext_s1,
    swa_idx_s0,
    ext_idx_s0,
    o_s0,
    o_s1,
    lse_s0,
    lse_s1,
    swa_bs,
    ext_bs,
    swa_rows,
    ext_rows,
    swa_w,
    ext_w,
    scale_log2,
    H_Q,
    HAS_EXT: tl.constexpr,
    IS_FP8: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    EXT_NAN_SAFE: tl.constexpr,
    BH: tl.constexpr,
    SWA_K: tl.constexpr,
    EXT_K: tl.constexpr,
):
    """Single-kernel zero-scratch direct-output batched decode (SWA & C128A, BF16 & FP8)."""
    row, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    h_offs = hb * BH + tl.arange(0, BH)
    h_mask = h_offs < H_Q
    q_base, o_base = (
        q_ptr + row * q_s0 + h_offs[:, None] * q_s1,
        out_ptr + row * o_s0 + h_offs[:, None] * o_s1,
    )

    k0 = tl.arange(0, SWA_K)
    sl0 = tl.minimum(tl.load(swa_len_ptr + row), swa_w)
    i0 = tl.load(swa_idx_ptr + row * swa_idx_s0 + k0, mask=k0 < sl0, other=-1)
    v0 = (k0 < sl0) & (i0 >= 0) & (i0 < swa_rows)
    s0 = tl.where(v0, i0, 0)
    b0, p0 = s0 // swa_bs, s0 - (s0 // swa_bs) * swa_bs

    sc0 = _qk_dot_paged(
        q_base,
        swa_ptr,
        b0,
        p0,
        v0,
        h_mask,
        swa_s0,
        swa_s1,
        swa_bs,
        tl.zeros((BH, SWA_K), tl.float32),
        IS_FP8,
        64,
        1,
        False,
        False,
    )
    sc0 = tl.where(v0[None, :], sc0 * scale_log2, -float("inf"))
    m_kv = tl.max(sc0, axis=1)
    if HAS_EXT:
        k1 = tl.arange(0, EXT_K)
        sl1 = tl.minimum(tl.load(ext_len_ptr + row), ext_w)
        i1 = tl.load(ext_idx_ptr + row * ext_idx_s0 + k1, mask=k1 < sl1, other=-1)
        v1 = (k1 < sl1) & (i1 >= 0) & (i1 < ext_rows)
        s1 = tl.where(v1, i1, 0)
        b1, p1 = s1 // ext_bs, s1 - (s1 // ext_bs) * ext_bs
        sc1 = _qk_dot_paged(
            q_base,
            ext_ptr,
            b1,
            p1,
            v1,
            h_mask,
            ext_s0,
            ext_s1,
            ext_bs,
            tl.zeros((BH, EXT_K), tl.float32),
            IS_FP8,
            64,
            1,
            EXT_NAN_SAFE,
            False,
        )
        sc1 = tl.where(v1[None, :], sc1 * scale_log2, -float("inf"))
        m_kv = tl.maximum(m_kv, tl.max(sc1, axis=1))

    has_kv = m_kv != -float("inf")
    m_s = tl.where(has_kv, m_kv, 0.0)
    e0 = tl.exp2(sc0 - m_s[:, None])
    sum_kv = tl.sum(e0, axis=1)
    if HAS_EXT:
        e1 = tl.exp2(sc1 - m_s[:, None])
        sum_kv += tl.sum(e1, axis=1)
    if WRITE_LSE:
        tl.store(
            lse_ptr + row * lse_s0 + h_offs * lse_s1,
            tl.where(
                has_kv,
                (m_s + tl.log2(tl.maximum(sum_kv, 1e-30))) * _TL_LN2,
                -float("inf"),
            ),
            mask=h_mask,
        )
    if HAS_SINK:
        sink = (
            tl.load(sink_ptr + h_offs, mask=h_mask, other=-float("inf")).to(tl.float32)
            * _TL_LOG2E
        )
        m_all = tl.maximum(m_kv, sink)
        sk = tl.exp2(m_s - m_all)
        inv = tl.where(has_kv, sk / (sum_kv * sk + tl.exp2(sink - m_all)), 0.0)
    else:
        inv = tl.where(has_kv, 1.0 / tl.maximum(sum_kv, 1e-30), 0.0)

    w0_f = e0 * inv[:, None]
    if HAS_EXT:
        w1_f = e1 * inv[:, None]
    if IS_FP8:
        d64 = tl.arange(0, 64)
        bb0 = swa_ptr + b0.to(tl.int64) * swa_s0
        tb0, sb0 = (
            bb0 + p0.to(tl.int64) * _FP8_TOK_B,
            bb0 + swa_bs * _FP8_TOK_B + p0.to(tl.int64) * _FP8_SC_B,
        )
        if HAS_EXT:
            bb1 = ext_ptr + b1.to(tl.int64) * ext_s0
            tb1, sb1 = (
                bb1 + p1.to(tl.int64) * _FP8_TOK_B,
                bb1 + ext_bs * _FP8_TOK_B + p1.to(tl.int64) * _FP8_SC_B,
            )
        for ch in range(0, 7):
            v_bf0, sc_f0 = _load_fp8_chunk_584(tb0, sb0, v0, ch, d64)
            acc = tl.dot((w0_f * sc_f0[None, :]).to(tl.bfloat16), v_bf0)
            tl.debug_barrier()
            if HAS_EXT:
                v_bf1, sc_f1 = _load_fp8_chunk_584(tb1, sb1, v1, ch, d64)
                acc = tl.dot((w1_f * sc_f1[None, :]).to(tl.bfloat16), v_bf1, acc)
                tl.debug_barrier()
            tl.store(
                o_base + ch * 64 + d64[None, :],
                acc.to(out_ptr.dtype.element_ty),
                mask=h_mask[:, None],
            )
        vr0 = _load_fp8_rope_584(tb0, v0, d64, False)
        acc = tl.dot(w0_f.to(tl.bfloat16), vr0)
        tl.debug_barrier()
        if HAS_EXT:
            vr1 = _load_fp8_rope_584(tb1, v1, d64, EXT_NAN_SAFE)
            acc = tl.dot(w1_f.to(tl.bfloat16), vr1, acc)
            tl.debug_barrier()
        tl.store(
            o_base + 448 + d64[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=h_mask[:, None],
        )
    else:
        w0, ptrs0 = (
            w0_f.to(q_ptr.dtype.element_ty),
            swa_ptr + b0.to(tl.int64) * swa_s0 + p0.to(tl.int64) * swa_s1,
        )
        if HAS_EXT:
            w1, ptrs1 = (
                w1_f.to(q_ptr.dtype.element_ty),
                ext_ptr + b1.to(tl.int64) * ext_s0 + p1.to(tl.int64) * ext_s1,
            )
        for voff in range(0, 512, 128):
            vd = voff + tl.arange(0, 128)
            vv0 = tl.load(ptrs0[:, None] + vd[None, :], mask=v0[:, None])
            vv0 = tl.where(v0[:, None], vv0, tl.zeros_like(vv0))
            acc = tl.dot(w0, vv0)
            tl.debug_barrier()
            if HAS_EXT:
                vv1 = tl.load(ptrs1[:, None] + vd[None, :], mask=v1[:, None])
                vv1 = tl.where(v1[:, None], vv1, tl.zeros_like(vv1))
                acc = tl.dot(w1, _zero_nan(vv1) if EXT_NAN_SAFE else vv1, acc)
                tl.debug_barrier()
            tl.store(
                o_base + vd[None, :],
                acc.to(out_ptr.dtype.element_ty),
                mask=h_mask[:, None],
            )


@triton.jit
def _load_dec_ext_blk(
    ext_ptr,
    ext_s0,
    ext_s1,
    ext_bs,
    ext_rows,
    ext_idx,
    ext_idx_s0,
    p_row,
    row,
    hb,
    e_len,
    swa_w,
    total_k,
    k128,
    ci: tl.constexpr,
):
    kp = ci * 128 + k128
    in_r = kp < e_len
    slot = tl.load(ext_idx + row * ext_idx_s0 + kp, mask=in_r, other=-1)
    v = in_r & (slot >= 0) & (slot < ext_rows)
    if hb == 0:
        tl.store(p_row + swa_w + kp, tl.where(v, slot, -1), mask=(swa_w + kp) < total_k)
    safe = tl.where(v, slot, 0)
    blk = safe // ext_bs
    return (
        ext_ptr
        + blk.to(tl.int64) * ext_s0
        + (safe - blk * ext_bs).to(tl.int64) * ext_s1,
        v,
        tl.max(v.to(tl.int32), axis=0) != 0,
    )


@triton.jit(
    do_not_specialize=[
        "swa_rows",
        "ext_rows",
        "swa_w",
        "ext_w",
        "total_k",
        "scale_log2",
        "H_Q",
    ]
)
def _decode_c4a_qk_1pass_v1(
    q_ptr,
    swa_ptr,
    ext_ptr,
    swa_idx,
    swa_len_ptr,
    ext_idx,
    ext_len_ptr,
    sink_ptr,
    w_ptr,
    phys_ptr,
    lse_ptr,
    q_s0,
    q_s1,
    swa_s0,
    swa_s1,
    ext_s0,
    ext_s1,
    swa_idx_s0,
    ext_idx_s0,
    w_s0,
    w_s1,
    lse_s0,
    lse_s1,
    swa_bs,
    ext_bs,
    swa_rows,
    ext_rows,
    swa_w,
    ext_w,
    total_k,
    scale_log2,
    H_Q,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    EXT_NAN_SAFE: tl.constexpr,
    BH: tl.constexpr,
    N_EXT: tl.constexpr,
):
    """1-pass coalesced batched BF16 C4A decode QK delegating softmax to ``_qk_5blk_softmax_store``."""
    row, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    h_offs, k128 = hb * BH + tl.arange(0, BH), tl.arange(0, 128)
    h_mask = h_offs < H_Q
    p_row = phys_ptr + row * total_k

    s_len, e_len = tl.minimum(tl.load(swa_len_ptr + row), swa_w), tl.minimum(
        tl.load(ext_len_ptr + row), ext_w
    )
    i0 = tl.load(swa_idx + row * swa_idx_s0 + k128, mask=k128 < s_len, other=-1)
    v0 = (k128 < s_len) & (i0 >= 0) & (i0 < swa_rows)
    if hb == 0:
        tl.store(p_row + k128, tl.where(v0, i0, -1), mask=k128 < swa_w)
    sf0 = tl.where(v0, i0, 0)
    b0 = sf0 // swa_bs
    key_ptrs_0, blk_active_0 = (
        swa_ptr + b0.to(tl.int64) * swa_s0 + (sf0 - b0 * swa_bs).to(tl.int64) * swa_s1,
        tl.max(v0.to(tl.int32), axis=0) != 0,
    )
    key_valid_0 = v0

    key_ptrs_1, key_valid_1, blk_active_1 = (
        _load_dec_ext_blk(
            ext_ptr,
            ext_s0,
            ext_s1,
            ext_bs,
            ext_rows,
            ext_idx,
            ext_idx_s0,
            p_row,
            row,
            hb,
            e_len,
            swa_w,
            total_k,
            k128,
            0,
        )
        if N_EXT > 0
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_2, key_valid_2, blk_active_2 = (
        _load_dec_ext_blk(
            ext_ptr,
            ext_s0,
            ext_s1,
            ext_bs,
            ext_rows,
            ext_idx,
            ext_idx_s0,
            p_row,
            row,
            hb,
            e_len,
            swa_w,
            total_k,
            k128,
            1,
        )
        if N_EXT > 1
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_3, key_valid_3, blk_active_3 = (
        _load_dec_ext_blk(
            ext_ptr,
            ext_s0,
            ext_s1,
            ext_bs,
            ext_rows,
            ext_idx,
            ext_idx_s0,
            p_row,
            row,
            hb,
            e_len,
            swa_w,
            total_k,
            k128,
            2,
        )
        if N_EXT > 2
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_4, key_valid_4, blk_active_4 = (
        _load_dec_ext_blk(
            ext_ptr,
            ext_s0,
            ext_s1,
            ext_bs,
            ext_rows,
            ext_idx,
            ext_idx_s0,
            p_row,
            row,
            hb,
            e_len,
            swa_w,
            total_k,
            k128,
            3,
        )
        if N_EXT > 3
        else (key_ptrs_0, key_valid_0, False)
    )

    _qk_5blk_softmax_store(
        q_ptr + row * q_s0 + h_offs[:, None] * q_s1,
        w_ptr + row * w_s0 + h_offs[:, None] * w_s1,
        sink_ptr,
        lse_ptr,
        lse_ptr,
        row,
        h_offs,
        h_mask,
        key_ptrs_0,
        key_valid_0,
        blk_active_0,
        key_ptrs_1,
        key_valid_1,
        blk_active_1,
        key_ptrs_2,
        key_valid_2,
        blk_active_2,
        key_ptrs_3,
        key_valid_3,
        blk_active_3,
        key_ptrs_4,
        key_valid_4,
        blk_active_4,
        0,
        lse_s0,
        lse_s1,
        scale_log2,
        swa_w,
        swa_w,
        total_k,
        k128,
        BH,
        N_EXT,
        HAS_SINK,
        WRITE_LSE,
        False,
        EXT_NAN_SAFE,
    )


@triton.jit(
    do_not_specialize=[
        "swa_rows",
        "ext_rows",
        "swa_w",
        "ext_w",
        "total_k",
        "scale_log2",
        "H_Q",
    ]
)
def _decode_c4a_qk_general_v1(
    q_ptr,
    swa_ptr,
    ext_ptr,
    swa_idx_ptr,
    swa_len_ptr,
    ext_idx_ptr,
    ext_len_ptr,
    sink_ptr,
    w_ptr,
    phys_ptr,
    lse_ptr,
    q_s0,
    q_s1,
    swa_s0,
    swa_s1,
    ext_s0,
    ext_s1,
    swa_idx_s0,
    ext_idx_s0,
    w_s0,
    w_s1,
    lse_s0,
    lse_s1,
    swa_bs,
    ext_bs,
    swa_rows,
    ext_rows,
    swa_w,
    ext_w,
    total_k,
    scale_log2,
    H_Q,
    HAS_EXT: tl.constexpr,
    IS_FP8: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    EXT_NAN_SAFE: tl.constexpr,
    BH: tl.constexpr,
    CK: tl.constexpr,
):
    """Generalized coalesced QK + softmax for batched FP8 or >640-key decode."""
    row, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    h_offs, k_lanes = hb * BH + tl.arange(0, BH), tl.arange(0, CK)
    h_mask = h_offs < H_Q
    q_base, w_base, p_row = (
        q_ptr + row * q_s0 + h_offs[:, None] * q_s1,
        w_ptr + row * w_s0 + h_offs[:, None] * w_s1,
        phys_ptr + row * total_k,
    )
    s_len = tl.minimum(tl.load(swa_len_ptr + row), swa_w)
    e_len = tl.minimum(tl.load(ext_len_ptr + row), ext_w) if HAS_EXT else 0
    n_swa = tl.cdiv(swa_w, CK)
    n_tot = n_swa + (tl.cdiv(ext_w, CK) if HAS_EXT else 0)
    m_kv, sum_kv = tl.full((BH,), -float("inf"), tl.float32), tl.zeros(
        (BH,), tl.float32
    )

    for c in range(0, n_tot):
        is_ext = HAS_EXT & (c >= n_swa)
        kp = (c - n_swa) * CK + k_lanes if is_ext else c * CK + k_lanes
        out_k, k_lim = (swa_w + kp) if is_ext else kp, total_k if is_ext else swa_w
        if is_ext:
            in_r = kp < e_len
            slot = tl.load(ext_idx_ptr + row * ext_idx_s0 + kp, mask=in_r, other=-1)
            valid = in_r & (slot >= 0) & (slot < ext_rows)
            c_ptr, c_s0, c_s1, c_bs = ext_ptr, ext_s0, ext_s1, ext_bs
        else:
            in_r = kp < s_len
            slot = tl.load(swa_idx_ptr + row * swa_idx_s0 + kp, mask=in_r, other=-1)
            valid = in_r & (slot >= 0) & (slot < swa_rows)
            c_ptr, c_s0, c_s1, c_bs = swa_ptr, swa_s0, swa_s1, swa_bs
        if hb == 0:
            tl.store(p_row + out_k, tl.where(valid, slot, -1), mask=out_k < k_lim)
        sc = tl.zeros((BH, CK), tl.float32)
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            safe = tl.where(valid, slot, 0)
            blk = safe // c_bs
            sc = _qk_dot_paged(
                q_base,
                c_ptr,
                blk,
                safe - blk * c_bs,
                valid,
                h_mask,
                c_s0,
                c_s1,
                c_bs,
                sc,
                IS_FP8,
                64,
                1,
                EXT_NAN_SAFE,
                True,
            )
        sc = tl.where(valid[None, :], sc * scale_log2, -float("inf"))
        mn = tl.maximum(m_kv, tl.max(sc, axis=1))
        sh = tl.where(mn == -float("inf"), 0.0, mn)
        sum_kv = sum_kv * tl.exp2(m_kv - sh) + tl.sum(tl.exp2(sc - sh[:, None]), axis=1)
        m_kv = mn
        tl.store(
            w_base + out_k[None, :], sc, mask=h_mask[:, None] & (out_k[None, :] < k_lim)
        )

    has_kv = (m_kv != -float("inf")) & (sum_kv > 0.0)
    m_s = tl.where(has_kv, m_kv, 0.0)
    if WRITE_LSE:
        tl.store(
            lse_ptr + row * lse_s0 + h_offs * lse_s1,
            tl.where(
                has_kv,
                (m_s + tl.log2(tl.maximum(sum_kv, 1e-30))) * _TL_LN2,
                -float("inf"),
            ),
            mask=h_mask,
        )
    if HAS_SINK:
        sink = (
            tl.load(sink_ptr + h_offs, mask=h_mask, other=-float("inf")).to(tl.float32)
            * _TL_LOG2E
        )
        m_all = tl.maximum(m_kv, sink)
        lse_all = m_all + tl.log2(sum_kv * tl.exp2(m_s - m_all) + tl.exp2(sink - m_all))
    else:
        lse_all = m_s + tl.log2(tl.maximum(sum_kv, 1e-30))
    for c in range(0, n_tot):
        is_e = HAS_EXT & (c >= n_swa)
        out_k = (swa_w + (c - n_swa) * CK + k_lanes) if is_e else (c * CK + k_lanes)
        k_lim = total_k if is_e else swa_w
        mk = h_mask[:, None] & (out_k[None, :] < k_lim)
        tl.store(
            w_base + out_k[None, :],
            tl.where(
                has_kv[:, None],
                tl.exp2(
                    tl.load(w_base + out_k[None, :], mask=mk, other=-float("inf"))
                    - lse_all[:, None]
                ),
                0.0,
            ),
            mask=mk,
        )


@triton.jit
def _store_partial_tle(
    p_val,
    stat_base,
    h_base,
    h_lane,
    d_off,
    d_vec,
    tile,
    H_Q,
    HEADS: tl.constexpr,
    BM: tl.constexpr,
    DW: tl.constexpr,
):
    """Store ``[HEADS, DW]`` partial tile, slicing with FlagTree TLE ``extract_tile`` when ``HEADS < BM``."""
    if HEADS == BM:
        h = h_base + h_lane
        tl.store(
            p_val + (stat_base + h)[:, None] * 512 + d_off + d_vec[None, :],
            tile,
            mask=(h < H_Q)[:, None],
        )
    else:
        ah = h_base + tl.arange(0, HEADS)
        tl.store(
            p_val + (stat_base + ah)[:, None] * 512 + d_off + d_vec[None, :],
            extract_tile(tile, (0, 0), (HEADS, DW)),
            mask=(ah < H_Q)[:, None],
        )


@triton.jit(
    do_not_specialize=[
        "swa_rows",
        "ext_rows",
        "swa_w",
        "ext_w",
        "scale_log2",
        "H_Q",
        "SPLITS",
    ]
)
def _decode_split_v1_kernel(
    q_ptr,
    swa_ptr,
    ext_ptr,
    swa_idx_ptr,
    swa_len_ptr,
    swa_indptr,
    ext_idx_ptr,
    ext_len_ptr,
    ext_indptr,
    p_val,
    p_max,
    p_sum,
    q_s0,
    q_s1,
    swa_s0,
    swa_s1,
    ext_s0,
    ext_s1,
    swa_idx_s0,
    ext_idx_s0,
    swa_bs,
    ext_bs,
    swa_rows,
    ext_rows,
    swa_w,
    ext_w,
    scale_log2,
    H_Q,
    SPLITS,
    HAS_EXT: tl.constexpr,
    IS_FP8: tl.constexpr,
    SWA_RAG: tl.constexpr,
    EXT_RAG: tl.constexpr,
    EXT_NAN_SAFE: tl.constexpr,
    HEADS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BD_QK: tl.constexpr,
    MULTI_TILE: tl.constexpr,
):
    """Zero-spill split-KV decode with FlagTree TLE ``extract_tile`` and single-tile fast path."""
    row, h_base, sp = (
        tl.program_id(0).to(tl.int64),
        tl.program_id(1) * HEADS,
        tl.program_id(2),
    )
    h_lane, k_lanes = tl.arange(0, BM), tl.arange(0, BK)
    h_offs = h_base + h_lane
    h_mask = (h_lane < HEADS) & (h_offs < H_Q)

    s_st = tl.load(swa_indptr + row) if SWA_RAG else 0
    s_len = (
        (tl.load(swa_indptr + row + 1) - s_st)
        if SWA_RAG
        else tl.minimum(tl.load(swa_len_ptr + row), swa_w)
    )
    e_st = (tl.load(ext_indptr + row) if EXT_RAG else 0) if HAS_EXT else 0
    e_len = (
        (
            (tl.load(ext_indptr + row + 1) - e_st)
            if EXT_RAG
            else tl.minimum(tl.load(ext_len_ptr + row), ext_w)
        )
        if HAS_EXT
        else 0
    )

    swa_t = tl.cdiv(s_len, BK)
    tot_t = swa_t + (tl.cdiv(e_len, BK) if HAS_EXT else 0)
    if not MULTI_TILE:
        t_st, t_ed = sp, tl.where(sp < tot_t, sp + 1, sp)
    else:
        tps = tl.cdiv(tot_t, SPLITS)
        t_st, t_ed = sp * tps, tl.minimum(tot_t, (sp + 1) * tps)
    stat_base = (row * SPLITS + sp) * H_Q
    if t_st >= t_ed:
        tl.store(p_max + stat_base + h_offs, -float("inf"), mask=h_mask)
        tl.store(p_sum + stat_base + h_offs, 0.0, mask=h_mask)
        return

    q_base, pv_base = (
        q_ptr + row * q_s0 + h_offs[:, None] * q_s1,
        p_val + (stat_base + h_offs)[:, None] * 512,
    )
    d64, d256 = tl.arange(0, 64), tl.arange(0, 256)
    row_max, row_sum = tl.full((BM,), -float("inf"), tl.float32), tl.zeros(
        (BM,), tl.float32
    )

    for t in range(t_st, t_ed):
        is_ext = HAS_EXT & (t >= swa_t)
        kp = tl.where(is_ext, t - swa_t, t) * BK + k_lanes
        in_r = kp < tl.where(is_ext, e_len, s_len)
        si = tl.load(
            swa_idx_ptr
            + ((s_st + kp).to(tl.int64) if SWA_RAG else row * swa_idx_s0 + kp),
            mask=in_r & (~is_ext),
            other=-1,
        )
        if HAS_EXT:
            ei = tl.load(
                ext_idx_ptr
                + ((e_st + kp).to(tl.int64) if EXT_RAG else row * ext_idx_s0 + kp),
                mask=in_r & is_ext,
                other=-1,
            )
            slot = tl.where(is_ext, ei, si)
        else:
            slot = si
        valid = in_r & (slot >= 0) & (slot < tl.where(is_ext, ext_rows, swa_rows))
        safe = tl.where(valid, slot, 0)
        c_bs = tl.where(is_ext, ext_bs, swa_bs)
        c_s0, c_s1, c_ptr = (
            tl.where(is_ext, ext_s0, swa_s0),
            tl.where(is_ext, ext_s1, swa_s1),
            tl.where(is_ext, ext_ptr, swa_ptr),
        )
        blk = safe // c_bs
        pos = safe - blk * c_bs

        dot = _qk_dot_paged(
            q_base,
            c_ptr,
            blk,
            pos,
            valid,
            h_mask,
            c_s0,
            c_s1,
            c_bs,
            tl.zeros((BM, BK), tl.float32),
            IS_FP8,
            BD_QK,
            1,
            EXT_NAN_SAFE,
            True,
        )
        sc = tl.where(valid[None, :], dot * scale_log2, -float("inf"))
        m_new = tl.maximum(row_max, tl.max(sc, axis=1))
        sh = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha, prob = tl.exp2(row_max - sh), tl.exp2(sc - sh[:, None])
        row_sum = (
            tl.sum(prob, axis=1)
            if not MULTI_TILE
            else row_sum * alpha + tl.sum(prob, axis=1)
        )
        first = (not MULTI_TILE) or (t == t_st)

        if IS_FP8:
            bb = c_ptr + blk.to(tl.int64) * c_s0
            tb, sb = (
                bb + pos.to(tl.int64) * _FP8_TOK_B,
                bb + c_bs.to(tl.int64) * _FP8_TOK_B + pos.to(tl.int64) * _FP8_SC_B,
            )
            for ch in range(0, 7):
                v_bf, sc_f = _load_fp8_chunk_584(tb, sb, valid, ch, d64)
                tile = tl.dot((prob * sc_f[None, :]).to(tl.bfloat16), v_bf)
                tl.debug_barrier()
                if not first:
                    tile += (
                        tl.load(
                            pv_base + ch * 64 + d64[None, :],
                            mask=h_mask[:, None],
                            other=0.0,
                        )
                        * alpha[:, None]
                    )
                _store_partial_tle(
                    p_val,
                    stat_base,
                    h_base,
                    h_lane,
                    ch * 64,
                    d64,
                    tile,
                    H_Q,
                    HEADS,
                    BM,
                    64,
                )
            vr = _load_fp8_rope_584(tb, valid, d64, EXT_NAN_SAFE)
            tile = tl.dot(prob.to(tl.bfloat16), vr)
            tl.debug_barrier()
            if not first:
                tile += (
                    tl.load(
                        pv_base + 448 + d64[None, :], mask=h_mask[:, None], other=0.0
                    )
                    * alpha[:, None]
                )
            _store_partial_tle(
                p_val, stat_base, h_base, h_lane, 448, d64, tile, H_Q, HEADS, BM, 64
            )
        else:
            pc = prob.to(q_ptr.dtype.element_ty)
            ptrs = c_ptr + blk.to(tl.int64) * c_s0 + pos.to(tl.int64) * c_s1
            for feat in tl.static_range(0, 512, 256):
                v = tl.load(
                    ptrs[:, None] + feat + d256[None, :], mask=valid[:, None], other=0.0
                )
                tile = tl.dot(pc, _zero_nan(v) if EXT_NAN_SAFE else v)
                if not first:
                    tile += (
                        tl.load(
                            pv_base + feat + d256[None, :],
                            mask=h_mask[:, None],
                            other=0.0,
                        )
                        * alpha[:, None]
                    )
                _store_partial_tle(
                    p_val,
                    stat_base,
                    h_base,
                    h_lane,
                    feat,
                    d256,
                    tile,
                    H_Q,
                    HEADS,
                    BM,
                    256,
                )
        row_max = m_new

    tl.store(p_max + stat_base + h_offs, row_max, mask=h_mask)
    tl.store(p_sum + stat_base + h_offs, row_sum, mask=h_mask)


def launch_decode_v1(
    q,
    swa_cache,
    extra_cache,
    has_extra,
    is_fp8,
    swa_indices,
    swa_lens,
    swa_indptr,
    swa_is_ragged,
    swa_width,
    extra_indices,
    extra_lens,
    extra_indptr,
    extra_is_ragged,
    extra_width,
    sink,
    has_sink,
    scale_log2,
    output,
    lse_out,
    nan_safe: bool = False,
):
    """Dispatch v1 decode: direct batched (SWA/C128A), 2-stage batched C4A, or TLE split-KV."""
    num_tokens, num_heads, _ = q.shape
    swa_total_rows = swa_cache.shape[0] * swa_cache.shape[1]
    extra_total_rows = extra_cache.shape[0] * extra_cache.shape[1]
    swa_idx_stride0 = 0 if swa_is_ragged else swa_indices.stride(0)
    extra_idx_stride0 = (
        0 if (not has_extra or extra_is_ragged) else extra_indices.stride(0)
    )
    extra_nan_safe = bool(nan_safe and has_extra)
    mma_opts = dict(matrix_instr_nonkdim=16, num_stages=1)
    lse_ptr_arg = lse_out if lse_out is not None else sink
    lse_stride0, lse_stride1 = (
        (lse_out.stride(0), lse_out.stride(1)) if lse_out is not None else (0, 0)
    )

    # Path A: Single-kernel zero-scratch direct-output batched decode (dense SWA & C128A)
    if (
        num_tokens >= 8
        and (not swa_is_ragged)
        and (not extra_is_ragged)
        and swa_width <= 128
        and (not has_extra or extra_width <= 128)
    ):
        head_block = min(32, max(16, _np2(num_heads)))
        num_warps = 8 if (not is_fp8 and not has_extra and num_heads <= 16) else 4
        _decode_direct_v1_kernel[(num_tokens, triton.cdiv(num_heads, head_block))](
            q,
            swa_cache,
            extra_cache,
            swa_indices,
            swa_lens,
            extra_indices,
            extra_lens,
            sink,
            output,
            lse_ptr_arg,
            q.stride(0),
            q.stride(1),
            swa_cache.stride(0),
            swa_cache.stride(1),
            extra_cache.stride(0),
            extra_cache.stride(1),
            swa_idx_stride0,
            extra_idx_stride0,
            output.stride(0),
            output.stride(1),
            lse_stride0,
            lse_stride1,
            swa_cache.shape[1],
            extra_cache.shape[1],
            swa_total_rows,
            extra_total_rows,
            swa_width,
            extra_width,
            scale_log2,
            num_heads,
            HAS_EXT=has_extra,
            IS_FP8=is_fp8,
            HAS_SINK=has_sink,
            WRITE_LSE=lse_out is not None,
            EXT_NAN_SAFE=extra_nan_safe,
            BH=head_block,
            SWA_K=max(16, _np2(swa_width)),
            EXT_K=max(16, _np2(extra_width)) if has_extra else 16,
            num_warps=num_warps,
            **mma_opts,
        )
        return

    # Path B: 2-stage coalesced batched C4A / large-K decode (1-pass BF16 weights when <=640 keys)
    if num_tokens >= 8 and (not swa_is_ragged) and (not extra_is_ragged):
        total_keys = swa_width + (extra_width if has_extra else 0)
        use_1pass = (
            (not is_fp8) and has_extra and swa_width <= 128 and extra_width <= 512
        )
        weight_buf = torch.empty(
            (num_tokens, num_heads, max(total_keys, 1)),
            dtype=q.dtype if use_1pass else torch.float32,
            device=q.device,
        )
        phys_slots = torch.empty(
            (num_tokens, max(total_keys, 1)), dtype=torch.int32, device=q.device
        )
        qk_head_block = min(64, max(16, _np2(num_heads)))
        qk_num_warps = (
            8
            if qk_head_block == 64
            else (2 if qk_head_block == 16 and use_1pass else 4)
        )
        if use_1pass:
            _decode_c4a_qk_1pass_v1[
                (num_tokens, triton.cdiv(num_heads, qk_head_block))
            ](
                q,
                swa_cache,
                extra_cache,
                swa_indices,
                swa_lens,
                extra_indices,
                extra_lens,
                sink,
                weight_buf,
                phys_slots,
                lse_ptr_arg,
                q.stride(0),
                q.stride(1),
                swa_cache.stride(0),
                swa_cache.stride(1),
                extra_cache.stride(0),
                extra_cache.stride(1),
                swa_idx_stride0,
                extra_idx_stride0,
                weight_buf.stride(0),
                weight_buf.stride(1),
                lse_stride0,
                lse_stride1,
                swa_cache.shape[1],
                extra_cache.shape[1],
                swa_total_rows,
                extra_total_rows,
                swa_width,
                extra_width,
                total_keys,
                scale_log2,
                num_heads,
                HAS_SINK=has_sink,
                WRITE_LSE=lse_out is not None,
                EXT_NAN_SAFE=extra_nan_safe,
                BH=qk_head_block,
                N_EXT=triton.cdiv(extra_width, 128),
                num_warps=qk_num_warps,
                **mma_opts,
            )
        else:
            _decode_c4a_qk_general_v1[
                (num_tokens, triton.cdiv(num_heads, qk_head_block))
            ](
                q,
                swa_cache,
                extra_cache,
                swa_indices,
                swa_lens,
                extra_indices,
                extra_lens,
                sink,
                weight_buf,
                phys_slots,
                lse_ptr_arg,
                q.stride(0),
                q.stride(1),
                swa_cache.stride(0),
                swa_cache.stride(1),
                extra_cache.stride(0),
                extra_cache.stride(1),
                swa_idx_stride0,
                extra_idx_stride0,
                weight_buf.stride(0),
                weight_buf.stride(1),
                lse_stride0,
                lse_stride1,
                swa_cache.shape[1],
                extra_cache.shape[1],
                swa_total_rows,
                extra_total_rows,
                swa_width,
                extra_width,
                total_keys,
                scale_log2,
                num_heads,
                HAS_EXT=has_extra,
                IS_FP8=is_fp8,
                HAS_SINK=has_sink,
                WRITE_LSE=lse_out is not None,
                EXT_NAN_SAFE=extra_nan_safe,
                BH=qk_head_block,
                CK=128,
                num_warps=qk_num_warps,
                **mma_opts,
            )
        _launch_sharedv_pv(
            swa_cache,
            extra_cache,
            phys_slots,
            swa_lens,
            swa_indptr,
            weight_buf,
            output,
            0,
            num_tokens,
            num_heads,
            swa_cache.shape[1],
            extra_cache.shape[1],
            swa_total_rows,
            swa_width,
            total_keys,
            True,
            False,
            False,
            is_fp8,
            extra_nan_safe,
            mma_opts,
        )
        return

    # Path C: Small-batch / ragged split-KV decode with FlagTree TLE extract_tile
    key_block = (
        32
        if (swa_width + (extra_width if has_extra else 0) > 256 or num_tokens > 1)
        else 16
    )
    qk_dim_block = (
        256
        if ((not is_fp8) and (not extra_nan_safe) and key_block == 16)
        else (128 if (not is_fp8 and not extra_nan_safe) else 64)
    )
    est_tiles = triton.cdiv(max(swa_width, 1), key_block) + (
        triton.cdiv(max(extra_width, 1), key_block) if has_extra else 0
    )
    heads_per_prog = (
        8
        if ((num_tokens <= 4 and not has_extra and num_heads >= 8) or num_heads <= 8)
        else 16
    )
    head_blocks = triton.cdiv(num_heads, heads_per_prog)
    if (
        (not swa_is_ragged)
        and (not extra_is_ragged)
        and num_tokens <= 8
        and est_tiles <= 24
    ):
        num_splits, multi_tile = max(1, est_tiles), False
    else:
        num_splits = max(
            1, min(est_tiles, 16, triton.cdiv(160, max(num_tokens * head_blocks, 1)))
        )
        multi_tile = (
            True if (swa_is_ragged or extra_is_ragged) else (est_tiles > num_splits)
        )
    partial_val = torch.empty(
        (num_tokens, num_splits, num_heads, 512), dtype=torch.float32, device=q.device
    )
    partial_max = torch.empty(
        (num_tokens, num_splits, num_heads), dtype=torch.float32, device=q.device
    )
    partial_sum = torch.empty_like(partial_max)
    _decode_split_v1_kernel[(num_tokens, head_blocks, num_splits)](
        q,
        swa_cache,
        extra_cache,
        swa_indices,
        swa_lens,
        swa_indptr,
        extra_indices,
        extra_lens,
        extra_indptr,
        partial_val,
        partial_max,
        partial_sum,
        q.stride(0),
        q.stride(1),
        swa_cache.stride(0),
        swa_cache.stride(1),
        extra_cache.stride(0),
        extra_cache.stride(1),
        swa_idx_stride0,
        extra_idx_stride0,
        swa_cache.shape[1],
        extra_cache.shape[1],
        swa_total_rows,
        extra_total_rows,
        swa_width,
        extra_width,
        scale_log2,
        num_heads,
        num_splits,
        HAS_EXT=has_extra,
        IS_FP8=is_fp8,
        SWA_RAG=swa_is_ragged,
        EXT_RAG=extra_is_ragged,
        EXT_NAN_SAFE=extra_nan_safe,
        HEADS=heads_per_prog,
        BM=16,
        BK=key_block,
        BD_QK=qk_dim_block,
        MULTI_TILE=multi_tile,
        num_warps=2 if not multi_tile else 4,
        **mma_opts,
    )
    merge_lse_ptr = lse_out if lse_out is not None else partial_max
    merge_dim_block, merge_warps = (256, 1) if num_splits <= 12 else (512, 2)
    _merge_split_attention[(num_tokens, num_heads, 512 // merge_dim_block)](
        partial_val,
        partial_max,
        partial_sum,
        sink,
        output,
        merge_lse_ptr,
        output.stride(0),
        output.stride(1),
        merge_lse_ptr.stride(0),
        merge_lse_ptr.stride(1),
        num_heads,
        num_splits,
        HAS_SINK=has_sink,
        WRITE_LSE=lse_out is not None,
        B_SP=_np2(num_splits),
        BD=merge_dim_block,
        num_warps=merge_warps,
    )


# ---------------------------------------------------------------------------
# Engine 2: Gathered Sparse Prefill (rocm_sparse_attn_prefill / flash_mla_sparse_fwd)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["scale_log2", "S_KV", "H_Q", "TOPK"])
def _prefill_gathered_direct_v1(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    indptr,
    sink_ptr,
    out_ptr,
    max_ptr,
    lse_ptr,
    q_s0,
    q_s1,
    kv_s0,
    idx_s0,
    o_s0,
    o_s1,
    m_s0,
    l_s0,
    scale_log2,
    S_KV,
    H_Q,
    TOPK,
    HAS_LEN: tl.constexpr,
    IS_RAG: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_STATS: tl.constexpr,
    HAS_K1: tl.constexpr,
    BH: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    BVD: tl.constexpr,
):
    """Single-kernel D-tiled gathered prefill for <=256 keys (zero scratch, arbitrary H)."""
    row, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    h_offs = hb * BH + tl.arange(0, BH)
    h_mask = h_offs < H_Q
    q_base, o_base = (
        q_ptr + row * q_s0 + h_offs[:, None] * q_s1,
        out_ptr + row * o_s0 + h_offs[:, None] * o_s1,
    )
    if IS_RAG:
        ks = tl.load(indptr + row)
        k_len, idx_base = tl.load(indptr + row + 1) - ks, idx_ptr + ks.to(tl.int64)
    else:
        k_len = tl.minimum(tl.load(len_ptr + row), TOPK) if HAS_LEN else TOPK
        idx_base = idx_ptr + row * idx_s0

    l0 = tl.arange(0, K0)
    i0 = tl.load(idx_base + l0, mask=l0 < k_len, other=-1)
    v0 = (l0 < k_len) & (i0 >= 0) & (i0 < S_KV)
    p0, sc0 = kv_ptr + tl.where(v0, i0, 0).to(tl.int64) * kv_s0, tl.zeros(
        (BH, K0), tl.float32
    )
    if HAS_K1:
        l1 = K0 + tl.arange(0, K1)
        i1 = tl.load(idx_base + l1, mask=l1 < k_len, other=-1)
        v1 = (l1 < k_len) & (i1 >= 0) & (i1 < S_KV)
        p1, sc1 = kv_ptr + tl.where(v1, i1, 0).to(tl.int64) * kv_s0, tl.zeros(
            (BH, K1), tl.float32
        )

    for off in tl.range(0, 512, 64, loop_unroll_factor=1 if HAS_K1 else 2):
        d = off + tl.arange(0, 64)
        qc = tl.load(q_base + d[None, :], mask=h_mask[:, None], other=0.0)
        sc0 = tl.dot(
            qc, tl.load(p0[None, :] + d[:, None], mask=v0[None, :], other=0.0), sc0
        )
        tl.debug_barrier()
        if HAS_K1:
            sc1 = tl.dot(
                qc, tl.load(p1[None, :] + d[:, None], mask=v1[None, :], other=0.0), sc1
            )
            tl.debug_barrier()

    sc0 = tl.where(v0[None, :], sc0 * scale_log2, -float("inf"))
    m_kv = tl.max(sc0, axis=1)
    if HAS_K1:
        sc1 = tl.where(v1[None, :], sc1 * scale_log2, -float("inf"))
        m_kv = tl.maximum(m_kv, tl.max(sc1, axis=1))
    has_kv = m_kv != -float("inf")
    m_s = tl.where(has_kv, m_kv, 0.0)
    e0 = tl.exp2(sc0 - m_s[:, None])
    sum_kv = tl.sum(e0, axis=1)
    if HAS_K1:
        e1 = tl.exp2(sc1 - m_s[:, None])
        sum_kv += tl.sum(e1, axis=1)
    if WRITE_STATS:
        tl.store(
            max_ptr + row * m_s0 + h_offs,
            tl.where(has_kv, m_kv * _TL_LN2, -float("inf")),
            mask=h_mask,
        )
        tl.store(
            lse_ptr + row * l_s0 + h_offs,
            tl.where(
                has_kv,
                (m_s + tl.log2(tl.maximum(sum_kv, 1e-30))) * _TL_LN2,
                float("inf"),
            ),
            mask=h_mask,
        )
    if HAS_SINK:
        sink = (
            tl.load(sink_ptr + h_offs, mask=h_mask, other=-float("inf")).to(tl.float32)
            * _TL_LOG2E
        )
        m_all = tl.maximum(m_kv, sink)
        sk = tl.exp2(m_s - m_all)
        inv = tl.where(has_kv, sk / (sum_kv * sk + tl.exp2(sink - m_all)), 0.0)
    else:
        inv = tl.where(has_kv, 1.0 / tl.maximum(sum_kv, 1e-30), 0.0)
    w0 = (e0 * inv[:, None]).to(q_ptr.dtype.element_ty)
    if HAS_K1:
        w1 = (e1 * inv[:, None]).to(q_ptr.dtype.element_ty)
    for voff in range(0, 512, BVD):
        vd = voff + tl.arange(0, BVD)
        acc = tl.dot(
            w0, tl.load(p0[:, None] + vd[None, :], mask=v0[:, None], other=0.0)
        )
        tl.debug_barrier()
        if HAS_K1:
            acc = tl.dot(
                w1, tl.load(p1[:, None] + vd[None, :], mask=v1[:, None], other=0.0), acc
            )
            tl.debug_barrier()
        tl.store(
            o_base + vd[None, :], acc.to(out_ptr.dtype.element_ty), mask=h_mask[:, None]
        )


@triton.jit
def _load_gathered_slot_blk(
    kv_ptr, kv_s0, idx_base, k_len, S_KV, k128, b_idx: tl.constexpr
):
    kp = b_idx * 128 + k128
    i = tl.load(idx_base + kp, mask=kp < k_len, other=-1)
    v = (kp < k_len) & (i >= 0) & (i < S_KV)
    return (
        kv_ptr + tl.where(v, i, 0).to(tl.int64) * kv_s0,
        v,
        tl.max(v.to(tl.int32), axis=0) != 0,
    )


@triton.jit(do_not_specialize=["row_start", "scale_log2", "S_KV", "H_Q", "TOPK"])
def _gathered_qk_1pass_v1(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    sink_ptr,
    w_ptr,
    max_ptr,
    lse_ptr,
    q_s0,
    q_s1,
    kv_s0,
    idx_s0,
    w_s0,
    w_s1,
    m_s0,
    l_s0,
    row_start,
    scale_log2,
    S_KV,
    H_Q,
    TOPK,
    HAS_LEN: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_STATS: tl.constexpr,
    BH: tl.constexpr,
    N_BLKS: tl.constexpr,
):
    """1-pass coalesced gathered QK delegating softmax & stats to ``_qk_5blk_softmax_store``."""
    lrow, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    row = row_start + lrow
    h_offs, k128 = hb * BH + tl.arange(0, BH), tl.arange(0, 128)
    k_len = tl.minimum(tl.load(len_ptr + row), TOPK) if HAS_LEN else TOPK
    idx_base = idx_ptr + row * idx_s0

    key_ptrs_0, key_valid_0, blk_active_0 = _load_gathered_slot_blk(
        kv_ptr, kv_s0, idx_base, k_len, S_KV, k128, 0
    )
    key_ptrs_1, key_valid_1, blk_active_1 = (
        _load_gathered_slot_blk(kv_ptr, kv_s0, idx_base, k_len, S_KV, k128, 1)
        if N_BLKS > 1
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_2, key_valid_2, blk_active_2 = (
        _load_gathered_slot_blk(kv_ptr, kv_s0, idx_base, k_len, S_KV, k128, 2)
        if N_BLKS > 2
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_3, key_valid_3, blk_active_3 = (
        _load_gathered_slot_blk(kv_ptr, kv_s0, idx_base, k_len, S_KV, k128, 3)
        if N_BLKS > 3
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_4, key_valid_4, blk_active_4 = (
        _load_gathered_slot_blk(kv_ptr, kv_s0, idx_base, k_len, S_KV, k128, 4)
        if N_BLKS > 4
        else (key_ptrs_0, key_valid_0, False)
    )

    _qk_5blk_softmax_store(
        q_ptr + row * q_s0 + h_offs[:, None] * q_s1,
        w_ptr + lrow * w_s0 + h_offs[:, None] * w_s1,
        sink_ptr,
        max_ptr,
        lse_ptr,
        row,
        h_offs,
        h_offs < H_Q,
        key_ptrs_0,
        key_valid_0,
        blk_active_0,
        key_ptrs_1,
        key_valid_1,
        blk_active_1,
        key_ptrs_2,
        key_valid_2,
        blk_active_2,
        key_ptrs_3,
        key_valid_3,
        blk_active_3,
        key_ptrs_4,
        key_valid_4,
        blk_active_4,
        m_s0,
        l_s0,
        1,
        scale_log2,
        TOPK,
        128,
        TOPK,
        k128,
        BH,
        N_BLKS - 1,
        HAS_SINK,
        WRITE_STATS,
        WRITE_STATS,
        False,
    )


@triton.jit(do_not_specialize=["row_start", "scale_log2", "S_KV", "H_Q", "TOPK"])
def _gathered_qk_general_v1(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    indptr,
    sink_ptr,
    w_ptr,
    max_ptr,
    lse_ptr,
    q_s0,
    q_s1,
    kv_s0,
    idx_s0,
    w_s0,
    w_s1,
    m_s0,
    l_s0,
    row_start,
    scale_log2,
    S_KV,
    H_Q,
    TOPK,
    HAS_LEN: tl.constexpr,
    IS_RAG: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_STATS: tl.constexpr,
    BH: tl.constexpr,
    CK: tl.constexpr,
):
    """Chunked coalesced D-tiled QK + in-place softmax for arbitrary ragged or >640 keys."""
    lrow, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    row, h_offs = row_start + lrow, hb * BH + tl.arange(0, BH)
    h_mask = h_offs < H_Q
    q_base, w_base = (
        q_ptr + row * q_s0 + h_offs[:, None] * q_s1,
        w_ptr + lrow * w_s0 + h_offs[:, None] * w_s1,
    )
    if IS_RAG:
        ks = tl.load(indptr + row)
        k_len, idx_base = tl.load(indptr + row + 1) - ks, idx_ptr + ks.to(tl.int64)
    else:
        k_len = tl.minimum(tl.load(len_ptr + row), TOPK) if HAS_LEN else TOPK
        idx_base = idx_ptr + row * idx_s0
    k_lanes, n_c = tl.arange(0, CK), tl.cdiv(k_len, CK)
    m_kv, sum_kv = tl.full((BH,), -float("inf"), tl.float32), tl.zeros(
        (BH,), tl.float32
    )

    for c in range(0, n_c):
        kp = c * CK + k_lanes
        slot = tl.load(idx_base + kp, mask=kp < k_len, other=-1)
        valid = (kp < k_len) & (slot >= 0) & (slot < S_KV)
        sc = tl.zeros((BH, CK), tl.float32)
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            pk = kv_ptr + tl.where(valid, slot, 0).to(tl.int64) * kv_s0
            for off in range(0, 512, 64):
                d = off + tl.arange(0, 64)
                sc = tl.dot(
                    tl.load(q_base + d[None, :], mask=h_mask[:, None], other=0.0),
                    tl.trans(
                        tl.load(
                            pk[:, None] + d[None, :], mask=valid[:, None], other=0.0
                        )
                    ),
                    sc,
                )
                tl.debug_barrier()
        sc = tl.where(valid[None, :], sc * scale_log2, -float("inf"))
        mn = tl.maximum(m_kv, tl.max(sc, axis=1))
        sh = tl.where(mn == -float("inf"), 0.0, mn)
        sum_kv = sum_kv * tl.exp2(m_kv - sh) + tl.sum(tl.exp2(sc - sh[:, None]), axis=1)
        m_kv = mn
        tl.store(w_base + kp[None, :], sc, mask=h_mask[:, None] & (kp[None, :] < TOPK))

    has_kv = (m_kv != -float("inf")) & (sum_kv > 0.0)
    m_s = tl.where(has_kv, m_kv, 0.0)
    if WRITE_STATS:
        tl.store(
            max_ptr + row * m_s0 + h_offs,
            tl.where(has_kv, m_kv * _TL_LN2, -float("inf")),
            mask=h_mask,
        )
        tl.store(
            lse_ptr + row * l_s0 + h_offs,
            tl.where(
                has_kv,
                (m_s + tl.log2(tl.maximum(sum_kv, 1e-30))) * _TL_LN2,
                float("inf"),
            ),
            mask=h_mask,
        )
    if HAS_SINK:
        sink = (
            tl.load(sink_ptr + h_offs, mask=h_mask, other=-float("inf")).to(tl.float32)
            * _TL_LOG2E
        )
        m_all = tl.maximum(m_kv, sink)
        lse_all = m_all + tl.log2(sum_kv * tl.exp2(m_s - m_all) + tl.exp2(sink - m_all))
    else:
        lse_all = m_s + tl.log2(tl.maximum(sum_kv, 1e-30))
    for c in range(0, n_c):
        kp = c * CK + k_lanes
        mk = h_mask[:, None] & (kp[None, :] < TOPK)
        tl.store(
            w_base + kp[None, :],
            tl.where(
                has_kv[:, None],
                tl.exp2(
                    tl.load(w_base + kp[None, :], mask=mk, other=-float("inf"))
                    - lse_all[:, None]
                ),
                0.0,
            ),
            mask=mk,
        )


def launch_prefill_gathered_v1(
    q,
    kv_2d,
    idx_t,
    len_t,
    ip_t,
    has_len,
    is_rag,
    topk,
    sink,
    has_sink,
    scale_log2,
    output,
    max_logits,
    lse,
):
    """Dispatch v1 gathered sparse prefill (direct <=256; coalesced 1-pass/general + unified Shared-V PV >256)."""
    S_Q, H, _ = q.shape
    ws = max_logits is not None and lse is not None
    idx_s0 = 0 if is_rag else idx_t.stride(0)
    m_s0, l_s0 = (max_logits.stride(0) if ws else 0), (lse.stride(0) if ws else 0)
    mma = dict(matrix_instr_nonkdim=16, num_stages=1)
    if (not is_rag) and topk <= 256:
        bh = min(64, max(16, _np2(H)))
        k0 = min(128, max(16, _np2(max(topk, 1))))
        has_k1 = topk > k0
        k1 = max(16, _np2(topk - k0)) if has_k1 else 16
        _prefill_gathered_direct_v1[(S_Q, triton.cdiv(H, bh))](
            q,
            kv_2d,
            idx_t,
            len_t,
            ip_t,
            sink,
            output,
            max_logits if ws else sink,
            lse if ws else sink,
            q.stride(0),
            q.stride(1),
            kv_2d.stride(0),
            idx_s0,
            output.stride(0),
            output.stride(1),
            m_s0,
            l_s0,
            scale_log2,
            kv_2d.shape[0],
            H,
            topk,
            HAS_LEN=has_len,
            IS_RAG=False,
            HAS_SINK=has_sink,
            WRITE_STATS=ws,
            HAS_K1=has_k1,
            BH=bh,
            K0=k0,
            K1=k1,
            BVD=64 if (has_k1 and bh == 64) else 128,
            num_warps=4,
            **mma,
        )
        return

    use_1pass = (not is_rag) and (1 <= topk <= 640)
    chunk = min(S_Q, max(64, 1024 * 64 // max(H, 16)))
    w_buf = torch.empty(
        (chunk, H, max(topk, 1)),
        dtype=q.dtype if use_1pass else torch.float32,
        device=q.device,
    )
    bh_qk = min(64, max(16, _np2(H)))
    nw_qk = 8 if bh_qk == 64 else (2 if bh_qk == 16 and use_1pass else 4)
    for rs in range(0, S_Q, chunk):
        nr = min(chunk, S_Q - rs)
        if use_1pass:
            _gathered_qk_1pass_v1[(nr, triton.cdiv(H, bh_qk))](
                q,
                kv_2d,
                idx_t,
                len_t,
                sink,
                w_buf,
                max_logits if ws else sink,
                lse if ws else sink,
                q.stride(0),
                q.stride(1),
                kv_2d.stride(0),
                idx_s0,
                w_buf.stride(0),
                w_buf.stride(1),
                m_s0,
                l_s0,
                rs,
                scale_log2,
                kv_2d.shape[0],
                H,
                topk,
                HAS_LEN=has_len,
                HAS_SINK=has_sink,
                WRITE_STATS=ws,
                BH=bh_qk,
                N_BLKS=triton.cdiv(topk, 128),
                num_warps=nw_qk,
                **mma,
            )
        else:
            _gathered_qk_general_v1[(nr, triton.cdiv(H, bh_qk))](
                q,
                kv_2d,
                idx_t,
                len_t,
                ip_t,
                sink,
                w_buf,
                max_logits if ws else sink,
                lse if ws else sink,
                q.stride(0),
                q.stride(1),
                kv_2d.stride(0),
                idx_s0,
                w_buf.stride(0),
                w_buf.stride(1),
                m_s0,
                l_s0,
                rs,
                scale_log2,
                kv_2d.shape[0],
                H,
                topk,
                HAS_LEN=has_len,
                IS_RAG=is_rag,
                HAS_SINK=has_sink,
                WRITE_STATS=ws,
                BH=bh_qk,
                CK=128,
                num_warps=nw_qk,
                **mma,
            )
        _launch_sharedv_pv(
            kv_2d,
            kv_2d,
            idx_t,
            len_t,
            ip_t,
            w_buf,
            output,
            rs,
            nr,
            H,
            1,
            1,
            kv_2d.shape[0],
            topk,
            topk,
            False,
            is_rag,
            has_len,
            False,
            False,
            mma,
        )


# ---------------------------------------------------------------------------
# Engine 3: End-to-End Fused Paged Prefill (FP8 active-page dequant + SWA/C128A/C4A)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["bt_s0", "COLS", "PAGES"])
def _dequant_fp8_active_pages_kernel(
    out_ptr,
    out_s0,
    out_s1,
    new_bt_ptr,
    cache_ptr,
    cache_s0,
    bt_ptr,
    bt_s0,
    seq_lens,
    COLS,
    PAGES,
    BS: tl.constexpr,
    RATIO: tl.constexpr,
):
    """Dequantize only active pages referenced by ``bt`` (``lp * BS < seq_lens[b] // RATIO``) into dense BF16."""
    b, lp = tl.program_id(0).to(tl.int64), tl.program_id(1)
    dst_pg = b * COLS + lp
    lim = tl.load(seq_lens + b) // RATIO
    if lp * BS >= lim:
        tl.store(new_bt_ptr + dst_pg, -1)
        return
    p_blk = tl.load(bt_ptr + b * bt_s0 + lp)
    if p_blk < 0 or p_blk >= PAGES:
        tl.store(new_bt_ptr + dst_pg, -1)
        return
    tl.store(new_bt_ptr + dst_pg, dst_pg.to(tl.int32))
    bb, ob, d64 = (
        cache_ptr + p_blk.to(tl.int64) * cache_s0,
        out_ptr + dst_pg * out_s0,
        tl.arange(0, 64),
    )
    n_tok = tl.minimum(BS, lim - lp * BS)
    for tok in range(0, n_tok):
        tb, sb, dst = (
            bb + tok * _FP8_TOK_B,
            bb + BS * _FP8_TOK_B + tok * _FP8_SC_B,
            ob + tok * out_s1,
        )
        for ch in tl.static_range(0, 7):
            u8 = tl.load(tb + ch * 64 + d64)
            fp8 = (
                tl.where((u8 & 0x7F) == 0x7F, 0, u8)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float32)
            )
            sc_u8 = tl.load(sb + ch).to(tl.int32)
            sc = tl.where(sc_u8 == 255, 0.0, (sc_u8 << 23).to(tl.float32, bitcast=True))
            tl.store(dst + ch * 64 + d64, (fp8 * sc).to(out_ptr.dtype.element_ty))
        tl.store(
            dst + 448 + d64,
            tl.load((tb + 448).to(tl.pointer_type(tl.bfloat16)) + d64).to(
                out_ptr.dtype.element_ty
            ),
        )


def _dequant_active_fp8_pool(fp8_c, bt, seq_lens, bs, ratio, out_dtype=torch.bfloat16):
    """Dequantize active FP8 584B pages once into a compact dense pool matching ``out_dtype``."""
    B, cols = bt.shape
    c2d = fp8_c.contiguous().view(fp8_c.shape[0], -1)
    dequant_c = torch.empty((B * cols, bs, 512), dtype=out_dtype, device=fp8_c.device)
    new_bt = torch.empty((B, cols), dtype=torch.int32, device=bt.device)
    _dequant_fp8_active_pages_kernel[(B, cols)](
        dequant_c,
        dequant_c.stride(0),
        dequant_c.stride(1),
        new_bt,
        c2d,
        c2d.stride(0),
        bt,
        bt.stride(0),
        seq_lens,
        cols,
        fp8_c.shape[0],
        BS=bs,
        RATIO=ratio,
        num_warps=4,
    )
    return dequant_c, new_bt


@triton.jit
def _fused_grouped_paged_batch(
    q_ptr,
    swa_ptr,
    swa_bt,
    cmp_ptr,
    cmp_bt,
    sink_ptr,
    out_ptr,
    b,
    q_pos,
    head,
    row_mask,
    store_mask,
    vis,
    v_lo,
    v_hi,
    scale_log2,
    swa_s0,
    swa_s1,
    cmp_s0,
    cmp_s1,
    swa_bt_s0,
    cmp_bt_s0,
    SWA_COLS,
    SWA_PAGES,
    CMP_COLS,
    CMP_PAGES,
    SWA_BS,
    CMP_BS,
    WIN_LEN,
    BM: tl.constexpr,
    BD: tl.constexpr,
    BVD: tl.constexpr,
    WIN_T: tl.constexpr,
    TAIL: tl.constexpr,
    CMP_STEP: tl.constexpr,
    RATIO: tl.constexpr,
    UNROLL_QK: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_FP8: tl.constexpr,
    SINGLE: tl.constexpr,
):
    """Fused QK -> softmax -> D-tiled PV for one sequence slice (BF16/FP16 & FP8 584B)."""
    win_st = tl.maximum(0, v_lo - WIN_LEN)
    m_tok = win_st + tl.arange(0, WIN_T)
    m_blk, m_pos, m_val = _resolve_paged_slots(
        swa_bt, b, m_tok, m_tok < v_hi, swa_bt_s0, SWA_COLS, SWA_PAGES, SWA_BS, SINGLE
    )
    m_sc = tl.zeros((BM, WIN_T), tl.float32)
    if TAIL > 0:
        t_tok = win_st + WIN_T + tl.arange(0, TAIL)
        t_blk, t_pos, t_val = _resolve_paged_slots(
            swa_bt,
            b,
            t_tok,
            t_tok < v_hi,
            swa_bt_s0,
            SWA_COLS,
            SWA_PAGES,
            SWA_BS,
            SINGLE,
        )
        t_sc = tl.zeros((BM, TAIL), tl.float32)
    if CMP_STEP > 0:
        c_end = tl.minimum(v_hi // RATIO, CMP_COLS * CMP_BS)
        c_lane = tl.arange(0, CMP_STEP)
        c_blk, c_pos, c_val = _resolve_paged_slots(
            cmp_bt,
            b,
            c_lane,
            c_lane < c_end,
            cmp_bt_s0,
            CMP_COLS,
            CMP_PAGES,
            CMP_BS,
            SINGLE,
        )
        c_sc = tl.zeros((BM, CMP_STEP), tl.float32)

    q_base = q_ptr + q_pos[:, None]
    if IS_FP8:
        m_sc = _qk_dot_paged(
            q_base,
            swa_ptr,
            m_blk,
            m_pos,
            m_val,
            row_mask,
            swa_s0,
            swa_s1,
            SWA_BS,
            m_sc,
            True,
            64,
            1,
        )
        if TAIL > 0:
            t_sc = _qk_dot_paged(
                q_base,
                swa_ptr,
                t_blk,
                t_pos,
                t_val,
                row_mask,
                swa_s0,
                swa_s1,
                SWA_BS,
                t_sc,
                True,
                64,
                1,
            )
        if CMP_STEP > 0:
            c_sc = _qk_dot_paged(
                q_base,
                cmp_ptr,
                c_blk,
                c_pos,
                c_val,
                row_mask,
                cmp_s0,
                cmp_s1,
                CMP_BS,
                c_sc,
                True,
                64,
                1,
            )
    else:
        m_ptrs = swa_ptr + m_blk.to(tl.int64) * swa_s0 + m_pos.to(tl.int64) * swa_s1
        if TAIL > 0:
            t_ptrs = swa_ptr + t_blk.to(tl.int64) * swa_s0 + t_pos.to(tl.int64) * swa_s1
        if CMP_STEP > 0:
            c_ptrs = cmp_ptr + c_blk.to(tl.int64) * cmp_s0 + c_pos.to(tl.int64) * cmp_s1
        for off in tl.range(0, 512, BD, loop_unroll_factor=UNROLL_QK):
            d = off + tl.arange(0, BD)
            qc = tl.load(q_base + d[None, :], row_mask[:, None], 0.0)
            mk = tl.load(m_ptrs[None, :] + d[:, None], m_val[None, :], 0.0)
            if TAIL > 0:
                tk = tl.load(t_ptrs[None, :] + d[:, None], t_val[None, :], 0.0)
            m_sc = tl.dot(qc, mk, m_sc)
            tl.debug_barrier()
            if TAIL > 0:
                t_sc = tl.dot(qc, tk, t_sc)
                tl.debug_barrier()
            if CMP_STEP > 0:
                c_sc = tl.dot(
                    qc, tl.load(c_ptrs[None, :] + d[:, None], c_val[None, :], 0.0), c_sc
                )
                tl.debug_barrier()

    m_sc = tl.where(
        (m_tok[None, :] >= vis[:, None] - WIN_LEN)
        & (m_tok[None, :] < vis[:, None])
        & m_val[None, :]
        & row_mask[:, None],
        m_sc * scale_log2,
        -float("inf"),
    )
    mx = tl.max(m_sc, axis=1)
    if TAIL > 0:
        t_sc = tl.where(
            (t_tok[None, :] >= vis[:, None] - WIN_LEN)
            & (t_tok[None, :] < vis[:, None])
            & t_val[None, :]
            & row_mask[:, None],
            t_sc * scale_log2,
            -float("inf"),
        )
        mx = tl.maximum(mx, tl.max(t_sc, axis=1))
    if CMP_STEP > 0:
        c_sc = tl.where(
            (c_lane[None, :] < vis[:, None] // RATIO)
            & c_val[None, :]
            & row_mask[:, None],
            c_sc * scale_log2,
            -float("inf"),
        )
        mx = tl.maximum(mx, tl.max(c_sc, axis=1))
    has_kv = mx != -float("inf")
    if HAS_SINK:
        sink = (
            tl.load(sink_ptr + head, row_mask, -float("inf")).to(tl.float32) * _TL_LOG2E
        )
        mx = tl.maximum(mx, sink)
    m_s = tl.where(mx == -float("inf"), 0.0, mx)
    m_exp = tl.exp2(m_sc - m_s[:, None])
    den = tl.sum(m_exp, axis=1) + (tl.exp2(sink - m_s) if HAS_SINK else 0.0)
    if TAIL > 0:
        t_exp = tl.exp2(t_sc - m_s[:, None])
        den += tl.sum(t_exp, axis=1)
    if CMP_STEP > 0:
        c_exp = tl.exp2(c_sc - m_s[:, None])
        den += tl.sum(c_exp, axis=1)
    inv_d = tl.where(has_kv & (den > 0.0), 1.0 / tl.maximum(den, 1e-30), 0.0)

    if IS_FP8:
        d64 = tl.arange(0, 64)
        mb = swa_ptr + m_blk.to(tl.int64) * swa_s0
        mt, ms, m_pf = (
            mb + m_pos.to(tl.int64) * _FP8_TOK_B,
            mb + SWA_BS * _FP8_TOK_B + m_pos.to(tl.int64) * _FP8_SC_B,
            m_exp * inv_d[:, None],
        )
        if TAIL > 0:
            tb = swa_ptr + t_blk.to(tl.int64) * swa_s0
            tt, ts, t_pf = (
                tb + t_pos.to(tl.int64) * _FP8_TOK_B,
                tb + SWA_BS * _FP8_TOK_B + t_pos.to(tl.int64) * _FP8_SC_B,
                t_exp * inv_d[:, None],
            )
        if CMP_STEP > 0:
            cb = cmp_ptr + c_blk.to(tl.int64) * cmp_s0
            ct, cs, c_pf = (
                cb + c_pos.to(tl.int64) * _FP8_TOK_B,
                cb + CMP_BS * _FP8_TOK_B + c_pos.to(tl.int64) * _FP8_SC_B,
                c_exp * inv_d[:, None],
            )
        for ch in range(0, 7):
            v_m, s_m = _load_fp8_chunk_584(mt, ms, m_val, ch, d64)
            acc = tl.dot((m_pf * s_m[None, :]).to(tl.bfloat16), v_m)
            tl.debug_barrier()
            if TAIL > 0:
                v_t, s_t = _load_fp8_chunk_584(tt, ts, t_val, ch, d64)
                acc = tl.dot((t_pf * s_t[None, :]).to(tl.bfloat16), v_t, acc)
                tl.debug_barrier()
            if CMP_STEP > 0:
                v_c, s_c = _load_fp8_chunk_584(ct, cs, c_val, ch, d64)
                acc = tl.dot((c_pf * s_c[None, :]).to(tl.bfloat16), v_c, acc)
                tl.debug_barrier()
            tl.store(
                out_ptr + q_pos[:, None] + ch * 64 + d64[None, :],
                acc.to(out_ptr.dtype.element_ty),
                store_mask[:, None],
            )
        acc = tl.dot(m_pf.to(tl.bfloat16), _load_fp8_rope_584(mt, m_val, d64, False))
        tl.debug_barrier()
        if TAIL > 0:
            acc = tl.dot(
                t_pf.to(tl.bfloat16), _load_fp8_rope_584(tt, t_val, d64, False), acc
            )
            tl.debug_barrier()
        if CMP_STEP > 0:
            acc = tl.dot(
                c_pf.to(tl.bfloat16), _load_fp8_rope_584(ct, c_val, d64, False), acc
            )
            tl.debug_barrier()
        tl.store(
            out_ptr + q_pos[:, None] + 448 + d64[None, :],
            acc.to(out_ptr.dtype.element_ty),
            store_mask[:, None],
        )
    else:
        m_p = (m_exp * inv_d[:, None]).to(q_ptr.dtype.element_ty)
        if TAIL > 0:
            t_p = (t_exp * inv_d[:, None]).to(q_ptr.dtype.element_ty)
        if CMP_STEP > 0:
            c_p = (c_exp * inv_d[:, None]).to(q_ptr.dtype.element_ty)
        for voff in range(0, 512, BVD):
            vd = voff + tl.arange(0, BVD)
            vv = tl.load(m_ptrs[:, None] + vd[None, :], mask=m_val[:, None])
            vv = tl.where(m_val[:, None], vv, tl.zeros_like(vv))
            if TAIL > 0:
                tv = tl.load(t_ptrs[:, None] + vd[None, :], mask=t_val[:, None])
                tv = tl.where(t_val[:, None], tv, tl.zeros_like(tv))
            acc = tl.dot(m_p, vv)
            tl.debug_barrier()
            if TAIL > 0:
                acc = tl.dot(t_p, tv, acc)
                tl.debug_barrier()
            if CMP_STEP > 0:
                cv = tl.load(c_ptrs[:, None] + vd[None, :], mask=c_val[:, None])
                cv = tl.where(c_val[:, None], cv, tl.zeros_like(cv))
                acc = tl.dot(c_p, cv, acc)
                tl.debug_barrier()
            tl.store(
                out_ptr + q_pos[:, None] + vd[None, :],
                acc.to(out_ptr.dtype.element_ty),
                store_mask[:, None],
            )

    if HAS_EXTRA:
        run_lse = tl.where(
            (mx != -float("inf")) & (den > 0.0),
            m_s + tl.log2(tl.maximum(den, 1e-30)),
            -float("inf"),
        )
        ex_lane = tl.arange(0, 128)
        for c_st in range(CMP_STEP, c_end, 128):
            e_tok = c_st + ex_lane
            e_blk, e_pos, e_val = _resolve_paged_slots(
                cmp_bt,
                b,
                e_tok,
                e_tok < c_end,
                cmp_bt_s0,
                CMP_COLS,
                CMP_PAGES,
                CMP_BS,
                SINGLE,
            )
            e_sc = _qk_dot_paged(
                q_base,
                cmp_ptr,
                e_blk,
                e_pos,
                e_val,
                row_mask,
                cmp_s0,
                cmp_s1,
                CMP_BS,
                tl.zeros((BM, 128), tl.float32),
                IS_FP8,
                BD,
                1,
            )
            e_sc = tl.where(
                (e_tok[None, :] < vis[:, None] // RATIO)
                & e_val[None, :]
                & row_mask[:, None],
                e_sc * scale_log2,
                -float("inf"),
            )
            emx = tl.max(e_sc, axis=1)
            e_exp = tl.exp2(e_sc - tl.where(emx == -float("inf"), 0.0, emx)[:, None])
            eden = tl.sum(e_exp, axis=1)
            sd = tl.where(eden > 0.0, eden, 1.0)
            e_lse = tl.where(eden > 0.0, emx + tl.log2(sd), -float("inf"))
            nl = tl.maximum(run_lse, e_lse)
            nl_s = tl.where(nl == -float("inf"), 0.0, nl)
            al, bt = tl.exp2(run_lse - nl_s), tl.exp2(e_lse - nl_s)
            st = tl.where(al + bt > 0.0, al + bt, 1.0)
            aw, bw, run_lse = (
                al / st,
                bt / st,
                tl.where(nl != -float("inf"), nl_s + tl.log2(st), -float("inf")),
            )
            e_pf = e_exp / sd[:, None]
            if IS_FP8:
                d64 = tl.arange(0, 64)
                eb = cmp_ptr + e_blk.to(tl.int64) * cmp_s0
                et, es = (
                    eb + e_pos.to(tl.int64) * _FP8_TOK_B,
                    eb + CMP_BS * _FP8_TOK_B + e_pos.to(tl.int64) * _FP8_SC_B,
                )
                for ch in range(0, 7):
                    old = tl.load(
                        out_ptr + q_pos[:, None] + ch * 64 + d64[None, :],
                        row_mask[:, None],
                        0.0,
                    ).to(tl.float32)
                    v_e, s_e = _load_fp8_chunk_584(et, es, e_val, ch, d64)
                    acc = tl.dot((e_pf * s_e[None, :]).to(tl.bfloat16), v_e)
                    tl.debug_barrier()
                    tl.store(
                        out_ptr + q_pos[:, None] + ch * 64 + d64[None, :],
                        (old * aw[:, None] + acc * bw[:, None]).to(
                            out_ptr.dtype.element_ty
                        ),
                        row_mask[:, None],
                    )
                old = tl.load(
                    out_ptr + q_pos[:, None] + 448 + d64[None, :],
                    row_mask[:, None],
                    0.0,
                ).to(tl.float32)
                acc = tl.dot(
                    e_pf.to(tl.bfloat16), _load_fp8_rope_584(et, e_val, d64, False)
                )
                tl.debug_barrier()
                tl.store(
                    out_ptr + q_pos[:, None] + 448 + d64[None, :],
                    (old * aw[:, None] + acc * bw[:, None]).to(
                        out_ptr.dtype.element_ty
                    ),
                    row_mask[:, None],
                )
            else:
                e_ptrs, e_p = cmp_ptr + e_blk.to(tl.int64) * cmp_s0 + e_pos.to(
                    tl.int64
                ) * cmp_s1, e_pf.to(q_ptr.dtype.element_ty)
                for voff in range(0, 512, BVD):
                    vd = voff + tl.arange(0, BVD)
                    acc = tl.dot(
                        e_p, tl.load(e_ptrs[:, None] + vd[None, :], e_val[:, None], 0.0)
                    )
                    tl.debug_barrier()
                    old = tl.load(
                        out_ptr + q_pos[:, None] + vd[None, :], row_mask[:, None], 0.0
                    ).to(tl.float32)
                    tl.store(
                        out_ptr + q_pos[:, None] + vd[None, :],
                        (old * aw[:, None] + acc * bw[:, None]).to(
                            out_ptr.dtype.element_ty
                        ),
                        row_mask[:, None],
                    )


@triton.jit(
    do_not_specialize=[
        "scale_log2",
        "QUERIES",
        "BATCH",
        "H_Q",
        "swa_bt_s0",
        "cmp_bt_s0",
        "SWA_COLS",
        "SWA_PAGES",
        "CMP_COLS",
        "CMP_PAGES",
        "SWA_BS",
        "CMP_BS",
        "WIN_LEN",
    ]
)
def _grouped_paged_attn_v1(
    q_ptr,
    swa_ptr,
    swa_bt,
    cmp_ptr,
    cmp_bt,
    qsl_ptr,
    seq_lens,
    sink_ptr,
    out_ptr,
    scale_log2,
    QUERIES,
    BATCH,
    H_Q,
    swa_s0,
    swa_s1,
    cmp_s0,
    cmp_s1,
    swa_bt_s0,
    cmp_bt_s0,
    SWA_COLS,
    SWA_PAGES,
    CMP_COLS,
    CMP_PAGES,
    SWA_BS,
    CMP_BS,
    WIN_LEN,
    SINGLE: tl.constexpr,
    QT: tl.constexpr,
    HD: tl.constexpr,
    BD: tl.constexpr,
    BVD: tl.constexpr,
    WIN_T: tl.constexpr,
    TAIL: tl.constexpr,
    CMP_STEP: tl.constexpr,
    RATIO: tl.constexpr,
    UNROLL_QK: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """Unified paged SWA/C128A prefill with single-sequence fast path & O(log B) boundary loop."""
    row_base = tl.program_id(0) * QT
    ml = tl.arange(0, QT * HD)
    row, head = row_base + ml // HD, tl.program_id(1) * HD + ml % HD
    h_in, q_pos = head < H_Q, (row.to(tl.int64) * H_Q + head) * 512
    last_r, base = tl.minimum(row_base + QT - 1, QUERIES - 1), tl.load(qsl_ptr)

    if SINGLE:
        b0, single_tile = tl.full((), 0, tl.int32), True
    else:
        b0 = _find_batch(qsl_ptr, row_base, base, BATCH, False)
        b1 = b0 if QT == 1 else _find_batch(qsl_ptr, last_r, base, BATCH, False)
        single_tile = (b0 == b1) & (b0 < BATCH)
    if single_tile:
        seq_q_start, seq_q_end, seq_kv_len = (
            tl.load(qsl_ptr + b0) - base,
            tl.load(qsl_ptr + b0 + 1) - base,
            tl.load(seq_lens + b0),
        )
        seq_valid = (
            (seq_q_start >= 0)
            & (seq_kv_len >= seq_q_end - seq_q_start)
            & (seq_kv_len <= SWA_COLS * SWA_BS)
        )
        active = (
            seq_valid
            & (row >= seq_q_start)
            & (row < seq_q_end)
            & (row < QUERIES)
            & h_in
        )
        vis = tl.where(active, seq_kv_len - seq_q_end + row + 1, 0)
        _fused_grouped_paged_batch(
            q_ptr,
            swa_ptr,
            swa_bt,
            cmp_ptr,
            cmp_bt,
            sink_ptr,
            out_ptr,
            b0,
            q_pos,
            head,
            active,
            (row < QUERIES) & h_in,
            vis,
            seq_kv_len - seq_q_end + tl.maximum(row_base, seq_q_start) + 1,
            tl.max(vis, axis=0),
            scale_log2,
            swa_s0,
            swa_s1,
            cmp_s0,
            cmp_s1,
            swa_bt_s0,
            cmp_bt_s0,
            SWA_COLS,
            SWA_PAGES,
            CMP_COLS,
            CMP_PAGES,
            SWA_BS,
            CMP_BS,
            WIN_LEN,
            QT * HD,
            BD,
            BVD,
            WIN_T,
            TAIL,
            CMP_STEP,
            RATIO,
            UNROLL_QK,
            HAS_EXTRA,
            HAS_SINK,
            IS_FP8,
            SINGLE,
        )
        return
    if not SINGLE:
        b_lo, b_stop = _upper_bound(qsl_ptr, row_base, base, BATCH), tl.minimum(
            _upper_bound(qsl_ptr, last_r, base, BATCH) + 1, BATCH
        )
        any_act = tl.full((QT * HD,), False, tl.int1)
        for batch_idx in range(b_lo, b_stop):
            seq_q_start, seq_q_end, seq_kv_len = (
                tl.load(qsl_ptr + batch_idx) - base,
                tl.load(qsl_ptr + batch_idx + 1) - base,
                tl.load(seq_lens + batch_idx),
            )
            row_lo, row_hi = (
                tl.maximum(row_base, seq_q_start),
                tl.minimum(last_r, seq_q_end - 1),
            )
            if (
                (seq_q_start >= 0)
                & (seq_kv_len >= seq_q_end - seq_q_start)
                & (seq_kv_len <= SWA_COLS * SWA_BS)
                & (row_lo <= row_hi)
            ):
                in_batch = (
                    (row >= seq_q_start) & (row < seq_q_end) & (row < QUERIES) & h_in
                )
                any_act = any_act | in_batch
                _fused_grouped_paged_batch(
                    q_ptr,
                    swa_ptr,
                    swa_bt,
                    cmp_ptr,
                    cmp_bt,
                    sink_ptr,
                    out_ptr,
                    batch_idx,
                    q_pos,
                    head,
                    in_batch,
                    in_batch,
                    tl.where(in_batch, seq_kv_len - seq_q_end + row + 1, 0),
                    seq_kv_len - seq_q_end + row_lo + 1,
                    seq_kv_len - seq_q_end + row_hi + 1,
                    scale_log2,
                    swa_s0,
                    swa_s1,
                    cmp_s0,
                    cmp_s1,
                    swa_bt_s0,
                    cmp_bt_s0,
                    SWA_COLS,
                    SWA_PAGES,
                    CMP_COLS,
                    CMP_PAGES,
                    SWA_BS,
                    CMP_BS,
                    WIN_LEN,
                    QT * HD,
                    BD,
                    BVD,
                    WIN_T,
                    TAIL,
                    CMP_STEP,
                    RATIO,
                    UNROLL_QK,
                    HAS_EXTRA,
                    HAS_SINK,
                    IS_FP8,
                    False,
                )
        pad_m = (~any_act) & (row < QUERIES) & h_in
        for voff in range(0, 512, BVD):
            tl.store(
                out_ptr + q_pos[:, None] + (voff + tl.arange(0, BVD))[None, :],
                0.0,
                pad_m[:, None],
            )


@triton.jit
def _load_paged_cmp_blk(
    cmp_ptr,
    cmp_s0,
    cmp_s1,
    cmp_bt,
    cmp_bt_s0,
    topk_ptr,
    topk_s0,
    p_row,
    row,
    b,
    hb,
    cmp_lim,
    CMP_COLS,
    CMP_PAGES,
    CMP_BS,
    TOPK_W,
    TOTAL_K,
    k128,
    SINGLE: tl.constexpr,
    ci: tl.constexpr,
):
    kp = ci * 128 + k128
    tok = tl.load(topk_ptr + row * topk_s0 + kp, mask=kp < TOPK_W, other=-1)
    bk, ps, vl = _resolve_paged_slots(
        cmp_bt,
        b,
        tok,
        (kp < TOPK_W) & (tok < cmp_lim),
        cmp_bt_s0,
        CMP_COLS,
        CMP_PAGES,
        CMP_BS,
        SINGLE,
    )
    if hb == 0:
        tl.store(
            p_row + 128 + kp,
            tl.where(vl, bk * CMP_BS + ps, -1),
            mask=(128 + kp) < TOTAL_K,
        )
    return (
        cmp_ptr + bk.to(tl.int64) * cmp_s0 + ps.to(tl.int64) * cmp_s1,
        vl,
        tl.max(vl.to(tl.int32), axis=0) != 0,
    )


@triton.jit(
    do_not_specialize=[
        "row_start",
        "scale_log2",
        "BATCH",
        "H_Q",
        "swa_bt_s0",
        "cmp_bt_s0",
        "SWA_COLS",
        "SWA_PAGES",
        "CMP_COLS",
        "CMP_PAGES",
        "SWA_BS",
        "CMP_BS",
        "TOPK_W",
        "TOTAL_K",
    ]
)
def _paged_c4a_qk_1pass_v1(
    q_ptr,
    swa_ptr,
    cmp_ptr,
    swa_bt,
    cmp_bt,
    topk_ptr,
    qsl_ptr,
    seq_lens,
    sink_ptr,
    w_ptr,
    phys_ptr,
    row_start,
    scale_log2,
    BATCH,
    H_Q,
    swa_s0,
    swa_s1,
    cmp_s0,
    cmp_s1,
    swa_bt_s0,
    cmp_bt_s0,
    topk_s0,
    w_s0,
    w_s1,
    SWA_COLS,
    SWA_PAGES,
    CMP_COLS,
    CMP_PAGES,
    SWA_BS,
    CMP_BS,
    TOPK_W,
    TOTAL_K,
    SINGLE: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BH: tl.constexpr,
    N_CMP: tl.constexpr,
):
    """1-pass coalesced paged C4A QK delegating softmax to ``_qk_5blk_softmax_store``."""
    lrow, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    row = row_start + lrow
    row_i32, h_offs, k128 = (
        row.to(tl.int32),
        hb * BH + tl.arange(0, BH),
        tl.arange(0, 128),
    )
    p_row = phys_ptr + lrow * TOTAL_K

    base = tl.load(qsl_ptr)
    b = _find_batch(qsl_ptr, row_i32, base, BATCH, SINGLE)
    bs_q, be_q = (
        tl.load(qsl_ptr + b, b < BATCH, 0) - base,
        tl.load(qsl_ptr + b + 1, b < BATCH, 0) - base,
    )
    vis = tl.where(
        (b < BATCH) & (row_i32 >= bs_q) & (row_i32 < be_q),
        tl.load(seq_lens + b, b < BATCH, 0) - (be_q - row_i32) + 1,
        0,
    )
    win_st, cmp_lim = tl.maximum(0, vis - 128), tl.minimum(
        vis // RATIO, CMP_COLS * CMP_BS
    )

    t0 = win_st + k128
    b0, pos0, v0 = _resolve_paged_slots(
        swa_bt, b, t0, t0 < vis, swa_bt_s0, SWA_COLS, SWA_PAGES, SWA_BS, SINGLE
    )
    key_ptrs_0, blk_active_0 = (
        swa_ptr + b0.to(tl.int64) * swa_s0 + pos0.to(tl.int64) * swa_s1,
        tl.max(v0.to(tl.int32), axis=0) != 0,
    )
    key_valid_0 = v0
    if hb == 0:
        tl.store(
            p_row + k128,
            tl.where(key_valid_0, b0 * SWA_BS + pos0, -1),
            mask=k128 < TOTAL_K,
        )

    key_ptrs_1, key_valid_1, blk_active_1 = (
        _load_paged_cmp_blk(
            cmp_ptr,
            cmp_s0,
            cmp_s1,
            cmp_bt,
            cmp_bt_s0,
            topk_ptr,
            topk_s0,
            p_row,
            row,
            b,
            hb,
            cmp_lim,
            CMP_COLS,
            CMP_PAGES,
            CMP_BS,
            TOPK_W,
            TOTAL_K,
            k128,
            SINGLE,
            0,
        )
        if N_CMP > 0
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_2, key_valid_2, blk_active_2 = (
        _load_paged_cmp_blk(
            cmp_ptr,
            cmp_s0,
            cmp_s1,
            cmp_bt,
            cmp_bt_s0,
            topk_ptr,
            topk_s0,
            p_row,
            row,
            b,
            hb,
            cmp_lim,
            CMP_COLS,
            CMP_PAGES,
            CMP_BS,
            TOPK_W,
            TOTAL_K,
            k128,
            SINGLE,
            1,
        )
        if N_CMP > 1
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_3, key_valid_3, blk_active_3 = (
        _load_paged_cmp_blk(
            cmp_ptr,
            cmp_s0,
            cmp_s1,
            cmp_bt,
            cmp_bt_s0,
            topk_ptr,
            topk_s0,
            p_row,
            row,
            b,
            hb,
            cmp_lim,
            CMP_COLS,
            CMP_PAGES,
            CMP_BS,
            TOPK_W,
            TOTAL_K,
            k128,
            SINGLE,
            2,
        )
        if N_CMP > 2
        else (key_ptrs_0, key_valid_0, False)
    )
    key_ptrs_4, key_valid_4, blk_active_4 = (
        _load_paged_cmp_blk(
            cmp_ptr,
            cmp_s0,
            cmp_s1,
            cmp_bt,
            cmp_bt_s0,
            topk_ptr,
            topk_s0,
            p_row,
            row,
            b,
            hb,
            cmp_lim,
            CMP_COLS,
            CMP_PAGES,
            CMP_BS,
            TOPK_W,
            TOTAL_K,
            k128,
            SINGLE,
            3,
        )
        if N_CMP > 3
        else (key_ptrs_0, key_valid_0, False)
    )

    _qk_5blk_softmax_store(
        q_ptr + row * H_Q * 512 + h_offs[:, None] * 512,
        w_ptr + lrow * w_s0 + h_offs[:, None] * w_s1,
        sink_ptr,
        sink_ptr,
        sink_ptr,
        row,
        h_offs,
        h_offs < H_Q,
        key_ptrs_0,
        key_valid_0,
        blk_active_0,
        key_ptrs_1,
        key_valid_1,
        blk_active_1,
        key_ptrs_2,
        key_valid_2,
        blk_active_2,
        key_ptrs_3,
        key_valid_3,
        blk_active_3,
        key_ptrs_4,
        key_valid_4,
        blk_active_4,
        0,
        0,
        0,
        scale_log2,
        TOTAL_K,
        128,
        TOTAL_K,
        k128,
        BH,
        N_CMP,
        HAS_SINK,
        False,
        False,
        False,
    )


@triton.jit(
    do_not_specialize=[
        "row_start",
        "scale_log2",
        "BATCH",
        "H_Q",
        "swa_bt_s0",
        "cmp_bt_s0",
        "SWA_COLS",
        "SWA_PAGES",
        "CMP_COLS",
        "CMP_PAGES",
        "SWA_BS",
        "CMP_BS",
        "WIN",
        "TOPK_W",
        "TOTAL_K",
    ]
)
def _paged_c4a_qk_general_v1(
    q_ptr,
    swa_ptr,
    cmp_ptr,
    swa_bt,
    cmp_bt,
    topk_ptr,
    qsl_ptr,
    seq_lens,
    sink_ptr,
    w_ptr,
    phys_ptr,
    row_start,
    scale_log2,
    BATCH,
    H_Q,
    swa_s0,
    swa_s1,
    cmp_s0,
    cmp_s1,
    swa_bt_s0,
    cmp_bt_s0,
    topk_s0,
    w_s0,
    w_s1,
    SWA_COLS,
    SWA_PAGES,
    CMP_COLS,
    CMP_PAGES,
    SWA_BS,
    CMP_BS,
    WIN,
    TOPK_W,
    TOTAL_K,
    SINGLE: tl.constexpr,
    RATIO: tl.constexpr,
    CONTIG_CMP: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_FP8: tl.constexpr,
    BH: tl.constexpr,
    CK: tl.constexpr,
):
    """Generalized coalesced paged sparse/large-window QK + Softmax for arbitrary WIN/TOPK/FP8."""
    lrow, hb = tl.program_id(0).to(tl.int64), tl.program_id(1)
    row = row_start + lrow
    row_i32, h_offs, k_lanes = (
        row.to(tl.int32),
        hb * BH + tl.arange(0, BH),
        tl.arange(0, CK),
    )
    h_mask = h_offs < H_Q
    q_base, w_base, p_row = (
        q_ptr + row * H_Q * 512 + h_offs[:, None] * 512,
        w_ptr + lrow * w_s0 + h_offs[:, None] * w_s1,
        phys_ptr + lrow * TOTAL_K,
    )

    base = tl.load(qsl_ptr)
    b = _find_batch(qsl_ptr, row_i32, base, BATCH, SINGLE)
    bs_q, be_q = (
        tl.load(qsl_ptr + b, b < BATCH, 0) - base,
        tl.load(qsl_ptr + b + 1, b < BATCH, 0) - base,
    )
    vis = tl.where(
        (b < BATCH) & (row_i32 >= bs_q) & (row_i32 < be_q),
        tl.load(seq_lens + b, b < BATCH, 0) - (be_q - row_i32) + 1,
        0,
    )
    win_st, cmp_lim = tl.maximum(0, vis - WIN), tl.minimum(
        vis // RATIO, CMP_COLS * CMP_BS
    )

    n_win = tl.cdiv(WIN, CK)
    n_tot = n_win + tl.cdiv(TOPK_W, CK)
    m_kv, sum_kv = tl.full((BH,), -float("inf"), tl.float32), tl.zeros(
        (BH,), tl.float32
    )

    for c in range(0, n_tot):
        is_cmp = c >= n_win
        kp = (c - n_win) * CK + k_lanes if is_cmp else c * CK + k_lanes
        out_k, k_lim = (WIN + kp) if is_cmp else kp, TOTAL_K if is_cmp else WIN
        if is_cmp:
            tok = (
                kp
                if CONTIG_CMP
                else tl.load(topk_ptr + row * topk_s0 + kp, mask=kp < TOPK_W, other=-1)
            )
            blk, pos, valid = _resolve_paged_slots(
                cmp_bt,
                b,
                tok,
                (kp < TOPK_W) & (tok < cmp_lim),
                cmp_bt_s0,
                CMP_COLS,
                CMP_PAGES,
                CMP_BS,
                SINGLE,
            )
            c_ptr, c_s0, c_s1, c_bs = cmp_ptr, cmp_s0, cmp_s1, CMP_BS
        else:
            tok = win_st + kp
            blk, pos, valid = _resolve_paged_slots(
                swa_bt,
                b,
                tok,
                (kp < WIN) & (tok < vis),
                swa_bt_s0,
                SWA_COLS,
                SWA_PAGES,
                SWA_BS,
                SINGLE,
            )
            c_ptr, c_s0, c_s1, c_bs = swa_ptr, swa_s0, swa_s1, SWA_BS
        if hb == 0:
            tl.store(
                p_row + out_k, tl.where(valid, blk * c_bs + pos, -1), mask=out_k < k_lim
            )
        sc = tl.zeros((BH, CK), tl.float32)
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            sc = _qk_dot_paged(
                q_base,
                c_ptr,
                blk,
                pos,
                valid,
                h_mask,
                c_s0,
                c_s1,
                c_bs,
                sc,
                IS_FP8,
                64,
                1,
                False,
                True,
            )
        sc = tl.where(valid[None, :], sc * scale_log2, -float("inf"))
        mn = tl.maximum(m_kv, tl.max(sc, axis=1))
        sh = tl.where(mn == -float("inf"), 0.0, mn)
        sum_kv = sum_kv * tl.exp2(m_kv - sh) + tl.sum(tl.exp2(sc - sh[:, None]), axis=1)
        m_kv = mn
        tl.store(
            w_base + out_k[None, :], sc, mask=h_mask[:, None] & (out_k[None, :] < k_lim)
        )

    has_kv = (m_kv != -float("inf")) & (sum_kv > 0.0)
    m_s = tl.where(has_kv, m_kv, 0.0)
    if HAS_SINK:
        sink = (
            tl.load(sink_ptr + h_offs, mask=h_mask, other=-float("inf")).to(tl.float32)
            * _TL_LOG2E
        )
        m_all = tl.maximum(m_kv, sink)
        lse_all = m_all + tl.log2(sum_kv * tl.exp2(m_s - m_all) + tl.exp2(sink - m_all))
    else:
        lse_all = m_s + tl.log2(tl.maximum(sum_kv, 1e-30))
    for c in range(0, n_tot):
        is_c = c >= n_win
        out_k = (WIN + (c - n_win) * CK + k_lanes) if is_c else (c * CK + k_lanes)
        k_lim = TOTAL_K if is_c else WIN
        mk = h_mask[:, None] & (out_k[None, :] < k_lim)
        tl.store(
            w_base + out_k[None, :],
            tl.where(
                has_kv[:, None],
                tl.exp2(
                    tl.load(w_base + out_k[None, :], mask=mk, other=-float("inf"))
                    - lse_all[:, None]
                ),
                0.0,
            ),
            mask=mk,
        )


def launch_prefill_paged_v1(
    q,
    swa_cache,
    cmp_cache,
    swa_block_table,
    cmp_block_table,
    topk_2d,
    query_start_loc,
    seq_lens,
    sink,
    has_sink,
    out,
    scale_log2,
    batch,
    mode,
    ratio,
    window_size,
    swa_block_size,
    cmp_block_size,
    topk_width,
    is_fp8,
):
    """Dispatch v1 end-to-end fused paged prefill (active-page FP8 dequant + grouped SWA/C128A + coalesced C4A)."""
    q = q.contiguous()
    out_orig = out
    if not out.is_contiguous():
        out = torch.empty_like(q)
    num_tokens, num_heads, _ = q.shape
    is_single_batch, mma_opts = batch == 1, dict(matrix_instr_nonkdim=16, num_stages=1)

    # Long FP8 prefills reuse tokens 16x-128x across queries -> dequantize active pages ONCE (~0.16ms)
    if (
        is_fp8
        and num_tokens >= 256
        and swa_block_table.numel() * swa_block_size <= 131072
        and (mode == 0 or cmp_block_table.numel() * cmp_block_size <= 131072)
    ):
        swa_cache, swa_block_table = _dequant_active_fp8_pool(
            swa_cache,
            swa_block_table,
            seq_lens,
            swa_block_size,
            1,
            out_dtype=q.dtype,
        )
        if mode > 0:
            cmp_cache, cmp_block_table = _dequant_active_fp8_pool(
                cmp_cache,
                cmp_block_table,
                seq_lens,
                cmp_block_size,
                ratio,
                out_dtype=q.dtype,
            )
        else:
            cmp_cache, cmp_block_table = swa_cache, swa_block_table
        is_fp8 = False

    if mode != 2 and 1 <= window_size <= 256:
        win_tile = max(16, _np2(window_size))
        grouped, padded_heads = num_tokens >= batch * 8, max(1, _np2(num_heads))
        # Keep small-T FP8 grouped paged prefill under the 256-VGPR budget.
        if is_fp8:
            q_tile, head_tile, tail_tile, num_warps = (
                1,
                min(16, padded_heads),
                0,
                4,
            )
        elif not grouped:
            q_tile, head_tile, tail_tile, num_warps = (
                1,
                min(32, max(16, padded_heads)),
                0,
                4,
            )
        elif mode == 1 and num_heads >= 64:
            q_tile, head_tile, tail_tile, num_warps = 1, 64, 0, 4
        else:
            head_tile = min(16, padded_heads)
            q_tile = min(16, max(1, 128 // head_tile))
            tail_tile, num_warps = (
                16 if (win_tile - window_size < q_tile - 1) else 0
            ), 4
        max_cmp_tokens = (
            min(
                swa_block_table.shape[1] * swa_block_size // max(ratio, 1),
                cmp_block_table.shape[1] * cmp_block_size,
            )
            if mode == 1
            else 0
        )
        cmp_step = (
            min(64 if grouped else 128, max(16, _np2(max_cmp_tokens)))
            if max_cmp_tokens > 0
            else 0
        )
        _grouped_paged_attn_v1[
            (triton.cdiv(num_tokens, q_tile), triton.cdiv(num_heads, head_tile))
        ](
            q,
            swa_cache,
            swa_block_table,
            cmp_cache,
            cmp_block_table,
            query_start_loc,
            seq_lens,
            sink,
            out,
            scale_log2,
            num_tokens,
            batch,
            num_heads,
            swa_cache.stride(0),
            swa_cache.stride(1),
            cmp_cache.stride(0),
            cmp_cache.stride(1),
            swa_block_table.stride(0),
            cmp_block_table.stride(0),
            swa_block_table.shape[1],
            swa_cache.shape[0],
            cmp_block_table.shape[1],
            cmp_cache.shape[0],
            swa_block_size,
            cmp_block_size,
            window_size,
            SINGLE=is_single_batch,
            QT=q_tile,
            HD=head_tile,
            BD=64,
            BVD=64,
            WIN_T=win_tile,
            TAIL=tail_tile,
            CMP_STEP=cmp_step,
            RATIO=ratio,
            UNROLL_QK=2 if (grouped and cmp_step == 0 and not is_fp8) else 1,
            HAS_EXTRA=max_cmp_tokens > cmp_step,
            HAS_SINK=has_sink,
            IS_FP8=is_fp8,
            num_warps=num_warps,
            **mma_opts,
        )
        if out is not out_orig:
            out_orig.copy_(out)
        return

    cmp_width = (
        min(
            swa_block_table.shape[1] * swa_block_size // max(ratio, 1),
            cmp_block_table.shape[1] * cmp_block_size,
        )
        if mode == 1
        else topk_width
    )
    total_keys = window_size + cmp_width
    use_1pass = (not is_fp8) and mode == 2 and window_size == 128 and cmp_width <= 512
    chunk_rows = min(num_tokens, max(64, 1024 * 64 // max(num_heads, 16)))
    weight_buf = torch.empty(
        (chunk_rows, num_heads, max(total_keys, 1)),
        dtype=q.dtype if use_1pass else torch.float32,
        device=q.device,
    )
    phys_slots = torch.empty(
        (chunk_rows, max(total_keys, 1)), dtype=torch.int32, device=q.device
    )
    head_block_qk = min(64, max(16, _np2(num_heads)))
    num_warps_qk = (
        8 if head_block_qk == 64 else (2 if head_block_qk == 16 and use_1pass else 4)
    )
    for row_start in range(0, num_tokens, chunk_rows):
        num_rows = min(chunk_rows, num_tokens - row_start)
        if use_1pass:
            _paged_c4a_qk_1pass_v1[(num_rows, triton.cdiv(num_heads, head_block_qk))](
                q,
                swa_cache,
                cmp_cache,
                swa_block_table,
                cmp_block_table,
                topk_2d,
                query_start_loc,
                seq_lens,
                sink,
                weight_buf,
                phys_slots,
                row_start,
                scale_log2,
                batch,
                num_heads,
                swa_cache.stride(0),
                swa_cache.stride(1),
                cmp_cache.stride(0),
                cmp_cache.stride(1),
                swa_block_table.stride(0),
                cmp_block_table.stride(0),
                topk_2d.stride(0),
                weight_buf.stride(0),
                weight_buf.stride(1),
                swa_block_table.shape[1],
                swa_cache.shape[0],
                cmp_block_table.shape[1],
                cmp_cache.shape[0],
                swa_block_size,
                cmp_block_size,
                cmp_width,
                total_keys,
                SINGLE=is_single_batch,
                RATIO=ratio,
                HAS_SINK=has_sink,
                BH=head_block_qk,
                N_CMP=triton.cdiv(cmp_width, 128),
                num_warps=num_warps_qk,
                **mma_opts,
            )
        else:
            _paged_c4a_qk_general_v1[(num_rows, triton.cdiv(num_heads, head_block_qk))](
                q,
                swa_cache,
                cmp_cache,
                swa_block_table,
                cmp_block_table,
                topk_2d,
                query_start_loc,
                seq_lens,
                sink,
                weight_buf,
                phys_slots,
                row_start,
                scale_log2,
                batch,
                num_heads,
                swa_cache.stride(0),
                swa_cache.stride(1),
                cmp_cache.stride(0),
                cmp_cache.stride(1),
                swa_block_table.stride(0),
                cmp_block_table.stride(0),
                topk_2d.stride(0),
                weight_buf.stride(0),
                weight_buf.stride(1),
                swa_block_table.shape[1],
                swa_cache.shape[0],
                cmp_block_table.shape[1],
                cmp_cache.shape[0],
                swa_block_size,
                cmp_block_size,
                window_size,
                cmp_width,
                total_keys,
                SINGLE=is_single_batch,
                RATIO=ratio,
                CONTIG_CMP=mode == 1,
                HAS_SINK=has_sink,
                IS_FP8=is_fp8,
                BH=head_block_qk,
                CK=128,
                num_warps=num_warps_qk,
                **mma_opts,
            )
        _launch_sharedv_pv(
            swa_cache,
            cmp_cache,
            phys_slots,
            seq_lens,
            query_start_loc,
            weight_buf,
            out,
            row_start,
            num_rows,
            num_heads,
            swa_block_size,
            cmp_block_size,
            swa_cache.shape[0] * swa_block_size,
            window_size,
            total_keys,
            True,
            False,
            False,
            is_fp8,
            False,
            mma_opts,
        )
    if out is not out_orig:
        out_orig.copy_(out)


# ---------------------------------------------------------------------------
# Internal unified dispatchers + public vllm-das aligned APIs
# ---------------------------------------------------------------------------


def _run_decode(
    q,
    swa_k_cache,
    kv_cache,
    swa_only,
    swa_indices,
    swa_lens,
    swa_ragged_indices,
    swa_ragged_indptr,
    topk_indices,
    topk_lens,
    topk_ragged_indices,
    topk_ragged_indptr,
    attn_sink,
    scale,
    output,
    lse_out=None,
    nan_safe: bool = True,
) -> None:
    version = _resolve_version()
    _check_hip(q)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    if q.ndim != 3 or q.shape[-1] != 512 or output.shape != q.shape:
        raise ValueError(
            f"Expected q/output [T, H, 512], got {tuple(q.shape)} / {tuple(output.shape)}"
        )
    num_tokens, num_heads, _ = q.shape
    if num_tokens == 0:
        return
    swa_cache, is_fp8 = _as_3d_cache(swa_k_cache)
    has_extra = (not swa_only) and (kv_cache is not None)
    if has_extra:
        extra_cache, extra_is_fp8 = _as_3d_cache(kv_cache)
        if extra_is_fp8 != is_fp8:
            raise TypeError("swa_k_cache and extra kv_cache must share the same format")
    else:
        extra_cache = swa_cache

    def _norm_idx(dense, lens, ragged, indptr, name):
        if ragged is not None and indptr is not None:
            ragged_t, indptr_t = ragged.contiguous(), indptr.contiguous()
            return (
                ragged_t,
                indptr_t,
                indptr_t,
                True,
                max(1, ragged_t.numel() // max(num_tokens, 1)),
            )
        if dense is None:
            raise ValueError(f"Missing both dense and ragged {name} indices")
        dense_2d = dense.reshape(num_tokens, -1).contiguous()
        width = dense_2d.shape[-1]
        lens_1d = (
            torch.full((num_tokens,), width, dtype=torch.int32, device=q.device)
            if lens is None
            else lens.reshape(num_tokens).contiguous()
        )
        return dense_2d, lens_1d, lens_1d, False, width

    swa_idx, swa_len, swa_indptr, swa_is_ragged, swa_width = _norm_idx(
        swa_indices, swa_lens, swa_ragged_indices, swa_ragged_indptr, "swa"
    )
    if has_extra:
        extra_idx, extra_len, extra_indptr, extra_is_ragged, extra_width = _norm_idx(
            topk_indices, topk_lens, topk_ragged_indices, topk_ragged_indptr, "topk"
        )
    else:
        extra_idx, extra_len, extra_indptr, extra_is_ragged, extra_width = (
            swa_idx,
            swa_len,
            swa_indptr,
            False,
            0,
        )

    sink, has_sink = _prep_sink(attn_sink, num_heads, q)
    scale_log2 = float(scale) * _LOG2E
    if version == "v1":
        launch_decode_v1(
            q,
            swa_cache,
            extra_cache,
            has_extra,
            is_fp8,
            swa_idx,
            swa_len,
            swa_indptr,
            swa_is_ragged,
            swa_width,
            extra_idx,
            extra_len,
            extra_indptr,
            extra_is_ragged,
            extra_width,
            sink,
            has_sink,
            scale_log2,
            output,
            lse_out,
            nan_safe=nan_safe,
        )
        return

    head_block, key_block = 16, 32
    est_tiles = triton.cdiv(max(swa_width, 1), key_block) + (
        triton.cdiv(max(extra_width, 1), key_block) if has_extra else 0
    )
    head_blocks = triton.cdiv(num_heads, head_block)
    splits = max(
        1, min(est_tiles, 16, triton.cdiv(64, max(num_tokens * head_blocks, 1)))
    )
    partial_val = torch.empty(
        (num_tokens, splits, num_heads, 512), dtype=torch.float32, device=q.device
    )
    partial_max = torch.empty(
        (num_tokens, splits, num_heads), dtype=torch.float32, device=q.device
    )
    partial_sum = torch.empty_like(partial_max)
    _v0_decode_split_kernel[(num_tokens, head_blocks, splits)](
        q,
        swa_cache,
        extra_cache,
        swa_idx,
        swa_len,
        swa_indptr,
        extra_idx,
        extra_len,
        extra_indptr,
        partial_val,
        partial_max,
        partial_sum,
        q.stride(0),
        q.stride(1),
        swa_cache.stride(0),
        swa_cache.stride(1),
        extra_cache.stride(0),
        extra_cache.stride(1),
        0 if swa_is_ragged else swa_idx.stride(0),
        0 if (not has_extra or extra_is_ragged) else extra_idx.stride(0),
        swa_cache.shape[1],
        extra_cache.shape[1],
        swa_cache.shape[0] * swa_cache.shape[1],
        extra_cache.shape[0] * extra_cache.shape[1],
        swa_width,
        extra_width,
        scale_log2,
        num_heads,
        splits,
        HAS_EXT=has_extra,
        IS_FP8=is_fp8,
        SWA_RAG=swa_is_ragged,
        EXT_RAG=extra_is_ragged,
        NAN_SAFE=nan_safe,
        BH=head_block,
        BK=key_block,
        num_warps=4,
    )
    lse_buf = lse_out if lse_out is not None else partial_max
    _merge_split_attention[(num_tokens, num_heads, 2)](
        partial_val,
        partial_max,
        partial_sum,
        sink,
        output,
        lse_buf,
        output.stride(0),
        output.stride(1),
        lse_buf.stride(0),
        lse_buf.stride(1),
        num_heads,
        splits,
        HAS_SINK=has_sink,
        WRITE_LSE=lse_out is not None,
        B_SP=_np2(splits),
        BD=256,
        num_warps=4,
    )


def _run_prefill_gathered(
    q,
    kv,
    indices,
    topk_length,
    rag_idx,
    rag_ip,
    attn_sink,
    scale,
    output,
    max_logits=None,
    lse=None,
) -> None:
    ver = _resolve_version()
    _check_hip(q)
    if q.ndim != 3 or q.shape[-1] != 512 or output.shape != q.shape:
        raise ValueError(
            f"Expected q/output [S_Q, H, 512], got {tuple(q.shape)} / {tuple(output.shape)}"
        )
    kv_2d = kv.squeeze(1) if (kv.ndim == 3 and kv.shape[1] == 1) else kv
    if kv_2d.ndim != 2 or kv_2d.shape[-1] != 512:
        raise ValueError(
            f"Expected kv [S_KV, 1, 512] or [S_KV, 512], got {tuple(kv.shape)}"
        )
    S_Q, H, _ = q.shape
    if S_Q == 0:
        return
    is_rag = rag_idx is not None and rag_ip is not None
    if is_rag:
        idx_t, ip_t = rag_idx.contiguous(), rag_ip.contiguous()
        if indices is not None:
            topk = max(1, indices.reshape(S_Q, -1).shape[-1])
        else:
            topk = max(1, int((ip_t[1:] - ip_t[:-1]).max().item()))
        len_t, has_len = ip_t, False
    else:
        if indices is None:
            raise ValueError("Missing both indices and ragged_indices")
        idx_t = indices.reshape(S_Q, -1).contiguous()
        topk, has_len = idx_t.shape[-1], topk_length is not None
        len_t = topk_length.reshape(S_Q).contiguous() if has_len else idx_t
        ip_t = len_t
    sink, has_sink = _prep_sink(attn_sink, H, q)
    scale_log2 = float(scale) * _LOG2E
    if ver == "v1":
        launch_prefill_gathered_v1(
            q,
            kv_2d,
            idx_t,
            len_t,
            ip_t,
            has_len,
            is_rag,
            topk,
            sink,
            has_sink,
            scale_log2,
            output,
            max_logits,
            lse,
        )
        return
    ws = max_logits is not None and lse is not None
    bh = 16
    _v0_prefill_gathered_kernel[(S_Q, triton.cdiv(H, bh))](
        q,
        kv_2d,
        idx_t,
        len_t,
        ip_t,
        sink,
        output,
        max_logits if ws else sink,
        lse if ws else sink,
        q.stride(0),
        q.stride(1),
        kv_2d.stride(0),
        0 if is_rag else idx_t.stride(0),
        output.stride(0),
        output.stride(1),
        max_logits.stride(0) if ws else 0,
        lse.stride(0) if ws else 0,
        scale_log2,
        kv_2d.shape[0],
        H,
        topk,
        HAS_LEN=has_len,
        IS_RAG=is_rag,
        HAS_SINK=has_sink,
        WRITE_STATS=ws,
        BH=bh,
        BK=32,
        num_warps=8,
    )


def rocm_sparse_attn_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    swa_k_cache: torch.Tensor,
    swa_only: bool,
    topk_indices: torch.Tensor | None,
    topk_lens: torch.Tensor | None,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    swa_ragged_indices: torch.Tensor | None,
    swa_ragged_indptr: torch.Tensor | None,
    topk_ragged_indices: torch.Tensor | None,
    topk_ragged_indptr: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    output: torch.Tensor | None,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
    inv_rope_positions: torch.Tensor | None = None,
    inv_rope_cos_sin_cache: torch.Tensor | None = None,
    output_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> int:
    """Drop-in replacement for ``vllm.models.deepseek_v4.amd.rocm.rocm_sparse_attn_decode``."""
    del adaptive_splits, inv_rope_positions, inv_rope_cos_sin_cache
    if output_mxfp8 is not None:
        raise NotImplementedError("output_mxfp8 is not supported on Hygon DCU")
    if output is None:
        raise ValueError("output tensor must be provided")
    if head_dim != nope_head_dim + rope_head_dim or head_dim != 512:
        raise ValueError(
            f"Expected head_dim=512 (nope+rope), got {head_dim}={nope_head_dim}+{rope_head_dim}"
        )
    _run_decode(
        q,
        swa_k_cache,
        kv_cache,
        swa_only,
        swa_indices,
        swa_lens,
        swa_ragged_indices,
        swa_ragged_indptr,
        topk_indices,
        topk_lens,
        topk_ragged_indices,
        topk_ragged_indptr,
        attn_sink,
        scale,
        output,
        nan_safe=not extra_cache_nan_free,
    )
    return 0


def bf16_sparse_attn_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    swa_k_cache: torch.Tensor,
    swa_only: bool,
    topk_indices: torch.Tensor | None,
    topk_lens: torch.Tensor | None,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    swa_ragged_indices: torch.Tensor | None,
    swa_ragged_indptr: torch.Tensor | None,
    topk_ragged_indices: torch.Tensor | None,
    topk_ragged_indptr: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    output: torch.Tensor,
    extra_cache_nan_free: bool = False,
    adaptive_splits: bool = False,
) -> None:
    """Drop-in replacement for ``vllm_hcu.v1.attention.ops.deepseek_v4_bf16_cache.bf16_sparse_attn_decode``."""
    if swa_k_cache.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            f"bf16_sparse_attn_decode expects BF16/FP16 cache, got {swa_k_cache.dtype}"
        )
    rocm_sparse_attn_decode(
        q,
        kv_cache,
        swa_k_cache,
        swa_only,
        topk_indices,
        topk_lens,
        swa_indices,
        swa_lens,
        swa_ragged_indices,
        swa_ragged_indptr,
        topk_ragged_indices,
        topk_ragged_indptr,
        attn_sink,
        scale,
        head_dim,
        nope_head_dim,
        rope_head_dim,
        output,
        extra_cache_nan_free=extra_cache_nan_free,
        adaptive_splits=adaptive_splits,
    )


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    head_dim_v: int = 512,
    tile_scheduler_metadata: Any = None,
    num_splits: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    extra_k_cache: torch.Tensor | None = None,
    extra_indices_in_kvcache: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_HYGON FLASH_MLA_WITH_KVCACHE")
    """Drop-in replacement for ``vllm_hcu.v1.attention.ops.flashmla.flash_mla_with_kvcache`` (BF16 & FP8 584B)."""
    del (
        block_table,
        cache_seqlens,
        tile_scheduler_metadata,
        num_splits,
        causal,
        is_fp8_kvcache,
    )
    if q.ndim != 4 or head_dim_v != 512 or q.shape[-1] != 512:
        raise ValueError(
            f"Expected q [B, s_q, H, 512] and head_dim_v=512, got {tuple(q.shape)}, {head_dim_v}"
        )
    B, S_Q, H, D = q.shape
    scale = (D**-0.5) if softmax_scale is None else float(softmax_scale)
    qf = q.reshape(B * S_Q, H, D).contiguous()
    of = torch.empty_like(qf)
    lf = torch.empty((B * S_Q, H), dtype=torch.float32, device=q.device)
    exp = lambda t: (
        None
        if t is None
        else (
            t.reshape(B, 1).expand(B, S_Q).reshape(B * S_Q).contiguous()
            if (t.numel() == B and S_Q > 1)
            else t.reshape(B * S_Q).contiguous()
        )
    )
    _run_decode(
        qf,
        k_cache,
        extra_k_cache,
        extra_k_cache is None,
        indices,
        exp(topk_length),
        None,
        None,
        extra_indices_in_kvcache,
        exp(extra_topk_length),
        None,
        None,
        attn_sink,
        scale,
        of,
        lf,
    )
    return of.view(B, S_Q, H, D), lf.view(B, S_Q, H).transpose(1, 2).contiguous()


def rocm_sparse_attn_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    scale: float,
    head_dim: int,
    nope_head_dim: int,
    rope_head_dim: int,
    attn_sink: torch.Tensor | None,
    output: torch.Tensor,
    ragged_indices: torch.Tensor | None = None,
    ragged_indptr: torch.Tensor | None = None,
) -> None:
    """Drop-in replacement for ``vllm.models.deepseek_v4.amd.rocm.rocm_sparse_attn_prefill``."""
    if head_dim != nope_head_dim + rope_head_dim or head_dim != 512:
        raise ValueError(
            f"Expected head_dim=512 (nope+rope), got {head_dim}={nope_head_dim}+{rope_head_dim}"
        )
    _run_prefill_gathered(
        q,
        kv,
        indices,
        topk_length,
        ragged_indices,
        ragged_indptr,
        attn_sink,
        scale,
        output,
    )


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float | None = None,
    d_v: int = 512,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    config: dict | None = None,
    *,
    softmax_scale: float | None = None,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_HYGON FLASH_MLA_SPARSE_FWD")
    """Drop-in replacement for ``vllm_hcu.v1.attention.ops.flashmla.flash_mla_sparse_fwd``."""
    del config, backend
    if d_v != 512:
        raise ValueError(f"Expected d_v=512, got {d_v}")
    scale = (
        (q.shape[-1] ** -0.5)
        if (softmax_scale is None and sm_scale is None)
        else float(softmax_scale if softmax_scale is not None else sm_scale)
    )
    S_Q, H, _ = q.shape
    out = torch.empty((S_Q, H, 512), dtype=q.dtype, device=q.device)
    mx = torch.empty((S_Q, H), dtype=torch.float32, device=q.device)
    lse = torch.empty((S_Q, H), dtype=torch.float32, device=q.device)
    _run_prefill_gathered(
        q, kv, indices, topk_length, None, None, attn_sink, scale, out, mx, lse
    )
    return out, mx, lse


def deepseek_v4_sparse_attn_prefill(
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_block_table: torch.Tensor,
    swa_block_size: int,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None = None,
    compressed_k_cache: torch.Tensor | None = None,
    compressed_block_table: torch.Tensor | None = None,
    compressed_block_size: int = 0,
    topk_indices: torch.Tensor | None = None,
    compress_ratio: int = 1,
    window_size: int = 128,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """End-to-end fused paged prefill (Plain BF16/FP16 & Packed FP8 584B, zero gather workspace)."""
    ver = _resolve_version()
    _check_hip(q)
    if q.ndim != 3 or q.shape[-1] != 512:
        raise ValueError(f"Expected q [T, H, 512], got {tuple(q.shape)}")
    T, H, _ = q.shape
    out = torch.empty_like(q) if output is None else output
    if T == 0 or seq_lens.numel() == 0:
        return out
    swa_c, is_fp8 = _as_3d_cache(swa_k_cache)
    swa_bt, batch = swa_block_table.contiguous(), seq_lens.shape[0]
    if compress_ratio <= 1 or compressed_k_cache is None:
        mode, ratio, cmp_c, cmp_bt, cmp_bs, topk_2d, topk_w = (
            0,
            1,
            swa_c,
            swa_bt,
            swa_block_size,
            swa_bt,
            0,
        )
    else:
        cmp_c, cmp_fp8 = _as_3d_cache(compressed_k_cache)
        if cmp_fp8 != is_fp8:
            raise TypeError(
                "swa_k_cache and compressed_k_cache must share the same format"
            )
        if compressed_block_table is None or compressed_block_size <= 0:
            raise ValueError(
                "Compressed prefill requires compressed_block_table and positive compressed_block_size"
            )
        cmp_bt, cmp_bs, ratio = (
            compressed_block_table.contiguous(),
            compressed_block_size,
            compress_ratio,
        )
        if topk_indices is not None:
            mode, topk_2d = 2, topk_indices.reshape(T, -1).contiguous()
            topk_w = topk_2d.shape[-1]
        else:
            mode, topk_2d, topk_w = 1, cmp_bt, 0
    sink, has_sink = _prep_sink(attn_sink, H, q)
    scale_log2 = float(scale) * _LOG2E
    if ver == "v1":
        launch_prefill_paged_v1(
            q,
            swa_c,
            cmp_c,
            swa_bt,
            cmp_bt,
            topk_2d,
            query_start_loc,
            seq_lens,
            sink,
            has_sink,
            out,
            scale_log2,
            batch,
            mode,
            ratio,
            window_size,
            swa_block_size,
            cmp_bs,
            topk_w,
            is_fp8,
        )
        return out
    bh = min(32, max(16, _np2(H)))
    _v0_prefill_paged_kernel[(T, triton.cdiv(H, bh))](
        q,
        swa_c,
        cmp_c,
        swa_bt,
        cmp_bt,
        topk_2d,
        query_start_loc,
        seq_lens,
        sink,
        out,
        q.stride(0),
        q.stride(1),
        swa_c.stride(0),
        swa_c.stride(1),
        cmp_c.stride(0),
        cmp_c.stride(1),
        swa_bt.stride(0),
        cmp_bt.stride(0),
        topk_2d.stride(0),
        out.stride(0),
        out.stride(1),
        scale_log2,
        batch,
        H,
        swa_bt.shape[1],
        swa_c.shape[0],
        cmp_bt.shape[1],
        cmp_c.shape[0],
        swa_block_size,
        cmp_bs,
        topk_w,
        SINGLE=batch == 1,
        MODE=mode,
        RATIO=ratio,
        WIN=window_size,
        IS_FP8=is_fp8,
        HAS_SINK=has_sink,
        BH=bh,
        BK=32,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Live drop-in patcher for vllm.models.deepseek_v4.amd.rocm
# ---------------------------------------------------------------------------

_PATCH_MARKER = "_flaggems_dsv4_sparse_attn_patched"
_ORIG_ATTRS = "_flaggems_dsv4_orig_attrs"


def patch_vllm_deepseek_v4(
    module: Any = None, *, fuse_prefill: bool = True, fuse_decode: bool = True
) -> bool:
    """Patch ``vllm.models.deepseek_v4.amd.rocm`` in-place to run our DCU operators."""
    if module is None:
        raise ValueError(
            "patch_vllm_deepseek_v4 requires the target vllm rocm module to be passed explicitly."
        )
    if getattr(module, _PATCH_MARKER, False):
        return False
    attn_cls = getattr(module, "DeepseekV4ROCMAiterMLAAttention", None)
    orig: dict[str, Any] = {}
    for name, fn in (
        ("rocm_sparse_attn_decode", rocm_sparse_attn_decode),
        ("rocm_sparse_attn_prefill", rocm_sparse_attn_prefill),
        ("dequantize_and_gather_k_cache", dequantize_and_gather_k_cache),
        ("combine_topk_swa_indices", combine_topk_swa_indices),
        (
            "compute_global_topk_ragged_indices_and_indptr",
            compute_global_topk_ragged_indices_and_indptr,
        ),
    ):
        if hasattr(module, name):
            orig[name] = getattr(module, name)
            setattr(module, name, fn)

    if attn_cls is not None and fuse_decode and hasattr(attn_cls, "_forward_decode"):
        orig_dec = attn_cls._forward_decode
        orig["_forward_decode"] = orig_dec
        orig_dec_sig = inspect.signature(orig_dec)

        @functools.wraps(orig_dec)
        def _fg_decode(self, *args, **kwargs):
            bound = orig_dec_sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            params = bound.arguments
            q = params["q"]
            kv_cache = params["kv_cache"]
            swa_metadata = params["swa_metadata"]
            attn_metadata = params["attn_metadata"]
            swa_only = params["swa_only"]
            output = params["output"]
            adaptive_splits = params.get("adaptive_splits", False)
            num_decodes = swa_metadata.num_decodes
            num_decode_tokens = swa_metadata.num_decode_tokens
            topk_idx = topk_len = topk_rag = topk_indptr = None
            if not swa_only:
                if self.compress_ratio == 4:
                    topk_idx, topk_len = compute_global_topk_indices_and_lens(
                        self.topk_indices_buffer[:num_decode_tokens],
                        swa_metadata.token_to_req_indices,
                        attn_metadata.block_table[:num_decodes],
                        attn_metadata.block_size // self.compress_ratio,
                        swa_metadata.is_valid_token[:num_decode_tokens],
                    )
                else:
                    topk_idx, topk_len = (
                        attn_metadata.c128a_global_decode_topk_indices,
                        attn_metadata.c128a_decode_topk_lens,
                    )
                    topk_rag, topk_indptr = (
                        attn_metadata.c128a_decode_topk_ragged_indices,
                        attn_metadata.c128a_decode_topk_ragged_indptr,
                    )
            return rocm_sparse_attn_decode(
                q,
                kv_cache,
                self.swa_cache_layer.kv_cache,
                swa_only,
                topk_idx,
                topk_len,
                swa_metadata.decode_swa_indices,
                swa_metadata.decode_swa_lens,
                swa_metadata.decode_swa_ragged_indices,
                swa_metadata.decode_swa_ragged_indptr,
                topk_rag,
                topk_indptr,
                self.attn_sink,
                self.scale,
                self.head_dim,
                self.nope_head_dim,
                self.rope_head_dim,
                output,
                adaptive_splits=adaptive_splits,
            )

        setattr(attn_cls, "_forward_decode", _fg_decode)

    if attn_cls is not None and fuse_prefill and hasattr(attn_cls, "_forward_prefill"):
        orig_pre = attn_cls._forward_prefill
        orig["_forward_prefill"] = orig_pre

        @functools.wraps(orig_pre)
        def _fg_prefill(
            self,
            q,
            positions,
            compressed_k_cache,
            swa_k_cache,
            output,
            attn_metadata,
            swa_metadata,
        ):
            if (
                getattr(swa_metadata, "prefill_left_visible", None) is not None
                or getattr(self, "max_image_tokens", 0) != 0
            ):
                return orig_pre(
                    self,
                    q,
                    positions,
                    compressed_k_cache,
                    swa_k_cache,
                    output,
                    attn_metadata,
                    swa_metadata,
                )
            del positions
            swa_only = attn_metadata is None or self.compress_ratio <= 1
            nd, np_ = swa_metadata.num_decodes, swa_metadata.num_prefills
            ndt, npt = swa_metadata.num_decode_tokens, swa_metadata.num_prefill_tokens
            cmp_bt = None if swa_only else attn_metadata.block_table[nd : nd + np_]
            cmp_bs = 0 if swa_only else attn_metadata.block_size // self.compress_ratio
            topk = (
                None
                if (swa_only or self.compress_ratio != 4)
                else self.topk_indices_buffer[ndt : ndt + npt]
            )
            deepseek_v4_sparse_attn_prefill(
                q,
                swa_k_cache,
                swa_metadata.block_table[nd : nd + np_],
                swa_metadata.block_size,
                swa_metadata.query_start_loc[nd : nd + np_ + 1],
                swa_metadata.prefill_seq_lens,
                self.scale,
                self.attn_sink,
                None if swa_only else compressed_k_cache,
                cmp_bt,
                cmp_bs,
                topk,
                1 if swa_only else self.compress_ratio,
                self.window_size,
                output,
            )

        setattr(attn_cls, "_forward_prefill", _fg_prefill)

    setattr(module, _ORIG_ATTRS, orig)
    setattr(module, _PATCH_MARKER, True)
    return True


def unpatch_vllm_deepseek_v4(module: Any = None) -> bool:
    """Restore original functions on ``vllm.models.deepseek_v4.amd.rocm``."""
    if module is None:
        raise ValueError(
            "unpatch_vllm_deepseek_v4 requires the target vllm rocm module to be passed explicitly."
        )
    if not getattr(module, _PATCH_MARKER, False):
        return False
    orig = getattr(module, _ORIG_ATTRS, {})
    attn_cls = getattr(module, "DeepseekV4ROCMAiterMLAAttention", None)
    for name, fn in orig.items():
        setattr(
            (
                attn_cls
                if name in ("_forward_decode", "_forward_prefill")
                and attn_cls is not None
                else module
            ),
            name,
            fn,
        )
    delattr(module, _ORIG_ATTRS)
    setattr(module, _PATCH_MARKER, False)
    return True


__all__ = [
    "bf16_sparse_attn_decode",
    "combine_topk_swa_indices",
    "compute_global_topk_indices_and_lens",
    "compute_global_topk_ragged_indices_and_indptr",
    "deepseek_v4_sparse_attn_prefill",
    "dequantize_and_gather_k_cache",
    "flash_mla_sparse_fwd",
    "flash_mla_with_kvcache",
    "gather_bf16_k_cache",
    "patch_vllm_deepseek_v4",
    "rocm_sparse_attn_decode",
    "rocm_sparse_attn_prefill",
    "unpatch_vllm_deepseek_v4",
]
