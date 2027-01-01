# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 block-sparse GQA attention over a paged KV cache.

Triton kernels for Enflame GCU: a q-outer prefill kernel and an online-softmax
decode kernel. Both consume vLLM's packed page layout and block contract:

    kv_cache:    [num_blocks, num_kv_heads, 128, 2 * head_dim]
                 K = [..., :head_dim]   V = [..., head_dim:]
    topk_idx:    [num_kv_heads, total_q, topk]   int32, -1 == hole
    block_table: [batch, max_blocks]             int32

One sparse block maps to exactly one KV page. Online softmax matches the
vLLM reference numerically. Unsupported input raises ``NotImplementedError``
with no torch compute fallback.
"""

import torch
import triton
import triton.language as tl

# One sparse block maps to exactly one KV page.
SPARSE_BLOCK_SIZE = 128

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_SUPPORTED_KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)

_KV_SCALE_NONE = 0
_KV_SCALE_SCALAR = 1
_KV_SCALE_PER_TOKEN_HEAD = 2
_DECODE_TARGET_PROGRAMS = 48


@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _gqa_sparse_fwd_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    kv_cache_ptr,  # [num_blocks, num_kv_heads, 128, 2*head_dim]
    k_scale_ptr,
    v_scale_ptr,
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # [total_q, num_heads, head_dim]
    block_table_ptr,  # [batch, max_blocks]
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    num_kv_heads,
    gqa_group_size,
    head_dim,
    max_topk,
    sm_scale,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kv_blk,
    stride_kv_h,
    stride_kv_pos,
    stride_kv_d,
    stride_ks_h,
    stride_ks_t,
    stride_vs_h,
    stride_vs_t,
    stride_th,
    stride_tn,
    stride_tk,
    stride_on,
    stride_oh,
    stride_od,
    stride_bt_b,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    USE_FP8: tl.constexpr,
    KV_SCALE_MODE: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_h = pid_kh * gqa_group_size
    q_start = tl.load(cu_seqlens_q + pid_b)
    q_len = tl.load(cu_seqlens_q + pid_b + 1) - q_start
    if pid_q >= q_len:
        return
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    q_abs = prefix_len + pid_q
    valid_blocks = (q_abs + BLOCK_SIZE_K) // BLOCK_SIZE_K
    real_topk = tl.minimum(max_topk, valid_blocks)
    num_kv_blocks = (seq_len + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K

    bt_row = block_table_ptr + pid_b * stride_bt_b
    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    off_h = tl.arange(0, BLOCK_SIZE_H)
    d_mask = off_d < head_dim
    h_mask = off_h < gqa_group_size
    q = tl.load(
        q_ptr
        + (q_start + pid_q) * stride_qn
        + (pid_h + off_h)[:, None] * stride_qh
        + off_d[None, :] * stride_qd,
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    off_q = pid_q + prefix_len - off_n

    m_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_SIZE_H,), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_D), dtype=tl.float32)
    idx_base = t_ptr + (q_start + pid_q) * stride_tn + pid_kh * stride_th
    for i in tl.range(0, real_topk):
        blk = tl.load(idx_base + i * stride_tk).to(tl.int32)
        valid_blk = (blk >= 0) & (blk < num_kv_blocks)
        safe_blk = tl.where(valid_blk, blk, 0)
        c = safe_blk * BLOCK_SIZE_K
        page = tl.load(bt_row + safe_blk).to(tl.int64)
        pos = c + off_n
        pos_mask = (pos < seq_len) & valid_blk
        if USE_FP8:
            k = tl.load(
                kv_cache_ptr
                + page * stride_kv_blk
                + pid_kh * stride_kv_h
                + off_d[:, None] * stride_kv_d
                + off_n[None, :] * stride_kv_pos,
                mask=d_mask[:, None] & pos_mask[None, :],
                other=0.0,
            )
            k = k.to(q.dtype)
            if KV_SCALE_MODE == 1:
                k = (k * tl.load(k_scale_ptr)).to(q.dtype)
            elif KV_SCALE_MODE == 2:
                k_scale = tl.load(
                    k_scale_ptr
                    + pid_kh * stride_ks_h
                    + (page * BLOCK_SIZE_K + off_n) * stride_ks_t,
                    mask=pos_mask,
                    other=1.0,
                )
                k = (k * k_scale[None, :]).to(q.dtype)
        else:
            k = tl.trans(
                tl.load(
                    kv_cache_ptr
                    + page * stride_kv_blk
                    + pid_kh * stride_kv_h
                    + off_n[:, None] * stride_kv_pos
                    + off_d[None, :] * stride_kv_d,
                    mask=pos_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
            )
        v = tl.load(
            kv_cache_ptr
            + page * stride_kv_blk
            + pid_kh * stride_kv_h
            + off_n[:, None] * stride_kv_pos
            + (head_dim + off_d[None, :]) * stride_kv_d,
            mask=pos_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        if USE_FP8:
            v = v.to(q.dtype)
            if KV_SCALE_MODE == 1:
                v = (v * tl.load(v_scale_ptr)).to(q.dtype)
            elif KV_SCALE_MODE == 2:
                v_scale = tl.load(
                    v_scale_ptr
                    + pid_kh * stride_vs_h
                    + (page * BLOCK_SIZE_K + off_n) * stride_vs_t,
                    mask=pos_mask,
                    other=1.0,
                )
                v = (v * v_scale[:, None]).to(q.dtype)
        qmask = (off_q[None, :] >= c) & pos_mask[None, :]
        okf = qmask.to(tl.float32)
        qk = tl.dot(q, k) * sm_scale
        qk = qk * okf + (okf - 1.0) * 1e9
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(valid_blk, m_ij, 0.0)
        p = tl.exp(qk - m_safe[:, None]) * okf
        l_ij = tl.sum(p, axis=1)
        alpha = tl.where(valid_blk, tl.exp(m_i - m_safe), 1.0)
        acc_o = tl.dot(p.to(v.dtype), v, acc=acc_o * alpha[:, None])
        l_i = l_i * alpha + l_ij
        m_i = tl.where(valid_blk, m_safe, m_i)
    acc_o = acc_o * (1.0 / l_i)[:, None]
    tl.store(
        o_ptr
        + (q_start + pid_q) * stride_on
        + (pid_h + off_h)[:, None] * stride_oh
        + off_d[None, :] * stride_od,
        acc_o.to(o_ptr.dtype.element_ty),
        mask=h_mask[:, None] & d_mask[None, :],
    )


@triton.jit(do_not_specialize=["decode_query_len"])
def _gqa_sparse_decode_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    kv_cache_ptr,  # [num_blocks, num_kv_heads, 128, 2*head_dim]
    k_scale_ptr,
    v_scale_ptr,
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # [total_q, num_heads, head_dim]
    o_partial_ptr,  # [num_chunks, total_q, num_heads, head_dim]
    lse_partial_ptr,  # [num_chunks, total_q, num_heads]
    block_table_ptr,  # [num_reqs, max_blocks]
    seq_lens,  # [num_reqs]
    total_q,
    num_heads,
    gqa_group_size,
    head_dim,
    max_topk,
    sm_scale,
    decode_query_len,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kv_blk,
    stride_kv_h,
    stride_kv_pos,
    stride_kv_d,
    stride_ks_h,
    stride_ks_t,
    stride_vs_h,
    stride_vs_t,
    stride_th,
    stride_tn,
    stride_tk,
    stride_on,
    stride_oh,
    stride_od,
    stride_bt_b,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    USE_FP8: tl.constexpr,
    KV_SCALE_MODE: tl.constexpr,
    NUM_TOPK_CHUNKS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MERGE: tl.constexpr,
):
    if MERGE:
        m_pid_b = tl.program_id(0)
        m_pid_h = tl.program_id(1)
        m_off_d = tl.arange(0, BLOCK_SIZE_D)
        m_off_c = tl.arange(0, NUM_TOPK_CHUNKS)
        m_d_mask = m_off_d < head_dim
        m_s_c_o = total_q * num_heads * head_dim
        m_s_b_o = num_heads * head_dim
        m_s_c_l = total_q * num_heads
        m_s_b_l = num_heads
        m_o_tile = tl.load(
            o_partial_ptr
            + m_off_c[:, None] * m_s_c_o
            + m_pid_b * m_s_b_o
            + m_pid_h * head_dim
            + m_off_d[None, :],
            mask=m_d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        m_lse = tl.load(
            lse_partial_ptr + m_off_c * m_s_c_l + m_pid_b * m_s_b_l + m_pid_h
        )
        m_lse_max = tl.max(m_lse, axis=0)
        m_w = tl.exp(m_lse - m_lse_max)
        m_w = m_w / tl.sum(m_w, axis=0)
        m_out = tl.sum(m_o_tile * m_w[:, None], axis=0)
        tl.store(
            o_ptr + m_pid_b * stride_on + m_pid_h * stride_oh + m_off_d * stride_od,
            m_out.to(o_ptr.dtype.element_ty),
            mask=m_d_mask,
        )
        return
    pid_bc = tl.program_id(0)
    pid_kh = tl.program_id(1)
    if SPLIT_K:
        pid_b = pid_bc % total_q
        pid_c = pid_bc // total_q
    else:
        pid_b = pid_bc
        pid_c = 0
    pid_h = pid_kh * gqa_group_size
    req_id = pid_b // decode_query_len
    q_offset = pid_b - req_id * decode_query_len
    seq_len = tl.load(seq_lens + req_id)
    query_pos = seq_len - decode_query_len + q_offset
    kv_len = tl.maximum(query_pos + 1, 0)
    num_blocks = (kv_len + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    real_topk = tl.minimum(max_topk, num_blocks)
    if SPLIT_K:
        chunk_size_topk = (max_topk + NUM_TOPK_CHUNKS - 1) // NUM_TOPK_CHUNKS
        start_topk = pid_c * chunk_size_topk
        end_topk = tl.minimum(start_topk + chunk_size_topk, real_topk)
    else:
        start_topk = 0
        end_topk = real_topk

    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    off_h = tl.arange(0, BLOCK_SIZE_H)
    d_mask = off_d < head_dim
    h_mask = off_h < gqa_group_size
    q = tl.load(
        q_ptr
        + pid_b * stride_qn
        + (pid_h + off_h)[:, None] * stride_qh
        + off_d[None, :] * stride_qd,
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    idx_base = t_ptr + pid_kh * stride_th + pid_b * stride_tn
    bt_row = block_table_ptr + req_id * stride_bt_b

    m_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_SIZE_H,), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_D), dtype=tl.float32)
    for i in tl.range(start_topk, end_topk):
        blk = tl.load(idx_base + i * stride_tk).to(tl.int32)
        valid_blk = (blk >= 0) & (blk < num_blocks)
        safe_blk = tl.where(valid_blk, blk, 0)
        c = safe_blk * BLOCK_SIZE_K
        page = tl.load(bt_row + safe_blk).to(tl.int64)
        pos = c + off_n
        pos_mask = (pos < kv_len) & valid_blk
        if USE_FP8:
            k = tl.load(
                kv_cache_ptr
                + page * stride_kv_blk
                + pid_kh * stride_kv_h
                + off_d[:, None] * stride_kv_d
                + off_n[None, :] * stride_kv_pos,
                mask=d_mask[:, None] & pos_mask[None, :],
                other=0.0,
            )
            k = k.to(q.dtype)
            if KV_SCALE_MODE == 1:
                k = (k * tl.load(k_scale_ptr)).to(q.dtype)
            elif KV_SCALE_MODE == 2:
                k_scale = tl.load(
                    k_scale_ptr
                    + pid_kh * stride_ks_h
                    + (page * BLOCK_SIZE_K + off_n) * stride_ks_t,
                    mask=pos_mask,
                    other=1.0,
                )
                k = (k * k_scale[None, :]).to(q.dtype)
        else:
            k = tl.trans(
                tl.load(
                    kv_cache_ptr
                    + page * stride_kv_blk
                    + pid_kh * stride_kv_h
                    + off_n[:, None] * stride_kv_pos
                    + off_d[None, :] * stride_kv_d,
                    mask=pos_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
            )
        v = tl.load(
            kv_cache_ptr
            + page * stride_kv_blk
            + pid_kh * stride_kv_h
            + off_n[:, None] * stride_kv_pos
            + (head_dim + off_d[None, :]) * stride_kv_d,
            mask=pos_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        if USE_FP8:
            v = v.to(q.dtype)
            if KV_SCALE_MODE == 1:
                v = (v * tl.load(v_scale_ptr)).to(q.dtype)
            elif KV_SCALE_MODE == 2:
                v_scale = tl.load(
                    v_scale_ptr
                    + pid_kh * stride_vs_h
                    + (page * BLOCK_SIZE_K + off_n) * stride_vs_t,
                    mask=pos_mask,
                    other=1.0,
                )
                v = (v * v_scale[:, None]).to(q.dtype)
        okf = pos_mask[None, :].to(tl.float32)
        qk = tl.dot(q, k) * sm_scale
        qk = qk * okf + (okf - 1.0) * 1e9
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(valid_blk, m_ij, 0.0)
        p = tl.exp(qk - m_safe[:, None]) * okf
        l_ij = tl.sum(p, axis=1)
        alpha = tl.where(valid_blk, tl.exp(m_i - m_safe), 1.0)
        acc_o = tl.dot(p.to(v.dtype), v, acc=acc_o * alpha[:, None])
        l_i = l_i * alpha + l_ij
        m_i = tl.where(valid_blk, m_safe, m_i)
    scale = tl.where(
        l_i > 0.0,
        1.0 / tl.where(l_i > 0.0, l_i, 1.0),
        tl.where(m_i > float("-inf"), float("inf"), 0.0),
    )
    acc_o = acc_o * scale[:, None]
    if SPLIT_K:
        s_c_o = total_q * num_heads * head_dim
        s_b_o = num_heads * head_dim
        tl.store(
            o_partial_ptr
            + pid_c * s_c_o
            + pid_b * s_b_o
            + (pid_h + off_h)[:, None] * head_dim
            + off_d[None, :],
            acc_o.to(o_partial_ptr.dtype.element_ty),
            mask=h_mask[:, None] & d_mask[None, :],
        )
        s_c_l = total_q * num_heads
        lse_i = tl.where(
            l_i > 0.0,
            m_i + tl.log(tl.where(l_i > 0.0, l_i, 1.0)),
            float("-inf"),
        )
        tl.store(
            lse_partial_ptr + pid_c * s_c_l + pid_b * num_heads + pid_h + off_h,
            lse_i,
            mask=h_mask,
        )
    else:
        tl.store(
            o_ptr
            + pid_b * stride_on
            + (pid_h + off_h)[:, None] * stride_oh
            + off_d[None, :] * stride_od,
            acc_o.to(o_ptr.dtype.element_ty),
            mask=h_mask[:, None] & d_mask[None, :],
        )


def is_available() -> bool:
    """Whether the GCU Triton kernel backend is available."""
    return True


def _check_common(q, kv_cache, topk_idx, block_table, output, num_kv_heads, sm_scale):
    """Validate the contract shared by prefill and decode.

    Metadata reads only; contents of the device index tensors are never read
    back, so selected-ID and length bounds stay the caller's responsibility.
    """
    if not isinstance(num_kv_heads, int) or isinstance(num_kv_heads, bool):
        raise ValueError("num_kv_heads must be a host int")
    if num_kv_heads < 1:
        raise ValueError("num_kv_heads must be positive")
    if q.ndim != 3:
        raise ValueError("q must be [total_q, num_heads, head_dim]")
    # Dtype support is checked before the output/q agreement so that an
    # unsupported q dtype reports the unsupported dtype rather than a
    # mismatch against an output that happens to be BF16.
    if q.dtype != torch.bfloat16:
        raise NotImplementedError("MiniMax M3 sparse attention requires BF16 Q/output")
    if output.shape != q.shape:
        raise ValueError("output must have the same shape as q")
    if output.dtype != q.dtype:
        raise ValueError("output must have the same dtype as q")
    num_heads = q.shape[1]
    if num_heads % num_kv_heads:
        raise ValueError("num_heads must be divisible by num_kv_heads")
    if q.device.type not in ("cuda", "gcu"):
        raise NotImplementedError("MiniMax M3 sparse attention requires a GCU device")
    if q.requires_grad or kv_cache.requires_grad:
        raise NotImplementedError("MiniMax M3 sparse attention is inference only")
    head_dim = q.shape[-1]
    if kv_cache.ndim != 4:
        raise ValueError(
            "kv_cache must be packed [num_blocks, num_kv_heads, 128, 2 * head_dim]"
        )
    if kv_cache.shape[1:] != (num_kv_heads, SPARSE_BLOCK_SIZE, 2 * head_dim):
        raise ValueError(
            "kv_cache must be [num_blocks, num_kv_heads, "
            f"{SPARSE_BLOCK_SIZE}, 2 * head_dim]; got {tuple(kv_cache.shape)}"
        )
    if kv_cache.dtype not in _SUPPORTED_KV_DTYPES:
        raise NotImplementedError(
            "kv_cache must be BF16 or FP8 (e4m3/e5m2); got " f"{kv_cache.dtype}"
        )
    if topk_idx.ndim != 3:
        raise ValueError("topk_idx must be [num_kv_heads, total_q, topk]")
    if topk_idx.shape[0] != num_kv_heads or topk_idx.shape[1] != q.shape[0]:
        raise ValueError(
            "topk_idx must be [num_kv_heads, total_q, topk]; got "
            f"{tuple(topk_idx.shape)}"
        )
    if block_table.ndim != 2:
        raise ValueError("block_table must be [batch, max_blocks]")
    for name, tensor in (("topk_idx", topk_idx), ("block_table", block_table)):
        if tensor.dtype != torch.int32:
            raise ValueError(f"{name} must be int32")
    for name, tensor in (
        ("kv_cache", kv_cache),
        ("topk_idx", topk_idx),
        ("block_table", block_table),
        ("output", output),
    ):
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
    if isinstance(sm_scale, bool) or not isinstance(sm_scale, (int, float)):
        raise ValueError("sm_scale must be a host float")
    if sm_scale != sm_scale or sm_scale in (float("inf"), float("-inf")):
        raise ValueError("sm_scale must be finite")


def _check_scales(q, k_scale, v_scale):
    if (k_scale is None) != (v_scale is None):
        raise ValueError("k_scale and v_scale must be provided together")
    if k_scale is None:
        return
    for name, tensor in (("k_scale", k_scale), ("v_scale", v_scale)):
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be float32")
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")


def _kv_scale_args(output, num_kv_heads, k_scale, v_scale):
    if k_scale is None and v_scale is None:
        return output, output, 0, 0, 0, 0, _KV_SCALE_NONE
    if k_scale.numel() == 1 and v_scale.numel() == 1:
        return k_scale, v_scale, 0, 0, 0, 0, _KV_SCALE_SCALAR
    if k_scale.dim() == 2 and v_scale.dim() == 2:
        if k_scale.shape[0] != num_kv_heads or v_scale.shape[0] != num_kv_heads:
            raise ValueError(
                "per-token/head KV scales must have shape "
                f"[{num_kv_heads}, max_kv_tokens]"
            )
        if k_scale.shape != v_scale.shape:
            raise ValueError("k_scale and v_scale must have matching shapes")
        return (
            k_scale,
            v_scale,
            k_scale.stride(0),
            k_scale.stride(1),
            v_scale.stride(0),
            v_scale.stride(1),
            _KV_SCALE_PER_TOKEN_HEAD,
        )
    raise ValueError(
        "MiniMax-M3 sparse attention supports scalar KV scales or "
        "[num_kv_heads, max_kv_tokens] per-token/head scales"
    )


def minimax_m3_sparse_attn(
    q,
    kv_cache,
    topk_idx,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len,
    num_kv_heads,
    sm_scale,
    output,
    k_scale=None,
    v_scale=None,
):
    """Block-sparse GQA prefill attention over the selected blocks.

    Writes into ``output`` and returns it. ``block_size_q == 1``: every query
    token carries its own selected-block list.

    Args:
        q: ``[total_q, num_heads, head_dim]`` BF16.
        kv_cache: ``[num_blocks, num_kv_heads, 128, 2 * head_dim]``.
        topk_idx: ``[num_kv_heads, total_q, topk]`` int32; ``-1`` is a hole.
        block_table: ``[batch, max_blocks]`` int32.
        cu_seqlens_q: ``[batch + 1]`` int32 cumulative query offsets.
        seq_lens: ``[batch]`` int32 total sequence lengths.
        prefix_lens: ``[batch]`` int32 cached prefix lengths.
        max_query_len: host int, max per-request query length.
        num_kv_heads: host int.
        sm_scale: host float softmax scale.
        output: ``[total_q, num_heads, head_dim]`` BF16, must not alias inputs.
        k_scale, v_scale: optional paired FP32 scale tensors for FP8 KV.

    Raises:
        NotImplementedError: unsupported dtype/layout/device. There is no
            torch compute fallback.
    """
    _check_common(q, kv_cache, topk_idx, block_table, output, num_kv_heads, sm_scale)
    _check_scales(q, k_scale, v_scale)
    if isinstance(max_query_len, bool) or not isinstance(max_query_len, int):
        raise ValueError("max_query_len must be a host int")
    if max_query_len < 0:
        raise ValueError("max_query_len must be non-negative")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_q.numel() < 2:
        raise ValueError("cu_seqlens_q must be [batch + 1]")
    batch = cu_seqlens_q.numel() - 1
    for name, tensor in (("seq_lens", seq_lens), ("prefix_lens", prefix_lens)):
        if tensor.shape != (batch,):
            raise ValueError(f"{name} must be [batch] matching cu_seqlens_q")
    for name, tensor in (
        ("cu_seqlens_q", cu_seqlens_q),
        ("seq_lens", seq_lens),
        ("prefix_lens", prefix_lens),
    ):
        if tensor.dtype != torch.int32:
            raise ValueError(f"{name} must be int32")
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
    if block_table.shape[0] != batch:
        raise ValueError("block_table batch dim must match cu_seqlens_q")
    if q.shape[0] == 0:
        return output
    if max_query_len == 0:
        raise ValueError("non-empty q requires a positive max_query_len")
    _, num_heads, head_dim = q.shape
    gqa_group_size = num_heads // num_kv_heads
    topk = topk_idx.shape[-1]
    use_fp8 = kv_cache.dtype in _FP8_DTYPES
    (
        k_scale_arg,
        v_scale_arg,
        stride_ks_h,
        stride_ks_t,
        stride_vs_h,
        stride_vs_t,
        kv_scale_mode,
    ) = (
        _kv_scale_args(output, num_kv_heads, k_scale, v_scale)
        if use_fp8
        else (output, output, 0, 0, 0, 0, _KV_SCALE_NONE)
    )
    block_size_d = triton.next_power_of_2(head_dim)
    block_size_h = triton.next_power_of_2(gqa_group_size)
    grid = (max_query_len, num_kv_heads, batch)
    _gqa_sparse_fwd_kernel[grid](
        q,
        kv_cache,
        k_scale_arg,
        v_scale_arg,
        topk_idx,
        output,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        num_kv_heads,
        gqa_group_size,
        head_dim,
        topk,
        float(sm_scale),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        kv_cache.stride(3),
        stride_ks_h,
        stride_ks_t,
        stride_vs_h,
        stride_vs_t,
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        BLOCK_SIZE_D=block_size_d,
        BLOCK_SIZE_H=block_size_h,
        USE_FP8=use_fp8,
        KV_SCALE_MODE=kv_scale_mode,
        num_warps=1,
    )
    return output


def minimax_m3_sparse_attn_decode(
    q,
    kv_cache,
    topk_idx,
    block_table,
    seq_lens,
    num_kv_heads,
    sm_scale,
    output,
    decode_query_len,
    k_scale=None,
    v_scale=None,
):
    """Block-sparse GQA decode attention over the selected blocks.

    Writes into ``output`` and returns it. Online softmax over the selected
    blocks per query token and KV head.

    Args:
        q: ``[total_q, num_heads, head_dim]`` BF16, with
            ``total_q == num_reqs * decode_query_len``.
        kv_cache: ``[num_blocks, num_kv_heads, 128, 2 * head_dim]``.
        topk_idx: ``[num_kv_heads, total_q, topk]`` int32; ``-1`` is a hole.
        block_table: ``[num_reqs, max_blocks]`` int32.
        seq_lens: ``[num_reqs]`` int32.
        num_kv_heads: host int.
        sm_scale: host float softmax scale.
        output: ``[total_q, num_heads, head_dim]`` BF16, must not alias inputs.
        decode_query_len: host int, query tokens per request.
        k_scale, v_scale: optional paired FP32 scale tensors for FP8 KV.

    Raises:
        NotImplementedError: unsupported dtype/layout/device. There is no
            torch compute fallback.
    """
    _check_common(q, kv_cache, topk_idx, block_table, output, num_kv_heads, sm_scale)
    _check_scales(q, k_scale, v_scale)
    if isinstance(decode_query_len, bool) or not isinstance(decode_query_len, int):
        raise ValueError("decode_query_len must be a host int")
    if decode_query_len < 1:
        raise ValueError("decode_query_len must be positive")
    if seq_lens.ndim != 1:
        raise ValueError("seq_lens must be [num_reqs]")
    if seq_lens.dtype != torch.int32:
        raise ValueError("seq_lens must be int32")
    if seq_lens.device != q.device:
        raise ValueError("seq_lens must be on the same device as q")
    if block_table.shape[0] != seq_lens.shape[0]:
        raise ValueError("block_table and seq_lens must agree on num_reqs")
    if q.shape[0] != seq_lens.shape[0] * decode_query_len:
        raise ValueError("total_q must equal num_reqs * decode_query_len")
    if q.shape[0] == 0:
        return output
    total_q, num_heads, head_dim = q.shape
    gqa_group_size = num_heads // num_kv_heads
    topk = topk_idx.shape[-1]
    use_fp8 = kv_cache.dtype in _FP8_DTYPES
    (
        k_scale_arg,
        v_scale_arg,
        stride_ks_h,
        stride_ks_t,
        stride_vs_h,
        stride_vs_t,
        kv_scale_mode,
    ) = (
        _kv_scale_args(output, num_kv_heads, k_scale, v_scale)
        if use_fp8
        else (output, output, 0, 0, 0, 0, _KV_SCALE_NONE)
    )
    block_size_d = triton.next_power_of_2(head_dim)
    block_size_h = max(16, triton.next_power_of_2(gqa_group_size))
    base_programs = total_q * num_kv_heads
    num_chunks = 1
    if topk >= 2 and base_programs < _DECODE_TARGET_PROGRAMS:
        want = min(topk, _DECODE_TARGET_PROGRAMS // base_programs)
        if want >= 2:
            num_chunks = 1 << (want.bit_length() - 1)
    if num_chunks > 1:
        o_partial = torch.empty(
            num_chunks, total_q, num_heads, head_dim, dtype=q.dtype, device=q.device
        )
        lse_partial = torch.empty(
            num_chunks, total_q, num_heads, dtype=torch.float32, device=q.device
        )
    else:
        o_partial = output
        lse_partial = output

    def _launch(grid, split_k, merge):
        _gqa_sparse_decode_kernel[grid](
            q,
            kv_cache,
            k_scale_arg,
            v_scale_arg,
            topk_idx,
            output,
            o_partial,
            lse_partial,
            block_table,
            seq_lens,
            total_q,
            num_heads,
            gqa_group_size,
            head_dim,
            topk,
            float(sm_scale),
            decode_query_len,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            kv_cache.stride(3),
            stride_ks_h,
            stride_ks_t,
            stride_vs_h,
            stride_vs_t,
            topk_idx.stride(0),
            topk_idx.stride(1),
            topk_idx.stride(2),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            block_table.stride(0),
            BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
            BLOCK_SIZE_H=block_size_h,
            BLOCK_SIZE_D=block_size_d,
            USE_FP8=use_fp8,
            KV_SCALE_MODE=kv_scale_mode,
            NUM_TOPK_CHUNKS=num_chunks,
            SPLIT_K=split_k,
            MERGE=merge,
            num_warps=1,
        )

    if num_chunks > 1:
        _launch((total_q * num_chunks, num_kv_heads), True, False)
        _launch((total_q, num_heads), False, True)
    else:
        _launch((total_q, num_kv_heads), False, False)
    return output
