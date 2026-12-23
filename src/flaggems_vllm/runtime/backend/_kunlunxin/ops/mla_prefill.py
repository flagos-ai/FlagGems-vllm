"""Kunlunxin (XPU) specialization of MLA prefill attention for P800.

The generic single-kernel online-softmax implementation cannot be lowered by the
XPU backend (``pipeline event id 64 exceeds the limit 64``); fusing ``tl.dot``
with softmax reductions is also unreliable there.  This file splits the op into
straight-line kernels, none of which mixes ``tl.dot`` with a reduction/exp:

  _qk_kernel       : Q @ K^T (512 + 64 split dot) -> fp32 logits
  _softmax_kernel  : softmax over each (head, query row), 1-D 64-wide tiles
  _pv_kernel       : P @ V (fp32 accumulate) -> out_ws
  _pack_kernel     : copy valid rows from padded out_ws into the output tensor

All intermediate buffers are padded to whole 64-row/64-col tiles so every store
is unmasked (masked stores are unreliable on this backend).
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BM = 64
_BK = 64
_BDV = 256
_DP = 512


@triton.jit
def _qk_kernel(
    q_ptr,
    k_ptr,
    logits_ptr,
    cu_q_ptr,
    cu_k_ptr,
    tile_batch_ptr,
    tile_m_ptr,
    q_pad_off_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    logits_hstride,
    logits_rstride,
    H: tl.constexpr,
    HK: tl.constexpr,
    DQK: tl.constexpr,
    TD: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    btile = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    ktile = tl.program_id(2)

    batch = tl.load(tile_batch_ptr + btile)
    m_off = tl.load(tile_m_ptr + btile)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    q_len = q_end - q_start
    k_start = tl.load(cu_k_ptr + batch)
    k_end = tl.load(cu_k_ptr + batch + 1)
    k_len = k_end - k_start

    n_off = ktile * BK
    if n_off >= k_len:
        return

    group = H // HK
    kv_head = head // group
    pad_row = tl.load(q_pad_off_ptr + batch) + m_off

    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BK)
    qm = ((m_off + offs_m) < q_len)[:, None]
    km = ((n_off + offs_n) < k_len)[:, None]

    q_base = (
        q_ptr
        + (q_start + m_off + offs_m).to(tl.int64)[:, None] * stride_qt
        + head * stride_qh
    )
    k_base = (
        k_ptr
        + (k_start + n_off + offs_n).to(tl.int64)[:, None] * stride_kt
        + kv_head * stride_kh
    )

    offs_d = tl.arange(0, 512)
    q0 = tl.load(q_base + offs_d[None, :] * stride_qd, mask=qm, other=0.0)
    k0 = tl.load(k_base + offs_d[None, :] * stride_kd, mask=km, other=0.0)
    acc = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
    if TD > 0:
        offs_td = 512 + tl.arange(0, TD)
        q1 = tl.load(q_base + offs_td[None, :] * stride_qd, mask=qm, other=0.0)
        k1 = tl.load(k_base + offs_td[None, :] * stride_kd, mask=km, other=0.0)
        acc = tl.dot(q1, tl.trans(k1), acc, out_dtype=tl.float32)

    out_ptrs = (
        logits_ptr
        + head * logits_hstride
        + (pad_row + offs_m).to(tl.int64)[:, None] * logits_rstride
        + (n_off + offs_n)[None, :]
    )
    tl.store(out_ptrs, acc)


@triton.jit
def _softmax_kernel(
    logits_ptr,
    probs_ptr,
    cu_k_ptr,
    prow_batch_ptr,
    prow_m_ptr,
    scale,
    l_hstride,
    l_rstride,
    H: tl.constexpr,
    BK: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    head = pid % H
    prow = pid // H

    batch = tl.load(prow_batch_ptr + prow)
    m = tl.load(prow_m_ptr + prow)
    k_start = tl.load(cu_k_ptr + batch)
    k_end = tl.load(cu_k_ptr + batch + 1)
    k_len = k_end - k_start

    row = head * l_hstride + prow.to(tl.int64) * l_rstride
    base = logits_ptr + row
    pbase = probs_ptr + row
    offs = tl.arange(0, BK)
    NK = tl.cdiv(k_len, BK)

    run_max = float("-inf")
    for it in range(NK):
        n = it * BK + offs
        x = tl.load(base + n) * scale
        valid = n < k_len
        if CAUSAL:
            valid = valid & (n <= m)
        x = tl.where(valid, x, float("-inf"))
        run_max = tl.maximum(run_max, tl.max(x))

    safe_max = tl.where(run_max != float("-inf"), run_max, 0.0)
    run_sum = 0.0
    for it in range(NK):
        n = it * BK + offs
        x = tl.load(base + n) * scale
        valid = n < k_len
        if CAUSAL:
            valid = valid & (n <= m)
        x = tl.where(valid, x, float("-inf"))
        run_sum += tl.sum(tl.math.exp(x - safe_max))

    inv_sum = 1.0 / tl.where(run_sum > 0.0, run_sum, 1.0)
    for it in range(NK):
        n = it * BK + offs
        x = tl.load(base + n) * scale
        valid = n < k_len
        if CAUSAL:
            valid = valid & (n <= m)
        x = tl.where(valid, x, float("-inf"))
        p = tl.math.exp(x - safe_max) * inv_sum
        p = tl.where(valid, p, 0.0)
        tl.store(pbase + n, p.to(probs_ptr.dtype.element_ty))


@triton.jit
def _pad_v_kernel(
    v_ptr,
    v_pad_ptr,
    cu_k_ptr,
    kprow_batch_ptr,
    kprow_m_ptr,
    stride_vt,
    stride_vh,
    stride_vd,
    HK: tl.constexpr,
    DV: tl.constexpr,
    BDV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    vtile = tl.program_id(1)
    krow = pid // HK
    kv_head = pid % HK
    batch = tl.load(kprow_batch_ptr + krow)
    local = tl.load(kprow_m_ptr + krow)
    src_row = tl.load(cu_k_ptr + batch) + local
    offs_v = vtile * BDV + tl.arange(0, BDV)
    val = tl.load(
        v_ptr
        + src_row.to(tl.int64) * stride_vt
        + kv_head * stride_vh
        + offs_v * stride_vd
    )
    tl.store(
        v_pad_ptr + krow * (HK * DV) + kv_head * DV + offs_v,
        val,
    )


@triton.jit
def _pv_kernel(
    probs_ptr,
    v_pad_ptr,
    out_ws_ptr,
    cu_k_ptr,
    tile_batch_ptr,
    tile_m_ptr,
    q_pad_off_ptr,
    k_pad_off_ptr,
    p_hstride,
    p_rstride,
    o_hstride,
    o_rstride,
    H: tl.constexpr,
    HK: tl.constexpr,
    DV: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BDV: tl.constexpr,
):
    btile = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    vtile = tl.program_id(2)

    batch = tl.load(tile_batch_ptr + btile)
    m_off = tl.load(tile_m_ptr + btile)
    k_start = tl.load(cu_k_ptr + batch)
    k_end = tl.load(cu_k_ptr + batch + 1)
    k_len = k_end - k_start
    kpad_off = tl.load(k_pad_off_ptr + batch)

    group = H // HK
    kv_head = head // group
    pad_row = tl.load(q_pad_off_ptr + batch) + m_off

    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_v = vtile * BDV + tl.arange(0, BDV)

    pbase = (
        probs_ptr
        + head * p_hstride
        + (pad_row + offs_m).to(tl.int64)[:, None] * p_rstride
    )
    vbase = v_pad_ptr + kv_head * DV
    NK = tl.cdiv(k_len, BK)

    acc = tl.zeros([BM, BDV], dtype=tl.float32)
    for it in range(NK):
        k_idx = it * BK + offs_k
        p = tl.load(pbase + k_idx[None, :])
        v = tl.load(
            vbase
            + (kpad_off + k_idx).to(tl.int64)[:, None] * (HK * DV)
            + offs_v[None, :]
        )
        acc = tl.dot(p, v, acc, out_dtype=tl.float32)

    tl.store(
        out_ws_ptr
        + head * o_hstride
        + (pad_row + offs_m).to(tl.int64)[:, None] * o_rstride
        + offs_v[None, :],
        acc.to(out_ws_ptr.dtype.element_ty),
    )


@triton.jit
def _pack_kernel(
    out_ws_ptr,
    out_ptr,
    token_pad_row_ptr,
    o_hstride,
    o_rstride,
    dst_tstride,
    dst_hstride,
    H: tl.constexpr,
    BDV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    vtile = tl.program_id(1)
    token = pid // H
    head = pid % H
    pad_row = tl.load(token_pad_row_ptr + token)
    offs_v = vtile * BDV + tl.arange(0, BDV)
    val = tl.load(
        out_ws_ptr + head * o_hstride + pad_row.to(tl.int64) * o_rstride + offs_v
    )
    tl.store(
        out_ptr + token * dst_tstride + head * dst_hstride + offs_v,
        val,
    )


def _cdiv(a, b):
    return (a + b - 1) // b


def mla_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    scale: float,
    causal: bool = True,
    out: torch.Tensor = None,
) -> torch.Tensor:
    """MLA prefill attention over a ragged batch (Kunlunxin P800 route)."""
    logger.debug("GEMS KUNLUNXIN MLA_PREFILL")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("mla_prefill expects 3-D q/k/v")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(
            "kunlunxin mla_prefill supports float16 and bfloat16 only"
        )
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("mla_prefill expects matching dtypes for q/k/v")
    if k.device != q.device or v.device != q.device:
        raise ValueError("mla_prefill expects q/k/v on the same device")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel() or cu_seqlens_q.numel() < 1:
        raise ValueError("cu_seqlens_q and cu_seqlens_k need the same batch size")
    num_heads = q.size(1)
    num_kv_heads = k.size(1)
    qk_dim = q.size(2)
    v_dim = v.size(2)
    if k.size(2) != qk_dim or v.size(0) != k.size(0):
        raise ValueError("q/k must share the qk head dim and k/v the token count")
    if num_heads % num_kv_heads != 0:
        raise ValueError("num_heads must be a multiple of num_kv_heads")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("mla_prefill needs unit stride on the head dim")
    if qk_dim not in (_DP, _DP + 64):
        raise ValueError("kunlunxin mla_prefill supports qk head dim 512 or 576")
    if v_dim % _BDV != 0:
        raise ValueError("v head dim must be a multiple of 256")

    batch = cu_seqlens_q.numel() - 1
    expected_out_shape = (q.size(0), num_heads, v_dim)
    if out is None:
        out = torch.empty(expected_out_shape, dtype=q.dtype, device=q.device)
    else:
        if tuple(out.shape) != expected_out_shape:
            raise ValueError("out has an invalid shape for mla_prefill")
        if out.dtype != q.dtype or out.device != q.device:
            raise ValueError("out must match input dtype and device")
        if out.stride(-1) != 1:
            raise ValueError("mla_prefill out needs unit stride on the head dim")
    if max_seqlen_q == 0 or q.size(0) == 0 or batch <= 0:
        return out

    cu_q = [int(x) for x in cu_seqlens_q.detach().cpu().tolist()]
    cu_k = [int(x) for x in cu_seqlens_k.detach().cpu().tolist()]
    q_lens = [cu_q[i + 1] - cu_q[i] for i in range(batch)]
    k_lens = [cu_k[i + 1] - cu_k[i] for i in range(batch)]

    q_pad_off = []
    k_pad_off = []
    total_q_pad = 0
    total_k_pad = 0
    max_k_pad = 0
    tile_batch = []
    tile_m = []
    prow_batch = []
    prow_m = []
    kprow_batch = []
    kprow_m = []
    token_pad_row = []
    for b in range(batch):
        q_len = q_lens[b]
        k_len = k_lens[b]
        q_pad_off.append(total_q_pad)
        k_pad_off.append(total_k_pad)
        qpad = _cdiv(q_len, _BM) * _BM
        kpad = _cdiv(k_len, _BK) * _BK
        max_k_pad = max(max_k_pad, kpad)
        for t in range(qpad // _BM):
            tile_batch.append(b)
            tile_m.append(t * _BM)
        for r in range(qpad):
            prow_batch.append(b)
            prow_m.append(min(r, q_len - 1) if q_len > 0 else 0)
        for r in range(kpad):
            kprow_batch.append(b)
            kprow_m.append(min(r, k_len - 1) if k_len > 0 else 0)
        for m in range(q_len):
            token_pad_row.append(total_q_pad + m)
        total_q_pad += qpad
        total_k_pad += kpad

    if total_q_pad == 0:
        return out
    if max_k_pad <= 0:
        return out

    dev = q.device
    tile_batch_t = torch.tensor(tile_batch, dtype=torch.int32, device=dev)
    tile_m_t = torch.tensor(tile_m, dtype=torch.int32, device=dev)
    q_pad_off_t = torch.tensor(q_pad_off, dtype=torch.int32, device=dev)
    k_pad_off_t = torch.tensor(k_pad_off, dtype=torch.int32, device=dev)
    prow_batch_t = torch.tensor(prow_batch, dtype=torch.int32, device=dev)
    prow_m_t = torch.tensor(prow_m, dtype=torch.int32, device=dev)
    kprow_batch_t = torch.tensor(kprow_batch, dtype=torch.int32, device=dev)
    kprow_m_t = torch.tensor(kprow_m, dtype=torch.int32, device=dev)
    token_pad_row_t = torch.tensor(token_pad_row, dtype=torch.int32, device=dev)

    v_pad = torch.empty((total_k_pad, num_kv_heads, v_dim), dtype=q.dtype, device=dev)

    logits = torch.empty(
        (num_heads, total_q_pad, max_k_pad), dtype=torch.float32, device=dev
    )
    probs = torch.empty((num_heads, total_q_pad, max_k_pad), dtype=q.dtype, device=dev)
    out_ws = torch.empty((num_heads, total_q_pad, v_dim), dtype=q.dtype, device=dev)

    num_tiles = len(tile_batch)
    l_hstride = total_q_pad * max_k_pad
    l_rstride = max_k_pad
    o_hstride = total_q_pad * v_dim
    o_rstride = v_dim
    td = qk_dim - _DP

    with torch_device_fn.device(q.device):
        _qk_kernel[(num_tiles, num_heads, max_k_pad // _BK)](
            q,
            k,
            logits,
            cu_seqlens_q,
            cu_seqlens_k,
            tile_batch_t,
            tile_m_t,
            q_pad_off_t,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            l_hstride,
            l_rstride,
            H=num_heads,
            HK=num_kv_heads,
            DQK=qk_dim,
            TD=td,
            BM=_BM,
            BK=_BK,
            num_warps=4,
            num_stages=1,
        )
        _softmax_kernel[(total_q_pad * num_heads,)](
            logits,
            probs,
            cu_seqlens_k,
            prow_batch_t,
            prow_m_t,
            scale,
            l_hstride,
            l_rstride,
            H=num_heads,
            BK=_BK,
            CAUSAL=causal,
            num_warps=4,
            num_stages=1,
        )
        _pad_v_kernel[(total_k_pad * num_kv_heads, v_dim // _BDV)](
            v,
            v_pad,
            cu_seqlens_k,
            kprow_batch_t,
            kprow_m_t,
            v.stride(0),
            v.stride(1),
            v.stride(2),
            HK=num_kv_heads,
            DV=v_dim,
            BDV=_BDV,
            num_warps=4,
            num_stages=1,
        )
        _pv_kernel[(num_tiles, num_heads, v_dim // _BDV)](
            probs,
            v_pad,
            out_ws,
            cu_seqlens_k,
            tile_batch_t,
            tile_m_t,
            q_pad_off_t,
            k_pad_off_t,
            l_hstride,
            l_rstride,
            o_hstride,
            o_rstride,
            H=num_heads,
            HK=num_kv_heads,
            DV=v_dim,
            BM=_BM,
            BK=_BK,
            BDV=_BDV,
            num_warps=4,
            num_stages=1,
        )
        _pack_kernel[(q.size(0) * num_heads, v_dim // _BDV)](
            out_ws,
            out,
            token_pad_row_t,
            o_hstride,
            o_rstride,
            out.stride(0),
            out.stride(1),
            H=num_heads,
            BDV=_BDV,
            num_warps=4,
            num_stages=1,
        )
    return out
