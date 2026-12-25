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

"""MLA prefill attention (varlen, qk head dim != v head dim).

DeepSeek-style MLA prefill projects q/k to ``qk_nope + qk_rope`` (576 for V3)
and v to ``kv_lora_rank`` (512), so the regular flash-attention kernels, which
require q/k/v to share the head dim, cannot be used.  This kernel keeps the two
dimensions independent and supports

* ragged batches (``cu_seqlens``, as in vLLM chunked prefill),
* grouped-query attention (``num_heads % num_kv_heads == 0``),
* optional causal masking.

It is the Triton "generic varlen kernel" route from FlagGems-vllm #1414: the
plugin backend can call it directly, or pad ``v`` to the qk head dim and slice
the result, which this kernel makes unnecessary.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# GCU launch limits: grid.x <= 65535, grid.y <= 255, grid.z <= 255.
_GRID_X_MAX = 65535
_GRID_Y_MAX = 255


def _launch_grid(total):
    """Spread ``total`` flat program ids across the GCU grid-axis limits."""
    if total <= _GRID_X_MAX:
        return (total, 1, 1)
    grid_y = triton.cdiv(total, _GRID_X_MAX)
    if grid_y <= _GRID_Y_MAX:
        return (triton.cdiv(total, grid_y), grid_y, 1)
    grid_z = triton.cdiv(total, _GRID_X_MAX * _GRID_Y_MAX)
    grid_y = triton.cdiv(total, _GRID_X_MAX * grid_z)
    return (triton.cdiv(total, grid_y * grid_z), grid_y, grid_z)


def _memory_span(tensor):
    if tensor.numel() == 0:
        return None
    span = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    start = tensor.data_ptr()
    return start, start + (span + 1) * tensor.element_size()


def _validate_out(out, expected_shape, q, k, v, cu_seqlens_q, cu_seqlens_k):
    if not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    if out.shape != expected_shape:
        raise ValueError("out must have shape [total_q, num_heads, v_dim]")
    if out.dtype != q.dtype:
        raise ValueError("out must have the same dtype as q")
    if out.device != q.device:
        raise ValueError("out must be on the same device as q")
    if out.layout != torch.strided:
        raise NotImplementedError("out must be a strided tensor")
    span = 1
    for stride, size in sorted(zip(out.stride(), out.shape)):
        if size <= 1:
            continue
        if stride < span:
            raise ValueError("out must have a non-overlapping layout")
        span += (size - 1) * stride
    out_span = _memory_span(out)
    if out_span is None:
        return
    inputs = (
        ("q", q),
        ("k", k),
        ("v", v),
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_k", cu_seqlens_k),
    )
    for name, tensor in inputs:
        other_span = _memory_span(tensor)
        if other_span is None:
            continue
        if out_span[0] < other_span[1] and other_span[0] < out_span[1]:
            raise ValueError(f"out must not alias {name}")


@triton.jit(do_not_specialize=["BATCH_N", "M_TILES"])
def _mla_prefill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    cu_q_ptr,
    cu_k_ptr,
    scale,
    BATCH_N,
    M_TILES,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_ot,
    stride_oh,
    stride_od,
    H: tl.constexpr,
    HK: tl.constexpr,
    DQK: tl.constexpr,
    DQP: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    pid += tl.program_id(1) * tl.num_programs(0)
    pid += tl.program_id(2) * (tl.num_programs(0) * tl.num_programs(1))
    if pid >= BATCH_N * M_TILES * H:
        return
    pid_m = pid % M_TILES
    batch = (pid // M_TILES) % BATCH_N
    head = pid // (BATCH_N * M_TILES)

    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    k_start = tl.load(cu_k_ptr + batch)
    k_end = tl.load(cu_k_ptr + batch + 1)
    q_len = q_end - q_start
    k_len = k_end - k_start

    m_off = pid_m * BLOCK_M
    if m_off >= q_len:
        return

    group = H // HK
    kv_head = head // group

    offs_m = m_off + tl.arange(0, BLOCK_M)
    q_mask = offs_m < q_len
    offs_dv = tl.arange(0, DV)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, DV], tl.float32)

    if CAUSAL:
        hi = tl.minimum(k_len, m_off + BLOCK_M)
    else:
        hi = k_len

    for n_off in tl.range(0, hi, BLOCK_N, num_stages=1):
        offs_n = n_off + tl.arange(0, BLOCK_N)
        n_mask = offs_n < k_len

        # q @ k^T.  DQK (576) is not a power of two, so load a zero-padded
        # DQP-wide tile: the extra lanes are masked out and contribute 0.
        offs_d = tl.arange(0, DQP)
        d_mask = offs_d < DQK
        q = tl.load(
            q_ptr
            + (q_start + offs_m)[:, None] * stride_qt
            + head * stride_qh
            + offs_d[None, :] * stride_qd,
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        k = tl.load(
            k_ptr
            + (k_start + offs_n)[:, None] * stride_kt
            + kv_head * stride_kh
            + offs_d[None, :] * stride_kd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k))

        qk = qk * scale
        qk = tl.where(n_mask[None, :], qk, float("-inf"))
        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v = tl.load(
            v_ptr
            + (k_start + offs_n)[:, None] * stride_vt
            + kv_head * stride_vh
            + offs_dv[None, :] * stride_vd,
            mask=n_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(
        o_ptr
        + (q_start + offs_m)[:, None] * stride_ot
        + head * stride_oh
        + offs_dv[None, :] * stride_od,
        acc.to(o_ptr.dtype.element_ty),
        mask=q_mask[:, None],
    )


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
    """MLA prefill attention over a ragged batch.

    ``q``: ``[total_q, num_heads, qk_dim]``; ``k``: ``[total_k, num_kv_heads,
    qk_dim]``; ``v``: ``[total_k, num_kv_heads, v_dim]``; ``cu_seqlens_*``:
    int32 prefix sums of the per-sequence lengths.  Returns
    ``[total_q, num_heads, v_dim]``.  Trailing dims must be stride 1.
    """
    logger.debug("GEMS_ENFLAME MLA_PREFILL")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("mla_prefill expects 3-D q/k/v")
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
    if v_dim & (v_dim - 1):
        raise ValueError("v head dim must be a power of two")
    batch = cu_seqlens_q.numel() - 1
    if out is None:
        out = torch.empty((q.size(0), num_heads, v_dim), dtype=q.dtype, device=q.device)
    else:
        _validate_out(
            out,
            (q.size(0), num_heads, v_dim),
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
        )
    if max_seqlen_q == 0 or q.size(0) == 0 or batch <= 0:
        return out

    block_m = 16
    block_n = 32
    dqp = triton.next_power_of_2(qk_dim)
    m_tiles = triton.cdiv(max_seqlen_q, block_m)
    grid = _launch_grid(m_tiles * batch * num_heads)
    with torch_device_fn.device(q.device):
        _mla_prefill_kernel[grid](
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            cu_seqlens_k,
            scale,
            batch,
            m_tiles,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            H=num_heads,
            HK=num_kv_heads,
            DQK=qk_dim,
            DQP=dqp,
            DV=v_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            CAUSAL=causal,
            num_warps=4,
            num_stages=1,
        )
    return out
