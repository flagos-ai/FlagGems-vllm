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

"""Optimized Triton paged multi-head attention kernel for LLM inference.

Key optimizations over vLLM baseline:
1. GQA batching: multiple query heads share one KV load (like vLLM)
2. 3D grid with direct indexing: eliminates binary search overhead
3. K loaded transposed: avoids explicit tl.trans()
4. Separate decode/prefill tile configs:
   - Decode: BLOCK_M=16, TILE_KV=64 for maximum memory throughput
   - Prefill: BLOCK_M=64, TILE_KV=64 for maximum compute amortization
5. Leaner kernel: no unused features (alibi, FP8, sliding window)
6. Early causal exit to skip fully-masked KV tiles
"""

from __future__ import annotations

import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.triton_version_utils import (
    SMALL_LDS_LIMIT_BYTES,
    device_max_shared_memory_bytes,
    hip_use_async_copy_enabled,
    max_shared_memory_bytes,
    pipeline_options,
    pipeline_tuning_applies,
)

_HYGON_LDS_LIMIT_BYTES = SMALL_LDS_LIMIT_BYTES
_UNSET_MAX_SMEM = object()
_max_shared_memory_bytes = max_shared_memory_bytes
_device_max_shared_memory = device_max_shared_memory_bytes


@triton.jit
def _paged_attn_fwd(
    # Pointers
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    # Block table
    block_table_ptr,
    # Sequence info
    cu_seqlens_q_ptr,
    seqused_k_ptr,
    # Dimensions
    num_query_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    head_size: tl.constexpr,
    kv_block_size: tl.constexpr,
    max_blocks_per_seq: tl.constexpr,
    # Scalars
    softmax_scale,
    # Constexpr controls
    USE_SOFTCAP: tl.constexpr,
    softcap,
    causal: tl.constexpr,
    # Strides for Q: [total_tokens, num_query_heads, head_size]
    stride_qt,
    stride_qh,
    stride_qd,
    # Strides for K: [num_blocks, block_size, num_kv_heads, head_size]
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    # Strides for V: [num_blocks, block_size, num_kv_heads, head_size]
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    # Strides for Out: [total_tokens, num_query_heads, head_size]
    stride_ot,
    stride_oh,
    stride_od,
    # Stride for block_table: [num_seqs, max_blocks_per_seq]
    stride_bt_seq,
    stride_bt_blk,
    # Block sizes
    BLOCK_M: tl.constexpr,
    BLOCK_Q_POS: tl.constexpr,
    TILE_KV: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
):
    """GQA-batched paged attention. One CTA handles multiple query heads sharing one KV head."""
    # Program IDs
    pid_q_block = tl.program_id(0)
    pid_kv_head = tl.program_id(1)
    pid_seq = tl.program_id(2)

    # Load sequence boundaries
    q_start = tl.load(cu_seqlens_q_ptr + pid_seq)
    q_end = tl.load(cu_seqlens_q_ptr + pid_seq + 1)
    query_len = q_end - q_start
    seq_len = tl.load(seqused_k_ptr + pid_seq)
    context_len = seq_len - query_len

    # Early exit if this Q block is out of range
    q_block_start_pos = pid_q_block * BLOCK_Q_POS
    if q_block_start_pos >= query_len:
        return

    # Build BLOCK_M-dimensional index packing q_positions and heads together
    offs_m = tl.arange(0, BLOCK_M)
    query_pos_local = offs_m // num_queries_per_kv
    head_in_group = offs_m % num_queries_per_kv

    query_pos = q_block_start_pos + query_pos_local
    query_head_idx = pid_kv_head * num_queries_per_kv + head_in_group

    q_mask = (query_pos < query_len) & (query_head_idx < num_query_heads)

    # Load Q: [BLOCK_M, HEAD_SIZE_PADDED]
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    d_mask = offs_d < head_size

    q_ptrs = (
        Q_ptr
        + (q_start + query_pos)[:, None] * stride_qt
        + query_head_idx[:, None] * stride_qh
        + offs_d[None, :] * stride_qd
    )
    Q = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    # Initialize online softmax accumulators
    M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    L = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

    # Compute loop bounds with causal early exit
    if causal:
        max_q_abs = context_len + tl.minimum(
            q_block_start_pos + BLOCK_Q_POS - 1, query_len - 1
        )
        kv_upper = max_q_abs + 1
        num_kv_tiles = (kv_upper + TILE_KV - 1) // TILE_KV
    else:
        num_kv_tiles = (seq_len + TILE_KV - 1) // TILE_KV

    query_abs_pos = context_len + query_pos
    offs_t = tl.arange(0, TILE_KV)

    # Iterate over KV tiles
    for tile_idx in range(num_kv_tiles):
        kv_start = tile_idx * TILE_KV
        kv_indices = kv_start + offs_t
        tile_mask = kv_indices < seq_len

        # Look up physical blocks
        logical_blocks = kv_indices // kv_block_size
        slot_offsets = kv_indices % kv_block_size

        bt_ptrs = (
            block_table_ptr + pid_seq * stride_bt_seq + logical_blocks * stride_bt_blk
        )
        phys_blocks = tl.load(bt_ptrs, mask=tile_mask, other=0)

        # Load K transposed: [HEAD_SIZE_PADDED, TILE_KV] for direct Q @ K
        k_ptrs = (
            K_ptr
            + phys_blocks[None, :] * stride_kb
            + slot_offsets[None, :] * stride_ks
            + pid_kv_head * stride_kh
            + offs_d[:, None] * stride_kd
        )
        K = tl.load(k_ptrs, mask=d_mask[:, None] & tile_mask[None, :], other=0.0)

        # Compute scores: [BLOCK_M, TILE_KV]
        S = tl.dot(Q, K) * softmax_scale

        # Apply softcap
        if USE_SOFTCAP:
            t = S / softcap
            S = softcap * (2.0 / (1.0 + tl.exp(-2.0 * t)) - 1.0)

        # Apply causal mask
        if causal:
            causal_mask = kv_indices[None, :] <= query_abs_pos[:, None]
            S = tl.where(causal_mask, S, float("-inf"))

        # Mask invalid KV and Q positions
        S = tl.where(tile_mask[None, :], S, float("-inf"))
        S = tl.where(q_mask[:, None], S, float("-inf"))

        # Online softmax
        m_j = tl.max(S, axis=1)
        m_new = tl.maximum(M, m_j)
        m_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.exp(M - m_safe)
        P = tl.exp(S - m_safe[:, None])
        L_new = alpha * L + tl.sum(P, axis=1)

        # Load V: [TILE_KV, HEAD_SIZE_PADDED]
        v_ptrs = (
            V_ptr
            + phys_blocks[:, None] * stride_vb
            + slot_offsets[:, None] * stride_vs
            + pid_kv_head * stride_vh
            + offs_d[None, :] * stride_vd
        )
        V = tl.load(v_ptrs, mask=tile_mask[:, None] & d_mask[None, :], other=0.0)

        # Update accumulator
        acc = acc * alpha[:, None] + tl.dot(P.to(V.dtype), V)

        M = m_safe
        L = L_new

    # Final normalization
    L_safe = tl.where(L == 0.0, 1.0, L)
    acc = acc / L_safe[:, None]

    # Write output
    out_ptrs = (
        Out_ptr
        + (q_start + query_pos)[:, None] * stride_ot
        + query_head_idx[:, None] * stride_oh
        + offs_d[None, :] * stride_od
    )
    tl.store(
        out_ptrs,
        acc.to(Out_ptr.dtype.element_ty),
        mask=q_mask[:, None] & d_mask[None, :],
    )


def _is_ppu() -> bool:
    """Whether the active backend is a T-Head PPU.

    Merging the duplicate page-id loads slows the latency-bound decode loop
    down there instead of speeding it up, so the merge is switched off; the
    deeper prefetch of _decode_num_stages() is tuned with that merge in place
    and is not applied either. Measured on PPU-ZW810E.
    """
    return runtime.device.vendor_name == "thead"


def _decode_num_stages(
    num_stages, num_ctas, max_seqlen_k, device, max_smem=_UNSET_MAX_SMEM
):
    """Prefetch depth of the decode K/V loop (head_dim <= 128) with FlagTree.

    With few CTAs per SM the loop is latency-bound and 5 stages win once the
    duplicate page-id loads are merged; from about 2 CTAs per SM on, the deeper
    prefetch costs occupancy and the fixed configuration is kept. Thresholds
    measured on H20 (decode, 1-128 requests). On 64 KB shared-memory GPUs
    (e.g. Hygon BW1000), bumping to 5 stages overflows LDS (67.6 KB), so the
    caller's safe depth is kept.
    """
    if max_smem is _UNSET_MAX_SMEM:
        max_smem = _device_max_shared_memory(device)
    if max_smem is None or max_smem <= _HYGON_LDS_LIMIT_BYTES:
        return num_stages
    num_sms = torch_device_fn.get_device_properties(device).multi_processor_count
    if num_ctas > 1.7 * num_sms:
        return num_stages
    if num_ctas >= 16 or max_seqlen_k >= 8192:
        return 5
    return num_stages


def triton_unified_attention(
    q,  # [total_tokens, num_query_heads, head_size]
    k,  # [num_blocks, block_size, num_kv_heads, head_size]
    v,  # [num_blocks, block_size, num_kv_heads, head_size]
    out,  # [total_tokens, num_query_heads, head_size]
    cu_seqlens_q,  # [num_seqs + 1]
    max_seqlen_q,  # int
    seqused_k,  # [num_seqs]
    max_seqlen_k,  # int
    softmax_scale,  # float
    causal,  # bool
    window_size,  # (int, int)
    block_table,  # [num_seqs, max_blocks_per_seq]
    softcap,  # float
    q_descale,  # None
    k_descale,  # None
    v_descale,  # None
):
    """Paged attention with GQA, causal mask, and optional softcap."""
    is_ppu = _is_ppu()
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    head_size = q.shape[2]
    num_kv_heads = k.shape[2]
    kv_block_size = k.shape[1]
    max_blocks_per_seq = block_table.shape[1]
    num_queries_per_kv = num_query_heads // num_kv_heads

    HEAD_SIZE_PADDED = triton.next_power_of_2(head_size)
    max_smem = _device_max_shared_memory(q.device)
    is_small_lds = max_smem is None or max_smem <= _HYGON_LDS_LIMIT_BYTES

    # ---------- Tile size selection ----------
    if max_seqlen_q == 1:
        # === Decode path ===
        if num_queries_per_kv <= 16:
            BLOCK_M = 16
        else:
            BLOCK_M = triton.next_power_of_2(num_queries_per_kv)
        BLOCK_Q_POS = BLOCK_M // num_queries_per_kv

        if HEAD_SIZE_PADDED <= 128:
            TILE_KV = 64
            num_warps = 4
            # On 64 KB LDS GPUs (Hygon BW1000, 256 VGPRs/thread), 3 stages
            # spills VGPRs to scratch whereas 2 stages stays spill-free and
            # runs 7-12% faster.
            num_stages = 2 if is_small_lds else 3
            if (
                not is_small_lds
                and not is_ppu
                and pipeline_tuning_applies("pipeline_merge_loads", device=q.device)
            ):
                num_stages = _decode_num_stages(
                    num_stages,
                    num_kv_heads * num_seqs,
                    max_seqlen_k,
                    q.device,
                    max_smem=max_smem,
                )
        else:
            TILE_KV = 32
            num_warps = 4
            num_stages = 2
    else:
        # === Prefill path ===
        if HEAD_SIZE_PADDED <= 128:
            target_block_m = 64
            BLOCK_M = max(
                16,
                min(
                    target_block_m,
                    triton.next_power_of_2(num_queries_per_kv * min(16, max_seqlen_q)),
                ),
            )
            if BLOCK_M < 16:
                BLOCK_M = 16
            BLOCK_Q_POS = BLOCK_M // num_queries_per_kv
            TILE_KV = 64
            num_warps = 4
            num_stages = 2
        else:
            if num_queries_per_kv <= 16:
                BLOCK_M = 16
            else:
                BLOCK_M = triton.next_power_of_2(num_queries_per_kv)
            BLOCK_Q_POS = BLOCK_M // num_queries_per_kv
            TILE_KV = 32
            num_warps = 4
            num_stages = 2

    if is_small_lds and num_stages > 1:
        lds_limit = _HYGON_LDS_LIMIT_BYTES if max_smem is None else max_smem
        elem_bytes = max(k.element_size(), v.element_size())
        buffers = 1 + int(hip_use_async_copy_enabled())
        raw_kv_bytes = 2 * TILE_KV * HEAD_SIZE_PADDED * elem_bytes * buffers
        if raw_kv_bytes >= lds_limit:
            num_stages = 1

    # Softcap
    USE_SOFTCAP = softcap is not None and softcap > 0.0
    softcap_val = float(softcap) if USE_SOFTCAP else 0.0

    # Grid: (max_q_blocks_per_seq, num_kv_heads, num_seqs)
    max_q_blocks = (max_seqlen_q + BLOCK_Q_POS - 1) // BLOCK_Q_POS
    grid = (max_q_blocks, num_kv_heads, num_seqs)
    launch_options = pipeline_options(pipeline_merge_loads="off") if is_ppu else {}

    _paged_attn_fwd[grid](
        q,
        k,
        v,
        out,
        block_table,
        cu_seqlens_q,
        seqused_k,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=num_queries_per_kv,
        head_size=head_size,
        kv_block_size=kv_block_size,
        max_blocks_per_seq=max_blocks_per_seq,
        softmax_scale=softmax_scale,
        USE_SOFTCAP=USE_SOFTCAP,
        softcap=softcap_val,
        causal=causal,
        stride_qt=q.stride(0),
        stride_qh=q.stride(1),
        stride_qd=q.stride(2),
        stride_kb=k.stride(0),
        stride_ks=k.stride(1),
        stride_kh=k.stride(2),
        stride_kd=k.stride(3),
        stride_vb=v.stride(0),
        stride_vs=v.stride(1),
        stride_vh=v.stride(2),
        stride_vd=v.stride(3),
        stride_ot=out.stride(0),
        stride_oh=out.stride(1),
        stride_od=out.stride(2),
        stride_bt_seq=block_table.stride(0),
        stride_bt_blk=block_table.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_Q_POS=BLOCK_Q_POS,
        TILE_KV=TILE_KV,
        HEAD_SIZE_PADDED=HEAD_SIZE_PADDED,
        num_warps=num_warps,
        num_stages=num_stages,
        **launch_options,
    )

    return out
