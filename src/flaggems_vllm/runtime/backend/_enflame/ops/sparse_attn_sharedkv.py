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

"""GCU SparseAttnSharedKV for DSV4 shared-KV attention.

SWA attends to the recent original KV window, CFA adds the contiguous
compressed KV prefix, and SCFA adds the per-query selected compressed KV.
Per-head sinks contribute softmax denominator mass without a value.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_HEAD_DIM = 512
_NUM_HEADS = 64
_HALF_DIM = 256
_METADATA_SIZE = 1024
_SPARSE_TOPK_OPTIONS = (512, 1024)
_WINDOW = 128


@triton.jit
def _sharedkv_update_block(
    q0,
    q1,
    k0,
    k1,
    valid,
    m_i,
    l_i,
    acc0,
    acc1,
    softmax_scale,
    IS_FP16: tl.constexpr,
):
    qk = tl.dot(q0, k0, out_dtype=tl.float32)
    qk = tl.dot(q1, k1, qk, out_dtype=tl.float32)
    qk = qk * softmax_scale
    qk = tl.where(valid[None, :], qk, float("-inf"))
    new_m = tl.maximum(m_i, tl.max(qk, axis=1))
    alpha = tl.exp(m_i - new_m)
    p = tl.exp(qk - new_m[:, None])
    if IS_FP16:
        p_cast = p.to(tl.float16)
    else:
        p_cast = p.to(tl.bfloat16)
    acc0 = tl.dot(p_cast, tl.trans(k0), acc0 * alpha[:, None], out_dtype=tl.float32)
    acc1 = tl.dot(p_cast, tl.trans(k1), acc1 * alpha[:, None], out_dtype=tl.float32)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    return new_m, l_i, acc0, acc1


@triton.jit
def _sharedkv_update_logical(
    q0,
    q1,
    kv_ptr,
    bt_row,
    logical,
    valid,
    m_i,
    l_i,
    acc0,
    acc1,
    softmax_scale,
    PAGE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    safe_logical = tl.where(valid, logical, 0)
    page_idx = safe_logical // BLOCK_SIZE
    slot_off = safe_logical % BLOCK_SIZE
    page = tl.load(bt_row + page_idx)
    kv_off = page.to(tl.int64)[None, :] * PAGE_STRIDE + (
        slot_off[None, :] * SLOT_STRIDE
    )
    offs_d = tl.arange(0, 256)
    k0 = tl.load(kv_ptr + kv_off + offs_d[:, None])
    k1 = tl.load(kv_ptr + kv_off + (256 + offs_d[:, None]))
    return _sharedkv_update_block(
        q0,
        q1,
        k0,
        k1,
        valid,
        m_i,
        l_i,
        acc0,
        acc1,
        softmax_scale,
        IS_FP16,
    )


@triton.jit
def _sparse_attn_sharedkv_kernel(
    q_ptr,
    ori_kv_ptr,
    cmp_kv_ptr,
    sparse_idx_ptr,
    ori_bt_ptr,
    cmp_bt_ptr,
    cu_q_ptr,
    seqused_ptr,
    sinks_ptr,
    out_ptr,
    softmax_scale,
    total_q,
    stride_ori_bt0,
    stride_cmp_bt0,
    ORI_PAGE_STRIDE: tl.constexpr,
    ORI_SLOT_STRIDE: tl.constexpr,
    CMP_PAGE_STRIDE: tl.constexpr,
    CMP_SLOT_STRIDE: tl.constexpr,
    ORI_BLOCK_SIZE: tl.constexpr,
    CMP_BLOCK_SIZE: tl.constexpr,
    HAS_CMP: tl.constexpr,
    HAS_SPARSE: tl.constexpr,
    CMP_RATIO: tl.constexpr,
    TOPK: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_POW2: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs_h = tl.arange(0, 64)
    offs_d = tl.arange(0, 256)
    offs_n = tl.arange(0, BLOCK_N)
    batch_offs = tl.arange(0, BATCH_POW2)
    batch_mask = batch_offs < BATCH
    batch_starts = tl.load(cu_q_ptr + batch_offs, mask=batch_mask, other=total_q)
    batch_ends = tl.load(cu_q_ptr + batch_offs + 1, mask=batch_mask, other=total_q)
    batch_kv = tl.load(seqused_ptr + batch_offs, mask=batch_mask, other=0)
    for token in tl.range(pid, total_q, num_progs):
        active = (token >= batch_starts) & (token < batch_ends)
        batch_id = tl.sum(tl.where(active, batch_offs, 0))
        q_start = tl.sum(tl.where(active, batch_starts, 0))
        q_end = tl.sum(tl.where(active, batch_ends, 0))
        kv_len = tl.sum(tl.where(active, batch_kv, 0))
        q_pos = kv_len - (q_end - q_start) + (token - q_start)

        q_row = q_ptr + token * (64 * 512)
        q0 = tl.load(q_row + offs_h[:, None] * 512 + offs_d[None, :])
        q1 = tl.load(q_row + offs_h[:, None] * 512 + (256 + offs_d[None, :]))

        sink = tl.load(sinks_ptr + offs_h).to(tl.float32)
        m_i = sink
        l_i = tl.full((64,), 1.0, dtype=tl.float32)
        acc0 = tl.zeros((64, 256), dtype=tl.float32)
        acc1 = tl.zeros((64, 256), dtype=tl.float32)

        win_start = tl.maximum(q_pos - 127, 0)
        win_len = q_pos - win_start + 1
        bt_row = ori_bt_ptr + batch_id * stride_ori_bt0
        for blk in range(0, 128, BLOCK_N):
            slots = blk + offs_n
            valid = slots < win_len
            logical = win_start + slots
            m_i, l_i, acc0, acc1 = _sharedkv_update_logical(
                q0,
                q1,
                ori_kv_ptr,
                bt_row,
                logical,
                valid,
                m_i,
                l_i,
                acc0,
                acc1,
                softmax_scale,
                ORI_PAGE_STRIDE,
                ORI_SLOT_STRIDE,
                ORI_BLOCK_SIZE,
                IS_FP16,
            )

        if HAS_CMP:
            cmp_limit = (q_pos + 1) // CMP_RATIO
            cmp_bt_row = cmp_bt_ptr + batch_id * stride_cmp_bt0
            if HAS_SPARSE:
                for ck in range(0, TOPK // BLOCK_N):
                    kidx = ck * BLOCK_N + offs_n
                    kidx_valid = kidx < TOPK
                    logical = tl.load(
                        sparse_idx_ptr + token * TOPK + kidx,
                        mask=kidx_valid,
                        other=-1,
                    )
                    valid = (kidx_valid & (logical >= 0)) & (logical < cmp_limit)
                    m_i, l_i, acc0, acc1 = _sharedkv_update_logical(
                        q0,
                        q1,
                        cmp_kv_ptr,
                        cmp_bt_row,
                        logical,
                        valid,
                        m_i,
                        l_i,
                        acc0,
                        acc1,
                        softmax_scale,
                        CMP_PAGE_STRIDE,
                        CMP_SLOT_STRIDE,
                        CMP_BLOCK_SIZE,
                        IS_FP16,
                    )
            else:
                nb = tl.cdiv(cmp_limit, BLOCK_N)
                for ck in range(nb):
                    logical = ck * BLOCK_N + offs_n
                    valid = logical < cmp_limit
                    m_i, l_i, acc0, acc1 = _sharedkv_update_logical(
                        q0,
                        q1,
                        cmp_kv_ptr,
                        cmp_bt_row,
                        logical,
                        valid,
                        m_i,
                        l_i,
                        acc0,
                        acc1,
                        softmax_scale,
                        CMP_PAGE_STRIDE,
                        CMP_SLOT_STRIDE,
                        CMP_BLOCK_SIZE,
                        IS_FP16,
                    )

        inv_l = 1.0 / l_i
        out0 = acc0 * inv_l[:, None]
        out1 = acc1 * inv_l[:, None]
        if IS_FP16:
            out0 = out0.to(tl.float16)
            out1 = out1.to(tl.float16)
        else:
            out0 = out0.to(tl.bfloat16)
            out1 = out1.to(tl.bfloat16)
        o_row = out_ptr + token * (64 * 512)
        tl.store(o_row + offs_h[:, None] * 512 + offs_d[None, :], out0)
        tl.store(o_row + offs_h[:, None] * 512 + (256 + offs_d[None, :]), out1)


def _present(tensor):
    return isinstance(tensor, torch.Tensor) and tensor.numel() > 0


def _require_int32(name, tensor):
    if not _present(tensor):
        raise ValueError(f"{name} must be provided and cannot be empty.")
    if tensor.dtype != torch.int32:
        raise TypeError(f"{name} dtype must be torch.int32, got {tensor.dtype}.")
    return tensor


def _check_paged_kv(
    name,
    kv,
    table_name,
    table,
    *,
    batch_size,
    dtype,
):
    if not _present(kv):
        raise ValueError(f"{name} must be provided and cannot be empty.")
    if kv.dtype != dtype:
        raise TypeError(f"{name} dtype must match q dtype {dtype}, got {kv.dtype}.")
    if kv.dim() != 4 or int(kv.shape[2]) != 1 or int(kv.shape[3]) != _HEAD_DIM:
        raise ValueError(
            f"{name} must have PA_ND shape [P, block_size, 1, {_HEAD_DIM}]."
        )
    block_size = int(kv.shape[1])
    if block_size <= 0 or block_size > 1024 or block_size % 16 != 0:
        raise ValueError(
            f"{name} block_size must be in [1, 1024] and aligned to 16, got {block_size}."
        )
    table = _require_int32(table_name, table)
    if (
        table.dim() != 2
        or int(table.shape[0]) != batch_size
        or int(table.shape[1]) <= 0
    ):
        raise ValueError(f"{table_name} must have shape [batch_size, max_num_blocks].")
    page_ids = table.detach().cpu().reshape(-1).tolist()
    page_count = int(kv.shape[0])
    if any(page < 0 or page >= page_count for page in page_ids):
        raise ValueError(
            f"{table_name} contains a physical page id outside [0, {page_count})."
        )


def _validate_sparse_attn_sharedkv_inputs(
    q,
    *,
    ori_kv,
    cmp_kv,
    ori_sparse_indices,
    cmp_sparse_indices,
    ori_block_table,
    cmp_block_table,
    cu_seqlens_q,
    seqused_kv,
    sinks,
    metadata,
    cmp_ratio,
    ori_mask_mode,
    cmp_mask_mode,
    ori_win_left,
    ori_win_right,
    layout_q,
    layout_kv,
    require_metadata,
    require_decode_pages,
):
    if q.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"q dtype must be float16 or bfloat16, got {q.dtype}.")
    if layout_q != "TND" or layout_kv != "PA_ND":
        raise NotImplementedError(
            "The optimized GCU paths require layout_q=TND and layout_kv=PA_ND."
        )
    if q.dim() != 3:
        raise ValueError(f"TND q must be rank 3, got shape {tuple(q.shape)}.")

    total_q, num_heads_q, head_dim = (int(dim) for dim in q.shape)
    if num_heads_q != _NUM_HEADS:
        raise ValueError(f"q_head_num must be {_NUM_HEADS}, got {num_heads_q}.")
    if head_dim != _HEAD_DIM:
        raise ValueError(f"q_head_dim only supports {_HEAD_DIM}, got {head_dim}.")

    cu_seqlens_q = _require_int32("cu_seqlens_q", cu_seqlens_q)
    if cu_seqlens_q.dim() != 1 or cu_seqlens_q.numel() < 2:
        raise ValueError(
            "cu_seqlens_q must be a 1-D tensor describing at least one batch."
        )
    cu_seqlens_cpu = cu_seqlens_q.detach().cpu().tolist()
    if int(cu_seqlens_cpu[0]) != 0:
        raise ValueError("cu_seqlens_q must start at 0.")
    if any(right < left for left, right in zip(cu_seqlens_cpu, cu_seqlens_cpu[1:])):
        raise ValueError("cu_seqlens_q must be monotonically non-decreasing.")
    if any(length < 0 or length > total_q for length in cu_seqlens_cpu):
        raise ValueError(f"cu_seqlens_q values must be within [0, {total_q}].")
    if int(cu_seqlens_cpu[-1]) != total_q:
        raise ValueError(f"cu_seqlens_q[-1] must equal q.shape[0] ({total_q}).")
    batch_size = cu_seqlens_q.numel() - 1

    if _present(ori_sparse_indices):
        raise ValueError("ori_sparse_indices must be empty in the current contract.")
    if ori_mask_mode != 4 or cmp_mask_mode != 3:
        raise ValueError(
            "ori_mask_mode and cmp_mask_mode must be 4 and 3 respectively."
        )
    if ori_win_left != 127 or ori_win_right != 0:
        raise ValueError(
            "ori_win_left and ori_win_right must be 127 and 0 respectively."
        )

    _check_paged_kv(
        "ori_kv",
        ori_kv,
        "ori_block_table",
        ori_block_table,
        batch_size=batch_size,
        dtype=q.dtype,
    )
    if require_decode_pages and total_q == 1 and int(ori_block_table.shape[1]) < 65:
        raise ValueError("ori_block_table must contain at least 65 pages for decode.")
    seqused_kv = _require_int32("seqused_kv", seqused_kv)
    if seqused_kv.dim() != 1 or seqused_kv.numel() != batch_size:
        raise ValueError(
            f"seqused_kv must contain one length for each of the {batch_size} batches."
        )
    seqused_kv_cpu = seqused_kv.detach().cpu().tolist()
    if any(length < 0 for length in seqused_kv_cpu):
        raise ValueError("seqused_kv values must be non-negative.")
    ori_capacity = int(ori_block_table.shape[1]) * int(ori_kv.shape[1])
    if any(length > ori_capacity for length in seqused_kv_cpu):
        raise ValueError(
            f"seqused_kv exceeds ori_block_table capacity ({ori_capacity})."
        )

    has_cmp = _present(cmp_kv)
    has_sparse = _present(cmp_sparse_indices)
    if has_sparse and not has_cmp:
        raise ValueError("cmp_kv must be provided when cmp_sparse_indices is provided.")
    if has_cmp:
        if cmp_ratio not in (4, 128):
            raise ValueError(
                f"cmp_ratio must be 4 or 128 when cmp_kv is provided, got {cmp_ratio}."
            )
        _check_paged_kv(
            "cmp_kv",
            cmp_kv,
            "cmp_block_table",
            cmp_block_table,
            batch_size=batch_size,
            dtype=q.dtype,
        )
        cmp_capacity = int(cmp_block_table.shape[1]) * int(cmp_kv.shape[1])
        compressed_lengths = [length // int(cmp_ratio) for length in seqused_kv_cpu]
        if any(length > cmp_capacity for length in compressed_lengths):
            raise ValueError(
                f"compressed KV length exceeds cmp_block_table capacity ({cmp_capacity})."
            )
    elif cmp_ratio != 0:
        raise ValueError(f"cmp_ratio must be 0 when cmp_kv is absent, got {cmp_ratio}.")

    if has_sparse:
        if cmp_sparse_indices.dtype != torch.int32:
            raise TypeError("cmp_sparse_indices dtype must be torch.int32.")
        if (
            cmp_sparse_indices.dim() != 3
            or int(cmp_sparse_indices.shape[0]) != total_q
            or int(cmp_sparse_indices.shape[1]) != 1
            or int(cmp_sparse_indices.shape[2]) not in _SPARSE_TOPK_OPTIONS
        ):
            raise ValueError(
                "TND cmp_sparse_indices must have shape [T, 1, 512 or 1024]."
            )

    if not _present(sinks) or sinks.dim() != 1 or sinks.numel() != num_heads_q:
        raise ValueError(f"sinks must have shape [{num_heads_q}].")
    if sinks.dtype != torch.float32:
        raise TypeError(f"sinks dtype must be torch.float32, got {sinks.dtype}.")

    if require_metadata:
        metadata = _require_int32("metadata", metadata)
        if metadata.numel() != _METADATA_SIZE:
            raise ValueError(f"metadata must contain {_METADATA_SIZE} int32 elements.")


def sparse_attn_sharedkv(
    q: torch.Tensor,
    *,
    host_q_lens=None,
    host_kv_lens=None,
    max_model_len=None,
    **kwargs,
):
    """Return (attention, empty_lse) for TND Q and paged shared KV."""
    if not isinstance(q, torch.Tensor) or q.numel() == 0:
        raise ValueError("q must be a non-empty torch.Tensor.")
    if q.device.type != "gcu":
        raise NotImplementedError(
            "SparseAttnSharedKV is implemented only for GCU tensors."
        )
    if q.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"Q must be FP16 or BF16, got {q.dtype}.")
    if q.dim() != 3 or tuple(q.shape[1:]) != (_NUM_HEADS, _HEAD_DIM):
        raise ValueError("Q must have shape [T, 64, 512].")
    if kwargs.get("return_softmax_lse", False):
        raise NotImplementedError("SparseAttnSharedKV does not return softmax LSE.")
    if (
        kwargs.get("layout_q", "TND") != "TND"
        or kwargs.get("layout_kv", "PA_ND") != "PA_ND"
    ):
        raise NotImplementedError("SparseAttnSharedKV requires TND Q and PA_ND KV.")
    if (host_q_lens is None) != (host_kv_lens is None):
        raise ValueError("host_q_lens and host_kv_lens must be provided together.")
    for name, value in (("q", q), *kwargs.items()):
        if isinstance(value, torch.Tensor):
            if value.device != q.device:
                raise ValueError(f"{name} must be on the same device as Q.")
            if not value.is_contiguous():
                raise NotImplementedError(
                    f"{name} must be contiguous; no implicit copy is performed."
                )
    for name in ("ori_kv", "cmp_kv"):
        value = kwargs.get(name)
        if _present(value) and value.dtype != q.dtype:
            raise TypeError(f"{name} must have the same dtype as Q.")
    if max_model_len is not None and max_model_len <= 0:
        raise ValueError("max_model_len must be positive.")

    cu_seqlens_q = kwargs.get("cu_seqlens_q")
    if (
        not isinstance(cu_seqlens_q, torch.Tensor)
        or cu_seqlens_q.dim() != 1
        or cu_seqlens_q.numel() < 2
    ):
        raise ValueError("cu_seqlens_q must be a 1-D tensor with at least 2 entries.")
    batch_size = int(cu_seqlens_q.numel()) - 1

    q_lens = None if host_q_lens is None else tuple(int(n) for n in host_q_lens)
    kv_lens = None if host_kv_lens is None else tuple(int(n) for n in host_kv_lens)
    if q_lens is not None:
        if len(q_lens) != batch_size or len(kv_lens) != batch_size:
            raise ValueError("Host lengths must match the metadata batch size.")
        if any(n < 0 for n in q_lens) or sum(q_lens) > int(q.shape[0]):
            raise ValueError("Host query lengths are outside Q capacity.")
        if any(k < n for n, k in zip(q_lens, kv_lens)):
            raise ValueError("KV lengths must be at least query lengths.")

    try:
        capturing = bool(torch.gcu.is_current_stream_capturing())
    except Exception:
        capturing = False

    if not capturing:
        _validate_sparse_attn_sharedkv_inputs(
            q,
            ori_kv=kwargs.get("ori_kv"),
            cmp_kv=kwargs.get("cmp_kv"),
            ori_sparse_indices=kwargs.get("ori_sparse_indices"),
            cmp_sparse_indices=kwargs.get("cmp_sparse_indices"),
            ori_block_table=kwargs.get("ori_block_table"),
            cmp_block_table=kwargs.get("cmp_block_table"),
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=kwargs.get("seqused_kv"),
            sinks=kwargs.get("sinks"),
            metadata=kwargs.get("metadata"),
            cmp_ratio=int(kwargs.get("cmp_ratio", 0)),
            ori_mask_mode=int(kwargs.get("ori_mask_mode", 4)),
            cmp_mask_mode=int(kwargs.get("cmp_mask_mode", 3)),
            ori_win_left=int(kwargs.get("ori_win_left", 127)),
            ori_win_right=int(kwargs.get("ori_win_right", 0)),
            layout_q=kwargs.get("layout_q", "TND"),
            layout_kv=kwargs.get("layout_kv", "PA_ND"),
            require_metadata=kwargs.get("metadata") is not None,
            require_decode_pages=host_q_lens is not None,
        )

    softmax_scale = kwargs.get("softmax_scale", 0)
    if softmax_scale in (None, 0):
        softmax_scale = _HEAD_DIM**-0.5

    ori_kv = kwargs.get("ori_kv")
    ori_block_table = kwargs.get("ori_block_table")
    seqused_kv = kwargs.get("seqused_kv")
    cmp_kv = kwargs.get("cmp_kv")
    cmp_block_table = kwargs.get("cmp_block_table")
    cmp_sparse_indices = kwargs.get("cmp_sparse_indices")
    sinks = kwargs.get("sinks")
    if ori_kv is None or ori_block_table is None or seqused_kv is None:
        raise ValueError("ori_kv, ori_block_table and seqused_kv are required.")
    if sinks is None:
        raise ValueError("sinks is required.")

    has_cmp = _present(cmp_kv)
    has_sparse = _present(cmp_sparse_indices)
    if has_sparse and not has_cmp:
        raise ValueError("cmp_kv must be provided when cmp_sparse_indices is provided.")
    cmp_ratio = int(kwargs.get("cmp_ratio", 0))
    if has_sparse:
        topk = int(cmp_sparse_indices.shape[-1])
    else:
        topk = 1

    ori_block_size = int(ori_kv.shape[1])
    cmp_block_size = int(cmp_kv.shape[1]) if has_cmp else 128
    out = torch.empty_like(q)
    grid = (min(int(q.shape[0]), 65535),)
    _sparse_attn_sharedkv_kernel[grid](
        q,
        ori_kv,
        cmp_kv if has_cmp else ori_kv,
        cmp_sparse_indices if has_sparse else cu_seqlens_q,
        ori_block_table,
        cmp_block_table if has_cmp else ori_block_table,
        cu_seqlens_q,
        seqused_kv,
        sinks,
        out,
        float(softmax_scale),
        int(q.shape[0]),
        int(ori_block_table.stride(0)),
        int(cmp_block_table.stride(0)) if has_cmp else 0,
        ORI_PAGE_STRIDE=ori_block_size * _HEAD_DIM,
        ORI_SLOT_STRIDE=_HEAD_DIM,
        CMP_PAGE_STRIDE=cmp_block_size * _HEAD_DIM,
        CMP_SLOT_STRIDE=_HEAD_DIM,
        ORI_BLOCK_SIZE=ori_block_size,
        CMP_BLOCK_SIZE=cmp_block_size,
        HAS_CMP=has_cmp,
        HAS_SPARSE=has_sparse,
        CMP_RATIO=cmp_ratio if has_cmp else 128,
        TOPK=topk,
        BATCH=batch_size,
        BATCH_POW2=triton.next_power_of_2(batch_size),
        BLOCK_N=32,
        IS_FP16=(q.dtype == torch.float16),
        num_warps=4,
        num_stages=2,
    )
    return out, torch.empty((0,), dtype=torch.float32, device=q.device)


__all__ = ["sparse_attn_sharedkv"]
