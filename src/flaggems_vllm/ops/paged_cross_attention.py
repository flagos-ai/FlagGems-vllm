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

"""Paged cross-attention for encoder-decoder models.

Cross-attention queries a fixed per-request encoder KV cache. vLLM stores that
cache in paged blocks, but the generic FlashAttention path pays a large decode
overhead because it uses a tile shaped for long query sequences. This kernel
specializes for one query token per program and all query tokens share the
request's paged encoder cache. It supports MHA and GQA, FP16/BF16, and the
standard vLLM packed K/V cache layout:

    kv_cache: [num_blocks, num_kv_heads, block_size, 2 * head_size]

The physical layout is described by the tensor strides, so both NHD and HND
vLLM cache views are supported without copying.
"""

from __future__ import annotations

import math
import numbers

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

_LOG2E = 1.4426950408889634
_HAS_TENSOR_IS_MUSA = hasattr(torch.Tensor, "is_musa")


def _is_musa_tensor(tensor: torch.Tensor) -> bool:
    return bool(tensor.is_musa) if _HAS_TENSOR_IS_MUSA else tensor.device.type == "musa"


@triton.jit
def paged_cross_attention_kernel(
    q_ptr,
    kv_ptr,
    block_table_ptr,
    seq_lens_ptr,
    q_req_idx_ptr,
    out_ptr,
    stride_qt,
    stride_qh,
    stride_kv_block,
    stride_kv_token,
    stride_kv_head,
    stride_bt_row,
    stride_ot,
    stride_oh,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_RATIO: tl.constexpr,
    DECODE_ONLY: tl.constexpr,
    scale_log2: tl.float32,
):
    token_idx = tl.program_id(0)
    query_head = tl.program_id(1)
    if DECODE_ONLY:
        req_idx = token_idx
    else:
        req_idx = tl.load(q_req_idx_ptr + token_idx)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    offs_d = tl.arange(0, HEAD_DIM)
    kv_head = query_head // HEAD_RATIO

    if seq_len <= 0:
        tl.store(
            out_ptr + token_idx * stride_ot + query_head * stride_oh + offs_d,
            tl.zeros((HEAD_DIM,), tl.float32),
        )
        return

    offs_n = tl.arange(0, PAGE_SIZE)
    q = tl.load(q_ptr + token_idx * stride_qt + query_head * stride_qh + offs_d).to(
        tl.float32
    )
    m = tl.full((), -float("inf"), tl.float32)
    denom = tl.full((), 0.0, tl.float32)
    acc = tl.zeros((HEAD_DIM,), tl.float32)

    for page_idx in range(num_pages):
        token_base = page_idx * PAGE_SIZE
        if token_base < seq_len:
            page = tl.load(block_table_ptr + req_idx * stride_bt_row + page_idx)
            valid = (offs_n + token_base) < seq_len
            k_offsets = (
                page * stride_kv_block
                + offs_n[:, None] * stride_kv_token
                + kv_head * stride_kv_head
                + offs_d[None, :]
            )
            k = tl.load(kv_ptr + k_offsets, mask=valid[:, None], other=0.0).to(
                tl.float32
            )
            qk = tl.sum(k * q[None, :], axis=1) * scale_log2
            qk = tl.where(valid, qk, -float("inf"))
            m_new = tl.maximum(m, tl.max(qk, axis=0))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(qk - m_new)
            denom = denom * alpha + tl.sum(p, axis=0)
            v = tl.load(
                kv_ptr + k_offsets + HEAD_DIM,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m = m_new

    out = acc / denom
    tl.store(
        out_ptr + token_idx * stride_ot + query_head * stride_oh + offs_d,
        out,
    )


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _check_inputs(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_req_idx: torch.Tensor | None,
    out: torch.Tensor,
    head_size: int,
    num_pages: int,
    page_size: int,
    decode_only: bool,
) -> None:
    tensors = (q, kv_cache, block_table, seq_lens, out)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("q, kv_cache, block_table, seq_lens and out must be tensors")
    if q_req_idx is not None and not isinstance(q_req_idx, torch.Tensor):
        raise TypeError("q_req_idx must be a tensor or None")
    devices = {tensor.device for tensor in tensors}
    if len(devices) != 1:
        raise ValueError(
            "q, kv_cache, block_table, seq_lens and out must share one device"
        )
    if not all(_is_musa_tensor(tensor) for tensor in tensors):
        raise NotImplementedError("paged_cross_attention requires MUSA tensors")
    if not decode_only and (
        q_req_idx is None
        or not _is_musa_tensor(q_req_idx)
        or q_req_idx.device != q.device
    ):
        raise ValueError(
            "q_req_idx must be a MUSA tensor on the same device unless "
            "decode_only=True"
        )
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"paged_cross_attention requires FP16 or BF16, got {q.dtype}")
    if kv_cache.dtype != q.dtype or out.dtype != q.dtype:
        raise ValueError("q, kv_cache and out must have the same dtype")
    if block_table.dtype != torch.int32:
        raise TypeError("block_table must be int32")
    if seq_lens.dtype != torch.int32:
        raise TypeError("seq_lens must be int32")
    if not decode_only and q_req_idx.dtype != torch.int32:
        raise TypeError("q_req_idx must be int32")
    if q.dim() != 3 or out.shape != q.shape:
        raise ValueError("q and out must have shape [total_q, heads, head_size]")
    if kv_cache.dim() != 4:
        raise ValueError(
            "kv_cache must have shape [num_blocks, kv_heads, block_size, 2 * head_size]"
        )
    if block_table.dim() != 2 or seq_lens.dim() != 1:
        raise ValueError("block_table/seq_lens/q_req_idx have invalid shapes")
    if decode_only:
        if q.shape[0] != seq_lens.shape[0]:
            raise ValueError("decode_only requires one query token per request row")
    else:
        if q_req_idx.dim() != 1 or q_req_idx.numel() != q.shape[0]:
            raise ValueError("q_req_idx must have one entry per query token")
    if block_table.shape[0] != seq_lens.shape[0]:
        raise ValueError("block_table and seq_lens must have the same row count")
    if kv_cache.shape[0] <= 0 or block_table.shape[1] <= 0:
        raise ValueError("kv_cache and block_table must contain at least one page")
    if kv_cache.shape[3] != 2 * head_size:
        raise ValueError(
            f"kv_cache content dim must be {2 * head_size}, got {kv_cache.shape[3]}"
        )
    if not _is_power_of_two(head_size):
        raise ValueError(f"head_size must be a power of two, got {head_size}")
    if head_size > 256:
        raise ValueError(f"head_size must be at most 256, got {head_size}")
    if not _is_power_of_two(page_size):
        raise ValueError(f"block_size must be a power of two, got {page_size}")
    if q.shape[1] <= 0 or kv_cache.shape[1] <= 0:
        raise ValueError("query and KV head counts must be positive")
    if q.shape[1] % kv_cache.shape[1] != 0:
        raise ValueError("query heads must be divisible by KV heads")
    if q.stride(2) != 1 or out.stride(2) != 1:
        raise ValueError("q and out must have contiguous head dimensions")
    if kv_cache.stride(3) != 1:
        raise ValueError("kv_cache must have a contiguous content dimension")
    if block_table.stride(1) != 1:
        raise ValueError("block_table must have a contiguous page dimension")
    if seq_lens.stride(0) != 1:
        raise ValueError("seq_lens must be contiguous")
    if not decode_only and q_req_idx.stride(0) != 1:
        raise ValueError("q_req_idx must be contiguous")
    if num_pages > block_table.shape[1]:
        raise ValueError(
            f"max_seq_len requires {num_pages} pages, but block_table has "
            f"{block_table.shape[1]} columns"
        )
    # Zero-element tensors have a null storage pointer, so comparing pointers
    # on an empty batch would falsely report an alias. There is no write when
    # out is empty, so skip the alias check in that case.
    if out.numel() > 0:
        out_storage = out.untyped_storage().data_ptr()
        alias_inputs = [tensor for tensor in tensors[:-1] if tensor.numel() > 0]
        if q_req_idx is not None and q_req_idx.numel() > 0:
            alias_inputs.append(q_req_idx)
        if any(
            tensor.untyped_storage().data_ptr() == out_storage
            for tensor in alias_inputs
        ):
            raise ValueError("out must not alias q, kv_cache, block_table or seq_lens")


def paged_cross_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_req_idx: torch.Tensor | None,
    max_seq_len: int,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    decode_only: bool = False,
) -> torch.Tensor:
    """Compute non-causal cross-attention over a paged KV cache.

    Args:
        q: Query tensor with shape ``[total_q, num_heads, head_size]``.
        kv_cache: vLLM packed K/V cache with shape
            ``[num_blocks, num_kv_heads, block_size, 2 * head_size]``. The
            physical order is described by the tensor strides.
        block_table: ``[num_reqs, max_num_blocks]`` int32 page table.
        seq_lens: ``[num_reqs]`` int32 encoder KV lengths.
        q_req_idx: Optional ``[total_q]`` int32 mapping each query token to a
            request row in ``block_table`` and ``seq_lens``. Required unless
            ``decode_only=True``.
        max_seq_len: Maximum encoder KV length in the batch.
        softmax_scale: Query/key scaling. Defaults to ``head_size**-0.5``.
        out: Optional preallocated ``[total_q, num_heads, head_size]`` output.
        decode_only: When True, ``q`` has exactly one query token per request
            row and token index maps directly to the request row.

    Returns:
        The attention output tensor.

    Preconditions:
        ``seq_lens`` values lie in ``[0, max_seq_len]`` and each active row of
        ``block_table`` contains valid page indices. ``q_req_idx`` values lie
        in ``[0, num_reqs)`` and ``max_seq_len`` is at least
        ``max(seq_lens)``.  ``out`` must not alias any input tensor.  For graph
        capture/replay, pass a preallocated ``out`` whose storage stays stable
        across replays.
    """
    if (
        isinstance(max_seq_len, bool)
        or not isinstance(max_seq_len, numbers.Integral)
        or max_seq_len <= 0
    ):
        raise ValueError("max_seq_len must be a positive integer")
    max_seq_len = int(max_seq_len)
    if not isinstance(q, torch.Tensor) or not isinstance(kv_cache, torch.Tensor):
        raise TypeError("q and kv_cache must be tensors")
    if q.dim() != 3 or kv_cache.dim() != 4:
        raise ValueError("q and kv_cache have invalid ranks")
    head_size = q.shape[2]
    page_size = int(kv_cache.shape[2])
    if page_size <= 0:
        raise ValueError("kv_cache block_size must be positive")
    num_pages = triton.cdiv(max_seq_len, page_size)
    if out is None:
        out = torch.empty(
            q.shape,
            dtype=q.dtype,
            device=q.device,
            memory_format=torch.contiguous_format,
        )
    _check_inputs(
        q,
        kv_cache,
        block_table,
        seq_lens,
        q_req_idx,
        out,
        head_size,
        num_pages,
        page_size,
        decode_only,
    )
    if q.shape[0] == 0:
        return out
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_size)
    head_ratio = q.shape[1] // kv_cache.shape[1]
    scale_log2 = float(softmax_scale) * _LOG2E
    grid = (q.shape[0], q.shape[1])
    # Decode-only kernels map token_idx directly to the request row; the
    # pointer is retained in the signature so the Python wrapper can pass a
    # valid argument without allocating a dummy tensor.
    q_req_idx_arg = seq_lens if q_req_idx is None else q_req_idx
    with torch_device_fn.device(q.device):
        paged_cross_attention_kernel[grid](
            q,
            kv_cache,
            block_table,
            seq_lens,
            q_req_idx_arg,
            out,
            q.stride(0),
            q.stride(1),
            kv_cache.stride(0),
            kv_cache.stride(2),
            kv_cache.stride(1),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            num_pages,
            PAGE_SIZE=page_size,
            HEAD_DIM=head_size,
            HEAD_RATIO=head_ratio,
            DECODE_ONLY=decode_only,
            scale_log2=scale_log2,
            num_warps=4,
            num_stages=2,
        )
    return out


__all__ = ["paged_cross_attention"]
