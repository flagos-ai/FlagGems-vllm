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

"""Shared-KV MLA with the vLLM-Ascend SFA calling convention.

``GET_FLAGGEMS_VERSION`` selects ``v0`` (standard Triton, never imports
``triton.experimental.tle``), ``v1`` (default; adds unified Ascend TLE
Cube/Vector 3-stage pipeline with automatic fallback to ``v0`` when the
environment variable is unset and TLE is unavailable), or ``v2`` (reserved).
Dispatch uses three unified, shape-general paths:

1. Fused TLE pipeline: contiguous or compatible row-strided shared KV.
   Query heads and sparse block sizes are powers of two in [1, 128]. Paged
   caches use 16-aligned pages up to 1024 rows, divisible by the block size.
   The main window holds at most 4096 expanded rows. Up to four additional
   rows can be combined separately when the FP32 workspace budget permits.
2. Tiled Gather + Attention: low-occupancy / strided KV / ``v0`` shapes whose
   gather scratch fits in 64 MiB.
3. Direct General Attention: oversized scratch (>64 MiB) or tiny unpaged fallback.
"""

import math
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional

import torch
import triton

from flaggems_vllm.runtime.backend._ascend.ops.sparse_flash_attention import (
    common as cfg,
)
from flaggems_vllm.runtime.backend._ascend.ops.sparse_flash_attention.attention import (
    _sfa_general,
    _sfa_split_combine,
    _sfa_tiled_attention,
)
from flaggems_vllm.runtime.backend._ascend.ops.sparse_flash_attention.common import (
    _get_core_num,
    _pt_lanes,
    _req_lanes,
    _sfa_gather_sparse_kv,
    _sfa_make_contiguous,
)


@dataclass(frozen=True)
class _SFAContext:
    query: torch.Tensor
    key: torch.Tensor
    query_rope: torch.Tensor
    key_rope: torch.Tensor
    sparse_indices: torch.Tensor
    block_table: Optional[torch.Tensor]
    actual_seq_lengths_query: Optional[torch.Tensor]
    actual_seq_lengths_kv: Optional[torch.Tensor]
    scale_value: float
    layout_query: str
    layout_kv: str
    sparse_block_size: int
    sparse_mode: int
    return_softmax_lse: bool
    num_requests: int
    num_query_tokens: int
    num_query_heads: int
    query_seq_capacity: int
    kv_seq_capacity: int
    num_sparse_blocks: int
    paged: bool
    page_size: int
    page_log2: int
    pages_per_request: int
    num_physical_pages: int
    all_inputs_contiguous: bool

    @property
    def query_lengths(self):
        return (
            self.actual_seq_lengths_query
            if self.actual_seq_lengths_query is not None
            else self.sparse_indices
        )

    @property
    def kv_lengths(self):
        return (
            self.actual_seq_lengths_kv
            if self.actual_seq_lengths_kv is not None
            else self.sparse_indices
        )


def _validate_inputs(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=cfg.SPARSE_MODE_CAUSAL,
    pre_tokens=cfg.INT64_MAX,
    next_tokens=cfg.INT64_MAX,
    attention_mode=cfg.MLA_ABSORB_ATTENTION_MODE,
    return_softmax_lse=False,
):
    required = (query, key, value, sparse_indices)
    if not all(isinstance(tensor, torch.Tensor) for tensor in required):
        raise TypeError("query, key, value and sparse_indices must be tensors")
    if layout_query not in ("BSND", "TND") or layout_kv not in (
        "BSND",
        "TND",
        "PA_BSND",
    ):
        raise NotImplementedError("unsupported query/cache layout")
    if layout_kv != "PA_BSND" and layout_kv != layout_query:
        raise ValueError("nonpaged query and cache layouts must match")
    if attention_mode != cfg.MLA_ABSORB_ATTENTION_MODE or sparse_mode not in (
        cfg.SPARSE_MODE_ALL,
        cfg.SPARSE_MODE_CAUSAL,
    ):
        raise NotImplementedError("only MLA absorb and sparse_mode 0/3 are supported")
    if pre_tokens != cfg.INT64_MAX or next_tokens != cfg.INT64_MAX:
        raise NotImplementedError("pre_tokens and next_tokens require their defaults")
    if (
        not isinstance(sparse_block_size, int)
        or sparse_block_size not in cfg.SUPPORTED_SPARSE_BLOCK_SIZES
    ):
        raise NotImplementedError("sparse_block_size must be a power of two in [1,128]")
    if not isinstance(return_softmax_lse, bool):
        raise TypeError("return_softmax_lse must be a bool")
    if (query_rope is None) != (key_rope is None):
        raise ValueError("query_rope and key_rope must both be present or both be None")
    optional = (
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        query_rope,
        key_rope,
    )
    tensors = required + tuple(tensor for tensor in optional if tensor is not None)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("optional tensor arguments must be tensors or None")
    if query.device.type != "npu":
        raise NotImplementedError("sparse_flash_attention requires an Ascend NPU")
    if any(tensor.device != query.device for tensor in tensors):
        raise ValueError("all tensors must be on query's device")
    if any(tensor.requires_grad for tensor in tensors):
        raise NotImplementedError("sparse_flash_attention is forward-only")
    if any(tensor.numel() == 0 for tensor in tensors):
        raise ValueError("provided tensors must be nonempty")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("floating inputs must be FP16 or BF16")
    if any(
        tensor is not None and tensor.dtype != query.dtype
        for tensor in (key, value, query_rope, key_rope)
    ):
        raise ValueError("all floating inputs must have the same dtype")
    if any(
        tensor is not None and tensor.dtype != torch.int32
        for tensor in (
            sparse_indices,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
        )
    ):
        raise NotImplementedError("indices, page tables and lengths must be int32")
    if (
        value.shape != key.shape
        or value.stride() != key.stride()
        or value.data_ptr() != key.data_ptr()
    ):
        raise NotImplementedError("shared-KV MLA requires value to alias key")
    if (
        query.ndim != (3 if layout_query == "TND" else 4)
        or query.shape[-1] != cfg.KV_DIM
    ):
        raise ValueError("query rank must match its layout, with main dimension 512")
    num_query_heads = query.shape[-2]
    if num_query_heads not in cfg.SUPPORTED_QUERY_HEADS:
        raise NotImplementedError("query heads must be 1,2,4,8,16,32,64 or 128")
    if query_rope is not None and query_rope.shape != (*query.shape[:-1], cfg.ROPE_DIM):
        raise ValueError("query_rope must match query with dimension 64")
    if key.ndim != (3 if layout_kv == "TND" else 4) or key.shape[-2:] != (
        1,
        cfg.KV_DIM,
    ):
        raise ValueError(
            "cache rank must match its layout, with one KV head and dimension 512"
        )
    if key_rope is not None and key_rope.shape != (*key.shape[:-1], cfg.ROPE_DIM):
        raise ValueError("key_rope must match key with dimension 64")
    if layout_query == "TND":
        if actual_seq_lengths_query is None or actual_seq_lengths_query.ndim != 1:
            raise ValueError("TND query requires cumulative query lengths")
        num_requests = actual_seq_lengths_query.numel()
        query_seq_capacity = 0
        num_query_tokens = query.shape[0]
    else:
        num_requests, query_seq_capacity = query.shape[:2]
        num_query_tokens = num_requests * query_seq_capacity
    if any(
        seq_lengths is not None and seq_lengths.shape != (num_requests,)
        for seq_lengths in (actual_seq_lengths_query, actual_seq_lengths_kv)
    ):
        raise ValueError("length tensors must have shape [batch_size]")
    if (
        sparse_indices.ndim != query.ndim
        or sparse_indices.shape[:-2] != query.shape[:-2]
        or sparse_indices.shape[-2] != 1
    ):
        raise ValueError("sparse_indices must match query tokens with one KV head")
    paged = layout_kv == "PA_BSND"
    page_size = 0
    pages_per_request = 0
    kv_seq_capacity = 0
    num_physical_pages = 0
    if paged:
        page_size = key.shape[1]
        if (
            page_size > cfg.MAX_SUPPORTED_PAGE_SIZE
            or page_size % cfg.PAGE_SIZE_ALIGNMENT
            or page_size % sparse_block_size
        ):
            raise ValueError(
                "page size must be 16-aligned, <=1024 and divisible by sparse_block_size"
            )
        if (
            block_table is None
            or block_table.ndim != 2
            or block_table.shape[0] != num_requests
        ):
            raise ValueError(
                "paged KV requires block_table [batch_size,pages_per_request]"
            )
        pages_per_request = block_table.shape[1]
        num_physical_pages = key.shape[0]
    else:
        if block_table is not None:
            raise ValueError("block_table is only used with paged KV")
        if layout_kv == "BSND":
            if key.shape[0] != num_requests:
                raise ValueError("query and cache batch sizes must match")
            kv_seq_capacity = key.shape[1]
        else:
            kv_seq_capacity = key.shape[0]
    if layout_kv in ("TND", "PA_BSND") and actual_seq_lengths_kv is None:
        raise ValueError("TND/paged KV requires actual_seq_lengths_kv")
    if not isinstance(scale_value, (int, float)) or not math.isfinite(scale_value):
        raise ValueError("scale_value must be a finite scalar")
    page_log2 = (
        (page_size.bit_length() - 1)
        if (page_size > 0 and (page_size & (page_size - 1)) == 0)
        else -1
    )
    if query_rope is None:
        # NoPE uses the strided Triton path. Broadcast one zero over the
        # cache instead of allocating or copying a RoPE cache per KV row.
        query_rope = torch.zeros(
            (*query.shape[:-1], cfg.ROPE_DIM), dtype=query.dtype, device=query.device
        )
        key_rope = torch.zeros((), dtype=key.dtype, device=key.device).expand(
            *key.shape[:-1], cfg.ROPE_DIM
        )
    return _SFAContext(
        query=query,
        key=key,
        query_rope=query_rope,
        key_rope=key_rope,
        sparse_indices=sparse_indices,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        scale_value=float(scale_value),
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_block_size=sparse_block_size,
        sparse_mode=sparse_mode,
        return_softmax_lse=return_softmax_lse,
        num_requests=num_requests,
        num_query_tokens=num_query_tokens,
        num_query_heads=num_query_heads,
        query_seq_capacity=query_seq_capacity,
        kv_seq_capacity=kv_seq_capacity,
        num_sparse_blocks=sparse_indices.shape[-1],
        paged=paged,
        page_size=page_size,
        page_log2=page_log2,
        pages_per_request=pages_per_request,
        num_physical_pages=num_physical_pages,
        all_inputs_contiguous=all(tensor.is_contiguous() for tensor in tensors),
    )


def _get_cache_spec(tensor, layout_kv):
    if tensor.is_contiguous():
        return None
    use_i64 = (
        sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride()))
        > cfg.INT32_MAX
        or math.prod(tensor.shape[:-2]) > cfg.INT32_MAX
    )
    if layout_kv == "TND":
        return (1, tensor.stride(0), 0, tensor.stride(-1), use_i64)
    return (
        tensor.shape[1],
        tensor.stride(0),
        tensor.stride(1),
        tensor.stride(-1),
        use_i64,
    )


def _get_shared_row_layout(ctx):
    """Detect strided paged caches whose KV/RoPE share identical row strides."""
    if not ctx.paged:
        return None, ctx.key.numel() // cfg.KV_DIM

    def row_layout(tensor, width):
        if (
            tensor.stride(-1) != 1
            or tensor.stride(0) % width
            or tensor.stride(1) % width
        ):
            return None
        return (ctx.page_size, tensor.stride(0) // width, tensor.stride(1) // width)

    key_layout = row_layout(ctx.key, cfg.KV_DIM)
    rope_layout = row_layout(ctx.key_rope, cfg.ROPE_DIM)
    if key_layout is not None and key_layout == rope_layout:
        span = (
            (ctx.key.shape[0] - 1) * key_layout[1]
            + (ctx.page_size - 1) * key_layout[2]
            + 1
        )
        if span <= cfg.INT32_MAX:
            return key_layout, span
    return None, 0


def _choose_splits(base_tasks, kv_blocks, num_cores, *, divisors_only=False):
    if divisors_only:
        candidates = [
            split for split in range(1, kv_blocks + 1) if kv_blocks % split == 0
        ]
    else:
        max_splits = min(kv_blocks, max(1, triton.cdiv(num_cores, base_tasks)))
        candidates = range(1, max_splits + 1)
    return min(
        candidates,
        key=lambda split: (
            triton.cdiv(base_tasks * split, num_cores) * triton.cdiv(kv_blocks, split),
            split,
        ),
    )


def _allocate_bank_spaced_buffers(ctx, specs):
    """Allocate tensors inside one bank-spaced arena relative to key.data_ptr()."""
    period = cfg.SCRATCH_PERIOD_BYTES
    step = cfg.SCRATCH_STEP_BYTES
    elem_bytes_map = {torch.float32: 4, torch.int64: 8, torch.int32: 4}
    total_bytes = sum(
        math.prod(shape) * elem_bytes_map.get(dtype, 2) + period
        for shape, dtype in specs
    )
    arena = torch.empty((total_bytes,), dtype=torch.uint8, device=ctx.query.device)
    base_ptr = arena.data_ptr()
    # A contiguous KV view can start partway through a 512-byte block.
    # Round down the bank reference so all scratch buffers stay aligned.
    alignment = cfg.SCRATCH_ALIGNMENT_BYTES
    reference = ctx.key.data_ptr() // alignment * alignment
    cursor = 0
    views = []
    for idx, (shape, dtype) in enumerate(specs):
        elem_bytes = elem_bytes_map.get(dtype, 2)
        rel_offset = (idx + 1) * step
        delta = (reference + rel_offset - (base_ptr + cursor)) % period
        start = cursor + delta
        num_bytes = math.prod(shape) * elem_bytes
        views.append(arena[start : start + num_bytes].view(dtype).view(shape))
        cursor = start + num_bytes
    return tuple(views)


def _allocate_pipeline_workspaces(
    ctx, num_programs, pipe_heads, pipe_kv_rows, cross_query, workspace_pad
):
    """Allocate all 7 pipeline ring/state buffers inside one bank-spaced arena."""
    ring_shape = (num_programs, cfg.PIPE_SLOTS)
    padded_rows = pipe_kv_rows + workspace_pad
    padded_cols = cfg.KV_DIM + workspace_pad
    num_states = num_programs * (2 if cross_query else 1)
    specs = (
        ((*ring_shape, padded_rows, cfg.KV_DIM), ctx.query.dtype),
        ((*ring_shape, padded_rows, cfg.ROPE_DIM), ctx.query.dtype),
        ((*ring_shape, pipe_heads, padded_rows), torch.float32),
        ((*ring_shape, pipe_heads, padded_rows), ctx.query.dtype),
        ((*ring_shape, pipe_heads, padded_cols), torch.float32),
        ((num_states, cfg.PIPE_STATE_ROWS + workspace_pad, pipe_heads), torch.float32),
        ((num_states, pipe_heads, padded_cols), torch.float32),
    )
    if ctx.num_query_tokens < 16:
        return tuple(
            torch.empty(shape, dtype=dtype, device=ctx.query.device)
            for shape, dtype in specs
        )
    return _allocate_bank_spaced_buffers(ctx, specs)


def _load_tle_kernels():
    from .pipeline import _sfa_pipeline, _sfa_prepare_indices

    return _sfa_pipeline, _sfa_prepare_indices


@lru_cache(maxsize=1)
def _default_tle_kernels():
    """Probe optional dependencies once without retaining a failed import traceback."""
    try:
        return _load_tle_kernels()
    except cfg._TLEUnavailable:
        return None


def _index_meta(ctx):
    """Only kernels that expand sparse indices need these specializations."""
    return dict(
        # BSND maps tokens to requests by division, without a TND lookup.
        REQ_LANES=_req_lanes(ctx.num_requests) if ctx.layout_query == "TND" else 1,
        QUERY_IS_TND=ctx.layout_query == "TND",
        KV_IS_TND=ctx.layout_kv == "TND",
        PAGED=ctx.paged,
        HAS_QUERY_LENGTHS=ctx.actual_seq_lengths_query is not None,
        HAS_KV_LENGTHS=ctx.actual_seq_lengths_kv is not None,
        CAUSAL=ctx.sparse_mode == cfg.SPARSE_MODE_CAUSAL,
        num_sparse_blocks=ctx.num_sparse_blocks,
        SPARSE_BLOCK_SIZE=ctx.sparse_block_size,
        SPARSE_BLOCK_LOG2=ctx.sparse_block_size.bit_length() - 1,
        PAGE_SIZE=ctx.page_size,
        PAGE_LOG2=ctx.page_log2,
    )


def _stats_meta(ctx, *, partials_only=False):
    # Pipeline and tiled partials always carry max/sum. The general kernel
    # also uses RETURN_STATS to write kv_end for the reduction.
    return_stats = ctx.return_softmax_lse and not partials_only
    finite_mask = (
        return_stats and ctx.sparse_block_size <= cfg.VLLM_FINITE_MASK_MAX_BLOCK_SIZE
    )
    return dict(
        RETURN_STATS=return_stats,
        finite_mask_rows=(
            ctx.num_sparse_blocks * ctx.sparse_block_size if finite_mask else 0
        ),
    )


def _launch_combine(
    ctx,
    partials,
    outputs,
    kv_end,
    num_vec,
    splits,
    head_block,
    partial_heads,
    main_rows=0,
    tail_rows=0,
    packed_meta=False,
    use_i64_cache=False,
):
    if tail_rows > 0:
        num_programs = min(num_vec, ctx.num_query_tokens * ctx.num_query_heads)
        combine_meta = dict(
            TAIL_BLOCK_ROWS=max(2, triton.next_power_of_2(tail_rows)),
            main_sparse_rows=main_rows,
            USE_I64_CACHE=use_i64_cache,
            **_index_meta(ctx),
        )
    else:
        head_groups = triton.cdiv(ctx.num_query_heads, head_block)
        num_programs = min(num_vec, ctx.num_query_tokens * head_groups)
        combine_meta = dict(HEAD_BLOCK=head_block)
    # Only a reduction without a tail reads kv_end from the producer.
    read_kv_end = not tail_rows and ctx.return_softmax_lse
    _sfa_split_combine[(num_programs,)](
        *partials,
        *outputs,
        kv_end if read_kv_end else None,
        ctx.query,
        ctx.query_rope,
        ctx.key,
        ctx.key_rope,
        ctx.sparse_indices,
        ctx.block_table if ctx.paged else ctx.sparse_indices,
        ctx.query_lengths,
        ctx.kv_lengths,
        ctx.num_query_tokens,
        ctx.query_seq_capacity,
        ctx.kv_seq_capacity,
        ctx.num_physical_pages,
        ctx.num_requests,
        ctx.pages_per_request,
        ctx.scale_value,
        num_query_heads=ctx.num_query_heads,
        partial_heads=partial_heads,
        num_splits=splits,
        TWO_SPLITS=not tail_rows and splits == 2,
        FULL_HEADS=not tail_rows and ctx.num_query_heads % head_block == 0,
        HAS_PACKED_META=read_kv_end and packed_meta,
        **_stats_meta(ctx),
        **combine_meta,
    )


@dataclass(frozen=True)
class _PipelinePlan:
    tile_rows: int
    main_rows: int
    tail_rows: int
    splits: int
    programs: int
    cross_query: bool
    allow_exact_sort: bool
    inline_prep: bool
    partial_bytes: int

    @property
    def prepare_chunk(self):
        # Prepare 2048 rows when divisible, or one power-of-two window
        # up to 1024. Irregular windows use at most one 512-row tile.
        rows = self.main_rows
        if rows % 2048 == 0:
            return 2048
        if rows <= 1024 and rows & (rows - 1) == 0:
            return rows
        return min(512, rows & -rows)


def _plan_pipeline(ctx, num_cube, contiguous_kv, shared_layout, row_span):
    """Plan a single launch, or return None for tiled/general attention."""
    if not 0 < row_span <= cfg.INT32_MAX or not (
        contiguous_kv or (shared_layout is not None and ctx.num_query_tokens >= 16)
    ):
        return None
    expanded_rows = ctx.num_sparse_blocks * ctx.sparse_block_size
    # Select the largest power-of-two KV tile <= PIPE_KV_ROWS not exceeding
    # expanded_rows (with 64-row Cube floor). Fold tiny remainders (<=4 rows)
    # into the combiner instead of padding an almost-empty Cube block.
    pipe_kv_rows = cfg.PIPE_KV_ROWS
    while pipe_kv_rows > 64 and expanded_rows < pipe_kv_rows:
        pipe_kv_rows //= 2
    tokens = ctx.num_query_tokens
    pipe_heads = max(16, ctx.num_query_heads)
    bytes_per_split = tokens * pipe_heads * (cfg.KV_DIM + 2) * 4
    tail_remainder = expanded_rows % pipe_kv_rows
    if (
        tail_remainder > 0
        and tail_remainder <= cfg.MAX_INLINE_TAIL_ROWS
        and expanded_rows >= pipe_kv_rows
        and bytes_per_split <= cfg.MAX_TAIL_PARTIAL_BYTES
        and contiguous_kv
    ):
        main_rows = expanded_rows - tail_remainder
        tail_rows = tail_remainder
    else:
        main_rows = triton.cdiv(expanded_rows, pipe_kv_rows) * pipe_kv_rows
        tail_rows = 0

    if not pipe_kv_rows <= main_rows <= 4096:
        return None
    kv_blocks = main_rows // pipe_kv_rows
    tile_tasks = tokens * kv_blocks
    # Use all KV blocks when small heads fit in a single wave. Beyond
    # that point extra FP32 writes and a combine outweigh the parallelism.
    reuse_query = ctx.num_query_heads <= 8 and tile_tasks > num_cube
    splits = (
        1
        if tokens >= num_cube or (reuse_query and tail_rows == 0)
        else _choose_splits(tokens, kv_blocks, num_cube, divisors_only=True)
    )
    if tail_rows and splits * bytes_per_split > cfg.MAX_TAIL_PARTIAL_BYTES:
        splits = 1
    num_programs = min(num_cube, tokens * splits)
    min_programs = num_cube // 2 if pipe_heads == 16 else (num_cube * 2) // 3
    # A long serial window can amortize launch costs even with few programs.
    if num_programs < min_programs and not reuse_query:
        return None
    cross_query = (
        tokens > num_programs and splits == 1 and tail_rows == 0 and pipe_heads <= 64
    )
    # Exact row sorting amortizes ascend_sort overhead once concurrent queries
    # exceed one full vector wave (40 subcores on 20-Cube 910B) and L2/HBM
    # traffic saturates across waves.
    allow_exact_sort = (
        not cross_query
        and tail_rows == 0
        and shared_layout is None
        and main_rows >= cfg.PIPE_KV_ROWS
        and row_span <= cfg.FP32_EXACT_INT_LIMIT
        and ctx.num_query_tokens > num_cube * cfg.VECTOR_SUBCORES_PER_CUBE
    )
    inline_prep = (
        splits == 1
        and tail_rows == 0
        and not allow_exact_sort
        and pipe_heads <= 64
        # Inline expansion of multiple tiles on 910B can corrupt the row IDs
        # and validity buffer (e.g. three 64-row sparse blocks). The separate
        # preparation kernel uses the same masks without sharing pipeline UB.
        and main_rows == pipe_kv_rows
    )
    return _PipelinePlan(
        pipe_kv_rows,
        main_rows,
        tail_rows,
        splits,
        num_programs,
        cross_query,
        allow_exact_sort,
        inline_prep,
        bytes_per_split * splits if tail_rows or splits > 1 else 0,
    )


def _run_pipeline(ctx, outputs, tle_kernels, num_vec, plan, shared_layout, row_span):
    pipeline_kernel, prepare_kernel = tle_kernels
    pipe_heads = max(16, ctx.num_query_heads)
    pipe_kv_rows, main_rows, tail_rows = plan.tile_rows, plan.main_rows, plan.tail_rows
    num_programs, splits = plan.programs, plan.splits
    cross_query, inline_prep = plan.cross_query, plan.inline_prep
    # Fold unreachable sort branches before constructing the JIT key.
    # Keep the original scheduling decision for inline preparation.
    allow_exact_sort = (
        plan.allow_exact_sort
        and main_rows <= 2048
        and (main_rows & (main_rows - 1)) == 0
        and ctx.sparse_block_size == 1
        and ctx.num_sparse_blocks == main_rows
    )
    large_batch = ctx.num_query_tokens >= 16 and ctx.num_query_heads >= 16
    workspace_pad = (
        1 if (large_batch and not cross_query and shared_layout is not None) else 0
    )
    use_gather_raw = (
        row_span * cfg.KV_DIM <= cfg.MAX_INT32_CACHE_ELEMENTS
        and row_span * cfg.ROPE_DIM <= cfg.MAX_INT32_CACHE_ELEMENTS
    )
    physical_row_indices = torch.empty(
        (ctx.num_query_tokens, main_rows),
        dtype=torch.int32,
        device=ctx.query.device,
    )
    valid_mask = torch.empty(
        (ctx.num_query_tokens, main_rows),
        dtype=torch.int8,
        device=ctx.query.device,
    )
    packed_meta = torch.empty(
        (ctx.num_query_tokens,), dtype=torch.int32, device=ctx.query.device
    )
    # Pass layout and mask constants to exactly one of the two kernels.
    prep_meta = dict(
        PT_LANES=_pt_lanes(
            ctx.paged, ctx.pages_per_request, 4096 if inline_prep else 8192
        ),
        SHARED_KV_ROW_LAYOUT=shared_layout,
        **_index_meta(ctx),
    )
    # A full window already encodes the entry count in its tile shape.
    # A tail needs the original row stride, but only padding needs a mask.
    if main_rows == ctx.num_sparse_blocks * ctx.sparse_block_size:
        prep_meta["num_sparse_blocks"] = None
    if not inline_prep:
        prep_cores = min(num_vec, ctx.num_query_tokens)
        prepare_kernel[(prep_cores,)](
            ctx.sparse_indices,
            ctx.block_table if ctx.paged else ctx.sparse_indices,
            ctx.query_lengths,
            ctx.kv_lengths,
            physical_row_indices,
            valid_mask,
            packed_meta,
            ctx.num_query_tokens,
            ctx.query_seq_capacity,
            ctx.kv_seq_capacity,
            ctx.num_physical_pages,
            ctx.num_requests,
            ctx.pages_per_request,
            NEED_BOUNDS=main_rows > ctx.num_sparse_blocks * ctx.sparse_block_size,
            MAIN_SPARSE_ROWS=main_rows,
            CHUNK=plan.prepare_chunk,
            KV_BLOCK_ROWS=pipe_kv_rows,
            ALLOW_EXACT_SORT=allow_exact_sort,
            **prep_meta,
        )
    workspaces = _allocate_pipeline_workspaces(
        ctx, num_programs, pipe_heads, pipe_kv_rows, cross_query, workspace_pad
    )
    need_partials = plan.partial_bytes > 0
    if need_partials:
        split_shape = (ctx.num_query_tokens * splits, pipe_heads)
        partials = (
            torch.empty(
                (*split_shape, cfg.KV_DIM),
                dtype=torch.float32,
                device=ctx.query.device,
            ),
            torch.empty(split_shape, dtype=torch.float32, device=ctx.query.device),
            torch.empty(split_shape, dtype=torch.float32, device=ctx.query.device),
        )
    else:
        partials = (outputs[0], outputs[1], outputs[2])

    # Derive Vector/Cube micro-tile sizes purely from per-subcore head share and
    # Ascend 910B UB/L1 capacities (no shape-specific branches).
    subcore_heads = pipe_heads // cfg.VECTOR_SUBCORES_PER_CUBE
    softmax_heads = min(subcore_heads, cfg.SOFTMAX_UB_ELEMENTS // pipe_kv_rows)
    output_heads = min(subcore_heads, 16)
    value_cols = (
        cfg.KV_DIM
        if (pipe_heads * pipe_kv_rows <= cfg.VALUE_L1_FULL_WEIGHT_ELEMENTS)
        else (cfg.KV_DIM // 2)
    )
    output_cols = min(cfg.KV_DIM, cfg.OUTPUT_UB_ELEMENTS // output_heads)

    pipeline_kernel[(num_programs,)](
        ctx.query,
        ctx.query_rope,
        ctx.key,
        ctx.key_rope,
        ctx.sparse_indices,
        ctx.block_table if ctx.paged else ctx.sparse_indices,
        ctx.query_lengths,
        ctx.kv_lengths,
        physical_row_indices,
        valid_mask,
        packed_meta,
        *workspaces,
        outputs[0],
        *partials,
        outputs[1],
        outputs[2],
        ctx.num_query_tokens,
        row_span,
        ctx.scale_value,
        ctx.query_seq_capacity,
        ctx.kv_seq_capacity,
        ctx.num_physical_pages,
        ctx.num_requests,
        ctx.pages_per_request,
        ACTUAL_HEADS=ctx.num_query_heads,
        PIPE_HEADS=pipe_heads,
        CROSS_QUERY=cross_query,
        NUM_SPARSE_ROWS=main_rows,
        KV_BLOCK_ROWS=pipe_kv_rows,
        QK_BLOCK_COLS=min(pipe_kv_rows, 256 if large_batch else 128),
        GATHER_ROWS=32,
        USE_GATHER_RAW=use_gather_raw,
        SOFTMAX_HEADS=softmax_heads,
        VALUE_COLS=value_cols,
        OUT_COLS=output_cols,
        OUT_HEADS=output_heads,
        NUM_KV_SPLITS=splits,
        WS_PAD=workspace_pad,
        WRITE_PARTIALS=need_partials,
        INLINE_PREP=inline_prep,
        PROLOG_CHUNK=plan.prepare_chunk if inline_prep else 0,
        **_stats_meta(ctx, partials_only=need_partials),
        **(prep_meta if inline_prep else {}),
        disable_auto_cv_work_space_manage=True,
        disable_auto_inject_block_sync=True,
        multibuffer=False,
    )
    if need_partials:
        combine_head_block = 32 if (splits == 2 and ctx.num_query_heads >= 32) else 16
        _launch_combine(
            ctx,
            partials,
            outputs,
            packed_meta,
            num_vec,
            splits,
            combine_head_block,
            pipe_heads,
            main_rows,
            tail_rows,
            packed_meta=True,
            use_i64_cache=not use_gather_raw,
        )


def _run_tiled_or_general(ctx, outputs, num_cube, num_vec, kv_spec, rope_spec):
    contiguous_kv = kv_spec is None and rope_spec is None
    wide_i64 = (kv_spec is not None and kv_spec[4]) or (
        rope_spec is not None and rope_spec[4]
    )
    use_i64_cache = (
        ctx.key.numel() > cfg.MAX_INT32_CACHE_ELEMENTS
        or ctx.key_rope.numel() > cfg.MAX_INT32_CACHE_ELEMENTS
    )
    index_meta = _index_meta(ctx)
    expanded_rows = ctx.num_sparse_blocks * ctx.sparse_block_size
    head_block = (
        32
        if (
            ctx.num_query_heads == 128
            or (ctx.num_query_heads >= 32 and ctx.num_query_tokens > 2)
        )
        else 16
    )
    head_groups = triton.cdiv(ctx.num_query_heads, head_block)
    base_tasks = ctx.num_query_tokens * head_groups
    tiled_kv_rows = (
        cfg.TILED_KV_ROWS
        if expanded_rows >= cfg.TILED_KV_ROWS
        else (128 if expanded_rows >= 128 else 64)
    )
    padded_sparse_rows = triton.cdiv(expanded_rows, tiled_kv_rows) * tiled_kv_rows
    kv_blocks = padded_sparse_rows // tiled_kv_rows
    splits = _choose_splits(base_tasks, kv_blocks, num_cube)
    partial_bytes = (
        splits * ctx.num_query_heads * (cfg.KV_DIM + 2) * 4 if splits > 1 else 0
    )
    per_token_bytes = (
        padded_sparse_rows
        * ((cfg.KV_DIM + cfg.ROPE_DIM) * ctx.query.element_size() + 4)
        + 8
    )
    full_ws_bytes = ctx.num_query_tokens * (per_token_bytes + partial_bytes)

    if (
        expanded_rows > 0
        and per_token_bytes <= cfg.MAX_GATHER_WORKSPACE_BYTES
        and (
            not contiguous_kv
            or ctx.num_query_heads >= 16
            or ctx.sparse_block_size > 1
            or ctx.paged
            or base_tasks >= num_cube // 2
        )
    ):
        if full_ws_bytes <= cfg.MAX_GATHER_WORKSPACE_BYTES:
            chunk_tokens = ctx.num_query_tokens
        else:
            max_chunk = max(1, cfg.MAX_GATHER_WORKSPACE_BYTES // per_token_bytes)
            chunk_tokens = (
                (max_chunk // num_cube) * num_cube
                if max_chunk >= num_cube
                else max_chunk
            )
            splits = 1
        ws_specs = (
            ((chunk_tokens, padded_sparse_rows, cfg.KV_DIM), ctx.query.dtype),
            ((chunk_tokens, padded_sparse_rows, cfg.ROPE_DIM), ctx.query.dtype),
            ((chunk_tokens, padded_sparse_rows), torch.float32),
            ((chunk_tokens,), torch.int64),
        )
        if chunk_tokens >= 16:
            gathered_kv, gathered_rope, mask, kv_end = _allocate_bank_spaced_buffers(
                ctx, ws_specs
            )
        else:
            gathered_kv, gathered_rope, mask, kv_end = tuple(
                torch.empty(shape, dtype=dtype, device=ctx.query.device)
                for shape, dtype in ws_specs
            )
        gather_rows = (
            4
            if wide_i64
            else (
                8
                if not contiguous_kv
                else (
                    64 if chunk_tokens * (padded_sparse_rows // 64) >= num_vec else 32
                )
            )
        )
        partials = (
            (
                torch.empty(
                    (chunk_tokens * splits, ctx.num_query_heads, cfg.KV_DIM),
                    dtype=torch.float32,
                    device=ctx.query.device,
                ),
                torch.empty(
                    (chunk_tokens * splits, ctx.num_query_heads),
                    dtype=torch.float32,
                    device=ctx.query.device,
                ),
                torch.empty(
                    (chunk_tokens * splits, ctx.num_query_heads),
                    dtype=torch.float32,
                    device=ctx.query.device,
                ),
            )
            if splits > 1
            else outputs
        )
        # With 16 heads, another 2x split on CANN 9.2.1 leaves only four
        # FP32 rows per AIV, below the 32-byte vector alignment.
        tiled_options = {"tile_mix_vector_loop": 1} if head_block == 16 else {}
        tiled_stats = _stats_meta(ctx, partials_only=splits > 1)
        # Contiguous gather only moves 16-bit payloads. Alias the storage
        # without casting so FP16 and BF16 share the same gather binary.
        gather_key, gather_rope = ctx.key, ctx.key_rope
        dst_key, dst_rope = gathered_kv, gathered_rope
        if contiguous_kv:
            gather_key = gather_key.view(torch.int16)
            gather_rope = gather_rope.view(torch.int16)
            dst_key = dst_key.view(torch.int16)
            dst_rope = dst_rope.view(torch.int16)
        if padded_sparse_rows == expanded_rows:
            index_meta["num_sparse_blocks"] = None
        for token_start in range(0, ctx.num_query_tokens, chunk_tokens):
            cur_tokens = min(chunk_tokens, ctx.num_query_tokens - token_start)
            _sfa_gather_sparse_kv[(num_vec,)](
                gather_key,
                gather_rope,
                ctx.sparse_indices,
                ctx.block_table if ctx.paged else ctx.sparse_indices,
                dst_key,
                dst_rope,
                mask,
                kv_end,
                ctx.query_lengths,
                ctx.kv_lengths,
                token_start,
                cur_tokens,
                ctx.query_seq_capacity,
                ctx.kv_seq_capacity,
                ctx.num_physical_pages,
                ctx.num_requests,
                ctx.pages_per_request,
                PT_LANES=_pt_lanes(ctx.paged, ctx.pages_per_request, 4096),
                PADDED_SPARSE=padded_sparse_rows,
                **index_meta,
                GATHER_ROWS=gather_rows,
                KV_SPEC=kv_spec,
                ROPE_SPEC=rope_spec,
                USE_I64_CACHE=use_i64_cache,
            )
            num_programs = min(num_cube, cur_tokens * head_groups * splits)
            _sfa_tiled_attention[(num_programs,)](
                ctx.query,
                ctx.query_rope,
                gathered_kv,
                gathered_rope,
                mask,
                *partials,
                kv_end,
                token_start,
                cur_tokens,
                ctx.scale_value,
                num_query_heads=ctx.num_query_heads,
                padded_sparse=padded_sparse_rows,
                num_splits=splits,
                FULL_HEADS=ctx.num_query_heads % head_block == 0,
                WRITE_PARTIALS=splits > 1,
                HEAD_BLOCK=head_block,
                KV_BLOCK=tiled_kv_rows,
                **tiled_stats,
                limit_auto_multi_buffer_only_for_local_buffer=False,
                limit_auto_multi_buffer_of_local_buffer="no-limit",
                **tiled_options,
            )
            if splits > 1:
                combine_head_block = (
                    32 if (splits == 2 and ctx.num_query_heads >= 32) else 16
                )
                _launch_combine(
                    ctx,
                    partials,
                    outputs,
                    kv_end,
                    num_vec,
                    splits,
                    combine_head_block,
                    ctx.num_query_heads,
                )
        return

    kv_rows = 4 if wide_i64 else (32 if contiguous_kv else 8)
    head_block = 16
    base_tasks = ctx.num_query_tokens * triton.cdiv(ctx.num_query_heads, head_block)
    splits = _choose_splits(base_tasks, triton.cdiv(expanded_rows, kv_rows), num_cube)
    partials = (
        (
            torch.empty(
                (ctx.num_query_tokens * splits, ctx.num_query_heads, cfg.KV_DIM),
                dtype=torch.float32,
                device=ctx.query.device,
            ),
            torch.empty(
                (ctx.num_query_tokens * splits, ctx.num_query_heads),
                dtype=torch.float32,
                device=ctx.query.device,
            ),
            torch.empty(
                (ctx.num_query_tokens * splits, ctx.num_query_heads),
                dtype=torch.float32,
                device=ctx.query.device,
            ),
        )
        if splits > 1
        else outputs
    )
    kv_end = (
        torch.empty((ctx.num_query_tokens,), dtype=torch.int64, device=ctx.query.device)
        if (splits > 1 and ctx.return_softmax_lse)
        else ctx.kv_lengths
    )
    num_programs = min(num_cube, base_tasks * splits)
    _sfa_general[(num_programs,)](
        ctx.query,
        ctx.query_rope,
        ctx.key,
        ctx.key_rope,
        ctx.sparse_indices,
        ctx.block_table if ctx.paged else ctx.sparse_indices,
        ctx.query_lengths,
        ctx.kv_lengths,
        *partials,
        kv_end,
        ctx.num_query_tokens,
        ctx.query_seq_capacity,
        ctx.kv_seq_capacity,
        ctx.num_physical_pages,
        ctx.num_requests,
        ctx.pages_per_request,
        ctx.scale_value,
        PT_LANES=_pt_lanes(ctx.paged, ctx.pages_per_request, 4096),
        num_query_heads=ctx.num_query_heads,
        **index_meta,
        **_stats_meta(ctx),
        HEAD_BLOCK=head_block,
        KV_ROWS=kv_rows,
        num_splits=splits,
        WRITE_PARTIALS=splits > 1,
        KV_SPEC=kv_spec,
        ROPE_SPEC=rope_spec,
        USE_I64_CACHE=use_i64_cache,
        limit_auto_multi_buffer_only_for_local_buffer=False,
        limit_auto_multi_buffer_of_local_buffer="no-limit",
    )
    if splits > 1:
        _launch_combine(
            ctx,
            partials,
            outputs,
            kv_end,
            num_vec,
            splits,
            head_block,
            ctx.num_query_heads,
        )


def sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=cfg.SPARSE_MODE_CAUSAL,
    pre_tokens=cfg.INT64_MAX,
    next_tokens=cfg.INT64_MAX,
    attention_mode=cfg.MLA_ABSORB_ATTENTION_MODE,
    return_softmax_lse=False,
):
    """Forward-only Ascend shared-KV MLA, one 512-wide KV head and optional 64-wide RoPE.

    Omit both RoPE tensors for NoPE. This uses the strided Triton path.
    In causal mode (3), align queries to the right of the KV sequence. First
    limit the number of sparse entries to ceil(visible_rows / block_size),
    then reject out-of-range rows. Holes consume positions. Duplicate entries
    retain their multiplicity. Without causal masking (0) the same entry
    limit uses the entire declared KV length.
    """
    version = os.environ.get("GET_FLAGGEMS_VERSION")
    if version is None:
        tle_kernels = _default_tle_kernels()
    elif version == "v0":
        tle_kernels = None
    elif version == "v1":
        # An explicit request must report the original dependency error.
        tle_kernels = _load_tle_kernels()
    elif version == "v2":
        raise NotImplementedError("Sparse flash attention v2 is reserved")
    else:
        raise ValueError(
            f"Invalid GET_FLAGGEMS_VERSION={version!r}; expected v0, v1 or v2"
        )

    ctx = _validate_inputs(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        query_rope=query_rope,
        key_rope=key_rope,
        sparse_block_size=sparse_block_size,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        attention_mode=attention_mode,
        return_softmax_lse=return_softmax_lse,
    )
    with torch.npu.device(query.device):
        if not ctx.all_inputs_contiguous:
            ctx = replace(
                ctx,
                query=_sfa_make_contiguous(ctx.query),
                query_rope=_sfa_make_contiguous(ctx.query_rope),
                sparse_indices=_sfa_make_contiguous(ctx.sparse_indices),
                block_table=_sfa_make_contiguous(ctx.block_table),
                actual_seq_lengths_query=_sfa_make_contiguous(
                    ctx.actual_seq_lengths_query
                ),
                actual_seq_lengths_kv=_sfa_make_contiguous(ctx.actual_seq_lengths_kv),
            )
        stats_shape = (
            (
                (1, ctx.num_query_tokens, ctx.num_query_heads)
                if ctx.layout_query == "TND"
                else (
                    ctx.num_requests,
                    1,
                    ctx.query_seq_capacity,
                    ctx.num_query_heads,
                )
            )
            if ctx.return_softmax_lse
            else (0,)
        )
        outputs = (
            torch.empty(
                ctx.query.shape, dtype=ctx.query.dtype, device=ctx.query.device
            ),
            torch.empty(stats_shape, dtype=torch.float32, device=ctx.query.device),
            torch.empty(stats_shape, dtype=torch.float32, device=ctx.query.device),
        )
        num_cube, num_vec = _get_core_num(query.device)
        kv_spec = _get_cache_spec(ctx.key, ctx.layout_kv)
        rope_spec = _get_cache_spec(ctx.key_rope, ctx.layout_kv)
        contiguous_kv = kv_spec is None and rope_spec is None
        shared_layout, row_span = (
            (None, ctx.key.numel() // cfg.KV_DIM)
            if contiguous_kv
            else _get_shared_row_layout(ctx)
        )
        plan = (
            _plan_pipeline(ctx, num_cube, contiguous_kv, shared_layout, row_span)
            if tle_kernels is not None
            else None
        )
        if plan is not None:
            _run_pipeline(
                ctx, outputs, tle_kernels, num_vec, plan, shared_layout, row_span
            )
        else:
            _run_tiled_or_general(ctx, outputs, num_cube, num_vec, kv_spec, rope_spec)
        return outputs
