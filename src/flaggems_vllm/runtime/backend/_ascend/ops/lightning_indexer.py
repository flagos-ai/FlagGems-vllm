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

"""Ascend 分页注意力 Lightning Indexer 的 TLE 实现。

所有有效 key 长度（含 K <= 512 短序列）统一计算 QK 分数并按分数降序输出 TopK 索引（不足
512 处填充 -1），与原生 AscendC 输出顺序一致：
- 单 token 短 K 在 decode Stage1 内直接完成局部降序排序与解包写出；
- 多 token 短 K 在 query-parallel Stage1 MIX 核内融合完成加权归约、降序排序与解包写出；
- 长 K 生成保持 score/index pair 的局部有序 proposal，经四路归并树或单段全局排序输出降序索引。

排序、归并和解包复用 FlagTree PR #1065 提供的公共 proposal CustomOp。
"""


import os
from contextlib import contextmanager
from itertools import product
from threading import RLock

import torch
import triton
import triton.language as tl
from triton.language.standard import _log2

_INT64_MAX = 9223372036854775807


@triton.jit(do_not_specialize=["OFFSET"])
def _copy_strided(
    src,
    dst,
    OFFSET: tl.int64,
    num_elements: tl.int64,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    S0: tl.int64,
    S1: tl.int64,
    S2: tl.int64,
    S3: tl.int64,
    BLOCK: tl.constexpr,
):
    """Copy an arbitrary up-to-4D strided view into contiguous storage."""
    ix = OFFSET + tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    i3 = ix % D3
    quotient = ix // D3
    i2 = quotient % D2
    quotient = quotient // D2
    i1 = quotient % D1
    i0 = quotient // D1
    values = tl.load(src + i0 * S0 + i1 * S1 + i2 * S2 + i3 * S3, ix < num_elements, 0)
    tl.store(dst + ix, values, ix < num_elements)


def _contiguous_tensor(tensor):
    """Return a contiguous view of ``tensor`` using a pure-Triton copy if needed."""
    if tensor.is_contiguous():
        return tensor
    out = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    total = tensor.numel()
    if total:
        shape = (1,) * (4 - tensor.ndim) + tuple(tensor.shape)
        stride = (0,) * (4 - tensor.ndim) + tuple(tensor.stride())
        options = {"enable_auto_blockify": False}
        max_blocks = 65535
        step = max_blocks * 1024
        for offset in range(0, total, step):
            blocks = triton.cdiv(min(step, total - offset), 1024)
            _copy_strided[(blocks,)](
                tensor,
                out,
                offset,
                total,
                *shape[1:],
                *stride,
                BLOCK=1024,
                **options,
            )
    return out


def launch_plain_tasks(kernel, axes, args, options):
    """Launch a 1D/2D kernel in grid chunks staying within 65535 total blocks."""
    remaining = 65535
    sizes = []
    for extent in reversed(axes):
        size = min(extent, remaining)
        sizes.append(size)
        remaining //= size
    sizes.reverse()
    starts = (range(0, extent, size) for extent, size in zip(axes, sizes))
    for offsets in product(*starts):
        grid = tuple(
            min(size, extent - offset)
            for extent, size, offset in zip(axes, sizes, offsets)
        )
        kernel[grid](*args, *offsets, **options)


@triton.jit
def _row_valid_len(
    row,
    q_ends_ptr,
    k_meta_ptr,
    num_requests,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
):
    """Compute visible key count for ``row`` directly from cumulative request metadata."""
    req = 0
    end = tl.load(q_ends_ptr)
    while req < num_requests - 1 and row >= end:
        req += 1
        end = tl.load(q_ends_ptr + req)
    if IS_PAGED:
        k_len = tl.load(k_meta_ptr + req)
    else:
        k_end = tl.load(k_meta_ptr + req)
        k_start = tl.load(k_meta_ptr + req - 1) if req > 0 else 0
        k_len = k_end - k_start
    if SPARSE_MODE == 3:
        return tl.maximum(0, k_len - (end - row) + 1)
    return tl.maximum(0, k_len)


@triton.jit
def _fill_empty_outputs(
    OutIndices,
    OutValues,
    TOTAL_ELEMS: tl.int64,
    RETURN_VALUE: tl.constexpr,
    BLOCK: tl.constexpr = 1024,
):
    """Fill outputs with ``-1`` indices (and ``-inf`` values when requested)."""
    ix = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = ix < TOTAL_ELEMS
    tl.store(OutIndices + ix, -1, mask=mask)
    if RETURN_VALUE:
        neg_inf = tl.full([BLOCK], -float("inf"), dtype=tl.float32).to(
            OutValues.dtype.element_ty
        )
        tl.store(OutValues + ix, neg_inf, mask=mask)


def fill_empty_outputs(out_indices, out_values, return_value):
    """Fill all output positions when no active keys exist."""
    total = out_indices.numel()
    if not total:
        return
    options = {"enable_auto_blockify": False}
    val_ptr = out_values if return_value else out_indices
    grid = (triton.cdiv(total, 1024),)
    if grid[0] <= 65535:
        _fill_empty_outputs[grid](
            out_indices,
            val_ptr,
            total,
            RETURN_VALUE=return_value,
            BLOCK=1024,
            **options,
        )
    else:
        step = 65535 * 1024
        for offset in range(0, total, step):
            sub_i = out_indices.view(-1)[offset : offset + step]
            sub_v = (
                out_values.view(-1)[offset : offset + step] if return_value else sub_i
            )
            _fill_empty_outputs[(triton.cdiv(sub_i.numel(), 1024),)](
                sub_i,
                sub_v,
                sub_i.numel(),
                RETURN_VALUE=return_value,
                BLOCK=1024,
                **options,
            )


@triton.jit
def _better(val_a, idx_a, val_b, idx_b):
    """Total descending order on ``(score, index)`` with NaN first and smaller index winning ties."""
    a_is_nan = (val_a.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
    b_is_nan = (val_b.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
    return (a_is_nan & ~b_is_nan) | (
        (a_is_nan == b_is_nan)
        & (
            (val_a > val_b)
            | (((val_a == val_b) | (a_is_nan & b_is_nan)) & (idx_a < idx_b))
        )
    )


@triton.jit(
    do_not_specialize=["num_requests", "WIDTH", "GROUPS", "row_base", "group_base"]
)
def _sort_score_tiles(
    Scores,
    RowEnds,
    QEnd,
    KMeta,
    Values,
    Indices,
    num_requests,
    WIDTH: tl.int64,
    GROUPS,
    TILE: tl.constexpr,
    INLINE_META: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    row_base,
    group_base,
):
    """Sort 64-key score tiles in descending order via pairwise rank counting."""
    row = tl.program_id(0) + row_base
    group = tl.program_id(1) + group_base
    if INLINE_META:
        valid = tl.minimum(
            WIDTH.to(tl.int32),
            _row_valid_len(row, QEnd, KMeta, num_requests, SPARSE_MODE, IS_PAGED),
        )
    else:
        valid = tl.load(RowEnds + row)
    if group * TILE < valid:
        col = group * TILE + tl.arange(0, TILE)
        active = col < valid
        score = tl.load(
            Scores + row.to(tl.int64) * WIDTH + col, active, other=-float("inf")
        )
        before = _better(score[None, :], col[None, :], score[:, None], col[:, None])
        rank = tl.sum((before & active[None, :]).to(tl.int32), 1)
        offset = (row.to(tl.int64) * GROUPS + group) * TILE + rank
        tl.store(Values + offset, score, active)
        tl.store(Indices + offset, col, active)


@triton.jit(
    do_not_specialize=[
        "num_requests",
        "WIDTH",
        "GROUPS",
        "NEXT_GROUPS",
        "SPAN",
        "row_base",
        "task_base",
    ]
)
def _merge_score_tiles(
    in_values_ptr,
    in_indices_ptr,
    OutV,
    OutI,
    RowEnds,
    QEnd,
    KMeta,
    num_requests,
    WIDTH: tl.int64,
    GROUPS,
    NEXT_GROUPS,
    SPAN,
    KEEP: tl.constexpr,
    NEXT_KEEP: tl.constexpr,
    TILE: tl.constexpr,
    SKIP_OUT_VALUES: tl.constexpr,
    INLINE_META: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    row_base,
    task_base,
):
    """Two-way binary-search merge of sorted score/index lists, keeping top ``NEXT_KEEP``."""
    row = tl.program_id(0) + row_base
    task = tl.program_id(1) + task_base
    chunks: tl.constexpr = KEEP // TILE
    group = task // chunks
    task_offset = (task % chunks) * TILE
    if INLINE_META:
        valid = tl.minimum(
            WIDTH.to(tl.int32),
            _row_valid_len(row, QEnd, KMeta, num_requests, SPARSE_MODE, IS_PAGED),
        )
    else:
        valid = tl.load(RowEnds + row)
    count = tl.minimum(KEEP, tl.maximum(0, valid - group * SPAN))
    if task_offset < count:
        lane = task_offset + tl.arange(0, TILE)
        active = lane < count
        row_base_offset = row.to(tl.int64) * GROUPS
        offset = (row_base_offset + group) * KEEP + lane
        score = tl.load(in_values_ptr + offset, active, other=-float("inf"))
        index = tl.load(in_indices_ptr + offset, active, other=2147483647)
        mate = group ^ 1
        has_mate = mate < GROUPS
        safe_mate = tl.where(has_mate, mate, 0)
        mate_count = tl.where(
            has_mate, tl.minimum(KEEP, tl.maximum(0, valid - mate * SPAN)), 0
        )
        if mate_count == 0:
            rank = lane
        else:
            mate_base = (row_base_offset + safe_mate) * KEEP
            lo = tl.full((TILE,), 0, tl.int32)
            hi = tl.full((TILE,), mate_count, tl.int32)
            for _ in range(_log2(KEEP) + 1):
                mid = (lo + hi) // 2
                search = active & (lo < hi)
                other_score = tl.load(
                    in_values_ptr + mate_base + mid, search, other=-float("inf")
                )
                other_index = tl.load(
                    in_indices_ptr + mate_base + mid, search, other=2147483647
                )
                before = _better(other_score, other_index, score, index)
                lo = tl.where(search & before, mid + 1, lo)
                hi = tl.where(search & ~before, mid, hi)
            rank = lane + lo
        output = (row.to(tl.int64) * NEXT_GROUPS + group // 2) * NEXT_KEEP + rank
        tl.store(OutI + output, index, active & (rank < NEXT_KEEP))
        if not SKIP_OUT_VALUES:
            tl.store(OutV + output, score, active & (rank < NEXT_KEEP))


@triton.jit(do_not_specialize=["num_requests", "WIDTH", "row_base"])
def _finish_selected(
    Indices,
    Values,
    RowEnds,
    QEnd,
    KMeta,
    OutIndices,
    OutValues,
    num_requests,
    WIDTH: tl.int64,
    KEEP: tl.constexpr,
    SPARSE_COUNT: tl.constexpr,
    CHUNK: tl.constexpr,
    RETURN_VALUE: tl.constexpr,
    INLINE_META: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    row_base,
):
    """Copy top ``SPARSE_COUNT`` entries into output buffers with ``-1`` / ``-inf`` padding."""
    row = tl.program_id(0) + row_base
    if INLINE_META:
        valid = tl.minimum(
            WIDTH.to(tl.int32),
            _row_valid_len(row, QEnd, KMeta, num_requests, SPARSE_MODE, IS_PAGED),
        )
    else:
        valid = tl.load(RowEnds + row)
    row_in = row.to(tl.int64) * KEEP
    row_out = row.to(tl.int64) * SPARSE_COUNT
    for chunk_idx in tl.static_range((SPARSE_COUNT + CHUNK - 1) // CHUNK):
        pos = chunk_idx * CHUNK + tl.arange(0, CHUNK)
        in_mask = (pos < KEEP) & (pos < valid) & (pos < SPARSE_COUNT)
        out_mask = pos < SPARSE_COUNT
        selected_idx = tl.load(Indices + row_in + pos, mask=in_mask, other=-1)
        tl.store(OutIndices + row_out + pos, selected_idx, mask=out_mask)
        if RETURN_VALUE:
            selected_val = tl.load(
                Values + row_in + pos, mask=in_mask, other=-float("inf")
            ).to(OutValues.dtype.element_ty)
            tl.store(OutValues + row_out + pos, selected_val, mask=out_mask)


def select_topk_sorted(
    scores,
    row_ends,
    out_indices,
    out_values,
    *,
    sparse_count,
    return_value,
    ends=None,
    key_meta=None,
    num_requests=0,
    sparse_mode=3,
    is_paged=True,
):
    """Pure-Triton exact descending TopK selection via tile sort and binary merge tree.

    When ``row_ends`` is provided, per-row visible lengths are read from ``row_ends``.
    When ``row_ends`` is ``None``, visible lengths are computed on device from
    ``ends`` and ``key_meta`` (inlined metadata mode used by Ascend v0).
    """
    inline_meta = row_ends is None
    if inline_meta:
        if ends is None or key_meta is None:
            raise ValueError("ends and key_meta are required when row_ends is None")
        row_ends_ptr = ends
        q_ends_ptr = ends
        k_meta_ptr = key_meta
        req_count = num_requests or key_meta.numel()
    else:
        row_ends_ptr = row_ends
        q_ends_ptr = row_ends
        k_meta_ptr = row_ends
        req_count = 1

    rows, width = scores.shape
    tile = 64
    keep_target = max(tile, triton.next_power_of_2(sparse_count))
    span = keep = tile
    groups = triton.cdiv(width, tile)
    device = scores.device
    values = torch.empty((rows, groups, keep), dtype=torch.float32, device=device)
    indices = torch.empty((rows, groups, keep), dtype=torch.int32, device=device)
    options = {"multibuffer": False, "enable_auto_blockify": False}
    launch_plain_tasks(
        _sort_score_tiles,
        (rows, groups),
        (
            scores,
            row_ends_ptr,
            q_ends_ptr,
            k_meta_ptr,
            values,
            indices,
            req_count,
            width,
            groups,
            tile,
            inline_meta,
            sparse_mode,
            is_paged,
        ),
        options,
    )
    while groups > 1:
        next_groups = triton.cdiv(groups, 2)
        next_keep = min(keep_target, 2 * keep)
        skip_out_values = (next_groups == 1) and (not return_value)
        shape = (rows, next_groups, next_keep)
        next_indices = torch.empty(shape, dtype=torch.int32, device=device)
        next_values = (
            values
            if skip_out_values
            else torch.empty(shape, dtype=torch.float32, device=device)
        )
        launch_plain_tasks(
            _merge_score_tiles,
            (rows, groups * (keep // tile)),
            (
                values,
                indices,
                next_values,
                next_indices,
                row_ends_ptr,
                q_ends_ptr,
                k_meta_ptr,
                req_count,
                width,
                groups,
                next_groups,
                span,
                keep,
                next_keep,
                tile,
                skip_out_values,
                inline_meta,
                sparse_mode,
                is_paged,
            ),
            options,
        )
        groups, span, keep = next_groups, 2 * span, next_keep
        values, indices = next_values, next_indices

    chunk = min(512, max(16, triton.next_power_of_2(sparse_count)))
    val_out_ptr = out_values if return_value else out_indices
    launch_plain_tasks(
        _finish_selected,
        (rows,),
        (
            indices,
            values,
            row_ends_ptr,
            q_ends_ptr,
            k_meta_ptr,
            out_indices,
            val_out_ptr,
            req_count,
            width,
            keep,
            sparse_count,
            chunk,
            return_value,
            inline_meta,
            sparse_mode,
            is_paged,
        ),
        options,
    )


def _validate_static_inputs(
    query,
    key,
    weights,
    *,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    block_table=None,
    layout_query="TND",
    layout_key="PA_BSND",
    sparse_count=512,
    sparse_mode=3,
    pre_tokens=_INT64_MAX,
    next_tokens=_INT64_MAX,
    return_value=False,
    default_version="v1",
    max_key_len=None,
    host_seq_lengths_query=None,
    host_seq_lengths_key=None,
):
    """Validate host-visible ABI, dtypes, shapes, devices, and normalize contiguity (no D2H sync)."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", default_version)
    if version not in {"v0", "v1", "v2"}:
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    if layout_query != "TND":
        raise NotImplementedError("layout_query only supports TND")
    if layout_key not in {"PA_BSND", "TND"}:
        raise NotImplementedError("layout_key only supports PA_BSND or TND")

    is_paged = layout_key == "PA_BSND"
    if (
        query is None
        or key is None
        or weights is None
        or actual_seq_lengths_query is None
        or actual_seq_lengths_key is None
        or (is_paged and block_table is None)
    ):
        raise ValueError(
            "query/key/weights, sequence lengths and block_table are required"
        )
    if not is_paged and block_table is not None:
        raise ValueError("block_table must be None when layout_key is TND")

    dev = query.device
    if dev.type != "npu":
        raise ValueError("all inputs must be on the same Ascend device")
    if (
        key.device != dev
        or weights.device != dev
        or actual_seq_lengths_query.device != dev
        or actual_seq_lengths_key.device != dev
        or (is_paged and block_table.device != dev)
    ):
        raise ValueError("all inputs must be on the same device")

    q_dtype = query.dtype
    if (q_dtype != torch.float16 and q_dtype != torch.bfloat16) or key.dtype != q_dtype:
        raise TypeError("query and key must have matching FP16 or BF16 dtype")
    if weights.dtype != q_dtype and weights.dtype != torch.float32:
        raise TypeError("weights must match query dtype or be FP32")
    if (
        actual_seq_lengths_query.dtype != torch.int32
        or actual_seq_lengths_key.dtype != torch.int32
        or (is_paged and block_table.dtype != torch.int32)
    ):
        raise TypeError("endpoints, lengths and block_table must be int32")

    if query.ndim != 3 or weights.ndim != 2:
        raise ValueError("expected Q[T1,N1,D] and W[T1,N1]")
    num_tokens, num_heads, head_dim = query.shape
    if weights.shape != (num_tokens, num_heads):
        raise ValueError("incompatible query/weights dimensions")
    if not (1 <= num_heads <= 64 and head_dim == 128):
        raise ValueError("expected 1 <= query_heads <= 64 and head_dim == 128")

    if is_paged:
        if key.ndim != 4:
            raise ValueError("expected K[BlockCount,BlockSize,1,D] for PA_BSND")
        block_count, block_size, k_heads, k_dim = key.shape
        if k_heads != 1 or k_dim != head_dim:
            raise ValueError("incompatible query/key dimensions")
        if (
            block_count <= 0
            or block_size <= 0
            or block_size > 1024
            or block_size % 16 != 0
        ):
            raise ValueError(
                "PA_BSND key requires block_count > 0 and block_size in (0, 1024] divisible by 16"
            )
    else:
        if key.ndim != 3:
            raise ValueError("expected K[T2,1,D] for TND")
        if key.shape[1] != 1 or key.shape[2] != head_dim:
            raise ValueError("incompatible query/key dimensions")

    if (
        actual_seq_lengths_query.ndim != 1
        or actual_seq_lengths_key.ndim != 1
        or (is_paged and block_table.ndim != 2)
    ):
        raise ValueError("invalid metadata rank")
    if actual_seq_lengths_query.shape != actual_seq_lengths_key.shape or (
        is_paged and block_table.shape[0] != actual_seq_lengths_key.numel()
    ):
        raise ValueError("metadata batch sizes differ")
    if num_tokens and not actual_seq_lengths_key.numel():
        raise ValueError("nonempty query requires at least one request")

    if not isinstance(return_value, bool):
        raise TypeError("return_value must be bool")
    if return_value and is_paged:
        raise NotImplementedError(
            "return_value=True is not supported when layout_key='PA_BSND'"
        )
    if (
        isinstance(sparse_mode, bool)
        or not isinstance(sparse_mode, int)
        or sparse_mode not in {0, 3}
    ):
        raise NotImplementedError("sparse_mode must be 0 or 3")
    if pre_tokens != _INT64_MAX or next_tokens != _INT64_MAX:
        raise NotImplementedError("finite windows are not supported")
    if isinstance(sparse_count, bool) or not isinstance(sparse_count, int):
        raise TypeError("sparse_count must be int")
    if sparse_count <= 0:
        raise ValueError("sparse_count must be positive")
    if sparse_count > 8192 or (sparse_count > 2048 and sparse_count % 1024 != 0):
        raise NotImplementedError(
            "sparse_count must be in [1, 2048] or a multiple of 1024 in (2048, 8192]"
        )

    if (host_seq_lengths_query is None) != (host_seq_lengths_key is None):
        raise ValueError(
            "host_seq_lengths_query and host_seq_lengths_key must be provided together"
        )
    capacity = key.shape[1] * block_table.shape[1] if is_paged else key.shape[0]
    if max_key_len is not None:
        if isinstance(max_key_len, bool) or not isinstance(max_key_len, int):
            raise TypeError("max_key_len must be int")
        if max_key_len < 0 or max_key_len > capacity:
            raise ValueError("max_key_len out of valid range")

    query = _contiguous_tensor(query)
    key = _contiguous_tensor(key)
    weights = _contiguous_tensor(weights)
    ends = _contiguous_tensor(actual_seq_lengths_query)
    key_meta = _contiguous_tensor(actual_seq_lengths_key)
    if is_paged:
        block_table = _contiguous_tensor(block_table)
    return version, query, key, weights, ends, key_meta, block_table, capacity


def _resolve_active_max(
    ends,
    key_meta,
    *,
    num_tokens: int,
    capacity: int,
    is_paged: bool,
    max_key_len=None,
    host_seq_lengths_query=None,
    host_seq_lengths_key=None,
):
    """Resolve and validate sequence endpoints/lengths and active maximum key length."""
    if host_seq_lengths_query is None and max_key_len is not None:
        # Caller supplied a scalar key-length upper bound (e.g. graph capture);
        # skip host-device synchronization and rely on device-side per-row bounds.
        return max_key_len, None, None

    num_reqs = ends.numel()
    if host_seq_lengths_query is not None:
        host_ends = [int(v) for v in host_seq_lengths_query]
        raw_key_meta = [int(v) for v in host_seq_lengths_key]
        if len(host_ends) != num_reqs or len(raw_key_meta) != num_reqs:
            raise ValueError("host sequence length metadata size mismatch")
    elif num_reqs == 0:
        host_ends = []
        raw_key_meta = []
    else:
        host_ends = ends.cpu().tolist()
        raw_key_meta = key_meta.cpu().tolist()

    previous_q = 0
    active_max = 0
    if is_paged:
        for end, length in zip(host_ends, raw_key_meta):
            if end < previous_q or length < 0 or length > capacity:
                raise ValueError(
                    "invalid sequence endpoints, lengths or page-table capacity"
                )
            if end > previous_q and length > active_max:
                active_max = length
            previous_q = end
        host_lengths = raw_key_meta
    else:
        previous_k = 0
        host_lengths = []
        for end, k_end in zip(host_ends, raw_key_meta):
            if end < previous_q or k_end < previous_k or k_end > capacity:
                raise ValueError("invalid TND cumulative sequence endpoints")
            length = k_end - previous_k
            host_lengths.append(length)
            if end > previous_q and length > active_max:
                active_max = length
            previous_q = end
            previous_k = k_end
    if previous_q != num_tokens:
        raise ValueError("final cumulative query endpoint must equal T")
    if max_key_len is not None:
        if max_key_len < active_max:
            raise ValueError("max_key_len must be >= active max key length")
        active_max = max_key_len
    return active_max, host_ends, host_lengths


def _validate_lightning_indexer_inputs(
    query,
    key,
    weights,
    *,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    block_table=None,
    layout_query="TND",
    layout_key="PA_BSND",
    sparse_count=512,
    sparse_mode=3,
    pre_tokens=_INT64_MAX,
    next_tokens=_INT64_MAX,
    return_value=False,
    default_version="v1",
    max_key_len=None,
    host_seq_lengths_query=None,
    host_seq_lengths_key=None,
):
    """Validate TND LightningIndexer arguments and normalize contiguous metadata."""
    version, query, key, weights, ends, key_meta, block_table, capacity = (
        _validate_static_inputs(
            query,
            key,
            weights,
            actual_seq_lengths_query=actual_seq_lengths_query,
            actual_seq_lengths_key=actual_seq_lengths_key,
            block_table=block_table,
            layout_query=layout_query,
            layout_key=layout_key,
            sparse_count=sparse_count,
            sparse_mode=sparse_mode,
            pre_tokens=pre_tokens,
            next_tokens=next_tokens,
            return_value=return_value,
            default_version=default_version,
            max_key_len=max_key_len,
            host_seq_lengths_query=host_seq_lengths_query,
            host_seq_lengths_key=host_seq_lengths_key,
        )
    )
    active_max, host_ends, host_lengths = _resolve_active_max(
        ends,
        key_meta,
        num_tokens=query.shape[0],
        capacity=capacity,
        is_paged=(layout_key == "PA_BSND"),
        max_key_len=max_key_len,
        host_seq_lengths_query=host_seq_lengths_query,
        host_seq_lengths_key=host_seq_lengths_key,
    )
    return (
        version,
        query,
        key,
        weights,
        ends,
        key_meta,
        block_table,
        active_max,
        host_ends,
        host_lengths,
    )


# Backend extensions are loaded only when their version is actually called.
# Importing this file under v0 must work with extension imports blocked.
al = libdevice = tle = pipe = None
SORT_IMPL_BASE = tl.constexpr(0)
SORT_IMPL_S4096_K129_512 = tl.constexpr(1)
_TLE_IMPORT_ERROR = None


def _init_ascend_tle():
    global al, libdevice, tle, pipe, SORT_IMPL_BASE, SORT_IMPL_S4096_K129_512, _TLE_IMPORT_ERROR
    if al is None:
        try:
            import triton.experimental.tle as extension_language
            import triton.language.extra.cann.extension as extension
            import triton.language.extra.cann.libdevice as device_math
            from triton.experimental.tle.language.dsa.ascend.custom_ops import (
                SORT_IMPL_BASE as base,
            )
            from triton.experimental.tle.language.dsa.ascend.custom_ops import (
                SORT_IMPL_S4096_K129_512 as specialized,
            )
        except ImportError as exc:
            _TLE_IMPORT_ERROR = exc
            return

        al, libdevice, tle, pipe = (
            extension,
            device_math,
            extension_language,
            extension.PIPE,
        )
        SORT_IMPL_BASE, SORT_IMPL_S4096_K129_512 = base, specialized
        _TLE_IMPORT_ERROR = None


_COMPILER_OPTIONS = {
    "use_bytecode": True,  # CustomOp bitcode 由安装的 PR 工具链统一提供
    "enable_auto_bind_sub_block": False,
    "enable_ubuf_saving": True,
    "enable_auto_blockify": False,
}
# The persistent MIX kernel already distributes tiles and synchronizes its ring slots.
_PERSISTENT_STAGE1_OPTIONS = dict(_COMPILER_OPTIONS, enable_auto_blockify=False)

_ALL_BLOCKS_PARALLEL_LOCK = RLock()


@contextmanager
def _without_all_blocks_parallel():
    """Temporarily clear TRITON_ALL_BLOCKS_PARALLEL around Ascend launches.

    Importing ``flag_gems`` sets ``TRITON_ALL_BLOCKS_PARALLEL=1`` globally
    (``flag_gems/.../_ascend/fused/sparse_attention.py``), and Triton's Ascend
    A2/A3 bytecode compiler unconditionally appends
    ``--enable-auto-blockify-loop`` when that variable is set, overriding
    ``enable_auto_blockify=False`` and severely regressing AIVector sort/merge
    kernels.
    """
    with _ALL_BLOCKS_PARALLEL_LOCK:
        previous = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
        try:
            yield
        finally:
            if previous is not None:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qn",
        "stride_kbn",
        "stride_wt",
        "stride_out_0",
        "stride_indices_0",
        "stride_block_table_b",
        "REQ_NUM",
        "TOTAL_T",
        "SINGLE_REQ_EXTRA_CORES",
        "SINGLE_REQ_PREFIX_ROWS",
    ]
)
def lightning_indexer_tnd_pa_stage1_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    wsp_ptr,
    out_ptr,
    indices_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    block_table_ptr,
    stride_qt,
    stride_qn,
    stride_kbn,
    stride_wt,
    stride_out_0: tl.int64,
    stride_indices_0: tl.int64,
    stride_block_table_b,
    REQ_NUM,
    TOTAL_T,
    SINGLE_REQ_EXTRA_CORES,
    SINGLE_REQ_PREFIX_ROWS,
    query_head_num: tl.constexpr,
    head_dim: tl.constexpr,
    MERGE_QUERY_DOT: tl.constexpr,
    Q_TILE: tl.constexpr = 4,
    C_TILE: tl.constexpr = 4,
    K_TILE: tl.constexpr = 128,
    TOPK: tl.constexpr = 2048,
    MB: tl.constexpr = 3,
    OUTPUT_RAW_SCORES: tl.constexpr = False,
    OUTPUT_SORTED_INDICES: tl.constexpr = False,
    GROUPWISE_FP32_REDUCTION: tl.constexpr = False,
    HOST_SPECIALIZE_CAUSAL_SCHEDULE: tl.constexpr = True,
    H_REAL: tl.constexpr = 0,
    IS_PAGED: tl.constexpr = True,
    SPARSE_MODE: tl.constexpr = 3,
    OUT_SPARSE_COUNT: tl.constexpr = 0,
):
    """为多 token query 行计算 QK 分数并输出原始分数、有序 proposal 或短序列降序索引。

    每个 MIX program 负责 ``Q_TILE`` 行。Cube 按 128-key block 计算 QK，两个 AIV
    sub-block 对 head 加权归约、用 ``-inf`` 屏蔽尾块无效位置；当 ``OUTPUT_SORTED_INDICES``
    开启（``max_actual_tokens <= 512``）时，直接在单核内完成降序排序、解包和 ``-1`` 填充写出。
    """

    REAL_H: tl.constexpr = query_head_num if H_REAL == 0 else H_REAL
    EFF_OUT_K: tl.constexpr = TOPK if OUT_SPARSE_COUNT == 0 else OUT_SPARSE_COUNT
    T_TILE: tl.constexpr = Q_TILE if MERGE_QUERY_DOT else 2
    wsp_nstride: tl.constexpr = C_TILE * K_TILE  # 一个局部排序组固定覆盖 512 个 key
    wsp_mstride: tl.constexpr = (
        T_TILE * query_head_num * wsp_nstride
    )  # 两行 QK 的 workspace 跨度
    m_coef: tl.constexpr = (
        Q_TILE // al.sub_vec_num()
    )  # 每个 AIV sub-block 实际负责的 query 行数
    q_step: tl.constexpr = Q_TILE // T_TILE  # 一个 query tile 需要的 Cube 批次数
    N_TILE: tl.constexpr = 16  # 以 16 个 head 为一组做向量加权归约
    n_step: tl.constexpr = query_head_num // N_TILE  # 覆盖全部 query head 的归约次数
    core_nums = tl.num_programs(0)  # 使用实际 launch grid 计算跨轮 query 步长
    core_id = tl.program_id(0)
    b = 0
    t_i = core_id * Q_TILE  # 先按 grid 分配 query tile，再映射到累计 TND request
    pre_len_q = 0
    cur_len_q = tl.load(seq_lens_q_ptr)
    seq_len_q = cur_len_q
    k_start = 0
    cur_len_k = tl.load(seq_lens_k_ptr)
    query_stride = Q_TILE * core_nums
    schedule_end_q = cur_len_q
    if REQ_NUM == 1:
        if HOST_SPECIALIZE_CAUSAL_SCHEDULE:
            if SINGLE_REQ_EXTRA_CORES != 0:
                if core_id < SINGLE_REQ_EXTRA_CORES:
                    t_i = core_id * Q_TILE
                    query_stride = SINGLE_REQ_EXTRA_CORES * Q_TILE
                    schedule_end_q = SINGLE_REQ_PREFIX_ROWS
                else:
                    short_core_id = core_id - SINGLE_REQ_EXTRA_CORES
                    t_i = SINGLE_REQ_PREFIX_ROWS + short_core_id * Q_TILE
                    query_stride = (core_nums - SINGLE_REQ_EXTRA_CORES) * Q_TILE
            # 两段路径使用host预计算参数，删除设备端整除和取模
        else:
            query_tiles = (cur_len_q + Q_TILE - 1) // Q_TILE
            base_tiles = query_tiles // core_nums
            extra_tiles = query_tiles % core_nums
            if extra_tiles != 0:
                if core_id < extra_tiles:
                    t_i = core_id * Q_TILE
                    query_stride = extra_tiles * Q_TILE
                    schedule_end_q = extra_tiles * (base_tiles + 1) * Q_TILE
                else:
                    short_core_id = core_id - extra_tiles
                    prefix_tiles = extra_tiles * (base_tiles + 1)
                    t_i = (prefix_tiles + short_core_id) * Q_TILE
                    query_stride = (core_nums - extra_tiles) * Q_TILE
                    schedule_end_q = query_tiles * Q_TILE
            # 非两段特化路径保留设备端两池调度，覆盖任意 query tile 数
    tmp_buf = tl.zeros([wsp_nstride * 4], dtype=tl.float32)
    sorted_pairs_buf = tl.zeros([2 * wsp_nstride], dtype=tl.float32)
    for i in tl.static_range(MB):
        al.sync_block_set(
            "vector", "cube", i, pipe.PIPE_MTE2, pipe.PIPE_FIX
        )  # 首轮先把每个环形槽标记为 Cube 可写
    db_flag = 0
    if REQ_NUM > 1:
        while t_i >= cur_len_q and b < REQ_NUM - 1:
            q_tail = seq_len_q % Q_TILE
            if q_tail:
                t_i -= (
                    Q_TILE - q_tail
                )  # TND request 尾块不足 Q_TILE 时回退到下一段真实起点
            b += 1
            pre_len_q = cur_len_q
            cur_len_q = tl.load(seq_lens_q_ptr + b)
            seq_len_q = cur_len_q - pre_len_q
            if IS_PAGED:
                cur_len_k = tl.load(seq_lens_k_ptr + b)
            else:
                k_start = tl.load(seq_lens_k_ptr + b - 1)
                cur_len_k = tl.load(seq_lens_k_ptr + b) - k_start
    if t_i >= cur_len_q:
        b = REQ_NUM
    while b < REQ_NUM:
        tile_rows = tl.minimum(Q_TILE, cur_len_q - t_i)
        if SPARSE_MODE == 3:
            act_len_k = cur_len_k - (cur_len_q - t_i) + 1
            tile_max_len_k = act_len_k + tile_rows - 1
        else:
            act_len_k = cur_len_k
            tile_max_len_k = cur_len_k
        k_blk_cnt = (
            (tile_max_len_k + K_TILE - 1) // K_TILE if tile_max_len_k > 0 else 0
        )  # 所有正有效长度行均需真实计算 QK 分数以保证降序排列
        q_start_0 = tl.maximum(0, tl.minimum(t_i, TOTAL_T - T_TILE))
        if REAL_H == query_head_num:
            q_block_0 = tl.load(
                q_ptr
                + q_start_0 * stride_qt
                + (tl.arange(0, T_TILE * query_head_num) * stride_qn)[:, None]
                + tl.arange(0, head_dim)[None, :]
            )
        else:
            q_lanes = tl.arange(0, T_TILE * query_head_num)
            q_r = q_start_0 + q_lanes // query_head_num
            q_h = q_lanes % query_head_num
            q_block_0 = tl.load(
                q_ptr
                + (q_r * stride_qt + q_h * stride_qn)[:, None]
                + tl.arange(0, head_dim)[None, :],
                mask=((q_r < TOTAL_T) & (q_h < REAL_H))[:, None],
                other=0.0,
            )
        if not MERGE_QUERY_DOT:
            q_start_1 = tl.maximum(0, tl.minimum(t_i + T_TILE, TOTAL_T - T_TILE))
            if REAL_H == query_head_num:
                q_block_1 = tl.load(
                    q_ptr
                    + q_start_1 * stride_qt
                    + (tl.arange(0, T_TILE * query_head_num) * stride_qn)[:, None]
                    + tl.arange(0, head_dim)[None, :]
                )
            else:
                q_lanes = tl.arange(0, T_TILE * query_head_num)
                q_r = q_start_1 + q_lanes // query_head_num
                q_h = q_lanes % query_head_num
                q_block_1 = tl.load(
                    q_ptr
                    + (q_r * stride_qt + q_h * stride_qn)[:, None]
                    + tl.arange(0, head_dim)[None, :],
                    mask=((q_r < TOTAL_T) & (q_h < REAL_H))[:, None],
                    other=0.0,
                )

        weight_lanes = tl.arange(0, m_coef * query_head_num)
        weight_rows = t_i + m_coef * al.sub_vec_id() + weight_lanes // query_head_num
        weight_heads = weight_lanes % query_head_num
        weight_offsets = (
            weight_rows * stride_wt + weight_heads
        )  # 按真实行 stride 跳过 token 间 padding
        weight_mask = (
            weight_rows < cur_len_q
            if REAL_H == query_head_num
            else (weight_rows < cur_len_q) & (weight_heads < REAL_H)
        )
        weight_block = tl.load(
            weights_ptr + weight_offsets,
            mask=weight_mask,
            other=0.0,
        ).to(tl.float32)

        q_itr = 0
        for t in tl.static_range(m_coef):
            tile_offset = m_coef * al.sub_vec_id() + t
            if t_i + tile_offset < cur_len_q:
                q_itr += 1
        if k_blk_cnt == 0 and OUTPUT_SORTED_INDICES:
            lanes = tl.arange(0, wsp_nstride)
            neg1 = tl.full([wsp_nstride], -1, tl.int32)
            for q_i in range(0, q_itr):
                if EFF_OUT_K == wsp_nstride:
                    tl.store(
                        indices_ptr
                        + (t_i + m_coef * al.sub_vec_id() + q_i) * stride_indices_0
                        + lanes,
                        neg1,
                    )
                else:
                    tl.store(
                        indices_ptr
                        + (t_i + m_coef * al.sub_vec_id() + q_i) * stride_indices_0
                        + lanes,
                        neg1,
                        mask=lanes < EFF_OUT_K,
                    )
        for k_t in tl.range(0, k_blk_cnt, C_TILE):
            core_offset = (
                q_step * wsp_mstride * (core_nums * (db_flag % MB) + core_id)
            )  # MB 环形槽按 program 隔离
            remain_k_blk_cnt = k_blk_cnt - k_t
            k_itr = C_TILE if remain_k_blk_cnt >= C_TILE else remain_k_blk_cnt
            al.sync_block_wait(
                "vector", "cube", (db_flag % MB), pipe.PIPE_MTE2, pipe.PIPE_FIX
            )  # Cube 重用槽前等待 AIV 消费完成
            for k_i in range(k_itr):
                if IS_PAGED:
                    actual_k_block_i = tl.load(
                        block_table_ptr + b * stride_block_table_b + k_t + k_i
                    )  # 通过 block table 做分页间接寻址
                    k_block_ptr = tl.make_block_ptr(
                        base=k_ptr + actual_k_block_i * stride_kbn,
                        shape=(K_TILE, head_dim),
                        strides=(head_dim, 1),
                        offsets=(0, 0),
                        block_shape=(K_TILE, head_dim),
                        order=(1, 0),
                    )
                    k_block = tl.load(k_block_ptr)
                else:
                    k_off = (k_t + k_i) * K_TILE
                    k_rem = cur_len_k - k_off
                    k_block_ptr = tl.make_block_ptr(
                        base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                        shape=(k_rem, head_dim),
                        strides=(head_dim, 1),
                        offsets=(0, 0),
                        block_shape=(K_TILE, head_dim),
                        order=(1, 0),
                    )
                    k_block = tl.load(
                        k_block_ptr, boundary_check=(0,), padding_option="zero"
                    )
                qk_block = tl.dot(q_block_0, tl.trans(k_block))
                qk_block_0 = libdevice.relu(qk_block)
                tl.store(
                    wsp_ptr
                    + core_offset
                    + k_i * K_TILE
                    + (tl.arange(0, T_TILE * query_head_num) * wsp_nstride)[:, None]
                    + tl.arange(0, K_TILE)[None, :],
                    qk_block_0,
                )

                if not MERGE_QUERY_DOT:
                    qk_block = tl.dot(q_block_1, tl.trans(k_block))
                    qk_block_1 = libdevice.relu(qk_block)
                    tl.store(
                        wsp_ptr
                        + core_offset
                        + k_i * K_TILE
                        + wsp_mstride
                        + (tl.arange(0, T_TILE * query_head_num) * wsp_nstride)[:, None]
                        + tl.arange(0, K_TILE)[None, :],
                        qk_block_1,
                    )

            al.sync_block_set(
                "cube", "vector", (db_flag % MB), pipe.PIPE_FIX, pipe.PIPE_MTE2
            )  # 发布本槽 QK 数据给 AIV
            in_offset = core_offset + tl.arange(0, N_TILE * wsp_nstride)
            if OUTPUT_RAW_SCORES:
                out_offsets = (
                    t_i * stride_out_0 + k_t * K_TILE + tl.arange(0, wsp_nstride)
                )
            elif not OUTPUT_SORTED_INDICES:
                out_offsets = (
                    t_i * stride_out_0
                    + 2 * k_t * K_TILE
                    + tl.arange(0, 2 * wsp_nstride)
                )
            al.sync_block_wait(
                "cube", "vector", (db_flag % MB), pipe.PIPE_FIX, pipe.PIPE_MTE2
            )  # AIV 读取前等待 Cube 写完
            if MERGE_QUERY_DOT:
                q_shift = t_i - q_start_0
            else:
                q_shift = tl.where(
                    al.sub_vec_id() == 0, t_i - q_start_0, t_i + T_TILE - q_start_1
                )
            head_base = (m_coef * al.sub_vec_id() + q_shift) * query_head_num
            for q_i in range(0, q_itr):
                row_offset = m_coef * al.sub_vec_id() + q_i
                row_act_len_k = (
                    act_len_k + row_offset if SPARSE_MODE == 3 else cur_len_k
                )
                qk_slice = tl.load(
                    wsp_ptr
                    + in_offset
                    + (head_base + (q_i * n_step + 0) * N_TILE) * wsp_nstride
                )
                weight = al.extract_slice(
                    weight_block, ((q_i * n_step + 0) * N_TILE,), (N_TILE,), (1,)
                )[:, None]
                qk_contribution = tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight
                if GROUPWISE_FP32_REDUCTION:
                    tmp_reduce_res_block = tl.sum(qk_contribution, 0)
                else:
                    qk_scale = qk_contribution

                if n_step >= 2:
                    qk_slice = tl.load(
                        wsp_ptr
                        + in_offset
                        + (head_base + (q_i * n_step + 1) * N_TILE) * wsp_nstride
                    )
                    weight = al.extract_slice(
                        weight_block, ((q_i * n_step + 1) * N_TILE,), (N_TILE,), (1,)
                    )[:, None]
                    qk_contribution = (
                        tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight
                    )
                    if GROUPWISE_FP32_REDUCTION:
                        tmp_reduce_res_block += tl.sum(qk_contribution, 0)
                    else:
                        qk_scale += qk_contribution

                if n_step >= 3:
                    qk_slice = tl.load(
                        wsp_ptr
                        + in_offset
                        + (head_base + (q_i * n_step + 2) * N_TILE) * wsp_nstride
                    )
                    weight = al.extract_slice(
                        weight_block, ((q_i * n_step + 2) * N_TILE,), (N_TILE,), (1,)
                    )[:, None]
                    qk_contribution = (
                        tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight
                    )
                    if GROUPWISE_FP32_REDUCTION:
                        tmp_reduce_res_block += tl.sum(qk_contribution, 0)
                    else:
                        qk_scale += qk_contribution

                if n_step >= 4:
                    qk_slice = tl.load(
                        wsp_ptr
                        + in_offset
                        + (head_base + (q_i * n_step + 3) * N_TILE) * wsp_nstride
                    )
                    weight = al.extract_slice(
                        weight_block, ((q_i * n_step + 3) * N_TILE,), (N_TILE,), (1,)
                    )[:, None]
                    qk_contribution = (
                        tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight
                    )
                    if GROUPWISE_FP32_REDUCTION:
                        tmp_reduce_res_block += tl.sum(qk_contribution, 0)
                    else:
                        qk_scale += qk_contribution

                if not GROUPWISE_FP32_REDUCTION:
                    tmp_reduce_res_block = tl.sum(qk_scale, 0)
                if (k_t + C_TILE) * K_TILE > row_act_len_k:
                    tmp_reduce_res_block = tl.where(
                        k_t * K_TILE + tl.arange(0, wsp_nstride) < row_act_len_k,
                        tmp_reduce_res_block,
                        float("-inf"),
                    )  # 任意越过当前行有效长度的 lane 均以 -inf 屏蔽
                if OUTPUT_SORTED_INDICES:
                    sorted_pairs_buf = tle.dsa.ascend.raw(
                        "sort_1d_pack",
                        tl.reshape(tmp_reduce_res_block, (wsp_nstride,)),
                        tmp_buf,
                        True,
                        wsp_nstride,
                        0,
                        SORT_IMPL_BASE,
                        out=sorted_pairs_buf,
                    )
                    final_values = tl.zeros([wsp_nstride], dtype=tl.float32)
                    final_indices = tl.zeros([wsp_nstride], dtype=tl.int32)
                    final_values, final_indices = tle.dsa.ascend.raw(
                        "unpack_sort",
                        sorted_pairs_buf,
                        wsp_nstride,
                        out=[final_values, final_indices],
                    )
                    lanes = tl.arange(0, wsp_nstride)
                    out_vals = tl.where(lanes < row_act_len_k, final_indices, -1)
                    if EFF_OUT_K == wsp_nstride:
                        tl.store(
                            indices_ptr + (t_i + row_offset) * stride_indices_0 + lanes,
                            out_vals,
                        )
                    else:
                        tl.store(
                            indices_ptr + (t_i + row_offset) * stride_indices_0 + lanes,
                            out_vals,
                            mask=lanes < EFF_OUT_K,
                        )
                elif OUTPUT_RAW_SCORES:
                    tl.store(
                        out_ptr + out_offsets + row_offset * stride_out_0,
                        tmp_reduce_res_block,
                    )
                else:
                    sorted_pairs_buf = tle.dsa.ascend.raw(
                        "sort_1d_pack",
                        tl.reshape(tmp_reduce_res_block, (wsp_nstride,)),
                        tmp_buf,
                        True,
                        wsp_nstride,
                        k_t * K_TILE,  # proposal index 必须包含当前 512-key 分组偏移
                        SORT_IMPL_BASE,
                        out=sorted_pairs_buf,
                    )
                    tl.store(
                        out_ptr + out_offsets + row_offset * stride_out_0,
                        sorted_pairs_buf,
                    )

            al.sync_block_set(
                "vector", "cube", (db_flag % MB), pipe.PIPE_MTE2, pipe.PIPE_FIX
            )  # AIV 完成后归还环形槽
            db_flag += 1
        t_i += query_stride  # 单请求负载均衡路径按各自 core pool 的 stride 领取下一块
        if REQ_NUM > 1:
            while t_i >= cur_len_q and b < REQ_NUM - 1:
                q_tail = seq_len_q % Q_TILE
                if q_tail:
                    t_i -= Q_TILE - q_tail  # 跨 request 时消除上一段尾块造成的累计空洞
                b += 1
                pre_len_q = cur_len_q
                cur_len_q = tl.load(seq_lens_q_ptr + b)
                seq_len_q = cur_len_q - pre_len_q
                if IS_PAGED:
                    cur_len_k = tl.load(seq_lens_k_ptr + b)
                else:
                    k_start = tl.load(seq_lens_k_ptr + b - 1)
                    cur_len_k = tl.load(seq_lens_k_ptr + b) - k_start
        if (REQ_NUM == 1 and t_i >= schedule_end_q) or t_i >= cur_len_q:
            b = REQ_NUM
    for i in tl.static_range(MB):
        al.sync_block_wait(
            "vector", "cube", i, pipe.PIPE_MTE2, pipe.PIPE_FIX
        )  # 退出前等待所有 AIV consumer 归还槽位


@triton.jit(
    do_not_specialize=[
        "stride_score_row",
        "stride_proposal_row",
        "stride_output_row",
        "REQ_NUM",
    ]
)
def lightning_indexer_tnd_pa_prefill_sort_4096_top512_kernel(
    score_ptr,
    proposal_ptr,
    output_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    stride_score_row: tl.int64,
    stride_proposal_row: tl.int64,
    stride_output_row: tl.int64,
    REQ_NUM,
    OUTPUT_INDICES: tl.constexpr,
    TOPK: tl.constexpr = 512,
    OUT_SPARSE_COUNT: tl.constexpr = 0,
):
    """将 GM 中的 4096-score segment 按分数降序裁剪为 Top512 proposal 或最终索引。"""

    EFF_OUT_K: tl.constexpr = TOPK if OUT_SPARSE_COUNT == 0 else OUT_SPARSE_COUNT
    SEGMENT_KEYS: tl.constexpr = 4096
    PAIR_WORDS: tl.constexpr = 2 * TOPK
    tl.static_assert(TOPK == 512)

    t_i = tl.program_id(0)
    proposal_group_id = tl.program_id(1)
    b = 0
    cur_len_q = tl.load(seq_lens_q_ptr)
    if REQ_NUM > 1:
        while b < REQ_NUM - 1 and t_i >= cur_len_q:
            b += 1
            cur_len_q = tl.load(seq_lens_q_ptr + b)
    cur_len_k = tl.load(seq_lens_k_ptr + b)
    act_len_k = cur_len_k - (cur_len_q - t_i) + 1
    segment_begin = proposal_group_id * SEGMENT_KEYS

    sorted_pairs = tl.zeros([PAIR_WORDS], dtype=tl.float32)
    final_values = tl.zeros([TOPK], dtype=tl.float32)
    final_indices = tl.zeros([TOPK], dtype=tl.int32)
    lanes = tl.arange(0, TOPK)
    if act_len_k <= 0:
        if OUTPUT_INDICES:
            if EFF_OUT_K == TOPK:
                tl.store(
                    output_ptr + t_i * stride_output_row + lanes,
                    tl.full([TOPK], -1, tl.int32),
                )
            else:
                tl.store(
                    output_ptr + t_i * stride_output_row + lanes,
                    tl.full([TOPK], -1, tl.int32),
                    mask=lanes < EFF_OUT_K,
                )
    elif segment_begin < act_len_k:
        rem = act_len_k - segment_begin
        if rem <= 512:
            offsets_512 = segment_begin + lanes
            scores_512 = tl.load(
                score_ptr + t_i * stride_score_row + offsets_512,
                mask=offsets_512 < act_len_k,
                other=float("-inf"),
            )
            tmp_512 = tl.zeros([4 * 512], dtype=tl.float32)
            sorted_pairs = tle.dsa.ascend.raw(
                "sort_1d_pack",
                scores_512,
                tmp_512,
                True,
                TOPK,
                segment_begin,
                SORT_IMPL_BASE,
                out=sorted_pairs,
            )
        elif rem <= 1024:
            offsets_1024 = segment_begin + tl.arange(0, 1024)
            scores_1024 = tl.load(
                score_ptr + t_i * stride_score_row + offsets_1024,
                mask=offsets_1024 < act_len_k,
                other=float("-inf"),
            )
            tmp_1024 = tl.zeros([4 * 1024], dtype=tl.float32)
            sorted_pairs = tle.dsa.ascend.raw(
                "sort_1d_pack",
                scores_1024,
                tmp_1024,
                True,
                TOPK,
                segment_begin,
                SORT_IMPL_BASE,
                out=sorted_pairs,
            )
        elif rem <= 2048:
            offsets_2048 = segment_begin + tl.arange(0, 2048)
            scores_2048 = tl.load(
                score_ptr + t_i * stride_score_row + offsets_2048,
                mask=offsets_2048 < act_len_k,
                other=float("-inf"),
            )
            tmp_2048 = tl.zeros([4 * 2048], dtype=tl.float32)
            sorted_pairs = tle.dsa.ascend.raw(
                "sort_1d_pack",
                scores_2048,
                tmp_2048,
                True,
                TOPK,
                segment_begin,
                SORT_IMPL_BASE,
                out=sorted_pairs,
            )
        else:
            offsets_4096 = segment_begin + tl.arange(0, SEGMENT_KEYS)
            scores_4096 = tl.load(
                score_ptr + t_i * stride_score_row + offsets_4096,
                mask=offsets_4096 < act_len_k,
                other=float("-inf"),
            )
            tmp_4096 = tl.zeros([3 * 4 * TOPK * 2], dtype=tl.float32)
            sorted_pairs = tle.dsa.ascend.raw(
                "sort_1d_pack",
                scores_4096,
                tmp_4096,
                True,
                TOPK,
                segment_begin,
                SORT_IMPL_S4096_K129_512,
                out=sorted_pairs,
            )
        if OUTPUT_INDICES:
            final_values, final_indices = tle.dsa.ascend.raw(
                "unpack_sort",
                sorted_pairs,
                TOPK,
                out=[final_values, final_indices],
            )
            out_vals = tl.where(lanes < act_len_k, final_indices, -1)
            if EFF_OUT_K == TOPK:
                tl.store(output_ptr + t_i * stride_output_row + lanes, out_vals)
            else:
                tl.store(
                    output_ptr + t_i * stride_output_row + lanes,
                    out_vals,
                    mask=lanes < EFF_OUT_K,
                )
        else:
            tl.store(
                proposal_ptr
                + t_i * stride_proposal_row
                + proposal_group_id * PAIR_WORDS
                + tl.arange(0, PAIR_WORDS),
                sorted_pairs,
            )


@triton.jit(
    do_not_specialize=[
        "stride_score_row",
        "stride_proposal_row",
        "stride_output_row",
        "REQ_NUM",
        "SINGLE_REQ_QUERY_ROWS",
        "SINGLE_REQ_KEY_TOKENS",
    ]
)
def lightning_indexer_tnd_pa_prefill_sort_merge_8192_top512_kernel(
    score_ptr,
    proposal_ptr,
    output_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    stride_score_row: tl.int64,
    stride_proposal_row: tl.int64,
    stride_output_row: tl.int64,
    REQ_NUM,
    SINGLE_REQ_QUERY_ROWS,
    SINGLE_REQ_KEY_TOKENS,
    OUTPUT_INDICES: tl.constexpr = True,
    HOST_SPECIALIZE_SINGLE_REQ_LENGTHS: tl.constexpr = False,
    TOPK: tl.constexpr = 512,
    OUT_SPARSE_COUNT: tl.constexpr = 0,
):
    """用公共 base sort 一次处理 8192 score 段，输出全局降序 Top512 或中间 proposal。"""

    EFF_OUT_K: tl.constexpr = TOPK if OUT_SPARSE_COUNT == 0 else OUT_SPARSE_COUNT
    TOTAL_KEYS: tl.constexpr = 8192
    PAIR_WORDS: tl.constexpr = 2 * TOPK
    SORT_TMP_WORDS: tl.constexpr = 4 * TOTAL_KEYS
    tl.static_assert(TOPK == 512)

    t_i = tl.program_id(0)
    proposal_group_id = tl.program_id(1)
    b = 0
    if HOST_SPECIALIZE_SINGLE_REQ_LENGTHS:
        cur_len_q = SINGLE_REQ_QUERY_ROWS
        cur_len_k = SINGLE_REQ_KEY_TOKENS
    else:
        cur_len_q = tl.load(seq_lens_q_ptr)
        if REQ_NUM > 1:
            while b < REQ_NUM - 1 and t_i >= cur_len_q:
                b += 1
                cur_len_q = tl.load(seq_lens_q_ptr + b)
        cur_len_k = tl.load(seq_lens_k_ptr + b)
    act_len_k = cur_len_k - (cur_len_q - t_i) + 1
    segment_begin = proposal_group_id * TOTAL_KEYS

    output_lanes = tl.arange(0, TOPK)
    if act_len_k <= 0:
        if OUTPUT_INDICES:
            if EFF_OUT_K == TOPK:
                tl.store(
                    output_ptr + t_i * stride_output_row + output_lanes,
                    tl.full([TOPK], -1, tl.int32),
                )
            else:
                tl.store(
                    output_ptr + t_i * stride_output_row + output_lanes,
                    tl.full([TOPK], -1, tl.int32),
                    mask=output_lanes < EFF_OUT_K,
                )
    elif segment_begin < act_len_k:
        rem = act_len_k - segment_begin
        top_pairs = tl.zeros([PAIR_WORDS], dtype=tl.float32)
        if rem <= TOPK:
            short_tmp = tl.zeros([4 * TOPK], dtype=tl.float32)
            offsets_512 = segment_begin + output_lanes
            short_scores = tl.load(
                score_ptr + t_i * stride_score_row + offsets_512,
                mask=offsets_512 < act_len_k,
                other=float("-inf"),
            )
            top_pairs = tle.dsa.ascend.raw(
                "sort_1d_pack",
                short_scores,
                short_tmp,
                True,
                TOPK,
                segment_begin,
                SORT_IMPL_BASE,
                out=top_pairs,
            )
        else:
            sort_tmp = tl.zeros([SORT_TMP_WORDS], dtype=tl.float32)
            score_lanes = segment_begin + tl.arange(0, TOTAL_KEYS)
            scores = tl.load(
                score_ptr + t_i * stride_score_row + score_lanes,
                mask=score_lanes < act_len_k,
                other=float("-inf"),
            )
            top_pairs = tle.dsa.ascend.raw(
                "sort_1d_pack",
                scores,
                sort_tmp,
                True,
                TOPK,
                segment_begin,
                SORT_IMPL_BASE,
                out=top_pairs,
            )
        if OUTPUT_INDICES:
            final_values = tl.zeros([TOPK], dtype=tl.float32)
            final_indices = tl.zeros([TOPK], dtype=tl.int32)
            final_values, final_indices = tle.dsa.ascend.raw(
                "unpack_sort",
                top_pairs,
                TOPK,
                out=[final_values, final_indices],
            )
            out_vals = tl.where(output_lanes < act_len_k, final_indices, -1)
            if EFF_OUT_K == TOPK:
                tl.store(output_ptr + t_i * stride_output_row + output_lanes, out_vals)
            else:
                tl.store(
                    output_ptr + t_i * stride_output_row + output_lanes,
                    out_vals,
                    mask=output_lanes < EFF_OUT_K,
                )
        else:
            tl.store(
                proposal_ptr
                + t_i * stride_proposal_row
                + proposal_group_id * PAIR_WORDS
                + tl.arange(0, PAIR_WORDS),
                top_pairs,
            )


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qn",
        "stride_kbn",
        "stride_wt",
        "stride_out_0",
        "stride_block_table_b",
        "ACT_LEN_K",
        "K_BLK_CNT",
    ]
)
def lightning_indexer_tnd_pa_decode_stage1_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    wsp_ptr,
    out_ptr,
    indices_ptr,
    block_table_ptr,
    stride_qt,
    stride_qn,
    stride_kbn,
    stride_wt,
    stride_out_0: tl.int64,
    stride_block_table_b,
    ACT_LEN_K,
    K_BLK_CNT,
    query_head_num: tl.constexpr,
    head_dim: tl.constexpr,
    C_TILE: tl.constexpr = 4,
    K_TILE: tl.constexpr = 128,
    TOPK: tl.constexpr = 2048,
    OUTPUT_INDICES: tl.constexpr = False,
    OUT_SPARSE_COUNT: tl.constexpr = 0,
):
    """为单个 decode token 的每个 512-key 分组构造紧凑降序 proposal（单组时直接输出索引）。"""
    EFF_OUT_K: tl.constexpr = TOPK if OUT_SPARSE_COUNT == 0 else OUT_SPARSE_COUNT
    Q_TILE: tl.constexpr = 4  # 保持已验证的 MIX 静态布局，实际只归约 token 0
    N_TILE: tl.constexpr = 16  # 每次向量归约 16 个 query head
    wsp_nstride: tl.constexpr = (
        C_TILE * K_TILE
    )  # 每个 program 覆盖一个 512-key proposal 组
    wsp_mstride: tl.constexpr = query_head_num * wsp_nstride
    m_coef: tl.constexpr = Q_TILE // al.sub_vec_num()
    n_step: tl.constexpr = query_head_num // N_TILE

    core_id = tl.program_id(0)
    k_t = core_id * C_TILE  # 一个 program 独占一个 K group，补足单 token 下的并行度
    tmp_buf = tl.zeros([wsp_nstride * 4], dtype=tl.float32)
    sorted_pairs_buf = tl.zeros([2 * wsp_nstride], dtype=tl.float32)

    al.sync_block_set(
        "vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX
    )  # 首次 Cube 写 workspace 前声明槽可用
    q_rows = tl.arange(0, query_head_num)
    q_block_0 = tl.load(
        q_ptr + (q_rows * stride_qn)[:, None] + tl.arange(0, head_dim)[None, :]
    )

    weight_lanes = tl.arange(0, m_coef * query_head_num)
    weight_rows = m_coef * al.sub_vec_id() + weight_lanes // query_head_num
    weight_offsets = (
        weight_rows * stride_wt + weight_lanes % query_head_num
    )  # 使用真实 stride，不能假设 token 行紧密连续
    weight_block = tl.load(
        weights_ptr + weight_offsets,
        mask=weight_rows < 1,
        other=0.0,
    ).to(tl.float32)

    core_offset = wsp_mstride * core_id
    remain_k_blk_cnt = K_BLK_CNT - k_t
    k_itr = C_TILE if remain_k_blk_cnt >= C_TILE else tl.maximum(0, remain_k_blk_cnt)
    al.sync_block_wait(
        "vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX
    )  # Cube 覆盖 workspace 前等待槽位可写
    for k_i in range(k_itr):
        actual_k_block_i = tl.load(
            block_table_ptr + k_t + k_i
        )  # 指针已定位到 active request 的 block-table 行
        k_block_ptr = tl.make_block_ptr(
            base=k_ptr + actual_k_block_i * stride_kbn,
            shape=(K_TILE, head_dim),
            strides=(head_dim, 1),
            offsets=(0, 0),
            block_shape=(K_TILE, head_dim),
            order=(1, 0),
        )
        k_block = tl.load(k_block_ptr)
        qk_block_0 = libdevice.relu(tl.dot(q_block_0, tl.trans(k_block)))
        tl.store(
            wsp_ptr
            + core_offset
            + k_i * K_TILE
            + (tl.arange(0, query_head_num) * wsp_nstride)[:, None]
            + tl.arange(0, K_TILE)[None, :],
            qk_block_0,
        )

    al.sync_block_set(
        "cube", "vector", 0, pipe.PIPE_FIX, pipe.PIPE_MTE2
    )  # 发布完整 512-key QK tile
    in_offset = core_offset + tl.arange(0, N_TILE * wsp_nstride)
    out_offsets = 2 * k_t * K_TILE + tl.arange(0, 2 * wsp_nstride)
    al.sync_block_wait(
        "cube", "vector", 0, pipe.PIPE_FIX, pipe.PIPE_MTE2
    )  # AIV 归约前等待完整 QK tile 发布

    q_itr = 0
    for t in tl.static_range(m_coef):
        tile_offset = m_coef * al.sub_vec_id() + t
        if tile_offset < 1:
            q_itr += 1
    for q_i in range(0, q_itr):
        qk_slice = tl.load(wsp_ptr + in_offset)
        weight = al.extract_slice(weight_block, (0,), (N_TILE,), (1,))[:, None]
        qk_scale = tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight

        if n_step >= 2:
            qk_slice = tl.load(wsp_ptr + in_offset + N_TILE * wsp_nstride)
            weight = al.extract_slice(weight_block, (N_TILE,), (N_TILE,), (1,))[:, None]
            qk_scale += tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight

        if n_step >= 3:
            qk_slice = tl.load(wsp_ptr + in_offset + 2 * N_TILE * wsp_nstride)
            weight = al.extract_slice(weight_block, (2 * N_TILE,), (N_TILE,), (1,))[
                :, None
            ]
            qk_scale += tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight

        if n_step >= 4:
            qk_slice = tl.load(wsp_ptr + in_offset + 3 * N_TILE * wsp_nstride)
            weight = al.extract_slice(weight_block, (3 * N_TILE,), (N_TILE,), (1,))[
                :, None
            ]
            qk_scale += tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight

        scores = tl.sum(qk_scale, 0)
        if k_t + C_TILE >= K_BLK_CNT:
            scores = tl.where(
                k_t * K_TILE + tl.arange(0, wsp_nstride) < ACT_LEN_K,
                scores,
                float("-inf"),
            )  # decode 尾组无效 lane 必须以 -inf 退出 TopK 竞争
        sorted_pairs_buf = tle.dsa.ascend.raw(
            "sort_1d_pack",
            tl.reshape(scores, (wsp_nstride,)),
            tmp_buf,
            True,
            wsp_nstride,
            k_t * K_TILE,  # 公共 sort 在设备侧生成带全局偏移的 index
            SORT_IMPL_BASE,
            out=sorted_pairs_buf,
        )
        if OUTPUT_INDICES:
            final_values = tl.zeros([wsp_nstride], dtype=tl.float32)
            final_indices = tl.zeros([wsp_nstride], dtype=tl.int32)
            final_values, final_indices = tle.dsa.ascend.raw(
                "unpack_sort",
                sorted_pairs_buf,
                wsp_nstride,
                out=[final_values, final_indices],
            )
            lanes = tl.arange(0, wsp_nstride)
            out_vals = tl.where(lanes < ACT_LEN_K, final_indices, -1)
            if EFF_OUT_K == wsp_nstride:
                tl.store(indices_ptr + lanes, out_vals)
            else:
                tl.store(indices_ptr + lanes, out_vals, mask=lanes < EFF_OUT_K)
        else:
            tl.store(out_ptr + out_offsets, sorted_pairs_buf)

    al.sync_block_set(
        "vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX
    )  # 显式闭合 MIX 同步边
    al.sync_block_wait(
        "vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX
    )  # 等待最终 proposal 写出完成


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qn",
        "stride_kbn",
        "stride_wt",
        "stride_score_row",
        "stride_block_table_b",
        "REQ_NUM",
    ]
)
def lightning_indexer_tnd_pa_key_parallel_scores_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    wsp_ptr,
    scores_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    block_table_ptr,
    stride_qt,
    stride_qn,
    stride_kbn,
    stride_wt,
    stride_score_row: tl.int64,
    stride_block_table_b,
    REQ_NUM,
    GROUPS: tl.constexpr,
    query_head_num: tl.constexpr,
    head_dim: tl.constexpr,
    K_TILE: tl.constexpr = 128,
    C_TILE: tl.constexpr = 4,
    TOPK: tl.constexpr = 512,
    H_REAL: tl.constexpr = 0,
    IS_PAGED: tl.constexpr = True,
    SPARSE_MODE: tl.constexpr = 3,
    SPLIT_AIV: tl.constexpr = False,
):
    """Compute one row and one key group per MIX program (optional dual-AIV 50/50 split)."""
    REAL_H: tl.constexpr = query_head_num if H_REAL == 0 else H_REAL
    Q_TILE: tl.constexpr = 4
    N_TILE: tl.constexpr = 16
    wsp_nstride: tl.constexpr = K_TILE * C_TILE
    HALF_C: tl.constexpr = C_TILE // 2
    VEC_SPAN: tl.constexpr = wsp_nstride // 2 if SPLIT_AIV else wsp_nstride
    HALF_MSTRIDE: tl.constexpr = query_head_num * VEC_SPAN
    wsp_mstride: tl.constexpr = query_head_num * wsp_nstride
    n_step: tl.constexpr = query_head_num // N_TILE
    m_coef: tl.constexpr = Q_TILE // al.sub_vec_num()
    task = tl.program_id(0)
    row = task // GROUPS
    k_t = (task % GROUPS) * C_TILE
    req = 0
    end = tl.load(seq_lens_q_ptr)
    if REQ_NUM > 1:
        while req < REQ_NUM - 1 and row >= end:
            req += 1
            end = tl.load(seq_lens_q_ptr + req)
    if IS_PAGED:
        k_start = 0
        key_len = tl.load(seq_lens_k_ptr + req)
    else:
        k_end = tl.load(seq_lens_k_ptr + req)
        k_start = tl.load(seq_lens_k_ptr + req - 1) if req > 0 else 0
        key_len = k_end - k_start
    valid = (key_len - (end - row) + 1) if SPARSE_MODE == 3 else key_len
    k_blk_cnt = tl.cdiv(tl.maximum(valid, 0), K_TILE)
    if valid > 0 and k_t < k_blk_cnt:
        al.sync_block_set("vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX)
        q_lanes = tl.arange(0, query_head_num)
        if REAL_H == query_head_num:
            q = tl.load(
                q_ptr
                + row * stride_qt
                + (q_lanes * stride_qn)[:, None]
                + tl.arange(0, head_dim)[None, :]
            )
        else:
            q = tl.load(
                q_ptr
                + row * stride_qt
                + (q_lanes * stride_qn)[:, None]
                + tl.arange(0, head_dim)[None, :],
                mask=(q_lanes < REAL_H)[:, None],
                other=0.0,
            )
        if SPLIT_AIV:
            w_lanes = tl.arange(0, query_head_num)
            if REAL_H == query_head_num:
                w = tl.load(weights_ptr + row * stride_wt + w_lanes).to(tl.float32)
            else:
                w = tl.load(
                    weights_ptr + row * stride_wt + w_lanes,
                    mask=w_lanes < REAL_H,
                    other=0.0,
                ).to(tl.float32)
        else:
            weight_lanes = tl.arange(0, m_coef * query_head_num)
            weight_rows = m_coef * al.sub_vec_id() + weight_lanes // query_head_num
            weight_heads = weight_lanes % query_head_num
            w_mask = (
                weight_rows < 1
                if REAL_H == query_head_num
                else (weight_rows < 1) & (weight_heads < REAL_H)
            )
            w = tl.load(
                weights_ptr + (row + weight_rows) * stride_wt + weight_heads,
                mask=w_mask,
                other=0.0,
            ).to(tl.float32)
        core_offset = task * wsp_mstride
        remain = k_blk_cnt - k_t
        k_itr = C_TILE if remain >= C_TILE else remain
        al.sync_block_wait("vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX)
        for k_i in range(k_itr):
            if IS_PAGED:
                block = tl.load(
                    block_table_ptr + req * stride_block_table_b + k_t + k_i
                )
                k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + block * stride_kbn,
                    shape=(K_TILE, head_dim),
                    strides=(head_dim, 1),
                    offsets=(0, 0),
                    block_shape=(K_TILE, head_dim),
                    order=(1, 0),
                )
                k = tl.load(k_block_ptr)
            else:
                k_off = (k_t + k_i) * K_TILE
                k_rem = key_len - k_off
                k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                    shape=(k_rem, head_dim),
                    strides=(head_dim, 1),
                    offsets=(0, 0),
                    block_shape=(K_TILE, head_dim),
                    order=(1, 0),
                )
                k = tl.load(k_block_ptr, boundary_check=(0,), padding_option="zero")
            qk = libdevice.relu(tl.dot(q, tl.trans(k)))
            if SPLIT_AIV:
                half_id = k_i // HALF_C
                local_ki = k_i % HALF_C
                tl.store(
                    wsp_ptr
                    + core_offset
                    + half_id * HALF_MSTRIDE
                    + local_ki * K_TILE
                    + (tl.arange(0, query_head_num) * VEC_SPAN)[:, None]
                    + tl.arange(0, K_TILE)[None, :],
                    qk,
                )
            else:
                tl.store(
                    wsp_ptr
                    + core_offset
                    + k_i * K_TILE
                    + (tl.arange(0, query_head_num) * wsp_nstride)[:, None]
                    + tl.arange(0, K_TILE)[None, :],
                    qk,
                )
        al.sync_block_set("cube", "vector", 0, pipe.PIPE_FIX, pipe.PIPE_MTE2)
        al.sync_block_wait("cube", "vector", 0, pipe.PIPE_FIX, pipe.PIPE_MTE2)
        if SPLIT_AIV:
            sub_id = al.sub_vec_id()
            if k_itr > sub_id * HALF_C:
                in_offset = (
                    core_offset
                    + sub_id * HALF_MSTRIDE
                    + tl.arange(0, N_TILE * VEC_SPAN)
                )
                qk_slice = tl.load(wsp_ptr + in_offset)
                weight = al.extract_slice(w, (0,), (N_TILE,), (1,))[:, None]
                qk_scale = tl.reshape(qk_slice, (N_TILE, VEC_SPAN)) * weight
                if n_step >= 2:
                    qk_slice = tl.load(wsp_ptr + in_offset + N_TILE * VEC_SPAN)
                    weight = al.extract_slice(w, (N_TILE,), (N_TILE,), (1,))[:, None]
                    qk_scale += tl.reshape(qk_slice, (N_TILE, VEC_SPAN)) * weight
                if n_step >= 3:
                    qk_slice = tl.load(wsp_ptr + in_offset + 2 * N_TILE * VEC_SPAN)
                    weight = al.extract_slice(w, (2 * N_TILE,), (N_TILE,), (1,))[
                        :, None
                    ]
                    qk_scale += tl.reshape(qk_slice, (N_TILE, VEC_SPAN)) * weight
                if n_step >= 4:
                    qk_slice = tl.load(wsp_ptr + in_offset + 3 * N_TILE * VEC_SPAN)
                    weight = al.extract_slice(w, (3 * N_TILE,), (N_TILE,), (1,))[
                        :, None
                    ]
                    qk_scale += tl.reshape(qk_slice, (N_TILE, VEC_SPAN)) * weight
                lanes = (k_t + sub_id * HALF_C) * K_TILE + tl.arange(0, VEC_SPAN)
                scores = tl.where(lanes < valid, tl.sum(qk_scale, 0), float("-inf"))
                tl.store(scores_ptr + row * stride_score_row + lanes, scores)
        else:
            if al.sub_vec_id() == 0:
                in_offset = core_offset + tl.arange(0, N_TILE * wsp_nstride)
                qk_slice = tl.load(wsp_ptr + in_offset)
                weight = al.extract_slice(w, (0,), (N_TILE,), (1,))[:, None]
                qk_scale = tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight
                if n_step >= 2:
                    qk_slice = tl.load(wsp_ptr + in_offset + N_TILE * wsp_nstride)
                    weight = al.extract_slice(w, (N_TILE,), (N_TILE,), (1,))[:, None]
                    qk_scale += tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight
                if n_step >= 3:
                    qk_slice = tl.load(wsp_ptr + in_offset + 2 * N_TILE * wsp_nstride)
                    weight = al.extract_slice(w, (2 * N_TILE,), (N_TILE,), (1,))[
                        :, None
                    ]
                    qk_scale += tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight
                if n_step >= 4:
                    qk_slice = tl.load(wsp_ptr + in_offset + 3 * N_TILE * wsp_nstride)
                    weight = al.extract_slice(w, (3 * N_TILE,), (N_TILE,), (1,))[
                        :, None
                    ]
                    qk_scale += tl.reshape(qk_slice, (N_TILE, wsp_nstride)) * weight
                lanes = k_t * K_TILE + tl.arange(0, wsp_nstride)
                scores = tl.where(lanes < valid, tl.sum(qk_scale, 0), float("-inf"))
                tl.store(scores_ptr + row * stride_score_row + lanes, scores)
        al.sync_block_set("vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX)
        al.sync_block_wait("vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX)


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qn",
        "stride_kbn",
        "stride_wt",
        "stride_score_row",
        "stride_block_table_b",
        "REQ_NUM",
        "TOTAL_T",
    ]
)
def lightning_indexer_tnd_pa_query_key_parallel_scores_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    wsp_ptr,
    scores_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    block_table_ptr,
    stride_qt,
    stride_qn,
    stride_kbn,
    stride_wt,
    stride_score_row: tl.int64,
    stride_block_table_b,
    REQ_NUM,
    TOTAL_T,
    GROUPS: tl.constexpr,
    query_head_num: tl.constexpr,
    head_dim: tl.constexpr,
    K_TILE: tl.constexpr = 128,
    C_TILE: tl.constexpr = 4,
    TOPK: tl.constexpr = 512,
    Q_TILE: tl.constexpr = 4,
    MERGE_QUERY_DOT: tl.constexpr = False,
    H_REAL: tl.constexpr = 0,
    IS_PAGED: tl.constexpr = True,
    SPARSE_MODE: tl.constexpr = 3,
):
    """Split score work over request-local query tiles and key groups."""
    REAL_H: tl.constexpr = query_head_num if H_REAL == 0 else H_REAL
    T_TILE: tl.constexpr = Q_TILE if MERGE_QUERY_DOT else 2
    N_TILE: tl.constexpr = 16
    wsp_nstride: tl.constexpr = K_TILE * C_TILE
    wsp_mstride: tl.constexpr = T_TILE * query_head_num * wsp_nstride
    wsp_task_stride: tl.constexpr = Q_TILE * query_head_num * wsp_nstride
    m_coef: tl.constexpr = Q_TILE // al.sub_vec_num()
    n_step: tl.constexpr = query_head_num // N_TILE
    task = tl.program_id(0)
    tile = task // GROUPS
    k_t = (task % GROUPS) * C_TILE
    req = 0
    previous_end = 0
    end = tl.load(seq_lens_q_ptr)
    req_tiles = tl.cdiv(end - previous_end, Q_TILE)
    if REQ_NUM > 1:
        while req < REQ_NUM - 1 and tile >= req_tiles:
            tile -= req_tiles
            previous_end = end
            req += 1
            end = tl.load(seq_lens_q_ptr + req)
            req_tiles = tl.cdiv(end - previous_end, Q_TILE)
    row = previous_end + tile * Q_TILE
    tile_rows = tl.minimum(Q_TILE, end - row)
    if IS_PAGED:
        k_start = 0
        key_len = tl.load(seq_lens_k_ptr + req)
    else:
        k_end = tl.load(seq_lens_k_ptr + req)
        k_start = tl.load(seq_lens_k_ptr + req - 1) if req > 0 else 0
        key_len = k_end - k_start
    if SPARSE_MODE == 3:
        max_valid = tl.maximum(0, key_len - (end - row) + tile_rows)
    else:
        max_valid = tl.maximum(0, key_len)
    k_blk_cnt = tl.cdiv(max_valid, K_TILE)
    if max_valid > 0 and k_t < k_blk_cnt:
        al.sync_block_set("vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX)
        q_start_0 = tl.maximum(0, tl.minimum(row, TOTAL_T - T_TILE))
        q_lanes = tl.arange(0, T_TILE * query_head_num)
        dimensions = tl.arange(0, head_dim)
        if REAL_H == query_head_num:
            q0 = tl.load(
                q_ptr
                + q_start_0 * stride_qt
                + (q_lanes * stride_qn)[:, None]
                + dimensions[None, :]
            )
        else:
            q_r = q_start_0 + q_lanes // query_head_num
            q_h = q_lanes % query_head_num
            q0 = tl.load(
                q_ptr
                + (q_r * stride_qt + q_h * stride_qn)[:, None]
                + dimensions[None, :],
                mask=((q_r < TOTAL_T) & (q_h < REAL_H))[:, None],
                other=0.0,
            )
        if not MERGE_QUERY_DOT:
            q_start_1 = tl.maximum(0, tl.minimum(row + T_TILE, TOTAL_T - T_TILE))
            if REAL_H == query_head_num:
                q1 = tl.load(
                    q_ptr
                    + q_start_1 * stride_qt
                    + (q_lanes * stride_qn)[:, None]
                    + dimensions[None, :]
                )
            else:
                q_r = q_start_1 + q_lanes // query_head_num
                q_h = q_lanes % query_head_num
                q1 = tl.load(
                    q_ptr
                    + (q_r * stride_qt + q_h * stride_qn)[:, None]
                    + dimensions[None, :],
                    mask=((q_r < TOTAL_T) & (q_h < REAL_H))[:, None],
                    other=0.0,
                )
        weight_lanes = tl.arange(0, m_coef * query_head_num)
        weight_rows = row + m_coef * al.sub_vec_id() + weight_lanes // query_head_num
        weight_heads = weight_lanes % query_head_num
        w_mask = (
            weight_rows < end
            if REAL_H == query_head_num
            else (weight_rows < end) & (weight_heads < REAL_H)
        )
        weights = tl.load(
            weights_ptr + weight_rows * stride_wt + weight_heads,
            mask=w_mask,
            other=0.0,
        ).to(tl.float32)
        core_offset = task * wsp_task_stride
        remain = k_blk_cnt - k_t
        k_itr = C_TILE if remain >= C_TILE else remain
        al.sync_block_wait("vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX)
        for k_i in range(k_itr):
            if IS_PAGED:
                block = tl.load(
                    block_table_ptr + req * stride_block_table_b + k_t + k_i
                )
                k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + block * stride_kbn,
                    shape=(K_TILE, head_dim),
                    strides=(head_dim, 1),
                    offsets=(0, 0),
                    block_shape=(K_TILE, head_dim),
                    order=(1, 0),
                )
                key = tl.load(k_block_ptr)
            else:
                k_off = (k_t + k_i) * K_TILE
                k_rem = key_len - k_off
                k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                    shape=(k_rem, head_dim),
                    strides=(head_dim, 1),
                    offsets=(0, 0),
                    block_shape=(K_TILE, head_dim),
                    order=(1, 0),
                )
                key = tl.load(k_block_ptr, boundary_check=(0,), padding_option="zero")
            qk0 = libdevice.relu(tl.dot(q0, tl.trans(key)))
            qk_offsets = (
                (tl.arange(0, T_TILE * query_head_num) * wsp_nstride)[:, None]
                + tl.arange(0, K_TILE)[None, :]
                + k_i * K_TILE
            )
            tl.store(wsp_ptr + core_offset + qk_offsets, qk0)
            if not MERGE_QUERY_DOT:
                qk1 = libdevice.relu(tl.dot(q1, tl.trans(key)))
                tl.store(wsp_ptr + core_offset + wsp_mstride + qk_offsets, qk1)
        al.sync_block_set("cube", "vector", 0, pipe.PIPE_FIX, pipe.PIPE_MTE2)
        al.sync_block_wait("cube", "vector", 0, pipe.PIPE_FIX, pipe.PIPE_MTE2)
        if MERGE_QUERY_DOT:
            shift = row - q_start_0
        else:
            shift = tl.where(
                al.sub_vec_id() == 0, row - q_start_0, row + T_TILE - q_start_1
            )
        head_base = (m_coef * al.sub_vec_id() + shift) * query_head_num
        in_offset = core_offset + tl.arange(0, N_TILE * wsp_nstride)
        for q_i in tl.static_range(m_coef):
            local_row = m_coef * al.sub_vec_id() + q_i
            current_row = row + local_row
            valid = key_len - (end - current_row) + 1 if SPARSE_MODE == 3 else key_len
            if current_row < end and valid > 0:
                off = in_offset + (head_base + q_i * query_head_num) * wsp_nstride
                qk = tl.load(wsp_ptr + off)
                weight = al.extract_slice(
                    weights, (q_i * query_head_num,), (N_TILE,), (1,)
                )[:, None]
                weighted = tl.reshape(qk, (N_TILE, wsp_nstride)) * weight
                if n_step >= 2:
                    qk = tl.load(wsp_ptr + off + N_TILE * wsp_nstride)
                    weight = al.extract_slice(
                        weights, (q_i * query_head_num + N_TILE,), (N_TILE,), (1,)
                    )[:, None]
                    weighted += tl.reshape(qk, (N_TILE, wsp_nstride)) * weight
                if n_step >= 3:
                    qk = tl.load(wsp_ptr + off + 2 * N_TILE * wsp_nstride)
                    weight = al.extract_slice(
                        weights, (q_i * query_head_num + 2 * N_TILE,), (N_TILE,), (1,)
                    )[:, None]
                    weighted += tl.reshape(qk, (N_TILE, wsp_nstride)) * weight
                if n_step >= 4:
                    qk = tl.load(wsp_ptr + off + 3 * N_TILE * wsp_nstride)
                    weight = al.extract_slice(
                        weights, (q_i * query_head_num + 3 * N_TILE,), (N_TILE,), (1,)
                    )[:, None]
                    weighted += tl.reshape(qk, (N_TILE, wsp_nstride)) * weight
                lanes = k_t * K_TILE + tl.arange(0, wsp_nstride)
                scores = tl.where(lanes < valid, tl.sum(weighted, 0), float("-inf"))
                tl.store(scores_ptr + current_row * stride_score_row + lanes, scores)
        al.sync_block_set("vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX)
        al.sync_block_wait("vector", "cube", 0, pipe.PIPE_MTE2, pipe.PIPE_FIX)


@triton.jit(
    do_not_specialize=[
        "stride_proposal_row",
        "OUTPUT_GROUPS",
        "REQ_NUM",
    ]
)
def lightning_indexer_tnd_pa_stage2_top512_merge_pairs_kernel(
    proposal_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    output_proposal_ptr,
    stride_proposal_row: tl.int64,
    OUTPUT_GROUPS,
    REQ_NUM,
    ROUND: tl.constexpr,
    INPUT_SPAN: tl.constexpr = 512,
    TOP_K: tl.constexpr = 512,
    OUTPUT_INDICES: tl.constexpr = False,
    OUT_SPARSE_COUNT: tl.constexpr = 0,
):
    """执行 TopK=512 pair-preserving GM 归并树的一层，按分数降序保留或输出最终索引。"""
    EFF_OUT_K: tl.constexpr = TOP_K if OUT_SPARSE_COUNT == 0 else OUT_SPARSE_COUNT
    V_I: tl.constexpr = 2
    MERGE_WAYS: tl.constexpr = 4  # 四路归并是在当前 UB 约束下验证通过的最大 fan-in
    LIST_WORDS: tl.constexpr = V_I * TOP_K  # score/index_bits 必须成对跨 GM 层保存
    MERGE_PROPS: tl.constexpr = MERGE_WAYS * TOP_K
    MERGE_WORDS: tl.constexpr = V_I * MERGE_PROPS

    t_i = tl.program_id(0)
    group_id = tl.program_id(1)
    b = 0
    cur_len_q = tl.load(seq_lens_q_ptr)
    if REQ_NUM > 1:
        while b < REQ_NUM - 1 and t_i >= cur_len_q:
            b += 1
            cur_len_q = tl.load(seq_lens_q_ptr + b)
    cur_len_k = tl.load(seq_lens_k_ptr + b)
    act_len_k = cur_len_k - (cur_len_q - t_i) + 1  # 每行按 causal 语义独立计算有效 K
    valid_input_lists = tl.cdiv(tl.maximum(act_len_k, 0), INPUT_SPAN)
    for _ in tl.static_range(ROUND):  # 每经过一层四路树，合法输入 list 数按四归一
        valid_input_lists = tl.cdiv(valid_input_lists, MERGE_WAYS)
    group_input_begin = group_id * MERGE_WAYS
    group_input_lists = tl.maximum(
        0,
        tl.minimum(
            MERGE_WAYS,
            valid_input_lists - group_input_begin,
        ),
    )
    output_offsets = (t_i * OUTPUT_GROUPS + group_id) * LIST_WORDS + tl.arange(
        0, LIST_WORDS
    )
    lanes = tl.arange(0, TOP_K)
    if group_input_lists == 0:  # padding / 空行 task 不读取越界 proposal，只写合法哨兵
        if OUTPUT_INDICES:
            if EFF_OUT_K == TOP_K:
                tl.store(
                    output_proposal_ptr + t_i * EFF_OUT_K + lanes,
                    tl.full([TOP_K], -1, tl.int32),
                )
            else:
                tl.store(
                    output_proposal_ptr + t_i * EFF_OUT_K + lanes,
                    tl.full([TOP_K], -1, tl.int32),
                    mask=lanes < EFF_OUT_K,
                )
        else:
            tl.store(
                output_proposal_ptr + output_offsets,
                tl.full([LIST_WORDS], float("-inf"), tl.float32),
            )
    elif (
        group_input_lists == 1
    ):  # 单路组无需归并，中间层复制有序 pair，最终层按有效长度屏蔽写出
        if OUTPUT_INDICES:
            singleton_index_words = tl.load(
                proposal_ptr
                + t_i * stride_proposal_row
                + group_input_begin * LIST_WORDS
                + 2 * lanes
                + 1
            )
            singleton_indices = singleton_index_words.to(
                tl.int32,
                bitcast=True,
            )
            out_vals = tl.where(lanes < act_len_k, singleton_indices, -1)
            if EFF_OUT_K == TOP_K:
                tl.store(output_proposal_ptr + t_i * EFF_OUT_K + lanes, out_vals)
            else:
                tl.store(
                    output_proposal_ptr + t_i * EFF_OUT_K + lanes,
                    out_vals,
                    mask=lanes < EFF_OUT_K,
                )
        else:
            singleton_offsets = group_input_begin * LIST_WORDS + tl.arange(
                0, LIST_WORDS
            )
            singleton_pairs = tl.load(
                proposal_ptr + t_i * stride_proposal_row + singleton_offsets
            )
            tl.store(output_proposal_ptr + output_offsets, singleton_pairs)
    else:
        buffer_lanes = tl.arange(0, MERGE_WORDS)
        source_word_offset = group_input_begin * LIST_WORDS + buffer_lanes
        merge_input = tl.load(
            proposal_ptr + t_i * stride_proposal_row + source_word_offset,
            mask=buffer_lanes < group_input_lists * LIST_WORDS,
            other=float("-inf"),
        )
        merged_pairs = tl.zeros([MERGE_WORDS], dtype=tl.float32)
        consumed = tl.zeros([MERGE_WAYS], dtype=tl.int32)
        merged_pairs, consumed = tle.dsa.ascend.raw(
            "merge_exhaust_sort4",
            merge_input,
            group_input_lists,
            0,
            TOP_K,
            2 * TOP_K,
            3 * TOP_K,
            TOP_K,
            tl.where(group_input_lists > 1, TOP_K, 0),
            tl.where(group_input_lists > 2, TOP_K, 0),
            tl.where(group_input_lists > 3, TOP_K, 0),
            out=[merged_pairs, consumed],
        )
        top_pairs = al.extract_slice(
            merged_pairs,
            (0,),
            (LIST_WORDS,),
            (1,),
        )
        produced = (
            al.get_element(consumed, (0,))
            + al.get_element(consumed, (1,))
            + al.get_element(consumed, (2,))
            + al.get_element(consumed, (3,))
        )
        top_pairs = tl.where(
            tl.arange(0, LIST_WORDS) < 2 * produced,
            top_pairs,
            float("-inf"),
        )  # exhaustion merge 只保证 consumed 对应的前缀有效
        if OUTPUT_INDICES:
            final_values = tl.zeros([TOP_K], dtype=tl.float32)
            final_indices = tl.zeros([TOP_K], dtype=tl.int32)
            final_values, final_indices = tle.dsa.ascend.raw(
                "unpack_sort",
                top_pairs,
                TOP_K,
                out=[final_values, final_indices],
            )
            out_vals = tl.where(lanes < act_len_k, final_indices, -1)
            if EFF_OUT_K == TOP_K:
                tl.store(output_proposal_ptr + t_i * EFF_OUT_K + lanes, out_vals)
            else:
                tl.store(
                    output_proposal_ptr + t_i * EFF_OUT_K + lanes,
                    out_vals,
                    mask=lanes < EFF_OUT_K,
                )
        else:
            tl.store(output_proposal_ptr + output_offsets, top_pairs)


def _ascend_tle_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    *,
    actual_seq_lengths_query: torch.Tensor = None,
    actual_seq_lengths_key: torch.Tensor = None,
    block_table: torch.Tensor = None,
    layout_query: str = "TND",
    layout_key: str = "PA_BSND",
    sparse_count: int = 512,
    sparse_mode: int = 3,
    pre_tokens: int = 9223372036854775807,
    next_tokens: int = 9223372036854775807,
    return_value: bool = False,
    _host_query_ends,
    _host_key_lengths,
):
    if not (1 <= sparse_count <= 512) or sparse_mode != 3:
        raise NotImplementedError(
            "MIX TLE fast path only covers 1 <= sparse_count <= 512 and sparse_mode=3"
        )
    return _ascend_tle_top512_core(
        query,
        key,
        weights,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_key=actual_seq_lengths_key,
        block_table=block_table,
        layout_query=layout_query,
        layout_key=layout_key,
        sparse_count=512,
        out_sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        return_value=return_value,
        _host_query_ends=_host_query_ends,
        _host_key_lengths=_host_key_lengths,
    )


def _ascend_tle_top512_core(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    *,
    actual_seq_lengths_query: torch.Tensor = None,
    actual_seq_lengths_key: torch.Tensor = None,
    block_table: torch.Tensor = None,
    layout_query: str = "TND",
    layout_key: str = "PA_BSND",
    sparse_count: int = 512,
    out_sparse_count: int = 512,
    sparse_mode: int = 3,
    pre_tokens: int = 9223372036854775807,
    next_tokens: int = 9223372036854775807,
    return_value: bool = False,
    _host_query_ends,
    _host_key_lengths,
):
    """按语义区域和工作负载资源条件分流 Lightning Indexer，所有有效行均按分数降序输出。"""

    if tle is None:
        raise RuntimeError(
            "Ascend LightningIndexer requires FlagTree Ascend TLE CustomOps "
            "(sort_1d_pack, merge_exhaust_sort4, unpack_sort)"
        ) from _TLE_IMPORT_ERROR

    tensors = (
        query,
        key,
        weights,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table,
    )
    if any(tensor is None for tensor in tensors):
        raise ValueError("LightningIndexer requires query/key lengths and block_table")
    if any(tensor.device.type != "npu" for tensor in tensors):
        raise RuntimeError("Ascend LightningIndexer requires NPU tensors")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all LightningIndexer inputs must be on the same NPU")
    if query.ndim != 3 or key.ndim != 4 or weights.ndim != 2:
        raise ValueError("expected query [T,H,D], key [B,S,N,D], weights [T,H]")
    if query.shape[0] == 0:
        raise NotImplementedError("empty query is not supported")
    if query.dtype not in {torch.float16, torch.bfloat16} or key.dtype != query.dtype:
        raise TypeError("query and key must have matching FP16 or BF16 dtype")
    if weights.dtype not in {query.dtype, torch.float32}:
        raise TypeError("weights must match query dtype or use torch.float32")
    if any(
        tensor.dtype != torch.int32
        for tensor in (
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table,
        )
    ):
        raise TypeError("sequence lengths and block_table must use torch.int32")
    if actual_seq_lengths_query.ndim != 1 or actual_seq_lengths_key.ndim != 1:
        raise ValueError("sequence lengths must be rank-1 cumulative metadata")
    if block_table.ndim != 2:
        raise ValueError("block_table must be rank-2")
    if actual_seq_lengths_query.shape != actual_seq_lengths_key.shape:
        raise ValueError("query and key length metadata must have the same batch size")
    if block_table.shape[0] != actual_seq_lengths_key.shape[0]:
        raise ValueError("block_table batch size must match sequence metadata")
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise NotImplementedError(
            "only contiguous LightningIndexer inputs are supported"
        )
    if layout_query != "TND" or layout_key != "PA_BSND":
        raise NotImplementedError(
            "only TND query and PA_BSND key layouts are supported"
        )
    if sparse_count != 512 or sparse_mode != 3:
        raise NotImplementedError(
            "only sparse_count=512 and sparse_mode=3 are supported"
        )
    if pre_tokens != 9223372036854775807 or next_tokens != 9223372036854775807:
        raise NotImplementedError("custom pre_tokens and next_tokens are not supported")
    if return_value:
        raise NotImplementedError("return_value=True is not supported")

    total_query_seqs, query_head_num, head_dim = query.shape
    _, block_size, key_head_num, key_head_dim = key.shape
    if not (
        16 <= query_head_num <= 64
        and query_head_num & (query_head_num - 1) == 0
        and head_dim == 128
    ):
        raise NotImplementedError(
            "TLE pipeline needs power-of-two query heads in [16, 64] and head_dim=128"
        )
    if (block_size, key_head_num, key_head_dim) != (128, 1, 128):
        raise NotImplementedError("key must use block_size=128, one head, head_dim=128")
    if weights.shape != (total_query_seqs, query_head_num):
        raise ValueError("weights must match query token and head dimensions")
    K_TILE = block_size
    C_TILE = 4
    base_block = K_TILE * C_TILE
    Q_TILE = 4
    req_num = actual_seq_lengths_key.shape[0]
    query_ends = _host_query_ends
    key_lengths = _host_key_lengths
    previous_end = 0
    active_requests = []
    active_key_lengths = []
    query_tiles = 0
    for request_id, (query_end, key_len) in enumerate(zip(query_ends, key_lengths)):
        if query_end > previous_end:
            active_requests.append(request_id)
            active_key_lengths.append(key_len)
            query_tiles += triton.cdiv(query_end - previous_end, Q_TILE)
        previous_end = query_end

    decode_request = None
    decode_actual_tokens = None
    if total_query_seqs == 1:
        if len(active_requests) != 1:
            raise ValueError(
                "single-token query must belong to exactly one request, got "
                f"cumulative lengths {query_ends}"
            )
        decode_request = active_requests[0]
        decode_actual_tokens = key_lengths[decode_request]
    max_actual_tokens = max(active_key_lengths, default=0)

    device_index = query.device.index if query.device.index is not None else 0
    device_properties = triton.runtime.driver.active.utils.get_device_properties(
        device_index
    )
    USED_CORES = int(device_properties["num_aicore"])
    output = torch.empty(
        (total_query_seqs, 1, out_sparse_count),
        dtype=torch.int32,
        device=query.device,
    )
    values = torch.empty((0,), dtype=query.dtype, device=query.device)

    route_tokens = decode_actual_tokens if total_query_seqs == 1 else max_actual_tokens
    if route_tokens <= 0:
        fill_empty_outputs(output, values, False)
        return output, values

    # 多 token 且有效 K <= 512：单核 MIX 内联完成 QK 打分、加权归约、降序排序与解包写出。
    if total_query_seqs > 1 and max_actual_tokens <= sparse_count:
        short_cores = min(max(1, query_tiles), USED_CORES)
        wsp = torch.empty(
            (2 * short_cores * Q_TILE * query_head_num * K_TILE * C_TILE,),
            dtype=torch.float32,
            device=query.device,
        )
        lightning_indexer_tnd_pa_stage1_kernel[(short_cores,)](
            query,
            key,
            weights,
            wsp,
            wsp,
            output,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table,
            query.stride(0),
            query.stride(1),
            key.stride(0),
            weights.stride(0),
            0,
            output.stride(0),
            block_table.stride(0),
            req_num,
            total_query_seqs,
            0,
            0,
            query_head_num=query_head_num,
            head_dim=head_dim,
            MERGE_QUERY_DOT=(
                total_query_seqs >= Q_TILE and Q_TILE * query_head_num <= 128
            ),
            Q_TILE=Q_TILE,
            K_TILE=K_TILE,
            C_TILE=C_TILE,
            TOPK=sparse_count,
            MB=2,
            OUTPUT_RAW_SCORES=False,
            OUTPUT_SORTED_INDICES=True,
            GROUPWISE_FP32_REDUCTION=False,
            HOST_SPECIALIZE_CAUSAL_SCHEDULE=False,
            OUT_SPARSE_COUNT=out_sparse_count,
            disable_auto_cv_work_space_manage=True,
            disable_auto_inject_block_sync=True,
            unit_flag=False,
            multibuffer=True,
            sync_solver=False,
            **_PERSISTENT_STAGE1_OPTIONS,
        )
        return output, values

    score_max_tokens = (
        decode_actual_tokens if total_query_seqs == 1 else max_actual_tokens
    )
    score_c_tile = 2 * C_TILE if total_query_seqs == 1 else C_TILE
    score_group_span = K_TILE * score_c_tile
    key_groups = triton.cdiv(score_max_tokens, score_group_span)
    key_tasks = total_query_seqs * key_groups
    key_workspace_elements = key_tasks * query_head_num * score_group_span
    use_key_parallel = (
        key_groups >= 4
        and (
            (
                total_query_seqs == 1
                and triton.cdiv(score_max_tokens, base_block) >= 2 * USED_CORES
            )
            or (
                total_query_seqs > 1
                and query_tiles <= max(1, USED_CORES // 4)
                and key_tasks >= max(1, USED_CORES // 2)
            )
        )
        and key_tasks <= 65535
        and key_workspace_elements * 4 <= 128 * 1024 * 1024
    )
    query_key_tasks = query_tiles * key_groups
    query_key_workspace = query_key_tasks * Q_TILE * query_head_num * base_block
    use_query_key_parallel = (
        use_key_parallel
        and total_query_seqs * 2 >= query_tiles * Q_TILE
        and query_key_tasks >= USED_CORES
        and query_key_tasks <= 65535
        and query_key_workspace * 4 <= 128 * 1024 * 1024
    )
    if use_query_key_parallel:
        key_tasks = query_key_tasks
        key_workspace_elements = query_key_workspace

    is_two_4k_span = 4096 < score_max_tokens <= 8192
    use_8k_sort = is_two_4k_span
    if total_query_seqs == 1 and not use_key_parallel:
        proposal_input_span = base_block
    else:
        proposal_input_span = 8192 if use_8k_sort else 4096
    max_proposal_lists = (
        score_max_tokens + proposal_input_span - 1
    ) // proposal_input_span
    max_proposal_tokens = max_proposal_lists * sparse_count
    MB = 3 if total_query_seqs > 1 and is_two_4k_span else 2
    single_req_extra_cores = 0
    single_req_prefix_rows = 0
    host_specialize_causal_schedule = (
        req_num == 1 and total_query_seqs > 1 and is_two_4k_span
    )
    if host_specialize_causal_schedule:
        query_tiles = (total_query_seqs + Q_TILE - 1) // Q_TILE
        base_tiles = query_tiles // USED_CORES
        single_req_extra_cores = query_tiles % USED_CORES
        single_req_prefix_rows = single_req_extra_cores * (base_tiles + 1) * Q_TILE

    if total_query_seqs == 1 and not use_key_parallel:
        k_blk_cnt = (decode_actual_tokens + K_TILE - 1) // K_TILE
        k_group_count = (k_blk_cnt + C_TILE - 1) // C_TILE
        wsp = torch.empty(
            (
                max(MB * USED_CORES, k_group_count)
                * Q_TILE
                * query_head_num
                * K_TILE
                * C_TILE,
            ),
            dtype=torch.float32,
            device=query.device,
        )
        out = (
            wsp
            if k_group_count == 1
            else torch.empty(
                (total_query_seqs, 2 * max_proposal_tokens),
                dtype=torch.float32,
                device=query.device,
            )
        )
        lightning_indexer_tnd_pa_decode_stage1_kernel[(k_group_count,)](
            query,
            key,
            weights,
            wsp,
            out,
            output,
            block_table[decode_request],
            query.stride(0),
            query.stride(1),
            key.stride(0),
            weights.stride(0),
            0 if k_group_count == 1 else out.stride(0),
            block_table.stride(0),
            decode_actual_tokens,
            k_blk_cnt,
            query_head_num=query_head_num,
            head_dim=head_dim,
            K_TILE=K_TILE,
            C_TILE=C_TILE,
            TOPK=sparse_count,
            OUTPUT_INDICES=(k_group_count == 1),
            OUT_SPARSE_COUNT=out_sparse_count,
            disable_auto_cv_work_space_manage=True,
            unit_flag=False,
            multibuffer=False,
            sync_solver=False,
            **_COMPILER_OPTIONS,
        )
        if k_group_count == 1:
            return output, values
    else:
        out = torch.empty(
            (total_query_seqs, 2 * max_proposal_tokens),
            dtype=torch.float32,
            device=query.device,
        )
        host_specialize_sort_lengths = req_num == 1 and is_two_4k_span
        raw_scores = torch.empty(
            (total_query_seqs, max_proposal_lists * proposal_input_span),
            dtype=torch.float32,
            device=query.device,
        )
        groupwise_fp32_reduction = (
            req_num == 1 and total_query_seqs > 1 and is_two_4k_span
        )
        workspace_slots = MB * USED_CORES
        workspace_elements = (
            key_workspace_elements
            if use_key_parallel
            else workspace_slots * Q_TILE * query_head_num * K_TILE * C_TILE
        )
        wsp = torch.empty(
            (workspace_elements,),
            dtype=torch.float32,
            device=query.device,
        )
        if use_query_key_parallel:
            lightning_indexer_tnd_pa_query_key_parallel_scores_kernel[(key_tasks,)](
                query,
                key,
                weights,
                wsp,
                raw_scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                query.stride(0),
                query.stride(1),
                key.stride(0),
                weights.stride(0),
                raw_scores.stride(0),
                block_table.stride(0),
                req_num,
                total_query_seqs,
                key_groups,
                query_head_num=query_head_num,
                head_dim=head_dim,
                K_TILE=K_TILE,
                C_TILE=C_TILE,
                TOPK=sparse_count,
                disable_auto_cv_work_space_manage=True,
                disable_auto_inject_block_sync=True,
                unit_flag=False,
                multibuffer=False,
                sync_solver=False,
                **_COMPILER_OPTIONS,
            )
        elif use_key_parallel:
            lightning_indexer_tnd_pa_key_parallel_scores_kernel[(key_tasks,)](
                query,
                key,
                weights,
                wsp,
                raw_scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                query.stride(0),
                query.stride(1),
                key.stride(0),
                weights.stride(0),
                raw_scores.stride(0),
                block_table.stride(0),
                req_num,
                key_groups,
                query_head_num=query_head_num,
                head_dim=head_dim,
                K_TILE=K_TILE,
                C_TILE=score_c_tile,
                TOPK=sparse_count,
                SPLIT_AIV=True,
                disable_auto_cv_work_space_manage=True,
                disable_auto_inject_block_sync=True,
                unit_flag=False,
                multibuffer=False,
                sync_solver=False,
                **_COMPILER_OPTIONS,
            )
        else:
            lightning_indexer_tnd_pa_stage1_kernel[
                (min(max(1, query_tiles), USED_CORES),)
            ](
                query,
                key,
                weights,
                wsp,
                raw_scores,
                output,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                query.stride(0),
                query.stride(1),
                key.stride(0),
                weights.stride(0),
                raw_scores.stride(0),
                output.stride(0),
                block_table.stride(0),
                req_num,
                total_query_seqs,
                single_req_extra_cores,
                single_req_prefix_rows,
                query_head_num=query_head_num,
                head_dim=head_dim,
                MERGE_QUERY_DOT=(
                    total_query_seqs >= Q_TILE and Q_TILE * query_head_num <= 128
                ),
                Q_TILE=Q_TILE,
                K_TILE=K_TILE,
                C_TILE=C_TILE,
                TOPK=sparse_count,
                MB=MB,
                OUTPUT_RAW_SCORES=True,
                OUTPUT_SORTED_INDICES=False,
                GROUPWISE_FP32_REDUCTION=groupwise_fp32_reduction,
                HOST_SPECIALIZE_CAUSAL_SCHEDULE=host_specialize_causal_schedule,
                disable_auto_cv_work_space_manage=True,
                disable_auto_inject_block_sync=True,
                unit_flag=False,
                multibuffer=True,
                sync_solver=False,
                **_PERSISTENT_STAGE1_OPTIONS,
            )
        if use_8k_sort:
            lightning_indexer_tnd_pa_prefill_sort_merge_8192_top512_kernel[
                (total_query_seqs, max_proposal_lists)
            ](
                raw_scores,
                out,
                output,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                raw_scores.stride(0),
                out.stride(0),
                output.stride(0),
                req_num,
                total_query_seqs if host_specialize_sort_lengths else 0,
                max_actual_tokens if host_specialize_sort_lengths else 0,
                OUTPUT_INDICES=max_proposal_lists == 1,
                HOST_SPECIALIZE_SINGLE_REQ_LENGTHS=host_specialize_sort_lengths,
                TOPK=sparse_count,
                OUT_SPARSE_COUNT=out_sparse_count,
                multibuffer=False,
                **_COMPILER_OPTIONS,
            )
        else:
            lightning_indexer_tnd_pa_prefill_sort_4096_top512_kernel[
                (total_query_seqs, max_proposal_lists)
            ](
                raw_scores,
                out,
                output,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                raw_scores.stride(0),
                out.stride(0),
                output.stride(0),
                req_num,
                OUTPUT_INDICES=max_proposal_lists == 1,
                TOPK=sparse_count,
                OUT_SPARSE_COUNT=out_sparse_count,
                multibuffer=False,
                **_COMPILER_OPTIONS,
            )

    merge_ways = 4
    current_proposals = out
    current_stride = out.stride(-2)
    current_groups = max_proposal_lists
    merge_round = 0
    while current_groups > 1:
        output_groups = (current_groups + merge_ways - 1) // merge_ways
        final_round = output_groups == 1
        if final_round:
            lightning_indexer_tnd_pa_stage2_top512_merge_pairs_kernel[
                (total_query_seqs, output_groups)
            ](
                current_proposals,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                output,
                current_stride,
                output_groups,
                req_num,
                ROUND=merge_round,
                INPUT_SPAN=proposal_input_span,
                TOP_K=sparse_count,
                OUTPUT_INDICES=True,
                OUT_SPARSE_COUNT=out_sparse_count,
                multibuffer=False,
                **_COMPILER_OPTIONS,
            )
        else:
            next_proposals = torch.empty(
                (total_query_seqs, output_groups, 2 * sparse_count),
                dtype=torch.float32,
                device=query.device,
            )
            lightning_indexer_tnd_pa_stage2_top512_merge_pairs_kernel[
                (total_query_seqs, output_groups)
            ](
                current_proposals,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                next_proposals,
                current_stride,
                output_groups,
                req_num,
                ROUND=merge_round,
                INPUT_SPAN=proposal_input_span,
                TOP_K=sparse_count,
                OUTPUT_INDICES=False,
                multibuffer=False,
                **_COMPILER_OPTIONS,
            )
            current_proposals = next_proposals
            current_stride = next_proposals.stride(0)
        current_groups = output_groups
        merge_round += 1
    return output, values


@triton.jit(do_not_specialize=["table_width", "max_keys", "num_requests", "row_base"])
def _paged_scores(
    query_ptr,
    key_ptr,
    weights_ptr,
    q_ends_ptr,
    k_meta_ptr,
    block_table_ptr,
    scores_ptr,
    table_width,
    max_keys: tl.int64,
    num_requests,
    row_base,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    SINGLE_PAGE_TILE: tl.constexpr,
):
    # Pure-Triton Ascend scorer: causal early-exit, device-side TND diff,
    # and contiguous row-major make_block_ptr MTE2 DMA + L0B tl.trans(k_tile).
    row, tile = tl.program_id(0) + row_base, tl.program_id(1)
    req = 0
    end = tl.load(q_ends_ptr)
    while req < num_requests - 1 and row >= end:
        req += 1
        end = tl.load(q_ends_ptr + req)
    if IS_PAGED:
        k_start = 0
        k_len = tl.load(k_meta_ptr + req)
    else:
        k_end = tl.load(k_meta_ptr + req)
        k_start = tl.load(k_meta_ptr + req - 1) if req > 0 else 0
        k_len = k_end - k_start
    if SPARSE_MODE == 3:
        raw_valid = k_len - (end - row) + 1
    else:
        raw_valid = k_len
    max_keys_i32 = max_keys.to(tl.int32)
    valid = tl.maximum(0, tl.minimum(max_keys_i32, raw_valid))
    tile_base = tile * BLOCK_K
    if tile_base < valid:
        ks = tile_base + tl.arange(0, BLOCK_K)
        ds = tl.arange(0, BLOCK_D)
        hs = tl.arange(0, BLOCK_H)
        q_tile_ptr = (
            query_ptr
            + row.to(tl.int64) * HEADS * HEAD_DIM
            + hs[:, None] * HEAD_DIM
            + ds[None, :]
        )
        q_tile = tl.load(
            q_tile_ptr, (hs[:, None] < HEADS) & (ds[None, :] < HEAD_DIM), 0
        )
        if not IS_PAGED:
            k_rem = valid - tile_base
            k_bp = tl.make_block_ptr(
                base=key_ptr + (k_start.to(tl.int64) + tile_base) * HEAD_DIM,
                shape=(k_rem, HEAD_DIM),
                strides=(HEAD_DIM, 1),
                offsets=(0, 0),
                block_shape=(BLOCK_K, BLOCK_D),
                order=(1, 0),
            )
            k_tile = tl.load(k_bp, boundary_check=(0,), padding_option="zero")
            qk = tl.dot(q_tile, tl.trans(k_tile))
        elif SINGLE_PAGE_TILE:
            page = tl.load(
                block_table_ptr
                + req.to(tl.int64) * table_width
                + tile_base // PAGE_SIZE
            )
            k_rem = valid - tile_base
            k_bp = tl.make_block_ptr(
                base=key_ptr
                + (page.to(tl.int64) * PAGE_SIZE + (tile_base % PAGE_SIZE)) * HEAD_DIM,
                shape=(k_rem, HEAD_DIM),
                strides=(HEAD_DIM, 1),
                offsets=(0, 0),
                block_shape=(BLOCK_K, BLOCK_D),
                order=(1, 0),
            )
            k_tile = tl.load(k_bp, boundary_check=(0,), padding_option="zero")
            qk = tl.dot(q_tile, tl.trans(k_tile))
        else:
            pages = tl.load(
                block_table_ptr + req.to(tl.int64) * table_width + ks // PAGE_SIZE,
                ks < valid,
                0,
            )
            k_tile_ptr = (
                key_ptr
                + (pages.to(tl.int64) * PAGE_SIZE + ks[:, None] % PAGE_SIZE) * HEAD_DIM
                + ds[None, :]
            )
            k_tile = tl.load(
                k_tile_ptr, (ks[:, None] < valid) & (ds[None, :] < HEAD_DIM), 0
            )
            qk = tl.dot(q_tile, tl.trans(k_tile))
        w_row = tl.load(weights_ptr + row.to(tl.int64) * HEADS + hs, hs < HEADS, 0).to(
            tl.float32
        )
        weighted = tl.maximum(qk, 0.0) * w_row[:, None]
        score = tl.sum(weighted, 0)
        tl.store(
            scores_ptr + row.to(tl.int64) * max_keys + ks,
            tl.where(ks < valid, score, -float("inf")),
            ks < max_keys_i32,
        )


@triton.jit(do_not_specialize=["num_requests", "MAXK"])
def _select_plain_ascend_tle(
    Scores,
    QEnd,
    KMeta,
    OutIndices,
    OutValues,
    num_requests,
    MAXK: tl.int64,
    BLOCK: tl.constexpr,
    K_OUT: tl.constexpr,
    SPARSE_COUNT: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    RETURN_VALUE: tl.constexpr,
    PAD_CHUNK: tl.constexpr,
):
    """Ascend TLE descending selection for general shapes when ``active_max <= 4096``."""
    row = tl.program_id(0)
    valid = tl.minimum(
        MAXK.to(tl.int32),
        _row_valid_len(row, QEnd, KMeta, num_requests, SPARSE_MODE, IS_PAGED),
    )
    row_out = row.to(tl.int64) * SPARSE_COUNT
    k_i = tl.arange(0, K_OUT)
    out_mask = k_i < SPARSE_COUNT
    if valid <= 0:
        tl.store(OutIndices + row_out + k_i, -1, mask=out_mask)
        if RETURN_VALUE:
            neg_inf = tl.full([K_OUT], -float("inf"), dtype=tl.float32).to(
                OutValues.dtype.element_ty
            )
            tl.store(OutValues + row_out + k_i, neg_inf, mask=out_mask)
    else:
        pairs = tl.zeros([2 * K_OUT], dtype=tl.float32)
        if BLOCK == 4096 and K_OUT <= 2048:
            if valid <= 2048:
                i2 = tl.arange(0, 2048)
                sc2 = tl.load(
                    Scores + row.to(tl.int64) * MAXK + i2,
                    mask=(i2 < MAXK) & (i2 < valid),
                    other=float("-inf"),
                )
                scr2 = tl.zeros([4 * 2048], dtype=tl.float32)
                pairs = tle.dsa.ascend.raw(
                    "sort_1d_pack",
                    sc2,
                    scr2,
                    True,
                    K_OUT,
                    0,
                    SORT_IMPL_BASE,
                    out=pairs,
                )
            else:
                i4 = tl.arange(0, 4096)
                sc4 = tl.load(
                    Scores + row.to(tl.int64) * MAXK + i4,
                    mask=(i4 < MAXK) & (i4 < valid),
                    other=float("-inf"),
                )
                if K_OUT > 128 and K_OUT <= 512:
                    scr4 = tl.zeros([16 * K_OUT + 4096], dtype=tl.float32)
                    pairs = tle.dsa.ascend.raw(
                        "sort_1d_pack",
                        sc4,
                        scr4,
                        True,
                        K_OUT,
                        0,
                        SORT_IMPL_S4096_K129_512,
                        out=pairs,
                    )
                else:
                    scr4 = tl.zeros([4 * 4096], dtype=tl.float32)
                    pairs = tle.dsa.ascend.raw(
                        "sort_1d_pack",
                        sc4,
                        scr4,
                        True,
                        K_OUT,
                        0,
                        SORT_IMPL_BASE,
                        out=pairs,
                    )
        else:
            i = tl.arange(0, BLOCK)
            sc = tl.load(
                Scores + row.to(tl.int64) * MAXK + i,
                mask=(i < MAXK) & (i < valid),
                other=float("-inf"),
            )
            scratch = tl.zeros([4 * BLOCK], dtype=tl.float32)
            pairs = tle.dsa.ascend.raw(
                "sort_1d_pack", sc, scratch, True, K_OUT, 0, SORT_IMPL_BASE, out=pairs
            )
        vals = tl.zeros([K_OUT], dtype=tl.float32)
        ids = tl.zeros([K_OUT], dtype=tl.int32)
        vals, ids = tle.dsa.ascend.raw("unpack_sort", pairs, K_OUT, out=[vals, ids])
        tl.store(
            OutIndices + row_out + k_i, tl.where(k_i < valid, ids, -1), mask=out_mask
        )
        if RETURN_VALUE:
            valid_vals = tl.where(k_i < valid, vals, -float("inf")).to(
                OutValues.dtype.element_ty
            )
            tl.store(OutValues + row_out + k_i, valid_vals, mask=out_mask)
    if SPARSE_COUNT > K_OUT:
        rem: tl.constexpr = SPARSE_COUNT - K_OUT
        for chunk_idx in tl.static_range((rem + PAD_CHUNK - 1) // PAD_CHUNK):
            pos = K_OUT + chunk_idx * PAD_CHUNK + tl.arange(0, PAD_CHUNK)
            pmask = pos < SPARSE_COUNT
            tl.store(OutIndices + row_out + pos, -1, mask=pmask)
            if RETURN_VALUE:
                neg_inf = tl.full([PAD_CHUNK], -float("inf"), dtype=tl.float32).to(
                    OutValues.dtype.element_ty
                )
                tl.store(OutValues + row_out + pos, neg_inf, mask=pmask)


@triton.jit(do_not_specialize=["num_requests", "MAXK"])
def _select_8192_ascend_tle(
    Scores,
    QEnd,
    KMeta,
    OutIndices,
    OutValues,
    num_requests,
    MAXK: tl.int64,
    K_OUT: tl.constexpr,
    SPARSE_COUNT: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    RETURN_VALUE: tl.constexpr,
):
    """Single-kernel adaptive TLE TopK for ``active_max <= 8192`` and ``K_OUT <= 2048``.

    Decomposes ``4096 < valid <= 8192`` into two 4096-key sorts merged in UB so peak UB
    stays below 192 KB while eliminating intermediate GM proposals and ``_row_bounds``.
    """
    LIST_WORDS: tl.constexpr = 2 * K_OUT
    USE_S4096_SMALLK: tl.constexpr = (K_OUT > 128) and (K_OUT <= 512)
    SCR4_WORDS: tl.constexpr = (16 * K_OUT + 4096) if USE_S4096_SMALLK else (4 * 4096)
    row = tl.program_id(0)
    valid = tl.minimum(
        MAXK.to(tl.int32),
        _row_valid_len(row, QEnd, KMeta, num_requests, SPARSE_MODE, IS_PAGED),
    )
    row_base = row.to(tl.int64) * MAXK
    row_out = row.to(tl.int64) * SPARSE_COUNT
    k_i = tl.arange(0, K_OUT)
    out_mask = k_i < SPARSE_COUNT
    if valid <= 0:
        tl.store(OutIndices + row_out + k_i, -1, mask=out_mask)
        if RETURN_VALUE:
            neg_inf = tl.full([K_OUT], -float("inf"), dtype=tl.float32).to(
                OutValues.dtype.element_ty
            )
            tl.store(OutValues + row_out + k_i, neg_inf, mask=out_mask)
    elif valid <= 2048:
        c2 = tl.arange(0, 2048)
        s2 = tl.load(
            Scores + row_base + c2,
            mask=(c2 < MAXK) & (c2 < valid),
            other=float("-inf"),
        )
        scr2 = tl.zeros([4 * 2048], dtype=tl.float32)
        tp2 = tl.zeros([LIST_WORDS], dtype=tl.float32)
        tp2 = tle.dsa.ascend.raw(
            "sort_1d_pack", s2, scr2, True, K_OUT, 0, SORT_IMPL_BASE, out=tp2
        )
        vals2 = tl.zeros([K_OUT], dtype=tl.float32)
        ids2 = tl.zeros([K_OUT], dtype=tl.int32)
        vals2, ids2 = tle.dsa.ascend.raw("unpack_sort", tp2, K_OUT, out=[vals2, ids2])
        tl.store(
            OutIndices + row_out + k_i, tl.where(k_i < valid, ids2, -1), mask=out_mask
        )
        if RETURN_VALUE:
            valid_vals = tl.where(k_i < valid, vals2, -float("inf")).to(
                OutValues.dtype.element_ty
            )
            tl.store(OutValues + row_out + k_i, valid_vals, mask=out_mask)
    elif valid <= 4096:
        c4 = tl.arange(0, 4096)
        s4 = tl.load(
            Scores + row_base + c4,
            mask=(c4 < MAXK) & (c4 < valid),
            other=float("-inf"),
        )
        scr4 = tl.zeros([SCR4_WORDS], dtype=tl.float32)
        tp4 = tl.zeros([LIST_WORDS], dtype=tl.float32)
        if USE_S4096_SMALLK:
            tp4 = tle.dsa.ascend.raw(
                "sort_1d_pack",
                s4,
                scr4,
                True,
                K_OUT,
                0,
                SORT_IMPL_S4096_K129_512,
                out=tp4,
            )
        else:
            tp4 = tle.dsa.ascend.raw(
                "sort_1d_pack", s4, scr4, True, K_OUT, 0, SORT_IMPL_BASE, out=tp4
            )
        vals4 = tl.zeros([K_OUT], dtype=tl.float32)
        ids4 = tl.zeros([K_OUT], dtype=tl.int32)
        vals4, ids4 = tle.dsa.ascend.raw("unpack_sort", tp4, K_OUT, out=[vals4, ids4])
        tl.store(
            OutIndices + row_out + k_i, tl.where(k_i < valid, ids4, -1), mask=out_mask
        )
        if RETURN_VALUE:
            valid_vals = tl.where(k_i < valid, vals4, -float("inf")).to(
                OutValues.dtype.element_ty
            )
            tl.store(OutValues + row_out + k_i, valid_vals, mask=out_mask)
    else:
        merge_in = tl.zeros([2 * LIST_WORDS], dtype=tl.float32)
        scr = tl.zeros([SCR4_WORDS], dtype=tl.float32)
        pair_buf = tl.zeros([LIST_WORDS], dtype=tl.float32)
        c0 = tl.arange(0, 4096)
        s0 = tl.load(
            Scores + row_base + c0,
            mask=(c0 < MAXK) & (c0 < valid),
            other=float("-inf"),
        )
        if USE_S4096_SMALLK:
            pair_buf = tle.dsa.ascend.raw(
                "sort_1d_pack",
                s0,
                scr,
                True,
                K_OUT,
                0,
                SORT_IMPL_S4096_K129_512,
                out=pair_buf,
            )
        else:
            pair_buf = tle.dsa.ascend.raw(
                "sort_1d_pack", s0, scr, True, K_OUT, 0, SORT_IMPL_BASE, out=pair_buf
            )
        merge_in = al.insert_slice(merge_in, pair_buf, (0,), (LIST_WORDS,), (1,))
        c1 = 4096 + tl.arange(0, 4096)
        s1 = tl.load(
            Scores + row_base + c1,
            mask=(c1 < MAXK) & (c1 < valid),
            other=float("-inf"),
        )
        if USE_S4096_SMALLK:
            pair_buf = tle.dsa.ascend.raw(
                "sort_1d_pack",
                s1,
                scr,
                True,
                K_OUT,
                4096,
                SORT_IMPL_S4096_K129_512,
                out=pair_buf,
            )
        else:
            pair_buf = tle.dsa.ascend.raw(
                "sort_1d_pack", s1, scr, True, K_OUT, 4096, SORT_IMPL_BASE, out=pair_buf
            )
        merge_in = al.insert_slice(
            merge_in, pair_buf, (LIST_WORDS,), (LIST_WORDS,), (1,)
        )
        merged = tl.zeros([2 * LIST_WORDS], dtype=tl.float32)
        consumed = tl.zeros([4], dtype=tl.int32)
        merged, consumed = tle.dsa.ascend.raw(
            "merge_exhaust_sort4",
            merge_in,
            2,
            0,
            K_OUT,
            2 * K_OUT,
            3 * K_OUT,
            K_OUT,
            K_OUT,
            0,
            0,
            out=[merged, consumed],
        )
        tp = al.extract_slice(merged, (0,), (LIST_WORDS,), (1,))
        vals = tl.zeros([K_OUT], dtype=tl.float32)
        ids = tl.zeros([K_OUT], dtype=tl.int32)
        vals, ids = tle.dsa.ascend.raw("unpack_sort", tp, K_OUT, out=[vals, ids])
        tl.store(
            OutIndices + row_out + k_i, tl.where(k_i < valid, ids, -1), mask=out_mask
        )
        if RETURN_VALUE:
            valid_vals = tl.where(k_i < valid, vals, -float("inf")).to(
                OutValues.dtype.element_ty
            )
            tl.store(OutValues + row_out + k_i, valid_vals, mask=out_mask)


@triton.jit(
    do_not_specialize=["num_requests", "WIDTH", "GROUPS", "row_base", "group_base"]
)
def _sort_4096_pairs_ascend_tle(
    Scores,
    QEnd,
    KMeta,
    Proposals,
    CutoffVal,
    CutoffIdx,
    num_requests,
    WIDTH: tl.int64,
    GROUPS,
    KEEP: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    MASK_CUTOFF: tl.constexpr,
    row_base,
    group_base,
):
    """Sort 4096-score tiles into packed score/index pairs via TLE ``sort_1d_pack``."""
    SPAN: tl.constexpr = 4096
    LIST_WORDS: tl.constexpr = 2 * KEEP
    USE_S4096_SMALLK: tl.constexpr = (KEEP > 128) and (KEEP <= 512)
    SCR4_WORDS: tl.constexpr = (16 * KEEP + 4096) if USE_S4096_SMALLK else (4 * SPAN)
    row = tl.program_id(0) + row_base
    group = tl.program_id(1) + group_base
    valid = tl.minimum(
        WIDTH.to(tl.int32),
        _row_valid_len(row, QEnd, KMeta, num_requests, SPARSE_MODE, IS_PAGED),
    )
    seg_begin = group * SPAN
    run_tile = (
        (valid > 4096 and seg_begin < valid) if MASK_CUTOFF else (seg_begin < valid)
    )
    if run_tile:
        rem = valid - seg_begin
        pairs = tl.zeros([LIST_WORDS], dtype=tl.float32)
        if KEEP <= 2048 and not MASK_CUTOFF:
            if rem <= 2048:
                cols2 = seg_begin + tl.arange(0, 2048)
                sc2 = tl.load(
                    Scores + row.to(tl.int64) * WIDTH + cols2,
                    mask=(cols2 < WIDTH) & (cols2 < valid),
                    other=float("-inf"),
                )
                scr2 = tl.zeros([4 * 2048], dtype=tl.float32)
                pairs = tle.dsa.ascend.raw(
                    "sort_1d_pack",
                    sc2,
                    scr2,
                    True,
                    KEEP,
                    seg_begin,
                    SORT_IMPL_BASE,
                    out=pairs,
                )
            else:
                cols4 = seg_begin + tl.arange(0, SPAN)
                sc4 = tl.load(
                    Scores + row.to(tl.int64) * WIDTH + cols4,
                    mask=(cols4 < WIDTH) & (cols4 < valid),
                    other=float("-inf"),
                )
                scr4 = tl.zeros([SCR4_WORDS], dtype=tl.float32)
                if USE_S4096_SMALLK:
                    pairs = tle.dsa.ascend.raw(
                        "sort_1d_pack",
                        sc4,
                        scr4,
                        True,
                        KEEP,
                        seg_begin,
                        SORT_IMPL_S4096_K129_512,
                        out=pairs,
                    )
                else:
                    pairs = tle.dsa.ascend.raw(
                        "sort_1d_pack",
                        sc4,
                        scr4,
                        True,
                        KEEP,
                        seg_begin,
                        SORT_IMPL_BASE,
                        out=pairs,
                    )
        else:
            cols = seg_begin + tl.arange(0, SPAN)
            sc = tl.load(
                Scores + row.to(tl.int64) * WIDTH + cols,
                mask=(cols < WIDTH) & (cols < valid),
                other=float("-inf"),
            )
            if MASK_CUTOFF:
                c_val = tl.load(CutoffVal + row)
                c_idx = tl.load(CutoffIdx + row)
                already_emitted = (sc > c_val) | ((sc == c_val) & (cols <= c_idx))
                sc = tl.where(already_emitted, float("-inf"), sc)
            scratch = tl.zeros([SCR4_WORDS], dtype=tl.float32)
            if USE_S4096_SMALLK:
                pairs = tle.dsa.ascend.raw(
                    "sort_1d_pack",
                    sc,
                    scratch,
                    True,
                    KEEP,
                    seg_begin,
                    SORT_IMPL_S4096_K129_512,
                    out=pairs,
                )
            else:
                pairs = tle.dsa.ascend.raw(
                    "sort_1d_pack",
                    sc,
                    scratch,
                    True,
                    KEEP,
                    seg_begin,
                    SORT_IMPL_BASE,
                    out=pairs,
                )
        out_off = (row.to(tl.int64) * GROUPS + group) * LIST_WORDS + tl.arange(
            0, LIST_WORDS
        )
        tl.store(Proposals + out_off, pairs)


@triton.jit(
    do_not_specialize=[
        "num_requests",
        "IN_GROUPS",
        "OUT_GROUPS",
        "row_base",
        "group_base",
    ]
)
def _merge_pairs_ascend_tle(
    InProposals,
    QEnd,
    KMeta,
    OutProposals,
    OutIndices,
    OutValues,
    num_requests,
    IN_GROUPS,
    OUT_GROUPS,
    ROUND: tl.constexpr,
    INPUT_SPAN: tl.constexpr,
    KEEP: tl.constexpr,
    MERGE_WAYS: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    OUTPUT_INDICES: tl.constexpr,
    SPARSE_COUNT: tl.constexpr,
    RETURN_VALUE: tl.constexpr,
    OUT_OFFSET: tl.constexpr,
    WRITE_LEN: tl.constexpr,
    row_base,
    group_base,
):
    """Merge 2 or 4 sorted packed-pair lists in UB, fusing ``unpack_sort`` on final round."""
    LIST_WORDS: tl.constexpr = 2 * KEEP
    MERGE_WORDS: tl.constexpr = MERGE_WAYS * LIST_WORDS
    EFF_WRITE: tl.constexpr = SPARSE_COUNT if WRITE_LEN == 0 else WRITE_LEN
    row = tl.program_id(0) + row_base
    out_group = tl.program_id(1) + group_base
    valid = _row_valid_len(row, QEnd, KMeta, num_requests, SPARSE_MODE, IS_PAGED)
    rem_valid = tl.maximum(0, valid - OUT_OFFSET)
    valid_lists = (
        0
        if (OUT_OFFSET > 0 and rem_valid <= 0)
        else tl.cdiv(tl.maximum(valid, 0), INPUT_SPAN)
    )
    for _ in tl.static_range(ROUND):
        valid_lists = tl.cdiv(valid_lists, MERGE_WAYS)
    group_begin = out_group * MERGE_WAYS
    active_ways = tl.maximum(0, tl.minimum(MERGE_WAYS, valid_lists - group_begin))
    out_off = (row.to(tl.int64) * OUT_GROUPS + out_group) * LIST_WORDS + tl.arange(
        0, LIST_WORDS
    )
    row_out = row.to(tl.int64) * SPARSE_COUNT + OUT_OFFSET
    k_i = tl.arange(0, KEEP)
    out_mask = k_i < EFF_WRITE
    if active_ways == 0:
        if OUTPUT_INDICES:
            tl.store(OutIndices + row_out + k_i, -1, mask=out_mask)
            if RETURN_VALUE:
                neg_inf = tl.full([KEEP], -float("inf"), dtype=tl.float32).to(
                    OutValues.dtype.element_ty
                )
                tl.store(OutValues + row_out + k_i, neg_inf, mask=out_mask)
        else:
            tl.store(
                OutProposals + out_off,
                tl.full([LIST_WORDS], float("-inf"), tl.float32),
            )
    elif active_ways == 1:
        single_off = (
            row.to(tl.int64) * IN_GROUPS + group_begin
        ) * LIST_WORDS + tl.arange(0, LIST_WORDS)
        single_pairs = tl.load(InProposals + single_off)
        if OUTPUT_INDICES:
            vals = tl.zeros([KEEP], dtype=tl.float32)
            ids = tl.zeros([KEEP], dtype=tl.int32)
            vals, ids = tle.dsa.ascend.raw(
                "unpack_sort", single_pairs, KEEP, out=[vals, ids]
            )
            tl.store(
                OutIndices + row_out + k_i,
                tl.where(k_i < rem_valid, ids, -1),
                mask=out_mask,
            )
            if RETURN_VALUE:
                valid_vals = tl.where(k_i < rem_valid, vals, -float("inf")).to(
                    OutValues.dtype.element_ty
                )
                tl.store(OutValues + row_out + k_i, valid_vals, mask=out_mask)
        else:
            tl.store(OutProposals + out_off, single_pairs)
    else:
        buf_lanes = tl.arange(0, MERGE_WORDS)
        merge_off = (
            row.to(tl.int64) * IN_GROUPS + group_begin
        ) * LIST_WORDS + buf_lanes
        merge_input = tl.load(
            InProposals + merge_off,
            mask=buf_lanes < active_ways * LIST_WORDS,
            other=float("-inf"),
        )
        merged_pairs = tl.zeros([MERGE_WORDS], dtype=tl.float32)
        consumed = tl.zeros([4], dtype=tl.int32)
        if MERGE_WAYS == 2:
            merged_pairs, consumed = tle.dsa.ascend.raw(
                "merge_exhaust_sort4",
                merge_input,
                2,
                0,
                KEEP,
                2 * KEEP,
                3 * KEEP,
                KEEP,
                KEEP,
                0,
                0,
                out=[merged_pairs, consumed],
            )
            produced = al.get_element(consumed, (0,)) + al.get_element(consumed, (1,))
        else:
            merged_pairs, consumed = tle.dsa.ascend.raw(
                "merge_exhaust_sort4",
                merge_input,
                active_ways,
                0,
                KEEP,
                2 * KEEP,
                3 * KEEP,
                KEEP,
                tl.where(active_ways > 1, KEEP, 0),
                tl.where(active_ways > 2, KEEP, 0),
                tl.where(active_ways > 3, KEEP, 0),
                out=[merged_pairs, consumed],
            )
            produced = (
                al.get_element(consumed, (0,))
                + al.get_element(consumed, (1,))
                + al.get_element(consumed, (2,))
                + al.get_element(consumed, (3,))
            )
        top_pairs = al.extract_slice(merged_pairs, (0,), (LIST_WORDS,), (1,))
        top_pairs = tl.where(
            tl.arange(0, LIST_WORDS) < 2 * produced, top_pairs, float("-inf")
        )
        if OUTPUT_INDICES:
            vals = tl.zeros([KEEP], dtype=tl.float32)
            ids = tl.zeros([KEEP], dtype=tl.int32)
            vals, ids = tle.dsa.ascend.raw(
                "unpack_sort", top_pairs, KEEP, out=[vals, ids]
            )
            tl.store(
                OutIndices + row_out + k_i,
                tl.where(k_i < rem_valid, ids, -1),
                mask=out_mask,
            )
            if RETURN_VALUE:
                valid_vals = tl.where(k_i < rem_valid, vals, -float("inf")).to(
                    OutValues.dtype.element_ty
                )
                tl.store(OutValues + row_out + k_i, valid_vals, mask=out_mask)
        else:
            tl.store(OutProposals + out_off, top_pairs)


@triton.jit(do_not_specialize=["num_requests", "row_base"])
def _unpack_pairs_ascend_tle(
    Proposals,
    QEnd,
    KMeta,
    OutIndices,
    OutValues,
    CutoffVal,
    CutoffIdx,
    num_requests,
    KEEP: tl.constexpr,
    SPARSE_COUNT: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    RETURN_VALUE: tl.constexpr,
    OUT_OFFSET: tl.constexpr,
    WRITE_LEN: tl.constexpr,
    SAVE_CUTOFF: tl.constexpr,
    row_base,
):
    """Unpack final sorted pairs into ``OutIndices`` (and optional ``OutValues`` / cutoff)."""
    LIST_WORDS: tl.constexpr = 2 * KEEP
    EFF_WRITE: tl.constexpr = SPARSE_COUNT if WRITE_LEN == 0 else WRITE_LEN
    row = tl.program_id(0) + row_base
    valid = _row_valid_len(row, QEnd, KMeta, num_requests, SPARSE_MODE, IS_PAGED)
    rem_valid = tl.maximum(0, valid - OUT_OFFSET)
    row_out = row.to(tl.int64) * SPARSE_COUNT + OUT_OFFSET
    k_i = tl.arange(0, KEEP)
    out_mask = k_i < EFF_WRITE
    if rem_valid <= 0:
        tl.store(OutIndices + row_out + k_i, -1, mask=out_mask)
        if RETURN_VALUE:
            neg_inf = tl.full([KEEP], -float("inf"), dtype=tl.float32).to(
                OutValues.dtype.element_ty
            )
            tl.store(OutValues + row_out + k_i, neg_inf, mask=out_mask)
    else:
        top_pairs = tl.load(
            Proposals + row.to(tl.int64) * LIST_WORDS + tl.arange(0, LIST_WORDS)
        )
        vals = tl.zeros([KEEP], dtype=tl.float32)
        ids = tl.zeros([KEEP], dtype=tl.int32)
        vals, ids = tle.dsa.ascend.raw("unpack_sort", top_pairs, KEEP, out=[vals, ids])
        tl.store(
            OutIndices + row_out + k_i,
            tl.where(k_i < rem_valid, ids, -1),
            mask=out_mask,
        )
        if RETURN_VALUE:
            valid_vals = tl.where(k_i < rem_valid, vals, -float("inf")).to(
                OutValues.dtype.element_ty
            )
            tl.store(OutValues + row_out + k_i, valid_vals, mask=out_mask)
        if SAVE_CUTOFF:
            tl.store(CutoffVal + row, al.get_element(vals, (KEEP - 1,)))
            tl.store(CutoffIdx + row, al.get_element(ids, (KEEP - 1,)))


@triton.jit(do_not_specialize=["num_requests", "ROWS", "WIDTH", "GROUPS"])
def _sort_2048_pairs_compact_ascend_tle(
    Scores,
    QEnd,
    KMeta,
    Proposals,
    num_requests,
    ROWS,
    WIDTH: tl.int64,
    GROUPS,
    KEEP: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
):
    """Compact 1D 2048-span TopK stage1 for small batches fitting one 40-AIV wave."""
    SPAN: tl.constexpr = 2048
    LIST_WORDS: tl.constexpr = 2 * KEEP
    tid = tl.program_id(0)
    rem_t = tid
    row = 0
    req = 0
    q_end = tl.load(QEnd)
    k_start = 0
    k_len = tl.load(KMeta)
    group = 0
    valid = 0
    found = 0
    while row < ROWS and found == 0:
        while req < num_requests - 1 and row >= q_end:
            req += 1
            q_end = tl.load(QEnd + req)
            if IS_PAGED:
                k_len = tl.load(KMeta + req)
            else:
                k_start = tl.load(KMeta + req - 1)
                k_len = tl.load(KMeta + req) - k_start
        v_r = (
            tl.maximum(0, k_len - (q_end - row) + 1)
            if SPARSE_MODE == 3
            else tl.maximum(0, k_len)
        )
        g_r = tl.cdiv(v_r, SPAN)
        if rem_t < g_r:
            group = rem_t
            valid = v_r
            found = 1
        else:
            rem_t -= g_r
            row += 1
    if found != 0:
        seg_begin = group * SPAN
        cols = seg_begin + tl.arange(0, SPAN)
        sc = tl.load(
            Scores + row.to(tl.int64) * WIDTH + cols,
            mask=(cols < WIDTH) & (cols < valid),
            other=float("-inf"),
        )
        scr = tl.zeros([4 * SPAN], dtype=tl.float32)
        pairs = tl.zeros([LIST_WORDS], dtype=tl.float32)
        pairs = tle.dsa.ascend.raw(
            "sort_1d_pack",
            sc,
            scr,
            True,
            KEEP,
            seg_begin,
            SORT_IMPL_BASE,
            out=pairs,
        )
        out_off = (row.to(tl.int64) * GROUPS + group) * LIST_WORDS + tl.arange(
            0, LIST_WORDS
        )
        tl.store(Proposals + out_off, pairs)


@triton.jit(do_not_specialize=["num_requests", "ROWS", "WIDTH", "GROUPS"])
def _sort_4096_pairs_compact_ascend_tle(
    Scores,
    QEnd,
    KMeta,
    Proposals,
    num_requests,
    ROWS,
    WIDTH: tl.int64,
    GROUPS,
    KEEP: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
):
    """Compact 1D variant of ``_sort_4096_pairs_ascend_tle`` launching only active groups."""
    SPAN: tl.constexpr = 4096
    LIST_WORDS: tl.constexpr = 2 * KEEP
    USE_S4096_SMALLK: tl.constexpr = (KEEP > 128) and (KEEP <= 512)
    SCR4_WORDS: tl.constexpr = (16 * KEEP + 4096) if USE_S4096_SMALLK else (4 * SPAN)
    tid = tl.program_id(0)
    rem_t = tid
    row = 0
    req = 0
    q_end = tl.load(QEnd)
    k_start = 0
    k_len = tl.load(KMeta)
    group = 0
    valid = 0
    found = 0
    while row < ROWS and found == 0:
        while req < num_requests - 1 and row >= q_end:
            req += 1
            q_end = tl.load(QEnd + req)
            if IS_PAGED:
                k_len = tl.load(KMeta + req)
            else:
                k_start = tl.load(KMeta + req - 1)
                k_len = tl.load(KMeta + req) - k_start
        v_r = (
            tl.maximum(0, k_len - (q_end - row) + 1)
            if SPARSE_MODE == 3
            else tl.maximum(0, k_len)
        )
        g_r = tl.cdiv(v_r, SPAN)
        if rem_t < g_r:
            group = rem_t
            valid = v_r
            found = 1
        else:
            rem_t -= g_r
            row += 1
    if found != 0:
        seg_begin = group * SPAN
        rem = valid - seg_begin
        pairs = tl.zeros([LIST_WORDS], dtype=tl.float32)
        if KEEP <= 2048 and rem <= 2048:
            cols2 = seg_begin + tl.arange(0, 2048)
            sc2 = tl.load(
                Scores + row.to(tl.int64) * WIDTH + cols2,
                mask=(cols2 < WIDTH) & (cols2 < valid),
                other=float("-inf"),
            )
            scr2 = tl.zeros([4 * 2048], dtype=tl.float32)
            pairs = tle.dsa.ascend.raw(
                "sort_1d_pack",
                sc2,
                scr2,
                True,
                KEEP,
                seg_begin,
                SORT_IMPL_BASE,
                out=pairs,
            )
        else:
            cols4 = seg_begin + tl.arange(0, SPAN)
            sc4 = tl.load(
                Scores + row.to(tl.int64) * WIDTH + cols4,
                mask=(cols4 < WIDTH) & (cols4 < valid),
                other=float("-inf"),
            )
            scr4 = tl.zeros([SCR4_WORDS], dtype=tl.float32)
            if USE_S4096_SMALLK:
                pairs = tle.dsa.ascend.raw(
                    "sort_1d_pack",
                    sc4,
                    scr4,
                    True,
                    KEEP,
                    seg_begin,
                    SORT_IMPL_S4096_K129_512,
                    out=pairs,
                )
            else:
                pairs = tle.dsa.ascend.raw(
                    "sort_1d_pack",
                    sc4,
                    scr4,
                    True,
                    KEEP,
                    seg_begin,
                    SORT_IMPL_BASE,
                    out=pairs,
                )
        out_off = (row.to(tl.int64) * GROUPS + group) * LIST_WORDS + tl.arange(
            0, LIST_WORDS
        )
        tl.store(Proposals + out_off, pairs)


def _count_active_sort_tasks(host_ends, host_lengths, sparse_mode, span=4096):
    total = 0
    prev_q = 0
    for q_end_v, k_len_v in zip(host_ends, host_lengths):
        ql = q_end_v - prev_q
        if ql > 0 and k_len_v > 0:
            for r in range(prev_q, q_end_v):
                v_r = (k_len_v - (q_end_v - r) + 1) if sparse_mode == 3 else k_len_v
                if v_r > 0:
                    total += triton.cdiv(v_r, span)
        prev_q = q_end_v
    return total


def _run_tle_topk_pass(
    scores,
    ends,
    key_meta,
    out_indices,
    out_values,
    *,
    num_requests,
    keep,
    sparse_count,
    sparse_mode,
    is_paged,
    return_value,
    out_offset=0,
    write_len=0,
    mask_cutoff=False,
    save_cutoff=False,
    cutoff_val=None,
    cutoff_idx=None,
    host_ends=None,
    host_lengths=None,
):
    rows, width = scores.shape
    device = scores.device
    tle_options = dict(_COMPILER_OPTIONS, multibuffer=False)
    val_out_ptr = out_values if return_value else out_indices
    cval_ptr = cutoff_val if cutoff_val is not None else scores
    cidx_ptr = cutoff_idx if cutoff_idx is not None else out_indices

    # For small batches whose 2048-span active groups fit in a single AIV wave (<= 2*cores)
    # without increasing the number of 4-way merge rounds vs 4096-span, halving the sort span
    # cuts sort_1d_pack latency nearly in half (~5 us vs ~9 us).
    span = 4096
    use_compact_2048 = False
    active_2048 = 0
    if (
        keep <= 2048
        and not mask_cutoff
        and host_ends is not None
        and host_lengths is not None
        and rows <= 32
    ):
        g_2048 = triton.cdiv(width, 2048)
        g_4096 = triton.cdiv(width, 4096)
        rounds_2048 = 0
        tmp_g = g_2048
        while tmp_g > 1:
            tmp_g = triton.cdiv(tmp_g, 4)
            rounds_2048 += 1
        rounds_4096 = 0
        tmp_g = g_4096
        while tmp_g > 1:
            tmp_g = triton.cdiv(tmp_g, 4)
            rounds_4096 += 1
        if rounds_2048 <= rounds_4096:
            device_index = device.index if device.index is not None else 0
            num_aiv = 2 * int(
                triton.runtime.driver.active.utils.get_device_properties(device_index)[
                    "num_aicore"
                ]
            )
            active_2048 = _count_active_sort_tasks(
                host_ends, host_lengths, sparse_mode, span=2048
            )
            if 0 < active_2048 <= num_aiv:
                span = 2048
                use_compact_2048 = True

    groups = triton.cdiv(width, span)
    proposals = torch.empty(
        (rows, groups, 2 * keep), dtype=torch.float32, device=device
    )
    if use_compact_2048:
        _sort_2048_pairs_compact_ascend_tle[(active_2048,)](
            scores,
            ends,
            key_meta,
            proposals,
            num_requests,
            rows,
            width,
            groups,
            KEEP=keep,
            SPARSE_MODE=sparse_mode,
            IS_PAGED=is_paged,
            **tle_options,
        )
    else:
        use_compact = False
        if (
            not mask_cutoff
            and host_ends is not None
            and host_lengths is not None
            and rows <= 64
            and groups > 1
        ):
            device_index = device.index if device.index is not None else 0
            num_aiv = 2 * int(
                triton.runtime.driver.active.utils.get_device_properties(device_index)[
                    "num_aicore"
                ]
            )
            if rows * groups > num_aiv:
                active_tasks = _count_active_sort_tasks(
                    host_ends, host_lengths, sparse_mode, span=span
                )
                if 0 < active_tasks < rows * groups and active_tasks <= 65535:
                    _sort_4096_pairs_compact_ascend_tle[(active_tasks,)](
                        scores,
                        ends,
                        key_meta,
                        proposals,
                        num_requests,
                        rows,
                        width,
                        groups,
                        KEEP=keep,
                        SPARSE_MODE=sparse_mode,
                        IS_PAGED=is_paged,
                        **tle_options,
                    )
                    use_compact = True
        if not use_compact:
            launch_plain_tasks(
                _sort_4096_pairs_ascend_tle,
                (rows, groups),
                (
                    scores,
                    ends,
                    key_meta,
                    proposals,
                    cval_ptr,
                    cidx_ptr,
                    num_requests,
                    width,
                    groups,
                    keep,
                    sparse_mode,
                    is_paged,
                    mask_cutoff,
                ),
                tle_options,
            )
    merge_ways = 4 if keep <= 2048 else 2
    fuse_final = (keep <= 2048) and (not save_cutoff)
    merge_round = 0
    while groups > 1:
        next_groups = triton.cdiv(groups, merge_ways)
        final_round = next_groups == 1
        do_fuse = final_round and fuse_final
        next_proposals = (
            proposals
            if do_fuse
            else torch.empty(
                (rows, next_groups, 2 * keep), dtype=torch.float32, device=device
            )
        )
        launch_plain_tasks(
            _merge_pairs_ascend_tle,
            (rows, next_groups),
            (
                proposals,
                ends,
                key_meta,
                next_proposals,
                out_indices,
                val_out_ptr,
                num_requests,
                groups,
                next_groups,
                merge_round,
                span,
                keep,
                merge_ways,
                sparse_mode,
                is_paged,
                do_fuse,
                sparse_count,
                return_value,
                out_offset,
                write_len,
            ),
            tle_options,
        )
        if do_fuse:
            return
        proposals = next_proposals
        groups = next_groups
        merge_round += 1

    launch_plain_tasks(
        _unpack_pairs_ascend_tle,
        (rows,),
        (
            proposals,
            ends,
            key_meta,
            out_indices,
            val_out_ptr,
            cval_ptr,
            cidx_ptr,
            num_requests,
            keep,
            sparse_count,
            sparse_mode,
            is_paged,
            return_value,
            out_offset,
            write_len,
            save_cutoff,
        ),
        tle_options,
    )


def _select_topk_ascend_tle_long(
    scores,
    ends,
    key_meta,
    out_indices,
    out_values,
    *,
    num_requests,
    active_max,
    sparse_count,
    sparse_mode,
    is_paged,
    return_value,
    host_ends=None,
    host_lengths=None,
):
    if sparse_count <= 4096:
        keep = max(64, triton.next_power_of_2(sparse_count))
        _run_tle_topk_pass(
            scores,
            ends,
            key_meta,
            out_indices,
            out_values,
            num_requests=num_requests,
            keep=keep,
            sparse_count=sparse_count,
            sparse_mode=sparse_mode,
            is_paged=is_paged,
            return_value=return_value,
            host_ends=host_ends,
            host_lengths=host_lengths,
        )
        return

    # 4096 < sparse_count <= 8192: exact two-pass PR #1065 TopK using (cutoff_val, cutoff_idx)
    # UB predicate masking (matching sort_1d_pack & merge_exhaust_sort4 smaller-index tie-break).
    rows = scores.shape[0]
    device = scores.device
    cutoff_val = torch.empty((rows,), dtype=torch.float32, device=device)
    cutoff_idx = torch.empty((rows,), dtype=torch.int32, device=device)
    _run_tle_topk_pass(
        scores,
        ends,
        key_meta,
        out_indices,
        out_values,
        num_requests=num_requests,
        keep=4096,
        sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        is_paged=is_paged,
        return_value=return_value,
        out_offset=0,
        write_len=4096,
        mask_cutoff=False,
        save_cutoff=True,
        cutoff_val=cutoff_val,
        cutoff_idx=cutoff_idx,
        host_ends=host_ends,
        host_lengths=host_lengths,
    )
    rem_k = sparse_count - 4096
    keep2 = max(64, triton.next_power_of_2(rem_k))
    if active_max <= 4096:
        tle_options = dict(_COMPILER_OPTIONS, multibuffer=False)
        val_out_ptr = out_values if return_value else out_indices
        launch_plain_tasks(
            _unpack_pairs_ascend_tle,
            (rows,),
            (
                scores,
                ends,
                key_meta,
                out_indices,
                val_out_ptr,
                cutoff_val,
                cutoff_idx,
                num_requests,
                keep2,
                sparse_count,
                sparse_mode,
                is_paged,
                return_value,
                4096,
                rem_k,
                False,
            ),
            tle_options,
        )
        return
    _run_tle_topk_pass(
        scores,
        ends,
        key_meta,
        out_indices,
        out_values,
        num_requests=num_requests,
        keep=keep2,
        sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        is_paged=is_paged,
        return_value=return_value,
        out_offset=4096,
        write_len=rem_k,
        mask_cutoff=True,
        save_cutoff=False,
        cutoff_val=cutoff_val,
        cutoff_idx=cutoff_idx,
    )


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qn",
        "stride_kbn",
        "stride_wt",
        "stride_score_row",
        "stride_block_table_b",
        "REQ_NUM",
        "TOTAL_UNITS",
    ]
)
def lightning_indexer_tnd_pa_persistent_splitk_q1_scores_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    wsp_ptr,
    scores_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    block_table_ptr,
    stride_qt,
    stride_qn,
    stride_kbn,
    stride_wt,
    stride_score_row: tl.int64,
    stride_block_table_b,
    REQ_NUM,
    TOTAL_UNITS,
    query_head_num: tl.constexpr,
    head_dim: tl.constexpr,
    K_TILE: tl.constexpr = 128,
    C_TILE: tl.constexpr = 4,
    MB: tl.constexpr = 2,
    H_REAL: tl.constexpr = 0,
    IS_PAGED: tl.constexpr = True,
    SPARSE_MODE: tl.constexpr = 3,
):
    """Persistent multi-buffered work-balanced split-K MIX scorer for Q_TILE=1 (dual-AIV split)."""
    REAL_H: tl.constexpr = query_head_num if H_REAL == 0 else H_REAL
    N_TILE: tl.constexpr = 16
    wsp_nstride: tl.constexpr = K_TILE * C_TILE
    HALF_C: tl.constexpr = C_TILE // 2
    VEC_SPAN: tl.constexpr = wsp_nstride // 2
    HALF_MSTRIDE: tl.constexpr = query_head_num * VEC_SPAN
    wsp_slot_stride: tl.constexpr = query_head_num * wsp_nstride
    n_step: tl.constexpr = query_head_num // N_TILE

    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    base_u = TOTAL_UNITS // num_cores
    rem_u = TOTAL_UNITS % num_cores
    u_start = core_id * base_u + tl.minimum(core_id, rem_u)
    u_count = base_u + tl.where(core_id < rem_u, 1, 0)
    u_end = u_start + u_count

    for i in tl.static_range(MB):
        al.sync_block_set("vector", "cube", i, pipe.PIPE_MTE2, pipe.PIPE_FIX)

    # Seek to starting active (req, tile, k_g) for u_start.
    u_rem = u_start
    req = 0
    q_prev = 0
    q_end = tl.load(seq_lens_q_ptr)
    k_start = 0
    key_len = tl.load(seq_lens_k_ptr)
    tile = 0
    k_g = 0
    found = 0
    while req < REQ_NUM and found == 0 and u_count > 0:
        ql = q_end - q_prev
        if ql > 0 and key_len > 0:
            mv0 = (key_len - ql + 1) if SPARSE_MODE == 3 else key_len
            ng0 = tl.cdiv(tl.maximum(0, mv0), wsp_nstride)
            mv_last = key_len
            ng_last = tl.cdiv(tl.maximum(0, mv_last), wsp_nstride)
            if ng0 == ng_last:
                req_units = ql * ng0
                if u_rem < req_units:
                    tile = u_rem // ng0
                    k_g = u_rem % ng0
                    found = 1
                else:
                    u_rem -= req_units
            else:
                ti = 0
                while ti < ql and found == 0:
                    mv_ti = (key_len - (ql - ti) + 1) if SPARSE_MODE == 3 else key_len
                    ng_ti = tl.cdiv(tl.maximum(0, mv_ti), wsp_nstride)
                    if u_rem < ng_ti:
                        tile = ti
                        k_g = u_rem
                        found = 1
                    else:
                        u_rem -= ng_ti
                        ti += 1
        if found == 0:
            req += 1
            if req < REQ_NUM:
                q_prev = q_end
                q_end = tl.load(seq_lens_q_ptr + req)
                if IS_PAGED:
                    key_len = tl.load(seq_lens_k_ptr + req)
                else:
                    k_start = tl.load(seq_lens_k_ptr + req - 1)
                    key_len = tl.load(seq_lens_k_ptr + req) - k_start

    u = u_start
    db_flag = 0
    q_lanes = tl.arange(0, query_head_num)
    dims = tl.arange(0, head_dim)
    qk_store_base = (q_lanes * VEC_SPAN)[:, None] + tl.arange(0, K_TILE)[None, :]
    in_lanes = tl.arange(0, N_TILE * VEC_SPAN)
    vec_lanes = tl.arange(0, VEC_SPAN)
    sub_id = al.sub_vec_id()
    while u < u_end:
        row = q_prev + tile
        valid = (key_len - (q_end - row) + 1) if SPARSE_MODE == 3 else key_len
        k_blk_cnt = tl.cdiv(valid, K_TILE)
        n_groups = tl.cdiv(k_blk_cnt, C_TILE)
        tile_k_end = tl.minimum(n_groups, k_g + (u_end - u))

        if REAL_H == query_head_num:
            q = tl.load(
                q_ptr + row * stride_qt + (q_lanes * stride_qn)[:, None] + dims[None, :]
            )
            w = tl.load(weights_ptr + row * stride_wt + q_lanes).to(tl.float32)
        else:
            q = tl.load(
                q_ptr
                + row * stride_qt
                + (q_lanes * stride_qn)[:, None]
                + dims[None, :],
                mask=(q_lanes < REAL_H)[:, None],
                other=0.0,
            )
            w = tl.load(
                weights_ptr + row * stride_wt + q_lanes,
                mask=q_lanes < REAL_H,
                other=0.0,
            ).to(tl.float32)

        w0 = al.extract_slice(w, (0,), (N_TILE,), (1,))[:, None]
        if n_step >= 2:
            w1 = al.extract_slice(w, (N_TILE,), (N_TILE,), (1,))[:, None]
        if n_step >= 3:
            w2 = al.extract_slice(w, (2 * N_TILE,), (N_TILE,), (1,))[:, None]
        if n_step >= 4:
            w3 = al.extract_slice(w, (3 * N_TILE,), (N_TILE,), (1,))[:, None]

        for k_g_i in range(k_g, tile_k_end):
            slot = db_flag % MB
            core_offset = (core_id * MB + slot) * wsp_slot_stride
            k_t = k_g_i * C_TILE
            remain = k_blk_cnt - k_t
            k_itr = C_TILE if remain >= C_TILE else remain
            al.sync_block_wait("vector", "cube", slot, pipe.PIPE_MTE2, pipe.PIPE_FIX)
            for k_i in tl.static_range(C_TILE):
                if k_i < k_itr:
                    if IS_PAGED:
                        block = tl.load(
                            block_table_ptr + req * stride_block_table_b + k_t + k_i
                        )
                        k_block_ptr = tl.make_block_ptr(
                            base=k_ptr + block * stride_kbn,
                            shape=(K_TILE, head_dim),
                            strides=(head_dim, 1),
                            offsets=(0, 0),
                            block_shape=(K_TILE, head_dim),
                            order=(1, 0),
                        )
                        k_blk = tl.load(k_block_ptr)
                    else:
                        k_off = (k_t + k_i) * K_TILE
                        k_rem = key_len - k_off
                        k_block_ptr = tl.make_block_ptr(
                            base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                            shape=(k_rem, head_dim),
                            strides=(head_dim, 1),
                            offsets=(0, 0),
                            block_shape=(K_TILE, head_dim),
                            order=(1, 0),
                        )
                        k_blk = tl.load(
                            k_block_ptr, boundary_check=(0,), padding_option="zero"
                        )
                    qk = libdevice.relu(tl.dot(q, tl.trans(k_blk)))
                    half_id: tl.constexpr = k_i // HALF_C
                    local_ki: tl.constexpr = k_i % HALF_C
                    tl.store(
                        wsp_ptr
                        + core_offset
                        + half_id * HALF_MSTRIDE
                        + local_ki * K_TILE
                        + qk_store_base,
                        qk,
                    )
            al.sync_block_set("cube", "vector", slot, pipe.PIPE_FIX, pipe.PIPE_MTE2)
            al.sync_block_wait("cube", "vector", slot, pipe.PIPE_FIX, pipe.PIPE_MTE2)
            if k_itr > sub_id * HALF_C:
                in_offset = core_offset + sub_id * HALF_MSTRIDE + in_lanes
                qk_slice = tl.load(wsp_ptr + in_offset)
                qk_scale = tl.reshape(qk_slice, (N_TILE, VEC_SPAN)) * w0
                if n_step >= 2:
                    qk_slice = tl.load(wsp_ptr + in_offset + N_TILE * VEC_SPAN)
                    qk_scale += tl.reshape(qk_slice, (N_TILE, VEC_SPAN)) * w1
                if n_step >= 3:
                    qk_slice = tl.load(wsp_ptr + in_offset + 2 * N_TILE * VEC_SPAN)
                    qk_scale += tl.reshape(qk_slice, (N_TILE, VEC_SPAN)) * w2
                if n_step >= 4:
                    qk_slice = tl.load(wsp_ptr + in_offset + 3 * N_TILE * VEC_SPAN)
                    qk_scale += tl.reshape(qk_slice, (N_TILE, VEC_SPAN)) * w3
                lanes = (k_t + sub_id * HALF_C) * K_TILE + vec_lanes
                scores = tl.where(lanes < valid, tl.sum(qk_scale, 0), float("-inf"))
                tl.store(scores_ptr + row * stride_score_row + lanes, scores)
            al.sync_block_set("vector", "cube", slot, pipe.PIPE_MTE2, pipe.PIPE_FIX)
            db_flag += 1

        u += tile_k_end - k_g
        k_g = 0
        if u < u_end:
            tile += 1
            advanced = 0
            while req < REQ_NUM and advanced == 0:
                ql = q_end - q_prev
                while tile < ql and advanced == 0:
                    mv_chk = (
                        (key_len - (ql - tile) + 1) if SPARSE_MODE == 3 else key_len
                    )
                    if mv_chk > 0:
                        advanced = 1
                    else:
                        tile += 1
                if advanced == 0:
                    req += 1
                    tile = 0
                    if req < REQ_NUM:
                        q_prev = q_end
                        q_end = tl.load(seq_lens_q_ptr + req)
                        if IS_PAGED:
                            key_len = tl.load(seq_lens_k_ptr + req)
                        else:
                            k_start = tl.load(seq_lens_k_ptr + req - 1)
                            key_len = tl.load(seq_lens_k_ptr + req) - k_start

    for i in tl.static_range(MB):
        al.sync_block_wait("vector", "cube", i, pipe.PIPE_MTE2, pipe.PIPE_FIX)


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qn",
        "stride_kbn",
        "stride_wt",
        "stride_score_row",
        "stride_block_table_b",
        "REQ_NUM",
        "TOTAL_T",
        "TOTAL_UNITS",
    ]
)
def lightning_indexer_tnd_pa_persistent_splitk_scores_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    wsp_ptr,
    scores_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    block_table_ptr,
    stride_qt,
    stride_qn,
    stride_kbn,
    stride_wt,
    stride_score_row: tl.int64,
    stride_block_table_b,
    REQ_NUM,
    TOTAL_T,
    TOTAL_UNITS,
    query_head_num: tl.constexpr,
    head_dim: tl.constexpr,
    Q_TILE: tl.constexpr = 4,
    K_TILE: tl.constexpr = 128,
    C_TILE: tl.constexpr = 4,
    MB: tl.constexpr = 2,
    MERGE_QUERY_DOT: tl.constexpr = False,
    IS_PAGED: tl.constexpr = True,
    SPARSE_MODE: tl.constexpr = 3,
):
    """Persistent multi-buffered work-balanced split-K MIX scorer for Q_TILE in {2, 4, 8}."""
    T_TILE: tl.constexpr = Q_TILE if MERGE_QUERY_DOT else Q_TILE // 2
    N_TILE: tl.constexpr = 16
    wsp_nstride: tl.constexpr = K_TILE * C_TILE
    wsp_mstride: tl.constexpr = T_TILE * query_head_num * wsp_nstride
    wsp_slot_stride: tl.constexpr = Q_TILE * query_head_num * wsp_nstride
    m_coef: tl.constexpr = Q_TILE // al.sub_vec_num()
    n_step: tl.constexpr = query_head_num // N_TILE

    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    base_u = TOTAL_UNITS // num_cores
    rem_u = TOTAL_UNITS % num_cores
    u_start = core_id * base_u + tl.minimum(core_id, rem_u)
    u_count = base_u + tl.where(core_id < rem_u, 1, 0)
    u_end = u_start + u_count

    for i in tl.static_range(MB):
        al.sync_block_set("vector", "cube", i, pipe.PIPE_MTE2, pipe.PIPE_FIX)

    # Seek to starting active (req, tile, k_g) for u_start.
    u_rem = u_start
    req = 0
    q_prev = 0
    q_end = tl.load(seq_lens_q_ptr)
    k_start = 0
    key_len = tl.load(seq_lens_k_ptr)
    tile = 0
    k_g = 0
    found = 0
    while req < REQ_NUM and found == 0 and u_count > 0:
        ql = q_end - q_prev
        if ql > 0 and key_len > 0:
            n_tiles = tl.cdiv(ql, Q_TILE)
            tr0 = tl.minimum(Q_TILE, ql)
            mv0 = (key_len - ql + tr0) if SPARSE_MODE == 3 else key_len
            ng0 = tl.cdiv(tl.maximum(0, mv0), wsp_nstride)
            mv_last = key_len
            ng_last = tl.cdiv(tl.maximum(0, mv_last), wsp_nstride)
            if ng0 == ng_last:
                req_units = n_tiles * ng0
                if u_rem < req_units:
                    tile = u_rem // ng0
                    k_g = u_rem % ng0
                    found = 1
                else:
                    u_rem -= req_units
            else:
                ti = 0
                while ti < n_tiles and found == 0:
                    r_ti = q_prev + ti * Q_TILE
                    tr_ti = tl.minimum(Q_TILE, q_end - r_ti)
                    mv_ti = (
                        (key_len - (q_end - r_ti) + tr_ti)
                        if SPARSE_MODE == 3
                        else key_len
                    )
                    ng_ti = tl.cdiv(tl.maximum(0, mv_ti), wsp_nstride)
                    if u_rem < ng_ti:
                        tile = ti
                        k_g = u_rem
                        found = 1
                    else:
                        u_rem -= ng_ti
                        ti += 1
        if found == 0:
            req += 1
            if req < REQ_NUM:
                q_prev = q_end
                q_end = tl.load(seq_lens_q_ptr + req)
                if IS_PAGED:
                    key_len = tl.load(seq_lens_k_ptr + req)
                else:
                    k_start = tl.load(seq_lens_k_ptr + req - 1)
                    key_len = tl.load(seq_lens_k_ptr + req) - k_start

    u = u_start
    db_flag = 0
    q_lanes = tl.arange(0, T_TILE * query_head_num)
    dims = tl.arange(0, head_dim)
    qk_offsets_base = (q_lanes * wsp_nstride)[:, None] + tl.arange(0, K_TILE)[None, :]
    in_lanes = tl.arange(0, N_TILE * wsp_nstride)
    out_lanes = tl.arange(0, wsp_nstride)
    weight_lanes = tl.arange(0, m_coef * query_head_num)
    weight_heads = weight_lanes % query_head_num
    sub_id = al.sub_vec_id()
    while u < u_end:
        row = q_prev + tile * Q_TILE
        tile_rows = tl.minimum(Q_TILE, q_end - row)
        max_valid = (
            (key_len - (q_end - row) + tile_rows) if SPARSE_MODE == 3 else key_len
        )
        k_blk_cnt = tl.cdiv(max_valid, K_TILE)
        n_groups = tl.cdiv(k_blk_cnt, C_TILE)
        tile_k_end = tl.minimum(n_groups, k_g + (u_end - u))

        q_start_0 = tl.maximum(0, tl.minimum(row, TOTAL_T - T_TILE))
        q0 = tl.load(
            q_ptr
            + q_start_0 * stride_qt
            + (q_lanes * stride_qn)[:, None]
            + dims[None, :]
        )
        if not MERGE_QUERY_DOT:
            q_start_1 = tl.maximum(0, tl.minimum(row + T_TILE, TOTAL_T - T_TILE))
            q1 = tl.load(
                q_ptr
                + q_start_1 * stride_qt
                + (q_lanes * stride_qn)[:, None]
                + dims[None, :]
            )
            shift = tl.where(sub_id == 0, row - q_start_0, row + T_TILE - q_start_1)
        else:
            shift = row - q_start_0

        weight_rows = row + m_coef * sub_id + weight_lanes // query_head_num
        weights = tl.load(
            weights_ptr + weight_rows * stride_wt + weight_heads,
            mask=weight_rows < q_end,
            other=0.0,
        ).to(tl.float32)
        head_base = (m_coef * sub_id + shift) * query_head_num

        for k_g_i in range(k_g, tile_k_end):
            slot = db_flag % MB
            core_offset = (core_id * MB + slot) * wsp_slot_stride
            k_t = k_g_i * C_TILE
            remain = k_blk_cnt - k_t
            k_itr = C_TILE if remain >= C_TILE else remain
            al.sync_block_wait("vector", "cube", slot, pipe.PIPE_MTE2, pipe.PIPE_FIX)
            if C_TILE == 2:
                for k_i in tl.static_range(2):
                    if k_i < k_itr:
                        if IS_PAGED:
                            block = tl.load(
                                block_table_ptr + req * stride_block_table_b + k_t + k_i
                            )
                            k_block_ptr = tl.make_block_ptr(
                                base=k_ptr + block * stride_kbn,
                                shape=(K_TILE, head_dim),
                                strides=(head_dim, 1),
                                offsets=(0, 0),
                                block_shape=(K_TILE, head_dim),
                                order=(1, 0),
                            )
                            key_blk = tl.load(k_block_ptr)
                        else:
                            k_off = (k_t + k_i) * K_TILE
                            k_rem = key_len - k_off
                            k_block_ptr = tl.make_block_ptr(
                                base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                                shape=(k_rem, head_dim),
                                strides=(head_dim, 1),
                                offsets=(0, 0),
                                block_shape=(K_TILE, head_dim),
                                order=(1, 0),
                            )
                            key_blk = tl.load(
                                k_block_ptr, boundary_check=(0,), padding_option="zero"
                            )
                        qk0 = libdevice.relu(tl.dot(q0, tl.trans(key_blk)))
                        qk_offsets = qk_offsets_base + k_i * K_TILE
                        tl.store(wsp_ptr + core_offset + qk_offsets, qk0)
                        if not MERGE_QUERY_DOT:
                            qk1 = libdevice.relu(tl.dot(q1, tl.trans(key_blk)))
                            tl.store(
                                wsp_ptr + core_offset + wsp_mstride + qk_offsets, qk1
                            )
            else:
                for k_i in range(k_itr):
                    if IS_PAGED:
                        block = tl.load(
                            block_table_ptr + req * stride_block_table_b + k_t + k_i
                        )
                        k_block_ptr = tl.make_block_ptr(
                            base=k_ptr + block * stride_kbn,
                            shape=(K_TILE, head_dim),
                            strides=(head_dim, 1),
                            offsets=(0, 0),
                            block_shape=(K_TILE, head_dim),
                            order=(1, 0),
                        )
                        key_blk = tl.load(k_block_ptr)
                    else:
                        k_off = (k_t + k_i) * K_TILE
                        k_rem = key_len - k_off
                        k_block_ptr = tl.make_block_ptr(
                            base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                            shape=(k_rem, head_dim),
                            strides=(head_dim, 1),
                            offsets=(0, 0),
                            block_shape=(K_TILE, head_dim),
                            order=(1, 0),
                        )
                        key_blk = tl.load(
                            k_block_ptr, boundary_check=(0,), padding_option="zero"
                        )
                    qk0 = libdevice.relu(tl.dot(q0, tl.trans(key_blk)))
                    qk_offsets = qk_offsets_base + k_i * K_TILE
                    tl.store(wsp_ptr + core_offset + qk_offsets, qk0)
                    if not MERGE_QUERY_DOT:
                        qk1 = libdevice.relu(tl.dot(q1, tl.trans(key_blk)))
                        tl.store(wsp_ptr + core_offset + wsp_mstride + qk_offsets, qk1)
            al.sync_block_set("cube", "vector", slot, pipe.PIPE_FIX, pipe.PIPE_MTE2)
            al.sync_block_wait("cube", "vector", slot, pipe.PIPE_FIX, pipe.PIPE_MTE2)
            in_offset = core_offset + in_lanes
            for q_i in tl.static_range(m_coef):
                local_row = m_coef * sub_id + q_i
                current_row = row + local_row
                valid = (
                    key_len - (q_end - current_row) + 1 if SPARSE_MODE == 3 else key_len
                )
                if current_row < q_end and valid > 0:
                    off = in_offset + (head_base + q_i * query_head_num) * wsp_nstride
                    qk = tl.load(wsp_ptr + off)
                    weight = al.extract_slice(
                        weights, (q_i * query_head_num,), (N_TILE,), (1,)
                    )[:, None]
                    weighted = tl.reshape(qk, (N_TILE, wsp_nstride)) * weight
                    if n_step >= 2:
                        qk = tl.load(wsp_ptr + off + N_TILE * wsp_nstride)
                        weight = al.extract_slice(
                            weights, (q_i * query_head_num + N_TILE,), (N_TILE,), (1,)
                        )[:, None]
                        weighted += tl.reshape(qk, (N_TILE, wsp_nstride)) * weight
                    if n_step >= 3:
                        qk = tl.load(wsp_ptr + off + 2 * N_TILE * wsp_nstride)
                        weight = al.extract_slice(
                            weights,
                            (q_i * query_head_num + 2 * N_TILE,),
                            (N_TILE,),
                            (1,),
                        )[:, None]
                        weighted += tl.reshape(qk, (N_TILE, wsp_nstride)) * weight
                    if n_step >= 4:
                        qk = tl.load(wsp_ptr + off + 3 * N_TILE * wsp_nstride)
                        weight = al.extract_slice(
                            weights,
                            (q_i * query_head_num + 3 * N_TILE,),
                            (N_TILE,),
                            (1,),
                        )[:, None]
                        weighted += tl.reshape(qk, (N_TILE, wsp_nstride)) * weight
                    lanes = k_t * K_TILE + out_lanes
                    scores = tl.where(lanes < valid, tl.sum(weighted, 0), float("-inf"))
                    tl.store(
                        scores_ptr + current_row * stride_score_row + lanes, scores
                    )
            al.sync_block_set("vector", "cube", slot, pipe.PIPE_MTE2, pipe.PIPE_FIX)
            db_flag += 1

        u += tile_k_end - k_g
        k_g = 0
        if u < u_end:
            tile += 1
            advanced = 0
            while req < REQ_NUM and advanced == 0:
                ql = q_end - q_prev
                n_tiles = tl.cdiv(ql, Q_TILE) if ql > 0 else 0
                while tile < n_tiles and advanced == 0:
                    r_chk = q_prev + tile * Q_TILE
                    tr_chk = tl.minimum(Q_TILE, q_end - r_chk)
                    mv_chk = (
                        (key_len - (q_end - r_chk) + tr_chk)
                        if SPARSE_MODE == 3
                        else key_len
                    )
                    if mv_chk > 0:
                        advanced = 1
                    else:
                        tile += 1
                if advanced == 0:
                    req += 1
                    tile = 0
                    if req < REQ_NUM:
                        q_prev = q_end
                        q_end = tl.load(seq_lens_q_ptr + req)
                        if IS_PAGED:
                            key_len = tl.load(seq_lens_k_ptr + req)
                        else:
                            k_start = tl.load(seq_lens_k_ptr + req - 1)
                            key_len = tl.load(seq_lens_k_ptr + req) - k_start

    for i in tl.static_range(MB):
        al.sync_block_wait("vector", "cube", i, pipe.PIPE_MTE2, pipe.PIPE_FIX)


def _count_mix_work_units(host_ends, host_lengths, q_tile, k_tile, c_tile, sparse_mode):
    total_units = 0
    prev_q = 0
    for q_end_v, k_len_v in zip(host_ends, host_lengths):
        ql = q_end_v - prev_q
        if ql > 0 and k_len_v > 0:
            n_tiles = triton.cdiv(ql, q_tile)
            for ti in range(n_tiles):
                r_ti = prev_q + ti * q_tile
                tr_ti = min(q_tile, q_end_v - r_ti)
                mv_ti = (
                    (k_len_v - (q_end_v - r_ti) + tr_ti)
                    if sparse_mode == 3
                    else k_len_v
                )
                if mv_ti > 0:
                    total_units += triton.cdiv(triton.cdiv(mv_ti, k_tile), c_tile)
        prev_q = q_end_v
    return total_units


def _launch_ascend_mix_scores(
    query,
    key,
    weights,
    ends,
    key_meta,
    block_table,
    *,
    is_paged,
    sparse_mode,
    active_max,
    host_ends,
    host_lengths,
):
    """Run persistent work-balanced MIX Cube/Vector scorer for D=128, 1<=H<=64, PA(64/128)/TND."""
    t, h, d = query.shape
    head_pad = max(16, triton.next_power_of_2(h))
    k_tile = key.shape[1] if is_paged else 128
    req_num = key_meta.numel()
    bt_ptr = block_table if is_paged else ends
    bt_stride = block_table.stride(0) if is_paged else 1
    k_block_stride = key.stride(0) if is_paged else (k_tile * d)

    prev = 0
    req_q_lens = []
    for end in host_ends:
        req_q_lens.append(end - prev)
        prev = end
    max_req_q = max(req_q_lens, default=0)

    device_index = query.device.index if query.device.index is not None else 0
    used_cores = int(
        triton.runtime.driver.active.utils.get_device_properties(device_index)[
            "num_aicore"
        ]
    )

    # Path A: Q_TILE=1 (1-token decode, batched decode, or padded-head rows where single-row
    # Cube Q loads remain contiguous).
    if max_req_q <= 1 or h != head_pad or t < 2:
        # Ultra-short single-token page64 decode (<=4096): 16 one-shot 256-key cores fit 1 wave.
        if t == 1 and active_max <= 4096 and k_tile == 64:
            wsp_nstride = 256
            c_tile = wsp_nstride // k_tile
            key_groups = triton.cdiv(active_max, wsp_nstride)
            score_width = key_groups * wsp_nstride
            wsp_elems = key_groups * head_pad * wsp_nstride
            if key_groups <= 65535 and wsp_elems * 4 <= 128 * 1024 * 1024:
                scores = torch.empty(
                    (t, score_width), dtype=torch.float32, device=query.device
                )
                wsp = torch.empty(
                    (wsp_elems,), dtype=torch.float32, device=query.device
                )
                lightning_indexer_tnd_pa_key_parallel_scores_kernel[(key_groups,)](
                    query,
                    key,
                    weights,
                    wsp,
                    scores,
                    ends,
                    key_meta,
                    bt_ptr,
                    query.stride(0),
                    query.stride(1),
                    k_block_stride,
                    weights.stride(0),
                    scores.stride(0),
                    bt_stride,
                    req_num,
                    key_groups,
                    query_head_num=head_pad,
                    head_dim=d,
                    K_TILE=k_tile,
                    C_TILE=c_tile,
                    TOPK=512,
                    H_REAL=h,
                    IS_PAGED=is_paged,
                    SPARSE_MODE=sparse_mode,
                    SPLIT_AIV=True,
                    disable_auto_cv_work_space_manage=True,
                    disable_auto_inject_block_sync=True,
                    unit_flag=False,
                    multibuffer=False,
                    sync_solver=False,
                    **_COMPILER_OPTIONS,
                )
                return scores, score_width

        wsp_nstride = 512
        c_tile = wsp_nstride // k_tile
        total_units = _count_mix_work_units(
            host_ends, host_lengths, 1, k_tile, c_tile, sparse_mode
        )
        if 0 < total_units < 6 * used_cores and 256 // k_tile >= 2:
            wsp_nstride = 256
            c_tile = wsp_nstride // k_tile
            total_units = _count_mix_work_units(
                host_ends, host_lengths, 1, k_tile, c_tile, sparse_mode
            )
        key_groups = triton.cdiv(active_max, wsp_nstride)
        score_width = key_groups * wsp_nstride
        if t * score_width >= 2**31:
            return None, 0
        if total_units <= 0:
            scores = torch.empty(
                (t, score_width), dtype=torch.float32, device=query.device
            )
            return scores, score_width
        cores = min(total_units, used_cores)
        mb = 3 if total_units >= 3 * cores else 2
        wsp_elems = mb * cores * head_pad * wsp_nstride
        if wsp_elems * 4 <= 128 * 1024 * 1024:
            scores = torch.empty(
                (t, score_width), dtype=torch.float32, device=query.device
            )
            wsp = torch.empty((wsp_elems,), dtype=torch.float32, device=query.device)
            lightning_indexer_tnd_pa_persistent_splitk_q1_scores_kernel[(cores,)](
                query,
                key,
                weights,
                wsp,
                scores,
                ends,
                key_meta,
                bt_ptr,
                query.stride(0),
                query.stride(1),
                k_block_stride,
                weights.stride(0),
                scores.stride(0),
                bt_stride,
                req_num,
                total_units,
                query_head_num=head_pad,
                head_dim=d,
                K_TILE=k_tile,
                C_TILE=c_tile,
                MB=mb,
                H_REAL=h,
                IS_PAGED=is_paged,
                SPARSE_MODE=sparse_mode,
                disable_auto_cv_work_space_manage=True,
                disable_auto_inject_block_sync=True,
                unit_flag=False,
                multibuffer=True,
                sync_solver=False,
                **_PERSISTENT_STAGE1_OPTIONS,
            )
            return scores, score_width
        return None, 0

    # Path B: Multi-token (Q_TILE in {2, 4, 8}) persistent work-balanced split-K MIX scorer.
    wsp_nstride = 512
    c_tile = wsp_nstride // k_tile
    if max_req_q == 2:
        q_tile = 2
    elif head_pad == 32 and max_req_q >= 8 and t >= 8:
        units_q8 = _count_mix_work_units(
            host_ends, host_lengths, 8, k_tile, c_tile, sparse_mode
        )
        q_tile = 8 if units_q8 >= 2 * used_cores else 4
    elif t >= 4:
        q_tile = 4
    else:
        q_tile = 2

    # When query tiles nearly saturate AICores in a single wave and all tiles have balanced
    # K-group counts, 1-tile-per-core persistent stage1 avoids cross-request Q reloads and
    # split-K scheduling overhead.
    if q_tile == 4 and t >= q_tile:
        tile_groups = []
        prev_q = 0
        for q_end_v, k_len_v in zip(host_ends, host_lengths):
            ql = q_end_v - prev_q
            if ql > 0 and k_len_v > 0:
                n_ti = triton.cdiv(ql, q_tile)
                for ti in range(n_ti):
                    r_ti = prev_q + ti * q_tile
                    tr_ti = min(q_tile, q_end_v - r_ti)
                    mv_ti = (
                        (k_len_v - (q_end_v - r_ti) + tr_ti)
                        if sparse_mode == 3
                        else k_len_v
                    )
                    tile_groups.append(
                        triton.cdiv(max(0, mv_ti), wsp_nstride) if mv_ti > 0 else 0
                    )
            prev_q = q_end_v
        n_q_tiles = len(tile_groups)
        if (
            (4 * used_cores) // 5 <= n_q_tiles <= used_cores
            and tile_groups
            and min(tile_groups) >= 2
            and max(tile_groups) <= min(tile_groups) + 1
        ):
            key_groups = triton.cdiv(active_max, wsp_nstride)
            score_width = key_groups * wsp_nstride
            mb = 3
            wsp_elems = mb * n_q_tiles * q_tile * head_pad * wsp_nstride
            if t * score_width < 2**31 and wsp_elems * 4 <= 32 * 1024 * 1024:
                scores = torch.empty(
                    (t, score_width), dtype=torch.float32, device=query.device
                )
                wsp = torch.empty(
                    (wsp_elems,), dtype=torch.float32, device=query.device
                )
                lightning_indexer_tnd_pa_stage1_kernel[(n_q_tiles,)](
                    query,
                    key,
                    weights,
                    wsp,
                    scores,
                    scores,
                    ends,
                    key_meta,
                    bt_ptr,
                    query.stride(0),
                    query.stride(1),
                    k_block_stride,
                    weights.stride(0),
                    scores.stride(0),
                    0,
                    bt_stride,
                    req_num,
                    t,
                    0,
                    0,
                    query_head_num=head_pad,
                    head_dim=d,
                    MERGE_QUERY_DOT=(q_tile * head_pad <= 128),
                    Q_TILE=q_tile,
                    K_TILE=k_tile,
                    C_TILE=c_tile,
                    TOPK=512,
                    MB=mb,
                    OUTPUT_RAW_SCORES=True,
                    OUTPUT_SORTED_INDICES=False,
                    GROUPWISE_FP32_REDUCTION=False,
                    HOST_SPECIALIZE_CAUSAL_SCHEDULE=False,
                    H_REAL=h,
                    IS_PAGED=is_paged,
                    SPARSE_MODE=sparse_mode,
                    disable_auto_cv_work_space_manage=True,
                    disable_auto_inject_block_sync=True,
                    unit_flag=False,
                    multibuffer=True,
                    sync_solver=False,
                    **_PERSISTENT_STAGE1_OPTIONS,
                )
                return scores, score_width

    total_units = _count_mix_work_units(
        host_ends, host_lengths, q_tile, k_tile, c_tile, sparse_mode
    )
    if 0 < total_units < 6 * used_cores and 256 // k_tile >= 2:
        wsp_nstride = 256
        c_tile = wsp_nstride // k_tile
        total_units = _count_mix_work_units(
            host_ends, host_lengths, q_tile, k_tile, c_tile, sparse_mode
        )
    key_groups = triton.cdiv(active_max, wsp_nstride)
    score_width = key_groups * wsp_nstride
    if t * score_width >= 2**31:
        return None, 0
    if total_units <= 0:
        scores = torch.empty((t, score_width), dtype=torch.float32, device=query.device)
        return scores, score_width

    cores = min(total_units, used_cores)
    mb = (
        3
        if (
            total_units >= 3 * cores
            and 3 * cores * q_tile * head_pad * wsp_nstride * 4 <= 32 * 1024 * 1024
        )
        else 2
    )
    wsp_elems = mb * cores * q_tile * head_pad * wsp_nstride
    if wsp_elems * 4 <= 128 * 1024 * 1024:
        merge_dot = (q_tile == 2) or (q_tile * head_pad <= 128)
        scores = torch.empty((t, score_width), dtype=torch.float32, device=query.device)
        wsp = torch.empty((wsp_elems,), dtype=torch.float32, device=query.device)
        lightning_indexer_tnd_pa_persistent_splitk_scores_kernel[(cores,)](
            query,
            key,
            weights,
            wsp,
            scores,
            ends,
            key_meta,
            bt_ptr,
            query.stride(0),
            query.stride(1),
            k_block_stride,
            weights.stride(0),
            scores.stride(0),
            bt_stride,
            req_num,
            t,
            total_units,
            query_head_num=head_pad,
            head_dim=d,
            Q_TILE=q_tile,
            K_TILE=k_tile,
            C_TILE=c_tile,
            MB=mb,
            MERGE_QUERY_DOT=merge_dot,
            IS_PAGED=is_paged,
            SPARSE_MODE=sparse_mode,
            disable_auto_cv_work_space_manage=True,
            disable_auto_inject_block_sync=True,
            unit_flag=False,
            multibuffer=True,
            sync_solver=False,
            **_PERSISTENT_STAGE1_OPTIONS,
        )
        return scores, score_width

    return None, 0


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qn",
        "stride_kbn",
        "stride_wt",
        "stride_score_row",
        "stride_block_table_b",
        "REQ_NUM",
        "TOTAL_UNITS",
    ]
)
def lightning_indexer_tnd_pa_persistent_splitk_q1_v0_scores_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    scores_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    block_table_ptr,
    stride_qt,
    stride_qn,
    stride_kbn,
    stride_wt,
    stride_score_row: tl.int64,
    stride_block_table_b,
    REQ_NUM,
    TOTAL_UNITS,
    query_head_num: tl.constexpr,
    head_dim: tl.constexpr,
    K_TILE: tl.constexpr = 128,
    C_TILE: tl.constexpr = 4,
    H_REAL: tl.constexpr = 0,
    IS_PAGED: tl.constexpr = True,
    SPARSE_MODE: tl.constexpr = 3,
):
    """Pure-Triton persistent work-balanced split-K scorer for Q_TILE=1 (no TLE)."""
    REAL_H: tl.constexpr = query_head_num if H_REAL == 0 else H_REAL
    group_span: tl.constexpr = K_TILE * C_TILE

    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    base_u = TOTAL_UNITS // num_cores
    rem_u = TOTAL_UNITS % num_cores
    u_start = core_id * base_u + tl.minimum(core_id, rem_u)
    u_count = base_u + tl.where(core_id < rem_u, 1, 0)
    u_end = u_start + u_count

    u_rem = u_start
    req = 0
    q_prev = 0
    q_end = tl.load(seq_lens_q_ptr)
    k_start = 0
    key_len = tl.load(seq_lens_k_ptr)
    tile = 0
    k_g = 0
    found = 0
    while req < REQ_NUM and found == 0 and u_count > 0:
        ql = q_end - q_prev
        if ql > 0 and key_len > 0:
            mv0 = (key_len - ql + 1) if SPARSE_MODE == 3 else key_len
            ng0 = tl.cdiv(tl.maximum(0, mv0), group_span)
            mv_last = key_len
            ng_last = tl.cdiv(tl.maximum(0, mv_last), group_span)
            if ng0 == ng_last:
                req_units = ql * ng0
                if u_rem < req_units:
                    tile = u_rem // ng0
                    k_g = u_rem % ng0
                    found = 1
                else:
                    u_rem -= req_units
            else:
                ti = 0
                while ti < ql and found == 0:
                    mv_ti = (key_len - (ql - ti) + 1) if SPARSE_MODE == 3 else key_len
                    ng_ti = tl.cdiv(tl.maximum(0, mv_ti), group_span)
                    if u_rem < ng_ti:
                        tile = ti
                        k_g = u_rem
                        found = 1
                    else:
                        u_rem -= ng_ti
                        ti += 1
        if found == 0:
            req += 1
            if req < REQ_NUM:
                q_prev = q_end
                q_end = tl.load(seq_lens_q_ptr + req)
                if IS_PAGED:
                    key_len = tl.load(seq_lens_k_ptr + req)
                else:
                    k_start = tl.load(seq_lens_k_ptr + req - 1)
                    key_len = tl.load(seq_lens_k_ptr + req) - k_start

    u = u_start
    q_lanes = tl.arange(0, query_head_num)
    dims = tl.arange(0, head_dim)
    k_lanes = tl.arange(0, K_TILE)
    while u < u_end:
        row = q_prev + tile
        valid = (key_len - (q_end - row) + 1) if SPARSE_MODE == 3 else key_len
        k_blk_cnt = tl.cdiv(valid, K_TILE)
        n_groups = tl.cdiv(k_blk_cnt, C_TILE)
        tile_k_end = tl.minimum(n_groups, k_g + (u_end - u))

        if REAL_H == query_head_num:
            q = tl.load(
                q_ptr
                + row.to(tl.int64) * stride_qt
                + (q_lanes * stride_qn)[:, None]
                + dims[None, :]
            )
            w = tl.load(weights_ptr + row.to(tl.int64) * stride_wt + q_lanes).to(
                tl.float32
            )
        else:
            q = tl.load(
                q_ptr
                + row.to(tl.int64) * stride_qt
                + (q_lanes * stride_qn)[:, None]
                + dims[None, :],
                mask=(q_lanes < REAL_H)[:, None],
                other=0.0,
            )
            w = tl.load(
                weights_ptr + row.to(tl.int64) * stride_wt + q_lanes,
                mask=q_lanes < REAL_H,
                other=0.0,
            ).to(tl.float32)

        k_blk_begin = k_g * C_TILE
        k_blk_end = tl.minimum(k_blk_cnt, tile_k_end * C_TILE)
        row_scores_ptr = scores_ptr + row.to(tl.int64) * stride_score_row
        for k_blk_idx in range(k_blk_begin, k_blk_end):
            if IS_PAGED:
                block = tl.load(
                    block_table_ptr + req * stride_block_table_b + k_blk_idx
                )
                k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + block.to(tl.int64) * stride_kbn,
                    shape=(K_TILE, head_dim),
                    strides=(head_dim, 1),
                    offsets=(0, 0),
                    block_shape=(K_TILE, head_dim),
                    order=(1, 0),
                )
                k_blk = tl.load(k_block_ptr)
            else:
                k_off = k_blk_idx * K_TILE
                k_rem = key_len - k_off
                k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                    shape=(k_rem, head_dim),
                    strides=(head_dim, 1),
                    offsets=(0, 0),
                    block_shape=(K_TILE, head_dim),
                    order=(1, 0),
                )
                k_blk = tl.load(k_block_ptr, boundary_check=(0,), padding_option="zero")
            qk = tl.dot(q, tl.trans(k_blk))
            score = tl.sum(tl.maximum(qk, 0.0) * w[:, None], axis=0)
            lanes = k_blk_idx * K_TILE + k_lanes
            tl.store(
                row_scores_ptr + lanes,
                tl.where(lanes < valid, score, float("-inf")),
                mask=lanes < stride_score_row,
            )

        u += tile_k_end - k_g
        k_g = 0
        if u < u_end:
            tile += 1
            advanced = 0
            while req < REQ_NUM and advanced == 0:
                ql = q_end - q_prev
                while tile < ql and advanced == 0:
                    mv_chk = (
                        (key_len - (ql - tile) + 1) if SPARSE_MODE == 3 else key_len
                    )
                    if mv_chk > 0:
                        advanced = 1
                    else:
                        tile += 1
                if advanced == 0:
                    req += 1
                    tile = 0
                    if req < REQ_NUM:
                        q_prev = q_end
                        q_end = tl.load(seq_lens_q_ptr + req)
                        if IS_PAGED:
                            key_len = tl.load(seq_lens_k_ptr + req)
                        else:
                            k_start = tl.load(seq_lens_k_ptr + req - 1)
                            key_len = tl.load(seq_lens_k_ptr + req) - k_start


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qn",
        "stride_kbn",
        "stride_wt",
        "stride_score_row",
        "stride_block_table_b",
        "REQ_NUM",
        "TOTAL_T",
        "TOTAL_UNITS",
    ]
)
def lightning_indexer_tnd_pa_persistent_splitk_v0_scores_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    scores_ptr,
    seq_lens_q_ptr,
    seq_lens_k_ptr,
    block_table_ptr,
    stride_qt,
    stride_qn,
    stride_kbn,
    stride_wt,
    stride_score_row: tl.int64,
    stride_block_table_b,
    REQ_NUM,
    TOTAL_T,
    TOTAL_UNITS,
    query_head_num: tl.constexpr,
    head_dim: tl.constexpr,
    Q_TILE: tl.constexpr = 2,
    K_TILE: tl.constexpr = 128,
    C_TILE: tl.constexpr = 4,
    IS_PAGED: tl.constexpr = True,
    SPARSE_MODE: tl.constexpr = 3,
    ONE_TILE_PER_CORE: tl.constexpr = False,
):
    """Pure-Triton persistent work-balanced split-K scorer for Q_TILE in {2, 4, 8} (no TLE)."""
    group_span: tl.constexpr = K_TILE * C_TILE
    core_id = tl.program_id(0)
    q_lanes = tl.arange(0, Q_TILE * query_head_num)
    dims = tl.arange(0, head_dim)
    k_lanes = tl.arange(0, K_TILE)
    q_tile_offs = tl.arange(0, Q_TILE)

    if ONE_TILE_PER_CORE:
        t_rem = core_id
        req = 0
        q_prev = 0
        q_end = tl.load(seq_lens_q_ptr)
        k_start = 0
        key_len = tl.load(seq_lens_k_ptr)
        tile = 0
        found = 0
        while req < REQ_NUM and found == 0:
            ql = q_end - q_prev
            if ql > 0 and key_len > 0:
                n_tiles = tl.cdiv(ql, Q_TILE)
                if t_rem < n_tiles:
                    tile = t_rem
                    found = 1
                else:
                    t_rem -= n_tiles
            if found == 0:
                req += 1
                if req < REQ_NUM:
                    q_prev = q_end
                    q_end = tl.load(seq_lens_q_ptr + req)
                    if IS_PAGED:
                        key_len = tl.load(seq_lens_k_ptr + req)
                    else:
                        k_start = tl.load(seq_lens_k_ptr + req - 1)
                        key_len = tl.load(seq_lens_k_ptr + req) - k_start
        if found != 0:
            row = q_prev + tile * Q_TILE
            tile_rows = tl.minimum(Q_TILE, q_end - row)
            max_valid = (
                (key_len - (q_end - row) + tile_rows) if SPARSE_MODE == 3 else key_len
            )
            k_blk_cnt = tl.cdiv(tl.maximum(0, max_valid), K_TILE)
            q_start = tl.maximum(0, tl.minimum(row, TOTAL_T - Q_TILE))
            q = tl.load(
                q_ptr
                + q_start.to(tl.int64) * stride_qt
                + (q_lanes * stride_qn)[:, None]
                + dims[None, :]
            )
            w = tl.load(weights_ptr + q_start.to(tl.int64) * stride_wt + q_lanes).to(
                tl.float32
            )
            out_rows = q_start + q_tile_offs
            row_valid = (
                (key_len - (q_end - out_rows) + 1)
                if SPARSE_MODE == 3
                else (tl.zeros([Q_TILE], dtype=tl.int32) + key_len)
            )
            row_in_req = (out_rows >= row) & (out_rows < q_end)
            out_row_ptrs = (
                scores_ptr + out_rows.to(tl.int64)[:, None] * stride_score_row
            )
            for k_blk_idx in range(0, k_blk_cnt):
                if IS_PAGED:
                    block = tl.load(
                        block_table_ptr + req * stride_block_table_b + k_blk_idx
                    )
                    k_block_ptr = tl.make_block_ptr(
                        base=k_ptr + block.to(tl.int64) * stride_kbn,
                        shape=(K_TILE, head_dim),
                        strides=(head_dim, 1),
                        offsets=(0, 0),
                        block_shape=(K_TILE, head_dim),
                        order=(1, 0),
                    )
                    k_blk = tl.load(k_block_ptr)
                else:
                    k_off = k_blk_idx * K_TILE
                    k_rem = key_len - k_off
                    k_block_ptr = tl.make_block_ptr(
                        base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                        shape=(k_rem, head_dim),
                        strides=(head_dim, 1),
                        offsets=(0, 0),
                        block_shape=(K_TILE, head_dim),
                        order=(1, 0),
                    )
                    k_blk = tl.load(
                        k_block_ptr, boundary_check=(0,), padding_option="zero"
                    )
                qk = tl.dot(q, tl.trans(k_blk))
                weighted = tl.maximum(qk, 0.0) * w[:, None]
                score_tile = tl.sum(
                    tl.reshape(weighted, (Q_TILE, query_head_num, K_TILE)),
                    axis=1,
                )
                lanes = k_blk_idx * K_TILE + k_lanes
                valid_mask = row_in_req[:, None] & (lanes[None, :] < stride_score_row)
                out_scores = tl.where(
                    lanes[None, :] < row_valid[:, None],
                    score_tile,
                    float("-inf"),
                )
                tl.store(out_row_ptrs + lanes[None, :], out_scores, mask=valid_mask)
        return

    num_cores = tl.num_programs(0)
    base_u = TOTAL_UNITS // num_cores
    rem_u = TOTAL_UNITS % num_cores
    u_start = core_id * base_u + tl.minimum(core_id, rem_u)
    u_count = base_u + tl.where(core_id < rem_u, 1, 0)
    u_end = u_start + u_count

    u_rem = u_start
    req = 0
    q_prev = 0
    q_end = tl.load(seq_lens_q_ptr)
    k_start = 0
    key_len = tl.load(seq_lens_k_ptr)
    tile = 0
    k_g = 0
    found = 0
    while req < REQ_NUM and found == 0 and u_count > 0:
        ql = q_end - q_prev
        if ql > 0 and key_len > 0:
            n_tiles = tl.cdiv(ql, Q_TILE)
            tr0 = tl.minimum(Q_TILE, ql)
            mv0 = (key_len - ql + tr0) if SPARSE_MODE == 3 else key_len
            ng0 = tl.cdiv(tl.maximum(0, mv0), group_span)
            mv_last = key_len
            ng_last = tl.cdiv(tl.maximum(0, mv_last), group_span)
            if ng0 == ng_last:
                req_units = n_tiles * ng0
                if u_rem < req_units:
                    tile = u_rem // ng0
                    k_g = u_rem % ng0
                    found = 1
                else:
                    u_rem -= req_units
            else:
                ti = 0
                while ti < n_tiles and found == 0:
                    r_ti = q_prev + ti * Q_TILE
                    tr_ti = tl.minimum(Q_TILE, q_end - r_ti)
                    mv_ti = (
                        (key_len - (q_end - r_ti) + tr_ti)
                        if SPARSE_MODE == 3
                        else key_len
                    )
                    ng_ti = tl.cdiv(tl.maximum(0, mv_ti), group_span)
                    if u_rem < ng_ti:
                        tile = ti
                        k_g = u_rem
                        found = 1
                    else:
                        u_rem -= ng_ti
                        ti += 1
        if found == 0:
            req += 1
            if req < REQ_NUM:
                q_prev = q_end
                q_end = tl.load(seq_lens_q_ptr + req)
                if IS_PAGED:
                    key_len = tl.load(seq_lens_k_ptr + req)
                else:
                    k_start = tl.load(seq_lens_k_ptr + req - 1)
                    key_len = tl.load(seq_lens_k_ptr + req) - k_start

    u = u_start
    while u < u_end:
        row = q_prev + tile * Q_TILE
        tile_rows = tl.minimum(Q_TILE, q_end - row)
        max_valid = (
            (key_len - (q_end - row) + tile_rows) if SPARSE_MODE == 3 else key_len
        )
        k_blk_cnt = tl.cdiv(max_valid, K_TILE)
        n_groups = tl.cdiv(k_blk_cnt, C_TILE)
        tile_k_end = tl.minimum(n_groups, k_g + (u_end - u))

        q_start = tl.maximum(0, tl.minimum(row, TOTAL_T - Q_TILE))
        q = tl.load(
            q_ptr
            + q_start.to(tl.int64) * stride_qt
            + (q_lanes * stride_qn)[:, None]
            + dims[None, :]
        )
        w = tl.load(weights_ptr + q_start.to(tl.int64) * stride_wt + q_lanes).to(
            tl.float32
        )
        out_rows = q_start + q_tile_offs
        row_valid = (
            (key_len - (q_end - out_rows) + 1)
            if SPARSE_MODE == 3
            else (tl.zeros([Q_TILE], dtype=tl.int32) + key_len)
        )
        row_in_req = (out_rows >= row) & (out_rows < q_end)
        out_row_ptrs = scores_ptr + out_rows.to(tl.int64)[:, None] * stride_score_row

        k_blk_begin = k_g * C_TILE
        k_blk_end = tl.minimum(k_blk_cnt, tile_k_end * C_TILE)
        for k_blk_idx in range(k_blk_begin, k_blk_end):
            if IS_PAGED:
                block = tl.load(
                    block_table_ptr + req * stride_block_table_b + k_blk_idx
                )
                k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + block.to(tl.int64) * stride_kbn,
                    shape=(K_TILE, head_dim),
                    strides=(head_dim, 1),
                    offsets=(0, 0),
                    block_shape=(K_TILE, head_dim),
                    order=(1, 0),
                )
                k_blk = tl.load(k_block_ptr)
            else:
                k_off = k_blk_idx * K_TILE
                k_rem = key_len - k_off
                k_block_ptr = tl.make_block_ptr(
                    base=k_ptr + (k_start.to(tl.int64) + k_off) * head_dim,
                    shape=(k_rem, head_dim),
                    strides=(head_dim, 1),
                    offsets=(0, 0),
                    block_shape=(K_TILE, head_dim),
                    order=(1, 0),
                )
                k_blk = tl.load(k_block_ptr, boundary_check=(0,), padding_option="zero")
            qk = tl.dot(q, tl.trans(k_blk))
            weighted = tl.maximum(qk, 0.0) * w[:, None]
            score_tile = tl.sum(
                tl.reshape(weighted, (Q_TILE, query_head_num, K_TILE)),
                axis=1,
            )
            lanes = k_blk_idx * K_TILE + k_lanes
            valid_mask = row_in_req[:, None] & (lanes[None, :] < stride_score_row)
            out_scores = tl.where(
                lanes[None, :] < row_valid[:, None],
                score_tile,
                float("-inf"),
            )
            tl.store(out_row_ptrs + lanes[None, :], out_scores, mask=valid_mask)

        u += tile_k_end - k_g
        k_g = 0
        if u < u_end:
            tile += 1
            advanced = 0
            while req < REQ_NUM and advanced == 0:
                ql = q_end - q_prev
                n_tiles = tl.cdiv(ql, Q_TILE) if ql > 0 else 0
                while tile < n_tiles and advanced == 0:
                    r_chk = q_prev + tile * Q_TILE
                    tr_chk = tl.minimum(Q_TILE, q_end - r_chk)
                    mv_chk = (
                        (key_len - (q_end - r_chk) + tr_chk)
                        if SPARSE_MODE == 3
                        else key_len
                    )
                    if mv_chk > 0:
                        advanced = 1
                    else:
                        tile += 1
                if advanced == 0:
                    req += 1
                    tile = 0
                    if req < REQ_NUM:
                        q_prev = q_end
                        q_end = tl.load(seq_lens_q_ptr + req)
                        if IS_PAGED:
                            key_len = tl.load(seq_lens_k_ptr + req)
                        else:
                            k_start = tl.load(seq_lens_k_ptr + req - 1)
                            key_len = tl.load(seq_lens_k_ptr + req) - k_start


def _launch_ascend_v0_scores(
    query,
    key,
    weights,
    ends,
    key_meta,
    block_table,
    *,
    is_paged,
    sparse_mode,
    active_max,
    host_ends,
    host_lengths,
):
    """Run pure-Triton persistent work-balanced split-K scorer (v1 non-TLE optimizations)."""
    t, h, d = query.shape
    if t * active_max >= 2**31:
        return None, 0
    head_pad = max(16, triton.next_power_of_2(h))
    k_tile = key.shape[1] if is_paged else 128
    req_num = key_meta.numel()
    bt_ptr = block_table if is_paged else ends
    bt_stride = block_table.stride(0) if is_paged else 1
    k_block_stride = key.stride(0) if is_paged else (k_tile * d)

    prev = 0
    req_q_lens = []
    for end in host_ends:
        req_q_lens.append(end - prev)
        prev = end
    max_req_q = max(req_q_lens, default=0)

    device_index = query.device.index if query.device.index is not None else 0
    used_cores = int(
        triton.runtime.driver.active.utils.get_device_properties(device_index)[
            "num_aicore"
        ]
    )

    scores = torch.empty((t, active_max), dtype=torch.float32, device=query.device)

    # Path A: Q_TILE=1 (1-token decode, batched decode, or padded-head rows).
    if max_req_q <= 1 or h != head_pad or t < 2:
        group_span = 512
        c_tile = group_span // k_tile
        total_units = _count_mix_work_units(
            host_ends, host_lengths, 1, k_tile, c_tile, sparse_mode
        )
        if 0 < total_units < 6 * used_cores and 256 // k_tile >= 2:
            group_span = 256
            c_tile = group_span // k_tile
            total_units = _count_mix_work_units(
                host_ends, host_lengths, 1, k_tile, c_tile, sparse_mode
            )
        if total_units <= 0:
            return scores, active_max
        cores = min(total_units, used_cores)
        lightning_indexer_tnd_pa_persistent_splitk_q1_v0_scores_kernel[(cores,)](
            query,
            key,
            weights,
            scores,
            ends,
            key_meta,
            bt_ptr,
            query.stride(0),
            query.stride(1),
            k_block_stride,
            weights.stride(0),
            scores.stride(0),
            bt_stride,
            req_num,
            total_units,
            query_head_num=head_pad,
            head_dim=d,
            K_TILE=k_tile,
            C_TILE=c_tile,
            H_REAL=h,
            IS_PAGED=is_paged,
            SPARSE_MODE=sparse_mode,
            multibuffer=True,
            enable_auto_blockify=False,
        )
        return scores, active_max

    # Path B: Multi-token persistent work-balanced split-K scorer (Q_TILE * head_pad <= 128).
    group_span = 512
    c_tile = group_span // k_tile
    max_q_tile = 128 // head_pad
    if max_req_q == 2 or t < 4:
        q_tile = 2
    elif head_pad == 16 and max_req_q >= 8 and t >= 8:
        units_q8 = _count_mix_work_units(
            host_ends, host_lengths, 8, k_tile, c_tile, sparse_mode
        )
        q_tile = 8 if units_q8 >= 2 * used_cores else 4
    else:
        q_tile = min(4, max_q_tile)

    if q_tile == 4 and t >= q_tile:
        tile_groups = []
        prev_q = 0
        for q_end_v, k_len_v in zip(host_ends, host_lengths):
            ql = q_end_v - prev_q
            if ql > 0 and k_len_v > 0:
                n_ti = triton.cdiv(ql, q_tile)
                for ti in range(n_ti):
                    r_ti = prev_q + ti * q_tile
                    tr_ti = min(q_tile, q_end_v - r_ti)
                    mv_ti = (
                        (k_len_v - (q_end_v - r_ti) + tr_ti)
                        if sparse_mode == 3
                        else k_len_v
                    )
                    tile_groups.append(
                        triton.cdiv(max(0, mv_ti), group_span) if mv_ti > 0 else 0
                    )
            prev_q = q_end_v
        n_q_tiles = len(tile_groups)
        if (
            (4 * used_cores) // 5 <= n_q_tiles <= used_cores
            and tile_groups
            and min(tile_groups) >= 2
            and max(tile_groups) <= min(tile_groups) + 1
        ):
            lightning_indexer_tnd_pa_persistent_splitk_v0_scores_kernel[(n_q_tiles,)](
                query,
                key,
                weights,
                scores,
                ends,
                key_meta,
                bt_ptr,
                query.stride(0),
                query.stride(1),
                k_block_stride,
                weights.stride(0),
                scores.stride(0),
                bt_stride,
                req_num,
                t,
                n_q_tiles,
                query_head_num=head_pad,
                head_dim=d,
                Q_TILE=q_tile,
                K_TILE=k_tile,
                C_TILE=c_tile,
                IS_PAGED=is_paged,
                SPARSE_MODE=sparse_mode,
                ONE_TILE_PER_CORE=True,
                multibuffer=True,
                enable_auto_blockify=False,
            )
            return scores, active_max

    total_units = _count_mix_work_units(
        host_ends, host_lengths, q_tile, k_tile, c_tile, sparse_mode
    )
    if 0 < total_units < 6 * used_cores and 256 // k_tile >= 2:
        group_span = 256
        c_tile = group_span // k_tile
        total_units = _count_mix_work_units(
            host_ends, host_lengths, q_tile, k_tile, c_tile, sparse_mode
        )
    if total_units <= 0:
        return scores, active_max
    cores = min(total_units, used_cores)
    lightning_indexer_tnd_pa_persistent_splitk_v0_scores_kernel[(cores,)](
        query,
        key,
        weights,
        scores,
        ends,
        key_meta,
        bt_ptr,
        query.stride(0),
        query.stride(1),
        k_block_stride,
        weights.stride(0),
        scores.stride(0),
        bt_stride,
        req_num,
        t,
        total_units,
        query_head_num=head_pad,
        head_dim=d,
        Q_TILE=q_tile,
        K_TILE=k_tile,
        C_TILE=c_tile,
        IS_PAGED=is_paged,
        SPARSE_MODE=sparse_mode,
        ONE_TILE_PER_CORE=False,
        multibuffer=True,
        enable_auto_blockify=False,
    )
    return scores, active_max


def _ascend_regular_impl(
    query,
    key,
    weights,
    ends,
    key_meta,
    block_table,
    *,
    layout_key="PA_BSND",
    sparse_count=512,
    sparse_mode=3,
    return_value=False,
    use_tle,
    active_max,
    host_ends=None,
    host_lengths=None,
):
    t, h, d = query.shape
    out = torch.empty((t, 1, sparse_count), dtype=torch.int32, device=query.device)
    values = (
        torch.empty((t, 1, sparse_count), dtype=query.dtype, device=query.device)
        if return_value
        else torch.empty((0,), dtype=query.dtype, device=query.device)
    )
    if not t:
        return out, values
    if use_tle:
        _init_ascend_tle()
        if tle is None:
            raise RuntimeError(
                "Ascend LightningIndexer requires FlagTree Ascend TLE CustomOps "
                "(sort_1d_pack, merge_exhaust_sort4, unpack_sort)"
            ) from _TLE_IMPORT_ERROR
    b = key_meta.numel()
    if not active_max:
        fill_empty_outputs(out, values, return_value)
        return out, values

    is_paged = layout_key == "PA_BSND"
    scores = None
    score_width = active_max
    if (
        host_ends is not None
        and host_lengths is not None
        and d == 128
        and 1 <= h <= 64
        and (not is_paged or key.shape[1] in (64, 128))
    ):
        if use_tle:
            scores, score_width = _launch_ascend_mix_scores(
                query,
                key,
                weights,
                ends,
                key_meta,
                block_table,
                is_paged=is_paged,
                sparse_mode=sparse_mode,
                active_max=active_max,
                host_ends=host_ends,
                host_lengths=host_lengths,
            )
        else:
            scores, score_width = _launch_ascend_v0_scores(
                query,
                key,
                weights,
                ends,
                key_meta,
                block_table,
                is_paged=is_paged,
                sparse_mode=sparse_mode,
                active_max=active_max,
                host_ends=host_ends,
                host_lengths=host_lengths,
            )

    if scores is None:
        score_width = active_max
        if is_paged:
            page_size = key.shape[1]
            tile_k = min(128, page_size & -page_size)
            if triton.cdiv(active_max, tile_k) > 65535:
                tile_k = 128
            single_page_tile = page_size % tile_k == 0
            table_width = block_table.shape[1]
            bt_ptr = block_table
        else:
            page_size = 128
            tile_k = 128
            single_page_tile = True
            table_width = 1
            bt_ptr = ends

        tiles = triton.cdiv(active_max, tile_k)
        if tiles > 65535 or t * active_max >= 2**31:
            raise NotImplementedError("score workspace exceeds supported launch limits")
        scores = torch.empty((t, active_max), dtype=torch.float32, device=query.device)
        rows_per_launch = max(1, 65535 // tiles)
        for row_base in range(0, t, rows_per_launch):
            _paged_scores[(min(t - row_base, rows_per_launch), tiles)](
                query,
                key,
                weights,
                ends,
                key_meta,
                bt_ptr,
                scores,
                table_width,
                active_max,
                b,
                row_base,
                h,
                d,
                page_size,
                max(16, triton.next_power_of_2(h)),
                max(32, triton.next_power_of_2(d)),
                tile_k,
                SPARSE_MODE=sparse_mode,
                IS_PAGED=is_paged,
                SINGLE_PAGE_TILE=single_page_tile,
                enable_auto_blockify=False,
            )
    if (
        use_tle
        and active_max <= 4096
        and (active_max <= 2048 or sparse_count <= 2048)
        and t <= 65535
    ):
        block = max(128, triton.next_power_of_2(active_max))
        k_out = min(block, max(64, triton.next_power_of_2(sparse_count)))
        pad_chunk = min(
            512, max(16, triton.next_power_of_2(max(1, sparse_count - k_out)))
        )
        val_ptr = values if return_value else out
        _select_plain_ascend_tle[(t,)](
            scores,
            ends,
            key_meta,
            out,
            val_ptr,
            b,
            score_width,
            BLOCK=block,
            K_OUT=k_out,
            SPARSE_COUNT=sparse_count,
            SPARSE_MODE=sparse_mode,
            IS_PAGED=is_paged,
            RETURN_VALUE=return_value,
            PAD_CHUNK=pad_chunk,
            multibuffer=False,
            **_COMPILER_OPTIONS,
        )
        return out, values

    if (
        use_tle
        and 4096 < active_max <= 8192
        and sparse_count <= 2048
        and 20 <= t <= 65535
    ):
        k_out = max(64, triton.next_power_of_2(sparse_count))
        val_ptr = values if return_value else out
        _select_8192_ascend_tle[(t,)](
            scores,
            ends,
            key_meta,
            out,
            val_ptr,
            b,
            score_width,
            K_OUT=k_out,
            SPARSE_COUNT=sparse_count,
            SPARSE_MODE=sparse_mode,
            IS_PAGED=is_paged,
            RETURN_VALUE=return_value,
            multibuffer=False,
            **_COMPILER_OPTIONS,
        )
        return out, values

    if use_tle:
        _select_topk_ascend_tle_long(
            scores,
            ends,
            key_meta,
            out,
            values,
            num_requests=b,
            active_max=active_max,
            sparse_count=sparse_count,
            sparse_mode=sparse_mode,
            is_paged=is_paged,
            return_value=return_value,
            host_ends=host_ends,
            host_lengths=host_lengths,
        )
        return out, values

    select_topk_sorted(
        scores,
        None,
        out,
        values,
        sparse_count=sparse_count,
        return_value=return_value,
        ends=ends,
        key_meta=key_meta,
        num_requests=b,
        sparse_mode=sparse_mode,
        is_paged=is_paged,
    )
    return out, values


def _ascend_lightning_indexer_impl(
    query,
    key,
    weights,
    ends,
    key_meta,
    block_table,
    *,
    layout_key="PA_BSND",
    sparse_count=512,
    sparse_mode=3,
    return_value=False,
    use_tle,
    active_max,
    host_ends,
    host_lengths,
):
    t, h, d = query.shape
    max_keys = active_max
    proposal_groups = triton.cdiv(max_keys, 4096)
    decode_groups = triton.cdiv(max_keys, 1024)
    ascend_resources_ok = (
        t * proposal_groups <= 65535
        and t * proposal_groups * 4096 < 2**31
        and (
            t != 1
            or max_keys <= 512
            or (
                decode_groups <= 65535
                and decode_groups * h * 1024 * 4 <= 128 * 1024 * 1024
            )
        )
    )
    if (
        use_tle
        and host_ends is not None
        and host_lengths is not None
        and t > 0
        and layout_key == "PA_BSND"
        and sparse_mode == 3
        and not return_value
        and sparse_count <= 512
        and ascend_resources_ok
        and 16 <= h <= 64
        and h & (h - 1) == 0
        and d == 128
        and key.shape[1] == 128
    ):
        _init_ascend_tle()
        return _ascend_tle_impl(
            query,
            key,
            weights,
            actual_seq_lengths_query=ends,
            actual_seq_lengths_key=key_meta,
            block_table=block_table,
            layout_query="TND",
            layout_key=layout_key,
            sparse_count=sparse_count,
            sparse_mode=sparse_mode,
            return_value=return_value,
            _host_query_ends=host_ends,
            _host_key_lengths=host_lengths,
        )
    return _ascend_regular_impl(
        query,
        key,
        weights,
        ends,
        key_meta,
        block_table,
        layout_key=layout_key,
        sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        return_value=return_value,
        use_tle=use_tle,
        active_max=active_max,
        host_ends=host_ends,
        host_lengths=host_lengths,
    )


def lightning_indexer(
    query,
    key,
    weights,
    *,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    block_table=None,
    layout_query="TND",
    layout_key="PA_BSND",
    sparse_count=512,
    sparse_mode=3,
    pre_tokens=9223372036854775807,
    next_tokens=9223372036854775807,
    return_value=False,
    max_key_len=None,
    host_seq_lengths_query=None,
    host_seq_lengths_key=None,
):
    """Ascend v0/v1/v2 TND LightningIndexer entry registered in backend._ascend.ops.

    Defaults to TLE ``v1`` when ``GET_FLAGGEMS_VERSION`` is unset (``v0`` runs pure
    Triton without TLE CustomOps). All valid rows (including short rows with
    ``valid <= sparse_count``) emit score-descending indices for parity with
    ``torch_npu.npu_lightning_indexer`` (padded with ``-1``); note that the
    cross-backend contract when ``return_value=False`` guarantees only the top-k
    index set. Pass ``host_seq_lengths_query`` + ``host_seq_lengths_key`` (or
    ``max_key_len``) to avoid device-to-host length reads.
    """
    (
        version,
        query,
        key,
        weights,
        ends,
        key_meta,
        block_table,
        active_max,
        host_ends,
        host_lengths,
    ) = _validate_lightning_indexer_inputs(
        query,
        key,
        weights,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_key=actual_seq_lengths_key,
        block_table=block_table,
        layout_query=layout_query,
        layout_key=layout_key,
        sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        return_value=return_value,
        max_key_len=max_key_len,
        host_seq_lengths_query=host_seq_lengths_query,
        host_seq_lengths_key=host_seq_lengths_key,
    )
    with torch.npu.device(query.device), _without_all_blocks_parallel():
        return _ascend_lightning_indexer_impl(
            query,
            key,
            weights,
            ends,
            key_meta,
            block_table,
            layout_key=layout_key,
            sparse_count=sparse_count,
            sparse_mode=sparse_mode,
            return_value=return_value,
            use_tle=(version != "v0"),
            active_max=active_max,
            host_ends=host_ends,
            host_lengths=host_lengths,
        )
