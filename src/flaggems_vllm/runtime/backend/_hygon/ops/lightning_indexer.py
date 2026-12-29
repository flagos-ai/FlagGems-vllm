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

"""Triton (v0) and TLE (v1/v2) implementations of TND LightningIndexer on Hygon."""

import os
from itertools import product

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
        options = {}
        max_blocks = triton.cdiv(total, 1024)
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
    val_ptr = out_values if return_value else out_indices
    _fill_empty_outputs[(triton.cdiv(total, 1024),)](
        out_indices,
        val_ptr,
        total,
        RETURN_VALUE=return_value,
        BLOCK=1024,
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
    ``ends`` and ``key_meta`` (inlined metadata mode used by Hygon fallback).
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
    options = {}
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
    if dev.type != "cuda":
        raise ValueError("all inputs must be on the same GPU device")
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
        # Caller supplied a scalar key-length upper bound (e.g. CUDA/HIP graph capture);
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


_hcu_tle = None
_TLE_IMPORT_ERROR = None


def _init_hcu_tle():
    global _hcu_tle, _TLE_IMPORT_ERROR
    if _hcu_tle is None:
        try:
            import triton.experimental.tle as extension
            from triton.experimental.tle import language
        except ImportError as exc:
            _TLE_IMPORT_ERROR = exc
            raise RuntimeError(
                "Hygon LightningIndexer v1/v2 requires FlagTree TLE extract_tile"
            ) from exc

        try:
            supported = extension.get_supported_primitives("hcu")
        except TypeError:
            supported = extension.get_supported_primitives()
        if "extract_tile" not in supported:
            raise RuntimeError(
                "Hygon LightningIndexer v1/v2 requires FlagTree TLE extract_tile"
            )
        _hcu_tle = language
        _TLE_IMPORT_ERROR = None


@triton.jit
def _row_meta(
    q_ends_ptr,
    k_meta_ptr,
    row,
    num_requests,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
):
    """Resolve request index, ragged key start, and visible key count on device."""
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
    raw_valid = (k_len - (end - row) + 1) if SPARSE_MODE == 3 else k_len
    valid = tl.maximum(0, raw_valid)
    return req, k_start, valid


@triton.jit(do_not_specialize=["num_requests"])
def _hygon_direct_indices(
    q_ends_ptr,
    k_meta_ptr,
    out_ptr,
    num_requests,
    SPARSE_COUNT: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Write sequential visible indices when `active_max <= sparse_count`."""
    row = tl.program_id(0)
    _, _, valid = _row_meta(
        q_ends_ptr, k_meta_ptr, row, num_requests, SPARSE_MODE, IS_PAGED
    )
    row_out = out_ptr + row.to(tl.int64) * SPARSE_COUNT
    for chunk_idx in tl.static_range((SPARSE_COUNT + CHUNK - 1) // CHUNK):
        ix = chunk_idx * CHUNK + tl.arange(0, CHUNK)
        tl.store(
            row_out + ix,
            tl.where(ix < valid, ix, -1),
            mask=ix < SPARSE_COUNT,
        )


@triton.jit(do_not_specialize=["table_width", "max_keys", "num_requests"])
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
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_STEPS: tl.constexpr,
    SPARSE_COUNT: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    SKIP_SHORT_ROWS: tl.constexpr,
    USE_TLE: tl.constexpr,
):
    """Q-stationary K@Q^T scorer with coalesced row-major K, split-D MFMA dot, and axis-1 reduction."""
    row = tl.program_id(0)
    k_group = tl.program_id(1)
    req, k_start, raw_valid = _row_meta(
        q_ends_ptr, k_meta_ptr, row, num_requests, SPARSE_MODE, IS_PAGED
    )
    max_keys_i32 = max_keys.to(tl.int32)
    valid = tl.minimum(max_keys_i32, raw_valid)
    need_scores = valid > SPARSE_COUNT if SKIP_SHORT_ROWS else valid > 0
    base_k = k_group * (K_STEPS * BLOCK_K)
    if need_scores and base_k < valid:
        hs = tl.arange(0, BLOCK_H)
        w_row = tl.load(
            weights_ptr + row.to(tl.int64) * HEADS + hs, mask=hs < HEADS, other=0
        ).to(tl.float32)
        q_base = query_ptr + row.to(tl.int64) * HEADS * HEAD_DIM
        ds0 = tl.arange(0, 64)
        ds1 = 64 + ds0
        q_tile_lo = tl.load(
            q_base + hs[:, None] * HEAD_DIM + ds0[None, :],
            mask=hs[:, None] < HEADS,
            other=0,
        )
        q_tile_hi = tl.load(
            q_base + hs[:, None] * HEAD_DIM + ds1[None, :],
            mask=hs[:, None] < HEADS,
            other=0,
        )
        qt_lo = tl.trans(q_tile_lo)
        qt_hi = tl.trans(q_tile_hi)
        row_scores = scores_ptr + row.to(tl.int64) * max_keys

        for step in range(0, K_STEPS):
            k0 = base_k + step * BLOCK_K
            if k0 < valid:
                ks = k0 + tl.arange(0, BLOCK_K)
                if IS_PAGED:
                    pages = tl.load(
                        block_table_ptr
                        + req.to(tl.int64) * table_width
                        + ks // PAGE_SIZE,
                        mask=ks < valid,
                        other=0,
                    )
                    k_rows = pages.to(tl.int64) * PAGE_SIZE + (ks % PAGE_SIZE)
                else:
                    k_rows = k_start.to(tl.int64) + ks
                k_tile_lo = tl.load(
                    key_ptr + k_rows[:, None] * HEAD_DIM + ds0[None, :],
                    mask=ks[:, None] < valid,
                    other=0,
                )
                k_tile_hi = tl.load(
                    key_ptr + k_rows[:, None] * HEAD_DIM + ds1[None, :],
                    mask=ks[:, None] < valid,
                    other=0,
                )
                qk = tl.dot(k_tile_lo, qt_lo)
                qk = tl.dot(k_tile_hi, qt_hi, qk)
                score = tl.sum(tl.maximum(qk, 0.0) * w_row[None, :], axis=1)
                if USE_TLE:
                    for subtile in tl.static_range(BLOCK_K // 64):
                        part = _hcu_tle.extract_tile(score, subtile, (64,))
                        key_ix = k0 + subtile * 64 + tl.arange(0, 64)
                        tl.store(
                            row_scores + key_ix,
                            tl.where(key_ix < valid, part, -float("inf")),
                            mask=key_ix < max_keys_i32,
                        )
                else:
                    tl.store(
                        row_scores + ks,
                        tl.where(ks < valid, score, -float("inf")),
                        mask=ks < max_keys_i32,
                    )


@triton.jit
def _fp32_to_inv_i32(scores):
    """Map FP32 monotonically into descending signed int32 (NaN first, -inf last)."""
    bits = scores.to(tl.int32, bitcast=True)
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    oi32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return tl.where(is_nan, -2147483648, ~oi32)


@triton.jit
def _find_threshold_bin(hist_ptr, need, NBINS: tl.constexpr, BLOCK: tl.constexpr):
    """Scan histogram in register chunks to locate the threshold bin, prefix count, and bin size."""
    lane = tl.arange(0, BLOCK)
    running = tl.zeros((), dtype=tl.int32)
    thr_bin = tl.full((), NBINS - 1, dtype=tl.int32)
    lt_total = tl.zeros((), dtype=tl.int32)
    eq_total = tl.zeros((), dtype=tl.int32)
    found_flag = tl.zeros((), dtype=tl.int32)
    for chunk_idx in tl.static_range(NBINS // BLOCK):
        if found_flag == 0:
            bins = chunk_idx * BLOCK + lane
            cnts = tl.load(hist_ptr + bins)
            inc = tl.cumsum(cnts, axis=0)
            exc = inc - cnts
            pref = running + exc
            nxt = running + inc
            hit = (pref < need) & (nxt >= need)
            any_hit = tl.sum(hit.to(tl.int32), axis=0)
            if any_hit > 0:
                thr_bin = tl.sum(tl.where(hit, bins, 0), axis=0)
                lt_total = tl.sum(tl.where(hit, pref, 0), axis=0)
                eq_total = tl.sum(tl.where(hit, cnts, 0), axis=0)
                found_flag = 1
            running += tl.sum(cnts, axis=0)
    return thr_bin, lt_total, eq_total


@triton.jit
def _finish_compact_bucket(
    inv_ptr,
    col_ptr,
    out_row,
    found,
    need,
    eq_cnt,
    SB: tl.constexpr,
):
    """Sort compacted threshold-bucket pairs in registers/LDS and emit remaining top-k indices."""
    s_ix = tl.arange(0, SB)
    in_b = s_ix < eq_cnt
    inv_v = tl.load(inv_ptr + s_ix, mask=in_b, other=2147483647)
    col_v = tl.load(col_ptr + s_ix, mask=in_b, other=0)
    oi32 = tl.where(in_b, ~inv_v, -2147483648)
    packed = (oi32.to(tl.int64) << 32) | (0x7FFFFFFF - col_v).to(tl.int64)
    sp = tl.sort(packed, dim=0, descending=True)
    sel_id = (0x7FFFFFFF - (sp & 0x7FFFFFFF)).to(tl.int32)
    tl.store(out_row + found + s_ix, sel_id, mask=s_ix < need)


@triton.jit(do_not_specialize=["max_keys", "num_requests"])
def _hygon_radix_topk(
    scores_ptr,
    q_ends_ptr,
    k_meta_ptr,
    hist_ptr,
    out_ptr,
    max_keys: tl.int64,
    num_requests,
    TOPK: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Single-kernel radix TopK with compact boundary-bucket sort (2 scans on typical rows)."""
    row = tl.program_id(0)
    _, _, raw_valid = _row_meta(
        q_ends_ptr, k_meta_ptr, row, num_requests, SPARSE_MODE, IS_PAGED
    )
    valid = tl.minimum(max_keys.to(tl.int32), raw_valid)
    out_row = out_ptr + row.to(tl.int64) * TOPK

    if valid <= TOPK:
        for base in tl.static_range(0, TOPK, 512):
            ix = base + tl.arange(0, 512)
            tl.store(
                out_row + ix,
                tl.where(ix < valid, ix, -1),
                mask=ix < TOPK,
            )
        return

    score_row = scores_ptr + row.to(tl.int64) * max_keys
    h0 = hist_ptr + row.to(tl.int64) * 4096
    h1 = h0 + 2048
    lane512 = tl.arange(0, 512)
    for c in tl.static_range(4):
        tl.store(h0 + c * 512 + lane512, 0)
    tl.debug_barrier()

    offs = tl.arange(0, CHUNK)
    ones = tl.full([CHUNK], 1, tl.int32)
    n_tiles = tl.cdiv(valid, CHUNK)

    # Pass 0: top 11 bits -> 2048 bins.
    for t in range(0, n_tiles):
        cols = t * CHUNK + offs
        in_r = cols < valid
        x = tl.load(score_row + cols, mask=in_r, other=-float("inf"))
        inv = _fp32_to_inv_i32(x)
        b0 = ((inv >> 21) & 0x7FF) ^ 0x400
        tl.atomic_add(h0 + b0, ones, mask=in_r, sem="relaxed", scope="cta")
    tl.debug_barrier()

    thr0, _, eq0_total = _find_threshold_bin(h0, TOPK, NBINS=2048, BLOCK=512)
    tl.debug_barrier()

    # Fast 2-scan path: pack (take, eq0) flags into one int32 so Pass 1 executes
    # a single LDS prefix-sum per tile instead of two separate scans.
    if eq0_total <= 2048:
        found = tl.zeros((), dtype=tl.int32)
        eq_cnt = tl.zeros((), dtype=tl.int32)
        for tile_idx in range(0, n_tiles):
            cols = tile_idx * CHUNK + offs
            in_r = cols < valid
            x = tl.load(score_row + cols, mask=in_r, other=-float("inf"))
            inv = _fp32_to_inv_i32(x)
            b0 = ((inv >> 21) & 0x7FF) ^ 0x400
            take = in_r & (b0 < thr0)
            eq0 = in_r & (b0 == thr0)
            packed_flags = take.to(tl.int32) + (eq0.to(tl.int32) << 16)
            packed_total = tl.sum(packed_flags, axis=0)
            if packed_total > 0:
                packed_scan = tl.cumsum(packed_flags, axis=0)
                n_take = packed_total & 0xFFFF
                n_eq = packed_total >> 16
                if n_take > 0:
                    pos = found + (packed_scan & 0xFFFF) - 1
                    tl.store(out_row + pos, cols, mask=take)
                    found += n_take
                if n_eq > 0:
                    epos = eq_cnt + (packed_scan >> 16) - 1
                    tl.store(h0 + epos, inv, mask=eq0)
                    tl.store(h1 + epos, cols, mask=eq0)
                    eq_cnt += n_eq
        tl.debug_barrier()
        need = TOPK - found
        if need <= 0:
            return
        if eq_cnt <= need:
            for base in tl.static_range(0, 2048, 512):
                s_ix = base + lane512
                m = s_ix < eq_cnt
                tl.store(
                    out_row + found + s_ix, tl.load(h1 + s_ix, mask=m, other=0), mask=m
                )
            return
        if eq_cnt <= 256:
            _finish_compact_bucket(h0, h1, out_row, found, need, eq_cnt, SB=256)
        elif eq_cnt <= 512:
            _finish_compact_bucket(h0, h1, out_row, found, need, eq_cnt, SB=512)
        elif eq_cnt <= 1024:
            _finish_compact_bucket(h0, h1, out_row, found, need, eq_cnt, SB=1024)
        else:
            _finish_compact_bucket(h0, h1, out_row, found, need, eq_cnt, SB=2048)
        return

    # Full-precision fallback when threshold bucket exceeds 2048 (e.g. heavy ties).
    for c in tl.static_range(4):
        tl.store(h1 + c * 512 + lane512, 0)
    tl.debug_barrier()

    found = tl.zeros((), dtype=tl.int32)
    for t in range(0, n_tiles):
        cols = t * CHUNK + offs
        in_r = cols < valid
        x = tl.load(score_row + cols, mask=in_r, other=-float("inf"))
        inv = _fp32_to_inv_i32(x)
        b0 = ((inv >> 21) & 0x7FF) ^ 0x400
        take = in_r & (b0 < thr0)
        ti = take.to(tl.int32)
        n_take = tl.sum(ti, axis=0)
        if n_take > 0:
            pos = found + tl.cumsum(ti, axis=0) - 1
            tl.store(out_row + pos, cols, mask=take)
            found += n_take
        eq0 = in_r & (b0 == thr0)
        b1 = (inv >> 10) & 0x7FF
        tl.atomic_add(h1 + b1, ones, mask=eq0, sem="relaxed", scope="cta")
    tl.debug_barrier()

    need = TOPK - found
    if need <= 0:
        return

    for c in tl.static_range(2):
        tl.store(h0 + c * 512 + lane512, 0)
    tl.debug_barrier()

    thr1, _, _ = _find_threshold_bin(h1, need, NBINS=2048, BLOCK=512)

    for t in range(0, n_tiles):
        cols = t * CHUNK + offs
        in_r = cols < valid
        x = tl.load(score_row + cols, mask=in_r, other=-float("inf"))
        inv = _fp32_to_inv_i32(x)
        b0 = ((inv >> 21) & 0x7FF) ^ 0x400
        m0 = in_r & (b0 == thr0)
        b1 = (inv >> 10) & 0x7FF
        take = m0 & (b1 < thr1)
        ti = take.to(tl.int32)
        n_take = tl.sum(ti, axis=0)
        if n_take > 0:
            pos = found + tl.cumsum(ti, axis=0) - 1
            tl.store(out_row + pos, cols, mask=take)
            found += n_take
        eq1 = m0 & (b1 == thr1)
        b2 = inv & 0x3FF
        tl.atomic_add(h0 + b2, ones, mask=eq1, sem="relaxed", scope="cta")
    tl.debug_barrier()

    need = TOPK - found
    if need <= 0:
        return

    thr2, lt2, _ = _find_threshold_bin(h0, need, NBINS=1024, BLOCK=512)
    eq_found = found + lt2

    for tile_idx in range(0, n_tiles):
        cols = tile_idx * CHUNK + offs
        in_r = cols < valid
        x = tl.load(score_row + cols, mask=in_r, other=-float("inf"))
        inv = _fp32_to_inv_i32(x)
        b0 = ((inv >> 21) & 0x7FF) ^ 0x400
        b1 = (inv >> 10) & 0x7FF
        b2 = inv & 0x3FF
        m1 = in_r & (b0 == thr0) & (b1 == thr1)
        take_lt = m1 & (b2 < thr2)
        take_eq = m1 & (b2 == thr2)
        packed_tail = take_lt.to(tl.int32) + (take_eq.to(tl.int32) << 16)
        packed_tail_total = tl.sum(packed_tail, axis=0)
        if packed_tail_total > 0:
            packed_tail_scan = tl.cumsum(packed_tail, axis=0)
            n_lt = packed_tail_total & 0xFFFF
            n_eq = packed_tail_total >> 16
            if n_lt > 0:
                pos_lt = found + (packed_tail_scan & 0xFFFF) - 1
                tl.store(out_row + pos_lt, cols, mask=take_lt)
                found += n_lt
            if n_eq > 0:
                pos_eq = eq_found + (packed_tail_scan >> 16) - 1
                tl.store(out_row + pos_eq, cols, mask=take_eq & (pos_eq < TOPK))
                eq_found += n_eq


@triton.jit(do_not_specialize=["max_keys", "num_requests"])
def _hygon_bitonic_topk(
    scores_ptr,
    q_ends_ptr,
    k_meta_ptr,
    out_indices_ptr,
    out_values_ptr,
    max_keys: tl.int64,
    num_requests,
    BLOCK: tl.constexpr,
    SPARSE_COUNT: tl.constexpr,
    SPARSE_MODE: tl.constexpr,
    IS_PAGED: tl.constexpr,
    RETURN_VALUE: tl.constexpr,
):
    """Single-kernel descending packed-int64 bitonic sort for `max_keys <= 8192`."""
    row = tl.program_id(0)
    _, _, raw_valid = _row_meta(
        q_ends_ptr, k_meta_ptr, row, num_requests, SPARSE_MODE, IS_PAGED
    )
    valid = tl.minimum(max_keys.to(tl.int32), raw_valid)
    cols = tl.arange(0, BLOCK)
    active = cols < valid
    sc = tl.load(
        scores_ptr + row.to(tl.int64) * max_keys + cols,
        mask=active,
        other=-float("inf"),
    )
    bits = sc.to(tl.int32, bitcast=True)
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    oi32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    oi32 = tl.where(is_nan, 0x7FFFFFFF, oi32)
    oi32 = tl.where(active, oi32, -2147483648)
    inv_id = (0x7FFFFFFF - cols).to(tl.int64)
    packed = (oi32.to(tl.int64) << 32) | inv_id
    sp = tl.sort(packed, dim=0, descending=True)

    out_mask = cols < SPARSE_COUNT
    valid_out = cols < valid
    row_out = row.to(tl.int64) * SPARSE_COUNT
    out_id = (0x7FFFFFFF - (sp & 0x7FFFFFFF)).to(tl.int32)
    tl.store(
        out_indices_ptr + row_out + cols,
        tl.where(valid_out, out_id, -1),
        mask=out_mask,
    )
    if RETURN_VALUE:
        hi = (sp >> 32).to(tl.int32)
        orig_bits = hi ^ ((hi >> 31) & 0x7FFFFFFF)
        out_val = orig_bits.to(tl.float32, bitcast=True)
        out_val = tl.where(valid_out, out_val, -float("inf")).to(
            out_values_ptr.dtype.element_ty
        )
        tl.store(out_values_ptr + row_out + cols, out_val, mask=out_mask)
    if SPARSE_COUNT > BLOCK:
        for base in tl.static_range(BLOCK, SPARSE_COUNT, 512):
            pos = base + tl.arange(0, 512)
            pmask = pos < SPARSE_COUNT
            tl.store(out_indices_ptr + row_out + pos, -1, mask=pmask)
            if RETURN_VALUE:
                neg_inf = tl.full([512], -float("inf"), dtype=tl.float32).to(
                    out_values_ptr.dtype.element_ty
                )
                tl.store(out_values_ptr + row_out + pos, neg_inf, mask=pmask)


def _hygon_lightning_indexer_impl(
    query,
    key,
    weights,
    ends,
    key_meta,
    block_table,
    out,
    values,
    *,
    layout_key="PA_BSND",
    sparse_count=512,
    sparse_mode=3,
    return_value=False,
    use_tle,
    active_max,
):
    num_tokens, num_heads, head_dim = query.shape
    if not num_tokens:
        return out, values
    num_reqs = key_meta.numel()
    max_keys = active_max
    if not max_keys:
        fill_empty_outputs(out, values, return_value)
        return out, values

    is_paged = layout_key == "PA_BSND"
    if not return_value and max_keys <= sparse_count:
        chunk = min(512, max(16, triton.next_power_of_2(sparse_count)))
        _hygon_direct_indices[(num_tokens,)](
            ends,
            key_meta,
            out,
            num_reqs,
            sparse_count,
            sparse_mode,
            is_paged,
            chunk,
            num_warps=4,
        )
        return out, values

    tile_k = 128
    k_steps = (
        8 if (num_tokens >= 32 and max_keys >= 1024) else (4 if num_tokens >= 32 else 1)
    )
    k_groups = triton.cdiv(max_keys, tile_k * k_steps)
    if k_groups > 65535 or num_tokens * max_keys >= 2**31:
        raise NotImplementedError("score workspace exceeds supported launch limits")

    scores = torch.empty(
        (num_tokens, max_keys), dtype=torch.float32, device=query.device
    )
    page_size = key.shape[1] if is_paged else 1
    table_width = block_table.shape[1] if is_paged else 1
    bt_ptr = block_table if is_paged else ends
    block_h = max(16, triton.next_power_of_2(num_heads))
    block_d = max(32, triton.next_power_of_2(head_dim))
    skip_short_rows = not return_value
    _paged_scores[(num_tokens, k_groups)](
        query,
        key,
        weights,
        ends,
        key_meta,
        bt_ptr,
        scores,
        table_width,
        max_keys,
        num_reqs,
        num_heads,
        head_dim,
        page_size,
        block_h,
        block_d,
        tile_k,
        k_steps,
        sparse_count,
        sparse_mode,
        is_paged,
        skip_short_rows,
        use_tle,
        num_warps=4,
    )

    if not return_value:
        hist = torch.empty((num_tokens, 4096), dtype=torch.int32, device=query.device)
        radix_chunk = 4096 if max_keys >= 16384 else 2048
        _hygon_radix_topk[(num_tokens,)](
            scores,
            ends,
            key_meta,
            hist,
            out,
            max_keys,
            num_reqs,
            sparse_count,
            sparse_mode,
            is_paged,
            radix_chunk,
            num_warps=8,
        )
        return out, values

    if max_keys <= 8192:
        block = max(64, triton.next_power_of_2(max_keys))
        num_warps = 4 if block <= 2048 else 8
        _hygon_bitonic_topk[(num_tokens,)](
            scores,
            ends,
            key_meta,
            out,
            values,
            max_keys,
            num_reqs,
            block,
            sparse_count,
            sparse_mode,
            is_paged,
            True,
            num_warps=num_warps,
        )
        return out, values

    select_topk_sorted(
        scores,
        None,
        out,
        values,
        sparse_count=sparse_count,
        return_value=True,
        ends=ends,
        key_meta=key_meta,
        num_requests=num_reqs,
        sparse_mode=sparse_mode,
        is_paged=is_paged,
    )
    return out, values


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
    """Hygon v0/v1/v2 TND LightningIndexer entry registered in backend._hygon.ops.

    Defaults to pure-Triton ``v0`` when ``GET_FLAGGEMS_VERSION`` is unset (``v1``/``v2``
    enable the TLE ``extract_tile`` store path explicitly via ``GET_FLAGGEMS_VERSION``).

    Ordering contract:
    - When ``return_value=False``, only the set of top-``min(valid, sparse_count)``
      indices (padded with ``-1``) is guaranteed; rows with ``valid <= sparse_count``
      emit sequential ``0..valid-1`` without scoring to avoid wasted compute.
    - When ``return_value=True`` (``layout_key="TND"``), indices and values are
      returned in descending score order (ties broken by smaller index).

    Host-sync avoidance:
    - Pass ``max_key_len`` (scalar upper bound on visible key length) to skip
      device-to-host length reads and allow HIP/CUDA graph capture.
    """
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
            default_version="v0",
            max_key_len=max_key_len,
            host_seq_lengths_query=host_seq_lengths_query,
            host_seq_lengths_key=host_seq_lengths_key,
        )
    )
    is_paged = layout_key == "PA_BSND"
    num_tokens = query.shape[0]
    use_tle = version != "v0"
    with torch.cuda.device(query.device):
        # Hoist host-only setup and output allocations ahead of the optional metadata
        # D2H sync so they overlap with prior GPU work on the active stream.
        out = torch.empty(
            (num_tokens, 1, sparse_count), dtype=torch.int32, device=query.device
        )
        values = (
            torch.empty(
                (num_tokens, 1, sparse_count), dtype=query.dtype, device=query.device
            )
            if return_value
            else torch.empty((0,), dtype=query.dtype, device=query.device)
        )
        if use_tle and num_tokens > 0:
            _init_hcu_tle()
        active_max, _host_ends, _host_lengths = _resolve_active_max(
            ends,
            key_meta,
            num_tokens=num_tokens,
            capacity=capacity,
            is_paged=is_paged,
            max_key_len=max_key_len,
            host_seq_lengths_query=host_seq_lengths_query,
            host_seq_lengths_key=host_seq_lengths_key,
        )
        return _hygon_lightning_indexer_impl(
            query,
            key,
            weights,
            ends,
            key_meta,
            block_table,
            out,
            values,
            layout_key=layout_key,
            sparse_count=sparse_count,
            sparse_mode=sparse_mode,
            return_value=return_value,
            use_tle=use_tle,
            active_max=active_max,
        )
