# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Ascend packed QSA, FIA and GBSA dispatch."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, groupby

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.qwen4.qsa_sparse_paged_attention import (
    _QSA_MIN_BLOCK_M,
    _SPLIT_CAP_TILE_WIDTH,
    _qsa_merge_splitk_kernel,
    _select_launch_config,
    _select_splits,
)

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


_PAGE_SIZE = 128
_HEAD_DIM = 256
_QUERY_HEADS = 6
_QUERY_TILE = 4096
_MASK_BUDGET_BYTES = 64 * 1024 * 1024
_MAX_BATCH = 32
_SOFTMAX_SCALE = _HEAD_DIM**-0.5
_LAUNCH_OPTIONS = dict(
    enable_fp_fusion=False, disable_auto_inject_block_sync=True, multibuffer=False
)


@lru_cache(maxsize=None)
def _cube_cores(device_index):
    return torch.npu.get_device_limit(device_index)["cube_core_num"]


def _plan_equal_group_chunks(q_lengths, kv_lengths):
    first = 0
    for (q, kv), requests in groupby(zip(q_lengths, kv_lengths)):
        count = sum(1 for _ in requests)
        width = triton.cdiv(kv, _PAGE_SIZE) * _PAGE_SIZE
        capacity = max(
            1, min(_MAX_BATCH, _QUERY_TILE // q, _MASK_BUDGET_BYTES // (q * width))
        )
        for start in range(first, first + count, capacity):
            yield start, min(first + count, start + capacity), q, kv
        first += count


def _plan_groups(q_lengths, kv_lengths):
    # Keep the vendor-sized chunks for long Q. Merge adjacent short-Q chunks
    # while keeping the per-launch query and mask workspace limits.
    pending = None
    for first, end, q_len, kv_len in _plan_equal_group_chunks(q_lengths, kv_lengths):
        width = triton.cdiv(kv_len, _PAGE_SIZE) * _PAGE_SIZE
        capacity = min(256, _QUERY_TILE // q_len, _MASK_BUDGET_BYTES // (q_len * width))
        if (
            pending is not None
            and q_len <= 8
            and pending[1] == first
            and pending[2:] == (q_len, kv_len)
            and end - pending[0] <= capacity
        ):
            pending = (pending[0], end, q_len, kv_len)
        else:
            if pending is not None:
                yield pending
            pending = (first, end, q_len, kv_len)
    if pending is not None:
        yield pending


def _prepare_pages(key, value, table, kv_length, kernels):
    page_stride = _PAGE_SIZE * _HEAD_DIM
    factor = key.stride(0) // page_stride
    blocks = key.shape[0]
    pages = triton.cdiv(kv_length, _PAGE_SIZE)
    shape = ((blocks - 1) * factor + 1, _PAGE_SIZE, _HEAD_DIM)
    strides = (page_stride, _HEAD_DIM, 1)
    mapped = torch.empty((len(table), pages), dtype=torch.int32, device=table.device)
    kernels._remap_page_table[(len(table), triton.cdiv(pages, 32))](
        table, mapped, *table.stride(), pages, factor, 32, num_warps=1
    )
    return key.as_strided(shape, strides), value.as_strided(shape, strides), mapped


def _build_mask(compact, visible, kv_length, width, kernels, *, fp32):
    rows, cols = compact.shape
    groups = cols - 3
    words = width // 4
    bits = torch.empty((rows, words), dtype=torch.int32, device=compact.device)
    selected = torch.empty((rows,), dtype=torch.bool, device=compact.device)
    # One key per input group and one per output word fit in a 2048-element
    # device sort tile for this range. Other shapes use the histogram.
    if (
        fp32
        and groups == 512
        and 512 <= words <= 1536
        and hasattr(kernels.ascend, "sort")
    ):
        kernels._qsa130_sort_mask[(rows,)](
            compact,
            visible,
            bits,
            selected,
            kv_length,
            *compact.stride(),
            visible.stride(0),
            words,
            triton.next_power_of_2(512 + words),
            True,
            num_warps=2,
            multibuffer=False,
        )
        return bits.view(torch.bool), selected
    args = (
        compact,
        visible,
        bits,
        selected,
        kv_length,
        *compact.stride(),
        visible.stride(0),
        groups,
        triton.next_power_of_2(groups),
        words,
        triton.next_power_of_2(words + 1),
    )
    if fp32 and 16 <= groups <= 512 and words <= 8192:
        kernels._qsa103_mask_words[(rows,)](*args, False, num_warps=2)
    else:
        kernels._build_mask_words[(rows,)](*args, num_warps=2)
    return bits.view(torch.bool), selected


def _workspace(q, workers):
    scores = torch.empty((workers, 3, 128, 512), dtype=torch.float32, device=q.device)
    probs = torch.empty_like(scores, dtype=q.dtype)
    pv = torch.empty((workers, 3, 128, 256), dtype=torch.float32, device=q.device)
    acc = torch.empty((workers, 128, 256), dtype=torch.float32, device=q.device)
    return scores, probs, pv, acc


def _short_group(q, k, v, table, compact, visible, kv_length, out, size, kernels):
    q_length = len(q) // size
    width = triton.cdiv(kv_length, _PAGE_SIZE) * _PAGE_SIZE
    mask, chosen = _build_mask(compact, visible, kv_length, width, kernels, fp32=False)
    options = dict(num_warps=2, num_stages=1, multibuffer=False)
    split_four = q_length == 1 and 17 <= size <= 24 and kv_length >= 2048
    if (size >= 8 or q_length > 1) and not split_four:
        splits = 2 if q_length == 1 and 8 <= size <= 15 and kv_length >= 2048 else 1
        partial, lse = out, out
        if splits > 1:
            partial = torch.empty(
                (splits, size, _QUERY_HEADS, _HEAD_DIM),
                dtype=torch.float32,
                device=q.device,
            )
            lse = torch.empty(
                (splits, _QUERY_HEADS, size), dtype=torch.float32, device=q.device
            )
        grid = (size, triton.cdiv(q_length * _QUERY_HEADS, 16), splits)
        args = (
            q,
            k,
            v,
            table,
            mask,
            visible,
            chosen,
            partial,
            lse,
            size,
            q_length,
            kv_length,
            table.stride(0),
            mask.stride(0),
        )
        if q_length <= 2:
            kernels._qsa127_short[grid](*args, splits, False, 1, **options)
        else:
            page_tile = triton.next_power_of_2(triton.cdiv(kv_length, _PAGE_SIZE))
            kernels._qsa126_short[grid](*args, page_tile, False, splits, **options)
        if splits > 1:
            kernels._qsa77_merge_blocks[(triton.cdiv(size * _QUERY_HEADS, 8),)](
                partial, lse, out, size, splits, 8, num_warps=2
            )
        return

    if q_length == 1:
        splits = 1
        if kv_length >= 2048 and size <= 24:
            splits = 8 if size == 1 else 4
        partial, lse = out, out
        if splits > 1:
            partial = torch.empty(
                (splits, size, _QUERY_HEADS, _HEAD_DIM),
                dtype=torch.float32,
                device=q.device,
            )
            lse = torch.empty(
                (splits, _QUERY_HEADS, size), dtype=torch.float32, device=q.device
            )
        kernels._qsa81_q1_paged[(size, splits)](
            q,
            k,
            v,
            table,
            mask,
            visible,
            chosen,
            partial,
            lse,
            size,
            kv_length,
            table.stride(0),
            mask.stride(0),
            _PAGE_SIZE,
            splits,
            **options,
        )
        if splits == 4:
            kernels._qsa77_merge_blocks[(triton.cdiv(size * _QUERY_HEADS, 8),)](
                partial, lse, out, size, splits, 8, num_warps=2
            )
        elif splits == 8:
            kernels._qsa122_merge8[(triton.cdiv(size * _QUERY_HEADS, 4), 2)](
                partial, lse, out, size, splits, 4, 128, num_warps=2
            )
    else:
        block_m = 32
        kernels._qsa82_grouped_paged[
            (size, triton.cdiv(q_length * _QUERY_HEADS, block_m))
        ](
            q,
            k,
            v,
            table,
            mask,
            visible,
            chosen,
            out,
            q_length,
            kv_length,
            table.stride(0),
            mask.stride(0),
            block_m,
            _PAGE_SIZE,
            num_warps=2,
            num_stages=1,
            multibuffer=False,
        )


def _long_group(q, k, v, table, compact, visible, kv_length, out, size, kernels):
    q_length = len(q) // size
    width = triton.cdiv(kv_length, 512) * 512
    kp = torch.empty((size, width, _HEAD_DIM), dtype=k.dtype, device=k.device)
    vp = torch.empty_like(kp)
    kernels._qsa79_pack_kv[(width // _PAGE_SIZE, size)](
        k, v, table, kp, vp, table.stride(0), kv_length, width
    )
    mask_width = triton.cdiv(kv_length, _PAGE_SIZE) * _PAGE_SIZE
    mask, chosen = _build_mask(
        compact, visible, kv_length, mask_width, kernels, fp32=True
    )
    pitch = triton.cdiv(q_length, 16) * 16
    head_tiles = triton.cdiv(pitch * _QUERY_HEADS, 128)
    q_tiles = triton.cdiv(q_length, 128)
    if head_tiles < _QUERY_HEADS * q_tiles:
        total = head_tiles * 128
        packed = torch.empty((size, total, _HEAD_DIM), dtype=q.dtype, device=q.device)
        kernels._qsa102_pack_heads[
            (size, _QUERY_HEADS, triton.cdiv(total - (_QUERY_HEADS - 1) * pitch, 128))
        ](q, packed, q_length, pitch, total)
        workers = min(head_tiles * size, _cube_cores(q.device.index))
        score, probs, pv, acc = _workspace(q, workers)
        kernels._qsa102_grouped_heads[(workers,)](
            packed,
            kp,
            vp,
            out,
            score,
            probs,
            pv,
            acc,
            mask,
            visible,
            chosen,
            size,
            q_length,
            pitch,
            head_tiles,
            kv_length,
            width,
            mask.stride(0),
            *out.stride()[:2],
            True,
            0,
            16,
            **_LAUNCH_OPTIONS,
        )
        return

    packed = torch.empty(
        (size, q_tiles, _QUERY_HEADS, 128, _HEAD_DIM), dtype=q.dtype, device=q.device
    )
    kernels._qsa79_pack_query[(size, q_tiles, _QUERY_HEADS)](
        q, packed, q_length, q_tiles
    )
    tasks = q_tiles * _QUERY_HEADS
    workers = min(tasks * size, _cube_cores(q.device.index))
    score, probs, pv, acc = _workspace(q, workers)
    lse = torch.empty((_QUERY_HEADS, len(q)), dtype=torch.float32, device=q.device)
    kernels._qsa75_vfirst[(workers,)](
        packed,
        q,
        kp,
        vp,
        out,
        lse,
        score,
        probs,
        pv,
        acc,
        _QUERY_HEADS,
        1,
        len(q),
        kv_length,
        _SOFTMAX_SCALE,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        width,
        tasks,
        False,
        mask,
        visible,
        chosen,
        mask.stride(0),
        BATCH=size,
        **_LAUNCH_OPTIONS,
    )


def _single_long(q, k, v, table, compact, visible, kv_length, out, kernels):
    width = triton.cdiv(kv_length, 512) * 512
    if table is None and width == kv_length:
        kp, vp = k.view(width, _HEAD_DIM), v.view(width, _HEAD_DIM)
    else:
        kp = torch.empty((width, _HEAD_DIM), dtype=q.dtype, device=q.device)
        vp = torch.empty_like(kp)
        grid = (width // _PAGE_SIZE,)
        if table is None:
            kernels._pack_fia_dense[grid](k, v, kp, vp, kv_length)
        else:
            kernels._pack_paged_with_scalar_length[grid](
                k, v, table, kp, vp, kv_length, width
            )
    width_mask = (
        triton.cdiv(kv_length, 32) * 32
        if table is None
        else table.shape[1] * _PAGE_SIZE
    )
    q_tile = min(_QUERY_TILE, max(1, _MASK_BUDGET_BYTES // width_mask))
    splits = 2 if kv_length >= 8192 and len(q) <= 1024 else 1
    for start in range(0, len(q), q_tile):
        stop = min(start + q_tile, len(q))
        qt, ot, vis = q[start:stop], out[start:stop], visible[start:stop]
        mask, chosen = _build_mask(
            compact[start:stop], vis, kv_length, width_mask, kernels, fp32=True
        )
        rows = len(qt)
        tiles = triton.cdiv(rows, 128)
        packed = qt
        if rows % 128:
            packed = torch.empty(
                (tiles, _QUERY_HEADS, 128, _HEAD_DIM), dtype=q.dtype, device=q.device
            )
            kernels._qsa65_pack_query[(tiles, _QUERY_HEADS)](
                qt, packed, rows, _QUERY_HEADS
            )
        tasks = tiles * _QUERY_HEADS
        workers = min(tasks * splits, _cube_cores(q.device.index))
        score, probs, pv, acc = _workspace(q, workers)
        lse = torch.empty(
            (splits, _QUERY_HEADS, rows), dtype=torch.float32, device=q.device
        )
        partial = (
            ot
            if splits == 1
            else torch.empty(
                (splits, rows, _QUERY_HEADS, _HEAD_DIM),
                dtype=torch.float32,
                device=q.device,
            )
        )
        args = (
            packed,
            qt,
            kp,
            vp,
            partial,
            lse,
            score,
            probs,
            pv,
            acc,
            _QUERY_HEADS,
            1,
            rows,
            kv_length,
            _SOFTMAX_SCALE,
            qt.stride(0),
            qt.stride(1),
            ot.stride(0),
            ot.stride(1),
            width,
            tasks,
            True,
            mask,
            vis,
            chosen,
            mask.stride(0),
        )
        if splits == 1:
            kernels._qsa75_vfirst[(workers,)](*args, **_LAUNCH_OPTIONS)
        else:
            kernels._qsa75_split_coreloops[(workers,)](
                *args, "vfirst", splits, **_LAUNCH_OPTIONS
            )
            kernels._qsa75_merge_split2[(rows * _QUERY_HEADS,)](partial, lse, ot, rows)


@lru_cache(maxsize=1)
def _load_fia_kernels():
    # Keep the optional extension out of the import path for packed QSA and GBSA.
    try:
        import triton.experimental.tle as tle
    except ImportError as exc:
        raise RuntimeError("Ascend QSA FIA requires FlagTree with Triton-TLE") from exc

    supports = getattr(tle, "is_tle_supported", None)
    features = (
        "dsa.alloc",
        "dsa.copy",
        "dsa.extract_slice",
        "dsa.subview",
        "dsa.to_buffer",
        "dsa.to_tensor",
    )
    if callable(supports) and not supports(features):
        raise RuntimeError("Ascend QSA FIA requires Triton-TLE DSA support")

    # Older FlagTree releases expose the intrinsics without a capability registry.
    try:
        from . import _qsa_fia_kernels
    except ImportError as exc:
        raise RuntimeError("Ascend QSA FIA requires Ascend TLE intrinsics") from exc
    return _qsa_fia_kernels


def qsa_fia_paged_attention(
    query,
    key,
    value,
    compact_indices,
    visible_lens,
    q_lengths,
    kv_lengths,
    output,
    *,
    block_table,
):
    """Compute ungated QSA attention for adjacent requests with explicit lengths.

    Q and output are contiguous BF16 [T, 6, 256]. The compact input has one
    row per Q token with up to 512 four-token groups and three tail slots.
    Paged K/V are [P, 128, 256] or [P, 128, 1, 256]. Active pages in the table
    must refer to valid physical pages. The output buffer must be caller-owned
    and must not overlap the inputs. Dense K/V are supported for one request.
    """
    if (
        query.ndim != 3
        or query.shape[1:] != (_QUERY_HEADS, _HEAD_DIM)
        or query.dtype != torch.bfloat16
        or query.device.type != "npu"
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or output.shape != query.shape
        or output.dtype != query.dtype
    ):
        raise ValueError("QSA FIA requires BF16 Q6/KV1/D256 on Ascend")
    rows = len(query)
    if (
        len(q_lengths) != len(kv_lengths)
        or sum(q_lengths) != rows
        or any(q <= 0 or kv < q for q, kv in zip(q_lengths, kv_lengths))
    ):
        raise ValueError("Q/KV lengths must describe all query rows")
    if (
        compact_indices.ndim != 2
        or compact_indices.shape[0] != rows
        or not 4 <= compact_indices.shape[1] <= 515
        or visible_lens.shape != (rows,)
        or compact_indices.dtype != torch.int32
        or visible_lens.dtype != torch.int32
        or not visible_lens.is_contiguous()
        or not query.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError(
            "Expected compact QSA groups, visibility and contiguous Q/output"
        )
    inputs = (query, key, value, compact_indices, visible_lens)
    if any(t.device != query.device for t in (*inputs, output)):
        raise ValueError("QSA FIA tensors must share one device")
    if not rows:
        return output
    if any(
        t.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
        for t in inputs
    ):
        raise ValueError("QSA FIA output must not share storage with inputs")

    if block_table is None:
        expected = kv_lengths[0] * _HEAD_DIM
        if (
            len(q_lengths) != 1
            or key.numel() != expected
            or value.numel() != expected
            or not key.is_contiguous()
            or not value.is_contiguous()
        ):
            raise ValueError("Expected one request with dense contiguous KV")
    else:
        if key.ndim == 4 and value.ndim == 4 and key.shape[2] == value.shape[2] == 1:
            key, value = key.squeeze(2), value.squeeze(2)
        page_stride = _PAGE_SIZE * _HEAD_DIM
        if (
            key.ndim != 3
            or key.shape[1:] != (_PAGE_SIZE, _HEAD_DIM)
            or key.shape[0] == 0
            or value.shape != key.shape
            or value.stride() != key.stride()
            or key.stride()[1:] != (_HEAD_DIM, 1)
            or key.stride(0) < page_stride
            or key.stride(0) % page_stride
            or block_table.ndim != 2
            or len(block_table) != len(q_lengths)
            or block_table.shape[1] < triton.cdiv(max(kv_lengths), _PAGE_SIZE)
            or block_table.dtype != torch.int32
            or block_table.device != query.device
            or block_table.untyped_storage().data_ptr()
            == output.untyped_storage().data_ptr()
        ):
            raise ValueError("Expected valid page128 K/V tensors and block table")

    kernels = _load_fia_kernels()

    if block_table is None:
        _single_long(
            query,
            key,
            value,
            None,
            compact_indices,
            visible_lens,
            kv_lengths[0],
            output,
            kernels,
        )
        return output

    starts = list(accumulate(q_lengths, initial=0))
    for first, end, q_len, kv_len in _plan_groups(q_lengths, kv_lengths):
        rows = slice(starts[first], starts[end])
        q, compact, visible, dst = (
            query[rows],
            compact_indices[rows],
            visible_lens[rows],
            output[rows],
        )
        table = block_table[first:end]
        size = end - first
        k, v = key, value
        if q_len <= 8 or size == 1 or not key.is_contiguous() or table.stride(1) != 1:
            k, v, table = _prepare_pages(k, v, table, kv_len, kernels)
        if q_len <= 8:
            _short_group(q, k, v, table, compact, visible, kv_len, dst, size, kernels)
        elif size == 1:
            _single_long(q, k, v, table, compact, visible, kv_len, dst, kernels)
        else:
            _long_group(q, k, v, table, compact, visible, kv_len, dst, size, kernels)
    return output


def qsa_fia_attention(
    query,
    key,
    value,
    compact_indices,
    visible_lens,
    kv_length,
    output,
    *,
    block_table=None,
    kv_lengths=None,
):
    """Match the vendor entry for one request or a batch with one Q per request."""
    if kv_lengths is None:
        lengths = [kv_length]
        q_lengths = [len(query)]
        if not len(query):
            lengths = q_lengths = []
    else:
        lengths = kv_lengths
        q_lengths = (
            [1] * len(lengths) if len(lengths) > 1 else [len(query)] * len(lengths)
        )
        if len(lengths) > 1 and block_table is None:
            raise ValueError("Batched QSA FIA requires paged KV")
    return qsa_fia_paged_attention(
        query,
        key,
        value,
        compact_indices,
        visible_lens,
        q_lengths,
        lengths,
        output,
        block_table=block_table,
    )


# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_compute_single_branch(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    CONTIGUOUS_K: tl.constexpr = False,
    FOLD_SCORE_SCALE: tl.constexpr = False,
    PREFETCH_PAGE_TABLE: tl.constexpr = False,
    NO_K_MASK: tl.constexpr = False,
    NO_V_MASK: tl.constexpr = False,
    FUSE_OUTPUT_GATE: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    # Experimental full-row prefetch: valid for the guarded width-539 workload.
    page_slots_539 = tl.arange(0, 1024)
    page_values_539 = tl.load(
        block_table_ptr + safe_request * stride_table_req + page_slots_539,
        mask=(page_slots_539 < PAGE_TABLE_WIDTH)
        & (request >= 0)
        & (request < num_requests),
        other=-1,
    )
    page_values_539 = tl.where(
        (page_values_539 >= 0) & (page_values_539 < num_cache_blocks),
        page_values_539,
        -1,
    ).to(tl.float32)

    # Ascend baseline contract: all columns are token indices; -1 is invalid.
    valid_count = TOPK

    # Cache the request's short page table once per program. Other shapes
    # retain the original per-index lookup below.
    if (
        PREFETCH_PAGE_TABLE
        and PAGE_TABLE_WIDTH == 88
        and NUM_SPLITS == 1
        and BLOCK_N == 64
        and GROUP_SIZE == 6
        and HEAD_DIM == 256
    ):
        page_slots = tl.arange(0, 128)
        table_values = tl.load(
            block_table_ptr + safe_request * stride_table_req + page_slots,
            mask=(page_slots < PAGE_TABLE_WIDTH)
            & (request >= 0)
            & (request < num_requests),
            other=-1,
        )
        # gather supports float32, but not int32 in the installed FlagTree.
        # Invalid IDs become -1; valid IDs are exactly representable because
        # the host enables this path only for <= 2**24 cache blocks.
        table_values = tl.where(
            (table_values >= 0) & (table_values < num_cache_blocks), table_values, -1
        ).to(tl.float32)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    # Attempt to hoist invariant Q transpose out of the KV loop.
    query_t = tl.trans(query)
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    if IS_FP8 or not FOLD_SCORE_SCALE:
        score_scale = softmax_scale * 1.4426950408889634
    else:
        score_scale = (HEAD_DIM**-0.5) * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    # The router selects this branch only after checking all 512 groups and the request page table.
    if NO_K_MASK and NO_V_MASK:
        for tile in range(split_id, tile_end, NUM_SPLITS):
            group_slots = tl.arange(0, BLOCK_N // 4)
            group = tl.load(
                indices_ptr
                + row * stride_indices_row
                + tile * (BLOCK_N // 4)
                + group_slots
            )
            group_page = group // (PAGE_SIZE // 4)
            page_fp = tl.gather(page_values_539, group_page, axis=0)
            gpage = page_fp.to(tl.int64)
            goffset = (group % (PAGE_SIZE // 4)) * 4
            gd = tl.arange(0, 4 * HEAD_DIM)
            packed_k = tl.load(
                k_cache_ptr
                + gpage[:, None] * stride_k_block
                + goffset[:, None] * stride_k_token
                + gd[None, :]
            )
            keys = tl.reshape(packed_k, (BLOCK_N, HEAD_DIM))
            packed_v = tl.load(
                v_cache_ptr
                + gpage[:, None] * stride_v_block
                + goffset[:, None] * stride_v_token
                + gd[None, :]
            )
            values = tl.reshape(packed_v, (BLOCK_N, HEAD_DIM))
            if IS_FP8:
                keys = keys.to(query.dtype)
            scores = tl.trans(tl.dot(keys, query_t)) * score_scale
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.math.exp2(scores - next_max[:, None])
            if IS_FP8:
                values = values.to(tl.float16)
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None]
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max
    else:
        for tile in range(split_id, tile_end, NUM_SPLITS):
            columns = tile * BLOCK_N + column_offsets  # noqa: F841
            # EXPERIMENT: fetch one page per four-token group, use 1-D gather
            # to avoid the 2-D broadcast/reshape that overflowed UB in trial 15.
            # Host guards physical page IDs to the exact float32 integer range.
            local = tl.arange(0, BLOCK_N)
            group_cols = tile * (BLOCK_N // 4) + local
            group = tl.load(
                indices_ptr + row * stride_indices_row + group_cols,
                mask=(local < BLOCK_N // 4) & (group_cols < TOPK // 4),
                other=-1,
            )
            group_page = tl.maximum(group, 0) // (PAGE_SIZE // 4)
            group_valid = (
                (local < BLOCK_N // 4)
                & (group_cols < TOPK // 4)
                & (request >= 0)
                & (request < num_requests)
                & (group >= 0)
                & (group_page < PAGE_TABLE_WIDTH)
            )
            selected_page = tl.gather(
                page_values_539, tl.minimum(group_page, PAGE_TABLE_WIDTH - 1), axis=0
            ).to(tl.int32)
            group_valid &= (selected_page >= 0) & (selected_page < num_cache_blocks)
            encoded_page = tl.where(group_valid, selected_page, -1).to(tl.float32)
            # Offsets are 0..124 and thus always exact as float32.
            encoded_offset = ((tl.maximum(group, 0) % (PAGE_SIZE // 4)) * 4).to(
                tl.float32
            )
            physical_page = tl.gather(encoded_page, local // 4, axis=0).to(tl.int32)
            page_offset = (  # noqa: F841
                tl.gather(encoded_offset, local // 4, axis=0).to(tl.int32) + local % 4
            )
            valid = physical_page >= 0
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)  # noqa: F841
            # Pack four consecutive token rows into one 4*D contiguous load.
            gcols = tl.arange(0, BLOCK_N // 4)
            gpage = tl.gather(encoded_page, gcols, axis=0).to(tl.int32)
            goffset = tl.gather(encoded_offset, gcols, axis=0).to(tl.int32)
            gvalid = gpage >= 0
            safe_gpage = tl.maximum(gpage, 0).to(tl.int64)
            gd = tl.arange(0, 4 * HEAD_DIM)
            # Experimental group load: K is [N,D], the left operand of dot.
            if NO_K_MASK:
                packed_k = tl.load(
                    k_cache_ptr
                    + safe_gpage[:, None] * stride_k_block
                    + goffset[:, None] * stride_k_token
                    + gd[None, :]
                )
            else:
                packed_k = tl.load(
                    k_cache_ptr
                    + safe_gpage[:, None] * stride_k_block
                    + goffset[:, None] * stride_k_token
                    + gd[None, :],
                    mask=gvalid[:, None],
                    other=0.0,
                )
            keys = tl.reshape(packed_k, (BLOCK_N, HEAD_DIM))
            if NO_V_MASK:
                packed_v = tl.load(
                    v_cache_ptr
                    + safe_gpage[:, None] * stride_v_block
                    + goffset[:, None] * stride_v_token
                    + gd[None, :]
                )
            else:
                packed_v = tl.load(
                    v_cache_ptr
                    + safe_gpage[:, None] * stride_v_block
                    + goffset[:, None] * stride_v_token
                    + gd[None, :],
                    mask=gvalid[:, None],
                    other=0.0,
                )
            values = tl.reshape(packed_v, (BLOCK_N, HEAD_DIM))
            if IS_FP8:
                # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (fp8 QK
                # measured slower here and less accurate).
                keys = keys.to(query.dtype)
            # QK^T = (K Q^T)^T; transpose only the smaller Q and score tiles.
            scores = tl.trans(tl.dot(keys, query_t))
            # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
            # caches the K dequant scale is already folded into softmax_scale on the
            # host.
            scores *= score_scale
            scores = tl.where(valid[None, :], scores, -1.0e20)
            next_max = tl.maximum(max_value, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_value - next_max)
            probabilities = tl.where(
                valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
            )
            if IS_FP8:
                # Dequant V to fp16 (not bf16) for the PV dot: P <= 1 (online
                # softmax) so fp16 has the range, its wider mantissa is more
                # accurate, and the fp8->fp16 upcast with an fp16 PV dot is faster.
                values = values.to(tl.float16)
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
            max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        if FUSE_OUTPUT_GATE:
            gate_value = tl.load(
                output_gate_ptr
                + row * stride_output_gate_row
                + (first_head + head_offsets[:, None]) * stride_output_gate_head
                + dim_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            # Reproduce the BF16 attention store before the original FP32 gate kernel.
            attention_bf16 = normalized_output.to(tl.bfloat16).to(tl.float32)
            normalized_output = attention_bf16 * tl.sigmoid(gate_value)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _gbsa_full_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    row_flags_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    CONTIGUOUS_K: tl.constexpr = False,
    FOLD_SCORE_SCALE: tl.constexpr = False,
    PREFETCH_PAGE_TABLE: tl.constexpr = False,
    NO_K_MASK: tl.constexpr = False,
    NO_V_MASK: tl.constexpr = False,
    FUSE_OUTPUT_GATE: tl.constexpr = False,
    RUN_FULL: tl.constexpr = True,
) -> None:
    row = tl.program_id(0)
    if tl.load(row_flags_ptr + row) != 0:
        _qsa_compute_single_branch(
            q_ptr=q_ptr,
            k_cache_ptr=k_cache_ptr,
            v_cache_ptr=v_cache_ptr,
            indices_ptr=indices_ptr,
            block_table_ptr=block_table_ptr,
            token_to_req_ptr=token_to_req_ptr,
            partial_output_ptr=partial_output_ptr,
            partial_lse_ptr=partial_lse_ptr,
            output_ptr=output_ptr,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            output_gate_ptr=output_gate_ptr,
            stride_q_row=stride_q_row,
            stride_q_head=stride_q_head,
            stride_k_block=stride_k_block,
            stride_k_token=stride_k_token,
            stride_k_head=stride_k_head,
            stride_v_block=stride_v_block,
            stride_v_token=stride_v_token,
            stride_v_head=stride_v_head,
            stride_indices_row=stride_indices_row,
            stride_table_req=stride_table_req,
            stride_output_row=stride_output_row,
            stride_output_head=stride_output_head,
            stride_output_gate_row=stride_output_gate_row,
            stride_output_gate_head=stride_output_gate_head,
            num_rows=num_rows,
            num_cache_blocks=num_cache_blocks,
            num_requests=num_requests,
            TOPK=TOPK,
            PAGE_SIZE=PAGE_SIZE,
            PAGE_TABLE_WIDTH=PAGE_TABLE_WIDTH,
            GROUP_SIZE=GROUP_SIZE,
            HEAD_DIM=HEAD_DIM,
            NUM_QUERY_HEADS=NUM_QUERY_HEADS,
            NUM_SPLITS=NUM_SPLITS,
            NUM_TILES=(TOPK + 255) // 256,
            BLOCK_M=BLOCK_M,
            BLOCK_N=256,
            IS_FP8=IS_FP8,
            CONTIGUOUS_K=CONTIGUOUS_K,
            FOLD_SCORE_SCALE=FOLD_SCORE_SCALE,
            PREFETCH_PAGE_TABLE=PREFETCH_PAGE_TABLE,
            NO_K_MASK=True,
            NO_V_MASK=True,
            FUSE_OUTPUT_GATE=FUSE_OUTPUT_GATE,
        )
    else:
        _qsa_compute_single_branch(
            q_ptr=q_ptr,
            k_cache_ptr=k_cache_ptr,
            v_cache_ptr=v_cache_ptr,
            indices_ptr=indices_ptr,
            block_table_ptr=block_table_ptr,
            token_to_req_ptr=token_to_req_ptr,
            partial_output_ptr=partial_output_ptr,
            partial_lse_ptr=partial_lse_ptr,
            output_ptr=output_ptr,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            output_gate_ptr=output_gate_ptr,
            stride_q_row=stride_q_row,
            stride_q_head=stride_q_head,
            stride_k_block=stride_k_block,
            stride_k_token=stride_k_token,
            stride_k_head=stride_k_head,
            stride_v_block=stride_v_block,
            stride_v_token=stride_v_token,
            stride_v_head=stride_v_head,
            stride_indices_row=stride_indices_row,
            stride_table_req=stride_table_req,
            stride_output_row=stride_output_row,
            stride_output_head=stride_output_head,
            stride_output_gate_row=stride_output_gate_row,
            stride_output_gate_head=stride_output_gate_head,
            num_rows=num_rows,
            num_cache_blocks=num_cache_blocks,
            num_requests=num_requests,
            TOPK=TOPK,
            PAGE_SIZE=PAGE_SIZE,
            PAGE_TABLE_WIDTH=PAGE_TABLE_WIDTH,
            GROUP_SIZE=GROUP_SIZE,
            HEAD_DIM=HEAD_DIM,
            NUM_QUERY_HEADS=NUM_QUERY_HEADS,
            NUM_SPLITS=NUM_SPLITS,
            NUM_TILES=(TOPK + 63) // 64,
            BLOCK_M=BLOCK_M,
            BLOCK_N=64,
            IS_FP8=IS_FP8,
            CONTIGUOUS_K=CONTIGUOUS_K,
            FOLD_SCORE_SCALE=FOLD_SCORE_SCALE,
            PREFETCH_PAGE_TABLE=PREFETCH_PAGE_TABLE,
            NO_K_MASK=False,
            NO_V_MASK=False,
            FUSE_OUTPUT_GATE=FUSE_OUTPUT_GATE,
        )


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


@triton.jit
def _check_pages(Table, Flags, blocks, WIDTH: tl.constexpr, TILE: tl.constexpr):
    req = tl.program_id(0)
    page = tl.arange(0, TILE)
    physical = tl.load(Table + req * WIDTH + page, page < WIDTH, other=0)
    good = (page >= WIDTH) | ((physical >= 0) & (physical < blocks))
    tl.store(Flags + req, tl.min(good.to(tl.int32), 0))


@triton.jit
def _prepare_groups(
    Compact,
    Request,
    Position,
    Length,
    PageFlags,
    Packed,
    Visible,
    Full,
    NO_REQUESTS: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    ENABLE_FULL: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    request = tl.load(Request + row)
    safe_request = tl.minimum(tl.maximum(request, 0), NO_REQUESTS - 1)
    request_ok = (request >= 0) & (request < NO_REQUESTS)
    pos = tl.load(Position + row).to(tl.int64)
    length = tl.load(Length + safe_request)
    visible = tl.minimum(tl.maximum(pos + 1, 0), tl.maximum(length, 0))
    visible = tl.minimum(tl.where(request_ok, visible, 0), WIDTH * 128).to(tl.int32)
    raw = tl.load(Compact + row.to(tl.int64) * STRIDE + col)
    valid = (raw >= 0) & (raw < visible // 4)
    tail = visible % 4 != 0
    if ENABLE_FULL:
        full = (tl.min(valid.to(tl.int32), 0) != 0) & ~tail
        full &= tl.load(PageFlags + safe_request) != 0
    else:
        full = False
    tl.store(Full + row, full)
    tl.store(Visible + row, visible)
    if not full:
        # A partial causal group uses the last available slot.
        prefix = tl.cumsum(valid.to(tl.int32), 0)
        keep = valid & (prefix <= 512 - tail.to(tl.int32))
        rank = tl.cumsum(keep.to(tl.int32), 0)
        count = tl.sum(keep.to(tl.int32), 0)
        destination = tl.where(keep, rank - 1, count + col - rank)
        base = Packed + row.to(tl.int64) * 512
        tl.store(base + destination, tl.where(keep, raw, -1))
        if tail:
            tl.store(base + count, visible // 4)


@triton.jit
def _group_attention(
    Q,
    K,
    V,
    Groups,
    Out,
    row,
    visible,
    pages,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    KS0: tl.constexpr,
    VS0: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    BN: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    scale,
):
    heads = tl.arange(0, 8)
    dims = tl.arange(0, 256)
    group_slots = tl.arange(0, BN // 4)
    group_dims = tl.arange(0, 4 * 256)
    cols = tl.arange(0, BN)
    qs = tl.load(
        Q + row * QS0 + heads[:, None] * QS1 + dims[None, :], heads[:, None] < 6, 0
    )
    qt = tl.trans(qs)
    if FOLD_SCALE:
        score_scale = 0.0625 * 1.4426950408889634
    else:
        score_scale = scale * 1.4426950408889634
    maximum = tl.full((8,), -1.0e20, tl.float32)
    norm = tl.zeros((8,), tl.float32)
    accum = tl.zeros((8, 256), tl.float32)
    for tile in range(2048 // BN):
        groups = tl.load(
            Groups + row.to(tl.int64) * STRIDE + tile * (BN // 4) + group_slots
        )
        offsets = (groups % 32) * 4
        selected_page = tl.gather(
            pages, tl.minimum(tl.maximum(groups, 0) // 32, WIDTH - 1), axis=0
        ).to(tl.int32)
        valid_group = (groups >= 0) & (groups // 32 < WIDTH) & (selected_page >= 0)
        page = tl.maximum(selected_page, 0).to(tl.int64)
        k = tl.load(
            K + page[:, None] * KS0 + offsets[:, None] * 256 + group_dims[None, :],
            valid_group[:, None],
            0,
        )
        v = tl.load(
            V + page[:, None] * VS0 + offsets[:, None] * 256 + group_dims[None, :],
            valid_group[:, None],
            0,
        )
        group_mask = tl.gather(valid_group.to(tl.float32), cols // 4, axis=0) != 0
        tokens = (
            tl.gather(groups.to(tl.float32), cols // 4, axis=0).to(tl.int32) * 4
            + cols % 4
        )
        valid = group_mask & (tokens < visible)
        keys = tl.reshape(k, (BN, 256))
        values = tl.reshape(v, (BN, 256))
        scores = tl.trans(tl.dot(keys, qt)) * score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(maximum, tl.max(scores, 1))
        alpha = tl.math.exp2(maximum - next_max)
        p = tl.math.exp2(scores - next_max[:, None])
        p = tl.where(valid[None, :], p, 0.0)
        accum = tl.dot(p.to(values.dtype), values, acc=accum * alpha[:, None])
        norm = norm * alpha + tl.sum(p, 1)
        maximum = next_max
    result = tl.where(
        norm[:, None] > 0, accum / tl.maximum(norm[:, None], 1.0e-20), 0.0
    )
    tl.store(
        Out + row * OS0 + heads[:, None] * OS1 + dims[None, :],
        result,
        heads[:, None] < 6,
    )


@triton.jit
def _paged_gbsa_masked(
    Q,
    K,
    V,
    Table,
    Request,
    Packed,
    Visible,
    Full,
    Out,
    blocks,
    scale,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    KS0: tl.constexpr,
    VS0: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    NO_REQUESTS: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    ENABLE_FULL: tl.constexpr,
):
    row = tl.program_id(0)
    if ENABLE_FULL and (tl.load(Full + row) != 0):
        return
    request = tl.load(Request + row)
    safe_request = tl.minimum(tl.maximum(request, 0), NO_REQUESTS - 1)
    valid_request = (request >= 0) & (request < NO_REQUESTS)
    slots = tl.arange(0, TILE)
    ids = tl.load(
        Table + safe_request * WIDTH + slots, valid_request & (slots < WIDTH), other=-1
    )
    pages = tl.where((ids >= 0) & (ids < blocks), ids, -1).to(tl.float32)
    visible = tl.load(Visible + row)
    _group_attention(
        Q,
        K,
        V,
        Packed,
        Out,
        row,
        visible,
        pages,
        QS0,
        QS1,
        KS0,
        VS0,
        OS0,
        OS1,
        512,
        WIDTH,
        32,
        FOLD_SCALE,
        scale,
    )


def qsa_gbsa_attention(
    query,
    key,
    value,
    compact,
    block_table,
    token_to_req,
    logical_positions,
    seq_lens,
    output,
):
    """Ungated GBSA contract using the vendor's four-token groups and causal tail."""
    rows = len(query)
    requests, width = block_table.shape
    device = query.device
    if (
        query.shape != (rows, 6, 256)
        or device.type != "npu"
        or key.ndim != 4
        or key.shape[1:] != (128, 1, 256)
        or value.shape != key.shape
        or not 0 < len(key) <= 2**24
        or any(
            x.dtype != torch.bfloat16 or x.device != device or x.stride(-1) != 1
            for x in (query, key, value, output)
        )
        or key.stride(1) != 256
        or value.stride(1) != 256
        or output.shape != query.shape
    ):
        raise ValueError(
            "QSA GBSA expects BF16 Q6/KV1/D256 with dense token rows and page128 on Ascend"
        )
    if (
        not requests
        or not 0 < width <= 1024
        or compact.shape not in ((rows, 512), (rows, 515))
        or tuple(token_to_req.shape) != (rows,)
        or tuple(logical_positions.shape) != (rows,)
        or tuple(seq_lens.shape) != (requests,)
        or compact.stride(-1) != 1
        or any(
            x.dtype != torch.int32 or x.device != device
            for x in (compact, block_table, token_to_req, logical_positions, seq_lens)
        )
        or any(
            not x.is_contiguous()
            for x in (block_table, token_to_req, logical_positions, seq_lens)
        )
    ):
        raise ValueError("Invalid QSA GBSA request or compact-index metadata")
    if not rows:
        return output
    if any(
        output.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        for x in (
            query,
            key,
            value,
            compact,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
        )
    ):
        raise ValueError("QSA GBSA output must not share storage with inputs")

    # Only the recorded wide table uses the 256-token branch. Compile the
    # smaller masked kernel for short tables as BiSheng otherwise allocates
    # buffers for both branches even when no row takes the fast path.
    enable_full = width == 539
    tile = max(8, triton.next_power_of_2(width))
    page_flags = torch.empty((requests,), dtype=torch.int32, device=device)
    packed = torch.empty((rows, 512), dtype=torch.int32, device=device)
    visible = torch.empty((rows,), dtype=torch.int32, device=device)
    full = torch.empty((rows,), dtype=torch.int32, device=device)
    if enable_full:
        _check_pages[(requests,)](block_table, page_flags, len(key), width, tile)
    _prepare_groups[(rows,)](
        compact,
        token_to_req,
        logical_positions,
        seq_lens,
        page_flags,
        packed,
        visible,
        full,
        requests,
        width,
        compact.stride(0),
        enable_full,
    )
    if enable_full:
        # Keep the previously compiled full-row main kernel and its launch.
        # The smaller kernel below only revisits rows needing causal masks.
        _gbsa_full_kernel[(rows, 1, 1)](
            query,
            key,
            value,
            compact,
            block_table,
            token_to_req,
            output,
            output,
            output,
            0.0625,
            1.0,
            query,
            full,
            *query.stride()[:2],
            *key.stride()[:3],
            *value.stride()[:3],
            compact.stride(0),
            block_table.stride(0),
            *output.stride()[:2],
            *query.stride()[:2],
            rows,
            len(key),
            requests,
            TOPK=2048,
            PAGE_SIZE=128,
            PAGE_TABLE_WIDTH=539,
            GROUP_SIZE=6,
            HEAD_DIM=256,
            NUM_QUERY_HEADS=6,
            NUM_SPLITS=1,
            NUM_TILES=16,
            BLOCK_M=8,
            BLOCK_N=128,
            IS_FP8=False,
            CONTIGUOUS_K=True,
            FOLD_SCORE_SCALE=rows > 4,
            PREFETCH_PAGE_TABLE=True,
            NO_K_MASK=True,
            NO_V_MASK=True,
            FUSE_OUTPUT_GATE=False,
            RUN_FULL=True,
            num_warps=2,
            num_stages=1,
        )
    _paged_gbsa_masked[(rows,)](
        query,
        key,
        value,
        block_table,
        token_to_req,
        packed,
        visible,
        full,
        output,
        len(key),
        0.0625,
        *query.stride()[:2],
        key.stride(0),
        value.stride(0),
        *output.stride()[:2],
        width,
        tile,
        requests,
        rows > 4,
        enable_full,
        num_warps=2,
        num_stages=1,
    )
    return output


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


@dataclass(frozen=True)
class QSAFIAMetadata:
    """FIA metadata from the same QSA selection as the packed indices.

    Q rows are in request order. Each query's visible length and the KV
    length of each request come from the model's cache metadata.
    """

    compact_indices: torch.Tensor
    visible_lens: torch.Tensor
    q_lengths: tuple[int, ...]
    kv_lengths: tuple[int, ...]


@dataclass(frozen=True)
class QSAGBSAMetadata:
    """GBSA metadata from the same QSA selection as the packed indices.

    The compact representation must expand to the same tokens, including the
    visible causal tail. Packed selections without this representation use
    the normal per-token QSA entry.
    """

    compact_indices: torch.Tensor
    logical_positions: torch.Tensor
    seq_lens: torch.Tensor


@triton.jit
def _apply_gate(
    Attention,
    Gate,
    Out,
    ROWS: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    TILE: tl.constexpr,
):
    item = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = item < ROWS * 6 * 256
    value = tl.load(Attention + item, valid, 0).to(tl.float32)
    gate = tl.load(Gate + item, valid, 0).to(tl.float32)
    dst = item // (6 * 256) * OUT_ROW + item // 256 % 6 * OUT_HEAD + item % 256
    tl.store(Out + dst, value * tl.sigmoid(gate), valid)


_V032_FIA_HISTORY_LIMIT = 24 * 1024


@dataclass(frozen=True)
class QSARequestLayout:
    """Host scheduler inputs and the optional bound on history for FIA."""

    starts: tuple[int, ...]
    kv_lengths: tuple[int, ...]
    is_prefilling: tuple[bool, ...]
    active_rows: int
    fia_history_limit: int | None = None

    @classmethod
    def for_vllm_ascend_032(cls, starts, kv_lengths, is_prefilling, active_rows):
        """Use the 0.32 rule with the original scheduler phases."""
        return cls(
            starts, kv_lengths, is_prefilling, active_rows, _V032_FIA_HISTORY_LIMIT
        )


@dataclass(frozen=True)
class QSAModelMetadata:
    """Compact inputs and scheduler metadata from vLLM-Ascend.

    A prebuilt plan can supply FIA choices and coalesced GBSA row spans.
    With raw scheduler metadata, pick the layout for the vendor release.
    A layout without an FIA history limit sends every Prefill chunk to FIA.
    The compact and packed selections must describe the same attention.
    """

    compact_indices: torch.Tensor
    logical_positions: torch.Tensor
    seq_lens: torch.Tensor
    request_plan: object | None
    request_layout: QSARequestLayout | None = None


def _scheduler_routes(layout, rows, requests):
    starts, lengths, phases = layout.starts, layout.kv_lengths, layout.is_prefilling
    active = layout.active_rows
    if (
        len(starts) != requests + 1
        or len(lengths) != requests
        or len(phases) != requests
        or starts[0] != 0
        or not 0 <= active <= min(rows, starts[-1])
        or any(a > b for a, b in zip(starts, starts[1:]))
    ):
        raise ValueError("QSA scheduler metadata must cover the active query prefix")

    routes = []
    for index, (start, stop, prefill) in enumerate(zip(starts, starts[1:], phases)):
        stop = min(stop, active)
        if start >= stop:
            continue
        history = lengths[index] - (stop - start)
        if history < 0:
            raise ValueError("QSA scheduler KV length is shorter than its query range")
        use_fia = prefill and (
            layout.fia_history_limit is None or history < layout.fia_history_limit
        )
        if routes:
            first, prev_end, first_req, end_req, prev_phase = routes[-1]
            if (
                prev_end == start
                and prev_phase == use_fia
                and (not use_fia or end_req == index)
            ):
                routes[-1] = (first, stop, first_req, index + 1, use_fia)
                continue
        routes.append((start, stop, index, index + 1, use_fia))
    return routes


def _model_routes(plan, rows, requests):
    if plan is None:
        return [(0, rows, None)]
    if hasattr(plan, "union_batches"):
        # Union GBSA and its residual groups have a different contract.
        return []

    routes = [
        (request.query_start, request.fia_query_end, request)
        for request in plan.fia_requests
    ]
    routes.extend((start, stop, None) for start, stop in plan.gbsa_spans)
    routes.sort(key=lambda route: route[0])
    covered = 0
    for start, stop, request in routes:
        if start != covered or not start < stop <= rows:
            raise ValueError("QSA request plan must partition the active query prefix")
        if request is not None and (
            not 0 <= request.request_index < requests
            or request.kv_length < stop - start
        ):
            raise ValueError("QSA request plan has invalid FIA request metadata")
        covered = stop
    return routes


@triton.jit
def _fia_visible_lens(
    Positions, Length, Visible, ROWS: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    position = tl.load(Positions + row, row < ROWS, -1).to(tl.int64)
    kv_length = tl.load(Length)
    visible = tl.minimum(tl.maximum(position + 1, 0), kv_length)
    tl.store(Visible + row, visible, row < ROWS)


@triton.jit
def _batch_fia_visible_lens(
    Positions, Request, Lengths, Visible, ROWS: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    index = tl.load(Request + row, row < ROWS, 0)
    position = tl.load(Positions + row, row < ROWS, -1).to(tl.int64)
    kv_length = tl.load(Lengths + index, row < ROWS, 0)
    visible = tl.minimum(tl.maximum(position + 1, 0), kv_length)
    tl.store(Visible + row, visible, row < ROWS)


def run_compact_attention(q, k, v, table, token_to_req, out, metadata, *, trace=None):
    """Run the model's compact attention without applying the output gate."""
    rows = len(q)
    layout = None
    if isinstance(metadata, QSAModelMetadata):
        layout = metadata.request_layout
        if layout is None:
            routes = _model_routes(metadata.request_plan, rows, len(table))
        else:
            routes = _scheduler_routes(layout, rows, len(table))
        if not routes:
            return 0
        rows = routes[-1][1]
        compact, positions, lengths = (
            metadata.compact_indices,
            metadata.logical_positions,
            metadata.seq_lens,
        )
        if (
            compact.ndim != 2
            or len(compact) < rows
            or positions.ndim != 1
            or len(positions) < rows
            or lengths.shape != (len(table),)
            or any(
                t.dtype != torch.int32 or t.device != q.device
                for t in (compact, positions, lengths)
            )
            or not positions.is_contiguous()
            or not lengths.is_contiguous()
        ):
            raise ValueError(
                "QSA request plan tensors must cover the active rows and requests"
            )

    attention = out[:rows]
    if isinstance(metadata, QSAFIAMetadata):
        qsa_fia_paged_attention(
            q.contiguous(),
            k,
            v,
            metadata.compact_indices,
            metadata.visible_lens,
            metadata.q_lengths,
            metadata.kv_lengths,
            attention,
            block_table=table,
        )
    elif isinstance(metadata, QSAGBSAMetadata):
        qsa_gbsa_attention(
            q,
            k,
            v,
            metadata.compact_indices,
            table,
            token_to_req,
            metadata.logical_positions,
            metadata.seq_lens,
            attention,
        )
    elif layout is not None:
        for start, stop, first_req, end_req, prefill in routes:
            span = slice(start, stop)
            if prefill:
                count = stop - start
                visible = torch.empty(count, dtype=torch.int32, device=q.device)
                _batch_fia_visible_lens[(triton.cdiv(count, 128),)](
                    positions[span], token_to_req[span], lengths, visible, count, 128
                )
                request_span = slice(first_req, end_req)
                q_lengths = tuple(
                    min(b, stop) - a
                    for a, b in zip(
                        layout.starts[first_req:end_req],
                        layout.starts[first_req + 1 : end_req + 1],
                    )
                )
                qsa_fia_paged_attention(
                    q[span].contiguous(),
                    k,
                    v,
                    compact[span],
                    visible,
                    q_lengths,
                    layout.kv_lengths[request_span],
                    attention[span],
                    block_table=table[request_span],
                )
            else:
                qsa_gbsa_attention(
                    q[span],
                    k,
                    v,
                    compact[span],
                    table,
                    token_to_req[span],
                    positions[span],
                    lengths,
                    attention[span],
                )
            if trace is not None:
                trace.append(("fia" if prefill else "gbsa", start, stop))
    elif isinstance(metadata, QSAModelMetadata):
        for start, stop, request in routes:
            span = slice(start, stop)
            if request is None:
                qsa_gbsa_attention(
                    q[span],
                    k,
                    v,
                    compact[span],
                    table,
                    token_to_req[span],
                    positions[span],
                    lengths,
                    attention[span],
                )
            else:
                length = stop - start
                index = request.request_index
                visible = torch.empty(length, dtype=torch.int32, device=q.device)
                _fia_visible_lens[(triton.cdiv(length, 128),)](
                    positions[span], lengths[index : index + 1], visible, length, 128
                )
                qsa_fia_paged_attention(
                    q[span].contiguous(),
                    k,
                    v,
                    compact[span],
                    visible,
                    (length,),
                    (request.kv_length,),
                    attention[span],
                    block_table=table[index : index + 1],
                )
    else:
        raise TypeError("Expected Ascend FIA, GBSA or model request metadata")
    return rows


def run_compact_qsa(q, k, v, table, token_to_req, gate, out, metadata):
    attention = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    rows = run_compact_attention(q, k, v, table, token_to_req, attention, metadata)
    if not rows:
        return 0
    attention = attention[:rows]
    _apply_gate[(triton.cdiv(attention.numel(), 512),)](
        attention,
        gate,
        out,
        rows,
        *out.stride()[:2],
        512,
        num_warps=1,
    )
    return rows


# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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


@triton.jit
def _qsa_decode_e4m3fn(byte):
    # Packed attention is adapted from the vLLM f47792af7f QSA implementation.
    # https://github.com/vllm-project/vllm/blob/f47792af7f/vllm/models/qwen4_exp/nvidia/ops/qsa.py
    bits = byte.to(tl.int32)
    magnitude = bits & 127
    exponent = magnitude >> 3
    mantissa = magnitude & 7
    normal = (((exponent + 120) << 23) | (mantissa << 20)).to(tl.float32, bitcast=True)
    subnormal = mantissa.to(tl.float32) * 0.001953125  # 2**-9
    value = tl.where(exponent == 0, subnormal, normal)
    value = tl.where(magnitude == 127, float("nan"), value)
    return tl.where((bits & 128) != 0, -value, value)


@triton.jit(do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"])
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    split_counts_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_BYTES: tl.constexpr,
    DEFER_V_LOAD: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)

    # The packed selection buffer carries one TRAILING COUNT COLUMN per row
    # (column TOPK of a TOPK+1-wide buffer): the row's valid-entry count,
    # written by the expand kernel. It is never a token index — the tile loop
    # and the index load below only ever cover columns [0, TOPK).
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)
    tile_end = tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N)
    # Splits without work exit before touching Q; split 0 always stays so
    # rows with zero or one tile still get their (zero or gated) final output.
    if split_id > 0 and split_id >= tile_end:
        return
    if NUM_SPLITS > 1 and split_id == 0:
        # How many splits wrote mergeable partials for this row: 0 when the
        # row was finalized directly below. The merge kernel loads the full
        # allocated split range and discards entries at or above this count
        # with tl.where.
        tl.store(
            split_counts_ptr + row,
            tl.where(tile_end <= 1, 0, tl.minimum(tile_end, NUM_SPLITS)),
        )

    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    # The host passes the gate through a no-copy contiguous view normalized to
    # Q's shape, so its strides are fixed by the shape.
    stride_output_gate_row = NUM_QUERY_HEADS * HEAD_DIM
    stride_output_gate_head = HEAD_DIM

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=(columns < TOPK) & (columns < valid_count),
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[:, None] * stride_k_block
            + page_offset[:, None] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        if FP8_BYTES:
            keys = _qsa_decode_e4m3fn(keys).to(query.dtype)
        keys = tl.permute(keys, (1, 0))
        if not DEFER_V_LOAD:
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        if IS_FP8 and not FP8_BYTES:
            # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype.
            keys = keys.to(query.dtype)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if DEFER_V_LOAD:
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        if FP8_BYTES:
            values = _qsa_decode_e4m3fn(values)
        if IS_FP8:
            # P <= 1 after online softmax, so fp16 has the range and a wider
            # mantissa than bf16 for the PV dot.
            values = values.to(tl.float16)
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    # Rows with at most one tile (including empty selections) are finalized
    # directly by split 0 — BF16 rounding, then the gate in FP32 — and the
    # merge kernel skips them.
    if NUM_SPLITS == 1 or tile_end <= 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


def _run_packed_qsa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
    ascend_metadata=None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged BF16 or FP8-e4m3 K/V caches.

    With fp8 caches, k_scale/v_scale are the layer's per-tensor dequant scales
    as host floats (e.g. layer._k_scale_float/_v_scale_float): k_scale is
    pre-multiplied into the softmax scale and v_scale becomes the kernel's
    output scale, so the kernel needs no device scale buffers.

    logical_indices is the PACKED selection buffer: [rows, selection_width + 1]
    with the trailing column holding each row's valid-entry count (written by
    the expand kernel; never a token index). The kernel reads it as the
    tile-loop bound. use_prefill_config only steers the backend split policy;
    see runtime.get_heuristic_config("qsa_sparse_paged_attention").

    Ascend callers that already have compact groups and request metadata may
    pass ascend_metadata to select the corresponding BF16 backend path.
    Without that metadata the packed token indices are used directly.

    out= may be any non-overlapping tensor with matching shape/dtype/device;
    storage shared with an input is rejected because the kernels read the
    inputs and write out in the same launch, with no ordering between them.
    """
    q_shape = q.shape
    k_shape = k_cache.shape
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q_shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q_shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] < 2:
        raise ValueError(
            "QSA packed indices need selection columns plus the count column"
        )
    if q_shape[2] != k_shape[3] or q_shape[1] % k_shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q_shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert q.dtype == torch.bfloat16
    assert k_cache.dtype == v_cache.dtype
    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    if is_fp8:
        assert k_scale is not None and v_scale is not None
        # Host pre-multiply: fold the K dequant scale into the attention scale
        # and pass V's dequant scale as the kernel's output scale. Computed on
        # every call so a changed scale always takes effect.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
    else:
        assert k_cache.dtype == torch.bfloat16
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    device = q.device
    assert (
        k_cache.device == v_cache.device == device
        and logical_indices.device == block_table.device == device
        and token_to_req.device == device
    )
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    # Gate contract: exactly one value per (row, head, dim), contiguous so the
    # no-copy view below is legal. BF16 and FP32 gates are both supported.
    if output_gate.numel() != q.numel():
        raise ValueError("QSA output gate must have one value per query element")
    if output_gate.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("QSA output gate must be bfloat16 or float32")
    assert output_gate.device == device
    assert output_gate.is_contiguous()
    # No-copy normalization to Q's shape: for a contiguous [T, Hq*D] gate this
    # yields exactly the [T, Hq, D] strides the kernel indexes with.
    output_gate_view = output_gate.view_as(q)

    out_is_caller_provided = out is not None
    if out is None:
        out = torch.empty_like(q)
    else:
        if out.shape != q_shape:
            raise ValueError("QSA sparse output must match its query")
        assert out.dtype == q.dtype and out.device == device
        assert out.stride(2) == 1
    num_rows = q_shape[0]
    if not num_rows:
        return out
    if out_is_caller_provided and out.numel():
        # The kernels read the inputs and write out in the same launch with
        # no ordering guarantee, so an out that overlaps an input corrupts
        # the input while it is still being read.
        out_storage = out.untyped_storage().data_ptr()
        for tensor in (
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            output_gate,
        ):
            if tensor.untyped_storage().data_ptr() == out_storage:
                raise ValueError(
                    "QSA sparse attention out must not share storage with an input"
                )

    if ascend_metadata is not None and q.device.type == "npu" and not is_fp8:
        output_gate_view = output_gate_view.contiguous()
        dispatched = run_compact_qsa(
            q,
            k_cache,
            v_cache,
            block_table,
            token_to_req,
            output_gate_view,
            out,
            ascend_metadata,
        )
        if dispatched:
            if dispatched < num_rows:
                _run_packed_qsa(
                    q[dispatched:],
                    k_cache,
                    v_cache,
                    logical_indices[dispatched:],
                    block_table,
                    token_to_req[dispatched:],
                    use_prefill_config,
                    out=out[dispatched:],
                    output_gate=output_gate_view[dispatched:],
                )
            return out

    group_size = q_shape[1] // k_shape[2]
    block_m = max(_QSA_MIN_BLOCK_M, triton.next_power_of_2(group_size))
    selection_width = logical_indices.shape[1] - 1  # trailing column is the count
    target_splits = _select_splits(num_rows, k_shape[2], use_prefill_config, is_fp8)
    # Clamp splits to the tile count at the reference width so the merge
    # kernel never reads more partials per row than this cap allows. Splits
    # beyond the launch BLOCK_N's tile count exit empty in the kernel, and
    # split_counts keeps the merge correct for any clamp outcome.
    num_splits = min(target_splits, triton.cdiv(selection_width, _SPLIT_CAP_TILE_WIDTH))
    block_n, num_warps, num_stages = _select_launch_config(
        num_rows, num_splits, group_size, is_fp8
    )

    # Byte decoding uses integer and FP32 Vector scratch in addition to
    # attention tiles. Use a smaller tile and load V after QK on Ascend.
    fp8_bytes = is_fp8 and device.type == "npu"
    if fp8_bytes:
        block_n, num_warps, num_stages = 16, 2, 1

    q_stride = q.stride()
    k_stride = k_cache.stride()
    v_stride = v_cache.stride()
    out_stride = out.stride()

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
        split_counts = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits. Freshly allocated on every call; nothing call-specific is
        # retained beyond the launch.
        partial_output = torch.empty(
            (num_splits, *q_shape), dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, q_shape[1]),
            dtype=torch.float32,
            device=device,
        )
        split_counts = torch.empty(num_rows, dtype=torch.int32, device=device)

    # 910B does not lower FP8 tensor casts. Interpret the existing bytes
    # without copying and decode only the selected K/V in the Triton kernel.
    k_input = k_cache.view(torch.uint8) if fp8_bytes else k_cache
    v_input = v_cache.view(torch.uint8) if fp8_bytes else v_cache
    _qsa_sparse_paged_gqa_splitk_kernel[(num_rows, k_shape[2], num_splits)](
        q,
        k_input,
        v_input,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        split_counts,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q_stride[0],
        q_stride[1],
        k_stride[0],
        k_stride[1],
        k_stride[2],
        v_stride[0],
        v_stride[1],
        v_stride[2],
        logical_indices.stride(0),
        block_table.stride(0),
        out_stride[0],
        out_stride[1],
        num_rows,
        k_shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=k_shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q_shape[2],
        NUM_QUERY_HEADS=q_shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_FP8=is_fp8,
        FP8_BYTES=fp8_bytes,
        DEFER_V_LOAD=fp8_bytes or num_splits > 1 or num_rows >= 4096,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(num_rows, q_shape[1])](
        partial_output,
        partial_lse,
        split_counts,
        out,
        output_gate_view,
        out_stride[0],
        out_stride[1],
        num_rows,
        HEAD_DIM=q_shape[2],
        NUM_QUERY_HEADS=q_shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out


def qsa_sparse_paged_attention_vllm(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
    ascend_metadata: QSAFIAMetadata | QSAGBSAMetadata | QSAModelMetadata | None = None,
) -> torch.Tensor:
    """Ascend packed QSA using the vLLM v0.32 interface."""
    return _run_packed_qsa(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out=out,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
        ascend_metadata=ascend_metadata,
    )
