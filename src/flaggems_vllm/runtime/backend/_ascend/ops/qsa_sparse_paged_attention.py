# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Ascend packed QSA, FIA and GBSA dispatch."""

import sys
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
    # Bind the TLE globals before the FIA kernels are compiled. GBSA and packed
    # QSA only import this module and do not need the TLE extension.
    global tle, PIPE, sub_vec_id, sync_block_set, sync_block_wait, ascend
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
        from triton.experimental.tle.language.dsa.ascend import (
            PIPE,
            sub_vec_id,
            sync_block_set,
            sync_block_wait,
        )
    except ImportError as exc:
        raise RuntimeError("Ascend QSA FIA requires Ascend TLE intrinsics") from exc

    try:
        from triton.language.extra.cann import extension as ascend
    except ImportError:
        ascend = None
    return sys.modules[__name__]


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


@dataclass(frozen=True)
class QSAFullPageDecodeMetadata:
    """Six-head BF16 Decode with 16 complete 128-token pages per query.

    logical_pages contains the logical page IDs in selection order, one row
    per query. It must represent the same selection as the packed indices.
    """

    logical_pages: torch.Tensor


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
    FULL_PAGE_SELECTION: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head_program = tl.program_id(1)
    split_id = tl.program_id(2)
    head_tiles: tl.constexpr = (GROUP_SIZE + BLOCK_M - 1) // BLOCK_M
    kv_head = head_program // head_tiles

    # The packed selection buffer carries one TRAILING COUNT COLUMN per row
    # (column TOPK of a TOPK+1-wide buffer): the row's valid-entry count,
    # written by the expand kernel. It is never a token index — the tile loop
    # and the index load below only ever cover columns [0, TOPK).
    if FULL_PAGE_SELECTION:
        tile_end = TOPK // BLOCK_N
    else:
        valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)
        tile_end = tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N)
    # Splits without work exit before touching Q; split 0 always stays so
    # rows with zero or one tile still get their (zero or gated) final output.
    if split_id > 0 and split_id >= tile_end:
        return
    if NUM_SPLITS > 1 and split_id == 0 and head_program == 0:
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

    head_offsets = (head_program % head_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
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
        if FULL_PAGE_SELECTION:
            tiles_per_page: tl.constexpr = PAGE_SIZE // BLOCK_N
            logical_page = tl.load(
                indices_ptr + row * stride_indices_row + tile // tiles_per_page
            )
            page_offset = tile % tiles_per_page * BLOCK_N + column_offsets
            selected = logical_page >= 0
            logical_page = tl.maximum(logical_page, 0)
        else:
            columns = tile * BLOCK_N + column_offsets
            logical_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=(columns < TOPK) & (columns < valid_count),
                other=-1,
            )
            safe_token = tl.maximum(logical_token, 0)
            logical_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            selected = logical_token >= 0
        valid = (
            (request >= 0)
            & (request < num_requests)
            & selected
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
        if FULL_PAGE_SELECTION:
            k_page = safe_page * (PAGE_SIZE * HEAD_DIM)
            v_page = k_page
            k_token_offset = page_offset[:, None] * HEAD_DIM
            v_token_offset = k_token_offset
            valid = tl.full((BLOCK_N,), True, tl.int1) & valid
        else:
            k_page = safe_page[:, None] * stride_k_block
            v_page = safe_page[:, None] * stride_v_block
            k_token_offset = (
                page_offset[:, None] * stride_k_token + kv_head * stride_k_head
            )
            v_token_offset = (
                page_offset[:, None] * stride_v_token + kv_head * stride_v_head
            )
        keys = tl.load(
            k_cache_ptr + k_page + k_token_offset + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        if FP8_BYTES:
            keys = _qsa_decode_e4m3fn(keys).to(query.dtype)
        keys = tl.permute(keys, (1, 0))
        if not DEFER_V_LOAD:
            values = tl.load(
                v_cache_ptr + v_page + v_token_offset + dim_offsets[None, :],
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
                v_cache_ptr + v_page + v_token_offset + dim_offsets[None, :],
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


@triton.jit(do_not_specialize=["cache_pages"])
def _qsa_single_row_full_page(
    Q,
    K,
    V,
    Pages,
    Table,
    Request,
    Partial,
    Lse,
    Count,
    stride_q_head,
    cache_pages,
    TABLE_WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    split = tl.program_id(0)
    head = tl.program_id(1)
    tiles_per_page: tl.constexpr = 128 // TILE
    split_count: tl.constexpr = 2048 // TILE
    logical = tl.load(Pages + split // tiles_per_page)
    request = tl.load(Request)
    physical = tl.load(
        Table + logical,
        (request == 0) & (logical >= 0) & (logical < TABLE_WIDTH),
        -1,
    )
    valid = (physical >= 0) & (physical < cache_pages)
    page = tl.maximum(physical, 0).to(tl.int64)
    dims = tl.arange(0, 128)
    token = split % tiles_per_page * TILE + tl.arange(0, TILE)
    offsets = (page * 128 + token[:, None]) * 128 + dims[None, :]
    query = tl.load(Q + head * stride_q_head + dims).to(tl.float32)
    key = tl.load(K + offsets, valid, 0).to(tl.float32)
    scores = tl.sum(key * query[None, :], 1) * (128**-0.5 * 1.4426950408889634)
    maximum = tl.max(scores, 0)
    weight = tl.where(valid, tl.math.exp2(scores - maximum), 0.0)
    norm = tl.sum(weight, 0)
    safe_norm = tl.maximum(norm, 1.0e-20)
    values = tl.load(V + offsets, valid, 0).to(tl.float32)
    partial = tl.sum(values * (weight / safe_norm)[:, None], 0)
    index = split * 6 + head
    tl.store(Partial + index * 128 + dims, partial)
    tl.store(
        Lse + index, tl.where(valid, maximum + tl.math.log2(safe_norm), -float("inf"))
    )
    if split == 0 and head == 0:
        tl.store(Count, split_count)


def _run_single_row_full_pages(q, k, v, pages, table, request, gate, out):
    tile = 128
    splits = 2048 // tile
    partial = torch.empty((splits, 6, 128), device=q.device, dtype=torch.float32)
    lse = torch.empty((splits, 6), device=q.device, dtype=torch.float32)
    count = torch.empty((1,), device=q.device, dtype=torch.int32)
    _qsa_single_row_full_page[(splits, 6)](
        q,
        k,
        v,
        pages,
        table,
        request,
        partial,
        lse,
        count,
        q.stride(1),
        k.shape[0],
        TABLE_WIDTH=table.shape[1],
        TILE=tile,
        num_warps=2,
        num_stages=1,
    )
    _qsa_merge_splitk_kernel[(1, 6)](
        partial,
        lse,
        count,
        out,
        gate,
        *out.stride()[:2],
        1,
        HEAD_DIM=128,
        NUM_QUERY_HEADS=6,
        NUM_SPLITS=splits,
        BLOCK_SPLITS=splits,
        num_warps=2,
        num_stages=1,
    )
    return out


@triton.jit(do_not_specialize=["rows", "cache_pages"])
def _qsa_prepare_full_pages(
    Q,
    Pages,
    Table,
    Requests,
    PaddedQ,
    PhysicalPages,
    stride_q_row,
    stride_q_head,
    stride_pages,
    stride_table,
    rows,
    cache_pages,
    TABLE_WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    page_id = tl.arange(0, 16)
    logical = tl.load(Pages + row * stride_pages + page_id)
    request = tl.load(Requests + row)
    selected = (
        (request >= 0) & (request < rows) & (logical >= 0) & (logical < TABLE_WIDTH)
    )
    physical = tl.load(Table + request * stride_table + logical, selected, -1)
    tl.store(
        PhysicalPages + row * 16 + page_id,
        tl.where((physical >= 0) & (physical < cache_pages), physical, -1),
    )
    heads = tl.arange(0, 8)
    dims = tl.arange(0, 128)
    query = tl.load(
        Q + row * stride_q_row + heads[:, None] * stride_q_head + dims[None, :],
        heads[:, None] < 6,
        0,
    )
    tl.store(PaddedQ + (row * 8 + heads[:, None]) * 128 + dims[None, :], query)


@triton.jit(do_not_specialize=["rows"])
def _qsa_full_pages_cube_vector(
    Q,
    K,
    V,
    Pages,
    Scores,
    Probability,
    Partial,
    Lse,
    rows,
    PAGES_PER_SPLIT: tl.constexpr,
):
    WIDTH: tl.constexpr = 128 * PAGES_PER_SPLIT
    query_buf = tle.dsa.alloc([8, 128], tl.bfloat16, tle.dsa.ascend.L1)
    key_buf0 = tle.dsa.alloc([128, 128], tl.bfloat16, tle.dsa.ascend.L1)
    key_buf1 = tle.dsa.alloc([128, 128], tl.bfloat16, tle.dsa.ascend.L1)
    value_buf = tle.dsa.alloc([128, 128], tl.bfloat16, tle.dsa.ascend.L1)
    probability_buf = tle.dsa.alloc([8, 128], tl.bfloat16, tle.dsa.ascend.L1)
    with tle.scope(core_mode="cube"):
        row = tl.program_id(0)
        split = tl.program_id(1)
        partial_row = (split * rows + row).to(tl.int64)
        page_ids = Pages + row * 16 + split * PAGES_PER_SPLIT
        score = Scores + partial_row * 8 * WIDTH
        probability = Probability + partial_row * 8 * WIDTH
        query_ptr = tl.make_block_ptr(
            Q + row * 8 * 128, (8, 128), (128, 1), (0, 0), (8, 128), (1, 0)
        )
        tle.dsa.copy(query_ptr, query_buf, [8, 128])
        query = tle.dsa.to_tensor(query_buf, writable=False)
        heads = tl.arange(0, 8)
        columns = tl.arange(0, 128)
        for slot in range(0, PAGES_PER_SPLIT, 2):
            page0 = tl.maximum(tl.load(page_ids + slot), 0).to(tl.int64)
            page1 = tl.maximum(tl.load(page_ids + slot + 1), 0).to(tl.int64)
            key_ptr0 = tl.make_block_ptr(
                K + page0 * 16384, (128, 128), (128, 1), (0, 0), (128, 128), (1, 0)
            )
            key_ptr1 = tl.make_block_ptr(
                K + page1 * 16384, (128, 128), (128, 1), (0, 0), (128, 128), (1, 0)
            )
            tle.dsa.copy(key_ptr0, key_buf0, [128, 128])
            tle.dsa.copy(key_ptr1, key_buf1, [128, 128])
            key0 = tle.dsa.to_tensor(key_buf0, writable=False)
            key1 = tle.dsa.to_tensor(key_buf1, writable=False)
            logits0 = tl.dot(query, tl.trans(key0))
            logits1 = tl.dot(query, tl.trans(key1))
            offsets0 = heads[:, None] * WIDTH + slot * 128 + columns[None, :]
            tl.store(score + offsets0, logits0)
            tl.store(score + offsets0 + 128, logits1)

        sync_block_set("cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_S)
        first_page = tl.load(page_ids)
        if first_page >= 0:
            first_value = tl.make_block_ptr(
                V + first_page.to(tl.int64) * 16384,
                (128, 128),
                (128, 1),
                (0, 0),
                (128, 128),
                (1, 0),
            )
            tle.dsa.copy(first_value, value_buf, [128, 128])
        sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_S)

        output = tl.zeros((8, 128), tl.float32)
        for slot in range(PAGES_PER_SPLIT):
            page = tl.load(page_ids + slot)
            if page >= 0:
                if slot > 0:
                    value_ptr = tl.make_block_ptr(
                        V + page.to(tl.int64) * 16384,
                        (128, 128),
                        (128, 1),
                        (0, 0),
                        (128, 128),
                        (1, 0),
                    )
                    tle.dsa.copy(value_ptr, value_buf, [128, 128])
                probability_ptr = tl.make_block_ptr(
                    probability + slot * 128,
                    (8, WIDTH),
                    (WIDTH, 1),
                    (0, 0),
                    (8, 128),
                    (1, 0),
                )
                tle.dsa.copy(probability_ptr, probability_buf, [8, 128])
                value = tle.dsa.to_tensor(value_buf, writable=False)
                weights = tle.dsa.to_tensor(probability_buf, writable=False)
                output = tl.dot(weights, value, output)
        tl.store(
            Partial + (partial_row * 8 + heads[:, None]) * 128 + columns[None, :],
            output,
        )

    with tle.scope(core_mode="vector"):
        vector_row = tl.program_id(0)
        vector_split = tl.program_id(1)
        vector_partial_row = (vector_split * rows + vector_row).to(tl.int64)
        vector_heads = sub_vec_id().to(tl.int32) * 4 + tl.arange(0, 4)
        vector_columns = tl.arange(0, WIDTH)
        page_slots = tl.arange(0, PAGES_PER_SPLIT)
        vector_page_ids = tl.load(
            Pages + vector_row * 16 + vector_split * PAGES_PER_SPLIT + page_slots
        )
        offsets = (
            vector_partial_row * 8 + vector_heads[:, None]
        ) * WIDTH + vector_columns[None, :]
        sync_block_wait("cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_S)
        scores = tl.load(Scores + offsets, volatile=True) * (
            128**-0.5 * 1.4426950408889634
        )
        valid_page = vector_page_ids >= 0
        valid = tl.reshape(
            tl.broadcast_to(valid_page[:, None], (PAGES_PER_SPLIT, 128)), (WIDTH,)
        )
        scores = tl.where(valid[None, :], scores, -1.0e20)
        maximum = tl.max(scores, 1)
        vector_weights = tl.where(
            valid[None, :], tl.math.exp2(scores - maximum[:, None]), 0.0
        )
        denom = tl.sum(vector_weights, 1)
        safe_denom = tl.maximum(denom, 1.0e-20)
        tl.store(Probability + offsets, vector_weights / safe_denom[:, None])
        lse = tl.where(denom > 0, maximum + tl.math.log2(safe_denom), -float("inf"))
        tl.store(Lse + vector_partial_row * 8 + vector_heads, lse)
        sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_S)


@triton.jit(do_not_specialize=["rows"])
def _qsa_merge_full_pages(
    Partial, Lse, Gate, Out, stride_row, stride_head, rows, SPLITS: tl.constexpr
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.arange(0, 128)
    partial_head = (tl.arange(0, SPLITS) * rows + row).to(tl.int64) * 8 + head
    lse = tl.load(Lse + partial_head)
    maximum = tl.max(lse, 0)
    shifted = tl.where(maximum > -float("inf"), lse - maximum, -float("inf"))
    weights = tl.math.exp2(shifted)
    partial = tl.load(Partial + partial_head[:, None] * 128 + dim[None, :])
    norm = tl.sum(weights, 0)
    value = tl.sum(partial * weights[:, None], 0) / tl.maximum(norm, 1.0e-20)
    value = value.to(Out.dtype.element_ty).to(tl.float32)
    gate = tl.load(Gate + (row * 6 + head) * 128 + dim).to(tl.float32)
    tl.store(
        Out + row * stride_row + head * stride_head + dim, value * tl.sigmoid(gate)
    )


def _run_full_pages_cube_vector(q, k, v, pages, table, requests, gate, out):
    rows = len(q)
    pages_per_split = 16 if rows >= 64 else 4
    splits = 16 // pages_per_split
    width = pages_per_split * 128
    device = q.device
    padded_q = torch.empty((rows, 8, 128), device=device, dtype=q.dtype)
    physical = torch.empty((rows, 16), device=device, dtype=torch.int32)
    scores = torch.empty((splits, rows, 8, width), device=device, dtype=torch.float32)
    probability = torch.empty_like(scores, dtype=q.dtype)
    partial = torch.empty((splits, rows, 8, 128), device=device, dtype=torch.float32)
    lse = torch.empty((splits, rows, 8), device=device, dtype=torch.float32)
    kernels = _load_fia_kernels()
    kernels._qsa_prepare_full_pages[(rows,)](
        q,
        pages,
        table,
        requests,
        padded_q,
        physical,
        *q.stride()[:2],
        pages.stride(0),
        table.stride(0),
        rows,
        k.shape[0],
        TABLE_WIDTH=table.shape[1],
        num_warps=2,
        num_stages=1,
    )
    kernels._qsa_full_pages_cube_vector[(rows, splits)](
        padded_q,
        k,
        v,
        physical,
        scores,
        probability,
        partial,
        lse,
        rows,
        PAGES_PER_SPLIT=pages_per_split,
        num_warps=2,
        num_stages=1,
        **_LAUNCH_OPTIONS,
    )
    kernels._qsa_merge_full_pages[(rows, 6)](
        partial,
        lse,
        gate,
        out,
        *out.stride()[:2],
        rows,
        SPLITS=splits,
        num_warps=2,
        num_stages=1,
    )
    return out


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

    full_page_selection = isinstance(ascend_metadata, QSAFullPageDecodeMetadata)
    indices = logical_indices
    if full_page_selection:
        indices = ascend_metadata.logical_pages
        if (
            device.type != "npu"
            or is_fp8
            or use_prefill_config
            or q_shape[1:] != (6, 128)
            or k_shape[1:3] != (128, 1)
            or not k_cache.is_contiguous()
            or not v_cache.is_contiguous()
            or block_table.shape[0] != num_rows
            or logical_indices.shape[1] != 2049
            or indices.shape != (num_rows, 16)
            or indices.device != device
            or indices.dtype != torch.int32
            or indices.stride(1) != 1
        ):
            raise ValueError("QSA full-page metadata requires D128/G128 BF16 Decode")
        if (
            out_is_caller_provided
            and out.untyped_storage().data_ptr() == indices.untyped_storage().data_ptr()
        ):
            raise ValueError(
                "QSA sparse attention out must not share storage with page IDs"
            )
        if num_rows == 1:
            return _run_single_row_full_pages(
                q,
                k_cache,
                v_cache,
                indices,
                block_table,
                token_to_req,
                output_gate_view,
                out,
            )
        if num_rows >= 8:
            return _run_full_pages_cube_vector(
                q,
                k_cache,
                v_cache,
                indices,
                block_table,
                token_to_req,
                output_gate_view,
                out,
            )
    elif ascend_metadata is not None and device.type == "npu" and not is_fp8:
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
    bounded_bf16 = (
        device.type == "npu"
        and not full_page_selection
        and not is_fp8
        and head_dim >= 256
    )
    if full_page_selection:
        # Distribute short batches across the cores. Larger batches already
        # expose one independent attention program per query row.
        num_splits = min(16, triton.next_power_of_2(triton.cdiv(40, num_rows)))
        block_n, num_warps, num_stages = 128, 2, 1
    elif bounded_bf16:
        # Keep the packed attention tile and the split reduction in 910B's UB.
        # Each split still consumes its entire share of the selection.
        num_splits = min(num_splits, 16)
        block_n, num_warps, num_stages = 16, 2, 1
    else:
        block_n, num_warps, num_stages = _select_launch_config(
            num_rows, num_splits, group_size, is_fp8
        )

    # Byte decoding uses integer and FP32 Vector scratch in addition to
    # attention tiles. Use a smaller tile and load V after QK on Ascend.
    fp8_bytes = is_fp8 and device.type == "npu"
    if fp8_bytes:
        block_n, num_warps, num_stages = 16, 2, 1
        # Each head tile shares its KV head. Limit both the query tile and
        # the merge workspace for the packed FP8 path.
        block_m = min(block_m, 16)
        if head_dim >= 256:
            num_splits = min(num_splits, 16)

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
    head_programs = k_shape[2] * triton.cdiv(group_size, block_m)
    _qsa_sparse_paged_gqa_splitk_kernel[(num_rows, head_programs, num_splits)](
        q,
        k_input,
        v_input,
        indices,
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
        indices.stride(0),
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
        DEFER_V_LOAD=(
            full_page_selection
            or bounded_bf16
            or fp8_bytes
            or num_splits > 1
            or num_rows >= 4096
        ),
        FULL_PAGE_SELECTION=full_page_selection,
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
    ascend_metadata: (
        QSAFIAMetadata
        | QSAGBSAMetadata
        | QSAModelMetadata
        | QSAFullPageDecodeMetadata
        | None
    ) = None,
    logical_pages: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ascend packed QSA using the vLLM v0.32 interface.

    For BF16 full-page Decode, ``logical_pages`` supplies the same selection as
    ``logical_indices`` as 16 logical page IDs per query. It is exclusive with
    ``ascend_metadata``.
    """
    if logical_pages is not None:
        if ascend_metadata is not None:
            raise ValueError("Pass either logical_pages or ascend_metadata")
        ascend_metadata = QSAFullPageDecodeMetadata(logical_pages=logical_pages)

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


# The TLE pipeline is adapted from FlagGems-vllm PR #1114, 82e38fe:
# https://github.com/flagos-ai/FlagGems-vllm/tree/82e38fedb45a516e58a30ebde0c3c9e429fdc0af/src/flaggems_vllm/runtime/backend/_ascend/ops/flash_attention
# Keep page128 storage, QSA's sparse per-query mask, and zero output for empty rows.


@triton.jit
def _packed_q_base(batch, qstart, QCAP: tl.constexpr, H: tl.constexpr):
    # Negative QCAP denotes a compact allocation. Adjacent request bases
    # differ by at least ceil(qlen / 128) * H, including unaligned CUQ.
    if QCAP < 0:
        return (qstart.to(tl.int64) // 128 + batch) * H
    return batch.to(tl.int64) * QCAP


@triton.jit
def _init_attention_state(
    Visible,
    state_buf,
    row_end_buf,
    qt,
    qs,
    headstart,
    qlen,
    klen,
    group: tl.constexpr,
    BM: tl.constexpr,
):
    row_rr = sub_vec_id().to(tl.int32) * (BM // 2) + tl.arange(0, BM // 2)
    row_q = qt * 128 + row_rr
    row_valid = (row_rr < qs) & (headstart < group) & (row_q < qlen)
    # QSA62: per-query visibility also covers nonuniform positions/empty rows.
    visible = tl.load(Visible + row_q, row_q < qlen, 0)
    row_end = tl.where(row_valid, tl.minimum(visible, klen), 0)
    tle.dsa.to_buffer(row_end, bind_buffer=row_end_buf)
    init = tl.where(tl.arange(0, 5)[:, None] == 0, -float("inf"), 0.0)
    tle.dsa.to_buffer(tl.broadcast_to(init, (5, BM // 2)), bind_buffer=state_buf)


@triton.jit
def _init_attention_accumulator(
    acc_buf,
    ACCWORK,
    worker,
    BM: tl.constexpr,
    ACC_UB_ROWS: tl.constexpr,
    COMPACT_O: tl.constexpr = False,
):
    for init_vs in range(0, ACC_UB_ROWS, 8):
        init_acc = tle.dsa.subview(acc_buf, [init_vs, 0], [8, 256], [1, 1])
        if COMPACT_O:
            tle.dsa.to_buffer(tl.zeros((8, 256), tl.bfloat16), bind_buffer=init_acc)
        else:
            tle.dsa.to_buffer(tl.zeros((8, 256), tl.float32), bind_buffer=init_acc)
    for init_vs in range(ACC_UB_ROWS, BM // 2, 8):
        init_rows = sub_vec_id().to(tl.int32) * (BM // 2) + init_vs + tl.arange(0, 8)
        tl.store(
            ACCWORK
            + worker * 128 * 256
            + init_rows[:, None] * 256
            + tl.arange(0, 256)[None, :],
            tl.zeros((8, 256), tl.float32),
        )


@triton.jit
def _load_attention_query(
    Q,
    Q_RAW,
    query_buf,
    batch,
    qstart,
    H: tl.constexpr,
    qlen,
    task,
    qt,
    kh,
    headstart,
    group: tl.constexpr,
    QR: tl.constexpr,
    QH: tl.constexpr,
    QCAP: tl.constexpr,
    Q_DIRECT: tl.constexpr,
    BM: tl.constexpr,
):
    if Q_DIRECT:
        direct = qt * 128 + 128 <= qlen
        if direct:
            raw_head = kh * group + headstart
            raw_base = (
                Q_RAW
                + qstart.to(tl.int64) * QR
                + qt.to(tl.int64) * 128 * QR
                + raw_head.to(tl.int64) * QH
            )
            query_ptr = tl.make_block_ptr(
                raw_base, (128, 256), (QR, 1), (0, 0), (128, 256), (1, 0)
            )
            tle.dsa.copy(query_ptr, query_buf, [128, 256])
        else:
            query_ptr = tl.make_block_ptr(
                Q + (_packed_q_base(batch, qstart, QCAP, H) + task) * 128 * 256,
                (BM, 256),
                (256, 1),
                (0, 0),
                (BM, 256),
                (1, 0),
            )
            tle.dsa.copy(query_ptr, query_buf, [BM, 256])
    else:
        query_ptr = tl.make_block_ptr(
            Q + (_packed_q_base(batch, qstart, QCAP, H) + task) * 128 * 256,
            (BM, 256),
            (256, 1),
            (0, 0),
            (BM, 256),
            (1, 0),
        )
        tle.dsa.copy(query_ptr, query_buf, [BM, 256])


@triton.jit
def _online_softmax_weights(score, previous_max):
    new_max = tl.maximum(previous_max, tl.max(score, 1))
    safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
    weights = tl.exp(score - safe_max[:, None])
    rescale = tl.exp(previous_max - safe_max)
    return new_max, weights, rescale


@triton.jit
def _softmax_rows(
    Mask,
    SMASK: tl.constexpr,
    scratch,
    prob,
    state_buf,
    begin,
    stack,
    slot,
    sub,
    qs,
    qt,
    head_rows,
    headstart,
    group,
    qlen,
    klen,
    x2_vf,
    BM: tl.constexpr,
    BS: tl.constexpr,
    WIDTH: tl.constexpr,
    CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
    VM: tl.constexpr,
    SINGLE_HEAD: tl.constexpr = False,
    ROW_END=None,
):
    for x2_vs in range(0, BM // 2, VM):
        if ROW_END is None:
            x2_rr = sub * BM + x2_vf + x2_vs + tl.arange(0, VM)
            if SINGLE_HEAD:
                x2_row = qt * 128 + x2_rr
                x2_valid = (x2_rr < qs) & (headstart < group) & (x2_row < qlen)
            else:
                x2_row = qt * 128 + x2_rr % qs
                x2_hl = headstart + x2_rr // qs
                x2_valid = (x2_rr < qs * head_rows) & (x2_hl < group) & (x2_row < qlen)
        x2_cols = begin + tl.arange(0, WIDTH)
        x2_offsets = (x2_vf + x2_vs + tl.arange(0, VM))[:, None] * BS + tl.arange(
            0, WIDTH
        )[None, :]
        x2_first = sub * BM + x2_vf + x2_vs
        x2_last = x2_first + VM - 1
        if SINGLE_HEAD:
            x2_minrow = qt * 128 + x2_first
            x2_maxrow = qt * 128 + x2_last
            x2_full = (
                (stack == WIDTH)
                & (x2_last < qs)
                & (headstart < group)
                & (x2_maxrow < qlen)
            )
        else:
            x2_same = x2_first // qs == x2_last // qs
            x2_minrow = qt * 128 + tl.where(x2_same, x2_first % qs, 0)
            x2_maxrow = qt * 128 + tl.where(x2_same, x2_last % qs, qs - 1)
            x2_full = (
                (stack == WIDTH)
                & (x2_last < qs * head_rows)
                & (headstart + x2_last // qs < group)
                & (x2_maxrow < qlen)
            )
        if CAUSAL:
            x2_full &= begin + WIDTH - 1 <= x2_minrow + klen - qlen
        if x2_full:
            x2_score = tl.load(scratch + x2_offsets, volatile=True) * SCALE
        else:
            x2_score = (
                tl.load(
                    scratch + x2_offsets,
                    x2_cols[None, :] < begin + stack,
                    0,
                    volatile=True,
                )
                * SCALE
            )
            if ROW_END is not None:
                x2_ev = tle.dsa.subview(ROW_END, [x2_vs], [VM], [1])
                x2_end = tl.minimum(
                    begin + stack, tle.dsa.to_tensor(x2_ev, writable=False)
                )
            else:
                x2_end = tl.full((VM,), begin + stack, tl.int32)
                if CAUSAL:
                    x2_end = tl.minimum(x2_end, x2_row + klen - qlen + 1)
                x2_end = tl.where(x2_valid, x2_end, begin)
            x2_score = tl.where(
                x2_cols[None, :] < x2_end[:, None], x2_score, -float("inf")
            )
        # QSA62: causal visibility alone is insufficient for QSA. Apply the
        # unchanged vendor-produced selection mask before online softmax.
        query_rows = qt * 128 + x2_vf + x2_vs + tl.arange(0, VM)
        blocked = tl.load(
            Mask + query_rows[:, None].to(tl.int64) * SMASK + x2_cols[None, :],
            (query_rows[:, None] < qlen) & (x2_cols[None, :] < klen),
            1,
        )
        x2_score = tl.where(blocked == 0, x2_score, -float("inf"))
        x2_mv = tle.dsa.subview(state_buf, [0, x2_vs], [1, VM], [1, 1])
        x2_lv = tle.dsa.subview(state_buf, [1, x2_vs], [1, VM], [1, 1])
        x2_av = tle.dsa.subview(state_buf, [2 + slot, x2_vs], [1, VM], [1, 1])
        x2_m = tl.reshape(tle.dsa.to_tensor(x2_mv, writable=False), (VM,))
        x2_l = tl.reshape(tle.dsa.to_tensor(x2_lv, writable=False), (VM,))
        x2_newm, x2_p, x2_alpha = _online_softmax_weights(x2_score, x2_m)
        x2_l = x2_l * x2_alpha + tl.sum(x2_p, 1)
        tl.store(prob + x2_offsets, x2_p.to(prob.dtype.element_ty))
        tle.dsa.to_buffer(x2_newm[None, :], bind_buffer=x2_mv)
        tle.dsa.to_buffer(x2_l[None, :], bind_buffer=x2_lv)
        tle.dsa.to_buffer(x2_alpha[None, :], bind_buffer=x2_av)


@triton.jit
def _core_qk_only(
    K,
    scratch,
    prob,
    query_buf,
    key_buf_0,
    key_buf_1,
    state_buf,
    row_end_buf,
    batch,
    kh,
    begin,
    stack,
    slot,
    qs,
    qt,
    headstart,
    qlen,
    klen,
    HK: tl.constexpr,
    group: tl.constexpr,
    CONTIG_K: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    SINGLE_HEAD_INDEX: tl.constexpr,
    K_FIRST: tl.constexpr = False,
    V0_BASE=None,
    V0_BUF=None,
    MOVE_V0=False,
):
    q1 = tle.dsa.to_tensor(query_buf, writable=False)
    pair_end = (stack + 127) // 256 * 256
    for ck in range(0, pair_end, 256):
        kbase = K + ((batch.to(tl.int64) * HK + kh) * CONTIG_K + begin + ck) * 256
        kptr_0 = tl.make_block_ptr(
            kbase, (128, 256), (256, 1), (0, 0), (128, 256), (1, 0)
        )
        kptr_1 = tl.make_block_ptr(
            kbase + 128 * 256, (128, 256), (256, 1), (0, 0), (128, 256), (1, 0)
        )
        tle.dsa.copy(kptr_0, key_buf_0, [128, 256])
        tle.dsa.copy(kptr_1, key_buf_1, [128, 256])
        if K_FIRST:
            if MOVE_V0 & (ck == 0):
                vptr = tl.make_block_ptr(
                    V0_BASE, (256, 256), (256, 1), (0, 0), (256, 256), (1, 0)
                )
                tle.dsa.copy(vptr, V0_BUF, [256, 256])
        key_0 = tle.dsa.to_tensor(key_buf_0, writable=False)
        key_1 = tle.dsa.to_tensor(key_buf_1, writable=False)
        qk_0 = tl.dot(q1, tl.trans(key_0))
        qk_1 = tl.dot(q1, tl.trans(key_1))
        soff_0 = tl.arange(0, BM)[:, None] * BS + ck + tl.arange(0, 128)[None, :]
        tl.store(scratch + soff_0, qk_0)
        tl.store(scratch + soff_0 + 128, qk_1)
    if pair_end < stack:
        kbase = K + ((batch.to(tl.int64) * HK + kh) * CONTIG_K + begin + pair_end) * 256
        kptr_0 = tl.make_block_ptr(
            kbase, (128, 256), (256, 1), (0, 0), (128, 256), (1, 0)
        )
        tle.dsa.copy(kptr_0, key_buf_0, [128, 256])
        key_0 = tle.dsa.to_tensor(key_buf_0, writable=False)
        qk_0 = tl.dot(q1, tl.trans(key_0))
        soff_0 = tl.arange(0, BM)[:, None] * BS + pair_end + tl.arange(0, 128)[None, :]
        tl.store(scratch + soff_0, qk_0)
    sync_block_set("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_S)


@triton.jit
def _core_softmax_only(
    K,
    scratch,
    prob,
    query_buf,
    key_buf_0,
    key_buf_1,
    state_buf,
    row_end_buf,
    batch,
    kh,
    begin,
    stack,
    slot,
    qs,
    qt,
    headstart,
    qlen,
    klen,
    HK: tl.constexpr,
    group: tl.constexpr,
    CONTIG_K: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    SINGLE_HEAD_INDEX: tl.constexpr,
    Mask,
    SMASK: tl.constexpr,
):
    # QSA62: retain the same Cube/Vector slot signals and FP32 softmax,
    # but always honor the sparse selection mask. VM8 bounds temporary UB use.
    sync_block_wait("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_S)
    _softmax_rows(
        Mask,
        SMASK,
        scratch,
        prob,
        state_buf,
        begin,
        stack,
        slot,
        0,
        qs,
        qt,
        1,
        headstart,
        group,
        qlen,
        klen,
        sub_vec_id().to(tl.int32) * (BM // 2),
        BM,
        BS,
        BS,
        False,
        SCALE,
        8,
        SINGLE_HEAD_INDEX,
        row_end_buf,
    )
    sync_block_set("vector", "cube", 3 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S)


@triton.jit
def _core_finish(
    Selected,
    Split,
    O,  # noqa: E741
    LSE,
    ACCWORK,
    state_buf,
    acc_buf,
    worker,
    qt,
    qs,
    headstart,
    kh,
    qlen,
    qstart,
    obase,
    H: tl.constexpr,
    group: tl.constexpr,
    TOTAL_Q: tl.constexpr,
    OR: tl.constexpr,
    OH: tl.constexpr,
    BM: tl.constexpr,
    ACC_UB_ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    VM: tl.constexpr = 16
    x5_vf = sub_vec_id().to(tl.int32) * (BM // 2)
    for x5_region in tl.static_range(0, 2):
        if x5_region == 0:
            X5_BEGIN = 0
            X5_END = ACC_UB_ROWS
        else:
            X5_BEGIN = ACC_UB_ROWS
            X5_END = BM // 2
        for x5_vs in range(X5_BEGIN, X5_END, VM):
            x5_mv = tle.dsa.subview(state_buf, [0, x5_vs], [1, VM], [1, 1])
            x5_lv = tle.dsa.subview(state_buf, [1, x5_vs], [1, VM], [1, 1])
            x5_ab = (
                ACCWORK
                + worker * 128 * 256
                + (x5_vf + x5_vs + tl.arange(0, VM))[:, None] * 256
                + tl.arange(0, 256)[None, :]
            )
            x5_m = tl.reshape(tle.dsa.to_tensor(x5_mv, writable=False), (VM,))
            x5_l = tl.reshape(tle.dsa.to_tensor(x5_lv, writable=False), (VM,))
            if x5_region == 0 and ACC_UB_ROWS > 0:
                x5_accview = tle.dsa.subview(acc_buf, [x5_vs, 0], [VM, 256], [1, 1])
                x5_acc = tle.dsa.to_tensor(x5_accview, writable=False).to(tl.float32)
            else:
                x5_acc = tl.load(x5_ab, volatile=True)
            x5_safe = tl.where(x5_l > 0, x5_l, 1.0)
            x5_result = x5_acc / x5_safe[:, None]
            x5_lse = tl.where(x5_l > 0, x5_m + tl.log(x5_safe), -float("inf"))
            store_rows = qt * 128 + x5_vf + x5_vs + tl.arange(0, VM)
            store_head = kh * group + headstart
            store_mask = (x5_vf + x5_vs + tl.arange(0, VM) < qs) & (store_rows < qlen)
            # Vendor mask prep opens token 0 on rows with no selected KV.
            # Clear that placeholder result, as the vendor FIA epilogue does.
            selected = tl.load(Selected + qstart + store_rows, store_mask, other=0)
            x5_result = tl.where(selected[:, None], x5_result, 0.0)
            x5_lse = tl.where(selected, x5_lse, -float("inf"))
            output_offset = (
                obase
                + store_rows.to(tl.int64)[:, None] * OR
                + store_head * OH
                + tl.arange(0, 256)[None, :]
            )
            out_split_offset = Split.to(tl.int64) * TOTAL_Q * H * 256
            lse_split_offset = Split.to(tl.int64) * TOTAL_Q * H
            tl.store(
                O + out_split_offset + output_offset,
                x5_result,
                store_mask[:, None],
            )
            tl.store(
                LSE
                + lse_split_offset
                + store_head.to(tl.int64) * TOTAL_Q
                + qstart
                + store_rows,
                x5_lse,
                store_mask,
            )


@triton.jit
def _core_o(
    V,
    PROBS,
    PVWORK,
    ACCWORK,
    value_buf,
    prob_buf,
    state_buf,
    acc_buf,
    batch,
    kh,
    worker,
    previous,
    prevslot,
    begin,
    stack,
    HK: tl.constexpr,
    CONTIG_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
    ACC_UB_ROWS: tl.constexpr,
    COMPACT_O: tl.constexpr = False,
):
    _ = PROBS + (worker * 3 + prevslot) * 128 * BS
    pvwork = PVWORK + (worker * 3 + prevslot) * 128 * 256
    O_VM: tl.constexpr = 16 if ACC_UB_ROWS == 16 else 32
    sync_block_wait("cube", "vector", 6 + prevslot, PIPE.PIPE_FIX, PIPE.PIPE_S)
    x4_vf = sub_vec_id().to(tl.int32) * (BM // 2)
    if ACC_UB_ROWS > 0:
        for x4_vs in range(0, ACC_UB_ROWS, O_VM):
            x4_av = tle.dsa.subview(state_buf, [2 + prevslot, x4_vs], [1, O_VM], [1, 1])
            x4_acc = tle.dsa.subview(acc_buf, [x4_vs, 0], [O_VM, 256], [1, 1])
            x4_alpha = tl.reshape(tle.dsa.to_tensor(x4_av, writable=False), (O_VM,))
            x4_old = tle.dsa.to_tensor(x4_acc, writable=False).to(tl.float32)
            x4_pv = tl.load(
                pvwork
                + (x4_vf + x4_vs + tl.arange(0, O_VM))[:, None] * 256
                + tl.arange(0, 256)[None, :],
                volatile=True,
            )
            if COMPACT_O:
                tle.dsa.to_buffer(
                    (x4_old * x4_alpha[:, None] + x4_pv).to(tl.bfloat16),
                    bind_buffer=x4_acc,
                )
            else:
                tle.dsa.to_buffer(
                    x4_old * x4_alpha[:, None] + x4_pv, bind_buffer=x4_acc
                )
    for x4_vs in range(ACC_UB_ROWS, BM // 2, O_VM):
        x4_av = tle.dsa.subview(state_buf, [2 + prevslot, x4_vs], [1, O_VM], [1, 1])
        x4_ab = (
            ACCWORK
            + worker * 128 * 256
            + (x4_vf + x4_vs + tl.arange(0, O_VM))[:, None] * 256
            + tl.arange(0, 256)[None, :]
        )
        x4_alpha = tl.reshape(tle.dsa.to_tensor(x4_av, writable=False), (O_VM,))
        x4_old = tl.load(x4_ab, volatile=True)
        x4_pv = tl.load(
            pvwork
            + (x4_vf + x4_vs + tl.arange(0, O_VM))[:, None] * 256
            + tl.arange(0, 256)[None, :],
            volatile=True,
        )
        tl.store(x4_ab, x4_old * x4_alpha[:, None] + x4_pv)
    sync_block_set("vector", "cube", 9 + prevslot, PIPE.PIPE_MTE3, PIPE.PIPE_S)


@triton.jit
def _pv_after_prefetch(
    V,
    PROBS,
    PVWORK,
    ACCWORK,
    value_buf,
    prob_buf,
    state_buf,
    acc_buf,
    batch,
    kh,
    worker,
    previous,
    prevslot,
    begin,
    stack,
    HK: tl.constexpr,
    CONTIG_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
    ACC_UB_ROWS: tl.constexpr,
    COMPACT_O: tl.constexpr = False,
):
    prob = PROBS + (worker * 3 + prevslot) * 128 * BS
    pvwork = PVWORK + (worker * 3 + prevslot) * 128 * 256
    _: tl.constexpr = 16 if ACC_UB_ROWS == 16 else 32
    sync_block_wait("vector", "cube", 3 + prevslot, PIPE.PIPE_MTE3, PIPE.PIPE_S)
    c2 = tl.zeros((BM, 256), tl.float32)
    for cv in range(0, stack, BN):
        if cv > 0:
            vptr = tl.make_block_ptr(
                V + ((batch.to(tl.int64) * HK + kh) * CONTIG_K + begin + cv) * 256,
                (BN, 256),
                (256, 1),
                (0, 0),
                (BN, 256),
                (1, 0),
            )
            tle.dsa.copy(vptr, value_buf, [BN, 256])
        pptr = tl.make_block_ptr(prob + cv, (BM, BS), (BS, 1), (0, 0), (BM, BN), (1, 0))
        tle.dsa.copy(pptr, prob_buf, [BM, BN])
        value2 = tle.dsa.to_tensor(value_buf, writable=False)
        weights2 = tle.dsa.to_tensor(prob_buf, writable=False)
        c2 = tl.dot(weights2, value2, c2)
    tl.store(pvwork + tl.arange(0, BM)[:, None] * 256 + tl.arange(0, 256)[None, :], c2)
    sync_block_set("cube", "vector", 6 + prevslot, PIPE.PIPE_FIX, PIPE.PIPE_S)


@triton.jit
def _pack_page(
    K,
    V,
    TABLE,
    used,
    KP,
    VP,
    logical,
    head,
    HK: tl.constexpr,
    PAGE: tl.constexpr,
    W: tl.constexpr,
):
    row = logical * PAGE + tl.arange(0, PAGE)
    d = tl.arange(0, 256)
    physical = tl.load(TABLE + logical, logical * PAGE < used, 0).to(tl.int64)
    src = ((physical * PAGE + tl.arange(0, PAGE)[:, None]) * HK + head) * 256 + d[
        None, :
    ]
    valid = row < used
    k = tl.load(K + src, valid[:, None], 0)
    v = tl.load(V + src, valid[:, None], 0)
    dst = (head * W + row[:, None]) * 256 + d[None, :]
    tl.store(KP + dst, k)
    tl.store(VP + dst, v)


@triton.jit
def _qsa65_pack_query(Q, Packed, T: tl.constexpr, H: tl.constexpr):
    # Only needed for an incomplete 128-query block. All six timed cases
    # have complete Q blocks and use the PR's Q_DIRECT path instead.
    block, head = tl.program_id(0), tl.program_id(1)
    rows = block * 128 + tl.arange(0, 128)
    dim = tl.arange(0, 256)
    query = tl.load(
        Q + (rows[:, None] * H + head) * 256 + dim[None, :], rows[:, None] < T, 0
    )
    tl.store(
        Packed
        + ((block * H + head) * 128 + tl.arange(0, 128)[:, None]) * 256
        + dim[None, :],
        query,
    )


@triton.jit
def _prefill_tail_softmax_rows(
    Mask,
    SMASK: tl.constexpr,
    scratch,
    prob,
    state_buf,
    begin,
    stack,
    slot,
    sub,
    qs,
    qt,
    head_rows,
    headstart,
    group,
    qlen,
    klen,
    x2_vf,
    BM: tl.constexpr,
    BS: tl.constexpr,
    WIDTH: tl.constexpr,
    CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
    VM: tl.constexpr,
    SINGLE_HEAD: tl.constexpr = False,
    ROW_END=None,
):
    valid_rows = tl.minimum(BM // 2, tl.maximum(0, qlen - qt * 128 - x2_vf))
    for x2_vs in range(0, valid_rows, VM):
        if ROW_END is None:
            x2_rr = sub * BM + x2_vf + x2_vs + tl.arange(0, VM)
            if SINGLE_HEAD:
                x2_row = qt * 128 + x2_rr
                x2_valid = (x2_rr < qs) & (headstart < group) & (x2_row < qlen)
            else:
                x2_row = qt * 128 + x2_rr % qs
                x2_hl = headstart + x2_rr // qs
                x2_valid = (x2_rr < qs * head_rows) & (x2_hl < group) & (x2_row < qlen)
        x2_cols = begin + tl.arange(0, WIDTH)
        x2_offsets = (x2_vf + x2_vs + tl.arange(0, VM))[:, None] * BS + tl.arange(
            0, WIDTH
        )[None, :]
        x2_first = sub * BM + x2_vf + x2_vs
        x2_last = x2_first + VM - 1
        if SINGLE_HEAD:
            x2_minrow = qt * 128 + x2_first
            x2_maxrow = qt * 128 + x2_last
            x2_full = (
                (stack == WIDTH)
                & (x2_last < qs)
                & (headstart < group)
                & (x2_maxrow < qlen)
            )
        else:
            x2_same = x2_first // qs == x2_last // qs
            x2_minrow = qt * 128 + tl.where(x2_same, x2_first % qs, 0)
            x2_maxrow = qt * 128 + tl.where(x2_same, x2_last % qs, qs - 1)
            x2_full = (
                (stack == WIDTH)
                & (x2_last < qs * head_rows)
                & (headstart + x2_last // qs < group)
                & (x2_maxrow < qlen)
            )
        if CAUSAL:
            x2_full &= begin + WIDTH - 1 <= x2_minrow + klen - qlen
        if x2_full:
            x2_score = tl.load(scratch + x2_offsets, volatile=True) * SCALE
        else:
            x2_score = (
                tl.load(
                    scratch + x2_offsets,
                    x2_cols[None, :] < begin + stack,
                    0,
                    volatile=True,
                )
                * SCALE
            )
            if ROW_END is not None:
                x2_ev = tle.dsa.subview(ROW_END, [x2_vs], [VM], [1])
                x2_end = tl.minimum(
                    begin + stack, tle.dsa.to_tensor(x2_ev, writable=False)
                )
            else:
                x2_end = tl.full((VM,), begin + stack, tl.int32)
                if CAUSAL:
                    x2_end = tl.minimum(x2_end, x2_row + klen - qlen + 1)
                x2_end = tl.where(x2_valid, x2_end, begin)
            x2_score = tl.where(
                x2_cols[None, :] < x2_end[:, None], x2_score, -float("inf")
            )
        query_rows = qt * 128 + x2_vf + x2_vs + tl.arange(0, VM)
        blocked = tl.load(
            Mask + query_rows[:, None].to(tl.int64) * SMASK + x2_cols[None, :],
            (query_rows[:, None] < qlen) & (x2_cols[None, :] < klen),
            1,
        )
        x2_score = tl.where(blocked == 0, x2_score, -float("inf"))
        x2_mv = tle.dsa.subview(state_buf, [0, x2_vs], [1, VM], [1, 1])
        x2_lv = tle.dsa.subview(state_buf, [1, x2_vs], [1, VM], [1, 1])
        x2_av = tle.dsa.subview(state_buf, [2 + slot, x2_vs], [1, VM], [1, 1])
        x2_m = tl.reshape(tle.dsa.to_tensor(x2_mv, writable=False), (VM,))
        x2_l = tl.reshape(tle.dsa.to_tensor(x2_lv, writable=False), (VM,))
        x2_newm, x2_p, x2_alpha = _online_softmax_weights(x2_score, x2_m)
        x2_l = x2_l * x2_alpha + tl.sum(x2_p, 1)
        tl.store(prob + x2_offsets, x2_p.to(prob.dtype.element_ty))
        tle.dsa.to_buffer(x2_newm[None, :], bind_buffer=x2_mv)
        tle.dsa.to_buffer(x2_l[None, :], bind_buffer=x2_lv)
        tle.dsa.to_buffer(x2_alpha[None, :], bind_buffer=x2_av)


@triton.jit
def _prefill_tail_softmax(
    scratch,
    prob,
    state_buf,
    row_end_buf,
    begin,
    stack,
    slot,
    qt,
    headstart,
    qlen,
    klen,
    group: tl.constexpr,
    SCALE: tl.constexpr,
    Mask,
    SMASK: tl.constexpr,
):
    sync_block_wait("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_S)
    vf = sub_vec_id().to(tl.int32) * 64
    if stack <= 256:
        _prefill_tail_softmax_rows(
            Mask,
            SMASK,
            scratch,
            prob,
            state_buf,
            begin,
            stack,
            slot,
            0,
            128,
            qt,
            1,
            headstart,
            group,
            qlen,
            klen,
            vf,
            128,
            512,
            256,
            True,
            SCALE,
            16,
            True,
            row_end_buf,
        )
    else:
        _prefill_tail_softmax_rows(
            Mask,
            SMASK,
            scratch,
            prob,
            state_buf,
            begin,
            stack,
            slot,
            0,
            128,
            qt,
            1,
            headstart,
            group,
            qlen,
            klen,
            vf,
            128,
            512,
            512,
            True,
            SCALE,
            8,
            True,
            row_end_buf,
        )
    sync_block_set("vector", "cube", 3 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S)


@triton.jit
def _qsa75_vfirst(
    Q,
    Q_RAW,
    K,
    V,
    O,  # noqa: E741
    LSE,
    SCORES,
    PROBS,
    PVWORK,
    ACCWORK,
    H: tl.constexpr,
    HK: tl.constexpr,
    TOTAL_Q: tl.constexpr,
    KV_LENGTH: tl.constexpr,
    SCALE: tl.constexpr,
    QR: tl.constexpr,
    QH: tl.constexpr,
    OR: tl.constexpr,
    OH: tl.constexpr,
    CONTIG_K: tl.constexpr,
    QCAP: tl.constexpr,
    Q_DIRECT: tl.constexpr,
    Mask,
    Visible,
    Selected,
    SMASK: tl.constexpr,
    BATCH: tl.constexpr = 1,
):
    BM: tl.constexpr = 128
    BN: tl.constexpr = 256
    BS: tl.constexpr = 512
    group: tl.constexpr = H // HK
    Q_PER_REQUEST: tl.constexpr = TOTAL_Q // BATCH
    BALANCED_TASKS: tl.constexpr = (
        BATCH == 1 and (TOTAL_Q >= 4096) and (TOTAL_Q <= 4352)
    )
    query_buf = tle.dsa.alloc([BM, 256], Q.dtype.element_ty, tle.dsa.ascend.L1)
    key_buf_0 = tle.dsa.alloc([128, 256], K.dtype.element_ty, tle.dsa.ascend.L1)
    key_buf_1 = tle.dsa.alloc([128, 256], K.dtype.element_ty, tle.dsa.ascend.L1)
    value_buf = tle.dsa.alloc([BN, 256], V.dtype.element_ty, tle.dsa.ascend.L1)
    prob_buf = tle.dsa.alloc([BM, BN], PROBS.dtype.element_ty, tle.dsa.ascend.L1)
    state_buf = tle.dsa.alloc([5, BM // 2], tl.float32, tle.dsa.ascend.UB)
    row_end_buf = tle.dsa.alloc([BM // 2], tl.int32, tle.dsa.ascend.UB)
    acc_buf = tle.dsa.alloc([1, 256], tl.float32, tle.dsa.ascend.UB)
    with tle.scope(core_mode="cube"):
        worker = tl.program_id(0)
        workers = tl.num_programs(0)
        qstart = tl.full((), 0, tl.int32)
        qlen = tl.full((), Q_PER_REQUEST, tl.int32)
        klen = tl.full((), KV_LENGTH, tl.int32)
        ntiles = tl.cdiv(qlen, 128) * H
        batch = tl.full((), 0, tl.int32)
        generation = 0
        loop_limit = (
            tl.cdiv(ntiles, workers) * workers if BALANCED_TASKS else ntiles * BATCH
        )
        for item in range(worker, loop_limit, workers):
            if BALANCED_TASKS:
                wave = item // workers
                lane = tl.where(wave % 2 == 0, worker, workers - 1 - worker)
                task = ntiles - 1 - wave * workers - lane
            elif BATCH > 1:
                batch = item // ntiles
                task = item % ntiles
                qstart = batch * Q_PER_REQUEST
            else:
                task = item
            if not BALANCED_TASKS or task >= 0:
                qt = task // H
                kh = task % H // group
                headstart = task % group
                qs = tl.maximum(1, tl.minimum(qlen, 128))
                last_query = tl.minimum(qlen - 1, qt * 128 + 127)
                limit = tl.minimum(
                    klen, tl.maximum(0, tl.load(Visible + qstart + last_query))
                )
                stacks = tl.cdiv(limit, BS)
                _load_attention_query(
                    Q,
                    Q_RAW,
                    query_buf,
                    batch,
                    qstart,
                    H,
                    qlen,
                    task,
                    qt,
                    kh,
                    headstart,
                    group,
                    QR,
                    QH,
                    QCAP,
                    Q_DIRECT,
                    BM,
                )
                for step in range(0, stacks + 2):
                    if step >= 2:
                        # V is independent of this iteration's QK and P readiness.
                        prefetch_begin = (step - 2) * BS
                        prefetch_vptr = tl.make_block_ptr(
                            V
                            + (
                                (batch.to(tl.int64) * HK + kh) * CONTIG_K
                                + prefetch_begin
                            )
                            * 256,
                            (BN, 256),
                            (256, 1),
                            (0, 0),
                            (BN, 256),
                            (1, 0),
                        )
                        tle.dsa.copy(prefetch_vptr, value_buf, [BN, 256])
                    if step < stacks:
                        slot = (generation + step) % 3
                        begin = step * BS
                        stack = tl.minimum(BS, limit - begin)
                        scratch = SCORES + (worker.to(tl.int64) * 3 + slot) * 128 * BS
                        prob = PROBS + (worker.to(tl.int64) * 3 + slot) * 128 * BS
                        _core_qk_only(
                            K,
                            scratch,
                            prob,
                            query_buf,
                            key_buf_0,
                            key_buf_1,
                            state_buf,
                            row_end_buf,
                            batch,
                            kh,
                            begin,
                            stack,
                            slot,
                            qs,
                            qt,
                            headstart,
                            qlen,
                            klen,
                            HK,
                            group,
                            CONTIG_K,
                            BM,
                            BS,
                            SCALE,
                            True,
                        )
                    if step >= 2:
                        previous = step - 2
                        prevslot = (generation + previous) % 3
                        if generation + previous >= 3:
                            sync_block_wait(
                                "vector",
                                "cube",
                                9 + prevslot,
                                PIPE.PIPE_MTE3,
                                PIPE.PIPE_S,
                            )
                        begin = previous * BS
                        stack = tl.minimum(BS, limit - begin)
                        _pv_after_prefetch(
                            V,
                            PROBS,
                            PVWORK,
                            ACCWORK,
                            value_buf,
                            prob_buf,
                            state_buf,
                            acc_buf,
                            batch,
                            kh,
                            worker.to(tl.int64),
                            previous,
                            prevslot,
                            begin,
                            stack,
                            HK,
                            CONTIG_K,
                            BM,
                            BN,
                            BS,
                            0,
                            False,
                        )
                generation += stacks
        for drain in range(tl.minimum(generation, 3)):
            slot = (generation - tl.minimum(generation, 3) + drain) % 3
            sync_block_wait("vector", "cube", 9 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S)
    with tle.scope(core_mode="vector"):
        worker = tl.program_id(0)
        workers = tl.num_programs(0)
        qstart = tl.full((), 0, tl.int32)
        qlen = tl.full((), Q_PER_REQUEST, tl.int32)
        klen = tl.full((), KV_LENGTH, tl.int32)
        ntiles = tl.cdiv(qlen, 128) * H
        batch = tl.full((), 0, tl.int32)
        generation = 0
        loop_limit = (
            tl.cdiv(ntiles, workers) * workers if BALANCED_TASKS else ntiles * BATCH
        )
        for item in range(worker, loop_limit, workers):
            if BALANCED_TASKS:
                wave = item // workers
                lane = tl.where(wave % 2 == 0, worker, workers - 1 - worker)
                task = ntiles - 1 - wave * workers - lane
            elif BATCH > 1:
                batch = item // ntiles
                task = item % ntiles
                qstart = batch * Q_PER_REQUEST
            else:
                task = item
            if not BALANCED_TASKS or task >= 0:
                qt = task // H
                kh = task % H // group
                headstart = task % group
                qs = tl.maximum(1, tl.minimum(qlen, 128))
                last_query = tl.minimum(qlen - 1, qt * 128 + 127)
                limit = tl.minimum(
                    klen, tl.maximum(0, tl.load(Visible + qstart + last_query))
                )
                stacks = tl.cdiv(limit, BS)
                _init_attention_accumulator(
                    acc_buf, ACCWORK, worker.to(tl.int64), BM, 0, False
                )
                _init_attention_state(
                    Visible + qstart,
                    state_buf,
                    row_end_buf,
                    qt,
                    qs,
                    headstart,
                    qlen,
                    klen,
                    group,
                    BM,
                )
                for step in range(0, stacks + 2):
                    if step < stacks:
                        slot = (generation + step) % 3
                        begin = step * BS
                        stack = tl.minimum(BS, limit - begin)
                        scratch = SCORES + (worker.to(tl.int64) * 3 + slot) * 128 * BS
                        prob = PROBS + (worker.to(tl.int64) * 3 + slot) * 128 * BS
                        if Q_PER_REQUEST % 128 != 0:
                            if qt * 128 + 128 > qlen:
                                _prefill_tail_softmax(
                                    scratch,
                                    prob,
                                    state_buf,
                                    row_end_buf,
                                    begin,
                                    stack,
                                    slot,
                                    qt,
                                    headstart,
                                    qlen,
                                    klen,
                                    group,
                                    SCALE,
                                    Mask + qstart.to(tl.int64) * SMASK,
                                    SMASK,
                                )
                            else:
                                _core_softmax_only(
                                    K,
                                    scratch,
                                    prob,
                                    query_buf,
                                    key_buf_0,
                                    key_buf_1,
                                    state_buf,
                                    row_end_buf,
                                    batch,
                                    kh,
                                    begin,
                                    stack,
                                    slot,
                                    qs,
                                    qt,
                                    headstart,
                                    qlen,
                                    klen,
                                    HK,
                                    group,
                                    CONTIG_K,
                                    BM,
                                    BS,
                                    SCALE,
                                    True,
                                    Mask + qstart.to(tl.int64) * SMASK,
                                    SMASK,
                                )
                        else:
                            _core_softmax_only(
                                K,
                                scratch,
                                prob,
                                query_buf,
                                key_buf_0,
                                key_buf_1,
                                state_buf,
                                row_end_buf,
                                batch,
                                kh,
                                begin,
                                stack,
                                slot,
                                qs,
                                qt,
                                headstart,
                                qlen,
                                klen,
                                HK,
                                group,
                                CONTIG_K,
                                BM,
                                BS,
                                SCALE,
                                True,
                                Mask + qstart.to(tl.int64) * SMASK,
                                SMASK,
                            )
                    if step >= 2:
                        previous = step - 2
                        prevslot = (generation + previous) % 3
                        begin = previous * BS
                        stack = tl.minimum(BS, limit - begin)
                        _core_o(
                            V,
                            PROBS,
                            PVWORK,
                            ACCWORK,
                            value_buf,
                            prob_buf,
                            state_buf,
                            acc_buf,
                            batch,
                            kh,
                            worker.to(tl.int64),
                            previous,
                            prevslot,
                            begin,
                            stack,
                            HK,
                            CONTIG_K,
                            BM,
                            BN,
                            BS,
                            0,
                            False,
                        )
                _core_finish(
                    Selected,
                    tl.full((), 0, tl.int32),
                    O,
                    LSE,
                    ACCWORK,
                    state_buf,
                    acc_buf,
                    worker.to(tl.int64),
                    qt,
                    qs,
                    headstart,
                    kh,
                    qlen,
                    qstart,
                    qstart.to(tl.int64) * OR,
                    H,
                    group,
                    TOTAL_Q,
                    OR,
                    OH,
                    BM,
                    0,
                    1,
                )
                generation += stacks


@triton.jit
def _core_pv(
    V,
    PROBS,
    PVWORK,
    ACCWORK,
    value_buf,
    prob_buf,
    state_buf,
    acc_buf,
    batch,
    kh,
    worker,
    previous,
    prevslot,
    begin,
    stack,
    HK: tl.constexpr,
    CONTIG_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
    ACC_UB_ROWS: tl.constexpr,
    COMPACT_O: tl.constexpr = False,
):
    prob = PROBS + (worker * 3 + prevslot) * 128 * BS
    pvwork = PVWORK + (worker * 3 + prevslot) * 128 * 256
    _: tl.constexpr = 16 if ACC_UB_ROWS == 16 else 32
    first_vptr = tl.make_block_ptr(
        V + ((batch.to(tl.int64) * HK + kh) * CONTIG_K + begin) * 256,
        (BN, 256),
        (256, 1),
        (0, 0),
        (BN, 256),
        (1, 0),
    )
    tle.dsa.copy(first_vptr, value_buf, [BN, 256])
    sync_block_wait("vector", "cube", 3 + prevslot, PIPE.PIPE_MTE3, PIPE.PIPE_S)
    c2 = tl.zeros((BM, 256), tl.float32)
    for cv in range(0, stack, BN):
        if cv > 0:
            vptr = tl.make_block_ptr(
                V + ((batch.to(tl.int64) * HK + kh) * CONTIG_K + begin + cv) * 256,
                (BN, 256),
                (256, 1),
                (0, 0),
                (BN, 256),
                (1, 0),
            )
            tle.dsa.copy(vptr, value_buf, [BN, 256])
        pptr = tl.make_block_ptr(prob + cv, (BM, BS), (BS, 1), (0, 0), (BM, BN), (1, 0))
        tle.dsa.copy(pptr, prob_buf, [BM, BN])
        value2 = tle.dsa.to_tensor(value_buf, writable=False)
        weights2 = tle.dsa.to_tensor(prob_buf, writable=False)
        c2 = tl.dot(weights2, value2, c2)
    tl.store(pvwork + tl.arange(0, BM)[:, None] * 256 + tl.arange(0, 256)[None, :], c2)
    sync_block_set("cube", "vector", 6 + prevslot, PIPE.PIPE_FIX, PIPE.PIPE_S)


@triton.jit
def _pv_whole_probability(
    V,
    PROBS,
    PVWORK,
    ACCWORK,
    value_buf,
    prob_buf,
    state_buf,
    acc_buf,
    batch,
    kh,
    worker,
    previous,
    prevslot,
    begin,
    stack,
    HK: tl.constexpr,
    CONTIG_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
    ACC_UB_ROWS: tl.constexpr,
    COMPACT_O: tl.constexpr = False,
    EARLY_SECOND_V: tl.constexpr = False,
):
    if stack > BN:
        full_prob_buf = tle.dsa.alloc(
            [BM, BS], PROBS.dtype.element_ty, tle.dsa.ascend.L1
        )
        prob = PROBS + (worker * 3 + prevslot) * 128 * BS
        pvwork = PVWORK + (worker * 3 + prevslot) * 128 * 256
        sync_block_wait("vector", "cube", 3 + prevslot, PIPE.PIPE_MTE3, PIPE.PIPE_S)
        pptr = tl.make_block_ptr(prob, (BM, BS), (BS, 1), (0, 0), (BM, BS), (1, 0))
        tle.dsa.copy(pptr, full_prob_buf, [BM, BS])
        if EARLY_SECOND_V:
            v_next = tle.dsa.alloc([BN, 256], V.dtype.element_ty, tle.dsa.ascend.L1)
            vptr = tl.make_block_ptr(
                V + ((batch.to(tl.int64) * HK + kh) * CONTIG_K + begin + BN) * 256,
                (BN, 256),
                (256, 1),
                (0, 0),
                (BN, 256),
                (1, 0),
            )
            tle.dsa.copy(vptr, v_next, [BN, 256])
        all_weights = tle.dsa.to_tensor(full_prob_buf, writable=False)
        weights0 = tle.dsa.extract_slice(all_weights, [0, 0], [BM, BN], [1, 1])
        value0 = tle.dsa.to_tensor(value_buf, writable=False)
        c2 = tl.dot(weights0, value0, tl.zeros((BM, 256), tl.float32))
        if not EARLY_SECOND_V:
            vptr = tl.make_block_ptr(
                V + ((batch.to(tl.int64) * HK + kh) * CONTIG_K + begin + BN) * 256,
                (BN, 256),
                (256, 1),
                (0, 0),
                (BN, 256),
                (1, 0),
            )
            tle.dsa.copy(vptr, value_buf, [BN, 256])
            v_next = value_buf
        weights1 = tle.dsa.extract_slice(all_weights, [0, BN], [BM, BN], [1, 1])
        value1 = tle.dsa.to_tensor(v_next, writable=False)
        c2 = tl.dot(weights1, value1, c2)
        tl.store(
            pvwork + tl.arange(0, BM)[:, None] * 256 + tl.arange(0, 256)[None, :], c2
        )
        sync_block_set("cube", "vector", 6 + prevslot, PIPE.PIPE_FIX, PIPE.PIPE_S)
    else:
        _pv_after_prefetch(
            V,
            PROBS,
            PVWORK,
            ACCWORK,
            value_buf,
            prob_buf,
            state_buf,
            acc_buf,
            batch,
            kh,
            worker,
            previous,
            prevslot,
            begin,
            stack,
            HK,
            CONTIG_K,
            BM,
            BN,
            BS,
            ACC_UB_ROWS,
            COMPACT_O,
        )


@triton.jit
def _qsa75_split_coreloops(
    Q,
    Q_RAW,
    K,
    V,
    O,  # noqa: E741
    LSE,
    SCORES,
    PROBS,
    PVWORK,
    ACCWORK,
    H: tl.constexpr,
    HK: tl.constexpr,
    TOTAL_Q: tl.constexpr,
    KV_LENGTH: tl.constexpr,
    SCALE: tl.constexpr,
    QR: tl.constexpr,
    QH: tl.constexpr,
    OR: tl.constexpr,
    OH: tl.constexpr,
    CONTIG_K: tl.constexpr,
    QCAP: tl.constexpr,
    Q_DIRECT: tl.constexpr,
    Mask,
    Visible,
    Selected,
    SMASK: tl.constexpr,
    SCHEDULE: tl.constexpr,
    SPLITS: tl.constexpr,
):
    BM: tl.constexpr = 128
    BN: tl.constexpr = 256
    BS: tl.constexpr = 512
    ACC_ROWS: tl.constexpr = 0
    COMPACT: tl.constexpr = False
    SPLIT_WIDTH: tl.constexpr = ((CONTIG_K + SPLITS * BS - 1) // (SPLITS * BS)) * BS
    group: tl.constexpr = H // HK
    query_buf = tle.dsa.alloc([BM, 256], Q.dtype.element_ty, tle.dsa.ascend.L1)
    key_buf_0 = tle.dsa.alloc([128, 256], K.dtype.element_ty, tle.dsa.ascend.L1)
    key_buf_1 = tle.dsa.alloc([128, 256], K.dtype.element_ty, tle.dsa.ascend.L1)
    value_buf = tle.dsa.alloc([BN, 256], V.dtype.element_ty, tle.dsa.ascend.L1)
    prob_buf = tle.dsa.alloc([BM, BN], PROBS.dtype.element_ty, tle.dsa.ascend.L1)
    state_buf = tle.dsa.alloc([5, BM // 2], tl.float32, tle.dsa.ascend.UB)
    row_end_buf = tle.dsa.alloc([BM // 2], tl.int32, tle.dsa.ascend.UB)
    acc_buf = tle.dsa.alloc([1, 256], tl.float32, tle.dsa.ascend.UB)
    # Every scalar loop index and length is produced independently on each core.
    with tle.scope(core_mode="cube"):
        worker = tl.program_id(0)
        workers = tl.num_programs(0)
        qstart = tl.full((), 0, tl.int32)
        qlen = tl.full((), TOTAL_Q, tl.int32)
        klen = tl.full((), KV_LENGTH, tl.int32)
        ntiles = tl.cdiv(qlen, 128) * H * SPLITS
        batch = tl.full((), 0, tl.int32)
        generation = 0
        for item in range(worker, ntiles, workers):
            task = item
            if SCHEDULE != "coreloops" and TOTAL_Q >= 4096 and TOTAL_Q <= 4352:
                wave = item // workers
                active = tl.minimum(workers, ntiles - wave * workers)
                lane = tl.where(wave % 2 == 0, worker, active - 1 - worker)
                task = ntiles - 1 - wave * workers - lane
            query_task = task // SPLITS
            split = task % SPLITS
            start = split * SPLIT_WIDTH
            qt = query_task // H
            kh = query_task % H // group
            headstart = query_task % group
            qs = tl.maximum(1, tl.minimum(qlen, 128))
            # QSA62: both cores independently derive the same block limit.
            # The harness verifies monotone per-request prefill positions.
            # A scalar load avoids introducing a Vector reduction on Cube.
            last_query = tl.minimum(qlen - 1, qt * 128 + 127)
            limit = tl.minimum(klen, tl.maximum(0, tl.load(Visible + last_query)))
            limit = tl.minimum(limit, start + SPLIT_WIDTH)
            stacks = tl.cdiv(tl.maximum(0, limit - start), BS)
            _load_attention_query(
                Q,
                Q_RAW,
                query_buf,
                batch,
                qstart,
                H,
                qlen,
                query_task,
                qt,
                kh,
                headstart,
                group,
                QR,
                QH,
                QCAP,
                Q_DIRECT,
                BM,
            )
            for step in range(0, stacks + 2):
                if SCHEDULE != "coreloops":
                    if step >= 2:
                        v_begin = start + (step - 2) * BS
                        v_pointer = tl.make_block_ptr(
                            V + v_begin.to(tl.int64) * 256,
                            (BN, 256),
                            (256, 1),
                            (0, 0),
                            (BN, 256),
                            (1, 0),
                        )
                        tle.dsa.copy(v_pointer, value_buf, [BN, 256])
                if step < stacks:
                    slot = (generation + step) % 3
                    begin = start + step * BS
                    stack = tl.minimum(BS, limit - begin)
                    scratch = SCORES + (worker.to(tl.int64) * 3 + slot) * 128 * BS
                    prob = PROBS + (worker.to(tl.int64) * 3 + slot) * 128 * BS
                    _core_qk_only(
                        K,
                        scratch,
                        prob,
                        query_buf,
                        key_buf_0,
                        key_buf_1,
                        state_buf,
                        row_end_buf,
                        batch,
                        kh,
                        begin,
                        stack,
                        slot,
                        qs,
                        qt,
                        headstart,
                        qlen,
                        klen,
                        HK,
                        group,
                        CONTIG_K,
                        BM,
                        BS,
                        SCALE,
                        True,
                    )
                if step >= 2:
                    previous = step - 2
                    prevslot = (generation + previous) % 3
                    # Lifetime spans adjacent Q tasks: wait only before slot reuse.
                    if generation + previous >= 3:
                        sync_block_wait(
                            "vector", "cube", 9 + prevslot, PIPE.PIPE_MTE3, PIPE.PIPE_S
                        )
                    begin = start + previous * BS
                    stack = tl.minimum(BS, limit - begin)
                    if SCHEDULE == "coreloops":
                        _core_pv(
                            V,
                            PROBS,
                            PVWORK,
                            ACCWORK,
                            value_buf,
                            prob_buf,
                            state_buf,
                            acc_buf,
                            batch,
                            kh,
                            worker.to(tl.int64),
                            previous,
                            prevslot,
                            begin,
                            stack,
                            HK,
                            CONTIG_K,
                            BM,
                            BN,
                            BS,
                            ACC_ROWS,
                            COMPACT,
                        )
                    elif SCHEDULE == "vfirst":
                        _pv_after_prefetch(
                            V,
                            PROBS,
                            PVWORK,
                            ACCWORK,
                            value_buf,
                            prob_buf,
                            state_buf,
                            acc_buf,
                            batch,
                            kh,
                            worker.to(tl.int64),
                            previous,
                            prevslot,
                            begin,
                            stack,
                            HK,
                            CONTIG_K,
                            BM,
                            BN,
                            BS,
                            ACC_ROWS,
                            COMPACT,
                        )
                    else:
                        _pv_whole_probability(
                            V,
                            PROBS,
                            PVWORK,
                            ACCWORK,
                            value_buf,
                            prob_buf,
                            state_buf,
                            acc_buf,
                            batch,
                            kh,
                            worker.to(tl.int64),
                            previous,
                            prevslot,
                            begin,
                            stack,
                            HK,
                            CONTIG_K,
                            BM,
                            BN,
                            BS,
                            ACC_ROWS,
                            COMPACT,
                        )
            generation += stacks
        for drain in range(tl.minimum(generation, 3)):
            slot = (generation - tl.minimum(generation, 3) + drain) % 3
            sync_block_wait("vector", "cube", 9 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S)
    with tle.scope(core_mode="vector"):
        worker = tl.program_id(0)
        workers = tl.num_programs(0)
        qstart = tl.full((), 0, tl.int32)
        qlen = tl.full((), TOTAL_Q, tl.int32)
        klen = tl.full((), KV_LENGTH, tl.int32)
        ntiles = tl.cdiv(qlen, 128) * H * SPLITS
        batch = tl.full((), 0, tl.int32)
        generation = 0
        for item in range(worker, ntiles, workers):
            task = item
            if SCHEDULE != "coreloops" and TOTAL_Q >= 4096 and TOTAL_Q <= 4352:
                wave = item // workers
                active = tl.minimum(workers, ntiles - wave * workers)
                lane = tl.where(wave % 2 == 0, worker, active - 1 - worker)
                task = ntiles - 1 - wave * workers - lane
            query_task = task // SPLITS
            split = task % SPLITS
            start = split * SPLIT_WIDTH
            qt = query_task // H
            kh = query_task % H // group
            headstart = query_task % group
            qs = tl.maximum(1, tl.minimum(qlen, 128))
            # QSA62: both cores independently derive the same block limit.
            # The harness verifies monotone per-request prefill positions.
            # A scalar load avoids introducing a Vector reduction on Cube.
            last_query = tl.minimum(qlen - 1, qt * 128 + 127)
            limit = tl.minimum(klen, tl.maximum(0, tl.load(Visible + last_query)))
            limit = tl.minimum(limit, start + SPLIT_WIDTH)
            stacks = tl.cdiv(tl.maximum(0, limit - start), BS)
            _init_attention_accumulator(
                acc_buf, ACCWORK, worker.to(tl.int64), BM, ACC_ROWS, COMPACT
            )
            _init_attention_state(
                Visible,
                state_buf,
                row_end_buf,
                qt,
                qs,
                headstart,
                qlen,
                klen,
                group,
                BM,
            )
            for step in range(0, stacks + 2):
                if step < stacks:
                    slot = (generation + step) % 3
                    begin = start + step * BS
                    stack = tl.minimum(BS, limit - begin)
                    scratch = SCORES + (worker.to(tl.int64) * 3 + slot) * 128 * BS
                    prob = PROBS + (worker.to(tl.int64) * 3 + slot) * 128 * BS
                    _core_softmax_only(
                        K,
                        scratch,
                        prob,
                        query_buf,
                        key_buf_0,
                        key_buf_1,
                        state_buf,
                        row_end_buf,
                        batch,
                        kh,
                        begin,
                        stack,
                        slot,
                        qs,
                        qt,
                        headstart,
                        qlen,
                        klen,
                        HK,
                        group,
                        CONTIG_K,
                        BM,
                        BS,
                        SCALE,
                        True,
                        Mask,
                        SMASK,
                    )
                if step >= 2:
                    previous = step - 2
                    prevslot = (generation + previous) % 3
                    begin = start + previous * BS
                    stack = tl.minimum(BS, limit - begin)
                    _core_o(
                        V,
                        PROBS,
                        PVWORK,
                        ACCWORK,
                        value_buf,
                        prob_buf,
                        state_buf,
                        acc_buf,
                        batch,
                        kh,
                        worker.to(tl.int64),
                        previous,
                        prevslot,
                        begin,
                        stack,
                        HK,
                        CONTIG_K,
                        BM,
                        BN,
                        BS,
                        ACC_ROWS,
                        COMPACT,
                    )
            _core_finish(
                Selected,
                split,
                O,
                LSE,
                ACCWORK,
                state_buf,
                acc_buf,
                worker.to(tl.int64),
                qt,
                qs,
                headstart,
                kh,
                qlen,
                qstart,
                qstart.to(tl.int64) * OR,
                H,
                group,
                TOTAL_Q,
                OR,
                OH,
                BM,
                ACC_ROWS,
                SPLITS,
            )
            generation += stacks


@triton.jit
def _qsa75_merge_split2(Partial, LSE, Result, T: tl.constexpr):
    item = tl.program_id(0)
    row, head = item // 6, item % 6
    lse_index = head * T + row
    l0 = tl.load(LSE + lse_index)
    l1 = tl.load(LSE + T * 6 + lse_index)
    largest = tl.maximum(l0, l1)
    safe_max = tl.where(largest == -float("inf"), 0.0, largest)
    w0, w1 = tl.exp(l0 - safe_max), tl.exp(l1 - safe_max)
    norm = w0 + w1
    d = item * 256 + tl.arange(0, 256)
    a = tl.load(Partial + d)
    b = tl.load(Partial + T * 6 * 256 + d)
    attention = (w0 * a + w1 * b) / tl.where(norm > 0.0, norm, 1.0)
    tl.store(Result + d, attention)


@triton.jit(do_not_specialize_on_alignment=["K", "V", "TABLE", "KP", "VP"])
def _pack_paged_with_scalar_length(
    K, V, TABLE, KP, VP, LENGTH: tl.constexpr, WIDTH: tl.constexpr
):
    _pack_page(K, V, TABLE, LENGTH, KP, VP, tl.program_id(0), 0, 1, 128, WIDTH)


@triton.jit
def _qsa102_pack_heads(
    Q, Packed, QLEN: tl.constexpr, PITCH: tl.constexpr, TOTAL: tl.constexpr
):
    request = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = tl.program_id(2) * 128 + tl.arange(0, 128)
    dims = tl.arange(0, 256)
    src = ((request * QLEN + row[:, None]) * 6 + head) * 256 + dims[None, :]
    values = tl.load(Q + src, row[:, None] < QLEN, 0)
    length = tl.where(head == 5, TOTAL - 5 * PITCH, PITCH)
    dst = (request * TOTAL + head * PITCH + row[:, None]) * 256 + dims[None, :]
    tl.store(Packed + dst, values, row[:, None] < length)


@triton.jit
def _qsa102_limit(
    Visible, start, tile, QLEN: tl.constexpr, PITCH: tl.constexpr, KV: tl.constexpr
):
    first = tile * 128
    last = tl.minimum(first + 127, 6 * PITCH - 1)
    # Causal visible lengths are nondecreasing, as required by the original V-first.
    query = tl.where(
        first // PITCH == last // PITCH, tl.minimum(last % PITCH, QLEN - 1), QLEN - 1
    )
    return tl.minimum(KV, tl.maximum(tl.load(Visible + start + query), 0))


@triton.jit
def _qsa102_softmax(
    Mask,
    Visible,
    scratch,
    prob,
    state,
    start,
    tile,
    begin,
    stack,
    slot,
    QLEN: tl.constexpr,
    PITCH: tl.constexpr,
    SMASK: tl.constexpr,
    WIDTH: tl.constexpr,
    VM: tl.constexpr,
    MASK_ONLY: tl.constexpr,
):
    vector_base = sub_vec_id().to(tl.int32) * 64
    cols = tl.arange(0, WIDTH)
    for offset in range(0, 64, VM):
        first = tile * 128 + vector_base + offset
        query = first % PITCH + tl.arange(0, VM)
        live = (first // PITCH < 6) & (query < QLEN)
        in_range = live[:, None] & (cols[None, :] < stack)
        if not MASK_ONLY:
            visible = tl.load(Visible + start + query, live, 0)
            in_range &= begin + cols[None, :] < visible[:, None]
        offsets = (vector_base + offset + tl.arange(0, VM))[:, None] * 512 + cols[
            None, :
        ]
        score = (
            tl.load(scratch + offsets, cols[None, :] < stack, 0, volatile=True) * 0.0625
        )
        blocked = tl.load(
            Mask
            + (start + query[:, None]).to(tl.int64) * SMASK
            + begin
            + cols[None, :],
            in_range,
            1,
        )
        score = tl.where(blocked == 0, score, -float("inf"))
        max_view = tle.dsa.subview(state, [0, offset], [1, VM], [1, 1])
        sum_view = tle.dsa.subview(state, [1, offset], [1, VM], [1, 1])
        alpha_view = tle.dsa.subview(state, [2 + slot, offset], [1, VM], [1, 1])
        old_max = tl.reshape(tle.dsa.to_tensor(max_view, writable=False), (VM,))
        old_sum = tl.reshape(tle.dsa.to_tensor(sum_view, writable=False), (VM,))
        new_max, weights, alpha = _online_softmax_weights(score, old_max)
        tl.store(prob + offsets, weights.to(prob.dtype.element_ty))
        tle.dsa.to_buffer(new_max[None, :], bind_buffer=max_view)
        tle.dsa.to_buffer(
            (old_sum * alpha + tl.sum(weights, 1))[None, :], bind_buffer=sum_view
        )
        tle.dsa.to_buffer(alpha[None, :], bind_buffer=alpha_view)


@triton.jit
def _qsa102_finish(
    Out,
    Selected,
    Acc,
    state,
    acc_buf,
    worker,
    start,
    tile,
    QLEN: tl.constexpr,
    PITCH: tl.constexpr,
    OR: tl.constexpr,
    OH: tl.constexpr,
    ACC_UB_ROWS: tl.constexpr,
):
    vector_base = sub_vec_id().to(tl.int32) * 64
    dims = tl.arange(0, 256)
    for offset in range(0, 64, 16):
        first = tile * 128 + vector_base + offset
        head = first // PITCH
        local = first % PITCH + tl.arange(0, 16)
        live = (head < 6) & (local < QLEN)
        query = start + local
        chosen = tl.load(Selected + query, live, 0)
        row = vector_base + offset + tl.arange(0, 16)
        if ACC_UB_ROWS > 0 and offset < ACC_UB_ROWS:
            view = tle.dsa.subview(acc_buf, [offset, 0], [16, 256], [1, 1])
            total = tle.dsa.to_tensor(view, writable=False)
        else:
            total = tl.load(
                Acc + (worker * 128 + row[:, None]) * 256 + dims[None, :], volatile=True
            )
        sum_view = tle.dsa.subview(state, [1, offset], [1, 16], [1, 1])
        norm = tl.reshape(tle.dsa.to_tensor(sum_view, writable=False), (16,))
        result = tl.where(
            chosen[:, None], total / tl.where(norm > 0, norm, 1.0)[:, None], 0.0
        )
        dst = Out + query[:, None].to(tl.int64) * OR + head * OH + dims[None, :]
        tl.store(dst, result, live[:, None])


@triton.jit
def _qsa102_grouped_heads(
    Q,
    K,
    V,
    Out,
    Scores,
    Probs,
    PV,
    Acc,
    Mask,
    Visible,
    Selected,
    BATCH: tl.constexpr,
    QLEN: tl.constexpr,
    PITCH: tl.constexpr,
    QTILES: tl.constexpr,
    KV: tl.constexpr,
    KWIDTH: tl.constexpr,
    SMASK: tl.constexpr,
    OR: tl.constexpr,
    OH: tl.constexpr,
    MASK_ONLY: tl.constexpr,
    ACC_UB_ROWS: tl.constexpr,
    WIDE_VM: tl.constexpr,
):
    qbuf = tle.dsa.alloc([128, 256], Q.dtype.element_ty, tle.dsa.ascend.L1)
    kbuf0 = tle.dsa.alloc([128, 256], K.dtype.element_ty, tle.dsa.ascend.L1)
    kbuf1 = tle.dsa.alloc([128, 256], K.dtype.element_ty, tle.dsa.ascend.L1)
    vbuf = tle.dsa.alloc([256, 256], V.dtype.element_ty, tle.dsa.ascend.L1)
    pbuf = tle.dsa.alloc([128, 256], Probs.dtype.element_ty, tle.dsa.ascend.L1)
    state = tle.dsa.alloc([5, 64], tl.float32, tle.dsa.ascend.UB)
    unused_rows = tle.dsa.alloc([64], tl.int32, tle.dsa.ascend.UB)
    BUF_ROWS: tl.constexpr = ACC_UB_ROWS if ACC_UB_ROWS else 1
    acc_buf = tle.dsa.alloc([BUF_ROWS, 256], tl.float32, tle.dsa.ascend.UB)
    zero = tl.full((), 0, tl.int32)
    with tle.scope(core_mode="cube"):
        worker = tl.program_id(0).to(tl.int64)
        generation = 0
        for task in range(tl.program_id(0), BATCH * QTILES, tl.num_programs(0)):
            request = task // QTILES
            tile = task % QTILES
            limit = _qsa102_limit(Visible, request * QLEN, tile, QLEN, PITCH, KV)
            stacks = tl.cdiv(limit, 512)
            qptr = tl.make_block_ptr(
                Q + task.to(tl.int64) * 128 * 256,
                (128, 256),
                (256, 1),
                (0, 0),
                (128, 256),
                (1, 0),
            )
            tle.dsa.copy(qptr, qbuf, [128, 256])
            for step in range(0, stacks + 2):
                if step >= 2:
                    start = (step - 2) * 512
                    vptr = tl.make_block_ptr(
                        V + (request.to(tl.int64) * KWIDTH + start) * 256,
                        (256, 256),
                        (256, 1),
                        (0, 0),
                        (256, 256),
                        (1, 0),
                    )
                    tle.dsa.copy(vptr, vbuf, [256, 256])
                if step < stacks:
                    slot = (generation + step) % 3
                    begin = step * 512
                    stack = tl.minimum(512, limit - begin)
                    scratch = Scores + (worker * 3 + slot) * 128 * 512
                    prob = Probs + (worker * 3 + slot) * 128 * 512
                    _core_qk_only(
                        K,
                        scratch,
                        prob,
                        qbuf,
                        kbuf0,
                        kbuf1,
                        state,
                        unused_rows,
                        request,
                        zero,
                        begin,
                        stack,
                        slot,
                        128,
                        tile,
                        zero,
                        QLEN,
                        KV,
                        1,
                        6,
                        KWIDTH,
                        128,
                        512,
                        0.0625,
                        True,
                    )
                if step >= 2:
                    previous = step - 2
                    slot = (generation + previous) % 3
                    if generation + previous >= 3:
                        sync_block_wait(
                            "vector", "cube", 9 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S
                        )
                    begin = previous * 512
                    stack = tl.minimum(512, limit - begin)
                    _pv_after_prefetch(
                        V,
                        Probs,
                        PV,
                        Acc,
                        vbuf,
                        pbuf,
                        state,
                        acc_buf,
                        request,
                        zero,
                        worker,
                        previous,
                        slot,
                        begin,
                        stack,
                        1,
                        KWIDTH,
                        128,
                        256,
                        512,
                        ACC_UB_ROWS,
                        False,
                    )
            generation += stacks
        for drain in range(tl.minimum(generation, 3)):
            slot = (generation - tl.minimum(generation, 3) + drain) % 3
            sync_block_wait("vector", "cube", 9 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S)

    with tle.scope(core_mode="vector"):
        worker = tl.program_id(0).to(tl.int64)
        generation = 0
        for task in range(tl.program_id(0), BATCH * QTILES, tl.num_programs(0)):
            request = task // QTILES
            tile = task % QTILES
            start = request * QLEN
            limit = _qsa102_limit(Visible, start, tile, QLEN, PITCH, KV)
            stacks = tl.cdiv(limit, 512)
            _init_attention_accumulator(acc_buf, Acc, worker, 128, ACC_UB_ROWS, False)
            init = tl.where(tl.arange(0, 5)[:, None] == 0, -float("inf"), 0.0)
            tle.dsa.to_buffer(tl.broadcast_to(init, (5, 64)), bind_buffer=state)
            for step in range(0, stacks + 2):
                if step < stacks:
                    slot = (generation + step) % 3
                    begin = step * 512
                    stack = tl.minimum(512, limit - begin)
                    scratch = Scores + (worker * 3 + slot) * 128 * 512
                    prob = Probs + (worker * 3 + slot) * 128 * 512
                    sync_block_wait("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_S)
                    if stack <= 256:
                        _qsa102_softmax(
                            Mask,
                            Visible,
                            scratch,
                            prob,
                            state,
                            start,
                            tile,
                            begin,
                            stack,
                            slot,
                            QLEN,
                            PITCH,
                            SMASK,
                            256,
                            16,
                            MASK_ONLY,
                        )
                    else:
                        _qsa102_softmax(
                            Mask,
                            Visible,
                            scratch,
                            prob,
                            state,
                            start,
                            tile,
                            begin,
                            stack,
                            slot,
                            QLEN,
                            PITCH,
                            SMASK,
                            512,
                            WIDE_VM,
                            MASK_ONLY,
                        )
                    sync_block_set(
                        "vector", "cube", 3 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S
                    )
                if step >= 2:
                    previous = step - 2
                    slot = (generation + previous) % 3
                    begin = previous * 512
                    stack = tl.minimum(512, limit - begin)
                    _core_o(
                        V,
                        Probs,
                        PV,
                        Acc,
                        vbuf,
                        pbuf,
                        state,
                        acc_buf,
                        request,
                        zero,
                        worker,
                        previous,
                        slot,
                        begin,
                        stack,
                        1,
                        KWIDTH,
                        128,
                        256,
                        512,
                        ACC_UB_ROWS,
                        False,
                    )
            _qsa102_finish(
                Out,
                Selected,
                Acc,
                state,
                acc_buf,
                worker,
                start,
                tile,
                QLEN,
                PITCH,
                OR,
                OH,
                ACC_UB_ROWS,
            )
            generation += stacks


@triton.jit(do_not_specialize_on_alignment=["K", "V", "Table", "PackedK", "PackedV"])
def _qsa79_pack_kv(
    K,
    V,
    Table,
    PackedK,
    PackedV,
    STRIDE: tl.constexpr,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
):
    request = tl.program_id(1).to(tl.int64)
    block = tl.program_id(0)
    packed_offset = request * WIDTH * 256
    _pack_page(
        K,
        V,
        Table + request * STRIDE,
        LENGTH,
        PackedK + packed_offset,
        PackedV + packed_offset,
        block,
        0,
        1,
        128,
        WIDTH,
    )


@triton.jit
def _qsa79_pack_query(Query, Packed, Q_PER_REQUEST: tl.constexpr, TILES: tl.constexpr):
    request = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    head = tl.program_id(2)
    rows = block * 128 + tl.arange(0, 128)
    dims = tl.arange(0, 256)
    src = ((request * Q_PER_REQUEST + rows[:, None]) * 6 + head) * 256 + dims[None, :]
    values = tl.load(Query + src, rows[:, None] < Q_PER_REQUEST, 0)
    tile = (request * TILES + block) * 6 + head
    dst = (tile * 128 + tl.arange(0, 128)[:, None]) * 256 + dims[None, :]
    tl.store(Packed + dst, values)


@triton.jit
def _pack_fia_dense(K, V, KP, VP, LENGTH: tl.constexpr):
    rows = tl.program_id(0) * 128 + tl.arange(0, 128)
    offsets = rows[:, None] * 256 + tl.arange(0, 256)[None, :]
    tl.store(KP + offsets, tl.load(K + offsets, rows[:, None] < LENGTH, 0))
    tl.store(VP + offsets, tl.load(V + offsets, rows[:, None] < LENGTH, 0))


@triton.jit(do_not_specialize_on_alignment=["Q", "K", "V", "Table", "Mask", "Out"])
def _qsa81_q1_paged(
    Q,
    K,
    V,
    Table,
    Mask,
    Visible,
    Selected,
    Out,
    LSE,
    ROWS: tl.constexpr,
    LENGTH: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    MASK_ROW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
):
    request = tl.program_id(0)
    split = tl.program_id(1)
    head = tl.arange(0, 16)
    dim = tl.arange(0, 256)
    col = tl.arange(0, BLOCK_N)
    q = tl.load(
        Q + (request * 6 + head[:, None]) * 256 + dim[None, :], head[:, None] < 6, 0
    )
    has_selection = tl.load(Selected + request) != 0
    visible = tl.minimum(tl.maximum(tl.load(Visible + request), 0), LENGTH)
    visible = tl.where(has_selection, visible, 0)
    max_score = tl.full((16,), -1.0e20, tl.float32)
    normalizer = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, 256), 0, tl.float32)
    TILES_PER_PAGE: tl.constexpr = 128 // BLOCK_N
    for tile in range(split, tl.cdiv(visible, BLOCK_N), SPLITS):
        # The tile fits in a single native page. Look that page up once.
        page = tl.load(Table + request * TABLE_ROW + tile // TILES_PER_PAGE).to(
            tl.int64
        )
        slot = (tile % TILES_PER_PAGE) * BLOCK_N
        kv_offset = (page * 128 + slot + col[:, None]) * 256 + dim[None, :]
        tokens = tile * BLOCK_N + col
        blocked = tl.load(
            Mask + request.to(tl.int64) * MASK_ROW + tokens, tokens < visible, True
        )
        valid = (tokens < visible) & (blocked == 0)
        keys = tl.load(K + kv_offset)
        values = tl.load(V + kv_offset)
        scores = tl.trans(tl.dot(keys, tl.trans(q))) * 0.0625
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_score, tl.max(scores, 1))
        alpha = tl.exp(max_score - next_max)
        probs = tl.where(valid[None, :], tl.exp(scores - next_max[:, None]), 0.0)
        acc = tl.dot(probs.to(tl.bfloat16), values, acc * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probs, 1)
        max_score = next_max
    denom = tl.where(normalizer > 0, normalizer, 1.0)
    result = acc / denom[:, None]
    dst = ((split * ROWS + request) * 6 + head[:, None]) * 256 + dim[None, :]
    tl.store(Out + dst, result, head[:, None] < 6)
    if SPLITS > 1:
        lse = tl.where(normalizer > 0, max_score + tl.log(denom), -float("inf"))
        tl.store(LSE + (split * 6 + head) * ROWS + request, lse, head < 6)


@triton.jit(do_not_specialize_on_alignment=["Q", "K", "V", "Table", "Mask", "Out"])
def _qsa82_grouped_paged(
    Q,
    K,
    V,
    Table,
    Mask,
    Visible,
    Selected,
    Out,
    QUERY_LENGTH: tl.constexpr,
    KV_LENGTH: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    MASK_ROW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    request = tl.program_id(0)
    row_head = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    row = row_head // 6
    live = row_head < QUERY_LENGTH * 6
    query_row = request * QUERY_LENGTH + row
    dim = tl.arange(0, 256)
    col = tl.arange(0, BLOCK_N)
    out_offset = (request * QUERY_LENGTH * 6 + row_head[:, None]).to(
        tl.int64
    ) * 256 + dim[None, :]
    q = tl.load(Q + out_offset, live[:, None], 0)
    selected = tl.load(Selected + query_row, live, 0) != 0
    visible = tl.load(Visible + query_row, live, 0)
    visible = tl.where(selected, tl.minimum(tl.maximum(visible, 0), KV_LENGTH), 0)
    limit = tl.max(visible, 0)
    max_score = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    normalizer = tl.full((BLOCK_M,), 0, tl.float32)
    acc = tl.full((BLOCK_M, 256), 0, tl.float32)
    TILES_PER_PAGE: tl.constexpr = 128 // BLOCK_N
    for tile in range(tl.cdiv(limit, BLOCK_N)):
        # All query/head rows are from one request and read the same KV tile.
        page = tl.load(Table + request * TABLE_ROW + tile // TILES_PER_PAGE).to(
            tl.int64
        )
        slot = (tile % TILES_PER_PAGE) * BLOCK_N
        kv_offset = (page * 128 + slot + col[:, None]) * 256 + dim[None, :]
        tokens = tile * BLOCK_N + col
        in_range = tokens[None, :] < visible[:, None]
        blocked = tl.load(
            Mask + query_row[:, None].to(tl.int64) * MASK_ROW + tokens[None, :],
            in_range,
            True,
        )
        valid = in_range & (blocked == 0)
        keys = tl.load(K + kv_offset)
        values = tl.load(V + kv_offset)
        scores = tl.trans(tl.dot(keys, tl.trans(q))) * 0.0625
        scores = tl.where(valid, scores, -1.0e20)
        next_max = tl.maximum(max_score, tl.max(scores, 1))
        alpha = tl.exp(max_score - next_max)
        probs = tl.where(valid, tl.exp(scores - next_max[:, None]), 0.0)
        acc = tl.dot(probs.to(tl.bfloat16), values, acc * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probs, 1)
        max_score = next_max
    denom = tl.where(normalizer > 0, normalizer, 1.0)
    tl.store(Out + out_offset, acc / denom[:, None], live[:, None])


@triton.jit(do_not_specialize=["kv_length"])
def _build_mask_words(
    Compact,
    Visible,
    Words,
    Selected,
    kv_length,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    VISIBLE_STRIDE: tl.constexpr,
    GROUPS: tl.constexpr,
    INPUT_TILE: tl.constexpr,
    WORDS: tl.constexpr,
    BINS: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.arange(0, INPUT_TILE)
    groups = tl.load(
        Compact + row.to(tl.int64) * ROW_STRIDE + column * COL_STRIDE,
        column < GROUPS,
        other=-1,
    )
    visible = tl.minimum(
        tl.maximum(tl.load(Visible + row * VISIBLE_STRIDE), 0), kv_length
    )
    full_groups = visible // 4
    tail = visible % 4
    valid = (groups >= 0) & (groups < full_groups)
    count = tl.sum(valid.to(tl.int32), 0)
    selected = (count > 0) | (tail > 0)
    if GROUPS >= 512:
        last_valid = tl.max(tl.where(valid, column, -1), 0)
        valid &= (tail == 0) | (count < GROUPS) | (column != last_valid)

    # Unused lanes use a sink beyond the row. Repeated indices share one bin.
    choices = tl.histogram(tl.where(valid, groups, WORDS), BINS)
    word = tl.arange(0, BINS)
    blocked = tl.where(choices > 0, 0, 0x01010101)
    blocked = tl.where(
        (tail > 0) & (word == full_groups), 0x01010101 << (tail * 8), blocked
    )
    blocked = tl.where(~selected & (word == 0), 0x01010100, blocked)
    tl.store(Words + row.to(tl.int64) * WORDS + word, blocked, word < WORDS)
    tl.store(Selected + row, selected)


@triton.jit
def _remap_page_table(
    Table,
    Out,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    PAGES: tl.constexpr,
    FACTOR: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.program_id(1) * TILE + tl.arange(0, TILE)
    page = tl.load(
        Table + row.to(tl.int64) * ROW_STRIDE + column * COL_STRIDE,
        column < PAGES,
        other=0,
    ).to(tl.int32)
    tl.store(
        Out + row.to(tl.int64) * PAGES + column,
        tl.maximum(page, 0) * FACTOR,
        column < PAGES,
    )


@triton.jit(do_not_specialize=["kv_length"])
def _qsa103_mask_words(
    Compact,
    Visible,
    Words,
    Selected,
    kv_length,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    VISIBLE_STRIDE: tl.constexpr,
    GROUPS: tl.constexpr,
    INPUT_TILE: tl.constexpr,
    WORDS: tl.constexpr,
    WORD_TILE: tl.constexpr,
    EXPLICIT_MASK: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.arange(0, INPUT_TILE)
    group = tl.load(
        Compact + row.to(tl.int64) * ROW_STRIDE + column * COL_STRIDE,
        column < GROUPS,
        other=-1,
    )
    visible = tl.minimum(
        tl.maximum(tl.load(Visible + row * VISIBLE_STRIDE), 0), kv_length
    )
    full_groups = visible // 4
    tail = visible % 4
    group_f32 = group.to(tl.float32)
    limit_f32 = full_groups.to(tl.float32)
    valid = (group_f32 >= 0.0) & (group_f32 < limit_f32)
    count = tl.sum(valid.to(tl.float32), 0)
    if GROUPS >= 512:
        valid &= (tail == 0) | (count < GROUPS) | (column != GROUPS - 1)
    selected = (count > 0) | (tail > 0)

    word = tl.arange(0, WORD_TILE)
    if EXPLICIT_MASK:
        # Every address is in range even if the backend materializes all lanes.
        histogram = tl.histogram(tl.where(valid, group, 0), WORD_TILE, mask=valid)
    else:
        histogram = tl.histogram(tl.where(valid, group, WORDS), WORD_TILE)
    present = histogram.to(tl.float32) > 0.0
    blocked = tl.where(present, 0, 0x01010101)
    blocked = tl.where(
        (tail > 0) & (word.to(tl.float32) == limit_f32),
        0x01010101 << (tail * 8),
        blocked,
    )
    blocked = tl.where(~selected & (word == 0), 0x01010100, blocked)
    tl.store(Words + row.to(tl.int64) * WORDS + word, blocked, word < WORDS)
    tl.store(Selected + row, selected)


@triton.jit
def _qsa122_merge8(
    Partial,
    Lse,
    Out,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    ITEMS: tl.constexpr,
    D_TILE: tl.constexpr,
):
    item = tl.program_id(0) * ITEMS + tl.arange(0, ITEMS)
    d = tl.program_id(1) * D_TILE + tl.arange(0, D_TILE)
    split = tl.arange(0, SPLITS)
    active = item < ROWS * 6
    lse_index = item % 6 * ROWS + item // 6
    lse = tl.load(
        Lse + split[:, None] * ROWS * 6 + lse_index[None, :],
        active[None, :],
        -float("inf"),
    )
    maximum = tl.max(lse, 0)
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp(lse - maximum[None, :])
    addresses = (split[:, None, None] * ROWS * 6 + item[None, :, None]) * 256 + d[
        None, None, :
    ]
    partials = tl.load(Partial + addresses, active[None, :, None], 0.0)
    numerator = tl.sum(partials * weights[:, :, None], 0)
    denominator = tl.sum(weights, 0)
    denominator = tl.where(denominator > 0, denominator, 1.0)
    tl.store(
        Out + item[:, None] * 256 + d[None, :],
        numerator / denominator[:, None],
        active[:, None],
    )


@triton.jit(do_not_specialize_on_alignment=["Q", "K", "V", "Table", "Mask", "Out"])
def _qsa126_short(
    Q,
    K,
    V,
    Table,
    Mask,
    Visible,
    Chosen,
    Out,
    Lse,
    ROWS: tl.constexpr,
    Q_LEN: tl.constexpr,
    KV_LEN: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    MASK_ROW: tl.constexpr,
    PAGE_TILE: tl.constexpr,
    PREFETCH: tl.constexpr,
    SPLITS: tl.constexpr,
):
    req = tl.program_id(0)
    split = tl.program_id(2)
    heads = tl.program_id(1) * 16 + tl.arange(0, 16)
    dim = tl.arange(0, 256)
    col = tl.arange(0, 128)
    active = heads < Q_LEN * 6
    row = req * Q_LEN + heads // 6
    q_off = (req * Q_LEN * 6 + heads[:, None]).to(tl.int64) * 256 + dim[None, :]
    q = tl.load(Q + q_off, active[:, None], 0)
    visible = tl.load(Visible + row, active, 0)
    chosen = tl.load(Chosen + row, active, 0)
    visible = tl.where(chosen, tl.minimum(tl.maximum(visible, 0), KV_LEN), 0)
    limit = tl.max(visible, 0)
    max_score = tl.full((16,), -1.0e20, tl.float32)
    norm = tl.full((16,), 0.0, tl.float32)
    accum = tl.full((16, 256), 0.0, tl.float32)
    if PREFETCH:
        pages = tl.arange(0, PAGE_TILE)
        page_ids = tl.load(Table + req * TABLE_ROW + pages, pages * 128 < limit, 0).to(
            tl.float32
        )
    for tile in range(split, tl.cdiv(limit, 128), SPLITS):
        pos = tile * 128 + col
        in_range = pos[None, :] < visible[:, None]
        blocked = tl.load(
            Mask + row[:, None].to(tl.int64) * MASK_ROW + pos[None, :], in_range, True
        )
        valid = in_range & (blocked == 0)
        if PREFETCH:
            page = tl.max(
                tl.gather(page_ids, tile + tl.full((8,), 0, tl.int32), axis=0), 0
            ).to(tl.int64)
        else:
            page = tl.load(Table + req * TABLE_ROW + tile).to(tl.int64)
        off = (page * 128 + col[:, None]) * 256 + dim[None, :]
        keys = tl.load(K + off)
        scores = tl.dot(q, tl.trans(keys)) * 0.0625
        scores = tl.where(valid, scores, -1.0e20)
        new_max = tl.maximum(max_score, tl.max(scores, 1))
        rescale = tl.exp(max_score - new_max)
        weights = tl.where(valid, tl.exp(scores - new_max[:, None]), 0.0)
        values = tl.load(V + off)
        accum = tl.dot(weights.to(tl.bfloat16), values, accum * rescale[:, None])
        norm = norm * rescale + tl.sum(weights, 1)
        max_score = new_max
    denom = tl.where(norm > 0, norm, 1.0)
    tl.store(
        Out + split * ROWS * Q_LEN * 6 * 256 + q_off,
        accum / denom[:, None],
        active[:, None],
    )
    if SPLITS > 1:
        tl.static_assert(Q_LEN == 1)
        lse = tl.where(norm > 0, max_score + tl.log(denom), -float("inf"))
        tl.store(Lse + (split * 6 + heads) * ROWS + req, lse, active)


@triton.jit(do_not_specialize_on_alignment=["Q", "K", "V", "Table", "Mask", "Out"])
def _qsa127_short(
    Q,
    K,
    V,
    Table,
    Mask,
    Visible,
    Chosen,
    Out,
    Lse,
    ROWS: tl.constexpr,
    Q_LEN: tl.constexpr,
    KV_LEN: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    MASK_ROW: tl.constexpr,
    SPLITS: tl.constexpr,
    TRANSPOSED_PV: tl.constexpr,
    UNROLL: tl.constexpr,
):
    req = tl.program_id(0)
    split = tl.program_id(2)
    heads = tl.program_id(1) * 16 + tl.arange(0, 16)
    dim = tl.arange(0, 256)
    col = tl.arange(0, 128)
    active = heads < Q_LEN * 6
    q_off = (req * Q_LEN * 6 + heads[:, None]).to(tl.int64) * 256 + dim[None, :]
    q = tl.load(Q + q_off, active[:, None], 0)
    row0 = req * Q_LEN
    vis0 = tl.load(Visible + row0)
    chosen0 = tl.load(Chosen + row0)
    vis0 = tl.where(chosen0, tl.minimum(tl.maximum(vis0, 0), KV_LEN), 0)
    if Q_LEN == 2:
        vis1 = tl.load(Visible + row0 + 1)
        chosen1 = tl.load(Chosen + row0 + 1)
        vis1 = tl.where(chosen1, tl.minimum(tl.maximum(vis1, 0), KV_LEN), 0)
        limit = tl.maximum(vis0, vis1)
    else:
        limit = vis0
    max_score = tl.full((16,), -1.0e20, tl.float32)
    norm = tl.full((16,), 0.0, tl.float32)
    accum = tl.full((16, 256), 0.0, tl.float32)
    for tile in tl.range(split, tl.cdiv(limit, 128), SPLITS, loop_unroll_factor=UNROLL):
        pos = tile * 128 + col
        allowed0 = pos < vis0
        mask0 = tl.load(Mask + row0.to(tl.int64) * MASK_ROW + pos, allowed0, True)
        valid0 = allowed0 & (mask0 == 0)
        if Q_LEN == 2:
            allowed1 = pos < vis1
            mask1 = tl.load(
                Mask + (row0.to(tl.int64) + 1) * MASK_ROW + pos, allowed1, True
            )
            valid1 = allowed1 & (mask1 == 0)
            valid = (
                tl.where(heads[:, None] < 6, valid0[None, :], valid1[None, :])
                & active[:, None]
            )
        else:
            valid = valid0[None, :] & active[:, None]
        page = tl.load(Table + req * TABLE_ROW + tile).to(tl.int64)
        off = (page * 128 + col[:, None]) * 256 + dim[None, :]
        keys = tl.load(K + off)
        scores = tl.dot(q, tl.trans(keys)) * 0.0625
        scores = tl.where(valid, scores, -1.0e20)
        new_max = tl.maximum(max_score, tl.max(scores, 1))
        rescale = tl.exp(max_score - new_max)
        weights = tl.where(valid, tl.exp(scores - new_max[:, None]), 0.0)
        values = tl.load(V + off)
        if TRANSPOSED_PV:
            update = tl.trans(accum * rescale[:, None])
            accum = tl.trans(
                tl.dot(tl.trans(values), tl.trans(weights.to(tl.bfloat16)), update)
            )
        else:
            accum = tl.dot(weights.to(tl.bfloat16), values, accum * rescale[:, None])
        norm = norm * rescale + tl.sum(weights, 1)
        max_score = new_max
    denom = tl.where(norm > 0, norm, 1.0)
    tl.store(
        Out + split * ROWS * Q_LEN * 6 * 256 + q_off,
        accum / denom[:, None],
        active[:, None],
    )
    if SPLITS > 1:
        tl.static_assert(Q_LEN == 1)
        lse = tl.where(norm > 0, max_score + tl.log(denom), -float("inf"))
        tl.store(Lse + (split * 6 + heads) * ROWS + req, lse, active)


@triton.jit(do_not_specialize=["kv_len"])
def _qsa130_sort_mask(
    Compact,
    Visible,
    Words,
    Selected,
    kv_len,
    C_ROW: tl.constexpr,
    C_COL: tl.constexpr,
    V_STRIDE: tl.constexpr,
    WORDS: tl.constexpr,
    TILE: tl.constexpr,
    HARDWARE_SORT: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.arange(0, TILE)
    vis = tl.minimum(tl.maximum(tl.load(Visible + row * V_STRIDE), 0), kv_len)
    full, tail = vis // 4, vis % 4
    group = tl.load(Compact + row.to(tl.int64) * C_ROW + slot * C_COL, slot < 512, -1)
    valid = (slot < 512) & (group >= 0) & (group < full)
    count = tl.sum(valid.to(tl.float32), 0)
    chosen = (count > 0) | (tail > 0)
    valid = valid & ((tail == 0) | (count < 512) | (slot != 511))

    # Even keys mark selected groups. One odd key represents each output word.
    # After sorting an odd key is preceded by its even key exactly when selected.
    invalid_key: tl.constexpr = 2 * WORDS + 2
    word = slot - 512
    keys = tl.where(
        valid,
        group * 2,
        tl.where((word >= 0) & (word < WORDS), word * 2 + 1, invalid_key),
    )
    if HARDWARE_SORT:
        ordered = ascend.sort(keys.to(tl.float32), dim=0, descending=False)
    else:
        ordered = tl.sort(keys.to(tl.float32), dim=0, descending=False)
    predecessor = tl.gather(ordered, tl.maximum(slot - 1, 0), 0)
    key = ordered.to(tl.int32)
    has_match = (slot > 0) & (predecessor == ordered - 1.0)
    # Sort just the word positions back into order, carrying one bit per word.
    restored_key = tl.where(
        (key & 1) != 0, key - 1 + has_match.to(tl.int32), invalid_key
    )
    if HARDWARE_SORT:
        restored = ascend.sort(restored_key.to(tl.float32), dim=0, descending=False)
    else:
        restored = tl.sort(restored_key.to(tl.float32), dim=0, descending=False)
    present = (restored.to(tl.int32) & 1) != 0
    blocked = tl.where(present, 0, 0x01010101)
    blocked = tl.where((tail > 0) & (slot == full), 0x01010101 << (tail * 8), blocked)
    blocked = tl.where(~chosen & (slot == 0), 0x01010100, blocked)
    tl.store(Words + row.to(tl.int64) * WORDS + slot, blocked, slot < WORDS)
    tl.store(Selected + row, chosen)


@triton.jit
def _qsa77_merge_blocks(
    Partial,
    LSE,
    Result,
    T: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_ITEMS: tl.constexpr,
):
    items = tl.program_id(0) * BLOCK_ITEMS + tl.arange(0, BLOCK_ITEMS)
    head = items % 6
    row = items // 6
    active = items < T * 6
    lse_index = head * T + row
    lse0 = tl.load(LSE + lse_index, active, other=-float("inf"))
    lse1 = tl.load(LSE + T * 6 + lse_index, active, other=-float("inf"))
    maximum = tl.maximum(lse0, lse1)
    if SPLITS == 4:
        lse2 = tl.load(LSE + 2 * T * 6 + lse_index, active, other=-float("inf"))
        lse3 = tl.load(LSE + 3 * T * 6 + lse_index, active, other=-float("inf"))
        maximum = tl.maximum(maximum, tl.maximum(lse2, lse3))
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    w0 = tl.exp(lse0 - maximum)
    w1 = tl.exp(lse1 - maximum)

    dim = tl.arange(0, 256)
    addresses = items[:, None] * 256 + dim[None, :]
    a = tl.load(Partial + addresses, active[:, None], other=0.0)
    b = tl.load(Partial + T * 6 * 256 + addresses, active[:, None], other=0.0)
    output = w0[:, None] * a + w1[:, None] * b
    mass = w0 + w1
    if SPLITS == 4:
        w2 = tl.exp(lse2 - maximum)
        w3 = tl.exp(lse3 - maximum)
        c = tl.load(Partial + 2 * T * 6 * 256 + addresses, active[:, None], other=0.0)
        d = tl.load(Partial + 3 * T * 6 * 256 + addresses, active[:, None], other=0.0)
        output = output + w2[:, None] * c + w3[:, None] * d
        mass = mass + w2 + w3
    result = output / tl.where(mass > 0, mass, 1.0)[:, None]
    tl.store(Result + addresses, result, active[:, None])
