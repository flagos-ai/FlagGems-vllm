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

"""Ascend's BF16 QSA FIA entry, with compact group indices and explicit lengths."""

from functools import lru_cache
from itertools import accumulate, groupby

import torch
import triton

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

    # Other Ascend operators can still import on installations without Triton-TLE.
    from . import _qsa_fia_kernels as kernels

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
