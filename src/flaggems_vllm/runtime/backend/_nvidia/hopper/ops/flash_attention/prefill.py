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

"""Stage compact paged KV once for repeated dense TMA reads during prefill."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.decode import (
    _run_compiled_kernel,
)

_EAGER_PACKED_KV: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
_EAGER_STAGE_META: dict[tuple[int, int], torch.Tensor] = {}


def _get_eager_packed_kv(device, stream_id, dtype, total_elems):
    key = (device.index, stream_id, dtype)
    buf = _EAGER_PACKED_KV.get(key)
    if buf is None or buf.numel() < total_elems:
        buf = torch.empty((total_elems,), dtype=dtype, device=device)
        _EAGER_PACKED_KV[key] = buf
    return buf[:total_elems]


def _get_eager_stage_meta(device, stream_id, num_elems):
    key = (device.index, stream_id)
    buf = _EAGER_STAGE_META.get(key)
    if buf is None or buf.numel() < num_elems:
        buf = torch.empty((num_elems,), dtype=torch.int32, device=device)
        _EAGER_STAGE_META[key] = buf
    return buf[:num_elems]


@triton.jit(do_not_specialize=["page_stride", "table_stride"])
def _pack_prefill_pages(
    K,
    V,
    Table,
    Lengths,
    PackedK,
    PackedV,
    page_stride,
    table_stride,
    CAPACITY: tl.constexpr,
    PAGE: tl.constexpr,
    ROW: tl.constexpr,
    PAGE_ELEMS: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    vpage = pid0 // TILES_PER_PAGE
    tile_in_page = pid0 % TILES_PER_PAGE
    batch = tl.program_id(1)
    length = tl.load(Lengths + batch)
    row_start = vpage * PAGE
    elem_in_page = tile_in_page * BLOCK + tl.arange(0, BLOCK)
    dst_base = (batch.to(tl.int64) * CAPACITY + row_start) * ROW + elem_in_page
    EVEN_PAGE_ELEMS: tl.constexpr = PAGE_ELEMS % BLOCK == 0
    if row_start + PAGE <= length:
        page = tl.load(Table + batch.to(tl.int64) * table_stride + vpage).to(tl.int64)
        src = page * page_stride + elem_in_page
        if EVEN_PAGE_ELEMS:
            k_val = tl.load(K + src)
            v_val = tl.load(V + src)
            tl.store(PackedK + dst_base, k_val)
            tl.store(PackedV + dst_base, v_val)
        else:
            elem_valid = elem_in_page < PAGE_ELEMS
            k_val = tl.load(K + src, mask=elem_valid, other=0)
            v_val = tl.load(V + src, mask=elem_valid, other=0)
            tl.store(PackedK + dst_base, k_val, mask=elem_valid)
            tl.store(PackedV + dst_base, v_val, mask=elem_valid)
    elif row_start < length:
        page = tl.load(Table + batch.to(tl.int64) * table_stride + vpage).to(tl.int64)
        src = page * page_stride + elem_in_page
        token = row_start + elem_in_page // ROW
        elem_valid = True if EVEN_PAGE_ELEMS else (elem_in_page < PAGE_ELEMS)
        valid_load = (token < length) & elem_valid
        valid_store = (token < CAPACITY) & elem_valid
        k_val = tl.load(K + src, mask=valid_load, other=0)
        v_val = tl.load(V + src, mask=valid_load, other=0)
        tl.store(PackedK + dst_base, k_val, mask=valid_store)
        tl.store(PackedV + dst_base, v_val, mask=valid_store)
    elif row_start < CAPACITY and row_start < length + 128:
        token = row_start + elem_in_page // ROW
        elem_valid = True if EVEN_PAGE_ELEMS else (elem_in_page < PAGE_ELEMS)
        valid_store = (token < CAPACITY) & elem_valid
        zeros = tl.zeros([BLOCK], dtype=PackedK.dtype.element_ty)
        tl.store(PackedK + dst_base, zeros, mask=valid_store)
        tl.store(PackedV + dst_base, zeros, mask=valid_store)


def pack_prefill_pages(k, v, table, lengths, max_k, stream_id=None, capturing=None):
    batch = lengths.numel()
    _, page, kv_heads, dim = k.shape
    half_elems = batch * max_k * kv_heads * dim
    is_capturing = (
        torch_device_fn.is_current_stream_capturing()
        if capturing is None
        else capturing
    )
    if not is_capturing:
        if stream_id is None:
            stream_id = torch_device_fn.current_stream(k.device).cuda_stream
        buf = _get_eager_packed_kv(k.device, stream_id, k.dtype, 2 * half_elems).view(
            2, batch * max_k, kv_heads, dim
        )
    else:
        buf = k.new_empty((2, batch * max_k, kv_heads, dim))
    packed_k, packed_v = buf[0], buf[1]
    row = kv_heads * dim
    page_elems = page * row
    block = min(4096, page_elems)
    tiles_per_page = triton.cdiv(page_elems, block)
    num_vpages = triton.cdiv(max_k, page)
    align_mask = (
        ((k.data_ptr() & 15) == 0)
        | (((v.data_ptr() & 15) == 0) << 1)
        | (((packed_k.data_ptr() & 15) == 0) << 2)
        | (((packed_v.data_ptr() & 15) == 0) << 3)
        | (((table.data_ptr() & 15) == 0) << 4)
        | (((lengths.data_ptr() & 15) == 0) << 5)
    )
    cache_key = (
        "pack_prefill_pages",
        k.device.index,
        k.dtype,
        max_k,
        page,
        row,
        page_elems,
        tiles_per_page,
        block,
        align_mask,
    )
    _run_compiled_kernel(
        cache_key,
        _pack_prefill_pages,
        (num_vpages * tiles_per_page, batch),
        (
            k,
            v,
            table,
            lengths,
            packed_k,
            packed_v,
            k.stride(0),
            table.stride(0),
            max_k,
            page,
            row,
            page_elems,
            tiles_per_page,
            block,
        ),
        num_warps=8,
        device=k.device,
        stream_id=stream_id,
    )
    return packed_k, packed_v


@triton.jit(do_not_specialize=["batch_size", "stage_cap", "short_q_cap"])
def _plan_selective_stage(
    CuSeqlensQ,
    Lengths,
    StageOffsets,
    ShortQOffsets,
    batch_size,
    stage_cap,
    short_q_cap,
    MIN_PREFILL_Q: tl.constexpr,
    MIN_PREFILL_K: tl.constexpr,
):
    lane = tl.arange(0, 32)
    stage_cursor = 0
    short_cursor = 0
    group_bid = 0
    while group_bid < batch_size:
        bids = group_bid + lane
        valid = bids < batch_size
        q_bos = tl.load(CuSeqlensQ + bids, mask=valid, other=0).to(tl.int32)
        q_eos = tl.load(CuSeqlensQ + bids + 1, mask=valid, other=0).to(tl.int32)
        q_len = q_eos - q_bos
        k_len = tl.load(Lengths + bids, mask=valid, other=0).to(tl.int32)
        want_stage = valid & (q_len >= MIN_PREFILL_Q) & (k_len >= MIN_PREFILL_K)
        padded_k = tl.where(want_stage, tl.cdiv(k_len, 128) * 128, 0)
        stage_end = stage_cursor + tl.cumsum(padded_k, axis=0)
        stage_start = stage_end - padded_k
        staged_ok = want_stage & (stage_end <= stage_cap)
        tl.store(StageOffsets + bids, tl.where(staged_ok, stage_start, -1), mask=valid)

        want_short = valid & (~staged_ok) & (q_len > 0) & (q_len < MIN_PREFILL_Q)
        short_q = tl.where(want_short, q_len, 0)
        short_end = short_cursor + tl.cumsum(short_q, axis=0)
        short_start = short_end - short_q
        short_ok = want_short & (short_end <= short_q_cap)
        tl.store(ShortQOffsets + bids, tl.where(short_ok, short_start, -1), mask=valid)

        stage_cursor += tl.sum(tl.where(staged_ok, padded_k, 0), axis=0)
        short_cursor += tl.sum(tl.where(short_ok, short_q, 0), axis=0)
        group_bid += 32


@triton.jit(do_not_specialize=["page_stride", "table_stride", "stage_cap"])
def _pack_selective_pages(
    K,
    V,
    Table,
    Lengths,
    StageOffsets,
    PackedK,
    PackedV,
    page_stride,
    table_stride,
    stage_cap,
    PAGE: tl.constexpr,
    ROW: tl.constexpr,
    PAGE_ELEMS: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    stage_off = tl.load(StageOffsets + batch).to(tl.int32)
    if stage_off < 0:
        return
    pid0 = tl.program_id(0)
    vpage = pid0 // TILES_PER_PAGE
    tile_in_page = pid0 % TILES_PER_PAGE
    length = tl.load(Lengths + batch).to(tl.int32)
    row_start = vpage * PAGE
    padded_end = tl.cdiv(length, 128) * 128
    if row_start >= padded_end:
        return
    elem_in_page = tile_in_page * BLOCK + tl.arange(0, BLOCK)
    dst_base = (stage_off.to(tl.int64) + row_start) * ROW + elem_in_page
    EVEN_PAGE_ELEMS: tl.constexpr = PAGE_ELEMS % BLOCK == 0
    if row_start + PAGE <= length:
        page = tl.load(Table + batch.to(tl.int64) * table_stride + vpage).to(tl.int64)
        src = page * page_stride + elem_in_page
        if EVEN_PAGE_ELEMS:
            k_val = tl.load(K + src)
            v_val = tl.load(V + src)
            tl.store(PackedK + dst_base, k_val)
            tl.store(PackedV + dst_base, v_val)
        else:
            elem_valid = elem_in_page < PAGE_ELEMS
            k_val = tl.load(K + src, mask=elem_valid, other=0)
            v_val = tl.load(V + src, mask=elem_valid, other=0)
            tl.store(PackedK + dst_base, k_val, mask=elem_valid)
            tl.store(PackedV + dst_base, v_val, mask=elem_valid)
    elif row_start < length:
        page = tl.load(Table + batch.to(tl.int64) * table_stride + vpage).to(tl.int64)
        src = page * page_stride + elem_in_page
        token = row_start + elem_in_page // ROW
        elem_valid = True if EVEN_PAGE_ELEMS else (elem_in_page < PAGE_ELEMS)
        valid_load = (token < length) & elem_valid
        valid_store = (stage_off + token < stage_cap) & (token < padded_end) & elem_valid
        k_val = tl.load(K + src, mask=valid_load, other=0)
        v_val = tl.load(V + src, mask=valid_load, other=0)
        tl.store(PackedK + dst_base, k_val, mask=valid_store)
        tl.store(PackedV + dst_base, v_val, mask=valid_store)
    else:
        token = row_start + elem_in_page // ROW
        elem_valid = True if EVEN_PAGE_ELEMS else (elem_in_page < PAGE_ELEMS)
        valid_store = (stage_off + token < stage_cap) & (token < padded_end) & elem_valid
        zeros = tl.zeros([BLOCK], dtype=PackedK.dtype.element_ty)
        tl.store(PackedK + dst_base, zeros, mask=valid_store)
        tl.store(PackedV + dst_base, zeros, mask=valid_store)


def pack_selective_prefill_pages(
    k,
    v,
    table,
    cu_seqlens_q,
    lengths,
    total_q,
    max_k,
    *,
    short_q_cap=0,
    min_prefill_q=256,
    min_prefill_k=512,
    budget_bytes=256 * 1024 * 1024,
    stream_id=None,
    capturing=None,
):
    """Stage only long-Q sequences into a compact contiguous KV buffer."""
    batch = lengths.numel()
    _, page, kv_heads, dim = k.shape
    row = kv_heads * dim
    max_cap_budget = (budget_bytes // (4 * row)) // 128 * 128
    max_long_seqs = max(1, min(batch, total_q // min_prefill_q))
    per_seq_cap = triton.cdiv(max_k, 128) * 128
    stage_cap = max(128, min(max_cap_budget, max_long_seqs * per_seq_cap))
    half_elems = stage_cap * row
    is_capturing = (
        torch_device_fn.is_current_stream_capturing()
        if capturing is None
        else capturing
    )
    if not is_capturing:
        if stream_id is None:
            stream_id = torch_device_fn.current_stream(k.device).cuda_stream
        buf = _get_eager_packed_kv(k.device, stream_id, k.dtype, 2 * half_elems).view(
            2, stage_cap, kv_heads, dim
        )
        stride_b = ((batch + 3) // 4) * 4
        meta = _get_eager_stage_meta(k.device, stream_id, 2 * stride_b)
        stage_offsets = meta[:batch]
        short_q_offsets = meta[stride_b : stride_b + batch]
    else:
        buf = k.new_empty((2, stage_cap, kv_heads, dim))
        stage_offsets = torch.empty((batch,), dtype=torch.int32, device=k.device)
        short_q_offsets = torch.empty((batch,), dtype=torch.int32, device=k.device)
    packed_k, packed_v = buf[0], buf[1]

    plan_align = (
        ((cu_seqlens_q.data_ptr() & 15) == 0)
        | (((lengths.data_ptr() & 15) == 0) << 1)
        | (((stage_offsets.data_ptr() & 15) == 0) << 2)
        | (((short_q_offsets.data_ptr() & 15) == 0) << 3)
    )
    _run_compiled_kernel(
        (
            "plan_selective_stage",
            k.device.index,
            min_prefill_q,
            min_prefill_k,
            plan_align,
        ),
        _plan_selective_stage,
        (1,),
        (
            cu_seqlens_q,
            lengths,
            stage_offsets,
            short_q_offsets,
            batch,
            stage_cap,
            short_q_cap,
            min_prefill_q,
            min_prefill_k,
        ),
        num_warps=1,
        num_stages=1,
        device=k.device,
        stream_id=stream_id,
    )

    page_elems = page * row
    block = min(4096, page_elems)
    tiles_per_page = triton.cdiv(page_elems, block)
    num_vpages = triton.cdiv(triton.cdiv(max_k, 128) * 128, page)
    align_mask = (
        ((k.data_ptr() & 15) == 0)
        | (((v.data_ptr() & 15) == 0) << 1)
        | (((packed_k.data_ptr() & 15) == 0) << 2)
        | (((packed_v.data_ptr() & 15) == 0) << 3)
        | (((table.data_ptr() & 15) == 0) << 4)
        | (((lengths.data_ptr() & 15) == 0) << 5)
        | (((stage_offsets.data_ptr() & 15) == 0) << 6)
    )
    _run_compiled_kernel(
        (
            "pack_selective_pages",
            k.device.index,
            k.dtype,
            page,
            row,
            page_elems,
            tiles_per_page,
            block,
            align_mask,
        ),
        _pack_selective_pages,
        (num_vpages * tiles_per_page, batch),
        (
            k,
            v,
            table,
            lengths,
            stage_offsets,
            packed_k,
            packed_v,
            k.stride(0),
            table.stride(0),
            stage_cap,
            page,
            row,
            page_elems,
            tiles_per_page,
            block,
        ),
        num_warps=8,
        device=k.device,
        stream_id=stream_id,
    )
    return packed_k, packed_v, stage_offsets, short_q_offsets, stage_cap
