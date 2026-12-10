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


def _get_eager_packed_kv(device, stream_id, dtype, total_elems):
    key = (device.index, stream_id, dtype)
    buf = _EAGER_PACKED_KV.get(key)
    if buf is None or buf.numel() < total_elems:
        buf = torch.empty((total_elems,), dtype=dtype, device=device)
        _EAGER_PACKED_KV[key] = buf
    return buf[:total_elems]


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
