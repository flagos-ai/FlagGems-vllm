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

"""Triton scatter for paged token caches on GCU.

::

    slot = slots[n]
    if 0 <= slot < num_blocks * block_size:
        cache[slot // bs, slot % bs, :] = values[n, :]

Invalid slots are skipped inside the kernel, so the launch uses a fixed grid
for graph capture.  ``block_size=1`` covers plain row scatters.  The cache is
addressed through explicit block/token strides, so payload-prefix
``as_strided`` views of larger physical pages work as long as the inner dims
are contiguous; a separate specialization supports strided rows.

Slots are read through an int32 word view because a Triton int64 strided load
on GCU reads neighbor-joined garbage; int64 slots decode both words.
"""

import logging
import os
from dataclasses import dataclass
from math import prod

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit(
    do_not_specialize=[
        "num_slots",
        "inner_numel",
        "stride_block",
        "stride_off",
        "value_stride",
        "slot_word_stride",
        "cache_inner_stride",
        "value_inner_stride",
    ]
)
def _paged_scatter_kernel(
    cache_ptr,
    slots_ptr,
    values_ptr,
    num_slots,
    inner_numel,
    stride_block,
    stride_off,
    value_stride,
    slot_word_stride,
    cache_inner_stride,
    value_inner_stride,
    SLOT64: tl.constexpr,
    STRIDED: tl.constexpr,
    BLOCK_SZ: tl.constexpr,
    BLOCK_INNER: tl.constexpr,
):
    n = tl.program_id(0)
    blk = tl.program_id(1)
    o = blk * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
    m_col = o < inner_numel
    slot_row = slots_ptr + n * slot_word_stride
    lo = tl.load(slot_row)
    if SLOT64:
        hi = tl.load(slot_row + 1)
        valid = (hi == 0) & (lo >= 0) & (lo < num_slots)
    else:
        valid = (lo >= 0) & (lo < num_slots)
    if valid:
        row = lo // BLOCK_SZ
        off = lo - row * BLOCK_SZ
        if STRIDED:
            source_col = o * value_inner_stride
            target_col = o * cache_inner_stride
        else:
            source_col = o
            target_col = o
        v = tl.load(
            values_ptr + n * value_stride + source_col,
            mask=m_col,
            other=0,
        )
        tl.store(
            cache_ptr + row * stride_block + off * stride_off + target_col,
            v,
            mask=m_col,
        )


_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.int8)
_INT32_MAX = 2**31 - 1


@dataclass(frozen=True)
class _ScatterPlan:
    num_slots: int
    inner: int
    stride_block: int
    stride_off: int
    cache_inner: int
    value_inner: int
    strided: bool
    copy_values: bool = False


def _contiguous_inner(shape, strides):
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size > 1 and stride != expected:
            return False
        expected *= size
    return True


def _disjoint_rows(pages, block, stride0, stride1, span):
    if (pages <= 1 or (block - 1) * stride1 + span <= stride0) and (
        block <= 1 or stride1 >= span
    ):
        return True
    if pages > block:
        pages, block, stride0, stride1 = block, pages, stride1, stride0
    for page_delta in range(1 - pages, pages):
        quotient = -(page_delta * stride0) // stride1
        for offset_delta in (quotient, quotient + 1):
            if abs(offset_delta) >= block:
                continue
            if page_delta == 0 and offset_delta == 0:
                continue
            if abs(page_delta * stride0 + offset_delta * stride1) < span:
                return False
    return True


def _plan(cache, slots, values, block_size):
    if not isinstance(block_size, int) or isinstance(block_size, bool):
        raise ValueError("block_size must be an integer")
    if block_size <= 0:
        return None
    if cache.ndim < (1 if block_size == 1 else 2):
        raise ValueError("Cache rank does not match paged layout")
    if block_size != 1 and cache.shape[1] != block_size:
        raise ValueError("Cache block dimension must match block_size")
    if slots.ndim != 1 or values.ndim < 1:
        raise ValueError("Expected slots [tokens] and values [tokens, ...payload]")
    inner_shape = cache.shape[1:] if block_size == 1 else cache.shape[2:]
    inner = prod(inner_shape)
    if values.shape[0] != slots.shape[0] or prod(values.shape[1:]) != inner:
        raise ValueError("Values and slots must match cache payload and token count")
    if cache.device != slots.device or cache.device != values.device:
        raise ValueError("Cache, slots and values must use the same device")
    if cache.device.type != "gcu" or cache.layout != torch.strided:
        return None
    if slots.layout != torch.strided or values.layout != torch.strided:
        return None
    if cache.dtype not in _DTYPES or slots.dtype not in (torch.int32, torch.int64):
        return None
    if values.dtype != cache.dtype and not (
        values.dtype == torch.float32 and cache.dtype in (torch.bfloat16, torch.float16)
    ):
        return None
    pages = cache.shape[0]
    block = 1 if block_size == 1 else block_size
    num_slots = pages * block
    if num_slots > _INT32_MAX:
        return None
    stride0 = cache.stride(0)
    stride1 = 0 if block_size == 1 else cache.stride(1)
    if slots.shape[0] == 0 or inner == 0:
        return _ScatterPlan(num_slots, inner, stride0, stride1, 1, 1, False)
    if num_slots == 0:
        raise ValueError("Cannot write nonempty values to an empty cache")
    if any(s <= 0 for s in cache.stride() + values.stride() + slots.stride()):
        return None
    cache_strides = cache.stride()[1:] if block_size == 1 else cache.stride()[2:]
    cache_contiguous = _contiguous_inner(inner_shape, cache_strides)
    value_contiguous = _contiguous_inner(values.shape[1:], values.stride()[1:])
    copy_values = cache_contiguous and not value_contiguous and values.ndim > 2
    strided = not (cache_contiguous and (value_contiguous or copy_values))
    strided_cache_rank = cache.ndim == (2 if block_size == 1 else 3)
    if block_size == 1 and cache.ndim == 3 and cache.shape[1] == 1:
        strided_cache_rank = True
    if strided and not (strided_cache_rank and values.ndim == 2):
        return None
    cache_inner = cache.stride(-1) if strided else 1
    value_inner = values.stride(-1) if strided else 1
    span = (inner - 1) * cache_inner + 1
    if not _disjoint_rows(pages, block, stride0, stride1 or span, span):
        return None
    try:
        storage = cache.untyped_storage()
        limit = storage.nbytes() // cache.element_size() - cache.storage_offset()
        max_offset = (pages - 1) * stride0 + (block - 1) * stride1 + span
        if max_offset > limit or max_offset > 2**63 - 1:
            return None
        if any(
            storage.data_ptr() == t.untyped_storage().data_ptr()
            for t in (values, slots)
        ):
            return None
    except (RuntimeError, NotImplementedError):
        return None
    return _ScatterPlan(
        num_slots,
        inner,
        stride0,
        stride1,
        cache_inner,
        value_inner,
        strided,
        copy_values,
    )


def _slot_words(slots):
    # GCU triton int64 loads read neighbor-joined values, so int64 slots are
    # decoded from a zero-copy int32 word view (low word first).
    if slots.dtype == torch.int32:
        return slots, slots.stride(0), False
    if os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64") != "1":
        return slots.contiguous().view(torch.int32), 1, False
    words = torch.as_strided(slots, (slots.shape[0], 1), (slots.stride(0), 1)).view(
        torch.int32
    )
    return words, 2 * slots.stride(0), True


def paged_scatter_triton(cache, slots, values, block_size) -> bool:
    """Mutate cache at unique valid slots; skip negative/out-of-range slots.

    Retains the four-argument boolean API. False means unsupported before any
    write; launch errors propagate and must never trigger backend retry.
    block_size=1 uses [rows, ...payload], otherwise [pages, block, ...payload].
    Contiguous inner payloads and positive disjoint 3-D strided payloads are
    supported, including storage offsets. Slots and values may have positive
    row strides. Cache/source shared storage is conservatively unsupported.
    Noncontiguous multi-dimensional values may be copied to flatten their
    payload for a contiguous-inner cache, preserving the original reshape path.

    Cache BF16/FP16/FP32/INT8 supports same-dtype values, plus FP32 values to
    BF16/FP16. Other conversions are explicitly unsupported. Floating stores
    preserve NaN and signed zero semantics; no reduction or slot-zero sentinel
    is used. Empty tokens/payload are no-ops. No autograd guarantee is made.
    """
    logger.debug("GEMS_ENFLAME PAGED_SCATTER_TRITON")
    plan = _plan(cache, slots, values, block_size)
    if plan is None:
        return False
    n = slots.shape[0]
    if n == 0 or plan.inner == 0:
        return True
    if plan.copy_values:
        values = values.contiguous().view(n, plan.inner)
    slot_words, slot_word_stride, slot64 = _slot_words(slots)
    block_inner = min(triton.next_power_of_2(plan.inner), 512)
    _paged_scatter_kernel[(n, triton.cdiv(plan.inner, block_inner))](
        cache,
        slot_words,
        values,
        plan.num_slots,
        plan.inner,
        plan.stride_block,
        plan.stride_off,
        values.stride(0),
        slot_word_stride,
        plan.cache_inner,
        plan.value_inner,
        SLOT64=slot64,
        STRIDED=plan.strided,
        BLOCK_SZ=block_size,
        BLOCK_INNER=block_inner,
        num_warps=4,
    )
    return True
