# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gather MiniMax M3 NVFP4 index keys and dequantize directly into FP8."""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fp8_storage import decode_e4m3fn, encode_e4m3fn
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.device_info import kernel_supports_fp8_e4m3

logger = logging.getLogger(__name__)

_TILES_PER_PAGE = 8


@triton.jit
def _e2m1_to_f32(code):
    # Align the single mantissa bit with bit 22 of FP32. Adding 2*(127-1)
    # rebiases normals. The only smaller magnitudes are 0 and 0.5.
    code = code.to(tl.uint32)
    mag = code & 7
    payload = tl.where(mag < 2, mag * 252, mag + 252)
    sign = (code & 8) << 28
    return (sign | (payload << 22)).to(tl.float32, bitcast=True)


@triton.jit
def _gather_kernel(
    cache,
    table,
    counts,
    offsets,
    out,
    cache_stride,
    table_stride,
    num_blocks,
    out_pages,
    TILES_PER_PAGE: tl.constexpr,
    NATIVE_FP8: tl.constexpr,
):
    PAGE_ELEMENTS: tl.constexpr = 128 * 128
    CODE_BYTES: tl.constexpr = PAGE_ELEMENTS // 2
    TILE_BYTES: tl.constexpr = CODE_BYTES // TILES_PER_PAGE
    tile = tl.program_id(0)
    req = tl.program_id(1)
    col = tile // TILES_PER_PAGE
    if col >= tl.load(counts + req):
        return
    src = tl.load(table + req.to(tl.int64) * table_stride + col).to(tl.int64)
    dst = tl.load(offsets + req).to(tl.int64) + col
    if (src < 0) | (src >= num_blocks) | (dst < 0) | (dst >= out_pages):
        return

    # The page stores all 8192 code bytes before the 1024 scale bytes.
    page = cache + src * cache_stride
    start = (tile % TILES_PER_PAGE) * TILE_BYTES
    byte = start + tl.arange(0, TILE_BYTES)
    packed = tl.load(page + byte)
    bits = tl.load(page + CODE_BYTES + byte // 8)
    if NATIVE_FP8:
        scales = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    else:
        scales = decode_e4m3fn(bits)

    low = _e2m1_to_f32(packed & 15) * scales
    high = _e2m1_to_f32(packed >> 4) * scales
    values = tl.interleave(low, high)
    values = tl.minimum(tl.maximum(values, -448.0), 448.0)
    if NATIVE_FP8:
        result = values.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    else:
        result = encode_e4m3fn(values)
    dest = out + dst * PAGE_ELEMENTS + 2 * start
    tl.store(dest + tl.arange(0, 2 * TILE_BYTES), result)


def gather_nvfp4_index_k_fp8(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    num_pages: torch.Tensor,
    page_offsets: torch.Tensor,
    max_num_pages: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write leading NVFP4 pages into caller-owned E4M3FN pages and return out.

    For request r, gather block_table[r, :num_pages[r]] starting at
    page_offsets[r]. Output ranges must be disjoint and fit in out. The caller
    supplies an upper bound max_num_pages and valid physical page IDs.
    Each uint8 [128, 72] page packs low-nibble-first E2M1 codes followed by
    one E4M3FN scale per 16 values. Unselected output pages remain unchanged.
    """
    logger.debug("GEMS GATHER_NVFP4_INDEX_K_FP8")
    if kv_cache.shape[1:] != (128, 72) or kv_cache.dtype != torch.uint8:
        raise ValueError("kv_cache must be uint8 [blocks, 128, 72]")
    if kv_cache.stride()[1:] != (72, 1):
        raise NotImplementedError("kv_cache pages must be internally contiguous")
    if out.shape[1:] != (128, 128) or out.dtype != torch.float8_e4m3fn:
        raise ValueError("out must be float8_e4m3fn [pages, 128, 128]")
    if not out.is_contiguous():
        raise NotImplementedError("out must be contiguous")
    if block_table.ndim != 2 or block_table.stride(1) != 1:
        raise ValueError("block_table must be a matrix with contiguous rows")
    nreq, width = block_table.shape
    if num_pages.shape != (nreq,) or page_offsets.shape != (nreq,):
        raise ValueError("num_pages and page_offsets must have one entry per request")
    if not num_pages.is_contiguous() or not page_offsets.is_contiguous():
        raise NotImplementedError("num_pages and page_offsets must be contiguous")
    indices = (block_table, num_pages, page_offsets)
    if any(t.dtype != torch.int32 for t in indices):
        raise ValueError("block_table, num_pages and page_offsets must be int32")
    if any(t.device != out.device for t in (kv_cache, *indices)):
        raise ValueError("all tensors must be on the same device")
    if max_num_pages < 0:
        raise ValueError("max_num_pages cannot be negative")
    pages = min(max_num_pages, width)
    if not nreq or not pages or not out.numel():
        return out
    if out.device.type == "cpu":
        raise NotImplementedError("gather_nvfp4_index_k_fp8 requires an accelerator")
    out_storage = out.untyped_storage().data_ptr()
    if any(t.untyped_storage().data_ptr() == out_storage for t in (kv_cache, *indices)):
        raise ValueError("out must not share storage with the inputs")

    with torch_device_fn.device(out.device):
        _gather_kernel[(pages * _TILES_PER_PAGE, nreq)](
            kv_cache,
            block_table,
            num_pages,
            page_offsets,
            out.view(torch.uint8),
            kv_cache.stride(0),
            block_table.stride(0),
            kv_cache.shape[0],
            out.shape[0],
            TILES_PER_PAGE=_TILES_PER_PAGE,
            NATIVE_FP8=kernel_supports_fp8_e4m3(),
        )
    return out
