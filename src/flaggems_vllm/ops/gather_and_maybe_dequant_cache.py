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

"""Gather paged MLA KV-cache entries, optionally dequantizing FP8 storage.

Mirrors the page-task mapping of ``gather_and_maybe_dequant_cache`` in vLLM's
CUDA cache kernels.  A program owns a tile of consecutive output tokens: each
row binary-searches ``cu_seq_lens`` for its request, derives the source token
from ``seq_starts`` (when present), translates that through ``block_table``
and copies the row from the paged cache into the contiguous output workspace.
FP8 E4M3/E5M2 cache bytes are converted to FP32 through their storage
interpretation, multiplied by the scalar storage scale, and rounded to the
destination dtype (FP32, FP16 or BF16) in the same step.

The upstream kernel ignores ``token_to_seq``; it is accepted to keep the vLLM
call signature and callers do not need to change.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

FP8_KV_CACHE_DATA_TYPE_AUTO = 0
FP8_KV_CACHE_DATA_TYPE_FP8E4M3 = 1
FP8_KV_CACHE_DATA_TYPE_FP8E5M2 = 2

_SUPPORTED_ENTRY_SIZES = (320, 512, 576)
_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

_FP8_E4M3_NAMES = ("fp8", "fp8_e4m3", "fp8_ds_mla")
_FP8_E5M2_NAMES = ("fp8_e5m2",)
# vLLM's unquantized cache names are auto/float16/bfloat16; float32 is not a
# valid --kv-cache-dtype choice and must stay unsupported.
_AUTO_NAMES = ("auto", "float16", "bfloat16")


@triton.jit
def _find_request_binary_search(
    cu_seq_lens_ptr,
    token_idx,
    num_reqs,
    BLOCK_T: tl.constexpr,
    SEARCH_ITERS: tl.constexpr,
):
    # Upper-bound search for each output row's request in cu_seq_lens.
    lo = tl.zeros([BLOCK_T], dtype=tl.int32)
    hi = tl.full([BLOCK_T], num_reqs - 1, dtype=tl.int32)
    for _ in tl.static_range(0, SEARCH_ITERS):
        active = (lo <= hi) & (hi >= 0) & (lo < num_reqs)
        mid = (lo + hi) >> 1
        mid_safe = tl.where(active, mid, 0)
        cu_mid = tl.load(cu_seq_lens_ptr + mid_safe)
        go_right = active & (cu_mid <= token_idx)
        go_left = active & (cu_mid > token_idx)
        lo = tl.where(go_right, mid_safe + 1, lo)
        hi = tl.where(go_left, mid_safe - 1, hi)
    return lo - 1


@triton.jit
def _e4m3_to_fp32(values, USE_NATIVE_E4M3: tl.constexpr):
    if USE_NATIVE_E4M3:
        return values.to(tl.float8e4nv, bitcast=True).to(tl.float32)

    # Software E4M3FN (bias 7) decode for SM<89, where Triton does not expose
    # tl.float8e4nv.  Build finite FP32 bits directly; mantissas 1..7 in the
    # subnormal range are m * 2**-9, which is exact in float32.
    bits = values.to(tl.uint32)
    sign = (bits & 0x80) << 24
    exponent = (bits >> 3) & 0x0F
    mantissa = bits & 0x07
    normal = sign | ((exponent + 120) << 23) | (mantissa << 20)
    subnormal = (mantissa.to(tl.float32) * 0.001953125).to(
        tl.uint32, bitcast=True
    ) | sign
    result = tl.where(exponent == 0, subnormal, normal)
    # Match NVIDIA's native canonical NaN for both 0x7f and 0xff.
    result = tl.where((exponent == 15) & (mantissa == 7), 0x7FFFFFFF, result)
    return result.to(tl.float32, bitcast=True)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("gather_and_maybe_dequant_cache"),
    key=["num_tokens", "num_reqs", "ENTRY_SIZE", "KV_DTYPE", "HAS_SEQ_STARTS"],
    strategy=["log", "log", "default", "default", "default"],
    cache_version="gather-and-maybe-dequant-cache-v6",
)
@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
        "block_table_stride",
        "block_table_width",
        "num_blocks",
    ]
)
def _gather_and_maybe_dequant_cache_kernel(
    src_cache_ptr,
    dst_ptr,
    block_table_ptr,
    cu_seq_lens_ptr,
    seq_starts_ptr,
    scale_ptr,
    num_reqs,
    num_tokens,
    block_size: tl.constexpr,
    block_table_stride,
    cache_block_stride,
    cache_entry_stride,
    dst_entry_stride,
    num_blocks,
    block_table_width,
    ENTRY_SIZE: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    USE_NATIVE_E4M3: tl.constexpr,
    HAS_SEQ_STARTS: tl.constexpr,
    SEARCH_ITERS: tl.constexpr,
    TOKEN_BUCKET: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Not used in the body: it keeps LibEntry's outer kernel cache (which keys
    # do_not_specialize integers by type only) scoped to the same power-of-two
    # token bucket as the autotuner's "log" key strategy.
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_T)
    token_idx = pid * BLOCK_T + rows
    total_tokens = tl.load(cu_seq_lens_ptr + num_reqs)
    valid = (token_idx < num_tokens) & (token_idx < total_tokens)

    # Deep request searches (many decode requests or wide tiles) can often be
    # replaced by one validated interpolation guess.  For shallow searches the
    # extra guess loads are not profitable, so keep the plain binary search.
    if (SEARCH_ITERS >= 6) or (SEARCH_ITERS >= 5 and BLOCK_T >= 32):
        # A tile that fits inside one request is common for uniform-length
        # decode batches.  Guess that request by linear interpolation of its
        # first token's position, then validate the guess against the
        # authoritative cu_seq_lens boundaries.  Invalid guesses fall back to
        # the per-row binary search, so the shortcut is safe for arbitrary
        # lengths.
        tile_first = pid * BLOCK_T
        tile_limit = tl.minimum(num_tokens, total_tokens)
        tile_end = tl.minimum(tile_first + BLOCK_T, tile_limit) - 1
        denom = tl.maximum(total_tokens, 1).to(tl.float32)
        ratio = num_reqs.to(tl.float32) / denom
        guess_f = tile_first.to(tl.float32) * ratio
        guess = tl.minimum(tl.maximum(guess_f.to(tl.int32), 0), num_reqs - 1)
        guess_begin = tl.load(cu_seq_lens_ptr + guess)
        guess_end = tl.load(cu_seq_lens_ptr + guess + 1)
        fast = (
            (tile_first < tile_limit)
            & (guess_begin <= tile_first)
            & (tile_end < guess_end)
        )

        if fast:
            req = tl.zeros([BLOCK_T], dtype=tl.int32) + guess
            output_begin = tl.zeros([BLOCK_T], dtype=tl.int32) + guess_begin
            if HAS_SEQ_STARTS:
                source_begin = tl.zeros([BLOCK_T], dtype=tl.int32) + tl.load(
                    seq_starts_ptr + guess
                )
            else:
                source_begin = tl.zeros([BLOCK_T], dtype=tl.int32)
        else:
            req = _find_request_binary_search(
                cu_seq_lens_ptr, token_idx, num_reqs, BLOCK_T, SEARCH_ITERS
            )
            valid = valid & (req >= 0)
            req_safe = tl.where(valid, req, 0)
            output_begin = tl.load(cu_seq_lens_ptr + req_safe, mask=valid, other=0)
            if HAS_SEQ_STARTS:
                source_begin = tl.load(seq_starts_ptr + req_safe, mask=valid, other=0)
            else:
                source_begin = tl.zeros([BLOCK_T], dtype=tl.int32)
    else:
        req = _find_request_binary_search(
            cu_seq_lens_ptr, token_idx, num_reqs, BLOCK_T, SEARCH_ITERS
        )
        valid = valid & (req >= 0)
        req_safe = tl.where(valid, req, 0)
        output_begin = tl.load(cu_seq_lens_ptr + req_safe, mask=valid, other=0)
        if HAS_SEQ_STARTS:
            source_begin = tl.load(seq_starts_ptr + req_safe, mask=valid, other=0)
        else:
            source_begin = tl.zeros([BLOCK_T], dtype=tl.int32)

    valid = valid & (req >= 0)
    req_safe = tl.where(valid, req, 0)
    source_pos = source_begin + token_idx - output_begin
    logical_block = source_pos // block_size
    # vLLM's OOB guard: seq_starts can push the logical block past the
    # request's block-table row.  Such tokens are skipped.
    table_valid = valid & (logical_block >= 0) & (logical_block < block_table_width)
    physical_block = tl.load(
        block_table_ptr
        + req_safe.to(tl.int64) * block_table_stride
        + logical_block.to(tl.int64),
        mask=table_valid,
        other=-1,
    )
    copy_valid = table_valid & (physical_block >= 0) & (physical_block < num_blocks)

    page_token = source_pos % block_size
    src_base = (
        physical_block.to(tl.int64) * cache_block_stride
        + page_token.to(tl.int64) * cache_entry_stride
    )
    dst_base = token_idx.to(tl.int64) * dst_entry_stride
    cols = tl.arange(0, BLOCK_D)
    if KV_DTYPE != 0:
        scale_value = tl.load(scale_ptr)
    # The tuned BLOCK_D=256 path processes full 256-column chunks plus a
    # separate 64-column tail for ENTRY_SIZE 320/576.  Issue all loads before
    # the first store so their global-memory latency overlaps.  The small tail
    # also avoids a 256-lane masked chunk with 192 wasted lanes per row.
    # Other BLOCK_D values keep the generic loop.
    if BLOCK_D == 256:
        c0 = tl.arange(0, 256)
        c1 = 256 + c0
        m0 = copy_valid[:, None] & (c0 < 256)[None, :]
        m1 = copy_valid[:, None] & (c1 < ENTRY_SIZE)[None, :]
        v0 = tl.load(src_cache_ptr + src_base[:, None] + c0[None, :], mask=m0, other=0)
        if ENTRY_SIZE >= 512:
            v1 = tl.load(
                src_cache_ptr + src_base[:, None] + c1[None, :], mask=m1, other=0
            )
        # ENTRY_SIZE 320/576 leaves a 64-column tail.  Loading exactly 64
        # lanes avoids a 256-lane masked third chunk (192 wasted lanes).
        if ENTRY_SIZE % 256 == 64:
            ctail = ENTRY_SIZE - 64 + tl.arange(0, 64)
            mtail = copy_valid[:, None] & (ctail < ENTRY_SIZE)[None, :]
            vtail = tl.load(
                src_cache_ptr + src_base[:, None] + ctail[None, :], mask=mtail, other=0
            )
        if KV_DTYPE == 1:
            v0 = _e4m3_to_fp32(v0, USE_NATIVE_E4M3) * scale_value
            if ENTRY_SIZE >= 512:
                v1 = _e4m3_to_fp32(v1, USE_NATIVE_E4M3) * scale_value
            if ENTRY_SIZE % 256 == 64:
                vtail = _e4m3_to_fp32(vtail, USE_NATIVE_E4M3) * scale_value
        elif KV_DTYPE == 2:
            v0 = v0.to(tl.float8e5, bitcast=True).to(tl.float32) * scale_value
            if ENTRY_SIZE >= 512:
                v1 = v1.to(tl.float8e5, bitcast=True).to(tl.float32) * scale_value
            if ENTRY_SIZE % 256 == 64:
                vtail = vtail.to(tl.float8e5, bitcast=True).to(tl.float32) * scale_value
        if KV_DTYPE != 0:
            v0 = v0.to(dst_ptr.dtype.element_ty)
            if ENTRY_SIZE >= 512:
                v1 = v1.to(dst_ptr.dtype.element_ty)
            if ENTRY_SIZE % 256 == 64:
                vtail = vtail.to(dst_ptr.dtype.element_ty)
        tl.store(dst_ptr + dst_base[:, None] + c0[None, :], v0, mask=m0)
        if ENTRY_SIZE >= 512:
            tl.store(dst_ptr + dst_base[:, None] + c1[None, :], v1, mask=m1)
        if ENTRY_SIZE % 256 == 64:
            tl.store(dst_ptr + dst_base[:, None] + ctail[None, :], vtail, mask=mtail)
    else:
        for col_start in tl.static_range(0, ENTRY_SIZE, BLOCK_D):
            col = col_start + cols
            mask = copy_valid[:, None] & (col < ENTRY_SIZE)[None, :]
            values = tl.load(
                src_cache_ptr + src_base[:, None] + col[None, :],
                mask=mask,
                other=0,
            )
            if KV_DTYPE == 1:
                values = _e4m3_to_fp32(values, USE_NATIVE_E4M3)
                values = values * scale_value
                values = values.to(dst_ptr.dtype.element_ty)
            elif KV_DTYPE == 2:
                values = values.to(tl.float8e5, bitcast=True).to(tl.float32)
                values = values * scale_value
                values = values.to(dst_ptr.dtype.element_ty)
            tl.store(
                dst_ptr + dst_base[:, None] + col[None, :],
                values,
                mask=mask,
            )


def _kv_cache_data_type(
    kv_cache_dtype: str, src_cache: torch.Tensor, dst: torch.Tensor
) -> int:
    if kv_cache_dtype in _AUTO_NAMES:
        if src_cache.dtype != dst.dtype:
            raise NotImplementedError(
                "auto kv cache requires src_cache.dtype == dst.dtype; "
                f"got {src_cache.dtype} and {dst.dtype}"
            )
        if dst.dtype not in _SUPPORTED_DTYPES:
            raise NotImplementedError(
                f"Unsupported output dtype for kv cache gather: {dst.dtype}"
            )
        return FP8_KV_CACHE_DATA_TYPE_AUTO
    if kv_cache_dtype in _FP8_E4M3_NAMES:
        if src_cache.dtype != torch.uint8:
            raise NotImplementedError(
                "FP8 KV cache must be stored as uint8 bytes; " f"got {src_cache.dtype}"
            )
        if dst.dtype not in _SUPPORTED_DTYPES:
            raise NotImplementedError(
                f"Unsupported output dtype for kv cache dequant: {dst.dtype}"
            )
        return FP8_KV_CACHE_DATA_TYPE_FP8E4M3
    if kv_cache_dtype in _FP8_E5M2_NAMES:
        if src_cache.dtype != torch.uint8:
            raise NotImplementedError(
                "FP8 KV cache must be stored as uint8 bytes; " f"got {src_cache.dtype}"
            )
        if dst.dtype not in _SUPPORTED_DTYPES:
            raise NotImplementedError(
                f"Unsupported output dtype for kv cache dequant: {dst.dtype}"
            )
        return FP8_KV_CACHE_DATA_TYPE_FP8E5M2
    raise NotImplementedError(f"Unsupported kv_cache_dtype: {kv_cache_dtype}")


def _use_native_e4m3(device):
    """SM89+ has native E4M3 conversion; earlier NVIDIA GPUs need software."""
    return torch.cuda.get_device_capability(device) >= (8, 9)


def gather_and_maybe_dequant_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    num_tokens: int,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    seq_starts: Optional[torch.Tensor] = None,
) -> None:
    """Gather request rows from a paged KV cache into ``dst`` in place.

    ``src_cache`` has shape ``[num_blocks, block_size, entry_size]`` and
    ``dst`` has shape ``[num_tokens, entry_size]``.  Supported entry sizes are
    the vLLM MLA sizes 320, 512 and 576.  With ``kv_cache_dtype`` in
    ``{"fp8", "fp8_e4m3", "fp8_ds_mla"}`` the uint8 cache entries are
    dequantized as E4M3; ``"fp8_e5m2"`` selects E5M2.  Both use the scalar
    float32 storage ``scale``.  ``"auto"`` and vLLM's explicit unquantized
    names ``"float16"``/``"bfloat16"`` copy without conversion.  ``token_to_seq``
    is accepted for vLLM ABI compatibility; current vLLM ignores it.
    """
    logger.debug("GEMS GATHER_AND_MAYBE_DEQUANT_CACHE")
    if src_cache.ndim != 3 or dst.ndim != 2:
        raise ValueError("src_cache must be 3-D and dst must be 2-D")
    if block_table.ndim != 2 or cu_seq_lens.ndim != 1:
        raise ValueError("block_table must be 2-D and cu_seq_lens must be 1-D")
    if cu_seq_lens.numel() < 1:
        raise ValueError("cu_seq_lens must contain at least one entry")
    if block_table.dtype != torch.int32:
        raise ValueError("block_table must be int32")
    if cu_seq_lens.dtype != torch.int32:
        raise ValueError("cu_seq_lens must be int32")
    if token_to_seq.ndim != 1:
        raise ValueError("token_to_seq must be 1-D")
    if token_to_seq.dtype != torch.int32:
        raise ValueError("token_to_seq must be int32")
    if seq_starts is not None and seq_starts.dtype != torch.int32:
        raise ValueError("seq_starts must be int32")

    num_reqs = cu_seq_lens.size(0) - 1
    if block_table.size(0) < num_reqs:
        raise ValueError("block_table has fewer rows than cu_seq_lens requests")
    if seq_starts is not None and seq_starts.numel() < num_reqs:
        raise ValueError("seq_starts must provide one start per request")

    entry_size = dst.size(-1)
    if entry_size not in _SUPPORTED_ENTRY_SIZES:
        raise NotImplementedError(
            "gather_and_maybe_dequant_cache only supports entry_size "
            f"320, 512 or 576; got {entry_size}"
        )
    if src_cache.size(2) != entry_size:
        raise ValueError("src_cache entry size must match dst")
    block_size = src_cache.size(1)
    if block_size <= 0:
        raise ValueError("src_cache block_size must be positive")
    if dst.stride(1) != 1 or src_cache.stride(2) != 1:
        raise NotImplementedError(
            "src_cache and dst require a contiguous last dimension"
        )
    if dst.stride(0) < entry_size:
        raise NotImplementedError("dst rows must not overlap")
    if src_cache.stride(1) < entry_size or src_cache.stride(
        0
    ) < block_size * src_cache.stride(1):
        raise NotImplementedError("src_cache rows must not overlap")
    if block_table.stride(1) != 1 or cu_seq_lens.stride(0) != 1:
        raise NotImplementedError("block_table rows and cu_seq_lens must be contiguous")
    if seq_starts is not None and seq_starts.stride(0) != 1:
        raise NotImplementedError("seq_starts must be contiguous")

    device = src_cache.device
    if device.type != "cuda":
        raise NotImplementedError("gather_and_maybe_dequant_cache requires CUDA")
    for name, tensor in (
        ("dst", dst),
        ("block_table", block_table),
        ("cu_seq_lens", cu_seq_lens),
        ("token_to_seq", token_to_seq),
    ):
        if tensor.device != device:
            raise ValueError(f"{name} must be on the same device as src_cache")
    if seq_starts is not None and seq_starts.device != device:
        raise ValueError("seq_starts must be on the same device as src_cache")

    kv_dtype = _kv_cache_data_type(kv_cache_dtype, src_cache, dst)
    if kv_dtype != FP8_KV_CACHE_DATA_TYPE_AUTO:
        if not isinstance(scale, torch.Tensor):
            raise TypeError("scale must be a float32 CUDA tensor for FP8 caches")
        if scale.dtype != torch.float32 or scale.numel() != 1:
            raise ValueError("scale must be a float32 tensor with one element")
        if scale.device != device:
            raise ValueError("scale must be on the same device as src_cache")

    if num_tokens <= 0 or num_reqs == 0:
        return None
    if dst.size(0) < num_tokens:
        raise ValueError("dst has fewer rows than num_tokens")

    num_blocks = src_cache.size(0)
    grid = lambda meta: (triton.cdiv(num_tokens, meta["BLOCK_T"]),)
    search_iters = num_reqs.bit_length()
    token_bucket = triton.next_power_of_2(num_tokens)
    dummy_i32 = cu_seq_lens
    seq_starts_arg = seq_starts if seq_starts is not None else dummy_i32
    scale_arg = scale if kv_dtype != FP8_KV_CACHE_DATA_TYPE_AUTO else dummy_i32
    with torch_device_fn.device(device):
        _gather_and_maybe_dequant_cache_kernel[grid](
            src_cache,
            dst,
            block_table,
            cu_seq_lens,
            seq_starts_arg,
            scale_arg,
            num_reqs,
            num_tokens,
            block_size,
            block_table.stride(0),
            src_cache.stride(0),
            src_cache.stride(1),
            dst.stride(0),
            num_blocks,
            block_table.size(1),
            ENTRY_SIZE=entry_size,
            KV_DTYPE=kv_dtype,
            USE_NATIVE_E4M3=_use_native_e4m3(device),
            HAS_SEQ_STARTS=seq_starts is not None,
            SEARCH_ITERS=search_iters,
            TOKEN_BUCKET=token_bucket,
        )
    return None


__all__ = ["gather_and_maybe_dequant_cache"]
