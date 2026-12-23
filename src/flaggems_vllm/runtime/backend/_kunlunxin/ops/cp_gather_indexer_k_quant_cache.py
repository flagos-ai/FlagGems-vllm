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

"""cp_gather_indexer_k_quant_cache — Kunlunxin (XPU) implementation.

Semantics are identical to the generic Triton implementation in
``flaggems_vllm.ops.cp_gather_indexer_k_quant_cache``: for every token in
``cu_seqlen`` gather the FP8 K value and its scale from the paged cache using
``block_table`` and write them byte-exactly into ``k_fp8`` / ``k_fp8_scale``.
Tokens outside ``cu_seqlen[-1]`` (the tail of an allocated output buffer) must
be left untouched.

The generic implementation relies on Triton primitives that the current
Kunlunxin FlagTree toolchain (0.7.1a1+xpu3.6) does not execute correctly:

* ``tl.store(..., mask=...)`` — the predicate is ignored entirely.  A store
  with an all-false mask still writes every lane (verified with a minimal
  kernel), which corrupts the untouched tail of the output.
* ``tl.max(..., axis=1)`` / uniform-scalar broadcasts inside small tiles —
  values stored or broadcast through a tile narrower than 64 elements are
  wrong and vary from run to run.  The linear batch-scan form additionally
  crashes the compiler (``double free or corruption`` in ``make_ttxir``) once
  the token tile is unrolled.
* 2-D tiles are ~90x slower than equivalent 1-D vectors on this backend, so
  per-token/per-byte addressing is not viable either.

The implementation therefore copies **whole cache blocks**: all rows of one
paged block are contiguous in the cache value region, and their destination
tokens are contiguous too, so a block is a single flat 1-D copy.  Tokens past
the last full block of a sequence are copied with a tile whose indices are
clamped to the last valid element; the duplicated stores write the same byte
again, which is harmless and avoids masks entirely.  Tiles are padded to at
least 64 elements (the safe width on this backend).

Grid: ``(batch_size, ceil(max_blocks / CHUNK))``; program ``(b, c)`` copies up
to ``CHUNK`` full blocks of sequence ``b`` and program ``(b, 0)`` also handles
the partial last block.  The output tail beyond ``cu_seqlen[-1]`` is never
addressed, so it stays untouched.
"""

import logging
import sys

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _cp_gather_indexer_quant_cache_kernel(
    kv_cache_ptr,
    kv_cache_scale_ptr,
    k_fp8_ptr,
    k_scale_ptr,
    block_table_ptr,
    cu_seqlen_ptr,
    block_table_stride,
    kv_cache_stride,
    kv_cache_scale_stride,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SCALE_BYTES: tl.constexpr,
    CLAMP_V: tl.constexpr,
    CLAMP_S: tl.constexpr,
    ROW_V: tl.constexpr,
    ROW_S: tl.constexpr,
    CHUNK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    seq_start = tl.load(cu_seqlen_ptr + b)
    seq_end = tl.load(cu_seqlen_ptr + b + 1)
    seq_len = seq_end - seq_start
    full_blocks = seq_len // BLOCK_SIZE

    idx_v = tl.arange(0, CLAMP_V)
    idx_s = tl.arange(0, CLAMP_S)
    block_v: tl.constexpr = BLOCK_SIZE * HEAD_DIM
    block_s: tl.constexpr = BLOCK_SIZE * NUM_SCALE_BYTES
    if CLAMP_V == block_v:
        off_v = idx_v
    else:
        off_v = tl.minimum(idx_v, block_v - 1)
    if CLAMP_S == block_s:
        off_s = idx_s
    else:
        off_s = tl.minimum(idx_s, block_s - 1)

    # Per-row tiles for the partial last block.  The clamp bound is a
    # compile-time constant (this backend miscompiles runtime scalar
    # ``tl.minimum``) and the tile is padded to at least 64 elements.
    row_idx_v = tl.arange(0, ROW_V)
    row_idx_s = tl.arange(0, ROW_S)
    if ROW_V == HEAD_DIM:
        row_off_v = row_idx_v
    else:
        row_off_v = tl.minimum(row_idx_v, HEAD_DIM - 1)
    if ROW_S == NUM_SCALE_BYTES:
        row_off_s = row_idx_s
    else:
        row_off_s = tl.minimum(row_idx_s, NUM_SCALE_BYTES - 1)

    # Full cache blocks: a contiguous copy per block.
    for k in tl.static_range(0, CHUNK):
        block_idx = c * CHUNK + k
        if block_idx < full_blocks:
            cache_block = tl.load(
                block_table_ptr + b * block_table_stride + block_idx
            ).to(tl.int64)
            dst_token = (seq_start + block_idx * BLOCK_SIZE).to(tl.int64)
            value = tl.load(kv_cache_ptr + cache_block * kv_cache_stride + off_v)
            tl.store(k_fp8_ptr + dst_token * HEAD_DIM + off_v, value)
            scale = tl.load(
                kv_cache_scale_ptr + cache_block * kv_cache_scale_stride + off_s
            )
            tl.store(k_scale_ptr + dst_token * NUM_SCALE_BYTES + off_s, scale)

    # Partial last block of this sequence (one program per sequence): copy
    # the remaining rows one at a time with fixed compile-time tiles.
    if c == 0:
        tail_rows = seq_len - full_blocks * BLOCK_SIZE
        if tail_rows > 0:
            cache_block = tl.load(
                block_table_ptr + b * block_table_stride + full_blocks
            ).to(tl.int64)
            src_row = 0
            dst_token = seq_start + full_blocks * BLOCK_SIZE
            for _ in range(0, tail_rows):
                src_cache = cache_block * kv_cache_stride + src_row * HEAD_DIM
                dst_v = dst_token.to(tl.int64) * HEAD_DIM
                value = tl.load(kv_cache_ptr + src_cache + row_off_v)
                tl.store(k_fp8_ptr + dst_v + row_off_v, value)
                src_scale = (
                    cache_block * kv_cache_scale_stride + src_row * NUM_SCALE_BYTES
                )
                dst_s = dst_token.to(tl.int64) * NUM_SCALE_BYTES
                scale = tl.load(kv_cache_scale_ptr + src_scale + row_off_s)
                tl.store(k_scale_ptr + dst_s + row_off_s, scale)
                src_row = src_row + 1
                dst_token = dst_token + 1


def _next_pow2(n):
    return 1 << max(0, (n - 1).bit_length())


def _choose_chunk(max_blocks):
    return 16 if max_blocks >= 32 else 8


def cp_gather_indexer_k_quant_cache(
    k_cache: torch.Tensor,
    k_fp8: torch.Tensor,
    k_fp8_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlen: torch.Tensor,
):
    logger.debug("GEMS_KUNLUNXIN CP_GATHER_INDEXER_K_QUANT_CACHE")
    num_tokens = k_fp8.size(0)
    num_blocks = k_cache.shape[0]
    block_size = k_cache.size(1)
    head_dim = k_fp8.shape[-1]
    num_scale_bytes = k_fp8_scale.size(-1)
    batch_size = block_table.shape[0]
    max_blocks = block_table.shape[1] if block_table.dim() > 1 else 0

    if num_scale_bytes == 0:
        raise ValueError("k_fp8_scale must have at least one scale byte per token")
    quant_block_size = head_dim * 4 // num_scale_bytes
    if quant_block_size <= 0 or head_dim % quant_block_size != 0:
        raise ValueError("head_dim must be divisible by quant_block_size")

    if (
        num_tokens == 0
        or num_blocks == 0
        or block_size == 0
        or head_dim == 0
        or batch_size == 0
        or max_blocks == 0
    ):
        return

    k_cache_flat = k_cache.view(num_blocks, -1)
    k_cache_value = k_cache_flat[:, : block_size * head_dim]
    k_cache_scale = k_cache_flat[:, block_size * head_dim :]
    k_fp8 = k_fp8.view(torch.uint8)
    k_fp8_scale = k_fp8_scale.view(torch.uint8)

    block_v = block_size * head_dim
    block_s = block_size * num_scale_bytes
    clamp_v = _next_pow2(max(block_v, 64))
    clamp_s = _next_pow2(max(block_s, 64))
    if clamp_v > 32768:
        raise NotImplementedError(
            "Kunlunxin cp_gather_indexer_k_quant_cache does not support "
            f"block_size * head_dim = {block_v} (tile would be {clamp_v} bytes)"
        )
    row_v = _next_pow2(max(head_dim, 64))
    row_s = _next_pow2(max(num_scale_bytes, 64))

    chunk = _choose_chunk(max_blocks)
    grid = (batch_size, triton.cdiv(max_blocks, chunk))
    _cp_gather_indexer_quant_cache_kernel[grid](
        k_cache_value,
        k_cache_scale,
        k_fp8,
        k_fp8_scale,
        block_table,
        cu_seqlen,
        block_table.stride(0),
        k_cache_value.stride(0),
        k_cache_scale.stride(0),
        block_size,
        head_dim,
        num_scale_bytes,
        clamp_v,
        clamp_s,
        row_v,
        row_s,
        chunk,
        num_warps=4,
    )


def _install():
    """Wire the XPU implementation into the direct-import entrypoints.

    Tests bind ``flaggems_vllm.cp_gather_indexer_k_quant_cache`` right after
    ``import flaggems_vllm`` while other call sites import the generic module
    directly, so replace the attribute on both already-imported modules,
    mirroring the bf16_paged_mqa_logits backend override.  The check uses the
    module name instead of importing the generic implementation so this
    backend stays self-contained.
    """
    generic_module = "flaggems_vllm.ops.cp_gather_indexer_k_quant_cache"
    for module_name in (generic_module, "flaggems_vllm.ops"):
        mod = sys.modules.get(module_name)
        if mod is None:
            continue
        cur = getattr(mod, "cp_gather_indexer_k_quant_cache", None)
        if cur is None or getattr(cur, "__module__", "") in (
            generic_module,
            __name__,
        ):
            mod.cp_gather_indexer_k_quant_cache = cp_gather_indexer_k_quant_cache


_install()
