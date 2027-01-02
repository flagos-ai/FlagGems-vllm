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
"""Ascend from_logits implementation.

Two device passes keep the logits stream bandwidth-bound:

1. ``_from_logits_mask_kernel`` streams the logits row, packs the finite-token
   bit mask into ``packed_mask`` and writes the finite count.
2. ``_from_logits_compact_kernel`` uses the Ascend GatherMask custom op
   (``gather_mask_custom_pattern``) to compact local token ids into the
   ``token_ids`` prefix without scalar scatter stores.

The regular path stays in the generic implementation; this module only takes
over for Ascend FP32 contiguous-column logits with a compact width that fits
one GatherMask block.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.from_logits import _finite_logits_mask, _validate_from_logits
from flaggems_vllm.ops.from_logits import from_logits as _generic_from_logits
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY

logger = logging.getLogger(__name__)

try:
    import triton.experimental.tle as tle
    import triton.experimental.tle.language.dsa.ascend.custom_ops as _ascend_custom_ops

    _tle_raw = getattr(getattr(tle, "dsa", None), "ascend", None)
    HAS_TLE = (
        hasattr(tl, "insert_slice")
        and callable(getattr(_tle_raw, "raw", None))
        and hasattr(_ascend_custom_ops, "gather_mask_custom_pattern")
    )
except Exception:  # noqa: BLE001
    tle = None
    HAS_TLE = False

# MASK_BLOCK streams logits (8K FP32 = 32 KiB) and packs one mask byte per 8
# tokens. COMPACT_BLOCK fits the GatherMask UB working set (src/dst int16 +
# padded pattern) and keeps local token ids within signed int16.
MASK_BLOCK = 8192
COMPACT_BLOCK = 16384


def _check_block_config():
    if MASK_BLOCK <= 0 or MASK_BLOCK & (MASK_BLOCK - 1) or MASK_BLOCK % 8:
        raise ValueError(
            f"MASK_BLOCK must be a power of two divisible by 8: {MASK_BLOCK}"
        )
    if (
        COMPACT_BLOCK <= 0
        or COMPACT_BLOCK & (COMPACT_BLOCK - 1)
        or COMPACT_BLOCK % 128
        or COMPACT_BLOCK > 32768
    ):
        raise ValueError(
            "COMPACT_BLOCK must be a power of two divisible by 128 and no "
            f"greater than 32768 (signed int16 local token ids): {COMPACT_BLOCK}"
        )


_check_block_config()


if HAS_TLE:

    @triton.jit
    def _from_logits_mask_kernel(
        logits_ptr,
        logits_row_stride,
        cu_num_logits_ptr,
        num_sampled_tokens_ptr,
        packed_mask_ptr,
        packed_mask_row_stride,
        counts_ptr,
        vocab_size,
        ROWS_PER_REQUEST: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        output_row = tl.program_id(0)
        req_idx = output_row // ROWS_PER_REQUEST
        slot_idx = output_row % ROWS_PER_REQUEST
        if slot_idx >= tl.load(num_sampled_tokens_ptr + req_idx):
            tl.store(counts_ptr + output_row, 0)
            return

        source_row = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64) + slot_idx
        logits_row = logits_ptr + source_row * logits_row_stride
        mask_row = packed_mask_ptr + output_row.to(tl.int64) * packed_mask_row_stride
        num_mask_bytes = tl.cdiv(vocab_size, 8)

        ROWS: tl.constexpr = 8
        COLS: tl.constexpr = BLOCK_SIZE // ROWS
        weights = (1 << tl.arange(0, ROWS))[:, None]
        count_vec = tl.zeros((COLS,), dtype=tl.int32)

        for start_idx in range(0, vocab_size, BLOCK_SIZE):
            offs = start_idx + tl.arange(0, BLOCK_SIZE)
            logits = tl.load(
                logits_row + offs,
                mask=offs < vocab_size,
                other=-float("inf"),
            )
            keep = _finite_logits_mask(logits)
            keep_i32 = keep.to(tl.int32)

            matrix = tl.reshape(keep_i32, (COLS, ROWS))
            packed = tl.sum(tl.trans(matrix) * weights, axis=0)
            byte_offsets = start_idx // 8 + tl.arange(0, COLS)
            tl.store(
                mask_row + byte_offsets,
                packed.to(tl.uint8),
                mask=byte_offsets < num_mask_bytes,
            )
            pop = packed - ((packed >> 1) & 0x55)
            pop = (pop & 0x33) + ((pop >> 2) & 0x33)
            count_vec += (pop + (pop >> 4)) & 0x0F

        tl.store(counts_ptr + output_row, tl.sum(count_vec))

    # Keep these scalar args unspecialized: specializing num_chunks=1 (e.g. the
    # vocab_size=1 edge case) makes the Ascend compiler fail to legalize the
    # tensor<1xi32> reduction used to read rsvd_cnt from cnt_ub.
    @triton.jit(do_not_specialize=["vocab_size", "max_num_kept", "num_chunks"])
    def _from_logits_compact_kernel(
        packed_mask_ptr,
        packed_mask_row_stride,
        counts_ptr,
        token_ids_ptr,
        token_ids_row_stride,
        vocab_size,
        max_num_kept,
        num_chunks,
        BLOCK_SIZE: tl.constexpr,
    ):
        output_row = tl.program_id(0)
        total = tl.load(counts_ptr + output_row)
        if total <= 0:
            return
        limit = tl.minimum(total, max_num_kept)
        if limit <= 0:
            return

        # GatherMask custom pattern for int16 source: one 256B repeat covers
        # 128 tokens (16 bytes = 8 uint16 pattern words), but src1 repeats
        # advance by one 32B datablock (16 uint16 words), so each repeat's
        # 8 words are zero-padded to 16.
        REPEAT_TOKENS: tl.constexpr = 128
        PATTERN_STRIDE_WORDS: tl.constexpr = 16
        PATTERN_DATA_WORDS: tl.constexpr = 8
        SRC0_BLOCK_STRIDE: tl.constexpr = 1
        SRC0_REPEAT_STRIDE: tl.constexpr = 8  # 256B / 32B datablock
        SRC1_REPEAT_STRIDE: tl.constexpr = 1  # 32B datablock = 16 uint16
        REPEATS: tl.constexpr = BLOCK_SIZE // REPEAT_TOKENS
        PATTERN_WORDS: tl.constexpr = REPEATS * PATTERN_STRIDE_WORDS
        BYTES: tl.constexpr = BLOCK_SIZE // 8
        HALF: tl.constexpr = BLOCK_SIZE // 2
        num_mask_bytes = tl.cdiv(vocab_size, 8)

        mask_row = packed_mask_ptr + output_row.to(tl.int64) * packed_mask_row_stride
        token_row = token_ids_ptr + output_row.to(tl.int64) * token_ids_row_stride

        src_ub = tle.dsa.alloc([BLOCK_SIZE], tl.int16, mem_addr_space=tle.dsa.ascend.UB)
        pat_ub = tle.dsa.alloc(
            [PATTERN_WORDS], tl.uint16, mem_addr_space=tle.dsa.ascend.UB
        )
        dst_ub = tle.dsa.alloc([BLOCK_SIZE], tl.int16, mem_addr_space=tle.dsa.ascend.UB)
        cnt_ub = tle.dsa.alloc([1], tl.int64, mem_addr_space=tle.dsa.ascend.UB)

        src_offs = tl.arange(0, BLOCK_SIZE)
        half_offs = tl.arange(0, HALF)
        src_local = src_offs.to(tl.int16)
        base = tl.zeros((), dtype=tl.int32)

        for chunk_idx in range(0, num_chunks):
            if base < limit:
                chunk_tok = chunk_idx * BLOCK_SIZE
                byte_base = chunk_tok // 8
                byte_offsets = byte_base + tl.arange(0, BYTES)
                raw_bytes = tl.load(
                    mask_row + byte_offsets,
                    mask=byte_offsets < num_mask_bytes,
                    other=0,
                ).to(tl.int32)
                # Pair adjacent little-endian mask bytes into uint16 pattern
                # words, then pad each repeat to the 32B datablock stride.
                lo, hi = tl.split(tl.reshape(raw_bytes, (REPEATS, 8, 2)))
                words = (lo + hi * 256).to(tl.uint16)
                padded = tl.zeros((REPEATS, PATTERN_STRIDE_WORDS), dtype=tl.uint16)
                pat2d = tl.insert_slice(
                    padded,
                    words,
                    offsets=(0, 0),
                    sizes=(REPEATS, PATTERN_DATA_WORDS),
                    strides=(1, 1),
                )
                pattern = tl.reshape(pat2d, (PATTERN_WORDS,))

                tle.dsa.to_buffer(
                    src_local, space=tle.dsa.ascend.UB, bind_buffer=src_ub
                )
                tle.dsa.to_buffer(pattern, space=tle.dsa.ascend.UB, bind_buffer=pat_ub)
                tle.dsa.ascend.raw(
                    "gather_mask_custom_pattern",
                    tle.dsa.to_tensor(src_ub),
                    tle.dsa.to_tensor(pat_ub),
                    False,  # reduce_mode: Normal (per-repeat 256B)
                    0,  # mask: unused in Normal mode
                    SRC0_BLOCK_STRIDE,
                    REPEATS,
                    SRC0_REPEAT_STRIDE,
                    SRC1_REPEAT_STRIDE,
                    out=[tle.dsa.to_tensor(dst_ub), tle.dsa.to_tensor(cnt_ub)],
                )
                tl.debug_barrier()

                cnt_t = tle.dsa.to_tensor(cnt_ub).to(tl.int32)
                chunk_cnt = tl.sum(cnt_t, axis=0)
                take = tl.minimum(chunk_cnt, limit - base)
                v0 = (
                    tle.dsa.to_tensor(tle.dsa.subview(dst_ub, [0], [HALF], [1])).to(
                        tl.int32
                    )
                    + chunk_tok
                )
                tl.store(
                    token_row + base + half_offs,
                    v0,
                    mask=half_offs < take,
                )
                v1 = (
                    tle.dsa.to_tensor(tle.dsa.subview(dst_ub, [HALF], [HALF], [1])).to(
                        tl.int32
                    )
                    + chunk_tok
                )
                tl.store(
                    token_row + base + HALF + half_offs,
                    v1,
                    mask=(HALF + half_offs) < take,
                )
                base += chunk_cnt


def from_logits(
    token_ids: torch.Tensor,
    packed_mask: torch.Tensor,
    counts: torch.Tensor,
    logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_sampled_tokens: torch.Tensor,
    vocab_size: int,
    max_num_kept: int,
    rows_per_request: int = 1,
) -> None:
    """Ascend implementation of ``from_logits``; see generic op for the contract."""
    logger.debug("GEMS_ASCEND FROM_LOGITS")
    rows_per_request, vocab_size, max_num_kept, num_output_rows = _validate_from_logits(
        token_ids,
        packed_mask,
        counts,
        logits,
        cu_num_logits,
        num_sampled_tokens,
        vocab_size,
        max_num_kept,
        rows_per_request,
    )
    if num_output_rows == 0:
        return

    fast = (
        HAS_TLE
        and logits.device.type == "npu"
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) >= 0
        and vocab_size <= 2**31 - 1
        and max_num_kept <= COMPACT_BLOCK
    )
    if not fast:
        _generic_from_logits(
            token_ids,
            packed_mask,
            counts,
            logits,
            cu_num_logits,
            num_sampled_tokens,
            vocab_size,
            max_num_kept,
            rows_per_request,
        )
        return

    with runtime.torch_device_fn.device(logits.device):
        _from_logits_mask_kernel[(num_output_rows,)](
            logits,
            logits.stride(0),
            cu_num_logits,
            num_sampled_tokens,
            packed_mask,
            packed_mask.stride(0),
            counts,
            vocab_size,
            ROWS_PER_REQUEST=rows_per_request,
            BLOCK_SIZE=MASK_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )
        num_chunks = (vocab_size + COMPACT_BLOCK - 1) // COMPACT_BLOCK
        _from_logits_compact_kernel[(num_output_rows,)](
            packed_mask,
            packed_mask.stride(0),
            counts,
            token_ids,
            token_ids.stride(0),
            vocab_size,
            max_num_kept,
            num_chunks,
            BLOCK_SIZE=COMPACT_BLOCK,
            **DISABLE_AUTO_BLOCKIFY,
        )


__all__ = ["from_logits"]
