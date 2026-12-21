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

import importlib
import logging
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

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


def _generic_from_logits():
    module = importlib.import_module("flaggems_vllm.ops.from_logits")
    return module.from_logits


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
            keep = (logits > -float("inf")) & (logits < float("inf"))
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


# Keep this validation in sync with the inline checks in the generic
# ``flaggems_vllm.ops.from_logits`` implementation so both entry points raise
# the same exceptions for invalid arguments.
def _validate(
    token_ids,
    packed_mask,
    counts,
    logits,
    cu_num_logits,
    num_sampled_tokens,
    vocab_size,
    max_num_kept,
    rows_per_request,
):
    rows_per_request = operator.index(rows_per_request)
    if rows_per_request <= 0:
        raise ValueError(f"rows_per_request must be positive, got {rows_per_request}")
    vocab_size = operator.index(vocab_size)
    if vocab_size < 0:
        raise ValueError(f"vocab_size must be non-negative, got {vocab_size}")
    max_num_kept = operator.index(max_num_kept)
    if max_num_kept < 0:
        raise ValueError(f"max_num_kept must be non-negative, got {max_num_kept}")

    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.device.type == "meta":
        raise NotImplementedError("from_logits requires materialized logits")
    if logits.device.type == "cpu":
        raise NotImplementedError("from_logits requires accelerator logits")
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got {logits.dim()}D")
    if not logits.dtype.is_floating_point:
        raise TypeError(f"logits must be floating-point, got {logits.dtype}")
    if logits.shape[1] != vocab_size:
        raise ValueError(
            f"logits width ({logits.shape[1]}) must equal vocab_size ({vocab_size})"
        )
    if max_num_kept > vocab_size:
        raise ValueError(
            f"max_num_kept ({max_num_kept}) must not exceed vocab_size ({vocab_size})"
        )

    if not isinstance(cu_num_logits, torch.Tensor):
        raise TypeError("cu_num_logits must be a torch.Tensor")
    if cu_num_logits.dim() != 1 or cu_num_logits.dtype != torch.int32:
        raise TypeError("cu_num_logits must be a 1D int32 tensor")
    if cu_num_logits.stride(0) != 1:
        raise ValueError("cu_num_logits must have unit stride")
    if cu_num_logits.device != logits.device:
        raise ValueError("cu_num_logits must be on the logits device")

    if not isinstance(num_sampled_tokens, torch.Tensor):
        raise TypeError("num_sampled_tokens must be a torch.Tensor")
    if num_sampled_tokens.dim() != 1 or num_sampled_tokens.dtype != torch.int32:
        raise TypeError("num_sampled_tokens must be a 1D int32 tensor")
    if num_sampled_tokens.stride(0) != 1:
        raise ValueError("num_sampled_tokens must have unit stride")
    if num_sampled_tokens.device != logits.device:
        raise ValueError("num_sampled_tokens must be on the logits device")

    num_reqs = num_sampled_tokens.shape[0]
    if cu_num_logits.numel() != num_reqs + 1:
        raise ValueError(
            f"cu_num_logits must have {num_reqs + 1} entries, "
            f"got {cu_num_logits.numel()}"
        )
    num_output_rows = num_reqs * rows_per_request
    mask_bytes = (vocab_size + 7) // 8

    if not isinstance(token_ids, torch.Tensor):
        raise TypeError("token_ids must be a torch.Tensor")
    if token_ids.dim() != 2 or token_ids.dtype != torch.int32:
        raise TypeError("token_ids must be a 2D int32 tensor")
    if token_ids.device != logits.device:
        raise ValueError("token_ids must be on the logits device")
    if tuple(token_ids.shape) != (num_output_rows, max_num_kept):
        raise ValueError(
            f"token_ids must have shape {(num_output_rows, max_num_kept)}, "
            f"got {tuple(token_ids.shape)}"
        )
    if token_ids.shape[1] > 0 and token_ids.stride(1) != 1:
        raise ValueError("token_ids must have unit column stride")
    if (
        token_ids.shape[0] > 1
        and token_ids.shape[1] > 0
        and token_ids.stride(0) < token_ids.shape[1]
    ):
        raise ValueError("token_ids rows must not overlap")

    if not isinstance(packed_mask, torch.Tensor):
        raise TypeError("packed_mask must be a torch.Tensor")
    if packed_mask.dim() != 2 or packed_mask.dtype != torch.uint8:
        raise TypeError("packed_mask must be a 2D uint8 tensor")
    if packed_mask.device != logits.device:
        raise ValueError("packed_mask must be on the logits device")
    if tuple(packed_mask.shape) != (num_output_rows, mask_bytes):
        raise ValueError(
            f"packed_mask must have shape {(num_output_rows, mask_bytes)}, "
            f"got {tuple(packed_mask.shape)}"
        )
    if packed_mask.shape[1] > 0 and packed_mask.stride(1) != 1:
        raise ValueError("packed_mask must have unit column stride")
    if (
        packed_mask.shape[0] > 1
        and packed_mask.shape[1] > 0
        and packed_mask.stride(0) < packed_mask.shape[1]
    ):
        raise ValueError("packed_mask rows must not overlap")

    if not isinstance(counts, torch.Tensor):
        raise TypeError("counts must be a torch.Tensor")
    if counts.dim() != 1 or counts.dtype != torch.int32:
        raise TypeError("counts must be a 1D int32 tensor")
    if counts.device != logits.device:
        raise ValueError("counts must be on the logits device")
    if counts.shape[0] != num_output_rows:
        raise ValueError(
            f"counts must have {num_output_rows} entries, got {counts.shape[0]}"
        )
    if counts.numel() > 0 and counts.stride(0) != 1:
        raise ValueError("counts must have unit stride")

    return rows_per_request, vocab_size, max_num_kept, num_output_rows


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
    rows_per_request, vocab_size, max_num_kept, num_output_rows = _validate(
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
        _generic_from_logits()(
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
        )


__all__ = ["from_logits"]
