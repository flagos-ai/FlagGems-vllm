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

"""Compressed KV slot mapping for DeepSeek-V4 / V4.1 sparse MLA.

Copied from vLLM's
``vllm/v1/attention/backends/mla/compressor_utils.py`` as a starting point for
the EVAS backend.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor

logger = logging.getLogger(__name__)


class CompressedSlotMappingKernel:
    """EVAS variant: all integer kernel tensor arguments must be int32.

    Compressed slot values are computed in int32 throughout. Callers must
    ensure the physical cache slot index (``block_number * block_size +
    offset``) and positions fit in signed int32.
    """

    TRITON_BLOCK_SIZE = 1024

    @staticmethod
    @triton.jit(do_not_specialize=["block_table_stride"])
    def kernel(
        # [num_tokens]
        compressed_slot_mapping_ptr,
        # [num_tokens] the tokens' own slots
        slot_mapping_ptr,
        # [num_reqs + 1]
        query_start_loc_ptr,
        # [num_reqs]
        seq_lens_ptr,
        # [num_reqs, max_num_blocks]
        block_table_ptr,
        block_table_stride,
        block_size,
        dcp_world_size,
        cp_interleave,
        COMPRESS_RATIO: tl.constexpr,
        PAD_ID: tl.constexpr,
        TRITON_BLOCK_SIZE: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)

        query_start = tl.load(query_start_loc_ptr + batch_idx)
        query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
        query_len = query_end - query_start

        seq_len = tl.load(seq_lens_ptr + batch_idx)
        start_pos = seq_len - query_len

        for i in range(0, query_len, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            mask = offset < query_len

            pos = start_pos + i + tl.arange(0, TRITON_BLOCK_SIZE)
            # A replayed token has a PAD slot (SWA bounded replay: its KV is
            # cached already); its compressed KV is cached too, so PAD here.
            slot = tl.load(
                slot_mapping_ptr + query_start + offset, mask=mask, other=PAD_ID
            )
            is_valid = ((pos + 1) % COMPRESS_RATIO == 0) & (slot != PAD_ID)
            # Under DCP a PAD slot also marks tokens owned by other ranks; the
            # interleave is a multiple of COMPRESS_RATIO, so a state lives
            # entirely on the rank owning its last token.
            local_pos = (
                pos // (cp_interleave * dcp_world_size) * cp_interleave
                + pos % cp_interleave
            )
            pos_after_compress = local_pos // COMPRESS_RATIO

            block_ids = pos_after_compress // block_size
            block_numbers = tl.load(
                block_table_ptr + batch_idx * block_table_stride + block_ids,
                mask=mask & is_valid,
            )
            slot_ids = block_numbers * block_size + (pos_after_compress % block_size)

            # NOTE
            slot_ids = tl.where(is_valid, slot_ids, PAD_ID)
            tl.store(
                compressed_slot_mapping_ptr + query_start + offset, slot_ids, mask=mask
            )

    def __call__(
        self,
        compressed_slot_mapping: torch.Tensor,
        slot_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        compress_ratio: int,
        dcp_world_size: int,
        cp_interleave: int,
    ) -> None:
        grid = (block_table.shape[0],)
        with torch_device_fn.device(compressed_slot_mapping.device):
            self.kernel[grid](
                compressed_slot_mapping,
                slot_mapping,
                query_start_loc,
                seq_lens,
                block_table,
                block_table.stride(0),
                block_size,
                dcp_world_size,
                cp_interleave,
                COMPRESS_RATIO=compress_ratio,
                PAD_ID=-1,
                TRITON_BLOCK_SIZE=self.TRITON_BLOCK_SIZE,
                num_warps=1,
                num_stages=1,
            )


def _as_i32(name: str, tensor: torch.Tensor) -> torch.Tensor:
    """Validate and convert an integer index tensor to int32 on EVAS.

    Model callers may pass int64 metadata; the EVAS kernels consume int32.
    Device-side casts follow the other EVAS ops (``cast_tensor``).
    """
    if tensor.dtype == torch.int64:
        tensor = cast_tensor(tensor, torch.int32)
    elif tensor.dtype != torch.int32:
        raise TypeError(
            f"{name} must be torch.int32 or torch.int64, got {tensor.dtype}"
        )
    if tensor.dim() > 0 and tensor.stride(-1) != 1:
        logger.warning(
            "EVAS get_compressed_slot_mapping expects contiguous %s; "
            "non-contiguous input may produce incorrect results",
            name,
        )
    return tensor


def get_compressed_slot_mapping(
    num_tokens: int,
    slot_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    dcp_world_size: int = 1,
    cp_interleave: int = 1,
) -> torch.Tensor:
    """Slot mapping for writing the compressed states of ``num_tokens`` tokens.

    EVAS kernel ABI: integer metadata inputs are cast to int32 at this entry
    point (int32 is passed through; int64 is converted with ``cast_tensor``).
    The caller is responsible for keeping slot indices (``block_number *
    block_size + offset``) and positions within signed int32 range.

    Every ``compress_ratio`` tokens share one compressed state, written by the
    last of them: that token maps to the state's slot, the others to PAD. A
    token whose own ``slot_mapping`` entry is PAD maps to PAD too: SWA bounded
    replay recomputes tokens whose KV is cached already, and their compressed
    states must not be rewritten either.
    """
    slot_mapping = _as_i32("slot_mapping", slot_mapping)
    query_start_loc = _as_i32("query_start_loc", query_start_loc)
    seq_lens = _as_i32("seq_lens", seq_lens)
    block_table = _as_i32("block_table", block_table)
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if compress_ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}")

    out_is_i64 = False
    if out is not None:
        if out.numel() < num_tokens:
            raise ValueError(
                f"out has {out.numel()} elements, need at least {num_tokens}"
            )
        out_is_i64 = out.dtype == torch.int64
        compressed_slot_mapping = _as_i32("out", out[:num_tokens])
        # Guard: for padded / invalid sequences.
        # Negative positions produce bogus block indices that lead to illegal memory
        # accesses inside the block_table load.
        # NOTE: Fill -1 to the whole tensor, not just the first `num_tokens`.
        out.fill_(-1)
    else:
        compressed_slot_mapping = torch.full(
            (num_tokens,), -1, dtype=torch.int32, device=query_start_loc.device
        )

    _COMPRESSED_SLOT_MAPPING_KERNEL(
        compressed_slot_mapping,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size,
        compress_ratio,
        dcp_world_size,
        cp_interleave,
    )
    if out is not None:
        if out_is_i64:
            out[:num_tokens].copy_(cast_tensor(compressed_slot_mapping, torch.int64))
        return out[:num_tokens]
    return compressed_slot_mapping


_COMPRESSED_SLOT_MAPPING_KERNEL = CompressedSlotMappingKernel()
