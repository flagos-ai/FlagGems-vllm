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

import logging
from typing import Optional

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import (
    copy_to_die,
    is_double_die_enabled,
)
from flag_gems.runtime.backend._evas.utils.readonly_data import prepared_die0

from .._cast import cast_tensor

logger = logging.getLogger(__name__)


@triton.jit(
    do_not_specialize=[
        "numel",
        "numel_sorted_token_ids",
        "numel_expert_ids",
        "expert_offset",
        "local_num_experts",
    ]
)
def _moe_align_fused_single_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    inv_sorted_pos_ptr,
    numel,
    numel_sorted_token_ids,
    numel_expert_ids,
    expert_offset,
    local_num_experts,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    BLOCK_T: tl.constexpr,
    WRITE_INV: tl.constexpr,
):
    """Fused single-launch MoE align when topk_ids fits in one BLOCK_T vector (numel<=256, E<=64)."""
    t_arange = tl.arange(0, BLOCK_T)

    # Initialize padded sorted_token_ids with sentinel `numel`.
    for s_start in range(0, numel_sorted_token_ids, BLOCK_T):
        s_offs = s_start + t_arange
        tl.store(
            sorted_token_ids_ptr + s_offs,
            numel,
            mask=s_offs < numel_sorted_token_ids,
        )

    # Initialize expert_ids with -1 (for trailing unused blocks).
    for b_start in range(0, numel_expert_ids, BLOCK_T):
        b_offs = b_start + t_arange
        tl.store(expert_ids_ptr + b_offs, -1, mask=b_offs < numel_expert_ids)

    t_mask = t_arange < numel
    if WRITE_INV:
        tl.store(inv_sorted_pos_ptr + t_arange, -1, mask=t_mask)

    # Load all routed expert IDs ONCE into vector registers.
    routed_experts = tl.load(topk_ids_ptr + t_arange, mask=t_mask, other=-1)

    running_offset = 0
    for e in range(0, num_experts):
        if e < local_num_experts:
            target_expert = e + expert_offset
            matches = t_mask & (routed_experts == target_expert)
            cnt = tl.sum(matches.to(tl.int32), axis=0)
            if cnt > 0:
                write_pos = running_offset
                for t in range(0, numel):
                    eid = tl.load(topk_ids_ptr + t)
                    if eid == target_expert:
                        tl.store(sorted_token_ids_ptr + write_pos, t)
                        if WRITE_INV:
                            tl.store(inv_sorted_pos_ptr + t, write_pos)
                        write_pos += 1
                padded = tl.cdiv(cnt, block_size) * block_size
                end_offset = running_offset + padded
                start_blk = running_offset // block_size
                end_blk = end_offset // block_size
                b_mask = (
                    (t_arange >= start_blk)
                    & (t_arange < end_blk)
                    & (t_arange < numel_expert_ids)
                )
                tl.store(expert_ids_ptr + t_arange, e, mask=b_mask)
                running_offset = end_offset

    tl.store(num_tokens_post_pad_ptr, running_offset)


@triton.jit(
    do_not_specialize=[
        "numel",
        "numel_sorted_token_ids",
        "numel_expert_ids",
        "expert_offset",
    ]
)
def _moe_align_count_kernel(
    topk_ids_ptr,
    expert_counts_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    inv_sorted_pos_ptr,
    numel,
    numel_sorted_token_ids,
    numel_expert_ids,
    expert_offset,
    block_size_sorted: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    WRITE_INV: tl.constexpr,
):
    """Count one expert per program and initialize its sorted-ID slice."""
    expert_id = tl.program_id(0)

    sorted_offsets = expert_id * block_size_sorted + tl.arange(0, block_size_sorted)
    tl.store(
        sorted_token_ids_ptr + sorted_offsets,
        numel,
        mask=sorted_offsets < numel_sorted_token_ids,
    )

    if expert_id == 0:
        for b_start in range(0, numel_expert_ids, BLOCK_TOKENS):
            b_offs = b_start + tl.arange(0, BLOCK_TOKENS)
            tl.store(expert_ids_ptr + b_offs, -1, mask=b_offs < numel_expert_ids)
        if WRITE_INV:
            for i_start in range(0, numel, BLOCK_TOKENS):
                i_offs = i_start + tl.arange(0, BLOCK_TOKENS)
                tl.store(inv_sorted_pos_ptr + i_offs, -1, mask=i_offs < numel)

    count = tl.zeros((1,), dtype=tl.int32)
    target_expert = expert_id + expert_offset
    for token_start in range(0, numel, BLOCK_TOKENS):
        token_offsets = token_start + tl.arange(0, BLOCK_TOKENS)
        token_mask = token_offsets < numel
        routed_experts = tl.load(
            topk_ids_ptr + token_offsets, mask=token_mask, other=-1
        )
        matches = token_mask & (routed_experts == target_expert)
        count += tl.sum(matches.to(tl.int32), axis=0)[None]

    count_offset = expert_id + tl.arange(0, 1)
    tl.store(expert_counts_ptr + count_offset, count)


@triton.jit(do_not_specialize=["num_experts"])
def _moe_align_offsets_kernel(
    expert_counts_ptr,
    expert_offsets_ptr,
    num_tokens_post_pad_ptr,
    num_experts,
    BLOCK_EXPERTS: tl.constexpr,
    block_size: tl.constexpr,
):
    """Build every expert's padded range from the per-expert counts."""
    expert_ids = tl.arange(0, BLOCK_EXPERTS)
    expert_mask = expert_ids < num_experts
    counts = tl.load(expert_counts_ptr + expert_ids, mask=expert_mask, other=0)
    padded_counts = tl.cdiv(counts, block_size) * block_size
    expert_ends = tl.cumsum(padded_counts, axis=0)

    tl.store(expert_offsets_ptr + tl.arange(0, 1), 0)
    tl.store(
        expert_offsets_ptr + expert_ids + 1,
        expert_ends,
        mask=expert_mask,
    )
    total = tl.sum(padded_counts, axis=0)[None]
    tl.store(num_tokens_post_pad_ptr + tl.arange(0, 1), total)


@triton.jit(do_not_specialize=["numel", "expert_offset"])
def _moe_align_scatter_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    expert_offsets_ptr,
    inv_sorted_pos_ptr,
    numel,
    expert_offset,
    block_size: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    WRITE_INV: tl.constexpr,
):
    """Compact one expert's token routes and fill its owned expert_ids blocks."""
    expert_id = tl.program_id(0)
    start_s = tl.load(expert_offsets_ptr + expert_id)
    end_s = tl.load(expert_offsets_ptr + expert_id + 1)

    if end_s > start_s:
        start_blk = start_s // block_size
        end_blk = end_s // block_size
        for b in range(start_blk, end_blk, 64):
            b_offs = b + tl.arange(0, 64)
            tl.store(expert_ids_ptr + b_offs, expert_id, mask=b_offs < end_blk)

        write_pos = start_s
        target_expert = expert_id + expert_offset
        for t in range(0, numel):
            eid = tl.load(topk_ids_ptr + t)
            if eid == target_expert:
                tl.store(sorted_token_ids_ptr + write_pos, t)
                if WRITE_INV:
                    tl.store(inv_sorted_pos_ptr + t, write_pos)
                write_pos += 1


def moe_align_needs_scratch(
    num_experts: int, numel: int, numel_expert_ids: int
) -> bool:
    """Return True when alignment uses the 3-kernel path requiring counts/offsets scratch."""
    return not (num_experts <= 64 and numel <= 256 and numel_expert_ids <= 256)


def launch_moe_align_range(
    topk_ids: torch.Tensor,
    local_num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    inv_sorted_pos: Optional[torch.Tensor] = None,
    *,
    expert_offset: int = 0,
    max_local_experts: Optional[int] = None,
    expert_counts: Optional[torch.Tensor] = None,
    expert_offsets: Optional[torch.Tensor] = None,
):
    """Launch MoE routing alignment for global experts ``[expert_offset, expert_offset + local_num_experts)``.

    Writes local expert indices ``0..local_num_experts-1`` into ``expert_ids``
    and maps only matching routes into ``inv_sorted_pos`` (non-matching routes
    remain ``-1``). When ``expert_counts``/``expert_offsets`` are pre-allocated,
    performs zero host allocations so it can execute directly inside
    ``dual_die_parallel``.
    """
    logger.debug("GEMS_EVAS LAUNCH_MOE_ALIGN_RANGE")
    numel = topk_ids.numel()
    numel_sorted_token_ids = sorted_token_ids.numel()
    numel_expert_ids = expert_ids.numel()
    compile_experts = (
        local_num_experts if max_local_experts is None else max_local_experts
    )
    write_inv = inv_sorted_pos is not None
    inv_arg = inv_sorted_pos if write_inv else sorted_token_ids

    # Fused 1-kernel fast path when topk_ids and expert_ids fit in a single
    # BLOCK_T=256 vector (e.g. E<=64, numel<=256 -> T=32,K=8).
    if not moe_align_needs_scratch(compile_experts, numel, numel_expert_ids):
        block_t = 256 if (numel > 128 or numel_expert_ids > 128) else 128
        _moe_align_fused_single_kernel[(1,)](
            topk_ids,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            inv_arg,
            numel,
            numel_sorted_token_ids,
            numel_expert_ids,
            expert_offset,
            local_num_experts,
            num_experts=compile_experts,
            block_size=block_size,
            BLOCK_T=block_t,
            WRITE_INV=write_inv,
            num_warps=1,
            num_stages=1,
        )
        return

    block_tokens = 256 if numel >= 256 else 128
    block_experts = triton.next_power_of_2(compile_experts)
    # Note: divide by local_num_experts so all `numel_sorted_token_ids` entries
    # are guaranteed to be initialized even when local_num_experts < compile_experts.
    block_size_sorted = triton.next_power_of_2(
        max(1, triton.cdiv(numel_sorted_token_ids, local_num_experts))
    )
    if expert_counts is None:
        expert_counts = torch.empty(
            (local_num_experts,), dtype=torch.int32, device=topk_ids.device
        )
    if expert_offsets is None:
        expert_offsets = torch.empty(
            (local_num_experts + 1,), dtype=torch.int32, device=topk_ids.device
        )

    grid = (local_num_experts,)
    _moe_align_count_kernel[grid](
        topk_ids,
        expert_counts,
        sorted_token_ids,
        expert_ids,
        inv_arg,
        numel,
        numel_sorted_token_ids,
        numel_expert_ids,
        expert_offset,
        block_size_sorted=block_size_sorted,
        BLOCK_TOKENS=block_tokens,
        WRITE_INV=write_inv,
    )
    _moe_align_offsets_kernel[(1,)](
        expert_counts,
        expert_offsets,
        num_tokens_post_pad,
        local_num_experts,
        BLOCK_EXPERTS=block_experts,
        block_size=block_size,
    )
    _moe_align_scatter_kernel[grid](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        expert_offsets,
        inv_arg,
        numel,
        expert_offset,
        block_size=block_size,
        BLOCK_TOKENS=block_tokens,
        WRITE_INV=write_inv,
    )


def _launch_single(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    inv_sorted_pos: Optional[torch.Tensor] = None,
):
    launch_moe_align_range(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        inv_sorted_pos=inv_sorted_pos,
    )


@triton.jit(do_not_specialize=["n_blocks"])
def _map_expert_ids_kernel(
    expert_map_ptr,
    expert_ids_ptr,
    out_ptr,
    n_blocks,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_blocks
    eid = tl.load(expert_ids_ptr + offs, mask=mask, other=-1)
    valid = mask & (eid >= 0)
    safe_eid = tl.where(valid, eid, 0)
    mapped = tl.load(expert_map_ptr + safe_eid, mask=valid, other=-1)
    tl.store(out_ptr + offs, tl.where(eid >= 0, mapped, -1), mask=mask)


def _single_die_index_select(expert_map, expert_ids):
    _expert_map = prepared_die0(expert_map)
    if _expert_map is None:
        _expert_map = copy_to_die(expert_map, die=0)
    if _expert_map.dtype != torch.int32 or not _expert_map.is_contiguous():
        _expert_map = cast_tensor(_expert_map, torch.int32).contiguous()
    already_die0 = expert_ids.split_dim() < 0 and expert_ids.die_affinity() == 0
    _expert_ids = expert_ids if already_die0 else copy_to_die(expert_ids, die=0)
    n_blocks = _expert_ids.numel()

    with torch.lpu.SingleDieMode(die_affinity=0):  # allow-torch-compute
        _new_expert_ids = torch.empty_like(_expert_ids)
        if n_blocks > 0:
            block = 256
            _map_expert_ids_kernel[(triton.cdiv(n_blocks, block),)](
                _expert_map,
                _expert_ids,
                _new_expert_ids,
                n_blocks,
                BLOCK=block,
                num_warps=1,
                num_stages=1,
            )

    if already_die0:
        return _new_expert_ids
    expert_ids.copy_(_new_expert_ids)
    return expert_ids


def moe_align_block_size_triton(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    inv_sorted_pos: Optional[torch.Tensor] = None,
):
    logger.debug("GEMS_EVAS MOE_ALIGN_BLOCK_SIZE_TRITON")
    already_die0 = (not is_double_die_enabled()) or all(
        t is None or (t.split_dim() < 0 and t.die_affinity() == 0)
        for t in (
            topk_ids,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            inv_sorted_pos,
        )
    )
    if already_die0:
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            if is_double_die_enabled():
                import torch_lpu

                with torch_lpu.lpu.SingleDieMode(die_affinity=0):
                    topk_ids = cast_tensor(topk_ids, torch.int32).contiguous()
            else:
                topk_ids = cast_tensor(topk_ids, torch.int32).contiguous()
        _launch_single(
            topk_ids,
            num_experts,
            block_size,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            inv_sorted_pos=inv_sorted_pos,
        )
        return

    with torch.lpu.SingleDieMode(die_affinity=0):  # allow-torch-compute
        local_topk_ids = copy_to_die(topk_ids, die=0)
        if local_topk_ids.dtype != torch.int32 or not local_topk_ids.is_contiguous():
            local_topk_ids = cast_tensor(local_topk_ids, torch.int32).contiguous()
        local_sorted_token_ids = torch.empty(
            sorted_token_ids.shape,
            dtype=sorted_token_ids.dtype,
            device=sorted_token_ids.device,
        )
        local_expert_ids = torch.empty(
            expert_ids.shape, dtype=expert_ids.dtype, device=expert_ids.device
        )
        local_num_tokens_post_pad = torch.empty(
            num_tokens_post_pad.shape,
            dtype=num_tokens_post_pad.dtype,
            device=num_tokens_post_pad.device,
        )
        local_inv = (
            torch.empty(
                inv_sorted_pos.shape,
                dtype=inv_sorted_pos.dtype,
                device=inv_sorted_pos.device,
            )
            if inv_sorted_pos is not None
            else None
        )
        _launch_single(
            local_topk_ids,
            num_experts,
            block_size,
            local_sorted_token_ids,
            local_expert_ids,
            local_num_tokens_post_pad,
            inv_sorted_pos=local_inv,
        )
    sorted_token_ids.copy_(local_sorted_token_ids)
    expert_ids.copy_(local_expert_ids)
    num_tokens_post_pad.copy_(local_num_tokens_post_pad)
    if inv_sorted_pos is not None and local_inv is not None:
        inv_sorted_pos.copy_(local_inv)


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: Optional[torch.Tensor] = None,
    pad_sorted_ids: bool = False,
    return_inv_sorted_pos: bool = False,
):
    """Group routed tokens by expert without atomics on EVAS."""
    logger.debug("GEMS_EVAS MOE_ALIGN_BLOCK_SIZE")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous():
        topk_ids_i32 = topk_ids
    else:
        topk_ids_i32 = cast_tensor(topk_ids, torch.int32).contiguous()
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = (
            triton.cdiv(max_num_tokens_padded, block_size) * block_size
        )
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    inv_sorted_pos = (
        torch.empty((topk_ids.numel(),), dtype=torch.int32, device=topk_ids.device)
        if return_inv_sorted_pos
        else None
    )

    moe_align_block_size_triton(
        topk_ids_i32,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        inv_sorted_pos=inv_sorted_pos,
    )

    if expert_map is not None:
        expert_ids = _single_die_index_select(expert_map, expert_ids)

    if return_inv_sorted_pos:
        return sorted_ids, expert_ids, num_tokens_post_pad, inv_sorted_pos
    return sorted_ids, expert_ids, num_tokens_post_pad
