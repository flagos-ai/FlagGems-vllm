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

"""Split-KV reduction for Hopper direct decode and persistent attention."""

import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.common import (
    _ragged_persistent_tile_coords,
    _split_kv_count,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.config import (
    combine_launch_plan,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.decode import (
    _run_compiled_kernel,
)
from flaggems_vllm.utils import libentry


@libentry()
@triton.jit(
    do_not_specialize=[
        "batch_size",
        "total_q",
        "partial_total_q",
    ]
)
def _combine_persistent_split_kv_kernel(
    o_ptr,
    softmax_lse_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    scheduler_counter_ptr,
    seqused_k_ptr,
    cu_seqlens_q_ptr,
    short_q_offsets_ptr,
    o_row_stride,
    o_head_stride,
    batch_size,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    total_q,
    partial_total_q,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    EXPLICIT_SPLIT_K_CHUNK: tl.constexpr,
    COMPACT_RAGGED: tl.constexpr,
    STORE_LSE: tl.constexpr,
    FIXED_SPLITS: tl.constexpr,
    SELECTIVE_SHORT_Q: tl.constexpr = False,
):
    if COMPACT_RAGGED:
        m_block, bid, hid, work_valid = _ragged_persistent_tile_coords(
            tl.program_id(0),
            cu_seqlens_q_ptr,
            batch_size,
            num_heads,
            BLOCK_M,
            1,
            0,
            STAGE_FILTER=1 if SELECTIVE_SHORT_Q else 0,
            stage_offsets_ptr=short_q_offsets_ptr,
        )
    else:
        m_block = tl.program_id(0)
        bid = tl.program_id(1)
        hid = tl.program_id(2)
        work_valid = True

    if SELECTIVE_SHORT_Q:
        short_q_off = tl.load(short_q_offsets_ptr + bid, mask=work_valid, other=-1).to(
            tl.int32
        )
        work_valid = work_valid & (short_q_off >= 0)
    else:
        short_q_off = 0

    q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
    q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
    q_len = q_eos - q_bos
    if FIXED_SPLITS:
        split_count = MAX_SPLITS
    else:
        k_len = tl.load(seqused_k_ptr + bid).to(tl.int32)
        split_count = _split_kv_count(
            k_len,
            MAX_SPLITS,
            EXPLICIT_SPLIT_K_CHUNK,
        )

    rows = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    global_rows = q_bos + rows
    partial_rows_base = (short_q_off + rows) if SELECTIVE_SHORT_Q else global_rows
    p_total_q = partial_total_q if SELECTIVE_SHORT_Q else total_q
    valid_rows = (rows < q_len) & work_valid
    cols = tl.arange(0, BLOCK_K)

    if FIXED_SPLITS and MAX_SPLITS > 32:
        # Decode has one row per request. Reduce many splits in parallel instead
        # of emitting a long serial chain of partial-output loads.
        splits = tl.arange(0, triton.next_power_of_2(MAX_SPLITS))
        partial_rows = (splits[None, :] * num_heads + hid) * p_total_q + partial_rows_base[
            :, None
        ]
        lses = tl.load(
            partial_lse_ptr + partial_rows,
            mask=valid_rows[:, None] & (splits[None, :] < MAX_SPLITS),
            other=float("-inf"),
        )
        lse_max = tl.max(lses, 1)
        lse_safe = tl.where(lse_max == float("-inf"), 0.0, lse_max)
        weights = tl.where(lses != float("-inf"), tl.exp(lses - lse_safe[:, None]), 0.0)
        parts = tl.load(
            partial_out_ptr + partial_rows[:, :, None] * head_dim + cols[None, None, :],
            mask=valid_rows[:, None, None]
            & (splits[None, :, None] < MAX_SPLITS)
            & (cols[None, None, :] < head_dim),
            other=0.0,
        )
        acc = tl.sum(parts * weights[:, :, None], 1)
        weight_sum = tl.sum(weights, 1)
    else:
        lse_max = tl.full([BLOCK_M], float("-inf"), tl.float32)
        for split_id in tl.static_range(0, MAX_SPLITS):
            active = split_id < split_count
            lse_base = split_id * num_heads * p_total_q + hid * p_total_q
            lse_i = tl.load(
                partial_lse_ptr + lse_base + partial_rows_base,
                mask=valid_rows & active,
                other=float("-inf"),
            )
            lse_max = tl.maximum(lse_max, lse_i)

        lse_safe = tl.where(lse_max == float("-inf"), 0.0, lse_max)
        weight_sum = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_K], tl.float32)
        for split_id in tl.static_range(0, MAX_SPLITS):
            active = split_id < split_count
            lse_base = split_id * num_heads * p_total_q + hid * p_total_q
            lse_i = tl.load(
                partial_lse_ptr + lse_base + partial_rows_base,
                mask=valid_rows & active,
                other=float("-inf"),
            )
            valid_part = active & (lse_i != float("-inf"))
            weight = tl.where(valid_part, tl.exp(lse_i - lse_safe), 0.0)
            part_base = (
                split_id * num_heads * p_total_q * head_dim + hid * p_total_q * head_dim
            )
            part = tl.load(
                partial_out_ptr
                + part_base
                + partial_rows_base[:, None] * head_dim
                + cols[None, :],
                mask=valid_rows[:, None] & active & (cols[None, :] < head_dim),
                other=0.0,
            )
            acc += part * weight[:, None]
            weight_sum += weight

    invalid = (weight_sum == 0.0) | (weight_sum != weight_sum)
    acc *= tl.where(invalid, 1.0, 1.0 / weight_sum)[:, None]

    o_ptrs = (
        o_ptr
        + q_bos * o_row_stride
        + rows[:, None] * o_row_stride
        + hid * o_head_stride
        + cols[None, :]
    )
    tl.store(
        o_ptrs,
        acc.to(o_ptr.dtype.element_ty),
        mask=valid_rows[:, None] & (cols[None, :] < head_dim),
    )
    if STORE_LSE:
        lse = tl.where(invalid, float("-inf"), lse_max + tl.log(weight_sum))
        tl.store(
            softmax_lse_ptr + hid * total_q + global_rows,
            lse,
            mask=valid_rows,
        )
    if (
        not FIXED_SPLITS
        and tl.program_id(0) == 0
        and tl.program_id(1) == 0
        and tl.program_id(2) == 0
    ):
        # The combine launch is stream-ordered after every producer CTA.  Reset
        # here so the next eager invocation or graph replay starts at ticket 0.
        tl.store(scheduler_counter_ptr, 0)


def combine_persistent_split_kv(
    output,
    softmax_lse,
    partial_out,
    partial_lse,
    scheduler_counter,
    seqused_k,
    cu_seqlens_q,
    *,
    batch_size,
    num_heads,
    num_heads_k,
    block_size,
    max_seqlen_q,
    head_dim,
    total_q,
    max_splits,
    explicit_split_k_chunk,
    store_lse,
    fixed_splits=False,
    stream_id=None,
    short_q_offsets=None,
    partial_total_q=None,
):
    """Combine normalized partial O and natural-log LSE tensors."""

    selective_short_q = short_q_offsets is not None
    eff_partial_total_q = total_q if partial_total_q is None else partial_total_q
    eff_max_q = min(max_seqlen_q, 255) if selective_short_q else max_seqlen_q
    eff_total_q = eff_partial_total_q if selective_short_q else total_q
    block_m, block_k, compact_mblocks, compact_ragged = combine_launch_plan(
        max_seqlen_q=eff_max_q,
        head_dim=head_dim,
        total_q=eff_total_q,
        batch_size=batch_size,
        num_heads=num_heads,
        num_heads_k=num_heads_k,
        block_size=block_size,
        explicit_split_k_chunk=explicit_split_k_chunk,
        max_splits=max_splits,
    )
    if selective_short_q:
        compact_ragged = True
        compact_mblocks = triton.cdiv(eff_partial_total_q, block_m) + batch_size - 1
    grid = (
        (compact_mblocks * num_heads, 1, 1)
        if compact_ragged
        else (triton.cdiv(max_seqlen_q, block_m), batch_size, num_heads)
    )
    counter_arg = output if scheduler_counter is None else scheduler_counter
    seqused_k_arg = cu_seqlens_q if seqused_k is None else seqused_k
    short_q_arg = cu_seqlens_q if short_q_offsets is None else short_q_offsets
    args = (
        output,
        softmax_lse,
        partial_out,
        partial_lse,
        counter_arg,
        seqused_k_arg,
        cu_seqlens_q,
        short_q_arg,
        output.stride(-3),
        output.stride(-2),
        batch_size,
        num_heads,
        head_dim,
        total_q,
        eff_partial_total_q,
        block_m,
        block_k,
        max_splits,
        explicit_split_k_chunk,
        compact_ragged,
        store_lse,
        fixed_splits,
        selective_short_q,
    )
    align_mask = (
        ((output.data_ptr() & 15) == 0)
        | (((softmax_lse.data_ptr() & 15) == 0) << 1)
        | (((partial_out.data_ptr() & 15) == 0) << 2)
        | (((partial_lse.data_ptr() & 15) == 0) << 3)
        | (((counter_arg.data_ptr() & 15) == 0) << 4)
        | (((seqused_k_arg.data_ptr() & 15) == 0) << 5)
        | (((cu_seqlens_q.data_ptr() & 15) == 0) << 6)
        | (((short_q_arg.data_ptr() & 15) == 0) << 7)
    )
    stride_sig = (
        output.stride(-3) == 1,
        (output.stride(-3) & 15) == 0,
        output.stride(-2) == 1,
        (output.stride(-2) & 15) == 0,
    )
    cache_key = (
        "combine_persistent_split_kv",
        output.device.index,
        output.dtype,
        num_heads,
        head_dim,
        block_m,
        block_k,
        max_splits,
        explicit_split_k_chunk,
        compact_ragged,
        store_lse,
        fixed_splits,
        selective_short_q,
        stride_sig,
        align_mask,
    )
    return _run_compiled_kernel(
        cache_key,
        _combine_persistent_split_kv_kernel.jit_function,
        grid,
        args,
        num_warps=8,
        device=output.device,
        stream_id=stream_id,
    )
