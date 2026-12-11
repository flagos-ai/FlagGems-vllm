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

"""Device-adaptive direct decode with in-kernel Split-KV reduction."""

from collections import OrderedDict

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.common import (
    _paged_blockwise_cache_indices,
    _softmax_online_deferred,
    _split_n_block_range,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.config import (
    block_k,
    direct_configs,
    prune_direct_configs,
)
from flaggems_vllm.utils import libentry, libtuner

_FAST_KERNEL_CACHE_MAXSIZE = 1024
_FAST_KERNEL_CACHE: OrderedDict[tuple, tuple] = OrderedDict()


_EAGER_PARTIAL_ACC: dict[tuple[int, int], torch.Tensor] = {}
_EAGER_PARTIAL_STATS: dict[tuple[int, int], torch.Tensor] = {}


def _get_eager_partials(device, stream_id, acc_elems, stats_elems):
    key = (device.index, stream_id)
    acc_buf = _EAGER_PARTIAL_ACC.get(key)
    if acc_buf is None or acc_buf.numel() < acc_elems:
        acc_buf = torch.empty((acc_elems,), dtype=torch.float32, device=device)
        _EAGER_PARTIAL_ACC[key] = acc_buf
    stats_buf = _EAGER_PARTIAL_STATS.get(key)
    if stats_buf is None or stats_buf.numel() < stats_elems:
        stats_buf = torch.empty((stats_elems,), dtype=torch.float32, device=device)
        _EAGER_PARTIAL_STATS[key] = stats_buf
    return acc_buf[:acc_elems], stats_buf[:stats_elems]


def _has_active_launch_hooks():
    enter = triton.knobs.runtime.launch_enter_hook
    if enter is not None:
        try:
            if enter.calls:
                return True
        except AttributeError:
            return True
    exit_hook = triton.knobs.runtime.launch_exit_hook
    if exit_hook is not None:
        try:
            return bool(exit_hook.calls)
        except AttributeError:
            return True
    return False


def _run_compiled_kernel(
    cache_key, jit_fn, grid, args, *, num_warps=4, num_stages=3, device=None, stream_id=None
):
    """Launch a cached CompiledKernel directly, bypassing JITFunction.run overhead."""
    if _has_active_launch_hooks():
        return jit_fn[grid](*args, num_warps=num_warps, num_stages=num_stages)
    entry = _FAST_KERNEL_CACHE.get(cache_key)
    if entry is None:
        ck = jit_fn.warmup(
            *args, grid=grid, num_warps=num_warps, num_stages=num_stages
        )
        ck._init_handles()
        run_fn = ck.run
        try:
            debug_enabled = bool(ck.metadata.debug_enabled)
        except AttributeError:
            debug_enabled = False
        direct_launch = (
            run_fn.global_scratch_size == 0
            and run_fn.profile_scratch_size == 0
            and not debug_enabled
        )
        entry = (
            ck,
            run_fn,
            ck.function,
            ck.packed_metadata,
            direct_launch,
            run_fn.launch_cooperative_grid,
            run_fn.launch_pdl,
        )
        _FAST_KERNEL_CACHE[cache_key] = entry
        if len(_FAST_KERNEL_CACHE) > _FAST_KERNEL_CACHE_MAXSIZE:
            _FAST_KERNEL_CACHE.popitem(last=False)
    else:
        _FAST_KERNEL_CACHE.move_to_end(cache_key)
    ck, run_fn, fn_handle, packed_meta, direct_launch, coop, pdl = entry
    stream = (
        torch_device_fn.current_stream(device).cuda_stream
        if stream_id is None
        else stream_id
    )
    gx = grid[0]
    gy = grid[1] if len(grid) > 1 else 1
    gz = grid[2] if len(grid) > 2 else 1
    if direct_launch:
        run_fn.launch(
            gx, gy, gz, stream, fn_handle, coop, pdl, None, None,
            packed_meta, None, None, None, *args
        )
    else:
        run_fn(gx, gy, gz, stream, fn_handle, packed_meta, None, None, None, *args)
    return ck


@triton.jit
def _decode_step(
    q,
    k_base,
    v_base,
    page_table_ptr,
    bid,
    block,
    k_len,
    k_row_stride,
    v_row_stride,
    k_batch_stride,
    page_table_batch_stride,
    acc,
    rowmax,
    rowsum,
    d: tl.constexpr,
    block_size: tl.constexpr,
    scale_log2: tl.constexpr,
    IS_PAGED: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASK_K: tl.constexpr,
    INDEX_INT64: tl.constexpr,
):
    cols = tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_K)
    indices = block * BLOCK_N + cols
    if IS_PAGED:
        physical = _paged_blockwise_cache_indices(
            block * BLOCK_N,
            cols,
            k_len,
            page_table_ptr + bid * page_table_batch_stride,
            block_size,
            k_batch_stride // k_row_stride,
            BLOCK_N,
            2,
            BOUNDARY_CHECK=MASK_K,
        )
    else:
        physical = indices.to(tl.int64) if INDEX_INT64 else indices
    k = tl.load(
        k_base + physical[None, :] * k_row_stride + dims[:, None],
        mask=(dims[:, None] < d) & ((indices[None, :] < k_len) | (not MASK_K)),
        other=0.0,
        eviction_policy="evict_first",
    )
    v = tl.load(
        v_base + physical[:, None] * v_row_stride + dims[None, :],
        mask=((indices[:, None] < k_len) | (not MASK_K)) & (dims[None, :] < d),
        other=0.0,
        eviction_policy="evict_first",
    )
    scores = tl.dot(q, k, out_dtype=tl.float32)
    if MASK_K:
        scores = tl.where(indices[None, :] < k_len, scores, float("-inf"))
    alpha, prob, rowmax, rowsum = _softmax_online_deferred(
        scores, rowmax, rowsum, softmax_scale_log2e=scale_log2, IS_BORDER=MASK_K
    )
    acc *= alpha[:, None]
    acc = tl.dot(prob.to(v_base.dtype.element_ty), v, acc, out_dtype=tl.float32)
    return acc, rowmax, rowsum


@triton.jit
def _decode_attention(
    q_ptr,
    k_ptr,
    v_ptr,
    page_table_ptr,
    q_bos,
    k_bos,
    k_len,
    bid,
    head_pid,
    n_min,
    n_max,
    q_row_stride,
    q_head_stride,
    k_row_stride,
    k_head_stride,
    v_row_stride,
    v_head_stride,
    k_batch_stride,
    page_table_batch_stride,
    ratio: tl.constexpr,
    d: tl.constexpr,
    block_size: tl.constexpr,
    scale_softmax: tl.constexpr,
    scale_log2: tl.constexpr,
    IS_PAGED: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_LSE: tl.constexpr = True,
    SINGLE_TILE: tl.constexpr = False,
    INDEX_INT64: tl.constexpr = False,
):
    rows = tl.arange(0, 16)
    dims = tl.arange(0, BLOCK_K)
    heads = head_pid * ratio + rows
    q = tl.load(
        q_ptr + q_bos * q_row_stride + heads[:, None] * q_head_stride + dims[None, :],
        mask=(rows[:, None] < ratio) & (dims[None, :] < d),
        other=0.0,
    )
    if IS_PAGED:
        k_base = k_ptr + head_pid * k_head_stride
        v_base = v_ptr + head_pid * v_head_stride
    else:
        # Dense K/V larger than 2**31 elements overflow int32 row offsets.
        k_row = tl.cast(k_bos, tl.int64) if INDEX_INT64 else k_bos
        k_base = k_ptr + k_row * k_row_stride + head_pid * k_head_stride
        v_base = v_ptr + k_row * v_row_stride + head_pid * v_head_stride
    rowmax = tl.full([16], float("-inf"), tl.float32)
    rowsum = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, BLOCK_K], tl.float32)
    if SINGLE_TILE:
        acc, rowmax, rowsum = _decode_step(
            q,
            k_base,
            v_base,
            page_table_ptr,
            bid,
            0,
            k_len,
            k_row_stride,
            v_row_stride,
            k_batch_stride,
            page_table_batch_stride,
            acc,
            rowmax,
            rowsum,
            d,
            block_size,
            scale_log2,
            IS_PAGED,
            BLOCK_K,
            BLOCK_N,
            True,
            INDEX_INT64,
        )
    else:
        # Process the possible boundary once; full blocks need no KV/page mask.
        dense_end = tl.minimum(n_max, k_len // BLOCK_N)
        if n_max > n_min and n_max > dense_end:
            acc, rowmax, rowsum = _decode_step(
                q,
                k_base,
                v_base,
                page_table_ptr,
                bid,
                n_max - 1,
                k_len,
                k_row_stride,
                v_row_stride,
                k_batch_stride,
                page_table_batch_stride,
                acc,
                rowmax,
                rowsum,
                d,
                block_size,
                scale_log2,
                IS_PAGED,
                BLOCK_K,
                BLOCK_N,
                True,
                INDEX_INT64,
            )
        # Dense D256 and wide-N D256 loads need fewer stages to avoid SMEM overflow.
        LOOP_STAGES: tl.constexpr = (
            1
            if not IS_PAGED
            else (2 if (BLOCK_K >= 256 and BLOCK_N >= 128) else 3)
        )
        for block in tl.range(
            dense_end - 1, n_min - 1, -1, num_stages=LOOP_STAGES
        ):
            acc, rowmax, rowsum = _decode_step(
                q,
                k_base,
                v_base,
                page_table_ptr,
                bid,
                block,
                k_len,
                k_row_stride,
                v_row_stride,
                k_batch_stride,
                page_table_batch_stride,
                acc,
                rowmax,
                rowsum,
                d,
                block_size,
                scale_log2,
                IS_PAGED,
                BLOCK_K,
                BLOCK_N,
                False,
                INDEX_INT64,
            )
    invalid = (rowsum == 0.0) | (rowsum != rowsum)
    acc *= tl.where(invalid, 1.0, 1.0 / rowsum)[:, None]
    lse = tl.full([16], 0.0, tl.float32)
    if COMPUTE_LSE:
        lse = tl.where(invalid, float("-inf"), rowmax * scale_softmax + tl.log(rowsum))
    return acc, lse


@triton.jit
def _combine_decode_splits(
    o_ptr,
    lse_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    q_bos,
    head_pid,
    o_row_stride,
    o_head_stride,
    total_q,
    split_count,
    h: tl.constexpr,
    ratio: tl.constexpr,
    d: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    # Four partials at a time bound register use independently of the split cap.
    INV_LN2: tl.constexpr = 1.4426950408889634
    heads = head_pid * ratio + tl.arange(0, triton.next_power_of_2(ratio))
    valid_heads = tl.arange(0, triton.next_power_of_2(ratio)) < ratio
    splits = tl.arange(0, triton.next_power_of_2(MAX_SPLITS))
    rows = (splits[None, :] * h + heads[:, None]) * total_q + q_bos
    lses = tl.load(
        partial_lse_ptr + rows,
        mask=valid_heads[:, None] & (splits[None, :] < split_count),
        other=float("-inf"),
        cache_modifier=".cg",
    )
    lse_max = tl.max(lses, 1)
    lse_safe = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    weights = tl.where(
        lses != float("-inf"),
        tl.math.exp2((lses - lse_safe[:, None]) * INV_LN2),
        0.0,
    )
    weight_sum = tl.sum(weights, 1)
    cols = tl.arange(0, BLOCK_K)
    acc = tl.zeros([triton.next_power_of_2(ratio), BLOCK_K], tl.float32)
    for group in range(tl.cdiv(split_count, 4)):
        part_ids = group * 4 + tl.arange(0, 4)
        part_rows = (part_ids[None, :] * h + heads[:, None]) * total_q + q_bos
        valid_parts = valid_heads[:, None] & (part_ids[None, :] < split_count)
        part_lses = tl.load(
            partial_lse_ptr + part_rows,
            mask=valid_parts,
            other=float("-inf"),
            cache_modifier=".cg",
        )
        weight = tl.where(
            part_lses != float("-inf"),
            tl.math.exp2((part_lses - lse_safe[:, None]) * INV_LN2),
            0.0,
        )
        parts = tl.load(
            partial_out_ptr + part_rows[:, :, None] * d + cols[None, None, :],
            mask=valid_parts[:, :, None] & (cols[None, None, :] < d),
            other=0.0,
            cache_modifier=".cg",
        )
        acc += tl.sum(parts * weight[:, :, None], 1)
    invalid = (weight_sum == 0.0) | (weight_sum != weight_sum)
    acc *= tl.where(invalid, 1.0, 1.0 / weight_sum)[:, None]
    output = (
        o_ptr + q_bos * o_row_stride + heads[:, None] * o_head_stride + cols[None, :]
    )
    tl.store(
        output,
        acc.to(o_ptr.dtype.element_ty),
        mask=valid_heads[:, None] & (cols[None, :] < d),
    )
    if STORE_LSE:
        tl.store(
            lse_ptr + heads * total_q + q_bos,
            tl.where(invalid, float("-inf"), lse_max + tl.log(weight_sum)),
            mask=valid_heads,
        )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("flash_attn_varlen_fa3_direct")
    or direct_configs(),
    prune_configs_by={"early_config_prune": prune_direct_configs},
    use_cuda_graph=True,
    rep=20,
    key=[
        "h",
        "hk",
        "d",
        "block_size",
        "is_paged",
        "is_causal",
        "is_local",
        "is_alibi",
        "is_s_aux",
        "seqlen_q",
        "TUNING_BATCH",
        "TUNING_K",
        "TUNING_Q",
        "DIRECT_SHAPE_BUCKET",
        "PACK_GQA",
        "BATCH_FIRST_GRID",
        "SINGLE_KV_TILE",
        "STORE_LSE",
        "RAGGED_SCHEDULER",
        "PAGED_GATHER_MODE",
        "PAGED_KV_NON_TMA",
        "MAX_SPLITS",
        "DECODE_POLICY_VERSION",
    ],
)
@triton.heuristics(
    values={
        "BLOCK_K": block_k,
    }
)
@triton.jit(
    do_not_specialize=[
        "k_batch_stride",
        "b",
        "bk",
        "seqlen_q",
        "seqlen_k",
        "total_q",
        "page_table_batch_stride",
        "TUNING_BATCH",
        "TUNING_K",
        "TUNING_Q",
    ]
)
def flash_varlen_fwd_v3_tle_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    softmax_lse_ptr,
    q_row_stride,
    k_row_stride,
    v_row_stride,
    q_head_stride,
    k_head_stride,
    v_head_stride,
    o_row_stride,
    o_head_stride,
    k_batch_stride,
    cu_seqlens_q_ptr,
    is_seqused_k: tl.constexpr,
    cu_seqlens_k_ptr,
    seqused_k_ptr,
    b,
    bk,
    h: tl.constexpr,
    hk: tl.constexpr,
    h_hk_ratio: tl.constexpr,
    seqlen_q,
    seqlen_k,
    d: tl.constexpr,
    is_softcap: tl.constexpr,
    softcap: tl.constexpr,
    scale_softmax: tl.constexpr,
    scale_softmax_log2: tl.constexpr,
    is_causal: tl.constexpr,
    is_local: tl.constexpr,
    window_size_left: tl.constexpr,
    window_size_right: tl.constexpr,
    is_paged: tl.constexpr,
    is_alibi: tl.constexpr,
    alibi_slopes_ptr,
    alibi_slopes_batch_stride: tl.constexpr,
    is_s_aux: tl.constexpr,
    s_aux_ptr,
    total_q,
    page_table_ptr,
    page_table_batch_stride,
    block_size: tl.constexpr,
    partial_out_ptr,
    partial_lse_ptr,
    split_counter_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DIRECT_SHAPE_BUCKET: tl.constexpr,
    PACK_GQA: tl.constexpr,
    BATCH_FIRST_GRID: tl.constexpr,
    SINGLE_KV_TILE: tl.constexpr,
    STORE_LSE: tl.constexpr,
    PAGED_KV_NON_TMA: tl.constexpr,
    RAGGED_SCHEDULER: tl.constexpr,
    HEADS_IN_L2: tl.constexpr,
    PAGED_GATHER_MODE: tl.constexpr = 2,
    MAX_SPLITS: tl.constexpr = 1,
    TUNING_BATCH=0,
    TUNING_K=0,
    TUNING_Q=0,
    DECODE_SHAPE_BUCKET=(),
    DECODE_POLICY_VERSION: tl.constexpr = 0,
    INDEX_INT64: tl.constexpr = False,
):
    tl.static_assert(PACK_GQA and BLOCK_M == 16 and h_hk_ratio <= 16 and MAX_SPLITS > 1)
    bid = tl.program_id(1)
    head_pid = tl.program_id(2) // MAX_SPLITS
    split_id = tl.program_id(2) % MAX_SPLITS
    q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
    q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
    if is_seqused_k:
        k_len = tl.load(seqused_k_ptr + bid).to(tl.int32)
        k_bos = 0
    else:
        k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
        k_len = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32) - k_bos
    split_count = tl.where(k_len < 1024, 1, tl.minimum(MAX_SPLITS, tl.cdiv(k_len, 128)))
    if q_bos < q_eos and split_id < split_count:
        rows = tl.arange(0, 16)
        dims = tl.arange(0, BLOCK_K)
        heads = head_pid * h_hk_ratio + rows
        valid = (rows[:, None] < h_hk_ratio) & (dims[None, :] < d)
        if k_len <= 1:
            # A graph's maximum can be a capacity, including during warmup.
            has_k = k_len > 0
            if is_paged:
                page = tl.load(
                    page_table_ptr + bid * page_table_batch_stride,
                    mask=has_k,
                    other=0,
                ).to(tl.int64)
                k_base = k_ptr + page * k_batch_stride + head_pid * k_head_stride
                v_base = v_ptr + page * k_batch_stride + head_pid * v_head_stride
            else:
                k_row = tl.cast(k_bos, tl.int64) if INDEX_INT64 else k_bos
                k_base = k_ptr + k_row * k_row_stride + head_pid * k_head_stride
                v_base = v_ptr + k_row * v_row_stride + head_pid * v_head_stride
            vval = tl.load(
                v_base + dims,
                mask=(dims < d) & has_k,
                other=0.0,
                eviction_policy="evict_first",
            )
            acc = tl.broadcast_to(vval[None, :].to(tl.float32), [16, BLOCK_K])
            lse = tl.full([16], float("-inf"), tl.float32)
            if STORE_LSE:
                q = tl.load(
                    q_ptr
                    + q_bos * q_row_stride
                    + heads[:, None] * q_head_stride
                    + dims[None, :],
                    mask=valid,
                    other=0.0,
                )
                kval = tl.load(
                    k_base + dims,
                    mask=(dims < d) & has_k,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                score = tl.sum(q.to(tl.float32) * kval[None, :].to(tl.float32), 1)
                lse = tl.where(has_k, score * scale_softmax, float("-inf"))
        elif k_len <= 64:
            acc, lse = _decode_attention(
                q_ptr,
                k_ptr,
                v_ptr,
                page_table_ptr,
                q_bos,
                k_bos,
                k_len,
                bid,
                head_pid,
                0,
                1,
                q_row_stride,
                q_head_stride,
                k_row_stride,
                k_head_stride,
                v_row_stride,
                v_head_stride,
                k_batch_stride,
                page_table_batch_stride,
                h_hk_ratio,
                d,
                block_size,
                scale_softmax,
                scale_softmax_log2,
                is_paged,
                BLOCK_K,
                64,
                STORE_LSE,
                True,
                INDEX_INT64=INDEX_INT64,
            )
        elif k_len <= 128:
            acc, lse = _decode_attention(
                q_ptr,
                k_ptr,
                v_ptr,
                page_table_ptr,
                q_bos,
                k_bos,
                k_len,
                bid,
                head_pid,
                0,
                1,
                q_row_stride,
                q_head_stride,
                k_row_stride,
                k_head_stride,
                v_row_stride,
                v_head_stride,
                k_batch_stride,
                page_table_batch_stride,
                h_hk_ratio,
                d,
                block_size,
                scale_softmax,
                scale_softmax_log2,
                is_paged,
                BLOCK_K,
                128,
                STORE_LSE,
                True,
                INDEX_INT64=INDEX_INT64,
            )
        elif k_len < 1024:
            acc, lse = _decode_attention(
                q_ptr,
                k_ptr,
                v_ptr,
                page_table_ptr,
                q_bos,
                k_bos,
                k_len,
                bid,
                head_pid,
                0,
                tl.cdiv(k_len, 128),
                q_row_stride,
                q_head_stride,
                k_row_stride,
                k_head_stride,
                v_row_stride,
                v_head_stride,
                k_batch_stride,
                page_table_batch_stride,
                h_hk_ratio,
                d,
                block_size,
                scale_softmax,
                scale_softmax_log2,
                is_paged,
                BLOCK_K,
                128,
                STORE_LSE,
                INDEX_INT64=INDEX_INT64,
            )
        else:
            n_min, n_max = _split_n_block_range(
                0, tl.cdiv(k_len, BLOCK_N), split_id, split_count
            )
            acc, lse = _decode_attention(
                q_ptr,
                k_ptr,
                v_ptr,
                page_table_ptr,
                q_bos,
                k_bos,
                k_len,
                bid,
                head_pid,
                n_min,
                n_max,
                q_row_stride,
                q_head_stride,
                k_row_stride,
                k_head_stride,
                v_row_stride,
                v_head_stride,
                k_batch_stride,
                page_table_batch_stride,
                h_hk_ratio,
                d,
                block_size,
                scale_softmax,
                scale_softmax_log2,
                is_paged,
                BLOCK_K,
                BLOCK_N,
                INDEX_INT64=INDEX_INT64,
            )
        if split_count == 1:
            output = (
                o_ptr
                + q_bos * o_row_stride
                + heads[:, None] * o_head_stride
                + dims[None, :]
            )
            tl.store(output, acc.to(o_ptr.dtype.element_ty), mask=valid)
            if STORE_LSE:
                tl.store(
                    softmax_lse_ptr + heads * total_q + q_bos,
                    lse,
                    mask=rows < h_hk_ratio,
                )
        else:
            part_rows = (split_id * h + heads) * total_q + q_bos
            tl.store(
                partial_out_ptr + part_rows[:, None] * d + dims[None, :],
                acc,
                mask=valid,
            )
            tl.store(partial_lse_ptr + part_rows, lse, mask=rows < h_hk_ratio)
            # All producer threads publish before the CTA's GPU-scope arrival.
            tl.debug_barrier()
            counter = split_counter_ptr + bid * hk + head_pid
            ticket = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
            if ticket == split_count - 1:
                _combine_decode_splits(
                    o_ptr,
                    softmax_lse_ptr,
                    partial_out_ptr,
                    partial_lse_ptr,
                    q_bos,
                    head_pid,
                    o_row_stride,
                    o_head_stride,
                    total_q,
                    split_count,
                    h,
                    h_hk_ratio,
                    d,
                    BLOCK_K,
                    MAX_SPLITS,
                    STORE_LSE,
                )
                tl.debug_barrier()
                tl.store(counter, 0)


@triton.jit(do_not_specialize=["numel"])
def _zero_decode_split_counters(counter_ptr, numel):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(counter_ptr + offsets, 0, mask=offsets < numel)


@triton.jit(
    do_not_specialize=[
        "table_stride",
        "total_q",
    ]
)
def _decode_page_tile(
    Q,
    K,
    V,
    Table,
    CuSeqlensQ,
    Length,
    Acc,
    Stats,
    Out,
    Lse,
    Counter,
    out_batch_stride,
    out_head_stride,
    q_batch_stride,
    q_head_stride,
    page_stride,
    token_stride,
    kv_head_stride,
    table_stride,
    total_q,
    HEADS: tl.constexpr,
    RATIO: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAGE: tl.constexpr,
    TILES: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    STORE_LSE: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    SINGLE_TILE_PER_SPLIT: tl.constexpr,
    TILE: tl.constexpr,
):
    tl.static_assert(RATIO <= 16 and (RATIO & (RATIO - 1)) == 0)
    kv_head = tl.program_id(0)
    tile = tl.program_id(1)
    batch = tl.program_id(2)
    q_bos = tl.load(CuSeqlensQ + batch).to(tl.int32)
    q_eos = tl.load(CuSeqlensQ + batch + 1).to(tl.int32)
    if q_bos < q_eos:
        dims = tl.arange(0, BLOCK_K)
        rows = tl.arange(0, 16)
        heads = kv_head * RATIO + rows
        length = tl.load(Length + batch)
        q = tl.load(
            Q
            + q_bos.to(tl.int64) * q_batch_stride
            + heads[:, None].to(tl.int64) * q_head_stride
            + dims[None, :],
            (rows < RATIO)[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        head_offset = kv_head.to(tl.int64) if WIDE_OFFSETS else kv_head
        if SINGLE_TILE_PER_SPLIT:
            token = tile * TILE + tl.arange(0, TILE)
            valid_tok = token < length
            page = tl.load(
                Table + batch.to(tl.int64) * table_stride + token // PAGE,
                valid_tok,
                other=0,
            )
            if WIDE_OFFSETS:
                page = page.to(tl.int64)
            row_in_page = token % PAGE
            if WIDE_OFFSETS:
                row_in_page = row_in_page.to(tl.int64)
            kv_offset = page * page_stride + row_in_page * token_stride
            kv_ptr = kv_offset[:, None] + head_offset * kv_head_stride + dims[None, :]
            k = tl.load(
                K + kv_ptr,
                valid_tok[:, None] & (dims[None, :] < DIM),
                other=0.0,
                eviction_policy="evict_first",
            )
            v = tl.load(
                V + kv_ptr,
                valid_tok[:, None] & (dims[None, :] < DIM),
                other=0.0,
                eviction_policy="evict_first",
            )
            score = tl.dot(q, tl.trans(k)) * SCALE_LOG2
            score = tl.where(valid_tok[None, :], score, float("-inf"))
            maximum = tl.max(score, 1)
            weight = tl.exp2(
                score - tl.where(maximum == float("-inf"), 0.0, maximum)[:, None]
            )
            acc = tl.dot(weight.to(v.dtype), v)
            rowsum = tl.sum(weight, 1)
        else:
            total_k_tiles = tl.cdiv(length, TILE)
            n_min, n_max = _split_n_block_range(0, total_k_tiles, tile, TILES)
            maximum = tl.full([16], float("-inf"), tl.float32)
            rowsum = tl.zeros([16], tl.float32)
            acc = tl.zeros([16, BLOCK_K], tl.float32)
            dense_end = tl.minimum(n_max, length // TILE)
            if n_max > n_min and n_max > dense_end:
                token = (n_max - 1) * TILE + tl.arange(0, TILE)
                valid_tok = token < length
                page = tl.load(
                    Table + batch.to(tl.int64) * table_stride + token // PAGE,
                    valid_tok,
                    other=0,
                )
                page = page.to(tl.int64) if WIDE_OFFSETS else page
                row_in_page = token % PAGE
                row_in_page = row_in_page.to(tl.int64) if WIDE_OFFSETS else row_in_page
                kv_offset = page * page_stride + row_in_page * token_stride
                kv_ptr = (
                    kv_offset[:, None] + head_offset * kv_head_stride + dims[None, :]
                )
                k = tl.load(
                    K + kv_ptr, valid_tok[:, None] & (dims[None, :] < DIM), other=0.0
                )
                v = tl.load(
                    V + kv_ptr, valid_tok[:, None] & (dims[None, :] < DIM), other=0.0
                )
                score = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                score = tl.where(valid_tok[None, :], score, float("-inf"))
                m_new = tl.maximum(maximum, tl.max(score, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(maximum - m_safe)
                weight = tl.math.exp2(score - m_safe[:, None])
                rowsum = rowsum * alpha + tl.sum(weight, 1)
                acc = acc * alpha[:, None]
                acc = tl.dot(weight.to(v.dtype), v, acc)
                maximum = m_new
            for k_tile in tl.range(n_min, dense_end, num_stages=3):
                token = k_tile * TILE + tl.arange(0, TILE)
                page = tl.load(
                    Table + batch.to(tl.int64) * table_stride + token // PAGE
                )
                page = page.to(tl.int64) if WIDE_OFFSETS else page
                row_in_page = token % PAGE
                row_in_page = row_in_page.to(tl.int64) if WIDE_OFFSETS else row_in_page
                kv_offset = page * page_stride + row_in_page * token_stride
                kv_ptr = (
                    kv_offset[:, None] + head_offset * kv_head_stride + dims[None, :]
                )
                k = (
                    tl.load(K + kv_ptr, dims[None, :] < DIM, other=0.0)
                    if DIM != BLOCK_K
                    else tl.load(K + kv_ptr)
                )
                v = (
                    tl.load(V + kv_ptr, dims[None, :] < DIM, other=0.0)
                    if DIM != BLOCK_K
                    else tl.load(V + kv_ptr)
                )
                score = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                m_new = tl.maximum(maximum, tl.max(score, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(maximum - m_safe)
                weight = tl.math.exp2(score - m_safe[:, None])
                rowsum = rowsum * alpha + tl.sum(weight, 1)
                acc = acc * alpha[:, None]
                acc = tl.dot(weight.to(v.dtype), v, acc)
                maximum = m_new

        part = (batch * HEADS + heads) * TILES + tile
        tl.store(
            Acc + part[:, None] * DIM + dims[None, :],
            acc,
            (rows < RATIO)[:, None] & (dims[None, :] < DIM),
        )
        tl.store(Stats + part, maximum, rows < RATIO)
        tl.store(
            Stats + tl.num_programs(2) * HEADS * TILES + part,
            rowsum,
            rows < RATIO,
        )

        # Publish all partials before the last CTA in this KV head reduces them.
        tl.debug_barrier()
        counter = Counter + batch * tl.num_programs(0) + kv_head
        ticket = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
        if ticket == TILES - 1:
            query_heads = kv_head * RATIO + tl.arange(0, RATIO)
            splits = tl.arange(0, triton.next_power_of_2(TILES))
            addr = (batch * HEADS + query_heads[:, None]) * TILES + splits[None, :]
            split_valid = splits < TILES
            maxima = tl.load(
                Stats + addr,
                split_valid[None, :],
                other=float("-inf"),
                cache_modifier=".cg",
            )
            top = tl.max(maxima, 1)
            weights = tl.exp2(
                maxima - tl.where(top == float("-inf"), 0.0, top)[:, None]
            )
            sums = tl.load(
                Stats + tl.num_programs(2) * HEADS * TILES + addr,
                split_valid[None, :],
                other=0.0,
                cache_modifier=".cg",
            )
            den = tl.sum(weights * sums, 1)
            accumulators = tl.load(
                Acc + addr[:, :, None] * DIM + dims[None, None, :],
                split_valid[None, :, None] & (dims[None, None, :] < DIM),
                other=0.0,
                cache_modifier=".cg",
            )
            result = (
                tl.sum(accumulators * weights[:, :, None], 1)
                / tl.where(den > 0, den, 1.0)[:, None]
            )
            tl.store(
                Out
                + q_bos.to(tl.int64) * out_batch_stride
                + query_heads[:, None].to(tl.int64) * out_head_stride
                + dims[None, :],
                result,
                dims[None, :] < DIM,
            )
            if STORE_LSE:
                tl.store(
                    Lse + query_heads * total_q + q_bos,
                    tl.where(
                        den > 0,
                        top * 0.6931471805599453 + tl.log(den),
                        float("-inf"),
                    ),
                )
            tl.debug_barrier()
            tl.store(counter, 0)


def launch_decode_page_tiles(
    q,
    k,
    v,
    table,
    cu_seqlens_q,
    lengths,
    out,
    lse,
    counter,
    tiles,
    scale,
    wide_offsets,
    single_tile_per_split,
    stream_id=None,
    capturing=None,
):
    """Compute one or more 128-token tiles per CTA and normalize once across KV splits."""
    total_q, heads, dim = q.shape
    batch = lengths.numel()
    kv_heads = k.size(2)
    acc_elems = batch * heads * tiles * dim
    stats_elems = 2 * batch * heads * tiles
    is_capturing = (
        torch_device_fn.is_current_stream_capturing()
        if capturing is None
        else capturing
    )
    if not is_capturing:
        if stream_id is None:
            stream_id = torch_device_fn.current_stream(q.device).cuda_stream
        acc, stats = _get_eager_partials(q.device, stream_id, acc_elems, stats_elems)
    else:
        acc = q.new_empty((batch, heads, tiles, dim), dtype=torch.float32)
        stats = q.new_empty((2, batch, heads, tiles), dtype=torch.float32)
    lse_arg = q if lse is None else lse
    block_k_val = triton.next_power_of_2(dim)
    scale_log2 = scale * 1.4426950408889634
    store_lse = lse is not None
    page = k.size(1)
    out_strides = out.stride()
    q_strides = q.stride()
    k_strides = k.stride()
    args = (
        q,
        k,
        v,
        table,
        cu_seqlens_q,
        lengths,
        acc,
        stats,
        out,
        lse_arg,
        counter,
        out_strides[0],
        out_strides[1],
        q_strides[0],
        q_strides[1],
        k_strides[0],
        k_strides[1],
        k_strides[2],
        table.stride(0),
        total_q,
        heads,
        heads // kv_heads,
        dim,
        block_k_val,
        page,
        tiles,
        scale_log2,
        store_lse,
        wide_offsets,
        single_tile_per_split,
        128,
    )
    align_mask = (
        ((q.data_ptr() & 15) == 0)
        | (((k.data_ptr() & 15) == 0) << 1)
        | (((v.data_ptr() & 15) == 0) << 2)
        | (((out.data_ptr() & 15) == 0) << 3)
        | (((lse_arg.data_ptr() & 15) == 0) << 4)
        | (((counter.data_ptr() & 15) == 0) << 5)
        | (((table.data_ptr() & 15) == 0) << 6)
        | (((cu_seqlens_q.data_ptr() & 15) == 0) << 7)
        | (((lengths.data_ptr() & 15) == 0) << 8)
        | (((acc.data_ptr() & 15) == 0) << 9)
        | (((stats.data_ptr() & 15) == 0) << 10)
    )
    stride_sig = (
        out_strides[0] == 1,
        (out_strides[0] & 15) == 0,
        out_strides[1] == 1,
        (out_strides[1] & 15) == 0,
        q_strides[0] == 1,
        (q_strides[0] & 15) == 0,
        q_strides[1] == 1,
        (q_strides[1] & 15) == 0,
        k_strides[0] == 1,
        (k_strides[0] & 15) == 0,
        k_strides[1] == 1,
        (k_strides[1] & 15) == 0,
        k_strides[2] == 1,
        (k_strides[2] & 15) == 0,
    )
    cache_key = (
        "decode_page_tile",
        q.device.index,
        q.dtype,
        heads,
        kv_heads,
        dim,
        page,
        tiles,
        scale_log2,
        store_lse,
        wide_offsets,
        single_tile_per_split,
        stride_sig,
        align_mask,
    )
    _run_compiled_kernel(
        cache_key,
        _decode_page_tile,
        (kv_heads, tiles, batch),
        args,
        num_warps=4,
        device=q.device,
        stream_id=stream_id,
    )


@triton.jit
def _fast_decode_paged_loop(
    q,
    K,
    V,
    Table,
    bid,
    kv_head,
    k_len,
    k_batch_stride,
    k_row_stride,
    k_head_stride,
    v_row_stride,
    v_head_stride,
    table_stride,
    dims,
    DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAGE: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    tok = tl.arange(0, PAGE)
    k_head_off = kv_head.to(tl.int64) if WIDE_OFFSETS else kv_head
    tok_off = tok.to(tl.int64) if WIDE_OFFSETS else tok
    m_i = tl.full([16], float("-inf"), tl.float32)
    l_i = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, BLOCK_K], tl.float32)
    dim_mask = dims[None, :] < DIM
    for p in tl.static_range(0, NUM_PAGES):
        if p * PAGE < k_len:
            page = tl.load(Table + bid.to(tl.int64) * table_stride + p).to(tl.int64)
            k_base = (
                K + page * k_batch_stride + tok_off[:, None] * k_row_stride
                + k_head_off * k_head_stride + dims[None, :]
            )
            v_base = (
                V + page * k_batch_stride + tok_off[:, None] * v_row_stride
                + k_head_off * v_head_stride + dims[None, :]
            )
            tok_idx = p * PAGE + tok
            tok_valid = tok_idx < k_len
            kv_mask = tok_valid[:, None] & dim_mask
            k = tl.load(k_base, mask=kv_mask, other=0.0, eviction_policy="evict_first")
            v = tl.load(v_base, mask=kv_mask, other=0.0, eviction_policy="evict_first")
            score = tl.where(tok_valid[None, :], tl.dot(q, tl.trans(k)) * SCALE_LOG2, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(score, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - m_safe)
            w = tl.math.exp2(score - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(w, 1)
            acc = acc * alpha[:, None] + tl.dot(w.to(v.dtype), v)
            m_i = m_new
    return acc, m_i, l_i


@triton.jit
def _store_fast_decode_out(
    Out,
    Lse,
    acc,
    maximum,
    rowsum,
    q_bos,
    out_row_stride,
    out_head_stride,
    heads,
    rows,
    dims,
    valid_q,
    total_q,
    RATIO: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    invalid = (rowsum == 0.0) | (rowsum != rowsum)
    acc = acc * tl.where(invalid, 1.0, 1.0 / rowsum)[:, None]
    tl.store(
        Out
        + q_bos.to(tl.int64) * out_row_stride
        + heads[:, None].to(tl.int64) * out_head_stride
        + dims[None, :],
        acc.to(Out.dtype.element_ty),
        mask=valid_q,
    )
    if STORE_LSE:
        lse = tl.where(
            invalid,
            float("-inf"),
            maximum * 0.6931471805599453 + tl.log(rowsum),
        )
        tl.store(Lse + heads * total_q + q_bos, lse, mask=rows < RATIO)


@triton.jit(
    do_not_specialize=[
        "table_stride",
        "total_q",
    ]
)
def _fast_decode_single_tile_kernel(
    Q,
    K,
    V,
    Table,
    CuSeqlensQ,
    CuSeqlensK,
    SequsedK,
    Out,
    Lse,
    q_row_stride,
    q_head_stride,
    k_batch_stride,
    k_row_stride,
    k_head_stride,
    v_row_stride,
    v_head_stride,
    out_row_stride,
    out_head_stride,
    table_stride,
    total_q,
    RATIO: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCALE_SOFTMAX: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    IS_PAGED: tl.constexpr,
    IS_SEQUSED_K: tl.constexpr,
    STORE_LSE: tl.constexpr,
    SINGLE_TOKEN_K: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    """Fast single-tile decode kernel for short-K (<=128) or K=1 batches."""
    tl.static_assert(RATIO <= 16)
    bid = tl.program_id(0)
    kv_head = tl.program_id(1)
    q_bos = tl.load(CuSeqlensQ + bid).to(tl.int32)
    q_eos = tl.load(CuSeqlensQ + bid + 1).to(tl.int32)
    if q_bos < q_eos:
        if IS_SEQUSED_K:
            k_len = tl.load(SequsedK + bid).to(tl.int32)
            k_bos = 0
        else:
            k_bos = tl.load(CuSeqlensK + bid).to(tl.int32)
            k_len = tl.load(CuSeqlensK + bid + 1).to(tl.int32) - k_bos
        ROW_CAP: tl.constexpr = 8 if (SINGLE_TOKEN_K and RATIO <= 8) else 16
        rows = tl.arange(0, ROW_CAP)
        dims = tl.arange(0, BLOCK_K)
        heads = kv_head * RATIO + rows
        valid_q = (rows[:, None] < RATIO) & (dims[None, :] < DIM)
        PAGED_LOOP: tl.constexpr = (
            IS_PAGED
            and (not SINGLE_TOKEN_K)
            and (BLOCK_N > PAGE)
            and (BLOCK_N % PAGE == 0)
            and (PAGE >= 16)
        )
        if SINGLE_TOKEN_K:
            has_k = k_len > 0
            if IS_PAGED:
                page = tl.load(
                    Table + bid.to(tl.int64) * table_stride, mask=has_k, other=0
                ).to(tl.int64)
                k_base = K + page * k_batch_stride + kv_head.to(tl.int64) * k_head_stride
                v_base = V + page * k_batch_stride + kv_head.to(tl.int64) * v_head_stride
            else:
                k_row = k_bos.to(tl.int64) if WIDE_OFFSETS else k_bos
                k_base = K + k_row * k_row_stride + kv_head * k_head_stride
                v_base = V + k_row * v_row_stride + kv_head * v_head_stride
            v_vec = tl.load(
                v_base + dims,
                mask=has_k & (dims < DIM),
                other=0.0,
                eviction_policy="evict_first",
            )
            acc = tl.broadcast_to(v_vec[None, :], [ROW_CAP, BLOCK_K])
            tl.store(
                Out
                + q_bos.to(tl.int64) * out_row_stride
                + heads[:, None].to(tl.int64) * out_head_stride
                + dims[None, :],
                acc,
                mask=valid_q,
            )
            if STORE_LSE:
                q = tl.load(
                    Q
                    + q_bos.to(tl.int64) * q_row_stride
                    + heads[:, None].to(tl.int64) * q_head_stride
                    + dims[None, :],
                    mask=valid_q,
                    other=0.0,
                )
                k_vec = tl.load(
                    k_base + dims,
                    mask=has_k & (dims < DIM),
                    other=0.0,
                    eviction_policy="evict_first",
                )
                score = tl.sum(q.to(tl.float32) * k_vec[None, :].to(tl.float32), 1)
                lse = tl.where(has_k, score * SCALE_SOFTMAX, float("-inf"))
                tl.store(Lse + heads * total_q + q_bos, lse, mask=rows < RATIO)
        elif PAGED_LOOP:
            q = tl.load(
                Q
                + q_bos.to(tl.int64) * q_row_stride
                + heads[:, None].to(tl.int64) * q_head_stride
                + dims[None, :],
                mask=valid_q,
                other=0.0,
            )
            acc, maximum, rowsum = _fast_decode_paged_loop(
                q, K, V, Table, bid, kv_head, k_len,
                k_batch_stride, k_row_stride, k_head_stride,
                v_row_stride, v_head_stride, table_stride, dims,
                DIM, BLOCK_K, PAGE, BLOCK_N // PAGE, SCALE_LOG2, WIDE_OFFSETS,
            )
            _store_fast_decode_out(
                Out, Lse, acc, maximum, rowsum, q_bos,
                out_row_stride, out_head_stride, heads, rows, dims, valid_q,
                total_q, RATIO, STORE_LSE,
            )
        else:
            q = tl.load(
                Q
                + q_bos.to(tl.int64) * q_row_stride
                + heads[:, None].to(tl.int64) * q_head_stride
                + dims[None, :],
                mask=valid_q,
                other=0.0,
            )
            cols = tl.arange(0, BLOCK_N)
            valid_tok = cols < k_len
            if IS_PAGED:
                page = tl.load(
                    Table + bid.to(tl.int64) * table_stride + cols // PAGE,
                    mask=valid_tok,
                    other=0,
                )
                page = page.to(tl.int64) if WIDE_OFFSETS else page
                row_in_page = cols % PAGE
                row_in_page = row_in_page.to(tl.int64) if WIDE_OFFSETS else row_in_page
                head_off = kv_head.to(tl.int64) if WIDE_OFFSETS else kv_head
                kv_off = page * k_batch_stride + row_in_page * k_row_stride
                k_ptrs = K + kv_off[:, None] + head_off * k_head_stride + dims[None, :]
                v_ptrs = V + kv_off[:, None] + head_off * v_head_stride + dims[None, :]
            else:
                k_row = k_bos.to(tl.int64) if WIDE_OFFSETS else k_bos
                c_idx = cols.to(tl.int64) if WIDE_OFFSETS else cols
                k_ptrs = (
                    K
                    + (k_row + c_idx[:, None]) * k_row_stride
                    + kv_head * k_head_stride
                    + dims[None, :]
                )
                v_ptrs = (
                    V
                    + (k_row + c_idx[:, None]) * v_row_stride
                    + kv_head * v_head_stride
                    + dims[None, :]
                )
            kv_mask = valid_tok[:, None] & (dims[None, :] < DIM)
            k = tl.load(
                k_ptrs, mask=kv_mask, other=0.0, eviction_policy="evict_first"
            )
            v = tl.load(
                v_ptrs, mask=kv_mask, other=0.0, eviction_policy="evict_first"
            )
            score = tl.dot(q, tl.trans(k)) * SCALE_LOG2
            score = tl.where(valid_tok[None, :], score, float("-inf"))
            maximum = tl.max(score, 1)
            m_safe = tl.where(maximum == float("-inf"), 0.0, maximum)
            weight = tl.math.exp2(score - m_safe[:, None])
            rowsum = tl.sum(weight, 1)
            acc = tl.dot(weight.to(v.dtype), v)
            _store_fast_decode_out(
                Out, Lse, acc, maximum, rowsum, q_bos,
                out_row_stride, out_head_stride, heads, rows, dims, valid_q,
                total_q, RATIO, STORE_LSE,
            )


def launch_fast_decode_single_tile(
    q,
    k,
    v,
    table,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_k,
    out,
    lse,
    batch_size,
    max_seqlen_k,
    scale,
    wide_offsets,
    stream_id=None,
):
    """Launch fast cached single-tile decode for max_seqlen_q == 1, max_seqlen_k <= 128."""
    total_q, heads, dim = q.shape
    is_paged = table is not None
    kv_heads = k.size(2) if is_paged else k.size(1)
    ratio = heads // kv_heads
    page = k.size(1) if is_paged else 1
    single_token_k = max_seqlen_k == 1
    block_n = (
        16
        if single_token_k
        else (32 if max_seqlen_k <= 32 else (64 if max_seqlen_k <= 64 else 128))
    )
    block_k_val = triton.next_power_of_2(dim)
    scale_log2 = scale * 1.4426950408889634
    store_lse = lse is not None
    lse_arg = q if lse is None else lse
    table_arg = cu_seqlens_q if table is None else table
    seq_k_arg = cu_seqlens_q if seqused_k is None else seqused_k
    k_strides = k.stride()
    v_strides = v.stride()
    q_strides = q.stride()
    out_strides = out.stride()
    k_batch_stride = k_strides[0] if is_paged else 0
    args = (
        q,
        k,
        v,
        table_arg,
        cu_seqlens_q,
        cu_seqlens_k,
        seq_k_arg,
        out,
        lse_arg,
        q_strides[-3],
        q_strides[-2],
        k_batch_stride,
        k_strides[-3],
        k_strides[-2],
        v_strides[-3],
        v_strides[-2],
        out_strides[-3],
        out_strides[-2],
        table_arg.stride(0),
        total_q,
        ratio,
        dim,
        block_k_val,
        page,
        block_n,
        scale,
        scale_log2,
        is_paged,
        seqused_k is not None,
        store_lse,
        single_token_k,
        wide_offsets,
    )
    align_mask = (
        ((q.data_ptr() & 15) == 0)
        | (((k.data_ptr() & 15) == 0) << 1)
        | (((v.data_ptr() & 15) == 0) << 2)
        | (((out.data_ptr() & 15) == 0) << 3)
        | (((lse_arg.data_ptr() & 15) == 0) << 4)
        | (((table_arg.data_ptr() & 15) == 0) << 5)
        | (((cu_seqlens_q.data_ptr() & 15) == 0) << 6)
        | (((cu_seqlens_k.data_ptr() & 15) == 0) << 7)
        | (((seq_k_arg.data_ptr() & 15) == 0) << 8)
    )
    stride_sig = (
        q_strides[-3] == 1,
        (q_strides[-3] & 15) == 0,
        q_strides[-2] == 1,
        (q_strides[-2] & 15) == 0,
        k_batch_stride == 1,
        (k_batch_stride & 15) == 0,
        k_strides[-3] == 1,
        (k_strides[-3] & 15) == 0,
        k_strides[-2] == 1,
        (k_strides[-2] & 15) == 0,
        v_strides[-3] == 1,
        (v_strides[-3] & 15) == 0,
        v_strides[-2] == 1,
        (v_strides[-2] & 15) == 0,
        out_strides[-3] == 1,
        (out_strides[-3] & 15) == 0,
        out_strides[-2] == 1,
        (out_strides[-2] & 15) == 0,
    )
    cache_key = (
        "fast_decode_single",
        q.device.index,
        q.dtype,
        ratio,
        dim,
        page,
        block_n,
        scale,
        is_paged,
        seqused_k is not None,
        store_lse,
        single_token_k,
        wide_offsets,
        stride_sig,
        align_mask,
    )
    num_warps = 2 if single_token_k else 4
    num_stages = 1 if single_token_k else 2
    _run_compiled_kernel(
        cache_key,
        _fast_decode_single_tile_kernel,
        (batch_size, kv_heads, 1),
        args,
        num_warps=num_warps,
        num_stages=num_stages,
        device=q.device,
        stream_id=stream_id,
    )


@triton.jit(
    do_not_specialize=[
        "table_stride",
        "total_q",
    ]
)
def _fast_short_q_split_kv_kernel(
    Q,
    K,
    V,
    Table,
    CuSeqlensQ,
    CuSeqlensK,
    SequsedK,
    Acc,
    Stats,
    Out,
    Lse,
    Counter,
    q_row_stride,
    q_head_stride,
    k_batch_stride,
    k_row_stride,
    k_head_stride,
    v_row_stride,
    v_head_stride,
    out_row_stride,
    out_head_stride,
    table_stride,
    total_q,
    RATIO: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_COUNT: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    IS_PAGED: tl.constexpr,
    IS_SEQUSED_K: tl.constexpr,
    STORE_LSE: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    """Fused Split-KV kernel with in-kernel atomic reduction for short-Q long-KV."""
    m_block = tl.program_id(0)
    kv_head = tl.program_id(1) // SPLIT_COUNT
    split_id = tl.program_id(1) % SPLIT_COUNT
    hk = tl.num_programs(1) // SPLIT_COUNT
    m_blocks = tl.num_programs(0)
    bid = tl.program_id(2)
    q_bos = tl.load(CuSeqlensQ + bid).to(tl.int32)
    q_eos = tl.load(CuSeqlensQ + bid + 1).to(tl.int32)
    q_len = q_eos - q_bos
    effective_q_len = q_len * RATIO
    if m_block * BLOCK_M < effective_q_len:
        if IS_SEQUSED_K:
            k_len = tl.load(SequsedK + bid).to(tl.int32)
            k_bos = 0
        else:
            k_bos = tl.load(CuSeqlensK + bid).to(tl.int32)
            k_len = tl.load(CuSeqlensK + bid + 1).to(tl.int32) - k_bos

        packed_rows = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        row_idx_q = packed_rows // RATIO
        heads = kv_head * RATIO + packed_rows % RATIO
        dims = tl.arange(0, BLOCK_K)
        valid_q = (packed_rows[:, None] < effective_q_len) & (dims[None, :] < DIM)
        q = tl.load(
            Q
            + (q_bos + row_idx_q[:, None]).to(tl.int64) * q_row_stride
            + heads[:, None].to(tl.int64) * q_head_stride
            + dims[None, :],
            mask=valid_q,
            other=0.0,
        )

        q_block_end = tl.cdiv((m_block + 1) * BLOCK_M, RATIO)
        q_block_start = (m_block * BLOCK_M) // RATIO
        total_k_tiles = tl.cdiv(k_len, BLOCK_N)
        if IS_CAUSAL:
            total_k_tiles = tl.minimum(
                total_k_tiles, tl.cdiv(q_block_end + k_len - q_len, BLOCK_N)
            )
        n_min, n_max = _split_n_block_range(0, total_k_tiles, split_id, SPLIT_COUNT)
        maximum = tl.full([BLOCK_M], float("-inf"), tl.float32)
        rowsum = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_K], tl.float32)

        if n_min < n_max:
            head_off = kv_head.to(tl.int64) if WIDE_OFFSETS else kv_head
            cols_local = tl.arange(0, BLOCK_N)
            if IS_CAUSAL:
                causal_full_end = tl.maximum(
                    0, (q_block_start + k_len - q_len + 1) // BLOCK_N
                )
                full_end = tl.minimum(n_max, causal_full_end)
            else:
                full_end = tl.minimum(n_max, k_len // BLOCK_N)

            for k_tile in tl.range(n_min, full_end, num_stages=3):
                col_idx = k_tile * BLOCK_N + cols_local
                if IS_PAGED:
                    cache_idx = _paged_blockwise_cache_indices(
                        k_tile * BLOCK_N,
                        cols_local,
                        k_len,
                        Table + bid.to(tl.int64) * table_stride,
                        PAGE,
                        k_batch_stride // k_row_stride,
                        BLOCK_N,
                        1,
                        BOUNDARY_CHECK=False,
                    )
                    kv_off = cache_idx * k_row_stride
                    k_ptrs = (
                        K + kv_off[:, None] + head_off * k_head_stride + dims[None, :]
                    )
                    v_ptrs = (
                        V + kv_off[:, None] + head_off * v_head_stride + dims[None, :]
                    )
                else:
                    k_row = k_bos.to(tl.int64) if WIDE_OFFSETS else k_bos
                    c_idx = col_idx.to(tl.int64) if WIDE_OFFSETS else col_idx
                    k_ptrs = (
                        K
                        + (k_row + c_idx[:, None]) * k_row_stride
                        + head_off * k_head_stride
                        + dims[None, :]
                    )
                    v_ptrs = (
                        V
                        + (k_row + c_idx[:, None]) * v_row_stride
                        + head_off * v_head_stride
                        + dims[None, :]
                    )
                k = (
                    tl.load(k_ptrs, mask=dims[None, :] < DIM, other=0.0)
                    if DIM != BLOCK_K
                    else tl.load(k_ptrs)
                )
                v = (
                    tl.load(v_ptrs, mask=dims[None, :] < DIM, other=0.0)
                    if DIM != BLOCK_K
                    else tl.load(v_ptrs)
                )
                score = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                m_new = tl.maximum(maximum, tl.max(score, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(maximum - m_safe)
                weight = tl.math.exp2(score - m_safe[:, None])
                rowsum = rowsum * alpha + tl.sum(weight, 1)
                acc = acc * alpha[:, None]
                acc = tl.dot(weight.to(v.dtype), v, acc)
                maximum = m_new

            border_start = tl.maximum(n_min, full_end)
            for k_tile in tl.range(border_start, n_max, num_stages=2):
                col_idx = k_tile * BLOCK_N + cols_local
                valid_tok = col_idx < k_len
                if IS_PAGED:
                    cache_idx = _paged_blockwise_cache_indices(
                        k_tile * BLOCK_N,
                        cols_local,
                        k_len,
                        Table + bid.to(tl.int64) * table_stride,
                        PAGE,
                        k_batch_stride // k_row_stride,
                        BLOCK_N,
                        1,
                        BOUNDARY_CHECK=True,
                    )
                    kv_off = cache_idx * k_row_stride
                    k_ptrs = (
                        K + kv_off[:, None] + head_off * k_head_stride + dims[None, :]
                    )
                    v_ptrs = (
                        V + kv_off[:, None] + head_off * v_head_stride + dims[None, :]
                    )
                else:
                    k_row = k_bos.to(tl.int64) if WIDE_OFFSETS else k_bos
                    c_idx = col_idx.to(tl.int64) if WIDE_OFFSETS else col_idx
                    k_ptrs = (
                        K
                        + (k_row + c_idx[:, None]) * k_row_stride
                        + head_off * k_head_stride
                        + dims[None, :]
                    )
                    v_ptrs = (
                        V
                        + (k_row + c_idx[:, None]) * v_row_stride
                        + head_off * v_head_stride
                        + dims[None, :]
                    )
                kv_mask = valid_tok[:, None] & (dims[None, :] < DIM)
                k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                score = tl.dot(q, tl.trans(k)) * SCALE_LOG2
                if IS_CAUSAL:
                    col_limit = row_idx_q + k_len - q_len
                    score_mask = valid_tok[None, :] & (
                        col_idx[None, :] <= col_limit[:, None]
                    )
                else:
                    score_mask = valid_tok[None, :]
                score = tl.where(score_mask, score, float("-inf"))
                m_new = tl.maximum(maximum, tl.max(score, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(maximum - m_safe)
                weight = tl.math.exp2(score - m_safe[:, None])
                rowsum = rowsum * alpha + tl.sum(weight, 1)
                acc = acc * alpha[:, None]
                acc = tl.dot(weight.to(v.dtype), v, acc)
                maximum = m_new

        unit_id = (bid * hk + kv_head) * m_blocks + m_block
        slot_idx = unit_id * SPLIT_COUNT + split_id
        local_rows = tl.arange(0, BLOCK_M)
        part_base = slot_idx * BLOCK_M + local_rows
        tl.store(
            Acc + part_base[:, None] * DIM + dims[None, :],
            acc,
            mask=dims[None, :] < DIM,
        )
        tl.store(Stats + part_base, maximum)
        tl.store(
            Stats + tl.num_programs(2) * hk * m_blocks * SPLIT_COUNT * BLOCK_M + part_base,
            rowsum,
        )

        tl.debug_barrier()
        counter = Counter + unit_id
        ticket = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
        if ticket == SPLIT_COUNT - 1:
            base_slot = unit_id * SPLIT_COUNT
            splits = tl.arange(0, SPLIT_COUNT)
            stats_addrs = (base_slot + splits[None, :]) * BLOCK_M + local_rows[:, None]
            maxima = tl.load(Stats + stats_addrs, cache_modifier=".cg")
            top = tl.max(maxima, 1)
            top_safe = tl.where(top == float("-inf"), 0.0, top)
            weights_all = tl.exp2(maxima - top_safe[:, None])
            sums_all = tl.load(
                Stats
                + tl.num_programs(2) * hk * m_blocks * SPLIT_COUNT * BLOCK_M
                + stats_addrs,
                cache_modifier=".cg",
            )
            den = tl.sum(weights_all * sums_all, 1)

            final_acc = tl.zeros([BLOCK_M, BLOCK_K], tl.float32)
            for s in range(0, SPLIT_COUNT):
                s_base = (base_slot + s) * BLOCK_M + local_rows
                s_max = tl.load(Stats + s_base, cache_modifier=".cg")
                s_w = tl.exp2(s_max - top_safe)
                s_acc = tl.load(
                    Acc + s_base[:, None] * DIM + dims[None, :],
                    mask=dims[None, :] < DIM,
                    other=0.0,
                    cache_modifier=".cg",
                )
                final_acc += s_acc * s_w[:, None]

            final_acc = final_acc / tl.where(den > 0.0, den, 1.0)[:, None]
            tl.store(
                Out
                + (q_bos + row_idx_q[:, None]).to(tl.int64) * out_row_stride
                + heads[:, None].to(tl.int64) * out_head_stride
                + dims[None, :],
                final_acc.to(Out.dtype.element_ty),
                mask=valid_q,
            )
            if STORE_LSE:
                lse_vals = tl.where(
                    den > 0.0,
                    top * 0.6931471805599453 + tl.log(den),
                    float("-inf"),
                )
                tl.store(
                    Lse + heads * total_q + q_bos + row_idx_q,
                    lse_vals,
                    mask=packed_rows < effective_q_len,
                )
            tl.debug_barrier()
            tl.store(counter, 0)


def launch_fast_short_q_split_kv(
    q,
    k,
    v,
    table,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_k,
    out,
    lse,
    counter,
    batch_size,
    max_seqlen_q,
    max_seqlen_k,
    split_count,
    scale,
    is_causal,
    wide_offsets,
    stream_id=None,
    capturing=None,
):
    """Launch fused Split-KV kernel for short-Q (<=64) long-KV batches."""
    total_q, heads, dim = q.shape
    is_paged = table is not None
    kv_heads = k.size(2) if is_paged else k.size(1)
    ratio = heads // kv_heads
    page = k.size(1) if is_paged else 1
    block_m = max(16, triton.next_power_of_2(max_seqlen_q * ratio))
    m_blocks = 1
    block_n = 64
    block_k_val = triton.next_power_of_2(dim)
    scale_log2 = scale * 1.4426950408889634
    store_lse = lse is not None
    lse_arg = q if lse is None else lse
    table_arg = cu_seqlens_q if table is None else table
    seq_k_arg = cu_seqlens_q if seqused_k is None else seqused_k
    k_batch_stride = k.stride(0) if is_paged else 0
    acc_elems = batch_size * kv_heads * m_blocks * split_count * block_m * dim
    stats_elems = 2 * batch_size * kv_heads * m_blocks * split_count * block_m
    is_capturing = (
        torch_device_fn.is_current_stream_capturing()
        if capturing is None
        else capturing
    )
    if not is_capturing:
        if stream_id is None:
            stream_id = torch_device_fn.current_stream(q.device).cuda_stream
        acc, stats = _get_eager_partials(q.device, stream_id, acc_elems, stats_elems)
    else:
        acc = q.new_empty(
            (batch_size, kv_heads, m_blocks, split_count, block_m, dim),
            dtype=torch.float32,
        )
        stats = q.new_empty(
            (2, batch_size, kv_heads, m_blocks, split_count, block_m),
            dtype=torch.float32,
        )
    args = (
        q,
        k,
        v,
        table_arg,
        cu_seqlens_q,
        cu_seqlens_k,
        seq_k_arg,
        acc,
        stats,
        out,
        lse_arg,
        counter,
        q.stride(-3),
        q.stride(-2),
        k_batch_stride,
        k.stride(-3),
        k.stride(-2),
        v.stride(-3),
        v.stride(-2),
        out.stride(-3),
        out.stride(-2),
        table_arg.stride(0),
        total_q,
        ratio,
        dim,
        block_k_val,
        page,
        block_m,
        block_n,
        split_count,
        scale_log2,
        is_causal,
        is_paged,
        seqused_k is not None,
        store_lse,
        wide_offsets,
    )
    align_mask = (
        ((q.data_ptr() & 15) == 0)
        | (((k.data_ptr() & 15) == 0) << 1)
        | (((v.data_ptr() & 15) == 0) << 2)
        | (((out.data_ptr() & 15) == 0) << 3)
        | (((lse_arg.data_ptr() & 15) == 0) << 4)
        | (((counter.data_ptr() & 15) == 0) << 5)
        | (((table_arg.data_ptr() & 15) == 0) << 6)
        | (((cu_seqlens_q.data_ptr() & 15) == 0) << 7)
        | (((cu_seqlens_k.data_ptr() & 15) == 0) << 8)
        | (((seq_k_arg.data_ptr() & 15) == 0) << 9)
        | (((acc.data_ptr() & 15) == 0) << 10)
        | (((stats.data_ptr() & 15) == 0) << 11)
    )
    stride_sig = (
        q.stride(-3) == 1,
        (q.stride(-3) & 15) == 0,
        q.stride(-2) == 1,
        (q.stride(-2) & 15) == 0,
        k_batch_stride == 1,
        (k_batch_stride & 15) == 0,
        k.stride(-3) == 1,
        (k.stride(-3) & 15) == 0,
        k.stride(-2) == 1,
        (k.stride(-2) & 15) == 0,
        v.stride(-3) == 1,
        (v.stride(-3) & 15) == 0,
        v.stride(-2) == 1,
        (v.stride(-2) & 15) == 0,
        out.stride(-3) == 1,
        (out.stride(-3) & 15) == 0,
        out.stride(-2) == 1,
        (out.stride(-2) & 15) == 0,
    )
    cache_key = (
        "fast_short_q_split_kv",
        q.device.index,
        q.dtype,
        ratio,
        dim,
        page,
        block_m,
        block_n,
        split_count,
        scale_log2,
        is_causal,
        is_paged,
        seqused_k is not None,
        store_lse,
        wide_offsets,
        stride_sig,
        align_mask,
    )
    num_warps = 8 if (block_m >= 64 and dim >= 256) else 4
    _run_compiled_kernel(
        cache_key,
        _fast_short_q_split_kv_kernel,
        (m_blocks, kv_heads * split_count, batch_size),
        args,
        num_warps=num_warps,
        num_stages=2,
        device=q.device,
        stream_id=stream_id,
    )
