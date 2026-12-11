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

"""Persistent ping-pong kernel for the Hopper FA3 long-sequence family."""

from collections import OrderedDict

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.common import (
    _apply_alibi_v3,
    _apply_mask_v3,
    _apply_softcap_v3,
    _buf_phase_tle,
    _copy_dense_kv_tma_tile_to_pipe,
    _copy_dense_tile_to_smem,
    _copy_packed_gqa_tile_to_smem,
    _copy_paged_kv_tile_to_pipe,
    _copy_paged_kv_tma_tile_to_pipe,
    _merge_attention_sink,
    _paged_blockwise_cache_indices,
    _paged_tile_cache_state,
    _persistent_tile_coords,
    _ragged_persistent_split_tile_coords,
    _ragged_persistent_tile_coords,
    _reset_scheduler_counter,
    _softmax_online_deferred,
    _split_n_block_range,
    _store_packed_gqa_tile_from_regs,
    tle,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.config import (
    PERSISTENT_AUTOTUNE_POLICY_VERSION,
    block_k,
    config_smem_bytes,
    make_persistent_config,
    padded_head_dim,
    persistent_configs,
    persistent_launch_plan,
    prune_persistent_configs,
    select_sm_count_profile,
    select_stable_config,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.decode import (
    _run_compiled_kernel,
)
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.libentry import LibTuner


@LibTuner.register_policy("fa3_persistent_stable")
def _stable_persistent_policy(bench_fn, configs, args, kwargs):
    """Benchmark every candidate and avoid caching a noisy compact-N loss."""

    timings = {config: bench_fn(config) for config in configs}
    return select_stable_config(timings), timings


_PERSISTENT_AUTOTUNE_KEYS = (
    "b",
    "h",
    "hk",
    "d",
    "block_size",
    "is_paged",
    "is_seqused_k",
    "is_causal",
    "is_local",
    "window_size_left",
    "window_size_right",
    "is_alibi",
    "is_softcap",
    "is_s_aux",
    "seqlen_q",
    "seqlen_k",
    "total_q",
    "PAGED_GATHER_MODE",
    "PAGED_KV_NON_TMA",
    "PACK_GQA",
    "RAGGED_SCHEDULER",
    "HEADS_IN_L2",
    "DYNAMIC_SCHEDULER",
    "SPLIT_KV",
    "MAX_SPLITS",
    "EXPLICIT_SPLIT_K_CHUNK",
    "STORE_LSE",
    "PAGED_PREFILL_PROFILE",
    "SM_COUNT_PROFILE",
    "AUTOTUNE_POLICY_VERSION",
)
_PERSISTENT_AUTOTUNE_STRATEGY = tuple(
    "align32" if key in {"seqlen_q", "seqlen_k", "total_q"} else "default"
    for key in _PERSISTENT_AUTOTUNE_KEYS
)

_PERSISTENT_OPTIONAL_META_DEFAULTS = {
    "RESCALE_O_BEFORE_PV": False,
    "EARLY_CAST_P": False,
}


def _normalize_persistent_config_schema(configs):
    """Give every config the same SQL-persisted optional-meta schema.

    The YAML loader omits false-valued optional metadata while specialized
    candidates carry the corresponding true/false fields explicitly. A
    LibTuner best-config table has one value-column schema for the whole
    Cartesian config set, so whichever family tunes first must not determine
    a narrower table that later candidates cannot be written to.

    ACTIVE_WGMMA_N is inferred for every config because old tuned/YAML rows
    predate that required kernel meta.  Other optional fields are materialized
    only when at least one config in this search set uses them.
    """

    configs = list(configs)
    for config in configs:
        kwargs = config.kwargs
        if "ACTIVE_WGMMA_N" not in kwargs:
            kwargs["ACTIVE_WGMMA_N"] = kwargs["BLOCK_N"]
    active_defaults = {
        name: default
        for name, default in _PERSISTENT_OPTIONAL_META_DEFAULTS.items()
        if any(name in config.kwargs for config in configs)
    }
    for config in configs:
        for name, default in active_defaults.items():
            config.kwargs.setdefault(name, default)
    return configs


def _persistent_configs():
    configs = runtime.get_tuned_config("flash_attn_varlen_fa3_persistent")
    return _normalize_persistent_config_schema(configs or persistent_configs())


@triton.jit
def _flash_varlen_fwd_v3_tle_persistent_producer(
    q_ptr,
    k_ptr,
    v_ptr,
    q_row_stride,
    k_row_stride,
    v_row_stride,
    q_head_stride,
    k_head_stride,
    v_head_stride,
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
    is_causal: tl.constexpr,
    is_local: tl.constexpr,
    window_size_left: tl.constexpr,
    window_size_right: tl.constexpr,
    is_paged: tl.constexpr,
    page_table_ptr,
    page_table_batch_stride: tl.constexpr,
    block_size: tl.constexpr,
    page_stride_rows,
    host_q_desc,
    host_k_desc,
    host_v_desc,
    STAGED_KV: tl.constexpr,
    HOST_Q: tl.constexpr,
    stage_offsets_ptr,
    short_q_offsets_ptr,
    SELECTIVE_STAGE_MODE: tl.constexpr,
    q_smem,
    q_writer0,
    k_writer,
    v_writer,
    q_empties,
    q_fulls,
    q_fulls_manual,
    scheduler_counter_ptr,
    scheduler_state,
    scheduler_empty,
    scheduler_full,
    BLOCK_M: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
    ACTIVE_WGMMA_N: tl.constexpr,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_MMA_GROUPS: tl.constexpr,
    BM_SPLIT: tl.constexpr,
    USE_TMA_QO: tl.constexpr,
    Q_PIPE_ASYNC: tl.constexpr,
    PAGED_KV_NON_TMA: tl.constexpr,
    STAGGER_KV: tl.constexpr,
    PACK_GQA: tl.constexpr,
    RAGGED_SCHEDULER: tl.constexpr,
    HEADS_IN_L2: tl.constexpr,
    DYNAMIC_SCHEDULER: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    EXPLICIT_SPLIT_K_CHUNK: tl.constexpr,
):
    prog_id = tl.program_id(0)
    num_progs = tl.num_programs(0)
    pack_factor: tl.constexpr = h_hk_ratio if PACK_GQA else 1
    effective_heads: tl.constexpr = hk if PACK_GQA else h
    num_pid_m = tl.cdiv(seqlen_q * pack_factor, BLOCK_M)
    total_tiles = num_pid_m * b * effective_heads

    tile_idx = prog_id
    tile_count = 0
    q1_tile_count = 0
    accum_cnt_kv = 0
    VECTOR_PAGES: tl.constexpr = (
        HOST_Q and block_size == 16 and (ACTIVE_WGMMA_N == 64 or ACTIVE_WGMMA_N == 128)
    )
    if SPLIT_KV:
        (
            m_block,
            bid,
            hid,
            split_id,
            split_count,
            work_valid,
        ) = _ragged_persistent_split_tile_coords(
            tile_idx,
            cu_seqlens_q_ptr,
            seqused_k_ptr,
            b,
            effective_heads,
            BLOCK_M,
            MAX_SPLITS,
            pack_factor,
            HEADS_IN_L2,
            EXPLICIT_SPLIT_K_CHUNK,
            STAGE_FILTER=SELECTIVE_STAGE_MODE,
            stage_offsets_ptr=stage_offsets_ptr,
            short_q_offsets_ptr=short_q_offsets_ptr,
        )
    elif RAGGED_SCHEDULER:
        m_block, bid, hid, work_valid = _ragged_persistent_tile_coords(
            tile_idx,
            cu_seqlens_q_ptr,
            b,
            effective_heads,
            BLOCK_M,
            pack_factor,
            HEADS_IN_L2,
            STAGE_FILTER=SELECTIVE_STAGE_MODE,
            stage_offsets_ptr=stage_offsets_ptr,
        )
    else:
        m_block, bid, hid = _persistent_tile_coords(
            tile_idx,
            num_pid_m,
            b,
            effective_heads,
            HEADS_IN_L2,
        )
        work_valid = tile_idx < total_tiles
    while work_valid:
        q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
        q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
        q_len = q_eos - q_bos
        q_offset = q_bos * q_row_stride

        if is_seqused_k:
            k_len = tl.load(seqused_k_ptr + bid).to(tl.int32)
            if SELECTIVE_STAGE_MODE == 1:
                k_bos = tl.load(stage_offsets_ptr + bid).to(tl.int32)
            else:
                k_bos = bid * seqlen_k if STAGED_KV else 0
        else:
            k_eos = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32)
            k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
            k_len = k_eos - k_bos
        effective_q_len = q_len * pack_factor
        valid_q_tile = m_block * BLOCK_M < effective_q_len
        if valid_q_tile:
            q_block_start = (m_block * BLOCK_M) // pack_factor
            q_block_end = tl.cdiv((m_block + 1) * BLOCK_M, pack_factor)
            if is_local:
                n_block_min = tl.maximum(
                    0,
                    (q_block_start + k_len - q_len - window_size_left)
                    // ACTIVE_WGMMA_N,
                )
            else:
                n_block_min = 0

            n_block_max = tl.cdiv(k_len, ACTIVE_WGMMA_N)
            if is_causal or is_local:
                n_block_max = tl.minimum(
                    n_block_max,
                    tl.cdiv(
                        q_block_end + k_len - q_len + window_size_right,
                        ACTIVE_WGMMA_N,
                    ),
                )
            if SPLIT_KV:
                n_block_min, n_block_max = _split_n_block_range(
                    n_block_min,
                    n_block_max,
                    split_id,
                    split_count,
                )

            if n_block_min < n_block_max:
                if PACK_GQA:
                    kv_head = hid
                    q_base = q_ptr + q_offset
                else:
                    kv_head = hid // h_hk_ratio
                    q_base = q_ptr + q_offset + hid * q_head_stride
                if is_paged:
                    page_table_ptr_b = page_table_ptr + bid * page_table_batch_stride
                    k_base = k_ptr + kv_head * k_head_stride
                    v_base = v_ptr + kv_head * v_head_stride
                else:
                    # Widen the first-token row before scaling: dense K/V larger
                    # than 2**31 elements overflow int32 offsets.
                    k_row = tl.cast(k_bos, tl.int64)
                    k_base = k_ptr + k_row * k_row_stride + kv_head * k_head_stride
                    v_base = v_ptr + k_row * v_row_stride + kv_head * v_head_stride

                if USE_TMA_QO:
                    if HOST_Q:
                        q_desc = host_q_desc
                    elif PACK_GQA:
                        q_desc = tl.make_tensor_descriptor(
                            base=q_base,
                            shape=[q_len, h, d],
                            strides=[q_row_stride, q_head_stride, 1],
                            block_shape=[
                                BM_SPLIT // h_hk_ratio,
                                h_hk_ratio,
                                HEAD_DIM_PADDED,
                            ],
                        )
                    else:
                        q_desc = tl.make_tensor_descriptor(
                            base=q_base,
                            shape=[q_len, d],
                            strides=[q_row_stride, 1],
                            block_shape=[BM_SPLIT, HEAD_DIM_PADDED],
                        )
                USE_HOST_KV_DESC: tl.constexpr = STAGED_KV and ACTIVE_WGMMA_N == (
                    64 if d == 256 else 128
                )
                USE_HOST_FLAT_KV: tl.constexpr = (
                    SELECTIVE_STAGE_MODE == 1 and USE_HOST_KV_DESC
                )
                if is_paged and (not PAGED_KV_NON_TMA):
                    k_desc = tl.make_tensor_descriptor(
                        base=k_base,
                        shape=[bk, block_size, d],
                        strides=[page_stride_rows * k_row_stride, k_row_stride, 1],
                        block_shape=[1, ACTIVE_WGMMA_N, HEAD_DIM_PADDED],
                    )
                    v_desc = tl.make_tensor_descriptor(
                        base=v_base,
                        shape=[bk, block_size, d],
                        strides=[page_stride_rows * v_row_stride, v_row_stride, 1],
                        block_shape=[1, ACTIVE_WGMMA_N, HEAD_DIM_PADDED],
                    )
                elif USE_HOST_KV_DESC:
                    k_desc = host_k_desc
                    v_desc = host_v_desc
                elif not is_paged:
                    k_desc = tl.make_tensor_descriptor(
                        base=k_base,
                        shape=[k_len, d],
                        strides=[k_row_stride, 1],
                        block_shape=[ACTIVE_WGMMA_N, HEAD_DIM_PADDED],
                    )
                    v_desc = tl.make_tensor_descriptor(
                        base=v_base,
                        shape=[k_len, d],
                        strides=[v_row_stride, 1],
                        block_shape=[ACTIVE_WGMMA_N, HEAD_DIM_PADDED],
                    )

                q_buf, q_phase_idx = _buf_phase_tle(tile_count, NUM_BUFFERS_Q)
                q0_idx = q_buf
                cid1_active = (m_block * BLOCK_M + BM_SPLIT) < effective_q_len

                if USE_TMA_QO:
                    tle.gpu.barrier_wait(q_empties[q0_idx], phaseIdx=q_phase_idx)
                    if PACK_GQA:
                        q0_packed_smem = q_smem.slot(q0_idx).reshape(
                            [
                                BM_SPLIT // h_hk_ratio,
                                h_hk_ratio,
                                HEAD_DIM_PADDED,
                            ]
                        )
                        tle.gpu.copy(
                            q_desc,
                            q0_packed_smem,
                            [
                                BM_SPLIT // h_hk_ratio,
                                h_hk_ratio,
                                HEAD_DIM_PADDED,
                            ],
                            [
                                (q_bos if HOST_Q else 0)
                                + m_block * BLOCK_M // h_hk_ratio,
                                kv_head * h_hk_ratio,
                                0,
                            ],
                            barrier=q_fulls[q0_idx],
                        )
                    else:
                        tle.gpu.copy(
                            q_desc,
                            q_smem.slot(q0_idx),
                            [BM_SPLIT, HEAD_DIM_PADDED],
                            [m_block * BLOCK_M, 0],
                            barrier=q_fulls[q0_idx],
                        )
                elif NUM_MMA_GROUPS == 1 and Q_PIPE_ASYNC:
                    q_slot = q_writer0.acquire(tile_count)
                    if PACK_GQA:
                        _copy_packed_gqa_tile_to_smem(
                            q_ptr,
                            q_offset,
                            q_row_stride,
                            q_head_stride,
                            kv_head,
                            q_slot.q,
                            m_block * BLOCK_M,
                            q_len,
                            d,
                            h_hk_ratio,
                            BM_SPLIT,
                            HEAD_DIM_PADDED,
                        )
                    else:
                        _copy_dense_tile_to_smem(
                            q_base,
                            q_row_stride,
                            q_slot.q,
                            m_block * BLOCK_M,
                            q_len,
                            d,
                            BM_SPLIT,
                            HEAD_DIM_PADDED,
                        )
                    q_writer0.commit(tile_count)
                elif PACK_GQA:
                    tle.gpu.barrier_wait(q_empties[q0_idx], phaseIdx=q_phase_idx)
                    _copy_packed_gqa_tile_to_smem(
                        q_ptr,
                        q_offset,
                        q_row_stride,
                        q_head_stride,
                        kv_head,
                        q_smem.slot(q0_idx),
                        m_block * BLOCK_M,
                        q_len,
                        d,
                        h_hk_ratio,
                        BM_SPLIT,
                        HEAD_DIM_PADDED,
                    )
                    tle.gpu.barrier_arrive(q_fulls_manual[q0_idx], phaseIdx=q_phase_idx)
                else:
                    tle.gpu.barrier_wait(q_empties[q0_idx], phaseIdx=q_phase_idx)
                    _copy_dense_tile_to_smem(
                        q_base,
                        q_row_stride,
                        q_smem.slot(q0_idx),
                        m_block * BLOCK_M,
                        q_len,
                        d,
                        BM_SPLIT,
                        HEAD_DIM_PADDED,
                    )
                    tle.gpu.barrier_arrive(q_fulls_manual[q0_idx], phaseIdx=q_phase_idx)

                kv_offset = n_block_min * ACTIVE_WGMMA_N
                if is_paged and PAGED_KV_NON_TMA:
                    cache_state = _paged_tile_cache_state(
                        kv_offset,
                        k_len,
                        page_table_ptr_b,
                        block_size,
                        page_stride_rows,
                        ACTIVE_WGMMA_N,
                        True,
                        VECTOR=VECTOR_PAGES,
                    )
                    if BM_SPLIT != 16:
                        _copy_paged_kv_tile_to_pipe(
                            k_writer,
                            accum_cnt_kv,
                            k_base,
                            k_row_stride,
                            kv_offset,
                            k_len,
                            d,
                            cache_state,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                            VECTOR=VECTOR_PAGES,
                        )
                    previous_cache_state = cache_state
                elif BM_SPLIT != 16:
                    if is_paged:
                        _copy_paged_kv_tma_tile_to_pipe(
                            k_writer,
                            accum_cnt_kv,
                            k_desc,
                            page_table_ptr_b,
                            kv_offset,
                            block_size,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                        )
                    else:
                        _copy_dense_kv_tma_tile_to_pipe(
                            k_writer,
                            accum_cnt_kv,
                            k_desc,
                            (k_bos + kv_offset) if USE_HOST_FLAT_KV else kv_offset,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                            bid,
                            kv_head,
                            USE_HOST_KV_DESC,
                            USE_HOST_FLAT_KV,
                        )

                if NUM_MMA_GROUPS == 2 and cid1_active:
                    q1_buf, q1_phase_idx = _buf_phase_tle(q1_tile_count, NUM_BUFFERS_Q)
                    q1_idx = q1_buf + NUM_BUFFERS_Q
                    if USE_TMA_QO:
                        tle.gpu.barrier_wait(q_empties[q1_idx], phaseIdx=q1_phase_idx)
                        if PACK_GQA:
                            q1_packed_smem = q_smem.slot(q1_idx).reshape(
                                [
                                    BM_SPLIT // h_hk_ratio,
                                    h_hk_ratio,
                                    HEAD_DIM_PADDED,
                                ]
                            )
                            tle.gpu.copy(
                                q_desc,
                                q1_packed_smem,
                                [
                                    BM_SPLIT // h_hk_ratio,
                                    h_hk_ratio,
                                    HEAD_DIM_PADDED,
                                ],
                                [
                                    (q_bos if HOST_Q else 0)
                                    + (m_block * BLOCK_M + BM_SPLIT) // h_hk_ratio,
                                    kv_head * h_hk_ratio,
                                    0,
                                ],
                                barrier=q_fulls[q1_idx],
                            )
                        else:
                            tle.gpu.copy(
                                q_desc,
                                q_smem.slot(q1_idx),
                                [BM_SPLIT, HEAD_DIM_PADDED],
                                [m_block * BLOCK_M + BM_SPLIT, 0],
                                barrier=q_fulls[q1_idx],
                            )
                    elif PACK_GQA:
                        tle.gpu.barrier_wait(q_empties[q1_idx], phaseIdx=q1_phase_idx)
                        _copy_packed_gqa_tile_to_smem(
                            q_ptr,
                            q_offset,
                            q_row_stride,
                            q_head_stride,
                            kv_head,
                            q_smem.slot(q1_idx),
                            m_block * BLOCK_M + BM_SPLIT,
                            q_len,
                            d,
                            h_hk_ratio,
                            BM_SPLIT,
                            HEAD_DIM_PADDED,
                        )
                        tle.gpu.barrier_arrive(
                            q_fulls_manual[q1_idx], phaseIdx=q1_phase_idx
                        )
                    else:
                        tle.gpu.barrier_wait(q_empties[q1_idx], phaseIdx=q1_phase_idx)
                        _copy_dense_tile_to_smem(
                            q_base,
                            q_row_stride,
                            q_smem.slot(q1_idx),
                            m_block * BLOCK_M + BM_SPLIT,
                            q_len,
                            d,
                            BM_SPLIT,
                            HEAD_DIM_PADDED,
                        )
                        tle.gpu.barrier_arrive(
                            q_fulls_manual[q1_idx], phaseIdx=q1_phase_idx
                        )
                    q1_tile_count += 1

                if is_paged and PAGED_KV_NON_TMA:
                    if not STAGGER_KV:
                        _copy_paged_kv_tile_to_pipe(
                            v_writer,
                            accum_cnt_kv,
                            v_base,
                            v_row_stride,
                            kv_offset,
                            k_len,
                            d,
                            cache_state,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                            VECTOR=VECTOR_PAGES,
                        )
                elif is_paged:
                    _copy_paged_kv_tma_tile_to_pipe(
                        v_writer,
                        accum_cnt_kv,
                        v_desc,
                        page_table_ptr_b,
                        kv_offset,
                        block_size,
                        ACTIVE_WGMMA_N,
                        HEAD_DIM_PADDED,
                    )
                else:
                    _copy_dense_kv_tma_tile_to_pipe(
                        v_writer,
                        accum_cnt_kv,
                        v_desc,
                        (k_bos + kv_offset) if USE_HOST_FLAT_KV else kv_offset,
                        ACTIVE_WGMMA_N,
                        HEAD_DIM_PADDED,
                        bid,
                        kv_head,
                        USE_HOST_KV_DESC,
                        USE_HOST_FLAT_KV,
                    )
                accum_cnt_kv += 1

                # Keep the paged cp.async hot loop mask-free.  A separate
                # trailing loop preserves correctness for a partial KV tile
                # without carrying its predicates through every full tile.
                if is_paged and PAGED_KV_NON_TMA:
                    full_n_block_max = tl.minimum(n_block_max, k_len // ACTIVE_WGMMA_N)
                    for n_block in tl.range(n_block_min + 1, full_n_block_max):
                        kv_offset = n_block * ACTIVE_WGMMA_N
                        cache_state = _paged_tile_cache_state(
                            kv_offset,
                            k_len,
                            page_table_ptr_b,
                            block_size,
                            page_stride_rows,
                            ACTIVE_WGMMA_N,
                            False,
                            VECTOR=VECTOR_PAGES,
                        )
                        if BM_SPLIT != 16:
                            _copy_paged_kv_tile_to_pipe(
                                k_writer,
                                accum_cnt_kv,
                                k_base,
                                k_row_stride,
                                kv_offset,
                                k_len,
                                d,
                                cache_state,
                                ACTIVE_WGMMA_N,
                                HEAD_DIM_PADDED,
                                False,
                                VECTOR=VECTOR_PAGES,
                            )
                        v_iteration = accum_cnt_kv
                        v_offset = kv_offset
                        if STAGGER_KV:
                            v_iteration -= 1
                            v_offset -= ACTIVE_WGMMA_N
                        v_cache_state = (
                            previous_cache_state if STAGGER_KV else cache_state
                        )
                        _copy_paged_kv_tile_to_pipe(
                            v_writer,
                            v_iteration,
                            v_base,
                            v_row_stride,
                            v_offset,
                            k_len,
                            d,
                            v_cache_state,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                            False,
                            VECTOR=VECTOR_PAGES,
                        )
                        previous_cache_state = cache_state
                        accum_cnt_kv += 1

                    border_n_block_start = tl.maximum(n_block_min + 1, full_n_block_max)
                    for n_block in tl.range(border_n_block_start, n_block_max):
                        kv_offset = n_block * ACTIVE_WGMMA_N
                        cache_state = _paged_tile_cache_state(
                            kv_offset,
                            k_len,
                            page_table_ptr_b,
                            block_size,
                            page_stride_rows,
                            ACTIVE_WGMMA_N,
                            True,
                            VECTOR=VECTOR_PAGES,
                        )
                        if BM_SPLIT != 16:
                            _copy_paged_kv_tile_to_pipe(
                                k_writer,
                                accum_cnt_kv,
                                k_base,
                                k_row_stride,
                                kv_offset,
                                k_len,
                                d,
                                cache_state,
                                ACTIVE_WGMMA_N,
                                HEAD_DIM_PADDED,
                                True,
                                VECTOR=VECTOR_PAGES,
                            )
                        v_iteration = accum_cnt_kv
                        v_offset = kv_offset
                        if STAGGER_KV:
                            v_iteration -= 1
                            v_offset -= ACTIVE_WGMMA_N
                        v_cache_state = (
                            previous_cache_state if STAGGER_KV else cache_state
                        )
                        _copy_paged_kv_tile_to_pipe(
                            v_writer,
                            v_iteration,
                            v_base,
                            v_row_stride,
                            v_offset,
                            k_len,
                            d,
                            v_cache_state,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                            True,
                            VECTOR=VECTOR_PAGES,
                        )
                        previous_cache_state = cache_state
                        accum_cnt_kv += 1

                if is_paged and PAGED_KV_NON_TMA and STAGGER_KV:
                    # Drain V(last) after all K stages have been published.
                    _copy_paged_kv_tile_to_pipe(
                        v_writer,
                        accum_cnt_kv - 1,
                        v_base,
                        v_row_stride,
                        (n_block_max - 1) * ACTIVE_WGMMA_N,
                        k_len,
                        d,
                        previous_cache_state,
                        ACTIVE_WGMMA_N,
                        HEAD_DIM_PADDED,
                        True,
                        VECTOR=VECTOR_PAGES,
                    )

                if is_paged and (not PAGED_KV_NON_TMA):
                    for n_block in tl.range(n_block_min + 1, n_block_max):
                        kv_offset = n_block * ACTIVE_WGMMA_N
                        if BM_SPLIT != 16:
                            _copy_paged_kv_tma_tile_to_pipe(
                                k_writer,
                                accum_cnt_kv,
                                k_desc,
                                page_table_ptr_b,
                                kv_offset,
                                block_size,
                                ACTIVE_WGMMA_N,
                                HEAD_DIM_PADDED,
                            )
                        _copy_paged_kv_tma_tile_to_pipe(
                            v_writer,
                            accum_cnt_kv,
                            v_desc,
                            page_table_ptr_b,
                            kv_offset,
                            block_size,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                        )
                        accum_cnt_kv += 1

                if not is_paged:
                    for n_block in tl.range(n_block_min + 1, n_block_max):
                        kv_offset = n_block * ACTIVE_WGMMA_N
                        if BM_SPLIT != 16:
                            _copy_dense_kv_tma_tile_to_pipe(
                                k_writer,
                                accum_cnt_kv,
                                k_desc,
                                (k_bos + kv_offset) if USE_HOST_FLAT_KV else kv_offset,
                                ACTIVE_WGMMA_N,
                                HEAD_DIM_PADDED,
                                bid,
                                kv_head,
                                USE_HOST_KV_DESC,
                                USE_HOST_FLAT_KV,
                            )
                        _copy_dense_kv_tma_tile_to_pipe(
                            v_writer,
                            accum_cnt_kv,
                            v_desc,
                            (k_bos + kv_offset) if USE_HOST_FLAT_KV else kv_offset,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                            bid,
                            kv_head,
                            USE_HOST_KV_DESC,
                            USE_HOST_FLAT_KV,
                        )
                        accum_cnt_kv += 1

                tile_count += 1

        if DYNAMIC_SCHEDULER:
            scheduler_lane = tl.arange(0, 128)
            claimed = tl.atomic_add(
                scheduler_counter_ptr + scheduler_lane,
                1,
                mask=scheduler_lane == 0,
                sem="relaxed",
                scope="gpu",
            )
            claimed = tl.sum(tl.where(scheduler_lane == 0, claimed, 0), axis=0)
            tile_idx = claimed + num_progs
            tle.gpu.barrier_wait(scheduler_empty)
            tl.store(tle.gpu.local_ptr(scheduler_state, (0,)), tile_idx)
            tle.gpu.barrier_arrive(scheduler_full)
        else:
            tile_idx += num_progs
        if SPLIT_KV:
            (
                m_block,
                bid,
                hid,
                split_id,
                split_count,
                work_valid,
            ) = _ragged_persistent_split_tile_coords(
                tile_idx,
                cu_seqlens_q_ptr,
                seqused_k_ptr,
                b,
                effective_heads,
                BLOCK_M,
                MAX_SPLITS,
                pack_factor,
                HEADS_IN_L2,
                EXPLICIT_SPLIT_K_CHUNK,
                STAGE_FILTER=SELECTIVE_STAGE_MODE,
                stage_offsets_ptr=stage_offsets_ptr,
                short_q_offsets_ptr=short_q_offsets_ptr,
            )
        elif RAGGED_SCHEDULER:
            m_block, bid, hid, work_valid = _ragged_persistent_tile_coords(
                tile_idx,
                cu_seqlens_q_ptr,
                b,
                effective_heads,
                BLOCK_M,
                pack_factor,
                HEADS_IN_L2,
                STAGE_FILTER=SELECTIVE_STAGE_MODE,
                stage_offsets_ptr=stage_offsets_ptr,
            )
        else:
            m_block, bid, hid = _persistent_tile_coords(
                tile_idx,
                num_pid_m,
                b,
                effective_heads,
                HEADS_IN_L2,
            )
            work_valid = tile_idx < total_tiles


@triton.jit
def _load_paged_k_for_warp_mma(
    k_ptr,
    k_row_stride,
    k_head_stride,
    kv_head,
    page_table_ptr_b,
    n_offset,
    k_len,
    d: tl.constexpr,
    block_size: tl.constexpr,
    page_stride_rows,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
):
    rows = tl.arange(0, BLOCK_N)
    cache_idx = _paged_blockwise_cache_indices(
        n_offset,
        rows,
        k_len,
        page_table_ptr_b,
        block_size,
        page_stride_rows,
        BLOCK_N,
        2,
        BOUNDARY_CHECK=True,
    )
    d_idx = tl.arange(0, HEAD_DIM_PADDED)
    return tl.load(
        k_ptr
        + kv_head * k_head_stride
        + cache_idx[None, :] * k_row_stride
        + d_idx[:, None],
        mask=(n_offset + rows[None, :] < k_len) & (d_idx[:, None] < d),
        other=0.0,
    )


@triton.jit
def _flash_varlen_fwd_v3_tle_persistent_consumer(
    q_ptr,
    k_ptr,
    o_ptr,
    o_desc,
    softmax_lse_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stage_offsets_ptr,
    short_q_offsets_ptr,
    partial_total_q,
    o_row_stride,
    o_head_stride,
    cu_seqlens_q_ptr,
    is_seqused_k: tl.constexpr,
    cu_seqlens_k_ptr,
    seqused_k_ptr,
    b,
    h: tl.constexpr,
    hk: tl.constexpr,
    seqlen_q,
    d: tl.constexpr,
    is_softcap: tl.constexpr,
    softcap: tl.constexpr,
    scale_softmax: tl.constexpr,
    scale_softmax_log2: tl.constexpr,
    is_causal: tl.constexpr,
    is_local: tl.constexpr,
    window_size_left: tl.constexpr,
    window_size_right: tl.constexpr,
    is_alibi: tl.constexpr,
    alibi_slopes_ptr,
    alibi_slopes_batch_stride: tl.constexpr,
    is_s_aux: tl.constexpr,
    s_aux_ptr,
    total_q,
    k_row_stride,
    k_head_stride,
    page_table_ptr,
    page_table_batch_stride: tl.constexpr,
    block_size: tl.constexpr,
    page_stride_rows,
    q_smem,
    q_reader,
    k_reader,
    v_reader,
    q_empties,
    q_fulls,
    q_fulls_manual,
    ping_to_c0,
    ping_to_c1,
    o_store_ready,
    scheduler_state,
    scheduler_empty,
    scheduler_full,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
    ACTIVE_WGMMA_N: tl.constexpr,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_MMA_GROUPS: tl.constexpr,
    BM_SPLIT: tl.constexpr,
    USE_TMA_QO: tl.constexpr,
    Q_PIPE_ASYNC: tl.constexpr,
    REUSE_Q_SMEM_O: tl.constexpr,
    CID: tl.constexpr,
    PACK_GQA: tl.constexpr,
    RESCALE_O_BEFORE_PV: tl.constexpr,
    EARLY_CAST_P: tl.constexpr,
    RAGGED_SCHEDULER: tl.constexpr,
    HEADS_IN_L2: tl.constexpr,
    DYNAMIC_SCHEDULER: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    EXPLICIT_SPLIT_K_CHUNK: tl.constexpr,
    STORE_LSE: tl.constexpr,
    SELECTIVE_STAGE_MODE: tl.constexpr,
):
    INPUT_DTYPE = q_ptr.dtype.element_ty
    USE_WARP_MMA: tl.constexpr = BM_SPLIT == 16
    cid: tl.constexpr = CID
    prog_id = tl.program_id(0)
    num_progs = tl.num_programs(0)
    pack_factor: tl.constexpr = h // hk if PACK_GQA else 1
    effective_heads: tl.constexpr = hk if PACK_GQA else h
    num_pid_m = tl.cdiv(seqlen_q * pack_factor, BLOCK_M)
    total_tiles = num_pid_m * b * effective_heads

    if NUM_MMA_GROUPS == 2 and cid == 1:
        tle.gpu.barrier_arrive(ping_to_c0)
    if DYNAMIC_SCHEDULER:
        # Publish initial scheduler storage availability to the producer.  The
        # two consumer warpgroups contribute 256 arrivals; producer wait
        # contributes the remaining 128 arrivals to the 384-thread barrier.
        tle.gpu.barrier_arrive(scheduler_empty)

    tile_idx = prog_id
    tile_count = 0
    accum_cnt_kv = 0
    if SPLIT_KV:
        (
            m_block,
            bid,
            hid,
            split_id,
            split_count,
            work_valid,
        ) = _ragged_persistent_split_tile_coords(
            tile_idx,
            cu_seqlens_q_ptr,
            seqused_k_ptr,
            b,
            effective_heads,
            BLOCK_M,
            MAX_SPLITS,
            pack_factor,
            HEADS_IN_L2,
            EXPLICIT_SPLIT_K_CHUNK,
            STAGE_FILTER=SELECTIVE_STAGE_MODE,
            stage_offsets_ptr=stage_offsets_ptr,
            short_q_offsets_ptr=short_q_offsets_ptr,
        )
    elif RAGGED_SCHEDULER:
        m_block, bid, hid, work_valid = _ragged_persistent_tile_coords(
            tile_idx,
            cu_seqlens_q_ptr,
            b,
            effective_heads,
            BLOCK_M,
            pack_factor,
            HEADS_IN_L2,
            STAGE_FILTER=SELECTIVE_STAGE_MODE,
            stage_offsets_ptr=stage_offsets_ptr,
        )
    else:
        m_block, bid, hid = _persistent_tile_coords(
            tile_idx,
            num_pid_m,
            b,
            effective_heads,
            HEADS_IN_L2,
        )
        work_valid = tile_idx < total_tiles
    while work_valid:
        q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
        q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
        q_len = q_eos - q_bos
        o_offset = q_bos * o_row_stride
        lse_offset = q_bos
        if is_seqused_k:
            k_len = tl.load(seqused_k_ptr + bid).to(tl.int32)
        else:
            k_eos = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32)
            k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
            k_len = k_eos - k_bos
        if USE_WARP_MMA:
            page_table_ptr_b = page_table_ptr + bid * page_table_batch_stride
            kv_head = hid if PACK_GQA else hid // (h // hk)
        packed_row_start = m_block * BLOCK_M + cid * BM_SPLIT
        packed_row = packed_row_start + tl.arange(0, BM_SPLIT)
        if PACK_GQA:
            row_idx_q = packed_row // pack_factor
            query_head = hid * pack_factor + packed_row % pack_factor
        else:
            row_idx_q = packed_row
            query_head = hid

        if is_alibi:
            alibi_slope = tl.load(
                alibi_slopes_ptr + bid * alibi_slopes_batch_stride + query_head
            )
            if PACK_GQA:
                alibi_slope = alibi_slope[:, None]
            alibi_slope = alibi_slope / scale_softmax
        else:
            alibi_slope = 0.0

        effective_q_len = q_len * pack_factor
        valid_q_tile = m_block * BLOCK_M < effective_q_len
        if valid_q_tile:
            q_block_start = (m_block * BLOCK_M) // pack_factor
            q_block_end = tl.cdiv((m_block + 1) * BLOCK_M, pack_factor)
            if is_local:
                n_block_min = tl.maximum(
                    0,
                    (q_block_start + k_len - q_len - window_size_left)
                    // ACTIVE_WGMMA_N,
                )
            else:
                n_block_min = 0

            n_block_max = tl.cdiv(k_len, ACTIVE_WGMMA_N)
            if is_causal or is_local:
                n_block_max = tl.minimum(
                    n_block_max,
                    tl.cdiv(
                        q_block_end + k_len - q_len + window_size_right,
                        ACTIVE_WGMMA_N,
                    ),
                )
            if SPLIT_KV:
                n_block_min, n_block_max = _split_n_block_range(
                    n_block_min,
                    n_block_max,
                    split_id,
                    split_count,
                )

            cid1_active = (m_block * BLOCK_M + BM_SPLIT) < effective_q_len
            if NUM_MMA_GROUPS == 2 and cid == 1 and (not cid1_active):
                for _ in tl.range(n_block_min, n_block_max):
                    if not USE_WARP_MMA:
                        k_reader.wait(accum_cnt_kv)
                        k_reader.release(accum_cnt_kv)
                    v_reader.wait(accum_cnt_kv)
                    v_reader.release(accum_cnt_kv)
                    accum_cnt_kv += 1
            else:
                if not PACK_GQA:
                    o_base = o_ptr + o_offset + hid * o_head_stride
                q_buf, q_phase_idx = _buf_phase_tle(tile_count, NUM_BUFFERS_Q)
                q_idx = q_buf + cid * NUM_BUFFERS_Q
                if n_block_min < n_block_max:
                    # A causal KV tile is mask-free only when its exclusive end
                    # is no greater than the earliest query row's causal bound.
                    # Using n_block_max alone is wrong for unaligned k_len-q_len
                    # offsets because two trailing tiles can both be partial.
                    causal_col_exclusive = (
                        packed_row_start // pack_factor + k_len - q_len + 1
                    )
                    causal_full_block_max = tl.maximum(
                        n_block_min, causal_col_exclusive // ACTIVE_WGMMA_N
                    )
                    rowmax = tl.full([BM_SPLIT], float("-inf"), dtype=tl.float32)
                    rowsum = tl.zeros([BM_SPLIT], dtype=tl.float32)
                    acc = tl.zeros([BM_SPLIT, HEAD_DIM_PADDED], dtype=tl.float32)

                    if USE_TMA_QO:
                        tle.gpu.barrier_wait(q_fulls[q_idx], phaseIdx=q_phase_idx)
                        q_tile = q_smem.slot(q_idx)
                    elif NUM_MMA_GROUPS == 1 and Q_PIPE_ASYNC:
                        q_tile = q_reader.wait(tile_count).slot.q
                    else:
                        tle.gpu.barrier_wait(q_fulls_manual[q_idx], phaseIdx=q_phase_idx)
                        q_tile = q_smem.slot(q_idx)

                    if not USE_WARP_MMA:
                        k_tile = k_reader.wait(accum_cnt_kv).slot.kv

                    if NUM_MMA_GROUPS == 2 and cid1_active:
                        if cid == 0:
                            tle.gpu.barrier_wait(ping_to_c0)
                        else:
                            tle.gpu.barrier_wait(ping_to_c1)
                    if USE_WARP_MMA:
                        q_regs = tl.load(tle.gpu.local_ptr(q_tile))
                        k_regs = _load_paged_k_for_warp_mma(
                            k_ptr,
                            k_row_stride,
                            k_head_stride,
                            kv_head,
                            page_table_ptr_b,
                            n_block_min * ACTIVE_WGMMA_N,
                            k_len,
                            d,
                            block_size,
                            page_stride_rows,
                            ACTIVE_WGMMA_N,
                            HEAD_DIM_PADDED,
                        )
                        qk = tl.dot(q_regs, k_regs, out_dtype=tl.float32)
                    else:
                        qk = tle.gpu.wgmma(
                            q_tile,
                            k_tile,
                            out_dtype=tl.float32,
                            trans_b=True,
                        )
                    if NUM_MMA_GROUPS == 2 and cid1_active:
                        if cid == 0:
                            tle.gpu.barrier_arrive(ping_to_c1)
                        else:
                            tle.gpu.barrier_arrive(ping_to_c0)

                    if not USE_WARP_MMA:
                        qk = tle.gpu.wgmma_wait(0, qk)
                        k_reader.release(accum_cnt_kv)

                    n_block = n_block_min
                    col_idx = n_block * ACTIVE_WGMMA_N + tl.arange(0, BLOCK_N)
                    qk = _apply_softcap_v3(qk, softcap, is_softcap)
                    qk = _apply_alibi_v3(
                        qk,
                        col_idx,
                        row_idx_q,
                        q_len,
                        k_len,
                        IS_CAUSAL=is_causal,
                        IS_ALIBI=is_alibi,
                        alibi_slope=alibi_slope,
                    )
                    if is_causal and not is_local:
                        if n_block < causal_full_block_max:
                            alpha, p, rowmax, rowsum = _softmax_online_deferred(
                                qk,
                                rowmax,
                                rowsum,
                                softmax_scale_log2e=scale_softmax_log2,
                                IS_BORDER=False,
                            )
                        else:
                            qk = _apply_mask_v3(
                                qk,
                                col_idx,
                                row_idx_q,
                                q_len,
                                k_len,
                                window_size_left,
                                window_size_right,
                                IS_EVEN_MN=False,
                                IS_CAUSAL=True,
                                IS_LOCAL=False,
                            )
                            alpha, p, rowmax, rowsum = _softmax_online_deferred(
                                qk,
                                rowmax,
                                rowsum,
                                softmax_scale_log2e=scale_softmax_log2,
                                IS_BORDER=True,
                            )
                    else:
                        qk = _apply_mask_v3(
                            qk,
                            col_idx,
                            row_idx_q,
                            q_len,
                            k_len,
                            window_size_left,
                            window_size_right,
                            IS_EVEN_MN=False,
                            IS_CAUSAL=is_causal,
                            IS_LOCAL=is_local,
                        )
                        alpha, p, rowmax, rowsum = _softmax_online_deferred(
                            qk,
                            rowmax,
                            rowsum,
                            softmax_scale_log2e=scale_softmax_log2,
                            IS_BORDER=True,
                        )
                    if EARLY_CAST_P:
                        p = p.to(INPUT_DTYPE)
                    accum_cnt_kv += 1

                    # Static unrolling retains separate full and border loops in
                    # the generated kernel while sharing their QK/PV pipeline.
                    for phase in tl.static_range(2 if is_causal and not is_local else 1):
                        if is_causal and not is_local:
                            boundary = tl.minimum(n_block_max, causal_full_block_max)
                            if phase == 0:
                                loop_start = n_block_min + 1
                                loop_end = boundary
                            else:
                                loop_start = tl.maximum(n_block_min + 1, boundary)
                                loop_end = n_block_max
                        else:
                            loop_start = n_block_min + 1
                            loop_end = n_block_max
                        for n_block in tl.range(loop_start, loop_end):
                            if not USE_WARP_MMA:
                                k_tile = k_reader.wait(accum_cnt_kv).slot.kv

                            if NUM_MMA_GROUPS == 2 and cid1_active:
                                if cid == 0:
                                    tle.gpu.barrier_wait(ping_to_c0)
                                else:
                                    tle.gpu.barrier_wait(ping_to_c1)
                            if USE_WARP_MMA:
                                q_regs = tl.load(tle.gpu.local_ptr(q_tile))
                                k_regs = _load_paged_k_for_warp_mma(
                                    k_ptr,
                                    k_row_stride,
                                    k_head_stride,
                                    kv_head,
                                    page_table_ptr_b,
                                    n_block * ACTIVE_WGMMA_N,
                                    k_len,
                                    d,
                                    block_size,
                                    page_stride_rows,
                                    ACTIVE_WGMMA_N,
                                    HEAD_DIM_PADDED,
                                )
                                qk = tl.dot(q_regs, k_regs, out_dtype=tl.float32)
                            else:
                                qk = tle.gpu.wgmma(
                                    q_tile,
                                    k_tile,
                                    out_dtype=tl.float32,
                                    trans_b=True,
                                )
                            if NUM_MMA_GROUPS == 2 and cid1_active:
                                if cid == 0:
                                    tle.gpu.barrier_arrive(ping_to_c1)
                                else:
                                    tle.gpu.barrier_arrive(ping_to_c0)

                            v_tile = v_reader.wait(accum_cnt_kv - 1).slot.kv
                            if RESCALE_O_BEFORE_PV:
                                acc = acc * alpha[:, None]
                            if USE_WARP_MMA:
                                v_regs = tl.load(tle.gpu.local_ptr(v_tile))
                                acc = tl.dot(
                                    p.to(INPUT_DTYPE),
                                    v_regs,
                                    acc,
                                    out_dtype=tl.float32,
                                )
                            else:
                                acc = tle.gpu.wgmma(
                                    p.to(INPUT_DTYPE),
                                    v_tile,
                                    acc,
                                )
                                qk = tle.gpu.wgmma_wait(1, qk)
                                k_reader.release(accum_cnt_kv)

                            col_idx = n_block * ACTIVE_WGMMA_N + tl.arange(0, BLOCK_N)
                            qk = _apply_softcap_v3(qk, softcap, is_softcap)
                            qk = _apply_alibi_v3(
                                qk,
                                col_idx,
                                row_idx_q,
                                q_len,
                                k_len,
                                IS_CAUSAL=is_causal,
                                IS_ALIBI=is_alibi,
                                alibi_slope=alibi_slope,
                            )
                            # The full causal phase has no elementwise mask. The border
                            # phase also covers noncausal tails and local windows.
                            if not is_causal or is_local or phase == 1:
                                qk = _apply_mask_v3(
                                    qk,
                                    col_idx,
                                    row_idx_q,
                                    q_len,
                                    k_len,
                                    window_size_left,
                                    window_size_right,
                                    IS_EVEN_MN=False,
                                    IS_CAUSAL=is_causal,
                                    IS_LOCAL=is_local,
                                )
                            alpha, p, rowmax, rowsum = _softmax_online_deferred(
                                qk,
                                rowmax,
                                rowsum,
                                softmax_scale_log2e=scale_softmax_log2,
                                IS_BORDER=not is_causal or is_local or phase == 1,
                            )
                            if EARLY_CAST_P:
                                p = p.to(INPUT_DTYPE)

                            if not USE_WARP_MMA:
                                acc = tle.gpu.wgmma_wait(0, acc)
                            v_reader.release(accum_cnt_kv - 1)
                            if not RESCALE_O_BEFORE_PV:
                                acc = acc * alpha[:, None]
                            accum_cnt_kv += 1

                    v_tile = v_reader.wait(accum_cnt_kv - 1).slot.kv
                    if RESCALE_O_BEFORE_PV:
                        acc = acc * alpha[:, None]
                    if USE_WARP_MMA:
                        v_regs = tl.load(tle.gpu.local_ptr(v_tile))
                        acc = tl.dot(
                            p.to(INPUT_DTYPE),
                            v_regs,
                            acc,
                            out_dtype=tl.float32,
                        )
                    else:
                        acc = tle.gpu.wgmma(
                            p.to(INPUT_DTYPE),
                            v_tile,
                            acc,
                        )
                        acc = tle.gpu.wgmma_wait(1, acc)
                    # Dense output and the register-store fallback no longer need
                    # Q once WGMMA has retired.  Packed TMA output reuses this Q
                    # slot as its epilogue staging buffer, so keep ownership until
                    # that store has completed below.
                    if not (PACK_GQA and USE_TMA_QO and REUSE_Q_SMEM_O):
                        if USE_TMA_QO or NUM_MMA_GROUPS == 2 or not Q_PIPE_ASYNC:
                            tle.gpu.barrier_arrive(q_empties[q_idx], phaseIdx=q_phase_idx)
                        else:
                            q_reader.release(tile_count)

                    if not USE_WARP_MMA:
                        acc = tle.gpu.wgmma_wait(0, acc)
                    v_reader.release(accum_cnt_kv - 1)

                    if is_s_aux:
                        if SPLIT_KV:
                            if split_id == 0:
                                sink = tl.load(s_aux_ptr + query_head)
                                rowmax, rowsum = _merge_attention_sink(
                                    rowmax,
                                    rowsum,
                                    sink,
                                    softmax_scale_log2e=scale_softmax_log2,
                                )
                        else:
                            sink = tl.load(s_aux_ptr + query_head)
                            rowmax, rowsum = _merge_attention_sink(
                                rowmax,
                                rowsum,
                                sink,
                                softmax_scale_log2e=scale_softmax_log2,
                            )
                    invalid = (rowsum == 0) | (rowsum != rowsum)
                    inv_sum = tl.where(invalid, 1.0, 1.0 / rowsum)
                    acc = acc * inv_sum[:, None]
                    if SPLIT_KV or STORE_LSE:
                        lse = tl.where(
                            invalid,
                            float("-inf"),
                            rowmax * scale_softmax + tl.log(rowsum),
                        )
                    tile_count += 1
                else:
                    acc = tl.zeros([BM_SPLIT, HEAD_DIM_PADDED], dtype=tl.float32)
                    if SPLIT_KV or STORE_LSE:
                        lse = tl.full(
                            [BM_SPLIT],
                            float("-inf"),
                            dtype=tl.float32,
                        )
                        if is_s_aux:
                            # Without packed GQA query_head is a scalar; broadcast
                            # the sink so both branches yield a [BM_SPLIT] LSE.
                            if SPLIT_KV:
                                if split_id == 0:
                                    sink = tl.load(s_aux_ptr + query_head)
                                    lse = tl.full([BM_SPLIT], 0.0, tl.float32) + sink
                            else:
                                sink = tl.load(s_aux_ptr + query_head)
                                lse = tl.full([BM_SPLIT], 0.0, tl.float32) + sink

                if SPLIT_KV:
                    if SELECTIVE_STAGE_MODE == 2:
                        short_q_off = tl.load(short_q_offsets_ptr + bid).to(tl.int32)
                        write_partial = short_q_off >= 0
                        partial_row_off = short_q_off
                        p_total_q = partial_total_q
                    else:
                        write_partial = True
                        partial_row_off = lse_offset
                        p_total_q = total_q
                    if write_partial:
                        partial_split_stride = h * p_total_q * d
                        partial_head_stride = p_total_q * d
                        partial_base = partial_out_ptr + split_id * partial_split_stride
                        _store_packed_gqa_tile_from_regs(
                            partial_base,
                            partial_row_off * d,
                            d,
                            partial_head_stride,
                            hid,
                            acc,
                            packed_row_start,
                            q_len,
                            d,
                            pack_factor,
                            BM_SPLIT,
                            HEAD_DIM_PADDED,
                        )
                        partial_lse_base = (
                            split_id * h * p_total_q + query_head * p_total_q
                        )
                        tl.store(
                            partial_lse_ptr
                            + partial_lse_base
                            + partial_row_off
                            + row_idx_q,
                            lse,
                            mask=packed_row < effective_q_len,
                        )
                else:
                    write_partial = False

                write_direct_out = (not SPLIT_KV) or (
                    SELECTIVE_STAGE_MODE == 2 and (not write_partial)
                )
                final_q_len = q_len if write_direct_out else 0

                if PACK_GQA:
                    packed_row_offset = packed_row_start
                    full_o_tile = packed_row_offset + BM_SPLIT <= effective_q_len
                    has_kv_tile = n_block_min < n_block_max
                    if not write_direct_out:
                        pass
                    elif (not SPLIT_KV) and USE_TMA_QO and REUSE_Q_SMEM_O:
                        if full_o_tile and has_kv_tile:
                            # TensorDescriptor.store(register_tensor) asks Triton
                            # for a separate BM_SPLIT x D shared staging tile.
                            # Reuse the Q slot after its final WGMMA instead,
                            # matching the CUDA FA3 epilogue and saving 32 KiB for
                            # BM_SPLIT=64, D=128.
                            packed_o = acc.to(o_ptr.dtype.element_ty)
                            tl.store(tle.gpu.local_ptr(q_smem.slot(q_idx)), packed_o)
                            # local_store is executed cooperatively by all four
                            # warps, while TMA store is issued by one elected
                            # thread. Synchronize before that thread reads SMEM.
                            tle.gpu.barrier_wait(o_store_ready[cid])
                            packed_o_smem = q_smem.slot(q_idx).reshape(
                                [BM_SPLIT // pack_factor, pack_factor, HEAD_DIM_PADDED]
                            )
                            tle.gpu.copy(
                                packed_o_smem,
                                o_desc,
                                [
                                    BM_SPLIT // pack_factor,
                                    pack_factor,
                                    HEAD_DIM_PADDED,
                                ],
                                [
                                    lse_offset + packed_row_offset // pack_factor,
                                    hid * pack_factor,
                                    0,
                                ],
                            )
                            # TMA completion is tracked by the elected issuing
                            # thread. Reconverge before publishing Q as reusable.
                            tle.gpu.barrier_wait(o_store_ready[cid])
                        else:
                            # Keep TensorDescriptor.store out of this compile-time
                            # specialization; otherwise its implicit 32-KiB SMEM
                            # tile defeats Q-buffer reuse even when never executed.
                            _store_packed_gqa_tile_from_regs(
                                o_ptr,
                                o_offset,
                                o_row_stride,
                                o_head_stride,
                                hid,
                                acc.to(o_ptr.dtype.element_ty),
                                packed_row_offset,
                                final_q_len,
                                d,
                                pack_factor,
                                BM_SPLIT,
                                HEAD_DIM_PADDED,
                            )
                    elif (not SPLIT_KV) and USE_TMA_QO and full_o_tile:
                        o_desc.store(
                            [
                                lse_offset + packed_row_offset // pack_factor,
                                hid * pack_factor,
                                0,
                            ],
                            tl.reshape(
                                acc.to(o_ptr.dtype.element_ty),
                                [
                                    BM_SPLIT // pack_factor,
                                    pack_factor,
                                    HEAD_DIM_PADDED,
                                ],
                            ),
                        )
                    else:
                        _store_packed_gqa_tile_from_regs(
                            o_ptr,
                            o_offset,
                            o_row_stride,
                            o_head_stride,
                            hid,
                            acc.to(o_ptr.dtype.element_ty),
                            packed_row_offset,
                            final_q_len,
                            d,
                            pack_factor,
                            BM_SPLIT,
                            HEAD_DIM_PADDED,
                        )
                elif (
                    USE_TMA_QO
                    and HEAD_DIM_PADDED < 256
                    and packed_row_start + BM_SPLIT <= q_len
                ):
                    # TensorDescriptor.store(register_tensor) materializes an
                    # implicit BM_SPLIT x D shared staging tile.  At padded D256
                    # that adds 32 KiB per consumer and can exceed Hopper's CTA
                    # shared-memory limit.  Wide unpacked output uses the existing
                    # register-to-global fallback below while retaining TMA Q.
                    # TMA bounds cover all sequences, so a partial sequence tile
                    # must also use masked stores to avoid overwriting the next.
                    o_desc.store(
                        [
                            lse_offset + m_block * BLOCK_M + cid * BM_SPLIT,
                            hid,
                            0,
                        ],
                        tl.reshape(
                            acc.to(o_ptr.dtype.element_ty),
                            [BM_SPLIT, 1, HEAD_DIM_PADDED],
                        ),
                    )
                else:
                    # Store the unpacked register tile for valid Q rows and columns.
                    store_rows = m_block * BLOCK_M + cid * BM_SPLIT + tl.arange(0, BM_SPLIT)
                    store_cols = tl.arange(0, HEAD_DIM_PADDED)
                    store_ptrs = (
                        o_base + store_rows[:, None] * o_row_stride + store_cols[None, :]
                    )
                    store_mask = (store_rows[:, None] < q_len) & (store_cols[None, :] < d)
                    tl.store(
                        store_ptrs,
                        acc.to(o_ptr.dtype.element_ty),
                        mask=store_mask,
                    )
                if STORE_LSE and write_direct_out:
                    lse_ptr = (
                        softmax_lse_ptr + query_head * total_q + lse_offset + row_idx_q
                    )
                    tl.store(lse_ptr, lse, mask=packed_row < effective_q_len)
                if PACK_GQA and USE_TMA_QO and REUSE_Q_SMEM_O and has_kv_tile:
                    tle.gpu.barrier_arrive(q_empties[q_idx], phaseIdx=q_phase_idx)

        if DYNAMIC_SCHEDULER:
            tle.gpu.barrier_wait(scheduler_full)
            tile_idx = tl.load(tle.gpu.local_ptr(scheduler_state, (0,)))
            tle.gpu.barrier_arrive(scheduler_empty)
        else:
            tile_idx += num_progs
        if SPLIT_KV:
            (
                m_block,
                bid,
                hid,
                split_id,
                split_count,
                work_valid,
            ) = _ragged_persistent_split_tile_coords(
                tile_idx,
                cu_seqlens_q_ptr,
                seqused_k_ptr,
                b,
                effective_heads,
                BLOCK_M,
                MAX_SPLITS,
                pack_factor,
                HEADS_IN_L2,
                EXPLICIT_SPLIT_K_CHUNK,
                STAGE_FILTER=SELECTIVE_STAGE_MODE,
                stage_offsets_ptr=stage_offsets_ptr,
                short_q_offsets_ptr=short_q_offsets_ptr,
            )
        elif RAGGED_SCHEDULER:
            m_block, bid, hid, work_valid = _ragged_persistent_tile_coords(
                tile_idx,
                cu_seqlens_q_ptr,
                b,
                effective_heads,
                BLOCK_M,
                pack_factor,
                HEADS_IN_L2,
                STAGE_FILTER=SELECTIVE_STAGE_MODE,
                stage_offsets_ptr=stage_offsets_ptr,
            )
        else:
            m_block, bid, hid = _persistent_tile_coords(
                tile_idx,
                num_pid_m,
                b,
                effective_heads,
                HEADS_IN_L2,
            )
            work_valid = tile_idx < total_tiles


@libentry()
@libtuner(
    configs=_persistent_configs(),
    prune_configs_by={"early_config_prune": prune_persistent_configs},
    warmup=20,
    rep=50,
    reset_to_zero=["scheduler_counter_ptr"],
    key=_PERSISTENT_AUTOTUNE_KEYS,
    strategy=_PERSISTENT_AUTOTUNE_STRATEGY,
    policy="fa3_persistent_stable",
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
        "partial_total_q",
    ]
)
def flash_varlen_fwd_v3_tle_kernel(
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
    page_table_batch_stride: tl.constexpr,
    block_size: tl.constexpr,
    host_q_desc,
    host_k_desc,
    host_v_desc,
    STAGED_KV: tl.constexpr,
    HOST_Q: tl.constexpr,
    o_desc,
    scheduler_counter_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stage_offsets_ptr,
    short_q_offsets_ptr,
    partial_total_q,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ACTIVE_WGMMA_N: tl.constexpr,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    NUM_MMA_WARPS: tl.constexpr,
    NUM_MMA_GROUPS: tl.constexpr,
    Q_STAGE_CAPACITY: tl.constexpr,
    USE_TMA_QO: tl.constexpr,
    Q_PIPE_ASYNC: tl.constexpr,
    REUSE_Q_SMEM_O: tl.constexpr,
    USE_TMA_KV: tl.constexpr,
    PAGED_KV_NON_TMA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    RAGGED_SCHEDULER: tl.constexpr,
    HEADS_IN_L2: tl.constexpr,
    DYNAMIC_SCHEDULER: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    EXPLICIT_SPLIT_K_CHUNK: tl.constexpr,
    STORE_LSE: tl.constexpr,
    PAGED_PREFILL_PROFILE: tl.constexpr,
    SM_COUNT_PROFILE: tl.constexpr,
    EXACT_PAGED_KV_TILES: tl.constexpr,
    AUTOTUNE_POLICY_VERSION: tl.constexpr,
    PAGED_GATHER_MODE: tl.constexpr = 2,
    STAGGER_KV: tl.constexpr = False,
    RESCALE_O_BEFORE_PV: tl.constexpr = False,
    EARLY_CAST_P: tl.constexpr = False,
    SELECTIVE_STAGE_MODE: tl.constexpr = 0,
):
    BM_SPLIT: tl.constexpr = BLOCK_M // NUM_MMA_GROUPS
    HEAD_DIM_PADDED: tl.constexpr = BLOCK_K
    Q_PIPE_ASYNC_EFFECTIVE: tl.constexpr = Q_PIPE_ASYNC and d < 256
    PAGED_KV_NON_TMA_EFFECTIVE: tl.constexpr = PAGED_KV_NON_TMA or (
        block_size % ACTIVE_WGMMA_N != 0
    )
    INPUT_DTYPE = q_ptr.dtype.element_ty
    page_stride_rows = k_batch_stride // k_row_stride
    THREADS_IN_MMA_GROUPS: tl.constexpr = NUM_MMA_WARPS * 32
    # Config generation and pruning own the positive active-extent contract.

    q_smem = tle.gpu.alloc(
        [Q_STAGE_CAPACITY, BM_SPLIT, HEAD_DIM_PADDED],
        dtype=INPUT_DTYPE,
        layout=None,
        scope=tle.gpu.smem,
    )
    if USE_TMA_QO or NUM_MMA_GROUPS == 2 or not Q_PIPE_ASYNC_EFFECTIVE:
        # TMA Q and the latency-sensitive dual-consumer path keep their explicit
        # barriers. These dummy endpoints are compile-time dead in the worker
        # partitions.
        q_writer0 = q_smem
        q_reader0 = q_smem
        q_reader1 = q_smem
    else:
        # The single-consumer path can overlap Q cp.async completion
        # without paying for a second pipe's lifecycle bookkeeping.
        q0_pipe = tle.pipe(
            capacity=NUM_BUFFERS_Q,
            scope="cta",
            name="fa3_q0_stage",
            q=q_smem,
        )
        q_writer0 = q0_pipe.writer()
        q_reader0 = q0_pipe.reader()
        q_reader1 = q_reader0
    if BM_SPLIT == 16:
        k_smem = tle.gpu.alloc(
            [NUM_BUFFERS_KV, 1, 1],
            dtype=INPUT_DTYPE,
            layout=None,
            scope=tle.gpu.smem,
        )
    else:
        k_smem = tle.gpu.alloc(
            [NUM_BUFFERS_KV, ACTIVE_WGMMA_N, HEAD_DIM_PADDED],
            dtype=INPUT_DTYPE,
            layout=None,
            scope=tle.gpu.smem,
        )
    v_smem = tle.gpu.alloc(
        [NUM_BUFFERS_KV, ACTIVE_WGMMA_N, HEAD_DIM_PADDED],
        dtype=INPUT_DTYPE,
        layout=None,
        scope=tle.gpu.smem,
    )

    # One transport-independent pipe owns every K/V GMEM-to-SMEM stage.  The
    # payload window selects TMA for descriptor copies and cp.async (or a
    # cooperative local-store publish fallback) for pointer-based copies.
    # Named readers ensure a stage is reusable only after both MMA warpgroups
    # have retired their WGMMA reads.
    if NUM_MMA_GROUPS == 2:
        k_pipe = tle.pipe(
            capacity=NUM_BUFFERS_KV,
            scope="cta",
            name="fa3_k_stage",
            readers=("c0", "c1"),
            kv=k_smem,
        )
        v_pipe = tle.pipe(
            capacity=NUM_BUFFERS_KV,
            scope="cta",
            name="fa3_v_stage",
            readers=("c0", "c1"),
            kv=v_smem,
        )
        k_reader0 = k_pipe.reader("c0")
        k_reader1 = k_pipe.reader("c1")
        v_reader0 = v_pipe.reader("c0")
        v_reader1 = v_pipe.reader("c1")
    else:
        k_pipe = tle.pipe(
            capacity=NUM_BUFFERS_KV,
            scope="cta",
            name="fa3_k_stage",
            kv=k_smem,
        )
        v_pipe = tle.pipe(
            capacity=NUM_BUFFERS_KV,
            scope="cta",
            name="fa3_v_stage",
            kv=v_smem,
        )
        k_reader0 = k_pipe.reader()
        v_reader0 = v_pipe.reader()

    q_empties = tle.gpu.alloc_barriers(
        num_barriers=Q_STAGE_CAPACITY,
        arrive_count=1,
        init=tle.gpu.READY,
    )
    q_fulls = tle.gpu.alloc_barriers(
        num_barriers=Q_STAGE_CAPACITY,
        arrive_count=1,
        expect_bytes=BM_SPLIT * HEAD_DIM_PADDED * 2,
    )
    q_fulls_manual = tle.gpu.alloc_barriers(
        num_barriers=Q_STAGE_CAPACITY,
        arrive_count=1,
    )
    pingpong = tle.gpu.alloc_barriers(
        num_barriers=2,
        arrive_count=THREADS_IN_MMA_GROUPS,
    )
    ping_to_c0 = pingpong[0]
    ping_to_c1 = pingpong[1]
    o_store_ready = tle.gpu.alloc_barriers(
        num_barriers=NUM_MMA_GROUPS,
        arrive_count=THREADS_IN_MMA_GROUPS // NUM_MMA_GROUPS,
    )

    if DYNAMIC_SCHEDULER:
        scheduler_state = tle.gpu.alloc(
            [1],
            dtype=tl.int32,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        scheduler_barriers = tle.gpu.alloc_barriers(
            num_barriers=2,
            arrive_count=THREADS_IN_MMA_GROUPS + 128,
        )
        scheduler_empty = scheduler_barriers[0]
        scheduler_full = scheduler_barriers[1]
    else:
        # warp_specialize cannot capture None.  These aliases are compile-time
        # dead in the static scheduler specialization.
        scheduler_state = q_smem
        scheduler_empty = q_empties[0]
        scheduler_full = q_empties[0]

    # warp_specialize lowers partition arguments to explicit IR captures
    # and cannot capture Python None.  These pointers are only read behind
    # their matching constexpr flags, so use a valid, never-dereferenced
    # fallback for disabled optional inputs.
    if is_seqused_k:
        ws_seqused_k_ptr = seqused_k_ptr
    else:
        ws_seqused_k_ptr = q_ptr
    if is_paged:
        ws_page_table_ptr = page_table_ptr
    else:
        ws_page_table_ptr = q_ptr
    if is_alibi:
        ws_alibi_slopes_ptr = alibi_slopes_ptr
    else:
        ws_alibi_slopes_ptr = q_ptr
    if is_s_aux:
        ws_s_aux_ptr = s_aux_ptr
    else:
        ws_s_aux_ptr = q_ptr
    tl.static_assert(is_paged or USE_TMA_KV, "dense KV producer supports only TMA")
    USE_HOST_Q_DESC: tl.constexpr = HOST_Q and USE_TMA_QO
    USE_HOST_KV_DESC: tl.constexpr = STAGED_KV and ACTIVE_WGMMA_N == (
        64 if d == 256 else 128
    )
    NEED_O_DESC: tl.constexpr = (
        (not SPLIT_KV) and USE_TMA_QO and (PACK_GQA or HEAD_DIM_PADDED < 256)
    )

    # Keep these argument tuples inline.  Assigning a mixed runtime/constexpr
    # tuple to a local first materializes its constexpr entries as scalar
    # tensors, which makes descriptor block shapes invalid in the partitions.
    CONSUMER_MAXNREG: tl.constexpr = (
        248
        if NUM_MMA_GROUPS == 1
        else (
            216
            if (is_paged and PAGED_KV_NON_TMA_EFFECTIVE and HEAD_DIM_PADDED == 256)
            else (240 if (STAGED_KV and HEAD_DIM_PADDED == 128) else 232)
        )
    )
    if NUM_MMA_GROUPS == 2:
        tle.gpu.warp_specialize(
            [
                (
                    _flash_varlen_fwd_v3_tle_persistent_producer,
                    (
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        q_row_stride,
                        k_row_stride,
                        v_row_stride,
                        q_head_stride,
                        k_head_stride,
                        v_head_stride,
                        cu_seqlens_q_ptr,
                        is_seqused_k,
                        cu_seqlens_k_ptr,
                        ws_seqused_k_ptr,
                        b,
                        bk,
                        h,
                        hk,
                        h_hk_ratio,
                        seqlen_q,
                        seqlen_k,
                        d,
                        is_causal,
                        is_local,
                        window_size_left,
                        window_size_right,
                        is_paged,
                        ws_page_table_ptr,
                        page_table_batch_stride,
                        block_size,
                        page_stride_rows,
                        host_q_desc if USE_HOST_Q_DESC else q_smem,
                        host_k_desc if USE_HOST_KV_DESC else q_smem,
                        host_v_desc if USE_HOST_KV_DESC else q_smem,
                        STAGED_KV,
                        HOST_Q,
                        stage_offsets_ptr,
                        short_q_offsets_ptr,
                        SELECTIVE_STAGE_MODE,
                        q_smem,
                        q_writer0,
                        k_pipe.writer(),
                        v_pipe.writer(),
                        q_empties,
                        q_fulls,
                        q_fulls_manual,
                        scheduler_counter_ptr,
                        scheduler_state,
                        scheduler_empty,
                        scheduler_full,
                        BLOCK_M,
                        HEAD_DIM_PADDED,
                        ACTIVE_WGMMA_N,
                        NUM_BUFFERS_Q,
                        NUM_MMA_GROUPS,
                        BM_SPLIT,
                        USE_TMA_QO,
                        Q_PIPE_ASYNC_EFFECTIVE,
                        PAGED_KV_NON_TMA_EFFECTIVE if is_paged else False,
                        STAGGER_KV
                        if (is_paged and PAGED_KV_NON_TMA_EFFECTIVE)
                        else False,
                        PACK_GQA,
                        RAGGED_SCHEDULER,
                        HEADS_IN_L2,
                        DYNAMIC_SCHEDULER,
                        SPLIT_KV,
                        MAX_SPLITS,
                        EXPLICIT_SPLIT_K_CHUNK,
                    ),
                ),
                (
                    _flash_varlen_fwd_v3_tle_persistent_consumer,
                    (
                        q_ptr,
                        k_ptr,
                        o_ptr,
                        o_desc if NEED_O_DESC else q_smem,
                        softmax_lse_ptr,
                        partial_out_ptr,
                        partial_lse_ptr,
                        stage_offsets_ptr,
                        short_q_offsets_ptr,
                        partial_total_q,
                        o_row_stride,
                        o_head_stride,
                        cu_seqlens_q_ptr,
                        is_seqused_k,
                        cu_seqlens_k_ptr,
                        ws_seqused_k_ptr,
                        b,
                        h,
                        hk,
                        seqlen_q,
                        d,
                        is_softcap,
                        softcap,
                        scale_softmax,
                        scale_softmax_log2,
                        is_causal,
                        is_local,
                        window_size_left,
                        window_size_right,
                        is_alibi,
                        ws_alibi_slopes_ptr,
                        alibi_slopes_batch_stride,
                        is_s_aux,
                        ws_s_aux_ptr,
                        total_q,
                        k_row_stride,
                        k_head_stride,
                        ws_page_table_ptr,
                        page_table_batch_stride,
                        block_size,
                        page_stride_rows,
                        q_smem,
                        q_reader0,
                        k_reader0,
                        v_reader0,
                        q_empties,
                        q_fulls,
                        q_fulls_manual,
                        ping_to_c0,
                        ping_to_c1,
                        o_store_ready,
                        scheduler_state,
                        scheduler_empty,
                        scheduler_full,
                        BLOCK_M,
                        BLOCK_N,
                        HEAD_DIM_PADDED,
                        ACTIVE_WGMMA_N,
                        NUM_BUFFERS_Q,
                        NUM_MMA_GROUPS,
                        BM_SPLIT,
                        USE_TMA_QO,
                        Q_PIPE_ASYNC_EFFECTIVE,
                        REUSE_Q_SMEM_O,
                        0,
                        PACK_GQA,
                        RESCALE_O_BEFORE_PV,
                        EARLY_CAST_P,
                        RAGGED_SCHEDULER,
                        HEADS_IN_L2,
                        DYNAMIC_SCHEDULER,
                        SPLIT_KV,
                        MAX_SPLITS,
                        EXPLICIT_SPLIT_K_CHUNK,
                        STORE_LSE,
                        SELECTIVE_STAGE_MODE,
                    ),
                ),
                (
                    _flash_varlen_fwd_v3_tle_persistent_consumer,
                    (
                        q_ptr,
                        k_ptr,
                        o_ptr,
                        o_desc if NEED_O_DESC else q_smem,
                        softmax_lse_ptr,
                        partial_out_ptr,
                        partial_lse_ptr,
                        stage_offsets_ptr,
                        short_q_offsets_ptr,
                        partial_total_q,
                        o_row_stride,
                        o_head_stride,
                        cu_seqlens_q_ptr,
                        is_seqused_k,
                        cu_seqlens_k_ptr,
                        ws_seqused_k_ptr,
                        b,
                        h,
                        hk,
                        seqlen_q,
                        d,
                        is_softcap,
                        softcap,
                        scale_softmax,
                        scale_softmax_log2,
                        is_causal,
                        is_local,
                        window_size_left,
                        window_size_right,
                        is_alibi,
                        ws_alibi_slopes_ptr,
                        alibi_slopes_batch_stride,
                        is_s_aux,
                        ws_s_aux_ptr,
                        total_q,
                        k_row_stride,
                        k_head_stride,
                        ws_page_table_ptr,
                        page_table_batch_stride,
                        block_size,
                        page_stride_rows,
                        q_smem,
                        q_reader1,
                        k_reader1,
                        v_reader1,
                        q_empties,
                        q_fulls,
                        q_fulls_manual,
                        ping_to_c0,
                        ping_to_c1,
                        o_store_ready,
                        scheduler_state,
                        scheduler_empty,
                        scheduler_full,
                        BLOCK_M,
                        BLOCK_N,
                        HEAD_DIM_PADDED,
                        ACTIVE_WGMMA_N,
                        NUM_BUFFERS_Q,
                        NUM_MMA_GROUPS,
                        BM_SPLIT,
                        USE_TMA_QO,
                        Q_PIPE_ASYNC_EFFECTIVE,
                        REUSE_Q_SMEM_O,
                        1,
                        PACK_GQA,
                        RESCALE_O_BEFORE_PV,
                        EARLY_CAST_P,
                        RAGGED_SCHEDULER,
                        HEADS_IN_L2,
                        DYNAMIC_SCHEDULER,
                        SPLIT_KV,
                        MAX_SPLITS,
                        EXPLICIT_SPLIT_K_CHUNK,
                        STORE_LSE,
                        SELECTIVE_STAGE_MODE,
                    ),
                ),
            ],
            [
                NUM_MMA_WARPS // NUM_MMA_GROUPS,
                NUM_MMA_WARPS // NUM_MMA_GROUPS,
            ],
            [CONSUMER_MAXNREG, CONSUMER_MAXNREG],
        )
    else:
        tle.gpu.warp_specialize(
            [
                (
                    _flash_varlen_fwd_v3_tle_persistent_producer,
                    (
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        q_row_stride,
                        k_row_stride,
                        v_row_stride,
                        q_head_stride,
                        k_head_stride,
                        v_head_stride,
                        cu_seqlens_q_ptr,
                        is_seqused_k,
                        cu_seqlens_k_ptr,
                        ws_seqused_k_ptr,
                        b,
                        bk,
                        h,
                        hk,
                        h_hk_ratio,
                        seqlen_q,
                        seqlen_k,
                        d,
                        is_causal,
                        is_local,
                        window_size_left,
                        window_size_right,
                        is_paged,
                        ws_page_table_ptr,
                        page_table_batch_stride,
                        block_size,
                        page_stride_rows,
                        host_q_desc if USE_HOST_Q_DESC else q_smem,
                        host_k_desc if USE_HOST_KV_DESC else q_smem,
                        host_v_desc if USE_HOST_KV_DESC else q_smem,
                        STAGED_KV,
                        HOST_Q,
                        stage_offsets_ptr,
                        short_q_offsets_ptr,
                        SELECTIVE_STAGE_MODE,
                        q_smem,
                        q_writer0,
                        k_pipe.writer(),
                        v_pipe.writer(),
                        q_empties,
                        q_fulls,
                        q_fulls_manual,
                        scheduler_counter_ptr,
                        scheduler_state,
                        scheduler_empty,
                        scheduler_full,
                        BLOCK_M,
                        HEAD_DIM_PADDED,
                        ACTIVE_WGMMA_N,
                        NUM_BUFFERS_Q,
                        NUM_MMA_GROUPS,
                        BM_SPLIT,
                        USE_TMA_QO,
                        Q_PIPE_ASYNC_EFFECTIVE,
                        PAGED_KV_NON_TMA_EFFECTIVE if is_paged else False,
                        STAGGER_KV
                        if (is_paged and PAGED_KV_NON_TMA_EFFECTIVE)
                        else False,
                        PACK_GQA,
                        RAGGED_SCHEDULER,
                        HEADS_IN_L2,
                        DYNAMIC_SCHEDULER,
                        SPLIT_KV,
                        MAX_SPLITS,
                        EXPLICIT_SPLIT_K_CHUNK,
                    ),
                ),
                (
                    _flash_varlen_fwd_v3_tle_persistent_consumer,
                    (
                        q_ptr,
                        k_ptr,
                        o_ptr,
                        o_desc if NEED_O_DESC else q_smem,
                        softmax_lse_ptr,
                        partial_out_ptr,
                        partial_lse_ptr,
                        stage_offsets_ptr,
                        short_q_offsets_ptr,
                        partial_total_q,
                        o_row_stride,
                        o_head_stride,
                        cu_seqlens_q_ptr,
                        is_seqused_k,
                        cu_seqlens_k_ptr,
                        ws_seqused_k_ptr,
                        b,
                        h,
                        hk,
                        seqlen_q,
                        d,
                        is_softcap,
                        softcap,
                        scale_softmax,
                        scale_softmax_log2,
                        is_causal,
                        is_local,
                        window_size_left,
                        window_size_right,
                        is_alibi,
                        ws_alibi_slopes_ptr,
                        alibi_slopes_batch_stride,
                        is_s_aux,
                        ws_s_aux_ptr,
                        total_q,
                        k_row_stride,
                        k_head_stride,
                        ws_page_table_ptr,
                        page_table_batch_stride,
                        block_size,
                        page_stride_rows,
                        q_smem,
                        q_reader0,
                        k_reader0,
                        v_reader0,
                        q_empties,
                        q_fulls,
                        q_fulls_manual,
                        ping_to_c0,
                        ping_to_c1,
                        o_store_ready,
                        scheduler_state,
                        scheduler_empty,
                        scheduler_full,
                        BLOCK_M,
                        BLOCK_N,
                        HEAD_DIM_PADDED,
                        ACTIVE_WGMMA_N,
                        NUM_BUFFERS_Q,
                        NUM_MMA_GROUPS,
                        BM_SPLIT,
                        USE_TMA_QO,
                        Q_PIPE_ASYNC_EFFECTIVE,
                        REUSE_Q_SMEM_O,
                        0,
                        PACK_GQA,
                        RESCALE_O_BEFORE_PV,
                        EARLY_CAST_P,
                        RAGGED_SCHEDULER,
                        HEADS_IN_L2,
                        DYNAMIC_SCHEDULER,
                        SPLIT_KV,
                        MAX_SPLITS,
                        EXPLICIT_SPLIT_K_CHUNK,
                        STORE_LSE,
                        SELECTIVE_STAGE_MODE,
                    ),
                ),
            ],
            [NUM_MMA_WARPS // NUM_MMA_GROUPS],
            [232],
        )


_PERSISTENT_FAST_CACHE_MAXSIZE = 512
_PERSISTENT_FAST_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_EAGER_DYNAMIC_SCHED_COUNTERS: dict[tuple[int, int], torch.Tensor] = {}


def _select_deterministic_persistent_config(
    *,
    head_size: int,
    staged_kv: bool,
    is_paged: bool,
    paged_kv_non_tma: bool,
    pack_gqa: bool,
    batch_size: int,
    num_heads_k: int,
    max_seqlen_k: int,
    total_q: int = 0,
    max_splits: int = 1,
    split_kv: bool = False,
    is_fp16: bool = True,
    selective_stage_mode: int = 0,
):
    if head_size == 128:
        if staged_kv or not is_paged:
            if batch_size == 1 and max_seqlen_k <= 512:
                return make_persistent_config(
                    block_n=128,
                    num_buffers_kv=2,
                    num_buffers_q=1,
                    block_m=128,
                    num_mma_groups=2,
                    use_tma_qo=True,
                    stagger_kv=False,
                    early_cast_p=True,
                )
            return make_persistent_config(
                block_n=128,
                num_buffers_kv=2,
                num_buffers_q=2,
                block_m=128,
                num_mma_groups=2,
                use_tma_qo=True,
                stagger_kv=(
                    batch_size > 1 and max_seqlen_k >= 2048 and total_q >= 4096
                ),
            )
        return make_persistent_config(
            block_n=128,
            num_buffers_kv=2,
            num_buffers_q=1,
            block_m=128,
            num_mma_groups=2,
            use_tma_qo=True,
            stagger_kv=paged_kv_non_tma,
        )
    if head_size == 256:
        if selective_stage_mode == 2:
            return make_persistent_config(
                block_n=64,
                num_buffers_kv=2,
                num_buffers_q=1,
                block_m=64,
                num_mma_groups=1,
                use_tma_qo=True,
                stagger_kv=paged_kv_non_tma,
                early_cast_p=True,
            )
        if staged_kv:
            return make_persistent_config(
                block_n=64,
                num_buffers_kv=2,
                num_buffers_q=1,
                block_m=128,
                num_mma_groups=2,
                use_tma_qo=True,
                stagger_kv=False,
                early_cast_p=(num_heads_k == 1 and is_fp16),
            )
        if (
            split_kv
            and is_paged
            and pack_gqa
            and (batch_size == 1 or 5 <= max_splits <= 12)
        ):
            return make_persistent_config(
                block_n=64,
                num_buffers_kv=2,
                num_buffers_q=1,
                block_m=64,
                num_mma_groups=1,
                use_tma_qo=True,
                stagger_kv=paged_kv_non_tma,
                early_cast_p=True,
            )
        if split_kv and is_paged and pack_gqa:
            return make_persistent_config(
                block_n=64,
                num_buffers_kv=2,
                num_buffers_q=1,
                block_m=128,
                num_mma_groups=2,
                use_tma_qo=True,
                stagger_kv=paged_kv_non_tma,
                early_cast_p=True,
            )
        if is_paged and paged_kv_non_tma and not pack_gqa:
            return make_persistent_config(
                block_n=64,
                num_buffers_kv=2,
                num_buffers_q=1,
                block_m=64,
                num_mma_groups=1,
                use_tma_qo=False,
                stagger_kv=True,
                early_cast_p=True,
            )
        if (
            is_paged
            and batch_size <= 16
            and num_heads_k <= 2
            and max_seqlen_k <= 2048
            and total_q <= 2048
        ):
            # BM=64 doubles CTA concurrency on small-batch short D=256 prefill
            # (e.g. B=1, HK=1..2, totQ<=2048), while larger batches keep BM=128/G=2.
            return make_persistent_config(
                block_n=64,
                num_buffers_kv=2,
                num_buffers_q=1,
                block_m=64,
                num_mma_groups=1,
                use_tma_qo=pack_gqa,
                stagger_kv=paged_kv_non_tma,
                early_cast_p=(batch_size == 1),
            )
        return make_persistent_config(
            block_n=64,
            num_buffers_kv=2,
            num_buffers_q=1,
            block_m=128,
            num_mma_groups=2,
            use_tma_qo=True,
            stagger_kv=(is_paged and paged_kv_non_tma),
            early_cast_p=(num_heads_k == 1),
        )
    return None


_PERSISTENT_CONSTEXPR_NAMES = (
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "ACTIVE_WGMMA_N",
    "NUM_BUFFERS_Q",
    "NUM_BUFFERS_KV",
    "NUM_MMA_WARPS",
    "NUM_MMA_GROUPS",
    "Q_STAGE_CAPACITY",
    "USE_TMA_QO",
    "Q_PIPE_ASYNC",
    "REUSE_Q_SMEM_O",
    "USE_TMA_KV",
    "PAGED_KV_NON_TMA",
    "PACK_GQA",
    "RAGGED_SCHEDULER",
    "HEADS_IN_L2",
    "DYNAMIC_SCHEDULER",
    "SPLIT_KV",
    "MAX_SPLITS",
    "EXPLICIT_SPLIT_K_CHUNK",
    "STORE_LSE",
    "PAGED_PREFILL_PROFILE",
    "SM_COUNT_PROFILE",
    "EXACT_PAGED_KV_TILES",
    "AUTOTUNE_POLICY_VERSION",
    "PAGED_GATHER_MODE",
    "STAGGER_KV",
    "RESCALE_O_BEFORE_PV",
    "EARLY_CAST_P",
    "SELECTIVE_STAGE_MODE",
)


def _build_persistent_kwargs(constexpr_vals: tuple) -> dict:
    return dict(zip(_PERSISTENT_CONSTEXPR_NAMES, constexpr_vals))


def _run_persistent_fast(
    *,
    cfg,
    grid_x: int,
    fwd_args: tuple,
    q_desc,
    k_desc,
    v_desc,
    staged_kv: bool,
    host_q: bool,
    o_desc,
    scheduler_counter,
    partial_out,
    partial_lse,
    stage_offsets,
    short_q_offsets,
    partial_total_q: int,
    selective_stage_mode: int,
    paged_kv_non_tma: bool,
    pack_gqa: bool,
    ragged_scheduler: bool,
    resolved_heads_in_l2: int,
    dynamic_scheduler: bool,
    split_kv: bool,
    max_splits: int,
    explicit_split_k_chunk: int,
    store_lse: bool,
    paged_prefill_profile: bool,
    sm_count_profile: int,
    exact_paged_kv_tiles: bool,
    paged_gather_mode: int,
    stream_id=None,
):
    jit_fn = flash_varlen_fwd_v3_tle_kernel.jit_function
    kw = cfg.kwargs
    head_size = fwd_args[25]
    block_k_val = padded_head_dim(head_size)
    stagger_kv = kw.get("STAGGER_KV", False)
    rescale_o_before_pv = kw.get("RESCALE_O_BEFORE_PV", False)
    early_cast_p = kw.get("EARLY_CAST_P", False)
    constexpr_vals = (
        kw["BLOCK_M"],
        kw["BLOCK_N"],
        block_k_val,
        kw["ACTIVE_WGMMA_N"],
        kw["NUM_BUFFERS_Q"],
        kw["NUM_BUFFERS_KV"],
        kw["NUM_MMA_WARPS"],
        kw["NUM_MMA_GROUPS"],
        kw["Q_STAGE_CAPACITY"],
        kw["USE_TMA_QO"],
        kw["Q_PIPE_ASYNC"],
        kw["REUSE_Q_SMEM_O"],
        kw["USE_TMA_KV"],
        paged_kv_non_tma,
        pack_gqa,
        ragged_scheduler,
        resolved_heads_in_l2,
        dynamic_scheduler,
        split_kv,
        max_splits,
        explicit_split_k_chunk,
        store_lse,
        paged_prefill_profile,
        sm_count_profile,
        exact_paged_kv_tiles,
        PERSISTENT_AUTOTUNE_POLICY_VERSION,
        paged_gather_mode,
        stagger_kv,
        rescale_o_before_pv,
        early_cast_p,
        selective_stage_mode,
    )
    pos_args = (
        *fwd_args,
        q_desc,
        k_desc,
        v_desc,
        staged_kv,
        host_q,
        o_desc,
        scheduler_counter,
        partial_out,
        partial_lse,
        stage_offsets,
        short_q_offsets,
        partial_total_q,
    )
    has_hook = False
    enter_hook = triton.knobs.runtime.launch_enter_hook
    if enter_hook is not None:
        try:
            has_hook = bool(enter_hook.calls)
        except AttributeError:
            has_hook = True
    exit_hook = triton.knobs.runtime.launch_exit_hook
    if not has_hook and exit_hook is not None:
        try:
            has_hook = bool(exit_hook.calls)
        except AttributeError:
            has_hook = True
    if has_hook:
        all_kwargs = _build_persistent_kwargs(constexpr_vals)
        return jit_fn[(grid_x,)](*pos_args, **all_kwargs, num_warps=cfg.num_warps)

    # Include non-do_not_specialize stride signatures and pointer alignment
    # in the cache key so Triton's compiled specialization always matches.
    q_ptr, k_ptr, v_ptr, o_ptr = fwd_args[0], fwd_args[1], fwd_args[2], fwd_args[3]
    stride_sig = (
        fwd_args[5] == 1,
        (fwd_args[5] & 15) == 0,
        fwd_args[6] == 1,
        (fwd_args[6] & 15) == 0,
        fwd_args[7] == 1,
        (fwd_args[7] & 15) == 0,
        fwd_args[8] == 1,
        (fwd_args[8] & 15) == 0,
        fwd_args[9] == 1,
        (fwd_args[9] & 15) == 0,
        fwd_args[10] == 1,
        (fwd_args[10] & 15) == 0,
        fwd_args[11] == 1,
        (fwd_args[11] & 15) == 0,
        fwd_args[12] == 1,
        (fwd_args[12] & 15) == 0,
        fwd_args[42] == 1,
        (fwd_args[42] & 15) == 0,
    )
    sk_ptr = fwd_args[17]
    alibi_ptr = fwd_args[36]
    s_aux_ptr = fwd_args[39]
    align_mask = (
        ((q_ptr.data_ptr() & 15) == 0)
        | (((k_ptr.data_ptr() & 15) == 0) << 1)
        | (((v_ptr.data_ptr() & 15) == 0) << 2)
        | (((o_ptr.data_ptr() & 15) == 0) << 3)
        | (((fwd_args[4].data_ptr() & 15) == 0) << 4)
        | (((fwd_args[14].data_ptr() & 15) == 0) << 5)
        | (((fwd_args[16].data_ptr() & 15) == 0) << 6)
        | (((0 if sk_ptr is None else (sk_ptr.data_ptr() & 15) == 0)) << 7)
        | (((0 if alibi_ptr is None else (alibi_ptr.data_ptr() & 15) == 0)) << 8)
        | (((0 if s_aux_ptr is None else (s_aux_ptr.data_ptr() & 15) == 0)) << 9)
        | (((fwd_args[41].data_ptr() & 15) == 0) << 10)
        | (((scheduler_counter.data_ptr() & 15) == 0) << 11)
        | (((partial_out.data_ptr() & 15) == 0) << 12)
        | (((partial_lse.data_ptr() & 15) == 0) << 13)
        | (((stage_offsets.data_ptr() & 15) == 0) << 14)
        | (((short_q_offsets.data_ptr() & 15) == 0) << 15)
    )
    # Constexpr ABI fields inside fwd_args: is_seqused_k[15], h[20], hk[21],
    # h_hk_ratio[22], d[25], is_softcap[26], softcap[27], scale_softmax[28],
    # scale_softmax_log2[29], is_causal[30], is_local[31], window_left[32],
    # window_right[33], is_paged[34], is_alibi[35], alibi_slopes_batch_stride[37],
    # is_s_aux[38], page_table_batch_stride[42], block_size[43].
    cache_key = (
        o_ptr.device.index,
        o_ptr.dtype,
        fwd_args[15],
        fwd_args[20],
        fwd_args[21],
        fwd_args[22],
        fwd_args[25],
        fwd_args[26],
        fwd_args[27],
        fwd_args[28],
        fwd_args[29],
        fwd_args[30],
        fwd_args[31],
        fwd_args[32],
        fwd_args[33],
        fwd_args[34],
        fwd_args[35],
        fwd_args[37],
        fwd_args[38],
        fwd_args[42],
        fwd_args[43],
        staged_kv,
        host_q,
        isinstance(q_desc, TensorDescriptor),
        isinstance(k_desc, TensorDescriptor),
        isinstance(o_desc, TensorDescriptor),
        stride_sig,
        align_mask,
        constexpr_vals,
        cfg.num_warps,
    )
    entry = _PERSISTENT_FAST_CACHE.get(cache_key)
    if entry is None:
        all_kwargs = _build_persistent_kwargs(constexpr_vals)
        ck = jit_fn.warmup(
            *pos_args, **all_kwargs, grid=(grid_x,), num_warps=cfg.num_warps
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
        _PERSISTENT_FAST_CACHE[cache_key] = entry
        if len(_PERSISTENT_FAST_CACHE) > _PERSISTENT_FAST_CACHE_MAXSIZE:
            _PERSISTENT_FAST_CACHE.popitem(last=False)
    else:
        _PERSISTENT_FAST_CACHE.move_to_end(cache_key)
    ck, run_fn, fn_handle, packed_meta, direct_launch, coop, pdl = entry
    stream = (
        torch_device_fn.current_stream(o_ptr.device).cuda_stream
        if stream_id is None
        else stream_id
    )
    launch_vals = (*pos_args, *constexpr_vals)
    if direct_launch:
        run_fn.launch(
            grid_x,
            1,
            1,
            stream,
            fn_handle,
            coop,
            pdl,
            None,
            None,
            packed_meta,
            None,
            None,
            None,
            *launch_vals,
        )
    else:
        run_fn(
            grid_x,
            1,
            1,
            stream,
            fn_handle,
            packed_meta,
            None,
            None,
            None,
            *launch_vals,
        )
    return ck


def launch_persistent(
    fwd_args,
    *,
    output,
    staged_kv=False,
    compact_prefill=False,
    total_q,
    head_size,
    num_sms,
    max_seqlen_k,
    batch_size,
    num_heads,
    num_heads_k,
    effective_max_q,
    effective_num_heads,
    pack_factor,
    pack_gqa,
    paged_gather_mode,
    paged_kv_non_tma,
    exact_paged_kv_tiles,
    ragged_scheduler,
    heads_in_l2,
    dynamic_scheduler,
    store_lse,
    paged_prefill_profile=False,
    partial_out=None,
    partial_lse=None,
    max_splits=1,
    explicit_split_k_chunk=12 * 128,
    scheduler_counter=None,
    stream_id=None,
    capturing=None,
    stage_offsets=None,
    short_q_offsets=None,
    partial_total_q=None,
    selective_stage_mode=0,
    stage_cap=0,
):
    """Launch the long family using its private persistent grid."""
    gqa_ratio = num_heads // num_heads_k
    split_kv = partial_out is not None
    sm_count_profile = select_sm_count_profile(num_sms)
    is_paged = fwd_args[34]
    block_size = fwd_args[43]
    is_local = fwd_args[31]
    is_alibi = fwd_args[35]
    is_softcap = fwd_args[26]
    is_s_aux = fwd_args[38]
    det_cfg = None
    if (
        (
            not split_kv
            or (
                head_size == 256
                and pack_gqa
                and paged_kv_non_tma
                and batch_size <= 16
            )
        )
        and not is_local
        and not is_alibi
        and not is_softcap
        and not is_s_aux
        and head_size in (128, 256)
        and (not is_paged or block_size in (16, 32))
        and (batch_size <= 16 or total_q <= 16384 or selective_stage_mode > 0)
    ):
        cand_cfg = _select_deterministic_persistent_config(
            head_size=head_size,
            staged_kv=staged_kv,
            is_paged=is_paged,
            paged_kv_non_tma=paged_kv_non_tma,
            pack_gqa=pack_gqa,
            batch_size=batch_size,
            num_heads_k=num_heads_k,
            max_seqlen_k=max_seqlen_k,
            total_q=total_q,
            max_splits=max_splits,
            split_kv=split_kv,
            is_fp16=(output.dtype == torch.float16),
            selective_stage_mode=selective_stage_mode,
        )
        if cand_cfg is not None:
            smem_budget = (
                225 * 1024
                if cand_cfg.kwargs["ACTIVE_WGMMA_N"] != cand_cfg.kwargs["BLOCK_N"]
                else 220 * 1024
            )
            if config_smem_bytes(cand_cfg, head_size, pack_gqa=pack_gqa) <= smem_budget:
                det_cfg = cand_cfg

    if det_cfg is not None:
        num_mma_groups = det_cfg.kwargs["NUM_MMA_GROUPS"]
        block_m = det_cfg.kwargs["BLOCK_M"]
        _, _, resolved_heads_in_l2 = persistent_launch_plan(
            heads_in_l2=heads_in_l2,
            allow_head_swizzle=not split_kv,
            pack_gqa=pack_gqa,
            gqa_ratio=gqa_ratio,
            effective_num_heads=effective_num_heads,
            max_seqlen_k=max_seqlen_k,
            head_size=head_size,
            element_size=output.element_size(),
        )
    else:
        num_mma_groups, block_m, resolved_heads_in_l2 = persistent_launch_plan(
            heads_in_l2=heads_in_l2,
            allow_head_swizzle=not split_kv,
            pack_gqa=pack_gqa,
            gqa_ratio=gqa_ratio,
            effective_num_heads=effective_num_heads,
            max_seqlen_k=max_seqlen_k,
            head_size=head_size,
            element_size=output.element_size(),
        )
    o_block_rows = block_m // num_mma_groups
    o_block_heads = 1
    if pack_gqa:
        o_block_rows //= pack_factor
        o_block_heads = pack_factor
    need_o_desc = (
        not split_kv
        and (pack_gqa or head_size < 256)
        and (det_cfg is None or det_cfg.kwargs["USE_TMA_QO"])
    )
    if need_o_desc:
        o_desc = TensorDescriptor(
            output,
            shape=[total_q, num_heads, head_size],
            strides=[output.stride(-3), output.stride(-2), 1],
            # Match the kernel's BLOCK_K heuristic.  TensorDescriptor block
            # dimensions must be powers of two, whereas FA's generic rounded
            # head dimension can be 192.
            block_shape=[
                o_block_rows,
                o_block_heads,
                padded_head_dim(head_size),
            ],
        )
    else:
        o_desc = output
    host_q = (
        compact_prefill
        and not ragged_scheduler
        and pack_gqa
        and head_size in (128, 256)
        and output.dtype in (torch.float16, torch.bfloat16)
        and not split_kv
        and effective_max_q >= 256 * pack_factor
        and effective_max_q % block_m == 0
    )
    if host_q and (det_cfg is None or det_cfg.kwargs["USE_TMA_QO"]):
        query = fwd_args[0]
        q_desc = TensorDescriptor(
            query,
            list(query.shape),
            list(query.stride()),
            [o_block_rows, o_block_heads, padded_head_dim(head_size)],
        )
    else:
        q_desc = output
    if staged_kv and selective_stage_mode == 1:
        k, v = fwd_args[1:3]
        shape = [stage_cap, num_heads_k * head_size]
        strides = [num_heads_k * head_size, 1]
        host_kv_block_n = 64 if head_size == 256 else 128
        k_desc = TensorDescriptor(
            k, shape, strides, [host_kv_block_n, padded_head_dim(head_size)]
        )
        v_desc = TensorDescriptor(
            v, shape, strides, [host_kv_block_n, padded_head_dim(head_size)]
        )
    elif staged_kv:
        k, v = fwd_args[1:3]
        shape = [batch_size, max_seqlen_k, num_heads_k * head_size]
        strides = [max_seqlen_k * num_heads_k * head_size, num_heads_k * head_size, 1]
        host_kv_block_n = 64 if head_size == 256 else 128
        k_desc = TensorDescriptor(
            k, shape, strides, [1, host_kv_block_n, padded_head_dim(head_size)]
        )
        v_desc = TensorDescriptor(
            v, shape, strides, [1, host_kv_block_n, padded_head_dim(head_size)]
        )
    else:
        k_desc = v_desc = output
    if scheduler_counter is None:
        is_capturing = (
            torch_device_fn.is_current_stream_capturing()
            if capturing is None
            else capturing
        )
        if dynamic_scheduler and not split_kv and not is_capturing:
            sid = (
                torch_device_fn.current_stream(output.device).cuda_stream
                if stream_id is None
                else stream_id
            )
            skey = (output.device.index, sid)
            scheduler_counter = _EAGER_DYNAMIC_SCHED_COUNTERS.get(skey)
            if scheduler_counter is None:
                scheduler_counter = torch.empty((1,), dtype=torch.int32, device=output.device)
                _EAGER_DYNAMIC_SCHED_COUNTERS[skey] = scheduler_counter
        elif dynamic_scheduler and not split_kv:
            scheduler_counter = torch.empty((1,), dtype=torch.int32, device=output.device)
        else:
            # Static scheduler never touches scheduler_counter_ptr; reuse output.
            scheduler_counter = output
    # Split-KV supplies a cached counter reset by its preceding combine.
    # The non-split path has no combine, so initialize before each launch.
    if dynamic_scheduler and not split_kv:
        _run_compiled_kernel(
            (
                "reset_scheduler_counter",
                scheduler_counter.device.index,
                (scheduler_counter.data_ptr() & 15) == 0,
            ),
            _reset_scheduler_counter,
            (1,),
            (scheduler_counter,),
            num_warps=1,
            device=scheduler_counter.device,
            stream_id=stream_id,
        )
    if not split_kv:
        partial_out = output
        partial_lse = output
    stage_offsets_arg = fwd_args[14] if stage_offsets is None else stage_offsets
    short_q_offsets_arg = fwd_args[14] if short_q_offsets is None else short_q_offsets
    eff_partial_total_q = total_q if partial_total_q is None else partial_total_q
    if det_cfg is not None:
        det_bm = det_cfg.kwargs["BLOCK_M"]
        if ragged_scheduler:
            m_tiles = (total_q * pack_factor + det_bm - 1) // det_bm + batch_size - 1
            work = m_tiles * effective_num_heads * max_splits
        else:
            m_tiles = (effective_max_q + det_bm - 1) // det_bm
            work = m_tiles * batch_size * effective_num_heads * max_splits
        grid_x = min(num_sms, work)
        return _run_persistent_fast(
            cfg=det_cfg,
            grid_x=grid_x,
            fwd_args=fwd_args,
            q_desc=q_desc,
            k_desc=k_desc,
            v_desc=v_desc,
            staged_kv=staged_kv,
            host_q=host_q,
            o_desc=o_desc,
            scheduler_counter=scheduler_counter,
            partial_out=partial_out,
            partial_lse=partial_lse,
            stage_offsets=stage_offsets_arg,
            short_q_offsets=short_q_offsets_arg,
            partial_total_q=eff_partial_total_q,
            selective_stage_mode=selective_stage_mode,
            paged_kv_non_tma=paged_kv_non_tma,
            pack_gqa=pack_gqa,
            ragged_scheduler=ragged_scheduler,
            resolved_heads_in_l2=resolved_heads_in_l2,
            dynamic_scheduler=dynamic_scheduler,
            split_kv=split_kv,
            max_splits=max_splits,
            explicit_split_k_chunk=explicit_split_k_chunk,
            store_lse=store_lse,
            paged_prefill_profile=paged_prefill_profile,
            sm_count_profile=sm_count_profile,
            exact_paged_kv_tiles=exact_paged_kv_tiles,
            paged_gather_mode=paged_gather_mode,
            stream_id=stream_id,
        )
    grid = lambda meta: (
        min(
            num_sms,
            triton.cdiv(effective_max_q, meta["BLOCK_M"])
            * batch_size
            * effective_num_heads
            * max_splits,
        ),
    )
    return flash_varlen_fwd_v3_tle_kernel[grid](
        *fwd_args,
        q_desc,
        k_desc,
        v_desc,
        staged_kv,
        host_q,
        o_desc,
        scheduler_counter,
        partial_out,
        partial_lse,
        stage_offsets_arg,
        short_q_offsets_arg,
        eff_partial_total_q,
        PAGED_KV_NON_TMA=paged_kv_non_tma,
        PACK_GQA=pack_gqa,
        RAGGED_SCHEDULER=ragged_scheduler,
        HEADS_IN_L2=resolved_heads_in_l2,
        DYNAMIC_SCHEDULER=dynamic_scheduler,
        SPLIT_KV=split_kv,
        MAX_SPLITS=max_splits,
        EXPLICIT_SPLIT_K_CHUNK=explicit_split_k_chunk,
        STORE_LSE=store_lse,
        PAGED_PREFILL_PROFILE=paged_prefill_profile,
        SM_COUNT_PROFILE=sm_count_profile,
        EXACT_PAGED_KV_TILES=exact_paged_kv_tiles,
        AUTOTUNE_POLICY_VERSION=PERSISTENT_AUTOTUNE_POLICY_VERSION,
        PAGED_GATHER_MODE=paged_gather_mode,
        SELECTIVE_STAGE_MODE=selective_stage_mode,
    )
