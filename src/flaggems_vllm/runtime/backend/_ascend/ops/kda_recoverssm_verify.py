# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Ascend implementation of KDA RecoverSSM speculative verify.

The common recurrence is executed by a persistent Vector-core kernel. Each
program walks multiple work tiles, avoiding the global auto-blockify switch and
its cross-operator correctness risks.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.kda_recoverssm_verify import (
    _kda_step,
    _kda_verify_tile,
    _load_kda_token,
    _make_kda_verify,
    _store_kda_result,
    _store_key_gate,
    _zero_kda_output,
)
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.utils import libentry, libtuner


@lru_cache(maxsize=None)
def _vector_core_count(device: torch.device) -> int:
    return get_device_core_counts(device)[1]


@triton.jit
def _ascend_kda_recoverssm_verify_pair_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    lower_bound,
    bos,
    query_len,
    state_idx,
    record_row,
    pid_h,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_row,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_row,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    kg_head = kg_cache_ptr + record_row * stride_kg_row + pid_h * stride_kg_head
    correction_head = (
        correction_cache_ptr
        + record_row * stride_correction_row
        + pid_h * stride_correction_head
    )
    out_head = out_ptr + pid_h * V
    offs_k = tl.arange(0, K)
    offs_v = tl.arange(0, BV)
    A = tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + pid_h * K + offs_k).to(tl.float32)

    prepared_tokens = ()
    for token_offset in tl.static_range(SPEC_QUERY_LEN):
        token = bos + token_offset
        token_valid = token_offset < query_len
        prepared, k, raw_g = _load_kda_token(
            q_ptr,
            k_ptr,
            raw_g_ptr,
            raw_beta_ptr,
            token,
            pid_h,
            offs_k,
            stride_q_token,
            stride_k_token,
            stride_g_token,
            stride_beta_token,
            token_valid,
            token_valid,
            dt_bias,
            A,
            lower_bound,
            K,
            USE_LOWER_BOUND,
        )
        prepared_tokens += (prepared,)
        _store_key_gate(
            kg_head + token_offset * stride_kg_pos,
            k,
            raw_g,
            offs_k,
            stride_kg_dim,
            K,
            token_valid,
        )

    for pid_v in tl.static_range(V // BV):
        current_offs_v = pid_v * BV + offs_v
        state = tl.load(
            state_ptr
            + state_idx * stride_state_block
            + pid_h * stride_state_head
            + current_offs_v[:, None] * stride_state_v
            + offs_k[None, :] * stride_state_k
        ).to(tl.float32)
        for token_offset in tl.static_range(SPEC_QUERY_LEN):
            if token_offset < query_len:
                token = bos + token_offset
                v = tl.load(
                    v_ptr + token * stride_v_token + pid_h * V + current_offs_v
                ).to(tl.float32)
                # Ascend JIT treats tuple arguments as constexpr. Keep the token
                # table local and pass each runtime tensor to the shared step.
                q, k, kq, decay, beta = prepared_tokens[token_offset]
                state, correction, out = _kda_step(
                    state,
                    q,
                    k,
                    kq,
                    decay,
                    beta,
                    v,
                    token_offset == SPEC_QUERY_LEN - 1 or token_offset + 1 == query_len,
                )
                _store_kda_result(
                    out_head + token * stride_out_token,
                    correction_head + token_offset * stride_correction_pos,
                    current_offs_v,
                    stride_correction_dim,
                    out,
                    correction,
                    None,
                )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("kda_recoverssm_verify_ascend"),
    key=["K", "V", "SPEC_QUERY_LEN", "WORKLOAD_BUCKET"],
)
@triton.jit
def _ascend_kda_recoverssm_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    lower_bound,
    null_block_id,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_row,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_row,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    stride_query_start_loc,
    stride_state_indices,
    BATCH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_VECTOR_CORES: tl.constexpr,
    PAIR_V_TILES: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    RECORDS_BY_BLOCK: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    WORKLOAD_BUCKET: tl.constexpr,
):
    pid = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    tiles_per_work: tl.constexpr = V // BV if PAIR_V_TILES else 1
    total_work = BATCH * NUM_HEADS if PAIR_V_TILES else BATCH * NUM_HEADS * value_tiles
    if PAIR_V_TILES:
        num_programs = min(NUM_VECTOR_CORES, total_work)
        work_per_core = tl.cdiv(total_work, num_programs)
        first_work = pid * work_per_core
        last_work = min(first_work + work_per_core, total_work)
        step = 1
    else:
        first_work = pid
        last_work = total_work
        step = tl.num_programs(0)
    for work_id in tl.parallel(first_work, last_work, step, bind_sub_block=True):
        if PAIR_V_TILES:
            head_work = work_id
            first_v_tile = 0
        else:
            head_work = work_id // value_tiles
            first_v_tile = work_id % value_tiles
        pid_b = head_work // NUM_HEADS
        pid_h = head_work % NUM_HEADS
        bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
        eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(
            tl.int64
        )
        query_len = eos - bos
        state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(
            tl.int64
        )
        record_row = state_idx if RECORDS_BY_BLOCK else pid_b
        if state_idx <= null_block_id:
            for tile in tl.static_range(tiles_per_work):
                offs_v = (first_v_tile + tile) * BV + tl.arange(0, BV)
                _zero_kda_output(
                    out_ptr + pid_h * V,
                    stride_out_token,
                    bos,
                    query_len,
                    offs_v,
                    V,
                    SPEC_QUERY_LEN,
                )
        elif PAIR_V_TILES:
            _ascend_kda_recoverssm_verify_pair_kernel(
                q_ptr,
                k_ptr,
                v_ptr,
                raw_g_ptr,
                raw_beta_ptr,
                A_log_ptr,
                dt_bias_ptr,
                state_ptr,
                correction_cache_ptr,
                kg_cache_ptr,
                out_ptr,
                lower_bound,
                bos,
                query_len,
                state_idx,
                record_row,
                pid_h,
                stride_q_token,
                stride_k_token,
                stride_v_token,
                stride_g_token,
                stride_beta_token,
                stride_state_block,
                stride_state_head,
                stride_state_v,
                stride_state_k,
                stride_correction_row,
                stride_correction_head,
                stride_correction_pos,
                stride_correction_dim,
                stride_kg_row,
                stride_kg_head,
                stride_kg_pos,
                stride_kg_dim,
                stride_out_token,
                K,
                V,
                BV,
                SPEC_QUERY_LEN,
                USE_LOWER_BOUND,
            )
        else:
            _kda_verify_tile(
                q_ptr,
                k_ptr,
                v_ptr,
                raw_g_ptr,
                raw_beta_ptr,
                A_log_ptr,
                dt_bias_ptr,
                state_ptr,
                correction_cache_ptr,
                kg_cache_ptr,
                out_ptr,
                lower_bound,
                bos,
                query_len,
                state_idx,
                record_row,
                pid_h,
                first_v_tile,
                stride_q_token,
                stride_k_token,
                stride_v_token,
                stride_g_token,
                stride_beta_token,
                stride_state_block,
                stride_state_head,
                stride_state_v,
                stride_state_k,
                stride_correction_row,
                stride_correction_head,
                stride_correction_pos,
                stride_correction_dim,
                stride_kg_row,
                stride_kg_head,
                stride_kg_pos,
                stride_kg_dim,
                stride_out_token,
                K,
                V,
                BK,
                BV,
                SPEC_QUERY_LEN,
                USE_LOWER_BOUND,
            )


def _launch(kernel_args, batch, num_heads, device, **meta):
    pair = meta["SPEC_QUERY_LEN"] in (2, 4, 8) and meta["K"] == meta["V"] == 128
    cores = _vector_core_count(device)
    grid = lambda cfg: (  # noqa: E731
        min(
            cores,
            batch * num_heads * (1 if pair else triton.cdiv(meta["V"], cfg["BV"])),
        ),
    )
    _ascend_kda_recoverssm_verify_kernel[grid](
        *kernel_args,
        BATCH=batch,
        NUM_HEADS=num_heads,
        NUM_VECTOR_CORES=cores,
        PAIR_V_TILES=pair,
        enable_auto_blockify=False,
        **meta,
    )


kda_recoverssm_verify = _make_kda_verify(_launch)
