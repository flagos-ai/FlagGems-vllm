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

"""DeepSeek V4.1 state saving, KV compression, and RMSNorm on Ascend."""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl
import triton.experimental.tle as tle

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry


_HEURISTICS = runtime.get_heuristic_config("fused_save_compress_norm")


@triton.jit
def _ascend_rstd(value):
    return tl.fdiv(1.0, tl.sqrt_rn(value), True)


def _heuristic_args(num_tokens, num_reqs, compress_ratio, state_block):
    return {
        "num_tokens": num_tokens,
        "num_reqs": num_reqs,
        "COMPRESS_RATIO": compress_ratio,
        "STATE_BLOCK": state_block,
    }


def _launch_config(args):
    if not _HEURISTICS or "LAUNCH_CONFIG" not in _HEURISTICS:
        raise NotImplementedError(
            "No fused_save_compress_norm heuristic config for this backend"
        )
    config = _HEURISTICS["LAUNCH_CONFIG"](args)
    if len(config) != 3:
        raise ValueError(
            "fused_save_compress_norm heuristic must return "
            "(ITEMS_PER_PROGRAM, num_warps, num_stages)"
        )
    return config


def fused_save_compress_norm(
    kv_score: torch.Tensor,
    positions: torch.Tensor,
    state_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    token_to_req_indices: torch.Tensor | None,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    compress_ratio: int,
    latent_out: torch.Tensor,
) -> None:
    """Pool closed groups into normalized BF16 latents and save FP32 states.

    CR2 uses one request program to handle the group spanning the chunk
    boundary and to retain the newest ring rows. Group programs pool pairs
    wholly inside the chunk. CR1 has no ring state and processes packed valid
    rows in blocks.
    """
    assert compress_ratio in (1, 2)
    assert kv_score.dtype == torch.float32
    assert kv_score.shape[1] == 512 * compress_ratio and kv_score.stride(1) == 1
    assert latent_out.shape == (kv_score.shape[0], 512)
    assert latent_out.is_contiguous() and latent_out.dtype == torch.bfloat16
    assert positions.is_contiguous() and slot_mapping.is_contiguous()
    assert kv_score.stride(0) % 16 == 0

    if compress_ratio == 2:
        assert state_cache is not None and query_start_loc is not None
        assert token_to_req_indices is not None
        assert query_start_loc.is_contiguous()
        assert token_to_req_indices.is_contiguous()
        assert state_cache.dtype == torch.float32
        assert state_cache.shape[2] == 1024 and state_cache.stride(2) == 1
        assert state_cache.stride(1) % 16 == 0
        state_stride = state_cache.stride(0)
        state_row_stride = state_cache.stride(1)
        state_block = state_cache.shape[1]
        num_reqs = query_start_loc.numel() - 1
    else:
        state_cache = query_start_loc = token_to_req_indices = None
        state_stride = state_row_stride = state_block = 1
        num_reqs = 0

    num_tokens = slot_mapping.numel()
    assert num_tokens <= min(kv_score.shape[0], positions.numel())
    if num_tokens == 0:
        return

    heuristic_args = _heuristic_args(
        num_tokens,
        num_reqs,
        compress_ratio,
        state_block,
    )
    items_per_program, num_warps, num_stages = _launch_config(heuristic_args)
    grid = num_reqs + triton.cdiv(
        num_tokens,
        compress_ratio * items_per_program,
    )
    device_context = (
        nullcontext()
        if torch_device_fn.current_device() == kv_score.device.index
        else torch_device_fn.device(kv_score.device)
    )
    with device_context:
        _fused_save_compress_norm_kernel[(grid,)](
            kv_score,
            positions,
            state_cache,
            slot_mapping,
            query_start_loc,
            token_to_req_indices,
            rms_norm_weight,
            latent_out,
            num_tokens,
            num_reqs,
            RAW_STRIDE=kv_score.stride(0),
            STATE_STRIDE=state_stride,
            STATE_ROW_STRIDE=state_row_stride,
            STATE_BLOCK=state_block,
            COMPRESS_RATIO=compress_ratio,
            EPS=rms_norm_eps,
            ITEMS_PER_PROGRAM=items_per_program,
            num_warps=num_warps,
            num_stages=num_stages,
        )


@libentry()
@triton.jit
def _fused_save_compress_norm_kernel(
    raw,
    positions,
    state,
    state_slots,
    query_start_loc,
    req_ids,
    norm_weight,
    latent,
    num_tokens,
    num_reqs,
    RAW_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    STATE_ROW_STRIDE: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    EPS: tl.constexpr,
    ITEMS_PER_PROGRAM: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, 512)

    if COMPRESS_RATIO == 1:
        first_row = (pid * ITEMS_PER_PROGRAM).to(tl.int64)
        rows = first_row + tl.arange(0, ITEMS_PER_PROGRAM)
        row_mask = rows < num_tokens
        slots = tl.load(state_slots + rows, mask=row_mask, other=-1)
        valid = row_mask & (slots >= 0)

        raw_block = tl.make_block_ptr(
            base=raw + first_row * RAW_STRIDE,
            shape=(num_tokens, 512),
            strides=(RAW_STRIDE, 1),
            offsets=(0, 0),
            block_shape=(ITEMS_PER_PROGRAM, 512),
            order=(1, 0),
        )
        values = tl.load(
            raw_block,
            boundary_check=(0,),
            padding_option="zero",
        )
        values = tl.where(valid[:, None], values, 0.0)
        normed = _rms_norm_rows(
            values,
            norm_weight,
            d,
            EPS,
        )
        tl.store(
            latent + rows[:, None] * 512 + d[None, :],
            normed,
            mask=valid[:, None],
        )
    else:
        if pid < num_reqs:
            start = tl.load(query_start_loc + pid)
            end = tl.load(query_start_loc + pid + 1)
            if start >= end:
                return

            state_slot = tl.load(state_slots + start)
            if state_slot < 0:
                return

            position = tl.load(positions + start)
            if (position + 1) % 2 == 0:
                ring = (
                    state
                    + (state_slot // STATE_BLOCK).to(tl.int64) * STATE_STRIDE
                )
                previous = (
                    ring + ((position - 1) % STATE_BLOCK) * STATE_ROW_STRIDE
                )
                current = raw + start.to(tl.int64) * RAW_STRIDE
                pooled = _pool_with_previous(previous, current, d)
                _store_latent(
                    pooled,
                    start,
                    norm_weight,
                    latent,
                    d,
                    EPS,
                )
                # The ring row read above may also be overwritten below.
                tl.debug_barrier()

            _copy_recent_state_rows(
                raw,
                state,
                state_slots,
                start,
                end,
                RAW_STRIDE,
                STATE_STRIDE,
                STATE_ROW_STRIDE,
                STATE_BLOCK,
            )
            return

        first_group = (pid - num_reqs) * 2 * ITEMS_PER_PROGRAM
        token_ub = tle.dsa.alloc(
            [ITEMS_PER_PROGRAM],
            tl.int32,
            tle.dsa.ascend.UB,
        )
        argument_ub = tle.dsa.alloc(
            [ITEMS_PER_PROGRAM],
            tl.float32,
            tle.dsa.ascend.UB,
        )
        pooled_ub = tle.dsa.alloc(
            [ITEMS_PER_PROGRAM, 512],
            tl.bfloat16,
            tle.dsa.ascend.UB,
        )
        tle.dsa.to_buffer(
            tl.full([ITEMS_PER_PROGRAM], -1, tl.int32),
            space=tle.dsa.ascend.UB,
            bind_buffer=token_ub,
        )
        tle.dsa.to_buffer(
            tl.full([ITEMS_PER_PROGRAM], 1.0, tl.float32),
            space=tle.dsa.ascend.UB,
            bind_buffer=argument_ub,
        )
        for item in tl.static_range(0, ITEMS_PER_PROGRAM):
            base = first_group + item * 2
            if base < num_tokens:
                position = tl.load(positions + base)
                token = base + (position + 1) % 2
                if token < num_tokens:
                    req = tl.load(req_ids + token)
                    start = tl.load(query_start_loc + req).to(tl.int64)
                    state_slot = tl.load(state_slots + token)
                    if (token != start) & (state_slot >= 0):
                        pair_tokens = token - 1 + tl.arange(0, 2)
                        rows = (
                            raw
                            + pair_tokens[:, None] * RAW_STRIDE
                            + d[None, :]
                        )
                        kv = tl.load(rows)
                        score = tl.load(rows + 512)
                        score_max = tl.max(score, axis=0)
                        exp_score = tl.exp(score - score_max[None, :])
                        exp_sum = tl.sum(exp_score, axis=0)
                        probability = exp_score / exp_sum[None, :]
                        pooled = tl.sum(kv * probability, axis=0)
                        pooled_bf16 = pooled.to(tl.bfloat16)
                        pooled_fp32 = pooled_bf16.to(tl.float32)
                        argument = (
                            tl.sum(pooled_fp32 * pooled_fp32, axis=0) / 512
                            + EPS
                        )
                        token_slot = tle.dsa.subview(
                            token_ub,
                            [item],
                            [1],
                            [1],
                        )
                        tle.dsa.to_buffer(
                            token.to(tl.int32)
                            + tl.zeros((1,), tl.int32),
                            space=tle.dsa.ascend.UB,
                            bind_buffer=token_slot,
                        )
                        argument_slot = tle.dsa.subview(
                            argument_ub,
                            [item],
                            [1],
                            [1],
                        )
                        tle.dsa.to_buffer(
                            argument + tl.zeros((1,), tl.float32),
                            space=tle.dsa.ascend.UB,
                            bind_buffer=argument_slot,
                        )
                        pooled_slot = tle.dsa.subview(
                            pooled_ub,
                            [item, 0],
                            [1, 512],
                            [1, 1],
                        )
                        tle.dsa.to_buffer(
                            tl.reshape(pooled_bf16, (1, 512)),
                            space=tle.dsa.ascend.UB,
                            bind_buffer=pooled_slot,
                        )

        arguments = tle.dsa.to_tensor(argument_ub)
        scales = _ascend_rstd(arguments)
        tle.dsa.to_buffer(
            scales,
            space=tle.dsa.ascend.UB,
            bind_buffer=argument_ub,
        )
        for item in tl.static_range(0, ITEMS_PER_PROGRAM):
            token_slot = tle.dsa.subview(
                token_ub,
                [item],
                [1],
                [1],
            )
            token = tl.max(
                tle.dsa.to_tensor(token_slot, writable=False),
                axis=0,
            )
            if token >= 0:
                pooled_slot = tle.dsa.subview(
                    pooled_ub,
                    [item, 0],
                    [1, 512],
                    [1, 1],
                )
                pooled_bf16 = tle.dsa.to_tensor(
                    pooled_slot,
                    writable=False,
                )
                pooled_fp32 = tl.reshape(
                    pooled_bf16,
                    (512,),
                ).to(tl.float32)
                argument_slot = tle.dsa.subview(
                    argument_ub,
                    [item],
                    [1],
                    [1],
                )
                scale = tl.max(
                    tle.dsa.to_tensor(
                        argument_slot,
                        writable=False,
                    ),
                    axis=0,
                )
                normalized = pooled_fp32 * scale
                weight = tl.load(norm_weight + d)
                normalized_bf16 = normalized.to(tl.bfloat16)
                weighted = (
                    normalized_bf16 * weight
                ).to(tl.bfloat16)
                tl.store(
                    latent + token.to(tl.int64) * 512 + d,
                    weighted,
                )


@triton.jit
def _pool_with_previous(prev, current, d):
    kv_previous = tl.load(prev + d)
    score_previous = tl.load(prev + 512 + d)
    kv_current = tl.load(current + d)
    score_current = tl.load(current + 512 + d)
    peak = tl.maximum(score_previous, score_current)
    weight_previous = tl.exp(score_previous - peak)
    weight_current = tl.exp(score_current - peak)
    weight_sum = weight_previous + weight_current
    return (
        kv_previous * (weight_previous / weight_sum)
        + kv_current * (weight_current / weight_sum)
    )


@triton.jit
def _state_row_ptr(
    state,
    slot,
    STATE_STRIDE: tl.constexpr,
    STATE_ROW_STRIDE: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
):
    return (
        state
        + (slot // STATE_BLOCK).to(tl.int64) * STATE_STRIDE
        + (slot % STATE_BLOCK) * STATE_ROW_STRIDE
    )


@triton.jit
def _copy_recent_state_rows(
    raw,
    state,
    state_slots,
    start,
    end,
    RAW_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    STATE_ROW_STRIDE: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
):
    state_d = tl.arange(0, 1024)
    num_rows = tl.minimum(end - start, STATE_BLOCK)
    for index in tl.range(0, num_rows):
        token = end - num_rows + index
        slot = tl.load(state_slots + token)
        if slot >= 0:
            destination = _state_row_ptr(
                state,
                slot,
                STATE_STRIDE,
                STATE_ROW_STRIDE,
                STATE_BLOCK,
            )
            source = raw + token.to(tl.int64) * RAW_STRIDE
            tl.store(destination + state_d, tl.load(source + state_d))


@triton.jit
def _rms_norm_row(
    pooled,
    norm_weight,
    d,
    EPS: tl.constexpr,
):
    pooled_bf16 = pooled.to(tl.bfloat16)
    pooled_fp32 = pooled_bf16.to(tl.float32)
    variance = tl.sum(pooled_fp32 * pooled_fp32, 0) / 512
    argument = variance + EPS
    scale = _ascend_rstd(argument)
    normalized = pooled_fp32 * scale
    weight = tl.load(norm_weight + d)
    normalized_bf16 = normalized.to(tl.bfloat16)
    weighted = (normalized_bf16 * weight).to(tl.bfloat16)
    return weighted


@triton.jit
def _rms_norm_rows(
    values,
    norm_weight,
    d,
    EPS: tl.constexpr,
):
    values_bf16 = values.to(tl.bfloat16)
    values_fp32 = values_bf16.to(tl.float32)
    variance = tl.sum(values_fp32 * values_fp32, axis=1) / 512
    argument = variance + EPS
    scale = _ascend_rstd(argument)
    normalized = values_fp32 * scale[:, None]
    weight = tl.load(norm_weight + d)
    normalized_bf16 = normalized.to(tl.bfloat16)
    weighted = (normalized_bf16 * weight[None, :]).to(tl.bfloat16)
    return weighted


@triton.jit
def _store_latent(
    pooled,
    token,
    norm_weight,
    latent,
    d,
    EPS: tl.constexpr,
):
    normed = _rms_norm_row(
        pooled,
        norm_weight,
        d,
        EPS,
    )
    tl.store(latent + token.to(tl.int64) * 512 + d, normed)
