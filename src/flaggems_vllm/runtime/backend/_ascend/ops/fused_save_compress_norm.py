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

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_save_compress_norm import (
    _copy_recent_state_rows,
    _device_context,
    _heuristic_args,
    _launch_config,
    _prepare_host_args,
    _previous_state_row_ptr,
)
from flaggems_vllm.utils import libentry

try:
    import triton.experimental.tle as tle_api
except Exception:
    # A present TLE package can still fail while loading backend libraries.
    tle_api = None


_TLE_OPS = ("alloc", "to_buffer", "subview", "to_tensor")
_TLE_FEATURES = tuple(f"dsa.{op}" for op in _TLE_OPS)


@lru_cache(maxsize=1)
def _tle_available():
    if tle_api is None:
        return False
    dsa = getattr(tle_api, "dsa", None)
    ascend = getattr(dsa, "ascend", None)
    if not all(callable(getattr(dsa, op, None)) for op in _TLE_OPS):
        return False
    if not hasattr(ascend, "UB"):
        return False
    is_tle_supported = getattr(tle_api, "is_tle_supported", None)
    if callable(is_tle_supported):
        return bool(is_tle_supported(_TLE_FEATURES))

    # Older FlagTree builds have no registry API. Verify the Ascend backend
    # and the CommonIR DSA bindings used by the compiler.
    try:
        from triton._C.libtriton import tle as tle_ir
        from triton._flagtree_backend import FLAGTREE_BACKEND
    except (ImportError, RuntimeError):
        return False
    if FLAGTREE_BACKEND != "ascend":
        return False
    dsa_ir = getattr(tle_ir, "dsa_ir", None)
    return callable(getattr(dsa_ir, "load_tile_dialects", None))


@triton.jit
def _ascend_rstd(value):
    return tl.fdiv(1.0, tl.sqrt_rn(value), True)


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
    prepared = _prepare_host_args(
        kv_score,
        positions,
        state_cache,
        slot_mapping,
        query_start_loc,
        token_to_req_indices,
        latent_out,
        compress_ratio,
    )
    if prepared is None:
        return
    (
        state_cache,
        query_start_loc,
        token_to_req_indices,
        num_tokens,
        num_reqs,
        state_stride,
        state_row_stride,
        state_block,
    ) = prepared
    if compress_ratio == 2 and not _tle_available():
        raise NotImplementedError(
            "fused_save_compress_norm CR2 requires Triton TLE support for: "
            + ", ".join(_TLE_FEATURES)
        )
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

    with _device_context(kv_score):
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
            base=raw,
            shape=(num_tokens, 512),
            strides=(RAW_STRIDE, 1),
            offsets=(first_row.to(tl.int32), 0),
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
                previous = _previous_state_row_ptr(
                    state,
                    state_slot,
                    position,
                    STATE_STRIDE,
                    STATE_ROW_STRIDE,
                    STATE_BLOCK,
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
        token_ub = tle_api.dsa.alloc(
            [ITEMS_PER_PROGRAM],
            tl.int32,
            tle_api.dsa.ascend.UB,
        )
        argument_ub = tle_api.dsa.alloc(
            [ITEMS_PER_PROGRAM],
            tl.float32,
            tle_api.dsa.ascend.UB,
        )
        pooled_ub = tle_api.dsa.alloc(
            [ITEMS_PER_PROGRAM, 512],
            tl.bfloat16,
            tle_api.dsa.ascend.UB,
        )
        tle_api.dsa.to_buffer(
            tl.full([ITEMS_PER_PROGRAM], -1, tl.int32),
            space=tle_api.dsa.ascend.UB,
            bind_buffer=token_ub,
        )
        tle_api.dsa.to_buffer(
            tl.full([ITEMS_PER_PROGRAM], 1.0, tl.float32),
            space=tle_api.dsa.ascend.UB,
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
                        rows = raw + pair_tokens[:, None] * RAW_STRIDE + d[None, :]
                        kv = tl.load(rows)
                        score = tl.load(rows + 512)
                        score_max = tl.max(score, axis=0)
                        exp_score = tl.exp(score - score_max[None, :])
                        exp_sum = tl.sum(exp_score, axis=0)
                        probability = exp_score / exp_sum[None, :]
                        pooled = tl.sum(kv * probability, axis=0)
                        pooled_bf16 = pooled.to(tl.bfloat16)
                        pooled_fp32 = pooled_bf16.to(tl.float32)
                        argument = tl.sum(pooled_fp32 * pooled_fp32, axis=0) / 512 + EPS
                        token_slot = tle_api.dsa.subview(
                            token_ub,
                            [item],
                            [1],
                            [1],
                        )
                        tle_api.dsa.to_buffer(
                            token.to(tl.int32) + tl.zeros((1,), tl.int32),
                            space=tle_api.dsa.ascend.UB,
                            bind_buffer=token_slot,
                        )
                        argument_slot = tle_api.dsa.subview(
                            argument_ub,
                            [item],
                            [1],
                            [1],
                        )
                        tle_api.dsa.to_buffer(
                            argument + tl.zeros((1,), tl.float32),
                            space=tle_api.dsa.ascend.UB,
                            bind_buffer=argument_slot,
                        )
                        pooled_slot = tle_api.dsa.subview(
                            pooled_ub,
                            [item, 0],
                            [1, 512],
                            [1, 1],
                        )
                        tle_api.dsa.to_buffer(
                            tl.reshape(pooled_bf16, (1, 512)),
                            space=tle_api.dsa.ascend.UB,
                            bind_buffer=pooled_slot,
                        )

        arguments = tle_api.dsa.to_tensor(argument_ub)
        scales = _ascend_rstd(arguments)
        tle_api.dsa.to_buffer(
            scales,
            space=tle_api.dsa.ascend.UB,
            bind_buffer=argument_ub,
        )
        for item in tl.static_range(0, ITEMS_PER_PROGRAM):
            token_slot = tle_api.dsa.subview(
                token_ub,
                [item],
                [1],
                [1],
            )
            token = tl.max(
                tle_api.dsa.to_tensor(token_slot, writable=False),
                axis=0,
            )
            if token >= 0:
                pooled_slot = tle_api.dsa.subview(
                    pooled_ub,
                    [item, 0],
                    [1, 512],
                    [1, 1],
                )
                pooled_bf16 = tle_api.dsa.to_tensor(
                    pooled_slot,
                    writable=False,
                )
                pooled_fp32 = tl.reshape(
                    pooled_bf16,
                    (512,),
                ).to(tl.float32)
                argument_slot = tle_api.dsa.subview(
                    argument_ub,
                    [item],
                    [1],
                    [1],
                )
                scale = tl.max(
                    tle_api.dsa.to_tensor(
                        argument_slot,
                        writable=False,
                    ),
                    axis=0,
                )
                normalized = pooled_fp32 * scale
                weight = tl.load(norm_weight + d)
                normalized_bf16 = normalized.to(tl.bfloat16)
                weighted = (normalized_bf16 * weight).to(tl.bfloat16)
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
    return kv_previous * (weight_previous / weight_sum) + kv_current * (
        weight_current / weight_sum
    )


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
