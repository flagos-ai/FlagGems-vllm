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

"""Hygon DCU v0/v1/v2 optimized causal depthwise 1D convolution (prefill)."""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.utils import libentry

SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
SUPPORTED_ACTIVATIONS = (True, False, None, "silu", "swish")


@libentry()
@triton.jit
def _causal_conv1d_fn_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    query_starts_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    num_channels,
    kernel_width: tl.constexpr,
    stride_input_chan,
    stride_input_tok,
    stride_out_chan,
    stride_out_tok,
    stride_state_slot,
    stride_state_chan,
    stride_state_hist,
    stride_weight_chan,
    stride_weight_tap,
    has_cache_indices: tl.constexpr,
    has_initial_mask: tl.constexpr,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    block_channels: tl.constexpr,
    block_width: tl.constexpr,
):
    """Process one varlen request over a tile of channels sequentially across tokens."""
    request_idx = tl.program_id(0)
    channel_offsets = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
    tap_offsets = tl.arange(0, block_width)

    seq_start = tl.load(query_starts_ptr + request_idx)
    seq_end = tl.load(query_starts_ptr + request_idx + 1)
    if seq_start == seq_end:
        return

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    valid_slot = (
        (slot_idx >= 0) & (slot_idx != pad_slot_id) & (slot_idx != null_block_id)
    )
    use_initial_state = (
        tl.load(has_initial_state_ptr + request_idx) if has_initial_mask else True
    )
    channel_mask = channel_offsets < num_channels

    state_base_ptr = (
        state_ptr
        + slot_idx.to(tl.int64) * stride_state_slot
        + channel_offsets[:, None] * stride_state_chan
    )
    history_window = tl.load(
        state_base_ptr + tap_offsets[None, :] * stride_state_hist,
        mask=(
            channel_mask[:, None]
            & (tap_offsets[None, :] < kernel_width - 1)
            & valid_slot
            & use_initial_state
        ),
        other=0,
    ).to(tl.float32)

    weight_tile = tl.load(
        weight_ptr
        + channel_offsets[:, None] * stride_weight_chan
        + tap_offsets[None, :] * stride_weight_tap,
        mask=channel_mask[:, None] & (tap_offsets[None, :] < kernel_width),
        other=0,
    ).to(tl.float32)

    next_tap_indices = tl.broadcast_to(
        ((tap_offsets + 1) % block_width)[None, :], (block_channels, block_width)
    )
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty

    for token_idx in range(seq_start, seq_end):
        raw_input = tl.load(
            input_ptr
            + channel_offsets * stride_input_chan
            + token_idx * stride_input_tok,
            mask=channel_mask,
            other=0,
        )
        current_value = raw_input.to(state_dtype).to(tl.float32)
        conv_window = tl.where(
            tap_offsets[None, :] == kernel_width - 1,
            current_value[:, None],
            history_window,
        )
        accum = tl.sum(conv_window * weight_tile, axis=1)
        if has_bias:
            bias_val = tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0)
            accum += bias_val.to(tl.float32)
        if apply_silu:
            accum = accum / (1.0 + tl.exp(-accum))
        quantized_out = accum.to(state_dtype)
        tl.store(
            output_ptr + channel_offsets * stride_out_chan + token_idx * stride_out_tok,
            tl.where(valid_slot, quantized_out, 0),
            mask=channel_mask,
        )
        history_window = tl.gather(conv_window, next_tap_indices, 1)

    tl.store(
        state_base_ptr + tap_offsets[None, :] * stride_state_hist,
        history_window,
        mask=(
            channel_mask[:, None]
            & (tap_offsets[None, :] < kernel_width - 1)
            & valid_slot
        ),
    )


logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _causal_conv1d_fn_cl_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    query_starts_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    num_channels,
    kernel_width: tl.constexpr,
    stride_input_chan,
    stride_input_tok,
    stride_out_chan,
    stride_out_tok,
    stride_state_slot,
    stride_state_chan,
    stride_state_hist,
    stride_weight_chan,
    stride_weight_tap,
    has_cache_indices: tl.constexpr,
    has_initial_mask: tl.constexpr,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    block_channels: tl.constexpr,
    block_tokens: tl.constexpr,
    num_groups: tl.constexpr,
    loop_unroll: tl.constexpr = 1,
    USE_TLE_BIAS: tl.constexpr = False,
):
    """Coalesced channel-contiguous sliding-window prefill causal conv1d kernel."""
    request_idx = tl.program_id(0)
    channel_offsets = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
    group_idx = tl.program_id(2)

    seq_start = tl.load(query_starts_ptr + request_idx)
    seq_end = tl.load(query_starts_ptr + request_idx + 1)
    seq_len = seq_end - seq_start
    if group_idx * block_tokens >= seq_len:
        return

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    valid_slot = (
        (slot_idx >= 0) & (slot_idx != pad_slot_id) & (slot_idx != null_block_id)
    )
    use_initial_state = (
        tl.load(has_initial_state_ptr + request_idx) if has_initial_mask else True
    )
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty

    req_input_ptr = (
        input_ptr + seq_start * stride_input_tok + channel_offsets * stride_input_chan
    )
    req_output_ptr = (
        output_ptr + seq_start * stride_out_tok + channel_offsets * stride_out_chan
    )
    req_state_ptr = (
        state_ptr
        + slot_idx.to(tl.int64) * stride_state_slot
        + channel_offsets * stride_state_chan
    )
    req_weight_ptr = weight_ptr + channel_offsets * stride_weight_chan
    channel_mask = channel_offsets < num_channels

    w_cur = tl.load(
        req_weight_ptr + (kernel_width - 1) * stride_weight_tap,
        mask=channel_mask,
        other=0,
    ).to(tl.float32)
    w_m1 = tl.load(
        req_weight_ptr + (kernel_width - 2) * stride_weight_tap,
        mask=channel_mask,
        other=0,
    ).to(tl.float32)
    if kernel_width >= 3:
        w_m2 = tl.load(
            req_weight_ptr + (kernel_width - 3) * stride_weight_tap,
            mask=channel_mask,
            other=0,
        ).to(tl.float32)
    else:
        w_m2 = tl.full((block_channels,), 0.0, dtype=tl.float32)
    if kernel_width >= 4:
        w_m3 = tl.load(
            req_weight_ptr + (kernel_width - 4) * stride_weight_tap,
            mask=channel_mask,
            other=0,
        ).to(tl.float32)
    else:
        w_m3 = tl.full((block_channels,), 0.0, dtype=tl.float32)

    if has_bias:
        if USE_TLE_BIAS:
            bias_smem = tle.gpu.alloc(
                [block_channels],
                bias_ptr.dtype.element_ty,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
            tle.gpu.copy(
                bias_ptr + channel_offsets,
                bias_smem,
                [block_channels],
                mask=channel_mask,
            )
            tl.debug_barrier()
            local_offsets = tl.arange(0, block_channels)
            bias_vec = tl.where(
                channel_mask,
                tl.load(tle.gpu.local_ptr(bias_smem, (local_offsets,))).to(tl.float32),
                0.0,
            )
        else:
            bias_vec = tl.load(
                bias_ptr + channel_offsets, mask=channel_mask, other=0
            ).to(tl.float32)

    num_tiles = tl.cdiv(seq_len, block_tokens)
    for tile_idx in tl.range(
        group_idx, num_tiles, num_groups, loop_unroll_factor=loop_unroll
    ):
        tile_start = tile_idx * block_tokens
        if tile_idx == 0:
            c1 = tl.load(
                req_state_ptr + (kernel_width - 2) * stride_state_hist,
                mask=channel_mask & valid_slot & use_initial_state,
                other=0,
            ).to(tl.float32)
            c2 = (
                tl.load(
                    req_state_ptr + (kernel_width - 3) * stride_state_hist,
                    mask=channel_mask & valid_slot & use_initial_state,
                    other=0,
                ).to(tl.float32)
                if kernel_width >= 3
                else tl.full((block_channels,), 0.0, dtype=tl.float32)
            )
            c3 = (
                tl.load(
                    req_state_ptr + (kernel_width - 4) * stride_state_hist,
                    mask=channel_mask & valid_slot & use_initial_state,
                    other=0,
                ).to(tl.float32)
                if kernel_width >= 4
                else tl.full((block_channels,), 0.0, dtype=tl.float32)
            )
        else:
            c1 = (
                tl.load(
                    req_input_ptr + (tile_start - 1) * stride_input_tok,
                    mask=channel_mask & valid_slot,
                    other=0,
                )
                .to(state_dtype)
                .to(tl.float32)
            )
            c2 = (
                tl.load(
                    req_input_ptr + (tile_start - 2) * stride_input_tok,
                    mask=channel_mask & valid_slot,
                    other=0,
                )
                .to(state_dtype)
                .to(tl.float32)
                if kernel_width >= 3
                else tl.full((block_channels,), 0.0, dtype=tl.float32)
            )
            c3 = (
                tl.load(
                    req_input_ptr + (tile_start - 3) * stride_input_tok,
                    mask=channel_mask & valid_slot,
                    other=0,
                )
                .to(state_dtype)
                .to(tl.float32)
                if kernel_width >= 4
                else tl.full((block_channels,), 0.0, dtype=tl.float32)
            )

        for step_idx in tl.static_range(block_tokens):
            tok_pos = tile_start + step_idx
            if tok_pos < seq_len:
                x_cur = (
                    tl.load(
                        req_input_ptr + tok_pos * stride_input_tok,
                        mask=channel_mask & valid_slot,
                        other=0,
                    )
                    .to(state_dtype)
                    .to(tl.float32)
                )
                accum = x_cur * w_cur + c1 * w_m1
                if kernel_width >= 3:
                    accum += c2 * w_m2
                if kernel_width >= 4:
                    accum += c3 * w_m3
                if has_bias:
                    accum += bias_vec
                if apply_silu:
                    accum = accum / (1.0 + tl.exp(-accum))
                quantized_out = accum.to(state_dtype)
                tl.store(
                    req_output_ptr + tok_pos * stride_out_tok,
                    tl.where(valid_slot, quantized_out, 0),
                    mask=channel_mask,
                )
                c3 = c2
                c2 = c1
                c1 = x_cur

    if group_idx == 0 and valid_slot:
        tl.debug_barrier()
        for hist_idx in tl.static_range(kernel_width - 1):
            src_pos = seq_len + hist_idx - (kernel_width - 1)
            if src_pos >= 0:
                tail_val = tl.load(
                    req_input_ptr + src_pos * stride_input_tok,
                    mask=channel_mask,
                    other=0,
                ).to(state_dtype)
            else:
                tail_val = tl.load(
                    req_state_ptr + (seq_len + hist_idx) * stride_state_hist,
                    mask=channel_mask & use_initial_state,
                    other=0,
                )
            tl.store(
                req_state_ptr + hist_idx * stride_state_hist,
                tail_val,
                mask=channel_mask,
            )


@libentry()
@triton.jit
def _causal_conv1d_fn_tiled_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    query_starts_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    num_channels,
    kernel_width: tl.constexpr,
    stride_input_chan,
    stride_input_tok,
    stride_out_chan,
    stride_out_tok,
    stride_state_slot,
    stride_state_chan,
    stride_state_hist,
    stride_weight_chan,
    stride_weight_tap,
    has_cache_indices: tl.constexpr,
    has_initial_mask: tl.constexpr,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    block_channels: tl.constexpr,
    block_tokens: tl.constexpr,
    num_groups: tl.constexpr,
    loop_unroll: tl.constexpr = 1,
    USE_TLE_BIAS: tl.constexpr = False,
):
    """Tiled 2D prefill causal conv1d kernel with multi-group sequence parallelism."""
    request_idx = tl.program_id(0)
    channel_offsets = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
    group_idx = tl.program_id(2)

    seq_start = tl.load(query_starts_ptr + request_idx)
    seq_end = tl.load(query_starts_ptr + request_idx + 1)
    seq_len = seq_end - seq_start
    if group_idx * block_tokens >= seq_len:
        return

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    valid_slot = (
        (slot_idx >= 0) & (slot_idx != pad_slot_id) & (slot_idx != null_block_id)
    )
    use_initial_state = (
        tl.load(has_initial_state_ptr + request_idx) if has_initial_mask else True
    )
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty

    req_input_ptr = (
        input_ptr + seq_start * stride_input_tok + channel_offsets * stride_input_chan
    )
    req_output_ptr = (
        output_ptr + seq_start * stride_out_tok + channel_offsets * stride_out_chan
    )
    req_state_ptr = (
        state_ptr
        + slot_idx.to(tl.int64) * stride_state_slot
        + channel_offsets * stride_state_chan
    )
    req_weight_ptr = weight_ptr + channel_offsets * stride_weight_chan
    channel_mask = channel_offsets < num_channels

    if has_bias:
        if USE_TLE_BIAS:
            bias_smem = tle.gpu.alloc(
                [block_channels],
                bias_ptr.dtype.element_ty,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
            tle.gpu.copy(
                bias_ptr + channel_offsets,
                bias_smem,
                [block_channels],
                mask=channel_mask,
            )
            tl.debug_barrier()
            local_offsets = tl.arange(0, block_channels)
            bias_vec = tl.where(
                channel_mask,
                tl.load(tle.gpu.local_ptr(bias_smem, (local_offsets,))).to(tl.float32),
                0.0,
            )
        else:
            bias_vec = tl.load(
                bias_ptr + channel_offsets, mask=channel_mask, other=0
            ).to(tl.float32)

    num_tiles = tl.cdiv(seq_len, block_tokens)
    for tile_idx in tl.range(
        group_idx, num_tiles, num_groups, loop_unroll_factor=loop_unroll
    ):
        tok_offsets = tile_idx * block_tokens + tl.arange(0, block_tokens)
        in_bounds = (tok_offsets[:, None] < seq_len) & channel_mask[None, :]
        accum = tl.full((block_tokens, block_channels), 0.0, dtype=tl.float32)

        for tap_idx in tl.static_range(kernel_width):
            tap_weight = tl.load(
                req_weight_ptr + tap_idx * stride_weight_tap,
                mask=channel_mask,
                other=0,
            ).to(tl.float32)
            src_pos = tok_offsets + tap_idx - (kernel_width - 1)
            tok_val = tl.load(
                req_input_ptr[None, :] + src_pos[:, None] * stride_input_tok,
                mask=in_bounds & (src_pos[:, None] >= 0) & valid_slot,
                other=0,
            ).to(state_dtype)
            if tap_idx < kernel_width - 1:
                # Only tile 0 can overlap negative offsets pointing into cached history.
                if tile_idx == 0:
                    hist_val = tl.load(
                        req_state_ptr[None, :]
                        + (tok_offsets[:, None] + tap_idx) * stride_state_hist,
                        mask=(
                            in_bounds
                            & (src_pos[:, None] < 0)
                            & valid_slot
                            & use_initial_state
                        ),
                        other=0,
                    )
                    tok_val = tl.where(src_pos[:, None] >= 0, tok_val, hist_val)
            accum += tok_val.to(tl.float32) * tap_weight[None, :]

        if has_bias:
            accum += bias_vec[None, :]
        if apply_silu:
            accum = accum / (1.0 + tl.exp(-accum))

        quantized_out = accum.to(state_dtype)
        tl.store(
            req_output_ptr[None, :] + tok_offsets[:, None] * stride_out_tok,
            tl.where(valid_slot, quantized_out, 0),
            mask=in_bounds,
        )

    # Group 0 owns state writeback; synchronize so tile 0 history reads finish first.
    if group_idx == 0 and valid_slot:
        tl.debug_barrier()
        for hist_idx in tl.static_range(kernel_width - 1):
            src_pos = seq_len + hist_idx - (kernel_width - 1)
            if src_pos >= 0:
                tail_val = tl.load(
                    req_input_ptr + src_pos * stride_input_tok,
                    mask=channel_mask,
                    other=0,
                ).to(state_dtype)
            else:
                tail_val = tl.load(
                    req_state_ptr + (seq_len + hist_idx) * stride_state_hist,
                    mask=channel_mask & use_initial_state,
                    other=0,
                )
            tl.store(
                req_state_ptr + hist_idx * stride_state_hist,
                tail_val,
                mask=channel_mask,
            )


def _select_hygon_fn_config(
    num_requests: int,
    num_channels: int,
    num_tokens: int,
    kernel_width: int,
    channels_last: bool,
    version: str,
) -> tuple[bool, int, int, int, int, int, bool] | None:
    """Select (use_cl_kernel, block_channels, block_tokens, num_groups, num_warps, loop_unroll, use_tle)."""
    if version not in ("v0", "v1", "v2") or num_tokens <= 16:
        return None
    if channels_last and 2 <= kernel_width <= 4:
        if version == "v0":
            block_channels = 128 if num_channels >= 4096 else 64
            block_tokens = 16
            max_groups = 32 if (num_requests == 1 and num_tokens >= 2048) else 16
            num_groups = max(
                1, min(max_groups, triton.cdiv(num_tokens, block_tokens * num_requests))
            )
            return True, block_channels, block_tokens, num_groups, 4, 1, False

        if num_channels >= 4096 and num_tokens >= 1024:
            block_channels = 256
            block_tokens = 8 if (num_requests == 1 and num_tokens >= 2048) else 16
        elif num_channels >= 4096:
            block_channels, block_tokens = 128, 8
        else:
            block_channels, block_tokens = 64, 16
        max_groups = 32 if (num_requests == 1 and num_tokens >= 2048) else 16
        num_groups = max(
            1, min(max_groups, triton.cdiv(num_tokens, block_tokens * num_requests))
        )
        return True, block_channels, block_tokens, num_groups, 4, 1, True

    if version == "v0":
        return False, 32, 16, 1, 4, 1, False
    if num_tokens >= 2048:
        block_channels, block_tokens = 16, 64
        num_groups = min(16, triton.cdiv(num_tokens, block_tokens))
    else:
        block_channels, block_tokens = 32, 16
        num_groups = max(
            1, min(16, triton.cdiv(num_tokens, block_tokens * num_requests))
        )
    return False, block_channels, block_tokens, num_groups, 4, 1, True


def _validate_causal_conv1d_fn_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    activation,
    block_idx_first_scheduled_token,
    block_idx_last_scheduled_token,
    initial_state_idx,
    num_computed_tokens,
) -> tuple[int, int, int, int, bool]:
    """Validate prefill causal conv1d tensors and return (requests, dim, tokens, width, apply_silu)."""
    if any(
        meta is not None
        for meta in (
            block_idx_first_scheduled_token,
            block_idx_last_scheduled_token,
            initial_state_idx,
            num_computed_tokens,
        )
    ):
        raise NotImplementedError("Causal convolution APC metadata is unsupported")
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported causal-conv activation: {activation}")
    if (
        weight.ndim != 2
        or conv_states.ndim != 3
        or weight.shape[0] != conv_states.shape[1]
    ):
        raise ValueError(
            "Causal convolution requires [D, width] weights and [slots, D, history] state"
        )
    num_channels, kernel_width = weight.shape
    if kernel_width < 2 or kernel_width > 8 or conv_states.shape[-1] < kernel_width - 1:
        raise NotImplementedError(
            "Causal convolution supports widths 2..8 and sufficient history"
        )
    if x.dtype not in SUPPORTED_DTYPES or conv_states.dtype not in SUPPORTED_DTYPES:
        raise NotImplementedError("Causal convolution supports fp32/fp16/bf16")
    if bias is not None and bias.shape != (num_channels,):
        raise ValueError("Causal convolution bias shape mismatch")
    if weight.dtype not in SUPPORTED_DTYPES or (
        bias is not None and bias.dtype not in SUPPORTED_DTYPES
    ):
        raise NotImplementedError(
            "Causal convolution weights/bias support fp32/fp16/bf16"
        )
    if bias is not None and not bias.is_contiguous():
        raise ValueError("Causal convolution bias must be contiguous")

    for meta_name, meta_tensor in (
        ("query starts", query_start_loc),
        ("state slots", cache_indices),
    ):
        if meta_tensor is not None and (
            meta_tensor.ndim != 1
            or meta_tensor.dtype not in (torch.int32, torch.int64)
            or not meta_tensor.is_contiguous()
        ):
            raise ValueError(
                f"Causal convolution {meta_name} must be a contiguous integer vector"
            )
    if query_start_loc is None:
        raise ValueError("Prefill expects [D, total_tokens] and query_start_loc")
    if has_initial_state is not None and (
        has_initial_state.dtype != torch.bool or not has_initial_state.is_contiguous()
    ):
        raise ValueError(
            "Causal convolution initial-state mask must be contiguous bool"
        )
    if any(
        tensor is not None and tensor.device != x.device
        for tensor in (
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
        )
    ):
        raise ValueError("Causal convolution tensors must share input device")

    num_requests = query_start_loc.numel() - 1
    if cache_indices is not None and (
        cache_indices.ndim != 1 or cache_indices.numel() != num_requests
    ):
        raise ValueError("Causal convolution needs one state slot per request")
    if has_initial_state is not None and has_initial_state.shape != (num_requests,):
        raise ValueError("Causal convolution initial-state mask shape mismatch")
    if x.ndim != 2 or x.shape[0] != num_channels:
        raise ValueError("Prefill expects [D, total_tokens] and query_start_loc")

    apply_silu = activation is True or activation in ("silu", "swish")
    return num_requests, num_channels, x.shape[1], kernel_width, apply_silu


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | bool | None = "silu",
    pad_slot_id: int = -1,
    null_block_id: int = -1,
    block_idx_first_scheduled_token=None,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    num_computed_tokens=None,
    block_size_to_align: int = 0,
    metadata=None,
    validate_data: bool = False,
) -> torch.Tensor:
    """Hygon DCU v0/v1/v2 causal depthwise 1D convolution for varlen prefill."""
    logger.debug("GEMS_HYGON CAUSAL_CONV1D_FN")
    del block_size_to_align, metadata, validate_data
    num_requests, num_channels, num_tokens, kernel_width, apply_silu = (
        _validate_causal_conv1d_fn_inputs(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            activation,
            block_idx_first_scheduled_token,
            block_idx_last_scheduled_token,
            initial_state_idx,
            num_computed_tokens,
        )
    )
    out = torch.empty_like(x)
    if not (num_requests and num_channels):
        return out

    channels_last = x.stride(0) == 1 and out.stride(0) == 1
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    selected = _select_hygon_fn_config(
        num_requests, num_channels, num_tokens, kernel_width, channels_last, version
    )
    if selected is None:
        block_channels = 32
        grid = (num_requests, triton.cdiv(num_channels, block_channels))
        _causal_conv1d_fn_kernel[grid](
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            out,
            num_channels,
            kernel_width,
            x.stride(0),
            x.stride(1),
            out.stride(0),
            out.stride(1),
            *conv_states.stride(),
            *weight.stride(),
            cache_indices is not None,
            has_initial_state is not None,
            bias is not None,
            apply_silu,
            pad_slot_id,
            null_block_id,
            block_channels=block_channels,
            block_width=triton.next_power_of_2(kernel_width),
            num_warps=4,
        )
        return out

    (
        use_cl_kernel,
        block_channels,
        block_tokens,
        num_groups,
        num_warps,
        loop_unroll,
        use_tle,
    ) = selected
    grid = (num_requests, triton.cdiv(num_channels, block_channels), num_groups)
    target_kernel = (
        _causal_conv1d_fn_cl_kernel if use_cl_kernel else _causal_conv1d_fn_tiled_kernel
    )
    target_kernel[grid](
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        out,
        num_channels,
        kernel_width,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        *conv_states.stride(),
        *weight.stride(),
        cache_indices is not None,
        has_initial_state is not None,
        bias is not None,
        apply_silu,
        pad_slot_id,
        null_block_id,
        block_channels=block_channels,
        block_tokens=block_tokens,
        num_groups=num_groups,
        loop_unroll=loop_unroll,
        USE_TLE_BIAS=use_tle,
        num_warps=num_warps,
    )
    return out
