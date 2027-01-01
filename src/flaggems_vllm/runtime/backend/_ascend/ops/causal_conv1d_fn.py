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

"""Ascend 910B v0/v1/v2 optimized causal depthwise 1D convolution (prefill)."""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle

    _HAS_TLE = True
except ModuleNotFoundError:

    class _MissingTLE:
        def __getattr__(self, name: str):
            raise ModuleNotFoundError(
                "triton.experimental.tle.language is required for Ascend v1/v2 "
                "TLE paths (install FlagTree or set GET_FLAGGEMS_VERSION=v0)."
            )

    tle = _MissingTLE()
    _HAS_TLE = False

logger = logging.getLogger(__name__)

__all__ = ["causal_conv1d_fn"]

PAD_SLOT_ID = -1
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
SUPPORTED_ACTIVATIONS = (True, False, None, "silu", "swish")


def _get_version() -> str:
    default_version = "v2" if _HAS_TLE else "v0"
    version = os.environ.get("GET_FLAGGEMS_VERSION", default_version)
    if version not in ("v0", "v1", "v2"):
        raise ValueError(f"GET_FLAGGEMS_VERSION must be v0, v1 or v2, got {version!r}")
    if version != "v0" and not _HAS_TLE:
        return "v0"
    return version


@triton.jit
def _extract_aligned_row(
    matrix_2d,
    row_idx: tl.constexpr,
    num_rows: tl.constexpr,
    row_width: tl.constexpr,
):
    """Extract one 32B-aligned row from `[num_rows, row_width]` UB tensor via 1D TLE slice."""
    flat_buffer = tl.reshape(matrix_2d, (num_rows * row_width,))
    return tle.dsa.extract_slice(
        flat_buffer, (row_idx * row_width,), (row_width,), (1,)
    )


@triton.jit
def _load_tap_weights(
    weight_ptr,
    chan_block_idx,
    channel_offsets,
    channel_mask,
    num_channels: tl.constexpr,
    kernel_width: tl.constexpr,
    block_channels: tl.constexpr,
    inline_tle_weights: tl.constexpr,
):
    """Load up to 4 tap weight vectors (`w0..w3`) for `[block_channels]` channels."""
    if inline_tle_weights:
        flat_offsets = chan_block_idx * (block_channels * kernel_width) + tl.arange(
            0, block_channels * kernel_width
        )
        raw_weights = tl.load(
            weight_ptr + flat_offsets,
            mask=flat_offsets < (num_channels * kernel_width),
            other=0.0,
        ).to(tl.float32)
        transposed_weights = tl.trans(
            tl.reshape(raw_weights, (block_channels, kernel_width))
        )
        weight_0 = _extract_aligned_row(
            transposed_weights, 0, kernel_width, block_channels
        )
        weight_1 = _extract_aligned_row(
            transposed_weights, 1, kernel_width, block_channels
        )
        weight_2 = (
            _extract_aligned_row(transposed_weights, 2, kernel_width, block_channels)
            if kernel_width >= 3
            else tl.zeros((block_channels,), tl.float32)
        )
        weight_3 = (
            _extract_aligned_row(transposed_weights, 3, kernel_width, block_channels)
            if kernel_width == 4
            else tl.zeros((block_channels,), tl.float32)
        )
    else:
        weight_0 = tl.load(
            weight_ptr + 0 * num_channels + channel_offsets,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        weight_1 = tl.load(
            weight_ptr + 1 * num_channels + channel_offsets,
            mask=channel_mask,
            other=0.0,
        ).to(tl.float32)
        weight_2 = (
            tl.load(
                weight_ptr + 2 * num_channels + channel_offsets,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            if kernel_width >= 3
            else tl.zeros((block_channels,), tl.float32)
        )
        weight_3 = (
            tl.load(
                weight_ptr + 3 * num_channels + channel_offsets,
                mask=channel_mask,
                other=0.0,
            ).to(tl.float32)
            if kernel_width == 4
            else tl.zeros((block_channels,), tl.float32)
        )
    return weight_0, weight_1, weight_2, weight_3


@triton.jit
def _tle_short_window_tm(
    xt_tile,
    hist_m1,
    hist_m2,
    hist_m3,
    bias_vec,
    weight_0,
    weight_1,
    weight_2,
    weight_3,
    kernel_width: tl.constexpr,
    apply_silu: tl.constexpr,
    block_channels: tl.constexpr,
    window_tokens: tl.constexpr,
):
    """Compute causal conv on `[window_tokens, block_channels]` in UB via 1D TLE slice views."""
    state_len: tl.constexpr = kernel_width - 1
    padded_rows: tl.constexpr = window_tokens + state_len
    win_flat = tl.zeros((padded_rows * block_channels,), tl.float32)
    xt_flat = tl.reshape(xt_tile, (window_tokens * block_channels,))

    if kernel_width == 2:
        win_flat = tle.dsa.insert_slice(
            win_flat, hist_m1, (0 * block_channels,), (block_channels,), (1,)
        )
        win_flat = tle.dsa.insert_slice(
            win_flat,
            xt_flat,
            (1 * block_channels,),
            (window_tokens * block_channels,),
            (1,),
        )
        tap_0 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (0 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        tap_1 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (1 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        accum_tm = (
            bias_vec[None, :] + weight_0[None, :] * tap_0 + weight_1[None, :] * tap_1
        )
    elif kernel_width == 3:
        win_flat = tle.dsa.insert_slice(
            win_flat, hist_m2, (0 * block_channels,), (block_channels,), (1,)
        )
        win_flat = tle.dsa.insert_slice(
            win_flat, hist_m1, (1 * block_channels,), (block_channels,), (1,)
        )
        win_flat = tle.dsa.insert_slice(
            win_flat,
            xt_flat,
            (2 * block_channels,),
            (window_tokens * block_channels,),
            (1,),
        )
        tap_0 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (0 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        tap_1 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (1 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        tap_2 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (2 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        accum_tm = (
            bias_vec[None, :]
            + weight_0[None, :] * tap_0
            + weight_1[None, :] * tap_1
            + weight_2[None, :] * tap_2
        )
    else:
        win_flat = tle.dsa.insert_slice(
            win_flat, hist_m3, (0 * block_channels,), (block_channels,), (1,)
        )
        win_flat = tle.dsa.insert_slice(
            win_flat, hist_m2, (1 * block_channels,), (block_channels,), (1,)
        )
        win_flat = tle.dsa.insert_slice(
            win_flat, hist_m1, (2 * block_channels,), (block_channels,), (1,)
        )
        win_flat = tle.dsa.insert_slice(
            win_flat,
            xt_flat,
            (3 * block_channels,),
            (window_tokens * block_channels,),
            (1,),
        )
        tap_0 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (0 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        tap_1 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (1 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        tap_2 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (2 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        tap_3 = tl.reshape(
            tle.dsa.extract_slice(
                win_flat,
                (3 * block_channels,),
                (window_tokens * block_channels,),
                (1,),
            ),
            (window_tokens, block_channels),
        )
        accum_tm = (
            bias_vec[None, :]
            + weight_0[None, :] * tap_0
            + weight_1[None, :] * tap_1
            + weight_2[None, :] * tap_2
            + weight_3[None, :] * tap_3
        )

    if apply_silu:
        accum_tm = accum_tm / (1.0 + tl.exp(-accum_tm))
    return accum_tm


@triton.jit(do_not_specialize=["stride_in_chan", "stride_out_chan"])
def _causal_conv1d_fn_small_cf_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    query_starts_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    stride_in_chan,
    stride_out_chan,
    stride_state_slot,
    stride_state_hist,
    num_channels: tl.constexpr,
    kernel_width: tl.constexpr,
    has_bias: tl.constexpr,
    has_cache_indices: tl.constexpr,
    has_initial_mask: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    use_tle_window: tl.constexpr,
    inline_tle_weights: tl.constexpr,
    block_channels: tl.constexpr,
    block_tokens: tl.constexpr,
):
    """Zero-transpose 2D block_ptr kernel for short prefill batches (`total_tokens <= 32`)."""
    request_idx = tl.program_id(0)
    chan_block_idx = tl.program_id(1)

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    if slot_idx < 0 or slot_idx == pad_slot_id or slot_idx == null_block_id:
        return

    seq_start = tl.load(query_starts_ptr + request_idx)
    seq_end = tl.load(query_starts_ptr + request_idx + 1)
    seq_len = seq_end - seq_start
    if seq_len <= 0:
        return

    use_initial = (
        tl.load(has_initial_state_ptr + request_idx).to(tl.int1)
        if has_initial_mask
        else True
    )
    channel_offsets = chan_block_idx * block_channels + tl.arange(0, block_channels)
    channel_mask = channel_offsets < num_channels
    state_len: tl.constexpr = kernel_width - 1
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty
    out_dtype: tl.constexpr = output_ptr.dtype.element_ty

    weight_0, weight_1, weight_2, weight_3 = _load_tap_weights(
        weight_ptr,
        chan_block_idx,
        channel_offsets,
        channel_mask,
        num_channels,
        kernel_width,
        block_channels,
        inline_tle_weights,
    )
    bias_vec = (
        tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0.0).to(tl.float32)
        if has_bias
        else tl.zeros((block_channels,), tl.float32)
    )

    state_base_ptr = (
        state_ptr + slot_idx.to(tl.int64) * stride_state_slot + channel_offsets
    )
    hist_m1 = tl.load(
        state_base_ptr + (state_len - 1) * stride_state_hist,
        mask=use_initial & channel_mask,
        other=0.0,
    ).to(tl.float32)
    hist_m2 = (
        tl.load(
            state_base_ptr + (state_len - 2) * stride_state_hist,
            mask=use_initial & channel_mask,
            other=0.0,
        ).to(tl.float32)
        if kernel_width >= 3
        else tl.zeros((block_channels,), tl.float32)
    )
    hist_m3 = (
        tl.load(
            state_base_ptr + (state_len - 3) * stride_state_hist,
            mask=use_initial & channel_mask,
            other=0.0,
        ).to(tl.float32)
        if kernel_width == 4
        else tl.zeros((block_channels,), tl.float32)
    )

    in_bptr = tl.make_block_ptr(
        base=input_ptr,
        shape=(num_channels, seq_end),
        strides=(stride_in_chan, 1),
        offsets=(chan_block_idx * block_channels, seq_start),
        block_shape=(block_channels, block_tokens),
        order=(1, 0),
    )
    x_tile = (
        tl.load(in_bptr, boundary_check=(0, 1), padding_option="zero")
        .to(state_dtype)
        .to(tl.float32)
    )
    cols = tl.arange(0, block_tokens)

    if use_tle_window:
        xt_tile = tl.trans(x_tile)
        accum_tm = _tle_short_window_tm(
            xt_tile,
            hist_m1,
            hist_m2,
            hist_m3,
            bias_vec,
            weight_0,
            weight_1,
            weight_2,
            weight_3,
            kernel_width,
            apply_silu,
            block_channels,
            block_tokens,
        )
        accum = tl.trans(accum_tm)
    else:
        idx_m1 = tl.broadcast_to(
            tl.maximum(cols - 1, 0)[None, :], (block_channels, block_tokens)
        )
        tap_m1 = tl.where(
            (cols == 0)[None, :], hist_m1[:, None], tl.gather(x_tile, idx_m1, 1)
        )
        if kernel_width == 2:
            accum = (
                bias_vec[:, None]
                + weight_1[:, None] * x_tile
                + weight_0[:, None] * tap_m1
            )
        elif kernel_width == 3:
            idx_m2 = tl.broadcast_to(
                tl.maximum(cols - 2, 0)[None, :], (block_channels, block_tokens)
            )
            tap_m2 = tl.where(
                (cols == 0)[None, :],
                hist_m2[:, None],
                tl.where(
                    (cols == 1)[None, :],
                    hist_m1[:, None],
                    tl.gather(x_tile, idx_m2, 1),
                ),
            )
            accum = (
                bias_vec[:, None]
                + weight_2[:, None] * x_tile
                + weight_1[:, None] * tap_m1
                + weight_0[:, None] * tap_m2
            )
        else:
            idx_m2 = tl.broadcast_to(
                tl.maximum(cols - 2, 0)[None, :], (block_channels, block_tokens)
            )
            tap_m2 = tl.where(
                (cols == 0)[None, :],
                hist_m2[:, None],
                tl.where(
                    (cols == 1)[None, :],
                    hist_m1[:, None],
                    tl.gather(x_tile, idx_m2, 1),
                ),
            )
            idx_m3 = tl.broadcast_to(
                tl.maximum(cols - 3, 0)[None, :], (block_channels, block_tokens)
            )
            tap_m3 = tl.where(
                (cols == 0)[None, :],
                hist_m3[:, None],
                tl.where(
                    (cols == 1)[None, :],
                    hist_m2[:, None],
                    tl.where(
                        (cols == 2)[None, :],
                        hist_m1[:, None],
                        tl.gather(x_tile, idx_m3, 1),
                    ),
                ),
            )
            accum = (
                bias_vec[:, None]
                + weight_3[:, None] * x_tile
                + weight_2[:, None] * tap_m1
                + weight_1[:, None] * tap_m2
                + weight_0[:, None] * tap_m3
            )
        if apply_silu:
            accum = accum / (1.0 + tl.exp(-accum))

    out_bptr = tl.make_block_ptr(
        base=output_ptr,
        shape=(num_channels, seq_end),
        strides=(stride_out_chan, 1),
        offsets=(chan_block_idx * block_channels, seq_start),
        block_shape=(block_channels, block_tokens),
        order=(1, 0),
    )
    tl.store(out_bptr, accum.to(state_dtype).to(out_dtype), boundary_check=(0, 1))

    new_m1 = tl.sum(tl.where((cols == seq_len - 1)[None, :], x_tile, 0.0), axis=1)
    tl.store(
        state_base_ptr + (state_len - 1) * stride_state_hist,
        new_m1.to(state_dtype),
        mask=channel_mask,
    )
    if kernel_width >= 3:
        new_m2 = tl.where(
            seq_len >= 2,
            tl.sum(tl.where((cols == seq_len - 2)[None, :], x_tile, 0.0), axis=1),
            hist_m1,
        )
        tl.store(
            state_base_ptr + (state_len - 2) * stride_state_hist,
            new_m2.to(state_dtype),
            mask=channel_mask,
        )
    if kernel_width == 4:
        new_m3 = tl.where(
            seq_len >= 3,
            tl.sum(tl.where((cols == seq_len - 3)[None, :], x_tile, 0.0), axis=1),
            tl.where(seq_len == 2, hist_m1, hist_m2),
        )
        tl.store(
            state_base_ptr + (state_len - 3) * stride_state_hist,
            new_m3.to(state_dtype),
            mask=channel_mask,
        )


@triton.jit(do_not_specialize=["total_tokens", "stride_in_chan", "stride_out_chan"])
def _causal_conv1d_fn_med_cf_kernel(
    input_ptr,
    weight_trans_ptr,
    bias_ptr,
    state_ptr,
    query_starts_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    total_tokens,
    stride_in_chan,
    stride_out_chan,
    stride_state_slot,
    stride_state_hist,
    num_channels: tl.constexpr,
    kernel_width: tl.constexpr,
    has_bias: tl.constexpr,
    has_cache_indices: tl.constexpr,
    has_initial_mask: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    block_channels: tl.constexpr,
    block_tokens: tl.constexpr,
):
    """Zero-transpose 2D `[block_channels, block_tokens]` block_ptr kernel with TLE UB slicing."""
    request_idx = tl.program_id(0)
    chan_block_idx = tl.program_id(1)

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    if slot_idx < 0 or slot_idx == pad_slot_id or slot_idx == null_block_id:
        return

    seq_start = tl.load(query_starts_ptr + request_idx)
    seq_end = tl.load(query_starts_ptr + request_idx + 1)
    seq_len = seq_end - seq_start
    if seq_len <= 0:
        return

    use_initial = (
        tl.load(has_initial_state_ptr + request_idx).to(tl.int1)
        if has_initial_mask
        else True
    )
    channel_offsets = chan_block_idx * block_channels + tl.arange(0, block_channels)
    channel_mask = channel_offsets < num_channels
    state_len: tl.constexpr = kernel_width - 1
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty
    out_dtype: tl.constexpr = output_ptr.dtype.element_ty

    weight_0, weight_1, weight_2, weight_3 = _load_tap_weights(
        weight_trans_ptr,
        chan_block_idx,
        channel_offsets,
        channel_mask,
        num_channels,
        kernel_width,
        block_channels,
        False,
    )
    bias_vec = (
        tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0.0).to(tl.float32)
        if has_bias
        else tl.zeros((block_channels,), tl.float32)
    )
    state_base_ptr = (
        state_ptr + slot_idx.to(tl.int64) * stride_state_slot + channel_offsets
    )

    if seq_len >= block_tokens + state_len:
        hist_0 = tl.load(
            state_base_ptr + 0 * stride_state_hist,
            mask=use_initial & channel_mask,
            other=0.0,
        ).to(tl.float32)
        hist_1 = (
            tl.load(
                state_base_ptr + 1 * stride_state_hist,
                mask=use_initial & channel_mask,
                other=0.0,
            ).to(tl.float32)
            if kernel_width >= 3
            else tl.zeros((block_channels,), tl.float32)
        )
        hist_2 = (
            tl.load(
                state_base_ptr + 2 * stride_state_hist,
                mask=use_initial & channel_mask,
                other=0.0,
            ).to(tl.float32)
            if kernel_width == 4
            else tl.zeros((block_channels,), tl.float32)
        )

        head_width: tl.constexpr = 16
        head_lanes = tl.arange(0, head_width)
        head_in_bptr = tl.make_block_ptr(
            base=input_ptr,
            shape=(num_channels, seq_end),
            strides=(stride_in_chan, 1),
            offsets=(chan_block_idx * block_channels, seq_start),
            block_shape=(block_channels, head_width),
            order=(1, 0),
        )
        head_tile = tl.load(
            head_in_bptr, boundary_check=(0, 1), padding_option="zero"
        ).to(state_dtype)
        head_trans = tl.trans(head_tile)
        tok_0 = _extract_aligned_row(head_trans, 0, head_width, block_channels).to(
            tl.float32
        )
        tok_1 = (
            _extract_aligned_row(head_trans, 1, head_width, block_channels).to(
                tl.float32
            )
            if kernel_width >= 3
            else tl.zeros((block_channels,), tl.float32)
        )
        tok_2 = (
            _extract_aligned_row(head_trans, 2, head_width, block_channels).to(
                tl.float32
            )
            if kernel_width == 4
            else tl.zeros((block_channels,), tl.float32)
        )

        if kernel_width == 2:
            out_0 = bias_vec + weight_0 * hist_0 + weight_1 * tok_0
            if apply_silu:
                out_0 = out_0 / (1.0 + tl.exp(-out_0))
            head_out = tl.where((head_lanes == 0)[None, :], out_0[:, None], 0.0)
        elif kernel_width == 3:
            out_0 = bias_vec + weight_0 * hist_0 + weight_1 * hist_1 + weight_2 * tok_0
            out_1 = bias_vec + weight_0 * hist_1 + weight_1 * tok_0 + weight_2 * tok_1
            if apply_silu:
                out_0 = out_0 / (1.0 + tl.exp(-out_0))
                out_1 = out_1 / (1.0 + tl.exp(-out_1))
            head_out = tl.where(
                (head_lanes == 0)[None, :], out_0[:, None], 0.0
            ) + tl.where((head_lanes == 1)[None, :], out_1[:, None], 0.0)
        else:
            out_0 = (
                bias_vec
                + weight_0 * hist_0
                + weight_1 * hist_1
                + weight_2 * hist_2
                + weight_3 * tok_0
            )
            out_1 = (
                bias_vec
                + weight_0 * hist_1
                + weight_1 * hist_2
                + weight_2 * tok_0
                + weight_3 * tok_1
            )
            out_2 = (
                bias_vec
                + weight_0 * hist_2
                + weight_1 * tok_0
                + weight_2 * tok_1
                + weight_3 * tok_2
            )
            if apply_silu:
                out_0 = out_0 / (1.0 + tl.exp(-out_0))
                out_1 = out_1 / (1.0 + tl.exp(-out_1))
                out_2 = out_2 / (1.0 + tl.exp(-out_2))
            head_out = (
                tl.where((head_lanes == 0)[None, :], out_0[:, None], 0.0)
                + tl.where((head_lanes == 1)[None, :], out_1[:, None], 0.0)
                + tl.where((head_lanes == 2)[None, :], out_2[:, None], 0.0)
            )
        head_out_bptr = tl.make_block_ptr(
            base=output_ptr,
            shape=(num_channels, seq_end),
            strides=(stride_out_chan, 1),
            offsets=(chan_block_idx * block_channels, seq_start),
            block_shape=(block_channels, head_width),
            order=(1, 0),
        )
        tl.store(
            head_out_bptr,
            head_out.to(state_dtype).to(out_dtype),
            boundary_check=(0, 1),
        )

        tail_in_bptr = tl.make_block_ptr(
            base=input_ptr,
            shape=(num_channels, seq_end),
            strides=(stride_in_chan, 1),
            offsets=(chan_block_idx * block_channels, seq_end - head_width),
            block_shape=(block_channels, head_width),
            order=(1, 0),
        )
        tail_tile = tl.load(
            tail_in_bptr, boundary_check=(0, 1), padding_option="zero"
        ).to(state_dtype)
        tail_trans = tl.trans(tail_tile)
        if kernel_width == 2:
            tail_0 = _extract_aligned_row(
                tail_trans, head_width - 1, head_width, block_channels
            )
            tl.store(state_base_ptr + 0 * stride_state_hist, tail_0, mask=channel_mask)
        elif kernel_width == 3:
            tail_0 = _extract_aligned_row(
                tail_trans, head_width - 2, head_width, block_channels
            )
            tail_1 = _extract_aligned_row(
                tail_trans, head_width - 1, head_width, block_channels
            )
            tl.store(state_base_ptr + 0 * stride_state_hist, tail_0, mask=channel_mask)
            tl.store(state_base_ptr + 1 * stride_state_hist, tail_1, mask=channel_mask)
        else:
            tail_0 = _extract_aligned_row(
                tail_trans, head_width - 3, head_width, block_channels
            )
            tail_1 = _extract_aligned_row(
                tail_trans, head_width - 2, head_width, block_channels
            )
            tail_2 = _extract_aligned_row(
                tail_trans, head_width - 1, head_width, block_channels
            )
            tl.store(state_base_ptr + 0 * stride_state_hist, tail_0, mask=channel_mask)
            tl.store(state_base_ptr + 1 * stride_state_hist, tail_1, mask=channel_mask)
            tl.store(state_base_ptr + 2 * stride_state_hist, tail_2, mask=channel_mask)

        num_tiles = tl.cdiv(seq_len - state_len, block_tokens)
        for tile_idx in range(0, num_tiles):
            out_start = tl.minimum(
                state_len + tile_idx * block_tokens, seq_len - block_tokens
            )
            base_col = seq_start + out_start
            bptr_0 = tl.make_block_ptr(
                base=input_ptr,
                shape=(num_channels, total_tokens),
                strides=(stride_in_chan, 1),
                offsets=(chan_block_idx * block_channels, base_col - state_len),
                block_shape=(block_channels, block_tokens),
                order=(1, 0),
            )
            bptr_1 = tl.make_block_ptr(
                base=input_ptr,
                shape=(num_channels, total_tokens),
                strides=(stride_in_chan, 1),
                offsets=(chan_block_idx * block_channels, base_col - state_len + 1),
                block_shape=(block_channels, block_tokens),
                order=(1, 0),
            )
            tile_0 = (
                tl.load(bptr_0, boundary_check=(0,), padding_option="zero")
                .to(state_dtype)
                .to(tl.float32)
            )
            tile_1 = (
                tl.load(bptr_1, boundary_check=(0,), padding_option="zero")
                .to(state_dtype)
                .to(tl.float32)
            )
            if kernel_width == 2:
                accum = (
                    bias_vec[:, None]
                    + weight_0[:, None] * tile_0
                    + weight_1[:, None] * tile_1
                )
            elif kernel_width == 3:
                bptr_2 = tl.make_block_ptr(
                    base=input_ptr,
                    shape=(num_channels, total_tokens),
                    strides=(stride_in_chan, 1),
                    offsets=(
                        chan_block_idx * block_channels,
                        base_col - state_len + 2,
                    ),
                    block_shape=(block_channels, block_tokens),
                    order=(1, 0),
                )
                tile_2 = (
                    tl.load(bptr_2, boundary_check=(0,), padding_option="zero")
                    .to(state_dtype)
                    .to(tl.float32)
                )
                accum = (
                    bias_vec[:, None]
                    + weight_0[:, None] * tile_0
                    + weight_1[:, None] * tile_1
                    + weight_2[:, None] * tile_2
                )
            else:
                bptr_2 = tl.make_block_ptr(
                    base=input_ptr,
                    shape=(num_channels, total_tokens),
                    strides=(stride_in_chan, 1),
                    offsets=(
                        chan_block_idx * block_channels,
                        base_col - state_len + 2,
                    ),
                    block_shape=(block_channels, block_tokens),
                    order=(1, 0),
                )
                bptr_3 = tl.make_block_ptr(
                    base=input_ptr,
                    shape=(num_channels, total_tokens),
                    strides=(stride_in_chan, 1),
                    offsets=(
                        chan_block_idx * block_channels,
                        base_col - state_len + 3,
                    ),
                    block_shape=(block_channels, block_tokens),
                    order=(1, 0),
                )
                tile_2 = (
                    tl.load(bptr_2, boundary_check=(0,), padding_option="zero")
                    .to(state_dtype)
                    .to(tl.float32)
                )
                tile_3 = (
                    tl.load(bptr_3, boundary_check=(0,), padding_option="zero")
                    .to(state_dtype)
                    .to(tl.float32)
                )
                accum = (
                    bias_vec[:, None]
                    + weight_0[:, None] * tile_0
                    + weight_1[:, None] * tile_1
                    + weight_2[:, None] * tile_2
                    + weight_3[:, None] * tile_3
                )
            if apply_silu:
                accum = accum / (1.0 + tl.exp(-accum))
            out_bptr = tl.make_block_ptr(
                base=output_ptr,
                shape=(num_channels, total_tokens),
                strides=(stride_out_chan, 1),
                offsets=(chan_block_idx * block_channels, base_col),
                block_shape=(block_channels, block_tokens),
                order=(1, 0),
            )
            tl.store(
                out_bptr,
                accum.to(state_dtype).to(out_dtype),
                boundary_check=(0,),
            )
    else:
        short_cap: tl.constexpr = 64
        cols = tl.arange(0, short_cap)
        short_in_bptr = tl.make_block_ptr(
            base=input_ptr,
            shape=(num_channels, seq_end),
            strides=(stride_in_chan, 1),
            offsets=(chan_block_idx * block_channels, seq_start),
            block_shape=(block_channels, short_cap),
            order=(1, 0),
        )
        x_short = (
            tl.load(short_in_bptr, boundary_check=(0, 1), padding_option="zero")
            .to(state_dtype)
            .to(tl.float32)
        )
        xt_short = tl.trans(x_short)
        hist_m1 = tl.load(
            state_base_ptr + (state_len - 1) * stride_state_hist,
            mask=use_initial & channel_mask,
            other=0.0,
        ).to(tl.float32)
        hist_m2 = (
            tl.load(
                state_base_ptr + (state_len - 2) * stride_state_hist,
                mask=use_initial & channel_mask,
                other=0.0,
            ).to(tl.float32)
            if kernel_width >= 3
            else tl.zeros((block_channels,), tl.float32)
        )
        hist_m3 = (
            tl.load(
                state_base_ptr + (state_len - 3) * stride_state_hist,
                mask=use_initial & channel_mask,
                other=0.0,
            ).to(tl.float32)
            if kernel_width == 4
            else tl.zeros((block_channels,), tl.float32)
        )
        accum_tm = _tle_short_window_tm(
            xt_short,
            hist_m1,
            hist_m2,
            hist_m3,
            bias_vec,
            weight_0,
            weight_1,
            weight_2,
            weight_3,
            kernel_width,
            apply_silu,
            block_channels,
            short_cap,
        )
        short_out_bptr = tl.make_block_ptr(
            base=output_ptr,
            shape=(num_channels, seq_end),
            strides=(stride_out_chan, 1),
            offsets=(chan_block_idx * block_channels, seq_start),
            block_shape=(block_channels, short_cap),
            order=(1, 0),
        )
        tl.store(
            short_out_bptr,
            tl.trans(accum_tm).to(state_dtype).to(out_dtype),
            boundary_check=(0, 1),
        )
        new_m1 = tl.sum(tl.where((cols == seq_len - 1)[None, :], x_short, 0.0), axis=1)
        tl.store(
            state_base_ptr + (state_len - 1) * stride_state_hist,
            new_m1.to(state_dtype),
            mask=channel_mask,
        )
        if kernel_width >= 3:
            new_m2 = tl.where(
                seq_len >= 2,
                tl.sum(tl.where((cols == seq_len - 2)[None, :], x_short, 0.0), axis=1),
                hist_m1,
            )
            tl.store(
                state_base_ptr + (state_len - 2) * stride_state_hist,
                new_m2.to(state_dtype),
                mask=channel_mask,
            )
        if kernel_width == 4:
            new_m3 = tl.where(
                seq_len >= 3,
                tl.sum(tl.where((cols == seq_len - 3)[None, :], x_short, 0.0), axis=1),
                tl.where(seq_len == 2, hist_m1, hist_m2),
            )
            tl.store(
                state_base_ptr + (state_len - 3) * stride_state_hist,
                new_m3.to(state_dtype),
                mask=channel_mask,
            )


@triton.jit(do_not_specialize=["total_tokens"])
def _causal_conv1d_fn_tm_kernel(
    input_tm_ptr,
    weight_trans_ptr,
    bias_ptr,
    state_ptr,
    query_starts_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    output_tm_ptr,
    total_tokens,
    num_groups,
    stride_state_slot,
    stride_state_hist,
    num_channels: tl.constexpr,
    kernel_width: tl.constexpr,
    has_bias: tl.constexpr,
    has_cache_indices: tl.constexpr,
    has_initial_mask: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    single_read_window: tl.constexpr,
    block_channels: tl.constexpr,
    block_tokens: tl.constexpr,
):
    """Token-Major 2D burst MTE2/MTE3 kernel with TLE single-read window and runtime `total_tokens`."""
    request_idx = tl.program_id(0)
    group_idx = tl.program_id(1)
    chan_block_idx = tl.program_id(2)

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    if slot_idx < 0 or slot_idx == pad_slot_id or slot_idx == null_block_id:
        return

    seq_start = tl.load(query_starts_ptr + request_idx)
    seq_end = tl.load(query_starts_ptr + request_idx + 1)
    seq_len = seq_end - seq_start
    if seq_len <= 0:
        return

    use_initial = (
        tl.load(has_initial_state_ptr + request_idx).to(tl.int1)
        if has_initial_mask
        else True
    )
    channel_offsets = chan_block_idx * block_channels + tl.arange(0, block_channels)
    channel_mask = channel_offsets < num_channels
    chan_mask_tm = channel_mask[None, :]
    state_len: tl.constexpr = kernel_width - 1
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty
    out_dtype: tl.constexpr = output_tm_ptr.dtype.element_ty

    weight_0, weight_1, weight_2, weight_3 = _load_tap_weights(
        weight_trans_ptr,
        chan_block_idx,
        channel_offsets,
        channel_mask,
        num_channels,
        kernel_width,
        block_channels,
        False,
    )
    bias_vec = (
        tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0.0).to(tl.float32)
        if has_bias
        else tl.zeros((block_channels,), tl.float32)
    )
    state_base_ptr = (
        state_ptr + slot_idx.to(tl.int64) * stride_state_slot + channel_offsets
    )

    if seq_len >= block_tokens + state_len:
        if group_idx == 0:
            hist_0 = tl.load(
                state_base_ptr + 0 * stride_state_hist,
                mask=use_initial & channel_mask,
                other=0.0,
            ).to(tl.float32)
            hist_1 = (
                tl.load(
                    state_base_ptr + 1 * stride_state_hist,
                    mask=use_initial & channel_mask,
                    other=0.0,
                ).to(tl.float32)
                if kernel_width >= 3
                else tl.zeros((block_channels,), tl.float32)
            )
            hist_2 = (
                tl.load(
                    state_base_ptr + 2 * stride_state_hist,
                    mask=use_initial & channel_mask,
                    other=0.0,
                ).to(tl.float32)
                if kernel_width == 4
                else tl.zeros((block_channels,), tl.float32)
            )

            tok_0 = (
                tl.load(
                    input_tm_ptr + seq_start * num_channels + channel_offsets,
                    mask=channel_mask,
                    other=0.0,
                )
                .to(state_dtype)
                .to(tl.float32)
            )
            tok_1 = (
                tl.load(
                    input_tm_ptr + (seq_start + 1) * num_channels + channel_offsets,
                    mask=channel_mask,
                    other=0.0,
                )
                .to(state_dtype)
                .to(tl.float32)
                if kernel_width >= 3
                else tl.zeros((block_channels,), tl.float32)
            )
            tok_2 = (
                tl.load(
                    input_tm_ptr + (seq_start + 2) * num_channels + channel_offsets,
                    mask=channel_mask,
                    other=0.0,
                )
                .to(state_dtype)
                .to(tl.float32)
                if kernel_width == 4
                else tl.zeros((block_channels,), tl.float32)
            )

            if kernel_width == 2:
                out_0 = bias_vec + weight_0 * hist_0 + weight_1 * tok_0
                if apply_silu:
                    out_0 = out_0 / (1.0 + tl.exp(-out_0))
                tl.store(
                    output_tm_ptr + seq_start * num_channels + channel_offsets,
                    out_0.to(state_dtype).to(out_dtype),
                    mask=channel_mask,
                )
            elif kernel_width == 3:
                out_0 = (
                    bias_vec + weight_0 * hist_0 + weight_1 * hist_1 + weight_2 * tok_0
                )
                out_1 = (
                    bias_vec + weight_0 * hist_1 + weight_1 * tok_0 + weight_2 * tok_1
                )
                if apply_silu:
                    out_0 = out_0 / (1.0 + tl.exp(-out_0))
                    out_1 = out_1 / (1.0 + tl.exp(-out_1))
                tl.store(
                    output_tm_ptr + seq_start * num_channels + channel_offsets,
                    out_0.to(state_dtype).to(out_dtype),
                    mask=channel_mask,
                )
                tl.store(
                    output_tm_ptr + (seq_start + 1) * num_channels + channel_offsets,
                    out_1.to(state_dtype).to(out_dtype),
                    mask=channel_mask,
                )
            else:
                out_0 = (
                    bias_vec
                    + weight_0 * hist_0
                    + weight_1 * hist_1
                    + weight_2 * hist_2
                    + weight_3 * tok_0
                )
                out_1 = (
                    bias_vec
                    + weight_0 * hist_1
                    + weight_1 * hist_2
                    + weight_2 * tok_0
                    + weight_3 * tok_1
                )
                out_2 = (
                    bias_vec
                    + weight_0 * hist_2
                    + weight_1 * tok_0
                    + weight_2 * tok_1
                    + weight_3 * tok_2
                )
                if apply_silu:
                    out_0 = out_0 / (1.0 + tl.exp(-out_0))
                    out_1 = out_1 / (1.0 + tl.exp(-out_1))
                    out_2 = out_2 / (1.0 + tl.exp(-out_2))
                tl.store(
                    output_tm_ptr + seq_start * num_channels + channel_offsets,
                    out_0.to(state_dtype).to(out_dtype),
                    mask=channel_mask,
                )
                tl.store(
                    output_tm_ptr + (seq_start + 1) * num_channels + channel_offsets,
                    out_1.to(state_dtype).to(out_dtype),
                    mask=channel_mask,
                )
                tl.store(
                    output_tm_ptr + (seq_start + 2) * num_channels + channel_offsets,
                    out_2.to(state_dtype).to(out_dtype),
                    mask=channel_mask,
                )

            last_1 = tl.load(
                input_tm_ptr + (seq_end - 1) * num_channels + channel_offsets,
                mask=channel_mask,
                other=0.0,
            ).to(state_dtype)
            tl.store(
                state_base_ptr + (state_len - 1) * stride_state_hist,
                last_1,
                mask=channel_mask,
            )
            if kernel_width >= 3:
                last_2 = tl.load(
                    input_tm_ptr + (seq_end - 2) * num_channels + channel_offsets,
                    mask=channel_mask,
                    other=0.0,
                ).to(state_dtype)
                tl.store(
                    state_base_ptr + (state_len - 2) * stride_state_hist,
                    last_2,
                    mask=channel_mask,
                )
            if kernel_width == 4:
                last_3 = tl.load(
                    input_tm_ptr + (seq_end - 3) * num_channels + channel_offsets,
                    mask=channel_mask,
                    other=0.0,
                ).to(state_dtype)
                tl.store(
                    state_base_ptr + (state_len - 3) * stride_state_hist,
                    last_3,
                    mask=channel_mask,
                )

        num_tiles = tl.cdiv(seq_len - state_len, block_tokens)
        tiles_per_group = tl.cdiv(num_tiles, num_groups)
        tile_begin = group_idx * tiles_per_group
        tile_end = tl.minimum(tile_begin + tiles_per_group, num_tiles)
        tok_lanes = tl.arange(0, block_tokens)

        if single_read_window:
            wide_tokens: tl.constexpr = 2 * block_tokens
            wide_lanes = tl.arange(0, wide_tokens)
            num_safe_end = tl.where(
                seq_start + seq_len - state_len + wide_tokens - block_tokens
                <= total_tokens,
                tile_end,
                tl.minimum(tile_end, tl.maximum(num_tiles - 1, 0)),
            )
            for tile_idx in range(tile_begin, num_safe_end):
                out_start = tl.minimum(
                    state_len + tile_idx * block_tokens, seq_len - block_tokens
                )
                win_start = seq_start + out_start - state_len
                win_tile = tl.load(
                    input_tm_ptr
                    + (win_start + wide_lanes)[:, None] * num_channels
                    + channel_offsets[None, :],
                    mask=chan_mask_tm,
                    other=0.0,
                ).to(state_dtype)
                win_flat = tl.reshape(win_tile, (wide_tokens * block_channels,))
                slice_0 = tl.reshape(
                    tle.dsa.extract_slice(
                        win_flat,
                        (0 * block_channels,),
                        (block_tokens * block_channels,),
                        (1,),
                    ),
                    (block_tokens, block_channels),
                ).to(tl.float32)
                slice_1 = tl.reshape(
                    tle.dsa.extract_slice(
                        win_flat,
                        (1 * block_channels,),
                        (block_tokens * block_channels,),
                        (1,),
                    ),
                    (block_tokens, block_channels),
                ).to(tl.float32)
                if kernel_width == 2:
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                    )
                elif kernel_width == 3:
                    slice_2 = tl.reshape(
                        tle.dsa.extract_slice(
                            win_flat,
                            (2 * block_channels,),
                            (block_tokens * block_channels,),
                            (1,),
                        ),
                        (block_tokens, block_channels),
                    ).to(tl.float32)
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                        + weight_2[None, :] * slice_2
                    )
                else:
                    slice_2 = tl.reshape(
                        tle.dsa.extract_slice(
                            win_flat,
                            (2 * block_channels,),
                            (block_tokens * block_channels,),
                            (1,),
                        ),
                        (block_tokens, block_channels),
                    ).to(tl.float32)
                    slice_3 = tl.reshape(
                        tle.dsa.extract_slice(
                            win_flat,
                            (3 * block_channels,),
                            (block_tokens * block_channels,),
                            (1,),
                        ),
                        (block_tokens, block_channels),
                    ).to(tl.float32)
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                        + weight_2[None, :] * slice_2
                        + weight_3[None, :] * slice_3
                    )
                if apply_silu:
                    accum = accum / (1.0 + tl.exp(-accum))
                tl.store(
                    output_tm_ptr
                    + (seq_start + out_start + tok_lanes)[:, None] * num_channels
                    + channel_offsets[None, :],
                    accum.to(state_dtype).to(out_dtype),
                    mask=chan_mask_tm,
                )

            for tile_idx in range(tl.maximum(tile_begin, num_safe_end), tile_end):
                out_start = tl.minimum(
                    state_len + tile_idx * block_tokens, seq_len - block_tokens
                )
                win_start = seq_start + out_start - state_len
                slice_0 = (
                    tl.load(
                        input_tm_ptr
                        + (win_start + tok_lanes)[:, None] * num_channels
                        + channel_offsets[None, :],
                        mask=chan_mask_tm,
                        other=0.0,
                    )
                    .to(state_dtype)
                    .to(tl.float32)
                )
                slice_1 = (
                    tl.load(
                        input_tm_ptr
                        + (win_start + 1 + tok_lanes)[:, None] * num_channels
                        + channel_offsets[None, :],
                        mask=chan_mask_tm,
                        other=0.0,
                    )
                    .to(state_dtype)
                    .to(tl.float32)
                )
                if kernel_width == 2:
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                    )
                elif kernel_width == 3:
                    slice_2 = (
                        tl.load(
                            input_tm_ptr
                            + (win_start + 2 + tok_lanes)[:, None] * num_channels
                            + channel_offsets[None, :],
                            mask=chan_mask_tm,
                            other=0.0,
                        )
                        .to(state_dtype)
                        .to(tl.float32)
                    )
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                        + weight_2[None, :] * slice_2
                    )
                else:
                    slice_2 = (
                        tl.load(
                            input_tm_ptr
                            + (win_start + 2 + tok_lanes)[:, None] * num_channels
                            + channel_offsets[None, :],
                            mask=chan_mask_tm,
                            other=0.0,
                        )
                        .to(state_dtype)
                        .to(tl.float32)
                    )
                    slice_3 = (
                        tl.load(
                            input_tm_ptr
                            + (win_start + 3 + tok_lanes)[:, None] * num_channels
                            + channel_offsets[None, :],
                            mask=chan_mask_tm,
                            other=0.0,
                        )
                        .to(state_dtype)
                        .to(tl.float32)
                    )
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                        + weight_2[None, :] * slice_2
                        + weight_3[None, :] * slice_3
                    )
                if apply_silu:
                    accum = accum / (1.0 + tl.exp(-accum))
                tl.store(
                    output_tm_ptr
                    + (seq_start + out_start + tok_lanes)[:, None] * num_channels
                    + channel_offsets[None, :],
                    accum.to(state_dtype).to(out_dtype),
                    mask=chan_mask_tm,
                )
        else:
            for tile_idx in range(tile_begin, tile_end):
                out_start = tl.minimum(
                    state_len + tile_idx * block_tokens, seq_len - block_tokens
                )
                win_start = seq_start + out_start - state_len
                slice_0 = (
                    tl.load(
                        input_tm_ptr
                        + (win_start + tok_lanes)[:, None] * num_channels
                        + channel_offsets[None, :],
                        mask=chan_mask_tm,
                        other=0.0,
                    )
                    .to(state_dtype)
                    .to(tl.float32)
                )
                slice_1 = (
                    tl.load(
                        input_tm_ptr
                        + (win_start + 1 + tok_lanes)[:, None] * num_channels
                        + channel_offsets[None, :],
                        mask=chan_mask_tm,
                        other=0.0,
                    )
                    .to(state_dtype)
                    .to(tl.float32)
                )
                if kernel_width == 2:
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                    )
                elif kernel_width == 3:
                    slice_2 = (
                        tl.load(
                            input_tm_ptr
                            + (win_start + 2 + tok_lanes)[:, None] * num_channels
                            + channel_offsets[None, :],
                            mask=chan_mask_tm,
                            other=0.0,
                        )
                        .to(state_dtype)
                        .to(tl.float32)
                    )
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                        + weight_2[None, :] * slice_2
                    )
                else:
                    slice_2 = (
                        tl.load(
                            input_tm_ptr
                            + (win_start + 2 + tok_lanes)[:, None] * num_channels
                            + channel_offsets[None, :],
                            mask=chan_mask_tm,
                            other=0.0,
                        )
                        .to(state_dtype)
                        .to(tl.float32)
                    )
                    slice_3 = (
                        tl.load(
                            input_tm_ptr
                            + (win_start + 3 + tok_lanes)[:, None] * num_channels
                            + channel_offsets[None, :],
                            mask=chan_mask_tm,
                            other=0.0,
                        )
                        .to(state_dtype)
                        .to(tl.float32)
                    )
                    accum = (
                        bias_vec[None, :]
                        + weight_0[None, :] * slice_0
                        + weight_1[None, :] * slice_1
                        + weight_2[None, :] * slice_2
                        + weight_3[None, :] * slice_3
                    )
                if apply_silu:
                    accum = accum / (1.0 + tl.exp(-accum))
                tl.store(
                    output_tm_ptr
                    + (seq_start + out_start + tok_lanes)[:, None] * num_channels
                    + channel_offsets[None, :],
                    accum.to(state_dtype).to(out_dtype),
                    mask=chan_mask_tm,
                )
    else:
        if group_idx == 0:
            hist_m1 = tl.load(
                state_base_ptr + (state_len - 1) * stride_state_hist,
                mask=use_initial & channel_mask,
                other=0.0,
            ).to(tl.float32)
            hist_m2 = (
                tl.load(
                    state_base_ptr + (state_len - 2) * stride_state_hist,
                    mask=use_initial & channel_mask,
                    other=0.0,
                ).to(tl.float32)
                if kernel_width >= 3
                else tl.zeros((block_channels,), tl.float32)
            )
            hist_m3 = (
                tl.load(
                    state_base_ptr + (state_len - 3) * stride_state_hist,
                    mask=use_initial & channel_mask,
                    other=0.0,
                ).to(tl.float32)
                if kernel_width == 4
                else tl.zeros((block_channels,), tl.float32)
            )
            for tok_idx in range(0, seq_len):
                current_val = (
                    tl.load(
                        input_tm_ptr
                        + (seq_start + tok_idx) * num_channels
                        + channel_offsets,
                        mask=channel_mask,
                        other=0.0,
                    )
                    .to(state_dtype)
                    .to(tl.float32)
                )
                if kernel_width == 2:
                    accum_1d = bias_vec + weight_1 * current_val + weight_0 * hist_m1
                    hist_m1 = current_val
                elif kernel_width == 3:
                    accum_1d = (
                        bias_vec
                        + weight_2 * current_val
                        + weight_1 * hist_m1
                        + weight_0 * hist_m2
                    )
                    hist_m2 = hist_m1
                    hist_m1 = current_val
                else:
                    accum_1d = (
                        bias_vec
                        + weight_3 * current_val
                        + weight_2 * hist_m1
                        + weight_1 * hist_m2
                        + weight_0 * hist_m3
                    )
                    hist_m3 = hist_m2
                    hist_m2 = hist_m1
                    hist_m1 = current_val
                if apply_silu:
                    accum_1d = accum_1d / (1.0 + tl.exp(-accum_1d))
                tl.store(
                    output_tm_ptr
                    + (seq_start + tok_idx) * num_channels
                    + channel_offsets,
                    accum_1d.to(state_dtype).to(out_dtype),
                    mask=channel_mask,
                )
            tl.store(
                state_base_ptr + (state_len - 1) * stride_state_hist,
                hist_m1.to(state_dtype),
                mask=channel_mask,
            )
            if kernel_width >= 3:
                tl.store(
                    state_base_ptr + (state_len - 2) * stride_state_hist,
                    hist_m2.to(state_dtype),
                    mask=channel_mask,
                )
            if kernel_width == 4:
                tl.store(
                    state_base_ptr + (state_len - 3) * stride_state_hist,
                    hist_m3.to(state_dtype),
                    mask=channel_mask,
                )


@triton.jit(
    do_not_specialize=[
        "stride_input_chan",
        "stride_input_tok",
        "stride_out_chan",
        "stride_out_tok",
    ]
)
def _causal_conv1d_fn_general_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    query_starts_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    num_channels,
    stride_input_chan,
    stride_input_tok,
    stride_out_chan,
    stride_out_tok,
    stride_state_slot,
    stride_state_chan,
    stride_state_hist,
    stride_weight_chan,
    stride_weight_tap,
    kernel_width: tl.constexpr,
    has_bias: tl.constexpr,
    has_cache_indices: tl.constexpr,
    has_initial_mask: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    block_channels: tl.constexpr,
    block_width: tl.constexpr,
):
    """General fallback kernel supporting arbitrary strides, unaligned dims, and widths 2..8."""
    request_idx = tl.program_id(0)
    channel_offsets = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
    tap_offsets = tl.arange(0, block_width)

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    if slot_idx < 0 or slot_idx == pad_slot_id or slot_idx == null_block_id:
        return

    seq_start = tl.load(query_starts_ptr + request_idx)
    seq_end = tl.load(query_starts_ptr + request_idx + 1)
    if seq_start >= seq_end:
        return

    use_initial = (
        tl.load(has_initial_state_ptr + request_idx).to(tl.int1)
        if has_initial_mask
        else True
    )
    channel_mask = channel_offsets < num_channels
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty
    out_dtype: tl.constexpr = output_ptr.dtype.element_ty

    state_base_ptr = (
        state_ptr
        + slot_idx.to(tl.int64) * stride_state_slot
        + channel_offsets[:, None].to(tl.int64) * stride_state_chan
    )
    history_window = tl.load(
        state_base_ptr + tap_offsets[None, :] * stride_state_hist,
        mask=(
            channel_mask[:, None]
            & (tap_offsets[None, :] < kernel_width - 1)
            & use_initial
        ),
        other=0.0,
    ).to(tl.float32)

    weight_tile = tl.load(
        weight_ptr
        + channel_offsets[:, None].to(tl.int64) * stride_weight_chan
        + tap_offsets[None, :] * stride_weight_tap,
        mask=channel_mask[:, None] & (tap_offsets[None, :] < kernel_width),
        other=0.0,
    ).to(tl.float32)

    bias_vec = (
        tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0.0).to(tl.float32)
        if has_bias
        else tl.zeros((block_channels,), tl.float32)
    )
    shift_indices = tl.broadcast_to(
        ((tap_offsets + 1) % block_width)[None, :], (block_channels, block_width)
    )

    for token_idx in range(seq_start, seq_end):
        raw_input = tl.load(
            input_ptr
            + channel_offsets.to(tl.int64) * stride_input_chan
            + token_idx.to(tl.int64) * stride_input_tok,
            mask=channel_mask,
            other=0.0,
        )
        current_val = raw_input.to(state_dtype).to(tl.float32)
        conv_window = tl.where(
            tap_offsets[None, :] == kernel_width - 1,
            current_val[:, None],
            history_window,
        )
        accum = tl.sum(conv_window * weight_tile, axis=1) + bias_vec
        if apply_silu:
            accum = accum / (1.0 + tl.exp(-accum))
        tl.store(
            output_ptr
            + channel_offsets.to(tl.int64) * stride_out_chan
            + token_idx.to(tl.int64) * stride_out_tok,
            accum.to(state_dtype).to(out_dtype),
            mask=channel_mask,
        )
        history_window = tl.gather(conv_window, shift_indices, 1)

    tl.store(
        state_base_ptr + tap_offsets[None, :] * stride_state_hist,
        history_window.to(state_dtype),
        mask=channel_mask[:, None] & (tap_offsets[None, :] < kernel_width - 1),
    )


def _validate_inputs(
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
        conv_states is None
        or weight.ndim != 2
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
    if query_start_loc is None or query_start_loc.ndim != 1:
        raise ValueError("Prefill expects 1D query_start_loc")
    if x.ndim != 2 or x.shape[0] != num_channels:
        raise ValueError("Prefill expects [D, total_tokens] input tensor")

    num_requests = query_start_loc.numel() - 1
    if cache_indices is not None and (
        cache_indices.ndim != 1 or cache_indices.numel() < num_requests
    ):
        raise ValueError("Causal convolution needs at least one state slot per request")
    if has_initial_state is not None and has_initial_state.numel() < num_requests:
        raise ValueError("Causal convolution initial-state mask shape mismatch")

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
    pad_slot_id: int = PAD_SLOT_ID,
    null_block_id: int = PAD_SLOT_ID,
    block_idx_first_scheduled_token: torch.Tensor | None = None,
    block_idx_last_scheduled_token: torch.Tensor | None = None,
    initial_state_idx: torch.Tensor | None = None,
    num_computed_tokens: torch.Tensor | None = None,
    block_size_to_align: int = 0,
    metadata=None,
    validate_data: bool = False,
) -> torch.Tensor:
    """Ascend 910B causal depthwise 1D convolution for continuous-batching varlen prefill."""
    logger.debug("GEMS_ASCEND CAUSAL_CONV1D_FN")
    del block_size_to_align, metadata, validate_data
    num_requests, num_channels, total_tokens, kernel_width, apply_silu = (
        _validate_inputs(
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
    if num_requests <= 0 or num_channels <= 0 or total_tokens <= 0:
        return torch.empty((num_channels, total_tokens), dtype=x.dtype, device=x.device)

    if not query_start_loc.is_contiguous():
        query_start_loc = query_start_loc.contiguous()
    if cache_indices is not None and not cache_indices.is_contiguous():
        cache_indices = cache_indices.contiguous()
    if has_initial_state is not None and not has_initial_state.is_contiguous():
        has_initial_state = has_initial_state.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    version = _get_version()
    base_launch_kwargs = {"num_stages": 1}
    med_launch_kwargs = (
        {"num_stages": 1, "multibuffer": False}
        if version == "v2"
        else base_launch_kwargs
    )

    can_use_fast = (
        2 <= kernel_width <= 4
        and num_channels >= 16
        and (num_channels % 16 == 0)
        and conv_states.stride(1) == 1
        and weight.is_contiguous()
        and x.dtype == conv_states.dtype
    )

    if not can_use_fast:
        out = torch.empty((num_channels, total_tokens), dtype=x.dtype, device=x.device)
        block_channels = 64
        _causal_conv1d_fn_general_kernel[
            (num_requests, triton.cdiv(num_channels, block_channels))
        ](
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            out,
            num_channels,
            x.stride(0),
            x.stride(1),
            out.stride(0),
            out.stride(1),
            conv_states.stride(0),
            conv_states.stride(1),
            conv_states.stride(2),
            weight.stride(0),
            weight.stride(1),
            kernel_width=kernel_width,
            has_bias=bias is not None,
            has_cache_indices=cache_indices is not None,
            has_initial_mask=has_initial_state is not None,
            apply_silu=apply_silu,
            pad_slot_id=pad_slot_id,
            null_block_id=null_block_id,
            block_channels=block_channels,
            block_width=triton.next_power_of_2(kernel_width),
            **base_launch_kwargs,
        )
        return out

    # Fast Path 1: short total tokens (<= 32) on contiguous [D, T] input -> zero-transpose 2D block_ptr
    if total_tokens <= 32 and x.is_contiguous():
        out = torch.empty((num_channels, total_tokens), dtype=x.dtype, device=x.device)
        block_channels = 64
        use_tle_window = version != "v0"
        inline_tle_weights = (
            use_tle_window
            and kernel_width == 4
            and (num_channels % block_channels == 0)
            and num_channels <= 128
        )
        weight_arg = (
            weight if inline_tle_weights else weight.transpose(0, 1).contiguous()
        )
        _causal_conv1d_fn_small_cf_kernel[
            (num_requests, triton.cdiv(num_channels, block_channels))
        ](
            x,
            weight_arg,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            out,
            x.stride(0),
            out.stride(0),
            conv_states.stride(0),
            conv_states.stride(2),
            num_channels=num_channels,
            kernel_width=kernel_width,
            has_bias=bias is not None,
            has_cache_indices=cache_indices is not None,
            has_initial_mask=has_initial_state is not None,
            apply_silu=apply_silu,
            pad_slot_id=pad_slot_id,
            null_block_id=null_block_id,
            use_tle_window=use_tle_window,
            inline_tle_weights=inline_tle_weights,
            block_channels=block_channels,
            block_tokens=32,
            **base_launch_kwargs,
        )
        return out

    weight_trans = weight.transpose(0, 1).contiguous()

    # Fast Path 2: medium total tokens (32 < T <= 512) on contiguous [D, T] in v1/v2
    # uses zero-transpose 2D block_ptr tiling with TLE UB slicing.
    if version != "v0" and total_tokens <= 512 and x.is_contiguous():
        out = torch.empty((num_channels, total_tokens), dtype=x.dtype, device=x.device)
        block_channels = 64
        block_tokens = 32
        _causal_conv1d_fn_med_cf_kernel[
            (num_requests, triton.cdiv(num_channels, block_channels))
        ](
            x,
            weight_trans,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            out,
            total_tokens,
            x.stride(0),
            out.stride(0),
            conv_states.stride(0),
            conv_states.stride(2),
            num_channels=num_channels,
            kernel_width=kernel_width,
            has_bias=bias is not None,
            has_cache_indices=cache_indices is not None,
            has_initial_mask=has_initial_state is not None,
            apply_silu=apply_silu,
            pad_slot_id=pad_slot_id,
            null_block_id=null_block_id,
            block_channels=block_channels,
            block_tokens=block_tokens,
            **med_launch_kwargs,
        )
        return out

    # Fast Path 3: long sequences or Token-Major input uses Token-Major 2D burst MTE2/MTE3
    # with TLE single-read window slicing (v1/v2) and runtime total_tokens.
    x_tm = x.transpose(0, 1)
    if not x_tm.is_contiguous():
        x_tm = x_tm.contiguous()
    out_tm = torch.empty((total_tokens, num_channels), dtype=x.dtype, device=x.device)
    block_channels = min(512, max(64, triton.next_power_of_2(num_channels)))
    block_tokens = 16
    num_groups = 1 if total_tokens <= 512 else 4
    _causal_conv1d_fn_tm_kernel[
        (num_requests, num_groups, triton.cdiv(num_channels, block_channels))
    ](
        x_tm,
        weight_trans,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        out_tm,
        total_tokens,
        num_groups,
        conv_states.stride(0),
        conv_states.stride(2),
        num_channels=num_channels,
        kernel_width=kernel_width,
        has_bias=bias is not None,
        has_cache_indices=cache_indices is not None,
        has_initial_mask=has_initial_state is not None,
        apply_silu=apply_silu,
        pad_slot_id=pad_slot_id,
        null_block_id=null_block_id,
        single_read_window=(version != "v0"),
        block_channels=block_channels,
        block_tokens=block_tokens,
        **base_launch_kwargs,
    )
    return out_tm.transpose(0, 1).contiguous()
