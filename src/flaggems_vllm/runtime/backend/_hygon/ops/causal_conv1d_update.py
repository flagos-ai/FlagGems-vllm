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

"""Hygon DCU v0/v1/v2 optimized causal depthwise 1D convolution (decode/update)."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from importlib import import_module, metadata
from pathlib import Path

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from packaging.version import InvalidVersion, Version

from flaggems_vllm.utils import libentry

SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
SUPPORTED_ACTIVATIONS = (True, False, None, "silu", "swish")


@libentry()
@triton.jit
def _causal_conv1d_update_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    query_starts_ptr,
    cache_indices_ptr,
    output_ptr,
    num_channels,
    num_tokens,
    kernel_width: tl.constexpr,
    stride_input_req,
    stride_input_chan,
    stride_input_tok,
    stride_out_req,
    stride_out_chan,
    stride_out_tok,
    stride_state_slot,
    stride_state_chan,
    stride_state_hist,
    stride_weight_chan,
    stride_weight_tap,
    is_varlen: tl.constexpr,
    has_cache_indices: tl.constexpr,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    block_channels: tl.constexpr,
    block_width: tl.constexpr,
):
    """Consume decode token(s) for one request and advance its rolling state window."""
    request_idx = tl.program_id(0)
    channel_offsets = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
    tap_offsets = tl.arange(0, block_width)

    seq_start = tl.load(query_starts_ptr + request_idx) if is_varlen else 0
    seq_end = tl.load(query_starts_ptr + request_idx + 1) if is_varlen else num_tokens
    if seq_start == seq_end:
        return

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    valid_slot = (
        (slot_idx >= 0) & (slot_idx != pad_slot_id) & (slot_idx != null_block_id)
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
            + request_idx * stride_input_req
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
            output_ptr
            + request_idx * stride_out_req
            + channel_offsets * stride_out_chan
            + token_idx * stride_out_tok,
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

_PAIR_DECODE_HIP_SOURCE = r"""// SPDX-License-Identifier: Apache-2.0

#define GM __attribute__((address_space(1)))

__device__ float DecodeBF16(unsigned short bits) {
    return __builtin_bit_cast(float, static_cast<unsigned>(bits) << 16);
}

__device__ unsigned short EncodeBF16(float value) {
    unsigned bits = __builtin_bit_cast(unsigned, value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<unsigned short>((bits >> 16) | 0x40u);
    }
    return static_cast<unsigned short>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// Adjacent channels share 32-bit history and output transactions.
__device__ void CausalConvDecodePairRaw(
    GM const unsigned short *x, GM const unsigned short *w,
    GM const unsigned short *bias, GM unsigned short *state,
    GM const int *slots, GM unsigned short *out, int channels,
    int num_tokens, int sx_req, int sx_t, int so_req, int so_t,
    int ss_req, int ss_t, int pad, int null_slot, int flags) {
    const int req = blockIdx.x;
    const int channel = 2 * (blockIdx.y * blockDim.x + threadIdx.x);
    if (channel >= channels) {
        return;
    }
    const int slot = (flags & 1) ? slots[req] : req;
    if (slot < 0 || slot == pad || slot == null_slot) {
        for (int t = 0; t < num_tokens; ++t) {
            *reinterpret_cast<GM unsigned *>(
                out + req * so_req + t * so_t + channel) = 0;
        }
        return;
    }
    GM unsigned *history = reinterpret_cast<GM unsigned *>(
        state + static_cast<long long>(slot) * ss_req + channel);
    const int st = ss_t / 2;
    unsigned h0 = history[0], h1 = history[st], h2 = history[2 * st];
    const GM unsigned long long *weight =
        reinterpret_cast<GM const unsigned long long *>(w + channel * 4);
    const unsigned long long w0 = weight[0], w1 = weight[1];
    const unsigned packed_bias = (flags & 2)
        ? *reinterpret_cast<GM const unsigned *>(bias + channel) : 0u;
    for (int t = 0; t < num_tokens; ++t) {
        const unsigned in = *reinterpret_cast<GM const unsigned *>(
            x + req * sx_req + t * sx_t + channel);
        unsigned result = 0;
#pragma unroll
        for (int index = 0; index < 2; ++index) {
            const unsigned long long wk = index == 0 ? w0 : w1;
            const int shift = 16 * index;
            const float p0 = DecodeBF16(h0 >> shift) * DecodeBF16(wk);
            const float p1 = DecodeBF16(h1 >> shift) * DecodeBF16(wk >> 16);
            const float p2 = DecodeBF16(h2 >> shift) * DecodeBF16(wk >> 32);
            const float p3 = DecodeBF16(in >> shift) * DecodeBF16(wk >> 48);
            float value = (p0 + p1) + (p2 + p3);
            if (flags & 2) {
                value += DecodeBF16(packed_bias >> shift);
            }
            if (flags & 4) {
                value /= 1.0f + __builtin_expf(-value);
            }
            result |= static_cast<unsigned>(EncodeBF16(value)) << shift;
        }
        *reinterpret_cast<GM unsigned *>(
            out + req * so_req + t * so_t + channel) = result;
        h0 = h1;
        h1 = h2;
        h2 = in;
    }
    history[0] = h0;
    history[st] = h1;
    history[2 * st] = h2;
}
"""


@libentry()
@triton.jit
def _causal_conv1d_update_clfalse_1step_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    cache_indices_ptr,
    output_ptr,
    num_channels,
    kernel_width: tl.constexpr,
    stride_input_req,
    stride_input_chan,
    stride_out_req,
    stride_out_chan,
    stride_state_slot,
    stride_state_chan,
    stride_state_hist,
    stride_weight_chan,
    stride_weight_tap,
    has_cache_indices: tl.constexpr,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    block_channels: tl.constexpr,
):
    """Coalesced 2D state-history 1-step decode kernel for channel-first state layouts."""
    request_idx = tl.program_id(0)
    channel_offsets = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
    channel_mask = channel_offsets < num_channels

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    valid_slot = (
        (slot_idx >= 0) & (slot_idx != pad_slot_id) & (slot_idx != null_block_id)
    )
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty
    hist_offsets = tl.arange(0, 4)

    weight_tile = tl.load(
        weight_ptr
        + channel_offsets[:, None] * stride_weight_chan
        + hist_offsets[None, :] * stride_weight_tap,
        mask=channel_mask[:, None] & (hist_offsets[None, :] < kernel_width),
        other=0,
    ).to(tl.float32)

    state_base_ptr = (
        state_ptr
        + slot_idx.to(tl.int64) * stride_state_slot
        + channel_offsets[:, None] * stride_state_chan
    )
    history = tl.load(
        state_base_ptr + hist_offsets[None, :] * stride_state_hist,
        mask=channel_mask[:, None]
        & (hist_offsets[None, :] < kernel_width - 1)
        & valid_slot,
        other=0,
    ).to(tl.float32)

    x_cur = (
        tl.load(
            input_ptr
            + request_idx * stride_input_req
            + channel_offsets * stride_input_chan,
            mask=channel_mask & valid_slot,
            other=0,
        )
        .to(state_dtype)
        .to(tl.float32)
    )
    conv_window = tl.where(
        hist_offsets[None, :] == kernel_width - 1, x_cur[:, None], history
    )
    accum = tl.sum(conv_window * weight_tile, axis=1)
    if has_bias:
        accum += tl.load(bias_ptr + channel_offsets, mask=channel_mask, other=0).to(
            tl.float32
        )
    if apply_silu:
        accum = accum / (1.0 + tl.exp(-accum))
    tl.store(
        output_ptr + request_idx * stride_out_req + channel_offsets * stride_out_chan,
        tl.where(valid_slot, accum.to(state_dtype), 0),
        mask=channel_mask,
    )

    shifted = tl.load(
        state_base_ptr + (hist_offsets[None, :] + 1) * stride_state_hist,
        mask=channel_mask[:, None]
        & (hist_offsets[None, :] < kernel_width - 2)
        & valid_slot,
        other=0,
    )
    next_hist = tl.where(
        hist_offsets[None, :] == kernel_width - 2,
        x_cur.to(state_dtype)[:, None],
        shifted,
    )
    tl.store(
        state_base_ptr + hist_offsets[None, :] * stride_state_hist,
        next_hist,
        mask=channel_mask[:, None]
        & (hist_offsets[None, :] < kernel_width - 1)
        & valid_slot,
    )


@triton.jit
def _causal_conv1d_update_decode_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    cache_indices_ptr,
    output_ptr,
    num_channels,
    num_tokens: tl.constexpr,
    kernel_width: tl.constexpr,
    stride_input_req,
    stride_input_chan,
    stride_input_tok,
    stride_out_req,
    stride_out_chan,
    stride_out_tok,
    stride_state_slot,
    stride_state_chan,
    stride_state_hist,
    stride_weight_chan,
    stride_weight_tap,
    has_cache_indices: tl.constexpr,
    has_bias: tl.constexpr,
    apply_silu: tl.constexpr,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    block_channels: tl.constexpr,
    USE_TLE_BIAS: tl.constexpr = False,
):
    """Per-lane register-sliding-window decode kernel hoisting weights and history."""
    request_idx = tl.program_id(0)
    channel_offsets = tl.program_id(1) * block_channels + tl.arange(0, block_channels)
    channel_mask = channel_offsets < num_channels

    slot_idx = (
        tl.load(cache_indices_ptr + request_idx) if has_cache_indices else request_idx
    )
    valid_slot = (
        (slot_idx >= 0) & (slot_idx != pad_slot_id) & (slot_idx != null_block_id)
    )
    state_dtype: tl.constexpr = state_ptr.dtype.element_ty

    state_base_ptr = (
        state_ptr
        + slot_idx.to(tl.int64) * stride_state_slot
        + channel_offsets * stride_state_chan
    )
    weight_base_ptr = weight_ptr + channel_offsets * stride_weight_chan
    input_base_ptr = (
        input_ptr + request_idx * stride_input_req + channel_offsets * stride_input_chan
    )
    output_base_ptr = (
        output_ptr + request_idx * stride_out_req + channel_offsets * stride_out_chan
    )

    w_cur = tl.load(
        weight_base_ptr + (kernel_width - 1) * stride_weight_tap,
        mask=channel_mask,
        other=0,
    ).to(tl.float32)
    w_m1 = tl.load(
        weight_base_ptr + (kernel_width - 2) * stride_weight_tap,
        mask=channel_mask,
        other=0,
    ).to(tl.float32)
    w_m2 = (
        tl.load(
            weight_base_ptr + (kernel_width - 3) * stride_weight_tap,
            mask=channel_mask,
            other=0,
        ).to(tl.float32)
        if kernel_width >= 3
        else tl.full((block_channels,), 0.0, dtype=tl.float32)
    )
    w_m3 = (
        tl.load(
            weight_base_ptr + (kernel_width - 4) * stride_weight_tap,
            mask=channel_mask,
            other=0,
        ).to(tl.float32)
        if kernel_width >= 4
        else tl.full((block_channels,), 0.0, dtype=tl.float32)
    )

    c1 = tl.load(
        state_base_ptr + (kernel_width - 2) * stride_state_hist,
        mask=channel_mask & valid_slot,
        other=0,
    ).to(tl.float32)
    c2 = (
        tl.load(
            state_base_ptr + (kernel_width - 3) * stride_state_hist,
            mask=channel_mask & valid_slot,
            other=0,
        ).to(tl.float32)
        if kernel_width >= 3
        else tl.full((block_channels,), 0.0, dtype=tl.float32)
    )
    c3 = (
        tl.load(
            state_base_ptr + (kernel_width - 4) * stride_state_hist,
            mask=channel_mask & valid_slot,
            other=0,
        ).to(tl.float32)
        if kernel_width >= 4
        else tl.full((block_channels,), 0.0, dtype=tl.float32)
    )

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

    for step_idx in tl.static_range(num_tokens):
        x_cur = (
            tl.load(
                input_base_ptr + step_idx * stride_input_tok,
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
        tl.store(
            output_base_ptr + step_idx * stride_out_tok,
            tl.where(valid_slot, accum.to(state_dtype), 0),
            mask=channel_mask,
        )
        c3 = c2
        c2 = c1
        c1 = x_cur

    tl.store(
        state_base_ptr + (kernel_width - 2) * stride_state_hist,
        c1.to(state_dtype),
        mask=channel_mask & valid_slot,
    )
    if kernel_width >= 3:
        tl.store(
            state_base_ptr + (kernel_width - 3) * stride_state_hist,
            c2.to(state_dtype),
            mask=channel_mask & valid_slot,
        )
    if kernel_width >= 4:
        tl.store(
            state_base_ptr + (kernel_width - 4) * stride_state_hist,
            c3.to(state_dtype),
            mask=channel_mask & valid_slot,
        )


def _materialize_pair_decode_hip() -> Path:
    """Materialize the paired BF16 decode HIP fragment into a content-addressed cache."""
    digest = hashlib.sha256(_PAIR_DECODE_HIP_SOURCE.encode("utf-8")).hexdigest()[:16]
    candidates = (
        Path.home() / ".cache" / "flaggems_vllm" / "tle_raw",
        Path(tempfile.gettempdir()) / "flaggems_vllm" / "tle_raw",
    )
    for cache_dir in candidates:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            hip_path = cache_dir / f"causal_conv_decode_pair_{digest}.hip"
            if not hip_path.exists():
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=cache_dir,
                    prefix=f".tmp_{digest}_",
                    suffix=".hip",
                    delete=False,
                ) as tmp_file:
                    tmp_file.write(_PAIR_DECODE_HIP_SOURCE)
                    tmp_path = Path(tmp_file.name)
                os.replace(tmp_path, hip_path)
            return hip_path
        except OSError:
            continue
    raise RuntimeError("Unable to materialize cached TLE raw fragment")


def _load_hcu_raw():
    """Return FlagTree HCU tle.raw module & dialect decorator if supported."""
    try:
        installed = Version(metadata.version("flagtree"))
        if Version(installed.public) < Version("0.7.1a1"):
            return None, None
        backend = import_module("triton._flagtree_backend")
        if backend.FLAGTREE_BACKEND != "hcu":
            return None, None
        extension = import_module("triton.experimental.tle")
        if not extension.is_tle_supported(("raw.call",)):
            return None, None
        hcu_runtime = import_module("triton.experimental.tle.raw.hcu.runtime")
        raw = import_module("triton.experimental.tle.language.raw")
        dialect = import_module("triton.experimental.tle.raw").dialect
        if not hasattr(hcu_runtime, "HCUJITFunction") or not callable(raw.call):
            return None, None
        return raw, dialect
    except (ImportError, AttributeError, metadata.PackageNotFoundError, InvalidVersion):
        return None, None


_TLE_RAW, _TLE_DIALECT = _load_hcu_raw()
if _TLE_RAW is not None:
    _HIP_FRAGMENT_PATH = _materialize_pair_decode_hip()

    @_TLE_DIALECT(
        name="cuda",
        file=_HIP_FRAGMENT_PATH,
        extern_func_name="CausalConvDecodePairRaw",
    )
    def _decode_pair_raw_fragment(*_args): ...

    @triton.jit
    def _causal_conv1d_update_decode_raw_kernel(
        input_ptr,
        weight_ptr,
        bias_ptr,
        state_ptr,
        cache_indices_ptr,
        output_ptr,
        num_channels,
        num_tokens,
        stride_input_req,
        stride_input_tok,
        stride_out_req,
        stride_out_tok,
        stride_state_slot,
        stride_state_hist,
        has_cache_indices: tl.constexpr,
        has_bias: tl.constexpr,
        apply_silu: tl.constexpr,
        pad_slot_id: tl.constexpr,
        null_block_id: tl.constexpr,
    ):
        """TLE raw wrapper invoking 32-bit paired BF16 HIP fragment."""
        flags: tl.constexpr = (
            (1 if has_cache_indices else 0)
            + (2 if has_bias else 0)
            + (4 if apply_silu else 0)
        )
        _TLE_RAW.call(
            _decode_pair_raw_fragment,
            [
                input_ptr,
                weight_ptr,
                bias_ptr if has_bias else weight_ptr,
                state_ptr,
                cache_indices_ptr if has_cache_indices else weight_ptr,
                output_ptr,
                num_channels,
                num_tokens,
                stride_input_req,
                stride_input_tok,
                stride_out_req,
                stride_out_tok,
                stride_state_slot,
                stride_state_hist,
                pad_slot_id,
                null_block_id,
                flags,
            ],
        )

else:
    _causal_conv1d_update_decode_raw_kernel = None


def _supports_paired_decode(
    inp: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    slots: torch.Tensor | None,
    pad_slot_id: int,
    null_block_id: int,
    num_tokens: int,
) -> bool:
    """Verify alignment, stride, and 32-bit int offset invariants for Raw paired BF16."""
    tensors = (
        (inp, out, state, weight) if bias is None else (inp, out, state, weight, bias)
    )
    max_input_elem = max(
        inp.shape[0] * inp.stride(0),
        inp.shape[2] * inp.stride(2),
        out.shape[0] * out.stride(0),
        out.shape[2] * out.stride(2),
        *state.stride(),
    )
    return (
        _causal_conv1d_update_decode_raw_kernel is not None
        and inp.shape[1] % 2 == 0
        and inp.stride(1) == 1
        and out.stride(1) == 1
        and state.stride(1) == 1
        and inp.stride(0) % 2 == 0
        and out.stride(0) % 2 == 0
        and (num_tokens == 1 or (inp.stride(2) % 2 == 0 and out.stride(2) % 2 == 0))
        and state.stride(0) % 2 == 0
        and state.stride(2) % 2 == 0
        and weight.stride() == (4, 1)
        and weight.data_ptr() % 8 == 0
        and (slots is None or slots.dtype == torch.int32)
        and -(1 << 31) <= pad_slot_id < (1 << 31)
        and -(1 << 31) <= null_block_id < (1 << 31)
        and max_input_elem < (1 << 31)
        and all(t.dtype == torch.bfloat16 and t.data_ptr() % 4 == 0 for t in tensors)
    )


def _validate_causal_conv1d_update_inputs(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation,
    conv_state_indices: torch.Tensor | None,
    num_accepted_tokens,
    query_start_loc: torch.Tensor | None,
    block_idx_last_scheduled_token,
    initial_state_idx,
) -> tuple[
    torch.Tensor,
    bool,
    bool,
    int,
    int,
    int,
    int,
    bool,
    tuple[int, int, int],
    tuple[int, int, int],
    torch.Tensor,
]:
    """Validate decode causal conv1d tensors and normalize 2D single-step inputs."""
    if any(
        meta is not None
        for meta in (
            num_accepted_tokens,
            block_idx_last_scheduled_token,
            initial_state_idx,
        )
    ):
        raise NotImplementedError(
            "Causal convolution speculative/APC rotation is unsupported"
        )
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported causal-conv activation: {activation}")
    if (
        weight.ndim != 2
        or conv_state.ndim != 3
        or weight.shape[0] != conv_state.shape[1]
    ):
        raise ValueError(
            "Causal convolution requires [D, width] weights and [slots, D, history] state"
        )
    num_channels, kernel_width = weight.shape
    if kernel_width < 2 or kernel_width > 8 or conv_state.shape[-1] < kernel_width - 1:
        raise NotImplementedError(
            "Causal convolution supports widths 2..8 and sufficient history"
        )
    if x.dtype not in SUPPORTED_DTYPES or conv_state.dtype not in SUPPORTED_DTYPES:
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
        ("state slots", conv_state_indices),
    ):
        if meta_tensor is not None and (
            meta_tensor.ndim != 1
            or meta_tensor.dtype not in (torch.int32, torch.int64)
            or not meta_tensor.is_contiguous()
        ):
            raise ValueError(
                f"Causal convolution {meta_name} must be a contiguous integer vector"
            )
    if any(
        tensor is not None and tensor.device != x.device
        for tensor in (weight, bias, conv_state, query_start_loc, conv_state_indices)
    ):
        raise ValueError("Causal convolution tensors must share input device")

    squeeze = x.ndim == 2 and query_start_loc is None
    inp = x.unsqueeze(-1) if squeeze else x
    is_varlen = query_start_loc is not None
    num_requests = query_start_loc.numel() - 1 if is_varlen else inp.shape[0]
    if conv_state_indices is not None and (
        conv_state_indices.ndim != 1 or conv_state_indices.numel() != num_requests
    ):
        raise ValueError("Causal convolution needs one state slot per request")

    out = torch.empty_like(inp)
    if is_varlen:
        if inp.ndim != 2 or inp.shape[1] != num_channels:
            raise ValueError("Varlen decode expects [total_tokens, D]")
        stride_input = (0, inp.stride(1), inp.stride(0))
        stride_out = (0, out.stride(1), out.stride(0))
        num_tokens = inp.shape[0]
    else:
        if inp.ndim != 3 or inp.shape[1] != num_channels:
            raise ValueError("Decode expects [B, D, tokens]")
        stride_input = inp.stride()
        stride_out = out.stride()
        num_tokens = inp.shape[2]

    apply_silu = activation is True or activation in ("silu", "swish")
    return (
        inp,
        squeeze,
        is_varlen,
        num_requests,
        num_channels,
        num_tokens,
        kernel_width,
        apply_silu,
        stride_input,
        stride_out,
        out,
    )


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | bool | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens=None,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int = -1,
    null_block_id: int = -1,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    validate_data: bool = False,
    pad_slot_id: int = -1,
) -> torch.Tensor:
    """Hygon DCU v0/v1/v2 causal depthwise 1D convolution for decode."""
    logger.debug("GEMS_HYGON CAUSAL_CONV1D_UPDATE")
    del max_query_len, validate_data
    (
        inp,
        squeeze,
        is_varlen,
        num_requests,
        num_channels,
        num_tokens,
        kernel_width,
        apply_silu,
        stride_input,
        stride_out,
        out,
    ) = _validate_causal_conv1d_update_inputs(
        x,
        conv_state,
        weight,
        bias,
        activation,
        conv_state_indices,
        num_accepted_tokens,
        query_start_loc,
        block_idx_last_scheduled_token,
        initial_state_idx,
    )
    if not (num_requests and num_channels):
        return out.squeeze(-1) if squeeze else out

    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    work_elems = num_requests * num_channels
    if (
        version in ("v0", "v1", "v2")
        and not is_varlen
        and 1 <= num_tokens <= 4
        and 2 <= kernel_width <= 4
        and work_elems >= 32768
    ):
        if (
            version in ("v1", "v2")
            and work_elems >= 65536
            and kernel_width == 4
            and _supports_paired_decode(
                inp,
                out,
                conv_state,
                weight,
                bias,
                conv_state_indices,
                pad_slot_id,
                null_block_id,
                num_tokens,
            )
        ):
            num_warps = 2
            config: dict[str, int] = {"num_warps": num_warps}
            # Paired raw HIP processes 2 channels per thread over 64-thread DCU warps.
            block_channels = 128 * num_warps
            grid = (num_requests, triton.cdiv(num_channels, block_channels))
            _causal_conv1d_update_decode_raw_kernel[grid](
                inp,
                weight,
                bias,
                conv_state,
                conv_state_indices,
                out,
                num_channels,
                num_tokens,
                stride_input[0],
                stride_input[2],
                stride_out[0],
                stride_out[2],
                conv_state.stride(0),
                conv_state.stride(2),
                conv_state_indices is not None,
                bias is not None,
                apply_silu,
                pad_slot_id,
                null_block_id,
                **config,
            )
            return out.squeeze(-1) if squeeze else out

        if num_tokens == 1 and conv_state.stride(2) == 1:
            block_channels = 128
            num_warps = 4
            grid = (num_requests, triton.cdiv(num_channels, block_channels))
            _causal_conv1d_update_clfalse_1step_kernel[grid](
                inp,
                weight,
                bias,
                conv_state,
                conv_state_indices,
                out,
                num_channels,
                kernel_width,
                stride_input[0],
                stride_input[1],
                stride_out[0],
                stride_out[1],
                *conv_state.stride(),
                *weight.stride(),
                conv_state_indices is not None,
                bias is not None,
                apply_silu,
                pad_slot_id,
                null_block_id,
                block_channels=block_channels,
                num_warps=num_warps,
            )
            return out.squeeze(-1) if squeeze else out

        if conv_state.stride(1) == 1 and num_tokens == 1:
            block_channels = 256
            num_warps = 4
        else:
            block_channels = 128
            num_warps = 4 if num_tokens == 1 else 2
        grid = (num_requests, triton.cdiv(num_channels, block_channels))
        _causal_conv1d_update_decode_kernel[grid](
            inp,
            weight,
            bias,
            conv_state,
            conv_state_indices,
            out,
            num_channels,
            num_tokens,
            kernel_width,
            *stride_input,
            *stride_out,
            *conv_state.stride(),
            *weight.stride(),
            conv_state_indices is not None,
            bias is not None,
            apply_silu,
            pad_slot_id,
            null_block_id,
            block_channels=block_channels,
            USE_TLE_BIAS=False,
            num_warps=num_warps,
        )
        return out.squeeze(-1) if squeeze else out

    block_channels = 32
    grid = (num_requests, triton.cdiv(num_channels, block_channels))
    _causal_conv1d_update_kernel[grid](
        inp,
        weight,
        bias,
        conv_state,
        query_start_loc,
        conv_state_indices,
        out,
        num_channels,
        num_tokens,
        kernel_width,
        *stride_input,
        *stride_out,
        *conv_state.stride(),
        *weight.stride(),
        is_varlen,
        conv_state_indices is not None,
        bias is not None,
        apply_silu,
        pad_slot_id,
        null_block_id,
        block_channels=block_channels,
        block_width=triton.next_power_of_2(kernel_width),
        num_warps=4,
    )
    return out.squeeze(-1) if squeeze else out
