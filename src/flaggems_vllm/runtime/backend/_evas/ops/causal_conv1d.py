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

# SPDX-License-Identifier: Apache-2.0
"""Stateful depthwise causal convolution for regular continuous batching.

Based on FlagGems-vllm's generic implementation (be0001631b1c).
EVAS uses rank-1 gather and per-tap access for non-unit inner strides.
Dual die shards the channel axis and preserves the public tensor layouts.
"""


import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import is_double_die_enabled
from flag_gems.runtime.backend._evas.utils.entry import libentry

from .._cast import cast_tensor
from ..FLA.block_ptr import load_masked_block, make_masked_block_ptr, store_masked_block

logger = logging.getLogger(__name__)


@triton.jit
def _conv_body(
    req,
    tile,
    X,
    W,
    BIAS,
    STATE,
    CU,
    SLOTS,
    INITIAL,
    OUT,
    D: tl.constexpr,
    T,
    WIDTH: tl.constexpr,
    HISTORY: tl.constexpr,
    SX_REQ,
    SX_D,
    SX_T: tl.constexpr,
    SO_REQ,
    SO_D,
    SO_T: tl.constexpr,
    SS_REQ,
    SS_D,
    SS_T: tl.constexpr,
    SW_D: tl.constexpr,
    SW_T: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    PAD: tl.constexpr,
    NULL: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BW: tl.constexpr,
):
    channel = tile * BLOCK_D + tl.arange(0, BLOCK_D)
    j = tl.arange(0, BW)
    start = tl.load(CU + req) if VARLEN else 0
    end = tl.load(CU + req + 1) if VARLEN else T
    if start < end:
        slot = tl.load(SLOTS + req) if HAS_SLOTS else req
        valid = (slot >= 0) & (slot != PAD) & (slot != NULL)
        if valid:
            use_state = tl.load(INITIAL + req) if HAS_INITIAL else True
            st_base = STATE + slot * SS_REQ + channel[:, None] * SS_D
            if SS_T == 1:
                history = tl.load(
                    st_base + j[None, :] * SS_T,
                    (channel[:, None] < D)
                    & (j[None, :] < WIDTH - 1)
                    & valid
                    & use_state,
                    other=0,
                ).to(tl.float32)
            else:
                # Keep each strided tap as a column load: fc-opt cannot lower
                # rectangular copies with a non-unit innermost stride.
                history = tl.full((BLOCK_D, BW), 0, tl.float32)
                for tap in tl.static_range(WIDTH - 1):
                    column = tl.load(
                        st_base + tap * SS_T,
                        (channel[:, None] < D) & valid & use_state,
                        other=0,
                    ).to(tl.float32)
                    history = tl.where(j[None, :] == tap, column, history)
            # Apply the initial-state contract to values as well as the load mask.
            history = tl.where(use_state, history, 0.0)
            if SW_T == 1:
                weight = tl.load(
                    W + channel[:, None] * SW_D + j[None, :] * SW_T,
                    (channel[:, None] < D) & (j[None, :] < WIDTH),
                    other=0,
                ).to(tl.float32)
            else:
                weight = tl.full((BLOCK_D, BW), 0, tl.float32)
                for tap in tl.static_range(WIDTH):
                    column = tl.load(
                        W + channel[:, None] * SW_D + tap * SW_T,
                        channel[:, None] < D,
                        other=0,
                    ).to(tl.float32)
                    weight = tl.where(j[None, :] == tap, column, weight)
            if HAS_BIAS:
                bias_val = tl.load(BIAS + channel, channel < D, other=0).to(tl.float32)
            for token in range(start, end):
                value = tl.load(
                    X + req * SX_REQ + channel * SX_D + token * SX_T,
                    channel < D,
                    other=0,
                )
                value = value.to(STATE.dtype.element_ty).to(tl.float32)
                window = tl.where(j[None, :] == WIDTH - 1, value[:, None], history)
                result = tl.sum(window * weight, 1)
                if HAS_BIAS:
                    result += bias_val
                if SILU:
                    result = result / (1.0 + tl.exp(-result))
                result = result.to(STATE.dtype.element_ty)
                tl.store(
                    OUT + req * SO_REQ + channel * SO_D + token * SO_T,
                    tl.where(valid, result, 0),
                    channel < D,
                )
                # EVAS supports rank-1 gather. Add the row base so each channel
                # rotates only its own window, then restore the logical tile shape.
                flat = tl.arange(0, BLOCK_D * BW)
                nxt = (flat // BW) * BW + (flat + 1) % BW
                history = tl.reshape(
                    tl.gather(tl.reshape(window, (BLOCK_D * BW,)), nxt, 0),
                    (BLOCK_D, BW),
                )
            if SS_T == 1:
                tl.store(
                    st_base + j[None, :] * SS_T,
                    history,
                    (channel[:, None] < D) & (j[None, :] < WIDTH - 1) & valid,
                )
            else:
                for tap in tl.static_range(WIDTH - 1):
                    index = tl.arange(0, BLOCK_D) * BW + tap
                    column = tl.gather(tl.reshape(history, (BLOCK_D * BW,)), index, 0)
                    column = column[:, None]
                    tl.store(
                        st_base + tap * SS_T, column, (channel[:, None] < D) & valid
                    )
        else:
            # Invalid cache slots are padding: never form a state access.
            for token in range(start, end):
                tl.store(
                    OUT + req * SO_REQ + channel * SO_D + token * SO_T,
                    0,
                    channel < D,
                )


@libentry()
@triton.jit(
    do_not_specialize=["T", "SX_REQ", "SX_D", "SO_REQ", "SO_D", "SS_REQ", "SS_D"]
)
def _conv_kernel(
    X,
    W,
    BIAS,
    STATE,
    CU,
    SLOTS,
    INITIAL,
    OUT,
    D: tl.constexpr,
    T,
    WIDTH: tl.constexpr,
    HISTORY: tl.constexpr,
    SX_REQ,
    SX_D,
    SX_T: tl.constexpr,
    SO_REQ,
    SO_D,
    SO_T: tl.constexpr,
    SS_REQ,
    SS_D,
    SS_T: tl.constexpr,
    SW_D: tl.constexpr,
    SW_T: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    PAD: tl.constexpr,
    NULL: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BW: tl.constexpr,
):
    _conv_body(
        tl.program_id(0),
        tl.program_id(1),
        X,
        W,
        BIAS,
        STATE,
        CU,
        SLOTS,
        INITIAL,
        OUT,
        D,
        T,
        WIDTH,
        HISTORY,
        SX_REQ,
        SX_D,
        SX_T,
        SO_REQ,
        SO_D,
        SO_T,
        SS_REQ,
        SS_D,
        SS_T,
        SW_D,
        SW_T,
        VARLEN,
        HAS_SLOTS,
        HAS_INITIAL,
        HAS_BIAS,
        SILU,
        PAD,
        NULL,
        BLOCK_D,
        BW,
    )


@libentry()
@triton.jit(do_not_specialize=["SX_D", "SO_D", "SS_REQ", "SS_D"])
def _conv_prefill_tiled_kernel(
    X,
    W,
    BIAS,
    STATE,
    CU,
    SLOTS,
    INITIAL,
    OUT,
    D: tl.constexpr,
    SX_D,
    SO_D,
    SS_REQ,
    SS_D,
    SS_T: tl.constexpr,
    SW_D: tl.constexpr,
    SW_T: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    PAD: tl.constexpr,
    NULL: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(0)
    tile = tl.program_id(1)
    ch0 = tile * BLOCK_D
    ch = ch0 + tl.arange(0, BLOCK_D)
    ch_mask = ch < D
    start = tl.load(CU + req).to(tl.int32)
    end = tl.load(CU + req + 1).to(tl.int32)
    length = end - start
    if length > 0:
        slot = tl.load(SLOTS + req).to(tl.int32) if HAS_SLOTS else req
        # Multiply i32 predicates rather than combining with `&` before `if`
        # to avoid evcc -Werror,-Wbitwise-conditional-parentheses.
        valid_i = (
            (slot >= 0).to(tl.int32)
            * (slot != PAD).to(tl.int32)
            * (slot != NULL).to(tl.int32)
        )
        if valid_i != 0:
            use_state = tl.load(INITIAL + req) if HAS_INITIAL else True
            st_slot_base = STATE + slot.to(tl.int64) * SS_REQ
            st_ptrs = st_slot_base + ch * SS_D
            h0 = tl.where(
                use_state,
                tl.load(st_ptrs + 0 * SS_T, mask=ch_mask & use_state, other=0).to(
                    tl.float32
                ),
                0.0,
            )
            h1 = tl.where(
                use_state,
                tl.load(st_ptrs + 1 * SS_T, mask=ch_mask & use_state, other=0).to(
                    tl.float32
                ),
                0.0,
            )
            h2 = tl.where(
                use_state,
                tl.load(st_ptrs + 2 * SS_T, mask=ch_mask & use_state, other=0).to(
                    tl.float32
                ),
                0.0,
            )
            w0 = tl.load(W + ch * SW_D + 0 * SW_T, mask=ch_mask, other=0).to(tl.float32)
            w1 = tl.load(W + ch * SW_D + 1 * SW_T, mask=ch_mask, other=0).to(tl.float32)
            w2 = tl.load(W + ch * SW_D + 2 * SW_T, mask=ch_mask, other=0).to(tl.float32)
            w3 = tl.load(W + ch * SW_D + 3 * SW_T, mask=ch_mask, other=0).to(tl.float32)
            if HAS_BIAS:
                bias_val = tl.load(BIAS + ch, mask=ch_mask, other=0).to(tl.float32)

            x_seq_base = X + start
            o_seq_base = OUT + start

            # Prologue: first 3 tokens consume initial history (h0, h1, h2) so
            # every subsequent tiled block_ptr offset (tile_off - 3) is >= 0.
            x_t0 = (
                tl.load(x_seq_base + ch * SX_D, mask=ch_mask, other=0)
                .to(STATE.dtype.element_ty)
                .to(tl.float32)
            )
            r0 = h0 * w0 + h1 * w1 + h2 * w2 + x_t0 * w3
            if HAS_BIAS:
                r0 += bias_val
            if SILU:
                r0 = r0 / (1.0 + tl.exp(-r0))
            tl.store(
                o_seq_base + ch * SO_D,
                r0.to(STATE.dtype.element_ty).to(OUT.dtype.element_ty),
                mask=ch_mask,
            )
            if length > 1:
                x_t1 = (
                    tl.load(x_seq_base + ch * SX_D + 1, mask=ch_mask, other=0)
                    .to(STATE.dtype.element_ty)
                    .to(tl.float32)
                )
                r1 = h1 * w0 + h2 * w1 + x_t0 * w2 + x_t1 * w3
                if HAS_BIAS:
                    r1 += bias_val
                if SILU:
                    r1 = r1 / (1.0 + tl.exp(-r1))
                tl.store(
                    o_seq_base + ch * SO_D + 1,
                    r1.to(STATE.dtype.element_ty).to(OUT.dtype.element_ty),
                    mask=ch_mask,
                )
                if length > 2:
                    x_t2 = (
                        tl.load(x_seq_base + ch * SX_D + 2, mask=ch_mask, other=0)
                        .to(STATE.dtype.element_ty)
                        .to(tl.float32)
                    )
                    r2 = h2 * w0 + x_t0 * w1 + x_t1 * w2 + x_t2 * w3
                    if HAS_BIAS:
                        r2 += bias_val
                    if SILU:
                        r2 = r2 / (1.0 + tl.exp(-r2))
                    tl.store(
                        o_seq_base + ch * SO_D + 2,
                        r2.to(STATE.dtype.element_ty).to(OUT.dtype.element_ty),
                        mask=ch_mask,
                    )

            for tile_off in range(3, length, BLOCK_T):
                p_x0 = make_masked_block_ptr(
                    base=x_seq_base,
                    shape=(D, length),
                    strides=(SX_D, 1),
                    offsets=(ch0, tile_off),
                    block_shape=(BLOCK_D, BLOCK_T),
                    order=(1, 0),
                )
                p_xm1 = make_masked_block_ptr(
                    base=x_seq_base,
                    shape=(D, length),
                    strides=(SX_D, 1),
                    offsets=(ch0, tile_off - 1),
                    block_shape=(BLOCK_D, BLOCK_T),
                    order=(1, 0),
                )
                p_xm2 = make_masked_block_ptr(
                    base=x_seq_base,
                    shape=(D, length),
                    strides=(SX_D, 1),
                    offsets=(ch0, tile_off - 2),
                    block_shape=(BLOCK_D, BLOCK_T),
                    order=(1, 0),
                )
                p_xm3 = make_masked_block_ptr(
                    base=x_seq_base,
                    shape=(D, length),
                    strides=(SX_D, 1),
                    offsets=(ch0, tile_off - 3),
                    block_shape=(BLOCK_D, BLOCK_T),
                    order=(1, 0),
                )
                x0 = (
                    load_masked_block(
                        p_x0, boundary_check=(0, 1), padding_option="zero"
                    )
                    .to(STATE.dtype.element_ty)
                    .to(tl.float32)
                )
                xm1 = (
                    load_masked_block(
                        p_xm1, boundary_check=(0, 1), padding_option="zero"
                    )
                    .to(STATE.dtype.element_ty)
                    .to(tl.float32)
                )
                xm2 = (
                    load_masked_block(
                        p_xm2, boundary_check=(0, 1), padding_option="zero"
                    )
                    .to(STATE.dtype.element_ty)
                    .to(tl.float32)
                )
                xm3 = (
                    load_masked_block(
                        p_xm3, boundary_check=(0, 1), padding_option="zero"
                    )
                    .to(STATE.dtype.element_ty)
                    .to(tl.float32)
                )
                res = (
                    xm3 * w0[:, None]
                    + xm2 * w1[:, None]
                    + xm1 * w2[:, None]
                    + x0 * w3[:, None]
                )
                if HAS_BIAS:
                    res += bias_val[:, None]
                if SILU:
                    res = res / (1.0 + tl.exp(-res))
                res_out = res.to(STATE.dtype.element_ty).to(OUT.dtype.element_ty)
                p_out = make_masked_block_ptr(
                    base=o_seq_base,
                    shape=(D, length),
                    strides=(SO_D, 1),
                    offsets=(ch0, tile_off),
                    block_shape=(BLOCK_D, BLOCK_T),
                    order=(1, 0),
                )
                store_masked_block(p_out, res_out, boundary_check=(0, 1))

            for tap in tl.static_range(3):
                pos = length - 3 + tap
                if pos >= 0:
                    val = tl.load(
                        x_seq_base + ch * SX_D + pos,
                        mask=ch_mask,
                        other=0,
                    ).to(STATE.dtype.element_ty)
                elif pos == -1:
                    val = h2.to(STATE.dtype.element_ty)
                else:
                    val = h1.to(STATE.dtype.element_ty)
                tl.store(st_ptrs + tap * SS_T, val, mask=ch_mask)
        else:
            o_seq_base = OUT + start
            zeros = tl.zeros((BLOCK_D, BLOCK_T), dtype=OUT.dtype.element_ty)
            for tile_off in range(0, length, BLOCK_T):
                p_out = make_masked_block_ptr(
                    base=o_seq_base,
                    shape=(D, length),
                    strides=(SO_D, 1),
                    offsets=(ch0, tile_off),
                    block_shape=(BLOCK_D, BLOCK_T),
                    order=(1, 0),
                )
                store_masked_block(p_out, zeros, boundary_check=(0, 1))


def _layout_strides(tensor, mode, varlen):
    if mode == "prefill":
        return (0, tensor.stride(0), tensor.stride(1))
    if varlen:
        return (0, tensor.stride(1), tensor.stride(0))
    return tensor.stride()


def _launch(
    x, weight, bias, state, starts, slots, initial, activation, pad, null, mode
):
    if activation not in (True, False, None, "silu", "swish"):
        raise ValueError(f"Unsupported causal-conv activation: {activation}")
    if weight.ndim != 2 or state.ndim != 3 or weight.shape[0] != state.shape[1]:
        raise ValueError(
            "Causal convolution requires [D,width] weights and [slots,D,history] state"
        )
    dim, width = weight.shape
    if width < 2 or width > 8 or state.shape[-1] < width - 1:
        raise NotImplementedError(
            "Causal convolution supports widths 2..8 and sufficient history"
        )
    if x.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ) or state.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise NotImplementedError("Causal convolution supports fp32/fp16/bf16")
    if bias is not None and bias.shape != (dim,):
        raise ValueError("Causal convolution bias shape mismatch")
    if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16) or (
        bias is not None
        and bias.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        raise NotImplementedError(
            "Causal convolution weights/bias support fp32/fp16/bf16"
        )
    if bias is not None and not bias.is_contiguous():
        raise ValueError("Causal convolution bias must be contiguous")
    for name, metadata in (("query starts", starts), ("state slots", slots)):
        if metadata is not None and (
            metadata.ndim != 1
            or metadata.dtype not in (torch.int32, torch.int64)
            or not metadata.is_contiguous()
        ):
            raise ValueError(
                f"Causal convolution {name} must be a contiguous integer vector"
            )
    if initial is not None and (
        initial.dtype != torch.bool or not initial.is_contiguous()
    ):
        raise ValueError(
            "Causal convolution initial-state mask must be contiguous bool"
        )
    if any(
        t is not None and t.device != x.device
        for t in (weight, bias, state, starts, slots, initial)
    ):
        raise ValueError("Causal convolution tensors must share input device")
    varlen = starts is not None
    requests = starts.numel() - 1 if varlen else x.shape[0]
    if slots is not None and (slots.ndim != 1 or slots.numel() != requests):
        raise ValueError("Causal convolution needs one state slot per request")
    if initial is not None and initial.shape != (requests,):
        raise ValueError("Causal convolution initial-state mask shape mismatch")
    if mode == "prefill":
        if x.ndim != 2 or x.shape[0] != dim or not varlen:
            raise ValueError("Prefill expects [D,total_tokens] and query_start_loc")
        tokens = x.shape[1]
    elif varlen:
        if x.ndim != 2 or x.shape[1] != dim:
            raise ValueError("Varlen decode expects [total_tokens,D]")
        tokens = x.shape[0]
    else:
        if x.ndim != 3 or x.shape[1] != dim:
            raise ValueError("Decode expects [B,D,tokens]")
        tokens = x.shape[2]
    if slots is not None and slots.dtype == torch.int64:
        slots = cast_tensor(slots, torch.int32)
    if is_double_die_enabled():
        axis = 0 if mode == "prefill" else 1
        out = torch.ops.lpu.empty_with_format(
            list(x.shape), dtype=x.dtype, device=x.device, split_dim=axis
        )
    else:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    sx = _layout_strides(x, mode, varlen)
    so = _layout_strides(out, mode, varlen)
    use_silu = activation is True or activation in ("silu", "swish")
    if requests and dim and x.numel():
        use_tiled_prefill = (
            mode == "prefill"
            and varlen
            and width == 4
            and sx[2] == 1
            and so[2] == 1
            and (dim - 1) * sx[1] + tokens < (1 << 31)
            and (dim - 1) * so[1] + tokens < (1 << 31)
            and state.stride(1) * dim < (1 << 31)
        )
        if use_tiled_prefill:
            _conv_prefill_tiled_kernel[(requests, triton.cdiv(dim, 32))](
                x,
                weight,
                bias,
                state,
                starts,
                slots,
                initial,
                out,
                dim,
                sx[1],
                so[1],
                state.stride(0),
                state.stride(1),
                state.stride(2),
                weight.stride(0),
                weight.stride(1),
                slots is not None,
                initial is not None,
                bias is not None,
                use_silu,
                pad,
                null,
                BLOCK_D=32,
                BLOCK_T=128,
                num_warps=1,
                num_stages=1,
            )
            return out
        _conv_kernel[(requests, triton.cdiv(dim, 32))](
            x,
            weight,
            bias,
            state,
            starts,
            slots,
            initial,
            out,
            dim,
            tokens,
            width,
            state.shape[-1],
            *sx,
            *so,
            *state.stride(),
            *weight.stride(),
            varlen,
            slots is not None,
            initial is not None,
            bias is not None,
            use_silu,
            pad,
            null,
            BLOCK_D=32,
            BW=triton.next_power_of_2(width),
            num_warps=1,
            num_stages=1,
        )
    return out


def causal_conv1d_fn(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    cache_indices=None,
    has_initial_state=None,
    activation="silu",
    pad_slot_id=-1,
    null_block_id=-1,
    block_idx_first_scheduled_token=None,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    num_computed_tokens=None,
    block_size_to_align=0,
    metadata=None,
    validate_data=False,
):
    logger.debug("GEMS_EVAS CAUSAL_CONV1D_FN")
    if any(
        v is not None
        for v in (
            block_idx_first_scheduled_token,
            block_idx_last_scheduled_token,
            initial_state_idx,
            num_computed_tokens,
        )
    ):
        raise NotImplementedError("Causal convolution APC metadata is unsupported")
    return _launch(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation,
        pad_slot_id,
        null_block_id,
        "prefill",
    )


def causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    conv_state_indices=None,
    num_accepted_tokens=None,
    query_start_loc=None,
    max_query_len=-1,
    null_block_id=-1,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    validate_data=False,
):
    logger.debug("GEMS_EVAS CAUSAL_CONV1D_UPDATE")
    if any(
        v is not None
        for v in (
            num_accepted_tokens,
            block_idx_last_scheduled_token,
            initial_state_idx,
        )
    ):
        raise NotImplementedError(
            "Causal convolution speculative/APC rotation is unsupported"
        )
    squeeze = x.ndim == 2 and query_start_loc is None
    inp = x.unsqueeze(-1) if squeeze else x
    out = _launch(
        inp,
        weight,
        bias,
        conv_state,
        query_start_loc,
        conv_state_indices,
        None,
        activation,
        -1,
        null_block_id,
        "decode",
    )
    return out.squeeze(-1) if squeeze else out
