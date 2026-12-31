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

"""Triton implementation of FlagGems' Q/K rotary embedding."""


import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import (
    is_double_die_enabled,
    is_stream_capturing,
)
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.runtime.backend._evas.utils.readonly_data import prepare_shared_readonly

from flaggems_vllm.runtime import torch_device_fn

from .._cast import cast_tensor

logger = logging.getLogger(__name__)


@triton.jit
def _rotary_body(
    q_ptr,
    k_ptr,
    oq_ptr,
    ok_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_stride_s,
    q_stride_h,
    q_stride_d,
    k_stride_s,
    k_stride_h,
    k_stride_d,
    oq_stride_s,
    oq_stride_h,
    oq_stride_d,
    ok_stride_s,
    ok_stride_h,
    ok_stride_d,
    pos_stride,
    cos_stride,
    sin_stride,
    seq_len,
    token,
    global_token,
    head,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    MAX_POSITIONS: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    HEADS_PER_PROG: tl.constexpr = 1,
    WRAP_POSITION: tl.constexpr = True,
):
    if HAS_POSITIONS:
        position = tl.load(pos_ptr + token * pos_stride)
    elif WRAP_POSITION:
        position = global_token % seq_len
    else:
        # One sequence per launch: token < seq_len, so the modulo is the
        # identity. Dropping it keeps the index affine, which is what lets
        # the launcher hand each die a local window instead of staging
        # every input across the die link.
        position = global_token
    tl.device_assert(position < MAX_POSITIONS, "position id out of bound")

    HALF_DIM: tl.constexpr = HEAD_DIM // 2
    HALF_BLOCK: tl.constexpr = BLOCK_DIM // 2
    h_col = tl.arange(0, HALF_BLOCK)
    h_valid = h_col < HALF_DIM
    cos = tl.load(cos_ptr + position * cos_stride + h_col, mask=h_valid, other=0.0).to(
        tl.float32
    )
    sin = tl.load(sin_ptr + position * sin_stride + h_col, mask=h_valid, other=0.0).to(
        tl.float32
    )

    head_start = head * HEADS_PER_PROG
    for hi in tl.static_range(HEADS_PER_PROG):
        cur_head = head_start + hi
        if ROTARY_INTERLEAVED:
            if HEAD_DIM == BLOCK_DIM:
                full_col = tl.arange(0, HEAD_DIM)
                if cur_head < NUM_Q_HEADS:
                    q_base = q_ptr + token * q_stride_s + cur_head * q_stride_h
                    oq_base = oq_ptr + token * oq_stride_s + cur_head * oq_stride_h
                    qv = tl.load(q_base + full_col * q_stride_d).to(tl.float32)
                    qe, qo = tl.split(tl.reshape(qv, (HALF_DIM, 2)))
                    q_rot = tl.reshape(
                        tl.join(qe * cos - qo * sin, qo * cos + qe * sin), (HEAD_DIM,)
                    )
                    tl.store(oq_base + full_col * oq_stride_d, q_rot)
                if cur_head < NUM_K_HEADS:
                    k_base = k_ptr + token * k_stride_s + cur_head * k_stride_h
                    ok_base = ok_ptr + token * ok_stride_s + cur_head * ok_stride_h
                    kv = tl.load(k_base + full_col * k_stride_d).to(tl.float32)
                    ke, ko = tl.split(tl.reshape(kv, (HALF_DIM, 2)))
                    k_rot = tl.reshape(
                        tl.join(ke * cos - ko * sin, ko * cos + ke * sin), (HEAD_DIM,)
                    )
                    tl.store(ok_base + full_col * ok_stride_d, k_rot)
            else:
                even_col = h_col * 2
                odd_col = even_col + 1
                if cur_head < NUM_Q_HEADS:
                    q_base = q_ptr + token * q_stride_s + cur_head * q_stride_h
                    oq_base = oq_ptr + token * oq_stride_s + cur_head * oq_stride_h
                    qe = tl.load(
                        q_base + even_col * q_stride_d, mask=h_valid, other=0.0
                    ).to(tl.float32)
                    qo = tl.load(
                        q_base + odd_col * q_stride_d, mask=h_valid, other=0.0
                    ).to(tl.float32)
                    tl.store(
                        oq_base + even_col * oq_stride_d,
                        qe * cos - qo * sin,
                        mask=h_valid,
                    )
                    tl.store(
                        oq_base + odd_col * oq_stride_d,
                        qo * cos + qe * sin,
                        mask=h_valid,
                    )
                if cur_head < NUM_K_HEADS:
                    k_base = k_ptr + token * k_stride_s + cur_head * k_stride_h
                    ok_base = ok_ptr + token * ok_stride_s + cur_head * ok_stride_h
                    ke = tl.load(
                        k_base + even_col * k_stride_d, mask=h_valid, other=0.0
                    ).to(tl.float32)
                    ko = tl.load(
                        k_base + odd_col * k_stride_d, mask=h_valid, other=0.0
                    ).to(tl.float32)
                    tl.store(
                        ok_base + even_col * ok_stride_d,
                        ke * cos - ko * sin,
                        mask=h_valid,
                    )
                    tl.store(
                        ok_base + odd_col * ok_stride_d,
                        ko * cos + ke * sin,
                        mask=h_valid,
                    )
        else:
            # Load both halves before storing to support inplace rotation safely.
            if cur_head < NUM_Q_HEADS:
                q_base = q_ptr + token * q_stride_s + cur_head * q_stride_h
                oq_base = oq_ptr + token * oq_stride_s + cur_head * oq_stride_h
                q0 = tl.load(q_base + h_col * q_stride_d, mask=h_valid, other=0.0).to(
                    tl.float32
                )
                q1 = tl.load(
                    q_base + (HALF_DIM + h_col) * q_stride_d, mask=h_valid, other=0.0
                ).to(tl.float32)
                tl.store(
                    oq_base + h_col * oq_stride_d, q0 * cos - q1 * sin, mask=h_valid
                )
                tl.store(
                    oq_base + (HALF_DIM + h_col) * oq_stride_d,
                    q1 * cos + q0 * sin,
                    mask=h_valid,
                )

            if cur_head < NUM_K_HEADS:
                k_base = k_ptr + token * k_stride_s + cur_head * k_stride_h
                ok_base = ok_ptr + token * ok_stride_s + cur_head * ok_stride_h
                k0 = tl.load(k_base + h_col * k_stride_d, mask=h_valid, other=0.0).to(
                    tl.float32
                )
                k1 = tl.load(
                    k_base + (HALF_DIM + h_col) * k_stride_d, mask=h_valid, other=0.0
                ).to(tl.float32)
                tl.store(
                    ok_base + h_col * ok_stride_d, k0 * cos - k1 * sin, mask=h_valid
                )
                tl.store(
                    ok_base + (HALF_DIM + h_col) * ok_stride_d,
                    k1 * cos + k0 * sin,
                    mask=h_valid,
                )


@libentry()
@triton.jit
def _apply_rotary_pos_emb_kernel(
    q,
    k,
    oq,
    ok,
    cos,
    sin,
    positions,
    seq_len,
    STRIDES: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    MAX_POSITIONS: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    HEADS_PER_PROG: tl.constexpr = 1,
    WRAP_POSITION: tl.constexpr = True,
):
    head = tl.program_id(0)
    token = tl.program_id(1)
    _rotary_body(
        q,
        k,
        oq,
        ok,
        cos,
        sin,
        positions,
        STRIDES[0],
        STRIDES[1],
        STRIDES[2],
        STRIDES[3],
        STRIDES[4],
        STRIDES[5],
        STRIDES[6],
        STRIDES[7],
        STRIDES[8],
        STRIDES[9],
        STRIDES[10],
        STRIDES[11],
        STRIDES[12],
        STRIDES[13],
        STRIDES[14],
        seq_len,
        token,
        token,
        head,
        NUM_Q_HEADS,
        NUM_K_HEADS,
        HEAD_DIM,
        BLOCK_DIM,
        MAX_POSITIONS,
        HAS_POSITIONS,
        ROTARY_INTERLEAVED,
        HEADS_PER_PROG,
        WRAP_POSITION,
    )


def _split_flat_tokens(x: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    # Flattening [1, S, H, D] preserves the batch split on die 0. A native
    # [S, H, D] split lets the launcher borrow both dies' token windows.
    if x.split_dim() == 0 and x.is_contiguous() and not flat.is_contiguous():
        return torch.ops.lpu.clone_with_split_dim(flat, split_dim=0)
    return flat


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids=None,
    rotary_interleaved=False,
    inplace=False,
):
    logger.debug("GEMS_EVAS APPLY_ROTARY_POS_EMB")
    assert q.shape[-1] == k.shape[-1], "q and k must have the same last dimension"
    assert (
        cos.shape[-1] == sin.shape[-1]
    ), "cos and sin must have the same last dimension"
    assert cos.shape[-1] * 2 == q.shape[-1], "cos/sin dim must be half of q/k dim"
    assert cos.stride(-1) == 1, "cos must be contiguous in the last dimension"
    assert sin.stride(-1) == 1, "sin must be contiguous in the last dimension"
    assert q.shape[:-2] == k.shape[:-2], "q and k must have the same token dimensions"

    alias_outputs = (q, k) if inplace else None
    cos = prepare_shared_readonly(cos, out=alias_outputs, name="cos")
    sin = prepare_shared_readonly(sin, out=alias_outputs, name="sin")

    if position_ids is None:
        assert q.ndim == 4, "q must have 4 dimensions if position_ids is not provided"
        seq_len = q.shape[-3]
    else:
        assert position_ids.shape == q.shape[:-2]
        seq_len = 0
        # EVAS index loads use i32. Convert the storage too, so an i64
        # position array is not read as alternating low/high 32-bit words.
        if position_ids.dtype == torch.int64:
            position_ids = cast_tensor(position_ids, torch.int32)

    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, *k.shape[-2:])
    # Allocate before resharding so empty_like preserves the caller's layout.
    oq = q_flat if inplace else torch.empty_like(q_flat)
    ok = k_flat if inplace else torch.empty_like(k_flat)

    max_heads = max(q.shape[-2], k.shape[-2])
    all_heads = max_heads >= 8 and q_flat.shape[0] >= 32
    if (
        all_heads
        and not inplace
        and not rotary_interleaved
        and position_ids is None
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and q.dtype == k.dtype == torch.bfloat16
        and is_double_die_enabled()
        and not is_stream_capturing(q.device)
    ):
        q_flat = _split_flat_tokens(q, q_flat)
        k_flat = _split_flat_tokens(k, k_flat)

    positions = position_ids.reshape(-1) if position_ids is not None else q_flat
    head_dim = q.shape[-1]
    strides = (
        *q_flat.stride(),
        *k_flat.stride(),
        *oq.stride(),
        *ok.stride(),
        positions.stride(0) if position_ids is not None else 0,
        cos.stride(0),
        sin.stride(0),
    )
    if q_flat.shape[0]:
        # One program covers every head, so the grid collapses to
        # (1, tokens): all programs become identical, and the auto
        # dual-die PID stride (cluster * 4 + evamind) can no longer
        # pin the k-bearing head block onto EVAMIND0.
        heads_per_prog = max_heads if all_heads else 1
        with torch_device_fn.device(q.device):
            _apply_rotary_pos_emb_kernel[
                (triton.cdiv(max_heads, heads_per_prog), q_flat.shape[0])
            ](
                q_flat,
                k_flat,
                oq,
                ok,
                cos,
                sin,
                positions,
                seq_len,
                STRIDES=strides,
                NUM_Q_HEADS=q.shape[-2],
                NUM_K_HEADS=k.shape[-2],
                HEAD_DIM=head_dim,
                BLOCK_DIM=max(triton.next_power_of_2(head_dim), 16),
                MAX_POSITIONS=cos.shape[0],
                HAS_POSITIONS=position_ids is not None,
                ROTARY_INTERLEAVED=rotary_interleaved,
                HEADS_PER_PROG=heads_per_prog,
                WRAP_POSITION=(q_flat.shape[0] != seq_len),
            )
    if inplace:
        # Flattening an incompatible token layout may require a temporary.
        if oq.data_ptr() != q.data_ptr():
            q.copy_(oq.reshape(q.shape))
        if ok.data_ptr() != k.data_ptr():
            k.copy_(ok.reshape(k.shape))
        return q, k
    return oq.reshape(q.shape), ok.reshape(k.shape)
