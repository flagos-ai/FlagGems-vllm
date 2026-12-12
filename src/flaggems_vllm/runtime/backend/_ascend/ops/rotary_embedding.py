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

"""Ascend fast paths for ``apply_rotary_pos_emb``.

``_tensorview`` (TLE) handles explicit positions and the non-interleaved
layout.  ``_pair_split`` covers contiguous q/k with interleaved layout,
``position_ids=None`` or on builds without TLE.  Non-contiguous inputs and
anything else stay on the generic implementation.
"""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.rotary_embedding import apply_rotary_pos_emb as _generic
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend.tensorview import (
    HAS_TENSORVIEW,
    MIN_TILE_ROWS,
    tensorview_call,
    tile_rows_for_ub,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

if HAS_TENSORVIEW:
    import triton.experimental.tle as tle
    from triton.experimental.tle import tile_load, tile_store

    @triton.jit
    def _rotary_tv_kernel(
        q_out,
        k_out,
        q,
        k,
        cos,
        sin,
        positions,
        tokens,
        cos_stride,
        sin_stride,
        NUM_Q: tl.constexpr,
        NUM_K: tl.constexpr,
        Q_PAD: tl.constexpr,
        K_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        MAX_POS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        tile = tl.program_id(0)
        half: tl.constexpr = HEAD_DIM // 2
        rows = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        live = rows < tokens
        pos = tl.load(positions + rows, mask=live, other=0)
        # No tl.device_assert here, and no debug=True at the launch below: on
        # CANN 9.1.0 + triton 3.5.1 one raises device error 507035 even for a
        # tautological condition. `safe_pos` clamps out-of-range ids anyway.
        columns = tl.arange(0, half)[None, :]
        safe_pos = tl.minimum(tl.maximum(pos, 0), MAX_POS - 1)
        c = tl.load(
            cos + safe_pos[:, None] * cos_stride + columns,
            mask=live[:, None],
            other=0,
        ).to(tl.float32)[:, None, :]
        s = tl.load(
            sin + safe_pos[:, None] * sin_stride + columns,
            mask=live[:, None],
            other=0,
        ).to(tl.float32)[:, None, :]

        q_view = tle.make_partition_view(
            q,
            shape=[tokens, NUM_Q, HEAD_DIM],
            strides=[NUM_Q * HEAD_DIM, HEAD_DIM, 1],
            tile=[BLOCK_T, Q_PAD, half],
        )
        qo_view = tle.make_partition_view(
            q_out,
            shape=[tokens, NUM_Q, HEAD_DIM],
            strides=[NUM_Q * HEAD_DIM, HEAD_DIM, 1],
            tile=[BLOCK_T, Q_PAD, half],
        )
        q1 = tile_load(
            q_view, index=(tile, 0, 0), dst_space=tle.language.dsa.ascend.UB
        ).to(tl.float32)
        q2 = tile_load(
            q_view, index=(tile, 0, 1), dst_space=tle.language.dsa.ascend.UB
        ).to(tl.float32)
        tile_store(
            qo_view,
            value=(q1 * c - q2 * s).to(q_out.dtype.element_ty),
            index=(tile, 0, 0),
            src_space=tle.language.dsa.ascend.UB,
        )
        tile_store(
            qo_view,
            value=(q2 * c + q1 * s).to(q_out.dtype.element_ty),
            index=(tile, 0, 1),
            src_space=tle.language.dsa.ascend.UB,
        )

        k_view = tle.make_partition_view(
            k,
            shape=[tokens, NUM_K, HEAD_DIM],
            strides=[NUM_K * HEAD_DIM, HEAD_DIM, 1],
            tile=[BLOCK_T, K_PAD, half],
        )
        ko_view = tle.make_partition_view(
            k_out,
            shape=[tokens, NUM_K, HEAD_DIM],
            strides=[NUM_K * HEAD_DIM, HEAD_DIM, 1],
            tile=[BLOCK_T, K_PAD, half],
        )
        k1 = tile_load(
            k_view, index=(tile, 0, 0), dst_space=tle.language.dsa.ascend.UB
        ).to(tl.float32)
        k2 = tile_load(
            k_view, index=(tile, 0, 1), dst_space=tle.language.dsa.ascend.UB
        ).to(tl.float32)
        tile_store(
            ko_view,
            value=(k1 * c - k2 * s).to(k_out.dtype.element_ty),
            index=(tile, 0, 0),
            src_space=tle.language.dsa.ascend.UB,
        )
        tile_store(
            ko_view,
            value=(k2 * c + k1 * s).to(k_out.dtype.element_ty),
            index=(tile, 0, 1),
            src_space=tle.language.dsa.ascend.UB,
        )

    def _tensorview(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
        q_shape, k_shape = q.shape, k.shape
        q = q.view(-1, q.shape[-2], q.shape[-1])
        k = k.view(-1, k.shape[-2], k.shape[-1])
        tokens, num_q, head_dim = q.shape
        num_k = k.shape[1]
        q_pad = triton.next_power_of_2(num_q)
        k_pad = triton.next_power_of_2(num_k)
        block_t = tile_rows_for_ub(max(q_pad, k_pad) * (head_dim // 2) * 4, 4, 16)
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(k)
        with torch_device_fn.device(q.device):
            _rotary_tv_kernel[(triton.cdiv(tokens, block_t),)](
                q_out,
                k_out,
                q,
                k,
                cos,
                sin,
                position_ids.view(-1),
                tokens,
                cos.stride(0),
                sin.stride(0),
                NUM_Q=num_q,
                NUM_K=num_k,
                Q_PAD=q_pad,
                K_PAD=k_pad,
                HEAD_DIM=head_dim,
                MAX_POS=cos.shape[0],
                BLOCK_T=block_t,
            )
        return q_out.view(q_shape), k_out.view(k_shape)


# Ascend UB is 192 KiB per core; ~6 live fp32 tiles of 2K elements fit safely
_MAX_BLOCK_T = 128
_MAX_TILE_ELEMS = 2048
# q and k live in the same kernel, so the budget per tile is split between them
_MAX_TILE_ELEMS_QK = 512


@libentry()
@triton.jit
def apply_rotary_pos_emb_ascend_kernel(
    out_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    n_tokens,
    x_sT,
    x_sH,
    x_sD,
    o_sT,
    o_sH,
    o_sD,
    p_s,
    cos_sS,
    sin_sS,
    seq_len,
    max_pos,
    grid_x,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HEAD_GROUP: tl.constexpr,
    k_ptr,
    ko_ptr,
    k_sT,
    k_sH,
    k_sD,
    ko_sT,
    ko_sH,
    ko_sD,
    K_HEADS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    n_t_blocks = tl.cdiv(n_tokens, BLOCK_T)

    otype = out_ptr.dtype.element_ty
    offs_k = tl.arange(0, HALF_PAD)
    mask_k = offs_k < HALF
    h0 = pid_h * HEAD_GROUP  # constant across the grid-stride loop

    # grid-stride loop: BLOCK_T is capped by the UB budget, so very long
    # sequences simply wrap through this loop instead of overflowing the
    # 65535-block dispatch limit with oversized tiles.
    for tile in range(pid_t, n_t_blocks, grid_x):
        offs_t = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < n_tokens
        mask = mask_t[:, None] & mask_k[None, :]

        # generic uses pos_id = s_id % seq_len when position_ids is absent
        if pos_ptr is None:
            pos = offs_t % seq_len
        else:
            pos = tl.load(pos_ptr + offs_t * p_s, mask=mask_t, other=0)

        # No tl.device_assert (same as the TensorView kernel above): on
        # CANN 9.1.0 + triton 3.5.1 it raises device error 507035 even for a
        # tautological condition. The clamp keeps out-of-range ids from
        # reading invalid GM addresses.
        pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)

        # cos/sin are loaded once per tile and reused by every head in the
        # group.
        c = tl.load(
            cos_ptr + pos[:, None] * cos_sS + offs_k[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        s = tl.load(
            sin_ptr + pos[:, None] * sin_sS + offs_k[None, :], mask=mask, other=0.0
        ).to(tl.float32)

        if INTERLEAVED:
            for i in tl.static_range(HEAD_GROUP):
                h = h0 + i
                xb = x_ptr + offs_t[:, None] * x_sT + h * x_sH
                ob = out_ptr + offs_t[:, None] * o_sT + h * o_sH
                a = tl.load(xb + (2 * offs_k)[None, :] * x_sD, mask=mask, other=0.0).to(
                    tl.float32
                )
                b = tl.load(
                    xb + (2 * offs_k + 1)[None, :] * x_sD, mask=mask, other=0.0
                ).to(tl.float32)
                ya = a * c - b * s
                yb = a * s + b * c
                tl.store(ob + (2 * offs_k)[None, :] * o_sD, ya.to(otype), mask=mask)
                tl.store(ob + (2 * offs_k + 1)[None, :] * o_sD, yb.to(otype), mask=mask)
        else:
            # generic negates sin on the first half; folded into y0 = a*c - b*s
            for i in tl.static_range(HEAD_GROUP):
                h = h0 + i
                xb = x_ptr + offs_t[:, None] * x_sT + h * x_sH
                ob = out_ptr + offs_t[:, None] * o_sT + h * o_sH
                a = tl.load(xb + offs_k[None, :] * x_sD, mask=mask, other=0.0).to(
                    tl.float32
                )
                b = tl.load(
                    xb + (HALF + offs_k)[None, :] * x_sD, mask=mask, other=0.0
                ).to(tl.float32)
                y0 = a * c - b * s
                y1 = b * c + a * s
                tl.store(ob + offs_k[None, :] * o_sD, y0.to(otype), mask=mask)
                tl.store(ob + (HALF + offs_k)[None, :] * o_sD, y1.to(otype), mask=mask)

        # k has few heads; the first head group also handles it, so one launch
        # covers both tensors (the generic op does the same).
        if K_HEADS > 0 and pid_h == 0:
            if INTERLEAVED:
                lo = (2 * offs_k)[None, :]
                hi = (2 * offs_k + 1)[None, :]
            else:
                lo = offs_k[None, :]
                hi = (HALF + offs_k)[None, :]
            for i in tl.static_range(K_HEADS):
                kb = k_ptr + offs_t[:, None] * k_sT + i * k_sH
                kob = ko_ptr + offs_t[:, None] * ko_sT + i * ko_sH
                ka = tl.load(kb + lo * k_sD, mask=mask, other=0.0).to(tl.float32)
                kbv = tl.load(kb + hi * k_sD, mask=mask, other=0.0).to(tl.float32)
                tl.store(kob + lo * ko_sD, (ka * c - kbv * s).to(otype), mask=mask)
                tl.store(kob + hi * ko_sD, (ka * s + kbv * c).to(otype), mask=mask)


def _pick_block_t(n_tokens: int, half_pad: int, budget: int = _MAX_TILE_ELEMS) -> int:
    """Largest BLOCK_T that keeps one fp32 tile inside the UB budget."""
    cap = triton.next_power_of_2(max(1, budget // max(1, half_pad)))
    bt = max(8, triton.next_power_of_2(max(1, n_tokens)))
    bt = min(bt, _MAX_BLOCK_T, cap)
    # BLOCK_T == 1 miscompiles (interleaved branch returns NaN), so enforce
    # this unconditionally: at head_dim=1024 the cap is 1 and a cap-guarded
    # floor would never fire. 2 rows x 512 fp32 = 4 KiB, still within UB.
    bt = max(2, bt)
    # n_tokens beyond the 65535-block dispatch limit is handled by the
    # grid-stride loop in the kernel, not by widening BLOCK_T (which would
    # overflow the UB budget at long-sequence prefill sizes).
    return int(bt)


def _half_pad(head_dim: int) -> int:
    return max(triton.next_power_of_2(head_dim // 2), 16)


def _pick_head_group(n_tokens: int, n_heads: int, block_t: int) -> int:
    """Heads per program: keep enough programs in flight, then group."""
    if n_heads <= 1:
        return 1
    n_t_blocks = triton.cdiv(n_tokens, block_t)
    hg = min(8, n_heads)
    floor = 8 if n_t_blocks == 1 else 16
    while hg > 1 and (n_heads % hg or n_t_blocks * (n_heads // hg) < floor):
        hg //= 2
    return hg


def _launch(
    out,
    x,
    cos,
    sin,
    position_ids,
    n_tokens,
    head_dim,
    interleaved,
    block_t,
    seq_len,
    k,
    ko,
    k_heads,
):
    half = head_dim // 2
    half_pad = _half_pad(head_dim)
    n_heads = x.shape[1]
    # grouping heads over the strided (2k, 2k+1) gathers is not profitable and
    # can crash bishengir, so interleaved stays one head per program
    head_group = 1 if interleaved else _pick_head_group(n_tokens, n_heads, block_t)
    grid_x = triton.cdiv(n_tokens, block_t)
    grid = (grid_x, n_heads // head_group)
    with torch_device_fn.device(x.device):
        apply_rotary_pos_emb_ascend_kernel[grid](
            out,
            x,
            cos,
            sin,
            position_ids,
            n_tokens,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            position_ids.stride(0) if position_ids is not None else 0,
            cos.stride(0),
            sin.stride(0),
            seq_len,
            cos.shape[0],
            grid_x,
            HEAD_DIM=head_dim,
            HALF=half,
            HALF_PAD=half_pad,
            INTERLEAVED=interleaved,
            BLOCK_T=block_t,
            HEAD_GROUP=head_group,
            k_ptr=k,
            ko_ptr=ko,
            k_sT=k.stride(0),
            k_sH=k.stride(1),
            k_sD=k.stride(2),
            ko_sT=ko.stride(0),
            ko_sH=ko.stride(1),
            ko_sD=ko.stride(2),
            K_HEADS=k_heads,
        )


def _pair_eligible(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
    """Shapes covered here; everything else stays on the generic op."""
    if inplace or q.numel() == 0 or k.numel() == 0:
        return False
    if q.ndim < 3 or k.ndim != q.ndim:
        return False
    if q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        return False
    head_dim = q.shape[-1]
    if head_dim < 2 or head_dim % 2:
        return False
    if cos.ndim != 2 or cos.shape != sin.shape or cos.shape[-1] * 2 != head_dim:
        return False
    if cos.shape[0] == 0:
        return False
    if not q.is_contiguous() or not k.is_contiguous():
        return False
    if cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if k.dtype != q.dtype or cos.dtype != sin.dtype:
        return False
    if position_ids is None:
        # The generic path derives the position from the 4-D layout.
        return q.ndim == 4
    if position_ids.shape != q.shape[:-2]:
        return False
    # view(-1) in _pair_split would raise on a non-contiguous ids tensor;
    # fall back to the generic op instead of erroring out.
    if not position_ids.is_contiguous():
        return False
    return position_ids.dtype in (torch.int32, torch.int64)


def _pair_split(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
    q_shape = q.shape
    k_shape = k.shape
    seq_len = q_shape[-3] if position_ids is None else 0
    if position_ids is not None:
        position_ids = position_ids.view(-1)

    q = q.view(-1, q.shape[-2], q.shape[-1])
    k = k.view(-1, k.shape[-2], k.shape[-1])
    n_tokens, _, head_dim = q.shape

    q_embed = torch.empty_like(q)
    k_embed = torch.empty_like(k)

    half_pad = _half_pad(head_dim)
    k_heads = k.shape[1]
    if k_heads == 1:
        block_t = _pick_block_t(n_tokens, half_pad, _MAX_TILE_ELEMS_QK)
        _launch(
            q_embed,
            q,
            cos,
            sin,
            position_ids,
            n_tokens,
            head_dim,
            rotary_interleaved,
            block_t,
            seq_len,
            k,
            k_embed,
            1,
        )
        return q_embed.view(q_shape), k_embed.view(k_shape)
    # k with several heads does not fit the UB together with q, so it keeps its
    # own launch (still one kernel for the whole q tensor).
    block_t = _pick_block_t(n_tokens, half_pad)
    _launch(
        q_embed,
        q,
        cos,
        sin,
        position_ids,
        n_tokens,
        head_dim,
        rotary_interleaved,
        block_t,
        seq_len,
        q,
        q_embed,
        0,
    )
    _launch(
        k_embed,
        k,
        cos,
        sin,
        position_ids,
        n_tokens,
        head_dim,
        rotary_interleaved,
        block_t,
        seq_len,
        k,
        k_embed,
        0,
    )
    return q_embed.view(q_shape), k_embed.view(k_shape)


def _eligible(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
    if not HAS_TENSORVIEW or position_ids is None or rotary_interleaved or inplace:
        return False
    if q.ndim < 3 or k.ndim != q.ndim or q.numel() == 0 or k.numel() == 0:
        return False
    if q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        return False
    if position_ids.shape != q.shape[:-2] or not position_ids.is_contiguous():
        return False
    if position_ids.dtype not in (torch.int32, torch.int64):
        return False
    if not q.is_contiguous() or not k.is_contiguous():
        return False
    dim = q.shape[-1]
    if dim < 2 or triton.next_power_of_2(dim // 2) != dim // 2:
        return False
    if cos.ndim != 2 or cos.shape != sin.shape or cos.shape[1] != dim // 2:
        return False
    if cos.stride(1) != 1 or sin.stride(1) != 1 or cos.shape[0] == 0:
        return False
    if q.dtype != k.dtype or cos.dtype != sin.dtype:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if cos.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    q_pad = triton.next_power_of_2(q.shape[-2])
    k_pad = triton.next_power_of_2(k.shape[-2])
    return tile_rows_for_ub(max(q_pad, k_pad) * (dim // 2) * 4, 4, 16) >= MIN_TILE_ROWS


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    if _eligible(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
        return tensorview_call(
            "ROTARY_POS_EMBEDDING",
            _tensorview,
            _generic,
            q,
            k,
            cos,
            sin,
            position_ids,
            rotary_interleaved,
            inplace,
        )
    if _pair_eligible(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
        return _pair_split(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
    return _generic(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
