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

Uses a unified, hardware-adaptive fused Q/K TLE kernel covering both
non-interleaved (half) and interleaved layouts, contiguous and strided-view
inputs, explicit or implicit positions, and both out-of-place and in-place
execution.  Parallelism and UB tiling are derived directly from active device
properties and a fixed UB tile byte budget (no manual caches, no shape-specific
heuristics, and no device-model hardcoding).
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

try:
    import triton.experimental.tle.language as _tle_lang

    _HAS_TLE_DSA = hasattr(_tle_lang, "dsa") and all(
        hasattr(_tle_lang.dsa, _name)
        for _name in ("pipeline", "extract_slice", "insert_slice")
    )
except Exception:
    _tle_lang = None
    _HAS_TLE_DSA = False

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


# Preserved pure-Python helpers verified by tests/test_rotary_pair_split_cpu.py.
_MAX_BLOCK_T = 128
_MAX_TILE_ELEMS = 2048


def _half_pad(head_dim: int) -> int:
    return max(triton.next_power_of_2(head_dim // 2), 16)


def _pick_block_t(n_tokens: int, half_pad: int, budget: int = _MAX_TILE_ELEMS) -> int:
    """Largest BLOCK_T that keeps one fp32 tile inside the UB budget."""
    cap = triton.next_power_of_2(max(1, budget // max(1, half_pad)))
    bt = max(8, triton.next_power_of_2(max(1, n_tokens)))
    bt = min(bt, _MAX_BLOCK_T, cap)
    bt = max(2, bt)
    return int(bt)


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


# ---------------------------------------------------------------------------
# Unified hardware-adaptive TLE RoPE kernels
# ---------------------------------------------------------------------------
# Target input-tile size in bytes (~16 KiB per tile keeps live UB buffers and
# multibuffer double-buffering comfortably inside on-chip SRAM across Ascend
# generations without card-specific branches).
_UB_TILE_BYTES = 16384
_DECODE_CHUNK_BYTES = 2048
_TARGET_WAVES_PER_CORE = 4
# Ascend UB block alignment is 32 bytes; TLE extract_slice/insert_slice on
# (ROWS, HALF) requires each half-row slice to be 32-byte aligned.
_UB_ALIGN_BYTES = 32

# Mode codes (tl.constexpr):
#   0 = non-interleaved (half), full contiguous HEAD_DIM with TLE extract/insert
#   1 = interleaved, 32-bit packed FP16 pairs (pure contiguous SIMD)
#   2 = interleaved, 32-bit packed BF16 pairs (pure contiguous SIMD)
#   3 = interleaved, unpacked contiguous HEAD_DIM via tl.split/tl.join (e.g. FP32)
#   4 = non-interleaved (half), split-half masked loads (non-pow2 HEAD_DIM or no TLE)
_MODE_HALF_SLICE = 0
_MODE_INT_PACKED_FP16 = 1
_MODE_INT_PACKED_BF16 = 2
_MODE_INT_UNPACKED = 3
_MODE_HALF_SPLIT = 4


def _pow2_le(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x.bit_length() - 1)


def _pow2_ge(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _get_vector_cores(device: torch.device) -> int:
    """Query physical vector-core count from the active Triton runtime driver."""
    try:
        dev_idx = (
            device.index
            if device.index is not None
            else torch_device_fn.current_device()
        )
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        cores = int(props.get("num_vectorcore", 0) or props.get("num_aicore", 0) or 1)
        return max(1, cores)
    except Exception:
        return 1


def _can_pack_16bit_as_i32(t: torch.Tensor) -> bool:
    """True when a 3D (T, H, D) 16-bit tensor can be viewed as (T, H, D//2) int32."""
    if t.dtype not in (torch.float16, torch.bfloat16):
        return False
    if t.stride(2) != 1 or t.shape[2] % 2 != 0:
        return False
    return t.storage_offset() % 2 == 0 and t.stride(0) % 2 == 0 and t.stride(1) % 2 == 0


def _view_as_packed_i32(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy int32 pair view for contiguous or strided 16-bit 3D tensors."""
    out = torch.empty(0, dtype=torch.int32, device=t.device)
    out.set_(
        t.untyped_storage(),
        t.storage_offset() // 2,
        (t.shape[0], t.shape[1], t.shape[2] // 2),
        (t.stride(0) // 2, t.stride(1) // 2, 1),
    )
    return out


@triton.jit
def _rotate_2d_tile(
    x_ptr,
    out_ptr,
    c_2d,
    s_2d,
    row_offs_in,
    row_offs_out,
    row_mask,
    ROWS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    MODE: tl.constexpr,
    MASK_R: tl.constexpr,
    MASK_K: tl.constexpr,
):
    otype = out_ptr.dtype.element_ty

    if MODE == 0:
        # Non-interleaved (half): single contiguous [ROWS, HEAD_DIM] burst +
        # UB-resident TLE slice extraction/insertion.
        d = tl.arange(0, HEAD_DIM)
        xp = x_ptr + row_offs_in[:, None] + d[None, :]
        op = out_ptr + row_offs_out[:, None] + d[None, :]
        if MASK_R:
            x = tl.load(xp, mask=row_mask[:, None], other=0.0)
        else:
            x = tl.load(xp)
        a = _tle_lang.dsa.extract_slice(x, (0, 0), (ROWS, HALF), (1, 1)).to(tl.float32)
        b = _tle_lang.dsa.extract_slice(x, (0, HALF), (ROWS, HALF), (1, 1)).to(
            tl.float32
        )
        ya = (a * c_2d - b * s_2d).to(otype)
        yb = (b * c_2d + a * s_2d).to(otype)
        y = _tle_lang.dsa.insert_slice(x, ya, (0, 0), (ROWS, HALF), (1, 1))
        y = _tle_lang.dsa.insert_slice(y, yb, (0, HALF), (ROWS, HALF), (1, 1))
        if MASK_R:
            tl.store(op, y, mask=row_mask[:, None])
        else:
            tl.store(op, y)

    elif MODE == 1:
        # Interleaved FP16 packed in int32: contiguous [ROWS, HALF] SIMD.
        hd = tl.arange(0, HALF_PAD)
        xp = x_ptr + row_offs_in[:, None] + hd[None, :]
        op = out_ptr + row_offs_out[:, None] + hd[None, :]
        if MASK_R and MASK_K:
            m = row_mask[:, None] & (hd[None, :] < HALF)
            w = tl.load(xp, mask=m, other=0)
        elif MASK_R:
            m = row_mask[:, None]
            w = tl.load(xp, mask=m, other=0)
        elif MASK_K:
            m = hd[None, :] < HALF
            w = tl.load(xp, mask=m, other=0)
        else:
            w = tl.load(xp)
        a = w.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        b = (w >> 16).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        ya_i32 = (a * c_2d - b * s_2d).to(tl.float16).to(tl.int16, bitcast=True).to(
            tl.int32
        ) & 0xFFFF
        yb_i32 = (b * c_2d + a * s_2d).to(tl.float16).to(tl.int16, bitcast=True).to(
            tl.int32
        ) << 16
        out_w = ya_i32 | yb_i32
        if MASK_R or MASK_K:
            tl.store(op, out_w, mask=m)
        else:
            tl.store(op, out_w)

    elif MODE == 2:
        # Interleaved BF16 packed in int32: contiguous [ROWS, HALF] SIMD.
        # In little-endian memory, low 16 bits << 16 is the exact FP32 bit
        # pattern of the even BF16 value, and (w >> 16) << 16 is the exact
        # FP32 bit pattern of the odd BF16 value.
        hd = tl.arange(0, HALF_PAD)
        xp = x_ptr + row_offs_in[:, None] + hd[None, :]
        op = out_ptr + row_offs_out[:, None] + hd[None, :]
        if MASK_R and MASK_K:
            m = row_mask[:, None] & (hd[None, :] < HALF)
            w = tl.load(xp, mask=m, other=0)
        elif MASK_R:
            m = row_mask[:, None]
            w = tl.load(xp, mask=m, other=0)
        elif MASK_K:
            m = hd[None, :] < HALF
            w = tl.load(xp, mask=m, other=0)
        else:
            w = tl.load(xp)
        a = (w << 16).to(tl.float32, bitcast=True)
        b = ((w >> 16) << 16).to(tl.float32, bitcast=True)
        ya_i32 = (
            (a * c_2d - b * s_2d)
            .to(tl.bfloat16)
            .to(tl.float32)
            .to(tl.int32, bitcast=True)
        )
        yb_i32 = (
            (b * c_2d + a * s_2d)
            .to(tl.bfloat16)
            .to(tl.float32)
            .to(tl.int32, bitcast=True)
        )
        out_w = ((ya_i32 >> 16) & 0xFFFF) | yb_i32
        if MASK_R or MASK_K:
            tl.store(op, out_w, mask=m)
        else:
            tl.store(op, out_w)

    elif MODE == 3:
        # Interleaved unpacked (FP32 or unaligned 16-bit views): contiguous
        # [ROWS, HEAD_DIM] DMA + UB split/join.
        d = tl.arange(0, HEAD_DIM)
        xp = x_ptr + row_offs_in[:, None] + d[None, :]
        op = out_ptr + row_offs_out[:, None] + d[None, :]
        if MASK_R:
            x = tl.load(xp, mask=row_mask[:, None], other=0.0)
        else:
            x = tl.load(xp)
        a, b = tl.split(tl.reshape(x, (ROWS, HALF, 2)))
        a = a.to(tl.float32)
        b = b.to(tl.float32)
        ya = (a * c_2d - b * s_2d).to(otype)
        yb = (b * c_2d + a * s_2d).to(otype)
        y = tl.reshape(tl.join(ya, yb), (ROWS, HEAD_DIM))
        if MASK_R:
            tl.store(op, y, mask=row_mask[:, None])
        else:
            tl.store(op, y)

    else:
        # Non-interleaved fallback (non-pow2 HEAD_DIM or builds without TLE).
        hd = tl.arange(0, HALF_PAD)
        xp0 = x_ptr + row_offs_in[:, None] + hd[None, :]
        xp1 = x_ptr + row_offs_in[:, None] + (HALF + hd)[None, :]
        op0 = out_ptr + row_offs_out[:, None] + hd[None, :]
        op1 = out_ptr + row_offs_out[:, None] + (HALF + hd)[None, :]
        if MASK_R and MASK_K:
            m = row_mask[:, None] & (hd[None, :] < HALF)
            a = tl.load(xp0, mask=m, other=0.0).to(tl.float32)
            b = tl.load(xp1, mask=m, other=0.0).to(tl.float32)
        elif MASK_R:
            m = row_mask[:, None]
            a = tl.load(xp0, mask=m, other=0.0).to(tl.float32)
            b = tl.load(xp1, mask=m, other=0.0).to(tl.float32)
        elif MASK_K:
            m = hd[None, :] < HALF
            a = tl.load(xp0, mask=m, other=0.0).to(tl.float32)
            b = tl.load(xp1, mask=m, other=0.0).to(tl.float32)
        else:
            a = tl.load(xp0).to(tl.float32)
            b = tl.load(xp1).to(tl.float32)
        ya = (a * c_2d - b * s_2d).to(otype)
        yb = (b * c_2d + a * s_2d).to(otype)
        if MASK_R or MASK_K:
            tl.store(op0, ya, mask=m)
            tl.store(op1, yb, mask=m)
        else:
            tl.store(op0, ya)
            tl.store(op1, yb)


@triton.jit
def _process_token_tile(
    oq_ptr,
    ok_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    t0,
    n_tokens,
    q_sT,
    q_sH,
    k_sT,
    k_sH,
    oq_sT,
    oq_sH,
    ok_sT,
    ok_sH,
    p_s,
    cos_sS,
    sin_sS,
    seq_len,
    max_pos,
    NUM_Q: tl.constexpr,
    NUM_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    Q_H_TILE: tl.constexpr,
    K_H_TILE: tl.constexpr,
    MODE: tl.constexpr,
    HAS_POS: tl.constexpr,
    Q_LIN_IN: tl.constexpr,
    Q_LIN_OUT: tl.constexpr,
    K_LIN_IN: tl.constexpr,
    K_LIN_OUT: tl.constexpr,
    MASK_T: tl.constexpr,
    MASK_K: tl.constexpr,
):
    hd = tl.arange(0, HALF_PAD)
    tlane = tl.arange(0, BLOCK_T)
    offs_t = t0 + tlane

    if MASK_T:
        mask_t = offs_t < n_tokens
    else:
        mask_t = tlane >= 0

    if HAS_POS:
        if MASK_T:
            pos = tl.load(pos_ptr + offs_t * p_s, mask=mask_t, other=0)
        else:
            pos = tl.load(pos_ptr + offs_t * p_s)
    else:
        pos = offs_t % seq_len
    pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)

    if MASK_T and MASK_K:
        cm = mask_t[:, None] & (hd[None, :] < HALF)
        c = tl.load(
            cos_ptr + pos[:, None] * cos_sS + hd[None, :], mask=cm, other=0.0
        ).to(tl.float32)
        s = tl.load(
            sin_ptr + pos[:, None] * sin_sS + hd[None, :], mask=cm, other=0.0
        ).to(tl.float32)
    elif MASK_T:
        cm = mask_t[:, None]
        c = tl.load(
            cos_ptr + pos[:, None] * cos_sS + hd[None, :], mask=cm, other=0.0
        ).to(tl.float32)
        s = tl.load(
            sin_ptr + pos[:, None] * sin_sS + hd[None, :], mask=cm, other=0.0
        ).to(tl.float32)
    elif MASK_K:
        cm = hd[None, :] < HALF
        c = tl.load(
            cos_ptr + pos[:, None] * cos_sS + hd[None, :], mask=cm, other=0.0
        ).to(tl.float32)
        s = tl.load(
            sin_ptr + pos[:, None] * sin_sS + hd[None, :], mask=cm, other=0.0
        ).to(tl.float32)
    else:
        c = tl.load(cos_ptr + pos[:, None] * cos_sS + hd[None, :]).to(tl.float32)
        s = tl.load(sin_ptr + pos[:, None] * sin_sS + hd[None, :]).to(tl.float32)

    Q_ROWS: tl.constexpr = BLOCK_T * Q_H_TILE
    q_rlane = tl.arange(0, Q_ROWS)
    q_t_sub = q_rlane // Q_H_TILE
    q_h_sub = q_rlane % Q_H_TILE
    qt = t0 + q_t_sub
    cq = tl.reshape(
        tl.broadcast_to(c[:, None, :], (BLOCK_T, Q_H_TILE, HALF_PAD)),
        (Q_ROWS, HALF_PAD),
    )
    sq = tl.reshape(
        tl.broadcast_to(s[:, None, :], (BLOCK_T, Q_H_TILE, HALF_PAD)),
        (Q_ROWS, HALF_PAD),
    )
    Q_MASK_H: tl.constexpr = (NUM_Q % Q_H_TILE) != 0
    for h0 in tl.static_range(0, NUM_Q, Q_H_TILE):
        qh = h0 + q_h_sub
        if Q_LIN_IN:
            in_offs = (qt * NUM_Q + qh) * q_sH
        else:
            in_offs = qt * q_sT + qh * q_sH
        if Q_LIN_OUT:
            out_offs = (qt * NUM_Q + qh) * oq_sH
        else:
            out_offs = qt * oq_sT + qh * oq_sH
        if MASK_T and Q_MASK_H:
            rm = (qt < n_tokens) & (qh < NUM_Q)
        elif MASK_T:
            rm = qt < n_tokens
        elif Q_MASK_H:
            rm = qh < NUM_Q
        else:
            rm = q_rlane >= 0
        _rotate_2d_tile(
            q_ptr,
            oq_ptr,
            cq,
            sq,
            in_offs,
            out_offs,
            rm,
            Q_ROWS,
            HEAD_DIM,
            HALF,
            HALF_PAD,
            MODE,
            MASK_T or Q_MASK_H,
            MASK_K,
        )

    K_ROWS: tl.constexpr = BLOCK_T * K_H_TILE
    k_rlane = tl.arange(0, K_ROWS)
    k_t_sub = k_rlane // K_H_TILE
    k_h_sub = k_rlane % K_H_TILE
    kt = t0 + k_t_sub
    ck = tl.reshape(
        tl.broadcast_to(c[:, None, :], (BLOCK_T, K_H_TILE, HALF_PAD)),
        (K_ROWS, HALF_PAD),
    )
    sk = tl.reshape(
        tl.broadcast_to(s[:, None, :], (BLOCK_T, K_H_TILE, HALF_PAD)),
        (K_ROWS, HALF_PAD),
    )
    K_MASK_H: tl.constexpr = (NUM_K % K_H_TILE) != 0
    for h0 in tl.static_range(0, NUM_K, K_H_TILE):
        kh = h0 + k_h_sub
        if K_LIN_IN:
            in_offs = (kt * NUM_K + kh) * k_sH
        else:
            in_offs = kt * k_sT + kh * k_sH
        if K_LIN_OUT:
            out_offs = (kt * NUM_K + kh) * ok_sH
        else:
            out_offs = kt * ok_sT + kh * ok_sH
        if MASK_T and K_MASK_H:
            rm = (kt < n_tokens) & (kh < NUM_K)
        elif MASK_T:
            rm = kt < n_tokens
        elif K_MASK_H:
            rm = kh < NUM_K
        else:
            rm = k_rlane >= 0
        _rotate_2d_tile(
            k_ptr,
            ok_ptr,
            ck,
            sk,
            in_offs,
            out_offs,
            rm,
            K_ROWS,
            HEAD_DIM,
            HALF,
            HALF_PAD,
            MODE,
            MASK_T or K_MASK_H,
            MASK_K,
        )


@libentry()
@triton.jit
def _rope_persistent_2d_kernel(
    oq_ptr,
    ok_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    n_tokens,
    q_sT,
    q_sH,
    k_sT,
    k_sH,
    oq_sT,
    oq_sH,
    ok_sT,
    ok_sH,
    p_s,
    cos_sS,
    sin_sS,
    seq_len,
    max_pos,
    tiles_per_core,
    n_t_tiles,
    NUM_Q: tl.constexpr,
    NUM_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    Q_H_TILE: tl.constexpr,
    K_H_TILE: tl.constexpr,
    MODE: tl.constexpr,
    USE_PIPELINE: tl.constexpr,
    HAS_POS: tl.constexpr,
    Q_LIN_IN: tl.constexpr,
    Q_LIN_OUT: tl.constexpr,
    K_LIN_IN: tl.constexpr,
    K_LIN_OUT: tl.constexpr,
    MASK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_start = pid * tiles_per_core
    tile_end = tl.minimum(tile_start + tiles_per_core, n_t_tiles)
    if tile_start >= tile_end:
        return

    full_tiles = n_tokens // BLOCK_T
    full_end = tl.minimum(tile_end, full_tiles)

    if USE_PIPELINE:
        for ti in _tle_lang.dsa.pipeline(tile_start, full_end, 1, num_stages=2):
            _process_token_tile(
                oq_ptr,
                ok_ptr,
                q_ptr,
                k_ptr,
                cos_ptr,
                sin_ptr,
                pos_ptr,
                ti * BLOCK_T,
                n_tokens,
                q_sT,
                q_sH,
                k_sT,
                k_sH,
                oq_sT,
                oq_sH,
                ok_sT,
                ok_sH,
                p_s,
                cos_sS,
                sin_sS,
                seq_len,
                max_pos,
                NUM_Q,
                NUM_K,
                HEAD_DIM,
                HALF,
                HALF_PAD,
                BLOCK_T,
                Q_H_TILE,
                K_H_TILE,
                MODE,
                HAS_POS,
                Q_LIN_IN,
                Q_LIN_OUT,
                K_LIN_IN,
                K_LIN_OUT,
                False,
                MASK_K,
            )
    else:
        for ti in tl.range(tile_start, full_end, 1):
            _process_token_tile(
                oq_ptr,
                ok_ptr,
                q_ptr,
                k_ptr,
                cos_ptr,
                sin_ptr,
                pos_ptr,
                ti * BLOCK_T,
                n_tokens,
                q_sT,
                q_sH,
                k_sT,
                k_sH,
                oq_sT,
                oq_sH,
                ok_sT,
                ok_sH,
                p_s,
                cos_sS,
                sin_sS,
                seq_len,
                max_pos,
                NUM_Q,
                NUM_K,
                HEAD_DIM,
                HALF,
                HALF_PAD,
                BLOCK_T,
                Q_H_TILE,
                K_H_TILE,
                MODE,
                HAS_POS,
                Q_LIN_IN,
                Q_LIN_OUT,
                K_LIN_IN,
                K_LIN_OUT,
                False,
                MASK_K,
            )

    if tile_end > full_end:
        _process_token_tile(
            oq_ptr,
            ok_ptr,
            q_ptr,
            k_ptr,
            cos_ptr,
            sin_ptr,
            pos_ptr,
            full_end * BLOCK_T,
            n_tokens,
            q_sT,
            q_sH,
            k_sT,
            k_sH,
            oq_sT,
            oq_sH,
            ok_sT,
            ok_sH,
            p_s,
            cos_sS,
            sin_sS,
            seq_len,
            max_pos,
            NUM_Q,
            NUM_K,
            HEAD_DIM,
            HALF,
            HALF_PAD,
            BLOCK_T,
            Q_H_TILE,
            K_H_TILE,
            MODE,
            HAS_POS,
            Q_LIN_IN,
            Q_LIN_OUT,
            K_LIN_IN,
            K_LIN_OUT,
            True,
            MASK_K,
        )


@triton.jit
def _process_decode_work(
    oq_ptr,
    ok_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    w,
    q_sT,
    q_sH,
    k_sT,
    k_sH,
    oq_sT,
    oq_sH,
    ok_sT,
    ok_sH,
    p_s,
    cos_sS,
    sin_sS,
    seq_len,
    max_pos,
    NUM_Q: tl.constexpr,
    NUM_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    H_TILE: tl.constexpr,
    Q_CHUNKS: tl.constexpr,
    CHUNKS_PER_TOK: tl.constexpr,
    MODE: tl.constexpr,
    HAS_POS: tl.constexpr,
    MASK_K: tl.constexpr,
):
    t = w // CHUNKS_PER_TOK
    c_idx = w % CHUNKS_PER_TOK

    if HAS_POS:
        pos = tl.load(pos_ptr + t * p_s)
    else:
        pos = t % seq_len
    pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)

    hd = tl.arange(0, HALF_PAD)
    if MASK_K:
        km = hd < HALF
        c1 = tl.load(cos_ptr + pos * cos_sS + hd, mask=km, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + pos * sin_sS + hd, mask=km, other=0.0).to(tl.float32)
    else:
        c1 = tl.load(cos_ptr + pos * cos_sS + hd).to(tl.float32)
        s1 = tl.load(sin_ptr + pos * sin_sS + hd).to(tl.float32)

    c_2d = tl.broadcast_to(c1[None, :], (H_TILE, HALF_PAD))
    s_2d = tl.broadcast_to(s1[None, :], (H_TILE, HALF_PAD))
    hlane = tl.arange(0, H_TILE)

    if c_idx < Q_CHUNKS:
        h = c_idx * H_TILE + hlane
        _rotate_2d_tile(
            q_ptr,
            oq_ptr,
            c_2d,
            s_2d,
            t * q_sT + h * q_sH,
            t * oq_sT + h * oq_sH,
            h < NUM_Q,
            H_TILE,
            HEAD_DIM,
            HALF,
            HALF_PAD,
            MODE,
            (NUM_Q % H_TILE) != 0,
            MASK_K,
        )
    else:
        h = (c_idx - Q_CHUNKS) * H_TILE + hlane
        _rotate_2d_tile(
            k_ptr,
            ok_ptr,
            c_2d,
            s_2d,
            t * k_sT + h * k_sH,
            t * ok_sT + h * ok_sH,
            h < NUM_K,
            H_TILE,
            HEAD_DIM,
            HALF,
            HALF_PAD,
            MODE,
            (NUM_K % H_TILE) != 0,
            MASK_K,
        )


@libentry()
@triton.jit
def _rope_decode_2d_kernel(
    oq_ptr,
    ok_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_sT,
    q_sH,
    k_sT,
    k_sH,
    oq_sT,
    oq_sH,
    ok_sT,
    ok_sH,
    p_s,
    cos_sS,
    sin_sS,
    seq_len,
    max_pos,
    work_per_core,
    total_work,
    NUM_Q: tl.constexpr,
    NUM_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    H_TILE: tl.constexpr,
    Q_CHUNKS: tl.constexpr,
    CHUNKS_PER_TOK: tl.constexpr,
    MODE: tl.constexpr,
    USE_PIPELINE: tl.constexpr,
    HAS_POS: tl.constexpr,
    MASK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    w_start = pid * work_per_core
    w_end = tl.minimum(w_start + work_per_core, total_work)
    if w_start >= w_end:
        return

    if USE_PIPELINE:
        for w in _tle_lang.dsa.pipeline(w_start, w_end, 1, num_stages=2):
            _process_decode_work(
                oq_ptr,
                ok_ptr,
                q_ptr,
                k_ptr,
                cos_ptr,
                sin_ptr,
                pos_ptr,
                w,
                q_sT,
                q_sH,
                k_sT,
                k_sH,
                oq_sT,
                oq_sH,
                ok_sT,
                ok_sH,
                p_s,
                cos_sS,
                sin_sS,
                seq_len,
                max_pos,
                NUM_Q,
                NUM_K,
                HEAD_DIM,
                HALF,
                HALF_PAD,
                H_TILE,
                Q_CHUNKS,
                CHUNKS_PER_TOK,
                MODE,
                HAS_POS,
                MASK_K,
            )
    else:
        for w in tl.range(w_start, w_end, 1):
            _process_decode_work(
                oq_ptr,
                ok_ptr,
                q_ptr,
                k_ptr,
                cos_ptr,
                sin_ptr,
                pos_ptr,
                w,
                q_sT,
                q_sH,
                k_sT,
                k_sH,
                oq_sT,
                oq_sH,
                ok_sT,
                ok_sH,
                p_s,
                cos_sS,
                sin_sS,
                seq_len,
                max_pos,
                NUM_Q,
                NUM_K,
                HEAD_DIM,
                HALF,
                HALF_PAD,
                H_TILE,
                Q_CHUNKS,
                CHUNKS_PER_TOK,
                MODE,
                HAS_POS,
                MASK_K,
            )


def _flatten_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: Optional[torch.Tensor],
):
    """Return zero-copy 3D (T, H, D) views and 1D position_ids, or None."""
    if q.ndim == 3:
        return q, k, position_ids
    if q.ndim == 4:
        b, s, hq, d = q.shape
        hk = k.shape[2]
        if b == 1 or (
            q.stride(0) == s * q.stride(1) and k.stride(0) == s * k.stride(1)
        ):
            q3 = q.as_strided((b * s, hq, d), (q.stride(1), q.stride(2), q.stride(3)))
            k3 = k.as_strided((b * s, hk, d), (k.stride(1), k.stride(2), k.stride(3)))
            if position_ids is None:
                return q3, k3, None
            if b == 1 or position_ids.stride(0) == s * position_ids.stride(1):
                p1 = position_ids.as_strided((b * s,), (position_ids.stride(1),))
                return q3, k3, p1
    return None


def _fast_eligible(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
    """Shapes handled by the unified Ascend TLE path."""
    if q.numel() == 0 or k.numel() == 0:
        return False
    if q.ndim not in (3, 4) or k.ndim != q.ndim:
        return False
    if q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        return False
    head_dim = q.shape[-1]
    if head_dim < 2 or head_dim % 2 != 0:
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1:
        return False
    if cos.ndim != 2 or cos.shape != sin.shape or cos.shape[1] * 2 != head_dim:
        return False
    if cos.shape[0] == 0 or cos.stride(1) != 1 or sin.stride(1) != 1:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if k.dtype != q.dtype or cos.dtype != sin.dtype:
        return False
    if cos.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if position_ids is None:
        if q.ndim != 4:
            return False
    else:
        if position_ids.shape != q.shape[:-2]:
            return False
        if position_ids.dtype not in (torch.int32, torch.int64):
            return False
    # Check that the flattened 3D view is zero-copy.
    if _flatten_3d(q, k, position_ids) is None:
        return False
    # If interleaved without 32-bit packing (e.g. FP32 or odd strides), the
    # unpacked path requires power-of-2 HEAD_DIM for tl.split/tl.join.
    if rotary_interleaved and not _is_pow2(head_dim):
        if not (_can_pack_16bit_as_i32(q) and _can_pack_16bit_as_i32(k)):
            return False
    return True


def _run_unified_ascend(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
    q_shape, k_shape = q.shape, k.shape
    seq_len = q_shape[-3] if position_ids is None else 0
    q3, k3, p1 = _flatten_3d(q, k, position_ids)

    n_tokens, num_q, head_dim = q3.shape
    num_k = k3.shape[1]
    half = head_dim // 2
    pow2_d = _is_pow2(head_dim)
    half_pad = _pow2_ge(half)
    mask_k = half_pad != half

    if inplace:
        oq3, ok3 = q3, k3
    else:
        oq3 = torch.empty((n_tokens, num_q, head_dim), dtype=q.dtype, device=q.device)
        ok3 = torch.empty((n_tokens, num_k, head_dim), dtype=k.dtype, device=k.device)

    use_tle = _HAS_TLE_DSA
    elem_bytes = q.element_size()

    if rotary_interleaved:
        if (
            _can_pack_16bit_as_i32(q3)
            and _can_pack_16bit_as_i32(k3)
            and _can_pack_16bit_as_i32(oq3)
            and _can_pack_16bit_as_i32(ok3)
        ):
            mode = (
                _MODE_INT_PACKED_BF16
                if q.dtype == torch.bfloat16
                else _MODE_INT_PACKED_FP16
            )
            q_arg = _view_as_packed_i32(q3)
            k_arg = _view_as_packed_i32(k3)
            oq_arg = _view_as_packed_i32(oq3)
            ok_arg = _view_as_packed_i32(ok3)
            tile_bytes = _UB_TILE_BYTES
        else:
            mode = _MODE_INT_UNPACKED
            q_arg, k_arg, oq_arg, ok_arg = q3, k3, oq3, ok3
            # tl.split/tl.join allocates additional UB temporaries.
            tile_bytes = _UB_TILE_BYTES // 2
    else:
        q_arg, k_arg, oq_arg, ok_arg = q3, k3, oq3, ok3
        if use_tle and pow2_d and (half * elem_bytes) % _UB_ALIGN_BYTES == 0:
            mode = _MODE_HALF_SLICE
            tile_bytes = _UB_TILE_BYTES
        else:
            mode = _MODE_HALF_SPLIT
            tile_bytes = _UB_TILE_BYTES

    cores = _get_vector_cores(q.device)
    tile_rows = max(1, tile_bytes // (head_dim * elem_bytes))

    # Derive token-block size and head-tile size purely from UB row capacity
    # and physical core parallelism.
    q_h_tile = min(_pow2_ge(num_q), max(1, tile_rows // 2))
    k_h_tile = min(_pow2_ge(num_k), max(1, tile_rows // 2))
    max_h_tile = max(q_h_tile, k_h_tile)
    bt_ub = max(1, tile_rows // max_h_tile)
    bt_par = _pow2_le(max(1, n_tokens // (_TARGET_WAVES_PER_CORE * cores)))
    block_t = min(bt_ub, bt_par)

    with torch_device_fn.device(q.device):
        if n_tokens < cores or block_t <= 1:
            # Low-token / decode or very wide-row path: distribute
            # (token, head_chunk) work items across vector cores.
            h_tile = min(
                _pow2_ge(max(num_q, num_k)),
                max(1, _DECODE_CHUNK_BYTES // (head_dim * elem_bytes)),
            )
            h_tile = min(h_tile, tile_rows)
            # Keep tile height >= 2 when UB allows so 2D extract/split ops
            # avoid degenerate 1-row reshapes on single-head inputs.
            if (
                h_tile == 1
                and tile_rows >= 2
                and (mode == _MODE_HALF_SLICE or mode == _MODE_INT_UNPACKED)
            ):
                h_tile = 2
            q_chunks = (num_q + h_tile - 1) // h_tile
            k_chunks = (num_k + h_tile - 1) // h_tile
            chunks_per_tok = q_chunks + k_chunks
            total_work = n_tokens * chunks_per_tok
            grid_n = min(cores, total_work)
            work_per_core = (total_work + grid_n - 1) // grid_n
            _rope_decode_2d_kernel[(grid_n,)](
                oq_arg,
                ok_arg,
                q_arg,
                k_arg,
                cos,
                sin,
                p1,
                q_arg.stride(0),
                q_arg.stride(1),
                k_arg.stride(0),
                k_arg.stride(1),
                oq_arg.stride(0),
                oq_arg.stride(1),
                ok_arg.stride(0),
                ok_arg.stride(1),
                p1.stride(0) if p1 is not None else 0,
                cos.stride(0),
                sin.stride(0),
                seq_len,
                cos.shape[0],
                work_per_core,
                total_work,
                NUM_Q=num_q,
                NUM_K=num_k,
                HEAD_DIM=head_dim,
                HALF=half,
                HALF_PAD=half_pad,
                H_TILE=h_tile,
                Q_CHUNKS=q_chunks,
                CHUNKS_PER_TOK=chunks_per_tok,
                MODE=mode,
                USE_PIPELINE=use_tle,
                HAS_POS=(p1 is not None),
                MASK_K=mask_k,
                multibuffer=True,
            )
        else:
            n_t_tiles = (n_tokens + block_t - 1) // block_t
            grid_n = min(cores, n_t_tiles)
            tiles_per_core = (n_t_tiles + grid_n - 1) // grid_n
            _rope_persistent_2d_kernel[(grid_n,)](
                oq_arg,
                ok_arg,
                q_arg,
                k_arg,
                cos,
                sin,
                p1,
                n_tokens,
                q_arg.stride(0),
                q_arg.stride(1),
                k_arg.stride(0),
                k_arg.stride(1),
                oq_arg.stride(0),
                oq_arg.stride(1),
                ok_arg.stride(0),
                ok_arg.stride(1),
                p1.stride(0) if p1 is not None else 0,
                cos.stride(0),
                sin.stride(0),
                seq_len,
                cos.shape[0],
                tiles_per_core,
                n_t_tiles,
                NUM_Q=num_q,
                NUM_K=num_k,
                HEAD_DIM=head_dim,
                HALF=half,
                HALF_PAD=half_pad,
                BLOCK_T=block_t,
                Q_H_TILE=q_h_tile,
                K_H_TILE=k_h_tile,
                MODE=mode,
                USE_PIPELINE=use_tle,
                HAS_POS=(p1 is not None),
                Q_LIN_IN=(q_arg.stride(0) == num_q * q_arg.stride(1)),
                Q_LIN_OUT=(oq_arg.stride(0) == num_q * oq_arg.stride(1)),
                K_LIN_IN=(k_arg.stride(0) == num_k * k_arg.stride(1)),
                K_LIN_OUT=(ok_arg.stride(0) == num_k * ok_arg.stride(1)),
                MASK_K=mask_k,
                multibuffer=True,
            )

    if inplace:
        return q, k
    return oq3.view(q_shape), ok3.view(k_shape)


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
    if _fast_eligible(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
        return _run_unified_ascend(
            q, k, cos, sin, position_ids, rotary_interleaved, inplace
        )
    return _generic(q, k, cos, sin, position_ids, rotary_interleaved, inplace)
