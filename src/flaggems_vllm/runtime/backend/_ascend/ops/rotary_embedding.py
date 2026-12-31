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


# Hardware-adaptive TLE RoPE parameters (no card-specific constants):
# 16 KiB input tile, 32-byte UB alignment, >=4 pipeline waves per core.
_UB_TILE_BYTES = 16384
_DECODE_CHUNK_BYTES = 2048
_TARGET_WAVES_PER_CORE = 4
_UB_ALIGN_BYTES = 32

# Mode codes: 0=half+TLE slice, 1=int packed fp16, 2=int packed bf16,
#             3=int unpacked (tl.split/join), 4=half split-load fallback.
_MODE_HALF_SLICE = 0
_MODE_INT_PACKED_FP16 = 1
_MODE_INT_PACKED_BF16 = 2
_MODE_INT_UNPACKED = 3
_MODE_HALF_SPLIT = 4


def _pow2_le(x: int) -> int:
    return 1 if x <= 1 else 1 << (x.bit_length() - 1)


def _pow2_ge(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _get_vector_cores(device: torch.device) -> int:
    try:
        idx = (
            device.index
            if device.index is not None
            else torch_device_fn.current_device()
        )
        props = triton.runtime.driver.active.utils.get_device_properties(idx)
        return max(
            1, int(props.get("num_vectorcore", 0) or props.get("num_aicore", 0) or 1)
        )
    except Exception:
        return 1


def _can_pack_16bit_as_i32(t: torch.Tensor) -> bool:
    return (
        t.dtype in (torch.float16, torch.bfloat16)
        and t.stride(2) == 1
        and t.shape[2] % 2 == 0
        and t.storage_offset() % 2 == 0
        and t.stride(0) % 2 == 0
        and t.stride(1) % 2 == 0
    )


def _view_as_packed_i32(t: torch.Tensor) -> torch.Tensor:
    out = torch.empty(0, dtype=torch.int32, device=t.device)
    out.set_(
        t.untyped_storage(),
        t.storage_offset() // 2,
        (t.shape[0], t.shape[1], t.shape[2] // 2),
        (t.stride(0) // 2, t.stride(1) // 2, 1),
    )
    return out


@triton.jit
def _load_2d(ptr, rm, km, MASK_R: tl.constexpr, MASK_K: tl.constexpr, other):
    if MASK_R and MASK_K:
        return tl.load(ptr, mask=rm[:, None] & km[None, :], other=other)
    if MASK_R:
        return tl.load(ptr, mask=rm[:, None], other=other)
    if MASK_K:
        return tl.load(ptr, mask=km[None, :], other=other)
    return tl.load(ptr)


@triton.jit
def _store_2d(ptr, val, rm, km, MASK_R: tl.constexpr, MASK_K: tl.constexpr):
    if MASK_R and MASK_K:
        tl.store(ptr, val, mask=rm[:, None] & km[None, :])
    elif MASK_R:
        tl.store(ptr, val, mask=rm[:, None])
    elif MASK_K:
        tl.store(ptr, val, mask=km[None, :])
    else:
        tl.store(ptr, val)


@triton.jit
def _rotate_2d_tile(
    x_ptr,
    out_ptr,
    c_2d,
    s_2d,
    in_offs,
    out_offs,
    rm,
    ROWS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_PAD: tl.constexpr,
    MODE: tl.constexpr,
    MASK_R: tl.constexpr,
):
    HALF: tl.constexpr = HEAD_DIM // 2
    MASK_K: tl.constexpr = HALF_PAD != HALF
    otype = out_ptr.dtype.element_ty

    if MODE == 0 or MODE == 3:
        d = tl.arange(0, HEAD_DIM)
        xp = x_ptr + in_offs[:, None] + d[None, :]
        op = out_ptr + out_offs[:, None] + d[None, :]
        x = _load_2d(xp, rm, d >= 0, MASK_R, False, 0.0)
        if MODE == 0:
            a = _tle_lang.dsa.extract_slice(x, (0, 0), (ROWS, HALF), (1, 1)).to(
                tl.float32
            )
            b = _tle_lang.dsa.extract_slice(x, (0, HALF), (ROWS, HALF), (1, 1)).to(
                tl.float32
            )
            ya, yb = (a * c_2d - b * s_2d).to(otype), (b * c_2d + a * s_2d).to(otype)
            y = _tle_lang.dsa.insert_slice(x, ya, (0, 0), (ROWS, HALF), (1, 1))
            y = _tle_lang.dsa.insert_slice(y, yb, (0, HALF), (ROWS, HALF), (1, 1))
        else:
            a, b = tl.split(tl.reshape(x, (ROWS, HALF, 2)))
            a, b = a.to(tl.float32), b.to(tl.float32)
            ya, yb = (a * c_2d - b * s_2d).to(otype), (b * c_2d + a * s_2d).to(otype)
            y = tl.reshape(tl.join(ya, yb), (ROWS, HEAD_DIM))
        _store_2d(op, y, rm, d >= 0, MASK_R, False)
    elif MODE == 1 or MODE == 2:
        hd = tl.arange(0, HALF_PAD)
        km = hd < HALF
        xp = x_ptr + in_offs[:, None] + hd[None, :]
        op = out_ptr + out_offs[:, None] + hd[None, :]
        w = _load_2d(xp, rm, km, MASK_R, MASK_K, 0)
        if MODE == 1:
            a = w.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            b = (w >> 16).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            ya = (
                (a * c_2d - b * s_2d)
                .to(tl.float16)
                .to(tl.int16, bitcast=True)
                .to(tl.int32)
            )
            yb = (
                (b * c_2d + a * s_2d)
                .to(tl.float16)
                .to(tl.int16, bitcast=True)
                .to(tl.int32)
            )
            out_w = (ya & 0xFFFF) | (yb << 16)
        else:
            # Little-endian BF16 pair in int32: exact FP32 bit patterns.
            a = (w << 16).to(tl.float32, bitcast=True)
            b = ((w >> 16) << 16).to(tl.float32, bitcast=True)
            ya = (
                (a * c_2d - b * s_2d)
                .to(tl.bfloat16)
                .to(tl.float32)
                .to(tl.int32, bitcast=True)
            )
            yb = (
                (b * c_2d + a * s_2d)
                .to(tl.bfloat16)
                .to(tl.float32)
                .to(tl.int32, bitcast=True)
            )
            out_w = ((ya >> 16) & 0xFFFF) | yb
        _store_2d(op, out_w, rm, km, MASK_R, MASK_K)
    else:
        hd = tl.arange(0, HALF_PAD)
        km = hd < HALF
        p0 = x_ptr + in_offs[:, None] + hd[None, :]
        p1 = x_ptr + in_offs[:, None] + (HALF + hd)[None, :]
        a = _load_2d(p0, rm, km, MASK_R, MASK_K, 0.0).to(tl.float32)
        b = _load_2d(p1, rm, km, MASK_R, MASK_K, 0.0).to(tl.float32)
        o0 = out_ptr + out_offs[:, None] + hd[None, :]
        o1 = out_ptr + out_offs[:, None] + (HALF + hd)[None, :]
        _store_2d(o0, (a * c_2d - b * s_2d).to(otype), rm, km, MASK_R, MASK_K)
        _store_2d(o1, (b * c_2d + a * s_2d).to(otype), rm, km, MASK_R, MASK_K)


@triton.jit
def _rotate_heads(
    x_ptr,
    o_ptr,
    c,
    s,
    t0,
    n_tokens,
    sT,
    sH,
    oT,
    oH,
    NUM_H: tl.constexpr,
    H_TILE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_PAD: tl.constexpr,
    MODE: tl.constexpr,
    MASK_T: tl.constexpr,
):
    ROWS: tl.constexpr = BLOCK_T * H_TILE
    MASK_H: tl.constexpr = (NUM_H % H_TILE) != 0
    rlane = tl.arange(0, ROWS)
    tt, h_sub = t0 + (rlane // H_TILE), rlane % H_TILE
    c2 = tl.reshape(
        tl.broadcast_to(c[:, None, :], (BLOCK_T, H_TILE, HALF_PAD)), (ROWS, HALF_PAD)
    )
    s2 = tl.reshape(
        tl.broadcast_to(s[:, None, :], (BLOCK_T, H_TILE, HALF_PAD)), (ROWS, HALF_PAD)
    )
    for h0 in tl.static_range(0, NUM_H, H_TILE):
        hh = h0 + h_sub
        in_o = tt * sT + hh * sH
        out_o = tt * oT + hh * oH
        if MASK_T and MASK_H:
            rm = (tt < n_tokens) & (hh < NUM_H)
        elif MASK_T:
            rm = tt < n_tokens
        elif MASK_H:
            rm = hh < NUM_H
        else:
            rm = rlane >= 0
        _rotate_2d_tile(
            x_ptr,
            o_ptr,
            c2,
            s2,
            in_o,
            out_o,
            rm,
            ROWS,
            HEAD_DIM,
            HALF_PAD,
            MODE,
            MASK_T or MASK_H,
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
    HALF_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    Q_H_TILE: tl.constexpr,
    K_H_TILE: tl.constexpr,
    MODE: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_start = pid * tiles_per_core
    tile_end = tl.minimum(tile_start + tiles_per_core, n_t_tiles)
    if tile_start >= tile_end:
        return
    HALF: tl.constexpr = HEAD_DIM // 2
    MASK_K: tl.constexpr = HALF_PAD != HALF
    hd = tl.arange(0, HALF_PAD)
    km = hd < HALF
    tlane = tl.arange(0, BLOCK_T)

    for ti in _tle_lang.dsa.pipeline(tile_start, tile_end, 1, num_stages=2):
        t0 = ti * BLOCK_T
        offs_t = t0 + tlane
        mt = offs_t < n_tokens if HAS_TAIL else (tlane >= 0)
        if HAS_POS:
            pos = (
                tl.load(pos_ptr + offs_t * p_s, mask=mt, other=0)
                if HAS_TAIL
                else tl.load(pos_ptr + offs_t * p_s)
            )
        else:
            pos = offs_t % seq_len
        pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
        cp = cos_ptr + pos[:, None] * cos_sS + hd[None, :]
        sp = sin_ptr + pos[:, None] * sin_sS + hd[None, :]
        c = _load_2d(cp, mt, km, HAS_TAIL, MASK_K, 0.0).to(tl.float32)
        s = _load_2d(sp, mt, km, HAS_TAIL, MASK_K, 0.0).to(tl.float32)
        _rotate_heads(
            q_ptr,
            oq_ptr,
            c,
            s,
            t0,
            n_tokens,
            q_sT,
            q_sH,
            oq_sT,
            oq_sH,
            NUM_Q,
            Q_H_TILE,
            BLOCK_T,
            HEAD_DIM,
            HALF_PAD,
            MODE,
            HAS_TAIL,
        )
        _rotate_heads(
            k_ptr,
            ok_ptr,
            c,
            s,
            t0,
            n_tokens,
            k_sT,
            k_sH,
            ok_sT,
            ok_sH,
            NUM_K,
            K_H_TILE,
            BLOCK_T,
            HEAD_DIM,
            HALF_PAD,
            MODE,
            HAS_TAIL,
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
    HALF_PAD: tl.constexpr,
    H_TILE: tl.constexpr,
    MODE: tl.constexpr,
    HAS_POS: tl.constexpr,
):
    pid = tl.program_id(0)
    w_start = pid * work_per_core
    w_end = tl.minimum(w_start + work_per_core, total_work)
    if w_start >= w_end:
        return
    HALF: tl.constexpr = HEAD_DIM // 2
    Q_CHUNKS: tl.constexpr = (NUM_Q + H_TILE - 1) // H_TILE
    CHUNKS: tl.constexpr = Q_CHUNKS + (NUM_K + H_TILE - 1) // H_TILE
    hd = tl.arange(0, HALF_PAD)
    hlane = tl.arange(0, H_TILE)

    for w in _tle_lang.dsa.pipeline(w_start, w_end, 1, num_stages=2):
        t, c_idx = w // CHUNKS, w % CHUNKS
        pos = tl.load(pos_ptr + t * p_s) if HAS_POS else (t % seq_len)
        pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
        if HALF_PAD != HALF:
            km = hd < HALF
            c1 = tl.load(cos_ptr + pos * cos_sS + hd, mask=km, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + pos * sin_sS + hd, mask=km, other=0.0).to(tl.float32)
        else:
            c1 = tl.load(cos_ptr + pos * cos_sS + hd).to(tl.float32)
            s1 = tl.load(sin_ptr + pos * sin_sS + hd).to(tl.float32)
        c2 = tl.broadcast_to(c1[None, :], (H_TILE, HALF_PAD))
        s2 = tl.broadcast_to(s1[None, :], (H_TILE, HALF_PAD))
        if c_idx < Q_CHUNKS:
            h = c_idx * H_TILE + hlane
            _rotate_2d_tile(
                q_ptr,
                oq_ptr,
                c2,
                s2,
                t * q_sT + h * q_sH,
                t * oq_sT + h * oq_sH,
                h < NUM_Q,
                H_TILE,
                HEAD_DIM,
                HALF_PAD,
                MODE,
                (NUM_Q % H_TILE) != 0,
            )
        else:
            h = (c_idx - Q_CHUNKS) * H_TILE + hlane
            _rotate_2d_tile(
                k_ptr,
                ok_ptr,
                c2,
                s2,
                t * k_sT + h * k_sH,
                t * ok_sT + h * ok_sH,
                h < NUM_K,
                H_TILE,
                HEAD_DIM,
                HALF_PAD,
                MODE,
                (NUM_K % H_TILE) != 0,
            )


def _flatten_3d(q: torch.Tensor, k: torch.Tensor, position_ids: Optional[torch.Tensor]):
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
    if not _HAS_TLE_DSA or q.numel() == 0 or k.numel() == 0:
        return False
    if q.ndim not in (3, 4) or k.ndim != q.ndim:
        return False
    if q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        return False
    head_dim = q.shape[-1]
    if head_dim < 2 or head_dim % 2 != 0 or q.stride(-1) != 1 or k.stride(-1) != 1:
        return False
    if (
        cos.ndim != 2
        or cos.shape != sin.shape
        or cos.shape[1] * 2 != head_dim
        or cos.shape[0] == 0
        or cos.stride(1) != 1
        or sin.stride(1) != 1
    ):
        return False
    valid_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (
        q.dtype not in valid_dtypes
        or k.dtype != q.dtype
        or cos.dtype not in valid_dtypes
        or cos.dtype != sin.dtype
    ):
        return False
    if position_ids is None:
        if q.ndim != 4:
            return False
    elif position_ids.shape != q.shape[:-2] or position_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        return False
    if _flatten_3d(q, k, position_ids) is None:
        return False
    if rotary_interleaved and not _is_pow2(head_dim):
        return _can_pack_16bit_as_i32(q) and _can_pack_16bit_as_i32(k)
    return True


def _run_unified_ascend(q, k, cos, sin, position_ids, rotary_interleaved, inplace):
    q_shape, k_shape = q.shape, k.shape
    seq_len = q_shape[-3] if position_ids is None else 0
    q3, k3, p1 = _flatten_3d(q, k, position_ids)

    n_tokens, num_q, head_dim = q3.shape
    num_k = k3.shape[1]
    half = head_dim // 2
    half_pad = _pow2_ge(half)

    oq3 = (
        q3
        if inplace
        else torch.empty((n_tokens, num_q, head_dim), dtype=q.dtype, device=q.device)
    )
    ok3 = (
        k3
        if inplace
        else torch.empty((n_tokens, num_k, head_dim), dtype=k.dtype, device=k.device)
    )
    elem_bytes = q.element_size()

    if rotary_interleaved:
        if all(_can_pack_16bit_as_i32(t) for t in (q3, k3, oq3, ok3)):
            mode = (
                _MODE_INT_PACKED_BF16
                if q.dtype == torch.bfloat16
                else _MODE_INT_PACKED_FP16
            )
            q_arg, k_arg = _view_as_packed_i32(q3), _view_as_packed_i32(k3)
            oq_arg, ok_arg = _view_as_packed_i32(oq3), _view_as_packed_i32(ok3)
            tile_bytes = _UB_TILE_BYTES
        else:
            mode = _MODE_INT_UNPACKED
            q_arg, k_arg, oq_arg, ok_arg = q3, k3, oq3, ok3
            tile_bytes = _UB_TILE_BYTES // 2
    else:
        q_arg, k_arg, oq_arg, ok_arg = q3, k3, oq3, ok3
        aligned_half = (half * elem_bytes) % _UB_ALIGN_BYTES == 0
        mode = (
            _MODE_HALF_SLICE
            if (_is_pow2(head_dim) and aligned_half)
            else _MODE_HALF_SPLIT
        )
        tile_bytes = _UB_TILE_BYTES

    cores = _get_vector_cores(q.device)
    tile_rows = max(1, tile_bytes // (head_dim * elem_bytes))
    q_h_tile = min(_pow2_ge(num_q), max(1, tile_rows // 2))
    k_h_tile = min(_pow2_ge(num_k), max(1, tile_rows // 2))
    bt_ub = max(1, tile_rows // max(q_h_tile, k_h_tile))
    block_t = min(bt_ub, _pow2_le(max(1, n_tokens // (_TARGET_WAVES_PER_CORE * cores))))

    strides = (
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
    )
    common_kw = dict(
        NUM_Q=num_q,
        NUM_K=num_k,
        HEAD_DIM=head_dim,
        HALF_PAD=half_pad,
        MODE=mode,
        HAS_POS=(p1 is not None),
        multibuffer=True,
    )

    with torch_device_fn.device(q.device):
        if n_tokens < cores or block_t <= 1:
            h_tile = min(
                _pow2_ge(max(num_q, num_k)),
                max(1, _DECODE_CHUNK_BYTES // (head_dim * elem_bytes)),
                tile_rows,
            )
            if (
                h_tile == 1
                and tile_rows >= 2
                and mode in (_MODE_HALF_SLICE, _MODE_INT_UNPACKED)
            ):
                h_tile = 2
            chunks = (num_q + h_tile - 1) // h_tile + (num_k + h_tile - 1) // h_tile
            total_work = n_tokens * chunks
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
                *strides,
                work_per_core,
                total_work,
                H_TILE=h_tile,
                **common_kw,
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
                *strides,
                tiles_per_core,
                n_t_tiles,
                BLOCK_T=block_t,
                Q_H_TILE=q_h_tile,
                K_H_TILE=k_h_tile,
                HAS_TAIL=(n_tokens % block_t != 0),
                **common_kw,
            )

    return (q, k) if inplace else (oq3.view(q_shape), ok3.view(k_shape))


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
    logger.debug("GEMS_ASCEND APPLY_ROTARY_POS_EMB")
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
