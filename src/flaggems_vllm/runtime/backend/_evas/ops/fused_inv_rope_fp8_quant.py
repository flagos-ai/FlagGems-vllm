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

"""EVAS backend copy of ``fused_inv_rope_fp8_quant``.

The upstream implementation is kept verbatim except for the EVAS integer
contract and the dual-die path:

* EVAS has no i64 support at the kernel level, so the kernel index math uses
  i32 (the upstream ``tl.program_id(...).to(tl.int64)`` is dropped).
* ``positions`` is downcast to i32 at the op entry.  ``ev-rewrite-data-type``
  narrows the kernel parameter from ``memref<*xi64>`` to ``memref<*xi32>``,
  which reinterprets a 64-bit host buffer as 32-bit elements and mis-reads
  every token position unless the launcher already passes an i32 buffer.
* Dual die: the token axis is split across the two dies.  ``o`` and
  ``positions`` are already ``split_dim=0`` in dual-die mode, the outputs are
  allocated ``split_dim=1`` (the token axis of ``(groups, tokens, d)``), and
  ``cos_sin_cache`` is replicated because every token may gather any position.
"""

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.double_die import is_double_die_enabled
from flag_gems.runtime.backend._evas.utils.fp8 import float32_to_fp8e4m3_rne
from flag_gems.runtime.backend._evas.utils.readonly_data import prepare_shared_readonly

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.device_info import get_device_capability

from .._cast import cast_tensor

if torch_device_fn.is_available() and get_device_capability() >= (9, 0):
    SUPPORTED_FP8_DTYPE = torch.float8_e4m3fn
else:
    SUPPORTED_FP8_DTYPE = torch.float32


logger = logging.getLogger(__name__)


def _get_tma_aligned_size(size: int, align: int) -> int:
    return ((size + align - 1) // align) * align


@triton.jit
def _fused_inv_rope_fp8_quant_head_body(
    o_ptr,
    positions_ptr,
    cos_sin_cache_ptr,
    fp8_ptr,
    scale_ptr,
    token,
    pid_gh,
    heads_per_group: tl.constexpr,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    fp8_stride_group,
    fp8_stride_token,
    scale_stride_group,
    scale_stride_token,
    scale_stride_k,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    QUANT_GROUP_SIZE: tl.constexpr,
    CHUNKS_PER_HEAD: tl.constexpr,
    ROPE_START: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    TMA_ALIGNED_SCALES: tl.constexpr,
):
    """Inverse-RoPE + fp8 quant for one (token, head).

    ``token`` is the index inside the buffers this call addresses, so the same
    body serves the single-die kernel and either dual-die branch; callers pass
    their own base pointers and strides.
    """
    g = pid_gh // heads_per_group
    head_in_group = pid_gh % heads_per_group
    global_head = pid_gh
    qb_start = head_in_group * CHUNKS_PER_HEAD

    input_base = o_ptr + token * o_stride_token + global_head * o_stride_head

    HEAD_DIM: tl.constexpr = CHUNKS_PER_HEAD * QUANT_GROUP_SIZE
    ROPE_DIM: tl.constexpr = 2 * HALF_ROPE
    rope_abs_start: tl.constexpr = (CHUNKS_PER_HEAD - 1) * QUANT_GROUP_SIZE + ROPE_START
    pos = tl.load(positions_ptr + token)
    cache_base = cos_sin_cache_ptr + pos * cache_stride_pos

    FAST_CONTIG_ROPE: tl.constexpr = (ROPE_START == 0) or (ROPE_START == ROPE_DIM)

    if FAST_CONTIG_ROPE:
        # Zero-gather inverse RoPE + per-chunk FP8 quantization via contiguous DMA.
        rope_offs = tl.arange(0, ROPE_DIM)
        half_offs = tl.arange(0, HALF_ROPE)
        rope_raw = tl.load(input_base + rope_abs_start + rope_offs).to(tl.float32)
        even, odd = tl.split(tl.reshape(rope_raw, (HALF_ROPE, 2)))
        cos_h = tl.load(cache_base + half_offs)
        sin_h = tl.load(cache_base + HALF_ROPE + half_offs)
        rot_even = even * cos_h + odd * sin_h
        rot_odd = odd * cos_h - even * sin_h
        rope_rot = tl.reshape(tl.join(rot_even, rot_odd), (ROPE_DIM,))

        fp8_base = (
            fp8_ptr
            + g * fp8_stride_group
            + token * fp8_stride_token
            + qb_start * QUANT_GROUP_SIZE
        )
        chunk_offs = tl.arange(0, QUANT_GROUP_SIZE)
        packed_val = tl.zeros((), dtype=tl.int32)

        for c in tl.static_range(CHUNKS_PER_HEAD):
            c_base = c * QUANT_GROUP_SIZE
            if c < CHUNKS_PER_HEAD - 1:
                cx = tl.load(input_base + c_base + chunk_offs).to(tl.float32)
            elif ROPE_START == 0:
                cx = rope_rot
            else:
                last_nope = tl.load(input_base + c_base + rope_offs).to(tl.float32)
                cx = tl.reshape(
                    tl.trans(tl.join(last_nope, rope_rot)), (QUANT_GROUP_SIZE,)
                )

            c_absmax = tl.maximum(tl.max(tl.abs(cx), axis=0), eps)
            c_scale = c_absmax * (1.0 / fp8_max)
            if TMA_ALIGNED_SCALES:
                s_bits = tl.maximum(c_scale, 1e-10).to(tl.int32, bitcast=True)
                s_exp = (s_bits >> 23) & 0xFF
                s_has_mantissa = (s_bits & 0x7FFFFF) != 0
                scale_exp = s_exp + s_has_mantissa.to(tl.int32)
                c_scale = (scale_exp << 23).to(tl.float32, bitcast=True)
                packed_val = packed_val | ((scale_exp & 0xFF) << (c * 8))
            else:
                tl.store(
                    scale_ptr
                    + g * scale_stride_group
                    + token * scale_stride_token
                    + (qb_start + c) * scale_stride_k,
                    c_scale,
                )
            cx_quant = float32_to_fp8e4m3_rne(tl.clamp(cx / c_scale, -fp8_max, fp8_max))
            tl.store(fp8_base + c_base + chunk_offs, cx_quant)

        if TMA_ALIGNED_SCALES:
            scale_addr = (
                scale_ptr
                + g * scale_stride_group
                + token * scale_stride_token
                + head_in_group * scale_stride_k
            )
            tl.store(scale_addr, packed_val)
    else:
        offsets = tl.arange(0, HEAD_DIM)
        x = tl.load(input_base + offsets).to(tl.float32)

        is_rope = offsets >= rope_abs_start
        rope_local = offsets - rope_abs_start

        x_partner = tl.load(input_base + (offsets ^ 1), mask=is_rope, other=0.0).to(
            tl.float32
        )
        cs_idx = tl.maximum(rope_local >> 1, 0)
        cos_v = tl.load(cache_base + cs_idx, mask=is_rope, other=1.0)
        sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope, other=0.0)
        x_add = x * cos_v + x_partner * sin_v
        x_sub = x * cos_v - x_partner * sin_v
        is_even = (rope_local & 1) == 0
        rotated = tl.where(is_even, x_add, x_sub)
        x = tl.where(is_rope, rotated, x)

        x_2d = tl.reshape(tl.abs(x), (CHUNKS_PER_HEAD, QUANT_GROUP_SIZE))
        block_absmax = tl.maximum(tl.max(x_2d, axis=1), eps)
        scales = block_absmax * (1.0 / fp8_max)
        if TMA_ALIGNED_SCALES:
            s_bits = tl.maximum(scales, 1e-10).to(tl.int32, bitcast=True)
            s_exp = (s_bits >> 23) & 0xFF
            s_has_mantissa = (s_bits & 0x7FFFFF) != 0
            scale_exp = s_exp + s_has_mantissa.to(tl.int32)
            scales = (scale_exp << 23).to(tl.float32, bitcast=True)

        scales_exp = tl.reshape(
            tl.broadcast_to(
                tl.reshape(scales, (CHUNKS_PER_HEAD, 1)),
                (CHUNKS_PER_HEAD, QUANT_GROUP_SIZE),
            ),
            (HEAD_DIM,),
        )
        x_quant = float32_to_fp8e4m3_rne(tl.clamp(x / scales_exp, -fp8_max, fp8_max))

        fp8_base = (
            fp8_ptr
            + g * fp8_stride_group
            + token * fp8_stride_token
            + qb_start * QUANT_GROUP_SIZE
        )
        tl.store(fp8_base + offsets, x_quant)

        block_offsets = tl.arange(0, CHUNKS_PER_HEAD)
        qb_indices = qb_start + block_offsets
        if TMA_ALIGNED_SCALES:
            scale_bits = scales.to(tl.int32, bitcast=True)
            ue8m0_bytes = (scale_bits >> 23) & 0xFF
            packed_val = tl.sum(ue8m0_bytes << (block_offsets * 8))
            scale_addr = (
                scale_ptr
                + g * scale_stride_group
                + token * scale_stride_token
                + head_in_group * scale_stride_k
            )
            tl.store(scale_addr, packed_val)
        else:
            scale_addrs = (
                scale_ptr
                + g * scale_stride_group
                + token * scale_stride_token
                + qb_indices * scale_stride_k
            )
            tl.store(scale_addrs, scales)


@triton.jit
def _fused_inv_rope_fp8_quant_per_head(
    o_ptr,
    positions_ptr,
    cos_sin_cache_ptr,
    fp8_ptr,
    scale_ptr,
    num_tokens,
    heads_per_group: tl.constexpr,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    fp8_stride_group,
    fp8_stride_token,
    scale_stride_group,
    scale_stride_token,
    scale_stride_k,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    QUANT_GROUP_SIZE: tl.constexpr,
    CHUNKS_PER_HEAD: tl.constexpr,
    ROPE_START: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    TMA_ALIGNED_SCALES: tl.constexpr,
    HEADS_PER_PROG: tl.constexpr = 1,
):
    pid_gh_blk = tl.program_id(0)
    pid_token = tl.program_id(1)

    if pid_token >= num_tokens:
        # Padding program for the tma-aligned token tail: define the padded
        # scale rows, and nothing else.
        for hi in tl.static_range(HEADS_PER_PROG):
            pid_gh = pid_gh_blk * HEADS_PER_PROG + hi
            g = pid_gh // heads_per_group
            head_in_group = pid_gh % heads_per_group
            qb_start = head_in_group * CHUNKS_PER_HEAD
            if TMA_ALIGNED_SCALES:
                scale_addr = (
                    scale_ptr
                    + g * scale_stride_group
                    + pid_token * scale_stride_token
                    + head_in_group * scale_stride_k
                )
                tl.store(scale_addr, tl.zeros((), dtype=tl.int32))
            else:
                block_offsets = tl.arange(0, CHUNKS_PER_HEAD)
                qb_indices = qb_start + block_offsets
                scale_addrs = (
                    scale_ptr
                    + g * scale_stride_group
                    + pid_token * scale_stride_token
                    + qb_indices * scale_stride_k
                )
                tl.store(scale_addrs, tl.zeros((CHUNKS_PER_HEAD,), dtype=tl.float32))
        return

    for hi in tl.static_range(HEADS_PER_PROG):
        _fused_inv_rope_fp8_quant_head_body(
            o_ptr,
            positions_ptr,
            cos_sin_cache_ptr,
            fp8_ptr,
            scale_ptr,
            pid_token,
            pid_gh_blk * HEADS_PER_PROG + hi,
            heads_per_group=heads_per_group,
            o_stride_token=o_stride_token,
            o_stride_head=o_stride_head,
            cache_stride_pos=cache_stride_pos,
            fp8_stride_group=fp8_stride_group,
            fp8_stride_token=fp8_stride_token,
            scale_stride_group=scale_stride_group,
            scale_stride_token=scale_stride_token,
            scale_stride_k=scale_stride_k,
            fp8_max=fp8_max,
            eps=eps,
            QUANT_GROUP_SIZE=QUANT_GROUP_SIZE,
            CHUNKS_PER_HEAD=CHUNKS_PER_HEAD,
            ROPE_START=ROPE_START,
            HALF_ROPE=HALF_ROPE,
            TMA_ALIGNED_SCALES=TMA_ALIGNED_SCALES,
        )


@triton.jit
def _quant_tile_2d(
    x_2d,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    TMA_ALIGNED_SCALES: tl.constexpr,
):
    c_absmax = tl.maximum(tl.max(tl.abs(x_2d), axis=1), eps)
    c_scale = c_absmax * (1.0 / fp8_max)
    if TMA_ALIGNED_SCALES:
        s_bits = tl.maximum(c_scale, 1e-10).to(tl.int32, bitcast=True)
        s_exp = (s_bits >> 23) & 0xFF
        s_has_mantissa = (s_bits & 0x7FFFFF) != 0
        scale_exp = s_exp + s_has_mantissa.to(tl.int32)
        c_scale = (scale_exp << 23).to(tl.float32, bitcast=True)
    else:
        scale_exp = tl.zeros_like(c_scale).to(tl.int32)
    x_q = float32_to_fp8e4m3_rne(tl.clamp(x_2d / c_scale[:, None], -fp8_max, fp8_max))
    return x_q, c_scale, scale_exp


@triton.jit
def _fused_inv_rope_fp8_quant_tile_kernel(
    o_ptr,
    positions_ptr,
    cos_sin_cache_ptr,
    fp8_ptr,
    scale_ptr,
    num_tokens,
    heads_per_group: tl.constexpr,
    o_stride_token,
    o_stride_head,
    cache_stride_pos,
    fp8_stride_group,
    fp8_stride_token,
    scale_stride_group,
    scale_stride_token,
    scale_stride_k,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    TMA_ALIGNED_SCALES: tl.constexpr,
    HEADS_TILE: tl.constexpr,
):
    """Batched 2D DMA inverse-RoPE + FP8 group quant for HEAD_DIM=512, ROPE=64, QG=128."""
    pid_tile = tl.program_id(0)
    pid_token = tl.program_id(1)

    tiles_per_group: tl.constexpr = heads_per_group // HEADS_TILE
    g = pid_tile // tiles_per_group
    tile_in_group = pid_tile % tiles_per_group
    head_in_group_start = tile_in_group * HEADS_TILE
    global_head_start = pid_tile * HEADS_TILE
    h_offs = tl.arange(0, HEADS_TILE)

    if pid_token >= num_tokens:
        if TMA_ALIGNED_SCALES:
            scale_base = (
                g * scale_stride_group
                + pid_token * scale_stride_token
                + head_in_group_start * scale_stride_k
            )
            tl.store(
                scale_ptr + (scale_base + h_offs * scale_stride_k),
                tl.zeros((HEADS_TILE,), dtype=tl.int32),
            )
        else:
            c4 = tl.arange(0, 4)
            scale_base = (
                g * scale_stride_group
                + pid_token * scale_stride_token
                + head_in_group_start * 4 * scale_stride_k
            )
            tl.store(
                scale_ptr
                + (scale_base + (h_offs[:, None] * 4 + c4[None, :]) * scale_stride_k),
                tl.zeros((HEADS_TILE, 4), dtype=tl.float32),
            )
        return

    pos = tl.load(positions_ptr + pid_token)
    cache_base = pos * cache_stride_pos
    half_offs = tl.arange(0, 32)
    cos_h = tl.load(cos_sin_cache_ptr + (cache_base + half_offs))
    sin_h = tl.load(cos_sin_cache_ptr + (cache_base + 32 + half_offs))

    in_base = pid_token * o_stride_token + global_head_start * o_stride_head
    fp8_base = (
        g * fp8_stride_group + pid_token * fp8_stride_token + head_in_group_start * 512
    )
    col128 = tl.arange(0, 128)
    col64 = tl.arange(0, 64)

    # Chunk 0: cols 0..127
    x0 = tl.load(
        o_ptr + (in_base + h_offs[:, None] * o_stride_head + col128[None, :])
    ).to(tl.float32)
    q0, s0, e0 = _quant_tile_2d(x0, fp8_max, eps, TMA_ALIGNED_SCALES)
    tl.store(fp8_ptr + (fp8_base + h_offs[:, None] * 512 + col128[None, :]), q0)

    # Chunk 1: cols 128..255
    x1 = tl.load(
        o_ptr + ((in_base + 128) + h_offs[:, None] * o_stride_head + col128[None, :])
    ).to(tl.float32)
    q1, s1, e1 = _quant_tile_2d(x1, fp8_max, eps, TMA_ALIGNED_SCALES)
    tl.store(fp8_ptr + ((fp8_base + 128) + h_offs[:, None] * 512 + col128[None, :]), q1)

    # Chunk 2: cols 256..383
    x2 = tl.load(
        o_ptr + ((in_base + 256) + h_offs[:, None] * o_stride_head + col128[None, :])
    ).to(tl.float32)
    q2, s2, e2 = _quant_tile_2d(x2, fp8_max, eps, TMA_ALIGNED_SCALES)
    tl.store(fp8_ptr + ((fp8_base + 256) + h_offs[:, None] * 512 + col128[None, :]), q2)

    # Chunk 3: nope cols 384..447 + inverse-RoPE cols 448..511
    x3_nope = tl.load(
        o_ptr + ((in_base + 384) + h_offs[:, None] * o_stride_head + col64[None, :])
    ).to(tl.float32)
    x3_rope = tl.load(
        o_ptr + ((in_base + 448) + h_offs[:, None] * o_stride_head + col64[None, :])
    ).to(tl.float32)
    even_f, odd_f = tl.split(tl.reshape(x3_rope, (HEADS_TILE * 32, 2)))
    cos_rep = tl.reshape(
        tl.broadcast_to(cos_h[None, :], (HEADS_TILE, 32)), (HEADS_TILE * 32,)
    )
    sin_rep = tl.reshape(
        tl.broadcast_to(sin_h[None, :], (HEADS_TILE, 32)), (HEADS_TILE * 32,)
    )
    rot_even_f = even_f * cos_rep + odd_f * sin_rep
    rot_odd_f = odd_f * cos_rep - even_f * sin_rep
    rope_rot = tl.reshape(tl.join(rot_even_f, rot_odd_f), (HEADS_TILE, 64))

    c3_absmax = tl.maximum(
        tl.maximum(tl.max(tl.abs(x3_nope), axis=1), tl.max(tl.abs(rope_rot), axis=1)),
        eps,
    )
    s3 = c3_absmax * (1.0 / fp8_max)
    if TMA_ALIGNED_SCALES:
        s_bits = tl.maximum(s3, 1e-10).to(tl.int32, bitcast=True)
        s_exp = (s_bits >> 23) & 0xFF
        s_has_mantissa = (s_bits & 0x7FFFFF) != 0
        e3 = s_exp + s_has_mantissa.to(tl.int32)
        s3 = (e3 << 23).to(tl.float32, bitcast=True)
    else:
        e3 = tl.zeros((HEADS_TILE,), dtype=tl.int32)

    q3_nope = float32_to_fp8e4m3_rne(tl.clamp(x3_nope / s3[:, None], -fp8_max, fp8_max))
    q3_rope = float32_to_fp8e4m3_rne(
        tl.clamp(rope_rot / s3[:, None], -fp8_max, fp8_max)
    )
    tl.store(
        fp8_ptr + ((fp8_base + 384) + h_offs[:, None] * 512 + col64[None, :]), q3_nope
    )
    tl.store(
        fp8_ptr + ((fp8_base + 448) + h_offs[:, None] * 512 + col64[None, :]), q3_rope
    )

    if TMA_ALIGNED_SCALES:
        packed = (
            (e0 & 0xFF) | ((e1 & 0xFF) << 8) | ((e2 & 0xFF) << 16) | ((e3 & 0xFF) << 24)
        )
        scale_base = (
            g * scale_stride_group
            + pid_token * scale_stride_token
            + head_in_group_start * scale_stride_k
        )
        tl.store(scale_ptr + (scale_base + h_offs * scale_stride_k), packed)
    else:
        s_mat = tl.reshape(tl.join(tl.join(s0, s2), tl.join(s1, s3)), (HEADS_TILE, 4))
        c4 = tl.arange(0, 4)
        scale_base = (
            g * scale_stride_group
            + pid_token * scale_stride_token
            + head_in_group_start * 4 * scale_stride_k
        )
        tl.store(
            scale_ptr
            + (scale_base + (h_offs[:, None] * 4 + c4[None, :]) * scale_stride_k),
            s_mat,
        )


def fused_inv_rope_fp8_quant(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_groups: int,
    heads_per_group: int,
    nope_dim: int = 448,
    rope_dim: int = 64,
    quant_group_size: int = 128,
    eps: float = 1e-10,
    dtype: Optional[torch.dtype] = None,
    tma_aligned_scales: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Triton draft of DeepSeek-V4 fused inverse-RoPE + FP8 group quant.

    Args:
        o: [num_tokens, num_heads, head_dim]
        positions: [num_tokens]
        cos_sin_cache: [max_position, rope_dim] laid out as cos || sin

    Returns:
        o_fp8: [num_tokens, n_groups, heads_per_group * head_dim]
        o_scale: [num_tokens, n_groups, num_scale_blocks] or packed UE8M0 view
    """
    logger.debug("GEMS_EVAS FUSED_INV_ROPE_FP8_QUANT")

    fp8_dtype = SUPPORTED_FP8_DTYPE if dtype is None else dtype
    assert fp8_dtype == torch.float8_e4m3fn, "only torch.float8_e4m3fn is supported"
    assert o.ndim == 3, "`o` must be [num_tokens, num_heads, head_dim]"
    assert positions.ndim == 1, "`positions` must be 1D"
    assert cos_sin_cache.ndim == 2, "`cos_sin_cache` must be 2D"
    assert o.stride(-1) == 1, "head_dim must be contiguous"
    assert positions.shape[0] == o.shape[0], "positions and o token count mismatch"

    # EVAS: the kernel indexes `positions` with i32 elements.
    positions = cast_tensor(positions, torch.int32)

    num_tokens, num_heads, head_dim = o.shape
    assert num_heads == n_groups * heads_per_group
    assert head_dim == nope_dim + rope_dim
    assert head_dim % quant_group_size == 0
    assert nope_dim % quant_group_size == (quant_group_size - rope_dim)
    assert rope_dim % 2 == 0
    assert cos_sin_cache.shape[-1] == rope_dim
    assert cos_sin_cache.dtype == torch.float32
    cos_sin_cache = prepare_shared_readonly(cos_sin_cache, name="cos_sin_cache")

    chunks_per_head = head_dim // quant_group_size
    if tma_aligned_scales:
        assert (
            chunks_per_head <= 4
        ), "packed UE8M0 path currently expects at most 4 scale blocks per head"

    d = heads_per_group * head_dim
    num_scale_blocks = d // quant_group_size
    tma_aligned_t = _get_tma_aligned_size(num_tokens, 4)

    if tma_aligned_scales:
        scale_inner = (num_scale_blocks + 3) // 4
        scale_dtype = torch.int32
    else:
        scale_inner = num_scale_blocks
        scale_dtype = torch.float32

    finfo = torch.finfo(fp8_dtype)

    rope_start = nope_dim % quant_group_size
    use_tiled = (
        head_dim == 512
        and nope_dim == 448
        and rope_dim == 64
        and quant_group_size == 128
        and chunks_per_head == 4
        and rope_start == 64
        and num_tokens >= 8
        and heads_per_group >= 8
        and heads_per_group % 8 == 0
    )
    heads_tile = (
        16 if (use_tiled and num_tokens >= 32 and heads_per_group % 16 == 0) else 8
    )

    if is_double_die_enabled():
        work_tokens = max(num_tokens, 2)
        fp8_q = torch.ops.lpu.empty_with_format(
            [n_groups, work_tokens, d],
            dtype=fp8_dtype,
            device=o.device,
            split_dim=1,
        )
        scale = torch.ops.lpu.empty_with_format(
            [n_groups, work_tokens, scale_inner],
            dtype=scale_dtype,
            device=o.device,
            split_dim=1,
        )
        if num_tokens > 0:
            if use_tiled:
                grid = (n_groups * (heads_per_group // heads_tile), num_tokens)
                _fused_inv_rope_fp8_quant_tile_kernel[grid](
                    o,
                    positions,
                    cos_sin_cache,
                    fp8_q,
                    scale,
                    num_tokens,
                    heads_per_group=heads_per_group,
                    o_stride_token=o.stride(0),
                    o_stride_head=o.stride(1),
                    cache_stride_pos=cos_sin_cache.stride(0),
                    fp8_stride_group=fp8_q.stride(0),
                    fp8_stride_token=fp8_q.stride(1),
                    scale_stride_group=scale.stride(0),
                    scale_stride_token=scale.stride(1),
                    scale_stride_k=scale.stride(2),
                    fp8_max=finfo.max,
                    eps=eps,
                    TMA_ALIGNED_SCALES=tma_aligned_scales,
                    HEADS_TILE=heads_tile,
                    num_warps=1,
                    num_stages=1,
                )
            else:
                grid = (n_groups * heads_per_group, num_tokens)
                _fused_inv_rope_fp8_quant_per_head[grid](
                    o,
                    positions,
                    cos_sin_cache,
                    fp8_q,
                    scale,
                    num_tokens,
                    heads_per_group=heads_per_group,
                    o_stride_token=o.stride(0),
                    o_stride_head=o.stride(1),
                    cache_stride_pos=cos_sin_cache.stride(0),
                    fp8_stride_group=fp8_q.stride(0),
                    fp8_stride_token=fp8_q.stride(1),
                    scale_stride_group=scale.stride(0),
                    scale_stride_token=scale.stride(1),
                    scale_stride_k=scale.stride(2),
                    fp8_max=finfo.max,
                    eps=eps,
                    QUANT_GROUP_SIZE=quant_group_size,
                    CHUNKS_PER_HEAD=chunks_per_head,
                    ROPE_START=rope_start,
                    HALF_ROPE=rope_dim // 2,
                    TMA_ALIGNED_SCALES=tma_aligned_scales,
                    HEADS_PER_PROG=1,
                    num_warps=1,
                    num_stages=1,
                )
        if num_tokens < 2:
            fp8_q = fp8_q[:, :num_tokens, :]
            scale = scale[:, :num_tokens, :]
        return fp8_q.transpose(0, 1), scale.transpose(0, 1)

    fp8_q = torch.empty((n_groups, num_tokens, d), dtype=fp8_dtype, device=o.device)
    scale_buf = torch.empty(
        (n_groups, scale_inner, tma_aligned_t),
        dtype=scale_dtype,
        device=o.device,
    )

    if use_tiled:
        grid = (n_groups * (heads_per_group // heads_tile), tma_aligned_t)
        _fused_inv_rope_fp8_quant_tile_kernel[grid](
            o,
            positions,
            cos_sin_cache,
            fp8_q,
            scale_buf,
            num_tokens,
            heads_per_group=heads_per_group,
            o_stride_token=o.stride(0),
            o_stride_head=o.stride(1),
            cache_stride_pos=cos_sin_cache.stride(0),
            fp8_stride_group=fp8_q.stride(0),
            fp8_stride_token=fp8_q.stride(1),
            scale_stride_group=scale_buf.stride(0),
            scale_stride_token=scale_buf.stride(2),
            scale_stride_k=scale_buf.stride(1),
            fp8_max=finfo.max,
            eps=eps,
            TMA_ALIGNED_SCALES=tma_aligned_scales,
            HEADS_TILE=heads_tile,
            num_warps=1,
            num_stages=1,
        )
    else:
        grid = (n_groups * heads_per_group, tma_aligned_t)
        _fused_inv_rope_fp8_quant_per_head[grid](
            o,
            positions,
            cos_sin_cache,
            fp8_q,
            scale_buf,
            num_tokens,
            heads_per_group=heads_per_group,
            o_stride_token=o.stride(0),
            o_stride_head=o.stride(1),
            cache_stride_pos=cos_sin_cache.stride(0),
            fp8_stride_group=fp8_q.stride(0),
            fp8_stride_token=fp8_q.stride(1),
            scale_stride_group=scale_buf.stride(0),
            scale_stride_token=scale_buf.stride(2),
            scale_stride_k=scale_buf.stride(1),
            fp8_max=finfo.max,
            eps=eps,
            QUANT_GROUP_SIZE=quant_group_size,
            CHUNKS_PER_HEAD=chunks_per_head,
            ROPE_START=rope_start,
            HALF_ROPE=rope_dim // 2,
            TMA_ALIGNED_SCALES=tma_aligned_scales,
            HEADS_PER_PROG=1,
            num_warps=1,
            num_stages=1,
        )

    scale = scale_buf[:, :, :num_tokens].permute(0, 2, 1)
    return fp8_q.transpose(0, 1), scale.transpose(0, 1)
