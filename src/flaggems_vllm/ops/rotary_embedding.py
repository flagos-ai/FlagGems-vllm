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

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import device, torch_device_fn
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils import triton_lang_extension as ext
from flaggems_vllm.utils.triton_version_utils import has_tle_range_reorder

logger = logging.getLogger(__name__)

_IS_MTHREADS = tl.constexpr(device.vendor_name == "mthreads")
if _IS_MTHREADS.value:
    from triton.language.extra.musa import libdevice as musa_libdevice
else:
    musa_libdevice = None

# FlagTree reorder-loop-loads: `tle.range(..., loop_unroll_factor=8, reorder=True)`
# issues the loads of eight heads before the first head's compute. The head loop
# is latency bound (two 64..128-element loads per head, one program per token).
# With CUDA graphs on H20 (bf16, out of place, bit-identical) the hint with
# num_warps=1 is 1.5-3.2x faster than the default launch. num_warps=1 alone gives
# 1.5-1.8x from 2048 tokens up and nothing below that; the hint alone gives
# 1.1-1.9x there and 2.2-2.6x with 256 tokens or fewer.
if has_tle_range_reorder(3, 6, 0):
    import triton.experimental.tle.language as tle

    _HAS_REORDER_LOOP_LOADS = True
else:
    tle = None
    _HAS_REORDER_LOOP_LOADS = False


def _head_loop_warps(n_tokens, padded_head_dim):
    """num_warps of the head loop, or None to keep the default launch configuration.

    num_warps=1 helps on its own, but only the hint is a FlagTree feature, so upstream
    Triton keeps its current launch configuration. Measured on H20 with CUDA graphs, with
    head_dim 128 and up to 128 tokens 2 warps are 7-9% faster than 1 (in and out of place);
    from 256 tokens up 1 warp is as fast or faster, and at head_dim 64 the two are within
    4%, so 1 warp stays there.
    """
    if not _HAS_REORDER_LOOP_LOADS:
        return None
    return 2 if padded_head_dim >= 128 and n_tokens <= 128 else 1


@triton.jit
def _rope_multiply_add(x, cos, rotated_x, sin):
    if _IS_MTHREADS and (x.dtype == tl.float16 or x.dtype == tl.bfloat16):
        # The two RoPE layouts can pick different FP32 rounding on MUSA.
        return musa_libdevice.fma_rn(
            x.to(tl.float32), cos, rotated_x.to(tl.float32) * sin
        )
    return x * cos + rotated_x * sin


@triton.jit
def _rope_head(
    src_ptr,
    dst_ptr,
    off_h,
    src_stride_h,
    src_stride_d,
    dst_stride_h,
    dst_stride_d,
    ordered_block,
    rotated_block,
    mask,
    cos,
    sin,
):
    ordered_cols = off_h * src_stride_h + (ordered_block * src_stride_d)
    rotated_cols = off_h * src_stride_h + (rotated_block * src_stride_d)
    x = tl.load(src_ptr + ordered_cols, mask=mask, other=0.0)
    rotated_x = tl.load(src_ptr + rotated_cols, mask=mask, other=0.0)
    y = _rope_multiply_add(x, cos, rotated_x, sin)
    tl.store(
        dst_ptr + off_h * dst_stride_h + (ordered_block * dst_stride_d), y, mask=mask
    )


@libentry()
@triton.jit
def apply_rotary_pos_emb_kernel(
    oq_ptr,
    ok_ptr,
    q_ptr,  # (n_tokens, q_heads, head_dim)
    k_ptr,  # (n_tokens, k_heads, head_dim)
    cos_ptr,  # (max_seq_len, dim // 2)
    sin_ptr,  # (max_seq_len, dim // 2)
    pos_ptr,  # (n_tokens, )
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
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    seq_len,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    MAX_POSITION_EMBEDDINGS: tl.constexpr,
    REORDER_HEAD_LOOP: tl.constexpr,
):
    s_id = ext.program_id(0)

    if pos_ptr is None:
        pos_id = s_id % seq_len
    else:
        pos_ptr += s_id * p_stride_s
        pos_id = tl.load(pos_ptr)
    cos_ptr += pos_id * cos_stride_s
    sin_ptr += pos_id * sin_stride_s

    # note: set TRITON_DEBUG=1 to enable this check
    tl.device_assert(pos_id < MAX_POSITION_EMBEDDINGS, "position id out of bound")

    ordered_block = tl.arange(0, PADDED_HEAD_DIM)
    mask = ordered_block < HEAD_DIM
    if ROTARY_INTERLEAVED:
        odd_mask = ordered_block % 2 == 0
        rotated_block = tl.where(odd_mask, ordered_block + 1, ordered_block - 1)
        sin_cos_block = ordered_block // 2
        cos = tl.load(cos_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.where(odd_mask, -sin, sin)
    else:
        rotated_block = (ordered_block + HEAD_DIM // 2) % HEAD_DIM
        sin_cos_block = ordered_block % (HEAD_DIM // 2)
        cos = tl.load(cos_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.where(rotated_block < HEAD_DIM // 2, sin, -sin)

    oq_ptr += s_id * oq_stride_s
    q_ptr += s_id * q_stride_s

    if REORDER_HEAD_LOOP:
        for off_h in tle.range(0, NUM_Q_HEADS, loop_unroll_factor=8, reorder=True):
            _rope_head(
                q_ptr,
                oq_ptr,
                off_h,
                q_stride_h,
                q_stride_d,
                oq_stride_h,
                oq_stride_d,
                ordered_block,
                rotated_block,
                mask,
                cos,
                sin,
            )
    else:
        # Without the hint this is the original loop, so such builds compile what they did.
        for off_h in range(0, NUM_Q_HEADS):
            ordered_cols = off_h * q_stride_h + (ordered_block * q_stride_d)
            rotated_cols = off_h * q_stride_h + (rotated_block * q_stride_d)
            output_offs = off_h * oq_stride_h + (ordered_block * oq_stride_d)

            q = tl.load(q_ptr + ordered_cols, mask=mask, other=0.0)
            rotated_q = tl.load(q_ptr + rotated_cols, mask=mask, other=0.0)
            y = _rope_multiply_add(q, cos, rotated_q, sin)
            tl.store(oq_ptr + output_offs, y, mask=mask)

    ok_ptr += s_id * ok_stride_s
    k_ptr += s_id * k_stride_s

    if REORDER_HEAD_LOOP:
        for off_h in tle.range(0, NUM_K_HEADS, loop_unroll_factor=8, reorder=True):
            _rope_head(
                k_ptr,
                ok_ptr,
                off_h,
                k_stride_h,
                k_stride_d,
                ok_stride_h,
                ok_stride_d,
                ordered_block,
                rotated_block,
                mask,
                cos,
                sin,
            )
    else:
        for off_h in range(0, NUM_K_HEADS):
            ordered_cols = off_h * k_stride_h + (ordered_block * k_stride_d)
            rotated_cols = off_h * k_stride_h + (rotated_block * k_stride_d)
            output_offs = off_h * ok_stride_h + (ordered_block * ok_stride_d)

            k = tl.load(k_ptr + ordered_cols, mask=mask, other=0.0)
            rotated_k = tl.load(k_ptr + rotated_cols, mask=mask, other=0.0)
            y = _rope_multiply_add(k, cos, rotated_k, sin)
            tl.store(ok_ptr + output_offs, y, mask=mask)


@triton.jit
def _rope_pair_inplace(first_ptr, second_ptr, mask, cos, sin):
    # Each lane loads both original elements of a pair before writing either.
    x = tl.load(first_ptr, mask=mask, other=0.0)
    y = tl.load(second_ptr, mask=mask, other=0.0)
    first_out = _rope_multiply_add(x, cos, y, -sin)
    second_out = _rope_multiply_add(y, cos, x, sin)
    tl.store(first_ptr, first_out, mask=mask)
    tl.store(second_ptr, second_out, mask=mask)


@triton.jit
def _rope_head_inplace(ptr, off_h, stride_h, stride_d, first, second, mask, cos, sin):
    head_ptr = ptr + off_h * stride_h
    _rope_pair_inplace(
        head_ptr + first * stride_d, head_ptr + second * stride_d, mask, cos, sin
    )


@triton.jit
def _rope_head_tiles_inplace(
    ptr,
    stride_h,
    stride_d,
    first,
    second,
    pair_mask,
    cos,
    sin,
    NUM_HEADS: tl.constexpr,
    HEADS_PER_TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
    PACKED_INTERLEAVED: tl.constexpr,
):
    for head_start in range(0, NUM_HEADS, HEADS_PER_TILE):
        heads = head_start + tl.arange(0, HEADS_PER_TILE)
        head_ptrs = ptr + heads[:, None] * stride_h
        head_mask = heads[:, None] < NUM_HEADS

        if PACKED_INTERLEAVED:
            # Load and store adjacent elements together for contiguous heads.
            cols = tl.arange(0, PADDED_HEAD_DIM)
            ptrs = head_ptrs + cols[None, :] * stride_d
            mask = head_mask & (cols[None, :] < HEAD_DIM)
            values = tl.load(ptrs, mask=mask, other=0.0)
            x, y = tl.split(values.reshape((HEADS_PER_TILE, PADDED_HEAD_DIM // 2, 2)))
            first_out = _rope_multiply_add(x, cos[None, :], y, -sin[None, :])
            second_out = _rope_multiply_add(y, cos[None, :], x, sin[None, :])
            tl.store(ptrs, tl.interleave(first_out, second_out), mask=mask)
        else:
            _rope_pair_inplace(
                head_ptrs + first[None, :] * stride_d,
                head_ptrs + second[None, :] * stride_d,
                head_mask & pair_mask[None, :],
                cos[None, :],
                sin[None, :],
            )


@libentry()
@triton.jit
def apply_rotary_pos_emb_inplace_kernel(
    q_ptr,  # (n_tokens, q_heads, head_dim)
    k_ptr,  # (n_tokens, k_heads, head_dim)
    cos_ptr,  # (max_seq_len, dim // 2)
    sin_ptr,  # (max_seq_len, dim // 2)
    pos_ptr,  # (n_tokens, )
    q_stride_s,
    q_stride_h,
    q_stride_d,
    k_stride_s,
    k_stride_h,
    k_stride_d,
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    seq_len,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    MAX_POSITION_EMBEDDINGS: tl.constexpr,
    REORDER_HEAD_LOOP: tl.constexpr,
    Q_HEADS_PER_TILE: tl.constexpr,
    K_HEADS_PER_TILE: tl.constexpr,
):
    s_id = ext.program_id(0)

    if pos_ptr is None:
        pos_id = s_id % seq_len
    else:
        pos_ptr += s_id * p_stride_s
        pos_id = tl.load(pos_ptr)
    cos_ptr += pos_id * cos_stride_s
    sin_ptr += pos_id * sin_stride_s

    # note: set TRITON_DEBUG=1 to enable this check
    tl.device_assert(pos_id < MAX_POSITION_EMBEDDINGS, "position id out of bound")

    pair = tl.arange(0, PADDED_HEAD_DIM // 2)
    mask = pair < HEAD_DIM // 2
    if ROTARY_INTERLEAVED:
        first = pair * 2
        second = first + 1
    else:
        first = pair
        second = pair + HEAD_DIM // 2
    cos = tl.load(cos_ptr + pair, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + pair, mask=mask, other=0.0).to(tl.float32)

    q_ptr += s_id * q_stride_s
    k_ptr += s_id * k_stride_s

    if REORDER_HEAD_LOOP:
        for off_h in tle.range(0, NUM_Q_HEADS, loop_unroll_factor=8, reorder=True):
            _rope_head_inplace(
                q_ptr, off_h, q_stride_h, q_stride_d, first, second, mask, cos, sin
            )
        for off_h in tle.range(0, NUM_K_HEADS, loop_unroll_factor=8, reorder=True):
            _rope_head_inplace(
                k_ptr, off_h, k_stride_h, k_stride_d, first, second, mask, cos, sin
            )
    else:
        packed_interleaved: tl.constexpr = ROTARY_INTERLEAVED and (
            NUM_Q_HEADS > 1 or NUM_K_HEADS > 1
        )
        _rope_head_tiles_inplace(
            q_ptr,
            q_stride_h,
            q_stride_d,
            first,
            second,
            mask,
            cos,
            sin,
            NUM_Q_HEADS,
            Q_HEADS_PER_TILE,
            HEAD_DIM,
            PADDED_HEAD_DIM,
            packed_interleaved,
        )
        _rope_head_tiles_inplace(
            k_ptr,
            k_stride_h,
            k_stride_d,
            first,
            second,
            mask,
            cos,
            sin,
            NUM_K_HEADS,
            K_HEADS_PER_TILE,
            HEAD_DIM,
            PADDED_HEAD_DIM,
            packed_interleaved,
        )


@triton.jit
def _musa_rotate_pairs(src, dst, offsets, out_offsets, cos, sin, HEADS: tl.constexpr):
    x = tl.load(src + offsets)
    even, odd = tl.split(tl.reshape(x, (HEADS, 32, 2)))
    a = _rope_multiply_add(even, cos, -odd, sin)
    b = _rope_multiply_add(odd, cos, even, sin)
    tl.store(dst + out_offsets, tl.reshape(tl.join(a, b), (HEADS, 64)))


@libentry()
@triton.jit
def _musa_interleaved_kernel(
    Q, K, C, S, P, OQ, OK, qs, qh, ks, cs, ss, limit, HEADS: tl.constexpr
):
    # Split the 16 query heads across programs. Only tile zero owns K.
    tile = ext.program_id(0)
    row = ext.program_id(1)
    pos = tl.load(P + row)
    tl.device_assert(pos < limit, "position id out of bound")
    idx = tl.arange(0, 32)[None, :]
    cos = tl.load(C + pos * cs + idx).to(tl.float32)
    sin = tl.load(S + pos * ss + idx).to(tl.float32)
    heads = tile * HEADS + tl.arange(0, HEADS)[:, None]
    cols = tl.arange(0, 64)[None, :]
    _musa_rotate_pairs(
        Q,
        OQ,
        row * qs + heads * qh + cols,
        (row * 16 + heads) * 64 + cols,
        cos,
        sin,
        HEADS,
    )
    if tile == 0:
        _musa_rotate_pairs(K, OK, row * ks + cols, row * 64 + cols, cos, sin, 1)


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    """
    Apply rotary position embedding to q and k

    Args:
        q: (*, q_heads, head_dim)
        k: (*, k_heads, head_dim)
        cos: (max_seq_len, head_dim // 2)
        sin: (max_seq_len, head_dim // 2)
        position_ids: (*, ), optional, position ids for each token
        rotary_interleaved: whether the head_dim is rotated in an interleaved way

    Returns:
        q_embed: (*, q_heads, head_dim)
        k_embed: (*, k_heads, head_dim)
    """
    logger.debug("GEMS ROTARY_POS_EMBEDDING")
    assert (
        k.shape[-1] == q.shape[-1]
    ), f"q and k must have the same last dimension, got {q.shape} and {k.shape}"
    assert (
        cos.shape[-1] == sin.shape[-1]
    ), f"cos and sin must have the same last dimension, got {cos.shape} and {sin.shape}"
    assert (
        cos.shape[-1] * 2 == q.shape[-1]
    ), f"cos/sin dim must be half of q/k dim, got {cos.shape} and {q.shape}"
    assert cos.stride(-1) == 1, "cos must be contiguous at the last dimension"
    assert sin.stride(-1) == 1, "sin must be contiguous at the last dimension"

    q_shape = q.shape
    k_shape = k.shape

    assert (
        q.shape[:-2] == k.shape[:-2]
    ), f"q and k must have the same length, got {q.shape[:-2]} and {k.shape[:-2]}"
    if position_ids is None:
        assert (
            len(q.shape) == 4
        ), f"q must have 4 dimensions if position_ids is not provided, got {q.shape}"
        seq_len = q.shape[-3]
    else:
        assert (
            position_ids.shape == q.shape[:-2]
        ), f"position_ids must have the same length as q, got {position_ids.shape} and {q.shape[:-2]}"

        position_ids = position_ids.view(-1)
        seq_len = None

    q = q.view(-1, q.shape[-2], q.shape[-1])
    k = k.view(-1, k.shape[-2], k.shape[-1])

    n_tokens, q_heads, head_dim = q.shape

    # The block size must be the next power of two, sometimes we need to pad it.
    padded_head_dim = max(triton.next_power_of_2(head_dim), 16)

    warps = _head_loop_warps(n_tokens, padded_head_dim)
    launch_options = {} if warps is None else {"num_warps": warps}

    if inplace:
        # Bound the working set for wide heads while processing small heads together.
        max_heads_per_tile = min(8, max(1, 1024 // padded_head_dim))
        q_heads_per_tile = min(triton.next_power_of_2(q_heads), max_heads_per_tile)
        k_heads_per_tile = min(triton.next_power_of_2(k.shape[-2]), max_heads_per_tile)
        grid = (n_tokens,)
        with torch_device_fn.device(q.device):
            apply_rotary_pos_emb_inplace_kernel[grid](
                q,
                k,
                cos,
                sin,
                position_ids,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                position_ids.stride(0) if position_ids is not None else 0,
                cos.stride(0),
                sin.stride(0),
                seq_len,
                q.shape[-2],
                k.shape[-2],
                head_dim,
                padded_head_dim,
                rotary_interleaved,
                MAX_POSITION_EMBEDDINGS=cos.shape[0],
                REORDER_HEAD_LOOP=_HAS_REORDER_LOOP_LOADS,
                Q_HEADS_PER_TILE=q_heads_per_tile,
                K_HEADS_PER_TILE=k_heads_per_tile,
                **launch_options,
            )
        return q.view(q_shape), k.view(k_shape)
    # If not inplace, we need to create new tensors for q_embed and k_embed
    else:
        q_embed = torch.empty_like(q)
        k_embed = torch.empty_like(k)
        # Parallelize the short interleaved head loop. For longer inputs
        # the token grid already provides enough parallelism.
        if (
            _IS_MTHREADS.value
            and rotary_interleaved
            and 0 < n_tokens <= 256
            and (q_heads, k.shape[1], head_dim) == (16, 1, 64)
            and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and position_ids is not None
            and position_ids.dtype in (torch.int32, torch.int64)
            and position_ids.is_contiguous()
            and q.stride(2) == k.stride(2) == 1
            and q_embed.is_contiguous()
            and k_embed.is_contiguous()
        ):
            with torch_device_fn.device(q.device):
                _musa_interleaved_kernel[(4, n_tokens)](
                    q,
                    k,
                    cos,
                    sin,
                    position_ids,
                    q_embed,
                    k_embed,
                    q.stride(0),
                    q.stride(1),
                    k.stride(0),
                    cos.stride(0),
                    sin.stride(0),
                    cos.shape[0],
                    HEADS=4,
                    num_warps=4,
                    num_stages=1,
                )
            return q_embed.view(q_shape), k_embed.view(k_shape)

        grid = (n_tokens,)
        with torch_device_fn.device(q_embed.device):
            apply_rotary_pos_emb_kernel[grid](
                q_embed,
                k_embed,
                q,
                k,
                cos,
                sin,
                position_ids,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                q_embed.stride(0),
                q_embed.stride(1),
                q_embed.stride(2),
                k_embed.stride(0),
                k_embed.stride(1),
                k_embed.stride(2),
                position_ids.stride(0) if position_ids is not None else 0,
                cos.stride(0),
                sin.stride(0),
                seq_len,
                q.shape[-2],
                k.shape[-2],
                head_dim,
                padded_head_dim,
                rotary_interleaved,
                MAX_POSITION_EMBEDDINGS=cos.shape[0],
                REORDER_HEAD_LOOP=_HAS_REORDER_LOOP_LOADS,
                **launch_options,
            )
        q_embed = q_embed.view(q_shape)
        k_embed = k_embed.view(k_shape)
        return q_embed, k_embed
