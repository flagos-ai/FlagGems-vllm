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

import os

import torch
import triton
import triton.language as tl

_DEFAULT_SPLIT_MIN_Q_ROWS = 8192
_GRID_TARGET = 48
_HEAD_DIM = 512
_ROPE_DIM = 64
_FP8_MAX = 448.0


def _index_word_stride() -> int:
    # GCU Triton int64 loads mis-read; int32 word view uses stride 2 with the int64 gate on, 1 off.
    return 2 if os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64") == "1" else 1


def _index_words(indices: torch.Tensor):
    if indices.dtype == torch.int64:
        return indices.contiguous().view(torch.int32), _index_word_stride()
    return indices, 1


@triton.jit
def _process_q_row(
    q_ptr,
    q_fp8_ptr,
    pos_words_ptr,
    cos_sin_cache_ptr,
    row,
    eps,
    pos_word_stride,
    q_scale,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    NO_ROPE_OFFSET: tl.constexpr,
    FP8_MAX: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
):
    offs = tl.arange(0, HEAD_DIM)
    nope_cols = offs < NO_ROPE_OFFSET
    half_idx = tl.arange(0, HALF_ROPE_DIM)
    even_idx = NO_ROPE_OFFSET + 2 * half_idx
    odd_idx = even_idx + 1

    row_off = row.to(tl.int64) * HEAD_DIM
    x = tl.load(q_ptr + row_off + offs).to(tl.float32)
    ev = tl.load(q_ptr + row_off + even_idx).to(tl.float32)
    od = tl.load(q_ptr + row_off + odd_idx).to(tl.float32)

    token = row // H
    pos = tl.load(pos_words_ptr + token * pos_word_stride).to(tl.int64)
    cs_base = cos_sin_cache_ptr + pos * ROPE_DIM
    cos_v = tl.load(cs_base + half_idx)
    sin_v = tl.load(cs_base + half_idx + HALF_ROPE_DIM)

    if APPLY_Q_NORM:
        rstd = tl.rsqrt(tl.sum(x * x) * (1.0 / HEAD_DIM) + eps)
        x = x * rstd
        ev = ev * rstd
        od = od * rstd

    out_nope = tl.clamp(x * q_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(q_fp8_ptr + row_off + offs, out_nope, mask=nope_cols)
    rot_e = tl.clamp((ev * cos_v - od * sin_v) * q_scale, -FP8_MAX, FP8_MAX).to(
        tl.float8e4nv
    )
    rot_o = tl.clamp((od * cos_v + ev * sin_v) * q_scale, -FP8_MAX, FP8_MAX).to(
        tl.float8e4nv
    )
    tl.store(q_fp8_ptr + row_off + even_idx, rot_e)
    tl.store(q_fp8_ptr + row_off + odd_idx, rot_o)


@triton.jit
def _process_kv_row(
    kv_ptr,
    k_cache_ptr,
    pos_words_ptr,
    cos_sin_cache_ptr,
    token,
    sm,
    pos_word_stride,
    kv_scale,
    k_cache_stride0,
    k_cache_stride1,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    NO_ROPE_OFFSET: tl.constexpr,
    FP8_MAX: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    CACHE_BLOCK_IS_POW2: tl.constexpr,
    LOG2_CACHE_BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, HEAD_DIM)
    nope_cols = offs < NO_ROPE_OFFSET
    half_idx = tl.arange(0, HALF_ROPE_DIM)
    even_idx = NO_ROPE_OFFSET + 2 * half_idx
    odd_idx = even_idx + 1

    kv_off = token.to(tl.int64) * HEAD_DIM
    x = tl.load(kv_ptr + kv_off + offs).to(tl.float32)
    ev = tl.load(kv_ptr + kv_off + even_idx).to(tl.float32)
    od = tl.load(kv_ptr + kv_off + odd_idx).to(tl.float32)

    slot64 = sm.to(tl.int64)
    if CACHE_BLOCK_IS_POW2:
        page = slot64 >> LOG2_CACHE_BLOCK_SIZE
        page_off = slot64 & (CACHE_BLOCK_SIZE - 1)
    else:
        page = slot64 // CACHE_BLOCK_SIZE
        page_off = slot64 % CACHE_BLOCK_SIZE
    k_off = page * k_cache_stride0 + page_off * k_cache_stride1
    k_row = k_cache_ptr + k_off

    pos = tl.load(pos_words_ptr + token * pos_word_stride).to(tl.int64)
    cs_base = cos_sin_cache_ptr + pos * ROPE_DIM
    cos_v = tl.load(cs_base + half_idx)
    sin_v = tl.load(cs_base + half_idx + HALF_ROPE_DIM)

    out_nope = tl.clamp(x * kv_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(k_row + offs, out_nope, mask=nope_cols)
    rot_e = tl.clamp((ev * cos_v - od * sin_v) * kv_scale, -FP8_MAX, FP8_MAX).to(
        tl.float8e4nv
    )
    rot_o = tl.clamp((od * cos_v + ev * sin_v) * kv_scale, -FP8_MAX, FP8_MAX).to(
        tl.float8e4nv
    )
    tl.store(k_row + even_idx, rot_e)
    tl.store(k_row + odd_idx, rot_o)


@triton.jit
def _merged_kernel(
    q_ptr,
    kv_ptr,
    slot_words_ptr,
    pos_words_ptr,
    cos_sin_cache_ptr,
    fp8_scale_ptr,
    q_fp8_scale_inv_ptr,
    q_fp8_ptr,
    k_cache_ptr,
    N,
    num_tokens_insert,
    num_progs,
    eps,
    k_cache_stride0,
    k_cache_stride1,
    slot_word_stride,
    pos_word_stride,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    NO_ROPE_OFFSET: tl.constexpr,
    FP8_MAX: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    CACHE_BLOCK_IS_POW2: tl.constexpr,
    LOG2_CACHE_BLOCK_SIZE: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
):
    pid = tl.program_id(0)
    q_scale = tl.load(q_fp8_scale_inv_ptr).to(tl.float32)
    if H > 0:
        for row in range(pid, N * H, num_progs):
            _process_q_row(
                q_ptr,
                q_fp8_ptr,
                pos_words_ptr,
                cos_sin_cache_ptr,
                row,
                eps,
                pos_word_stride,
                q_scale,
                H,
                HEAD_DIM,
                ROPE_DIM,
                HALF_ROPE_DIM,
                NO_ROPE_OFFSET,
                FP8_MAX,
                APPLY_Q_NORM,
            )

    kv_scale = 1.0 / tl.load(fp8_scale_ptr).to(tl.float32)
    for t in range(pid, num_tokens_insert, num_progs):
        sm = tl.load(slot_words_ptr + t * slot_word_stride)
        if sm >= 0:
            _process_kv_row(
                kv_ptr,
                k_cache_ptr,
                pos_words_ptr,
                cos_sin_cache_ptr,
                t,
                sm,
                pos_word_stride,
                kv_scale,
                k_cache_stride0,
                k_cache_stride1,
                HEAD_DIM,
                ROPE_DIM,
                HALF_ROPE_DIM,
                NO_ROPE_OFFSET,
                FP8_MAX,
                CACHE_BLOCK_SIZE,
                CACHE_BLOCK_IS_POW2,
                LOG2_CACHE_BLOCK_SIZE,
            )


@triton.jit
def _split_q_kernel(
    q_ptr,
    pos_words_ptr,
    cos_sin_cache_ptr,
    q_fp8_scale_inv_ptr,
    q_fp8_ptr,
    N,
    num_progs,
    eps,
    pos_word_stride,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    NO_ROPE_OFFSET: tl.constexpr,
    FP8_MAX: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
):
    pid = tl.program_id(0)
    q_scale = tl.load(q_fp8_scale_inv_ptr).to(tl.float32)
    for row in range(pid, N * H, num_progs):
        _process_q_row(
            q_ptr,
            q_fp8_ptr,
            pos_words_ptr,
            cos_sin_cache_ptr,
            row,
            eps,
            pos_word_stride,
            q_scale,
            H,
            HEAD_DIM,
            ROPE_DIM,
            HALF_ROPE_DIM,
            NO_ROPE_OFFSET,
            FP8_MAX,
            APPLY_Q_NORM,
        )


@triton.jit
def _split_kv_kernel(
    kv_ptr,
    slot_words_ptr,
    pos_words_ptr,
    cos_sin_cache_ptr,
    fp8_scale_ptr,
    k_cache_ptr,
    N,
    num_tokens_insert,
    num_progs,
    k_cache_stride0,
    k_cache_stride1,
    slot_word_stride,
    pos_word_stride,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    NO_ROPE_OFFSET: tl.constexpr,
    FP8_MAX: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    CACHE_BLOCK_IS_POW2: tl.constexpr,
    LOG2_CACHE_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    kv_scale = 1.0 / tl.load(fp8_scale_ptr).to(tl.float32)
    for t in range(pid, num_tokens_insert, num_progs):
        sm = tl.load(slot_words_ptr + t * slot_word_stride)
        if sm >= 0:
            _process_kv_row(
                kv_ptr,
                k_cache_ptr,
                pos_words_ptr,
                cos_sin_cache_ptr,
                t,
                sm,
                pos_word_stride,
                kv_scale,
                k_cache_stride0,
                k_cache_stride1,
                HEAD_DIM,
                ROPE_DIM,
                HALF_ROPE_DIM,
                NO_ROPE_OFFSET,
                FP8_MAX,
                CACHE_BLOCK_SIZE,
                CACHE_BLOCK_IS_POW2,
                LOG2_CACHE_BLOCK_SIZE,
            )


def _check_args(
    q,
    kv,
    q_fp8,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    fp8_scale,
    q_fp8_scale_inv,
    eps,
    cache_block_size,
):
    named_tensors = (
        ("q", q),
        ("kv", kv),
        ("q_fp8", q_fp8),
        ("k_cache", k_cache),
        ("slot_mapping", slot_mapping),
        ("position_ids", position_ids),
        ("cos_sin_cache", cos_sin_cache),
        ("fp8_scale", fp8_scale),
        ("q_fp8_scale_inv", q_fp8_scale_inv),
    )
    for name, tensor in named_tensors:
        assert isinstance(tensor, torch.Tensor), f"{name} must be a torch.Tensor"
        assert tensor.is_cuda, f"{name} must be a device tensor"
        assert tensor.device == q.device, f"{name} must be on the same device as q"

    assert q.dim() == 3, "q must be 3D [N, H, 512]"
    assert kv.dim() == 2, "kv must be 2D [N, 512]"
    assert q.is_contiguous(), "q must be contiguous"
    assert kv.is_contiguous(), "kv must be contiguous"
    assert q.dtype == kv.dtype, "q and kv dtype must match"
    assert q.dtype in (
        torch.float16,
        torch.bfloat16,
    ), "q/kv must be float16 or bfloat16"
    assert q.shape[2] == _HEAD_DIM, "q last dim must be 512"
    assert kv.shape[0] == q.shape[0], "kv must have the same number of rows as q"
    assert kv.shape[1] == _HEAD_DIM, "kv last dim must be 512"

    assert q_fp8.dtype == torch.float8_e4m3fn, "q_fp8 must be float8_e4m3fn"
    assert q_fp8.shape == q.shape, "q_fp8 must have the same shape as q"
    assert q_fp8.is_contiguous(), "q_fp8 must be contiguous"

    assert k_cache.dim() == 3, "k_cache must be 3D [num_blocks, block_size, 512]"
    assert k_cache.dtype == torch.float8_e4m3fn, "k_cache must be float8_e4m3fn"
    assert k_cache.stride(2) == 1, "k_cache last dim must be contiguous"
    assert (
        k_cache.shape[1] == cache_block_size
    ), "k_cache.size(1) must equal cache_block_size"
    assert k_cache.shape[2] == _HEAD_DIM, "k_cache last dim must be 512"
    assert (
        isinstance(cache_block_size, int) and cache_block_size > 0
    ), "cache_block_size must be a positive int"

    assert slot_mapping.dim() == 1, "slot_mapping must be 1D"
    assert slot_mapping.dtype in (
        torch.int32,
        torch.int64,
    ), "slot_mapping must be int32 or int64"
    assert slot_mapping.numel() <= q.shape[0], "slot_mapping.numel() must be <= N"
    assert slot_mapping.is_contiguous(), "slot_mapping must be contiguous"
    assert position_ids.dim() == 1, "position_ids must be 1D"
    assert position_ids.dtype in (
        torch.int32,
        torch.int64,
    ), "position_ids must be int32 or int64"
    assert position_ids.numel() == q.shape[0], "position_ids.numel() must equal N"
    assert position_ids.is_contiguous(), "position_ids must be contiguous"

    assert (
        q.shape[0] * (q.shape[1] + 1) < 2**31
    ), "N * (H + 1) must fit int32 in-kernel row indexing"

    assert cos_sin_cache.dim() == 2, "cos_sin_cache must be 2D [max_pos, 64]"
    assert cos_sin_cache.dtype == torch.float32, "cos_sin_cache must be float32"
    assert cos_sin_cache.shape[1] == _ROPE_DIM, "cos_sin_cache.size(1) must be 64"
    assert cos_sin_cache.is_contiguous(), "cos_sin_cache must be contiguous"
    assert (
        cos_sin_cache.shape[0] * _ROPE_DIM < 2**31
    ), "max_pos * rope_dim must fit int32 in the rope index path"

    for name, tensor in (
        ("fp8_scale", fp8_scale),
        ("q_fp8_scale_inv", q_fp8_scale_inv),
    ):
        assert tensor.dtype == torch.float32, f"{name} must be float32"
        assert tensor.numel() == 1, f"{name} must contain exactly one element"

    assert eps is not None, "eps must be provided"


def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
    q,
    kv,
    q_fp8,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    fp8_scale,
    q_fp8_scale_inv,
    eps,
    cache_block_size,
    apply_q_norm=True,
):
    _check_args(
        q,
        kv,
        q_fp8,
        k_cache,
        slot_mapping,
        position_ids,
        cos_sin_cache,
        fp8_scale,
        q_fp8_scale_inv,
        eps,
        cache_block_size,
    )

    N, H, _ = q.shape
    if N == 0:
        return

    slot_words, slot_word_stride = _index_words(slot_mapping)
    pos_words, pos_word_stride = _index_words(position_ids)

    half_rope_dim = _ROPE_DIM // 2
    no_rope_offset = _HEAD_DIM - _ROPE_DIM
    block_size_int = int(cache_block_size)
    block_is_pow2 = (block_size_int & (block_size_int - 1)) == 0
    log2_block_size = block_size_int.bit_length() - 1 if block_is_pow2 else 0
    num_tokens_insert = int(slot_mapping.numel())
    split_min_q_rows = int(
        os.getenv("DSV4_SPLIT_MIN_Q_ROWS", str(_DEFAULT_SPLIT_MIN_Q_ROWS))
    )
    launch_kwargs = {
        "num_warps": 1,
        "num_stages": 1,
        "enable_fp_fusion": False,
    }

    if H == 0 or N * H >= split_min_q_rows:
        if H > 0:
            q_progs = max(1, min(_GRID_TARGET, N * H))
            _split_q_kernel[(q_progs,)](
                q,
                pos_words,
                cos_sin_cache,
                q_fp8_scale_inv,
                q_fp8,
                N,
                q_progs,
                float(eps),
                pos_word_stride,
                H=H,
                HEAD_DIM=_HEAD_DIM,
                ROPE_DIM=_ROPE_DIM,
                HALF_ROPE_DIM=half_rope_dim,
                NO_ROPE_OFFSET=no_rope_offset,
                FP8_MAX=_FP8_MAX,
                APPLY_Q_NORM=bool(apply_q_norm),
                **launch_kwargs,
            )

        kv_progs = max(1, min(_GRID_TARGET, num_tokens_insert))
        _split_kv_kernel[(kv_progs,)](
            kv,
            slot_words,
            pos_words,
            cos_sin_cache,
            fp8_scale,
            k_cache,
            N,
            num_tokens_insert,
            kv_progs,
            int(k_cache.stride(0)),
            int(k_cache.stride(1)),
            slot_word_stride,
            pos_word_stride,
            HEAD_DIM=_HEAD_DIM,
            ROPE_DIM=_ROPE_DIM,
            HALF_ROPE_DIM=half_rope_dim,
            NO_ROPE_OFFSET=no_rope_offset,
            FP8_MAX=_FP8_MAX,
            CACHE_BLOCK_SIZE=block_size_int,
            CACHE_BLOCK_IS_POW2=block_is_pow2,
            LOG2_CACHE_BLOCK_SIZE=log2_block_size,
            **launch_kwargs,
        )
        return

    total_work = N * H + num_tokens_insert
    progs = max(1, min(_GRID_TARGET, total_work))
    _merged_kernel[(progs,)](
        q,
        kv,
        slot_words,
        pos_words,
        cos_sin_cache,
        fp8_scale,
        q_fp8_scale_inv,
        q_fp8,
        k_cache,
        N,
        num_tokens_insert,
        progs,
        float(eps),
        int(k_cache.stride(0)),
        int(k_cache.stride(1)),
        slot_word_stride,
        pos_word_stride,
        H=H,
        HEAD_DIM=_HEAD_DIM,
        ROPE_DIM=_ROPE_DIM,
        HALF_ROPE_DIM=half_rope_dim,
        NO_ROPE_OFFSET=no_rope_offset,
        FP8_MAX=_FP8_MAX,
        CACHE_BLOCK_SIZE=block_size_int,
        CACHE_BLOCK_IS_POW2=block_is_pow2,
        LOG2_CACHE_BLOCK_SIZE=log2_block_size,
        APPLY_Q_NORM=bool(apply_q_norm),
        **launch_kwargs,
    )
