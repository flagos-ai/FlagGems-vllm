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

"""Fused KV RMSNorm + RoPE + paged-KV cache writeback for GCU.

``kv_rmsnorm_rope_cache`` splits a fused KV projection of shape
``[batch, 1, seq_len, rms_size + rope_size]`` (RMS part first, RoPE part
second), applies RMSNorm to the RMS half and rotary position embedding to the
RoPE half, and scatters both results into the paged ``k_cache`` / ``ckv_cache``
through the per-token slot ``index``.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

RMS_SIZE = 512
ROPE_SIZE = 64

CACHE_MODE_PA = 1
cache_mode_map = {
    "Norm": 0,
    "PA_BNSD": 1,
    "PA": 1,
    "PA_NZ": 2,
    "PA_BLK_BNSD": 3,
    "PA_BLK_NZ": 4,
}

_NUM_PROGS = 48


@triton.jit(do_not_specialize=["tokens"])
def _rope_cache_kernel(
    kv_ptr,
    cos_ptr,
    sin_ptr,
    index_ptr,
    k_cache_ptr,
    k_rope_ptr,
    tokens,
    KV_STRIDE_TOK: tl.constexpr,
    RMS_OFFSET: tl.constexpr,
    ROPE_SIZE: tl.constexpr,
    HALF: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    half = tl.arange(0, HALF)
    for t in tl.range(pid, tokens, NUM_PROGS):
        kv_row = kv_ptr + t * KV_STRIDE_TOK + RMS_OFFSET
        x1 = tl.load(kv_row + 2 * half).to(tl.float32)
        x2 = tl.load(kv_row + 2 * half + 1).to(tl.float32)
        cos_row = cos_ptr + t * ROPE_SIZE
        sin_row = sin_ptr + t * ROPE_SIZE
        c1 = tl.load(cos_row + half).to(tl.float32)
        c2 = tl.load(cos_row + HALF + half).to(tl.float32)
        s1 = tl.load(sin_row + half).to(tl.float32)
        s2 = tl.load(sin_row + HALF + half).to(tl.float32)
        o1 = (x1 * c1 - x2 * s1).to(k_rope_ptr.dtype.element_ty)
        o2 = (x2 * c2 + x1 * s2).to(k_rope_ptr.dtype.element_ty)
        out_row = k_rope_ptr + t * ROPE_SIZE
        tl.store(out_row + half, o1)
        tl.store(out_row + HALF + half, o2)
        slot = tl.load(index_ptr + t)
        cache_row = k_cache_ptr + slot * ROPE_SIZE
        tl.store(cache_row + half, o1)
        tl.store(cache_row + HALF + half, o2)


@triton.jit
def _two_sum(a, b):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


@triton.jit
def _dd_add(ah, al, bh, bl):
    s, e = _two_sum(ah, bh)
    e = e + al + bl
    return _two_sum(s, e)


@triton.jit
def _two_prod(a, b):
    p = a * b
    c = a * 4097.0
    ah = c - (c - a)
    al = a - ah
    c = b * 4097.0
    bh = c - (c - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


@triton.jit
def _dd_sub(ah, al, bh, bl):
    s, e = _two_sum(ah, -bh)
    e = e + al - bl
    return _two_sum(s, e)


@triton.jit
def _dd_reduce_512(h, lo):
    h0, h1 = tl.split(tl.reshape(h, (256, 2)))
    l0, l1 = tl.split(tl.reshape(lo, (256, 2)))
    h, lo = _dd_add(h0, l0, h1, l1)
    h0, h1 = tl.split(tl.reshape(h, (128, 2)))
    l0, l1 = tl.split(tl.reshape(lo, (128, 2)))
    h, lo = _dd_add(h0, l0, h1, l1)
    h0, h1 = tl.split(tl.reshape(h, (64, 2)))
    l0, l1 = tl.split(tl.reshape(lo, (64, 2)))
    h, lo = _dd_add(h0, l0, h1, l1)
    h0, h1 = tl.split(tl.reshape(h, (32, 2)))
    l0, l1 = tl.split(tl.reshape(lo, (32, 2)))
    h, lo = _dd_add(h0, l0, h1, l1)
    h0, h1 = tl.split(tl.reshape(h, (16, 2)))
    l0, l1 = tl.split(tl.reshape(lo, (16, 2)))
    h, lo = _dd_add(h0, l0, h1, l1)
    h0, h1 = tl.split(tl.reshape(h, (8, 2)))
    l0, l1 = tl.split(tl.reshape(lo, (8, 2)))
    h, lo = _dd_add(h0, l0, h1, l1)
    h0, h1 = tl.split(tl.reshape(h, (4, 2)))
    l0, l1 = tl.split(tl.reshape(lo, (4, 2)))
    h, lo = _dd_add(h0, l0, h1, l1)
    h0, h1 = tl.split(tl.reshape(h, (2, 2)))
    l0, l1 = tl.split(tl.reshape(lo, (2, 2)))
    h, lo = _dd_add(h0, l0, h1, l1)
    h0, h1 = tl.split(h)
    l0, l1 = tl.split(lo)
    return _dd_add(h0, l0, h1, l1)


@triton.jit(do_not_specialize=["tokens", "eps"])
def _rmsnorm_cache_kernel(
    kv_ptr,
    gamma_ptr,
    index_ptr,
    ckv_cache_ptr,
    c_kv_ptr,
    tokens,
    eps,
    KV_STRIDE_TOK: tl.constexpr,
    RMS_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    cmask = cols < RMS_SIZE
    w = tl.load(gamma_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    inv_n = 1.0 / RMS_SIZE
    for t in tl.range(pid, tokens, NUM_PROGS):
        x = tl.load(kv_ptr + t * KV_STRIDE_TOK + cols, mask=cmask, other=0.0).to(
            tl.float32
        )
        # Two-float arithmetic keeps the RMS norm within half an fp32 ulp of exact.
        v_h, v_l = _dd_reduce_512(x * x, tl.zeros([BLOCK], dtype=tl.float32))
        v_h = v_h * inv_n
        v_l = v_l * inv_n
        v_h, v_l = _dd_add(v_h, v_l, eps, 0.0)
        r_h = tl.sqrt(v_h)
        r_sq_h, r_sq_l = _two_prod(r_h, r_h)
        e_h, e_l = _dd_sub(v_h, v_l, r_sq_h, r_sq_l)
        corr = e_h / (2.0 * r_h)
        r_h, r_l = _two_sum(r_h, corr)
        q = x / r_h
        p_h, p_l = _two_prod(q, r_h)
        p_l = p_l + q * r_l
        p_h, p_l = _two_sum(p_h, p_l)
        e_h, e_l = _dd_sub(x, 0.0, p_h, p_l)
        corr_q = e_h / r_h
        y = ((q + corr_q) * w).to(c_kv_ptr.dtype.element_ty)
        tl.store(c_kv_ptr + t * RMS_SIZE + cols, y, mask=cmask)
        slot = tl.load(index_ptr + t)
        tl.store(ckv_cache_ptr + slot * RMS_SIZE + cols, y, mask=cmask)


def kv_rmsnorm_rope_cache(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    k_rope_scale,
    c_kv_scale,
    k_rope_offset,
    c_kv_offset,
    epsilon,
    cache_mode,
    is_output_kv,
):
    """Apply RMSNorm + RoPE to a fused KV projection and update the caches."""
    logger.debug("GEMS_ENFLAME KV_RMSNORM_ROPE_CACHE")
    if kv.shape[-1] != RMS_SIZE + ROPE_SIZE:
        raise ValueError(
            f"kv last dimension must be {RMS_SIZE + ROPE_SIZE}, got {kv.shape[-1]}"
        )
    if cos.shape[-1] != ROPE_SIZE or sin.shape[-1] != ROPE_SIZE:
        raise ValueError(
            f"cos/sin last dimension must be {ROPE_SIZE}, "
            f"got {cos.shape[-1]} and {sin.shape[-1]}"
        )
    if cache_mode not in cache_mode_map:
        raise ValueError(f"unsupported cache_mode {cache_mode!r}")
    if cache_mode_map[cache_mode] != CACHE_MODE_PA:
        raise NotImplementedError("only the PA / PA_BNSD cache mode is implemented")

    batch, _, seq_len, _ = kv.shape
    tokens = batch * seq_len

    kv = kv.contiguous()
    gamma = gamma.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()
    # GCU miscompiles in-kernel int64 index loads narrowed afterwards.
    if index.dtype == torch.int64:
        index = index.to(torch.int32)
    index = index.contiguous()

    k_rope = torch.empty_like(cos)
    c_kv = torch.empty((batch, 1, seq_len, RMS_SIZE), dtype=kv.dtype, device=kv.device)
    if tokens == 0:
        if is_output_kv:
            return k_cache, ckv_cache, k_rope, c_kv
        return k_cache, ckv_cache

    num_progs = min(tokens, _NUM_PROGS)
    kv_stride = kv.shape[-1]
    _rope_cache_kernel[(num_progs,)](
        kv,
        cos,
        sin,
        index,
        k_cache,
        k_rope,
        tokens,
        KV_STRIDE_TOK=kv_stride,
        RMS_OFFSET=RMS_SIZE,
        ROPE_SIZE=ROPE_SIZE,
        HALF=ROPE_SIZE // 2,
        NUM_PROGS=_NUM_PROGS,
        num_warps=1,
    )
    _rmsnorm_cache_kernel[(num_progs,)](
        kv,
        gamma,
        index,
        ckv_cache,
        c_kv,
        tokens,
        epsilon,
        KV_STRIDE_TOK=kv_stride,
        RMS_SIZE=RMS_SIZE,
        BLOCK=RMS_SIZE,
        NUM_PROGS=_NUM_PROGS,
        num_warps=1,
    )
    if is_output_kv:
        return k_cache, ckv_cache, k_rope, c_kv
    return k_cache, ckv_cache
