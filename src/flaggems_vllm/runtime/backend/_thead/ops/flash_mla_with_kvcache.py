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

"""flash_mla_with_kvcache for T-Head PPU: sparse decode with an FP8 KV cache.

This is the backend's registered flash_mla_with_kvcache. It serves the two
sparse FP8 cache layouts with their own kernels and hands everything else --
dense decode, a cache neither kernel handles, a build without the TLE
primitives they need -- to the generic implementation, whose argument checks
and output allocation it reuses so the operator's contract lives in one place.

The two layouts are different enough to be separate kernels and the caller does
not say which one it has, so this picks by ``head_dim_k``:
``flash_mla_with_kvcache_model1`` for 512 (584 bytes per token) and
``flash_mla_with_kvcache_v32`` for 576 (656 bytes per token, the V3.2 layout).
"""

import functools

import torch
import triton
import triton.experimental.tle as tle_api
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache import _sparse_decode_dispatch
from flaggems_vllm.ops.flash_mla_with_kvcache import (
    flash_mla_with_kvcache as flash_mla_with_kvcache_generic,
)
from flaggems_vllm.ops.flash_mla_with_kvcache import prepare_call, validate_sparse_args
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_common import (
    can_use_model1_inline_thead,
    can_use_v32_inline_thead,
    sparse_decode_model1_inline_thead,
    sparse_decode_v32_inline_thead,
)
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_model1 import (
    can_use_model1_thead,
    sparse_decode_model1_thead,
)
from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_v32 import (
    can_use_v32_thead,
    sparse_decode_v32_thead,
)

_PRIMITIVES = (tle.gpu.alloc, tle.gpu.local_ptr)
_LOG2_E = 1.4426950408889634
_LN_2 = tl.constexpr(0.6931471805599453)


@functools.lru_cache(maxsize=1)
def _is_thead():
    try:
        from flaggems_vllm import runtime

        return runtime.device.vendor_name == "thead"
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _usable():
    """A T-Head device whose backend has the TLE primitives both kernels need.

    The rest of what they build shared memory out of -- smem, the swizzled
    layouts -- is plain tle.language, which TLE does not gate per backend.
    """
    try:
        if not _is_thead():
            return False
        return tle_api.is_tle_supported(_PRIMITIVES)
    except Exception:
        return False


@triton.jit
def _dense_bf16_4x128_kernel(
    Q,
    KV,
    Table,
    Seqlens,
    Out,
    LSE,
    q_s0,
    q_s2,
    kv_s0,
    kv_s1,
    bt_s0,
    o_s0,
    o_s2,
    lse_s0,
    lse_s1,
    scale_log2,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    """Pure-Triton 4x128-split BF16 paged dense MLA decode (0 spills, 2 CTAs/SM)."""
    hg = tl.program_id(0)
    b = tl.program_id(1)
    h = hg * BH + tl.arange(0, BH)
    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    d2 = 256 + tl.arange(0, 128)
    d3 = 384 + tl.arange(0, 128)
    dr = 512 + tl.arange(0, 64)

    q_base = Q + b.to(tl.int64) * q_s0 + h[:, None].to(tl.int64) * q_s2
    q0 = tl.load(q_base + d0[None, :])
    q1 = tl.load(q_base + d1[None, :])
    q2 = tl.load(q_base + d2[None, :])
    q3 = tl.load(q_base + d3[None, :])
    qr = tl.load(q_base + dr[None, :])

    seqlen = tl.load(Seqlens + b)
    n_tiles = (seqlen + BK - 1) // BK
    bt_base = Table + b.to(tl.int64) * bt_s0
    rows = tl.arange(0, BK)

    m_i = tl.full([BH], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BH], dtype=tl.float32)
    acc0 = tl.zeros([BH, 128], dtype=tl.float32)
    acc1 = tl.zeros([BH, 128], dtype=tl.float32)
    acc2 = tl.zeros([BH, 128], dtype=tl.float32)
    acc3 = tl.zeros([BH, 128], dtype=tl.float32)

    for t in range(n_tiles):
        p0 = tl.load(bt_base + t * 2).to(tl.int64)
        p1 = tl.load(bt_base + t * 2 + 1, mask=(t * 2 + 1) * 64 < seqlen, other=0).to(
            tl.int64
        )
        base = (
            tl.where(rows[:, None] < 64, KV + p0 * kv_s0, KV + p1 * kv_s0)
            + (rows[:, None] & 63) * kv_s1
        )
        vmask = (t * BK + rows) < seqlen
        k0 = tl.load(base + d0[None, :], mask=vmask[:, None], other=0.0)
        s = tl.dot(q0, tl.trans(k0))
        k1 = tl.load(base + d1[None, :], mask=vmask[:, None], other=0.0)
        s = tl.dot(q1, tl.trans(k1), s)
        k2 = tl.load(base + d2[None, :], mask=vmask[:, None], other=0.0)
        s = tl.dot(q2, tl.trans(k2), s)
        k3 = tl.load(base + d3[None, :], mask=vmask[:, None], other=0.0)
        s = tl.dot(q3, tl.trans(k3), s)
        kr = tl.load(base + dr[None, :], mask=vmask[:, None], other=0.0)
        s = tl.dot(qr, tl.trans(kr), s)

        s = tl.where(vmask[None, :], s * scale_log2, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_safe)
        p = tl.math.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        pb = p.to(tl.bfloat16)
        acc0 = tl.dot(pb, k0, acc0 * alpha[:, None])
        acc1 = tl.dot(pb, k1, acc1 * alpha[:, None])
        acc2 = tl.dot(pb, k2, acc2 * alpha[:, None])
        acc3 = tl.dot(pb, k3, acc3 * alpha[:, None])
        m_i = m_new

    inv = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    natural = tl.where(l_i > 0.0, (m_i + tl.math.log2(l_i)) * _LN_2, float("inf"))
    o_base = Out + b.to(tl.int64) * o_s0 + h[:, None].to(tl.int64) * o_s2
    tl.store(o_base + d0[None, :], (acc0 * inv[:, None]).to(tl.bfloat16))
    tl.store(o_base + d1[None, :], (acc1 * inv[:, None]).to(tl.bfloat16))
    tl.store(o_base + d2[None, :], (acc2 * inv[:, None]).to(tl.bfloat16))
    tl.store(o_base + d3[None, :], (acc3 * inv[:, None]).to(tl.bfloat16))
    tl.store(LSE + b.to(tl.int64) * lse_s0 + h.to(tl.int64) * lse_s1, natural)


def _can_use_dense_bf16_thead(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    is_fp8_kvcache,
    attn_sink,
    extra_k_cache,
    extra_indices_in_kvcache,
    topk_length,
    extra_topk_length,
):
    return (
        _is_thead()
        and not is_fp8_kvcache
        and attn_sink is None
        and extra_k_cache is None
        and extra_indices_in_kvcache is None
        and topk_length is None
        and extra_topk_length is None
        and block_table is not None
        and cache_seqlens is not None
        and q.ndim == 4
        and k_cache.ndim == 4
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and q.shape[0] > 0
        and q.shape[1] == 1
        and q.shape[2] >= 64
        and q.shape[2] % 64 == 0
        and q.shape[3] == 576
        and head_dim_v == 512
        and k_cache.shape[1] == 64
        and k_cache.shape[2] == 1
        and k_cache.shape[3] == 576
        and block_table.ndim == 2
        and block_table.shape[0] == q.shape[0]
        and block_table.stride(-1) == 1
        and cache_seqlens.ndim == 1
        and cache_seqlens.shape[0] == q.shape[0]
        and cache_seqlens.is_contiguous()
        and q.stride(-1) == 1
        and k_cache.stride(-1) == 1
    )


def flash_mla_with_kvcache(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None,
    causal=False,
    is_fp8_kvcache=False,
    indices=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    topk_length=None,
    extra_topk_length=None,
    out=None,
    scale_fmt=None,
):
    """Sparse FP8 and dense BF16 decode on PPU, falling back to generic otherwise.

    scale_fmt is the format the cache scales were quantized in, as passed to
    indexer_k_quant_and_cache. "ue8m0" promises every scale is a power of two,
    which lets the V32 kernel fold the scale into the FP8 exponent and skip a
    multiply per tile; any other value, None included, takes the path that
    reads the scales as written. MODEL1 does not look at it: its scales are
    ue8m0 exponent bytes by layout and never anything else.
    """
    if indices is None:
        if _can_use_dense_bf16_thead(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            head_dim_v,
            is_fp8_kvcache,
            attn_sink,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
        ):
            out, lse, resolved_scale, _ = prepare_call(
                q,
                k_cache,
                head_dim_v,
                tile_scheduler_metadata,
                num_splits,
                softmax_scale,
                causal,
                is_fp8_kvcache,
                indices,
                extra_k_cache,
                extra_indices_in_kvcache,
                out,
            )
            batch, _, h_q, _ = q.shape
            with torch.cuda.device(q.device):
                _dense_bf16_4x128_kernel[(h_q // 64, batch)](
                    q,
                    k_cache,
                    block_table,
                    cache_seqlens,
                    out,
                    lse,
                    q.stride(0),
                    q.stride(2),
                    k_cache.stride(0),
                    k_cache.stride(1),
                    block_table.stride(0),
                    out.stride(0),
                    out.stride(2),
                    lse.stride(0),
                    lse.stride(1),
                    float(resolved_scale * _LOG2_E),
                    BH=64,
                    BK=128,
                    num_warps=8,
                    num_stages=2,
                )
            return out, lse
        return flash_mla_with_kvcache_generic(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            head_dim_v,
            tile_scheduler_metadata,
            num_splits,
            softmax_scale,
            causal,
            is_fp8_kvcache,
            indices,
            attn_sink,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
            out,
            scale_fmt,
        )

    if not _usable():
        return flash_mla_with_kvcache_generic(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            head_dim_v,
            tile_scheduler_metadata,
            num_splits,
            softmax_scale,
            causal,
            is_fp8_kvcache,
            indices,
            attn_sink,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
            out,
            scale_fmt,
        )

    sched_meta = tile_scheduler_metadata
    out, lse, softmax_scale, topk = prepare_call(
        q,
        k_cache,
        head_dim_v,
        sched_meta,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        extra_k_cache,
        extra_indices_in_kvcache,
        out,
    )
    validate_sparse_args(
        q,
        k_cache,
        indices,
        attn_sink,
        topk_length,
        extra_k_cache,
        extra_indices_in_kvcache,
        extra_topk_length,
        head_dim_v,
        topk,
        causal,
        is_fp8_kvcache,
    )

    head_dim_k = q.shape[3]
    if head_dim_k == 512 and can_use_model1_inline_thead(
        q,
        k_cache,
        indices,
        out,
        lse,
        attn_sink=attn_sink,
        extra_kv=extra_k_cache,
        extra_indices=extra_indices_in_kvcache,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
    ):
        sparse_decode_model1_inline_thead(
            q,
            k_cache,
            indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_kv=extra_k_cache,
            extra_indices=extra_indices_in_kvcache,
            extra_topk_length=extra_topk_length,
            out=out,
            lse=lse,
            sm_scale=softmax_scale,
            sched_meta=sched_meta,
        )
        return out, lse
    if head_dim_k == 512 and can_use_model1_thead(
        q,
        k_cache,
        indices,
        out,
        lse,
        extra_k_cache,
        extra_indices_in_kvcache,
        topk_length,
        extra_topk_length,
    ):
        # The tile schedule is kept in sched_meta and reused on later calls.
        sparse_decode_model1_thead(
            q,
            k_cache,
            indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_kv=extra_k_cache,
            extra_indices=extra_indices_in_kvcache,
            extra_topk_length=extra_topk_length,
            out=out,
            lse=lse,
            sm_scale=softmax_scale,
            sched_meta=sched_meta,
        )
        return out, lse
    if head_dim_k == 576 and can_use_v32_inline_thead(
        q, k_cache, indices, out, lse, attn_sink=attn_sink, topk_length=topk_length
    ):
        sparse_decode_v32_inline_thead(
            q,
            k_cache,
            indices,
            attn_sink=attn_sink,
            out=out,
            lse=lse,
            sm_scale=softmax_scale,
            sched_meta=sched_meta,
        )
        return out, lse
    if head_dim_k == 576 and can_use_v32_thead(
        q, k_cache, indices, out, lse, topk_length
    ):
        sparse_decode_v32_thead(
            q,
            k_cache,
            indices,
            attn_sink=attn_sink,
            out=out,
            lse=lse,
            sm_scale=softmax_scale,
            sched_meta=sched_meta,
            pow2_kv_scales=scale_fmt == "ue8m0",
        )
        return out, lse

    # A sparse layout neither kernel handles; the portable one reads it.
    _sparse_decode_dispatch(
        q,
        k_cache,
        indices,
        out,
        lse,
        attn_sink,
        topk_length,
        extra_k_cache,
        extra_indices_in_kvcache,
        extra_topk_length,
        q.shape[0],
        q.shape[1],
        q.shape[2],
        head_dim_k,
        head_dim_v,
        topk,
        k_cache.shape[1],
        softmax_scale,
        is_fp8_kvcache,
        sched_meta,
    )
    return out, lse
