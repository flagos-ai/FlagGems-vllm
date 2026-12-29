# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Forward scalar arguments and cap the grid for existing Ascend kernels."""

import triton
import triton.language as tl

from flaggems_vllm.ops.cast_sigmoid import _cast_sigmoid_kernel
from flaggems_vllm.ops.fused_add_rms_norm import fused_add_rms_norm_kernel
from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import _prefill_kernel
from flaggems_vllm.ops.gate_sigmoid_mul import _gate_sigmoid_mul_kernel
from flaggems_vllm.ops.qwen4.ple_fusion import _ple_gate_norm_kernel  # noqa: F401
from flaggems_vllm.ops.rejection_sampler import (  # noqa: F401
    _compute_local_stats_kernel,
    _global_argmax,
    _global_lse,
    _rejection_kernel,
)
from flaggems_vllm.ops.silu_and_mul_with_clamp import (
    silu_and_mul_with_clamp_linear_kernel,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_recurrent_kda_fwd import (
    _ascend_kda_fwd_ragged_kernel,
    _ascend_kda_fwd_uniform_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_mla_kv_concat import (
    _rope_both_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_qk_norm_rope import (
    _fused_qk_norm_rope_neox_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_qk_rmsnorm_rope_gate import (
    _fused_qk_rmsnorm_rope_gate_tok_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.grouped_topk import (
    triton_grouped_topk_fused_small_expert_count_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.hc_combine import (
    _hc_combine_runtime_shape,
)
from flaggems_vllm.runtime.backend._ascend.ops.hc_gate_mix import (
    _hc_gate_mix_ascend_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.pack_seq import _pack_seq_kernel
from flaggems_vllm.runtime.backend._ascend.ops.ple_gate import (  # noqa: F401
    _ple_gate_kernel,
)
from flaggems_vllm.runtime.backend._ascend.ops.rejection_sampler import (
    _direct_argmax,
    _direct_lse,
    _fmix32,
    _mix32,
    _rshift32,
    _wrap32,
)


def _jit(fn):
    while not isinstance(fn, triton.runtime.JITFunction):
        fn = fn.fn
    return fn


_cast = _jit(_cast_sigmoid_kernel)


@triton.jit
def _cast_grid_stride(x, y, n, BLOCK: tl.constexpr, CORES: tl.constexpr):
    for start in range(0, n, CORES * BLOCK):
        _cast(x + start, y + start, n - start, BLOCK)


_gate = _jit(_gate_sigmoid_mul_kernel)


@triton.jit
def _flat_gate(a, g, y, n, BLOCK: tl.constexpr):
    _gate(a, g, y, n, 1, (), (), (), True, "", BLOCK)


@triton.jit
def _pack(
    x,
    y,
    lengths,
    N: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    ZERO: tl.constexpr,
    PER: tl.constexpr,
    LAST: tl.constexpr,
    GT: tl.constexpr,
    GD: tl.constexpr,
):
    _pack_seq_kernel(
        x,
        y,
        lengths,
        N,
        D,
        L,
        0.0 if ZERO else -float("inf"),
        False,
        64,
        64,
        PER,
        LAST,
        GT,
        GD,
    )


_neox = _jit(_fused_qk_norm_rope_neox_kernel)

_gate_qk = _jit(_fused_qk_rmsnorm_rope_gate_tok_kernel)

_select = _jit(triton_grouped_topk_fused_small_expert_count_kernel)

_clamp = _jit(silu_and_mul_with_clamp_linear_kernel)


# Bound the physical grid. Each row is rotated exactly once, including
# when the Ascend compiler blockifies the original in-place kernel.
@triton.jit
def _neox_rope(
    x,
    qw,
    kw,
    cs,
    pos,
    eps,
    stride,
    cache_stride,
    n,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    for start in range(0, n, tl.num_programs(0)):
        if start + tl.program_id(0) < n:
            ptr = x + start * stride
            _neox(
                ptr,
                ptr,
                qw,
                kw,
                cs,
                pos + start,
                stride,
                cache_stride,
                eps,
                H,
                K,
                128,
                64,
                32,
                64,
                x.dtype.element_ty,
                4,
                8,
            )


@triton.jit
def _gate_rope(
    x,
    w,
    y,
    gate,
    cs,
    pos,
    eps,
    beta,
    H: tl.constexpr,
    G: tl.constexpr,
    GATED: tl.constexpr,
):
    ROW: tl.constexpr = 256 if GATED else 128
    _gate_qk(
        x,
        w,
        y,
        gate,
        cs,
        pos,
        0,
        1,
        H * ROW,
        H * 128,
        G,
        64,
        eps,
        beta,
        H,
        128,
        64,
        32,
        x.dtype.element_ty,
        ROW,
        128,
        8 if GATED else 2,
        32,
        True,
        GATED,
        False,
        0,
        0,
    )


@triton.jit
def _grouped(
    x,
    w,
    ids,
    bias,
    m,
    g,
    KEEP: tl.constexpr,
    K: tl.constexpr,
    e,
    width,
    norm,
    scale,
    SCORE: tl.constexpr,
    FULL: tl.constexpr,
    PAD: tl.constexpr,
):
    _select(
        x,
        w,
        ids,
        bias,
        m,
        g,
        KEEP,
        K,
        e,
        width,
        norm,
        scale,
        e,
        x.dtype.element_ty,
        bias.dtype.element_ty,
        SCORE,
        FULL,
        PAD,
    )


@triton.jit
def _linear_clamp(x, y, out, limit, N: tl.constexpr, BLOCK: tl.constexpr):
    _clamp(
        x,
        y,
        out,
        limit,
        N,
        (x.dtype.element_ty, y.dtype.element_ty, out.dtype.element_ty),
        BLOCK,
        False,
    )


_u = _jit(_ascend_kda_fwd_uniform_kernel)

_r = _jit(_ascend_kda_fwd_ragged_kernel)


# Dense KDA decode: the vendor entry encodes dimensions, strides and
# flags in a constexpr tuple. The host checks the exact layout before launch.
@triton.jit
def _uniform(
    q,
    k,
    v,
    g,
    beta,
    out,
    state,
    cu,
    idx,
    n,
    blocks,
    extra,
    BV: tl.constexpr,
    CAP: tl.constexpr,
):
    _u(
        q,
        k,
        v,
        g,
        beta,
        q,
        q,
        out,
        state,
        cu,
        idx,
        cu,
        0.125,
        0.0,
        n,
        n + 1,
        1,
        4,
        blocks,
        extra,
        (
            4,
            64,
            64,
            64,
            BV,
            256,
            256,
            256,
            256,
            256,
            16384,
            1,
            0,
            0,
            False,
            False,
            True,
            False,
            False,
            False,
            False,
            1,
            1,
            CAP,
            16,
            False,
            1,
            1,
        ),
    )


@triton.jit
def _ragged(
    q, k, v, g, beta, out, state, cu, idx, n, total, BV: tl.constexpr, CAP: tl.constexpr
):
    _r(
        q,
        k,
        v,
        g,
        beta,
        q,
        q,
        out,
        state,
        cu,
        idx,
        cu,
        0.125,
        0.0,
        n,
        n,
        n + 1,
        1,
        4,
        total,
        (
            4,
            64,
            64,
            64,
            BV,
            256,
            256,
            256,
            256,
            256,
            16384,
            1,
            0,
            0,
            False,
            False,
            True,
            False,
            False,
            False,
            False,
            1,
            CAP,
            16,
            8,
            1,
            1,
        ),
    )


_add = _jit(fused_add_rms_norm_kernel)

_hc = _jit(_hc_combine_runtime_shape)


@triton.jit
def _add_norm(x, r, w, eps, n, D: tl.constexpr, BLOCK: tl.constexpr):
    for start in range(0, n, tl.num_programs(0)):
        if start + tl.program_id(0) < n:
            _add(x + start * D, r + start * D, w, D, 1, D, 1, D, eps, BLOCK)


@triton.jit
def _combine_static(
    x, b, i, y, n, D: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr
):
    for start in range(0, n, tl.num_programs(0)):
        if start + tl.program_id(0) < n:
            _hc(
                x + start * D * H,
                b + start * D,
                i + start * H,
                y + start * D * H,
                D,
                D * H,
                D,
                H,
                H,
                True,
                BLOCK,
            )


_prefill = _jit(_prefill_kernel)

_mla_both = _jit(_rope_both_kernel)


@triton.jit
def _ds_key(x, a, b, d, y, cache, slots, tiles, H: tl.constexpr, PAGE: tl.constexpr):
    for start in range(0, tiles, tl.num_programs(0)):
        if start + tl.program_id(0) < tiles:
            _prefill(
                x,
                a,
                b,
                d,
                y,
                cache,
                slots,
                slots,
                b,
                H * 192,
                192,
                H * 128,
                128,
                64,
                PAGE * 656,
                656,
                1,
                1,
                H,
                PAGE,
                False,
                True,
                4,
                start,
            )


@triton.jit
def _mla_rope(
    pos,
    q,
    q_out,
    k,
    cs,
    m,
    H: tl.constexpr,
    ROPE: tl.constexpr,
    CHUNKS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    NEOX: tl.constexpr,
):
    HALF: tl.constexpr = ROPE // 2
    for start in range(0, m, tl.num_programs(0)):
        if start + tl.program_id(0) < m:
            off = start.to(tl.int64)
            _mla_both(
                pos + off,
                q + off * (H * ROPE),
                q_out + off * (H * ROPE),
                k + off * ROPE,
                cs,
                ROPE,
                H * ROPE,
                ROPE,
                ROPE,
                H,
                m - start,
                CHUNKS,
                HALF,
                HALF,
                HEAD_BLOCK,
                1,
                NEOX,
            )


@triton.jit
def _mla_copy_and_cache(
    q_out,
    q_pe,
    kv_c,
    k_pe,
    slots,
    kv_cache,
    m,
    h,
    ROPE: tl.constexpr,
):
    lora = tl.arange(0, 512)
    pe = tl.arange(0, ROPE)
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for idx in range(pid, m * h, step):
        off = idx.to(tl.int64) * ROPE + pe
        tl.store(q_pe + off, tl.load(q_out + off))
    for t in range(pid, m, step):
        tok = t.to(tl.int64)
        slot = tl.load(slots + tok).to(tl.int64)
        if slot >= 0:
            dst = kv_cache + slot * (512 + ROPE)
            tl.store(dst + lora, tl.load(kv_c + tok * 512 + lora))
            tl.store(dst + 512 + pe, tl.load(k_pe + tok * ROPE + pe))


@triton.jit
def _topk_tle_grid(
    gating_ptr,
    w_ptr,
    idx_ptr,
    tei_ptr,
    bias_ptr,
    m,
    scale,
    E: tl.constexpr,
    K: tl.constexpr,
    NORM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BE: tl.constexpr,
    BK: tl.constexpr,
):
    eo = tl.arange(0, BE)
    em = eo < E
    ko = tl.arange(0, BK)
    km = ko < K
    for row in range(tl.program_id(0), m, tl.num_programs(0)):
        r = row.to(tl.int64)
        x = tl.load(gating_ptr + r * E + eo, mask=em, other=0.0).to(tl.float32)
        x = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        raw = tl.sqrt(x)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + eo, mask=em, other=0.0).to(tl.float32)
            scores = raw + bias
        else:
            scores = raw
        scores = tl.where(em, scores, -float("inf"))
        weights = tl.zeros([BK], tl.float32)
        indices = tl.zeros([BK], tl.int32)
        wsum = 0.0
        for k_idx in tl.static_range(K):
            mx = tl.max(scores, axis=0)
            prio = tl.where(scores == mx, BE - eo, 0)
            eidx = (BE - tl.max(prio, axis=0)).to(tl.int32)
            if HAS_BIAS:
                w = mx - tl.load(bias_ptr + eidx)
            else:
                w = mx
            wsum += w
            weights = tl.where(ko == k_idx, w, weights)
            indices = tl.where(ko == k_idx, eidx, indices)
            scores = tl.where(eo == eidx, -float("inf"), scores)
        s = (scale / tl.where(wsum > 0.0, wsum, 1.0)) if NORM else scale
        out = r * K + ko
        tl.store(w_ptr + out, weights * s, mask=km)
        tl.store(idx_ptr + out, indices, mask=km)
        tl.store(tei_ptr + out, (row * K + ko).to(tl.int32), mask=km)


@triton.jit
def _ihc_post_grid(
    x,
    residual,
    post,
    out,
    tokens,
    HC: tl.constexpr,
    PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    # The host supplies ceil(D / BLOCK). tl.cdiv in a constexpr assignment
    # fails on the 910B frontend. Cap the physical grid and stride over tiles.
    channels = tl.arange(0, PAD)
    lanes = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tokens * BLOCKS, tl.num_programs(0)):
        token = tile // BLOCKS
        hidden = (tile % BLOCKS) * BLOCK + lanes
        row = token * HC + channels
        valid = (channels[:, None] < HC) & (hidden[None, :] < D)
        offset = row[:, None] * D + hidden[None, :]
        value = tl.load(x + token * D + hidden, hidden < D, 0).to(tl.float32)
        gate = tl.load(post + row, channels < HC, 0)
        skip = tl.load(residual + offset, valid, 0).to(tl.float32)
        # Preserve the FP32 product rounding boundary even with contraction
        # enabled in the raw JIT. Adding -0.0 preserves the product's zero sign.
        product = tl.fma(gate[:, None], value[None, :], -0.0)
        tl.store(out + offset, product + skip, valid)


@triton.jit
def _ascend_uniform(seed, pos, offset):
    # Ascend's zeros_like guard rejects uint32. Keep the counter signed until
    # the vendor mix helper, which explicitly wraps every operation to 32 bits.
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    offset = offset.to(tl.int32)
    value = tl.zeros_like(offset)
    value = _mix32(value, seed & 0xFFFFFFFF)
    value = _mix32(value, (seed >> 32) & 0xFFFFFFFF)
    value = _mix32(value, pos & 0xFFFFFFFF)
    value = _fmix32(_wrap32(_mix32(value, offset) ^ 16))
    high = (_rshift32(value, 16) & 65535).to(tl.int32)
    low = (value & 65535).to(tl.int32)
    return (
        high.to(tl.float32) * 1.52587890625e-05
        + (low.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )


_verify = _jit(_rejection_kernel)


@triton.jit(do_not_specialize=["n"])
def _ascend_verify_chain(
    out,
    counts,
    x,
    pitch,
    ids,
    mx,
    total,
    draft_mx,
    draft_total,
    cache,
    stride0,
    stride1,
    rows,
    draft,
    cu,
    mapping,
    expanded,
    local,
    temp,
    seed,
    pos,
    vocab,
    blocks,
    n,
    steps,
    HAS_CACHE: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    PAD: tl.constexpr,
    DRAW: tl.constexpr,
):
    # Pass JIT callables inside Triton, outside the scalar-only C++ ABI.
    _verify(
        out,
        steps + 1,
        counts,
        x,
        pitch,
        ids,
        blocks,
        mx,
        blocks,
        total,
        blocks,
        draft_mx,
        blocks,
        draft_total,
        blocks,
        cache,
        stride0,
        stride1,
        rows,
        draft,
        cu,
        mapping,
        expanded,
        local,
        temp,
        seed,
        pos,
        vocab,
        blocks,
        n,
        steps,
        0,
        HAS_CACHE,
        HAS_ROWS,
        PAD,
        DRAW,
        _direct_lse if PAD <= 2 else _global_lse,
        _direct_argmax if PAD <= 2 else _global_argmax,
        _ascend_uniform,
        1024,
    )


_hc_mix_op = _jit(_hc_gate_mix_ascend_kernel)


@triton.jit
def _dense_hc_gate_mix(
    x, gate, y, m: tl.constexpr, d: tl.constexpr, hc: tl.constexpr, bm: tl.constexpr
):
    _hc_mix_op(x, gate, y, (m, d, hc, d * hc, d * hc), (None, None), bm, 512)
