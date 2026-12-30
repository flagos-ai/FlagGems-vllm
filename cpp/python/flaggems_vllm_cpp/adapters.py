# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Adapt tuple and dtype constexpr parameters to libtriton_jit's scalar ABI."""

import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.fused_recurrent_kda_fwd import (
    _fused_recurrent_kda_fwd_kernel,
)
from flaggems_vllm.ops.fused_qk_norm_rope import _fused_qk_norm_rope_kernel
from flaggems_vllm.ops.fused_qk_rmsnorm_rope_gate import (
    _fused_qk_rmsnorm_rope_gate_kernel,
)
from flaggems_vllm.ops.pad_indexer_heads import _pad_indexer_heads_kernel
from flaggems_vllm.ops.qwen4.hc_combine import _hc_combine_kernel
from flaggems_vllm.ops.rejection_sampler import (
    _global_argmax,
    _global_lse,
    _rejection_kernel,
    _uniform,
)


def _jit(fn):
    while not isinstance(fn, triton.runtime.JITFunction):
        fn = fn.fn
    return fn


_combine = _jit(_hc_combine_kernel)
_pad = _jit(_pad_indexer_heads_kernel)


@triton.jit
def _dense_combine(r, b, i, out, D: tl.constexpr, H: tl.constexpr, GATED: tl.constexpr):
    _combine(r, b, i, out, (0, D, H, H * D, D, H, GATED), 512, True)


@triton.jit(do_not_specialize=["m", "h", "pad"])
def _dense_pad(x, y, m, h, pad, TAIL: tl.constexpr, ITEM: tl.constexpr):
    _pad(x, y, m, h, pad, TAIL, ITEM, True, ((), (), 1, 0, True), 8192, 1024)


@triton.jit(do_not_specialize=["eps"])
def _rope(
    qkv,
    qw,
    kw,
    cache,
    pos,
    eps,
    Q: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    NEOX: tl.constexpr,
):
    _fused_qk_norm_rope_kernel(
        qkv,
        qw,
        kw,
        cache,
        pos,
        (Q + K + V) * D,
        R,
        eps,
        Q,
        K,
        D,
        D,
        D // 2,
        R,
        R // 2,
        NEOX,
        qkv.dtype.element_ty,
        4,
        1,
    )


@triton.jit(do_not_specialize=["eps", "beta"])
def _rope_gate(
    q,
    k,
    y,
    z,
    gate,
    qw,
    kw,
    cache,
    pos,
    eps,
    beta,
    Q: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    _fused_qk_rmsnorm_rope_gate_kernel(
        q,
        k,
        y,
        z,
        gate,
        qw,
        kw,
        cache,
        pos,
        0,
        1,
        2 * Q * D,
        K * D,
        Q * D,
        K * D,
        Q * D,
        R,
        eps,
        beta,
        Q,
        K,
        D,
        R,
        R // 2,
        q.dtype.element_ty,
        D,
        R // 2,
        R < D,
        False,
        0,
        0,
    )


_kda = _jit(_fused_recurrent_kda_fwd_kernel)
_reject = _jit(_rejection_kernel)


@triton.jit(do_not_specialize=["scale", "n"])
def _decode_kda(
    q,
    k,
    v,
    g,
    beta,
    out,
    state,
    cu,
    ids,
    scale,
    n,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    # Dense decode, one state per sequence. No speculative columns or fused gate.
    _kda(
        q,
        k,
        v,
        g,
        beta,
        None,
        None,
        out,
        state,
        cu,
        ids,
        None,
        scale,
        0.0,
        n,
        n,
        n + 1,
        1,
        H,
        (
            H,
            K,
            V,
            K,
            16,
            H * K,
            H * K,
            H * V,
            H * K,
            H * V,
            H * V * K,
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
            True,
        ),
    )


@triton.jit(do_not_specialize=["n"])
def _verify_chain(
    out,
    counts,
    x,
    idx,
    maximum,
    total,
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
    PAD: tl.constexpr,
):
    _reject(
        out,
        steps + 1,
        counts,
        x,
        vocab,
        idx,
        blocks,
        maximum,
        blocks,
        total,
        blocks,
        None,
        blocks,
        None,
        blocks,
        None,
        0,
        0,
        None,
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
        False,
        False,
        PAD,
        1024,
        _global_lse,
        _global_argmax,
        _uniform,
        1024,
    )
