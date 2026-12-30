# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Pass compile-time dtypes and layouts to the original MUSA implementations."""

import triton
import triton.language as tl
from flag_gems.runtime.backend._mthreads.ops.bmm import bmm_kernel as _bmm
from flaggems_vllm_cpp.adapters import _jit

from flaggems_vllm.runtime.backend._mthreads.FLA.fused_recurrent_kda_fwd import (
    _mthreads_kda_fwd_kernel,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_qk_norm_rope import (
    _fused_qk_norm_rope_neox_kernel,
)
from flaggems_vllm.runtime.backend._mthreads.ops.fused_qk_rmsnorm_rope_gate import (
    _fused_qk_rmsnorm_rope_gate_kernel,
)

_neox = _jit(_fused_qk_norm_rope_neox_kernel)
_decode = _jit(_mthreads_kda_fwd_kernel)
_gate = _jit(_fused_qk_rmsnorm_rope_gate_kernel)


@triton.jit(do_not_specialize=["eps"])
def _rope(
    x,
    qw,
    kw,
    cs,
    pos,
    eps,
    Q: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    NEOX: tl.constexpr,
):
    _neox(
        x,
        x,
        qw,
        kw,
        cs,
        pos,
        (Q + K + V) * D,
        R,
        eps,
        Q,
        K,
        D,
        R,
        R // 2,
        D // 2,
        x.dtype.element_ty,
        4,
        1,
    )


@triton.jit
def _kda(q, k, v, g, beta, out, state, cu, idx, n, BV: tl.constexpr):
    _decode(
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
        idx,
        None,
        0.125,
        0.0,
        n + 1,
        1,
        4,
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
            True,
            True,
            True,
            True,
        ),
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
    _gate(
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


# The JIT loads standalone files. Resolve BMM's package-relative imports here.
bmm_kernel = _jit(_bmm)
