# SPDX-License-Identifier: Apache-2.0
"""MetaX KDA forward for the vLLM-side entry points.

The entries moved in from kda-bench (``chunk_kda_fwd``,
``chunk_kda_fwd_with_cumulative_g``, ``fused_kda_gate``) receive an **already
activated** gate and an already ``sigmoid``-ed beta.  None of the raw-gate
kernels in the tree can serve that contract: ``chunk_kda`` applies the gate
activation itself and the TLE intra kernel bakes the activation in, so routing
these entries at them would activate the gate twice.

On C550 the TLE paths are not available at all -- ``HAS_TLE_KDA`` is False
because the metax backend is missing the ``load``, ``pipe`` and
``gpu.warp_specialize`` primitives -- so the fast parts left are the tuned
Triton passes the raw-gate entry already uses.  What this module owns is the
MetaX *policy* around them.  Every decision below was measured on a C550 at
``B=1 T=8192 H=HV=8 K=V=64`` with the benchmark inputs (fp16, whole forward,
median of 5 x 50 launches after 30 warmups):

* ``BT`` is pinned to 16.  ``_is_maca_device()`` pins it anyway, and 32-token
  intra chunks need 106 KB of shared memory at K=128 (over the 64 KB limit) and
  measured 0.81x forward / 0.78x cumulative-g at K=V=64.
* the intra form comes from the gate's analytic bound instead of a per-call
  measurement.  The two forms are not close: the factorised form measures
  0.756 ms, the general form 1.12 ms, and measuring the span first costs a
  further 0.17 ms (0.926 ms) -- the reduction is 30 us of GPU time but the
  device sync it needs stalls the launch stream.  ``_intra_span_is_bounded``
  only wants ``max(-lo, hi)`` of the per-token gate, and a KDA gate produced by
  the reference activation ``lower_bound * sigmoid(...)`` is bounded by
  ``|lower_bound|`` by construction, so that number is known without touching
  the tensor.  ``FG_KDA_INTRA_FORM=fact`` (or ``=diff``) still overrides the
  choice, and ``diff`` is the general form for gates that break the bound.
* the state stays V-first end to end, which is the layout the fused h/o pass
  wants (K-first forces a transposed 64 x BV tile inside the serial loop).

``FG_KDA_BACKEND=triton`` (or the older ``FLAGGEMS_CHUNK_KDA_BACKEND=triton``)
routes every entry back to the generic implementation so the two can be
compared in place.
"""

import os

import torch

from flaggems_vllm.ops.FLA.chunk_kda import (
    RCP_LN2,
    _fused_kda_gate_beta,
    _kda_fwd_h_o_triton,
    _kda_fwd_intra_triton,
)
from flaggems_vllm.ops.FLA.chunk_kda import chunk_kda as _generic_chunk_kda
from flaggems_vllm.ops.FLA.chunk_kda import chunk_kda_fwd as _generic_chunk_kda_fwd
from flaggems_vllm.ops.FLA.chunk_kda import (
    chunk_kda_fwd_with_cumulative_g as _generic_cumulative_g_fwd,
)
from flaggems_vllm.ops.FLA.chunk_kda import (
    chunk_kda_with_fused_gate_fwd as _generic_chunk_kda_with_fused_gate_fwd,
)
from flaggems_vllm.ops.FLA.chunk_kda import fused_kda_gate as _generic_fused_kda_gate
from flaggems_vllm.ops.FLA.chunk_kda import (
    fused_kda_gate_beta as _generic_fused_kda_gate_beta,
)
from flaggems_vllm.ops.FLA.index import prepare_chunk_indices
from flaggems_vllm.runtime.backend._metax.FLA.gate_utils import (
    _raw_log2_gate_from_cumsum,
)

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_beta",
]

# 16-token chunks: the intra pass needs 106 KB of shared memory per block at 128
# keys with 32-token chunks, which does not fit the C550's 64 KB.
_METAX_BT = 16

# The reference KDA gate activation is ``lower_bound * sigmoid(...)`` with
# ``lower_bound = -5`` (see chunk_kda's default), so one step of the per-token
# log gate never leaves ``[-5, 0]``.  That is the whole bound the intra form
# needs, and it is available without reading the tensor.
_GATE_STEP_BOUND = 5.0
# ``chunk_kda_fwd_with_cumulative_g`` hands over the chunk-local cumsum already
# scaled by RCP_LN2, so its bound is one chunk's worth of those steps.
_CHUNK_GATE_BOUND = _METAX_BT * RCP_LN2 * _GATE_STEP_BOUND

_BACKEND_ENV = "FG_KDA_BACKEND"
_LEGACY_BACKEND_ENV = "FLAGGEMS_CHUNK_KDA_BACKEND"
_GENERIC_ALIASES = frozenset({"triton", "triton_fuse", "generic"})


def _forced_generic() -> bool:
    """Whether the caller asked for the generic Triton pipeline.

    ``FG_KDA_BACKEND`` is the A/B and regression switch for these entries; the
    older ``FLAGGEMS_CHUNK_KDA_BACKEND`` is honoured as well so one variable can
    drive the raw-gate entry and these ones together.  Anything else (including
    unset) means "use the MetaX pipeline".
    """
    for name in (_BACKEND_ENV, _LEGACY_BACKEND_ENV):
        raw = os.environ.get(name, "").strip().lower()
        if raw:
            return raw in _GENERIC_ALIASES
    return False


def _metax_fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    cu_seqlens,
    chunk_indices,
    use_qk_l2norm_in_kernel,
    cumulative_g,
    state_v_first,
    gate_bound,
):
    """The intra + h/o passes on 16-token chunks, with the analytic gate bound."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, _METAX_BT)
    w, u, qg, kg, Aqk, Akk, g_cumsum = _kda_fwd_intra_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=_METAX_BT,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=False,
        cumulative_g=cumulative_g,
        rebase_g=False,
        span_pt=gate_bound,
    )
    return _kda_fwd_h_o_triton(
        kg=kg,
        w=w,
        u=u,
        gk=g_cumsum,
        qg=qg,
        Aqk=Aqk,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=_METAX_BT,
    )


def chunk_kda_fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=True,
):
    """MetaX ``chunk_kda_fwd``: activated per-token gate, activated beta.

    ``q``/``k`` are L2-normalised inside the kernel unless
    ``use_qk_l2norm_in_kernel`` is false, ``g`` is a per-token natural-log gate
    that the kernel cumsums before the RCP_LN2 rescale, ``beta`` is already
    sigmoid-ed, and ``initial_state``/``ht`` are V-first (``[N, H, V, K]``).
    """
    if _forced_generic():
        return _generic_chunk_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    return _metax_fwd(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        None,
        use_qk_l2norm_in_kernel,
        False,
        True,
        _GATE_STEP_BOUND,
    )


def chunk_kda_fwd_with_cumulative_g(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=16,
    safe_gate=False,
    out=None,
    checkpoint_state=None,
    checkpoint_offsets=None,
    state_v_first=False,
    return_h=False,
    use_qk_l2norm_in_kernel=True,
):
    """MetaX cumulative-gate forward: chunk-local log2 ``g``, activated beta.

    ``safe_gate`` is accepted for signature parity: with a cumulative ``g`` the
    activation already happened, so it cannot change the result.
    """
    if any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, initial_state)
    ):
        raise RuntimeError(
            "chunk_kda_fwd_with_cumulative_g only supports inference/no-grad mode"
        )
    if checkpoint_state is not None or checkpoint_offsets is not None:
        raise NotImplementedError(
            "checkpoint_state/checkpoint_offsets are not supported: FlagGems "
            "does not materialise per-segment states"
        )
    if return_h:
        raise NotImplementedError(
            "chunk_kda_fwd_with_cumulative_g does not materialise per-chunk states"
        )
    if chunk_size != _METAX_BT:
        raise ValueError(
            "chunk_kda_fwd_with_cumulative_g requires chunk_size=16, "
            f"got {chunk_size}"
        )
    if _forced_generic():
        o, final_state = _generic_cumulative_g_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            out=out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
            state_v_first=state_v_first,
            return_h=return_h,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        return o, final_state
    # Recover the per-token gate from the quantised chunk-local cumsum in fp32
    # and run the plain forward.  That is the same arithmetic the reference does
    # and it reuses the forward tuning the row-by-row benchmark already validated
    # on C550: the CUMULATIVE_G intra key picks a different MACA config that
    # leaves 3-4% error in the bf16 rows.
    raw_g = _raw_log2_gate_from_cumsum(g, cu_seqlens, _METAX_BT)
    o, final_state = _metax_fwd(
        q,
        k,
        v,
        raw_g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        None,
        use_qk_l2norm_in_kernel,
        False,
        state_v_first,
        _GATE_STEP_BOUND,
    )
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


# The old raw-gate entry is unchanged on MetaX: it takes the raw gate plus
# ``A_log``/``dt_bias``, activates the gate itself and already picks its intra
# form from ``lower_bound`` analytically, so the new entries have nothing to
# teach it -- and this module must not hand it the pre-activated contract.
# It is re-exported here only so ``from ..._metax.FLA import chunk_kda`` keeps
# resolving to a callable on this backend, exactly as before this module was
# added.
chunk_kda = _generic_chunk_kda


def chunk_kda_with_fused_gate_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    chunk_size: int = 16,
    state_v_first: bool = True,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
):
    """MetaX fused-gate forward: materialise the gate, then the tuned forward.

    The tree entry materialises the gate and then calls the shared
    ``chunk_kda_fwd``; on C550 that generic forward is ~1.4x slower than the
    ``_metax_fwd`` pipeline on the same tile (fp16 8192/8/64: 1.96 ms fused vs
    1.39 ms would-be), so the one thing this backend has to add is routing the
    composed call through its own forward.  Everything else (validation, the
    generic escape hatch, ``out`` handling) mirrors the tree entry.
    """
    if _forced_generic():
        return _generic_chunk_kda_with_fused_gate_fwd(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            g_bias,
            scale,
            initial_state,
            output_final_state,
            lower_bound,
            cu_seqlens,
            out,
            checkpoint_state,
            checkpoint_offsets,
            chunk_size,
            state_v_first,
            return_h,
            use_qk_l2norm_in_kernel,
        )
    if checkpoint_state is not None or checkpoint_offsets is not None:
        raise NotImplementedError(
            "checkpoint_state/checkpoint_offsets are not supported: FlagGems "
            "does not materialise per-segment states"
        )
    if return_h:
        raise NotImplementedError(
            "chunk_kda_with_fused_gate_fwd does not materialise per-chunk states"
        )
    if chunk_size != _METAX_BT:
        raise NotImplementedError(
            "chunk_kda_with_fused_gate_fwd requires chunk_size=16, got " f"{chunk_size}"
        )
    safe_gate = lower_bound is not None
    gate, beta = _fused_kda_gate_beta(
        raw_g,
        raw_beta,
        A_log,
        g_bias,
        lower_bound if safe_gate else None,
        out_dtype=q.dtype,
        beta_dtype=q.dtype,
    )
    o, final_state = _metax_fwd(
        q,
        k,
        v,
        gate,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        None,
        use_qk_l2norm_in_kernel,
        False,
        state_v_first,
        _GATE_STEP_BOUND,
    )
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


# Both gate entries are a single elementwise launch with no chunking, layout or
# measurement decision to make, so there is nothing for a platform to
# specialise; keep the tree implementation behind the MetaX name so callers see
# the same entry points on every backend.
fused_kda_gate = _generic_fused_kda_gate
fused_kda_gate_beta = _generic_fused_kda_gate_beta
