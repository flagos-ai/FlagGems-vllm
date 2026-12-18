# SPDX-License-Identifier: Apache-2.0
"""NVIDIA KDA forward for the vLLM-side entry points.

The entries moved in from kda-bench (``chunk_kda_fwd``,
``chunk_kda_fwd_with_cumulative_g``, ``fused_kda_gate``,
``fused_kda_gate_beta``) receive an **already activated** gate and an already
``sigmoid``-ed beta.  ``chunk_kda`` cannot serve that contract: it applies the
gate activation itself, so routing these entries at it would activate the gate
twice.  What this module owns is the NVIDIA *policy* around the shared Triton
passes, not another copy of them.

* ``BT`` is pinned to 16.  ``_kda_pick_chunk_size`` reaches the same answer for
  every shape this entry sees -- its grid rule keeps the 32-token scan for
  under-filled ``B*HV <= 8`` grids only, and 32-token chunks lost on the H100
  whenever the grid was full -- so the entry does not pay for the decision at
  all.
* the intra form comes from the gate's analytic bound instead of a per-call
  measurement.  ``_intra_span_is_bounded`` only wants ``max(-lo, hi)`` of the
  per-token gate, and a KDA gate produced by the reference activation
  ``lower_bound * sigmoid(...)`` is bounded by ``|lower_bound|`` by construction,
  so that number is known without touching the tensor.  The alternative is a
  min/max reduction over the whole gate plus the ``tolist()`` sync it needs to
  come back to the host, which stalls the launch stream -- exactly the cost this
  entry exists to avoid.  ``FG_KDA_INTRA_FORM=fact`` (or ``=diff``) still
  overrides the choice.
* the state pass runs V-first, which is the layout the fused h/o kernel wants on
  this part (``_prefer_v_first_state``: K-first forces a transposed ``64 x BV``
  tile inside the serial loop).  The conversion happens around the call, so
  callers keep the state layout they asked for.

``FG_KDA_BACKEND=triton`` (or the older ``FLAGGEMS_CHUNK_KDA_BACKEND=triton``)
routes every entry back to the generic implementation so the two can be compared
in place.
"""

import os

import torch

from flaggems_vllm.ops.FLA.chunk_kda import (
    RCP_LN2,
    _fused_kda_gate_beta,
    _kda_fwd_h_o_triton,
    _kda_fwd_intra_triton,
    _prefer_v_first_state,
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

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_beta",
]

# 16-token chunks: the granularity the h/o pass folds its serial loop at on this
# part, and the one `_kda_pick_chunk_size` keeps for the full-grid shapes.
_NVIDIA_BT = 16

# The reference KDA gate activation is ``lower_bound * sigmoid(...)`` with
# ``lower_bound = -5`` (chunk_kda's default), so one step of the per-token log
# gate never leaves ``[-5, 0]``.  That is the whole bound the intra form needs,
# and it is available without reading the tensor.
_GATE_STEP_BOUND = 5.0
# ``chunk_kda_fwd_with_cumulative_g`` hands over the chunk-local cumsum already
# scaled by RCP_LN2, so its bound is one chunk's worth of those steps -- the same
# 115.4 log2 the 16-token factorised intra path already lives with, just under
# the 120 the f32 factors stay exact in.
_CHUNK_GATE_BOUND = _NVIDIA_BT * RCP_LN2 * _GATE_STEP_BOUND

_BACKEND_ENV = "FG_KDA_BACKEND"
_LEGACY_BACKEND_ENV = "FLAGGEMS_CHUNK_KDA_BACKEND"
_GENERIC_ALIASES = frozenset({"triton", "triton_fuse", "generic"})


def _forced_generic() -> bool:
    """Whether the caller asked for the generic Triton pipeline.

    ``FG_KDA_BACKEND`` is the A/B and regression switch for these entries; the
    older ``FLAGGEMS_CHUNK_KDA_BACKEND`` is honoured as well so one variable can
    drive the raw-gate entry and these ones together.  Anything else (including
    unset) means "use the NVIDIA pipeline".
    """
    for name in (_BACKEND_ENV, _LEGACY_BACKEND_ENV):
        raw = os.environ.get(name, "").strip().lower()
        if raw:
            return raw in _GENERIC_ALIASES
    return False


def _nvidia_fwd(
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
        chunk_indices = prepare_chunk_indices(cu_seqlens, _NVIDIA_BT)
    w, u, qg, kg, Aqk, Akk, g_cumsum = _kda_fwd_intra_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=_NVIDIA_BT,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=False,
        cumulative_g=cumulative_g,
        rebase_g=False,
        span_pt=gate_bound,
    )

    # The fused h/o kernel is materially faster when the running state is kept
    # V-first: the K-first layout forces a transposed 64 x BV tile inside the
    # serial loop.  Convert on the way in and out so a caller that asked for the
    # K-first layout keeps it.
    v_first = _prefer_v_first_state()
    if v_first and initial_state is not None and not state_v_first:
        initial_state = initial_state.transpose(-1, -2).contiguous()

    o, final_state = _kda_fwd_h_o_triton(
        kg=kg,
        w=w,
        u=u,
        gk=g_cumsum,
        qg=qg,
        Aqk=Aqk,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=True if v_first else bool(state_v_first),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=_NVIDIA_BT,
    )

    if v_first and final_state is not None and not state_v_first:
        final_state = final_state.transpose(-1, -2).contiguous()
    return o, final_state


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
    """NVIDIA ``chunk_kda_fwd``: activated per-token gate, activated beta.

    ``q``/``k`` are L2-normalised inside the kernel unless
    ``use_qk_l2norm_in_kernel`` is false, ``g`` is the already activated per-token
    gate in natural-log space that the kernel cumsums before the RCP_LN2 rescale,
    ``beta`` is already sigmoid-ed, and ``initial_state``/``ht`` are V-first
    (``[N, H, V, K]``), the layout this tree's FLA entry has always used.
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
    return _nvidia_fwd(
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
    """NVIDIA cumulative-gate forward: chunk-local log2 ``g``, activated beta.

    ``g`` is the chunk-local cumulative gate already scaled by ``RCP_LN2``, so
    ``state_v_first=False`` keeps the K-first state layout vLLM's
    ``_chunk_kda_fwd_with_cumulative_g`` uses for its zero-copy ``h0``.

    ``safe_gate`` is accepted for signature parity: with a cumulative ``g`` the
    activation already happened, so it cannot change the result.
    """
    # The kernels build no autograd graph, so a caller that wants gradients would
    # silently get a detached result.  Gate on the inputs rather than on
    # `torch.is_grad_enabled()`: vLLM calls this under the ambient grad mode of
    # the surrounding inference step, which is enabled but never differentiated.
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
    if chunk_size != _NVIDIA_BT:
        raise ValueError(
            "chunk_kda_fwd_with_cumulative_g requires chunk_size=16, "
            f"got {chunk_size}"
        )
    if _forced_generic():
        return _generic_cumulative_g_fwd(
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
    o, final_state = _nvidia_fwd(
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
        True,
        state_v_first,
        _CHUNK_GATE_BOUND,
    )
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


# The old raw-gate entry is unchanged on NVIDIA: it takes the raw gate plus
# ``A_log``/``dt_bias``, activates the gate itself and already picks its chunk
# size and intra form from the tree policy, so the new entries have nothing to
# teach it -- and this module must not hand it the pre-activated contract.  It is
# re-exported here only so ``from ..._nvidia.FLA import chunk_kda`` keeps
# resolving to a callable on this backend.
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused-gate KDA forward; hoist the gate on NVIDIA's weak regimes.

    Short wide-head rows (T<1024, K=V=128) and long K<=128 rows use the
    analytic-bound NVIDIA forward instead of the shared inline path.  The
    latter picks the 32-token intra path for under-filled grids, which skips
    the exact segmented h/o compose; hoisting lets those long rows reuse the
    NVIDIA BT16 forward and its segmented h/o scan.
    """
    if checkpoint_state is not None or checkpoint_offsets is not None:
        raise NotImplementedError(
            "checkpoint_state/checkpoint_offsets are not supported: FlagGems "
            "does not materialise per-segment states"
        )
    if return_h:
        raise NotImplementedError(
            "chunk_kda_with_fused_gate_fwd does not materialise per-chunk states"
        )
    if chunk_size != _NVIDIA_BT:
        raise NotImplementedError(
            f"chunk_kda_with_fused_gate_fwd requires chunk_size=16, got {chunk_size}"
        )
    long_small_head = q.shape[1] >= 1024 and k.shape[-1] <= 128
    short_wide_head = q.shape[1] < 1024 and k.shape[-1] >= 128
    if not _forced_generic() and state_v_first and (long_small_head or short_wide_head):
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
        o, final_state = _nvidia_fwd(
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


# Both gate entries are a single elementwise launch with no chunking, layout or
# measurement decision to make, and the tree kernel is already the NVIDIA one:
# it pins ``_GATE_BT = 16`` on non-MACA parts and passes ``_pdl_enabled()``, the
# NVIDIA programmatic dependent launch.  Nothing is left for a platform to
# specialise, so keep the tree implementation behind the NVIDIA name and let
# callers see the same entry points on every backend.
fused_kda_gate = _generic_fused_kda_gate
fused_kda_gate_beta = _generic_fused_kda_gate_beta
