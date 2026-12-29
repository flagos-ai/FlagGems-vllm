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
* the intra pass proves the gate span of every tile itself and only then takes
  the fast factorised form.  An analytic bound is tempting (the factorised form
  measures 0.756 ms, the general form 1.12 ms, and one host-side span reduction
  costs 0.17 ms of sync), but the raw/cumulative entries hand in a user gate
  with no metadata: a gate that deepens past the assumed per-step bound
  overflows ``exp2(-g)`` in f32 and turns the whole row into NaN
  (``_repro/probe_intra_form.py`` on a C550: 4.19 M NaNs at 1.25x the stress
  gate, while the difference form stays finite).  Measuring on the host is
  correct but taxes the rows below T=4096; reducing the tile in the kernel
  costs two cheap reductions, needs no round trip, and falls back to the
  difference form for the deep tiles alone.
* the state stays V-first end to end, which is the layout the fused h/o pass
  wants (K-first forces a transposed 64 x BV tile inside the serial loop).

``FG_KDA_BACKEND=triton`` (or the older ``FLAGGEMS_CHUNK_KDA_BACKEND=triton``)
routes every entry back to the generic implementation so the two can be
compared in place.
"""

import logging
import os

import torch

from flaggems_vllm.ops.FLA.chunk_kda import (
    _fused_kda_gate_beta,
    _validate_chunk_kda_inputs,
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
from flaggems_vllm.runtime.backend._metax.ops.FLA.kda_ho_seg import (
    _kda_fwd_h_o_triton_metax,
)
from flaggems_vllm.runtime.backend._metax.ops.FLA.kda_intra import (
    _kda_fwd_intra_triton_metax,
)
from flaggems_vllm.runtime.backend._metax.ops.FLA.kda_prefill_tle import (
    can_use_metax_tle_kda_prefill,
    chunk_kda_prefill_tle_metax,
)

logger = logging.getLogger(__name__)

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
):
    """The intra + h/o passes on 16-token chunks.

    The intra pass proves the gate span of every tile itself, so no gate
    metadata is needed from the entry points; the fused entry's
    ``lower_bound`` only shapes the gate itself.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, _METAX_BT)
    w, u, qg, kg, Aqk, Akk, g_cumsum = _kda_fwd_intra_triton_metax(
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
    )
    return _kda_fwd_h_o_triton_metax(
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
    logger.debug("GEMS_METAX CHUNK_KDA_FWD")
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
    logger.debug("GEMS_METAX CHUNK_KDA_FWD_WITH_CUMULATIVE_G")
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
    # Feed the chunk-local cumulative log2 gate straight to the intra pass.
    # With the pinned single-cell intra space on C550 all 13 cumulative-g
    # accuracy cases (fp16/bf16, dense/varlen/GQA/state layouts) match the
    # reference, and skipping the raw-gate recovery kernel removes an extra
    # pass over [B, T, H, K] on every call (0.822x -> 0.847x on the smallest
    # T=1024 bf16 row).
    o, final_state = _metax_fwd(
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
        True,
        state_v_first,
    )
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    safe_gate: bool = True,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 16,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """MetaX raw-gate KDA prefill with CommonIR/TLE fast path."""
    logger.debug("GEMS_METAX CHUNK_KDA")
    A_log = kwargs.get("A_log")
    dt_bias = kwargs.get("dt_bias")
    if not _forced_generic() and can_use_metax_tle_kda_prefill(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        lower_bound,
        cu_seqlens,
        chunk_size,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        allow_neg_eigval=allow_neg_eigval,
        max_t_k64=None,
    ):
        _validate_chunk_kda_inputs(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
        )
        return chunk_kda_prefill_tle_metax(
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            lower_bound=float(lower_bound),
            state_v_first=state_v_first,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            apply_sigmoid_beta=use_beta_sigmoid_in_kernel,
            chunk_size=chunk_size,
        )
    return _generic_chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        **kwargs,
    )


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
    logger.debug("GEMS_METAX CHUNK_KDA_WITH_FUSED_GATE_FWD")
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
    if can_use_metax_tle_kda_prefill(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        g_bias,
        lower_bound,
        cu_seqlens,
        chunk_size,
        max_t_k64=1024,
    ):
        o, final_state = chunk_kda_prefill_tle_metax(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            g_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            lower_bound=float(lower_bound),
            state_v_first=state_v_first,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            apply_sigmoid_beta=True,
            chunk_size=chunk_size,
        )
    else:
        gate, beta = _fused_kda_gate_beta(
            raw_g,
            raw_beta,
            A_log,
            g_bias,
            lower_bound,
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
