# SPDX-License-Identifier: Apache-2.0
"""T-Head PPU chunk-KDA forward for the vLLM-side entry points.

The four vLLM KDA entries (``chunk_kda_fwd``, ``chunk_kda_fwd_with_cumulative_g``
and the two gate helpers) arrive with an already-activated gate and an
already-sigmoided beta, so they can call the shared Triton intra and h/o kernels
directly and leave out the raw-gate pass.  The old ``_thead`` file at this path
kept its own copy of the intra and h/o kernels for the raw-gate ``chunk_kda``
entry, which no dispatch ever bound; it is replaced by this router so the PPU
runs the same tuned Triton kernels as the rest of the tree (``_thead``'s
``tune_configs.yaml`` pins their four-cell bracket).

What is T-Head specific is the chunk-size policy.  Whatever the intra and h/o
passes run at has to be decided once for both, and ``_kda_pick_chunk_size``
answers that by measuring the per-token gate range (``_gate_range``: two Triton
launches plus a host ``tolist()``).  On the PPU that measurement is 54.6 us at
T=8192 (median of 5 x 50 Event-timed launches, 30 warmups) while the elementwise
work it measures is a single pass over 8 MiB of gate.  The 32-token path does not
need it at all: ``_kda_fwd_intra_triton`` dispatches to the 32-token kernel
before it ever consults ``span_pt``, so a 32-token choice makes the read pure
overhead.  This module therefore reproduces the generic rule without the read and
passes the analytic gate-step bound instead: the reference activation is
``-5 * sigmoid(...)``, so one per-token step never leaves ``[-5, 0]`` and one
cumulative chunk never exceeds ``16 * RCP_LN2 * 5`` log2.  That is exactly the
decision the measured span produces for contract inputs, without the sync, and
it still yields to ``FG_KDA_INTRA_FORM`` and friends through the shared
``_intra_span_is_bounded`` helper.  Rows shorter than 1024 tokens get the same
bound rather than the shared rule's "do not measure": the bound is free, and
without it those rows fall back to the general intra form, which costs 3.1x at
T=512 K=V=128 on the PPU.

Measured on the PPU (PPU-ZW810E, B=1, H=HV=8, K=V=64, 30 warmups, 5 x 50
torch.cuda.Event pairs, median): at T=2048 the 32-token intra is 0.131 ms vs
0.172 ms and h/o 0.124 ms vs 0.165 ms; at T=8192 intra is 0.301 ms vs 0.268 ms
(16-token wins there) and h/o 0.325 ms vs 0.482 ms, so 32 tokens wins overall,
1.32x at 2048 and 1.11x at 8192 once the gate read is counted on the 16 side.

``FG_KDA_BACKEND`` (or the older ``FLAGGEMS_CHUNK_KDA_BACKEND``) set to
``triton``/``generic``/``triton_fuse`` routes both entries back to the tree
implementation for A/B and regression runs.
"""

import os
from importlib import import_module

import torch

from flaggems_vllm.ops.FLA.index import prepare_chunk_indices

# ``from flaggems_vllm.ops.FLA import chunk_kda`` resolves to the function that
# the package re-exports, so reach the module itself by name.
_tree = import_module("flaggems_vllm.ops.FLA.chunk_kda")

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_beta",
]

# The reference KDA gate activation is ``lower_bound * sigmoid(...)`` with
# ``lower_bound = -5``, so one per-token natural-log gate step stays inside
# ``[-5, 0]``.  That is the whole bound the intra form needs and it is available
# without reading the tensor, which is what removes the host sync below.
_GATE_STEP_BOUND = 5.0
# ``chunk_kda_fwd_with_cumulative_g`` hands over the chunk-local cumsum already
# scaled by RCP_LN2, so its bound is one 16-token chunk's worth of those steps.
_CHUNK_GATE_BOUND = 16 * _tree.RCP_LN2 * _GATE_STEP_BOUND

_BACKEND_ENV = "FG_KDA_BACKEND"
_LEGACY_BACKEND_ENV = "FLAGGEMS_CHUNK_KDA_BACKEND"
_GENERIC_ALIASES = frozenset({"triton", "triton_fuse", "generic"})


def _forced_generic() -> bool:
    """Whether the caller asked for the generic Triton pipeline.

    ``FG_KDA_BACKEND`` is the A/B and regression switch for these entries; the
    older ``FLAGGEMS_CHUNK_KDA_BACKEND`` is honoured as well so one variable can
    drive the raw-gate entry and these ones together.  Anything else (including
    unset) means "use the T-Head pipeline".
    """
    for name in (_BACKEND_ENV, _LEGACY_BACKEND_ENV):
        raw = os.environ.get(name, "").strip().lower()
        if raw:
            return raw in _GENERIC_ALIASES
    return False


def _thead_pick_chunk_size(q, v, g, chunk_size, cumulative_g):
    """Mirror of the shared pick rule, minus its gate-range read.

    Returns ``(chunk_size, span_pt)``; ``span_pt`` is the analytic bound the
    16-token path should use, and ``None`` where the shared rule would also pass
    ``None`` (early bail-outs) or where it does not matter (32-token path).
    """
    if not _tree._KDA_BT32_ENABLED or chunk_size != 16:
        return chunk_size, None
    t_len = q.shape[1]
    if t_len < 32 or t_len % 32:
        return chunk_size, None
    if _tree._is_maca_device():
        return chunk_size, None
    bound = _CHUNK_GATE_BOUND if cumulative_g else _GATE_STEP_BOUND
    if t_len < 1024:
        # The shared rule skips the gate-range measurement on rows this small
        # because the device sync costs more than the factorised form saves.
        # The analytic bound here is free, and handing it down is what flips
        # the intra pass to the factorised kernel: at T=512, K=V=128 that is
        # 0.2827 ms -> 0.0915 ms on the PPU (16-token chunk; the 32-token
        # geometry is slower at 0.1430 ms, and much slower once H=32).
        return chunk_size, bound
    if not _tree._intra_span_is_bounded(
        g,
        None,
        16,
        activate=False,
        cumulative=cumulative_g,
        span_pt=bound,
    ):
        # Only reachable through FG_KDA_INTRA_FORM=diff: the shared pick keeps
        # 16 tokens there too, so match it and let the wrapper measure.
        return chunk_size, None
    if not _tree._KDA_BT32_FORCE and q.shape[0] * v.shape[2] > 8:
        is_npu = q.device.type == "npu"
        if is_npu:
            if not (q.dtype == torch.float16 and v.shape[3] <= 64):
                return chunk_size, bound
        elif _tree._is_nvidia_device() or not (v.shape[3] <= 64 and t_len >= 2048):
            return chunk_size, bound
    return 32, None


def _thead_fwd(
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
    """The intra + h/o passes on the shared kernels, with the PPU chunk size."""
    bt, span_pt = _thead_pick_chunk_size(q, v, g, 16, cumulative_g)
    if bt != 16 and chunk_indices is not None:
        # The caller supplied chunk indices at its own grain.  They are one of
        # the pass's launch geometries, so a 32-token pass needs 32-token
        # indices; rebuild them when the layout allows it and otherwise stay at
        # 16 tokens rather than indexing the wrong chunks (same fallback as the
        # shared entry).
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, bt)
        else:
            bt, span_pt = 16, None
    # a caller that cumsummed g itself may have done it at 16 grain
    rebase_g = bool(cumulative_g and bt != 16)

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, bt)

    w, u, qg, kg, Aqk, _Akk, g_cumsum = _tree._kda_fwd_intra_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=bt,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=False,
        cumulative_g=cumulative_g,
        rebase_g=rebase_g,
        span_pt=span_pt,
    )

    # The shared entry keeps the running state V-first on NVIDIA only (or on an
    # explicit FG_KDA_STATE_V_FIRST); mirror that conversion so the env switch
    # behaves the same on this backend.
    v_first = _tree._prefer_v_first_state()
    if v_first and initial_state is not None and not state_v_first:
        initial_state = initial_state.transpose(-1, -2).contiguous()

    o, final_state = _tree._kda_fwd_h_o_triton(
        kg=kg,
        w=w,
        u=u,
        gk=g_cumsum,
        qg=qg,
        Aqk=Aqk,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=True if v_first else state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=bt,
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
    """T-Head ``chunk_kda_fwd``: activated per-token gate, activated beta.

    ``q``/``k`` are L2-normalised inside the kernel unless
    ``use_qk_l2norm_in_kernel`` is false, ``g`` is a per-token natural-log gate
    that the kernel cumsums before the RCP_LN2 rescale, ``beta`` is already
    sigmoid-ed, and ``initial_state``/``ht`` are V-first (``[N, H, V, K]``).
    """
    if _forced_generic():
        return _tree.chunk_kda_fwd(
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
    return _thead_fwd(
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
    """T-Head cumulative-gate forward: chunk-local log2 ``g``, activated beta.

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
    if chunk_size != 16:
        raise ValueError(
            "chunk_kda_fwd_with_cumulative_g requires chunk_size=16, "
            f"got {chunk_size}"
        )
    if _forced_generic():
        o, final_state = _tree.chunk_kda_fwd_with_cumulative_g(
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
    o, final_state = _thead_fwd(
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
    )
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


# The raw-gate entry takes the gate plus ``A_log``/``dt_bias`` and activates it
# itself; handing it the pre-activated contract of the entries above would
# activate twice, so it keeps the shared tree implementation.  It is re-exported
# here only so ``from ..._thead.FLA import chunk_kda`` keeps resolving to the
# same callable as before this module was added.
chunk_kda = _tree.chunk_kda

# ``chunk_kda_with_fused_gate_fwd`` is the one-shot fused-gate entry: gate
# activation, in-chunk cumsum and forward are folded into one call.  This
# backend has no fused-gate kernel of its own, so the entry reuses the tree
# implementation instead of copying it; the real per-backend gains stay on the
# ``chunk_kda_fwd``/``chunk_kda_fwd_with_cumulative_g`` entries above.
# The public chunk_kda_with_fused_gate uses the separate ops.FLA implementation.
chunk_kda_with_fused_gate_fwd = _tree.chunk_kda_with_fused_gate_fwd

# Both gate entries are a single elementwise launch with no chunking, layout or
# measurement decision to make, so there is nothing for a platform to
# specialise; keep the tree implementation behind the T-Head name so callers see
# the same entry points on every backend.
fused_kda_gate = _tree.fused_kda_gate
fused_kda_gate_beta = _tree.fused_kda_gate_beta
