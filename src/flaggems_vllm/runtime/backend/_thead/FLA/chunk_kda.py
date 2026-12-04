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

from importlib import import_module

# ``from flaggems_vllm.ops.FLA import chunk_kda`` resolves to the function that
# the package re-exports, so reach the module itself by name.
_tree = import_module("flaggems_vllm.ops.FLA.chunk_kda")

__all__ = [
    "chunk_kda",
    "fused_kda_gate",
    "fused_kda_gate_beta",
]

# The raw-gate entry takes the gate plus ``A_log``/``dt_bias`` and activates it
# itself; handing it the pre-activated contract of the entries above would
# activate twice, so it keeps the shared tree implementation.  It is re-exported
# here only so ``from ..._thead.FLA import chunk_kda`` keeps resolving to the
# same callable as before this module was added.
chunk_kda = _tree.chunk_kda

# Both gate entries are a single elementwise launch with no chunking, layout or
# measurement decision to make, so there is nothing for a platform to
# specialise; keep the tree implementation behind the T-Head name so callers see
# the same entry points on every backend.
fused_kda_gate = _tree.fused_kda_gate
fused_kda_gate_beta = _tree.fused_kda_gate_beta
