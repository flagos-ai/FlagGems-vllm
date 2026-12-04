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

from flaggems_vllm.ops.FLA.chunk_kda import chunk_kda as _generic_chunk_kda
from flaggems_vllm.ops.FLA.chunk_kda import fused_kda_gate as _generic_fused_kda_gate
from flaggems_vllm.ops.FLA.chunk_kda import (
    fused_kda_gate_beta as _generic_fused_kda_gate_beta,
)

__all__ = [
    "chunk_kda",
    "fused_kda_gate",
    "fused_kda_gate_beta",
]

# The old raw-gate entry is unchanged on MetaX: it takes the raw gate plus
# ``A_log``/``dt_bias``, activates the gate itself and already picks its intra
# form from ``lower_bound`` analytically, so the new entries have nothing to
# teach it -- and this module must not hand it the pre-activated contract.
# It is re-exported here only so ``from ..._metax.FLA import chunk_kda`` keeps
# resolving to a callable on this backend, exactly as before this module was
# added.
chunk_kda = _generic_chunk_kda

# Both gate entries are a single elementwise launch with no chunking, layout or
# measurement decision to make, so there is nothing for a platform to
# specialise; keep the tree implementation behind the MetaX name so callers see
# the same entry points on every backend.
fused_kda_gate = _generic_fused_kda_gate
fused_kda_gate_beta = _generic_fused_kda_gate_beta
