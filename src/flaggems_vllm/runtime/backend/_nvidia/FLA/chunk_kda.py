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

# The old raw-gate entry is unchanged on NVIDIA: it takes the raw gate plus
# ``A_log``/``dt_bias``, activates the gate itself and already picks its chunk
# size and intra form from the tree policy, so the new entries have nothing to
# teach it -- and this module must not hand it the pre-activated contract.  It is
# re-exported here only so ``from ..._nvidia.FLA import chunk_kda`` keeps
# resolving to a callable on this backend.
chunk_kda = _generic_chunk_kda

# Both gate entries are a single elementwise launch with no chunking, layout or
# measurement decision to make, and the tree kernel is already the NVIDIA one:
# it pins ``_GATE_BT = 16`` on non-MACA parts and passes ``_pdl_enabled()``, the
# NVIDIA programmatic dependent launch.  Nothing is left for a platform to
# specialise, so keep the tree implementation behind the NVIDIA name and let
# callers see the same entry points on every backend.
fused_kda_gate = _generic_fused_kda_gate
fused_kda_gate_beta = _generic_fused_kda_gate_beta
