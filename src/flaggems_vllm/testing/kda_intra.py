# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent KKT + triangular solve baseline for KDA intra benchmarks."""

from flaggems_vllm.ops.FLA.chunk_kda_fwd_intra import _chunk_kda_fwd_intra_reference


def portable_intra_baseline(
    q, k, gk, beta, scale, chunk_size=64, cu_seqlens=None, chunk_indices=None
):
    # Dispatching the public entry here would benchmark the backend against itself.
    return _chunk_kda_fwd_intra_reference(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
    )
