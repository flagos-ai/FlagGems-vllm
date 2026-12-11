# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA native MiniMax M3 workload matching the BF16 fused cache benchmark."""

from baseline.minimax_qknorm_rope_cache import (
    DTYPES,
    IS_INPLACE,
    MUTATED_INPUTS,
    build_inputs,
    config,
    key_shape,
    native,
)

OP_NAME = "fused_minimax_m3_qknorm_rope_kv_insert"


def grid():
    return [
        {"tokens": t, "heads": 8, "block_size": b}
        for t in (16, 128, 192, 256)
        for b in (16, 64)
    ]


__all__ = [
    "DTYPES",
    "IS_INPLACE",
    "MUTATED_INPUTS",
    "OP_NAME",
    "build_inputs",
    "config",
    "grid",
    "key_shape",
    "native",
]
