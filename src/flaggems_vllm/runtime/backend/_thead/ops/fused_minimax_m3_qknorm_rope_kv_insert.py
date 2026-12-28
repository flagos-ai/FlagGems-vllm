# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 fused cache writer for T-Head PPU."""


def launch_config(tokens: int, heads: int) -> tuple[int, int]:
    # One warp handles multiple heads when the grid is large enough to fill
    # the 64 PPU SMs. Smaller batches are limited by dispatch latency.
    return (4, 1) if tokens * heads >= 4096 else (2, 1)
