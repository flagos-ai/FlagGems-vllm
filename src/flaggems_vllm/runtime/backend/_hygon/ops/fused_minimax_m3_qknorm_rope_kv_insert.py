# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 fused cache writer for Hygon BW."""


def launch_config(tokens: int, heads: int) -> tuple[int, int]:
    # Wave64 groups share the RoPE row and cache metadata. For decode, use
    # one wave per small group; larger grids use four independent waves per
    # CTA, then pack more heads per wave once memory throughput dominates.
    if tokens <= 16:
        return (1, 1) if heads <= 12 else (2, 1)
    if tokens <= 512:
        return 4, 4
    if tokens >= 4096 and heads >= 20:
        return 8, 2
    return 4, 1
