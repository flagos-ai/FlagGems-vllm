# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 fused cache writer for Hygon BW."""

from contextlib import contextmanager

import triton


@contextmanager
def flat_memory_lowering():
    """Use flat accesses instead of the gfx936 clang-18 buffer lowering."""
    hcu = getattr(getattr(triton, "knobs", None), "hcu", None)
    if hcu is None or not hasattr(hcu, "use_buffer_ops"):
        yield False
        return
    # Match MegaMoE's workaround for malformed make.buffer.rsrc IR. Restore
    # the runtime knob after this operator's JIT launch.
    with hcu.scope():
        hcu.use_buffer_ops = False
        yield True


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
