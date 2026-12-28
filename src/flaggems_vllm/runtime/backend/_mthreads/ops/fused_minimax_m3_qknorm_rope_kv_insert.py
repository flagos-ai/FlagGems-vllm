# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 launch policy for MTT S5000."""


def launch_config(tokens: int, heads: int) -> tuple[int, int]:
    # Warp32 decode uses one head per CTA. Wider groups reuse RoPE and
    # weights at prefill sizes; wave count is tuned for the S5000 compiler.
    if tokens <= 64:
        return 1, 1
    if tokens <= 128 or heads > 12:
        return 8, 8
    if 512 < tokens <= 1024:
        return 4, 2
    return 4, 4
