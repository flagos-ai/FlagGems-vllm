# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.launcher import (
    launch_attention,
)
from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.prefill import (
    SUPPORTS_D128_TLE_ATTENTION,
)

__all__ = ["SUPPORTS_D128_TLE_ATTENTION", "launch_attention"]
