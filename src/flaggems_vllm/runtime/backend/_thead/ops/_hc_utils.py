# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import triton
import triton.language as tl


@triton.jit
def _hc_cast(value, dtype: tl.constexpr):
    return value.to(dtype)
