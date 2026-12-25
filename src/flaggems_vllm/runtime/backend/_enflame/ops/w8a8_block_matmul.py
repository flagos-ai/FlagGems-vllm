# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Block-scaled W8A8 matmul for Enflame GCU.

Enflame uses the FP8 block-scaled GEMM path, matching the NVIDIA backends.
"""

from typing import List

import torch

from flaggems_vllm.runtime.backend._enflame.ops.w8a8_block_fp8_matmul import (
    w8a8_block_fp8_matmul,
)

__all__ = ["w8a8_block_matmul"]


def w8a8_block_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: List[int],
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Return A @ B.T with per-token-group and per-weight-block scales."""
    return w8a8_block_fp8_matmul(A, B, As, Bs, block_size, output_dtype)
