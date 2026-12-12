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

"""Hopper (SM90) fused W4A16 (INT4 uint4b8 & MXFP4) and W8A16 (FP8) MoE kernels."""

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_launcher import (
    fused_marlin_moe_w8a16_fp8_hopper,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.launcher import (
    fused_marlin_moe_w4a16_int4_hopper,
    fused_marlin_moe_w4a16_mxfp4_hopper,
)

__all__ = [
    "fused_marlin_moe_w4a16_int4_hopper",
    "fused_marlin_moe_w4a16_mxfp4_hopper",
    "fused_marlin_moe_w8a16_fp8_hopper",
]
