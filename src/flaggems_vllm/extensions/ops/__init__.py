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

"""Generic ("公版") implementations of extension operators.

Every file here implements one operator with the official upstream Triton
compiler, so it runs on any backend. Vendor specializations belong under
``extensions/backends/_<vendor>[/<arch>]/ops/`` instead.
"""

from flaggems_vllm.extensions.ops.hy4_flash_engram_gate import hy4_flash_engram_gate
from flaggems_vllm.extensions.ops.hy4_flash_engram_lookup_norm import (
    hy4_flash_engram_lookup_norm,
)
from flaggems_vllm.extensions.ops.hy4_flash_engram_residual import (
    hy4_flash_engram_residual,
)
from flaggems_vllm.extensions.ops.hy4_flash_gather_groups import hy4_flash_gather_groups
from flaggems_vllm.extensions.ops.hy4_flash_write_pool import hy4_flash_write_pool
from flaggems_vllm.extensions.ops.hy4_flash_write_tails import hy4_flash_write_tails

__all__ = [
    "hy4_flash_engram_gate",
    "hy4_flash_engram_lookup_norm",
    "hy4_flash_engram_residual",
    "hy4_flash_gather_groups",
    "hy4_flash_write_pool",
    "hy4_flash_write_tails",
]
