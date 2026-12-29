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

from flaggems_vllm.extensions.ops.moe_align_block_size_small_fused import (
    moe_align_block_size_small_fused,
)

__all__ = ["moe_align_block_size_small_fused"]
