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

"""Hygon W8A8 expert-parallel MegaMoE (INT8 gfx936 and FP8 gfx938)."""

from flaggems_vllm.runtime.backend._hygon.mega.megamoe.api import (
    MegaMoEContext,
    MegaMoETileConfig,
    MegaMoEWeights,
    default_tile_config,
    megamoe_int8,
    prepare_megamoe_int8,
)
from flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8 import (
    HygonFP8MegaMoELocalScratchPool,
    HygonFP8MegaMoEWeights,
    HygonFP8MegaMoEWorkspace,
    megamoe_fp8,
    prepare_hidden,
)

__all__ = [
    "HygonFP8MegaMoELocalScratchPool",
    "HygonFP8MegaMoEWeights",
    "HygonFP8MegaMoEWorkspace",
    "MegaMoEContext",
    "MegaMoETileConfig",
    "MegaMoEWeights",
    "default_tile_config",
    "megamoe_fp8",
    "megamoe_int8",
    "prepare_hidden",
    "prepare_megamoe_int8",
]
