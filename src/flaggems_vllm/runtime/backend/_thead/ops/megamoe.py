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

"""Public PPU exports for the INT8 expert-parallel MegaMoE kernel."""

from __future__ import annotations

import logging

import torch

from flaggems_vllm.runtime.backend._thead.mega.megamoe.api import (
    FusedMegaMoEContext,
    MegaMoEConfig,
    MegaMoEContext,
    pack_gate_up_rows,
    peer_buffer_sizes,
)
from flaggems_vllm.runtime.backend._thead.mega.megamoe.kernel import launch_megamoe

logger = logging.getLogger(__name__)


def megamoe(
    hidden_states: torch.Tensor,
    input_scales: torch.Tensor,
    w1: torch.Tensor,
    w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    context: MegaMoEContext,
) -> torch.Tensor:
    """Dispatch INT8 tokens, run the experts and combine into a BF16 output.

    Pass hidden_states [T, 2048] and FP32 input_scales [T, 1]. The real
    activation is hidden_states * input_scales. Expert weights are tiled
    INT8 with FP32 scales per output channel. IDs are INT32/INT64 and
    routing weights are FP32, both [T, 8]. No input quantizer runs here.

    Callers that already exchanged metadata may provide both scales and
    IDs in source-rank order as [EP, T, 1] and [EP, T, 8]. Pass the local
    INT8 rows in either case. Using the local tok_tab buffer as the input
    avoids a copy. All ranks must use the same layout and stream ordering.
    """
    logger.debug("GEMS_THEAD MEGAMOE")
    if not isinstance(context, MegaMoEContext):
        raise TypeError("context must be a MegaMoEContext")
    return launch_megamoe(
        context,
        hidden_states,
        input_scales,
        w1,
        w1_scales,
        w2,
        w2_scales,
        topk_weights,
        topk_ids,
    )


__all__ = [
    "FusedMegaMoEContext",
    "MegaMoEConfig",
    "MegaMoEContext",
    "megamoe",
    "pack_gate_up_rows",
    "peer_buffer_sizes",
]
