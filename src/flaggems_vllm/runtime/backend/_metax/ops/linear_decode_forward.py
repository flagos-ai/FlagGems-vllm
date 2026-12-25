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

"""MetaX decode uses fixed tile choices to avoid repeated autotuning writes to the KV cache."""

import logging

import torch

from flaggems_vllm.ops.linear_decode_forward import _launch_decode, _validate_decode

logger = logging.getLogger(__name__)


def linear_decode_forward(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update active slots in place and return contiguous [B, H * D] output."""
    logger.debug("GEMS_METAX LINEAR_DECODE_FORWARD")
    _validate_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE, "cuda")
    b, h, _, d = q.shape
    if BLOCK_SIZE & (BLOCK_SIZE - 1):
        raise ValueError("BLOCK_SIZE must be a power of two")
    if d not in (64, 128):
        raise NotImplementedError(
            f"MetaX Lightning Attention supports head dim 64 or 128, got {d}"
        )

    # A single wave handles short batches. With four or more waves of
    # 64-column CTAs, pair adjacent 32-column tiles for full cache lines.
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    if d == 128 and BLOCK_SIZE >= 32 and b * h * (d // 64) >= 4 * sms:
        tile, num_warps = 64, 4
    else:
        tile = min(BLOCK_SIZE, 16 if b * h * (d // 32) < sms else 32)
        num_warps = 1
    with torch.cuda.device(q.device):
        return _launch_decode(q, k, v, kv_caches, slope_rate, slot_idx, tile, num_warps)
