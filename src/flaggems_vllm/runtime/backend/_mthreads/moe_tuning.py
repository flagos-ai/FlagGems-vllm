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

"""Launch selection for the public MoE projection kernel on MTT S5000."""

import torch

# Match the incoming vLLM launch configuration exactly. Other callers may
# already supply tiles tuned for their own shapes or hardware.
_SMALL_BATCH_CONFIG = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 1,
    "SPLIT_K": 1,
    "num_warps": 4,
    "num_stages": 4,
}


# The caller pads routed rows to its M tile before launching either projection.
# Keep that tile, including the transition at 33 tokens.
_WIDE_DECODE_CONFIG = dict(_SMALL_BATCH_CONFIG, BLOCK_SIZE_M=32, num_stages=3)


def use_small_batch_bf16_tiles(a, b, c, top_k, mul_routed_weight, config, device_name):
    if "S5000" not in device_name.upper().split("_"):
        return False
    if c.ndim != 3 or not 1 <= c.shape[0] <= 64:
        return False
    expected = _SMALL_BATCH_CONFIG if c.shape[0] <= 32 else _WIDE_DECODE_CONFIG
    if config != expected:
        return False
    return _matches_projection(a, b, c, top_k, mul_routed_weight)


_PREFILL_CONFIG = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 1,
    "SPLIT_K": 1,
    "num_warps": 8,
    "num_stages": 3,
}
_GROUPED_PREFILL_CONFIG = dict(_PREFILL_CONFIG, GROUP_SIZE_M=16)


def use_prefill_bf16_tiles(a, b, c, top_k, mul_routed_weight, config, device_name):
    if c.ndim != 3 or not 2048 <= c.shape[0] <= 16384:
        return False
    # The caller switches grouping above 128 whole tokens per expert.
    expected = _GROUPED_PREFILL_CONFIG if c.shape[0] // 64 > 128 else _PREFILL_CONFIG
    if "S5000" not in device_name.upper().split("_") or config != expected:
        return False
    return _matches_projection(a, b, c, top_k, mul_routed_weight)


def _matches_projection(a, b, c, top_k, mul_routed_weight):
    if not all(
        t.device == a.device and t.dtype == torch.bfloat16 and t.is_contiguous()
        for t in (a, b, c)
    ):
        return False

    # The down projection already has four routed rows per input token.
    tokens = c.shape[0]
    if mul_routed_weight:
        return (
            top_k == 1
            and a.shape == (tokens * 4, 512)
            and b.shape == (64, 3584, 512)
            and c.shape == (tokens, 4, 3584)
        )
    return (
        top_k == 4
        and a.shape == (tokens, 3584)
        and b.shape == (64, 1024, 3584)
        and c.shape == (tokens, 4, 1024)
    )
