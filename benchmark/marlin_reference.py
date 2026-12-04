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

import inspect
from itertools import groupby

import torch
from vllm import _custom_ops

try:
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
except ModuleNotFoundError as exc:
    if exc.name not in {
        "vllm.model_executor.layers.fused_moe.experts",
        "vllm.model_executor.layers.fused_moe.experts.marlin_moe",
    }:
        raise
    from vllm.model_executor.layers.fused_moe.fused_marlin_moe import fused_marlin_moe


__all__ = ["fused_marlin_moe", "nvidia_marlin_inputs", "repack", "repack_gptq_experts"]


# vLLM 0.32 removed the permutation input for non-act-order Marlin weights.
def repack(qweight, perm, size_k, size_n, num_bits):
    if "perm" in inspect.signature(_custom_ops.gptq_marlin_repack).parameters:
        return _custom_ops.gptq_marlin_repack(qweight, perm, size_k, size_n, num_bits)
    return _custom_ops.gptq_marlin_repack(qweight, size_k, size_n, num_bits)


def repack_gptq_experts(codes, scales, group_size, bits):
    """Convert the candidate's packed GPTQ weights and scales to Marlin layout."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_permute_scales,
    )

    experts, n, packed_k = codes.shape
    k = packed_k * (8 // bits)
    perm = codes.new_empty(0, dtype=torch.int32)
    weights, native_scales = [], []
    for e in range(experts):
        weights.append(
            repack(codes[e].view(torch.int32).T.contiguous(), perm, k, n, bits)
        )
        native_scales.append(
            marlin_permute_scales(scales[e].T.contiguous(), k, n, group_size)
        )
    return torch.stack(weights), torch.stack(native_scales)


def _expert_bank(experts, out_dim, in_dim, dtype, encode):
    # Bound the source weights and repacking temporaries independently of E.
    chunk = max(1, (64 << 20) // (out_dim * in_dim * dtype.itemsize))
    for start in range(0, experts, chunk):
        count = min(chunk, experts - start)
        source = torch.randn(count, out_dim, in_dim, device="cuda", dtype=dtype).div_(
            10
        )
        encoded = encode(source)
        if start == 0:
            banks = [x.new_empty((experts, *x.shape[1:])) for x in encoded]
        for bank, x in zip(banks, encoded):
            bank[start : start + count].copy_(x)
    return banks


def nvidia_marlin_inputs(shapes, dtype, encode):
    """Keep one pair of packed projections for each consecutive expert geometry."""
    for (experts, hidden, intermediate), cases in groupby(shapes, key=lambda s: s[1:4]):
        up = _expert_bank(experts, intermediate * 2, hidden, dtype, encode)
        down = _expert_bank(experts, hidden, intermediate, dtype, encode)
        for tokens, _, _, _, topk in cases:
            x = torch.randn(tokens, hidden, device="cuda", dtype=dtype)
            logits = torch.randn(tokens, experts, device="cuda", dtype=torch.float32)
            weights, ids = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
            weights /= weights.sum(dim=-1, keepdim=True)
            yield x, up[0], down[0], up[1], down[1], up[2], down[2], up[3], down[
                3
            ], weights, ids
        del up, down
