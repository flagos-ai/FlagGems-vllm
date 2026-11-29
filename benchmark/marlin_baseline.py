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

"""Compatibility for the native Marlin benchmark across vLLM releases."""

from inspect import signature

try:
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
except ModuleNotFoundError as exc:
    if exc.name not in (
        "vllm.model_executor.layers.fused_moe.experts",
        "vllm.model_executor.layers.fused_moe.experts.marlin_moe",
    ):
        raise
    from vllm.model_executor.layers.fused_moe.fused_marlin_moe import fused_marlin_moe

__all__ = ["fused_marlin_moe", "repack"]


def repack(weight, perm, size_k, size_n, num_bits):
    from vllm._custom_ops import gptq_marlin_repack

    # These benchmarks use unpermuted weights. vLLM 0.32 removed the empty
    # permutation argument while older native builds still require it.
    kwargs = (
        {"perm": perm} if "perm" in signature(gptq_marlin_repack).parameters else {}
    )
    return gptq_marlin_repack(
        b_q_weight=weight, size_k=size_k, size_n=size_n, num_bits=num_bits, **kwargs
    )
