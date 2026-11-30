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

"""NVIDIA production FusedMoE baseline for fused_experts_impl.

The baseline is the real vLLM FusedMoE layer, not the historical functional
vllm.fused_experts_impl entry. The dispatch is built by the input constructor
so layer construction and weight preparation stay outside every timed region.
The native callable only invokes the production quant method on the prepared
layer.
"""

from __future__ import annotations

import inspect

import torch

OP_NAME = "fused_experts_impl"
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None
NATIVE_API = (
    "vllm.model_executor.layers.fused_moe.layer.FusedMoEFactory -> "
    "UnquantizedFusedMoEMethod.apply"
)

# Keep this list in sync with benchmark/test_fused_moe.py::_SHAPES.
SHAPES = [
    # Mixtral-like
    (1, 8, 4096, 14336, 2),
    (4, 8, 4096, 14336, 2),
    (16, 8, 4096, 14336, 2),
    (64, 8, 4096, 14336, 2),
    (128, 8, 4096, 14336, 2),
    (256, 8, 4096, 14336, 2),
    (512, 8, 4096, 14336, 2),
    # DeepSeek-V3-like (TP=8 shard)
    (1, 256, 7168, 2048, 8),
    (4, 256, 7168, 2048, 8),
    (16, 256, 7168, 2048, 8),
    (64, 256, 7168, 2048, 8),
    (128, 256, 7168, 2048, 8),
    (256, 256, 7168, 2048, 8),
    # Qwen3.6-35B-A3B prefill chunks
    (1036, 256, 2048, 128, 8),
    (4435, 256, 2048, 128, 8),
    (4108, 256, 2048, 128, 8),
    (13422, 256, 2048, 128, 8),
    (16384, 256, 2048, 128, 8),
    (1036, 256, 2048, 512, 8),
    (4435, 256, 2048, 512, 8),
    (4108, 256, 2048, 512, 8),
    (13422, 256, 2048, 512, 8),
    (16384, 256, 2048, 512, 8),
    # 285B profiling shapes
    (8192, 256, 4096, 4096, 8),
    (1, 256, 4096, 4096, 8),
]

INPUT_SEED = 20261130


def native():
    """Return the production FusedMoE forward, or None when unavailable."""
    global NATIVE_UNAVAILABLE_REASON
    NATIVE_UNAVAILABLE_REASON = None
    try:
        from vllm.model_executor.layers.fused_moe.layer import (  # noqa: F401
            FusedMoE,
            FusedMoEFactory,
        )
    except ImportError:
        try:
            from vllm.model_executor.layers.fused_moe.layer import (  # noqa: F401
                FusedMoEFactory,
            )
        except ImportError:
            try:
                from vllm.model_executor.layers.fused_moe.layer import (  # noqa: F401
                    FusedMoE,
                )
            except ImportError as exc:
                NATIVE_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
                return None
    return _native_forward


def _build_layer(shape, dtype, device):
    from vllm.config import VllmConfig, set_current_vllm_config

    _, num_experts, hidden_size, intermediate_size, topk = shape
    try:
        from vllm.model_executor.layers.fused_moe.layer import (
            FusedMoE as _moectl,
        )
    except ImportError:
        from vllm.model_executor.layers.fused_moe.layer import (
            FusedMoEFactory as _moectl,
        )
    try:
        from vllm.v1.worker.workspace import init_workspace_manager
    except ImportError:
        init_workspace_manager = None

    if init_workspace_manager is not None:
        init_workspace_manager(torch.device(device))
    ctx = VllmConfig()
    previous = torch.get_default_device()
    torch.set_default_device(device)
    try:
        with set_current_vllm_config(ctx):
            layer = _moectl(
                num_experts,
                topk,
                hidden_size,
                intermediate_size,
                params_dtype=dtype,
                quant_config=None,
                tp_size=1,
                dp_size=1,
                pcp_size=1,
            )
    finally:
        torch.set_default_device(previous)
    experts = getattr(layer, "routed_experts", layer)
    return experts, ctx


def build_inputs(binding, dtype, device):
    """Build one real FusedMoE layer and the matching routed inputs.

    The layer owns the prepared weights. The source w1/w2 tensors are released
    after the copy so a collection point does not keep two copies of the expert
    weights alive.
    """
    shape = tuple(binding["shape"])
    num_tokens, num_experts, hidden_size, intermediate_size, topk = shape
    generator = torch.Generator(device=device).manual_seed(INPUT_SEED)
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=dtype, device=device, generator=generator
    )
    w1 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    w2 = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    gating = torch.randn(
        num_tokens, num_experts, dtype=torch.float32, device=device, generator=generator
    )
    topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_ids = topk_ids.to(torch.int32)

    experts, ctx = _build_layer(shape, dtype, device)
    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(ctx):
        experts.w13_weight.data.copy_(w1)
        experts.w2_weight.data.copy_(w2)
        experts.quant_method.process_weights_after_loading(experts)
    del w1, w2
    return (hidden_states, topk_weights, topk_ids, experts, ctx), {}


def _native_forward(hidden_states, topk_weights, topk_ids, experts, ctx):
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    qm = experts.quant_method
    params = inspect.signature(qm.apply).parameters
    kwargs = {
        "layer": experts,
        "x": hidden_states,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
    }
    if "shared_experts" in params:
        kwargs["shared_experts"] = None
    if "shared_experts_input" in params:
        kwargs["shared_experts_input"] = None
    with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(None, ctx):
        return qm.apply(**kwargs)


def grid():
    return [{"shape": list(shape)} for shape in SHAPES]


def key_shape(binding):
    # Keep intermediate_size in the key: the TP1 and TP4 Qwen shards share the
    # same first-tensor shape but have different expert weight shapes.
    return list(binding["shape"])


def config(binding, dtype):
    num_tokens, num_experts, hidden_size, intermediate_size, topk = binding["shape"]
    dtype_name = str(dtype)
    return {
        "inputs": {
            "hidden_states": {
                "shape": [num_tokens, hidden_size],
                "dtype": dtype_name,
            },
            "w1": {
                "shape": [num_experts, 2 * intermediate_size, hidden_size],
                "dtype": dtype_name,
            },
            "w2": {
                "shape": [num_experts, hidden_size, intermediate_size],
                "dtype": dtype_name,
            },
            "topk_weights": {
                "shape": [num_tokens, topk],
                "dtype": "torch.float32",
            },
            "topk_ids": {
                "shape": [num_tokens, topk],
                "dtype": "torch.int32",
            },
        },
        "outputs": {
            "out": {
                "shape": [num_tokens, hidden_size],
                "dtype": dtype_name,
            }
        },
        "dims": {
            "num_tokens": num_tokens,
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "topk": topk,
        },
        "native_api": NATIVE_API,
        "input_seed": INPUT_SEED,
        "graph": False,
    }
