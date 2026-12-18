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
"""Production vLLM-MUSA FP8 FusedMoE layer baseline for FP8 benchmarks.

Mirrors benchmark/test_fused_moe.py's production baseline: construct a real
vLLM FusedMoE layer (here with Fp8Config) and invoke its quant_method.apply,
instead of calling the raw vLLM fused_experts_impl functional wrapper.
The layer is cached per expert geometry and re-bound when weights/scales change.
"""
import gc
import socket
import inspect

import torch

_CACHE = {"layer": None, "experts": None, "ctx": None, "struct": None, "weights": None, "workspace": False}
_TP_READY = False
_GENERAL_PLUGINS_READY = False


def _load_production_plugins():
    # Load vLLM general plugins exactly as engine startup does. The MUSA
    # out-of-tree adapters (including the fused_experts_impl dispatch with
    # the MUSA DeepGEMM MoE prefill path) are general plugins; importing
    # vllm_musa alone does not install them.
    global _GENERAL_PLUGINS_READY
    if _GENERAL_PLUGINS_READY:
        return
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    _GENERAL_PLUGINS_READY = True


def _init_workspace():
    if _CACHE["workspace"]:
        return
    try:
        from vllm.v1.worker.workspace import init_workspace_manager
    except ImportError:
        init_workspace_manager = None
    if init_workspace_manager is not None:
        init_workspace_manager(torch.device("cuda"))
    _CACHE["workspace"] = True


def _init_tp():
    global _TP_READY
    if _TP_READY:
        return
    import torch.distributed as dist
    from vllm.config import VllmConfig, set_current_vllm_config
    if not dist.is_initialized():
        from vllm.distributed.parallel_state import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
            )
    else:
        from vllm.distributed.parallel_state import (
            initialize_model_parallel,
            model_parallel_is_initialized,
        )
        if not model_parallel_is_initialized():
            with set_current_vllm_config(VllmConfig()):
                initialize_model_parallel(
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=1,
                )
    _TP_READY = True


def _layer_classes():
    try:
        from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    except ImportError:
        FusedMoEFactory = None
    if FusedMoEFactory is None:
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE
    else:
        FusedMoE = None
    return FusedMoE, FusedMoEFactory


def _build_layer(num_experts, hidden_size, intermediate_size, topk, dtype, blockwise):
    # Import order keeps the vLLM-MUSA FP8 OOT hooks (Fp8MoEMethod.apply etc.) active.
    import vllm.model_executor.layers.fused_moe.fused_moe  # noqa: F401
    import vllm_musa  # noqa: F401
    import vllm_musa.model_executor  # noqa: F401
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    _load_production_plugins()
    _init_workspace()
    _init_tp()
    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128] if blockwise else None,
    )
    ctx = VllmConfig()
    FusedMoE, FusedMoEFactory = _layer_classes()
    kwargs = {
        "params_dtype": dtype,
        "quant_config": quant_config,
        "tp_size": 1,
        "dp_size": 1,
        "pcp_size": 1,
    }
    with torch.device("cuda"):
        with set_current_vllm_config(ctx):
            if FusedMoEFactory is not None:
                layer = FusedMoEFactory(num_experts, topk, hidden_size, intermediate_size, **kwargs)
            else:
                layer = FusedMoE(num_experts, topk, hidden_size, intermediate_size, **kwargs)
    return layer, getattr(layer, "routed_experts", layer), ctx


def _release_layer():
    _CACHE["layer"] = None
    _CACHE["experts"] = None
    _CACHE["ctx"] = None
    _CACHE["struct"] = None
    _CACHE["weights"] = None
    gc.collect()
    torch.musa.empty_cache()


def _run_layer(blockwise, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale):
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.utils import weights_already_processed

    num_experts = w1.shape[0]
    hidden_size = w2.shape[1]
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]
    dtype = hidden_states.dtype
    struct_key = (num_experts, hidden_size, intermediate_size, topk, dtype, bool(blockwise))
    if struct_key != _CACHE["struct"]:
        _release_layer()
        layer, experts, ctx = _build_layer(
            num_experts, hidden_size, intermediate_size, topk, dtype, bool(blockwise)
        )
        _CACHE.update(layer=layer, experts=experts, ctx=ctx, struct=struct_key)
    experts = _CACHE["experts"]
    ctx = _CACHE["ctx"]
    weight_key = (w1.data_ptr(), w2.data_ptr(), w1_scale.data_ptr(), w2_scale.data_ptr(), dtype)
    if weight_key != _CACHE["weights"]:
        with torch.device(hidden_states.device):
            with set_current_vllm_config(ctx):
                experts.w13_weight.data.copy_(w1)
                experts.w2_weight.data.copy_(w2)
                if blockwise:
                    experts.w13_weight_scale_inv.data.copy_(w1_scale)
                    experts.w2_weight_scale_inv.data.copy_(w2_scale)
                    experts.quant_method.process_weights_after_loading(experts)
                else:
                    # The benchmark weights/scales are already FP8; skip the offline
                    # per-tensor requantization (which needs CUDA-only ops on MUSA).
                    experts.w13_weight_scale.data.copy_(
                        w1_scale.unsqueeze(-1).expand(num_experts, 2)
                    )
                    experts.w2_weight_scale.data.copy_(w2_scale)
                    with weights_already_processed():
                        experts.quant_method.process_weights_after_loading(experts)
                if hasattr(experts, "ensure_moe_quant_config_init"):
                    experts.ensure_moe_quant_config_init()
        _CACHE["weights"] = weight_key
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
    with torch.device(hidden_states.device):
        with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(None, ctx):
            return qm.apply(**kwargs)


def mthreads_fp8_moe_op(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale):
    """Run production vLLM-MUSA per-tensor FP8 FusedMoE layer."""
    return _run_layer(False, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale)


def mthreads_fp8_blockwise_moe_op(hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids):
    """Run production vLLM-MUSA blockwise FP8 FusedMoE layer."""
    return _run_layer(True, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale)


PRODUCTION_FP8_MOE_VENDORS = {
    "mthreads": mthreads_fp8_moe_op,
}
PRODUCTION_FP8_BLOCKWISE_MOE_VENDORS = {
    "mthreads": mthreads_fp8_blockwise_moe_op,
}


def production_fp8_moe_op(vendor_name, blockwise=False):
    """Return the platform production FP8 FusedMoE layer callable, or None."""
    table = PRODUCTION_FP8_BLOCKWISE_MOE_VENDORS if blockwise else PRODUCTION_FP8_MOE_VENDORS
    return table.get(vendor_name)
