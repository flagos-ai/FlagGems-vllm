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

import gc
import json
import os
import tempfile

import pytest
import torch

import flaggems_vllm

from . import base

# Per-vendor fused_moe precision coverage: (fp8, int8). Vendors left unlisted
# are skipped rather than assumed to work.
_OFFICIAL_PRECISION = {
    "nvidia": (True, True),
    "mthreads": (True, False),
    "hygon": (False, True),
    "metax": (False, True),
    "thead": (False, True),
    "ascend": (False, True),
}
_SUPPORTS_FP8, _SUPPORTS_INT8 = _OFFICIAL_PRECISION.get(
    flaggems_vllm.vendor_name, (False, False)
)


def _is_hopper_class():
    """Return True on NVIDIA Hopper (H800/H20/H100) CUDA devices."""
    if flaggems_vllm.vendor_name != "nvidia":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
    except Exception:
        return False
    sm = major * 10 + minor
    return 90 <= sm < 100


# Coverage policy: NVIDIA Hopper (H800 class) and MThreads run plain, FP8,
# and block-wise FP8; the remaining platforms gate INT8 W8A8 through
# _OFFICIAL_PRECISION.
RUN_INT8_MODES = not _is_hopper_class()

VENDOR = flaggems_vllm.vendor_name

# The production INT8 W8A8 layer is shared by these vendors. Ascend has a
# dedicated adapter below; MetaX uses MacaCompressedTensorsConfig.
_PRODUCTION_BASELINE_VENDORS = {"nvidia", "hygon", "metax", "thead", "ascend"}

_CACHE = {
    "key": None,
    "layer": None,
    "experts": None,
    "ctx": None,
    "workspace_ready": False,
    "vendor_plugins_ready": False,
}
_HYGON_PRODUCTION_AVAILABLE = None


def _make_int8_quant_config(vendor=None):
    """Build the compressed-tensors W8A8 INT8 config for FusedMoE."""
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    config_cls = CompressedTensorsConfig
    if vendor == "metax":
        from vllm_metax.registry.quant_config.compressed_tensors import (
            MacaCompressedTensorsConfig,
        )

        config_cls = MacaCompressedTensorsConfig

    weight_quant = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
    )
    input_quant = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TOKEN,
        symmetric=True,
        dynamic=True,
    )
    scheme = {
        "weights": weight_quant,
        "input_activations": input_quant,
        "format": "pack-quantized",
    }
    return config_cls(
        target_scheme_map={"Linear": scheme, "RoutedExperts": scheme},
        ignore=[],
        quant_format="pack-quantized",
    )


def _init_workspace():
    if _CACHE["workspace_ready"]:
        return
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda"))
    _CACHE["workspace_ready"] = True


def _strict_baseline():
    return os.environ.get("FGV_MOE_STRICT_BASELINE", "0") == "1"


def _log_baseline(vendor, layer, method):
    if _strict_baseline():
        print(
            f"[int8 baseline] vendor={vendor} "
            f"layer={type(layer).__module__}.{type(layer).__name__} "
            f"method={type(method).__module__}.{type(method).__name__}"
        )


def _register_vendor_plugins():
    """Load the vendor out-of-tree registry before building the layer.

    A bare FusedMoE build never triggers vLLM general-plugin loading, so
    without this the oracle stays upstream.  On PPU that means the
    benchmark would time the generic Triton backend instead of the
    production PPU DeepGEMM experts.
    """
    if _CACHE.get("vendor_plugins_ready"):
        return
    if VENDOR == "thead":
        try:
            import vllm_sail.registry as sail_registry

            sail_registry.register()
        except Exception as exc:  # vendor package is optional
            if _strict_baseline():
                raise RuntimeError("Failed to register vllm-sail") from exc
            print(f"[int8 baseline] vllm-sail registry unavailable: {exc}")
    _CACHE["vendor_plugins_ready"] = True


def _hygon_production_available():
    """Return whether a vLLM-HCU production INT8 stack can be constructed."""
    global _HYGON_PRODUCTION_AVAILABLE
    if _HYGON_PRODUCTION_AVAILABLE is None:
        os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
        os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
        try:
            import vllm_hcu  # noqa: F401

            _HYGON_PRODUCTION_AVAILABLE = True
        except Exception:
            # vLLM 0.33 Hygon integrations use the hcu_adapter general
            # plugin instead of the legacy vllm_hcu package.  Load its
            # runtime so FusedMoE can resolve the production INT8 backend;
            # the layer is built with moe_backend="auto" below.
            try:
                import hcu_adapter  # noqa: F401
                from vllm.plugins import load_general_plugins

                load_general_plugins()
                _HYGON_PRODUCTION_AVAILABLE = True
            except Exception:
                _HYGON_PRODUCTION_AVAILABLE = False
    return _HYGON_PRODUCTION_AVAILABLE


def _make_synthetic_vllm_config():
    """Build a synthetic config for standalone production FusedMoE layers."""
    if "vllm_config" in _CACHE:
        return _CACHE["vllm_config"]

    from vllm.config import ModelConfig, VllmConfig

    model_dir = tempfile.mkdtemp(prefix="flaggems-vllm-int8-hygon-")
    with open(os.path.join(model_dir, "config.json"), "w") as config_file:
        json.dump(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_attention_heads": 4,
                "num_hidden_layers": 1,
                "num_key_value_heads": 4,
                "vocab_size": 128,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "torch_dtype": "bfloat16",
            },
            config_file,
        )
    model_config = ModelConfig(
        model=model_dir,
        tokenizer=model_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=128,
        trust_remote_code=True,
    )
    _CACHE["model_dir"] = model_dir
    _CACHE["vllm_config"] = VllmConfig(model_config=model_config)
    return _CACHE["vllm_config"]


def _release_hygon_layer():
    """Drop the previous synthetic layer from vLLM's layer registry."""
    layer = _CACHE.get("layer")
    ctx = _CACHE.get("ctx")
    if layer is not None and ctx is not None:
        compilation = getattr(ctx, "compilation_config", None)
        name = getattr(layer, "layer_name", "")
        if compilation is not None and name:
            compilation.static_forward_context.pop(name, None)
            try:
                compilation.static_all_moe_layers.remove(name)
            except ValueError:
                pass
    _CACHE["layer"] = None
    _CACHE["experts"] = None


def _build_int8_layer(
    num_experts,
    hidden_size,
    intermediate_size,
    topk,
    dtype,
    vendor,
):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory

    _init_workspace()
    _register_vendor_plugins()
    if vendor == "hygon":
        ctx = _make_synthetic_vllm_config()
        if hasattr(ctx, "kernel_config"):
            try:
                ctx.kernel_config.moe_backend = "auto"
            except Exception:
                pass
        prefix = f"hygon_int8_moe_{_CACHE.get('hygon_layer_id', 0)}"
        _CACHE["hygon_layer_id"] = _CACHE.get("hygon_layer_id", 0) + 1
    else:
        ctx = VllmConfig()
        prefix = None

    quant_config = _make_int8_quant_config(vendor)
    kwargs = {
        "params_dtype": dtype,
        "quant_config": quant_config,
        "tp_size": 1,
        "dp_size": 1,
        "pcp_size": 1,
    }
    if prefix is not None:
        kwargs["prefix"] = prefix
    with torch.device("cuda"):
        with set_current_vllm_config(ctx):
            layer = FusedMoEFactory(
                num_experts,
                topk,
                hidden_size,
                intermediate_size,
                **kwargs,
            )
    _CACHE.update(layer=layer, experts=layer.routed_experts, ctx=ctx)


def _release_int8_layer(vendor):
    if vendor == "hygon":
        _release_hygon_layer()
    _CACHE.update(layer=None, experts=None, ctx=None, key=None)
    gc.collect()
    torch.cuda.empty_cache()


def _int8_layer_op(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    vendor,
):
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    num_tokens = hidden_states.shape[0]
    num_experts = w1.shape[0]
    hidden_size = w2.shape[1]
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]
    # The routing token count must be part of the layer/weight cache key: a
    # new shape can reuse the same weight data_ptr after the caching allocator
    # frees the previous inputs, and a stale copied weight would silently
    # compare Gems against the wrong baseline weights.
    key = (
        vendor,
        num_tokens,
        num_experts,
        hidden_size,
        intermediate_size,
        topk,
        hidden_states.dtype,
        # Normal tensors have a mutation counter; inference tensors do
        # not, so the surrounding per-case release remains mandatory.
        hidden_states.device,
        *(
            (id(t), t.data_ptr(), None if t.is_inference() else t._version)
            for t in (w1, w2, w1_scale, w2_scale)
        ),
    )
    if key != _CACHE["key"]:
        _release_int8_layer(vendor)
        _build_int8_layer(
            num_experts,
            hidden_size,
            intermediate_size,
            topk,
            hidden_states.dtype,
            vendor,
        )
        experts = _CACHE["experts"]
        ctx = _CACHE["ctx"]
        with torch.device(hidden_states.device):
            with set_current_vllm_config(ctx):
                experts.w13_weight.data.copy_(w1)
                experts.w2_weight.data.copy_(w2)
                experts.w13_weight_scale.data.copy_(w1_scale.unsqueeze(-1))
                experts.w2_weight_scale.data.copy_(w2_scale.unsqueeze(-1))
                experts.quant_method.process_weights_after_loading(experts)
                if hasattr(experts, "ensure_moe_quant_config_init"):
                    experts.ensure_moe_quant_config_init()
        _CACHE["key"] = key
        _log_baseline(vendor, experts, experts.quant_method)

    experts = _CACHE["experts"]
    ctx = _CACHE["ctx"]
    qm = experts.quant_method
    with torch.device(hidden_states.device):
        with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(
            None, ctx
        ):
            return qm.apply(
                layer=experts,
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=None,
                shared_experts_input=None,
            )


def nvidia_int8_moe_op(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Run the production NVIDIA INT8 W8A8 FusedMoE layer."""
    return _int8_layer_op(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        "nvidia",
    )


def hygon_int8_moe_op(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Run the production Hygon INT8 W8A8 FusedMoE layer."""
    return _int8_layer_op(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        "hygon",
    )


def thead_int8_moe_op(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Run the production T-Head INT8 W8A8 FusedMoE layer."""
    return _int8_layer_op(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        "thead",
    )


def metax_int8_moe_op(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Run the production MetaX INT8 W8A8 FusedMoE layer."""
    if not _CACHE.get("metax_registered"):
        import vllm_metax
        import vllm_metax.patch.enhancement.utils  # noqa: F401

        vllm_metax.register_out_of_tree()
        _CACHE["metax_registered"] = True
    return _int8_layer_op(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        "metax",
    )


_ASCEND_FUSED_GMM_MAX_N = 10240
_ASCEND_CACHE = {
    "key": None,
    "layer": None,
    "method": None,
    "comm": None,
    "ctx": None,
}


def _release_ascend_int8_layer():
    _ASCEND_CACHE.update(layer=None, method=None, comm=None, key=None)
    gc.collect()
    torch.npu.empty_cache()


def _release_baseline_layer():
    if VENDOR == "ascend":
        _release_ascend_int8_layer()
    else:
        _release_int8_layer(VENDOR)


def _build_ascend_int8_layer(hidden_states, w1, w2, topk_ids, w1_scale, w2_scale):
    """Prepare the single-rank W8A8_DYNAMIC AllGather production path."""
    import torch_npu  # noqa: F401
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
        AscendW8A8DynamicFusedMoEMethod,
    )
    from vllm_ascend.utils import enable_custom_op

    torch.npu.config.allow_internal_format = True
    if not enable_custom_op():
        raise RuntimeError("vllm-ascend runtime custom ops are unavailable")

    ctx = _ASCEND_CACHE["ctx"]
    if ctx is None:
        ctx = _make_synthetic_vllm_config()
        init_ascend_config(ctx)
        _ASCEND_CACHE["ctx"] = ctx
    ascend_config = get_ascend_config()
    if ascend_config.enable_fused_mc2 != 0:
        raise RuntimeError("The standalone INT8 baseline requires enable_fused_mc2=0")
    if not ascend_config.ascend_fusion_config.fusion_ops_gmmswigluquant:
        raise RuntimeError("The INT8 baseline requires fused GMM+SwiGLU+quant")

    num_experts = w1.shape[0]
    hidden_size = w2.shape[1]
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]
    dtype = hidden_states.dtype
    parallel_config = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=1,
        ep_size=1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="",
        enable_eplb=False,
    )
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=hidden_states.device,
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=parallel_config,
        in_dtype=dtype,
    )

    class AscendW8A8DynamicMethod(AscendW8A8DynamicFusedMoEMethod):
        def supports_fused_activation(self, activation):
            return self.use_fusion and super().supports_fused_activation(activation)

    # __init__ requires an initialized MC2 process group, which a standalone
    # single-rank benchmark does not have. Initialize only the attributes used
    # by this AllGather adapter.
    method = AscendW8A8DynamicMethod.__new__(AscendW8A8DynamicMethod)
    # Observed with CANN 9.2.1 and torch_npu 2.10.0.post7 on Ascend 910B4;
    # this is a software-stack limit, not a universal Ascend hardware limit.
    method.use_fusion = w1.shape[1] <= _ASCEND_FUSED_GMM_MAX_N
    method.dynamic_eplb = False
    method.use_expert_weight_list = False
    method.in_dtype = dtype
    method.moe_all_to_all_group_name = ""
    print(
        "[INT8 baseline] Ascend W8A8_DYNAMIC path:",
        "fused GMM+SwiGLU+quant" if method.use_fusion else "unfused GMM+SwiGLU+quant",
    )

    layer = torch.nn.Module()
    layer.moe_config = moe_config
    for name, value in method.get_weight(
        num_experts, intermediate_size, hidden_size, dtype
    ).items():
        parameter = torch.nn.Parameter(
            value.to(hidden_states.device), requires_grad=False
        )
        layer.register_parameter(name, parameter)
    for name, value in method.get_dynamic_quant_param(
        num_experts, intermediate_size, hidden_size, dtype
    ).items():
        if name.endswith("_offset"):
            value.zero_()
        parameter = torch.nn.Parameter(
            value.to(hidden_states.device), requires_grad=False
        )
        layer.register_parameter(name, parameter)
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    layer.ascend_expert_map = None
    layer.global_redundant_expert_num = 0
    layer.ascend_mc2_mask = None
    layer.ascend_pertoken_scale = None

    with set_current_vllm_config(ctx):
        layer.w13_weight.data.copy_(w1)
        layer.w2_weight.data.copy_(w2)
        layer.w13_weight_scale.data.copy_(w1_scale.unsqueeze(-1))
        layer.w2_weight_scale.data.copy_(w2_scale.unsqueeze(-1))
        method.process_weights_after_loading(layer)

    _ASCEND_CACHE.update(
        layer=layer,
        method=method,
        comm=AllGatherCommImpl(moe_config),
    )


def ascend_int8_moe_op(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Run vllm-ascend's production W8A8_DYNAMIC FusedMoE path."""
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

    key = (
        hidden_states.shape[0],
        w1.shape,
        w2.shape,
        topk_ids.shape[1],
        hidden_states.dtype,
        # Normal tensors have a mutation counter; inference tensors do
        # not, so the surrounding per-case release remains mandatory.
        hidden_states.device,
        *(
            (id(t), t.data_ptr(), None if t.is_inference() else t._version)
            for t in (w1, w2, w1_scale, w2_scale)
        ),
    )
    if key != _ASCEND_CACHE["key"]:
        _release_ascend_int8_layer()
        _build_ascend_int8_layer(hidden_states, w1, w2, topk_ids, w1_scale, w2_scale)
        _ASCEND_CACHE["key"] = key
        _log_baseline("ascend", _ASCEND_CACHE["layer"], _ASCEND_CACHE["method"])

    experts = _ASCEND_CACHE["layer"]
    method = _ASCEND_CACHE["method"]
    ctx = _ASCEND_CACHE["ctx"]
    with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(None, ctx):
        old_comm_type = _EXTRA_CTX.moe_comm_type
        old_comm_method = _EXTRA_CTX.moe_comm_method
        old_use_mega_moe = _EXTRA_CTX.use_mega_moe
        try:
            _EXTRA_CTX.moe_comm_type = MoECommType.ALLGATHER
            _EXTRA_CTX.moe_comm_method = _ASCEND_CACHE["comm"]
            _EXTRA_CTX.use_mega_moe = False
            result = method.apply(
                layer=experts,
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=None,
                shared_experts_input=None,
            )
        finally:
            _EXTRA_CTX.moe_comm_type = old_comm_type
            _EXTRA_CTX.moe_comm_method = old_comm_method
            _EXTRA_CTX.use_mega_moe = old_use_mega_moe
    return getattr(result, "routed_out", result)


PRODUCTION_MOE_VENDORS = {
    "nvidia": nvidia_int8_moe_op,
    "hygon": hygon_int8_moe_op,
    "metax": metax_int8_moe_op,
    "thead": thead_int8_moe_op,
    "ascend": ascend_int8_moe_op,
}


def production_moe_op(vendor_name):
    """Return the platform production INT8 MoE callable, or None."""
    if vendor_name == "hygon" and not _hygon_production_available():
        if _strict_baseline():
            raise RuntimeError("No production Hygon INT8 MoE adapter")
        return None
    return PRODUCTION_MOE_VENDORS.get(vendor_name)


def _get_baseline_op():
    if VENDOR in _PRODUCTION_BASELINE_VENDORS:
        return production_moe_op(VENDOR)
    return None


def to_int8(tensor: torch.Tensor):
    return torch.round(tensor.clamp(min=-128, max=127)).to(dtype=torch.int8)


class FusedMoEINT8Benchmark(base.Benchmark):
    """
    Benchmark for fused_experts_impl with INT8 W8A8 quantization.

    Weights are pre-quantized to INT8 with per-channel (per output-dim) scales.
    Activations are dynamically quantized per-token inside the kernel.
    """

    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name=op_name, torch_op=torch_op, dtypes=dtypes)
        self.strict_vendor_baseline = _strict_baseline()

    def init_user_config(self):
        super().init_user_config()
        if self.torch_op is None:
            self.to_bench_metrics = [
                metric
                for metric in self.to_bench_metrics
                if metric not in ("latency_base", "speedup")
            ]

    def set_shapes(self, shape_file_path=None):
        # Keep the shape set identical to benchmark/test_fused_moe.py and
        # benchmark/test_fused_moe_fp8_blockwise.py.
        self.shapes = [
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
            # Qwen3.6-35B-A3B, real prefill chunks from p1024/p4096/p32768.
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
            # 285B profiling shapes from #1265: prefill M=8192, decode M=1.
            (8192, 256, 4096, 4096, 8),
            (1, 256, 4096, 4096, 8),
        ]

    def get_input_iter(self, cur_dtype):
        for config in self.shapes:
            _release_baseline_layer()
            yield from self._int8_input_fn(config, cur_dtype)
            _release_baseline_layer()

    def _int8_input_fn(self, config, dtype):
        num_tokens, num_experts, hidden_size, intermediate_size, topk = config
        device = flaggems_vllm.device

        hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)

        # Generate INT8 weights one expert at a time to avoid OOM on large E.
        w1_int8 = torch.empty(
            num_experts,
            intermediate_size * 2,
            hidden_size,
            device=device,
            dtype=torch.int8,
        )
        w2_int8 = torch.empty(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.int8,
        )
        for e in range(num_experts):
            w1_int8[e] = to_int8(
                torch.randn(
                    intermediate_size * 2,
                    hidden_size,
                    device=device,
                    dtype=torch.float16,
                )
                * 50
            )
            w2_int8[e] = to_int8(
                torch.randn(
                    hidden_size,
                    intermediate_size,
                    device=device,
                    dtype=torch.float16,
                )
                * 50
            )

        # Synthetic per-channel scales [E, output_dim]
        w1_scale = (
            torch.rand(
                num_experts,
                intermediate_size * 2,
                device=device,
                dtype=torch.float32,
            )
            * 0.01
            + 0.001
        )
        w2_scale = (
            torch.rand(num_experts, hidden_size, device=device, dtype=torch.float32)
            * 0.01
            + 0.001
        )
        if VENDOR == "ascend":
            # The production layer stores scales in the model dtype. Give both
            # implementations the same values after that rounding.
            w1_scale = w1_scale.to(dtype).to(torch.float32)
            w2_scale = w2_scale.to(dtype).to(torch.float32)

        # Routing
        gating = torch.randn(
            num_tokens, num_experts, device=device, dtype=torch.float32
        )
        topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        # Production routing weights stay float32 (mctlass stage2 requires
        # float32); only expert ids use the INT8 int32 contract.
        topk_ids = topk_ids.to(torch.int32)

        yield (
            hidden_states,
            w1_int8,
            w2_int8,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
        )


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax", reason="MetaX per-channel INT8"
)
def test_metax_int8_staggered_w2():
    from importlib.util import find_spec

    from flaggems_vllm.runtime.backend._metax.ops import fused_moe as moe

    if moe._get_device_name() != "MetaX_C550":
        pytest.skip("Requires C550")

    class RoutedBenchmark(FusedMoEINT8Benchmark):
        def set_shapes(self, shape_file_path=None):
            self.shapes = [(16, 384, 7168, 384, 6)]

        def get_latency(self, op, *args, **kwargs):
            if op is not self.torch_op or self.vendor_reference:
                return super().get_latency(op, *args, **kwargs)

            from flaggems_vllm.runtime.backend._metax.ops import fused_moe as moe

            # Change dispatch once, outside the measured region. Keep the
            # operands, quantization and final reduction identical.
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(moe, "_use_staggered_w2", lambda *args: False)
                return super().get_latency(self.gems_op, *args, **kwargs)

        def record_shapes(self, *args, **kwargs):
            reference = (
                "vllm_metax" if self.vendor_reference else "FlagGems regular dispatch"
            )
            return super().record_shapes(
                *args, routing=self.routing, baseline=reference, **kwargs
            )

        def get_input_iter(self, cur_dtype):
            for args in super().get_input_iter(cur_dtype):
                self.routing = "random"
                yield args
                ids = args[4].clone()
                ids[:-3] = torch.arange(6, device=ids.device, dtype=ids.dtype)
                ids[-3:] = torch.arange(6, 12, device=ids.device, dtype=ids.dtype)
                self.routing = "clustered"
                yield (*args[:4], ids, *args[5:])

    bench = RoutedBenchmark(
        op_name="fused_experts_impl",
        torch_op=_get_baseline_op(),
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(_gems_fused_moe_int8_wrapper)
    bench.vendor_reference = _strict_baseline() or find_spec("vllm_metax") is not None
    try:
        bench.run()
    finally:
        _release_baseline_layer()


def _gems_fused_moe_int8_wrapper(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Wrapper to call FlagGems fused_experts_impl with INT8."""
    return flaggems_vllm.ops_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        use_int8_w8a8=True,
        per_channel_quant=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    not _SUPPORTS_INT8 or not RUN_INT8_MODES,
    reason="INT8 W8A8 is not covered on this vendor (see _OFFICIAL_PRECISION)",
)
def test_fused_experts_impl_int8():
    """
    Benchmark FlagGems vs the production vLLM INT8 W8A8 FusedMoE layer.
    """
    bench = FusedMoEINT8Benchmark(
        op_name="fused_experts_impl",
        torch_op=_get_baseline_op(),
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(_gems_fused_moe_int8_wrapper)
    try:
        bench.run()
    finally:
        _release_baseline_layer()
