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
import inspect
import json
import os
import tempfile

import pytest
import torch

import flaggems_vllm

from . import base

# Per-vendor native compute precision: (fp8, int8), per vendor documentation.
# Vendors left unlisted are skipped rather than assumed to work.
_OFFICIAL_PRECISION = {
    "nvidia": (True, True),
    "mthreads": (True, True),
    "hygon": (False, True),
    "metax": (False, True),
    "thead": (False, True),
    "ascend": (False, True),
}
_SUPPORTS_FP8, _SUPPORTS_INT8 = _OFFICIAL_PRECISION.get(
    flaggems_vllm.vendor_name, (False, False)
)

# Vendor has native INT8, but the kernels this benchmark reaches do not run
# there yet (a kernel-side gap, not a hardware limitation).
_INT8_UNSUPPORTED = {
    "mthreads",  # MUSA Triton has no tl.extra.cuda namespace
}

VENDOR = flaggems_vllm.vendor_name

# The production INT8 W8A8 layer is shared by these vendors. Ascend is
# intentionally left out because it uses a different vLLM API.
_PRODUCTION_BASELINE_VENDORS = {"nvidia", "hygon", "metax", "thead"}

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


def _init_workspace():
    try:
        from vllm.v1.worker.workspace import init_workspace_manager
    except ImportError:
        return
    if not _CACHE["workspace_ready"]:
        init_workspace_manager(torch.device("cuda"))
        _CACHE["workspace_ready"] = True


def _register_vendor_plugins():
    '''Load the vendor out-of-tree registry before building the layer.

    A bare FusedMoE build never triggers vLLM general-plugin loading, so
    without this the oracle stays upstream.  On PPU that means the
    benchmark would time the generic Triton backend instead of the
    production PPU DeepGEMM experts.
    '''
    if _CACHE.get('vendor_plugins_ready'):
        return
    if VENDOR == 'thead':
        try:
            import vllm_sail.registry as sail_registry

            sail_registry.register()
        except Exception as exc:  # vendor package is optional
            print(f'[int8 baseline] vllm-sail registry unavailable: {exc}')
    _CACHE['vendor_plugins_ready'] = True


def _hygon_production_available():
    """Return whether the vLLM-HCU production plugin can be imported."""
    global _HYGON_PRODUCTION_AVAILABLE
    if _HYGON_PRODUCTION_AVAILABLE is None:
        os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
        os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
        try:
            import vllm_hcu  # noqa: F401

            _HYGON_PRODUCTION_AVAILABLE = True
        except Exception:
            _HYGON_PRODUCTION_AVAILABLE = False
    return _HYGON_PRODUCTION_AVAILABLE


def _hygon_make_vllm_config():
    """Build a synthetic config for the HCU production FusedMoE layer."""
    if "hygon_vllm_config" in _CACHE:
        return _CACHE["hygon_vllm_config"]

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
    _CACHE["hygon_model_dir"] = model_dir
    _CACHE["hygon_vllm_config"] = VllmConfig(model_config=model_config)
    return _CACHE["hygon_vllm_config"]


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
    gc.collect()
    torch.cuda.empty_cache()


def _build_int8_layer(
    num_experts,
    hidden_size,
    intermediate_size,
    topk,
    dtype,
    vendor,
):
    from vllm.config import VllmConfig, set_current_vllm_config

    _init_workspace()
    _register_vendor_plugins()
    if vendor == "hygon":
        ctx = _hygon_make_vllm_config()
        if hasattr(ctx, "kernel_config"):
            try:
                ctx.kernel_config.moe_backend = "aiter"
            except Exception:
                pass
        prefix = f"hygon_int8_moe_{_CACHE.get('hygon_layer_id', 0)}"
        _CACHE["hygon_layer_id"] = _CACHE.get("hygon_layer_id", 0) + 1
    else:
        ctx = VllmConfig()
        prefix = None

    quant_config = _make_int8_quant_config(vendor)
    FusedMoE, FusedMoEFactory = _layer_classes()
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
            if FusedMoEFactory is not None:
                layer = FusedMoEFactory(
                    num_experts,
                    topk,
                    hidden_size,
                    intermediate_size,
                    **kwargs,
                )
            else:
                layer = FusedMoE(
                    num_experts,
                    topk,
                    hidden_size,
                    intermediate_size,
                    **kwargs,
                )
    _CACHE.update(
        layer=layer,
        experts=getattr(layer, "routed_experts", layer),
        ctx=ctx,
    )


def _release_int8_layer(vendor):
    if vendor == "hygon":
        _release_hygon_layer()
        return
    _CACHE["layer"] = None
    _CACHE["experts"] = None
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
        w1.data_ptr(),
        w2.data_ptr(),
        w1_scale.data_ptr(),
        w2_scale.data_ptr(),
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

    experts = _CACHE["experts"]
    ctx = _CACHE["ctx"]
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
        with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(
            None, ctx
        ):
            return qm.apply(**kwargs)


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


PRODUCTION_MOE_VENDORS = {
    "nvidia": nvidia_int8_moe_op,
    "hygon": hygon_int8_moe_op,
    "metax": metax_int8_moe_op,
    "thead": thead_int8_moe_op,
}


def production_moe_op(vendor_name):
    """Return the platform production INT8 MoE callable, or None."""
    if vendor_name == "hygon" and not _hygon_production_available():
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
            yield from self._int8_input_fn(config, cur_dtype)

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

        # Routing
        gating = torch.randn(
            num_tokens, num_experts, device=device, dtype=torch.float32
        )
        topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        if VENDOR == "metax":
            topk_ids = topk_ids.to(torch.int32)
        else:
            topk_weights = topk_weights.to(dtype)

        yield (
            hidden_states,
            w1_int8,
            w2_int8,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
        )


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
    not _SUPPORTS_INT8 or flaggems_vllm.vendor_name in _INT8_UNSUPPORTED,
    reason="no native INT8 support / known unsupported on this vendor "
    "(per vendor documentation)",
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
    bench.run()
