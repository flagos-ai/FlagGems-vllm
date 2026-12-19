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

"""Benchmark FlagGems fused_experts_impl against each platform MoE baseline.

Production entries are used on every vendor. NVIDIA uses the same FusedMoE
execution path as the other platforms instead of the functional reference.
"""

import gc
import inspect
import json
import os
import tempfile

import pytest
import torch

import flaggems_vllm

from . import base

VENDOR = flaggems_vllm.vendor_name

# (num_tokens, num_experts, hidden_size, intermediate_size, topk)
_SHAPES = [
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
    # Qwen3.6-35B-A3B, real prefill chunks from the p1024/p4096/p32768 runs.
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


# Plain-precision dtype policy: THead's PPU DeepGEMM path, MetaX's validated
# Triton/TLE path and MThreads' production MoE path are BF16-only; other
# platforms cover both BF16 and FP16.
_BF16_ONLY_VENDORS = {"thead", "metax", "mthreads"}


def _get_supported_dtypes():
    if VENDOR in _BF16_ONLY_VENDORS:
        return [torch.bfloat16]
    return [torch.bfloat16, torch.float16]


def _randn_lowmem(shape, device, dtype):
    """torch.randn without the full-size fp32 intermediate.

    torch_npu generates low-precision randn by allocating an fp32 tensor of
    the full shape and casting it, which OOMs on the huge DeepSeek-weight
    shapes (e.g. (256, 4096, 7168) -> a 28 GiB fp32 temporary). Generate in
    chunks along dim 0 instead, capping the fp32 temporary at ~2 GiB.
    """
    row = 1
    for d in shape[1:]:
        row *= d
    rows_per_chunk = max(1, (2 * 1024**3 // 4) // row)
    if rows_per_chunk >= shape[0]:
        return torch.randn(shape, device=device, dtype=dtype)
    out = torch.empty(shape, device=device, dtype=dtype)
    offset = 0
    for i in range(0, shape[0], rows_per_chunk):
        chunk_size = min(rows_per_chunk, shape[0] - i)
        chunk = torch.randn(
            (min(rows_per_chunk, shape[0] - i),) + tuple(shape[1:]),
            device=device,
            dtype=dtype,
        )
        out[offset : offset + chunk_size] = chunk
        offset += chunk_size
        del chunk
    return out


def _input_fn(shape, dtype, device):
    num_tokens, num_experts, hidden_size, intermediate_size, topk = shape
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    if VENDOR != "ascend":
        w1 = torch.randn(
            num_experts,
            intermediate_size * 2,
            hidden_size,
            dtype=dtype,
            device=device,
        )
        w2 = torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=dtype, device=device
        )
    else:
        w1 = _randn_lowmem(
            (num_experts, intermediate_size * 2, hidden_size),
            device=device,
            dtype=dtype,
        )
        w2 = _randn_lowmem(
            (num_experts, hidden_size, intermediate_size),
            device=device,
            dtype=dtype,
        )
    gating = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
    topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    # topk_weights stays float32 for every backend: this is the production
    # router contract, and mctlass stage2 also reads float32 weights.
    assert topk_weights.dtype == torch.float32
    assert topk_ids.dtype == torch.int32
    yield hidden_states, w1, w2, topk_weights, topk_ids
    del hidden_states, w1, w2, gating, topk_weights, topk_ids


# Production baseline used by this benchmark and by the accuracy tests.
# Kept in the benchmark module so the vLLM entry point being measured is
# visible here instead of hidden in a library testing helper.
_CACHE = {"key": None, "layer": None, "workspace_ready": False}


def _release_metax_layer():
    _CACHE.update(
        layer=None,
        experts=None,
        ctx=None,
        metax_struct=None,
        metax_weight_key=None,
    )
    gc.collect()
    torch.cuda.empty_cache()


def _build_layer(num_experts, hidden_size, intermediate_size, topk, dtype):
    from vllm.config import VllmConfig, set_current_vllm_config

    # vLLM 0.32 replaced the FusedMoE constructor with FusedMoEFactory.
    try:
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE as _moectl
    except ImportError:
        from vllm.model_executor.layers.fused_moe.layer import (
            FusedMoEFactory as _moectl,
        )
    try:
        from vllm.v1.worker.workspace import init_workspace_manager
    except ImportError:  # vLLM 0.32 dropped this helper
        init_workspace_manager = None

    if init_workspace_manager is not None and not _CACHE["workspace_ready"]:
        init_workspace_manager(torch.device("cuda"))
        _CACHE["workspace_ready"] = True
    ctx = VllmConfig()
    with torch.device("cuda"):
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
    # vLLM 0.25 moved the expert weights onto a nested RoutedExperts module.
    _CACHE.update(layer=layer, experts=getattr(layer, "routed_experts", layer), ctx=ctx)


def thead_fused_moe_op(hidden_states, w1, w2, topk_weights, topk_ids):
    """Run vLLM's production PPU expert method on the given top-k inputs."""
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    _, hidden_size = hidden_states.shape
    num_experts = w1.shape[0]
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]
    key = (
        hidden_size,
        intermediate_size,
        num_experts,
        topk,
        hidden_states.dtype,
        w1.data_ptr(),
        w2.data_ptr(),
    )
    if key != _CACHE["key"]:
        _CACHE["layer"] = None
        torch.cuda.empty_cache()
        _build_layer(
            num_experts, hidden_size, intermediate_size, topk, hidden_states.dtype
        )
        _CACHE["key"] = key
        experts = _CACHE["experts"]
        with set_current_vllm_config(_CACHE["ctx"]):
            experts.w13_weight.data.copy_(w1)
            experts.w2_weight.data.copy_(w2)
            experts.quant_method.process_weights_after_loading(experts)

    experts = _CACHE["experts"]
    ctx = _CACHE["ctx"]
    # Call the production expert method with the same top-k inputs as the
    # FlagGems op, so neither side pays for router reconstruction.
    with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(None, ctx):
        return experts.quant_method.apply(
            layer=experts,
            x=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )


def _build_metax_layer(num_experts, hidden_size, intermediate_size, topk, dtype):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.v1.worker.workspace import init_workspace_manager

    if not _CACHE["workspace_ready"]:
        init_workspace_manager(torch.device("cuda"))
        _CACHE["workspace_ready"] = True
    ctx = VllmConfig()
    previous = torch.get_default_device()
    use_meta = hidden_size == 4096 and intermediate_size == 4096
    torch.set_default_device("meta" if use_meta else "cuda")
    try:
        with set_current_vllm_config(ctx):
            runner = FusedMoEFactory(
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
    _CACHE.update(layer=runner, experts=runner.routed_experts, ctx=ctx)


def nvidia_fused_moe_op(hidden_states, w1, w2, topk_weights, topk_ids):
    """Run vLLM's production NVIDIA unquantized MoE method.

    Keep ``moe_backend`` at its default ``auto`` value so the production
    oracle, not the benchmark, selects the backend.
    """
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    _, hidden_size = hidden_states.shape
    num_experts = w1.shape[0]
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]

    key = (
        hidden_size,
        intermediate_size,
        num_experts,
        topk,
        hidden_states.dtype,
        w1.data_ptr(),
        w2.data_ptr(),
    )
    if key != _CACHE.get("nvidia_key"):
        _CACHE["layer"] = None
        torch.cuda.empty_cache()
        _build_layer(
            num_experts, hidden_size, intermediate_size, topk, hidden_states.dtype
        )
        _CACHE["nvidia_key"] = key
        experts = _CACHE["experts"]
        with torch.device(hidden_states.device):
            with set_current_vllm_config(_CACHE["ctx"]):
                experts.w13_weight.data.copy_(w1)
                experts.w2_weight.data.copy_(w2)
                experts.quant_method.process_weights_after_loading(experts)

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


def metax_fused_moe_op(hidden_states, w1, w2, topk_weights, topk_ids):
    """Run vLLM-MetaX's production unquantized MoE method."""
    assert (
        topk_weights.dtype == torch.float32
    ), "MetaX mctlass baseline expects float32 topk_weights"
    assert (
        topk_ids.dtype == torch.int32
    ), "MetaX mctlass baseline expects int32 topk_ids"
    import vllm_metax
    import vllm_metax.patch.enhancement.utils  # noqa: F401
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory  # noqa: F401

    if not _CACHE.get("metax_registered"):
        vllm_metax._out_of_tree()
        _CACHE["metax_registered"] = True

    num_experts = w1.shape[0]
    intermediate_size = w2.shape[2]
    hidden_size = w2.shape[1]
    topk = topk_ids.shape[1]
    topk_ids = topk_ids.to(torch.int32)
    struct_key = (
        num_experts,
        hidden_size,
        intermediate_size,
        topk,
        hidden_states.dtype,
    )
    # Reuse the layer while measuring the current shape. The benchmark releases
    # it before allocating the next shape's weights to bound peak memory.
    if struct_key != _CACHE.get("metax_struct"):
        _release_metax_layer()
        _build_metax_layer(
            num_experts, hidden_size, intermediate_size, topk, hidden_states.dtype
        )
        _CACHE["metax_struct"] = struct_key

    experts = _CACHE["experts"]
    weight_key = (w1.data_ptr(), w2.data_ptr(), hidden_states.dtype)
    if weight_key != _CACHE.get("metax_weight_key"):
        with torch.device(hidden_states.device):
            with set_current_vllm_config(_CACHE["ctx"]):
                for name, weight in (("w13_weight", w1), ("w2_weight", w2)):
                    parameter = getattr(experts, name)
                    if parameter.is_meta:
                        attrs = parameter.__dict__.copy()
                        parameter = torch.nn.Parameter(weight, requires_grad=False)
                        parameter.__dict__.update(attrs)
                        setattr(experts, name, parameter)
                    else:
                        parameter.data = weight
                experts.quant_method.process_weights_after_loading(experts)
                experts._ensure_moe_quant_config_init()
        _CACHE["metax_weight_key"] = weight_key

    ctx = _CACHE["ctx"]
    with torch.device(hidden_states.device):
        with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(
            None, ctx
        ):
            return experts.quant_method.apply(
                layer=experts,
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=None,
                shared_experts_input=None,
            )


def mthreads_fused_moe_op(hidden_states, w1, w2, topk_weights, topk_ids):
    """Run vLLM-MUSA's production MoE method on the given top-k inputs."""
    # vLLM's model executor must be imported before vllm_musa so the vendor
    # patch and the MusaUnquantizedFusedMoEMethod OOT registration are active.
    import vllm.model_executor.layers.fused_moe.fused_moe  # noqa: F401
    import vllm_musa  # noqa: F401
    import vllm_musa.model_executor  # noqa: F401
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    try:  # MoE custom ops live in the in-tree extension on MUSA.
        import vllm._moe_C  # noqa: F401
    except ImportError:  # pragma: no cover - non-MUSA builds
        pass

    _, hidden_size = hidden_states.shape
    num_experts = w1.shape[0]
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]
    # Production passes int32 routing ids; the DeepGEMM gate rejects int64.
    topk_ids = topk_ids.to(torch.int32)
    struct_key = (
        num_experts,
        hidden_size,
        intermediate_size,
        topk,
        hidden_states.dtype,
    )
    # Reuse the layer for every token count sharing the same expert geometry;
    # rebuilding it per shape retains too much vLLM workspace on MUSA.
    if struct_key != _CACHE.get("mthreads_struct"):
        _CACHE["layer"] = None
        torch.musa.empty_cache()
        _build_layer(
            num_experts, hidden_size, intermediate_size, topk, hidden_states.dtype
        )
        _CACHE["mthreads_struct"] = struct_key
        _CACHE["mthreads_weight_key"] = None

    experts = _CACHE["experts"]
    weight_key = (w1.data_ptr(), w2.data_ptr(), hidden_states.dtype)
    if weight_key != _CACHE.get("mthreads_weight_key"):
        with torch.device(hidden_states.device):
            with set_current_vllm_config(_CACHE["ctx"]):
                experts.w13_weight.data = w1
                experts.w2_weight.data = w2
                experts.quant_method.process_weights_after_loading(experts)
                if hasattr(experts, "ensure_moe_quant_config_init"):
                    experts.ensure_moe_quant_config_init()
        _CACHE["mthreads_weight_key"] = weight_key

    ctx = _CACHE["ctx"]
    with torch.device(hidden_states.device):
        with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(
            None, ctx
        ):
            return experts.quant_method.forward_oot(
                experts,
                hidden_states,
                topk_weights,
                topk_ids,
                None,
                None,
            )


_HYGON_PRODUCTION_AVAILABLE = None


def _hygon_production_available():
    """Return whether a vLLM-HCU production MoE stack can be constructed."""
    global _HYGON_PRODUCTION_AVAILABLE
    if _HYGON_PRODUCTION_AVAILABLE is None:
        # The HCU production recipe selects AITER explicitly. Set the flags
        # before the first vLLM import so vllm.envs sees them.
        os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
        os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
        try:
            import vllm_hcu  # noqa: F401

            _HYGON_PRODUCTION_AVAILABLE = True
        except Exception:
            # vLLM 0.33 Hygon integrations use the hcu_adapter general
            # plugin instead of the legacy vllm_hcu package. Load its
            # runtime so FusedMoE can resolve the production backend; the
            # layer is built with moe_backend="auto" below.
            try:
                import hcu_adapter  # noqa: F401
                from vllm.plugins import load_general_plugins

                load_general_plugins()
                _HYGON_PRODUCTION_AVAILABLE = True
            except Exception:
                _HYGON_PRODUCTION_AVAILABLE = False
    return _HYGON_PRODUCTION_AVAILABLE


def _make_synthetic_vllm_config():
    """Build a synthetic vLLM config for standalone production MoE layers."""
    if "vllm_config" in _CACHE:
        return _CACHE["vllm_config"]

    from vllm.config import ModelConfig, VllmConfig

    model_dir = tempfile.mkdtemp(prefix="flaggems-vllm-moe-")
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
    _CACHE["hygon_struct"] = None
    _CACHE["hygon_weight_key"] = None
    gc.collect()
    torch.cuda.empty_cache()


def _build_hygon_layer(num_experts, hidden_size, intermediate_size, topk, dtype):
    from vllm.config import set_current_vllm_config

    try:
        from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    except ImportError:
        FusedMoEFactory = None
    if FusedMoEFactory is None:
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE

    try:
        from vllm.v1.worker.workspace import init_workspace_manager
    except ImportError:
        init_workspace_manager = None
    if init_workspace_manager is not None and not _CACHE["workspace_ready"]:
        init_workspace_manager(torch.device("cuda"))
        _CACHE["workspace_ready"] = True

    ctx = _make_synthetic_vllm_config()
    # vLLM 0.33 + hcu_adapter resolves the production backend with auto;
    # legacy vllm_hcu setups rely on the AITER flags set by
    # _hygon_production_available().
    if hasattr(ctx, "kernel_config"):
        try:
            ctx.kernel_config.moe_backend = "auto"
        except Exception:
            pass

    layer_id = _CACHE.get("hygon_layer_id", 0)
    _CACHE["hygon_layer_id"] = layer_id + 1
    prefix = f"hygon_moe_{layer_id}"
    with torch.device("cuda"):
        with set_current_vllm_config(ctx):
            if FusedMoEFactory is not None:
                layer = FusedMoEFactory(
                    num_experts,
                    topk,
                    hidden_size,
                    intermediate_size,
                    params_dtype=dtype,
                    quant_config=None,
                    tp_size=1,
                    dp_size=1,
                    pcp_size=1,
                    prefix=prefix,
                )
            else:
                layer = FusedMoE(
                    num_experts,
                    topk,
                    hidden_size,
                    intermediate_size,
                    params_dtype=dtype,
                    quant_config=None,
                    tp_size=1,
                    dp_size=1,
                    pcp_size=1,
                    prefix=prefix,
                )
    _CACHE.update(
        layer=layer,
        experts=getattr(layer, "routed_experts", layer),
        ctx=ctx,
    )


def hygon_fused_moe_op(hidden_states, w1, w2, topk_weights, topk_ids):
    """Run vLLM-HCU's production MoE method."""
    if not _hygon_production_available():
        raise RuntimeError("vLLM-HCU production stack is not available")

    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    num_experts = w1.shape[0]
    hidden_size = w2.shape[1]
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]
    topk_ids = topk_ids.to(torch.int32)

    struct_key = (
        num_experts,
        hidden_size,
        intermediate_size,
        topk,
        hidden_states.dtype,
    )
    if struct_key != _CACHE.get("hygon_struct"):
        _release_hygon_layer()
        _build_hygon_layer(
            num_experts, hidden_size, intermediate_size, topk, hidden_states.dtype
        )
        _CACHE["hygon_struct"] = struct_key
        _CACHE["hygon_weight_key"] = None

    experts = _CACHE["experts"]
    weight_key = (
        hidden_states.shape[0],
        w1.data_ptr(),
        w2.data_ptr(),
        hidden_states.dtype,
    )
    if weight_key != _CACHE.get("hygon_weight_key"):
        with torch.device(hidden_states.device):
            with set_current_vllm_config(_CACHE["ctx"]):
                experts.w13_weight.data = w1
                experts.w2_weight.data = w2
                experts.quant_method.process_weights_after_loading(experts)
                if hasattr(experts, "ensure_moe_quant_config_init"):
                    experts.ensure_moe_quant_config_init()
        _CACHE["hygon_weight_key"] = weight_key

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


_ASCEND_CACHE = {"key": None, "layer": None, "method": None, "comm": None, "ctx": None}


def _release_ascend_layer():
    _ASCEND_CACHE.update(key=None, layer=None, method=None, comm=None)
    gc.collect()
    torch.npu.empty_cache()


def _build_ascend_layer(hidden_states, w1, w2, topk_ids):
    """Prepare the single-rank unquantized AllGather production path."""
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
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    torch.npu.config.allow_internal_format = True
    ctx = _ASCEND_CACHE.get("ctx")
    if ctx is None:
        ctx = _make_synthetic_vllm_config()
        init_ascend_config(ctx)
        _ASCEND_CACHE["ctx"] = ctx
    ascend_config = get_ascend_config()
    if ascend_config.enable_fused_mc2 != 0:
        raise RuntimeError(
            "The standalone unquantized baseline requires enable_fused_mc2=0"
        )

    num_tokens, hidden_size = hidden_states.shape
    num_experts = w1.shape[0]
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
        hidden_dim_unpadded=hidden_size,
        intermediate_size_per_partition_unpadded=intermediate_size,
    )

    layer = torch.nn.Module()
    layer.moe_config = moe_config
    # Share the benchmark tensors until process_weights_after_loading replaces
    # them with the layout expected by the production kernels.
    layer.register_parameter(
        "w13_weight", torch.nn.Parameter(w1.detach(), requires_grad=False)
    )
    layer.register_parameter(
        "w2_weight", torch.nn.Parameter(w2.detach(), requires_grad=False)
    )
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    layer.ascend_expert_map = None
    layer.global_redundant_expert_num = 0
    layer.ascend_mc2_mask = None
    layer.ascend_pertoken_scale = None
    layer.swigluoai_uninterleave = False
    layer._ascend_moe_lora_context = None

    with set_current_vllm_config(ctx):
        method = AscendUnquantizedFusedMoEMethod(moe_config)
        method.process_weights_after_loading(layer)
    comm = AllGatherCommImpl(moe_config)
    _ASCEND_CACHE.update(layer=layer, method=method, comm=comm, ctx=ctx)


def ascend_fused_moe_op(hidden_states, w1, w2, topk_weights, topk_ids):
    """Run vllm-ascend's production unquantized AllGather MoE path."""
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

    num_tokens, hidden_size = hidden_states.shape
    topk = topk_ids.shape[1]
    num_experts = w1.shape[0]
    intermediate_size = w2.shape[2]
    topk_ids = topk_ids.to(torch.int32)
    topk_weights = topk_weights.to(torch.float32)
    key = (
        num_tokens,
        num_experts,
        hidden_size,
        intermediate_size,
        topk,
        hidden_states.dtype,
        w1.data_ptr(),
        w2.data_ptr(),
    )
    if key != _ASCEND_CACHE["key"]:
        _release_ascend_layer()
        _build_ascend_layer(hidden_states, w1, w2, topk_ids)
        _ASCEND_CACHE["key"] = key

    layer = _ASCEND_CACHE["layer"]
    method = _ASCEND_CACHE["method"]
    comm = _ASCEND_CACHE["comm"]
    ctx = _ASCEND_CACHE["ctx"]
    with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(None, ctx):
        old = (
            _EXTRA_CTX.moe_comm_type,
            _EXTRA_CTX.moe_comm_method,
            _EXTRA_CTX.use_mega_moe,
        )
        try:
            _EXTRA_CTX.moe_comm_type = MoECommType.ALLGATHER
            _EXTRA_CTX.moe_comm_method = comm
            _EXTRA_CTX.use_mega_moe = False
            result = method.apply(
                layer=layer,
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=None,
                shared_experts_input=None,
            )
        finally:
            (
                _EXTRA_CTX.moe_comm_type,
                _EXTRA_CTX.moe_comm_method,
                _EXTRA_CTX.use_mega_moe,
            ) = old
    return getattr(result, "routed_out", result)


# Vendors whose production MoE is not the stock vLLM fused_experts_impl.
PRODUCTION_MOE_VENDORS = {
    "thead": thead_fused_moe_op,
    "metax": metax_fused_moe_op,
    "mthreads": mthreads_fused_moe_op,
    "hygon": hygon_fused_moe_op,
    "nvidia": nvidia_fused_moe_op,
    "ascend": ascend_fused_moe_op,
}


def production_moe_op(vendor_name):
    """Return the platform production fused MoE callable, or None."""
    if vendor_name == "hygon" and not _hygon_production_available():
        return None
    return PRODUCTION_MOE_VENDORS.get(vendor_name)


_PRODUCTION_BASELINE_VENDORS = {
    "thead",
    "metax",
    "mthreads",
    "hygon",
    "nvidia",
    "ascend",
}


def _get_baseline_op():
    if VENDOR in _PRODUCTION_BASELINE_VENDORS:
        return production_moe_op(VENDOR)
    return None


def _empty_device_cache():
    torch_device_fn = getattr(flaggems_vllm.runtime, "torch_device_fn", None)
    if torch_device_fn is not None and hasattr(torch_device_fn, "empty_cache"):
        torch_device_fn.empty_cache()
    else:
        torch.cuda.empty_cache()


def _release_generic_layer():
    _CACHE.update(layer=None, experts=None, ctx=None, key=None, nvidia_key=None)
    gc.collect()
    _empty_device_cache()


def _release_mthreads_layer():
    _CACHE.update(
        layer=None,
        experts=None,
        ctx=None,
        mthreads_struct=None,
        mthreads_weight_key=None,
    )
    gc.collect()
    _empty_device_cache()


def _release_vendor_layer():
    if VENDOR == "metax":
        _release_metax_layer()
    elif VENDOR == "ascend":
        _release_ascend_layer()
    elif VENDOR == "hygon":
        _release_hygon_layer()
    elif VENDOR == "mthreads":
        _release_mthreads_layer()
    else:
        _release_generic_layer()


class FusedMoEBenchmark(base.GenericBenchmarkExcluse1D):
    DEFAULT_SHAPE_DESC = "num_tokens, num_experts, hidden_size, intermediate_size, topk"

    def init_user_config(self):
        super().init_user_config()
        if self.torch_op is None:
            self.to_bench_metrics = [
                metric
                for metric in self.to_bench_metrics
                if metric not in ("latency_base", "speedup")
            ]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            # Release the previous production layer before the next (possibly
            # much larger) input pair is materialized; otherwise the old layer
            # and both input pairs overlap on 64 GiB cards.
            _release_vendor_layer()
            yield from self.input_fn(shape, dtype, self.device)
            _release_vendor_layer()

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = list(_SHAPES)


@pytest.mark.fused_experts_impl
def test_fused_moe():
    bench = FusedMoEBenchmark(
        input_fn=_input_fn,
        op_name="fused_experts_impl",
        torch_op=_get_baseline_op(),
        gems_op=flaggems_vllm.fused_experts_impl,
        dtypes=_get_supported_dtypes(),
    )
    try:
        bench.run()
    finally:
        _release_vendor_layer()
