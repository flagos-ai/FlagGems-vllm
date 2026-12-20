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
import os
import socket
from math import ceil

import pytest
import torch

import flaggems_vllm

from . import base

# Per-vendor native compute precision: (fp8, int8), per vendor documentation.
# A device that reports CUDA capability in the Hopper range is not enough: some
# non-NVIDIA backends report device="cuda" with a Hopper-like capability while
# their hardware has no native FP8 path. Vendors left unlisted are skipped.
_OFFICIAL_PRECISION = {
    "nvidia": (True, True),  # Hopper tensor cores support FP8/FP16 mixed precision
    "mthreads": (True, True),  # hardware-native FP8 compute
    "hygon": (False, True),  # only the BW1100 (gfx938) generation has an FP8 path
    "metax": (False, True),  # no FP8 in the compiler MMA intrinsics
    "thead": (False, True),  # FP8 is not part of the 810E precision list
    "ascend": (False, True),
}
_SUPPORTS_FP8, _SUPPORTS_INT8 = _OFFICIAL_PRECISION.get(
    flaggems_vllm.vendor_name, (False, False)
)

# Vendor has native FP8, but this vLLM build lacks the block-wise quant op.
# The MUSA build does provide _C.per_token_group_fp8_quant, so mthreads runs.
_FP8_BLOCKWISE_UNSUPPORTED: set[str] = set()


try:
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        fused_experts_impl as vllm_fused_experts_impl,
    )

    HAS_VLLM_FUSED_MOE = True
except ImportError:
    HAS_VLLM_FUSED_MOE = False


def _supports_keyword(op, keyword):
    try:
        parameters = inspect.signature(op).parameters
    except (TypeError, ValueError):
        return False
    return keyword in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


# vLLM removed the in-place fused-experts mechanism in 0.22/0.23. Older
# versions accept an ``inplace`` argument (default False), so passing
# ``inplace=False`` keeps them out-of-place; newer versions (0.32/0.33) no
# longer expose the keyword and always allocate a new output. Neither path
# needs a defensive clone inside the timed baseline.
VLLM_FUSED_MOE_SUPPORTS_INPLACE = HAS_VLLM_FUSED_MOE and _supports_keyword(
    vllm_fused_experts_impl, "inplace"
)
# Escape hatch for in-place forks that ignore ``inplace=False``.
VLLM_FP8_BASELINE_CLONES_INPUT = os.environ.get(
    "FLAGGEMS_VLLM_FP8_BASELINE_CLONE", "0"
).lower() in {"1", "true", "yes", "on"}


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
# and block-wise FP8; every other platform runs plain and INT8 W8A8.
RUN_FP8_MODES = flaggems_vllm.vendor_name == "mthreads" or _is_hopper_class()

_CACHE = {
    "layer": None,
    "experts": None,
    "ctx": None,
    "struct": None,
    "weights": None,
    "workspace": False,
}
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
                layer = FusedMoEFactory(
                    num_experts, topk, hidden_size, intermediate_size, **kwargs
                )
            else:
                layer = FusedMoE(
                    num_experts, topk, hidden_size, intermediate_size, **kwargs
                )
    return layer, getattr(layer, "routed_experts", layer), ctx


def _empty_device_cache():
    torch_device_fn = getattr(flaggems_vllm.runtime, "torch_device_fn", None)
    if torch_device_fn is not None and hasattr(torch_device_fn, "empty_cache"):
        torch_device_fn.empty_cache()
    else:
        torch.cuda.empty_cache()


def _release_layer():
    _CACHE["layer"] = None
    _CACHE["experts"] = None
    _CACHE["ctx"] = None
    _CACHE["struct"] = None
    _CACHE["weights"] = None
    gc.collect()
    _empty_device_cache()


def _run_layer(
    blockwise, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.utils import weights_already_processed

    num_experts = w1.shape[0]
    hidden_size = w2.shape[1]
    intermediate_size = w2.shape[2]
    topk = topk_ids.shape[1]
    dtype = hidden_states.dtype
    struct_key = (
        num_experts,
        hidden_size,
        intermediate_size,
        topk,
        dtype,
        hidden_states.device,
        bool(blockwise),
    )
    if struct_key != _CACHE["struct"]:
        _release_layer()
        layer, experts, ctx = _build_layer(
            num_experts, hidden_size, intermediate_size, topk, dtype, bool(blockwise)
        )
        _CACHE.update(layer=layer, experts=experts, ctx=ctx, struct=struct_key)
    experts = _CACHE["experts"]
    ctx = _CACHE["ctx"]
    weight_key = (
        # Normal tensors have a mutation counter; inference tensors do
        # not, so the surrounding per-case release remains mandatory.
        hidden_states.device,
        *(
            (id(t), t.data_ptr(), None if t.is_inference() else t._version)
            for t in (w1, w2, w1_scale, w2_scale)
        ),
        dtype,
    )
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
        with torch.no_grad(), set_current_vllm_config(ctx), set_forward_context(
            None, ctx
        ):
            return qm.apply(**kwargs)


def mthreads_fp8_blockwise_moe_op(
    hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
):
    """Run production vLLM-MUSA blockwise FP8 FusedMoE layer."""
    return _run_layer(
        True, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
    )


PRODUCTION_FP8_BLOCKWISE_MOE_VENDORS = {
    "mthreads": mthreads_fp8_blockwise_moe_op,
}


def production_fp8_moe_op(vendor_name):
    """Return the platform production FP8 blockwise FusedMoE layer callable, or None."""
    return PRODUCTION_FP8_BLOCKWISE_MOE_VENDORS.get(vendor_name)


DEFAULT_BLOCK_SHAPE = [128, 128]


class FusedMoEFP8BlockwiseBenchmark(base.Benchmark):
    """
    Benchmark for fused_experts_impl with FP8 W8A8 block-wise quantization.

    Weights are stored in FP8 E4M3 and accompanied by block scales.
    Activations are dynamically quantized per-token per-group inside the kernel.
    """

    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name=op_name, torch_op=torch_op, dtypes=dtypes)
        self.block_shape = DEFAULT_BLOCK_SHAPE

    def set_shapes(self, shape_file_path=None):
        # Same shape list as benchmark/test_fused_moe.py: the quantized and
        # non-quantized paths must report on identical shapes, so import the
        # shared constant instead of copying it (the copies had drifted).
        from .test_fused_moe import _SHAPES as _PRODUCTION_SHAPES

        self.shapes = list(_PRODUCTION_SHAPES)

    def get_input_iter(self, cur_dtype):
        del cur_dtype
        for config in self.shapes:
            _release_layer()
            yield from self._fp8_blockwise_input_fn(config)
            _release_layer()

    def _fp8_blockwise_input_fn(self, config):
        num_tokens, num_experts, hidden_size, intermediate_size, topk = config
        block_n, block_k = self.block_shape
        device = flaggems_vllm.device
        dtype = torch.bfloat16

        hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
        w1_fp8 = (
            torch.randn(
                num_experts,
                intermediate_size * 2,
                hidden_size,
                device=device,
                dtype=torch.bfloat16,
            )
            * (1.0 / hidden_size**0.5)
        ).to(torch.float8_e4m3fn)
        w2_fp8 = (
            torch.randn(
                num_experts,
                hidden_size,
                intermediate_size,
                device=device,
                dtype=torch.bfloat16,
            )
            * (1.0 / intermediate_size**0.5)
        ).to(torch.float8_e4m3fn)

        w1_scale = (
            torch.rand(
                num_experts,
                ceil(intermediate_size * 2 / block_n),
                ceil(hidden_size / block_k),
                device=device,
                dtype=torch.float32,
            )
            + 0.01
        )
        w2_scale = (
            torch.rand(
                num_experts,
                ceil(hidden_size / block_n),
                ceil(intermediate_size / block_k),
                device=device,
                dtype=torch.float32,
            )
            + 0.01
        )

        gating = torch.randn(
            num_tokens, num_experts, device=device, dtype=torch.float32
        )
        topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
        topk_ids = topk_ids.to(torch.int32)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights.to(torch.float32)
        assert topk_ids.dtype == torch.int32

        yield (
            hidden_states,
            w1_fp8,
            w2_fp8,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
        )


def _vllm_fused_moe_fp8_blockwise_wrapper(
    hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
):
    """Wrapper to call vllm fused_experts_impl with block-wise FP8."""
    kwargs = {"inplace": False} if VLLM_FUSED_MOE_SUPPORTS_INPLACE else {}
    baseline_input = hidden_states
    if VLLM_FP8_BASELINE_CLONES_INPUT:
        baseline_input = hidden_states.clone()
    return vllm_fused_experts_impl(
        baseline_input,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation="silu",
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=DEFAULT_BLOCK_SHAPE,
        **kwargs,
    )


def _gems_fused_moe_fp8_blockwise_wrapper(
    hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
):
    """Wrapper to call FlagGems fused_experts_impl with block-wise FP8."""
    return flaggems_vllm.ops_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=DEFAULT_BLOCK_SHAPE,
    )


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    not (HAS_VLLM_FUSED_MOE and _SUPPORTS_FP8)
    or flaggems_vllm.vendor_name in _FP8_BLOCKWISE_UNSUPPORTED
    or not RUN_FP8_MODES,
    reason="requires vLLM, native FP8 support and the block-wise quant op "
    "(per vendor documentation and vLLM build)",
)
def test_fused_moe_fp8_blockwise():
    """
    Benchmark FlagGems vs vLLM fused_experts_impl with FP8 W8A8 block-wise quantization.
    """
    bench = FusedMoEFP8BlockwiseBenchmark(
        op_name="fused_experts_impl",
        torch_op=(
            production_fp8_moe_op(flaggems_vllm.vendor_name)
            or _vllm_fused_moe_fp8_blockwise_wrapper
        ),
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(_gems_fused_moe_fp8_blockwise_wrapper)
    try:
        bench.run()
    finally:
        _release_layer()
