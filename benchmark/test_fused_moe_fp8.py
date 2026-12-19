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

import pytest
import torch

import flaggems_vllm

from . import base
from .fp8_production_moe import production_fp8_moe_op
from .fused_moe_gating import RUN_FP8_MODES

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


# vLLM versions differ: newer ones require ``inplace`` (no default), older ones
# do not accept the keyword at all.
VLLM_FUSED_MOE_SUPPORTS_INPLACE = HAS_VLLM_FUSED_MOE and _supports_keyword(
    vllm_fused_experts_impl, "inplace"
)


def to_fp8(tensor: torch.Tensor):
    finfo = torch.finfo(torch.float8_e4m3fn)
    return torch.round(tensor.clamp(min=finfo.min, max=finfo.max)).to(
        dtype=torch.float8_e4m3fn
    )


class FusedMoEFP8Benchmark(base.Benchmark):
    """
    Benchmark for fused_experts_impl with FP8 W8A8 quantization.

    Weights are pre-quantized to FP8 E4M3 with per-expert scales.
    Activations are dynamically quantized per-tensor inside the kernel.
    """

    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name=op_name, torch_op=torch_op, dtypes=dtypes)

    def set_shapes(self, shape_file_path=None):
        # Same shape list as benchmark/test_fused_moe.py: the quantized and
        # non-quantized paths must report on identical shapes, so import the
        # shared constant instead of copying it (the copies had drifted).
        from .test_fused_moe import _SHAPES as _PRODUCTION_SHAPES

        self.shapes = list(_PRODUCTION_SHAPES)

    def get_input_iter(self, cur_dtype):
        for config in self.shapes:
            yield from self._fp8_input_fn(config, cur_dtype)

    def _fp8_input_fn(self, config, dtype):
        num_tokens, num_experts, hidden_size, intermediate_size, topk = config
        device = flaggems_vllm.device
        fp8_dtype = torch.float8_e4m3fn

        hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)

        # Generate FP8 weights one expert at a time to avoid OOM on large E.
        w1_fp8 = torch.empty(
            num_experts,
            intermediate_size * 2,
            hidden_size,
            device=device,
            dtype=fp8_dtype,
        )
        w2_fp8 = torch.empty(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=fp8_dtype,
        )
        for e in range(num_experts):
            w1_fp8[e] = to_fp8(
                torch.randn(
                    intermediate_size * 2,
                    hidden_size,
                    device=device,
                    dtype=torch.float16,
                )
            )
            w2_fp8[e] = to_fp8(
                torch.randn(
                    hidden_size,
                    intermediate_size,
                    device=device,
                    dtype=torch.float16,
                )
            )

        # Synthetic per-expert scales (representative of real quantization)
        w1_scale = (
            torch.rand(num_experts, device=device, dtype=torch.float32) * 0.01 + 0.001
        )
        w2_scale = (
            torch.rand(num_experts, device=device, dtype=torch.float32) * 0.01 + 0.001
        )

        # Routing
        gating = torch.randn(
            num_tokens, num_experts, device=device, dtype=torch.float32
        )
        topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
        topk_ids = topk_ids.to(torch.int32)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)
        assert topk_ids.dtype == torch.int32

        yield (
            hidden_states,
            w1_fp8,
            w2_fp8,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
        )


def _vllm_fused_moe_fp8_wrapper(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Wrapper to call vllm fused_experts_impl with FP8."""
    kwargs = {"inplace": False} if VLLM_FUSED_MOE_SUPPORTS_INPLACE else {}
    return vllm_fused_experts_impl(
        hidden_states.clone(),
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation="silu",
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        **kwargs,
    )


def _gems_fused_moe_fp8_wrapper(
    hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale
):
    """Wrapper to call FlagGems fused_experts_impl with FP8."""
    return flaggems_vllm.ops_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        use_fp8_w8a8=True,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )


@pytest.mark.fused_experts_impl
@pytest.mark.skipif(
    not (HAS_VLLM_FUSED_MOE and _SUPPORTS_FP8) or not RUN_FP8_MODES,
    reason="requires vLLM and native FP8 support (per vendor documentation)",
)
def test_fused_moe_fp8():
    """
    Benchmark FlagGems vs vLLM fused_experts_impl with FP8 W8A8 quantization.
    """
    bench = FusedMoEFP8Benchmark(
        op_name="fused_experts_impl",
        torch_op=(
            production_fp8_moe_op(flaggems_vllm.vendor_name, blockwise=False)
            or _vllm_fused_moe_fp8_wrapper
        ),
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(_gems_fused_moe_fp8_wrapper)
    bench.run()
