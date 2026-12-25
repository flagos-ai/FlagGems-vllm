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

"""Native single-device vLLM-Ascend MoE baselines for the Marlin benchmarks."""

import json
from functools import lru_cache
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm_ascend.ops.fused_moe import moe_mlp
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.quantization.quant_type import QuantType

import flaggems_vllm

from .base import Benchmark

try:
    from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
except ImportError:
    apply_moe_mlp = None

if apply_moe_mlp is not None:
    from vllm_ascend.ops.fused_moe.dataclass.fused_experts import (
        build_fused_experts_input,
    )
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
    from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
        build_token_dispatch_input,
    )
else:
    from vllm_ascend.ops.fused_moe.moe_runtime_args import (
        build_fused_experts_input,
        build_mlp_compute_input,
        build_token_dispatch_input,
    )


def _core_shapes(tokens):
    # Mixtral-8x7B, DeepSeek-V3 TP8, Qwen3.5-397B, and DeepSeek-V4-Flash.
    return [
        (m, *geometry)
        for geometry in (
            (8, 4096, 14336, 2),
            (256, 7168, 2048, 8),
            (512, 4096, 1024, 10),
            (256, 4096, 2048, 6),
        )
        for m in tokens
    ]


@lru_cache(maxsize=16)
def dispatcher(experts, topk):
    from vllm_ascend.utils import enable_custom_op

    # Register the plugin extension when available. The native 0.32 MoE
    # also supports the torch_npu kernels when this returns False.
    enable_custom_op()
    return TokenDispatcherWithAllGather(
        num_experts=experts, num_local_experts=experts, top_k=topk
    )


@lru_cache(maxsize=2)
def quant_method(quant_type):
    # Initialize only the inference hooks used by apply_moe_mlp. The normal
    # constructors also require a model runner and its global vLLM config.
    if quant_type == QuantType.W4A16:
        from vllm_ascend.quantization.methods.wna16.w4a16 import (
            AscendW4A16FusedMoEMethod,
        )

        method = object.__new__(AscendW4A16FusedMoEMethod)
        method.num_bits = 4
        method.pack_factor = 8
        method.group_size = 128
    else:
        from vllm_ascend.ops.fused_moe.routed_experts import (
            AscendUnquantizedFusedMoEMethod,
        )

        method = object.__new__(AscendUnquantizedFusedMoEMethod)
        method.moe = SimpleNamespace(has_bias=False)
        method.lora_context = None
        method._lora_routing = None
    method.dynamic_eplb = False
    return method


def native_moe(x, w1, w2, probabilities, ids, s1=None, s2=None, z1=None, z2=None):
    routing = dispatcher(w1.shape[0], ids.shape[1])
    quant_type = QuantType.NONE if s1 is None else QuantType.W4A16
    kwargs = {}
    if s1 is not None:
        kwargs.update(w1_scale=s1, w2_scale=s2, w1_offset=z1, w2_offset=z2)
    if apply_moe_mlp is not None:
        kwargs["layer"] = SimpleNamespace(
            w13_weight=w1,
            w2_weight=w2,
            w13_weight_packed=w1,
            w2_weight_packed=w2,
            w13_weight_scale=s1,
            w2_weight_scale=s2,
            w13_weight_offset=z1,
            w2_weight_offset=z2,
        )
    inputs = build_fused_experts_input(
        hidden_states=x,
        topk_weights=probabilities,
        topk_ids=ids,
        w1=w1,
        w2=w2,
        quant_type=quant_type,
        dynamic_eplb=False,
        need_trans=False,
        **kwargs,
    )
    routed = routing.token_dispatch(
        build_token_dispatch_input(fused_experts_input=inputs)
    )
    mlp = build_mlp_compute_input(
        fused_experts_input=inputs, token_dispatch_output=routed, use_fusion_ops=False
    )
    if apply_moe_mlp is not None:
        projected, _ = apply_moe_mlp(mlp, quant_method(quant_type))
    else:
        from vllm import forward_context

        # vllm-ascend 0.26 quant_apply_mlp reads fields on the active forward context.
        prev_context = forward_context._forward_context
        if prev_context is None:
            forward_context._forward_context = SimpleNamespace(
                moe_comm_type=None,
                mc2_mask=None,
                padded_num_tokens=None,
                in_profile_run=False,
                with_quant=True,
                flash_comm_v1_enabled=False,
                in_piecewise_cudagraph=False,
            )
        try:
            projected = moe_mlp.unified_apply_mlp(mlp_compute_input=mlp)
        finally:
            if prev_context is None:
                forward_context._forward_context = None
        if isinstance(projected, tuple):
            projected, _ = projected
    return routing.token_combine(projected, routed.combine_metadata)


def make_weights(experts, output_size, input_size, dtype, bits):
    """Prepare candidate and vendor layouts outside the timed call, one expert at a time."""
    from tests.test_fused_marlin_moe import (
        _gptq_quantize_uint4b8,
        _gptq_quantize_uint8b128,
    )

    device = flaggems_vllm.device
    codes = torch.empty(
        (experts, output_size, input_size // (8 // bits)),
        device=device,
        dtype=torch.uint8,
    )
    scales = torch.empty(
        (experts, output_size, input_size // 128), device=device, dtype=dtype
    )
    if bits == 4:
        try:
            from vllm_ascend.quantization.methods.wna16.w4a16 import pack_to_int32
        except ModuleNotFoundError:
            from vllm_ascend.quantization.methods.w4a16 import pack_to_int32

        native = torch.empty(
            (experts, input_size, output_size // 8), device=device, dtype=torch.int32
        )
    else:
        native = torch.empty(
            (experts, input_size, output_size), device=device, dtype=torch.bfloat16
        )
    for expert in range(experts):
        source = (
            torch.randn((output_size, input_size), device=device, dtype=dtype) / 10.0
        )
        if bits == 4:
            _, nibbles, scale = _gptq_quantize_uint4b8(source, 128)
            codes[expert] = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
            signed = (nibbles.to(torch.int32) - 8).T.contiguous()
            native[expert] = pack_to_int32(signed[None])[0]
        else:
            ref, codes[expert], scale = _gptq_quantize_uint8b128(source, 128)
            native[expert].copy_(ref.T)
        scales[expert] = scale
    return codes, scales, native


class AscendMarlinBenchmark(Benchmark):
    DEFAULT_SHAPE_DESC = "M, E, K, N, topk"

    def __init__(self, bits, quant_type_id):
        self.bits = bits
        self.quant_type_id = quant_type_id
        self.verdicts = []
        if bits == 4:
            tokens = (1, 4, 8, 16, 32, 64, 128, 256)
        else:
            tokens = (1, 16, 64, 256, 1024, 4096, 16384)
        super().__init__(
            f"fused_marlin_moe_w{bits}a16", self.native_apply, dtypes=[torch.bfloat16]
        )
        self.base_variant = "int4" if bits == 4 else "bf16"
        self.DEFAULT_SHAPES = _core_shapes(tokens)
        self.set_gems(self.gems_apply)

    def set_shapes(self, shape_file_path=None):
        if (
            shape_file_path
            and Path(shape_file_path).resolve()
            != Path(__file__).with_name("core_shapes.yaml").resolve()
        ):
            return super().set_shapes(shape_file_path)
        self.shapes = self.DEFAULT_SHAPES.copy()
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def native_apply(
        self, x, w1, w2, s1, s2, native1, native2, ns1, ns2, probs, ids, *offsets
    ):
        if self.bits == 4:
            return native_moe(x, native1, native2, probs, ids, ns1, ns2, *offsets)
        return native_moe(x, native1, native2, probs, ids)

    def gems_apply(
        self, x, w1, w2, s1, s2, native1, native2, ns1, ns2, probs, ids, *offsets
    ):
        return flaggems_vllm.fused_marlin_moe(
            x, w1, w2, None, None, s1, s2, probs, ids, self.quant_type_id
        )

    def get_input_iter(self, dtype):
        for geometry, cases in groupby(self.shapes, key=itemgetter(1, 2, 3)):
            if self.bits == 4:
                yield from self.int4_inputs(cases, geometry, dtype)
            else:
                yield from self.int8_inputs(cases, geometry, dtype)

    def verify(self, inputs):
        from tests.test_fused_marlin_moe import (
            _reference_w8a16_grouped,
            compute_max_diff,
        )

        x, w1, w2, s1, s2, _, _, _, _, probs, ids, *_ = inputs
        # Compute FP32 ground truth directly from quantized integer codes and
        # scales without BF16/FP16 intermediate weight rounding.
        expected = _reference_w8a16_grouped(
            x, w1, w2, probs, ids, group128=(self.bits, (s1, s2))
        )
        tol = 0.02 if self.bits == 8 else 0.04
        errors = {}
        passed = {}
        for label, op in (
            ("candidate", self.gems_apply),
            ("baseline", self.native_apply),
        ):
            output = op(*inputs)
            assert output.shape == x.shape and output.dtype == x.dtype, label
            err = compute_max_diff(output.float(), expected).item()
            errors[label] = err
            passed[label] = bool(torch.isfinite(output).all().item() and err < tol)
        shape = [
            x.shape[0],
            w1.shape[0],
            x.shape[1],
            w2.shape[-1] * (8 // self.bits),
            ids.shape[1],
        ]
        verdict = {
            "bits": self.bits,
            "shape": shape,
            "dtype": str(x.dtype),
            "tol": tol,
            "candidate_error": round(errors["candidate"], 6),
            "baseline_error": round(errors["baseline"], 6),
            "candidate_passed": passed["candidate"],
            "baseline_passed": passed["baseline"],
        }
        self.verdicts.append(verdict)
        print(f"ASCEND_VERIFY {json.dumps(verdict, sort_keys=True)}", flush=True)
        assert passed["candidate"], f"candidate failed FP32 check: {verdict}"
        assert passed["baseline"], f"baseline failed FP32 check: {verdict}"

    def int4_inputs(self, cases, geometry, dtype):
        device = flaggems_vllm.device
        e, k, n = geometry
        torch.manual_seed(0)
        w1, s1, native1 = make_weights(e, 2 * n, k, dtype, 4)
        w2, s2, native2 = make_weights(e, k, n, dtype, 4)
        ns1, ns2 = (
            s1.transpose(1, 2).contiguous(),
            s2.transpose(1, 2).contiguous(),
        )
        z1, z2 = torch.zeros_like(ns1), torch.zeros_like(ns2)
        for m, _, _, _, t in cases:
            torch.manual_seed(m)
            x = torch.randn((m, k), device=device, dtype=dtype) / 10.0
            p, ids = torch.softmax(torch.randn((m, e), device=device), dim=-1).topk(t)
            # Pre-cast probabilities outside the timed region so candidate and
            # baseline share identical input tensors and timing boundaries.
            p = (p / p.sum(dim=-1, keepdim=True)).to(dtype)
            ids = ids.int()
            inputs = (x, w1, w2, s1, s2, native1, native2, ns1, ns2, p, ids, z1, z2)
            self.verify(inputs)
            yield inputs

    def int8_inputs(self, shapes, geometry, dtype):
        experts, hidden, intermediate = geometry
        torch.manual_seed(0)
        w1, s1, baseline1 = make_weights(experts, 2 * intermediate, hidden, dtype, 8)
        w2, s2, baseline2 = make_weights(experts, hidden, intermediate, dtype, 8)
        for num_tokens, _, _, _, topk in shapes:
            torch.manual_seed(num_tokens)
            hidden_states = torch.randn(
                (num_tokens, hidden), device=flaggems_vllm.device, dtype=dtype
            )
            probabilities, ids = torch.randn(
                (num_tokens, experts), device=flaggems_vllm.device
            ).topk(topk)
            probabilities = torch.softmax(probabilities, dim=-1).to(dtype)
            ids = ids.to(torch.int32)
            inputs = (
                hidden_states,
                w1,
                w2,
                s1,
                s2,
                baseline1,
                baseline2,
                None,
                None,
                probabilities,
                ids,
            )
            self.verify(inputs)
            yield inputs
