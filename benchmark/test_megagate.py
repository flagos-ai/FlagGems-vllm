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

"""MegaGate benchmarks against native vLLM routing on Hopper, Ascend, and T-Head."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from statistics import mean

import pytest
import torch

import flaggems_vllm
from baseline.megagate import GATE_PROFILES, generate_gate_inputs, torch_megagate
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.capabilities import (
    is_megagate_available,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.registry import (
    PROFILES as _REGISTERED_PROFILES,
)

from . import base, consts
from .conftest import Config, update_result

_PROFILE_BY_SIGNATURE = {
    (profile.hidden, profile.experts, profile.topk): profile
    for profile in _REGISTERED_PROFILES.values()
}

# Core keeps one representative per model profile. Comprehensive covers one
# representative for every production leaf family; the full 50-shape
# acceptance matrix remains in the dedicated Hopper validation harness.
CORE_SHAPES = (
    (4096, 256, 6, 1028),
    (7168, 256, 8, 1028),
    (2048, 256, 8, 1034),
    (4096, 512, 10, 1035),
)
COMPREHENSIVE_SHAPES = (
    (4096, 256, 6, 1028),
    (4096, 256, 6, 13021),
    (7168, 256, 8, 1028),
    (7168, 256, 8, 12292),
    (7168, 256, 8, 14305),
    (2048, 256, 8, 1034),
    (2048, 256, 8, 4107),
    (2048, 256, 8, 4434),
    (2048, 256, 8, 9309),
    (2048, 256, 8, 16384),
    (4096, 512, 10, 1035),
    (4096, 512, 10, 2048),
    (4096, 512, 10, 4107),
    (4096, 512, 10, 4434),
    (4096, 512, 10, 5240),
    (4096, 512, 10, 8214),
    (4096, 512, 10, 13421),
    (4096, 512, 10, 16384),
)


def _has_hopper_megagate() -> bool:
    if flaggems_vllm.vendor_name != "nvidia" or not torch.cuda.is_available():
        return False
    try:
        capability = torch.cuda.get_device_capability()
    except RuntimeError:
        return False
    return tuple(capability) == (9, 0) and is_megagate_available()


class MegaGateBenchmark(base.GenericBenchmark):
    DEFAULT_SHAPES = list(CORE_SHAPES)
    DEFAULT_SHAPE_DESC = "H, E, K, T"

    def set_shapes(self, shape_file_path=None) -> None:
        # MegaGate only admits the exact model-derived token counts below. Do
        # not inherit the generic ``Benchmark`` YAML shapes through the MRO.
        del shape_file_path
        shapes = (
            COMPREHENSIVE_SHAPES
            if Config.bench_level is consts.BenchLevel.COMPREHENSIVE
            else CORE_SHAPES
        )
        self.shapes = list(shapes)
        self.shape_desc = self.DEFAULT_SHAPE_DESC


def _megagate_inputs(shape, dtype, device):
    hidden, experts, topk, tokens = (int(value) for value in shape)
    try:
        profile = _PROFILE_BY_SIGNATURE[(hidden, experts, topk)]
    except KeyError as error:
        raise ValueError(f"unsupported MegaGate benchmark shape {shape}") from error
    generator = torch.Generator(device=device).manual_seed(20261112 + tokens)
    x = torch.randn((tokens, hidden), dtype=dtype, device=device, generator=generator)
    gate_weight = torch.randn(
        (experts, hidden), dtype=dtype, device=device, generator=generator
    ).mul_(hidden**-0.5)
    correction_bias = (
        torch.randn(
            (experts,), dtype=torch.float32, device=device, generator=generator
        ).mul_(0.01)
        if profile.uses_correction_bias
        else None
    )

    context = flaggems_vllm.create_megagate_context(profile=profile.name)
    try:
        # Compile once per shape, outside both timed calls.
        context.prepare(x, gate_weight, correction_bias)
        yield x, gate_weight, correction_bias, {"context": context}
    finally:
        context.close()


@pytest.mark.megagate
@pytest.mark.skipif(
    not _has_hopper_megagate(),
    reason="MegaGate benchmark requires NVIDIA SM90 and its TLE APIs",
)
def test_megagate() -> None:
    if Config.mode != consts.BenchMode.OPERATOR:
        pytest.skip(
            "MegaGate acceptance uses eager operator timing so public dispatch "
            "is included; CUDA Graph and GPU-only timing are excluded"
        )

    try:
        from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
            fused_topk_bias,
        )
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            fused_topk,
        )
        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
            grouped_topk,
        )
    except ImportError as error:
        pytest.skip(f"vLLM routing ops are unavailable: {error}")

    def vllm_baseline(x, gate_weight, correction_bias, *, context):
        profile = context.profile_spec
        # Match the vLLM projection for these prefill shapes. Only the
        # sqrt-softplus router consumes FP32 logits from the BF16 GEMM.
        if profile.routing == "sqrt_softplus_bias":
            logits = torch.mm(x, gate_weight.T, out_dtype=torch.float32)
            return fused_topk_bias(
                x,
                logits,
                scoring_func="sqrtsoftplus",
                e_score_correction_bias=correction_bias,
                topk=profile.topk,
                renormalize=profile.renormalize,
                routed_scaling_factor=profile.routed_scaling_factor,
                indices_type=torch.int64,
            )

        logits = torch.nn.functional.linear(x, gate_weight)
        if profile.routing == "grouped_sigmoid_bias":
            return grouped_topk(
                x,
                logits,
                topk=profile.topk,
                renormalize=profile.renormalize,
                num_expert_group=profile.expert_group_count,
                topk_group=profile.topk_group,
                scoring_func="sigmoid",
                routed_scaling_factor=profile.routed_scaling_factor,
                e_score_correction_bias=correction_bias,
            )
        if profile.routing == "softmax":
            weights, indices, _ = fused_topk(
                x, logits, topk=profile.topk, renormalize=profile.renormalize
            )
            return weights, indices
        raise ValueError(f"Unsupported MegaGate routing: {profile.routing}")

    MegaGateBenchmark(
        op_name="megagate",
        input_fn=_megagate_inputs,
        torch_op=vllm_baseline,
        gems_op=flaggems_vllm.megagate,
        dtypes=[torch.bfloat16],
    ).run()


def pytest_generate_tests(metafunc):
    if (
        "ascend_case" not in metafunc.fixturenames
        or flaggems_vllm.vendor_name != "ascend"
    ):
        return

    from tests.test_megagate import load_gate_cases

    cases = load_gate_cases(
        metafunc.config.getoption("--shape_file"),
        quick=metafunc.config.getoption("--level") == "core",
    )
    matrix = [(case, "score") for case in cases]
    for case in cases:
        if case.profile == "v4-flash":
            matrix.extend((case, mode) for mode in ("hash", "vision", "vision-hash"))
    metafunc.parametrize(
        ("ascend_case", "route"),
        matrix,
        ids=[f"{case.id}-{mode}" for case, mode in matrix],
    )


@pytest.mark.megagate
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="requires Ascend")
@torch.inference_mode()
def test_megagate_latency(ascend_case, route):
    """Measure prepared MegaGate with kernel, eager, or ACL Graph timing."""
    from vllm_ascend.utils import enable_custom_op

    from flaggems_vllm.runtime.backend._ascend.ops.megagate import prepare_megagate
    from tests.test_megagate import (
        gate_baseline,
        gate_inputs,
        gate_kwargs,
        v4_route_inputs,
    )

    assert enable_custom_op(), "vLLM-Ascend custom operators could not be loaded"
    x, weight, bias = (
        t.npu() if t is not None else None for t in gate_inputs(ascend_case, 2026)
    )
    routing = {}
    if route != "score":
        routing = v4_route_inputs(ascend_case, route, x.device)
        if "hash" in route:
            bias = None
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        kwargs = dict(
            **gate_kwargs(ascend_case),
            **routing,
            output_dtypes=(ascend_case.logits_dtype, torch.int32),
        )
        handle = prepare_megagate(x, weight, bias, **kwargs)
        candidate = partial(
            flaggems_vllm.megagate, x, weight, bias, prepared=handle, **kwargs
        )
        native = partial(gate_baseline, ascend_case, x, weight, bias, **routing)

        benchmark = base.Benchmark("megagate", native)
        samples = {"native": [], "prepared": []}
        for index in range(3):
            pairs = (("native", native), ("prepared", candidate))
            for name, operation in pairs if index % 2 == 0 else reversed(pairs):
                samples[name].append(benchmark.get_latency(operation))
    latency_base = mean(samples["native"])
    latency = mean(samples["prepared"])
    metrics = consts.BenchmarkMetrics(
        # Include the route so the report parser keeps same-shape V4 cases distinct.
        shape_detail=(tuple(x.shape), tuple(weight.shape), ascend_case.topk, route),
        latency_base=latency_base,
        latency=latency,
        speedup=latency_base / latency,
    )
    report = asdict(
        consts.BenchmarkResult(
            op_name=benchmark.op_name,
            dtype=str(x.dtype),
            mode=Config.mode.value,
            level=Config.bench_level.value,
            result=[metrics],
        )
    )
    report["result"][0].update(
        case_id=f"{ascend_case.id}-{route}",
        route=route,
        logits_dtype=str(ascend_case.logits_dtype),
        samples_ms=samples,
    )
    update_result(benchmark.op_name, report, merge_by_dtype=True)


class PPUMegaGateBenchmark(base.Benchmark):
    DEFAULT_SHAPES = [("dsv4-flash", 1028)]

    def get_input_iter(self, dtype):
        for profile, tokens in self.shapes:
            args, kwargs = generate_gate_inputs(GATE_PROFILES[profile], tokens, "cuda")
            yield (*args, kwargs)


@pytest.mark.megagate
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="requires T-Head PPU")
def test_megagate_perf():
    PPUMegaGateBenchmark(
        op_name="megagate_thead",
        torch_op=torch_megagate,
        gems_op=flaggems_vllm.megagate,
        dtypes=[torch.bfloat16],
    ).run()
