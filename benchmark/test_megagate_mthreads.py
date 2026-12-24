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


"""Compare MegaGate with vLLM GateLinear and the model's MUSA router.

Use --mode cudagraph for one operator per MUSA graph replay. Both modes time
the same 50 trace shapes with identical weights and inputs. Both paths round
projection logits to BF16 before routing. For DeepSeek V4 Flash this follows
vLLM-MUSA's biased, non-hash FusedMoE path, where the sqrt-softplus router
widens the BF16 logits to FP32 internally.
"""

import json
import os
import statistics
from dataclasses import asdict

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops.megagate import PROFILES

from . import conftest, consts

pytestmark = [
    pytest.mark.megagate,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "mthreads"
        or not torch_device_fn.is_available()
        or torch_device_fn.get_device_capability() != (3, 1),
        reason="requires MUSA MP31",
    ),
]


@pytest.fixture(scope="module")
def gate_linear(tmp_path_factory):
    gate = pytest.importorskip(
        "vllm.model_executor.layers.fused_moe.router.gate_linear"
    )
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )

    if model_parallel_is_initialized():
        yield gate.GateLinear
        return

    # Even a replicated GateLinear reads the tensor-parallel rank at construction.
    if torch.distributed.is_initialized():
        pytest.skip("GateLinear requires a vLLM model-parallel group")
    store = tmp_path_factory.mktemp("megagate") / "store"
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=torch_device_fn.current_device(),
            distributed_init_method=store.as_uri(),
            backend="gloo",
        )
        try:
            initialize_model_parallel(backend="gloo")
            yield gate.GateLinear
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _event_sample(fn):
    start = torch_device_fn.Event(enable_timing=True)
    end = torch_device_fn.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 10  # ms per 100 calls -> us per call


def _measure(arms):
    samples = ([], [])
    for order in ((0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0)):
        for arm in order:
            samples[arm].append(_event_sample(arms[arm]))
    return tuple(map(statistics.median, samples))


def _measure_graphs(arms):
    stream = torch_device_fn.Stream()
    stream.wait_stream(torch_device_fn.current_stream())
    graphs = []
    outputs = []
    with torch_device_fn.stream(stream):
        for arm in arms:
            for _ in range(5):
                expected = arm()
            stream.synchronize()
            graph = torch_device_fn.MUSAGraph()
            with torch_device_fn.graph(graph, stream=stream):
                outputs.append(arm())
            graph.replay()
            torch.testing.assert_close(outputs[-1], expected, rtol=0, atol=0)
            graphs.append(graph)
        for _ in range(25):
            for graph in graphs:
                graph.replay()
        return _measure([graph.replay for graph in graphs])


_CASES = [
    (name, tokens)
    for name, profile in PROFILES.items()
    for tokens in profile.supported_tokens
]


@pytest.mark.parametrize(("profile", "tokens"), _CASES)
@torch.inference_mode()
def test_megagate_mthreads(profile, tokens, gate_linear):
    grouped = profile == "dsv32"
    softplus = profile == "dsv4_flash"
    if grouped:
        grouped_router = pytest.importorskip(
            "vllm_musa.model_executor.layers.fused_moe.router.grouped_topk_router"
        )
    elif softplus:
        softplus_router = pytest.importorskip(
            "vllm_musa.jit_kernel.csrc.sqrtsoftplus_topk"
        )
    else:
        softmax_router = pytest.importorskip("vllm_musa.jit_kernel.csrc.topk")
    context = flaggems_vllm.create_megagate_context(profile=profile)
    spec = context.profile_spec
    seed = int(os.environ.get("MEGAGATE_BENCH_SEED", "2026"))
    generator = torch.Generator(device="musa").manual_seed(seed)
    x = torch.randn(
        (tokens, spec.hidden), device="musa", dtype=torch.bfloat16, generator=generator
    )
    weight = (
        torch.randn(
            (spec.experts, spec.hidden),
            device="musa",
            dtype=torch.bfloat16,
            generator=generator,
        )
        / spec.hidden**0.5
    )
    bias = (
        torch.randn(
            (spec.experts,), device="musa", dtype=torch.float32, generator=generator
        )
        * 0.1
        if spec.uses_correction_bias
        else None
    )
    with torch.device(x.device):
        gate = gate_linear(
            spec.hidden,
            spec.experts,
            bias=False,
            params_dtype=x.dtype,
            out_dtype=None,
            return_bias=False,
            prefix=f"{profile}.gate",
        )
    gate.weight.copy_(weight)
    weight = gate.weight
    context.prepare(x, weight, bias)
    # Time both paths with the addresses used after prepare.
    x = x.clone()
    # Check the real GateLinear output before timing, without adding a cast.
    logits_dtype = gate(x).dtype
    assert logits_dtype == torch.bfloat16, f"{profile} logits have dtype {logits_dtype}"

    def baseline():
        logits = gate(x)
        if softplus:
            return softplus_router.sqrtsoftplus_topk(
                logits, bias, spec.topk, True, spec.routed_scaling_factor
            )[:2]
        if grouped:
            # Match the MegaGate output scale at the routing boundary.
            return grouped_router.grouped_topk(
                x,
                logits,
                spec.topk,
                True,
                8,
                4,
                "sigmoid",
                spec.routed_scaling_factor,
                bias,
            )
        weights = torch.empty((tokens, spec.topk), device=x.device, dtype=torch.float32)
        ids = torch.empty((tokens, spec.topk), device=x.device, dtype=torch.int32)
        softmax_router.topk_softmax(weights, ids, logits, renormalize=True)
        return weights, ids

    def candidate():
        return flaggems_vllm.megagate(x, weight, bias, context=context)

    arms = (baseline, candidate)
    for _ in range(50):
        for arm in arms:
            arm()

    graph_mode = conftest.Config.mode == consts.BenchMode.CUDAGRAPH
    baseline_us, candidate_us = _measure_graphs(arms) if graph_mode else _measure(arms)
    # Benchmark reports use milliseconds. Keep the per-case stdout in microseconds.
    metrics = consts.BenchmarkMetrics(
        shape_detail=(tuple(x.shape), tuple(weight.shape), spec.topk, profile),
        latency_base=baseline_us / 1000,
        latency=candidate_us / 1000,
        speedup=baseline_us / candidate_us,
    )
    report = consts.BenchmarkResult(
        op_name="megagate",
        dtype=str(x.dtype),
        mode=conftest.Config.mode.value,
        level=conftest.Config.bench_level.value,
        result=[metrics],
    )
    conftest.update_result(report.op_name, asdict(report), merge_by_dtype=True)
    print(
        json.dumps(
            {
                "profile": profile,
                "tokens": tokens,
                "seed": seed,
                "mode": "graph" if graph_mode else "eager",
                "projection_logits_dtype": str(logits_dtype),
                "baseline_us": baseline_us,
                "candidate_us": candidate_us,
                "speedup": metrics.speedup,
            }
        ),
        flush=True,
    )
