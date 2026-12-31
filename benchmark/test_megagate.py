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

"""MegaGate benchmarks across Hopper, Enflame, Ascend, Moore Threads, Hygon, MetaX, and T-Head."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from importlib.util import find_spec
from statistics import mean, median

import pytest
import torch

import flaggems_vllm
from baseline.megagate import GATE_PROFILES, generate_gate_inputs, torch_megagate
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.capabilities import (
    is_megagate_available,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megagate.registry import (
    PROFILES as _REGISTERED_PROFILES,
)
from tests.test_megagate import (
    HYGON_CASES,
    HYGON_MEGAGATE_AVAILABLE,
    capture_hygon_graph,
    make_hygon_inputs,
    prepare_hygon_megagate,
)

from . import base, consts
from .conftest import Config, emit_record_logger, update_result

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
    comprehensive_shapes = COMPREHENSIVE_SHAPES
    DEFAULT_SHAPE_DESC = "H, E, K, T"

    def set_shapes(self, shape_file_path=None) -> None:
        # MegaGate only admits the exact model-derived token counts below. Do
        # not inherit the generic ``Benchmark`` YAML shapes through the MRO.
        del shape_file_path
        shapes = (
            self.comprehensive_shapes
            if Config.bench_level is consts.BenchLevel.COMPREHENSIVE
            else CORE_SHAPES
        )
        self.shapes = list(shapes)
        self.shape_desc = self.DEFAULT_SHAPE_DESC


def _megagate_tensors(shape, dtype, device):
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
    return x, gate_weight, correction_bias, profile


def _megagate_inputs(shape, dtype, device):
    x, gate_weight, correction_bias, profile = _megagate_tensors(shape, dtype, device)
    context = flaggems_vllm.create_megagate_context(profile=profile.name)
    try:
        # Compile once per shape, outside both timed calls.
        context.prepare(x, gate_weight, correction_bias)
        yield x, gate_weight, correction_bias, {"context": context}
    finally:
        context.close()


def _stable_descending_indices(values, topk):
    return torch.argsort(values, dim=1, descending=True, stable=True)[:, :topk]


def _megagate_reference(profile, x, gate_weight, correction_bias):
    """Torch reference for the three MegaGate routing modes."""
    if profile.routing == "sqrt_softplus_bias":
        logits = torch.mm(x.float(), gate_weight.float().T)
        raw = torch.nn.functional.softplus(logits).sqrt()
        indices = _stable_descending_indices(raw + correction_bias, profile.topk)
        weights = raw.gather(1, indices)
    elif profile.routing == "grouped_sigmoid_bias":
        logits = torch.mm(x, gate_weight.T).float()
        raw = logits.sigmoid()
        ranking = raw + correction_bias
        width = profile.experts // profile.expert_group_count
        grouped = ranking.view(x.shape[0], profile.expert_group_count, width)
        group_scores = (
            grouped.sort(dim=2, descending=True, stable=True).values[:, :, :2].sum(-1)
        )
        groups = _stable_descending_indices(group_scores, profile.topk_group)
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, groups, True)
        expert_mask = group_mask.unsqueeze(-1).expand(-1, -1, width).reshape_as(ranking)
        ranking = ranking.masked_fill(~expert_mask, float("-inf"))
        indices = _stable_descending_indices(ranking, profile.topk).to(torch.int32)
        weights = raw.gather(1, indices.long())
    elif profile.routing == "softmax":
        logits = torch.mm(x, gate_weight.T).float()
        indices = _stable_descending_indices(logits, profile.topk).to(torch.int32)
        weights = torch.softmax(logits.gather(1, indices.long()), dim=1)
    else:
        raise ValueError(f"Unsupported MegaGate routing: {profile.routing}")
    weights = weights / weights.sum(dim=1, keepdim=True)
    weights = weights * profile.routed_scaling_factor
    return weights.float(), indices


def _verify_enflame_core_shapes():
    """Numerical checks for every GCU routing mode on the core shapes."""
    for shape in CORE_SHAPES:
        x, gate_weight, correction_bias, profile = _megagate_tensors(
            shape, torch.bfloat16, flaggems_vllm.device
        )
        context = flaggems_vllm.create_megagate_context(profile=profile.name)
        try:
            context.prepare(x, gate_weight, correction_bias)
            weights, indices = flaggems_vllm.megagate(
                x, gate_weight, correction_bias, context=context
            )
            flaggems_vllm.runtime.torch_device_fn.synchronize()
        finally:
            context.close()
        expected_weights, expected_indices = _megagate_reference(
            profile, x, gate_weight, correction_bias
        )
        expected_dtype = (
            torch.int64 if profile.routing == "sqrt_softplus_bias" else torch.int32
        )
        assert weights.dtype == torch.float32
        assert indices.dtype == expected_dtype
        assert tuple(weights.shape) == tuple(expected_weights.shape)
        torch.testing.assert_close(
            indices.cpu().long(),
            expected_indices.cpu().long(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            weights.cpu(),
            expected_weights.cpu(),
            rtol=2e-4,
            atol=2e-5,
        )


@pytest.mark.megagate
@pytest.mark.skipif(
    not _has_hopper_megagate()
    and flaggems_vllm.vendor_name not in ("enflame", "metax"),
    reason="Requires Hopper TLE, Enflame or MetaX",
)
def test_megagate(tmp_path) -> None:
    if flaggems_vllm.vendor_name == "metax":
        if not torch.cuda.is_available():
            pytest.skip("Requires MetaX GPU")
        return _benchmark_metax(tmp_path)
    if flaggems_vllm.vendor_name == "enflame":
        if Config.mode is not consts.BenchMode.KERNEL:
            raise ValueError("MegaGate benchmark requires --mode kernel")
        # Validate each GCU routing mode on the core benchmark shapes before
        # timing; no vLLM routing baseline exists for latency comparison.
        _verify_enflame_core_shapes()
        MegaGateBenchmark(
            op_name="megagate",
            input_fn=_megagate_inputs,
            torch_op=None,
            gems_op=flaggems_vllm.megagate,
            dtypes=[torch.bfloat16],
        ).run()
        return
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


@contextmanager
def _hygon_vllm_baseline(monkeypatch, rendezvous):
    # Keep the native Router isolated while allowing the HCU platform and runtime.
    has_adapter = find_spec("hcu_adapter") is not None
    monkeypatch.setenv("VLLM_PLUGINS", "hcu_adapter" if has_adapter else "")
    vllm = pytest.importorskip("vllm")
    if has_adapter:
        from vllm.plugins import load_general_plugins

        # VllmConfig checks mHC registration before the Router is constructed.
        load_general_plugins()
    else:
        import vllm.platforms as platforms
        from vllm.platforms.rocm import RocmPlatform

        # Older DTK builds can lack amdsmi-based ROCm detection.
        if not platforms.current_platform.is_rocm():
            monkeypatch.setattr(platforms, "current_platform", RocmPlatform())

    router_factory = pytest.importorskip(
        "vllm.model_executor.layers.fused_moe.router.router_factory"
    )
    create_fused_moe_router = router_factory.create_fused_moe_router

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import ReplicatedLinear

    reported = set()

    def build(profile, x, weight, bias):
        layer_kwargs = {}
        if profile.routing == "softmax":
            layer_cls = ReplicatedLinear
        else:
            layer_cls = GateLinear
            layer_kwargs["out_dtype"] = (
                torch.float32 if profile.routing == "sqrtsoftplus" else None
            )
        layer = layer_cls(
            profile.hidden,
            profile.experts,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix=f"benchmark.megagate.{profile.name}",
            **layer_kwargs,
        ).to(x.device)
        layer.eval()
        layer.weight.copy_(weight)

        grouped = profile.routing == "grouped_sigmoid"
        indices_dtype = (
            torch.int64 if profile.routing == "sqrtsoftplus" else torch.int32
        )
        router = create_fused_moe_router(
            top_k=profile.topk,
            global_num_experts=profile.experts,
            use_grouped_topk=grouped,
            num_expert_group=8 if grouped else None,
            topk_group=4 if grouped else None,
            scoring_func="sigmoid" if grouped else profile.routing,
            routed_scaling_factor=profile.scale,
            e_score_correction_bias=bias,
        )
        if profile.name not in reported:
            print(
                f"vllm={vllm.__version__} profile={profile.name} "
                f"gate={type(layer).__name__} router={type(router).__name__} "
                f"aiter_fmoe={bool(rocm_aiter_ops.is_fused_moe_enabled())}",
                flush=True,
            )
            reported.add(profile.name)

        def run():
            logits, _ = layer(x)
            return router.select_experts(x, logits, topk_indices_dtype=indices_dtype)

        return run

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=rendezvous.as_uri(),
            local_rank=0,
            backend="gloo",
        )
        try:
            initialize_model_parallel(1, 1)
            yield build
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _timed_graph(graph, calls):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / calls


class _HygonGraphBenchmark:
    """Keep each pair of graphs, their inputs and their contexts alive together."""

    def __init__(self, build_baseline, calls=40):
        self.build_baseline = build_baseline
        self.calls = calls

    def run(self, profile, tokens):
        inputs = make_hygon_inputs(profile, tokens)
        runners = (
            self.build_baseline(profile, *inputs),
            prepare_hygon_megagate(profile, *inputs),
        )
        captures = [capture_hygon_graph(fn, self.calls) for fn in runners]
        samples = [[], []]
        for round_id in range(5):
            order = (0, 1, 1, 0) if round_id % 2 == 0 else (1, 0, 0, 1)
            for index in order:
                graph, _ = captures[index]
                samples[index].append(_timed_graph(graph, self.calls))
        native, fused = (median(values) for values in samples)
        return consts.BenchmarkMetrics(
            shape_detail=(tokens, profile.hidden, profile.experts, profile.topk),
            latency_base=native,
            latency=fused,
            speedup=native / fused,
        )


@pytest.mark.megagate
@pytest.mark.skipif(not HYGON_MEGAGATE_AVAILABLE, reason="Requires Hygon gfx936")
@torch.inference_mode()
def test_megagate_hygon(monkeypatch, tmp_path):
    with _hygon_vllm_baseline(monkeypatch, tmp_path / "rendezvous") as build_baseline:
        benchmark = _HygonGraphBenchmark(build_baseline)
        metrics = [benchmark.run(profile, tokens) for profile, tokens in HYGON_CASES]

    result = consts.BenchmarkResult(
        level="comprehensive",
        op_name="megagate",
        dtype=str(torch.bfloat16),
        mode="cudagraph",
        result=metrics,
    )
    print(result)
    print(
        f"Mean speedup over {len(metrics)} cases: {mean(m.speedup for m in metrics):.4f}x"
    )
    update_result("megagate", asdict(result))
    emit_record_logger(result.to_json())


@contextmanager
def _metax_native_baseline(rendezvous):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        fused_topk_bias,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm_metax.models.deepseek_v4.metax.gate_linear import MacaGateLinear
    from vllm_metax.patch.enhancement.performance.grouped_topk_router import (
        maca_grouped_topk,
    )

    def build(profile, x, weight, bias, spec):
        fp32 = spec.logit_dtype == torch.float32
        grouped = spec.groups > 1
        gate_cls = (
            MacaGateLinear if fp32 else GateLinear if grouped else ReplicatedLinear
        )
        gate_options = (
            {"out_dtype": torch.float32 if fp32 else None} if fp32 or grouped else {}
        )
        layer = (
            gate_cls(
                profile.hidden,
                profile.experts,
                bias=False,
                params_dtype=torch.bfloat16,
                prefix=f"benchmark.megagate.{profile.name}",
                **gate_options,
            )
            .to(x.device)
            .eval()
        )
        layer.weight.copy_(weight)

        def run():
            raw = layer(x)
            logits = raw[0] if isinstance(raw, tuple) else raw
            options = dict(
                hidden_states=x,
                gating_output=logits,
                topk=spec.top_k,
                renormalize=spec.renormalize,
                scoring_func=spec.scoring,
            )
            if grouped:
                return maca_grouped_topk(
                    **options,
                    num_expert_group=spec.groups,
                    topk_group=spec.top_groups,
                    routed_scaling_factor=spec.scale,
                    e_score_correction_bias=bias,
                )
            if fp32:
                return fused_topk_bias(
                    **options,
                    e_score_correction_bias=bias,
                    routed_scaling_factor=spec.scale,
                    indices_type=spec.index_dtype,
                )
            weights, ids, _ = fused_topk(**options, indices_type=spec.index_dtype)
            return weights, ids

        print(
            f"{profile.name}: {type(layer).__name__} + "
            f"{maca_grouped_topk.__name__ if grouped else fused_topk_bias.__name__ if fp32 else fused_topk.__name__}",
            flush=True,
        )
        return run

    # World size one initializes vLLM's layer metadata. No GPU payload is exchanged.
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo",
            distributed_init_method=rendezvous.as_uri(),
        )
        try:
            initialize_model_parallel(1, 1, backend="gloo")
            yield build
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


class _MetaXMegaGateBenchmark(MegaGateBenchmark):
    comprehensive_shapes = tuple(
        (p.hidden, p.experts, p.topk, tokens)
        for p in _REGISTERED_PROFILES.values()
        for tokens in p.supported_tokens
    )

    def record_shapes(self, x, weight, bias, *, spec, context, baseline):
        del bias, context, baseline
        return x.shape[1], weight.shape[0], spec.top_k, x.shape[0]


def _metax_candidate(x, weight, bias, *, spec, context, baseline):
    del baseline
    return flaggems_vllm.megagate(x, weight, bias, spec=spec, context=context)


def _metax_baseline(x, weight, bias, *, spec, context, baseline):
    del x, weight, bias, spec, context
    return baseline()


def _metax_inputs(shape, dtype, device, *, build_baseline):
    from tests.test_megagate import metax_case, metax_spec, prepare_metax_megagate

    if dtype != torch.bfloat16:
        raise ValueError("MetaX MegaGate requires BF16 activations and gate weights")
    x, weight, bias, profile = _megagate_tensors(shape, dtype, device)
    spec = metax_spec(metax_case(profile, x.shape[0]))
    run = prepare_metax_megagate(x, weight, bias, spec)
    # Compile and prepare native launch metadata before the timer is called.
    run()
    torch.cuda.synchronize()
    native = build_baseline(profile, x, weight, bias, spec)
    yield x, weight, bias, {
        "spec": spec,
        "context": run.keywords["context"],
        "baseline": native,
    }


@torch.inference_mode()
def _benchmark_metax(tmp_path):
    if Config.mode not in (consts.BenchMode.OPERATOR, consts.BenchMode.CUDAGRAPH):
        pytest.skip("MetaX MegaGate requires --mode operator or --mode cudagraph")
    with _metax_native_baseline(tmp_path / "rendezvous") as build_baseline:
        benchmark = _MetaXMegaGateBenchmark(
            op_name="megagate",
            input_fn=partial(_metax_inputs, build_baseline=build_baseline),
            torch_op=_metax_baseline,
            gems_op=_metax_candidate,
            dtypes=[torch.bfloat16],
        )
        benchmark.run()


def pytest_generate_tests(metafunc):
    if "mthreads_case" in metafunc.fixturenames:
        if flaggems_vllm.vendor_name != "mthreads":
            return

        # MP31 covers the full registered matrix at both benchmark levels.
        metafunc.parametrize(
            "mthreads_case",
            [
                pytest.param((name, tokens), id=f"{name}-{tokens}")
                for name, profile in _REGISTERED_PROFILES.items()
                for tokens in profile.supported_tokens
            ],
        )
        return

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
    _record_latency(
        x,
        weight,
        ascend_case.topk,
        route,
        latency_base,
        latency,
        case_id=f"{ascend_case.id}-{route}",
        route=route,
        logits_dtype=str(ascend_case.logits_dtype),
        samples_ms=samples,
    )


def _record_latency(x, weight, topk, routing_key, baseline_ms, latency_ms, **metadata):
    # Distinguish routes with identical projection shapes in the platform report.
    metrics = consts.BenchmarkMetrics(
        shape_detail=(tuple(x.shape), tuple(weight.shape), topk, routing_key),
        latency_base=baseline_ms,
        latency=latency_ms,
        speedup=baseline_ms / latency_ms,
    )
    report = consts.BenchmarkResult(
        op_name="megagate",
        dtype=str(x.dtype),
        mode=Config.mode.value,
        level=Config.bench_level.value,
        result=[metrics],
    )
    data = asdict(report)
    data["result"][0].update(metadata)
    update_result(report.op_name, data, merge_by_dtype=True)
    return metrics.speedup


@pytest.fixture(scope="module")
def mthreads_gate_linear(tmp_path_factory):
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


@pytest.mark.megagate
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "mthreads"
    or not torch_device_fn.is_available()
    or torch_device_fn.get_device_capability() != (3, 1),
    reason="requires MUSA MP31",
)
@torch.inference_mode()
def test_megagate_mthreads(mthreads_case, mthreads_gate_linear):
    """Compare vLLM-MUSA GateLinear and routing with one prepared MegaGate call."""
    profile, tokens = mthreads_case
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
        gate = mthreads_gate_linear(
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

    def baseline(x):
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

    # Fixed replay captures one call per graph on MUSA.
    benchmark = base.Benchmark("megagate", baseline, fixed_graph_replay=True)
    baseline_ms = benchmark.get_latency(baseline, x)
    candidate_ms = benchmark.get_latency(
        flaggems_vllm.megagate, x, weight, bias, context=context
    )
    speedup = _record_latency(x, weight, spec.topk, profile, baseline_ms, candidate_ms)
    print(
        json.dumps(
            {
                "profile": profile,
                "tokens": tokens,
                "seed": seed,
                "mode": {
                    consts.BenchMode.KERNEL: "eager",
                    consts.BenchMode.CUDAGRAPH: "graph",
                }.get(Config.mode, Config.mode.value),
                "projection_logits_dtype": str(logits_dtype),
                "baseline_us": baseline_ms * 1000,
                "candidate_us": candidate_ms * 1000,
                "speedup": speedup,
            }
        ),
        flush=True,
    )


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
