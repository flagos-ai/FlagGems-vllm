# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Frozen grouped-MoE workloads; baseline is the installed vLLM Python entry."""

import importlib.metadata
import json
import os
from functools import lru_cache
from itertools import product
from pathlib import Path

import torch

OP_NAME = "moe_permute"
DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.uint8,
]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None
SOURCE_VLLM_VERSION = "0.32.0"
# name, tokens, hidden, experts, topk, EP size, distribution, scale width
CASES = [
    ("decode1", 1, 2048, 64, 2, 1, "uniform", 0),
    ("decode33", 33, 7168, 256, 8, 1, "uniform", 0),
    ("decode128_ep", 128, 2048, 64, 6, 4, "uniform", 16),
    ("prefill1024", 1024, 2048, 64, 2, 1, "uniform", 0),
    ("prefill5000", 5000, 7168, 256, 8, 1, "uniform", 0),
    ("prefill1024_ep", 1024, 2048, 64, 6, 4, "uniform", 16),
    ("skewed", 1024, 2048, 64, 2, 1, "skewed", 0),
    ("hierarchical", 8192, 128, 256, 8, 4, "uniform", 4),
]

# vLLM v0.32.0 tests/kernels/moe/test_moe_permute_unpermute.py.
VLLM_TOKENS = [1, 33, 1024, 5000]
VLLM_HIDDEN = [2048, 7168]
VLLM_EXPERTS = [16, 64, 256]
VLLM_TOPK = [2, 6, 8]
VLLM_EP = [1, 4, 16]
VLLM_TEST_SHAPES = list(
    product(VLLM_TOKENS, VLLM_HIDDEN, VLLM_EXPERTS, VLLM_TOPK, VLLM_EP)
)
# Benchmark-only pruning requested from logs/nvidia_four_ops.log (<0.9).
# Keep the upstream correctness matrix above complete. Tuples are T/H/E/K/EP.
VLLM_BENCHMARK_EXCLUDED_SHAPES = {
    False: {
        (1024, 7168, 256, 8, 16),
        (5000, 2048, 16, 6, 4),
        (5000, 2048, 16, 6, 16),
        (5000, 2048, 16, 8, 16),
        (5000, 2048, 64, 6, 4),
        (5000, 2048, 64, 6, 16),
        (5000, 2048, 64, 8, 16),
        (5000, 2048, 256, 6, 16),
        (5000, 7168, 16, 2, 4),
        (5000, 7168, 16, 6, 16),
        (5000, 7168, 64, 2, 4),
        (5000, 7168, 64, 6, 16),
    },
    True: {
        (5000, 2048, 16, 2, 4),
        (5000, 2048, 16, 2, 16),
        (5000, 2048, 64, 2, 4),
        (5000, 7168, 16, 2, 16),
        (5000, 7168, 64, 2, 16),
        (5000, 7168, 256, 2, 16),
    },
}

# Cases removed on every backend from the 2026-11-28 NVIDIA run (<0.9).
# Full keys distinguish suite, input dtype and allocate/scratch mode.
VLLM_EXCLUDED_CASE_KEYS = {
    "vllm032-auto-t1536-h4096-e8-k2-ep1-inputbfloat16-scratch0",
    "vllm032-auto-t2048-h4096-e8-k2-ep1-inputbfloat16-scratch0",
    "vllm032-fp8_w8a8-t1536-h4096-e8-k2-ep1-inputbfloat16-scratch0",
    "vllm032-fp8_w8a8-t1536-h4096-e8-k2-ep1-inputbfloat16-scratch1",
    "vllm032-fp8_w8a8-t2048-h4096-e8-k2-ep1-inputbfloat16-scratch0",
    "vllm032-fp8_w8a8-t2048-h4096-e8-k2-ep1-inputbfloat16-scratch1",
    "vllm032-fp8_w8a8-t8-h4096-e8-k2-ep1-inputbfloat16-scratch0",
    "vllm032-int8_w8a16-t1536-h4096-e8-k2-ep1-inputbfloat16-scratch0",
    "vllm032-int8_w8a16-t2048-h4096-e8-k2-ep1-inputbfloat16-scratch0",
    "vllm032-int8_w8a16-t2048-h4096-e8-k2-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t1024-h7168-e16-k6-ep16-inputbfloat16-scratch0",
    "vllm032-test_matrix-t1024-h7168-e16-k8-ep16-inputbfloat16-scratch0",
    "vllm032-test_matrix-t1024-h7168-e16-k8-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t1024-h7168-e64-k6-ep16-inputbfloat16-scratch0",
    "vllm032-test_matrix-t1024-h7168-e64-k8-ep16-inputbfloat16-scratch0",
    "vllm032-test_matrix-t1024-h7168-e64-k8-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e16-k2-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e16-k6-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e16-k6-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e16-k6-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e16-k6-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e16-k8-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e16-k8-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e16-k8-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e16-k8-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e16-k8-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e256-k2-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e256-k2-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e256-k2-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e256-k2-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e256-k6-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e256-k6-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e256-k6-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e256-k6-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e256-k8-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e256-k8-ep16-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e256-k8-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e64-k2-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e64-k6-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e64-k6-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e64-k6-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e64-k6-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e64-k8-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e64-k8-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e64-k8-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h2048-e64-k8-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h2048-e64-k8-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e16-k2-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e16-k2-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e16-k2-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e16-k6-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e16-k6-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e16-k6-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e16-k8-ep16-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e16-k8-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e256-k2-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e256-k2-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e256-k2-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e256-k6-ep16-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e256-k6-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e256-k6-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e256-k8-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e64-k2-ep1-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e64-k2-ep1-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e64-k2-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e64-k6-ep16-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e64-k6-ep4-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e64-k6-ep4-inputbfloat16-scratch1",
    "vllm032-test_matrix-t5000-h7168-e64-k8-ep16-inputbfloat16-scratch0",
    "vllm032-test_matrix-t5000-h7168-e64-k8-ep4-inputbfloat16-scratch0",
}


def is_excluded_vllm_case(suite, shape, reuse, input_dtype="bfloat16"):
    """Apply the same exact-case exclusions to correctness and performance."""
    t, h, e, k, ep = shape
    key = (
        f"vllm032-{suite}-t{t}-h{h}-e{e}-k{k}-ep{ep}"
        f"-input{input_dtype}-scratch{int(reuse)}"
    )
    return key in VLLM_EXCLUDED_CASE_KEYS


# vLLM v0.32.0 benchmarks/kernels/benchmark_moe_permute_unpermute.py.
VLLM_BATCH_SIZES = [
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    256,
    512,
    1024,
    1536,
    2048,
    3072,
    4096,
]


def model_config(path=None):
    """Offline default Mixtral config, or any local config accepted upstream.

    Only config.json is read; weights, transformers, Ray and downloads are not
    needed. Model-dependent shapes are not a finite upstream test matrix.
    """
    path = path or os.environ.get("FLAGGEMS_MOE_MODEL_CONFIG")
    if path is None:
        return dict(
            name="Mixtral-8x7B", hidden=4096, experts=8, topk=2, dtype=torch.bfloat16
        )
    path = Path(path)
    if path.is_dir():
        path = path / "config.json"
    cfg = json.loads(path.read_text())
    arch = cfg["architectures"][0]
    if arch == "DbrxForCausalLM":
        experts, topk = (cfg["ffn_config"][n] for n in ("moe_num_experts", "moe_top_k"))
    elif arch in (
        "DeepseekV3ForCausalLM",
        "DeepseekV2ForCausalLM",
        "Glm4MoeForCausalLM",
        "Glm4MoeLiteForCausalLM",
    ):
        experts, topk = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    elif arch in ("JambaForCausalLM", "Qwen2MoeForCausalLM", "Qwen3MoeForCausalLM"):
        experts, topk = cfg["num_experts"], cfg["num_experts_per_tok"]
    else:
        cfg = cfg.get("text_config", cfg)
        experts, topk = cfg["num_local_experts"], cfg["num_experts_per_tok"]
    return dict(
        name=path.parent.name,
        hidden=cfg["hidden_size"],
        experts=experts,
        topk=topk,
        dtype=getattr(torch, cfg.get("dtype", cfg.get("torch_dtype", "bfloat16"))),
    )


def _uses_portable_inputs(device):
    if torch.device(device).type in ("musa", "npu"):
        return True
    # These backends expose torch.cuda and use the portable routing fixture.
    if torch.device(device).type == "cuda":
        from flaggems_vllm import runtime

        return runtime.device.vendor_name in ("thead", "metax", "hygon")
    return False


def build_vllm_inputs(
    tokens,
    hidden,
    experts,
    topk,
    ep=1,
    dtype=torch.bfloat16,
    device="cuda",
    ep_rank=None,
    gating_dtype=None,
    fp8=False,
):
    """Shared workload construction, always outside the timed permutation.

    NVIDIA retains the native fused_topk/quantization input path. MUSA/PPU/MetaX
    construct the same shape/dtype/routing profile on CPU without NVIDIA vLLM.
    Seeds make each backend repeatable, not bit-identical across RNG backends.
    """
    if _uses_portable_inputs(device):
        return _build_portable_vllm_inputs(
            tokens,
            hidden,
            experts,
            topk,
            ep,
            dtype,
            device,
            ep_rank,
            gating_dtype,
            fp8,
        )
    from vllm.model_executor.layers.fused_moe import fused_topk
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
    )

    generator = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(tokens, hidden, device=device, generator=generator).to(dtype)
    if fp8:
        from vllm.model_executor.layers.fused_moe.utils import _fp8_quantize

        x, _ = _fp8_quantize(x, None, None)
    if gating_dtype is None:
        gating_dtype = (
            torch.float32
            if dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            else dtype
        )
    gating = torch.randn(tokens, experts, device=device, generator=generator).to(
        gating_dtype
    )
    weights, ids, _ = fused_topk(x, gating, topk, False)
    # Deterministic nonzero ranks supplement upstream's random rank selection.
    rank = (tokens + experts + topk) % ep if ep_rank is None else ep_rank
    local, mapping, _ = determine_expert_map(ep, rank, experts)
    if mapping is not None:
        mapping = mapping.to(device)
    return (
        dict(
            hidden_states=x,
            a1q_scale=None,
            topk_ids=ids,
            n_expert=experts,
            n_local_expert=local,
            expert_map=mapping,
        ),
        weights,
    )


def _build_portable_vllm_inputs(
    tokens,
    hidden,
    experts,
    topk,
    ep=1,
    dtype=torch.bfloat16,
    device="cpu",
    ep_rank=None,
    gating_dtype=None,
    fp8=False,
):
    """Portable input fixture only; never used as a permutation baseline."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(tokens, hidden, generator=generator).to(dtype)
    if gating_dtype is None:
        gating_dtype = (
            torch.float32
            if dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            else dtype
        )
    gating = torch.randn(tokens, experts, generator=generator).to(gating_dtype)
    weights, ids = torch.softmax(gating.float(), dim=-1).topk(topk, dim=-1)
    rank = (tokens + experts + topk) % ep if ep_rank is None else ep_rank
    local = experts // ep
    mapping = None
    if ep > 1:
        mapping = torch.full((experts,), -1, dtype=torch.int32)
        mapping[rank * local : (rank + 1) * local] = torch.arange(
            local, dtype=torch.int32
        )
        mapping = mapping.to(device)
    if fp8:
        maximum = x.float().abs().max().clamp(min=1e-12)
        scale = maximum / torch.finfo(torch.float8_e4m3fn).max
        x = (x.float() / scale).to(torch.float8_e4m3fn)
    return dict(
        hidden_states=x.to(device),
        a1q_scale=None,
        topk_ids=ids.to(device=device, dtype=torch.int32),
        n_expert=experts,
        n_local_expert=local,
        expert_map=mapping,
    ), weights.to(device)


@lru_cache(None)
def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
            moe_permute,
        )

        return moe_permute
    except (ImportError, AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = repr(exc)
        return None


def benchmark_bindings(suite="legacy", reuse=False, config_path=None):
    """Shared workload definitions for the benchmark and NVIDIA collector.

    Bindings contain only serializable metadata; input generation and scratch
    allocation happen in build_inputs, outside the measurement interval.
    """
    if suite == "legacy":
        return [dict(case=c, suite=suite, scratch=reuse) for c in CASES]
    if suite == "test_matrix":
        shapes = [
            shape
            for shape in VLLM_TEST_SHAPES
            if shape not in VLLM_BENCHMARK_EXCLUDED_SHAPES[reuse]
        ]
        model = None
        input_dtype = dtype = "bfloat16"
    elif suite in ("auto", "fp8_w8a8", "int8_w8a16"):
        model = model_config(config_path)
        input_dtype = str(model["dtype"]).split(".")[-1]
        dtype = "float8_e4m3fn" if suite == "fp8_w8a8" else input_dtype
        shapes = [
            (t, model["hidden"], model["experts"], model["topk"], 1)
            for t in VLLM_BATCH_SIZES
        ]
    else:
        raise ValueError(f"unknown moe_permute suite: {suite}")
    return [
        dict(
            case=(
                f"vllm032-{suite}-t{t}-h{h}-e{e}-k{k}-ep{ep}",
                t,
                h,
                e,
                k,
                ep,
                "fused_topk",
                0,
            ),
            suite=suite,
            scratch=reuse,
            dtype=dtype,
            input_dtype=input_dtype,
            model=model["name"] if model else None,
        )
        for t, h, e, k, ep in shapes
        if not is_excluded_vllm_case(suite, (t, h, e, k, ep), reuse, input_dtype)
    ]


def grid(config_path=None):
    """Default comprehensive coverage: 90 + 354 + 98 = 542 dtype rows.

    A custom model can be supplied by the collector's --moe-model-config option
    (inherited by NCU/worker processes through FLAGGEMS_MOE_MODEL_CONFIG).
    """
    return [
        binding
        for suite in ("legacy", "test_matrix", "auto", "fp8_w8a8", "int8_w8a16")
        for reuse in (False, True)
        for binding in benchmark_bindings(suite, reuse, config_path)
    ]


def dtypes_for(binding):
    if binding["case"][0] == "prefill1024_ep":
        return [torch.float16, torch.bfloat16, torch.float32]
    return [getattr(torch, binding["dtype"])] if "dtype" in binding else DTYPES


def key_shape(binding):
    key = binding["case"][0]
    if "input_dtype" in binding:
        key += f"-input{binding['input_dtype']}"
    return f"{key}-scratch{int(binding.get('scratch', False))}"


def config(binding, dtype):
    """Describe the native implementation used by the NVIDIA collector."""
    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm_version = SOURCE_VLLM_VERSION
    return reference_config(binding, dtype, vllm_version)


def reference_config(binding, dtype, vllm_version=SOURCE_VLLM_VERSION):
    """Describe a frozen workload independently of target-side packages."""
    name, t, h, e, k, ep, dist, s = binding["case"]
    suite = binding.get("suite", "legacy")

    def tensor(shape, dt):
        stride, acc = [], 1
        for dim in reversed(shape):
            stride.insert(0, acc)
            acc *= dim
        return {"shape": shape, "stride": stride, "dtype": str(dt)}

    cfg = {
        "inputs": {
            "hidden_states": tensor([t, h], dtype),
            "topk_ids": tensor(
                [t, k], torch.int64 if suite == "legacy" else torch.int32
            ),
            "a1q_scale": tensor([t, s], torch.float32) if s else None,
            "expert_map": tensor([e], torch.int32) if ep > 1 else None,
        },
        "outputs": {
            "hidden_states": tensor([t * k, h], dtype),
            "offsets": tensor([e // ep + 1], torch.int64),
            "inverse": tensor([t * k], torch.int32),
            "forward": tensor([t * k], torch.int32),
        },
        "baseline_key": key_shape(binding),
        "vllm_version": vllm_version,
        "dims": {
            "T": t,
            "H": h,
            "E": e,
            "K": k,
            "EP": ep,
            "distribution": dist,
            "scale_width": s,
        },
        "dtype": str(dtype),
        "layout": "contiguous",
        "scratch": binding.get("scratch", False),
        "seed": 1234 if suite == "legacy" else 0,
        "api": "vllm.model_executor.layers.fused_moe.moe_permute_unpermute.moe_permute",
    }
    if suite != "legacy":
        cfg.update(
            suite=f"vllm032-{suite}",
            model=binding["model"],
            input_dtype=f"torch.{binding['input_dtype']}",
            ep_rank=(t + e + k) % ep,
        )
    return cfg


def _build_legacy_inputs(binding, dtype, device):
    _, t, h, e, k, ep, dist, s = binding["case"]
    if torch.device(device).type == "npu" and dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        # 910B can move FP8 payloads, but its random float-to-FP8 cast is unavailable.
        args, data = _build_legacy_inputs(binding, dtype, "cpu")
        return args, {
            name: value.to(device) if isinstance(value, torch.Tensor) else value
            for name, value in data.items()
        }
    generator = torch.Generator(device=device).manual_seed(1234)
    x = torch.randn(t, h, device=device, generator=generator).to(dtype)
    ids = torch.randint(
        0,
        e if dist == "uniform" else 2,
        (t, k),
        device=device,
        generator=generator,
        dtype=torch.int64,
    )
    mapping = None
    if ep > 1:
        mapping = torch.full((e,), -1, device=device, dtype=torch.int32)
        # Exercise nontrivial global/local ordering.
        mapping[::ep] = torch.arange(e // ep, device=device, dtype=torch.int32).flip(0)
    scale = torch.rand(t, s, device=device, generator=generator) if s else None
    return (), dict(
        hidden_states=x,
        a1q_scale=scale,
        topk_ids=ids,
        n_expert=e,
        n_local_expert=e // ep,
        expert_map=mapping,
    )


def build_inputs(binding, dtype, device):
    suite = binding.get("suite", "legacy")
    if suite == "legacy":
        args, data = _build_legacy_inputs(binding, dtype, device)
    else:
        if dtype not in dtypes_for(binding):
            raise ValueError(f"dtype {dtype} is not in this workload's profile")
        _, t, h, e, k, ep, _, _ = binding["case"]
        data, _ = build_vllm_inputs(
            t,
            h,
            e,
            k,
            ep,
            dtype=getattr(torch, binding["input_dtype"]),
            device=device,
            gating_dtype=torch.bfloat16 if suite == "test_matrix" else torch.float32,
            fp8=suite == "fp8_w8a8",
        )
        args = ()
    if binding.get("scratch", False):
        if _uses_portable_inputs(device):
            from flaggems_vllm import MoEPermuteScratch
        else:
            from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
                MoEPermuteScratch,
            )

        data["scratch"] = MoEPermuteScratch(
            data["n_expert"], data["n_local_expert"], data["hidden_states"].device
        )
    return args, data
