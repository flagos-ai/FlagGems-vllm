# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Core unpermute workloads plus model-driven vLLM 0.32 benchmark inputs.

All routing/input construction is outside timing. grid() includes the active
core and model-driven no-Graph cases. The Graph benchmark uses the same
model inputs with a separate timing protocol.
"""

from functools import lru_cache

import torch

OP_NAME = "moe_unpermute"
DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.uint8,
]
IS_INPLACE = True
MUTATED_INPUTS = ("out",)
NATIVE_UNAVAILABLE_REASON = None
# Correctness shapes: tokens, hidden, topk, expert-parallel size.
CASES = [
    (1, 2048, 2, 1),
    (33, 7168, 8, 1),
    (128, 2048, 6, 4),
    (1024, 2048, 2, 1),
    (5000, 7168, 8, 1),
    (1024, 2048, 6, 4),
    (7, 4112, 3, 1),
    (1024, 4096, 1, 1),
]

CORE_PERF_DTYPES = {
    (33, 7168, 8, 1): (torch.bfloat16, torch.float32),
    (5000, 7168, 8, 1): (torch.float16, torch.bfloat16, torch.float32),
    (1024, 4096, 1, 1): (torch.float32,),
}


@lru_cache(None)
def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
            moe_unpermute,
        )

        return moe_unpermute
    except (ImportError, AttributeError, RuntimeError) as error:
        NATIVE_UNAVAILABLE_REASON = str(error)
        return None


NO_GRAPH_PROTOCOL = "no-graph-device-event-reset-outside-10warmup-50sample-mean"


def grid(config_path=None):
    """Shared performance bindings for benchmarking and native collection."""
    return [dict(shape=shape) for shape in CORE_PERF_DTYPES] + [
        binding
        for mode in UPSTREAM_MODES
        for binding in upstream_bindings(mode, config_path)
    ]


def _input_dtypes_for(binding):
    return [getattr(torch, binding["dtype"])] if "mode" in binding else DTYPES


def dtypes_for(binding):
    """Active performance dtypes shared by all backends and the collector."""
    if "mode" not in binding and tuple(binding["shape"]) in CASES:
        return CORE_PERF_DTYPES.get(tuple(binding["shape"]), ())
    return _input_dtypes_for(binding)


def key_shape(binding):
    n, h, k, ep = binding["shape"]
    if "mode" in binding:
        return (
            f"vllm032-{binding['mode']}-n{n}-h{h}-e{binding['experts']}-"
            f"k{k}-dtype{binding['dtype']}-no-graph"
        )
    return f"n{n}_h{h}_k{k}_ep{ep}"


def build_inputs(binding, dtype, device):
    # Input support also serves correctness tests, independently of the active
    # performance matrix selected by dtypes_for().
    if dtype not in _input_dtypes_for(binding):
        raise ValueError(f"dtype {dtype} is not part of this workload's profile")
    if "mode" in binding:
        return (), build_upstream_inputs(binding, device)
    n, h, k, ep = binding["shape"]
    generator = torch.Generator(device=device).manual_seed(0)
    ids = torch.randint(16, (n * k,), device=device, generator=generator)
    order = ids.argsort(stable=True)
    inverse = torch.empty(n * k, device=device, dtype=torch.int32)
    inverse[order] = torch.arange(n * k, device=device, dtype=torch.int32)
    offsets = None
    if ep > 1:
        counts = torch.bincount(ids, minlength=16)[: 16 // ep]
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return (), dict(
        out=torch.empty(n, h, device=device, dtype=dtype),
        permuted_hidden_states=(
            torch.randint(
                0, 32, (n * k, h), device=device, dtype=dtype, generator=generator
            )
            if dtype == torch.uint8
            else torch.randn(n * k, h, device=device, generator=generator).to(dtype)
        ),
        topk_weights=torch.rand(
            n, k, device=device, dtype=torch.float32, generator=generator
        ),
        inv_permuted_idx=inverse,
        expert_first_token_offset=offsets,
    )


def _cast_expert_output(permuted, dtype):
    # torch-npu on 910B lacks the FP8-to-model-dtype cast. This conversion
    # prepares the expert output before the unpermute Event interval.
    if permuted.device.type == "npu" and permuted.dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        return permuted.cpu().to(dtype).to(permuted.device)
    return permuted.to(dtype)


def build_portable_inputs(binding, dtype, device):
    """Benchmark fixtures for equivalent comparisons on accelerator backends.

    The frozen config describes the native reference workload. Construction is
    outside timing; backend RNGs are repeatable, not bit-identical. native()
    and build_inputs() retain the NVIDIA collector's original call paths.
    """
    if dtype not in _input_dtypes_for(binding):
        raise ValueError(f"dtype {dtype} is not part of this workload's profile")
    if "mode" not in binding:
        args, data = build_inputs(binding, dtype, "cpu")
        return args, {
            name: value.to(device) if isinstance(value, torch.Tensor) else value
            for name, value in data.items()
        }

    from baseline.moe_permute import build_vllm_inputs
    from flaggems_vllm import MoEPermuteScratch, moe_permute

    n, h, k, ep = binding["shape"]
    data, weights = build_vllm_inputs(
        n,
        h,
        binding["experts"],
        k,
        ep,
        dtype=dtype,
        device=device,
        gating_dtype=torch.float32,
        fp8=binding["mode"] == "fp8_w8a8",
    )
    scratch = MoEPermuteScratch(
        binding["experts"], data["n_local_expert"], data["hidden_states"].device
    )
    permuted, _, offsets, inverse, _ = moe_permute(**data, scratch=scratch)
    return (), dict(
        out=torch.empty(n, h, dtype=dtype, device=device),
        permuted_hidden_states=_cast_expert_output(permuted, dtype),
        topk_weights=weights,
        inv_permuted_idx=inverse,
        expert_first_token_offset=offsets,
    )


def reference(data):
    """Independent FP32 sequential reduction, with skipped routes excluded."""
    n, h = data["out"].shape
    k = data["topk_weights"].shape[1]
    result = torch.zeros(n, h, device=data["out"].device, dtype=torch.float32)
    inverse = data["inv_permuted_idx"].reshape(n, k).long()
    offsets = data["expert_first_token_offset"]
    valid_rows = n * k if offsets is None else offsets[-1]
    for j in range(k):
        rows = inverse[:, j]
        valid = (rows >= 0) & (rows < valid_rows)
        selected = valid.nonzero(as_tuple=True)[0]
        # Emulate the native FP32 fused multiply-add with a wide reference.
        result[selected] = (
            result[selected].double()
            + data["permuted_hidden_states"][rows[selected]].double()
            * data["topk_weights"][selected, j, None].double()
        ).float()
    dtype = data["out"].dtype
    if dtype == torch.float8_e4m3fn:
        result = result.clamp(-448, 448)
    elif dtype == torch.float8_e5m2:
        result = result.clamp(-57344, 57344)
    return result.to(dtype)


# Model-dependent inputs are shared by no-Graph acceptance and the separate
# upstream 10-call CUDA Graph comparison. Never match their timing records.
UPSTREAM_MODES = ("auto", "fp8_w8a8", "int8_w8a16")

_EXCLUDED_MODEL_BATCHES = {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024}


def upstream_bindings(mode, config_path=None):
    from baseline.moe_permute import VLLM_BATCH_SIZES, model_config

    if mode not in UPSTREAM_MODES:
        raise ValueError(f"unknown vLLM unpermute mode: {mode}")
    model = model_config(config_path)
    geometry = (model["hidden"], model["experts"], model["topk"], model["dtype"])
    excluded = (
        _EXCLUDED_MODEL_BATCHES if geometry == (4096, 8, 2, torch.bfloat16) else ()
    )
    return [
        dict(
            shape=(n, model["hidden"], model["topk"], 1),
            experts=model["experts"],
            model=model["name"],
            mode=mode,
            dtype=str(model["dtype"]).removeprefix("torch."),
        )
        for n in VLLM_BATCH_SIZES
        if n not in excluded
    ]


def config(binding, dtype):
    """Complete collector/benchmark input-output contract and matching key."""
    n, h, k, ep = binding["shape"]
    experts = binding.get("experts", 16)
    model_case = "mode" in binding

    def tensor(shape, dt):
        strides, step = [], 1
        for dimension in reversed(shape):
            strides.insert(0, step)
            step *= dimension
        return dict(shape=shape, stride=strides, dtype=str(dt))

    output = tensor([n, h], dtype)
    result = dict(
        baseline_key=key_shape(binding),
        suite="vllm032-unpermute" if model_case else "core-unpermute",
        inputs=dict(
            out=output,
            permuted_hidden_states=tensor([n * k, h], dtype),
            topk_weights=tensor([n, k], torch.float32),
            inv_permuted_idx=tensor([n * k], torch.int32),
            expert_first_token_offset=(
                tensor([experts // ep + 1], torch.int64)
                if model_case or ep > 1
                else None
            ),
        ),
        outputs=dict(out=output),
        mutated_inputs=["out"],
        dims=dict(N=n, H=h, K=k, E=experts, EP=ep),
        dtype=str(dtype),
        layout="contiguous",
        seed=0,
        api="vllm.model_executor.layers.fused_moe.moe_permute_unpermute.moe_unpermute",
        vllm_version="0.32.0",
        timing=dict(
            protocol=NO_GRAPH_PROTOCOL,
            cuda_graph=False,
            warmup_calls=10,
            timed_calls=50,
            aggregation="mean",
            unit="ms",
            output_allocation="outside timing",
            reset="outside CUDA Events",
        ),
    )
    if model_case:
        result.update(
            model=binding["model"],
            profile=binding["mode"],
            preparation="native fused_topk -> native moe_permute with scratch -> cast(model dtype)",
            fp8_input=binding["mode"] == "fp8_w8a8",
            int8_note="upstream int8_w8a16 does not alter unpermute input preparation",
        )
    return result


def upstream_config(binding):
    result = config(binding, getattr(torch, binding["dtype"]))
    result["baseline_key"] = (
        key_shape(binding).removesuffix("-no-graph") + "-graph10-mean100"
    )
    result["timing"] = dict(
        protocol="vllm032-cudagraph-10calls-5warmup-100samples-mean",
        cuda_graph=True,
        calls_per_graph=10,
        warmup_replays=5,
        timed_replays=100,
        aggregation="arithmetic mean per operator call",
        output_allocation="torch.empty_like inside each captured call",
        preparation_in_timing=False,
        unit="ms",
    )
    return result


def build_upstream_inputs(binding, device):
    """Follow upstream benchmark_unpermute.prepare, with explicit CUDA device.

    Profiles refer to the model pipeline, not the output storage dtype. In
    particular FP8 permute results are cast back to model dtype before unpermute.
    The upstream int8_w8a16 switch is intentionally a no-op in this preparation.
    Model weights, network downloads and Ray workers are not needed.
    """
    from vllm.model_executor.layers.fused_moe import fused_topk
    from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
        MoEPermuteScratch,
        moe_permute,
    )
    from vllm.model_executor.layers.fused_moe.utils import _fp8_quantize
    from vllm.utils.torch_utils import set_random_seed

    if binding["mode"] not in UPSTREAM_MODES:
        raise ValueError(f"unknown vLLM unpermute mode: {binding['mode']}")
    n, h, k, _ = binding["shape"]
    experts = binding["experts"]
    dtype = getattr(torch, binding["dtype"])
    with torch.cuda.device(device):
        set_random_seed(0)
        hidden_states = torch.randn(n, h, dtype=dtype, device=device)
        if binding["mode"] == "fp8_w8a8":
            qhidden_states, _ = _fp8_quantize(hidden_states, None, None)
        else:
            qhidden_states = hidden_states
        gating = torch.randn(n, experts, dtype=torch.float32, device=device)
        weights, ids, _ = fused_topk(qhidden_states, gating, k, False)
        scratch = MoEPermuteScratch(experts, experts, qhidden_states.device)
        permuted, _, offsets, inverse, _ = moe_permute(
            qhidden_states,
            a1q_scale=None,
            topk_ids=ids,
            n_expert=experts,
            expert_map=None,
            scratch=scratch,
        )
        return dict(
            out=torch.empty_like(hidden_states),
            permuted_hidden_states=_cast_expert_output(permuted, dtype),
            topk_weights=weights,
            inv_permuted_idx=inverse,
            expert_first_token_offset=offsets,
        )
