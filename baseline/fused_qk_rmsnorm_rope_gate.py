# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned Qwen3.5 fused QK-RMSNorm + partial RoPE + gate workloads.

``native()`` resolves vLLM's own Triton implementation and never substitutes a
mathematical fallback. The workload grid covers decode, short prefill, the
hot prefill shape, full and partial rotary widths and both supported dtypes.

Every binding is a distinct tensor-shape signature: the base-data lookup keys
the benchmark case by the tensor shapes it sees (``benchmark/consts.py``), so
variants that only change strides (row-gapped rows) or the positions dtype live
in ``tests/`` instead of here -- otherwise several bindings would collapse onto
one baseline record and silently report the wrong speedup.
"""

import importlib
import os

import torch

OP_NAME = "fused_qk_rmsnorm_rope_gate"
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = False
MUTATED_INPUTS = ()
NATIVE_MODULE = "vllm.model_executor.layers.fused_qk_norm_rope"
NATIVE_NAME = "fused_qk_rmsnorm_rope_gate"
NATIVE_MODULE_ENV = "FGV_NATIVE_MODULE"
NATIVE_NAME_ENV = "FGV_NATIVE_NAME"
NATIVE_UNAVAILABLE_REASON = None

# (tokens, num_q_heads, num_kv_heads, head_dim, rotary_dim, mrope_section)
# The case set is vLLM's own kernel test, tests/kernels/test_fused_qk_norm_rope_gate.py
# (Qwen3.6 TP=1 geometry: HEAD_DIM=256, ROTARY_DIM=64, bf16, tokens 1/4/37,
#  plain rope at nq=24/nkv=4 and interleaved MRoPE at nq=16/nkv=2).
MROPE_SECTION = (11, 11, 10)
SHAPES = [
    (1, 24, 4, 256, 64, None),
    (4, 24, 4, 256, 64, None),
    (37, 24, 4, 256, 64, None),
    (1, 16, 2, 256, 64, MROPE_SECTION),
    (4, 16, 2, 256, 64, MROPE_SECTION),
    (37, 16, 2, 256, 64, MROPE_SECTION),
]
ROTARY_WIDTHS = (32, 64, 128)
EPS = 1e-6
CACHE_POSITIONS = 4096


def native(backend=None):
    """Resolve the vendor-native callable, or ``None`` with the reason kept.

    The default target is vLLM's own native op.  A vendor plugin can point this
    module at its chip-specific native interface without editing the file by
    exporting ``FGV_NATIVE_MODULE`` and ``FGV_NATIVE_NAME`` (the ``backend``
    argument is informational only; it does not select the target).
    """
    global NATIVE_UNAVAILABLE_REASON
    NATIVE_UNAVAILABLE_REASON = ""
    module_name = os.environ.get(NATIVE_MODULE_ENV, NATIVE_MODULE)
    op_name = os.environ.get(NATIVE_NAME_ENV, NATIVE_NAME)
    origin = f"{module_name}.{op_name}"
    try:
        module = importlib.import_module(module_name)
        op = getattr(module, op_name)
        if not callable(op):
            raise TypeError(f"{origin} is not callable")
        if (
            module_name == NATIVE_MODULE
            and getattr(op, "__module__", module.__name__) != module.__name__
        ):
            raise TypeError(
                f"{op_name} is re-exported from "
                f"{getattr(op, '__module__', '?')}, refusing to use it"
            )
        return op
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{origin}: {type(exc).__name__}: {exc}"
        return None


def grid():
    """One binding per shape: unique tensor shapes are the baseline key."""
    return [
        {
            "tokens": tokens,
            "num_q_heads": nq,
            "num_kv_heads": nkv,
            "head_dim": hd,
            "rotary_dim": rd,
            "mrope_section": list(mrope) if mrope else None,
            "positions_dtype": "int64",
            "layout": "contiguous",
            "eps": EPS,
            "seed": 20261106,
        }
        for (tokens, nq, nkv, hd, rd, mrope) in SHAPES
    ]


def build_inputs(binding, dtype, device):
    tokens = binding["tokens"]
    nq = binding["num_q_heads"]
    nkv = binding["num_kv_heads"]
    hd = binding["head_dim"]
    rd = binding["rotary_dim"]
    generator = torch.Generator(device="cpu").manual_seed(binding["seed"])
    # Generate on CPU for deterministic values across vendor RNGs.
    row_gap = 7 if binding["layout"] == "row_gapped" else 0

    q_backing = torch.randn(
        (tokens, nq * 2 * hd + row_gap), generator=generator, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    k_backing = torch.randn(
        (tokens, nkv * hd + row_gap), generator=generator, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    q_gate = q_backing[:, : nq * 2 * hd]
    k = k_backing[:, : nkv * hd]

    q_weight = (torch.randn((hd,), generator=generator, dtype=torch.float32) * 0.1).to(
        device=device, dtype=dtype
    )
    k_weight = (torch.randn((hd,), generator=generator, dtype=torch.float32) * 0.1).to(
        device=device, dtype=dtype
    )
    half = rd // 2
    angle = torch.randn((CACHE_POSITIONS, half), generator=generator)
    cos_sin_cache = torch.cat((angle.cos(), angle.sin()), dim=-1)
    cos_sin_cache = cos_sin_cache.to(device=device, dtype=dtype)
    mrope = binding.get("mrope_section")
    position_shape = (3, tokens) if mrope else (tokens,)
    positions = torch.randint(
        CACHE_POSITIONS,
        position_shape,
        generator=generator,
        dtype=getattr(torch, binding["positions_dtype"]),
    ).to(device=device)
    return (
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        binding["eps"],
        nq,
        nkv,
        hd,
        rd,
    ), ({"mrope_section": tuple(mrope)} if mrope else {})


def key_shape(binding):
    # Every binding field plus the input dtype (the collector keeps dtype apart).
    import json

    return json.dumps(binding, sort_keys=True, separators=(",", ":"))


def config(binding, dtype):
    tokens = binding["tokens"]
    nq = binding["num_q_heads"]
    nkv = binding["num_kv_heads"]
    hd = binding["head_dim"]
    rd = binding["rotary_dim"]
    row_gap = 7 if binding["layout"] == "row_gapped" else 0
    mrope = binding.get("mrope_section")
    return {
        "inputs": {
            "q_gate": {
                "shape": [tokens, nq * 2 * hd],
                "dtype": str(dtype),
                "stride": [nq * 2 * hd + row_gap, 1],
                "layout": binding["layout"],
            },
            "k": {
                "shape": [tokens, nkv * hd],
                "dtype": str(dtype),
                "stride": [nkv * hd + row_gap, 1],
                "layout": binding["layout"],
            },
            "q_weight": {"shape": [hd], "dtype": str(dtype), "layout": "contiguous"},
            "k_weight": {"shape": [hd], "dtype": str(dtype), "layout": "contiguous"},
            "cos_sin_cache": {
                "shape": [CACHE_POSITIONS, rd],
                "dtype": str(dtype),
                "layout": "contiguous",
            },
            "positions": {
                # MRoPE carries one position per (temporal, height, width) axis,
                # exactly as ``build_inputs`` allocates it.
                "shape": [3, tokens] if mrope else [tokens],
                "dtype": "torch." + binding["positions_dtype"],
                "layout": "contiguous",
            },
            "eps": {"scalar": binding["eps"]},
            "num_q_heads": {"scalar": nq},
            "num_kv_heads": {"scalar": nkv},
            "head_dim": {"scalar": hd},
            "rotary_dim": {"scalar": rd},
            **({"mrope_section": {"scalar": list(mrope)}} if mrope else {}),
        },
        "outputs": {
            "q_out": {
                "shape": [tokens, nq * hd],
                "dtype": str(dtype),
                "stride": [nq * hd, 1],
                "alias": "fresh; no input alias",
            },
            "k_out": {
                "shape": [tokens, nkv * hd],
                "dtype": str(dtype),
                "stride": [nkv * hd, 1],
                "alias": "fresh; no input alias",
            },
            "gate_out": {
                "shape": [tokens, nq * hd],
                "dtype": str(dtype),
                "stride": [nq * hd, 1],
                "alias": "fresh; verbatim copy of the q_gate gate chunk",
            },
        },
        "compute_dtype": "torch.float32",
        "semantics": "GemmaRMSNorm(effective weight) then NeoX partial RoPE; "
        "one rounding to the storage dtype before rotation",
        "mutated_inputs": [],
        "binding": dict(binding),
    }
