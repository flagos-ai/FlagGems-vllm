# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Collect the native vLLM GLM KDA gate on the model's BF16 shapes."""

from pathlib import Path

import torch
import yaml

OP_NAME = "fused_kda_gate"
DTYPES = [torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None
SHAPE_FILE = Path(__file__).resolve().parents[1] / "benchmark" / "core_shapes.yaml"


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm.models.glm5next.nvidia.ops.third_party.kda.kernels import (
            fused_kda_gate,
        )
    except ImportError as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return fused_kda_gate


def grid():
    with SHAPE_FILE.open() as f:
        shapes = yaml.safe_load(f)[OP_NAME]["shapes"]
    return [{"T": T, "H": H, "D": D} for T, H, D in shapes]


def build_inputs(binding, dtype, device):
    T, H, D = binding["T"], binding["H"], binding["D"]
    generator = torch.Generator(device="cpu").manual_seed(42)
    g = torch.randn(T, H * D, generator=generator).to(device=device, dtype=dtype)
    A = (torch.randn(H, generator=generator) * 0.5).to(device)
    bias = (torch.randn(H * D, generator=generator) * 0.1).to(device)
    return (g, A, D, bias), {"safe_gate": True}


def key_shape(binding):
    return [binding["T"], binding["H"] * binding["D"]]


def config(binding, dtype):
    T, H, D = binding["T"], binding["H"], binding["D"]
    return {
        "inputs": {
            "g": {"shape": [T, H * D], "dtype": str(dtype)},
            "A": {"shape": [H], "dtype": "torch.float32"},
            "head_k_dim": {"scalar": D},
            "g_bias": {"shape": [H * D], "dtype": "torch.float32"},
            "safe_gate": {"scalar": True},
        },
        "outputs": {"gate": {"shape": [T, H, D], "dtype": "torch.float32"}},
    }
