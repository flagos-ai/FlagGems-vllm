# SPDX-License-Identifier: Apache-2.0
"""Dynamic DeepSeek-V4 Top-6 benchmark contract."""

from importlib import import_module

import torch

OP_NAME = "dsv4_topk"
DTYPES = (torch.float32,)
IS_INPLACE = False
SHAPES = [
    (tokens, experts)
    for experts in (256, 384)
    for tokens in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
]


def grid():
    return [{"shape": list(shape)} for shape in SHAPES]


def key_shape(binding):
    return binding["shape"]


def build_inputs(binding, dtype, device):
    tokens, experts = key_shape(binding)
    logits = torch.randn(tokens, experts, device=device, dtype=dtype)
    bias = torch.randn(experts, device=device, dtype=dtype) * 0.01
    return (logits, bias, 1.5 if experts == 256 else 2.5), {}


def config(binding, dtype):
    tokens, experts = key_shape(binding)
    return {
        "inputs": {
            "logits": {"shape": [tokens, experts], "dtype": str(dtype)},
            "bias": {"shape": [experts], "dtype": str(dtype)},
            "scale": {"scalar": 1.5 if experts == 256 else 2.5},
        },
        "outputs": {
            "weights": {"shape": [tokens, 6], "dtype": "torch.float32"},
            "ids": {"shape": [tokens, 6], "dtype": "torch.int32"},
        },
    }


def native():
    """Resolve the installed vLLM DeepSeek-V4 TopK entry point for NVIDIA."""
    try:
        module = import_module("vllm.model_executor.layers.fused_moe.router.dsv4_topk")
    except (ImportError, OSError):
        return None
    op = getattr(module, "dsv4_topk", None)
    supports_platform = getattr(module, "dsv4_topk_platform_supported", None)
    if not callable(op) or (callable(supports_platform) and not supports_platform()):
        return None

    def run(logits, bias, scale):
        return op(logits, bias, torch.int32, scale)

    return run
