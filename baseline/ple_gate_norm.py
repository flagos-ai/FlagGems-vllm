# SPDX-License-Identifier: Apache-2.0
"""NVIDIA vLLM workload for PLE gate and normalization."""

from importlib import import_module

import torch

OP_NAME = "ple_gate_norm"
DTYPES = [torch.bfloat16, torch.float16]
IS_INPLACE = False
TOKENS = (64, 128, 512, 1000, 2048, 4096, 5000, 8191, 8192)
EPS = 1e-6


def upstream():
    try:
        module = import_module("vllm.models.qwen4_exp.common.ops.ple")
    except ImportError:
        return None
    return getattr(module, "ple_gate", None)


def native():
    op = upstream()
    if not callable(op):
        return None

    def run(key, query, value, kw, qw, cw, hc, eps):
        return op(key.flatten(1), value, query.flatten(1), kw, qw, cw, eps)

    return run


def grid():
    return [{"shape": [tokens, 4, 2560]} for tokens in TOKENS]


def key_shape(binding):
    return binding["shape"]


def build_inputs(binding, dtype, device):
    tokens, branches, hidden = key_shape(binding)
    key = torch.randn(tokens, branches, hidden, dtype=dtype, device=device)
    query = torch.randn_like(key)
    value = torch.randn(tokens, hidden, dtype=dtype, device=device)
    weights = [
        torch.randn(branches * hidden, dtype=dtype, device=device) for _ in range(3)
    ]
    return (key, query, value, *weights, branches, EPS), {}


def config(binding, dtype):
    tokens, branches, hidden = key_shape(binding)
    shapes = {
        "key": [tokens, branches, hidden],
        "query": [tokens, branches, hidden],
        "value": [tokens, hidden],
        "kw": [branches * hidden],
        "qw": [branches * hidden],
        "cw": [branches * hidden],
    }
    return {
        "inputs": {
            **{
                name: {"shape": shape, "dtype": str(dtype)}
                for name, shape in shapes.items()
            },
            "hc": {"scalar": branches},
            "eps": {"scalar": EPS},
        },
        "outputs": {
            name: {"shape": [tokens, branches * hidden], "dtype": str(dtype)}
            for name in ("gated", "normalized")
        },
    }
