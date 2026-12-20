# SPDX-License-Identifier: Apache-2.0
"""Dynamic DeepSeek-V4 Top-6 benchmark contract."""

import torch

from baseline import topk_softplus_sqrt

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
    op = topk_softplus_sqrt.native()
    if op is None:
        return None

    def run(x, bias, scale):
        w = x.new_empty((x.shape[0], 6))
        ids = torch.empty_like(w, dtype=torch.int32)
        src = torch.empty_like(ids)
        op(w, ids, src, x, True, scale, bias, None, None)
        return w, ids

    return run
