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

"""Native vLLM baseline contract for compute_global_topk_indices_and_lens.

Mirrors
benchmark/test_deepseek_v4_attention_compute_global_topk_indices_and_lens.py:
the six benchmark shapes, int32 tensors, and the native entry point
vllm.models.deepseek_v4.common.ops.compute_global_topk_indices_and_lens.
The operation maps local top-k sparse-attention indices to global KV-cache slots
and returns the mapped indices plus per-token valid top-k lengths.
"""

import importlib

import torch

OP_NAME = "compute_global_topk_indices_and_lens"
DTYPES = [torch.int32]
IS_INPLACE = False
NATIVE_MODULE = "vllm.models.deepseek_v4.common.ops"
NATIVE_NAME = "compute_global_topk_indices_and_lens"
NATIVE_UNAVAILABLE_REASON = None

# (num_tokens, topk, num_reqs, blocks_per_req, block_size)
_SHAPES = [
    (5, 4, 2, 4, 64),
    (128, 32, 1, 64, 64),
    (512, 64, 2, 128, 64),
    (4096, 128, 1, 640, 64),
    (4096, 128, 4, 640, 64),
    (8192, 128, 8, 1280, 64),
]


def native():
    """Resolve the native vLLM implementation or report why it is unavailable."""
    global NATIVE_UNAVAILABLE_REASON
    try:
        module = importlib.import_module(NATIVE_MODULE)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}: {type(exc).__name__}: {exc}"
        return None
    op = getattr(module, NATIVE_NAME, None)
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}.{NATIVE_NAME} is not callable"
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def grid():
    return [
        {
            "num_tokens": num_tokens,
            "topk": topk,
            "num_reqs": num_reqs,
            "blocks_per_req": blocks_per_req,
            "block_size": block_size,
        }
        for num_tokens, topk, num_reqs, blocks_per_req, block_size in _SHAPES
    ]


def build_inputs(binding, dtype, device):
    num_tokens = binding["num_tokens"]
    topk = binding["topk"]
    num_reqs = binding["num_reqs"]
    blocks_per_req = binding["blocks_per_req"]
    block_size = binding["block_size"]

    topk_indices = torch.randint(
        -1,
        blocks_per_req * block_size,
        (num_tokens, topk),
        device=device,
        dtype=dtype,
    )
    token_to_req_indices = (
        torch.arange(num_tokens, device=device, dtype=torch.int32) % num_reqs
    )
    block_table = torch.arange(
        num_reqs * blocks_per_req, device=device, dtype=torch.int32
    ).view(num_reqs, blocks_per_req)
    is_valid_token = torch.ones((num_tokens,), device=device, dtype=torch.int32)
    return (
        topk_indices,
        token_to_req_indices,
        block_table,
        block_size,
        is_valid_token,
    ), {}


def key_shape(binding):
    return [
        binding["num_tokens"],
        binding["topk"],
        binding["num_reqs"],
        binding["blocks_per_req"],
        binding["block_size"],
    ]


def config(binding, dtype):
    num_tokens = binding["num_tokens"]
    topk = binding["topk"]
    num_reqs = binding["num_reqs"]
    blocks_per_req = binding["blocks_per_req"]
    block_size = binding["block_size"]
    dtype_name = str(dtype)
    return {
        "inputs": {
            "topk_indices": {
                "shape": [num_tokens, topk],
                "dtype": dtype_name,
            },
            "token_to_req_indices": {
                "shape": [num_tokens],
                "dtype": "torch.int32",
            },
            "block_table": {
                "shape": [num_reqs, blocks_per_req],
                "dtype": "torch.int32",
            },
            "block_size": {"scalar": block_size},
            "is_valid_token": {
                "shape": [num_tokens],
                "dtype": "torch.int32",
            },
        },
        "outputs": {
            "global_topk_indices": {
                "shape": [num_tokens, topk],
                "dtype": "torch.int32",
            },
            "topk_lens": {
                "shape": [num_tokens],
                "dtype": "torch.int32",
            },
        },
        "dims": {
            "num_tokens": num_tokens,
            "topk": topk,
            "num_reqs": num_reqs,
            "blocks_per_req": blocks_per_req,
            "block_size": block_size,
        },
    }
