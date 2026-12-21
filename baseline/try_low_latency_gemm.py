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

"""try_low_latency_gemm baseline, aligned with the FlagGems-vllm benchmark.

native: ``vllm.models.kimi_k3.nvidia.low_latency_gemm.try_low_latency_gemm``,
        the shape-selected skinny BF16 GEMM (``x[M, K] @ weight[N, K].T``) used
        by the Kimi-K3 decode projections. The public entry rebuilds the plan
        per call; the production ``KimiK3LowLatencyLinearMethod`` installs a
        precomputed plan. The benchmark compares device time, so the per-call
        host work is outside the timed interval either way.

Shapes mirror ``benchmark/test_try_low_latency_gemm.py``: for every SM90
projection the benchmark measures the smallest and the largest token count the
table serves, i.e. ``(1, max_tokens)`` per ``(N, K)``.

``key_shape`` returns a semantic ``m.._n.._k..`` string: ``x`` alone is
``[M, K]`` and many projections share it, so a plain first-tensor shape would
collide. The real tensor shapes are recorded in ``config``.
"""

import importlib

import torch

OP_NAME = "try_low_latency_gemm"
DTYPES = [torch.bfloat16]
IS_INPLACE = False  # returns a new output tensor

# (N, K, first_tokens, last_tokens) from the vLLM 0.32 SM90 projection table;
# the same pairs drive the FlagGems-vllm benchmark.
_SHAPES = [
    (1536, 128, 1, 8),
    (3072, 128, 1, 9),
    (1536, 7168, 1, 16),
    (3072, 7168, 1, 4),
    (2112, 7168, 1, 16),
    (2304, 1536, 1, 8),
    (4608, 1536, 1, 3),
    (3584, 7168, 1, 3),
    (6288, 7168, 1, 3),
    (12448, 7168, 1, 3),
    (7168, 768, 1, 2),
    (7168, 1536, 1, 2),
    (7168, 3072, 1, 3),
    (7168, 3584, 1, 3),
    (7168, 4224, 1, 2),
    (7168, 8448, 1, 2),
    (7168, 14336, 1, 2),
    (20480, 7168, 1, 3),
]

_CANDIDATES = [
    ("vllm.models.kimi_k3.nvidia.low_latency_gemm", "try_low_latency_gemm"),
    ("vllm.models.kimi_k3.nvidia", "try_low_latency_gemm"),
]


def native():
    for module, symbol in _CANDIDATES:
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        op = getattr(mod, symbol, None)
        if callable(op):
            return op
    return None


def grid():
    return [
        {"tokens": tokens, "n": n, "k": k}
        for (n, k, first, last) in _SHAPES
        for tokens in (first, last)
    ]


def build_inputs(binding, dtype, device):
    tokens = binding["tokens"]
    n = binding["n"]
    k = binding["k"]
    x = torch.randn((tokens, k), dtype=dtype, device=device)
    weight = torch.randn((n, k), dtype=dtype, device=device)
    return (x, weight), {}


def key_shape(binding):
    """``x`` is ``[M, K]`` and shared across projections, so key by all dims."""
    return f"m{binding['tokens']}_n{binding['n']}_k{binding['k']}"


def config(binding, dtype):
    tokens = binding["tokens"]
    n = binding["n"]
    k = binding["k"]
    dt = str(dtype)
    return {
        "inputs": {
            "x": {"shape": [tokens, k], "dtype": dt, "fill": "randn"},
            "weight": {"shape": [n, k], "dtype": dt, "fill": "randn"},
        },
        "outputs": {
            "out": {"shape": [tokens, n], "dtype": dt},
        },
        "dims": {
            "tokens": tokens,
            "n": n,
            "k": k,
        },
    }
