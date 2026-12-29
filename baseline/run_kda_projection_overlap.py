# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Local TP8 fixtures and native vLLM 0.32 Kimi-K3 comparison entry."""

import torch

TOKEN_COUNTS = range(1, 15)
BENCHMARK_TOKEN_COUNTS = (*TOKEN_COUNTS, 15, 16, 32, 64, 128)


def inputs(m):
    options = {"device": "cuda", "dtype": torch.bfloat16}
    return (
        torch.randn((m, 7168), **options),
        torch.randn((6288, 7168), **options),
        torch.randn((1536, 128), **options),
        torch.cuda.Stream(),
        (torch.cuda.Event(), torch.cuda.Event()),
    )


def native():
    from vllm.models.kimi_k3.nvidia.low_latency_gemm import run_kda_projection_overlap

    return run_kda_projection_overlap


def reference(x, packed, fb):
    x = x.float()
    qkvg = x @ packed[:6144].float().T
    fab = (x @ packed[6144:6284].float().T).bfloat16()
    g1 = fab[:, :128].float() @ fb.float().T
    return qkvg.bfloat16(), g1.bfloat16(), fab[:, 128:]
