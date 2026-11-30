# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Test-only BF16-output reference following pinned FlashMLA decode arithmetic.

This adapts ``ref_sparse_attn_decode`` at the commit recorded below to the
repository's BF16 sparse-decode input dictionary. It gathers the actual BF16
cache, computes QK/logsumexp/exp/PV in FP32, then rounds the output to BF16.
It does not call a candidate kernel or use its probability-rounding algorithm.
The existing FP32-output diagnostic remains a separate reference.
"""

import math

import torch

from .flashmla_bf16_test_utils import compare_pair

REFERENCE_PROVENANCE = {
    "repository": "https://github.com/deepseek-ai/FlashMLA",
    "upstream_commit": "395cb3afbb331fef7b1b21e9340861b9436b42d8",
    "reference": {
        "path": "tests/ref.py",
        "function": "ref_sparse_attn_decode",
        "sha256": "696b87713465a958ec9540903e8a4876106f28638467468fa0070c96182de4f6",
    },
    "comparator": {
        "path": "tests/kernelkit/compare.py",
        "function": "check_is_allclose",
        "sha256": "208a51ced47aea5389cc7db6eb26d473c22c4d68a739ab180633448390a4de74",
    },
    "threshold_source": {
        "path": "tests/test-sparse-decode.py",
        "sha256": "ebcb2dfad0d6e1450f2e74d264cf31293c9541049a9366695e2e5d2ab980b452",
    },
    "adaptations": [
        "CPU evaluation of the supplied actual BF16 Q/KV values",
        "B,1,64,576 queries; page64 BF16 cache; TOPK2048 indices",
        "Logical reshape permits padding between cache pages",
        "Reject indices outside -1 or the logical cache to keep pinned semantics",
        "No extra KV scope, topk_length, or RMS scale factor",
    ],
}


def _cpu_inputs(inputs, scale):
    if type(scale) not in (int, float) or not math.isfinite(scale):
        raise ValueError("PR911 reference requires a finite host scale")
    q, kv, indices = (inputs[name].detach().cpu() for name in ("q", "kv", "indices"))
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise ValueError("PR911 reference requires the actual BF16 Q and KV")
    if q.ndim != 4 or tuple(q.shape[1:]) != (1, 64, 576) or q.shape[0] < 1:
        raise ValueError("Expected Q shape (B, 1, 64, 576), B >= 1")
    if kv.ndim != 4 or tuple(kv.shape[1:]) != (64, 1, 576) or kv.shape[0] < 1:
        raise ValueError("Expected KV shape (pages, 64, 1, 576), pages >= 1")
    if indices.dtype != torch.int32 or tuple(indices.shape) != (q.shape[0], 1, 2048):
        raise ValueError("Expected int32 indices with shape (B, 1, 2048)")
    pool = kv.shape[0] * 64
    if bool(((indices < -1) | (indices >= pool)).any()):
        raise ValueError("PR911 decode indices must be -1 or inside the logical cache")
    sink = inputs.get("sink")
    if sink is not None:
        sink = sink.detach().cpu()
        if sink.dtype != torch.float32 or tuple(sink.shape) != (64,):
            raise ValueError("Expected FP32 attention sink with shape (64,)")
    return q, kv, indices, sink


def pr911_reference(inputs, scale=0.0625):
    """Return CPU BF16 output [B,1,64,512] and FP32 LSE [B,64,1].

    Keep the pinned decode operation order, including masked entries in the
    TOPK dimension. In particular, ``exp(scores - logsumexp(scores))`` followed
    by FP32 PV and a BF16 output cast differs from the separate FP32-output
    softmax diagnostic. Empty rows return zero output and positive-infinite LSE.
    """
    q, kv, indices, sink = _cpu_inputs(inputs, scale)
    batch = q.shape[0]
    # Gather BF16 first, exactly as upstream. Reshape copies only when needed
    # to remove page padding and never includes padding values in the pool.
    safe_indices = torch.clamp_min(indices, 0)
    gathered = (
        kv.reshape(-1, 576)
        .index_select(0, safe_indices.reshape(-1))
        .reshape(batch, 2048, 576)
        .float()
    )
    gathered.masked_fill_(gathered != gathered, 0.0)
    queries = q.float().reshape(batch, 64, 576)
    scores = queries @ gathered.transpose(-1, -2)
    scores *= scale
    invalid = (indices == -1).reshape(batch, 1, 2048)
    scores[invalid.broadcast_to(batch, 64, 2048)] = float("-inf")
    lse = scores.logsumexp(dim=-1)
    probabilities = torch.exp(scores - lse.unsqueeze(-1))
    output = (probabilities @ gathered[..., :512]).reshape(batch, 1, 64, 512)
    lse = lse.reshape(batch, 1, 64)
    if sink is not None:
        output *= (1.0 / (1.0 + torch.exp(sink.reshape(1, 1, 64) - lse))).unsqueeze(-1)
    lonely = lse == float("-inf")
    output[lonely.unsqueeze(-1).broadcast_to(batch, 1, 64, 512)] = 0.0
    lse[lonely] = float("+inf")
    return output.to(torch.bfloat16), lse.transpose(1, 2)


def compare_pr911_pair(actual, reference):
    """Enforce the BF16/FP32 contract before the unchanged numerical checks."""
    if len(actual) != 2 or len(reference) != 2:
        raise ValueError("Expected output and LSE")
    for name, dtype, got, want in zip(
        ("out", "lse"), (torch.bfloat16, torch.float32), actual, reference
    ):
        if got.shape != want.shape:
            raise ValueError(f"{name}: shape differs: {got.shape} versus {want.shape}")
        if got.dtype != want.dtype or got.dtype != dtype:
            raise ValueError(
                f"{name}: expected matching {dtype}, got {got.dtype} and {want.dtype}"
            )
    return compare_pair(actual, reference)
