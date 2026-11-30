# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent BF16 sparse-attention test data and numerical diagnostics.

This module is test-only. Its FP32 oracle uses the actual BF16 cache values,
never a quantized cache or the candidate's probability-rounding algorithm.
"""

import hashlib
import math
import random

import torch

BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64)
CRITERIA = {
    "out": {"abs_tol": 1e-3, "rel_tol": 2.01 / 128, "cos_diff_tol": 5e-6},
    "lse": {"abs_tol": 1e-6, "rel_tol": 8.01 / 65536, "cos_diff_tol": 1e-7},
}


def make_cpu_inputs(
    batch,
    *,
    pages=64,
    mode="full",
    seed=20261106,
    amplitude=1.0,
    sink="none",
    padded_pages=False,
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((batch, 1, 64, 576), generator=generator) * amplitude).to(
        torch.bfloat16
    )
    shape = (pages, 64, 1, 576)
    kv = (torch.randn(shape, generator=generator) * amplitude).to(torch.bfloat16)
    if padded_pages:
        storage = torch.empty((pages, 65, 1, 576), dtype=torch.bfloat16)
        storage[:, :64].copy_(kv)
        kv = storage[:, :64]
    indices = torch.empty((batch, 1, 2048), dtype=torch.int32)
    sampler = random.Random(seed)
    pool = pages * 64
    for row in range(batch):
        indices[row, 0] = torch.tensor(sampler.sample(range(pool), 2048))
    if mode == "empty":
        indices.fill_(-1)
    elif mode == "empty_first":
        indices[0].fill_(-1)
    elif mode == "short":
        counts = (0, 1, 19, 63, 64, 65, 127, 2048)
        for row in range(batch):
            indices[row, :, counts[row % len(counts)] :].fill_(-1)
    elif mode == "leading_empty_tiles":
        indices[:, :, :128].fill_(-1)
    elif mode == "holes":
        indices[:, :, 3::17].fill_(-1)
    elif mode == "cross_page":
        for row in range(batch):
            indices[row, 0] = (torch.arange(2048) + 31 + row * 7) % pool
    elif mode == "duplicates":
        pattern = torch.tensor([0, 63, 64, 127, 128, pool - 1], dtype=torch.int32)
        indices[:] = pattern.repeat(math.ceil(2048 / len(pattern)))[:2048]
    elif mode != "full":
        raise ValueError(f"Unsupported test input mode: {mode}")
    if sink == "none":
        attn_sink = None
    elif sink == "finite":
        attn_sink = torch.linspace(-3.0, 3.0, 64)
    elif sink in ("positive_inf", "negative_inf"):
        attn_sink = torch.full((64,), math.inf if sink == "positive_inf" else -math.inf)
    else:
        raise ValueError(f"Unsupported sink: {sink}")
    return {"q": q, "kv": kv, "indices": indices, "sink": attn_sink}


def to_device(inputs, device="cuda"):
    result = {}
    for name, value in inputs.items():
        if value is None:
            result[name] = None
        elif value.is_contiguous():
            result[name] = value.to(device)
        else:
            target = torch.empty_strided(
                value.shape, value.stride(), dtype=value.dtype, device=device
            )
            result[name] = target.copy_(value)
    return result


def fp32_reference(inputs, scale=0.0625):
    """Independent QK/softmax/PV; duplicate indices retain multiplicity."""
    q, kv, indices = (inputs[k].detach().cpu() for k in ("q", "kv", "indices"))
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise ValueError("This oracle is for actual BF16 Q/KV inputs")
    if not math.isfinite(scale):
        raise ValueError("Reference scale must be finite")
    q, kv = q.float(), kv.reshape(-1, 576).float()
    output = torch.zeros((*q.shape[:-1], 512), dtype=torch.float32)
    lse = torch.full((q.shape[0], 64, 1), math.inf, dtype=torch.float32)
    sink = inputs["sink"]
    if sink is not None:
        sink = sink.detach().cpu().float()
    for row in range(q.shape[0]):
        ids = indices[row, 0].long()
        ids = ids[(ids >= 0) & (ids < kv.shape[0])]
        if not ids.numel():
            continue
        selected = kv[ids]
        scores = (q[row, 0] @ selected.T) * scale
        natural_lse = torch.logsumexp(scores, dim=-1)
        answer = torch.softmax(scores, dim=-1) @ selected[:, :512]
        if sink is not None:
            answer *= torch.exp(natural_lse - torch.logaddexp(natural_lse, sink))[
                :, None
            ]
        output[row, 0] = answer
        lse[row, :, 0] = natural_lse
    return output, lse


def compare_pair(actual, reference):
    """Use upstream FlashMLA's elementwise OR and energy-normalized cosine test."""
    if len(actual) != 2 or len(reference) != 2:
        raise ValueError("Expected output and LSE")
    comparisons = {}
    for name, got, want in zip(("out", "lse"), actual, reference):
        got, want = got.detach().cpu().float(), want.detach().cpu().float()
        if got.shape != want.shape:
            raise ValueError(f"{name}: shape differs: {got.shape} versus {want.shape}")
        nonfinite = {
            key: torch.equal(fn(got), fn(want))
            for key, fn in (
                ("nan", torch.isnan),
                ("positive_inf", torch.isposinf),
                ("negative_inf", torch.isneginf),
            )
        }
        a, b = got.clone(), want.clone()
        a[~torch.isfinite(a)] = 0
        b[~torch.isfinite(b)] = 0
        absolute = (a - b).abs()
        relative = absolute / (b.abs() + 1e-6)
        criteria = CRITERIA[name]
        bad = (absolute >= criteria["abs_tol"]) & (relative >= criteria["rel_tol"])
        ad, bd = a.double(), b.double()
        reference_square_sum = float((bd * bd).sum())
        energy_diff = (
            0.0
            if reference_square_sum < 1e-12
            else 1
            - 2
            * float((ad * bd).sum())
            / (reference_square_sum + float((ad * ad).sum()))
        )
        positions = bad.nonzero()
        comparisons[name] = {
            "passed": all(nonfinite.values())
            and not bool(bad.any())
            and abs(energy_diff) <= criteria["cos_diff_tol"],
            "criteria": criteria,
            "nonfinite_masks_match": nonfinite,
            "bad_finite_elements": int(bad.sum()),
            "max_abs": float(absolute.max()) if absolute.numel() else 0.0,
            "max_rel": float(relative.max()) if relative.numel() else 0.0,
            "energy_cosine_difference": energy_diff,
            "first_bad_indices": positions[:8].tolist(),
        }
    comparisons["passed"] = all(comparisons[k]["passed"] for k in ("out", "lse"))
    return comparisons


def input_evidence(inputs):
    evidence = {}
    for name, value in inputs.items():
        if value is None:
            evidence[name] = None
            continue
        raw = value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
        evidence[name] = {
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "sha256_logical_bytes": hashlib.sha256(memoryview(raw)).hexdigest(),
        }
    return evidence
