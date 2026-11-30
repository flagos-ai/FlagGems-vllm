# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Synthetic GLM sparse-decode inputs and an independent CPU FP32 reference.

This is benchmark/test code, never a production fallback. Importing this module
requires only the standard library. All random generation, FP8 packing and
fingerprinting happen on CPU, outside the region being timed. Only q, kv and
indices move to the requested device; source_kv stays on CPU.
"""

import hashlib
import json
import math
import random
from pathlib import Path

DEFAULT_CASE = {
    "id": "glm52-b8-synthetic-full-pool",
    "batch": 8,
    "seq_q": 1,
    "heads": 64,
    "head_dim_qk": 576,
    "head_dim_v": 512,
    "num_pages": 3296,
    "page_size": 64,
    "topk": 2048,
    "softmax_scale": 0.0625,
    "data_source": "synthetic",
    "indices_policy": "uniform_full_pool",
    "amplitude": 0.1,
    "holes": False,
    "valid_counts": None,
    "pool_provenance": (
        "Historical FP8 workload used 3296 pages; synthetic pool choice, not current BF16 evidence"
    ),
}
MIN_SCALE = 2.0**-119
FP8_MAX = 448.0


def validate_case(case):
    """Return a normalized case, rejecting unsupported or ambiguous inputs."""
    if not isinstance(case, dict):
        raise ValueError("Each case must be a JSON object")
    unknown = set(case) - set(DEFAULT_CASE)
    if unknown:
        raise ValueError(f"Unknown case fields: {sorted(unknown)}")
    normalized = dict(DEFAULT_CASE, **case)
    for key in (
        "batch",
        "seq_q",
        "heads",
        "head_dim_qk",
        "head_dim_v",
        "num_pages",
        "page_size",
        "topk",
    ):
        if type(normalized[key]) is not int or normalized[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key, expected in (
        ("seq_q", 1),
        ("heads", 64),
        ("head_dim_qk", 576),
        ("head_dim_v", 512),
        ("page_size", 64),
    ):
        if normalized[key] != expected:
            raise ValueError(f"This GLM helper requires {key}={expected}")
    if normalized["topk"] % 64:
        raise ValueError("topk must be divisible by 64")
    if normalized["num_pages"] * normalized["page_size"] >= 2**31:
        raise ValueError("The physical token pool must fit signed INT32 indices")
    for key in ("softmax_scale", "amplitude"):
        value = normalized[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a finite positive number")
    for key in ("id", "pool_provenance"):
        if not isinstance(normalized[key], str) or not normalized[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    if normalized["data_source"] != "synthetic":
        raise ValueError("This helper generates synthetic data only")
    if normalized["indices_policy"] != "uniform_full_pool":
        raise ValueError("Only uniform_full_pool indices are implemented")
    if normalized["holes"] is not False:
        raise ValueError("Use valid_counts for invalid suffixes; holes must be false")
    counts = normalized["valid_counts"]
    if counts is not None:
        if not isinstance(counts, list) or len(counts) != normalized["batch"]:
            raise ValueError("valid_counts must have one integer per request")
        if any(type(x) is not int or not 0 <= x <= normalized["topk"] for x in counts):
            raise ValueError("valid_counts entries must lie in [0, topk]")
        normalized["valid_counts"] = list(counts)
    max_count = max(counts) if counts is not None else normalized["topk"]
    if max_count > normalized["num_pages"] * normalized["page_size"]:
        raise ValueError("Unique selected indices require a large enough physical pool")
    if "num_pages" in case and "pool_provenance" not in case:
        if case["num_pages"] != DEFAULT_CASE["num_pages"]:
            normalized["pool_provenance"] = (
                "Explicit synthetic test pool from case config"
            )
    return normalized


def load_cases(path):
    """Load a case list or the versioned JSON envelope used by this benchmark."""
    document = json.loads(Path(path).read_text())
    if isinstance(document, dict):
        if document.get("schema_version") != 1 or set(document) != {
            "schema_version",
            "description",
            "cases",
        }:
            raise ValueError("Expected schema_version=1, description and cases")
        document = document["cases"]
    if not isinstance(document, list) or not document:
        raise ValueError("Expected a nonempty list of cases")
    cases = [validate_case(case) for case in document]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Case ids must be unique")
    return cases


def _positive_chunk(chunk_tokens):
    if type(chunk_tokens) is not int or chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be a positive integer")


def pack_fp8_po2(source, chunk_tokens=4096):
    """CPU-only pack of [...,576] BF16 into [...,656] uint8, in bounded chunks."""
    import torch

    _positive_chunk(chunk_tokens)
    if source.device.type != "cpu" or source.dtype != torch.bfloat16:
        raise ValueError("Packing requires a CPU BF16 source")
    if source.ndim < 2 or source.shape[-1] != 576:
        raise ValueError("Expected source[...,576]")
    rows = source.contiguous().reshape(-1, 576)
    packed = torch.empty((rows.shape[0], 656), dtype=torch.uint8)
    for start in range(0, rows.shape[0], chunk_tokens):
        block = rows[start : start + chunk_tokens]
        if not bool(torch.isfinite(block).all()):
            raise ValueError("Source KV must contain only finite values")
        groups = block[:, :512].float().reshape(-1, 4, 128)
        maximum = groups.abs().amax(-1)
        scales = torch.exp2(
            torch.ceil(torch.log2((maximum / FP8_MAX).clamp_min(MIN_SCALE)))
        )
        scales = torch.where(maximum == 0, torch.ones_like(scales), scales)
        quantized = (groups / scales[..., None]).clamp(-FP8_MAX, FP8_MAX)
        raw = quantized.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1, 512)
        target = packed[start : start + block.shape[0]]
        target[:, :512] = raw
        target[:, 512:528] = scales.contiguous().view(torch.uint8).reshape(-1, 16)
        target[:, 528:] = block[:, 512:].contiguous().view(torch.uint8).reshape(-1, 128)
    return packed.reshape(source.shape[:-1] + (656,))


def unpack_fp8_po2(packed, chunk_tokens=4096):
    """Independent CPU decode using standard FP8 conversion and FP32 multiply.

    Does not reuse the candidate's exponent-bit implementation. Refuses an
    arbitrary-scale packed cache rather than incorrectly accepting PR911 input.
    """
    import torch

    _positive_chunk(chunk_tokens)
    if packed.device.type != "cpu" or packed.dtype != torch.uint8:
        raise ValueError("Decoding requires a CPU uint8 packed cache")
    if packed.ndim < 2 or packed.shape[-1] != 656:
        raise ValueError("Expected packed[...,656]")
    rows = packed.contiguous().reshape(-1, 656)
    decoded = torch.empty((rows.shape[0], 576), dtype=torch.float32)
    for start in range(0, rows.shape[0], chunk_tokens):
        block = rows[start : start + chunk_tokens]
        scales = block[:, 512:528].contiguous().view(torch.float32).reshape(-1, 4)
        if not bool(torch.isfinite(scales).all() and (scales >= MIN_SCALE).all()):
            raise ValueError("FP8 scales must be finite and >= 2**-119")
        _, exponent = torch.frexp(scales)
        exact_po2 = torch.ldexp(torch.ones_like(scales), exponent - 1)
        if not torch.equal(scales, exact_po2):
            raise ValueError("FP8 scales must be exact powers of two")
        nope = block[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        nope = (nope.reshape(-1, 4, 128) * scales[..., None]).reshape(-1, 512)
        rope = block[:, 528:].contiguous().view(torch.bfloat16).float().reshape(-1, 64)
        decoded[start : start + block.shape[0], :512] = nope
        decoded[start : start + block.shape[0], 512:] = rope
    return decoded.reshape(packed.shape[:-1] + (576,))


def _tensor_evidence(cpu_tensor, device_tensor):
    import torch

    byte_view = cpu_tensor.detach().contiguous().view(-1).view(torch.uint8)
    return {
        "shape": list(device_tensor.shape),
        "dtype": str(device_tensor.dtype),
        "stride": list(device_tensor.stride()),
        "device": str(device_tensor.device),
        "sha256": hashlib.sha256(memoryview(byte_view.numpy())).hexdigest(),
        "sha256_scope": "contiguous logical CPU bytes before transfer",
    }


def make_inputs(case, kv_format, device="cpu", seed=42):
    """Create deterministic synthetic inputs; original BF16 source stays on CPU."""
    import torch

    case = validate_case(case)
    if kv_format not in ("bf16", "fp8"):
        raise ValueError("kv_format must be bf16 or fp8")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q_cpu = (
        torch.randn(
            (case["batch"], 1, 64, 576), generator=generator, dtype=torch.bfloat16
        )
        * case["amplitude"]
    )
    source = torch.empty(
        (case["num_pages"], case["page_size"], 1, 576), dtype=torch.bfloat16
    )
    source_rows = source.reshape(-1, 576)
    for start in range(0, source_rows.shape[0], 4096):
        block = source_rows[start : start + 4096]
        block.copy_(torch.randn(block.shape, generator=generator, dtype=torch.bfloat16))
        block.mul_(case["amplitude"])
    kv_cpu = source if kv_format == "bf16" else pack_fp8_po2(source)
    indices_cpu = torch.full((case["batch"], 1, case["topk"]), -1, dtype=torch.int32)
    counts = case["valid_counts"] or [case["topk"]] * case["batch"]
    sampler = random.Random(seed)
    pool = range(case["num_pages"] * case["page_size"])
    for request, count in enumerate(counts):
        indices_cpu[request, 0, :count] = torch.tensor(
            sampler.sample(pool, count), dtype=torch.int32
        )
    q, kv, indices = (x.to(device=device) for x in (q_cpu, kv_cpu, indices_cpu))
    metadata = {
        "case": case,
        "seed": seed,
        "kv_format": kv_format,
        "data_source": "synthetic",
        "generator": (
            "CPU torch BF16 normal + Python random.sample "
            "without replacement per request"
        ),
        "pool_provenance": case["pool_provenance"],
        "indices_policy": case["indices_policy"],
        "valid_counts": counts,
        "indices_semantics": (
            "physical token ids across full pool; -1 invalid suffix; "
            "no causal/request bounds"
        ),
        "source_kv_device": "cpu",
        "fp8_scale_policy": (
            "ceil power of two; minimum 2**-119; zero groups use 1"
            if kv_format == "fp8"
            else None
        ),
        "q": _tensor_evidence(q_cpu, q),
        "kv": _tensor_evidence(kv_cpu, kv),
        "indices": _tensor_evidence(indices_cpu, indices),
        "source_kv": _tensor_evidence(source, source),
    }
    return {
        "q": q,
        "kv": kv,
        "indices": indices,
        "source_kv": source,
        "metadata": metadata,
    }


def fp32_reference(inputs, scale=0.0625):
    """CPU FP32 attention on the actual cache; out FP32, LSE FP32.

    Output shapes are [B,1,H,512] and [B,H,1]. Invalid indices are masked;
    all-invalid rows return zero output and +inf LSE, matching native semantics.
    Uses normalized FP32 probabilities, not the candidate's BF16 P rounding.
    """
    import torch

    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    q = inputs["q"].detach().cpu().float()
    kv = inputs["kv"].detach().cpu()
    indices = inputs["indices"].detach().cpu()
    if q.ndim != 4 or q.shape[1] != 1 or q.shape[-1] != 576:
        raise ValueError("Expected q[B,1,H,576]")
    if indices.ndim != 3 or tuple(indices.shape[:2]) != tuple(q.shape[:2]):
        raise ValueError("Expected indices[B,1,TOPK]")
    if indices.dtype != torch.int32:
        raise ValueError("Expected INT32 indices")
    if kv.ndim != 4 or kv.shape[2] != 1:
        raise ValueError("Expected kv[pages,page_size,1,width]")
    if not (
        (kv.dtype == torch.bfloat16 and kv.shape[-1] == 576)
        or (kv.dtype == torch.uint8 and kv.shape[-1] == 656)
    ):
        raise ValueError("Expected BF16/576 or packed uint8/656 KV")
    flat = kv.reshape(-1, kv.shape[-1])
    out = torch.zeros(q.shape[:-1] + (512,), dtype=torch.float32)
    lse = torch.full((q.shape[0], q.shape[2], 1), float("inf"), dtype=torch.float32)
    for request in range(q.shape[0]):
        ids = indices[request, 0].to(torch.int64)
        ids = ids[(ids >= 0) & (ids < flat.shape[0])]
        if not ids.numel():
            continue
        selected = flat[ids]
        values = (
            unpack_fp8_po2(selected) if kv.dtype == torch.uint8 else selected.float()
        )
        scores = (q[request, 0] @ values.T) * scale
        out[request, 0] = torch.softmax(scores, dim=-1) @ values[:, :512]
        lse[request, :, 0] = torch.logsumexp(scores, dim=-1)
    return out, lse
