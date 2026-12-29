# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Shared V4 composition workloads and an independent, qualified vLLM baseline.

This module is also imported by filename by the NVIDIA collector and its NCU
subprocess. It deliberately never imports FlagGems-vllm or its plugin.
"""

import hashlib
import importlib
import re
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch

OP_NAME = "insert_context_kv"
DTYPES = [torch.bfloat16]
IS_INPLACE = True
MUTATED_INPUTS = ("cache_backing",)
WARMUP = 5
SAMPLES = 25
TIMING_PROTOCOL = "no-graph-device-event-reset-outside-5warmup-25sample-median"
CORRECTNESS_PROTOCOL = "written-v4-rope-bf16-1ulp-all-other-bytes-exact"
REFERENCE_API = "vllm.models.deepseek_v4.nvidia.dspark._insert_context_kv"
REFERENCE_KIND = "vllm-independent-device-leaf-composition-v4"
REFERENCE_COMMIT = "6a80b7463115e204c2990a122ab9277beee1c6f2"
NATIVE_SYMBOL = "ops.insert_context_kv"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_PROVENANCE = {}
NATIVE_REASONS = {}
_NATIVE_OPS = {}
_NATIVE_ABI = {}
_QUALIFICATION = {}
_RESOLVED_DEVICE = None

HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM
NUM_HEADS = 8
PADDED_HEADS = 64
EPS = 1e-6
KV_SCALE = 0.7
Q_SCALE_INV = 1.0
INPUT_SEED = 20261210
FORMATS = ("bf16", "fp8", "v4")
LEAF_NAMES = {
    "bf16": "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fp8": "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "v4": "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
}

# The composition benchmark intentionally measures the complete four-argument
# wrapper.  These counts are kept here so every performance record states the
# coverage boundary instead of implying that the leaf grids are reused.
LEAF_CASE_COUNTS = {"bf16": 10, "fp8": 22, "v4": 22}


def coverage_summary():
    """Return the workload coverage contract recorded by the benchmark."""
    composition = grid()
    return {
        "composition_cases": len(composition),
        "composition_by_format": {
            fmt: sum(row["format"] == fmt for row in composition) for fmt in FORMATS
        },
        "leaf_case_counts": dict(LEAF_CASE_COUNTS),
        "shared_token_counts": {fmt: [1, 1024] for fmt in FORMATS},
        "exact_shape_matches": 0,
        "comparison_rule": (
            "token intersection is coverage-only; latency comparison requires "
            "matching block, heads, slot/position mapping and cache layout"
        ),
    }


def grid():
    # The collector probes the first row before consulting unsupported_reason.
    return [
        {"format": fmt, "tokens": tokens, "block_size": block}
        for fmt in FORMATS
        for tokens, block in ((1, 64), (65, 64), (1024, 256))
    ]


def _dimensions(binding, dtype):
    if dtype not in DTYPES:
        raise ValueError(f"unsupported input dtype {dtype}")
    fmt, n, block = binding["format"], binding["tokens"], binding["block_size"]
    if fmt not in FORMATS or n < 0 or block <= 0:
        raise ValueError(f"invalid V4 composition workload: {binding!r}")
    pages = (n + block - 1) // block + 2
    record = {"bf16": 1024, "fp8": 512, "v4": 584}[fmt]
    return fmt, n, block, pages, record


def key_shape(binding):
    return "dspark_v4_{format}_t{tokens}_b{block_size}_h8".format(**binding)


def config(binding, dtype):
    fmt, n, block, pages, record = _dimensions(binding, dtype)
    return {
        "format": fmt,
        "input_dtype": str(dtype),
        "kv_shape": [n, HEAD_DIM],
        "kv_stride": [HEAD_DIM, 1],
        "cos_sin_shape": [n + 32, ROPE_DIM],
        "cos_sin_dtype": "torch.float32",
        "index_dtype": "torch.int64",
        "cache_block_size": block,
        "cache_pages": pages,
        "record_bytes": record,
        "page_stride_bytes": block * record,
        "cache_dtype": {
            "bf16": "torch.bfloat16",
            "fp8": "torch.float8_e4m3fn",
            "v4": "torch.uint8",
        }[fmt],
        "cache_layout": "contiguous pages; V4 scales follow all token data in each page",
        "n_local_heads": NUM_HEADS,
        "head_dim": HEAD_DIM,
        "padded_heads": PADDED_HEADS,
        "eps": EPS,
        "kv_scale": KV_SCALE,
        "q_scale_inv": Q_SCALE_INV,
        "scale_shape": [1],
        "scale_dtype": "torch.float32",
        "initial_byte": 0x5A,
        "slots": "unique shuffled slots across all pages except final reserved page",
        "positions": "(17 * token + 23) modulo (tokens + 32)",
        "input_seed": INPUT_SEED,
        "mutation": ["cache_backing"],
        "returns": None,
        "timing_protocol": TIMING_PROTOCOL,
        "correctness_protocol": CORRECTNESS_PROTOCOL,
        "reference": {
            "api": REFERENCE_API,
            "kind": REFERENCE_KIND,
            "source_commit": REFERENCE_COMMIT,
        },
    }


def build_inputs(binding, dtype, device, *, qualify_native=True):
    """Return the four public arguments and a whole-storage restore alias.

    Reference qualification runs outside event/profile ranges. Benchmarks that
    also measure candidate-only rows use qualify_native=False and explicitly
    call qualify_native() for their independent reference inputs.
    """
    fmt, n, block, pages, record = _dimensions(binding, dtype)
    gen = torch.Generator(device="cpu").manual_seed(INPUT_SEED)
    kv = torch.randn((n, HEAD_DIM), dtype=dtype, generator=gen).to(device)
    positions = ((17 * torch.arange(n) + 23) % (n + 32)).to(device)
    slots = torch.randperm((pages - 1) * block, generator=gen)[:n].to(device)
    freq = 10000.0 ** (-torch.arange(0, ROPE_DIM, 2).float() / ROPE_DIM)
    angles = torch.arange(n + 32).float()[:, None] * freq
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).to(device)
    backing = torch.full((pages, block * record), 0x5A, dtype=torch.uint8).to(device)
    cache_dtype = {
        "bf16": torch.bfloat16,
        "fp8": torch.float8_e4m3fn,
        "v4": torch.uint8,
    }[fmt]
    cache = backing.view(cache_dtype)
    attn = SimpleNamespace(
        swa_cache_layer=SimpleNamespace(kv_cache=cache, block_size=block),
        rotary_emb=SimpleNamespace(cos_sin_cache=table),
        n_local_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        padded_heads=PADDED_HEADS,
        eps=EPS,
        _flashinfer_fp8_kv_scale=torch.tensor([KV_SCALE], dtype=torch.float32).to(
            device
        ),
        _flashinfer_fp8_q_scale_inv=torch.tensor([Q_SCALE_INV], dtype=torch.float32).to(
            device
        ),
    )
    args = (attn, kv, positions, slots)
    kwargs = {"cache_backing": backing}
    if qualify_native and torch.device(device).type != "cpu":
        reason = globals()["qualify_native"](binding, dtype, device, args, kwargs)
        if reason:
            raise RuntimeError(reason)
    return args, kwargs


def _fma32(x, y, addend):
    # Round-to-odd at the FP64 step preserves exact FP32 fmaf midpoint direction.
    product, addend = x.double() * y.double(), addend.double()
    total = product + addend
    part = total - product
    error = (product - (total - part)) + (addend - part)
    bits = total.view(torch.int64)
    odd = torch.isfinite(total) & (error != 0) & ((bits & 1) == 0)
    step = torch.where((total < 0) == (error < 0), 1, -1)
    return torch.where(odd, bits + step, bits).view(torch.float64).float()


def rope_reference(kv, positions, table):
    """Independent CPU FP32 rotation; no candidate or installed vLLM calls."""
    x = kv.detach().cpu().float()
    cos, sin = table.detach().cpu()[positions.detach().cpu()].chunk(2, dim=-1)
    even, odd = x[:, NOPE_DIM::2], x[:, NOPE_DIM + 1 :: 2]
    tail = torch.stack(
        (_fma32(even, cos, -(odd * sin)), _fma32(even, sin, odd * cos)), dim=-1
    ).flatten(-2)
    return torch.cat((x[:, :NOPE_DIM], tail), dim=-1)


def _e4m3_bytes(values):
    return values.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def cpu_insert_context_kv(attn, kv, positions, slot_mapping, *, cache_backing):
    """Return expected complete CPU byte backing, including every unwritten slot."""
    expected = cache_backing.detach().cpu().clone()
    slots = slot_mapping.detach().cpu()
    live = slots >= 0
    if not live.any():
        return expected
    slots = slots[live]
    values = rope_reference(
        kv[: live.numel()][live.to(kv.device)],
        positions[: live.numel()][live.to(positions.device)],
        attn.rotary_emb.cos_sin_cache,
    )
    cache = attn.swa_cache_layer.kv_cache
    block = attn.swa_cache_layer.block_size
    if cache.dtype == torch.uint8:
        groups = values[:, :NOPE_DIM].unflatten(-1, (-1, 64))
        amax = groups.abs().amax(-1).double().clamp_min(1e-4)
        exponent = (amax / 448.0).log2().ceil().float()
        quant = _e4m3_bytes(groups * torch.pow(2.0, -exponent).unsqueeze(-1)).flatten(1)
        data = torch.cat((quant, values[:, NOPE_DIM:].bfloat16().view(torch.uint8)), -1)
        scales = torch.cat(
            (
                (exponent + 127).byte(),
                torch.zeros((slots.numel(), 1), dtype=torch.uint8),
            ),
            -1,
        )
    elif cache.dtype == torch.bfloat16:
        data = values.bfloat16().view(torch.uint8)
    elif cache.dtype == torch.float8_e4m3fn:
        scale = attn._flashinfer_fp8_kv_scale.detach().cpu()
        data = _e4m3_bytes(values * scale.reciprocal())
    else:
        raise ValueError(f"unsupported V4 cache dtype {cache.dtype}")
    for index, slot in enumerate(slots.tolist()):
        page, row = divmod(slot, block)
        offset = row * data.shape[1]
        expected[page, offset : offset + data.shape[1]] = data[index]
        if cache.dtype == torch.uint8:
            start = block * 576 + row * 8
            expected[page, start : start + 8] = scales[index]
    return expected


def assert_cache_matches(attn, slot_mapping, actual_backing, expected_backing):
    """Check storage exactly, except written V4 BF16 RoPE values within 1 ULP.

    vLLM 6a80b746 tests/kernels/test_fused_deepseek_v4_qnorm_rope_kv_insert.py
    permits one BF16 ULP for RoPE rounding. FP8 bytes, scales, padding and every
    unwritten byte remain exact. Nonfinite values must retain identical bits.
    Backings must be the tightly packed 2-D byte pages from build_inputs().
    Guarded/model-layout unit tests check their full storage independently.
    This is a CPU validator, never part of the production or timed path.
    """
    actual = actual_backing.detach().cpu()
    expected = expected_backing.detach().cpu()
    assert actual.dtype == expected.dtype == torch.uint8
    assert actual.shape == expected.shape
    if attn.swa_cache_layer.kv_cache.dtype != torch.uint8:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return
    block = attn.swa_cache_layer.block_size
    assert actual.dim() == 2 and actual.shape[1] == block * 584
    slots = slot_mapping.detach().cpu()
    slots = slots[slots >= 0].unique()
    pages, rows = slots // block, slots % block
    offsets = rows[:, None] * 576 + NOPE_DIM + torch.arange(ROPE_DIM * 2)
    observed_bytes = actual[pages[:, None], offsets]
    reference_bytes = expected[pages[:, None], offsets]
    observed = observed_bytes.contiguous().view(torch.bfloat16)
    reference = reference_bytes.contiguous().view(torch.bfloat16)

    def ordered_bits(value):
        bits = value.view(torch.int16).to(torch.int64) & 0xFFFF
        return torch.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)

    distance = (ordered_bits(observed) - ordered_bits(reference)).abs()
    finite = torch.isfinite(observed) & torch.isfinite(reference)
    valid = (distance == 0) | (finite & (distance <= 1))
    assert (
        valid.all()
    ), "written V4 RoPE BF16 differs by more than 1 ULP or changes nonfinite bits"
    # Mask only already-validated written BF16 bytes, never whole tokens/pages.
    strict = actual.clone()
    strict[pages[:, None], offsets] = reference_bytes
    torch.testing.assert_close(strict, expected, rtol=0, atol=0)


def _resolve_native(device="cuda"):
    global _RESOLVED_DEVICE, NATIVE_UNAVAILABLE_REASON
    device_type = torch.device(device).type
    if _RESOLVED_DEVICE == device_type:
        return
    _RESOLVED_DEVICE = device_type
    _QUALIFICATION.clear()
    _NATIVE_OPS.clear()
    _NATIVE_ABI.clear()
    NATIVE_REASONS.clear()
    NATIVE_PROVENANCE.clear()
    dispatch_key = torch._C._dispatch_key_for_device(device_type)
    extensions, bootstrap_modules, errors = [], [], []
    # The leaf baselines load vLLM custom operators through this module. Some
    # vendor wheels do not ship the CUDA-only ``vllm._C`` module, while their
    # backend extension still registers ``torch.ops._C`` operators correctly.
    for name in ("vllm._custom_ops", "vllm._C_stable_libtorch", "vllm._C"):
        try:
            module = importlib.import_module(name)
            origin = getattr(module, "__file__", None)
            if not origin:
                origin = getattr(getattr(module, "__spec__", None), "origin", None)
            if origin and Path(origin).suffix in (".so", ".pyd", ".dylib"):
                binary = Path(origin).resolve()
                digest = hashlib.sha256()
                with binary.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                extensions.append({"path": str(binary), "sha256": digest.hexdigest()})
            else:
                bootstrap_modules.append({"module": name, "origin": origin})
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    for fmt, name in LEAF_NAMES.items():
        identity = {
            "kind": REFERENCE_KIND,
            "symbol": f"_C::{name}",
            "device_type": device_type,
            "dispatch_key": dispatch_key,
        }
        NATIVE_PROVENANCE[fmt] = identity
        try:
            if not extensions and not bootstrap_modules:
                raise RuntimeError("; ".join(errors))
            op = getattr(torch.ops._C, name).default
            schema = op._schema
            names = [arg.name for arg in schema.arguments]
            # The V4 native operator has two positional ABIs in supported
            # vLLM releases. The legacy ABI omits q_head_padded, while the
            # newer ABI includes it and may call the first input q_in.
            first_q = "q_in" if fmt == "v4" and names[:1] == ["q_in"] else "q"
            expected = [first_q, "kv"]
            if fmt == "fp8":
                expected += ["q_fp8"]
            expected += ["k_cache", "slot_mapping", "position_ids", "cos_sin_cache"]
            if fmt == "v4":
                v4_tail = ["q_head_padded", "eps", "cache_block_size"]
                legacy_v4_tail = ["eps", "cache_block_size"]
                if names[: len(expected) + len(v4_tail)] == expected + v4_tail:
                    expected += v4_tail
                    _NATIVE_ABI[fmt] = "q_head_padded"
                elif (
                    names[: len(expected) + len(legacy_v4_tail)]
                    == expected + legacy_v4_tail
                ):
                    expected += legacy_v4_tail
                    _NATIVE_ABI[fmt] = "legacy"
                else:
                    raise ValueError(f"unexpected native schema: {schema}")
            else:
                expected += {
                    "bf16": ["eps", "cache_block_size"],
                    "fp8": [
                        "fp8_scale",
                        "q_fp8_scale_inv",
                        "eps",
                        "cache_block_size",
                    ],
                }[fmt]
            if names[: len(expected)] != expected:
                raise ValueError(f"unexpected native schema: {schema}")
            extras = schema.arguments[len(expected) :]
            if any(not arg.has_default_value() for arg in extras):
                raise ValueError(f"native has required extra arguments: {schema}")
            if any(arg.kwarg_only for arg in schema.arguments[: len(expected)]):
                raise ValueError(f"native positional ABI differs: {schema}")
            table = torch._C._dispatch_dump_table(identity["symbol"])
            registration = next(
                (
                    line
                    for line in table.splitlines()
                    if line.startswith(f"{dispatch_key}:")
                ),
                "",
            )
            forbidden = (
                "fallback",
                "flaggems",
                "flag_gems",
                "vllm-plugin-fl",
                "vllm_fl/",
                "/dev/null",
                "[python]",
            )
            binary_source = re.search(
                r"registered at .+\.(?:cpp|cc|cxx|c|cu|hip|mu):\d+ \[kernel\]$",
                registration,
            )
            if not binary_source or any(
                mark in registration.lower() for mark in forbidden
            ):
                raise ValueError(
                    f"no verified independent {dispatch_key} binary kernel: {registration}"
                )
            identity.update(
                version=version("vllm"),
                schema=str(schema),
                abi=_NATIVE_ABI.get(fmt, "current"),
                registration=registration,
                binaries=extensions,
                bootstrap_modules=bootstrap_modules,
            )
            _NATIVE_OPS[fmt] = op
            NATIVE_REASONS[fmt] = None
        except Exception as exc:
            NATIVE_REASONS[fmt] = f"{type(exc).__name__}: {exc}"
    NATIVE_UNAVAILABLE_REASON = (
        "; ".join(
            f"{fmt}: {reason}" for fmt, reason in NATIVE_REASONS.items() if reason
        )
        or None
    )


def _native_composition(attn, kv, positions, slot_mapping, *, cache_backing=None):
    """Mirror the V4 model's complete call using independently registered leaves."""
    if kv.shape[0] == 0:
        return None
    _resolve_native(kv.device)
    cache = attn.swa_cache_layer.kv_cache
    block = attn.swa_cache_layer.block_size
    fmt = {torch.bfloat16: "bf16", torch.float8_e4m3fn: "fp8", torch.uint8: "v4"}[
        cache.dtype
    ]
    op = _NATIVE_OPS.get(fmt)
    if op is None:
        raise RuntimeError(NATIVE_REASONS.get(fmt, f"no independent native for {fmt}"))
    q = torch.zeros(
        (kv.shape[0], attn.n_local_heads, attn.head_dim),
        dtype=kv.dtype,
        device=kv.device,
    )
    table = attn.rotary_emb.cos_sin_cache
    if fmt == "v4":
        args = [
            q,
            kv,
            cache.view(cache.shape[0], -1),
            slot_mapping,
            positions,
            table,
        ]
        if _NATIVE_ABI[fmt] == "q_head_padded":
            args.append(attn.padded_heads)
        args.extend((attn.eps, block))
        op(*args)
    elif fmt == "bf16":
        op(
            q,
            kv,
            cache.view(cache.shape[0], block, attn.head_dim),
            slot_mapping,
            positions,
            table,
            attn.eps,
            block,
        )
    else:
        q_fp8 = torch.zeros_like(q, dtype=torch.float8_e4m3fn)
        op(
            q,
            kv,
            q_fp8,
            cache.view(cache.shape[0], block, attn.head_dim),
            slot_mapping,
            positions,
            table,
            attn._flashinfer_fp8_kv_scale,
            attn._flashinfer_fp8_q_scale_inv,
            attn.eps,
            block,
        )
    return None


def native(device="cuda"):
    """One collector callable handles all formats; missing leaves stay per-format."""
    _resolve_native(device)
    return _native_composition if _NATIVE_OPS else None


def qualify_native(binding, dtype, device, args=None, kwargs=None):
    """Qualify outputs, read-only inputs, alias and idempotence outside timing."""
    _resolve_native(device)
    key = (key_shape(binding), str(dtype), str(device))
    if key in _QUALIFICATION:
        return _QUALIFICATION[key]
    reason = NATIVE_REASONS.get(binding["format"])
    if reason:
        return reason
    device_type = torch.device(device).type
    device_runtime = getattr(torch, device_type, None)
    if device_type == "cpu" or not callable(
        getattr(device_runtime, "synchronize", None)
    ):
        return f"native device synchronization is unavailable: device={device}"
    if args is None:
        args, kwargs = build_inputs(binding, dtype, device, qualify_native=False)
    attn, kv, positions, slots = args
    backing = kwargs["cache_backing"]
    initial = backing.clone()
    cache = attn.swa_cache_layer.kv_cache
    readonly = (
        kv,
        positions,
        slots,
        attn.rotary_emb.cos_sin_cache,
        attn._flashinfer_fp8_kv_scale,
        attn._flashinfer_fp8_q_scale_inv,
    )
    snapshots = [value.detach().cpu().clone().view(torch.uint8) for value in readonly]
    identity = (cache.data_ptr(), cache.shape, cache.stride(), backing.data_ptr())
    try:
        if (
            cache.data_ptr() != backing.data_ptr()
            or cache.numel() * cache.element_size() != backing.numel()
        ):
            raise AssertionError(
                "cache_backing must alias the complete cache allocation"
            )
        expected = cpu_insert_context_kv(*args, **kwargs)
        for _ in range(2):
            if _native_composition(*args, **kwargs) is not None:
                raise AssertionError("native composition must return None")
            device_runtime.synchronize(device)
            assert_cache_matches(attn, slots, backing, expected)
            if (
                cache.data_ptr(),
                cache.shape,
                cache.stride(),
                backing.data_ptr(),
            ) != identity or attn.swa_cache_layer.kv_cache is not cache:
                raise AssertionError("native changed the cache alias or metadata")
            for value, snapshot in zip(readonly, snapshots):
                torch.testing.assert_close(
                    value.detach().cpu().view(torch.uint8), snapshot, rtol=0, atol=0
                )
        reason = None
    except Exception as exc:
        reason = f"native {binding['format']} qualification failed: {type(exc).__name__}: {exc}"
    finally:
        backing.copy_(initial)
        device_runtime.synchronize(device)
    _QUALIFICATION[key] = reason
    return reason


def unsupported_reason(binding, dtype):
    try:
        _dimensions(binding, dtype)
    except ValueError as exc:
        return str(exc)
    _resolve_native()
    reason = NATIVE_REASONS.get(binding["format"])
    if reason:
        return reason
    if not torch.cuda.is_available():
        return "independent CUDA native is unavailable on this host"
    return qualify_native(binding, dtype, "cuda")
