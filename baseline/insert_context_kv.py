# SPDX-License-Identifier: Apache-2.0
"""Workloads, CPU byte reference and installed vLLM baseline for DSpark KV insertion."""

import hashlib
import importlib
import math
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Optional

import torch
from packaging.version import InvalidVersion, Version

OP_NAME = "insert_context_kv"
DTYPES = [torch.bfloat16]
IS_INPLACE = True
MUTATED_INPUTS = (1,)  # k_cache
WARMUP = 5
SAMPLES = 25
TIMING_PROTOCOL = "no-graph-device-event-reset-outside-5warmup-25sample-median"
NATIVE_SYMBOL = "_C::fused_deepseek_v4_kv_rope_insert"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_PROVENANCE = None

HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM


@dataclass
class InsertCase:
    kv: torch.Tensor
    backing: torch.Tensor
    slot_mapping: torch.Tensor
    position_ids: torch.Tensor
    cos_sin_cache: torch.Tensor
    cache_block_size: int
    fp8_scale: Optional[torch.Tensor]
    cache_format: str

    @property
    def kv_mxfp8(self):
        return self.cache_format == "v41"

    @property
    def k_cache(self):
        dtype, width = {
            "bf16": (torch.bfloat16, 512),
            "fp8": (torch.float8_e4m3fn, 512),
            "v4": (torch.uint8, 584),
            "v41": (torch.uint8, 528),
        }[self.cache_format]
        typed_backing = self.backing.view(dtype)
        return typed_backing.as_strided(
            (self.backing.shape[0], self.cache_block_size, width),
            (typed_backing.stride(0), width, 1),
        )

    def to(self, device):
        return replace(
            self,
            kv=self.kv.to(device),
            backing=self.backing.to(device),
            slot_mapping=self.slot_mapping.to(device),
            position_ids=self.position_ids.to(device),
            cos_sin_cache=self.cos_sin_cache.to(device),
            fp8_scale=None if self.fp8_scale is None else self.fp8_scale.to(device),
        )

    def arguments(self):
        return (
            self.kv,
            self.k_cache,
            self.slot_mapping,
            self.position_ids,
            self.cos_sin_cache,
            self.cache_block_size,
            self.fp8_scale,
            self.kv_mxfp8,
        )


def rope_reference(kv, position_ids, cos_sin_cache):
    """Interleaved rotation with one rounded product followed by fused arithmetic."""
    original = kv.float()
    cos, sin = cos_sin_cache[position_ids].split(32, dim=-1)
    tail = original[:, NOPE_DIM:].reshape(-1, 32, 2)
    even, odd = tail.unbind(-1)
    # Use FP64 to model an FP32 fused multiply-add without relying on host ISA.
    new_even = (even.double() * cos.double() - (odd * sin).double()).float()
    new_odd = (even.double() * sin.double() + (odd * cos).double()).float()
    return torch.cat(
        (original[:, :NOPE_DIM], torch.stack((new_even, new_odd), -1).flatten(1)),
        dim=-1,
    )


def _e4m3_bytes(values):
    clamped = torch.where(values.isnan(), -448.0, values).clamp(-448, 448)
    return clamped.to(torch.float8_e4m3fn).view(torch.uint8)


def _quant_groups(values, group_size):
    groups = values.unflatten(-1, (-1, group_size))
    magnitudes = groups.abs().nan_to_num(posinf=float("inf"))
    amax = magnitudes.amax(dim=-1).double().clamp_min(1.0e-4)
    exponent = (amax / 448.0).log2().ceil().float()
    inv = torch.pow(2.0, -exponent).unsqueeze(-1)
    return _e4m3_bytes(groups * inv).flatten(1), (exponent + 127).clamp(0, 255).byte()


def cpu_insert_context_kv(case):
    """Return complete expected backing storage, including inter-page padding."""
    backing = case.backing.clone()
    live = case.slot_mapping >= 0
    slots = case.slot_mapping[live]
    if not slots.numel():
        return backing
    rows = case.slot_mapping.numel()
    transformed = rope_reference(
        case.kv[:rows][live], case.position_ids[:rows][live], case.cos_sin_cache
    )

    if case.cache_format == "v4":
        quant, scales = _quant_groups(transformed[:, :NOPE_DIM], 64)
        rope = transformed[:, NOPE_DIM:].to(torch.bfloat16).view(torch.uint8)
        data = torch.cat((quant, rope), dim=-1)
        scales = torch.cat((scales, torch.zeros_like(scales[:, :1])), dim=-1)
    elif case.cache_format == "v41":
        quant, scales = _quant_groups(transformed.to(torch.bfloat16).float(), 32)
        data = torch.cat((quant, scales), dim=-1)
    elif case.cache_format == "fp8":
        scale = case.fp8_scale.item()
        if math.isfinite(scale) and abs(scale) >= 2.0**126:
            # Round the subnormal FP32 reciprocal to units of 2**-149.
            # Keep it in FP64 so a host flushing subnormals still models the
            # FP32 multiply before the final FP8 quantization.
            units = round(2.0**149 / scale)
            scaled = (transformed.double() * (units * 2.0**-149)).float()
        else:
            scaled = transformed * case.fp8_scale.reciprocal()
        data = _e4m3_bytes(scaled)
    else:
        data = transformed.to(torch.bfloat16).view(torch.uint8)

    for index, slot in enumerate(slots.tolist()):
        page, row = divmod(slot, case.cache_block_size)
        offset = row * data.shape[1]
        backing[page, offset : offset + data.shape[1]] = data[index]
        if case.cache_format == "v4":
            scale_offset = case.cache_block_size * 576 + row * 8
            backing[page, scale_offset : scale_offset + 8] = scales[index]
    return backing


def make_case(
    cache_format,
    *,
    tokens=17,
    pages=3,
    block_size=8,
    padding=16,
    skip_slots=False,
    quadrant=False,
):
    """Build deterministic sparse or dense insertions into shuffled cache pages."""
    generator = torch.Generator().manual_seed(20261124)
    kv = torch.randn((tokens, HEAD_DIM), generator=generator).bfloat16()
    if quadrant:
        angles = torch.arange(32).remainder(4)
        cos = torch.tensor([1.0, 0.0, -1.0, 0.0])[angles].expand(tokens + 1, -1)
        sin = torch.tensor([0.0, 1.0, 0.0, -1.0])[angles].expand(tokens + 1, -1)
    else:
        angles = torch.randn((tokens + 1, 32), generator=generator)
        cos, sin = angles.cos(), angles.sin()
    cos_sin = torch.cat((cos, sin), dim=-1)
    positions = torch.randperm(tokens + 1, generator=generator)[:tokens]
    pages = max(pages, (tokens + block_size - 1) // block_size + 1)
    slots = torch.randperm(pages * block_size, generator=generator)[:tokens]
    if skip_slots:
        slots = slots[:-2]
        slots[::4] = -1
        positions[: slots.numel()][slots < 0] = -999
    width = {"bf16": 1024, "fp8": 512, "v4": 584, "v41": 528}[cache_format]
    backing = torch.full((pages, block_size * width + padding), 0x5A, dtype=torch.uint8)
    scale = torch.tensor(0.7, dtype=torch.float32) if cache_format == "fp8" else None
    return InsertCase(
        kv, backing, slots, positions, cos_sin, block_size, scale, cache_format
    )


def grid():
    return [
        {"format": fmt, "tokens": tokens, "block_size": block}
        for fmt in ("bf16", "fp8", "v4", "v41")
        for tokens in (1, 17, 255, 1024)
        for block in (64, 256)
    ]


def key_shape(binding):
    return "{format}_t{tokens}_b{block_size}".format(**binding)


def config(binding, dtype):
    if dtype != torch.bfloat16:
        raise ValueError("insert_context_kv expects BF16 input")
    fmt = binding["format"]
    tokens = binding["tokens"]
    block = binding["block_size"]
    record_bytes = {"bf16": 1024, "fp8": 512, "v4": 584, "v41": 528}[fmt]
    pages = max(3, (tokens + block - 1) // block + 1)
    return {
        "format": fmt,
        "input_dtype": str(dtype),
        "kv_shape": [tokens, HEAD_DIM],
        "kv_stride": [HEAD_DIM, 1],
        "cos_sin_shape": [tokens + 1, ROPE_DIM],
        "cache_block_size": block,
        "cache_pages": pages,
        "record_bytes": record_bytes,
        "page_stride_bytes": block * record_bytes + 16,
        "layout": {
            "bf16": "BF16 full cache",
            "fp8": "E4M3FN full cache",
            "v4": "576 data bytes per row, 8 scale bytes per row at page end",
            "v41": "512 E4M3FN bytes followed by 16 scales in each row",
        }[fmt],
        "initial_byte": 0x5A,
        "fp8_scale": 0.7 if fmt == "fp8" else None,
        "slots": "unique shuffled slots, no padding tokens",
        "positions": "shuffled without replacement",
        "input_seed": 20261124,
        "timing_protocol": TIMING_PROTOCOL,
    }


def v41_layout_reason(cache_format, vllm_version):
    if cache_format != "v41":
        return None
    try:
        installed = Version(vllm_version or "")
    except InvalidVersion:
        return "cannot identify the installed vLLM V4.1 cache layout"
    if installed < Version("0.32.1rc0"):
        return f"vLLM {installed} uses the older page-end V4.1 scale layout"
    return None


def _native_schema_matches(schema):
    positional_arguments = (
        ("kv", "Tensor"),
        ("k_cache", "Tensor"),
        ("slot_mapping", "Tensor"),
        ("position_ids", "Tensor"),
        ("cos_sin_cache", "Tensor"),
        ("cache_block_size", "int"),
        ("fp8_scale", "Optional[Tensor]"),
        ("kv_mxfp8", "bool"),
    )
    return (
        tuple((arg.name, str(arg.type)) for arg in schema.arguments)
        == positional_arguments
        and not any(arg.kwarg_only for arg in schema.arguments)
        and not schema.returns
        and tuple(
            i
            for i, arg in enumerate(schema.arguments)
            if arg.alias_info is not None and arg.alias_info.is_write
        )
        == MUTATED_INPUTS
    )


def resolve_native(dispatch_key):
    """Identify the installed vLLM binary and the actual device dispatcher entry."""
    identity = {"kind": "installed vllm", "dispatch_key": dispatch_key}
    try:
        identity["version"] = version("vllm")
        errors = []
        # Modern wheels register the _C namespace from _C_stable_libtorch.
        for module in ("vllm._C_stable_libtorch", "vllm._C"):
            try:
                extension = importlib.import_module(module)
                binary = Path(extension.__file__).resolve()
                if not binary.name.endswith((".so", ".pyd", ".dylib")):
                    raise ValueError(f"{module} is not a compiled extension")
                op = torch.ops._C.fused_deepseek_v4_kv_rope_insert.default
                break
            except (ImportError, AttributeError, OSError, ValueError) as exc:
                errors.append(f"{module}: {exc}")
        else:
            raise RuntimeError("; ".join(errors))
        if not _native_schema_matches(op._schema):
            raise ValueError(f"unexpected native schema: {op._schema}")
        table = torch._C._dispatch_dump_table(NATIVE_SYMBOL)
        registration = next(
            (s for s in table.splitlines() if s.startswith(dispatch_key + ":")), ""
        )
        markers = (
            "fallback",
            "flaggems",
            "flag_gems",
            "vllm-plugin-fl",
            "vllm_fl/",
            "/dev/null",
            "[python]",
        )
        if "[kernel]" not in registration or any(
            marker in registration.lower() for marker in markers
        ):
            raise ValueError(f"no independent {dispatch_key} kernel: {registration}")
        digest = hashlib.sha256()
        with binary.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        identity.update(
            binary=str(binary),
            binary_sha256=digest.hexdigest(),
            schema=str(op._schema),
            registration=registration,
        )
        return op, identity, None
    except Exception as exc:
        return None, identity, f"{type(exc).__name__}: {exc}"


def native():
    """Resolve the NVIDIA collector's device implementation."""
    global NATIVE_PROVENANCE, NATIVE_UNAVAILABLE_REASON
    op, NATIVE_PROVENANCE, NATIVE_UNAVAILABLE_REASON = resolve_native("CUDA")
    if op is not None:
        print("insert_context_kv native:", NATIVE_PROVENANCE)
    return op


def unsupported_reason(binding, dtype):
    if dtype not in DTYPES:
        return f"unsupported input dtype {dtype}"
    if NATIVE_PROVENANCE is None:
        native()
    if NATIVE_UNAVAILABLE_REASON:
        return NATIVE_UNAVAILABLE_REASON
    return v41_layout_reason(binding["format"], NATIVE_PROVENANCE.get("version"))


def build_inputs(binding, dtype, device):
    """Qualify the actual kernel outside the collector's event and NCU intervals."""
    if dtype not in DTYPES:
        raise ValueError(f"unsupported input dtype {dtype}")
    cpu = make_case(
        binding["format"], tokens=binding["tokens"], block_size=binding["block_size"]
    )
    actual = cpu.to(device)
    if torch.device(device).type == "cuda":
        reason = unsupported_reason(binding, dtype)
        if reason:
            raise ValueError(reason)
        op = torch.ops._C.fused_deepseek_v4_kv_rope_insert.default
        expected = cpu_insert_context_kv(cpu)
        if op(*actual.arguments()) is not None:
            raise AssertionError("native insert_context_kv must return None")
        torch.testing.assert_close(actual.backing.cpu(), expected, rtol=0, atol=0)
        for name in (
            "kv",
            "slot_mapping",
            "position_ids",
            "cos_sin_cache",
            "fp8_scale",
        ):
            observed = getattr(actual, name)
            if observed is not None:
                torch.testing.assert_close(
                    observed.cpu().reshape(-1).view(torch.uint8),
                    getattr(cpu, name).reshape(-1).view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
        actual.backing.copy_(cpu.backing)
    return actual.arguments(), {}
