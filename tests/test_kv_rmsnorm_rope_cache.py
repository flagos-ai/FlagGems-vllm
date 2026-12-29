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

"""Accuracy, edge-case, and version-dispatch tests for kv_rmsnorm_rope_cache.

Covers Ascend NPU (against ``torch_npu.npu_kv_rmsnorm_rope_cache`` and FP32
PyTorch reference), Hygon DCU (against the DTK ``aten::fuse_rmsnorm`` composite
and FP32 PyTorch reference), and generic CUDA GPUs. Also exports the 22-case
benchmark suite and helpers shared with
``benchmark/test_kv_rmsnorm_rope_cache_perf.py``.
"""

from __future__ import annotations

import ast
import builtins
import collections
import importlib
import inspect
import math
import os
import re
from pathlib import Path

import pytest
import torch

import flaggems_vllm

from . import conftest as cfg

try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except (ImportError, AttributeError):
    torch_npu = None
    _NPU_AVAILABLE = False

_CUDA_AVAILABLE = torch.cuda.is_available()
_IS_ASCEND = flaggems_vllm.vendor_name == "ascend" and _NPU_AVAILABLE
_IS_HYGON = flaggems_vllm.vendor_name == "hygon" and _CUDA_AVAILABLE
_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"
_OP_AVAILABLE = (_IS_ASCEND or _IS_HYGON or _IS_ENFLAME) and hasattr(
    flaggems_vllm, "kv_rmsnorm_rope_cache"
)
_ASCEND_OR_HYGON_ONLY = pytest.mark.skipif(
    not (_IS_ASCEND or _IS_HYGON),
    reason="requires an Ascend NPU or Hygon DCU backend",
)
_ENFLAME_ONLY = pytest.mark.skipif(
    not _IS_ENFLAME,
    reason="requires an Enflame GCU backend",
)

pytestmark = pytest.mark.skipif(
    not _OP_AVAILABLE,
    reason=(
        "kv_rmsnorm_rope_cache tests require an Ascend NPU, Hygon DCU, "
        "or Enflame GCU backend"
    ),
)

RMS_SIZE = 512
ROPE_SIZE = 64
PAGE_SIZE = 128

# Tolerance against the AscendC reference from FlagGems-vllm.
ASCEND_ATOL, ASCEND_RTOL = 1e-2, 1e-3
# Output-dtype rounding against the float32 PyTorch reference.
REFERENCE_TOLERANCE = {
    torch.float16: (1e-3, 2e-3),
    torch.bfloat16: (1e-2, 2e-2),
}
# The DTK/PyTorch composite rounds RoPE intermediates in output dtype twice per
# element whereas the fused Triton kernel accumulates in FP32 and rounds once.
COMPOSITE_TOLERANCE = {
    torch.float16: (4e-3, 2**-9),
    torch.bfloat16: (3.2e-2, 2**-6),
}

PerfCase = collections.namedtuple("PerfCase", "name batch seq_len dtype pattern out_kv")

DECODE_BATCHES = (1, 4, 16, 64, 128, 256, 1024, 2048, 4096, 8192, 16384)

PERF_CASES = (
    *[
        PerfCase(f"decode-b{batch}-fp16", batch, 1, torch.float16, "perm", False)
        for batch in DECODE_BATCHES
    ],
    PerfCase("decode-b128-bf16", 128, 1, torch.bfloat16, "perm", False),
    PerfCase("decode-b16384-bf16", 16384, 1, torch.bfloat16, "perm", False),
    PerfCase("decode-b16384-fp16-out", 16384, 1, torch.float16, "perm", True),
    PerfCase("prefill-b1xs4096-fp16", 1, 4096, torch.float16, "paged", True),
    PerfCase("prefill-b1xs8192-fp16", 1, 8192, torch.float16, "paged", True),
    PerfCase("prefill-b4xs1024-fp16", 4, 1024, torch.float16, "paged", True),
    PerfCase("prefill-b16xs256-fp16", 16, 256, torch.float16, "paged", True),
    PerfCase("prefill-b32xs512-fp16", 32, 512, torch.float16, "paged", True),
    PerfCase("prefill-b64xs256-fp16", 64, 256, torch.float16, "paged", True),
    PerfCase("prefill-b64xs256-bf16", 64, 256, torch.bfloat16, "paged", True),
    PerfCase("prefill-b1xs4096-bf16", 1, 4096, torch.bfloat16, "paged", True),
)

CORE_PERF_CASE_NAMES = (
    "decode-b1-fp16",
    "decode-b128-fp16",
    "decode-b16384-fp16",
    "decode-b16384-fp16-out",
    "prefill-b1xs4096-fp16",
    "prefill-b64xs256-fp16",
    "decode-b16384-bf16",
    "prefill-b64xs256-bf16",
)

ACCURACY_CASES = (
    ("decode-aligned-fp16", 16384, 1, torch.float16, "seq", True),
    ("decode-unaligned-fp16", 3, 1, torch.float16, "seq", True),
    ("prefill-fp16", 64, 256, torch.float16, "seq", True),
    ("decode-bf16", 16384, 1, torch.bfloat16, "seq", True),
    ("decode-scattered-fp16", 1000, 1, torch.float16, "perm", True),
    ("decode-noout-fp16", 777, 1, torch.float16, "perm", False),
    ("decode-noout-aligned-fp16", 4096, 1, torch.float16, "perm", False),
    ("decode-noout-bf16", 2048, 1, torch.bfloat16, "perm", False),
    ("decode-bf16-tail", 17, 1, torch.bfloat16, "perm", True),
    ("prefill-paged-fp16", 8, 512, torch.float16, "paged", True),
    ("prefill-paged-bf16", 3, 300, torch.bfloat16, "paged", True),
    ("prefill-paged-noout", 16, 128, torch.float16, "paged", False),
    ("decode-one-token", 1, 1, torch.float16, "perm", True),
    ("decode-batch-2", 2, 1, torch.float16, "perm", False),
    ("decode-batch-4", 4, 1, torch.float16, "perm", True),
    ("prefill-b2-s5", 2, 5, torch.float16, "paged", True),
)

QUICK_ACCURACY_CASES = ACCURACY_CASES[:4]


def get_test_device() -> torch.device:
    return torch.device(flaggems_vllm.device)


def sync_device() -> None:
    if _NPU_AVAILABLE and flaggems_vllm.device.startswith("npu"):
        torch.npu.synchronize()
    elif _CUDA_AVAILABLE:
        torch.cuda.synchronize()


def empty_device_cache() -> None:
    if _NPU_AVAILABLE and flaggems_vllm.device.startswith("npu"):
        torch.npu.empty_cache()
    elif _CUDA_AVAILABLE:
        torch.cuda.empty_cache()


def slot_index(
    pattern: str, batch: int, seq_len: int, n_slots: int, seed: int
) -> torch.Tensor:
    """Return unique cache slot indices for ``seq``, ``perm``, or ``paged``."""
    generator = torch.Generator().manual_seed(seed)
    n_tokens = batch * seq_len
    if pattern == "seq":
        index = torch.arange(n_tokens, dtype=torch.int64)
    elif pattern == "perm":
        index = torch.randperm(n_slots, generator=generator)[:n_tokens]
    elif pattern == "paged":
        need = math.ceil(n_tokens / PAGE_SIZE)
        pages = torch.randperm(n_slots // PAGE_SIZE, generator=generator)[:need]
        offsets = torch.arange(PAGE_SIZE)
        index = (pages[:, None] * PAGE_SIZE + offsets[None, :]).reshape(-1)[:n_tokens]
    else:
        raise ValueError(f"unsupported index pattern {pattern!r}")
    assert index.unique().numel() == n_tokens
    return index


def make_inputs(
    batch: int,
    seq_len: int,
    dtype: torch.dtype,
    pattern: str = "seq",
    seed: int = 0,
    page_factor: float = 1.25,
    device=None,
):
    """Return ``(kv, gamma, cos, sin, index, n_pages)`` on ``device``."""
    dev = get_test_device() if device is None else torch.device(device)
    n_tokens = batch * seq_len
    n_pages = max(1, math.ceil(n_tokens * page_factor / PAGE_SIZE))
    n_slots = n_pages * PAGE_SIZE
    generator = torch.Generator().manual_seed(seed)
    kv = torch.randn(batch, 1, seq_len, RMS_SIZE + ROPE_SIZE, generator=generator).to(
        dtype
    )
    gamma = (1.0 + 0.1 * torch.randn(RMS_SIZE, generator=generator)).to(dtype)
    cos = torch.randn(batch, 1, seq_len, ROPE_SIZE, generator=generator).to(dtype)
    sin = torch.randn(batch, 1, seq_len, ROPE_SIZE, generator=generator).to(dtype)
    index = slot_index(pattern, batch, seq_len, n_slots, seed)
    return (
        kv.to(dev),
        gamma.to(dev),
        cos.to(dev),
        sin.to(dev),
        index.to(dev),
        n_pages,
    )


def fresh_caches(n_pages: int, dtype: torch.dtype, device=None):
    """Allocate zeroed PA_BNSD paged caches ``[n_pages, PAGE_SIZE, 1, dim]``."""
    dev = get_test_device() if device is None else torch.device(device)
    k_cache = torch.zeros(n_pages, PAGE_SIZE, 1, ROPE_SIZE, dtype=dtype, device=dev)
    ckv_cache = torch.zeros(n_pages, PAGE_SIZE, 1, RMS_SIZE, dtype=dtype, device=dev)
    return k_cache, ckv_cache


def float32_reference(kv, gamma, cos, sin, epsilon: float = 1e-5):
    """Pure PyTorch float32 reference returning ``(y, rope_out)``."""
    rms_dim = gamma.shape[0]
    rope_dim = cos.shape[-1]
    half = rope_dim // 2
    x = kv[..., :rms_dim].float()
    rope = kv[..., rms_dim:].float()
    rrms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    y = x * rrms * gamma.float()
    even, odd = rope[..., 0::2], rope[..., 1::2]
    cos1, cos2 = cos[..., :half].float(), cos[..., half:].float()
    sin1, sin2 = sin[..., :half].float(), sin[..., half:].float()
    first = even * cos1 - odd * sin1
    second = odd * cos2 + even * sin2
    return y, torch.cat((first, second), dim=-1)


def _composite_kv_rmsnorm_rope_cache(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    epsilon: float = 1e-5,
    is_output_kv: bool = False,
):
    """Official DTK/PyTorch composite baseline for Hygon DCU and generic CUDA."""
    rms_dim = gamma.shape[0]
    rope_dim = cos.shape[-1]
    half = rope_dim // 2
    tokens = kv.shape[0] * kv.shape[2]
    kv_flat = kv.contiguous().view(tokens, rms_dim + rope_dim)
    x = kv_flat[:, :rms_dim]
    if hasattr(torch.ops.aten, "fuse_rmsnorm"):
        y = torch.ops.aten.fuse_rmsnorm(x.contiguous(), gamma.to(kv.dtype), epsilon)
    else:
        y = torch.nn.functional.rms_norm(x, (rms_dim,), gamma.to(kv.dtype), epsilon)
    rope = kv_flat[:, rms_dim:]
    even, odd = rope[:, 0::2], rope[:, 1::2]
    cos_flat = cos.reshape(tokens, rope_dim)
    sin_flat = sin.reshape(tokens, rope_dim)
    first = even * cos_flat[:, :half] - odd * sin_flat[:, :half]
    second = odd * cos_flat[:, half:] + even * sin_flat[:, half:]
    k_pe = torch.cat((first, second), dim=-1)
    ckv_cache.view(-1, rms_dim).index_copy_(0, index, y)
    k_cache.view(-1, rope_dim).index_copy_(0, index, k_pe)
    if is_output_kv:
        return (
            k_cache,
            ckv_cache,
            k_pe.view(kv.shape[:-1] + (rope_dim,)),
            y.view(kv.shape[:-1] + (rms_dim,)),
        )
    empty = torch.empty((0,), dtype=kv.dtype, device=kv.device)
    return k_cache, ckv_cache, empty, empty


def baseline_kv_rmsnorm_rope_cache(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    k_rope_scale=None,
    c_kv_scale=None,
    k_rope_offset=None,
    c_kv_offset=None,
    epsilon: float = 1e-5,
    cache_mode: str = "PA_BNSD",
    is_output_kv: bool = False,
):
    """Vendor baseline: AscendC ``npu_kv_rmsnorm_rope_cache`` or DTK/PyTorch composite."""
    if _IS_ASCEND:
        return torch_npu.npu_kv_rmsnorm_rope_cache(
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache,
            ckv_cache,
            k_rope_scale=k_rope_scale,
            c_kv_scale=c_kv_scale,
            k_rope_offset=k_rope_offset,
            c_kv_offset=c_kv_offset,
            epsilon=epsilon,
            cache_mode=cache_mode,
            is_output_kv=is_output_kv,
        )
    return _composite_kv_rmsnorm_rope_cache(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        epsilon=epsilon,
        is_output_kv=is_output_kv,
    )


def _vendor_module():
    if not (_IS_ASCEND or _IS_HYGON):
        return None
    # The registered entry is the vendor backend function; take its module.
    return importlib.import_module(flaggems_vllm.kv_rmsnorm_rope_cache.__module__)


def _eval_reference(kv, gamma, cos, sin, epsilon: float = 1e-5):
    if getattr(cfg, "TO_CPU", False):
        kv, gamma, cos, sin = (t.cpu() for t in (kv, gamma, cos, sin))
    return float32_reference(kv, gamma, cos, sin, epsilon)


def _baseline_tolerance(dtype: torch.dtype):
    if _IS_ASCEND:
        return ASCEND_ATOL, ASCEND_RTOL
    return COMPOSITE_TOLERANCE[dtype]


def _assert_close(actual, expected, atol=1e-3, rtol=2e-3):
    torch.testing.assert_close(
        actual.float().cpu(), expected.float().cpu(), atol=atol, rtol=rtol
    )


def _run_operator(kv, gamma, cos, sin, index, n_pages, dtype, out_kv):
    k_cache, ckv_cache = fresh_caches(n_pages, dtype)
    result = flaggems_vllm.kv_rmsnorm_rope_cache(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        epsilon=1e-5,
        cache_mode="PA_BNSD",
        is_output_kv=out_kv,
    )
    sync_device()
    return result


def _compiled_variants(jit_function):
    return [
        kernel
        for cache in jit_function.device_caches.values()
        for kernel in cache[0].values()
    ]


def _ir_text_of(compiled, stages):
    asm = getattr(compiled, "asm", {}) or {}
    return "\n".join(asm[s] for s in stages if isinstance(asm.get(s), str))


_ACTIVE_CASES = QUICK_ACCURACY_CASES if cfg.QUICK_MODE else ACCURACY_CASES


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize("version", ("v0", "v1"))
@pytest.mark.parametrize(
    "batch,seq_len,dtype,pattern,out_kv",
    [c[1:] for c in _ACTIVE_CASES],
    ids=[c[0] for c in _ACTIVE_CASES],
)
def test_kv_rmsnorm_rope_cache_accuracy(
    monkeypatch, version, batch, seq_len, dtype, pattern, out_kv
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    kv, gamma, cos, sin, index, n_pages = make_inputs(batch, seq_len, dtype, pattern)
    snapshot = [t.clone() for t in (kv, gamma, cos, sin, index)]

    ref_kc, ref_ckvc = fresh_caches(n_pages, dtype)
    expected = baseline_kv_rmsnorm_rope_cache(
        kv,
        gamma,
        cos,
        sin,
        index,
        ref_kc,
        ref_ckvc,
        epsilon=1e-5,
        cache_mode="PA_BNSD",
        is_output_kv=out_kv,
    )
    result = _run_operator(kv, gamma, cos, sin, index, n_pages, dtype, out_kv)
    atol, rtol = _baseline_tolerance(dtype)

    assert isinstance(result, tuple) and len(result) == 4
    k_cache, ckv_cache, k_rope, c_kv = result
    assert k_cache.shape == expected[0].shape and ckv_cache.shape == expected[1].shape
    _assert_close(k_cache, expected[0], atol, rtol)
    _assert_close(ckv_cache, expected[1], atol, rtol)

    y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
    ref_atol, ref_rtol = REFERENCE_TOLERANCE[dtype]
    if out_kv:
        assert k_rope.shape == kv.shape[:-1] + (ROPE_SIZE,)
        assert c_kv.shape == kv.shape[:-1] + (RMS_SIZE,)
        assert k_rope.dtype == dtype and c_kv.dtype == dtype
        _assert_close(k_rope, expected[2], atol, rtol)
        _assert_close(c_kv, expected[3], atol, rtol)
        _assert_close(c_kv, y_ref.to(dtype), ref_atol, ref_rtol)
        _assert_close(k_rope, rope_ref.to(dtype), ref_atol, ref_rtol)
    else:
        assert k_rope.numel() == 0 and c_kv.numel() == 0
        idx_cpu = index.cpu()
        _assert_close(
            ckv_cache.reshape(-1, RMS_SIZE).cpu()[idx_cpu],
            y_ref.reshape(-1, RMS_SIZE).to(dtype).cpu(),
            ref_atol,
            ref_rtol,
        )
        _assert_close(
            k_cache.reshape(-1, ROPE_SIZE).cpu()[idx_cpu],
            rope_ref.reshape(-1, ROPE_SIZE).to(dtype).cpu(),
            ref_atol,
            ref_rtol,
        )

    for before, after in zip(snapshot, (kv, gamma, cos, sin, index)):
        assert torch.equal(before, after)


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize(
    "batch,seq_len,dtype,pattern,out_kv",
    [
        (128, 1, torch.float16, "perm", False),
        (64, 256, torch.bfloat16, "paged", True),
    ],
    ids=["decode-v2-fp16", "prefill-v2-bf16"],
)
def test_kv_rmsnorm_rope_cache_v2_accuracy(
    monkeypatch, batch, seq_len, dtype, pattern, out_kv
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v2")
    kv, gamma, cos, sin, index, n_pages = make_inputs(batch, seq_len, dtype, pattern)
    result = _run_operator(kv, gamma, cos, sin, index, n_pages, dtype, out_kv)
    y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
    atol, rtol = REFERENCE_TOLERANCE[dtype]
    idx_cpu = index.cpu()
    _assert_close(
        result[1].reshape(-1, RMS_SIZE).cpu()[idx_cpu],
        y_ref.reshape(-1, RMS_SIZE).to(dtype).cpu(),
        atol,
        rtol,
    )
    _assert_close(
        result[0].reshape(-1, ROPE_SIZE).cpu()[idx_cpu],
        rope_ref.reshape(-1, ROPE_SIZE).to(dtype).cpu(),
        atol,
        rtol,
    )
    if out_kv:
        _assert_close(result[3], y_ref.to(dtype), atol, rtol)
        _assert_close(result[2], rope_ref.to(dtype), atol, rtol)


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize("version", ("v0", "v1"))
@pytest.mark.parametrize(
    "batch,seq_len,dtype",
    [(513, 1, torch.float16), (1001, 1, torch.bfloat16)],
)
def test_tail_rows_do_not_write_out_of_bounds(
    monkeypatch, version, batch, seq_len, dtype
):
    """Unaligned token counts must not overwrite adjacent allocator sentinels."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    dev = get_test_device()
    kv, gamma, cos, sin, index, n_pages = make_inputs(batch, seq_len, dtype, "perm")
    tokens = batch * seq_len
    sizes = (tokens * ROPE_SIZE, tokens * RMS_SIZE)
    sentinels = [
        torch.full((n,), -7.0, dtype=dtype, device=dev) for n in sizes for _ in range(2)
    ]
    keep = sentinels[0::2]
    del sentinels
    empty_device_cache()

    result = _run_operator(kv, gamma, cos, sin, index, n_pages, dtype, True)
    y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
    atol, rtol = REFERENCE_TOLERANCE[dtype]
    _assert_close(result[3], y_ref.to(dtype), atol, rtol)
    _assert_close(result[2], rope_ref.to(dtype), atol, rtol)
    for sentinel in keep:
        assert bool((sentinel == -7.0).all().cpu())


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize("version", ("v0", "v1"))
def test_negative_index_skips_cache_writeback(monkeypatch, version):
    """Negative slot indices (e.g. padding tokens with index == -1) skip cache writes."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    kv, gamma, cos, sin, index, n_pages = make_inputs(515, 1, torch.float16, "perm")
    index = index.clone()
    index[::3] = -1
    k_cache, ckv_cache = fresh_caches(n_pages, torch.float16)
    k_cache.fill_(3.25)
    ckv_cache.fill_(-2.5)
    res = flaggems_vllm.kv_rmsnorm_rope_cache(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        cache_mode="PA_BNSD",
        is_output_kv=True,
    )
    sync_device()
    y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
    atol, rtol = REFERENCE_TOLERANCE[torch.float16]
    _assert_close(res[3], y_ref.to(torch.float16), atol, rtol)
    _assert_close(res[2], rope_ref.to(torch.float16), atol, rtol)

    valid_cpu = (index >= 0).cpu()
    valid_slots = index.cpu()[valid_cpu]
    flat_k = res[0].reshape(-1, ROPE_SIZE).cpu()
    flat_ckv = res[1].reshape(-1, RMS_SIZE).cpu()
    _assert_close(
        flat_k[valid_slots],
        rope_ref.reshape(-1, ROPE_SIZE).cpu()[valid_cpu].to(torch.float16),
        atol,
        rtol,
    )
    _assert_close(
        flat_ckv[valid_slots],
        y_ref.reshape(-1, RMS_SIZE).cpu()[valid_cpu].to(torch.float16),
        atol,
        rtol,
    )
    untouched = torch.ones(flat_k.shape[0], dtype=torch.bool)
    untouched[valid_slots] = False
    assert bool((flat_k[untouched] == 3.25).all())
    assert bool((flat_ckv[untouched] == -2.5).all())


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize("version", ("v0", "v1"))
def test_strides_empty_slices_and_general_dims(monkeypatch, version):
    """Verify non-contiguous uniform strides, seq_len=0, size-1 slices, and 256+32 dims."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    dev = get_test_device()

    # Non-contiguous uniform row strides (inputs AND paged caches) with n_tokens > 512
    # (triggers BT=2 with unaligned tail row and masked gpu.copy on Hygon).
    for n_tok in (64, 515):
        kv, gamma, cos, sin, index, n_pages = make_inputs(
            n_tok, 1, torch.float16, "perm"
        )
        index = index.clone()
        if n_tok > 512:
            index[::5] = -1
        wide_kv = torch.zeros(n_tok, 1, 1, 640, dtype=torch.float16, device=dev)
        wide_kv[..., : RMS_SIZE + ROPE_SIZE] = kv
        wide_cos = torch.zeros(n_tok, 1, 1, 128, dtype=torch.float16, device=dev)
        wide_cos[..., :ROPE_SIZE] = cos
        wide_kc = torch.full(
            (n_pages, PAGE_SIZE, 1, ROPE_SIZE + 32),
            4.5,
            dtype=torch.float16,
            device=dev,
        )
        wide_ckvc = torch.full(
            (n_pages, PAGE_SIZE, 1, RMS_SIZE + 64),
            -3.5,
            dtype=torch.float16,
            device=dev,
        )
        kc_view = wide_kc[..., :ROPE_SIZE]
        ckvc_view = wide_ckvc[..., :RMS_SIZE]
        got = flaggems_vllm.kv_rmsnorm_rope_cache(
            wide_kv[..., : RMS_SIZE + ROPE_SIZE],
            gamma,
            wide_cos[..., :ROPE_SIZE],
            sin,
            index,
            kc_view,
            ckvc_view,
            epsilon=1e-5,
            cache_mode="PA_BNSD",
            is_output_kv=True,
        )
        sync_device()
        y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
        atol, rtol = REFERENCE_TOLERANCE[torch.float16]
        _assert_close(got[3], y_ref.to(torch.float16), atol, rtol)
        _assert_close(got[2], rope_ref.to(torch.float16), atol, rtol)
        valid_cpu = (index >= 0).cpu()
        valid_slots = index.cpu()[valid_cpu]
        flat_k = kc_view.contiguous().reshape(-1, ROPE_SIZE).cpu()
        flat_ckv = ckvc_view.contiguous().reshape(-1, RMS_SIZE).cpu()
        _assert_close(
            flat_k[valid_slots],
            rope_ref.reshape(-1, ROPE_SIZE).cpu()[valid_cpu].to(torch.float16),
            atol,
            rtol,
        )
        _assert_close(
            flat_ckv[valid_slots],
            y_ref.reshape(-1, RMS_SIZE).cpu()[valid_cpu].to(torch.float16),
            atol,
            rtol,
        )
        untouched = torch.ones(flat_k.shape[0], dtype=torch.bool)
        untouched[valid_slots] = False
        assert bool((flat_k[untouched] == 4.5).all())
        assert bool((flat_ckv[untouched] == -3.5).all())
        assert bool((wide_kc[..., ROPE_SIZE:] == 4.5).all().cpu())
        assert bool((wide_ckvc[..., RMS_SIZE:] == -3.5).all().cpu())

    # Empty seq_len == 0.
    kv0 = torch.empty((2, 1, 0, RMS_SIZE + ROPE_SIZE), dtype=torch.float16, device=dev)
    cos0 = torch.empty((2, 1, 0, ROPE_SIZE), dtype=torch.float16, device=dev)
    sin0 = torch.empty((2, 1, 0, ROPE_SIZE), dtype=torch.float16, device=dev)
    idx0 = torch.empty((0,), dtype=torch.int64, device=dev)
    kc0, ckc0 = fresh_caches(1, torch.float16)
    out0 = flaggems_vllm.kv_rmsnorm_rope_cache(
        kv0, gamma, cos0, sin0, idx0, kc0, ckc0, cache_mode="PA_BNSD", is_output_kv=True
    )
    assert out0[2].shape == (2, 1, 0, ROPE_SIZE) and out0[3].shape == (
        2,
        1,
        0,
        RMS_SIZE,
    )

    # Size-1 slices of larger multi-batch / multi-seq tensors.
    kv_big, gamma_b, cos_big, sin_big, _, _ = make_inputs(4, 8, torch.float16, "seq")
    for kv_s, cos_s, sin_s in (
        (kv_big[:, :, :1, :], cos_big[:, :, :1, :], sin_big[:, :, :1, :]),
        (kv_big[:1, :, :, :], cos_big[:1, :, :, :], sin_big[:1, :, :, :]),
    ):
        idx_s = torch.arange(
            kv_s.shape[0] * kv_s.shape[2], dtype=torch.int64, device=dev
        )
        got_s = _run_operator(
            kv_s, gamma_b, cos_s, sin_s, idx_s, 1, torch.float16, True
        )
        ref_s = _run_operator(
            kv_s.contiguous(),
            gamma_b,
            cos_s.contiguous(),
            sin_s.contiguous(),
            idx_s,
            1,
            torch.float16,
            True,
        )
        for a, b in zip(got_s, ref_s):
            _assert_close(a, b)

    # Non-default power-of-2 RMS_DIM and ROPE_DIM (256 + 32).
    rms_d, rope_d = 256, 32
    kv_g = torch.randn((16, 1, 1, rms_d + rope_d), dtype=torch.float16, device=dev)
    gamma_g = torch.randn((rms_d,), dtype=torch.float16, device=dev)
    cos_g = torch.randn((16, 1, 1, rope_d), dtype=torch.float16, device=dev)
    sin_g = torch.randn((16, 1, 1, rope_d), dtype=torch.float16, device=dev)
    idx_g = torch.arange(16, dtype=torch.int64, device=dev)
    kc_g = torch.zeros((1, 128, 1, rope_d), dtype=torch.float16, device=dev)
    ckc_g = torch.zeros((1, 128, 1, rms_d), dtype=torch.float16, device=dev)
    out_g = flaggems_vllm.kv_rmsnorm_rope_cache(
        kv_g,
        gamma_g,
        cos_g,
        sin_g,
        idx_g,
        kc_g,
        ckc_g,
        cache_mode="PA_BNSD",
        is_output_kv=True,
    )
    sync_device()
    y_g, rope_g = float32_reference(kv_g, gamma_g, cos_g, sin_g, 1e-5)
    atol, rtol = REFERENCE_TOLERANCE[torch.float16]
    _assert_close(out_g[3], y_g.to(torch.float16), atol, rtol)
    _assert_close(out_g[2], rope_g.to(torch.float16), atol, rtol)


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
def test_call_styles(monkeypatch):
    """Keyword & positional call signatures agree with the float32 reference."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    kv, gamma, cos, sin, index, n_pages = make_inputs(48, 1, torch.float16, "perm")
    y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
    atol, rtol = REFERENCE_TOLERANCE[torch.float16]

    a = fresh_caches(n_pages, torch.float16)
    first = flaggems_vllm.kv_rmsnorm_rope_cache(
        kv,
        gamma,
        cos,
        sin,
        index,
        a[0],
        a[1],
        c_kv_scale=None,
        epsilon=1e-5,
        cache_mode="PA_BNSD",
        is_output_kv=True,
    )
    b = fresh_caches(n_pages, torch.float16)
    second = flaggems_vllm.kv_rmsnorm_rope_cache(
        kv,
        gamma,
        cos,
        sin,
        index,
        b[0],
        b[1],
        None,
        None,
        None,
        None,
        1e-5,
        "PA_BNSD",
        True,
    )
    sync_device()
    for got in (first, second):
        _assert_close(got[3], y_ref.to(torch.float16), atol, rtol)
        _assert_close(got[2], rope_ref.to(torch.float16), atol, rtol)


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.skipif(cfg.QUICK_MODE, reason="skip 3 GiB cache test in quick mode")
@pytest.mark.parametrize("version", ("v0", "v1"))
def test_large_cache_over_2gib(monkeypatch, version):
    """Verify int64 cache indexing above 2 GiB (no 32-bit offset wraparound)."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    dev = get_test_device()
    n_blocks = 24576  # 24576 * 128 * 512 * 2 bytes = 3.0 GiB
    kv, gamma, cos, sin, _, _ = make_inputs(16, 1, torch.float16, "seq")
    high_base = n_blocks * 128 - 16
    index = torch.arange(high_base, high_base + 16, dtype=torch.int64, device=dev)
    k_cache = torch.zeros(
        (n_blocks, 128, 1, ROPE_SIZE), dtype=torch.float16, device=dev
    )
    ckv_cache = torch.zeros(
        (n_blocks, 128, 1, RMS_SIZE), dtype=torch.float16, device=dev
    )
    try:
        flaggems_vllm.kv_rmsnorm_rope_cache(
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache,
            ckv_cache,
            cache_mode="PA_BNSD",
            is_output_kv=False,
        )
        sync_device()
        y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
        atol, rtol = REFERENCE_TOLERANCE[torch.float16]
        _assert_close(
            ckv_cache.reshape(-1, RMS_SIZE)[index],
            y_ref.reshape(-1, RMS_SIZE).to(torch.float16),
            atol,
            rtol,
        )
        _assert_close(
            k_cache.reshape(-1, ROPE_SIZE)[index],
            rope_ref.reshape(-1, ROPE_SIZE).to(torch.float16),
            atol,
            rtol,
        )
        assert float(ckv_cache[0, :16].abs().max().cpu()) == 0.0
    finally:
        del k_cache, ckv_cache
        empty_device_cache()


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize(
    "kwargs, error",
    [
        (dict(cache_mode="PA_NZ"), NotImplementedError),
        (dict(cache_mode="Norm"), NotImplementedError),
        (dict(cache_mode="PA_BLK_BNSD"), NotImplementedError),
        (dict(cache_mode="PA_BNSD", k_rope_scale=1.0), NotImplementedError),
        (dict(cache_mode="PA_BNSD", c_kv_scale=1.0), NotImplementedError),
        (dict(cache_mode="pa_bnsd"), ValueError),
    ],
)
def test_rejects_unsupported_options(kwargs, error):
    kv, gamma, cos, sin, index, n_pages = make_inputs(16, 1, torch.float16, "perm")
    k_cache, ckv_cache = fresh_caches(n_pages, torch.float16)
    with pytest.raises(error):
        flaggems_vllm.kv_rmsnorm_rope_cache(
            kv, gamma, cos, sin, index, k_cache, ckv_cache, is_output_kv=True, **kwargs
        )


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
def test_rejects_bad_shapes_dtypes_and_strides():
    dev = get_test_device()
    kv, gamma, cos, sin, index, n_pages = make_inputs(16, 1, torch.float16, "perm")
    k_cache, ckv_cache = fresh_caches(n_pages, torch.float16)

    def call(**changes):
        args = dict(
            kv=kv,
            gamma=gamma,
            cos=cos,
            sin=sin,
            index=index,
            k_cache=k_cache,
            ckv_cache=ckv_cache,
        )
        args.update(changes)
        return flaggems_vllm.kv_rmsnorm_rope_cache(
            args["kv"],
            args["gamma"],
            args["cos"],
            args["sin"],
            args["index"],
            args["k_cache"],
            args["ckv_cache"],
            cache_mode="PA_BNSD",
            is_output_kv=True,
        )

    with pytest.raises(ValueError):
        call(kv=kv[..., :512].contiguous())
    with pytest.raises(ValueError):
        call(cos=cos[..., :32].contiguous())
    with pytest.raises(ValueError):
        call(index=index[:8])
    with pytest.raises(TypeError):
        call(index=index.to(torch.int32))
    with pytest.raises(ValueError):
        call(kv=kv.transpose(2, 3))
    with pytest.raises(ValueError):
        call(kv=torch.zeros(16, 1, 1, 1152, dtype=torch.float16, device=dev)[..., ::2])
    with pytest.raises(ValueError):
        call(index=index.cpu())
    with pytest.raises(ValueError):
        call(gamma=gamma[:256])
    with pytest.raises(ValueError):
        call(ckv_cache=ckv_cache[..., :256].contiguous())
    with pytest.raises(ValueError):
        call(gamma=torch.zeros(RMS_SIZE * 2, dtype=torch.float16, device=dev)[::2])
    with pytest.raises(ValueError):
        call(index=torch.zeros(32, dtype=torch.int64, device=dev)[::2])
    with pytest.raises(ValueError):
        call(gamma=gamma.to(torch.int32))
    with pytest.raises(ValueError):
        call(cos=cos.to(torch.int32))
    with pytest.raises(ValueError):
        call(
            ckv_cache=ckv_cache[:1, :1].expand(
                ckv_cache.shape[0], ckv_cache.shape[1], 1, RMS_SIZE
            )
        )
    with pytest.raises(ValueError):
        call(
            k_cache=torch.empty(
                (0, 128, 1, ROPE_SIZE), dtype=torch.float16, device=dev
            ),
            ckv_cache=torch.empty(
                (0, 128, 1, RMS_SIZE), dtype=torch.float16, device=dev
            ),
        )


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
def test_default_version_is_v1(monkeypatch):
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    vendor_mod = _vendor_module()
    assert vendor_mod is not None
    assert vendor_mod.resolve_version() == "v1"


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize("value", ["", "v3", "V1", "v0 ", "0", "v0|v1|v2"])
def test_invalid_version_raises_before_inputs_are_read(monkeypatch, value):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", value)
    with pytest.raises(ValueError):
        flaggems_vllm.kv_rmsnorm_rope_cache(
            None, None, None, None, None, None, None, is_output_kv=True
        )


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize("version", ("v1", "v2"))
def test_v1_v2_report_missing_tle(monkeypatch, version):
    vendor_mod = _vendor_module()
    if vendor_mod is None:
        pytest.skip("TLE backend dispatch applies to Ascend and Hygon")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "triton.experimental.tle" or name.startswith(
            "triton.experimental.tle."
        ):
            raise ImportError("TLE blocked by test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    monkeypatch.setattr(vendor_mod, "tle" if _IS_ASCEND else "gpu", None)
    with pytest.raises(RuntimeError, match="TLE"):
        flaggems_vllm.kv_rmsnorm_rope_cache(
            None, None, None, None, None, None, None, is_output_kv=True
        )


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
def test_versions_switch_inside_one_process(monkeypatch):
    vendor_mod = _vendor_module()
    kv, gamma, cos, sin, index, n_pages = make_inputs(40, 1, torch.float16, "perm")
    y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
    atol, rtol = REFERENCE_TOLERANCE[torch.float16]

    launched = []
    if vendor_mod is not None:
        original = vendor_mod._launch

        def spy(kernel, *args, **kwargs):
            launched.append(
                "v1" if kernel is vendor_mod._kv_rr_cache_v1_kernel else "v0"
            )
            return original(kernel, *args, **kwargs)

        monkeypatch.setattr(vendor_mod, "_launch", spy)

    order = ["v0", "v1", "v2", "v0", "v1"]
    for version in order:
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        result = _run_operator(kv, gamma, cos, sin, index, n_pages, torch.float16, True)
        _assert_close(result[3], y_ref.to(torch.float16), atol, rtol)
        _assert_close(result[2], rope_ref.to(torch.float16), atol, rtol)

    if vendor_mod is not None:
        assert launched == ["v0", "v1", "v1", "v0", "v1"]

    if _IS_ASCEND:
        # Verify per-device core caching and warning fallback on Ascend.
        saved_cache = dict(vendor_mod._NUM_CORES)
        queried = []

        def fake_props(dev_id):
            queried.append(dev_id)
            if dev_id == 7:
                raise RuntimeError("mock query error")
            return {"num_vectorcore": 40 + dev_id}

        monkeypatch.setattr(vendor_mod, "_NUM_CORES", {})
        monkeypatch.setattr(
            vendor_mod.triton.runtime.driver.active.utils,
            "get_device_properties",
            fake_props,
        )
        try:
            assert vendor_mod._num_vector_cores(torch.device("npu:1")) == 41
            assert vendor_mod._num_vector_cores(torch.device("npu:1")) == 41
            assert vendor_mod._num_vector_cores(torch.device("npu:2")) == 42
            assert (
                vendor_mod._num_vector_cores(torch.device("npu:7"))
                == vendor_mod._DEFAULT_VECTOR_CORES
            )
            assert queried == [1, 2, 7]
        finally:
            vendor_mod._NUM_CORES.clear()
            vendor_mod._NUM_CORES.update(saved_cache)


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize("version", ("v0", "v1"))
def test_grid_stride_multi_tile(monkeypatch, version):
    """Verify grid-stride execution across multiple tiles per CTA and >65535 tiles."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    vendor_mod = _vendor_module()
    atol, rtol = REFERENCE_TOLERANCE[torch.float16]

    # Deterministic multi-iteration grid-stride check with capped grid (runs in all modes).
    with monkeypatch.context() as mp:
        if _IS_HYGON and vendor_mod is not None:
            mp.setattr(vendor_mod, "_MAX_GRID", 16)
        kv, gamma, cos, sin, index, n_pages = make_inputs(515, 1, torch.float16, "perm")
        index = index.clone()
        index[::7] = -1
        res = _run_operator(kv, gamma, cos, sin, index, n_pages, torch.float16, True)
        y_ref, rope_ref = _eval_reference(kv, gamma, cos, sin, 1e-5)
        _assert_close(res[3], y_ref.to(torch.float16), atol, rtol)
        _assert_close(res[2], rope_ref.to(torch.float16), atol, rtol)
        valid_cpu = (index >= 0).cpu()
        valid_slots = index.cpu()[valid_cpu]
        _assert_close(
            res[1].reshape(-1, RMS_SIZE).cpu()[valid_slots],
            y_ref.reshape(-1, RMS_SIZE).cpu()[valid_cpu].to(torch.float16),
            atol,
            rtol,
        )
        _assert_close(
            res[0].reshape(-1, ROPE_SIZE).cpu()[valid_slots],
            rope_ref.reshape(-1, ROPE_SIZE).cpu()[valid_cpu].to(torch.float16),
            atol,
            rtol,
        )

    # Real >131070-token launch (exceeds 65535 * BT=2 tiles without monkeypatching).
    if not cfg.QUICK_MODE:
        n_tok = 131075
        kv, gamma, cos, sin, index, n_pages = make_inputs(
            n_tok, 1, torch.float16, "seq", page_factor=1.0
        )
        try:
            res = _run_operator(
                kv, gamma, cos, sin, index, n_pages, torch.float16, False
            )
            # Spot-check start, middle, past-65535*2 boundary, and final odd tail.
            sample = torch.tensor(
                [0, 1, 513, 65535, 131069, 131070, 131071, n_tok - 1],
                dtype=torch.int64,
            )
            sample_dev = sample.to(kv.device)
            y_s, rope_s = _eval_reference(
                kv[sample_dev], gamma, cos[sample_dev], sin[sample_dev], 1e-5
            )
            _assert_close(
                res[1].reshape(-1, RMS_SIZE).cpu()[sample],
                y_s.reshape(-1, RMS_SIZE).to(torch.float16).cpu(),
                atol,
                rtol,
            )
            _assert_close(
                res[0].reshape(-1, ROPE_SIZE).cpu()[sample],
                rope_s.reshape(-1, ROPE_SIZE).to(torch.float16).cpu(),
                atol,
                rtol,
            )
        finally:
            del kv, gamma, cos, sin, index, res
            empty_device_cache()


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
def test_v0_source_reaches_no_tle_api():
    """Vendor v0 kernel names no TLE APIs and module has no top-level TLE imports."""
    vendor_mod = _vendor_module()
    if vendor_mod is None:
        return
    source = Path(inspect.getfile(vendor_mod)).read_text()
    tree = ast.parse(source)
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }

    for node in tree.body:
        if isinstance(node, ast.Import):
            imported = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported = [node.module or ""]
        else:
            imported = []
        for name in imported:
            assert "triton.experimental.tle" not in name and "extra.cann" not in name

    tle_names = {"tle", "gpu", "extension", "compile_hint"}
    pending, reached, referenced = ["_kv_rr_cache_v0_kernel"], set(), set()
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        reached.add(name)
        used = {
            node.id for node in ast.walk(functions[name]) if isinstance(node, ast.Name)
        }
        used |= {
            node.value.id
            for node in ast.walk(functions[name])
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        }
        referenced |= used
        pending += [callee for callee in used if callee in functions]
    assert (referenced & tle_names) == set(), referenced & tle_names

    v1_node = functions["_kv_rr_cache_v1_kernel"]
    if _IS_HYGON:
        v1_attrs = {
            node.attr for node in ast.walk(v1_node) if isinstance(node, ast.Attribute)
        }
        assert {"alloc", "local_ptr", "copy"} <= v1_attrs
    else:
        v1_bases = {
            node.value.id
            for node in ast.walk(v1_node)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        }
        assert "tle" in v1_bases


@_ASCEND_OR_HYGON_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
def test_compiled_ir_shows_tle_only_in_v1(monkeypatch):
    """Compiled IR confirms v0 emits zero TLE ops while v1 lowers through TLE."""
    vendor_mod = _vendor_module()
    if vendor_mod is None:
        pytest.skip("TLE IR verification applies to Ascend and Hygon")

    sample_tokens = (4, 65) if _IS_ASCEND else (4, 513)
    for version in ("v0", "v1"):
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        for tokens in sample_tokens:
            kv, gamma, cos, sin, index, n_pages = make_inputs(
                tokens, 1, torch.float16, "perm"
            )
            _run_operator(kv, gamma, cos, sin, index, n_pages, torch.float16, True)

    if _IS_ASCEND:
        stages = ("ttir", "ttadapter", "bcmlir")
        v0_ir = [
            _ir_text_of(k, stages)
            for k in _compiled_variants(vendor_mod._kv_rr_cache_v0_kernel)
        ]
        v1_ir = [
            _ir_text_of(k, stages)
            for k in _compiled_variants(vendor_mod._kv_rr_cache_v1_kernel)
        ]
        assert v0_ir and v1_ir
        for text in v0_ir:
            assert text
            assert "hivm.parallel_loop" not in text and "disable_bubble_up" not in text
        for text in v1_ir:
            assert "disable_bubble_up" in text
        assert any("hivm.parallel_loop" in text for text in v1_ir)
    else:
        stages = ("ttir", "ttgir")
        tle_re = re.compile(r"\btle\.[A-Za-z_]+")
        v0_ir = [
            _ir_text_of(k, stages)
            for k in _compiled_variants(vendor_mod._kv_rr_cache_v0_kernel)
        ]
        v1_ir = [
            _ir_text_of(k, stages)
            for k in _compiled_variants(vendor_mod._kv_rr_cache_v1_kernel)
        ]
        assert v0_ir and v1_ir
        for text in v0_ir:
            assert text
            assert not tle_re.search(text), tle_re.findall(text)
        for text in v1_ir:
            for mark in ("tle.local_pointers", "ttg.local_alloc", "ttg.local_load"):
                assert mark in text, f"v1 IR missing {mark}"


# ---------------------------------------------------------------------------
# Enflame GCU tests (preserved from main)
# ---------------------------------------------------------------------------

_ENFLAME_PAGE_NUM = 493


def _enflame_make_inputs(batch_size, seq_len, dtype):
    torch.manual_seed(0)
    device = flaggems_vllm.device
    kv = torch.randn(batch_size, 1, seq_len, RMS_SIZE + ROPE_SIZE, dtype=dtype).to(
        device
    )
    gamma = torch.ones(RMS_SIZE, dtype=dtype).to(device)
    cos = torch.randn(batch_size, 1, seq_len, ROPE_SIZE, dtype=dtype).to(device)
    sin = torch.randn(batch_size, 1, seq_len, ROPE_SIZE, dtype=dtype).to(device)
    k_cache = torch.zeros(_ENFLAME_PAGE_NUM, PAGE_SIZE, 1, ROPE_SIZE, dtype=dtype).to(
        device
    )
    ckv_cache = torch.zeros(_ENFLAME_PAGE_NUM, PAGE_SIZE, 1, RMS_SIZE, dtype=dtype).to(
        device
    )
    index = torch.arange(batch_size * seq_len, dtype=torch.int64).to(device)
    return kv, gamma, cos, sin, k_cache, ckv_cache, index


def _enflame_cpu_reference(kv, gamma, cos, sin, index, k_cache, ckv_cache, epsilon):
    dtype = kv.dtype
    kv_cpu = kv.detach().double().cpu()
    eps = float(torch.tensor(epsilon, dtype=torch.float32))
    x = kv_cpu[..., :RMS_SIZE]
    normed = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    c_kv = (normed.to(torch.float32) * gamma.detach().float().cpu()).to(dtype)
    rope_in = kv_cpu[..., RMS_SIZE:]
    cos_cpu = cos.detach().double().cpu()
    sin_cpu = sin.detach().double().cpu()
    half = ROPE_SIZE // 2
    x1, x2 = rope_in[..., 0::2], rope_in[..., 1::2]
    k_rope = (
        torch.cat(
            [
                x1 * cos_cpu[..., :half] - x2 * sin_cpu[..., :half],
                x2 * cos_cpu[..., half:] + x1 * sin_cpu[..., half:],
            ],
            dim=-1,
        )
        .to(torch.float32)
        .to(dtype)
    )
    idx = index.detach().cpu().long()
    k_cache_out = k_cache.detach().cpu().clone()
    ckv_cache_out = ckv_cache.detach().cpu().clone()
    k_cache_out.view(-1, ROPE_SIZE)[idx] = k_rope.reshape(-1, ROPE_SIZE)
    ckv_cache_out.view(-1, RMS_SIZE)[idx] = c_kv.reshape(-1, RMS_SIZE)
    device = kv.device
    return (
        k_cache_out.to(device),
        ckv_cache_out.to(device),
        k_rope.to(device),
        c_kv.to(device),
    )


@_ENFLAME_ONLY
@pytest.mark.kv_rmsnorm_rope_cache
@pytest.mark.parametrize(
    "batch_size, seq_len, dtype",
    [
        (16384, 1, torch.float16),
        (3, 1, torch.float16),
        (64, 256, torch.float16),
        (16384, 1, torch.bfloat16),
    ],
    ids=["decode-aligned-fp16", "decode-unaligned-fp16", "prefill-fp16", "decode-bf16"],
)
def test_kv_rmsnorm_rope_cache_gcu_accuracy(batch_size, seq_len, dtype):
    # Force sequential block scheduling while the GCU kernel runs, and restore
    # the environment afterwards so other operators in the session are unaffected.
    saved = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
    try:
        kv, gamma, cos, sin, k_cache, ckv_cache, index = _enflame_make_inputs(
            batch_size, seq_len, dtype
        )
        ref_k_cache = torch.zeros_like(k_cache)
        ref_ckv_cache = torch.zeros_like(ckv_cache)

        k_cache, ckv_cache, k_rope, c_kv = flaggems_vllm.kv_rmsnorm_rope_cache(
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache,
            ckv_cache,
            k_rope_scale=None,
            c_kv_scale=None,
            k_rope_offset=None,
            c_kv_offset=None,
            epsilon=1e-5,
            cache_mode="PA_BNSD",
            is_output_kv=True,
        )
        k_cache_ref, v_cache_ref, k_rope_ref, c_kv_ref = _enflame_cpu_reference(
            kv, gamma, cos, sin, index, ref_k_cache, ref_ckv_cache, 1e-5
        )
        torch.testing.assert_close(
            k_rope_ref, k_rope, atol=ASCEND_ATOL, rtol=ASCEND_RTOL
        )
        torch.testing.assert_close(
            k_cache_ref, k_cache, atol=ASCEND_ATOL, rtol=ASCEND_RTOL
        )
        torch.testing.assert_close(
            v_cache_ref, ckv_cache, atol=ASCEND_ATOL, rtol=ASCEND_RTOL
        )
        torch.testing.assert_close(c_kv_ref, c_kv, atol=ASCEND_ATOL, rtol=ASCEND_RTOL)
    finally:
        if saved is not None:
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = saved
