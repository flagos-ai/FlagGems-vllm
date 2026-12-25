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

import importlib
import importlib.util
import math
import os
import random
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import pytest
import torch

import flaggems_vllm
from tests.test_flash_mla_with_kvcache_w8a8 import SUPPORTED as DENSE_SUPPORTED
from tests.test_flash_mla_with_kvcache_w8a8 import (
    ascend_three_chunk_inputs,
    assert_w8a8_output_close,
    quantize_ascend_dense_int8,
    quantize_dense_fp8,
    quantize_dense_int8,
)

from . import conftest as cfg
from .accuracy_utils import gems_assert_close, gems_assert_equal, to_cpu, to_reference

HAS_CUDA_FP8_MLA = flaggems_vllm.vendor_name == "nvidia" and DENSE_SUPPORTED
MTHREADS_FP8_MLA = flaggems_vllm.vendor_name == "mthreads" and (
    "flash_mla_sparse_fwd_w8a8"
    in dict(flaggems_vllm.runtime.backend.get_customized_ops())
)
PPU_SPARSE_SUPPORTED = (
    "flash_mla_sparse_fwd_w8a8"
    in dict(flaggems_vllm.runtime.backend.get_customized_ops())
    and flaggems_vllm.vendor_name == "thead"
)
HAS_FP8_MLA = HAS_CUDA_FP8_MLA or MTHREADS_FP8_MLA

sparse_int8_registered = flaggems_vllm.vendor_name in (
    "hygon",
    "metax",
) and "flash_mla_sparse_fwd_w8a8" in dict(
    flaggems_vllm.runtime.backend.get_customized_ops()
)
HYGON_INT8_MLA = flaggems_vllm.vendor_name == "hygon" and sparse_int8_registered
METAX_INT8_MLA = flaggems_vllm.vendor_name == "metax" and sparse_int8_registered
IS_ASCEND_SPARSE_MODULE = (
    flaggems_vllm.vendor_name == "ascend"
    and "flash_mla_sparse_fwd_w8a8"
    in dict(flaggems_vllm.runtime.backend.get_customized_ops())
)
ASCEND_INT8_SPARSE = (
    IS_ASCEND_SPARSE_MODULE
    and flaggems_vllm.runtime.torch_device_fn.is_available()
    and bool(
        getattr(
            flaggems_vllm.flash_mla_sparse_fwd_w8a8,
            "is_available",
            lambda: False,
        )()
    )
)
ASCEND_OUTPUT_ATOL = 1e-2
ASCEND_LSE_ATOL = 2e-4

if MTHREADS_FP8_MLA:
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_sparse_fwd_w8a8 import (
        prepare_flash_mla_sparse_fwd_w8a8,
    )
else:
    prepare_flash_mla_sparse_fwd_w8a8 = None


PAGE_TOKENS = 64
NOPE = 448
ROPE = 64
GROUP = 64
SCALE_BYTES = 8
DATA_BYTES = NOPE + ROPE * 2
TOKEN_BYTES = DATA_BYTES + SCALE_BYTES
PAGE_PAYLOAD = PAGE_TOKENS * TOKEN_BYTES
PAGE_STRIDE = ((PAGE_PAYLOAD + DATA_BYTES - 1) // DATA_BYTES) * DATA_BYTES


def pack_v4_cache(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return native packed pages and the corresponding BF16 reference KV."""
    tokens = kv.shape[0]
    assert tokens > 0 and kv.shape == (tokens, 1, NOPE + ROPE)
    assert kv.dtype == torch.bfloat16

    pages = (tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
    padded = torch.zeros(
        (pages * PAGE_TOKENS, NOPE + ROPE), dtype=kv.dtype, device=kv.device
    )
    padded[:tokens].copy_(kv[:, 0])
    padded = padded.view(pages, PAGE_TOKENS, NOPE + ROPE)
    groups = (
        padded[..., :NOPE].float().reshape(pages, PAGE_TOKENS, NOPE // GROUP, GROUP)
    )
    exponent = (groups.abs().amax(-1) / 448.0).clamp_min(1.0e-4).log2().ceil()
    scales = torch.exp2(exponent)
    fp8 = (groups / scales[..., None]).to(torch.float8_e4m3fn)

    page_bytes = torch.zeros((pages, PAGE_STRIDE), dtype=torch.uint8, device=kv.device)
    data_end = PAGE_TOKENS * DATA_BYTES
    payload = page_bytes[:, :data_end].view(pages, PAGE_TOKENS, DATA_BYTES)
    payload[..., :NOPE] = fp8.view(torch.uint8).reshape(pages, PAGE_TOKENS, NOPE)
    payload[..., NOPE:] = padded[..., NOPE:].contiguous().view(torch.uint8)
    scale = page_bytes[:, data_end:PAGE_PAYLOAD].view(pages, PAGE_TOKENS, SCALE_BYTES)
    scale[..., : NOPE // GROUP] = (exponent + 127).to(torch.uint8)

    reference = padded.clone()
    reference[..., :NOPE] = (fp8.float() * scales[..., None]).reshape(
        pages, PAGE_TOKENS, NOPE
    )
    packed = page_bytes[:, :PAGE_PAYLOAD].view(pages, PAGE_TOKENS, 1, TOKEN_BYTES)
    return packed, reference.view(-1, 1, NOPE + ROPE)[:tokens]


def quantize_v4_query(q: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Prepare the native V4 448 FP8 Q and 64 BF16 RoPE."""
    batch, heads, width = q.shape
    assert width == NOPE + ROPE and q.dtype == torch.bfloat16
    blocks = q[..., :NOPE].float().reshape(batch, heads, NOPE // GROUP, GROUP)
    exponent = (blocks.abs().amax(-1) / 448.0).clamp_min(1.0e-4).log2().ceil()
    scales = torch.exp2(exponent)
    fp8 = (blocks / scales[..., None]).to(torch.float8_e4m3fn)
    rope = q[..., NOPE:].contiguous()
    reference = q.clone()
    reference[..., :NOPE] = (fp8.float() * scales[..., None]).reshape(
        batch, heads, NOPE
    )
    return fp8.reshape(batch, heads, NOPE), rope, scales, reference


def native_v4_inputs(inputs):
    query, kv, indices, scale, value_dim, sink, length = inputs
    if sink is not None or length is not None:
        raise ValueError("Native V4 benchmark requires fixed top-k without sinks")
    fp8, rope, scales, query_reference = quantize_v4_query(query)
    cache, kv_reference = pack_v4_cache(kv)
    baseline = query_reference, kv_reference, indices, scale, value_dim, sink, length
    packed = (
        fp8[:, None],
        rope[:, None],
        cache,
        None,
        scales[:, None],
        None,
        indices,
        scale,
    )
    return baseline, packed


@lru_cache(maxsize=1)
def flashmla_reference() -> ModuleType:
    """Load the explicitly selected, unmodified vLLM CUDA reference for tests only."""
    reference_path = os.environ.get("FLAGGEMS_FLASHMLA_REFERENCE_PATH")
    if reference_path:
        # Initialize Torch shared libraries before loading the CUDA extension.
        importlib.import_module("torch")
        source = Path(reference_path).resolve()
        package_root = source.parents[2]
        parent = sys.modules.get("vllm")
        if parent is None:
            # The approved CUDA source only imports its extension;
            # do not initialize serving.
            parent = ModuleType("vllm")
            parent.__path__ = [str(package_root)]
            sys.modules["vllm"] = parent
            created_parent = True
        else:
            created_parent = False

        for module_name in ("_flashmla_C", "_flashmla_extension_C"):
            qualified = f"vllm.{module_name}"
            if qualified in sys.modules:
                continue
            candidates = sorted(package_root.glob(f"{module_name}*.so"))
            if not candidates:
                raise RuntimeError(
                    f"missing CUDA reference extension: {package_root}/{module_name}"
                )
            spec = importlib.util.spec_from_file_location(qualified, candidates[0])
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified] = module
            spec.loader.exec_module(module)
        name = "flaggems_vllm_test_flashmla_reference"
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if created_parent:
            del sys.modules["vllm"]
        return module
    try:
        module = importlib.import_module("vllm.v1.attention.ops.flashmla")
    except ImportError as error:
        raise RuntimeError(
            "vLLM CUDA SparseMLA reference is unavailable; set "
            "FLAGGEMS_FLASHMLA_REFERENCE_PATH to its unmodified CUDA interface"
        ) from error
    supported, reason = module.is_flashmla_sparse_supported()
    if not supported:
        raise RuntimeError(
            f"vLLM SparseMLA reference unavailable: {reason}. "
            "Set FLAGGEMS_FLASHMLA_REFERENCE_PATH to the approved CUDA reference "
            "interface; required benchmarks must not be skipped."
        )
    return module


def make_sparse_inputs(shape, dtype=torch.bfloat16, *, sm_scale=None):
    s_q, h_q, d_qk, s_kv, h_kv, topk, d_v = shape[:7]
    sink, length, seed = shape[7:] if len(shape) == 10 else (False, False, 0)
    random.seed(seed)
    torch.manual_seed(seed)
    device = flaggems_vllm.device
    q = torch.randn((s_q, h_q, d_qk), dtype=dtype, device=device) / 10
    q = (q + (random.random() - 0.5) / 10).clamp_(-10, 10)
    kv = torch.randn((s_kv, h_kv, d_qk), dtype=dtype, device=device) / 10
    kv = (kv + (random.random() - 0.5) / 10).clamp_(-10, 10)

    # Coprime strides select unique tokens without allocating an SQ-by-SKV matrix.
    positions = torch.arange(min(s_kv, topk), dtype=torch.int64)
    indices = torch.full((s_q, topk), -1, dtype=torch.int32)
    for row in range(s_q if s_kv else 0):
        offset = random.randrange(s_kv)
        step = random.randrange(1, s_kv) if s_kv > 1 else 1
        while math.gcd(step, s_kv) != 1:
            step = step + 1 if step + 1 < s_kv else 1
        indices[row, : positions.numel()] = (offset + step * positions) % s_kv
    indices = indices[:, None].to(device)

    attn_sink = None
    if sink:
        attn_sink = torch.randn((h_q,), dtype=torch.float32, device=device)
        mask = torch.randn((h_q,), dtype=torch.float32, device=device)
        attn_sink[mask < -0.5] = -torch.inf
        attn_sink[mask > 0.5] = torch.inf
    else:
        pass
    topk_length = (
        torch.randint(
            0, max(topk + 1, 64), (s_q,), dtype=torch.int32, device=device
        ).clamp_max(topk)
        if length
        else None
    )
    if sm_scale is None:
        sm_scale = d_qk**-0.5 if HYGON_INT8_MLA and d_qk == 576 else 0.5
    return q, kv, indices, sm_scale, d_v, attn_sink, topk_length


def _pack_sparse_qkv(q, kv, *, power_of_two=False, int8=False):
    pages = math.ceil(kv.shape[0] / 64)
    if kv.shape[0] % 64:
        cache = kv.new_zeros((pages * 64, *kv.shape[1:]))
        cache[: kv.shape[0]].copy_(kv)
        kv = cache
    quantize = quantize_dense_int8 if int8 else quantize_dense_fp8
    q_nope, q_rope, q_scale, _ = quantize(
        q[:, None], dequantize=False, power_of_two=power_of_two
    )
    k_nope, k_rope, k_scale, _ = quantize(
        kv.view(pages, 64, *kv.shape[1:]), dequantize=False, power_of_two=power_of_two
    )
    return q_nope, q_rope, k_nope, k_rope, q_scale, k_scale


def quantize_sparse_fp8_fixture(
    q,
    kv,
    indices,
    sm_scale,
    value_dim,
    attn_sink=None,
    topk_length=None,
    *,
    int8=False,
    power_of_two=False,
):
    if value_dim != 512:
        raise ValueError("W8A8 sparse MLA requires value_dim=512")
    return (
        *_pack_sparse_qkv(q, kv[:, 0], power_of_two=power_of_two, int8=int8),
        torch.where((indices >= 0) & (indices < kv.shape[0]), indices, -1),
        sm_scale,
        attn_sink,
        topk_length,
    )


def assert_sparse_fixture_close(output, lse, reference, reference_lse):
    reference = to_reference(reference)
    reference_lse = to_reference(reference_lse)
    output = to_cpu(output, reference)
    lse = to_cpu(lse, reference_lse)
    assert_w8a8_output_close(output, reference)
    gems_assert_equal(torch.isposinf(lse), torch.isposinf(reference_lse))
    gems_assert_equal(torch.isneginf(lse), torch.isneginf(reference_lse))
    finite = torch.isfinite(reference_lse)
    scaled_error = (lse[finite].float() - reference_lse[finite].float()) / (
        0.025 + 0.002 * reference_lse[finite].float().abs()
    )
    gems_assert_close(
        scaled_error, torch.zeros_like(scaled_error), torch.float32, atol=1.0
    )


def dequantize_sparse_rows(content, rope, scale):
    values = content.float()
    if rope.shape[-1]:
        values = torch.cat((values, rope.float()), -1)
    return values * scale


def make_mthreads_sparse_inputs(batch, heads, topk, tokens, dtype, rope_dim, seed):
    shape = (batch, heads, 576, tokens, 1, topk, 512, False, False, seed)
    query, cache, indices, *_ = make_sparse_inputs(shape)
    width = 512 + rope_dim
    q, qr, kv, kr, qs, ks = _pack_sparse_qkv(
        query[..., :width], cache[..., :width], power_of_two=True
    )
    native_q = torch.empty(
        (*q.shape[:-1], width), dtype=torch.bfloat16, device=q.device
    )
    # Keep FP8 casts within the muDNN unary datacast launch limit.
    chunk = max(1, (1 << 23) // max(1, heads * 512))
    for first in range(0, batch, chunk):
        rows = slice(first, first + chunk)
        native_q[rows] = dequantize_sparse_rows(q[rows], qr[rows], qs[rows])
    return [q, qr.to(dtype), kv, kr.to(dtype), qs, ks, indices], native_q


def mthreads_sparse_reference(
    inputs,
    *,
    attn_sink=None,
    topk_length=None,
    softmax_scale=None,
    reference_device=None,
    chunk_rows=16,
):
    if reference_device is None:
        reference_device = "cpu" if cfg.TO_CPU else inputs[0].device
    q, qr, kv, kr, qs, ks, indices = (tensor.to(reference_device) for tensor in inputs)
    attn_sink = None if attn_sink is None else attn_sink.to(reference_device)
    topk_length = (
        None if topk_length is None else topk_length.to(reference_device).flatten()
    )
    batch, queries, heads, _ = q.shape
    dims = 512 + qr.shape[-1]
    rows = batch * queries
    q = q.view(rows, heads, 512)
    qr = qr.view(rows, heads, qr.shape[-1])
    qs = qs.view(rows, heads, 1)
    tokens = kv.shape[0] * 64
    kv = kv.view(tokens, 1, 512)
    kr = kr.view(tokens, 1, kr.shape[-1])
    ks = ks.view(tokens, 1, 1)
    # Invalid indices must contribute zero even when token zero contains NaNs.
    cache = torch.empty(
        (tokens + 1, 1, dims), dtype=torch.float32, device=reference_device
    )
    cache[tokens].zero_()
    # Keep FP8 casts bounded: large unary datacast launches fail in muDNN.
    for first in range(0, tokens, 16384):
        last = min(first + 16384, tokens)
        cache[first:last] = dequantize_sparse_rows(
            kv[first:last], kr[first:last], ks[first:last]
        )
    selected = indices.view(rows, indices.shape[-1])
    scale = dims**-0.5 if softmax_scale is None else softmax_scale
    output = torch.empty(
        (rows, heads, 512), dtype=torch.float32, device=reference_device
    )
    lse = torch.empty((rows, heads), dtype=torch.float32, device=reference_device)
    if topk_length is not None:
        positions = torch.arange(selected.shape[-1], device=reference_device)
    for begin in range(0, rows, chunk_rows):
        end = min(begin + chunk_rows, rows)
        query = dequantize_sparse_rows(q[begin:end], qr[begin:end], qs[begin:end])
        ids = selected[begin:end]
        valid = (ids >= 0) & (ids < tokens)
        if topk_length is not None:
            valid &= positions < topk_length[begin:end, None]
        keys = cache.index_select(0, ids.masked_fill(~valid, tokens).flatten()).view(
            end - begin, selected.shape[-1], dims
        )
        scores = (query @ keys.transpose(1, 2)) * scale
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        empty = ~valid.any(dim=-1, keepdim=True)
        # muDNN logsumexp can produce NaN on rows filled with -inf.
        logsum = torch.logsumexp(scores.masked_fill(empty[..., None], 0.0), dim=-1)
        logsum = logsum.masked_fill(empty, -torch.inf)
        normalizer = logsum
        if attn_sink is not None:
            sink = attn_sink.expand_as(logsum)
            normalizer = torch.logsumexp(torch.stack((logsum, sink)), dim=0)
            normalizer = torch.where(torch.isneginf(sink), logsum, normalizer)
            normalizer = normalizer.masked_fill(torch.isposinf(sink), torch.inf)
        normalizer = normalizer.masked_fill(empty, torch.inf)
        output[begin:end] = torch.exp(scores - normalizer[..., None]) @ keys[..., :512]
        lse[begin:end] = logsum.masked_fill(empty, torch.inf)
    return output.view(batch, queries, heads, 512), lse.view(
        batch, queries, heads
    ).transpose(1, 2)


def assert_mthreads_sparse_accuracy(actual, expected, *, output_atol=None):
    ref_output, ref_lse = expected
    output, lse = actual
    assert output.shape == ref_output.shape and lse.shape == ref_lse.shape
    # Compare every row while bounding casts and copies to the same small size.
    for first in range(0, output.shape[0], 16):
        last = min(first + 16, output.shape[0])
        value = output[first:last].to(ref_output.device)
        logsum = lse[first:last].to(ref_lse.device)
        reference_value = ref_output[first:last]
        reference_logsum = ref_lse[first:last]
        if output_atol is None:
            assert_w8a8_output_close(value, reference_value)
        else:
            assert torch.isfinite(value).all(), "Non-finite W8A8 output"
            assert torch.isfinite(reference_value).all(), "Non-finite W8A8 reference"
            gems_assert_close(value, reference_value, value.dtype, atol=output_atol)
        gems_assert_close(logsum, reference_logsum, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not (HAS_FP8_MLA or sparse_int8_registered or PPU_SPARSE_SUPPORTED)
    and flaggems_vllm.vendor_name != "enflame",
    reason="Sparse W8A8 MLA backend is unavailable",
)
@pytest.mark.parametrize(
    "shape",
    [
        (4, 64, 512, 95, 1, 128, 512, False, False, 0),
        (4, 128, 512, 592, 1, 256, 512, True, True, 1),
        (4, 64, 576, 95, 1, 128, 512, False, False, 2),
        (4, 128, 576, 1592, 1, 512, 512, True, True, 3),
        (62, 64, 512, 1521, 1, 512, 512, True, False, 4),
        (62, 128, 576, 98816, 1, 256, 512, False, True, 5),
        (547, 64, 512, 98816, 1, 8320, 512, False, False, 195),
    ]
    + (
        [
            (16, 64, 512, 675, 1, 640, 512, True, True, 7),
            (16, 64, 512, 8461, 1, 8320, 512, True, True, 8),
        ]
        if HYGON_INT8_MLA
        else []
    ),
)
def test_flash_mla_sparse_flashmla(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    if HYGON_INT8_MLA:
        inputs[2][1, 0, :2] = 1
        packed = pack_hygon_fixture(*inputs)
        packed[6][1, 0, 2] = packed[2].shape[0] * 64
        output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
        assert_sparse_int8_reference(packed, inputs[1].shape[0], output, lse)
        return
    if METAX_INT8_MLA:
        packed, _, _ = pack_metax_fixture(*inputs)
        check_sparse_int8(packed, flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed))
        return
    packed = quantize_sparse_fp8_fixture(*inputs, int8=PPU_SPARSE_SUPPORTED)
    if flaggems_vllm.vendor_name == "enflame":
        expected, expected_lse = mthreads_sparse_reference(
            packed[:7],
            softmax_scale=packed[7],
            attn_sink=packed[8],
            topk_length=packed[9],
        )
        output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
        assert_sparse_fixture_close(
            output[:, 0], lse[:, :, 0], expected[:, 0], expected_lse[:, :, 0]
        )
        return
    if MTHREADS_FP8_MLA or PPU_SPARSE_SUPPORTED:
        expected = mthreads_sparse_reference(
            packed[:7],
            softmax_scale=packed[7],
            attn_sink=packed[8],
            topk_length=packed[9],
        )
        if PPU_SPARSE_SUPPORTED:
            actual = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
                *packed, cache_tokens=inputs[1].shape[0]
            )
            assert_mthreads_sparse_accuracy(actual, expected, output_atol=2e-3)
        else:
            assert_mthreads_sparse_accuracy(
                flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed), expected
            )
        return
    reference, _, reference_lse = flashmla_reference().flash_mla_sparse_fwd(*inputs)
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert_sparse_fixture_close(output[:, 0], lse[:, :, 0], reference, reference_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("tokens, topk", [(0, 128), (64, 0)])
def test_mthreads_empty_attention(tokens, topk):
    packed, _ = make_mthreads_sparse_inputs(
        4, 64, topk, tokens, torch.bfloat16, 0, seed=42
    )
    run, (output, lse) = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    output.fill_(1)
    lse.zero_()
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(run(), expected)
    assert torch.all(output == 0)
    assert torch.all(torch.isposinf(lse))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mthreads_k128_prepared_row_update(dtype):
    packed, _ = make_mthreads_sparse_inputs(129, 64, 128, 4096, dtype, 0, seed=42)
    run, _ = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    # One CTA can own both rejected and accepted queries in the same call.
    packed[6][0].fill_(-1)
    packed[4][1].mul_(256)
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(run(), expected)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mthreads_v32_prepared_scale_update(dtype):
    packed, _ = make_mthreads_sparse_inputs(4, 64, 2048, 4096, dtype, 64, seed=42)
    packed[6][0].fill_(-1)
    run, actual = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(actual, expected)

    # A larger, non-power-of-two scale exercises the IEEE FP32 recomputation.
    packed[4][1::2].mul_(4.03125)
    packed[5].mul_(4.03125)
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(run(), expected)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("rows, first_row", ((64, 0), (132, 130), (193, 191), (512, 0)))
def test_mthreads_v32_prepared_rope_update(rows, first_row):
    packed, _ = make_mthreads_sparse_inputs(
        rows, 64, 2048, 4096, torch.bfloat16, 64, seed=42
    )
    empty_row, updated_row = first_row, first_row + 1
    packed[6][empty_row].fill_(-1)
    packed[6][updated_row, 0].masked_fill_(packed[6][updated_row, 0] == 0, -1)
    packed[6][updated_row, 0, 0] = 0
    run, _ = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    affected_rows = slice(first_row, first_row + 2)
    reference_inputs = [
        tensor[affected_rows] if index in (0, 1, 4, 6) else tensor
        for index, tensor in enumerate(packed)
    ]

    # The shape and address are fixed, but the error check must read the
    # current selected key. Use the softmax reference for the two touched rows.
    packed[3].view(-1, 64)[0].copy_(packed[1][updated_row, 0, 0].sign() * 32768.0)
    expected = mthreads_sparse_reference(reference_inputs)
    output, lse = run()
    assert_mthreads_sparse_accuracy(
        (output[affected_rows], lse[affected_rows]), expected
    )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize(
    "rows, cache_component",
    (
        pytest.param(576, 2, id="content"),
        pytest.param(576, 3, id="rope"),
        pytest.param(576, 5, id="scale"),
        pytest.param(64, 2, id="split-content"),
        pytest.param(64, 3, id="split-rope"),
        pytest.param(64, 5, id="split-scale"),
    ),
)
def test_mthreads_v32_nan_in_unselected_sentinel(rows, cache_component):
    packed, _ = make_mthreads_sparse_inputs(
        rows, 64, 2048, 4096, torch.bfloat16, 64, seed=42
    )
    indices = packed[-1]
    indices.masked_fill_(indices == 0, 1)
    indices[0].fill_(-1)
    indices[1, 0, 0] = -1
    indices[2].remainder_(4095).add_(1)
    reference_inputs = [
        data[:3] if i in (0, 1, 4, 6) else data for i, data in enumerate(packed)
    ]
    run, _ = prepare_flash_mla_sparse_fwd_w8a8(*packed)

    # No query selects key zero. Invalid indices must not expose it to PV.
    if cache_component == 2:
        packed[2].view(torch.uint8).flatten()[0] = 0x7F
    else:
        packed[cache_component].flatten()[0] = float("nan")
    expected = mthreads_sparse_reference(reference_inputs)
    output, lse = run()
    assert_mthreads_sparse_accuracy((output[:3], lse[:3]), expected)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize(
    "rows, topk, rope_dim",
    [
        pytest.param(4, 640, 0, id="m1-short"),
        pytest.param(129, 128, 0, id="m1-large"),
        pytest.param(64, 2048, 64, id="v32-mixed"),
        pytest.param(576, 2048, 64, id="v32-large"),
    ],
)
def test_mthreads_cache_tokens(rows, topk, rope_dim):
    # Partial last page (not a multiple of 16 or 64) with poisoned tail tokens.
    cache_tokens = 4077
    packed, _ = make_mthreads_sparse_inputs(
        rows, 64, topk, cache_tokens, torch.bfloat16, rope_dim, seed=17
    )
    indices = packed[-1]
    indices[0].fill_(-1)
    indices[1, 0, ::4] = cache_tokens + 3
    indices[2, 0, ::5] = cache_tokens
    # Poison padded tail entries beyond cache_tokens to verify strict bounds masking.
    packed[5].view(-1)[cache_tokens:] = float("nan")
    if rope_dim:
        packed[3].view(-1, rope_dim)[cache_tokens:] = float("nan")
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        *packed, cache_tokens=cache_tokens
    )
    assert torch.isfinite(output).all()
    clean_indices = torch.where((indices >= 0) & (indices < cache_tokens), indices, -1)
    clean_ks = packed[5].clone()
    clean_ks.view(-1)[cache_tokens:] = 0.0
    clean_kr = packed[3].clone()
    if rope_dim:
        clean_kr.view(-1, rope_dim)[cache_tokens:] = 0.0
    sample = slice(0, min(rows, 4))
    ref_inputs = [
        packed[0][sample],
        packed[1][sample],
        packed[2],
        clean_kr,
        packed[4][sample],
        clean_ks,
        clean_indices[sample],
    ]
    expected = mthreads_sparse_reference(ref_inputs)
    assert_mthreads_sparse_accuracy((output[sample], lse[sample]), expected)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
def test_mthreads_cache_tokens_edge_cases():
    packed, _ = make_mthreads_sparse_inputs(
        4, 64, 128, 128, torch.bfloat16, 64, seed=29
    )
    max_tokens = packed[2].shape[0] * 64
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed, cache_tokens=0)
    assert torch.all(output == 0)
    assert torch.all(torch.isposinf(lse))
    for bad in (True, -1, max_tokens + 1, 1.5):
        with pytest.raises(ValueError, match="cache_tokens"):
            flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed, cache_tokens=bad)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not HAS_CUDA_FP8_MLA, reason="FP8 MLA requires NVIDIA Hopper and TLE"
)
@pytest.mark.parametrize("unaligned", [(0, 1), (2, 3)], ids=["query", "cache"])
@pytest.mark.parametrize("qk_dim", [512, 576])
def test_v32_unaligned_rows(unaligned, qk_dim):
    inputs = make_sparse_inputs((32, 64, qk_dim, 2048, 1, 128, 512, False, False, 13))
    packed = list(quantize_sparse_fp8_fixture(*inputs))
    for index in unaligned:
        tensor = packed[index]
        storage = tensor.new_empty((*tensor.shape[:-1], tensor.shape[-1] + 1))
        packed[index] = storage[..., 1:].copy_(tensor)
    ref, _, ref_lse = flashmla_reference().flash_mla_sparse_fwd(*inputs)
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert_sparse_fixture_close(out[:, 0], lse[:, :, 0], ref, ref_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not HAS_CUDA_FP8_MLA, reason="FP8 MLA requires NVIDIA Hopper and TLE"
)
@pytest.mark.parametrize(
    "shape",
    [
        (4, 64, 512, 256, 1, 128, 512, False, False, 10),
        (64, 64, 512, 512, 1, 128, 512, False, False, 11),
        (16, 64, 512, 1024, 1, 640, 512, False, False, 12),
        (64, 64, 512, 1024, 1, 640, 512, False, False, 13),
        (4, 64, 512, 9216, 1, 8320, 512, False, False, 14),
        # Exercises model1_pack_rows + packed V32 + model1_repair(PACKED=True).
        (128, 64, 512, 1024, 1, 640, 512, False, False, 15),
        # Exercises model1_fp8 with splits > 8 and 128 heads.
        (4, 128, 512, 9216, 1, 8320, 512, False, False, 16),
        # Exercises model1_fp8 single-split path (batch > 64, batch*topk < 8*tokens).
        (72, 64, 512, 16384, 1, 640, 512, False, False, 17),
    ],
)
def test_flash_mla_sparse_native_v4(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    baseline, packed = native_v4_inputs(inputs)
    reference, _, reference_lse = flashmla_reference().flash_mla_sparse_fwd(*baseline)
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    for columns in (slice(None), slice(NOPE, None)):
        assert_sparse_fixture_close(
            output[:, 0, :, columns],
            lse[:, :, 0],
            reference[..., columns],
            reference_lse,
        )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not HAS_CUDA_FP8_MLA, reason="FP8 MLA requires NVIDIA Hopper and TLE"
)
@pytest.mark.parametrize(
    "batch,skv,topk",
    [
        # Exercises model1_fp8 repair with partial last page and large logits.
        (72, 16350, 640),
        # Exercises model1_pack_rows repair with skewed RoPE and wide scales.
        (128, 1024, 640),
    ],
    ids=["model1_fp8_repair", "model1_pack_repair"],
)
def test_flash_mla_sparse_native_v4_repair_and_sentinel(batch, skv, topk):
    inputs = make_sparse_inputs((batch, 64, 512, skv, 1, topk, 512, False, False, 23))
    q, kv, indices, _, dv, sink, length = inputs
    # Amplify query scale on selected rows to trigger QK_RECOMPUTE_THRESHOLD repair.
    q[1].mul_(16.0)
    # Force unselected sentinel token 0 out of all index rows and poison
    # its E8M0 bytes with 0xFF.
    indices.clamp_(min=1)
    indices[0].fill_(-1)
    indices[1, :, ::4] = -1
    baseline, packed = native_v4_inputs((q, kv, indices, 1.0, dv, sink, length))
    packed_cache = packed[2].clone()
    page_bytes = packed_cache.view(packed_cache.shape[0], -1)
    page_bytes[0, 36864 : 36864 + 8].fill_(0xFF)
    packed_poisoned = (*packed[:2], packed_cache, *packed[3:])
    reference, _, reference_lse = flashmla_reference().flash_mla_sparse_fwd(*baseline)
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        *packed_poisoned, cache_tokens=skv
    )
    for columns in (slice(None), slice(NOPE, None)):
        assert_sparse_fixture_close(
            output[:, 0, :, columns],
            lse[:, :, 0],
            reference[..., columns],
            reference_lse,
        )


@contextmanager
def disable_tf32():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _pack_sparse_int8_fixture(
    q,
    kv,
    indices,
    sm_scale,
    value_dim,
    attn_sink=None,
    topk_length=None,
    *,
    power_of_two: bool,
    return_native: bool = False,
):
    if value_dim != 512 or kv.shape[1] != 1:
        raise ValueError("Sparse W8A8 MLA requires value_dim=512 and one KV head")
    skv = kv.shape[0]
    pages = math.ceil(skv / 64)
    cache = kv[:, 0]
    if skv % 64:
        cache = torch.nn.functional.pad(cache, (0, 0, 0, pages * 64 - skv))
    rope_dtype = torch.bfloat16 if power_of_two else q.dtype

    def quantize(tensor):
        tensor_f = tensor.float()
        scale = tensor_f[..., :512].abs().amax(-1, keepdim=True) / 127.0
        scale = (
            torch.where(scale > 0, torch.exp2(torch.ceil(torch.log2(scale))), 1.0)
            if power_of_two
            else scale.clamp_min(1e-30)
        )
        nope = (tensor_f[..., :512] / scale).round().clamp(-127, 127).to(torch.int8)
        rope = (tensor_f[..., 512:] / scale).to(rope_dtype).contiguous()
        native = (
            (torch.cat((nope.float(), rope.float()), -1) * scale).to(rope_dtype)
            if return_native
            else None
        )
        return nope, rope, scale, native

    q_nope, q_rope, q_scale, native_q = quantize(q)
    k_nope, k_rope, k_scale, native_kv = quantize(cache)
    if not power_of_two and pages * 64 != skv:
        k_scale[skv:].fill_(1)
    packed = (
        q_nope[:, None],
        q_rope[:, None],
        k_nope.view(pages, 64, 512),
        k_rope.view(pages, 64, q_rope.shape[-1]),
        q_scale[:, None],
        k_scale.view(pages, 64, 1),
        torch.where((indices >= 0) & (indices < skv), indices, -1),
        sm_scale,
        attn_sink,
        topk_length,
    )
    if return_native:
        return packed, native_q, None if native_kv is None else native_kv[:, None]
    return packed


def pack_hygon_fixture(*args, **kwargs):
    return _pack_sparse_int8_fixture(*args, **kwargs, power_of_two=False)


def pack_metax_fixture(*args, **kwargs):
    return _pack_sparse_int8_fixture(
        *args, **kwargs, power_of_two=True, return_native=True
    )


def dequantize_sparse_int8_fixture(packed, skv, dtype):
    q_nope, q_rope, kv_nope, kv_rope, q_scale, k_scale, indices, sm, sink, length = (
        packed
    )
    q = torch.cat((q_nope.float(), q_rope.float()), -1) * q_scale
    q = q.flatten(0, 1)
    indices = indices.flatten(0, 1)[:, None]
    k_nope = kv_nope.view(-1, 512)[:skv]
    k_rope = kv_rope.view(kv_nope.shape[0] * 64, q_rope.shape[-1])[:skv]
    k = torch.cat((k_nope.float(), k_rope.float()), -1) * k_scale.view(-1, 1)[:skv]
    return q.to(dtype), k[:, None].to(dtype), indices, sm, 512, sink, length


def assert_sparse_int8_close(output, lse, reference, reference_lse, *, lse_atol=2e-4):
    reference = to_reference(reference)
    reference_lse = to_reference(reference_lse)
    output = to_cpu(output, reference)
    lse = to_cpu(lse, reference_lse)
    assert_w8a8_output_close(output, reference)
    gems_assert_equal(torch.isposinf(lse), torch.isposinf(reference_lse))
    finite = torch.isfinite(reference_lse)
    if finite.any():
        gems_assert_close(
            lse[finite], reference_lse[finite], torch.float32, atol=lse_atol
        )


def assert_sparse_int8_reference(packed, skv, output, lse, *, row_indices=None):
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    q, kv, indices, sm, dv, sink, length = dequantize_sparse_int8_fixture(
        packed, skv, torch.float32
    )
    output = output.flatten(0, 1)
    lse = lse.transpose(1, 2).flatten(0, 1)
    if row_indices is not None:
        q = q[row_indices]
        indices = indices[row_indices]
        output = output[row_indices]
        lse = lse[row_indices]
        if length is not None:
            length = length[row_indices]
    q_ref = to_reference(q)
    kv_ref = to_reference(kv)
    indices_ref = to_reference(indices)
    sink_ref = to_reference(sink)
    length_ref = to_reference(length)
    with disable_tf32():
        for begin in range(0, q_ref.shape[0], 8):
            part = slice(begin, begin + 8)
            reference, _, reference_lse = (
                FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
                    q_ref[part].shape[0],
                    kv_ref.shape[0],
                    q_ref.shape[1],
                    kv_ref.shape[1],
                    q_ref.shape[2],
                    indices_ref.shape[2],
                    q_ref[part],
                    kv_ref,
                    indices_ref[part],
                    sm,
                    dv,
                    sink_ref,
                    length_ref[part] if length_ref is not None else None,
                )
            )
            assert_sparse_int8_close(output[part], lse[part], reference, reference_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not HYGON_INT8_MLA, reason="Sparse INT8 MLA is not registered")
@pytest.mark.parametrize("topk", [0, 65])
def test_sparse_int8_multiquery_fp16(topk):
    # SQ=2 also exercises the head-major LSE layout.
    inputs = make_sparse_inputs((4, 16, 576, 71, 1, max(topk, 1), 512), torch.float16)
    packed = pack_hygon_fixture(*inputs)
    q, rope, k, kr, qs, ks, indices, sm, sink, length = packed
    packed = (
        q.view(2, 2, 16, 512),
        rope.view(2, 2, 16, 64),
        k,
        kr,
        qs.view(2, 2, 16, 1),
        ks,
        indices[..., :topk].view(2, 2, topk),
        sm,
        sink,
        length,
    )
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert output.dtype == torch.float16 and output.shape == (2, 2, 16, 512)
    assert lse.dtype == torch.float32 and lse.shape == (2, 16, 2)
    if topk == 0:
        expected_out = to_reference(torch.zeros_like(output))
        expected_inf = to_reference(torch.ones_like(lse, dtype=torch.bool))
        gems_assert_equal(to_cpu(output, expected_out), expected_out)
        gems_assert_equal(to_cpu(torch.isposinf(lse), expected_inf), expected_inf)
    else:
        assert_sparse_int8_reference(packed, inputs[1].shape[0], output, lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not HYGON_INT8_MLA, reason="Sparse INT8 MLA is not registered")
@pytest.mark.parametrize(
    "batch,sq,heads,skv,dtype,clustered,seed",
    [
        # Exercises staged V32 with tile-location ordering, BV=256, SQ=2, and FP16.
        (32, 2, 64, 65536, torch.float16, True, 11),
        # Exercises staged V32 with H=128, BV=128, and bitcast P14 rounding.
        (32, 1, 128, 4096, torch.bfloat16, False, 12),
    ],
)
def test_sparse_int8_v32_staged(batch, sq, heads, skv, dtype, clustered, seed):
    rows = batch * sq
    inputs = make_sparse_inputs(
        (rows, heads, 576, skv, 1, 2048, 512, True, True, seed), dtype=dtype
    )
    q, kv, indices, sm, dv, sink, length = inputs
    if clustered:
        # Nearby indices per tile trigger the KV-location sorting branch.
        offsets = torch.arange(2048, dtype=torch.int32, device=indices.device)
        starts = (
            torch.arange(rows, dtype=torch.int32, device=indices.device) * 31
        ) % skv
        indices = ((starts[:, None] + offsets[None, :]) % skv)[:, None]
        inputs = (q, kv, indices, sm, dv, sink, length)
    inputs[2][0].fill_(-1)
    inputs[2][1, 0, :2] = 7
    packed = pack_hygon_fixture(*inputs)
    q_nope, q_rope, k_lora, k_rope, q_scale, k_scale, idx, sm, sink, length = packed
    idx[1, 0, 2] = k_lora.shape[0] * 64
    packed = (
        q_nope.view(batch, sq, heads, 512),
        q_rope.view(batch, sq, heads, 64),
        k_lora,
        k_rope,
        q_scale.view(batch, sq, heads, 1),
        k_scale,
        idx.view(batch, sq, 2048),
        sm,
        sink,
        length,
    )
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert output.dtype == dtype and output.shape == (batch, sq, heads, 512)
    assert lse.dtype == torch.float32 and lse.shape == (batch, heads, sq)
    sample_rows = [0, 1, 2, 3, rows // 2, rows - 2, rows - 1]
    assert_sparse_int8_reference(packed, skv, output, lse, row_indices=sample_rows)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not HYGON_INT8_MLA, reason="Sparse INT8 MLA is not registered")
def test_sparse_int8_v32_vslice256():
    # H=64, D576, topk=2048 with SKV<65536 and 1024<=rows<4096 exercises VSlice=256.
    rows, skv = 1024, 4096
    inputs = make_sparse_inputs(
        (rows, 64, 576, skv, 1, 2048, 512, True, True, 13), dtype=torch.bfloat16
    )
    inputs[2][0].fill_(-1)
    inputs[2][1, 0, :2] = 5
    packed = pack_hygon_fixture(*inputs)
    packed[6][1, 0, 2] = packed[2].shape[0] * 64
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert output.shape == (rows, 1, 64, 512)
    assert lse.shape == (rows, 64, 1)
    sample_rows = [0, 1, 2, 511, 512, rows - 2, rows - 1]
    assert_sparse_int8_reference(packed, skv, output, lse, row_indices=sample_rows)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not HYGON_INT8_MLA, reason="Sparse INT8 MLA is not registered")
def test_sparse_int8_hygon_cache_tokens_and_inf_sink():
    skv = 100
    inputs = make_sparse_inputs(
        (4, 64, 576, skv, 1, 128, 512, True, False, 19), dtype=torch.bfloat16
    )
    packed = pack_hygon_fixture(*inputs)
    q_nope, q_rope, k_lora, k_rope, q_scale, k_scale, idx, sm, sink, length = packed
    # Place out-of-range physical IDs inside the padded tail of page 1 (100..127).
    idx_tail = idx.clone()
    idx_tail[1, 0, ::4] = 105
    sink_inf = sink.clone()
    sink_inf[0] = float("inf")
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q_nope,
        q_rope,
        k_lora,
        k_rope,
        q_scale,
        k_scale,
        idx_tail,
        sm,
        sink_inf,
        length,
        cache_tokens=skv,
    )
    assert torch.isfinite(output).all()
    assert torch.all(output[:, :, 0, :] == 0)
    # Compare non-infinite sink heads against reference with valid masked indices.
    idx_valid = torch.where(idx_tail < skv, idx_tail, -1)
    ref_packed = (
        q_nope,
        q_rope,
        k_lora,
        k_rope,
        q_scale,
        k_scale,
        idx_valid,
        sm,
        sink,
        length,
    )
    out_finite, lse_finite = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q_nope,
        q_rope,
        k_lora,
        k_rope,
        q_scale,
        k_scale,
        idx_tail,
        sm,
        sink,
        length,
        cache_tokens=skv,
    )
    assert_sparse_int8_reference(ref_packed, skv, out_finite, lse_finite)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not HYGON_INT8_MLA, reason="Sparse INT8 MLA is not registered")
def test_sparse_int8_invalid_softmax_scale():
    inputs = make_sparse_inputs((2, 16, 512, 64, 1, 64, 512, False, False, 14))
    packed = list(pack_hygon_fixture(*inputs))
    with pytest.raises(TypeError):
        flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed[:7], True, *packed[8:])
    for bad_scale in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed[:7], bad_scale, *packed[8:])


requires_int8_mla = pytest.mark.skipif(
    not METAX_INT8_MLA, reason="INT8 MLA requires MetaX C550"
)


def prepare_sparse_int8(*args, **kwargs):
    from flaggems_vllm.runtime.backend._metax.ops.flash_mla_sparse_fwd_w8a8 import (
        prepare_flash_mla_sparse_fwd_w8a8,
    )

    return prepare_flash_mla_sparse_fwd_w8a8(*args, **kwargs)


def check_sparse_int8(packed, *outputs):
    q, qr, kv, kr, qs, ks, indices, scale, sink, lengths = packed
    rows = torch.linspace(
        0, q.shape[0] - 1, min(16, q.shape[0]), device=q.device
    ).long()
    with disable_tf32():
        expected = reference(
            (q[rows], qr[rows], kv, kr, qs[rows], ks, indices[rows]),
            attn_sink=sink,
            topk_length=None if lengths is None else lengths[rows],
            softmax_scale=scale,
        )
    for out, lse in outputs:
        assert_accuracy((out[rows], lse[rows]), expected)


def make_int8_inputs(
    batch, queries, heads, topk, pages=32, dtype=torch.bfloat16, rope_dim=64
):
    shape = (
        batch * queries,
        heads,
        512 + rope_dim,
        pages * 64,
        1,
        topk,
        512,
        False,
        False,
        42,
    )
    packed, _, _ = pack_metax_fixture(*make_sparse_inputs(shape))
    q, qr, kv, kr, qs, ks, indices = packed[:7]
    return [
        q.view(batch, queries, heads, 512),
        qr.view(batch, queries, heads, rope_dim).to(dtype),
        kv,
        kr.to(dtype),
        qs.view(batch, queries, heads, 1),
        ks,
        indices.view(batch, queries, topk),
    ]


def reference(inputs, *, attn_sink=None, topk_length=None, softmax_scale=None):
    q, qr, kv, kr, qs, ks, indices = map(to_reference, inputs)
    attn_sink = to_reference(attn_sink)
    topk_length = to_reference(topk_length)
    batch, queries, heads, _ = q.shape
    dims = 512 + qr.shape[-1]
    query = (torch.cat((q.float(), qr.float()), -1) * qs).view(-1, heads, dims)
    cache = (torch.cat((kv.float(), kr.float()), -1) * ks).view(-1, dims)
    indices = indices.flatten(0, 1)
    valid = (indices >= 0) & (indices < cache.shape[0])
    if topk_length is not None:
        positions = torch.arange(indices.shape[-1], device=indices.device)
        valid &= positions < topk_length.reshape(-1, 1)
    gathered = cache.index_select(0, indices.masked_fill(~valid, 0).flatten()).view(
        batch * queries, indices.shape[-1], dims
    )
    logits = query @ gathered.transpose(1, 2)
    logits *= dims**-0.5 if softmax_scale is None else softmax_scale
    logits.masked_fill_(~valid[:, None, :], float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    normalizer = lse if attn_sink is None else torch.logaddexp(lse, attn_sink)
    normalizer = normalizer.masked_fill(torch.isneginf(normalizer), float("inf"))
    output = torch.exp(logits - normalizer.unsqueeze(-1)) @ gathered[..., :512]
    lse = lse.masked_fill(torch.isneginf(lse), float("inf"))
    return output.view(batch, queries, heads, 512), lse.view(
        batch, queries, heads
    ).transpose(1, 2)


def assert_accuracy(actual, expected):
    assert_sparse_int8_close(*actual, *expected)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize("batch, topk", [(1, 1), (4, 256), (33, 64)])
def test_sink_before_fp16_store(batch, topk):
    inputs = make_int8_inputs(batch, 1, 64, topk, dtype=torch.float16)
    inputs[0].zero_()
    inputs[1].zero_()
    inputs[2].fill_(4)
    inputs[3].zero_()
    inputs[5].fill_(32768)
    inputs[-1].fill_(-1)
    inputs[-1][..., 0] = 0
    sink = torch.full((64,), math.log(3), device=inputs[0].device)
    sink[0] = torch.inf
    run, (out, lse) = prepare_sparse_int8(*inputs, attn_sink=sink)
    assert_accuracy((out, lse), reference(inputs, attn_sink=sink))
    sink.fill_(math.log(7))
    assert_accuracy(run(), reference(inputs, attn_sink=sink))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("queries", [1] if cfg.QUICK_MODE else [1, 2])
@pytest.mark.parametrize("heads", [32, 64] if cfg.QUICK_MODE else [16, 32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sparse_decode(queries, heads, dtype, rope_dim):
    with disable_tf32():
        inputs = make_int8_inputs(
            4, queries, heads, 129, dtype=dtype, rope_dim=rope_dim
        )
        inputs[4].mul_(1.3)
        inputs[4][2].mul_(256)
        inputs[5].mul_(0.7)
        indices = inputs[-1]
        indices[0].fill_(-1)
        indices[1, :, ::3] = inputs[2].shape[0] * 64
        indices[2, :, 1] = indices[2, :, 0]
        lengths = torch.full(
            (4, queries), 97, dtype=torch.int32, device=inputs[0].device
        )
        lengths[-1] = 0
        sink = torch.randn(heads, dtype=torch.float32, device=inputs[0].device)
        sink[0], sink[1] = float("inf"), -float("inf")
        out = torch.empty(
            (4, queries, heads, 512), dtype=dtype, device=inputs[0].device
        )
        _, actual = prepare_sparse_int8(
            *inputs,
            topk_length=lengths,
            attn_sink=sink,
            out=out,
            softmax_scale=0.125,
        )
        assert actual[0] is out
        assert_accuracy(
            actual,
            reference(inputs, topk_length=lengths, attn_sink=sink, softmax_scale=0.125),
        )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize(
    "topk", [0, 65, 2048] if cfg.QUICK_MODE else [0, 1, 64, 65, 512, 2048, 8320]
)
def test_sparse_decode_lengths(topk, rope_dim):
    inputs = make_int8_inputs(2, 1, 64, topk, rope_dim=rope_dim)
    if topk > 0:
        inputs[-1][0].fill_(-1)
        inputs[-1][1, :, ::4] = 2147483647
    if topk == 8320:
        inputs[4].mul_(256)
    handle, _ = prepare_sparse_int8(*inputs)
    actual = handle()
    if topk == 0:
        gems_assert_equal(actual[0], torch.zeros_like(to_reference(actual[0])))
        gems_assert_equal(
            actual[1], torch.full_like(to_reference(actual[1]), float("inf"))
        )
    else:
        assert_accuracy(actual, reference(inputs))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize("empty", ["batch", "heads", "cache"])
def test_sparse_decode_empty(empty):
    inputs = make_int8_inputs(2, 1, 64, 65)
    if empty == "batch":
        for index in (0, 1, 4, 6):
            inputs[index] = inputs[index][:0]
    elif empty == "heads":
        for index in (0, 1, 4):
            inputs[index] = inputs[index][:, :, :0]
    else:
        for index in (2, 3, 5):
            inputs[index] = inputs[index][:0]
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs)
    gems_assert_equal(output, torch.zeros_like(to_reference(output)))
    gems_assert_equal(lse, torch.full_like(to_reference(lse), float("inf")))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize(
    ("topk", "has_lengths"), [(65, True), (128, False), (192, False)]
)
def test_sparse_decode_large_batch(topk, has_lengths):
    batch = 257
    inputs = make_int8_inputs(batch, 1, 64, topk, rope_dim=0)
    indices = inputs[-1]
    indices[0].fill_(-1)
    indices[1, :, ::3] = inputs[2].shape[0] * 64
    indices[2, :, 1] = indices[2, :, 0]
    if topk == 192:
        # Exercise an empty final page and a query with only a valid final page.
        indices[3, :, -64:].fill_(-1)
        indices[4, :, :-64].fill_(-1)
    lengths = (
        torch.full((batch, 1), topk - 1, dtype=torch.int32, device=indices.device)
        if has_lengths
        else None
    )
    actual = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs, topk_length=lengths)
    assert_accuracy(actual, reference(inputs, topk_length=lengths))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
def test_sparse_rope_at_cached_index_limit(monkeypatch):
    from importlib import import_module

    op = import_module(
        "flaggems_vllm.runtime.backend._metax.ops.flash_mla_sparse_fwd_w8a8"
    )
    # Exercise the exact row limit without allocating a production-sized cache.
    monkeypatch.setattr(op, "MAX_SPARSE_ROWS", 258)
    inputs = make_int8_inputs(129, 2, 64, 129, pages=4, rope_dim=64)
    run, _ = prepare_sparse_int8(*inputs)
    inputs[-1][-1, 0].fill_(-1)
    inputs[5].mul_(1.25)
    actual = run()
    assert_accuracy(actual, reference(inputs))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize(
    "batch, topk, rope_dim",
    [(8, 4096, 0), (16, 640, 0), (257, 4096, 0), (64, 2048, 64)],
)
def test_sparse_raw_selected_partitions(batch, topk, rope_dim):
    inputs = make_int8_inputs(
        batch, 1, 64, topk, pages=max(32, topk // 32), rope_dim=rope_dim
    )
    indices = inputs[-1]
    indices[0].fill_(-1)
    indices[1, :, :-64].fill_(-1)
    indices[2, :, 1] = indices[2, :, 0]
    indices[2, :, -4] = inputs[2].shape[0] * 64
    inputs[4][2].mul_(8)
    actual = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs, softmax_scale=0.5)
    first_rows = [
        item[:4] if i in (0, 1, 4, 6) else item for i, item in enumerate(inputs)
    ]
    assert_accuracy(
        (actual[0][:4], actual[1][:4]), reference(first_rows, softmax_scale=0.5)
    )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize("batch,topk,rope_dim", [(8, 4096, 0), (64, 2048, 64)])
def test_sparse_extreme_logits(batch, topk, rope_dim):
    inputs = make_int8_inputs(batch, 1, 64, topk, pages=2, rope_dim=rope_dim)
    q, qr, kv, kr, qs, ks, indices = inputs
    q.zero_()
    q[:, :, 0].fill_(1)
    q[:, :, 1].fill_(-1)
    qr.zero_()
    kv.fill_(1)
    kv.view(-1, 512)[1].fill_(2)
    kr.zero_()
    qs.fill_(1)
    ks.fill_(1)
    indices.fill_(0)
    indices[..., 1::2] = 1
    actual = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs, softmax_scale=1.0)
    assert_accuracy(actual, reference(inputs, softmax_scale=1.0))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize("topk, variable_lengths", [(8192, False), (4096, True)])
def test_sparse_value_split_merge(topk, variable_lengths):
    # For D512, 33 rows use the cached path instead of the fused path.
    batch = 33
    pages = 32 if variable_lengths else 128
    inputs = make_int8_inputs(batch, 1, 64, topk, pages=pages, rope_dim=0)
    lengths = None
    if variable_lengths:
        lengths = torch.full(
            (batch,), pages * 64, dtype=torch.int32, device=inputs[0].device
        )
        lengths[0], lengths[1] = 1023, 0
    packed = (*inputs, 0.5, None, lengths)
    check_sparse_int8(packed, flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
def test_sparse_public_api_cuda_graph():
    inputs = make_int8_inputs(64, 1, 64, 2048, pages=64, rope_dim=64)
    # Warm up compilation caches before graph capture.
    flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs, softmax_scale=576**-0.5)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
            *inputs, softmax_scale=576**-0.5
        )
    inputs[-1][0].fill_(-1)
    inputs[-1][1, :, :8] = inputs[-1][1, :, 0:1]
    inputs[5].mul_(1.25)
    graph.replay()
    torch.cuda.synchronize()
    packed = (*inputs, 576**-0.5, None, None)
    check_sparse_int8(packed, captured)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
def test_sparse_compact_large_topk():
    # Exercises multi-tile compaction when topk exceeds COMPACT_BLOCK (1024).
    inputs = make_int8_inputs(4, 1, 64, 2049, pages=48, rope_dim=64)
    indices = inputs[-1]
    indices[0].fill_(-1)
    indices[1, :, ::5] = inputs[2].shape[0] * 64
    indices[2, :, 1024] = indices[2, :, 0]
    lengths = torch.tensor(
        [2049, 1500, 1025, 0], dtype=torch.int32, device=indices.device
    )
    actual = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        *inputs, softmax_scale=576**-0.5, topk_length=lengths
    )
    assert_accuracy(
        actual, reference(inputs, softmax_scale=576**-0.5, topk_length=lengths)
    )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@requires_int8_mla
@pytest.mark.parametrize(
    "batch,heads,topk,rope_dim",
    [
        # Exercises HEADS=16 + RoPE (FMLA_SEPARATE_ROPE_STATS) and mla_int8_small.
        (4, 16, 128, 64),
        # Exercises mla_int8_scores with raw indices and poisoned unselected k_scale[0].
        (33, 64, 128, 64),
    ],
)
def test_sparse_int8_metax_sentinel_nan_and_cache_tokens(batch, heads, topk, rope_dim):
    skv = 100
    inputs = make_int8_inputs(batch, 1, heads, topk, pages=2, rope_dim=rope_dim)
    q, qr, kv, kr, qs, ks, indices = inputs
    # Keep token 0 unselected everywhere, inject invalid & >= cache_tokens IDs,
    # and poison k_scale[0] = NaN to catch any unmasked 0.0f * NaN product.
    indices.remainder_(skv - 1).add_(1)
    indices[0].fill_(-1)
    indices[1, :, ::4] = -1
    indices[2, :, ::4] = skv + 5
    ks_poisoned = ks.clone()
    ks_poisoned.flatten()[0] = float("nan")
    actual = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q,
        qr,
        kv,
        kr,
        qs,
        ks_poisoned,
        indices,
        softmax_scale=576**-0.5,
        cache_tokens=skv,
    )
    assert torch.isfinite(actual[0]).all()
    clean_indices = torch.where((indices >= 0) & (indices < skv), indices, -1)
    ref_inputs = (q, qr, kv, kr, qs, ks, clean_indices)
    assert_accuracy(actual, reference(ref_inputs, softmax_scale=576**-0.5))


def quantize_sparse_int8_fixture(
    q, kv, indices, sm_scale, value_dim, attn_sink=None, topk_length=None
):
    if value_dim != 512:
        raise ValueError("INT8 sparse MLA requires value_dim=512")
    q_nope, q_rope, q_scale = quantize_ascend_dense_int8(q)
    pages = math.ceil(kv.shape[0] / 64)
    cache = torch.zeros((pages * 64, kv.shape[-1]), dtype=kv.dtype, device=kv.device)
    cache[: kv.shape[0]].copy_(kv[:, 0])
    k_nope, k_rope, k_scale = quantize_ascend_dense_int8(cache)
    return (
        q_nope[:, None].contiguous(),
        q_rope[:, None].contiguous(),
        k_nope.view(pages, 64, 512).contiguous(),
        k_rope.view(pages, 64, q_rope.shape[-1]).contiguous(),
        q_scale[:, None].contiguous(),
        k_scale.view(pages, 64, 1).contiguous(),
        torch.where((indices >= 0) & (indices < kv.shape[0]), indices, -1).contiguous(),
        sm_scale,
        attn_sink,
        topk_length,
    )


def torch_sparse_int8_reference(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float | None = None,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked FP32 reference directly over the dequantized INT8/BF16 tensors."""
    batch, q_len, heads, dim = q_nope.shape
    rope_dim = q_rope.shape[-1]
    scale = (dim + rope_dim) ** -0.5 if softmax_scale is None else float(softmax_scale)
    device = q_nope.device
    out = torch.zeros((batch, q_len, heads, dim), dtype=torch.float32, device=device)
    lse = torch.full(
        (batch, heads, q_len), float("inf"), dtype=torch.float32, device=device
    )
    rows = batch * q_len
    total_tokens = k_cache_lora.shape[0] * 64
    topk = indices.shape[-1]
    if rows == 0 or total_tokens == 0 or topk == 0:
        return out, lse

    k_flat = k_cache_lora.reshape(total_tokens, dim)
    kr_flat = k_cache_rope.reshape(total_tokens, rope_dim)
    ks_flat = k_scale.reshape(total_tokens)
    q_flat = q_nope.reshape(rows, heads, dim)
    qr_flat = q_rope.reshape(rows, heads, rope_dim)
    qs_flat = q_scale.reshape(rows, heads, 1)
    idx_flat = indices.reshape(rows, topk)
    tl_flat = (
        topk_length.reshape(rows).clamp(0, topk) if topk_length is not None else None
    )

    out_flat = out.view(rows, heads, dim)
    k_chunk = 512
    for r in range(rows):
        req_len = int(tl_flat[r].item()) if tl_flat is not None else topk
        if req_len == 0:
            continue
        qf = q_flat[r].float()
        qrf = qr_flat[r].float() if rope_dim else None
        qsf = qs_flat[r].float() * scale
        m_acc = torch.full(
            (heads, 1), -float("inf"), dtype=torch.float32, device=device
        )
        l_acc = torch.zeros((heads, 1), dtype=torch.float32, device=device)
        o_acc = torch.zeros((heads, dim), dtype=torch.float32, device=device)
        row_idx = idx_flat[r, :req_len]
        for start in range(0, req_len, k_chunk):
            raw = row_idx[start : start + k_chunk]
            valid = (raw >= 0) & (raw < total_tokens)
            if not bool(valid.any().item()):
                continue
            safe = torch.where(valid, raw, 0).long()
            kf = k_flat[safe].float()
            ksf = torch.where(valid, ks_flat[safe].float(), 0.0)
            dots = torch.matmul(qf, kf.t())
            if rope_dim:
                krf = torch.where(valid[:, None], kr_flat[safe].float(), 0.0)
                dots = dots + torch.matmul(qrf, krf.t())
            scores = dots * qsf * ksf[None, :]
            scores = scores.masked_fill(~valid[None, :], -float("inf"))
            m_loc = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_acc, m_loc)
            safe_m = torch.where(m_new > -float("inf"), m_new, 0.0)
            alpha = torch.exp(m_acc - safe_m)
            w = torch.exp(scores - safe_m)
            l_acc = l_acc * alpha + w.sum(dim=-1, keepdim=True)
            o_acc = o_acc * alpha + torch.matmul(w * ksf[None, :], kf)
            m_acc = m_new
        has_mass = l_acc[:, 0] > 0.0
        row_lse = torch.where(
            has_mass,
            m_acc[:, 0] + torch.log(l_acc[:, 0].clamp_min(1e-30)),
            float("inf"),
        )
        inv_l = torch.where(has_mass, 1.0 / l_acc[:, 0].clamp_min(1e-30), 0.0)
        if attn_sink is not None:
            safe_lse = torch.where(has_mass, row_lse, 0.0)
            diff = attn_sink.float() - safe_lse
            pos = diff > 0.0
            e_pos = torch.exp(torch.where(pos, -diff, 0.0))
            e_neg = torch.exp(torch.where(pos, 0.0, diff))
            sig = torch.where(pos, e_pos / (1.0 + e_pos), 1.0 / (1.0 + e_neg))
            sig = torch.where(attn_sink == float("inf"), 0.0, sig)
            sig = torch.where(attn_sink == -float("inf"), 1.0, sig)
            inv_l = inv_l * sig
        out_flat[r] = o_acc * inv_l[:, None]
        lse[r // q_len, :, r % q_len] = row_lse

    return out, lse


def assert_ascend_sparse_close(actual_out, actual_lse, ref_out, ref_lse):
    ref_out = to_reference(ref_out)
    ref_lse = to_reference(ref_lse)
    gems_assert_equal(actual_out.shape == ref_out.shape, True)
    gems_assert_equal(actual_lse.shape == ref_lse.shape, True)
    assert actual_out.dtype == torch.bfloat16
    assert_w8a8_output_close(actual_out.float(), ref_out, atol=ASCEND_OUTPUT_ATOL)
    gems_assert_close(
        actual_lse, ref_lse, torch.float32, atol=ASCEND_LSE_ATOL, rtol=0.0
    )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not IS_ASCEND_SPARSE_MODULE, reason="Requires Ascend dispatch")
def test_sparse_ascend_window_config():
    select_schedule = flaggems_vllm.flash_mla_sparse_fwd_w8a8.select_schedule
    window_config = flaggems_vllm.flash_mla_sparse_fwd_w8a8.window_config

    m, nchunks, *_ = select_schedule(4, 64, 8320, has_rope=False)
    assert (m, nchunks) == (64, 3)
    assert window_config(m, nchunks, has_rope=False) == (16, True)

    m, nchunks, *_ = select_schedule(12, 64, 2048, has_rope=True)
    assert (m, nchunks) == (64, 3)
    assert window_config(m, nchunks, has_rope=True) == (8, True)

    assert window_config(64, 2, True) == (8, False)
    assert window_config(64, 3, False) == (16, True)
    assert window_config(32, 2, False) == (16, False)
    assert window_config(128, 2, False) == (8, False)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not ASCEND_INT8_SPARSE, reason="Requires Ascend910B INT8 sparse MLA"
)
@pytest.mark.parametrize(
    "shape",
    [
        (4, 64, 512, 95, 1, 128, 512, False, False, 0),
        (4, 128, 512, 592, 1, 256, 512, True, True, 1),
        (4, 64, 576, 95, 1, 128, 512, False, False, 2),
        (4, 128, 576, 1592, 1, 512, 512, True, True, 3),
        (4, 64, 512, 2048, 1, 640, 512, False, False, 4),
        (16, 64, 512, 2048, 1, 640, 512, True, True, 5),
        (24, 64, 512, 2048, 1, 640, 512, False, False, 6),
        (24, 64, 576, 4096, 1, 1024, 512, True, False, 7),
        (4, 64, 512, 1024, 1, 1, 512, False, False, 8),
        (4, 64, 576, 1024, 1, 63, 512, True, False, 9),
        (4, 64, 512, 1024, 1, 130, 512, False, True, 10),
        (12, 64, 512, 4096, 1, 300, 512, True, True, 11),
        (4, 16, 512, 1024, 1, 320, 512, True, False, 12),
        (4, 32, 576, 1024, 1, 320, 512, False, True, 13),
        (4, 64, 512, 10240, 1, 8320, 512, False, False, 14),
        (12, 64, 576, 4096, 1, 2048, 512, True, True, 15),
        (44, 64, 512, 1024, 1, 128, 512, False, False, 16),
    ],
)
def test_flash_mla_sparse_ascend_int8_matrix(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    packed = quantize_sparse_int8_fixture(*inputs)
    ref_out, ref_lse = torch_sparse_int8_reference(*packed)
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    assert_ascend_sparse_close(out, lse, ref_out, ref_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not ASCEND_INT8_SPARSE, reason="Requires Ascend910B INT8 sparse MLA"
)
@pytest.mark.parametrize("rope_dim", [0, 64])
def test_flash_mla_sparse_ascend_int8_edge_cases(rope_dim):
    device = flaggems_vllm.device
    torch.manual_seed(42 + rope_dim)
    batch, q_len, heads, pages, topk = 6, 2, 64, 16, 640
    total_tokens = pages * 64
    q = torch.randn(
        (batch, q_len, heads, 512 + rope_dim), dtype=torch.bfloat16, device=device
    )
    kv = torch.randn(
        (pages, 64, 1, 512 + rope_dim), dtype=torch.bfloat16, device=device
    )
    q_nope, q_rope, q_scale = quantize_ascend_dense_int8(q)
    k_nope, k_rope, k_scale = quantize_ascend_dense_int8(kv)

    # Inject NaN/Inf in unselected tokens 0 and 1 to verify no sentinel leakage.
    k_scale[0, 0] = float("nan")
    k_scale[0, 1] = float("inf")
    if rope_dim:
        k_rope[0, 0] = float("nan")
        k_rope[0, 1] = float("inf")

    indices = torch.randint(
        2, total_tokens, (batch, q_len, topk), dtype=torch.int32, device=device
    )
    # Mix duplicates, negative, OOB, and fully empty rows.
    indices[:, :, :12] = 7
    indices[:, :, 12:24] = -5
    indices[:, :, 24:36] = total_tokens + 9
    indices[0, 0].fill_(-1)
    indices[2, 1, :256].fill_(-1)  # First full window invalid, later windows valid.
    indices[3, 0, 256:].fill_(-1)  # First window valid, later windows all invalid.

    sink = torch.randn((heads,), dtype=torch.float32, device=device)
    sink[0] = -float("inf")
    sink[1] = float("inf")
    sink[2] = 200.0
    topk_len = torch.tensor(
        [[topk, 0], [1, 64], [300, topk + 50], [512, 129], [640, 255], [128, 639]],
        dtype=torch.int32,
        device=device,
    )
    ref_out, ref_lse = torch_sparse_int8_reference(
        q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices, None, sink, topk_len
    )
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices, None, sink, topk_len
    )
    assert_ascend_sparse_close(out, lse, ref_out, ref_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not ASCEND_INT8_SPARSE, reason="Requires Ascend910B INT8 sparse MLA"
)
def test_flash_mla_sparse_ascend_int8_spiky_and_empty():
    device = flaggems_vllm.device
    torch.manual_seed(123)
    # Spiky distribution + scale outliers to force automatic 2-digit p_lo fallback.
    batch, heads, pages, topk = 24, 64, 16, 640
    q = torch.randn((batch, 1, heads, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn((pages, 64, 512), dtype=torch.bfloat16, device=device)
    kv[5, 3] *= 12.0
    q_nope, q_rope, q_scale = quantize_ascend_dense_int8(q)
    k_nope, k_rope, k_scale = quantize_ascend_dense_int8(kv)
    indices = torch.randint(
        0, pages * 64, (batch, 1, topk), dtype=torch.int32, device=device
    )
    indices[:, 0, 520] = 5 * 64 + 3  # Put outlier spike in the last window.
    ref_out, ref_lse = torch_sparse_int8_reference(
        q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices, softmax_scale=0.15
    )
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q_nope, q_rope, k_nope, k_rope, q_scale, k_scale, indices, softmax_scale=0.15
    )
    assert_ascend_sparse_close(out, lse, ref_out, ref_lse)

    # Empty batch, empty cache, and empty topk fast paths.
    for b, p, k in ((0, 4, 128), (4, 0, 128), (4, 4, 0)):
        ez_q = torch.zeros((b, 1, heads, 512), dtype=torch.int8, device=device)
        ez_qr = torch.zeros((b, 1, heads, 0), dtype=torch.bfloat16, device=device)
        ez_k = torch.zeros((p, 64, 512), dtype=torch.int8, device=device)
        ez_kr = torch.zeros((p, 64, 0), dtype=torch.bfloat16, device=device)
        ez_qs = torch.ones((b, 1, heads, 1), dtype=torch.float32, device=device)
        ez_ks = torch.ones((p, 64, 1), dtype=torch.float32, device=device)
        ez_idx = torch.zeros((b, 1, k), dtype=torch.int32, device=device)
        eo, el = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
            ez_q, ez_qr, ez_k, ez_kr, ez_qs, ez_ks, ez_idx
        )
        gems_assert_equal(eo.shape == (b, 1, heads, 512), True)
        gems_assert_equal(el.shape == (b, heads, 1), True)
        if b > 0:
            gems_assert_equal(eo, to_reference(torch.zeros_like(eo)))
            gems_assert_equal(
                torch.isposinf(el),
                to_reference(torch.ones_like(el, dtype=torch.bool)),
            )


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not ASCEND_INT8_SPARSE, reason="Requires Ascend INT8 sparse MLA")
@pytest.mark.parametrize("scale", [7.6, 0.88])
def test_flash_mla_sparse_ascend_three_chunk_lse(scale):
    args, expected, expected_lse = ascend_three_chunk_inputs(20, 64, scale)
    indices = torch.arange(3072, dtype=torch.int32, device=flaggems_vllm.device).repeat(
        20, 1, 1
    )
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        *args, indices, softmax_scale=scale
    )
    assert_ascend_sparse_close(out, lse, expected, expected_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not ASCEND_INT8_SPARSE, reason="Requires Ascend INT8 sparse MLA")
@pytest.mark.parametrize("batch,scale", [(1, 0.88), (24, 0.88), (24, 7.6)])
def test_flash_mla_sparse_ascend_peaked_single_chunk_lse(batch, scale):
    """Regression test: topk=128 single-chunk pipeline must use FP32 exp for LSE <= 2e-4."""
    device = flaggems_vllm.device
    heads = 64
    q = torch.zeros((batch, 1, heads, 512), dtype=torch.int8, device=device)
    q[..., 0] = 1
    qr = torch.zeros((batch, 1, heads, 0), dtype=torch.bfloat16, device=device)
    k = torch.zeros((2, 64, 1, 512), dtype=torch.int8, device=device)
    # 1 peak token at score=scale and 127 smaller tokens at score=0 (diff=-scale)
    # exposes FP16 exp rounding drift (~7.18e-4 >> 2e-4) if exp is computed in FP16.
    k.view(128, 512)[1:, 0] = -1
    kr = torch.zeros((2, 64, 1, 0), dtype=torch.bfloat16, device=device)
    qs = torch.ones((batch, 1, heads, 1), dtype=torch.float32, device=device)
    ks = torch.ones((2, 64, 1, 1), dtype=torch.float32, device=device)
    indices = torch.arange(128, dtype=torch.int32, device=device).repeat(batch, 1, 1)

    ref_out, ref_lse = torch_sparse_int8_reference(
        q, qr, k, kr, qs, ks, indices, softmax_scale=scale
    )
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q, qr, k, kr, qs, ks, indices, softmax_scale=scale
    )
    assert_ascend_sparse_close(out, lse, ref_out, ref_lse)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not ASCEND_INT8_SPARSE, reason="Requires Ascend INT8 sparse MLA")
def test_flash_mla_sparse_ascend_negative_kscale_and_large_kscale():
    """Verify negative/mixed-sign k_scale (no -1.0 sentinel collision) and large k_scale > 508."""
    device = flaggems_vllm.device
    torch.manual_seed(2026)
    for topk, pages in ((128, 2), (512, 8)):
        q = torch.randint(-64, 64, (2, 1, 64, 512), dtype=torch.int8, device=device)
        qr = torch.zeros((2, 1, 64, 0), dtype=torch.bfloat16, device=device)
        k = torch.randint(-64, 64, (pages, 64, 1, 512), dtype=torch.int8, device=device)
        kr = torch.zeros((pages, 64, 1, 0), dtype=torch.bfloat16, device=device)
        qs = torch.full((2, 1, 64, 1), 1e-3, dtype=torch.float32, device=device)
        ks_signed = torch.ones((pages, 64, 1, 1), dtype=torch.float32, device=device)
        ks_signed[:, ::2] = -0.75
        indices = torch.arange(topk, dtype=torch.int32, device=device).repeat(2, 1, 1)
        indices[1, 0, -5:] = -1
        ref_out, ref_lse = torch_sparse_int8_reference(
            q, qr, k, kr, qs, ks_signed, indices
        )
        out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
            q, qr, k, kr, qs, ks_signed, indices
        )
        assert_ascend_sparse_close(out, lse, ref_out, ref_lse)

    q = torch.ones((2, 1, 64, 512), dtype=torch.int8, device=device)
    qr = torch.zeros((2, 1, 64, 0), dtype=torch.bfloat16, device=device)
    k = torch.ones((2, 64, 1, 512), dtype=torch.int8, device=device)
    kr = torch.zeros((2, 64, 1, 0), dtype=torch.bfloat16, device=device)
    qs = torch.full((2, 1, 64, 1), 1e-3, dtype=torch.float32, device=device)
    indices = torch.arange(128, dtype=torch.int32, device=device).repeat(2, 1, 1)
    ks_large = torch.full((2, 64, 1, 1), 640.0, dtype=torch.float32, device=device)
    ref_out, ref_lse = torch_sparse_int8_reference(q, qr, k, kr, qs, ks_large, indices)
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q, qr, k, kr, qs, ks_large, indices
    )
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert_ascend_sparse_close(out, lse, ref_out, ref_lse)
