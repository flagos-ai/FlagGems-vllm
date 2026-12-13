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
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import pytest
import torch

import flaggems_vllm
from tests.test_flash_mla_with_kvcache_w8a8 import SUPPORTED as HAS_CUDA_FP8_MLA
from tests.test_flash_mla_with_kvcache_w8a8 import quantize_dense_fp8

from . import conftest as cfg
from .accuracy_utils import gems_assert_close, gems_assert_equal, to_cpu, to_reference

MTHREADS_FP8_MLA = flaggems_vllm.vendor_name == "mthreads" and (
    "flash_mla_sparse_fwd_w8a8"
    in dict(flaggems_vllm.runtime.backend.get_customized_ops())
)
HAS_FP8_MLA = HAS_CUDA_FP8_MLA or MTHREADS_FP8_MLA

if MTHREADS_FP8_MLA:
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_sparse_fwd_w8a8 import (
        prepare_flash_mla_sparse_fwd_w8a8,
    )
else:
    prepare_flash_mla_sparse_fwd_w8a8 = None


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
            # The approved CUDA source only imports its extension; do not initialize serving.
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


def make_sparse_inputs(shape, dtype=torch.bfloat16):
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
    return q, kv, indices, 0.5, d_v, attn_sink, topk_length


def _pack_sparse_qkv(q, kv, *, power_of_two=False):
    pages = math.ceil(kv.shape[0] / 64)
    if kv.shape[0] % 64:
        cache = kv.new_zeros((pages * 64, *kv.shape[1:]))
        cache[: kv.shape[0]].copy_(kv)
        kv = cache
    q_nope, q_rope, q_scale, _ = quantize_dense_fp8(
        q[:, None], dequantize=False, power_of_two=power_of_two
    )
    k_nope, k_rope, k_scale, _ = quantize_dense_fp8(
        kv.view(pages, 64, *kv.shape[1:]), dequantize=False, power_of_two=power_of_two
    )
    return q_nope, q_rope, k_nope, k_rope, q_scale, k_scale


def quantize_sparse_fp8_fixture(
    q, kv, indices, sm_scale, value_dim, attn_sink=None, topk_length=None
):
    if value_dim != 512:
        raise ValueError("FP8 sparse MLA requires value_dim=512")
    return (
        *_pack_sparse_qkv(q, kv[:, 0]),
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
    relative = torch.linalg.vector_norm(
        output.float() - reference.float()
    ) / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
    gems_assert_close(relative, torch.zeros_like(relative), torch.float32, atol=0.05)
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


def assert_mthreads_sparse_accuracy(actual, expected, *, output_atol=4e-3):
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
        gems_assert_close(value, reference_value, output.dtype, atol=output_atol)
        gems_assert_close(logsum, reference_logsum, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not HAS_FP8_MLA, reason="Sparse FP8 MLA backend is unavailable")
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
    ],
)
def test_flash_mla_sparse_flashmla(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    packed = quantize_sparse_fp8_fixture(*inputs)
    if MTHREADS_FP8_MLA:
        expected = mthreads_sparse_reference(
            packed[:7],
            softmax_scale=packed[7],
            attn_sink=packed[8],
            topk_length=packed[9],
        )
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
    assert_mthreads_sparse_accuracy(run(), expected, output_atol=2e-3)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not MTHREADS_FP8_MLA, reason="Requires MThreads sparse FP8 MLA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mthreads_v32_prepared_scale_update(dtype):
    packed, _ = make_mthreads_sparse_inputs(4, 64, 2048, 4096, dtype, 64, seed=42)
    packed[6][0].fill_(-1)
    run, actual = prepare_flash_mla_sparse_fwd_w8a8(*packed)
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(actual, expected, output_atol=2e-3)

    # A larger, non-power-of-two scale exercises the IEEE FP32 recomputation.
    packed[4][1::2].mul_(4.03125)
    packed[5].mul_(4.03125)
    expected = mthreads_sparse_reference(packed)
    assert_mthreads_sparse_accuracy(run(), expected, output_atol=2e-3)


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
        (output[affected_rows], lse[affected_rows]), expected, output_atol=2e-3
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
    assert_mthreads_sparse_accuracy((output[:3], lse[:3]), expected, output_atol=2e-3)


PPU_SPARSE_SUPPORTED = (
    "flash_mla_sparse_fwd_w8a8"
    in dict(flaggems_vllm.runtime.backend.get_customized_ops())
    and flaggems_vllm.vendor_name == "thead"
)


def quantize_sparse_int8(x, *, power_of_two=False):
    scale = x[..., :512].float().abs().amax(-1, keepdim=True) / 127
    if power_of_two:
        scale = torch.where(scale > 0, torch.exp2(torch.ceil(torch.log2(scale))), 1.0)
    else:
        scale = scale.clamp_min(1e-12 / 127)
    content = (x[..., :512].float() / scale).round().clamp(-127, 127).to(torch.int8)
    rope = (x[..., 512:].float() / scale).to(x.dtype)
    return content, rope, scale


def make_sparse_decode_inputs(lengths, queries, heads, topk, dtype, rope_dim=64):
    torch.manual_seed(0)
    batch = len(lengths)
    padded = math.ceil(max(lengths) / 256) * 256
    device = flaggems_vllm.device
    q = torch.randn(batch, queries, heads, 512 + rope_dim, dtype=dtype, device=device)
    q, qr, qs = quantize_sparse_int8(q)
    native_q = (torch.cat((q.float(), qr.float()), -1) * qs).to(dtype)
    pages = batch * padded // 64
    kv = torch.empty((pages, 64, 512), dtype=torch.int8, device=device)
    kr = torch.empty((pages, 64, rope_dim), dtype=dtype, device=device)
    ks = torch.empty((pages, 64, 1), dtype=torch.float32, device=device)
    native_kv = torch.empty((pages, 64, 1, 512 + rope_dim), dtype=dtype, device=device)
    # Chunk fixture construction to bound temporary memory on long ragged cases.
    for start in range(0, pages, 1024):
        part = slice(start, min(start + 1024, pages))
        source = torch.randn_like(native_kv[part, :, 0])
        v, r, s = quantize_sparse_int8(source)
        kv[part], kr[part], ks[part] = v, r, s
        native_kv[part, :, 0] = (torch.cat((v.float(), r.float()), -1) * s).to(dtype)
    ids = torch.full((batch, queries, topk), -1, dtype=torch.int32)
    generator = torch.Generator().manual_seed(0)
    for i, length in enumerate(lengths):
        if length < padded:
            kr.view(batch, padded, rope_dim)[i, length:] = torch.nan
            ks.view(batch, padded)[i, length:] = torch.nan
            native_kv.view(batch, padded, 512 + rope_dim)[i, length:] = torch.nan
        for j in range(queries):
            visible = length - queries + j + 1
            chosen = torch.randperm(visible, generator=generator)[:topk]
            ids[i, j, : len(chosen)] = i * padded + chosen
    return (q, qr, kv, kr, qs, ks, ids.to(device)), native_q, native_kv


def check_sparse_decode_sample(
    native_q, native_cache, indices, scale, sink, lengths, candidate, baseline
):
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    # Power-of-two scales reconstruct the INT8 fixture exactly in BF16.
    rows = (
        torch.linspace(0, native_q.shape[0] - 1, min(native_q.shape[0], 16))
        .long()
        .tolist()
    )
    dim = native_q.shape[-1]
    for i in rows:
        ids = indices[i, 0].long()
        topk = ids.numel()
        cache = native_cache.view(-1, dim)[
            ids.clamp(0, native_cache.numel() // dim - 1)
        ].cpu()
        valid = ((ids >= 0) & (ids < native_cache.numel() // dim)).cpu()
        local_ids = (
            torch.arange(topk, dtype=torch.int32)
            .masked_fill(~valid, -1)
            .view(1, 1, topk)
        )
        y, _, lse = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
            1,
            topk,
            native_q.shape[2],
            1,
            dim,
            topk,
            native_q[i].cpu(),
            cache[:, None],
            local_ids,
            scale,
            512,
            None if sink is None else sink.cpu(),
            None if lengths is None else lengths[i : i + 1].cpu(),
        )
        for out, logsum in (candidate, baseline):
            gems_assert_close(out[i, 0].cpu(), y[0], out.dtype, atol=0.002)
            gems_assert_close(logsum[i, :, 0].cpu(), lse[0], torch.float32, atol=2e-4)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
@pytest.mark.parametrize(
    "queries,heads,topk", [(1, 16, 1), (2, 32, 129), (2, 65, 137), (1, 128, 257)]
)
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sparse_decode_ppu(queries, heads, topk, rope_dim, dtype):
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    inputs, _, _ = make_sparse_decode_inputs(
        [79, 215, 302], queries, heads, topk, dtype, rope_dim
    )
    q, qr, kv, kr, qs, ks, indices = inputs
    indices[0] = -1
    indices[2, :, 3::5] = kv.shape[0] * 64
    if topk > 1:
        indices[2, :, 1] = indices[2, :, 0]
    lengths = torch.tensor(
        [topk, 0, max(1, topk - 5)], device=q.device, dtype=torch.int32
    )
    sink = torch.randn(heads, device=q.device)
    sink[0], sink[1] = torch.inf, -torch.inf
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        *inputs, softmax_scale=0.0625, attn_sink=sink, topk_length=lengths
    )
    rows = 3 * queries
    dim = 512 + rope_dim
    expected, _, expected_lse = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
        rows,
        kv.shape[0] * 64,
        heads,
        1,
        dim,
        topk,
        (torch.cat((q.float(), qr.float()), -1) * qs).view(rows, heads, dim).cpu(),
        (torch.cat((kv.float(), kr.float()), -1) * ks).view(-1, 1, dim).cpu(),
        indices.view(rows, 1, topk).cpu(),
        0.0625,
        512,
        sink.cpu(),
        lengths.repeat_interleave(queries).cpu(),
    )
    gems_assert_close(
        out.float().view_as(expected).cpu(), expected.float(), torch.float32, atol=0.008
    )
    actual_lse = lse.transpose(1, 2).reshape(rows, heads).cpu()
    gems_assert_equal(torch.isposinf(actual_lse), torch.isposinf(expected_lse))
    mask = torch.isfinite(expected_lse)
    gems_assert_close(actual_lse[mask], expected_lse[mask], torch.float32, atol=2e-4)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
@pytest.mark.parametrize("topk", [128, 640])
def test_sparse_decode_ppu_no_rope_without_lengths(topk):
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    inputs, _, _ = make_sparse_decode_inputs([topk] * 4, 1, 64, topk, torch.bfloat16, 0)
    q, _, kv, _, qs, ks, ids = inputs
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs)
    expected, _, expected_lse = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
        4,
        kv.shape[0] * 64,
        64,
        1,
        512,
        topk,
        (q.float() * qs)[:, 0].cpu(),
        (kv.float() * ks).view(-1, 1, 512).cpu(),
        ids.cpu(),
        512**-0.5,
        512,
        None,
        None,
    )
    gems_assert_close(out[:, 0].cpu(), expected, torch.bfloat16, atol=0.002)
    gems_assert_close(lse[:, :, 0].cpu(), expected_lse, torch.float32, atol=2e-4)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
@pytest.mark.parametrize("empty", ["indices", "pages", "batch"])
def test_sparse_decode_ppu_empty(empty):
    inputs, _, _ = make_sparse_decode_inputs([8], 2, 16, 7, torch.bfloat16)
    q, qr, kv, kr, qs, ks, ids = inputs
    if empty == "indices":
        ids = ids[..., :0]
    elif empty == "pages":
        kv, kr, ks = kv[:0], kr[:0], ks[:0]
    else:
        q, qr, qs, ids = q[:0], qr[:0], qs[:0], ids[:0]
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q, qr, kv.unsqueeze(2), kr.unsqueeze(2), qs, ks.unsqueeze(2), ids
    )
    assert output.shape == q.shape and lse.shape == (q.shape[0], 16, 2)
    gems_assert_equal(output, to_reference(torch.zeros_like(output)))
    gems_assert_equal(lse, to_reference(torch.full_like(lse, torch.inf)))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
def test_sparse_decode_ppu_mixed_partitions():
    batch, heads, topk = 2, 64, 640
    device = flaggems_vllm.device
    torch.manual_seed(7)
    q = torch.randint(-32, 32, (batch, 1, heads, 512), device=device, dtype=torch.int8)
    kv = torch.randint(-40, 40, (10, 64, 512), device=device, dtype=torch.int8)
    qs = torch.full((batch, 1, heads, 1), 1 / 256, device=device)
    ks = torch.full((10, 64, 1), 1 / 256, device=device)
    ids = torch.arange(topk, device=device, dtype=torch.int32).repeat(batch, 1, 1)
    ids[0, :, :128] = -1
    ids[1] = -1
    # One active partition must rebase its logits after a large key-scale change.
    ks[4:6] = 4.0
    qr = torch.empty((*q.shape[:-1], 0), dtype=torch.bfloat16, device=device)
    kr = torch.empty((*kv.shape[:-1], 0), dtype=torch.bfloat16, device=device)
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(q, qr, kv, kr, qs, ks, ids)
    keys = (kv.float() * ks).view(topk, 512).cpu()[128:]
    scores = ((q[0, 0].float() * qs[0, 0]).cpu() @ keys.T) * 512**-0.5
    gems_assert_close(out[0, 0].cpu(), scores.softmax(-1) @ keys, out.dtype, atol=0.002)
    gems_assert_close(
        lse[0, :, 0].cpu(), scores.logsumexp(-1), torch.float32, atol=2e-4
    )
    gems_assert_equal(out[1], to_reference(torch.zeros_like(out[1])))
    gems_assert_equal(lse[1], to_reference(torch.full_like(lse[1], torch.inf)))


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
@pytest.mark.parametrize(
    "batch,topk,rope",
    [
        (4, 8320, 0),
        (4, 8320, 64),
        (9, 8320, 0),
        (64, 2048, 64),
        (64, 640, 0),
        (259, 640, 0),
        (16, 640, 0),
        (9, 640, 64),
        (16, 640, 64),
    ],
)
def test_sparse_decode_ppu_replayed_scale_and_indices(batch, topk, rope):
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    device = flaggems_vllm.device
    torch.manual_seed(43)
    h, n, d = 64, 256, 512 + rope
    query = torch.randn((batch, 1, h, d), device=device, dtype=torch.bfloat16) * 0.1
    cache = torch.randn((n // 64, 64, d), device=device, dtype=torch.bfloat16) * 0.1
    short_no_rope = topk == 640 and batch == 16 and rope == 0
    if short_no_rope:
        query += 0.04
        cache -= 0.03
    q, qr, qs = quantize_sparse_int8(query, power_of_two=True)
    v, kr, ks = quantize_sparse_int8(cache, power_of_two=True)
    ids = torch.randint(n, (batch, 1, topk), device=device, dtype=torch.int32)
    scale = 0.5 if not rope else 1 / 24
    args = (q, qr, v, kr, qs, ks, ids, scale)
    flaggems_vllm.flash_mla_sparse_fwd_w8a8(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*args)
    check = [0, 1, batch - 1]
    for update in (False, True):
        if update:
            # Force rebasing and change both invalid and duplicate IDs after capture.
            if short_no_rope:
                v.neg_()
            ks[0, 0] = 4.0
            ids[0, 0, :32] = 0
            ids[0, 0, 32:64] = n
            ids[1] = -1
            ids[-1, 0, -32:] = 0
        graph.replay()
        cpu_q = (
            torch.cat((q[check, 0].float(), qr[check, 0].float()), -1) * qs[check, 0]
        ).cpu()
        cpu_k = (torch.cat((v.float(), kr.float()), -1) * ks).view(n, 1, d).cpu()
        expected, _, logsum = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
            len(check),
            n,
            h,
            1,
            d,
            topk,
            cpu_q,
            cpu_k,
            ids[check].cpu(),
            scale,
            512,
            None,
            None,
        )
        gems_assert_close(out[check, 0].cpu(), expected, out.dtype, atol=0.002)
        gems_assert_close(lse[check, :, 0].cpu(), logsum, torch.float32, atol=0.0002)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
@pytest.mark.parametrize("batch,topk,rope", [(64, 2048, 64), (16, 640, 0)])
def test_sparse_decode_ppu_non_pow2_scales(batch, topk, rope):
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    device = flaggems_vllm.device
    torch.manual_seed(17)
    h, n, d = 64, 256, 512 + rope
    query = torch.randn((batch, 1, h, d), device=device, dtype=torch.bfloat16) * 0.1
    cache = torch.randn((n // 64, 64, d), device=device, dtype=torch.bfloat16) * 0.1
    q, qr, qs = quantize_sparse_int8(query, power_of_two=False)
    v, kr, ks = quantize_sparse_int8(cache, power_of_two=False)
    ids = torch.randint(n, (batch, 1, topk), device=device, dtype=torch.int32)
    scale = 0.5 if not rope else d**-0.5
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(q, qr, v, kr, qs, ks, ids, scale)
    check = [0, batch // 2, batch - 1]
    cpu_q = (
        torch.cat((q[check, 0].float(), qr[check, 0].float()), -1) * qs[check, 0]
    ).cpu()
    cpu_k = (torch.cat((v.float(), kr.float()), -1) * ks).view(n, 1, d).cpu()
    expected, _, logsum = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
        len(check),
        n,
        h,
        1,
        d,
        topk,
        cpu_q,
        cpu_k,
        ids[check].cpu(),
        scale,
        512,
        None,
        None,
    )
    gems_assert_close(out[check, 0].cpu(), expected, out.dtype, atol=0.002)
    gems_assert_close(lse[check, :, 0].cpu(), logsum, torch.float32, atol=0.0002)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
@pytest.mark.parametrize(
    "batch,topk,rope",
    [
        (4, 640, 0),
        (4, 8320, 0),
        (16, 640, 0),
        (64, 640, 0),
        (64, 2048, 64),
        (4, 128, 64),
    ],
)
def test_sparse_decode_ppu_cache_tokens(batch, topk, rope):
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    device = flaggems_vllm.device
    torch.manual_seed(29)
    h, cache_tokens, d = 64, 237, 512 + rope
    pages = math.ceil(cache_tokens / 64)
    padded_tokens = pages * 64
    query = torch.randn((batch, 1, h, d), device=device, dtype=torch.bfloat16) * 0.1
    cache = torch.randn((padded_tokens, d), device=device, dtype=torch.bfloat16) * 0.1
    q, qr, qs = quantize_sparse_int8(query, power_of_two=True)
    v, kr, ks = quantize_sparse_int8(cache.view(pages, 64, d), power_of_two=True)
    ids = torch.randint(
        cache_tokens, (batch, 1, topk), device=device, dtype=torch.int32
    )
    ids[0].fill_(-1)
    ids[1, 0, ::4] = cache_tokens
    ids[2, 0, ::5] = cache_tokens + 3
    # Poison padded tail beyond cache_tokens to verify strict bounds masking.
    ks.view(-1)[cache_tokens:] = float("nan")
    if rope:
        kr.view(-1, rope)[cache_tokens:] = float("nan")
    scale = 0.5 if not rope else d**-0.5
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q, qr, v, kr, qs, ks, ids, scale, cache_tokens=cache_tokens
    )
    assert lse.is_contiguous()
    assert torch.isfinite(out).all()
    check = [0, 1, 2, batch - 1]
    clean_ks = ks.clone()
    clean_ks.view(-1)[cache_tokens:] = 0.0
    clean_kr = kr.clone()
    if rope:
        clean_kr.view(-1, rope)[cache_tokens:] = 0.0
    clean_ids = torch.where((ids >= 0) & (ids < cache_tokens), ids, -1)
    cpu_q = (
        torch.cat((q[check, 0].float(), qr[check, 0].float()), -1) * qs[check, 0]
    ).cpu()
    cpu_k = (
        (torch.cat((v.float(), clean_kr.float()), -1) * clean_ks)
        .view(padded_tokens, 1, d)
        .cpu()
    )
    expected, _, logsum = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
        len(check),
        padded_tokens,
        h,
        1,
        d,
        topk,
        cpu_q,
        cpu_k,
        clean_ids[check].cpu(),
        scale,
        512,
        None,
        None,
    )
    gems_assert_close(out[check, 0].cpu(), expected, out.dtype, atol=0.002)
    actual_lse = lse[check, :, 0].cpu()
    gems_assert_equal(torch.isposinf(actual_lse), torch.isposinf(logsum))
    finite = torch.isfinite(logsum)
    gems_assert_close(actual_lse[finite], logsum[finite], torch.float32, atol=0.0002)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
@pytest.mark.parametrize(
    "batch,topk,rope,num_pages",
    [
        # _launch_native: splits=1 short_local (MODEL1 & V32, num_pages=1 & >1)
        (16, 640, 0, 1),
        (16, 640, 64, 1),
        (16, 640, 0, 4),
        # _launch_native: splits=1 global anchor (MODEL1 & V32, num_pages=1 & >1)
        (64, 640, 0, 1),
        (64, 2048, 64, 1),
        (64, 2048, 64, 4),
        # _launch_native: splits>1 (MODEL1 & V32, splits=2 & splits=5)
        (16, 8320, 0, 1),
        (4, 8320, 64, 1),
        (9, 8320, 0, 2),
        # _fixed_decode: splits>1 and splits=1 (num_pages=1 & >1)
        (4, 640, 0, 1),
        (4, 640, 0, 4),
        (20, 640, 0, 1),
        # _sparse_decode: splits=1 and splits>1 (MODEL1 & V32, num_pages=1 & >1)
        (1, 128, 0, 1),
        (16, 128, 0, 1),
        (2, 64, 64, 1),
        (2, 64, 64, 4),
        (4, 640, 64, 1),
    ],
)
def test_sparse_decode_ppu_cache_tokens_one(batch, topk, rope, num_pages):
    """Regression test for cache_tokens=1 across all three PPU sparse fast paths."""
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    device = flaggems_vllm.device
    torch.manual_seed(37)
    h, cache_tokens, d = 64, 1, 512 + rope
    padded_tokens = num_pages * 64
    query = torch.randn((batch, 1, h, d), device=device, dtype=torch.bfloat16) * 0.1
    cache = torch.randn((padded_tokens, d), device=device, dtype=torch.bfloat16) * 0.1
    q, qr, qs = quantize_sparse_int8(query, power_of_two=True)
    v, kr, ks = quantize_sparse_int8(cache.view(num_pages, 64, d), power_of_two=True)
    ids = torch.zeros((batch, 1, topk), device=device, dtype=torch.int32)
    ids[0, 0, 1::3] = -1
    ids[0, 0, 2::3] = 1
    if topk > 4:
        ids[0, 0, 4] = padded_tokens + 1
    if batch >= 2:
        ids[1].fill_(-1)
    if batch >= 3:
        ids[2].fill_(1)
    if batch >= 4:
        # Force high-logit repair path on row 3 while row 0 tests the normal fast path.
        qs[3] = 64.0
    # Poison all slots >= cache_tokens=1 with NaN to verify strict bounds masking.
    ks.view(-1)[cache_tokens:] = float("nan")
    if rope:
        kr.view(-1, rope)[cache_tokens:] = float("nan")
    scale = 0.5 if not rope else d**-0.5
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q, qr, v, kr, qs, ks, ids, scale, cache_tokens=cache_tokens
    )
    assert lse.is_contiguous()
    assert torch.isfinite(out).all()
    check = sorted(
        {0, min(1, batch - 1), min(2, batch - 1), min(3, batch - 1), batch - 1}
    )
    clean_ks = ks.clone()
    clean_ks.view(-1)[cache_tokens:] = 0.0
    clean_kr = kr.clone()
    if rope:
        clean_kr.view(-1, rope)[cache_tokens:] = 0.0
    clean_ids = torch.where((ids >= 0) & (ids < cache_tokens), ids, -1)
    cpu_q = (
        torch.cat((q[check, 0].float(), qr[check, 0].float()), -1) * qs[check, 0]
    ).cpu()
    cpu_k = (
        (torch.cat((v.float(), clean_kr.float()), -1) * clean_ks)
        .view(padded_tokens, 1, d)
        .cpu()
    )
    expected, _, logsum = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
        len(check),
        padded_tokens,
        h,
        1,
        d,
        topk,
        cpu_q,
        cpu_k,
        clean_ids[check].cpu(),
        scale,
        512,
        None,
        None,
    )
    gems_assert_close(out[check, 0].cpu(), expected, out.dtype, atol=0.002)
    actual_lse = lse[check, :, 0].cpu()
    gems_assert_equal(torch.isposinf(actual_lse), torch.isposinf(logsum))
    finite = torch.isfinite(logsum)
    gems_assert_close(actual_lse[finite], logsum[finite], torch.float32, atol=0.0002)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
def test_sparse_decode_ppu_cache_tokens_and_scale_validation():
    inputs, _, _ = make_sparse_decode_inputs([128] * 4, 1, 64, 640, torch.bfloat16, 64)
    q, qr, kv, kr, qs, ks, ids = inputs
    max_tokens = kv.shape[0] * 64
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs, cache_tokens=0)
    assert lse.is_contiguous()
    gems_assert_equal(out, to_reference(torch.zeros_like(out)))
    gems_assert_equal(lse, to_reference(torch.full_like(lse, torch.inf)))
    # Verify contiguous LSE on split-K paths (both _sparse_decode and _fixed_decode).
    _, split_rope_lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs)
    assert split_rope_lse.is_contiguous()
    qr0 = torch.empty((*q.shape[:-1], 0), dtype=qr.dtype, device=q.device)
    kr0 = torch.empty((*kv.shape[:-1], 0), dtype=kr.dtype, device=q.device)
    _, split_fixed_lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(
        q, qr0, kv, kr0, qs, ks, ids
    )
    assert split_fixed_lse.is_contiguous()
    for bad_tokens in (True, -1, max_tokens + 1, 1.5):
        with pytest.raises(ValueError, match="cache_tokens"):
            flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs, cache_tokens=bad_tokens)
    for bad_type in (True, False, "0.5"):
        with pytest.raises(TypeError, match="softmax_scale"):
            flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs, softmax_scale=bad_type)
    for bad_val in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="softmax_scale"):
            flaggems_vllm.flash_mla_sparse_fwd_w8a8(*inputs, softmax_scale=bad_val)


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(not PPU_SPARSE_SUPPORTED, reason="Requires PPU INT8 sparse MLA")
@pytest.mark.parametrize(
    "batch,topk,rope,seed,q_shift,k_shift",
    [
        (16, 8320, 0, 1, None, None),
        (64, 640, 0, 2, None, None),
        (64, 640, 0, 8, None, None),
        (64, 640, 0, 13, None, None),
        (64, 640, 0, 14, None, None),
        (4, 640, 0, 4, None, None),
        (64, 640, 0, 0, 0.15, 0.15),
        (64, 640, 0, 0, 0.15, -0.15),
        (16, 640, 0, 0, 0.5, 0.5),
        (64, 2048, 64, 4, 0.2, 0.2),
    ],
)
def test_sparse_decode_ppu_nonzero_mean_multi_seed(
    batch, topk, rope, seed, q_shift, k_shift
):
    from tests.test_flash_mla_sparse_fwd import FlashmlaSparseTestKit

    d = 512 + rope
    skv = max(256, min(topk, 2048))
    if q_shift is None:
        shape = (batch, 64, d, skv, 1, topk, 512, False, False, seed)
        query, cache, ids, _, _, _, _ = make_sparse_inputs(shape, torch.bfloat16)
        query = query[:, None]
        cache = cache[:, 0]
    else:
        device = flaggems_vllm.device
        torch.manual_seed(seed + 100)
        query = (
            torch.randn((batch, 1, 64, d), device=device, dtype=torch.bfloat16) * 0.1
            + q_shift
        )
        cache = (
            torch.randn((skv, d), device=device, dtype=torch.bfloat16) * 0.1 + k_shift
        )
        ids = torch.randint(skv, (batch, 1, topk), device=device, dtype=torch.int32)
    if cache.shape[0] % 64:
        cache = torch.nn.functional.pad(cache, (0, 0, 0, 64 - cache.shape[0] % 64))
    q, qr, qs = quantize_sparse_int8(query, power_of_two=True)
    v, kr, ks = quantize_sparse_int8(cache.view(-1, 64, d), power_of_two=True)
    scale = 0.5 if not rope else d**-0.5
    out, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(q, qr, v, kr, qs, ks, ids, scale)
    assert lse.is_contiguous()
    check = sorted({0, 1, batch // 2, batch - 1})
    cpu_q = (
        torch.cat((q[check, 0].float(), qr[check, 0].float()), -1) * qs[check, 0]
    ).cpu()
    cpu_k = (
        (torch.cat((v.float(), kr.float()), -1) * ks).view(cache.shape[0], 1, d).cpu()
    )
    expected, _, logsum = FlashmlaSparseTestKit.torch_flash_mla_sparse_fwd(
        len(check),
        cache.shape[0],
        64,
        1,
        d,
        topk,
        cpu_q,
        cpu_k,
        ids[check].cpu(),
        scale,
        512,
        None,
        None,
    )
    gems_assert_close(out[check, 0].cpu(), expected, out.dtype, atol=0.002)
    gems_assert_close(lse[check, :, 0].cpu(), logsum, torch.float32, atol=0.0002)
