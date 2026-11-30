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
from functools import lru_cache, partial
from pathlib import Path
from types import ModuleType

import pytest
import torch

import flaggems_vllm
from tests.test_flash_mla_with_kvcache_w8a8 import SUPPORTED as HAS_FP8_MLA
from tests.test_flash_mla_with_kvcache_w8a8 import quantize_dense_fp8

from .accuracy_utils import gems_assert_close, gems_assert_equal, to_cpu, to_reference
from .conftest import QUICK_MODE

HAS_INT8_MLA = (
    flaggems_vllm.vendor_name == "metax"
    and "flash_mla_sparse_fwd_w8a8"
    in dict(flaggems_vllm.runtime.backend.get_customized_ops())
    and torch.cuda.is_available()
    and "C550" in torch.cuda.get_device_name(torch.cuda.current_device())
)
requires_int8_mla = pytest.mark.skipif(
    not HAS_INT8_MLA, reason="INT8 MLA requires MetaX C550"
)


@contextmanager
def disable_tf32():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def prepare_sparse_int8(*args, **kwargs):
    from flaggems_vllm.runtime.backend._metax.ops.flash_mla_sparse_fwd_w8a8 import (
        prepare_flash_mla_sparse_fwd_w8a8,
    )

    return prepare_flash_mla_sparse_fwd_w8a8(*args, **kwargs)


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


def make_sparse_inputs(shape, dtype=torch.bfloat16, *, sm_scale=0.5):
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
    for row in range(s_q):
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
    topk_length = (
        torch.randint(
            0, max(topk + 1, 64), (s_q,), dtype=torch.int32, device=device
        ).clamp_max(topk)
        if length
        else None
    )
    return q, kv, indices, sm_scale, d_v, attn_sink, topk_length


def quantize_sparse_fixture(
    q, kv, indices, sm_scale, value_dim, attn_sink=None, topk_length=None
):
    if value_dim != 512 or kv.shape[1] != 1:
        raise ValueError("sparse W8A8 MLA requires value_dim=512 and one KV head")
    tokens, _, dims = kv.shape
    pages = math.ceil(tokens / 64)
    cache = kv[:, 0]
    if tokens % 64:
        cache = torch.nn.functional.pad(cache, (0, 0, 0, pages * 64 - tokens))
    quantize = (
        quantize_w8a8 if HAS_INT8_MLA else partial(quantize_dense_fp8, dequantize=False)
    )
    q_nope, q_rope, q_scale, native_q = quantize(q)
    k_nope, k_rope, k_scale, native_kv = quantize(cache)
    packed = (
        q_nope[:, None],
        q_rope[:, None],
        k_nope.view(pages, 64, 512),
        k_rope.view(pages, 64, dims - 512),
        q_scale[:, None],
        k_scale.view(pages, 64, 1),
        torch.where((indices >= 0) & (indices < tokens), indices, -1),
        sm_scale,
        attn_sink,
        topk_length,
    )
    return packed, native_q, None if native_kv is None else native_kv[:, None]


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


@pytest.mark.flash_mla_sparse_fwd_w8a8
@pytest.mark.skipif(
    not (HAS_FP8_MLA or HAS_INT8_MLA), reason="Sparse MLA requires Hopper or C550"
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
    ],
)
def test_flash_mla_sparse_flashmla(shape):
    inputs = make_sparse_inputs(shape)
    inputs[2][0].fill_(-1)
    packed, _, _ = quantize_sparse_fixture(*inputs)
    output, lse = flaggems_vllm.flash_mla_sparse_fwd_w8a8(*packed)
    if HAS_INT8_MLA:
        check_sparse_int8(packed, (output, lse))
        return
    reference, _, reference_lse = flashmla_reference().flash_mla_sparse_fwd(*inputs)
    assert_sparse_fixture_close(output[:, 0], lse[:, :, 0], reference, reference_lse)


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


def quantize_w8a8(x: torch.Tensor):
    scale = x[..., :512].float().abs().amax(-1, keepdim=True) / 127.0
    scale = torch.where(scale > 0, torch.exp2(torch.ceil(torch.log2(scale))), 1.0)
    nope = (x[..., :512].float() / scale).round().to(torch.int8)
    rope = (x[..., 512:].float() / scale).to(torch.bfloat16)
    native = (torch.cat((nope.float(), rope.float()), -1) * scale).to(torch.bfloat16)
    return nope, rope, scale, native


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
    packed, _, _ = quantize_sparse_fixture(*make_sparse_inputs(shape))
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
    output, lse = actual
    ref_output, ref_lse = expected
    output, lse = to_cpu(output, ref_output), to_cpu(lse, ref_lse)
    gems_assert_close(output, ref_output, output.dtype, atol=2e-3)
    gems_assert_close(lse, ref_lse, torch.float32, atol=2e-4)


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
@pytest.mark.parametrize("queries", [1] if QUICK_MODE else [1, 2])
@pytest.mark.parametrize("heads", [32, 64] if QUICK_MODE else [16, 32, 64, 128])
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
    "topk", [0, 65, 2048] if QUICK_MODE else [0, 1, 64, 65, 512, 2048, 8320]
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
    gems_assert_equal(output, torch.zeros_like(output))
    gems_assert_equal(lse, torch.full_like(lse, torch.inf))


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
    gems_assert_equal(out[1], torch.zeros_like(out[1]))
    gems_assert_equal(lse[1], torch.full_like(lse[1], torch.inf))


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
