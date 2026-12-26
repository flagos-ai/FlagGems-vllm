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

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops import fp8_fp4_paged_mqa_logits

from . import conftest as cfg
from .accuracy_utils import gems_assert_close
from .test_fp8_fp4_mqa_logits import quantize_to_mxfp4, reference_fp4_mqa_logits

device = flaggems_vllm.device


@pytest.mark.fp8_fp4_paged_mqa_logits
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="requires MetaX")
def test_fp8_paged_mqa_logits_metax():
    generator = torch.Generator().manual_seed(42)
    q = torch.randn(2, 1, 32, 128, generator=generator).to(torch.float8_e4m3fn)
    keys = torch.randn(3, 64, 128, generator=generator).to(torch.float8_e4m3fn)
    scales = torch.rand(3, 64, generator=generator) + 0.25
    packed = torch.cat(
        (keys.view(torch.uint8).reshape(3, -1), scales.view(torch.uint8)), dim=1
    ).reshape(3, 64, 1, 132)
    weights = torch.rand(2, 32, generator=generator)
    lengths = torch.tensor([[5], [67]], dtype=torch.int32)
    pages = torch.tensor([[1, 0], [2, 0]], dtype=torch.int32)
    expected = torch.full((2, 128), -torch.inf)
    for row, length in enumerate(lengths.flatten().tolist()):
        k = keys.float()[pages[row]].reshape(-1, 128)[:length]
        scale = scales[pages[row]].flatten()[:length]
        dots = q[row, 0].float() @ k.T
        expected[row, :length] = ((dots * scale).relu() * weights[row, :, None]).sum(0)

    actual = fp8_fp4_paged_mqa_logits(
        (q.to(device), None),
        packed.to(device),
        weights.to(device),
        lengths.to(device),
        pages.to(device),
        schedule_metadata=None,
        max_model_len=128,
        clean_logits=True,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-4)


# DeepSeek-V4 model parameters
NUM_HEADS = 64
HEAD_DIM = 128
BLOCK_KV = 64  # KV cache page size
MAX_MODEL_LEN = 111 * 1024

# Test shapes: (batch_size, next_n, avg_context_len)
TEST_SHAPES = [
    (4, 1, 512),
    (4, 1, 1024),
    (4, 1, 2048),
    (8, 1, 1024),
    (8, 2, 1024),
    (16, 1, 2048),
    (32, 1, 4096),
    (64, 1, 4096),
    (128, 1, 2048),
]


def _ceil_div(a, b):
    return (a + b - 1) // b


def _kv_cache_cast_to_fp8(x):
    """Cast bf16 KV cache to FP8 format matching DeepGEMM layout.

    Layout: [num_blocks, block_size, 1, head_dim + 4] where trailing 4 bytes
    store per-token float32 scale factors.
    """
    num_blocks, block_size, num_heads, head_dim = x.shape
    assert num_heads == 1
    x_amax = x.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)

    x_fp8 = torch.empty(
        (num_blocks, block_size * (head_dim + 4)),
        device=x.device,
        dtype=torch.uint8,
    )
    x_fp8[:, : block_size * head_dim] = x_scaled.view(
        num_blocks, block_size * head_dim
    ).view(torch.uint8)
    x_fp8[:, block_size * head_dim :] = sf.view(num_blocks, block_size).view(
        torch.uint8
    )
    return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)


def _make_inputs(batch_size, next_n, avg_kv, use_fp4=False):
    """Generate test inputs for FP8/FP4 paged MQA logits."""
    num_total_blocks = max(MAX_MODEL_LEN * 3 // BLOCK_KV, 1000)

    q_bf16 = torch.randn(
        (batch_size, next_n, NUM_HEADS, HEAD_DIM),
        device=device,
        dtype=torch.bfloat16,
    )
    kv_cache_bf16 = torch.randn(
        (num_total_blocks, BLOCK_KV, 1, HEAD_DIM),
        device=device,
        dtype=torch.bfloat16,
    )
    weights = torch.randn(
        (batch_size * next_n, NUM_HEADS), device=device, dtype=torch.float
    )

    base_ctx = torch.randint(
        max(1, int(0.7 * avg_kv)),
        int(1.3 * avg_kv) + 1,
        (batch_size,),
        device=device,
        dtype=torch.int32,
    )
    base_ctx = base_ctx.clamp(max=MAX_MODEL_LEN)
    context_lens = base_ctx.unsqueeze(1).expand(-1, next_n).contiguous()

    if use_fp4:
        q_packed, q_scale = quantize_to_mxfp4(q_bf16)
    else:
        q_packed = q_bf16.to(torch.float8_e4m3fn)
        q_scale = None

    kv_fp8 = _kv_cache_cast_to_fp8(kv_cache_bf16)

    max_ctx = int(base_ctx.max().item())
    num_blocks_per_query = _ceil_div(max_ctx, BLOCK_KV)
    block_table = torch.zeros(
        (batch_size, num_blocks_per_query), device=device, dtype=torch.int32
    )
    block_idx_pool = torch.randperm(num_total_blocks, device=device, dtype=torch.int32)
    offset = 0
    for i in range(batch_size):
        n_blocks = _ceil_div(base_ctx[i].item(), BLOCK_KV)
        if offset + n_blocks > num_total_blocks:
            block_idx_pool = torch.randperm(
                num_total_blocks, device=device, dtype=torch.int32
            )
            offset = 0
        block_table[i, :n_blocks] = block_idx_pool[offset : offset + n_blocks]
        offset += n_blocks

    return q_packed, q_scale, kv_fp8, weights, context_lens, block_table


try:
    from vllm.utils.deep_gemm import (
        fp8_fp4_paged_mqa_logits as _vllm_fp8_fp4_paged_mqa_logits,
    )
    from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata as _vllm_get_metadata

    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False


def _reference_fn(q_fp8, kv_fp8, weights, context_lens, block_table):
    """Reference: call vLLM DeepGEMM CUDA kernel (FP8 only)."""
    assert _HAS_VLLM, "vLLM is required for reference implementation"
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    if flaggems_vllm.vendor_name == "enflame":
        # deep_gemm metadata API on GCU requires num_sms == deep_gemm.get_num_sms()
        from vllm.utils.deep_gemm import get_num_sms

        num_sms = get_num_sms()
    schedule_meta = _vllm_get_metadata(context_lens, BLOCK_KV, num_sms)
    q_input = (q_fp8, None)
    return _vllm_fp8_fp4_paged_mqa_logits(
        q=q_input,
        kv_cache=kv_fp8,
        weights=weights,
        context_lens=context_lens,
        block_tables=block_table,
        schedule_metadata=schedule_meta,
        max_model_len=MAX_MODEL_LEN,
        clean_logits=False,
    )


@pytest.mark.fp8_fp4_paged_mqa_logits
@pytest.mark.parametrize(
    "batch_size, next_n, avg_kv",
    TEST_SHAPES,
    ids=[f"B{b}_N{n}_L{l}" for b, n, l in TEST_SHAPES],
)
@pytest.mark.parametrize("use_fp4", [False, True])
@pytest.mark.skipif(not _HAS_VLLM, reason="vLLM not available")
def test_fp8_fp4_paged_mqa_logits(batch_size, next_n, avg_kv, use_fp4):
    torch.manual_seed(0)
    q_packed, q_scale, kv_fp8, weights, context_lens, block_table = _make_inputs(
        batch_size, next_n, avg_kv, use_fp4=use_fp4
    )

    # Run Triton kernel
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    if flaggems_vllm.vendor_name == "enflame":
        # deep_gemm metadata API on GCU requires num_sms == deep_gemm.get_num_sms()
        from vllm.utils.deep_gemm import get_num_sms

        num_sms = get_num_sms()
    schedule_meta = _vllm_get_metadata(context_lens, BLOCK_KV, num_sms)
    q_input = (q_packed, q_scale)
    triton_out = fp8_fp4_paged_mqa_logits(
        q=q_input,
        kv_cache=kv_fp8,
        weights=weights,
        context_lens=context_lens,
        block_tables=block_table,
        schedule_metadata=schedule_meta,
        max_model_len=MAX_MODEL_LEN,
        clean_logits=False,
    )

    if use_fp4:
        # For FP4, verify paged output against dense float32 reference.
        # Extract flat K from the paged cache and call reference_fp4_mqa_logits.
        assert not torch.isnan(triton_out).any(), "NaN detected in Triton FP4 output"
        assert torch.isfinite(triton_out).all(), "Inf detected in Triton FP4 output"

        total_rows = batch_size * next_n
        ctx_flat = context_lens.reshape(-1)[:total_rows]

        # Extract flat K and scales from paged cache (same as _preprocess_kv_cache)
        num_phys = kv_fp8.shape[0]
        flat_size = num_phys * BLOCK_KV
        kv_flat = kv_fp8.reshape(num_phys, BLOCK_KV * (HEAD_DIM + 4))
        kv_data = kv_flat[:, : BLOCK_KV * HEAD_DIM].reshape(flat_size, HEAD_DIM)
        kv_scales = kv_flat[:, BLOCK_KV * HEAD_DIM :].reshape(-1).view(torch.float32)

        for row in range(total_rows):
            ctx = ctx_flat[row].item()
            if ctx == 0:
                continue
            b_idx = row // next_n

            # Gather flat K for this row's context
            positions = torch.arange(ctx, device=device)
            logical_pages = positions // BLOCK_KV
            page_offsets = positions % BLOCK_KV
            phys_pages = block_table[b_idx, logical_pages]
            flat_indices = phys_pages * BLOCK_KV + page_offsets

            # torch_gcu P21 defect: aten::index (t[idx]) on uint8 wide rows
            # silently reads wrong rows for some index counts (560/772 hit in
            # this suite); torch.index_select is the semantically identical
            # 1-D gather and dispatches to a correct kernel on every vendor.
            k_flat = (
                torch.index_select(kv_data, 0, flat_indices)
                .contiguous()
                .view(torch.float8_e4m3fn)
            )
            k_scale_flat = kv_scales[flat_indices]

            # Reference output using the dense reference
            ref_row = reference_fp4_mqa_logits(
                q_packed.reshape(total_rows, NUM_HEADS, HEAD_DIM // 2)[row : row + 1],
                q_scale.reshape(total_rows, NUM_HEADS, 1)[row : row + 1],
                k_flat,
                k_scale_flat,
                weights[row : row + 1],
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.tensor([ctx], dtype=torch.int32, device=device),
            )

            triton_row = triton_out[row, :ctx].unsqueeze(0)
            if flaggems_vllm.vendor_name == "enflame" and cfg.TO_CPU:
                # gems_assert_close under --ref cpu requires its ref argument on CPU.
                triton_row = triton_row.cpu()
            gems_assert_close(
                ref_row,
                triton_row,
                torch.float32,
                equal_nan=True,
                atol=0.15,
            )
    else:
        # FP8 path: compare against vLLM reference
        ref_out = _reference_fn(q_packed, kv_fp8, weights, context_lens, block_table)

        # Compare valid positions only (up to each row's context length)
        total_rows = batch_size * next_n
        ctx_flat = context_lens.reshape(-1)[:total_rows]
        diffs = []
        for row in range(total_rows):
            ctx = ctx_flat[row].item()
            if ctx == 0:
                continue
            t_row = triton_out[row, :ctx].float()
            r_row = ref_out[row, :ctx].float()
            # Mean relative difference
            denom = r_row.abs().clamp(min=1e-6)
            rel_diff = ((t_row - r_row).abs() / denom).mean().item()
            diffs.append(rel_diff)

        mean_diff = sum(diffs) / len(diffs) if diffs else 0.0
        assert (
            mean_diff < 1e-3
        ), f"Mean relative diff {mean_diff:.6f} exceeds threshold 1e-3"
        assert not torch.isnan(triton_out).any(), "NaN detected in Triton output"


@pytest.mark.fp8_fp4_paged_mqa_logits
@pytest.mark.parametrize("rows", [1, 14, 32])
@pytest.mark.parametrize("clean", [False, True])
def test_metax_fp8_live_splits(rows, clean, caplog):
    from .test_fp8_fp4_paged_mqa_logits_graph import make_inputs, reference

    if flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available():
        pytest.skip("MetaX C550 is required")
    if torch.cuda.get_device_name() != "MetaX C550":
        pytest.skip("MetaX C550 is required")

    provider = flaggems_vllm.fp8_fp4_paged_mqa_logits
    assert "._metax." in provider.__module__
    torch.manual_seed(137)
    # Exercise a partial last split, padded pages and strided lengths/tables.
    columns = 4129
    args = make_inputs(rows, 1, 64, False, heads=32, max_len=4160)
    lengths = args[3] if rows != 14 else args[3][:, 0]
    unused = torch.full((8, 2), -1, dtype=torch.int32, device=device)

    def run():
        return provider(*args[:3], lengths, args[4], unused, columns, clean)

    with caplog.at_level("DEBUG"):
        empty = run()
    assert "GEMS_METAX scheduled FP8 paged MQA" in caplog.text
    assert torch.all(empty == (-torch.inf if clean else 0.0))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()

    for pattern in (
        [1, 0, 63, 64, 65, 127, 128, 129, 255, 256, 257, 0, 4095, columns],
        [columns, 4096, 0, 2049, 512, 1024, 4000, 1201],
        [0],
    ):
        seq = [pattern[i % len(pattern)] for i in range(rows)]
        args[3][:, 0].copy_(torch.tensor(seq, dtype=torch.int32, device=device))
        args[4].add_(7).remainder_(args[1].shape[0])
        args[2].neg_()
        captured.fill_(float("nan"))
        graph.replay()
        expected = reference(args, columns, clean)
        torch.testing.assert_close(captured, expected, rtol=0.001, atol=0.002)
        torch.testing.assert_close(captured, run(), rtol=0, atol=0)
    assert torch.all(unused == -1)


@pytest.mark.fp8_fp4_paged_mqa_logits
@pytest.mark.parametrize("heads", [16, 64])
def test_metax_fp8_live_splits_other_heads(heads, monkeypatch):
    if flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available():
        pytest.skip("MetaX is required")
    from .test_fp8_fp4_paged_mqa_logits_graph import make_inputs

    provider = flaggems_vllm.fp8_fp4_paged_mqa_logits
    args = make_inputs(1, 1, 64, False, heads=heads)
    metadata = object()
    expected = object()

    def generic(*inputs):
        assert all(a is b for a, b in zip(inputs[:5], args))
        assert inputs[5] is metadata
        assert inputs[6:] == (4096, True)
        return expected

    monkeypatch.setitem(provider.__globals__, "_generic", generic)
    assert provider(*args, metadata, 4096, True) is expected
