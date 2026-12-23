# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

"""QSA attention comparison, using vLLM v0.31.0/main as the baseline.

Adapted from vLLM tests/models/qwen4_exp/test_qsa_reference.py at f47792af7f.
Inputs use synthetic token indices directly, without indexer or block expansion.
The baseline already applies the output gate.
"""

from importlib import import_module

import pytest
import torch

import flaggems_vllm
from benchmark.test_qsa_sparse_paged_attention import VENDOR_FP8_DTYPES, build_inputs
from flaggems_vllm.utils.device_info import get_device_capability

from . import conftest as cfg

VENDOR = flaggems_vllm.vendor_name
_generic_qsa_only = pytest.mark.skipif(
    VENDOR in VENDOR_FP8_DTYPES,
    reason="Generic shape coverage; vendor QSA is exercised below on its model layout",
)


def _skip_unsupported_nvidia_fp8(fp8: bool) -> None:
    if fp8 and VENDOR == "nvidia" and get_device_capability() < (8, 9):
        pytest.skip("QSA FP8 E4M3 KV cache requires NVIDIA SM89 or newer")


def _qsa_fp8_cache(cache: torch.Tensor) -> torch.Tensor:
    dtype = torch.float8_e4m3fn
    if cache.device.type != "npu":
        return cache.to(dtype)

    # On 910B the device cast can fail. Move the encoded bytes, keeping CPU
    # staging bounded for the large cache shapes and preserving the layout.
    encoded = torch.empty_like(cache, dtype=torch.uint8)
    for source, target in zip(cache.split(16), encoded.split(16)):
        target.copy_(source.cpu().to(dtype).view(torch.uint8))
    return encoded.view(dtype)


def _qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Dense reference for QSA sparse paged attention.

    Mirrors the kernel's dequant: fp8-e4m3 K/V caches are dequantized with the
    per-tensor k_scale/v_scale host floats; bf16 caches use unit scales.
    """
    device = q.device
    decode_fp8_on_cpu = device.type == "npu" and k_cache.dtype == torch.float8_e4m3fn
    if decode_fp8_on_cpu:
        q = q.cpu()
        k_cache = k_cache.view(torch.uint8).cpu()
        v_cache = v_cache.view(torch.uint8).cpu()
        logical_indices = logical_indices.cpu()
        block_table = block_table.cpu()
        token_to_req = token_to_req.cpu()

    output = torch.zeros_like(q)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    if flaggems_vllm.vendor_name == "enflame" and k_cache.dtype == torch.float8_e4m3fn:
        # GCU aten fp8 multi-index is wrong; decode first to keep the reference exact.
        k_cache = k_cache.float()
        v_cache = v_cache.float()
    for row in range(q.shape[0]):
        request = int(token_to_req[row].item())
        if not 0 <= request < block_table.shape[0]:
            continue
        logical = logical_indices[row]
        logical = logical[
            (logical >= 0) & (logical < block_table.shape[1] * page_size)
        ].long()
        if not logical.numel():
            continue
        pages = block_table[request, logical // page_size].long()
        valid_pages = (pages >= 0) & (pages < k_cache.shape[0])
        offsets = (logical % page_size)[valid_pages]
        pages = pages[valid_pages]
        if not pages.numel():
            continue
        keys = k_cache[pages, offsets]
        values = v_cache[pages, offsets]
        if decode_fp8_on_cpu:
            keys = keys.view(torch.float8_e4m3fn)
            values = values.view(torch.float8_e4m3fn)
        keys = (keys.float() * k_scale).repeat_interleave(repeats, dim=1)
        values = (values.float() * v_scale).repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys)
        probabilities = torch.softmax(scores * softmax_scale, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values).to(q.dtype)
    return output.to(device)


def _make_logical_indices(
    rows: torch.Tensor,
    counts: torch.Tensor,
    selection_width: int,
    context_capacity: int,
    index_kind: str,
) -> torch.Tensor:
    """Packed [rows, selection_width + 1] indices with a trailing count column.

    index_kind="random": scattered tokens (legacy distribution).
    index_kind="group4": contiguous groups of 4 tokens, modelling QSA locality.
    """
    device = rows.device
    logical = torch.full(
        (rows.numel(), selection_width), -1, device=device, dtype=torch.int32
    )
    for r in range(rows.numel()):
        count = int(counts[r].item())
        if count <= 0:
            continue
        if index_kind == "random":
            perm = torch.randperm(context_capacity, device=device)[:count]
        elif index_kind == "group4":
            n_groups = (count + 3) // 4
            starts = torch.randint(0, context_capacity - 4, (n_groups,), device=device)
            perm = (
                starts[:, None] + torch.arange(4, device=device)[None, :]
            ).flatten()[:count]
        else:
            raise ValueError(f"unknown index_kind: {index_kind}")
        logical[r, :count] = perm.to(torch.int32)
    packed = torch.full(
        (rows.numel(), selection_width + 1), -1, device=device, dtype=torch.int32
    )
    packed[:, :selection_width] = logical
    packed[:, -1] = counts.to(torch.int32)
    return packed


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(
    VENDOR not in VENDOR_FP8_DTYPES, reason="Requires a vendor QSA backend"
)
@pytest.mark.parametrize("rows", [1, 33])
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16-kv", "fp8-kv"])
@torch.inference_mode()
def test_qsa_vendor_entry(rows, prefill, fp8):
    op = flaggems_vllm.qsa_sparse_paged_attention
    assert op.__module__.startswith(f"flaggems_vllm.runtime.backend._{VENDOR}.")
    dtype = VENDOR_FP8_DTYPES[VENDOR] if fp8 else torch.bfloat16
    byte_fp8 = VENDOR == "thead" and fp8
    args, kwargs = build_inputs(
        (rows, 8, min(rows, 2), 0),
        dtype,
        flaggems_vllm.device,
        prefill=prefill,
        byte_fp8=byte_fp8,
    )
    q, k, v, indices, table, mapping = args
    if rows > 1:
        # Keep valid indices past the packed count to catch implementations
        # that use the full width or stop only at -1.
        indices[1::3, -1] = 11
        indices[2::3, -1] = 0

    expected = _vendor_qsa_reference(args, kwargs, byte_fp8)
    expected = (expected.float() * kwargs["output_gate"].cpu().float().sigmoid()).to(
        q.dtype
    )
    out = torch.full_like(q, float("nan"))
    result = op(*args, out=out, **kwargs)
    assert result is out
    torch.testing.assert_close(out.cpu(), expected, atol=0.02, rtol=0.016)
    if VENDOR == "metax" and fp8:
        from flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention import (
            qsa_sparse_paged_attention,
        )

        backend_out = torch.full_like(q, float("nan"))
        result = qsa_sparse_paged_attention(*args, out=backend_out, **kwargs)
        assert result is backend_out
        torch.testing.assert_close(backend_out, out, atol=0, rtol=0)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "mthreads", reason="Requires the MThreads backend")
@torch.inference_mode()
def test_qsa_mthreads_prefill_chunks(monkeypatch):
    op = flaggems_vllm.qsa_sparse_paged_attention
    args, kwargs = build_inputs(
        (33, 8, 3, 0), torch.bfloat16, flaggems_vllm.device, prefill=True
    )
    q, _, _, indices, _, _ = args
    indices[1::3, -1] = 11
    indices[2::3, -1] = 0
    kwargs["output_gate"] = kwargs["output_gate"].view(-1)
    expected = op(*args, **kwargs)
    bytes_per_row = q.shape[1] * (indices.shape[1] - 1) * 6
    monkeypatch.setattr(
        import_module(op.__module__), "_PREFILL_WORKSPACE_BYTES", 7 * bytes_per_row
    )
    out = q.new_empty((*q.shape[:2], q.shape[2] + 8))[..., : q.shape[2]]
    assert op(*args, out=out, **kwargs) is out
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "metax", reason="Requires the MetaX backend")
@pytest.mark.parametrize("rows", [33, 257])
@torch.inference_mode()
def test_qsa_metax_fp8_workspace_chunks(rows, monkeypatch):
    op = flaggems_vllm.qsa_sparse_paged_attention
    args, kwargs = build_inputs(
        (rows, 8, 3, 0), torch.float8_e4m3fn, flaggems_vllm.device, prefill=True
    )
    q, _, _, indices, _, _ = args
    indices[1::3, -1] = 11
    indices[2::3, -1] = 0
    kwargs["output_gate"] = kwargs["output_gate"].view(-1)
    expected = op(*args, **kwargs)
    # Force sub-batches for both the split and single-pass PV schedules.
    bytes_per_row = q.shape[1] * (indices.shape[1] - 1) * 6
    monkeypatch.setattr(
        import_module(op.__module__), "_FP8_WORKSPACE_BYTES", 19 * bytes_per_row
    )
    out = q.new_empty((*q.shape[:2], q.shape[2] + 8))[..., : q.shape[2]]
    assert op(*args, out=out, **kwargs) is out
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "thead", reason="Requires the T-Head backend")
@torch.inference_mode()
def test_qsa_thead_fp8_byte_decode():
    device = flaggems_vllm.device
    codes = torch.arange(256, dtype=torch.int16).to(torch.uint8)
    cache = codes.to(device).view(1, 1, 1, 256).expand(1, 784, 1, 256).contiguous()
    q = torch.zeros((1, 6, 256), device=device, dtype=torch.bfloat16)
    indices = torch.full((1, 2052), -1, device=device, dtype=torch.int32)
    indices[0, 0] = 0
    indices[0, -1] = 1
    table = torch.zeros((1, 88), device=device, dtype=torch.int32)
    mapping = torch.zeros((1,), device=device, dtype=torch.int32)
    actual = flaggems_vllm.qsa_sparse_paged_attention(
        q,
        cache,
        cache,
        indices,
        table,
        mapping,
        False,
        k_scale=1.0,
        v_scale=1.0,
        output_gate=None,
    )
    expected = codes.view(torch.float8_e4m3fn).float()
    # These are the finite values used by the vLLM uint8 fallback.
    expected[0x7F] = 480.0
    expected[0xFF] = -480.0
    torch.testing.assert_close(
        actual.cpu(), expected.to(q.dtype).expand_as(q.cpu()), atol=0, rtol=0
    )


def _vendor_qsa_reference(args, kwargs, byte_fp8=False):
    q, k, v, indices, table, mapping = args
    counts = indices[:, -1:].cpu()
    cpu_indices = indices[:, :-1].cpu()
    ranks = torch.arange(cpu_indices.shape[1])
    cpu_indices = cpu_indices.masked_fill(ranks >= counts, -1)
    cpu_k, cpu_v = k.cpu(), v.cpu()
    if byte_fp8:
        dtype = VENDOR_FP8_DTYPES[VENDOR]
        cpu_k, cpu_v = cpu_k.view(dtype), cpu_v.view(dtype)

    # Convert raw cache values before gathering, so reference float8 indexing
    # also works with PyTorch builds that cannot index float8 tensors.
    return _qsa_sparse_paged_attention_reference(
        q.cpu(),
        cpu_k.float(),
        cpu_v.float(),
        cpu_indices,
        table.cpu(),
        mapping.cpu(),
        q.shape[-1] ** -0.5,
        kwargs["k_scale"],
        kwargs["v_scale"],
    )


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "metax", reason="Requires the MetaX backend")
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_metax_grouped(prefill):
    from flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention import (
        qsa_sparse_paged_attention_flash,
        qsa_sparse_paged_attention_fma,
        qsa_sparse_paged_attention_mma,
    )

    from . import accuracy_utils as utils

    args, kwargs = build_inputs(
        (4, 8, 2, 0),
        torch.bfloat16,
        flaggems_vllm.device,
        prefill=prefill,
        grouped=True,
    )
    q, _, _, indices, _, _ = args
    indices[:, -1] = torch.tensor([0, 11, 129, 2048], device=q.device)
    reference_args = tuple(utils.to_reference(tensor) for tensor in args)
    expected = _vendor_qsa_reference(reference_args, kwargs)
    out = torch.empty((*q.shape[:2], 2 * q.shape[2]), device=q.device, dtype=q.dtype)[
        ..., : q.shape[2]
    ]
    for op, hint in (
        (qsa_sparse_paged_attention_flash, None),
        (qsa_sparse_paged_attention_fma, None),
        (qsa_sparse_paged_attention_mma, 2048),
    ):
        result = op(
            *args, prefill, out=out, compress_ratio=4, selection_count_hint=hint
        )
        assert result is out
        utils.gems_assert_close(out.cpu(), expected, dtype=q.dtype, atol=0.02)
    expected = (expected.float() * kwargs["output_gate"].cpu().float().sigmoid()).to(
        q.dtype
    )
    result = flaggems_vllm.qsa_sparse_paged_attention(*args, out=out, **kwargs)
    assert result is out
    utils.gems_assert_close(out.cpu(), expected, dtype=q.dtype, atol=0.02)


@pytest.mark.qsa_sparse_paged_attention
@_generic_qsa_only
@pytest.mark.parametrize(
    "num_rows, num_query_heads, num_kv_heads, page_size, "
    "use_prefill_config, num_requests, fp8",
    [
        # T, Hq, Hkv, page_size, prefill_config, requests, fp8
        (1, 24, 2, 1600, True, 2, False),
        (32, 6, 1, 800, True, 5, False),
        (128, 24, 2, 1568, True, 7, False),
        (257, 6, 1, 800, True, 13, False),
        (513, 6, 1, 784, True, 17, False),
        (2048, 24, 2, 1600, False, 63, False),
        (1, 24, 2, 1600, True, 2, True),
        (128, 24, 2, 1568, True, 7, True),
        (2048, 24, 2, 1600, False, 63, True),
        # FP8 GQA=6 single-split paths: one warp and the 8192 T-bucket.
        (2369, 6, 1, 784, True, 7, True),
        (6177, 6, 1, 784, True, 7, True),
    ],
)
@torch.inference_mode()
def test_qsa_sparse_paged_attention(
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    use_prefill_config: bool,
    num_requests: int,
    fp8: bool,
) -> None:
    """Compare FlagGems with the vLLM op and its PyTorch reference."""
    if cfg.QUICK_MODE and num_rows not in (1, 32):
        pytest.skip("outside the quick shape set")
    _skip_unsupported_nvidia_fp8(fp8)
    if flaggems_vllm.vendor_name == "enflame":
        if fp8:
            pytest.skip(
                "installed vLLM baseline accepts BF16 caches only; "
                "k_scale/v_scale are unsupported"
            )
        base_programs = num_rows * num_kv_heads
        if base_programs > 2048:
            baseline_warps = 1 if use_prefill_config else 2
        elif base_programs <= 24:
            baseline_warps = 4
        elif base_programs <= 256:
            baseline_warps = 1
        else:
            baseline_warps = 2
        if baseline_warps != 1:
            pytest.skip(
                "vLLM baseline QSA Triton kernel aborts GCU compilation "
                "for its multi-warp launch configs"
            )
    qsa = (
        None
        if VENDOR == "ascend" and fp8
        else pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa")
    )
    torch.manual_seed(2)
    head_dim = 256
    num_pages_per_request = 65
    num_cache_blocks = num_requests * num_pages_per_request
    selection_width = 2051
    q = torch.randn(
        num_rows,
        num_query_heads,
        head_dim,
        device=flaggems_vllm.device,
        dtype=torch.bfloat16,
    )
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device=flaggems_vllm.device,
        dtype=torch.bfloat16,
    )
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    block_table = (
        torch.randperm(num_cache_blocks, device=flaggems_vllm.device)
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows = torch.arange(num_rows, device=flaggems_vllm.device, dtype=torch.int32)
    rows_per_request = (num_rows + num_requests - 1) // num_requests
    token_to_req = rows // rows_per_request

    # Distinct, scattered token indices per query; all fit in its request's cache.
    context_capacity = num_pages_per_request * page_size
    selected = torch.randperm(context_capacity, device=flaggems_vllm.device)[
        :selection_width
    ]
    selected = (selected[None, :] + rows[:, None]) % context_capacity
    counts = torch.where(rows % 3 == 1, 17, selection_width - rows % 4)
    ranks = torch.arange(selection_width, device=flaggems_vllm.device)
    logical_indices = torch.full(
        (num_rows, selection_width + 1),
        -1,
        device=flaggems_vllm.device,
        dtype=torch.int32,
    )
    logical_indices[:, :-1] = torch.where(ranks < counts[:, None], selected, -1)
    logical_indices[:, -1] = counts

    if fp8:
        # A fixed non-unit pair (k != v) exercises the host-side scale folding
        # and catches a k/v swap; scales are host floats, as the layer exposes
        # them. Stored values are the scaled ones, as reshape_and_cache does.
        # Quantize the fused buffer before splitting, so the production
        # interleaved K/V layout survives the dtype conversion.
        k_scale, v_scale = 0.5, 2.0
        k_cache.div_(k_scale)
        v_cache.div_(v_scale)
        k_cache, v_cache = _qsa_fp8_cache(kv_cache).split(head_dim, dim=-1)
    else:
        k_scale, v_scale = 1.0, 1.0

    if flaggems_vllm.vendor_name == "enflame":
        expected = qsa.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config=use_prefill_config,
            output_gate=output_gate,
        )
    elif qsa is not None:
        expected = qsa.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config=use_prefill_config,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
        )
    # Production passes a preallocated output buffer; NaN-fill it so any row
    # the kernels fail to write stays NaN and fails the comparisons below.
    out = torch.full_like(q, float("nan"))
    flaggems_vllm.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=use_prefill_config,
        out=out,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
    )
    actual = out

    assert actual.shape == q.shape
    assert actual.dtype == q.dtype
    assert actual.device == q.device
    if qsa is not None:
        flaggems_vllm.testing.assert_close(actual, expected, dtype=q.dtype, atol=2e-2)
    else:
        assert torch.isfinite(actual).all()

    # Bound the Python-loop reference cost on large T while retaining an
    # independent check across requests and selection lengths.
    if num_rows <= 32:
        reference_rows = rows.long()
    else:
        reference_rows = torch.linspace(
            0, num_rows - 1, 16, device=q.device, dtype=torch.int64
        )
    torch_expected = _qsa_sparse_paged_attention_reference(
        q[reference_rows],
        k_cache,
        v_cache,
        logical_indices[reference_rows, :-1],  # Exclude the packed count column.
        block_table,
        token_to_req[reference_rows],
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    torch_expected = torch_expected * torch.sigmoid(output_gate[reference_rows])
    flaggems_vllm.testing.assert_close(
        actual[reference_rows], torch_expected, dtype=q.dtype, atol=2e-2
    )


@pytest.mark.qsa_sparse_paged_attention
@_generic_qsa_only
@pytest.mark.parametrize("index_kind", ["random", "group4"])
@pytest.mark.parametrize("contiguous_kv", [False, True])
@pytest.mark.parametrize("fp8", [False, True])
@torch.inference_mode()
def test_qsa_sparse_paged_attention_edge_indices(
    index_kind: str,
    contiguous_kv: bool,
    fp8: bool,
) -> None:
    """Index distributions and lengths beyond the legacy regression set.

    Each batch mixes all empty/short/tile-boundary/long selections, avoiding
    a Cartesian product over lengths. Keep both index distributions, cache
    layouts and dtypes because they change indexing or numerical behavior.
    """
    _skip_unsupported_nvidia_fp8(fp8)
    if flaggems_vllm.vendor_name == "enflame" and fp8:
        pytest.skip(
            "installed vLLM baseline accepts BF16 caches only; "
            "k_scale/v_scale are unsupported"
        )
    qsa = (
        None
        if VENDOR == "ascend" and fp8
        else pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa")
    )
    torch.manual_seed(3)
    num_rows, num_query_heads, num_kv_heads = 32, 6, 1
    head_dim = 256
    page_size = 800
    num_requests = 5
    num_pages_per_request = 65
    num_cache_blocks = num_requests * num_pages_per_request
    selection_width = 2051
    q = torch.randn(
        num_rows,
        num_query_heads,
        head_dim,
        device=flaggems_vllm.device,
        dtype=torch.bfloat16,
    )
    output_gate = torch.randn_like(q)
    if contiguous_kv:
        k_cache = torch.randn(
            num_cache_blocks,
            page_size,
            num_kv_heads,
            head_dim,
            device=flaggems_vllm.device,
            dtype=torch.bfloat16,
        )
        v_cache = torch.randn_like(k_cache)
    else:
        kv_cache = torch.randn(
            num_cache_blocks,
            page_size,
            num_kv_heads,
            2 * head_dim,
            device=flaggems_vllm.device,
            dtype=torch.bfloat16,
        )
        k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    block_table = (
        torch.randperm(num_cache_blocks, device=flaggems_vllm.device)
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows = torch.arange(num_rows, device=flaggems_vllm.device, dtype=torch.int32)
    token_to_req = rows // ((num_rows + num_requests - 1) // num_requests)

    context_capacity = num_pages_per_request * page_size
    lengths = torch.tensor(
        [0, 1, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2048, 2051],
        device=flaggems_vllm.device,
        dtype=torch.int32,
    )
    counts = lengths[rows.long() % lengths.numel()]
    logical_indices = _make_logical_indices(
        rows, counts, selection_width, context_capacity, index_kind
    )

    if fp8:
        k_scale, v_scale = 0.5, 2.0
        if contiguous_kv:
            k_cache = _qsa_fp8_cache(k_cache / k_scale)
            v_cache = _qsa_fp8_cache(v_cache / v_scale)
        else:
            # Quantize the fused buffer before splitting, so this case still
            # exercises interleaved K/V strides after the dtype conversion.
            k_cache.div_(k_scale)
            v_cache.div_(v_scale)
            k_cache, v_cache = _qsa_fp8_cache(kv_cache).split(head_dim, dim=-1)
    else:
        k_scale, v_scale = 1.0, 1.0
    assert k_cache.is_contiguous() == contiguous_kv
    assert v_cache.is_contiguous() == contiguous_kv

    if flaggems_vllm.vendor_name == "enflame":
        expected = qsa.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config=True,
            output_gate=output_gate,
        )
    elif qsa is not None:
        expected = qsa.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config=True,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
        )
    actual = flaggems_vllm.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=True,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
    )
    if qsa is not None:
        flaggems_vllm.testing.assert_close(actual, expected, dtype=q.dtype, atol=2e-2)

    torch_expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices[:, :-1],
        block_table,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    torch_expected = torch_expected * torch.sigmoid(output_gate)
    flaggems_vllm.testing.assert_close(actual, torch_expected, dtype=q.dtype, atol=2e-2)


@pytest.mark.qsa_sparse_paged_attention
@_generic_qsa_only
@pytest.mark.parametrize("selection_width", [17, 63, 65])
@torch.inference_mode()
def test_qsa_sparse_paged_attention_small_selection_width(selection_width: int) -> None:
    """Small and non-tile-multiple selection widths exercise split clamping
    and the packed count column."""
    qsa = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa")
    torch.manual_seed(11)
    num_rows, num_query_heads, num_kv_heads, head_dim = 32, 6, 1, 256
    page_size, num_requests, num_pages_per_request = 800, 5, 65
    num_cache_blocks = num_requests * num_pages_per_request
    q = torch.randn(
        num_rows,
        num_query_heads,
        head_dim,
        device=flaggems_vllm.device,
        dtype=torch.bfloat16,
    )
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device=flaggems_vllm.device,
        dtype=torch.bfloat16,
    )
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    block_table = (
        torch.randperm(num_cache_blocks, device=flaggems_vllm.device)
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows = torch.arange(num_rows, device=flaggems_vllm.device, dtype=torch.int32)
    token_to_req = rows // ((num_rows + num_requests - 1) // num_requests)
    counts = torch.where(
        rows % 2 == 0, max(selection_width // 2, 1), selection_width
    ).to(torch.int32)
    logical_indices = _make_logical_indices(
        rows,
        counts,
        selection_width,
        num_pages_per_request * page_size,
        "group4",
    )
    output_gate = torch.randn_like(q)
    expected = qsa.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=True,
        output_gate=output_gate,
    )
    actual = flaggems_vllm.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=True,
        output_gate=output_gate,
    )
    flaggems_vllm.testing.assert_close(actual, expected, dtype=q.dtype, atol=2e-2)


@pytest.mark.qsa_sparse_paged_attention
@_generic_qsa_only
@pytest.mark.parametrize(
    "head_dim, group_size, fp8, selection_width",
    [
        (64, 3, False, 17),
        (128, 17, False, 513),
        (256, 32, False, 513),
        (64, 16, True, 17),
        (128, 3, True, 513),
        (256, 17, True, 513),
    ],
)
@torch.inference_mode()
def test_qsa_sparse_paged_attention_masking_gates_and_strides(
    head_dim: int, group_size: int, fp8: bool, selection_width: int
) -> None:
    """Independent numerical regressions from the original QSA tests.

    Mix invalid metadata and saturated gates in one batch. Padded storage
    exercises Q/K/V/output strides; widths cover short and multi-tile rows.
    This test requires no vLLM installation.
    """
    _skip_unsupported_nvidia_fp8(fp8)
    torch.manual_seed(19)
    device = flaggems_vllm.device
    num_rows, num_kv_heads, page_size = 12, 2, 16
    num_query_heads = group_size * num_kv_heads
    pages_per_request = (selection_width + page_size - 1) // page_size
    num_cache_blocks = num_rows * pages_per_request
    context_capacity = pages_per_request * page_size

    q_storage = torch.randn(
        num_rows, num_query_heads, head_dim + 8, device=device, dtype=torch.bfloat16
    )
    q = q_storage[..., 3 : head_dim + 3]
    k_storage = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        head_dim + 8,
        device=device,
        dtype=torch.bfloat16,
    )
    v_storage = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        head_dim + 16,
        device=device,
        dtype=torch.bfloat16,
    )
    k_scale, v_scale = (0.5, 2.0) if fp8 else (1.0, 1.0)
    if fp8:
        # Convert the padded allocations before slicing to retain their strides.
        k_storage = _qsa_fp8_cache(k_storage / k_scale)
        v_storage = _qsa_fp8_cache(v_storage / v_scale)
    k_cache = k_storage[..., :head_dim]
    v_cache = v_storage[..., 1 : head_dim + 1]
    out_storage = torch.full(
        (num_rows, num_query_heads, head_dim + 16),
        float("nan"),
        device=device,
        dtype=q.dtype,
    )
    out = out_storage[..., 5 : head_dim + 5]
    assert not q.is_contiguous() and not out.is_contiguous()
    assert k_cache.stride() != v_cache.stride()

    block_table = (
        torch.arange(num_cache_blocks, device=device, dtype=torch.int32)
        .reshape(num_rows, pages_per_request)
        .flip(1)
    )
    token_to_req = torch.arange(num_rows, device=device, dtype=torch.int32)
    logical_indices = torch.empty(
        (num_rows, selection_width + 1), device=device, dtype=torch.int32
    )
    logical_indices[:, :-1] = torch.arange(
        selection_width, device=device, dtype=torch.int32
    )
    logical_indices[:, -1] = selection_width
    # Keep the last selected token valid so the final page is still visited.
    logical_indices[:, selection_width - 2] = -1
    logical_indices[:, selection_width - 3] = context_capacity + 5
    token_to_req[0] = -1
    token_to_req[1] = num_rows
    block_table[2, 0] = -1
    block_table[3, -1] = num_cache_blocks + 7
    logical_indices[4, :-1] = -1
    logical_indices[5, :-1] = context_capacity + 5
    block_table[10, :] = -1
    logical_indices[11, :-1] = -1
    logical_indices[11, -1] = 0

    output_gate = torch.randn(q.shape, device=device, dtype=q.dtype)
    output_gate[6] = -80
    output_gate[7] = 80
    output_gate[8] = 0
    ungated = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices[:, :-1],
        block_table,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    expected = (ungated.float() * torch.sigmoid(output_gate.float())).to(q.dtype)
    flaggems_vllm.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config=True,
        out=out,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
    )
    flaggems_vllm.testing.assert_close(out, expected, dtype=q.dtype, atol=2e-2)
    zero_rows = out[[0, 1, 4, 5, 10, 11]]
    flaggems_vllm.testing.assert_equal(zero_rows, torch.zeros_like(zero_rows))
    flaggems_vllm.testing.assert_close(
        out[6], torch.zeros_like(out[6]), dtype=q.dtype, atol=1e-30
    )
    flaggems_vllm.testing.assert_close(out[7], ungated[7], dtype=q.dtype, atol=2e-2)
    flaggems_vllm.testing.assert_close(
        out[8], ungated[8] * 0.5, dtype=q.dtype, atol=2e-2
    )


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Requires the Ascend FIA backend"
)
@pytest.mark.parametrize("q_lengths", [(1, 1), (2, 3, 9), (9, 9)])
@torch.inference_mode()
def test_qsa_ascend_fia_entry(q_lengths):
    """Test the compact-index FIA entry, including changing indices on replay."""
    from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
        qsa_fia_paged_attention,
    )

    device = flaggems_vllm.device
    requests = len(q_lengths)
    rows = sum(q_lengths)
    kv_length = 256
    query = torch.randn((rows, 6, 256), device=device, dtype=torch.bfloat16)
    key = torch.randn((2 * requests, 128, 1, 256), device=device, dtype=query.dtype)
    value = torch.randn_like(key)
    # Reverse physical pages to verify that logical and physical offsets differ.
    table = torch.arange(2 * requests - 1, -1, -1, dtype=torch.int32).reshape(-1, 2)
    mapping = torch.tensor([r for r, q in enumerate(q_lengths) for _ in range(q)])
    visible = torch.full((rows,), kv_length, dtype=torch.int32)
    visible[0] = 0
    compact = torch.full((rows, 515), -1, dtype=torch.int32, device=device)
    visible_device = visible.to(device)
    table_device = table.to(device)
    out = torch.empty_like(query)

    def run():
        return qsa_fia_paged_attention(
            query,
            key,
            value,
            compact,
            visible_device,
            q_lengths,
            [kv_length] * requests,
            out,
            block_table=table_device,
        )

    def expected(groups):
        indices = torch.tensor(
            [4 * group + slot for group in groups for slot in range(4)]
        )
        indices = indices.expand(rows, -1).clone()
        indices[0].fill_(-1)
        return _qsa_sparse_paged_attention_reference(
            query.cpu(), key.cpu(), value.cpu(), indices, table, mapping, 256**-0.5
        )

    compact[:, :2] = torch.tensor([0, 36], dtype=torch.int32, device=device)
    assert run() is out
    torch.testing.assert_close(out.cpu(), expected((0, 36)), atol=0.02, rtol=0.016)
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        run()
    compact[:, :2] = torch.tensor([3, 43], dtype=torch.int32, device=device)
    graph.replay()
    torch.testing.assert_close(out.cpu(), expected((3, 43)), atol=0.02, rtol=0.016)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Requires the Ascend QSA backend"
)
@pytest.mark.parametrize(
    ("path", "use_prefill"),
    [
        ("packed", False),
        ("fia", True),
        ("gbsa", False),
        ("gbsa-wide", False),
        ("fp8", False),
        ("fp8", True),
    ],
)
@torch.inference_mode()
def test_qsa_ascend_public_entry(path, use_prefill):
    from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
        QSAFIAMetadata,
        QSAGBSAMetadata,
    )

    public = flaggems_vllm.qsa_sparse_paged_attention
    assert public.__module__.startswith("flaggems_vllm.runtime.backend._ascend.")
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    generator = torch.Generator().manual_seed(132)
    q = torch.randn((3, 6, 256), dtype=dtype, generator=generator)
    key = torch.randn((4, 128, 1, 256), generator=generator)
    value = torch.randn((4, 128, 1, 256), generator=generator)
    gate = torch.randn(q.shape, dtype=torch.float32, generator=generator)
    table = torch.tensor([[3, 1], [0, 2]], dtype=torch.int32)
    request = torch.tensor([0, 0, 1], dtype=torch.int32)
    # Rows 0 and 2 select two complete groups. Row 1 needs an implicit tail.
    rows = [
        [0, 1, 2, 3, 144, 145, 146, 147],
        [0, 1, 2, 3, 148, 149],
        [0, 1, 2, 3, 144, 145, 146, 147],
    ]
    if path == "fp8":
        rows[0].extend(range(64, 84))  # Exercise more than one 16-token tile.
    if path == "gbsa-wide":
        rows[0] = list(range(2048))
        table = table.repeat(1, 270)[:, :539].contiguous()
    selection_width = 2051 if path == "gbsa-wide" else 32
    packed = torch.full((3, selection_width + 1), -1, dtype=torch.int32)
    tokens = packed[:, :-1].clone()
    for index, row in enumerate(rows):
        packed[index, : len(row)] = tokens[index, : len(row)] = torch.tensor(row)
        packed[index, -1] = len(row)
    # A stale token beyond count must not be read by the packed path.
    packed[1, len(rows[1])] = 32

    kwargs = {}
    if path == "fp8":
        k_scale, v_scale = 0.375, 1.625
        key = (key / k_scale).to(torch.float8_e4m3fn)
        value = (value / v_scale).to(torch.float8_e4m3fn)
        k_device = key.view(torch.uint8).to(device).view(key.dtype)
        v_device = value.view(torch.uint8).to(device).view(value.dtype)
        kwargs.update(k_scale=k_scale, v_scale=v_scale)
    else:
        k_scale = v_scale = 1.0
        key, value = key.to(dtype), value.to(dtype)
        k_device, v_device = key.to(device), value.to(device)
    if path in ("fia", "gbsa", "gbsa-wide"):
        compact = torch.full((3, 515), -1, dtype=torch.int32, device=device)
        compact[:, :2] = torch.tensor(
            [[0, 36], [0, -1], [0, 36]], dtype=torch.int32, device=device
        )
        visible = torch.tensor([148, 150, 148], dtype=torch.int32, device=device)
        if path == "gbsa-wide":
            compact[0, :512] = torch.arange(512, dtype=torch.int32, device=device)
            visible[0] = 2048

        if path == "fia":
            kwargs["ascend_metadata"] = QSAFIAMetadata(
                compact, visible, (2, 1), (150, 148)
            )
        else:
            first_length = 2048 if path == "gbsa-wide" else 150
            lengths = torch.tensor(
                [first_length, 148], dtype=torch.int32, device=device
            )
            kwargs["ascend_metadata"] = QSAGBSAMetadata(compact, visible - 1, lengths)

    expected = _qsa_sparse_paged_attention_reference(
        q,
        key.float(),
        value.float(),
        tokens,
        table,
        request,
        256**-0.5,
        k_scale,
        v_scale,
    )
    expected = (expected.float() * torch.sigmoid(gate)).to(dtype)
    q_device = q.to(device)
    packed_device = packed.to(device)
    table_device, request_device, gate_device = (
        table.to(device),
        request.to(device),
        gate.to(device),
    )
    result = torch.empty((3, 6, 260), dtype=dtype, device=device)[..., :256]

    def run():
        return public(
            q_device,
            k_device,
            v_device,
            packed_device,
            table_device,
            request_device,
            use_prefill,
            out=result,
            output_gate=gate_device,
            **kwargs,
        )

    assert run() is result
    torch.testing.assert_close(result.cpu(), expected, atol=0.02, rtol=0.016)
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        run()
    graph.replay()
    torch.testing.assert_close(result.cpu(), expected, atol=0.02, rtol=0.016)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Requires the Ascend QSA backend"
)
def test_qsa_ascend_032_scheduler_cutoff():
    from flaggems_vllm.runtime.backend._ascend.ops.qsa_sparse_paged_attention import (
        QSARequestLayout,
        _scheduler_routes,
    )

    layout = QSARequestLayout.for_vllm_ascend_032(
        (0, 1, 3, 5, 6, 8, 10, 12),
        (2000, 24576, 24577, 321, 24578, 1024, 1024),
        (False, True, True, False, True, True, True),
        9,
    )
    assert _scheduler_routes(layout, 12, 7) == [
        (0, 1, 0, 1, False),
        (1, 5, 1, 3, True),
        (5, 8, 3, 5, False),
        (8, 9, 5, 6, True),
    ]
