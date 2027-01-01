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

"""Accuracy tests for top_k_per_row_prefill (DeepSeek V4 sparse attention).

Tests the Triton kernel against vLLM's own kernel (when available) and a
pure-PyTorch fallback. Verifies that the selected top-K values match
(set comparison, order-independent).

Test shapes match DeepSeek V4 production config:
    - vocab_size=129280: DeepSeek V4 vocabulary size
    - top_k=1024: number of KV cache slots selected per token
    - num_rows=1: single-token decode
    - num_rows=32/64/2048: prefill batch sizes
"""

from importlib import import_module

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.top_k_per_row_prefill import (
    top_k_per_row_prefill as _generic_impl,
)

from . import conftest as cfg

device = flaggems_vllm.device

# Shape configs for QUICK_MODE
if cfg.QUICK_MODE:
    NUM_ROWS_FULL_VOCAB = [1, 64]
    NUM_ROWS_VARIABLE = [4, 16383]
    NUM_ROWS_NONZERO = [1]
else:
    NUM_ROWS_FULL_VOCAB = [1, 32, 64, 2048]
    NUM_ROWS_VARIABLE = [4, 16383]
    NUM_ROWS_NONZERO = [1, 16]

pytestmark = pytest.mark.skipif(
    not flaggems_vllm.runtime.torch_device_fn.is_available(),
    reason="accelerator device required",
)

# --- vLLM's own kernel as reference (optional) ---
try:
    import vllm._custom_ops  # noqa: F401 — loads torch.ops._C

    # Import alone does not prove the op exists; check the symbol (hasattr, not
    # dir(): torch.ops._C resolves lazily).
    if not hasattr(torch.ops._C, "top_k_per_row_prefill"):
        raise AttributeError("vLLM build exposes no top_k_per_row_prefill")

    def _vllm_top_k_per_row_prefill(
        logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
    ):
        torch.ops._C.top_k_per_row_prefill(
            logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
        )

    # Vendor builds can register the schema without an accelerator kernel.
    HAS_VLLM = torch._C._dispatch_has_computed_kernel_for_dispatch_key(
        "_C::top_k_per_row_prefill",
        torch._C._dispatch_key_for_device(torch.device(device).type),
    )
except (ImportError, AttributeError, RuntimeError):
    # RuntimeError: vLLM raises it at import when two platform plugins are active.
    HAS_VLLM = False
    _vllm_top_k_per_row_prefill = None


def reference_top_k_per_row(logits, row_starts, row_ends, top_k):
    """Pure-PyTorch reference: per-row torch.topk on valid range [start, end).

    Returns indices that are 0-based relative to row_starts[i], matching
    the Triton kernel's output convention.
    """
    num_rows, vocab_size = logits.shape
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device=logits.device)

    for i in range(num_rows):
        start = row_starts[i].item()
        end = row_ends[i].item()
        row_slice = logits[i, start:end]
        k = min(top_k, end - start)
        _, topk_idx = torch.topk(row_slice, k, largest=True, sorted=False)
        indices[i, :k] = topk_idx.to(torch.int32)
        if k < top_k:
            indices[i, k:] = -1

    return indices


def check_topk_values_match(logits, indices_test, indices_ref, row_starts, top_k):
    """Value-based set comparison: verify that the actual logit values selected
    by test indices match those selected by reference indices.

    Order-independent — we only care that the same top-K values are found,
    not that they appear in the same order (argsort and topk break ties differently).
    """
    num_rows = logits.shape[0]
    for i in range(num_rows):
        offset = row_starts[i].item()
        abs_test = indices_test[i].long() + offset
        abs_ref = indices_ref[i].long() + offset

        valid_test = abs_test[abs_test >= offset]
        valid_ref = abs_ref[abs_ref >= offset]

        vals_test = logits[i].gather(0, valid_test)
        vals_ref = logits[i].gather(0, valid_ref)

        vals_test_sorted, _ = vals_test.sort(descending=True)
        vals_ref_sorted, _ = vals_ref.sort(descending=True)

        if not torch.allclose(vals_test_sorted, vals_ref_sorted, atol=1e-6, rtol=1e-6):
            return False
    return True


@pytest.mark.top_k_per_row_prefill
def test_top_k_per_row_prefill_radix_final_config_prefers_large_vocab():
    topk_prefill = import_module("flaggems_vllm.ops.top_k_per_row_prefill")

    assert topk_prefill._use_radix_final_for_prefill(129280)
    assert not topk_prefill._use_radix_final_for_prefill(8193)
    assert not topk_prefill._use_radix_final_for_prefill(4095)


@pytest.mark.top_k_per_row_prefill
@pytest.mark.parametrize("num_rows", NUM_ROWS_FULL_VOCAB)
@pytest.mark.parametrize("vocab_size", [129280])  # DeepSeek V4 vocab size
@pytest.mark.parametrize("top_k", [1024])  # DeepSeek V4 KV cache topk
def test_top_k_per_row_prefill_full_vocab(num_rows, vocab_size, top_k):
    """Test with full vocab range (row_starts=0, row_ends=vocab_size).

    This is the most common case in inference: every token sees the full vocabulary.
    The masking kernel should early-exit for all rows.
    """
    if top_k > vocab_size:
        return

    torch.manual_seed(42)

    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device=device)
    row_ends = torch.full((num_rows,), vocab_size, dtype=torch.int32, device=device)
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)

    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)

    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices_test, num_rows, stride0, stride1, top_k
    )

    assert check_topk_values_match(
        logits, indices_test, indices_ref, row_starts, top_k
    ), f"FAIL: num_rows={num_rows}, vocab_size={vocab_size}, top_k={top_k}"


@pytest.mark.top_k_per_row_prefill
@pytest.mark.parametrize(
    "num_rows,vocab_size,top_k",
    [
        (1, 129280, 1024),
        (4, 129280, 1024),
        (64, 129280, 1024),
        (64, 4096, 512),
        (8192, 4096, 512),
    ],
)
@pytest.mark.parametrize("width", [0.2, 0.02])
def test_top_k_per_row_prefill_narrow_band(num_rows, vocab_size, top_k, width):
    """Rows in a band narrower than the STEP-0 key resolves.

    The STEP-0 key keeps five mantissa bits of the fp16 form, so it resolves
    magnitude/32 -- 0.25 at magnitude 10 -- and [10.0, 10.2) maps to one bin.
    A path that skips STEP 1-3 must still rank such a row exactly. A constant
    row does not test this: any k of equal values is a correct answer. The band
    sits away from zero on purpose: near zero the exponent varies from element
    to element and the key spreads out again.
    """
    torch.manual_seed(42)

    logits = 10.0 + width * torch.rand(
        num_rows, vocab_size, device=device, dtype=torch.float32
    )
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device=device)
    row_ends = torch.full((num_rows,), vocab_size, dtype=torch.int32, device=device)
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)

    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)

    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices_test, num_rows, stride0, stride1, top_k
    )

    assert check_topk_values_match(
        logits, indices_test, indices_ref, row_starts, top_k
    ), f"FAIL: num_rows={num_rows}, vocab_size={vocab_size}, top_k={top_k}, band={width}"


_SKIP_NEGATIVE_INFINITY_MASK_TESTS = pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("enflame", "metax"),
    reason="requires Enflame or MetaX",
)


@pytest.mark.top_k_per_row_prefill
@_SKIP_NEGATIVE_INFINITY_MASK_TESTS
@pytest.mark.parametrize("column_stride", [1, 2])
def test_prefill_masks_only_selected_negative_infinity(column_stride):
    prefill = flaggems_vllm.top_k_per_row_prefill
    num_rows, vocab_size, top_k = 5, 4096, 2048
    logits = torch.empty((num_rows, vocab_size * column_stride), device=device)
    logits = logits[:, ::column_stride]
    logits.copy_(torch.arange(vocab_size, device=device, dtype=torch.float32))
    logits[1, 11:14] = -torch.inf
    logits[2, 7:11] = torch.tensor(
        [torch.nan, -torch.inf, torch.inf, 2.0], device=device
    )
    logits[3, 19:24] = -torch.inf
    logits[4, 23:2074] = -torch.inf
    starts_cpu = (3, 11, 7, 19, 23)
    ends_cpu = (3, 14, 11, 2069, 2074)
    starts = torch.tensor(starts_cpu, device=device, dtype=torch.int32)
    ends = torch.tensor(ends_cpu, device=device, dtype=torch.int32)
    indices = torch.full((num_rows, top_k), -7, device=device, dtype=torch.int32)
    args = (logits, starts, ends, indices, num_rows, *logits.stride(), top_k)

    reference_logits = logits.cpu()
    prefill(*args)
    assert indices[2, :4].tolist() == [0, 1, 2, 3]
    long_row = reference_logits[3, starts_cpu[3] : ends_cpu[3]]
    selected = long_row[indices[3].cpu().long()].sort(descending=True).values
    torch.testing.assert_close(selected, long_row.topk(top_k).values)
    indices.fill_(-7)
    prefill(*args, mask_negative_infinity=True)
    assert indices[2, :4].tolist() == [0, -1, 2, 3]

    expected = torch.full_like(indices, -1, device="cpu")
    for row, (start, end) in enumerate(zip(starts_cpu, ends_cpu)):
        values, selected = reference_logits[row, start:end].topk(
            min(top_k, end - start)
        )
        expected[row, : values.numel()] = selected.masked_fill(values == -torch.inf, -1)
    torch.testing.assert_close(indices.cpu().sort().values, expected.sort().values)


@pytest.mark.top_k_per_row_prefill
@_SKIP_NEGATIVE_INFINITY_MASK_TESTS
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_prefill_negative_infinity_mask_graph_replay():
    prefill = flaggems_vllm.top_k_per_row_prefill
    logits = torch.tensor([[9.0, 8.0, -torch.inf, 1.0, torch.inf, 2.0]], device=device)
    starts = torch.tensor([2], device=device, dtype=torch.int32)
    ends = torch.tensor([6], device=device, dtype=torch.int32)
    indices = torch.empty((1, 4), device=device, dtype=torch.int32)
    args = (logits, starts, ends, indices, 1, *logits.stride(), 4)
    prefill(*args, mask_negative_infinity=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prefill(*args, mask_negative_infinity=True)

    for start, end, updates, expected in (
        (2, 6, {}, [-1, 1, 2, 3]),
        (1, 4, {2: 1.0, 3: -torch.inf}, [0, 1, -1, -1]),
        (4, 4, {}, [-1, -1, -1, -1]),
    ):
        for column, value in updates.items():
            logits[0, column] = value
        starts.fill_(start)
        ends.fill_(end)
        indices.fill_(-7)
        graph.replay()
        assert indices[0].tolist() == expected


def _tle_prefill_available():
    """Whether TLE prefill is live after one call: a vendor override may turn it
    on at the first call, after a collection-time skipif has already run."""
    logits = torch.randn(1, 4096, device=device, dtype=torch.float32)
    starts = torch.zeros(1, dtype=torch.int32, device=device)
    ends = torch.full((1,), 4096, dtype=torch.int32, device=device)
    out = torch.empty((1, 64), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, starts, ends, out, 1, logits.stride(0), logits.stride(1), 64
    )
    return import_module("flaggems_vllm.ops.top_k_per_row_prefill").HAS_TLE


@pytest.mark.top_k_per_row_prefill
def test_top_k_per_row_prefill_large_vocab_partial_nonzero_range():
    if not _tle_prefill_available():
        pytest.skip("TLE top_k_per_row_prefill path is unavailable")
    torch.manual_seed(321)
    num_rows = 2
    vocab_size = 65536
    top_k = 1024

    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.tensor([128, 4096], dtype=torch.int32, device=device)
    row_ends = torch.tensor([4096, 8192], dtype=torch.int32, device=device)
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)

    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)

    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices_test, num_rows, stride0, stride1, top_k
    )

    assert check_topk_values_match(
        logits, indices_test, indices_ref, row_starts, top_k
    ), "FAIL: large vocab partial nonzero range"


@pytest.mark.top_k_per_row_prefill
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "mthreads",
    reason="MThreads sampled prefill fast path",
)
def test_top_k_per_row_prefill_sampled_route_mixed_row_lengths():
    if not _tle_prefill_available():
        pytest.skip("TLE top_k_per_row_prefill path is unavailable")
    torch.manual_seed(321)
    num_rows = 4
    vocab_size = 16410
    top_k = 512

    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.tensor([0, 200, 800, 0], dtype=torch.int32, device=device)
    row_ends = torch.tensor([100, 712, 1313, 16385], dtype=torch.int32, device=device)
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)

    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)

    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices_test, num_rows, stride0, stride1, top_k
    )

    assert check_topk_values_match(
        logits, indices_test, indices_ref, row_starts, top_k
    ), "FAIL: sampled route mixed short and long rows"


@pytest.mark.top_k_per_row_prefill
@pytest.mark.parametrize("num_rows", NUM_ROWS_VARIABLE)
@pytest.mark.parametrize("vocab_size", [4095, 8193])
@pytest.mark.parametrize("top_k", [512])
def test_top_k_per_row_prefill_variable_lengths(num_rows, vocab_size, top_k):
    """Test with variable row lengths (partial vocab per row).

    Simulates the case where different tokens in a batch have different valid
    KV ranges (e.g., due to causal masking or sequence packing).
    row_ends is randomized in [top_k, vocab_size] to ensure enough valid elements.
    """
    if top_k > vocab_size:
        return

    torch.manual_seed(123)

    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device=device)
    row_ends = torch.randint(
        top_k, vocab_size + 1, (num_rows,), dtype=torch.int32, device=device
    )
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)

    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)

    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices_test, num_rows, stride0, stride1, top_k
    )

    assert check_topk_values_match(
        logits, indices_test, indices_ref, row_starts, top_k
    ), f"FAIL: num_rows={num_rows}, vocab_size={vocab_size}, top_k={top_k}"


@pytest.mark.top_k_per_row_prefill
@pytest.mark.parametrize("num_rows", NUM_ROWS_NONZERO)
def test_top_k_per_row_prefill_nonzero_starts(num_rows):
    """Test with non-zero row_starts.

    Verifies the index subtraction logic: output indices must be 0-based relative
    to row_starts[i], not absolute vocab positions.
    """
    torch.manual_seed(456)
    vocab_size = 50000
    top_k = 1024

    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.randint(0, 1000, (num_rows,), dtype=torch.int32, device=device)
    row_ends = torch.randint(
        top_k + 1000, vocab_size + 1, (num_rows,), dtype=torch.int32, device=device
    )
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)

    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)

    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices_test, num_rows, stride0, stride1, top_k
    )

    assert check_topk_values_match(
        logits, indices_test, indices_ref, row_starts, top_k
    ), f"FAIL: num_rows={num_rows}, nonzero starts"


@pytest.mark.top_k_per_row_prefill
@pytest.mark.skipif(not HAS_VLLM, reason="vLLM kernel unavailable on this device")
@pytest.mark.parametrize("num_rows", [1, 32, 64])
def test_top_k_per_row_prefill_vs_vllm(num_rows):
    """Test against vLLM's own top_k_per_row_prefill."""
    torch.manual_seed(789)
    vocab_size = 129280
    top_k = 1024

    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device=device)
    row_ends = torch.full((num_rows,), vocab_size, dtype=torch.int32, device=device)
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)

    # vLLM reference
    logits_vllm = logits.clone()
    indices_vllm = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    _vllm_top_k_per_row_prefill(
        logits_vllm,
        row_starts,
        row_ends,
        indices_vllm,
        num_rows,
        stride0,
        stride1,
        top_k,
    )

    # FlagGems Triton kernel
    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices_test, num_rows, stride0, stride1, top_k
    )

    assert check_topk_values_match(
        logits, indices_test, indices_vllm, row_starts, top_k
    ), f"FAIL vs vLLM: num_rows={num_rows}"


@pytest.mark.top_k_per_row_prefill
def test_topk_greater_than_row_len():
    torch.manual_seed(456)
    num_rows = 4
    vocab_size = 257
    top_k = 512

    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.randint(
        0, vocab_size // 2, (num_rows,), dtype=torch.int32, device=device
    )
    row_ends = torch.full((num_rows,), vocab_size, dtype=torch.int32, device=device)
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)

    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)

    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices_test, num_rows, stride0, stride1, top_k
    )

    assert check_topk_values_match(logits, indices_test, indices_ref, row_starts, top_k)


_OVERRIDE_ACTIVE = flaggems_vllm.top_k_per_row_prefill is not _generic_impl


@pytest.mark.top_k_per_row_prefill
@pytest.mark.skipif(
    not _OVERRIDE_ACTIVE,
    reason="No backend override registered; the generic kernel is in use",
)
@pytest.mark.parametrize("num_rows", NUM_ROWS_FULL_VOCAB)
def test_backend_override_matches_reference(num_rows):
    """Validate the vendor override itself.

    The other tests call the same top-level binding, so they cover the override
    too. This one exists to make its presence *visible*: it PASSES only when a
    vendor kernel is actually registered and SKIPS when the generic kernel is in
    use, so a silently-unregistered override cannot look like a green run.
    """
    torch.manual_seed(4242)
    vocab_size, top_k = 129280, 1024
    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device=device)
    row_ends = torch.full((num_rows,), vocab_size, dtype=torch.int32, device=device)

    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)
    indices_test = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_prefill(
        logits,
        row_starts,
        row_ends,
        indices_test,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )

    assert check_topk_values_match(
        logits, indices_test, indices_ref, row_starts, top_k
    ), f"FAIL: override, num_rows={num_rows}"


@pytest.mark.top_k_per_row_prefill
@pytest.mark.skipif(
    device != "npu" or not _OVERRIDE_ACTIVE,
    reason="Ascend NPU backend override and graph capture required",
)
def test_ascend_graph_capture_fused_chunk_path():
    """The fused-chunk path must not synchronize or branch on host data."""
    torch.manual_seed(1644)
    num_rows = 4
    vocab_size = 131072
    top_k = 512

    logits = torch.randn(num_rows, vocab_size, device=device, dtype=torch.float32)
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device=device)
    row_ends = torch.full((num_rows,), vocab_size, dtype=torch.int32, device=device)
    indices_ref = reference_top_k_per_row(logits.clone(), row_starts, row_ends, top_k)
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    args = (
        logits,
        row_starts,
        row_ends,
        indices,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )

    # Compile outside capture, then record the exact call used by replay.
    flaggems_vllm.top_k_per_row_prefill(*args, graph_safe=True)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            flaggems_vllm.top_k_per_row_prefill(*args, graph_safe=True)
        graph.replay()
        torch.npu.synchronize()
    finally:
        graph.reset()

    assert check_topk_values_match(logits, indices, indices_ref, row_starts, top_k)


@pytest.mark.top_k_per_row_prefill
@pytest.mark.parametrize(
    "vocab", [2048, 8192] if cfg.QUICK_MODE else [2048, 8192, 17600, 65536]
)
@pytest.mark.parametrize(
    "pattern", ["finite", "nan", "nan_payloads", "all_nan", "infinities", "signed_zero"]
)
@pytest.mark.parametrize("stride", [1, 2])
def test_special_value_boundaries(vocab, pattern, stride):
    from .test_top_k_per_row_decode import _assert_selected_values, _special_logits

    k = 512
    logits = _special_logits(vocab, pattern, stride)
    starts = torch.tensor([0, 1, 3, 7, 0, 16, 1, 0], device=device, dtype=torch.int32)
    lengths = torch.tensor(
        [0, 1, 511, 512, 513, vocab // 2, vocab - 1, vocab],
        device=device,
        dtype=torch.int32,
    )
    ends = starts + lengths
    out = torch.full((8, k), -777, device=device, dtype=torch.int32)
    flaggems_vllm.top_k_per_row_prefill(
        logits, starts, ends, out, 8, logits.stride(0), logits.stride(1), k
    )
    _assert_selected_values(logits, starts, ends, out, k)


@pytest.mark.top_k_per_row_prefill
@pytest.mark.skipif(device != "cuda", reason="CUDA-compatible graph API required")
@pytest.mark.parametrize("stride", [1, 2])
def test_special_values_graph_replay(stride):
    from .test_top_k_per_row_decode import _assert_selected_values, _special_logits

    k, vocab = 512, 8192
    logits = _special_logits(vocab, "nan", stride)
    starts = torch.zeros(8, device=device, dtype=torch.int32)
    ends = torch.full((8,), vocab, device=device, dtype=torch.int32)
    out = torch.full((8, k), -777, device=device, dtype=torch.int32)

    def run():
        flaggems_vllm.top_k_per_row_prefill(
            logits, starts, ends, out, 8, logits.stride(0), logits.stride(1), k
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for pattern in [
        "finite",
        "nan",
        "nan_payloads",
        "all_nan",
        "infinities",
        "signed_zero",
    ]:
        logits.copy_(_special_logits(vocab, pattern))
        starts.copy_(
            torch.tensor([0, 1, 3, 7, 0, 16, 1, 0], device=device, dtype=torch.int32)
        )
        ends.copy_(
            starts
            + torch.tensor(
                [0, 1, 511, 512, 513, vocab // 2, vocab - 1, vocab],
                device=device,
                dtype=torch.int32,
            )
        )
        out.fill_(-777)
        graph.replay()
        _assert_selected_values(logits, starts, ends, out, k)
