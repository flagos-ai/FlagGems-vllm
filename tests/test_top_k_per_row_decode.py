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

"""Accuracy tests for top_k_per_row_decode (DeepSeek V4 decode-phase top-K).

Tests the Triton radix-select kernel against vLLM's own kernel.
Uses value-based comparison (sorted selected values must match) to handle
non-deterministic tie-breaking between implementations.
"""

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.top_k_per_row_decode import top_k_per_row_decode as _generic_impl

from . import conftest as cfg
from .accuracy_utils import gems_assert_equal, to_reference

device = flaggems_vllm.device

pytestmark = pytest.mark.skipif(
    not flaggems_vllm.runtime.torch_device_fn.is_available(),
    reason="accelerator device required",
)


# --- Shape configuration with QUICK_MODE support ---
if cfg.QUICK_MODE:
    BATCH_SIZE_LIST = [1]
    VOCAB_SIZE_LIST = [262144]
    TOP_K_LIST = [512]
else:
    BATCH_SIZE_LIST = [1, 496]
    VOCAB_SIZE_LIST = [4096, 8192, 16384, 32768, 129280, 262144]
    TOP_K_LIST = [64, 128, 256, 512, 1024]

# --- vLLM's own kernel as reference (optional) ---
try:
    import vllm._custom_ops  # noqa: F401 — loads torch.ops._C

    # Import alone does not prove the op exists; check the symbol (hasattr, not
    # dir(): torch.ops._C resolves lazily).
    if not hasattr(torch.ops._C, "top_k_per_row_decode"):
        raise AttributeError("vLLM build exposes no top_k_per_row_decode")

    def _vllm_top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
    ):
        torch.ops._C.top_k_per_row_decode(
            logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
        )

    # Vendor builds can register the schema without an accelerator kernel.
    HAS_VLLM = torch._C._dispatch_has_computed_kernel_for_dispatch_key(
        "_C::top_k_per_row_decode",
        torch._C._dispatch_key_for_device(torch.device(device).type),
    )
except (ImportError, AttributeError, RuntimeError):
    # RuntimeError: vLLM raises it at import when two platform plugins are active.
    HAS_VLLM = False
    _vllm_top_k_per_row_decode = None


def check_topk_values_match(logits, indices_test, indices_ref, top_k):
    num_rows = logits.shape[0]
    for i in range(num_rows):
        abs_test = indices_test[i].long()
        abs_ref = indices_ref[i].long()

        valid_test = abs_test[abs_test >= 0]
        valid_ref = abs_ref[abs_ref >= 0]

        vals_test = logits[i].gather(0, valid_test)
        vals_ref = logits[i].gather(0, valid_ref)

        vals_test_sorted, _ = vals_test.sort(descending=True)
        vals_ref_sorted, _ = vals_ref.sort(descending=True)

        if not torch.allclose(vals_test_sorted, vals_ref_sorted, atol=1e-6, rtol=1e-6):
            return False
    return True


def _make_inputs(batch_size, vocab_size, top_k, seq_len=None):
    """Generate test inputs matching DeepSeek V4 decode config."""
    if seq_len is None:
        seq_len = vocab_size
    next_n = 1
    num_rows = batch_size * next_n
    logits = torch.randn(num_rows, vocab_size, dtype=torch.float32, device=device)
    seq_lens = torch.full((num_rows,), seq_len, dtype=torch.int32, device=device)
    indices = torch.zeros(num_rows, top_k, dtype=torch.int32, device=device)
    stride0 = logits.stride(0)
    stride1 = logits.stride(1)
    return logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k


def _torch_topk_ref(
    logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
):
    """Pure-PyTorch fallback reference using torch.topk."""
    for i in range(num_rows):
        batch_id = i // next_n
        batch_offset = i % next_n
        seq_len = seq_lens[batch_id]
        row_len = seq_len - next_n + batch_offset + 1
        row_slice = logits[i, :row_len]
        k = min(top_k, row_len)
        _, topk_idx = torch.topk(row_slice, k, largest=True, sorted=False)
        indices[i, :k] = topk_idx.to(torch.int32)
        if k < top_k:
            indices[i, k:] = -1


@pytest.mark.top_k_per_row_decode
@pytest.mark.parametrize(
    "batch_size, vocab_size, top_k",
    [(b, v, k) for b, v, k in zip(BATCH_SIZE_LIST, VOCAB_SIZE_LIST, TOP_K_LIST)],
    ids=[
        f"B{b}_V{v}_K{k}"
        for b, v, k in zip(BATCH_SIZE_LIST, VOCAB_SIZE_LIST, TOP_K_LIST)
    ],
)
def test_top_k_per_row_decode(batch_size, vocab_size, top_k):
    """Test top-k correctness: selected values must match reference."""
    torch.manual_seed(42)
    ref_fn = _torch_topk_ref

    logits, next_n, seq_lens, indices, num_rows, s0, s1, k = _make_inputs(
        batch_size, vocab_size, top_k
    )
    logits_ref = logits.clone()
    indices_ref = torch.zeros_like(indices)

    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, s0, s1, k
    )
    ref_fn(logits_ref, next_n, seq_lens, indices_ref, num_rows, s0, s1, k)

    assert check_topk_values_match(logits, indices, indices_ref, top_k)


@pytest.mark.top_k_per_row_decode
@pytest.mark.parametrize(
    "vocab_size, top_k, seq_len",
    [
        (129280, 1024, 100000),
        (32768, 256, 16384),
        (8192, 64, 4096),
    ],
    ids=["V129280_K1024_S100000", "V32768_K256_S16384", "V8192_K64_S4096"],
)
def test_top_k_per_row_decode_partial_seqlen(vocab_size, top_k, seq_len):
    """Test with seq_len < vocab_size (partial valid range)."""
    torch.manual_seed(123)
    batch_size = 1
    ref_fn = _torch_topk_ref

    logits, next_n, seq_lens, indices, num_rows, s0, s1, k = _make_inputs(
        batch_size, vocab_size, top_k, seq_len=seq_len
    )
    logits_ref = logits.clone()
    indices_ref = torch.zeros_like(indices)

    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, s0, s1, k
    )
    ref_fn(logits_ref, next_n, seq_lens, indices_ref, num_rows, s0, s1, k)

    assert check_topk_values_match(logits, indices, indices_ref, top_k)


@pytest.mark.top_k_per_row_decode
def test_topk_greater_than_row_len():
    torch.manual_seed(456)
    batch_size = 1
    vocab_size = 262144
    top_k = 512
    seq_len = 496
    ref_fn = _torch_topk_ref

    logits, next_n, seq_lens, indices, num_rows, s0, s1, k = _make_inputs(
        batch_size, vocab_size, top_k, seq_len=seq_len
    )
    logits_ref = logits.clone()
    indices_ref = torch.zeros_like(indices)

    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, s0, s1, k
    )
    ref_fn(logits_ref, next_n, seq_lens, indices_ref, num_rows, s0, s1, k)

    assert check_topk_values_match(logits, indices, indices_ref, top_k)


_SKIP_NEGATIVE_INFINITY_MASK_TESTS = pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("enflame", "metax"),
    reason="requires Enflame or MetaX",
)


@pytest.mark.top_k_per_row_decode
@_SKIP_NEGATIVE_INFINITY_MASK_TESTS
@pytest.mark.parametrize("column_stride", [1, 2])
def test_decode_masks_selected_negative_infinity(column_stride):
    decode = flaggems_vllm.top_k_per_row_decode
    next_n, vocab_size, top_k = 2, 4096, 2048
    causal_lengths = (-1, 0, 3, 4, 2050, 2051)
    num_rows = len(causal_lengths)
    logits = torch.empty((num_rows, vocab_size * column_stride), device=device)
    logits = logits[:, ::column_stride]
    logits.copy_(torch.arange(vocab_size, device=device, dtype=torch.float32))
    logits[2, :3] = -torch.inf
    logits[3, :4] = torch.tensor([torch.nan, -torch.inf, torch.inf, 2.0], device=device)
    logits[4:, :4] = -torch.inf
    seq_lens = torch.tensor([0, 4, 2051], device=device, dtype=torch.int32)
    indices = torch.full((num_rows, top_k), -7, device=device, dtype=torch.int32)
    args = (logits, next_n, seq_lens, indices, num_rows, *logits.stride(), top_k)

    decode(*args)
    # The vLLM-compatible default still returns positions even for -inf.
    assert indices[3, :4].tolist() == [0, 1, 2, 3]
    indices.fill_(-7)
    decode(*args, mask_negative_infinity=True)
    assert indices[3, :4].tolist() == [0, -1, 2, 3]

    reference_logits = logits.cpu()
    expected = torch.full_like(indices, -1, device="cpu")
    for row, length in enumerate(causal_lengths):
        valid_logits = reference_logits[row, : max(0, length)]
        values, selected = valid_logits.topk(min(top_k, valid_logits.numel()))
        expected[row, : values.numel()] = selected.masked_fill(values == -torch.inf, -1)
    torch.testing.assert_close(indices.cpu().sort().values, expected.sort().values)


@pytest.mark.top_k_per_row_decode
@_SKIP_NEGATIVE_INFINITY_MASK_TESTS
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_decode_negative_infinity_mask_graph_replay():
    decode = flaggems_vllm.top_k_per_row_decode
    logits = torch.tensor([[-torch.inf, 1.0, torch.inf, 2.0]], device=device)
    seq_lens = torch.tensor([4], device=device, dtype=torch.int32)
    indices = torch.empty((1, 4), device=device, dtype=torch.int32)
    args = (logits, 1, seq_lens, indices, 1, *logits.stride(), 4)
    decode(*args, mask_negative_infinity=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(*args, mask_negative_infinity=True)

    for length, values, expected in (
        (4, [-torch.inf, 1.0, torch.inf, 2.0], [-1, 1, 2, 3]),
        (3, [1.0, -torch.inf, torch.inf, 2.0], [0, -1, 2, -1]),
        (0, [1.0, 2.0, 3.0, 4.0], [-1, -1, -1, -1]),
    ):
        logits.copy_(torch.tensor([values], device=device))
        seq_lens.fill_(length)
        indices.fill_(-7)
        graph.replay()
        assert indices[0].tolist() == expected


@pytest.mark.top_k_per_row_decode
def test_logits_diff_in_8LSBits():
    num_rows = 1
    next_n = 1
    vocab_size = 262144
    top_k = 512
    seq_len = vocab_size
    ref_fn = _torch_topk_ref

    random_8bit = torch.randint(
        0,
        2**8,
        (num_rows, vocab_size),
        dtype=torch.int32,
        device=device,
    )
    logits_bits = 0x3F900000 | (random_8bit & 0xFF)
    logits = logits_bits.view(torch.float32)
    seq_lens = torch.full((num_rows,), seq_len, dtype=torch.int32, device=device)
    indices = torch.zeros(num_rows, top_k, dtype=torch.int32, device=device)
    s0 = logits.stride(0)
    s1 = logits.stride(1)

    logits_ref = logits.clone()
    indices_ref = torch.zeros_like(indices)

    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, s0, s1, top_k
    )
    ref_fn(logits_ref, next_n, seq_lens, indices_ref, num_rows, s0, s1, top_k)

    assert check_topk_values_match(logits, indices, indices_ref, top_k)


@pytest.mark.top_k_per_row_decode
def test_logits_in_a_narrow_band():
    """A row inside a band narrower than the 11-bit key's own resolution.

    The radix algorithm's STEP-0 key is sign + 5 exponent bits + the top 5
    mantissa bits, so within one binade it resolves magnitude/32 -- 0.25 here.
    A row drawn from [10.0, 10.2) therefore maps to a SINGLE bin, and an
    implementation whose only guard is "an overflow can drop nothing but what
    shares the k-th element's key" drops the answer, because every element
    shares it.

    test_logits_diff_in_8LSBits builds the same collapse, but at magnitude
    1.125, where one ULP is 1.2e-7 and the resulting error lands just inside
    allclose(atol=1e-6, rtol=1e-6) -- it passes by about 10%. Here the values
    are far enough apart for the comparison to see it.
    """
    torch.manual_seed(42)
    num_rows = 1
    next_n = 1
    vocab_size = 262144
    top_k = 512

    logits = 10.0 + 0.2 * torch.rand(
        num_rows, vocab_size, dtype=torch.float32, device=device
    )
    seq_lens = torch.full((num_rows,), vocab_size, dtype=torch.int32, device=device)
    indices = torch.zeros(num_rows, top_k, dtype=torch.int32, device=device)
    s0, s1 = logits.stride(0), logits.stride(1)

    logits_ref = logits.clone()
    indices_ref = torch.zeros_like(indices)

    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, s0, s1, top_k
    )
    _torch_topk_ref(logits_ref, next_n, seq_lens, indices_ref, num_rows, s0, s1, top_k)

    assert check_topk_values_match(logits, indices, indices_ref, top_k)


@pytest.mark.top_k_per_row_decode
@pytest.mark.skipif(not HAS_VLLM, reason="vLLM kernel unavailable on this device")
@pytest.mark.parametrize(
    "vocab_size, top_k", [(129280, 1024), (32768, 512), (4096, 64)]
)
def test_top_k_per_row_decode_vs_vllm(vocab_size, top_k):
    """Compare against vLLM's own kernel.

    Kept separate from the accuracy tests on purpose: those pin their oracle to
    the torch reference, so that a full-suite run and a single-file run cannot
    silently disagree about what "correct" means depending on whether vLLM
    happened to be importable.
    """
    torch.manual_seed(2024)
    logits, next_n, seq_lens, indices, num_rows, s0, s1, k = _make_inputs(
        1, vocab_size, top_k
    )
    logits_ref = logits.clone()
    indices_ref = torch.zeros_like(indices)

    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, s0, s1, k
    )
    _vllm_top_k_per_row_decode(
        logits_ref, next_n, seq_lens, indices_ref, num_rows, s0, s1, k
    )

    assert check_topk_values_match(logits, indices, indices_ref, k)


_OVERRIDE_ACTIVE = flaggems_vllm.top_k_per_row_decode is not _generic_impl


@pytest.mark.top_k_per_row_decode
@pytest.mark.skipif(
    not _OVERRIDE_ACTIVE,
    reason="No backend override registered; the generic kernel is in use",
)
@pytest.mark.parametrize(
    "batch_size, vocab_size, top_k",
    [(b, v, k) for b, v, k in zip(BATCH_SIZE_LIST, VOCAB_SIZE_LIST, TOP_K_LIST)],
)
def test_backend_override_matches_reference(batch_size, vocab_size, top_k):
    """Validate the vendor override itself. PASSES only when one is registered."""
    torch.manual_seed(4242)
    logits, next_n, seq_lens, indices, num_rows, s0, s1, k = _make_inputs(
        batch_size, vocab_size, top_k
    )
    logits_ref = logits.clone()
    indices_ref = torch.zeros_like(indices)

    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, s0, s1, k
    )
    _torch_topk_ref(logits_ref, next_n, seq_lens, indices_ref, num_rows, s0, s1, k)

    assert check_topk_values_match(logits, indices, indices_ref, k)


# Exercise both the small final-rank bucket and full radix refinement. The
# output starts poisoned so missing writes cannot be hidden by zero allocation.
_SPECIAL_CASES = [
    "finite",
    "nan",
    "nan_payloads",
    "all_nan",
    "infinities",
    "signed_zero",
]


def _special_logits(vocab, pattern, stride=1):
    torch.manual_seed(2026)
    storage = torch.randn(8, vocab * stride, device=device, dtype=torch.float32)
    logits = storage[:, ::stride]
    if pattern == "nan":
        logits[:, ::9] = float("nan")
        logits[:, 1::9] = float("inf")
        logits[:, 2::9] = -float("inf")
    elif pattern == "nan_payloads":
        # Positive/negative, signaling/quiet and distinct payloads must all
        # have the same NaN-first ordering as torch.topk.
        bits = torch.tensor(
            [0x7F800001, 0x7FC00001, -0x7FFFFF, -0x3FFFFF],
            dtype=torch.int32,
            device=device,
        ).view(torch.float32)
        for i in range(4):
            logits[:, i::9] = bits[i]
    elif pattern == "all_nan":
        logits.fill_(float("nan"))
    elif pattern == "infinities":
        logits[:, ::3] = float("inf")
        logits[:, 1::3] = -float("inf")
    elif pattern == "signed_zero":
        logits.fill_(-0.0)
        logits[:, 1::2] = 0.0
    return logits


def _assert_selected_values(logits, starts, ends, out, k):
    # Check cardinality and uniqueness BEFORE gather: invalid indices or
    # unwritten output slots are correctness failures, not acceptable ties.
    reference = to_reference(logits)
    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
        count = min(k, end - start)
        ids = out[row].long()
        valid = ids[ids >= 0]
        assert valid.numel() == count
        assert bool((valid < end - start).all())
        assert valid.unique().numel() == count
        assert bool((ids[ids < 0] == -1).all())
        actual = logits[row, start + valid].sort().values
        expected = reference[row, start:end].topk(count).values.sort().values
        gems_assert_equal(actual, expected, equal_nan=True)


@pytest.mark.top_k_per_row_decode
@pytest.mark.parametrize(
    "vocab", [2048, 8192] if cfg.QUICK_MODE else [2048, 8192, 17600, 65536]
)
@pytest.mark.parametrize("pattern", _SPECIAL_CASES)
@pytest.mark.parametrize("stride", [1, 2])
def test_special_value_boundaries(vocab, pattern, stride):
    k = 512
    logits = _special_logits(vocab, pattern, stride)
    lengths = torch.tensor(
        [0, 1, 511, 512, 513, vocab // 2, vocab - 1, vocab],
        device=device,
        dtype=torch.int32,
    )
    out = torch.full((8, k), -777, device=device, dtype=torch.int32)
    flaggems_vllm.top_k_per_row_decode(
        logits, 1, lengths, out, 8, logits.stride(0), logits.stride(1), k
    )
    _assert_selected_values(logits, torch.zeros_like(lengths), lengths, out, k)


@pytest.mark.top_k_per_row_decode
@pytest.mark.skipif(device != "cuda", reason="CUDA-compatible graph API required")
@pytest.mark.parametrize("stride", [1, 2])
def test_special_values_graph_replay(stride):
    k, vocab = 512, 8192
    logits = _special_logits(vocab, "nan", stride)
    lengths = torch.full((8,), vocab, device=device, dtype=torch.int32)
    out = torch.full((8, k), -777, device=device, dtype=torch.int32)

    def run():
        flaggems_vllm.top_k_per_row_decode(
            logits, 1, lengths, out, 8, logits.stride(0), logits.stride(1), k
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for pattern in _SPECIAL_CASES:
        logits.copy_(_special_logits(vocab, pattern))
        lengths.copy_(
            torch.tensor(
                [0, 1, 511, 512, 513, vocab // 2, vocab - 1, vocab],
                device=device,
                dtype=torch.int32,
            )
        )
        out.fill_(-777)
        graph.replay()
        _assert_selected_values(logits, torch.zeros_like(lengths), lengths, out, k)
