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

"""Decode top-K against independent references and optional native vLLM."""

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.top_k_per_row_decode import top_k_per_row_decode as _generic_impl
from tools.vllm_reference import load_vllm_custom_op

from . import conftest as cfg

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
_vllm_top_k_per_row_decode, _VLLM_UNAVAILABLE_REASON = load_vllm_custom_op(
    "top_k_per_row_decode"
)
HAS_VLLM = _vllm_top_k_per_row_decode is not None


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
    lengths = seq_lens.reshape(-1)
    for i in range(num_rows):
        batch_id = i // next_n
        batch_offset = i % next_n
        if lengths.numel() == num_rows:
            row_len = int(lengths[i])
        else:
            row_len = max(0, int(lengths[batch_id]) - next_n + batch_offset + 1)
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
@pytest.mark.parametrize("per_row", [False, True])
def test_decode_masks_selected_negative_infinity(column_stride, per_row):
    decode = flaggems_vllm.top_k_per_row_decode
    next_n, vocab_size, top_k = 2, 4096, 2048
    causal_lengths = (0, 0, 3, 4, 2051, 2051) if per_row else (-1, 0, 3, 4, 2050, 2051)
    num_rows = len(causal_lengths)
    logits = torch.empty((num_rows, vocab_size * column_stride), device=device)
    logits = logits[:, ::column_stride]
    logits.copy_(torch.arange(vocab_size, device=device, dtype=torch.float32))
    logits[2, :3] = -torch.inf
    logits[3, :4] = torch.tensor([torch.nan, -torch.inf, torch.inf, 2.0], device=device)
    logits[4:, :4] = -torch.inf
    if per_row:
        seq_lens = torch.tensor(causal_lengths, device=device, dtype=torch.int32).view(
            -1, next_n
        )
    else:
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
@pytest.mark.skipif(not HAS_VLLM, reason=_VLLM_UNAVAILABLE_REASON)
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


@pytest.mark.top_k_per_row_decode
@pytest.mark.parametrize("impl", [flaggems_vllm.top_k_per_row_decode, _generic_impl])
@pytest.mark.parametrize("length_dtype", [torch.int32])
@pytest.mark.parametrize("contract", ["request", "request_column", "row", "row_matrix"])
@pytest.mark.parametrize("layout", ["contiguous", "strided_lengths", "strided_logits"])
def test_decode_length_contract_graph(impl, length_dtype, contract, layout):
    """Repeated compressed ends are per-row bounds, not request-end lengths."""
    next_n, rows, width, k = 2, 8, 1536, 512
    request_ends = torch.tensor([1, 512, 513, 601], dtype=length_dtype)
    row_ends = torch.tensor([0, 1, 511, 512, 513, 513, 600, 601], dtype=length_dtype)
    values = request_ends if contract.startswith("request") else row_ends
    if contract == "row_matrix":
        values = values.view(-1, next_n)
    elif contract == "request_column":
        values = values.view(-1, 1)
    lengths = values.to(device)
    if layout == "strided_lengths":
        storage = torch.full(
            (lengths.numel() * 2 + 2,), -77, dtype=length_dtype, device=device
        )
        lengths = storage[1:-1:2].view(lengths.shape)
        lengths.copy_(values)
    else:
        storage = None
    logits = (
        torch.arange(width, dtype=torch.float32, device=device).expand(rows, -1).clone()
    )
    if layout == "strided_logits":
        backing = torch.full((rows, width * 2 + 8), -9999.0, device=device)
        backing[:, : width * 2 : 2].copy_(logits)
        logits = backing[:, : width * 2 : 2]
    output_storage = torch.full((rows + 2, k), -12345, dtype=torch.int32, device=device)
    output = output_storage[1:-1]
    args = (logits, next_n, lengths, output, rows, *logits.stride(), k)

    def check(descending=False):
        # Independent CPU oracle: these logits are strictly monotonic. No
        # ordering between selected indices is required by the public API.
        ends = lengths.cpu().reshape(-1).tolist()
        actual = output.cpu().tolist()
        for row, selected in enumerate(actual):
            end = (
                ends[row]
                if len(ends) == rows
                else max(0, ends[row // next_n] - next_n + row % next_n + 1)
            )
            expected = range(min(end, k)) if descending else range(max(0, end - k), end)
            assert sorted(i for i in selected if i >= 0) == list(expected)
            assert selected[min(end, k) :] == [-1] * max(0, k - end)
        assert bool((output_storage[0] == -12345).all())
        assert bool((output_storage[-1] == -12345).all())

    impl(*args)
    check()
    if not hasattr(torch, "cuda") or not torch.cuda.is_available():
        return  # Accelerator numerical coverage above; CUDA Graph is optional.
    # Warm the exact entry on a side stream before capture, including any
    # metadata copy. Replay must consume new lengths and overwrite old output.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        impl(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        impl(*args)
    for updated, descending in ((values.flip(0), True), (values, False)):
        lengths.copy_(updated)
        logits.neg_()
        old_logits = logits.clone()
        old_lengths = lengths.clone()
        old_storage = storage.clone() if storage is not None else None
        output.fill_(-12345)
        graph.replay()
        check(descending=descending)
        assert torch.equal(logits, old_logits)
        assert torch.equal(lengths, old_lengths)
        if storage is not None:
            assert torch.equal(storage, old_storage)


@pytest.mark.top_k_per_row_decode
@pytest.mark.parametrize("next_n", [1, 3])
@pytest.mark.parametrize("per_row", [False, True])
def test_decode_query_counts(next_n, per_row):
    rows, width, k = 4 * next_n, 4096, 64
    lengths = torch.tensor([1, 63, 65, 103], dtype=torch.int32, device=device)
    if per_row:
        lengths = lengths[:, None].expand(-1, next_n).clone()
    logits = torch.randn(rows, width, dtype=torch.float32, device=device)
    output = torch.full((rows, k), -12345, dtype=torch.int32, device=device)
    expected = torch.empty_like(output)
    args = (logits, next_n, lengths, output, rows, *logits.stride(), k)
    flaggems_vllm.top_k_per_row_decode(*args)
    _torch_topk_ref(logits, next_n, lengths, expected, rows, *logits.stride(), k)
    assert check_topk_values_match(logits, output, expected, k)


@pytest.mark.top_k_per_row_decode
@pytest.mark.parametrize(
    "shape,next_n", [((3,), 2), ((2, 2, 2), 2), ((8,), 0), ((8,), 3)]
)
def test_decode_invalid_lengths_before_write(shape, next_n):
    logits = torch.zeros((8, 1536), device=device)
    output = torch.full((8, 512), -12345, dtype=torch.int32, device=device)
    lengths = torch.zeros(shape, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="seq_lens|num_rows"):
        _generic_impl(logits, next_n, lengths, output, 8, *logits.stride(), 512)
    assert bool((output == -12345).all())


@pytest.mark.top_k_per_row_decode
@pytest.mark.parametrize("next_n", [1, 2])
def test_decode_empty_rows(next_n):
    logits = torch.empty((0, 1536), device=device)
    lengths = torch.empty((0, next_n), dtype=torch.int32, device=device)
    output = torch.empty((0, 512), dtype=torch.int32, device=device)
    assert (
        _generic_impl(logits, next_n, lengths, output, 0, *logits.stride(), 512) is None
    )


@pytest.mark.top_k_per_row_decode
@pytest.mark.parametrize(
    "rows,width", [(128, 1536), (8, 65536), (8, 262144), (96, 131072)]
)
def test_decode_per_row_batched_widths(rows, width):
    next_n, k = 2, 512
    logits = (
        torch.arange(width, dtype=torch.float32, device=device)
        .expand(rows, -1)
        .contiguous()
    )
    ends = [0, 271, 511, 512, 513, 601, 1024, width] * (rows // 8)
    lengths = torch.tensor(ends, dtype=torch.int32, device=device).view(-1, next_n)
    output = torch.full((rows, k), -12345, dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, lengths, output, rows, *logits.stride(), k
    )
    for end, selected in zip(ends, output.cpu().tolist()):
        assert sorted(i for i in selected if i >= 0) == list(
            range(max(0, end - k), end)
        )
        assert selected[min(end, k) :] == [-1] * max(0, k - end)


@pytest.mark.top_k_per_row_decode
def test_decode_split_strided_logits():
    """Split offsets are logical columns, including blocks shorter than K."""
    rows, width, k = 8, 262144, 512
    ends = [0, 1, 511, 512, 513, 513, 8192, width - 53]
    lengths = torch.tensor(ends, device=device, dtype=torch.int32).view(-1, 2)
    # Unique peaks force selection across block boundaries. The gaps do not
    # belong to any query and must not affect either the histogram or scores.
    scores = ((torch.arange(width) * 65537) % width).float()
    storage = torch.full((rows, width * 2), -torch.inf, device=device)
    logits = storage[:, ::2]
    logits.copy_(scores.expand(rows, -1))
    output = torch.empty((rows, k), dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_decode(
        logits, 2, lengths, output, rows, *logits.stride(), k
    )
    for end, selected in zip(ends, output.cpu().tolist()):
        count = min(k, end)
        expected = scores[:end].topk(count).indices.tolist()
        assert sorted(selected[:count]) == sorted(expected)
        assert selected[count:] == [-1] * (k - count)


@pytest.mark.top_k_per_row_decode
def test_decode_mixed_mtp_compressed_pools():
    """A padded step mixes single-token, verify and inactive requests."""
    next_n, width, k = 2, 1536, 512
    # Row lengths are already compressed. Two adjacent tokens may complete
    # the same number of pools, and a padded slot may have no valid prefix.
    tokens = [[2028, 2029], [1084, 0], [1347, 1348], [2400, 2401], [0, 0]]
    ends = torch.tensor(tokens, dtype=torch.int32) // 4
    rows = ends.numel()
    length_storage = torch.full((len(tokens), 5), -1, dtype=torch.int32, device=device)
    lengths = length_storage[:, 1::2]
    lengths.copy_(ends)
    scores = torch.arange(rows * width * 2, dtype=torch.float32, device=device)
    logits = scores.view(rows, -1)[:, ::2]
    output = torch.full((rows, k), -99, dtype=torch.int32, device=device)
    flaggems_vllm.top_k_per_row_decode(
        logits, next_n, lengths, output, rows, *logits.stride(), k
    )
    for end, selected in zip(ends.flatten().tolist(), output.cpu().tolist()):
        assert sorted(selected[: min(k, end)]) == list(range(max(0, end - k), end))
        assert selected[min(k, end) :] == [-1] * max(0, k - end)


@pytest.mark.top_k_per_row_decode
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX dispatch")
@pytest.mark.parametrize("per_row", [True, False])
def test_metax_sampled_decode_lengths(per_row):
    """Exercise the public entry at the C550 sampled-path threshold."""
    rows, width, k = 96, 131072, 512
    count = rows if per_row else rows // 2
    ends = [0, 511, 512, 513, 513, 4096, width - 1, width] * (count // 8)
    storage = torch.full((count, 2), -1, device=device, dtype=torch.int32)
    storage[:, 0] = torch.tensor(ends, dtype=torch.int32, device=device)
    lengths = storage[:, 0].view(rows // 2, -1)
    logits = torch.arange(width, device=device, dtype=torch.float32)
    logits = logits.expand(rows, -1).contiguous()
    output = torch.full((rows, k), -99, device=device, dtype=torch.int32)
    flaggems_vllm.top_k_per_row_decode(
        logits, 2, lengths, output, rows, *logits.stride(), k
    )
    if not per_row:
        ends = [n for end in ends for n in (max(0, end - 1), end)]
    for end, selected in zip(ends, output.cpu().tolist()):
        assert sorted(selected[: min(k, end)]) == list(range(max(0, end - k), end))
        assert selected[min(k, end) :] == [-1] * max(0, k - end)
