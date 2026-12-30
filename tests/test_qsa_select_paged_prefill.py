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

"""Correctness tests and shared inference fixtures for QSA paged prefill."""

import math
import warnings
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flaggems_vllm

from . import conftest as cfg

op = flaggems_vllm.qsa_select_paged_prefill

BF16_RTOL = 2e-4
BF16_ATOL = 2e-3
FP8_RTOL = 1e-3
FP8_ATOL_PER_SQRT_DIM = 1e-3


def make_inputs(
    query_lengths,
    compressed_lengths,
    *,
    k=512,
    ratio=4,
    page_size=16,
    query_base=0,
    visible=None,
    padded=False,
    device=None,
    seed=20261013,
    dtype=torch.bfloat16,
    head_dim=128,
    num_heads=4,
    physical_pages=None,
    table_columns=None,
):
    """Build request-major packed queries and shuffled physical pages."""
    device = cfg.device if device is None else device
    torch.manual_seed(seed)
    rows = sum(query_lengths)
    pages_per_req = [
        (length + page_size - 1) // page_size for length in compressed_lengths
    ]
    width = max(pages_per_req) if table_columns is None else table_columns
    num_pages = sum(pages_per_req) if physical_pages is None else physical_pages
    if width < max(pages_per_req) or num_pages < sum(pages_per_req):
        raise ValueError("Cache/table capacity cannot truncate prefill inputs")
    q = torch.randn(
        (rows, num_heads, head_dim), dtype=torch.bfloat16, device=device
    ).to(dtype)
    cache = torch.randn(
        (num_pages, page_size, 1, head_dim), dtype=torch.bfloat16, device=device
    ).to(dtype)
    page_order = torch.randperm(num_pages, device=device).to(torch.int32)
    table = torch.full(
        (len(query_lengths), width), -1, dtype=torch.int32, device=device
    )
    cursor = 0
    for request, count in enumerate(pages_per_req):
        table[request, :count] = page_order[cursor : cursor + count]
        cursor += count
    offsets = [query_base]
    default_visible = []
    for length, context in zip(query_lengths, compressed_lengths):
        offsets.append(offsets[-1] + length)
        # Simulate the last `length` logical tokens of a causal prefill request.
        default_visible.extend(
            max(0, min(context, (context * ratio - length + row + 1) // ratio))
            for row in range(length)
        )
    starts = torch.tensor(offsets, dtype=torch.int32, device=device)
    visible = torch.tensor(
        default_visible if visible is None else visible,
        dtype=torch.int32,
        device=device,
    )
    if padded:
        q_storage = torch.empty(
            (rows, num_heads + 1, head_dim), dtype=q.dtype, device=device
        )
        q_storage[:, :num_heads].copy_(q)
        q = q_storage[:, :num_heads]
        cache_storage = torch.empty(
            (num_pages, page_size + 1, 1, head_dim), dtype=cache.dtype, device=device
        )
        cache_storage[:, :page_size].copy_(cache)
        cache = cache_storage[:, :page_size]
        table_storage = torch.full(
            (len(query_lengths), width * 2), -1, dtype=table.dtype, device=device
        )
        table_storage[:, ::2].copy_(table)
        table = table_storage[:, ::2]
    output = torch.full((rows, k), -17, dtype=torch.int32, device=device)
    return (
        q,
        cache,
        table,
        starts,
        visible,
        k * ratio,
        ratio,
        max(query_lengths),
        output,
        max(compressed_lengths) * ratio,
    )


def make_upstream_prefill_inputs(*, seq_len_slack=0, device=None, dtype=torch.bfloat16):
    """Exact BF16/FP8 inputs from upstream test_qsa_prefill_selection_correctness.

    Source: vLLM tests/models/qwen4_exp/test_qsa_reference.py.
    The oversized page table and page size 24 exercise clipped logits widths
    that need not coincide with the physical page geometry.
    """
    device = cfg.device if device is None else device
    torch.manual_seed(2)
    query_lengths = [3, 33]
    q = torch.randn((36, 4, 128), device=device, dtype=torch.bfloat16).to(dtype)
    cache = torch.randn((128, 24, 1, 128), device=device, dtype=torch.bfloat16).to(
        dtype
    )
    table = torch.randperm(128, device=device, dtype=torch.int32).reshape(2, 64)
    starts = torch.tensor([0, 3, 36], device=device, dtype=torch.int32)
    sequence_lengths = torch.tensor([5120, 4224], device=device, dtype=torch.int32)
    token_to_req = torch.repeat_interleave(
        torch.arange(2, device=device, dtype=torch.int32),
        torch.tensor(query_lengths, device=device),
    )
    positions = torch.cat(
        [
            torch.arange(length - queries, length, device=device, dtype=torch.int32)
            for queries, length in zip(query_lengths, [5120, 4224])
        ]
    )
    visible = torch.minimum(
        (positions + 1) // 4,
        sequence_lengths.index_select(0, token_to_req.long()) // 4,
    )
    return (
        q,
        cache,
        table,
        starts,
        visible,
        2048,
        4,
        33,
        torch.full((36, 512), -17, device=device, dtype=torch.int32),
        5120 + seq_len_slack,
    )


def make_upstream_split_prefill_inputs(decode_query_len, *, device=None):
    """Prefill slice from upstream test_qsa_split_selection_correctness.

    Preserve the preceding decode rows so query_start_loc has its original
    nonzero base. Decode and compressed-index expansion are separate APIs.
    """
    device = cfg.device if device is None else device
    torch.manual_seed(13)
    query_lengths = [decode_query_len, decode_query_len, 33]
    rows = sum(query_lengths)
    q = torch.randn((rows, 4, 128), device=device, dtype=torch.bfloat16)
    cache = torch.randn((120, 16, 1, 128), device=device, dtype=torch.bfloat16)
    table = torch.arange(120, device=device, dtype=torch.int32).view(3, 40)
    starts = torch.tensor(
        [0, decode_query_len, 2 * decode_query_len, rows],
        device=device,
        dtype=torch.int32,
    )
    positions = torch.cat(
        [torch.arange(2560 - queries, 2560, device=device) for queries in query_lengths]
    )
    visible = ((positions + 1) // 4).to(torch.int32)
    prefill = slice(2 * decode_query_len, rows)
    return (
        q[prefill],
        cache,
        table[2:],
        starts[2:],
        visible[prefill],
        2048,
        4,
        33,
        torch.full((33, 512), -17, device=device, dtype=torch.int32),
        2560,
    )


def make_upstream_no_complete_blocks_inputs(*, device=None):
    """Exact selection inputs from the upstream D=8 zero-visible fixture."""
    device = cfg.device if device is None else device
    return (
        torch.zeros((2, 4, 8), device=device, dtype=torch.bfloat16),
        torch.zeros((1, 16, 1, 8), device=device, dtype=torch.bfloat16),
        torch.zeros((1, 1), device=device, dtype=torch.int32),
        torch.tensor([0, 2], device=device, dtype=torch.int32),
        torch.zeros((2,), device=device, dtype=torch.int32),
        2048,
        4,
        2,
        torch.empty((2, 512), device=device, dtype=torch.int32),
        64,
    )


def torch_logits(q, cache, table, starts, visible, width=None):
    """Independent FP32 reference, with inactive columns set to -inf."""
    width = table.shape[1] * cache.shape[1] if width is None else width
    logits = torch.full((q.shape[0], width), -torch.inf, device=q.device)
    offsets = (starts - starts[0]).cpu().tolist()
    lengths = visible.cpu().tolist()
    for request in range(table.shape[0]):
        begin, end = offsets[request : request + 2]
        if begin == end:
            continue
        count = max(lengths[begin:end], default=0)
        if count == 0:
            continue
        columns = torch.arange(count, device=q.device)
        pages = table[request, columns // cache.shape[1]].long()
        keys = cache[pages, columns % cache.shape[1], 0].float()
        scores = torch.einsum("rhd,cd->rhc", q[begin:end].float(), keys)
        scores = scores.clamp_min(0).sum(1)
        mask = columns[None, :] < visible[begin:end, None]
        logits[begin:end, :count] = torch.where(mask, scores, -torch.inf)
    return logits


def torch_select(
    q,
    cache,
    table,
    starts,
    visible,
    token_topk,
    ratio,
    max_query_len,
    output,
    max_seq_len,
):
    """Select compressed groups with Torch FP32 scores and unsorted TopK.

    Request-local row chunks bound the temporary score tensors. This reference
    includes host metadata reads and is separate from native vLLM timings.
    """
    del max_query_len
    k = token_topk // ratio
    width = min(table.shape[1] * cache.shape[1], (max_seq_len + ratio - 1) // ratio)
    output.fill_(-1)
    offsets = (starts - starts[0]).cpu().tolist()
    for request, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        for first in range(begin, end, 256):
            last = min(first + 256, end)
            local_starts = torch.tensor(
                [0, last - first], dtype=starts.dtype, device=starts.device
            )
            scores = torch_logits(
                q[first:last],
                cache,
                table[request : request + 1],
                local_starts,
                visible[first:last],
                width,
            )
            selected = torch.topk(scores, min(k, width), dim=1, sorted=False).indices
            selected = torch.where(selected < visible[first:last, None], selected, -1)
            output[first:last, : selected.shape[1]].copy_(selected.to(torch.int32))


def _torch_select_from_scores(scores, visible, output):
    """Fill ``output`` from already computed reference logits."""
    rows, width = scores.shape
    select_k = min(output.shape[1], width)
    output.fill_(-1)
    if select_k == 0:
        return
    for first in range(0, rows, 256):
        last = min(first + 256, rows)
        selected = torch.topk(scores[first:last], select_k, dim=1, sorted=False).indices
        selected = torch.where(selected < visible[first:last, None], selected, -1)
        output[first:last, :select_k].copy_(selected.to(torch.int32))


def upstream_torch_logits(q, cache, table, starts, visible):
    """Upstream fixture's exact FP32 einsum/reduction, before sqrt(D) scaling.

    Only use with the upstream fixtures whose entire page tables are valid.
    Other fixtures may contain sentinel page IDs and use ``torch_logits``.
    """
    lengths = starts[1:] - starts[:-1]
    token_to_req = torch.repeat_interleave(
        torch.arange(table.shape[0], device=q.device, dtype=torch.int32), lengths
    )
    pages = table.index_select(0, token_to_req.long()).long()
    keys = cache[pages, :, 0, :].flatten(1, 2)
    scores = torch.einsum("rhd,rnd->rnh", q.float(), keys.float())
    logits = torch.relu(scores).sum(dim=-1)
    columns = torch.arange(keys.shape[1], device=q.device).unsqueeze(0)
    return logits.masked_fill(columns >= visible.unsqueeze(1), -torch.inf)


def _assert_selection_outputs(logits, visible, outputs, *, rtol, atol):
    """Check count, range, uniqueness, padding and selected score multisets."""
    rows = logits.shape[0]
    if rows == 0:
        return
    outputs = tuple(outputs)
    k = outputs[0].shape[1]
    width = logits.shape[1]
    device = logits.device
    k_eff = min(k, width)
    lengths = visible.to(device=device).long()
    columns = torch.arange(width, device=device).unsqueeze(0)
    chunk_rows = 256
    neg_inf = float("-inf")
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        scores = logits[start:end]
        row_lengths = lengths[start:end]
        counts = torch.minimum(row_lengths, torch.full_like(row_lengths, k))
        selected_chunks = [output[start:end] for output in outputs]
        valid_chunks = []
        for selected in selected_chunks:
            valid = selected >= 0
            valid_chunks.append(valid)
            assert bool((selected >= -1).all()), (start, selected)
            assert torch.equal(valid.sum(dim=1), counts), (
                start,
                row_lengths,
                selected,
            )
            assert torch.equal((selected == -1).sum(dim=1), k - counts), (
                start,
                row_lengths,
                selected,
            )
            assert bool(((~valid) | (selected < row_lengths[:, None])).all()), (
                start,
                row_lengths,
                selected,
            )
            sorted_selected = selected.sort(dim=1).values
            duplicate = (sorted_selected[:, 1:] == sorted_selected[:, :-1]) & (
                sorted_selected[:, 1:] >= 0
            )
            assert not bool(duplicate.any()), (start, row_lengths, selected)
        if k_eff == 0:
            continue
        masked_scores = torch.where(
            columns < row_lengths[:, None],
            scores,
            torch.full_like(scores, neg_inf),
        )
        expected_values = torch.topk(masked_scores, k_eff, dim=1).values
        expected_values = expected_values.sort(dim=1).values
        if k_eff < k:
            expected_values = (
                torch.cat(
                    [
                        expected_values.new_full(
                            (end - start, k - k_eff),
                            neg_inf,
                        ),
                        expected_values,
                    ],
                    dim=1,
                )
                .sort(dim=1)
                .values
            )
        selected_values = []
        for selected, valid in zip(selected_chunks, valid_chunks):
            values = scores.gather(1, selected.clamp_min(0).long())
            values = (
                torch.where(
                    valid,
                    values,
                    torch.full_like(values, neg_inf),
                )
                .sort(dim=1)
                .values
            )
            selected_values.append(values)
        if len(selected_values) == 1:
            comparison_values = selected_values[0]
        else:
            comparison_values = torch.cat(selected_values, dim=0)
            expected_values = expected_values.repeat(len(selected_values), 1)
        torch.testing.assert_close(
            comparison_values, expected_values, rtol=rtol, atol=atol
        )


def assert_selection(logits, visible, output, *, rtol=2e-4, atol=2e-3):
    """Check count, range, uniqueness, padding and the selected score multiset."""
    _assert_selection_outputs(logits, visible, (output,), rtol=rtol, atol=atol)


def _selected_score_multiset(scores, selected):
    values = scores.gather(1, selected.clamp_min(0).long())
    valid = selected >= 0
    values = torch.where(valid, values, torch.full_like(values, float("-inf")))
    return values.sort(dim=1).values


def assert_upstream_selection(logits, visible, output, *, dtype, head_dim=128):
    """Match upstream BF16 index equality and SM90 FP8 value tolerances.

    The upstream Torch reference divides scores by sqrt(D); production scores
    are unscaled. Scaling here reproduces its FP8 absolute tolerance and BF16
    reference Top-K without changing the production scoring contract.
    """
    fp8 = dtype == torch.float8_e4m3fn
    scale = head_dim**-0.5
    assert_selection(
        logits,
        visible,
        output,
        rtol=1e-3 if fp8 else 2e-4,
        atol=1e-3 / scale if fp8 else 2e-3,
    )
    if fp8:
        # The FP8 value comparison above is the same multiset check as the
        # per-row loop below, just in unscaled coordinates.
        return
    for row, length in enumerate(visible.cpu().tolist()):
        count = min(length, output.shape[1])
        scores = logits[row, :length] / head_dim**0.5
        if fp8:
            if count:
                selected = output[row][output[row] >= 0].long()
                torch.testing.assert_close(
                    scores[selected].sort().values,
                    scores.topk(count).values.sort().values,
                    rtol=1e-3,
                    atol=1e-3,
                )
        else:
            expected = torch.full_like(output[row], -1)
            if count:
                expected[:count] = scores.topk(count).indices.to(torch.int32)
            torch.testing.assert_close(
                output[row].sort().values, expected.sort().values, rtol=0, atol=0
            )


def assert_native_selection(logits, visible, actual, native, *, dtype, head_dim):
    """Compare selected scores, counts and padding against native vLLM.

    Upstream BF16 fixtures separately check exact index sets.
    Synthetic ties may choose different equivalent indices; compare their
    selected score multisets directly, including valid counts and -1 padding.
    """
    rows = logits.shape[0]
    if rows == 0:
        return
    fp8 = dtype == torch.float8_e4m3fn
    lengths = visible.to(device=logits.device).long()
    k = actual.shape[1]
    chunk_rows = 256
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        row_lengths = lengths[start:end]
        counts = torch.minimum(row_lengths, torch.full_like(row_lengths, k))
        a = actual[start:end]
        b = native[start:end]
        assert bool((a >= -1).all()), (start, a)
        assert bool((b >= -1).all()), (start, b)
        for selected in (a, b):
            valid = selected >= 0
            assert torch.equal(valid.sum(dim=1), counts), (start, selected)
            assert torch.equal((selected == -1).sum(dim=1), k - counts), (
                start,
                selected,
            )
            assert bool(((~valid) | (selected < row_lengths[:, None])).all()), (
                start,
                row_lengths,
                selected,
            )
        if k == 0:
            continue
        scores = logits[start:end]
        if fp8:
            scores = scores / head_dim**0.5
        torch.testing.assert_close(
            _selected_score_multiset(scores, a),
            _selected_score_multiset(scores, b),
            rtol=1e-3 if fp8 else 2e-4,
            atol=1e-3 if fp8 else 2e-3,
        )


def _hygon_qsa_select_paged_prefill(
    q,
    k_cache,
    page_table,
    query_start_loc,
    visible_blocks,
    token_topk,
    compress_ratio,
    max_query_len,
    block_indices,
    max_seq_len,
):
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_mqa_paged
    from vllm.platforms import current_platform

    current_platform.import_kernels()
    rows = q.shape[0]
    num_requests = query_start_loc.numel() - 1
    query_lens = torch.diff(query_start_loc).to(torch.int32)
    token_to_req = torch.repeat_interleave(
        torch.arange(num_requests, device=q.device, dtype=torch.int32),
        query_lens,
    )
    query_positions = visible_blocks * compress_ratio - 1
    sequence_lengths = torch.zeros(
        num_requests, device=q.device, dtype=torch.int32
    ).scatter_reduce(0, token_to_req.long(), visible_blocks, reduce="amax")
    sequence_lengths = sequence_lengths * compress_ratio
    logits, actual_visible = qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        compress_ratio,
    )
    torch.ops._C.top_k_per_row_decode(
        logits,
        1,
        actual_visible,
        block_indices,
        rows,
        logits.stride(0),
        logits.stride(1),
        token_topk // compress_ratio,
    )


def vllm_reference():
    """Import vLLM's own QSA operator when it is available."""
    if flaggems_vllm.vendor_name == "hygon":
        from types import SimpleNamespace

        return SimpleNamespace(qsa_select_paged_prefill=_hygon_qsa_select_paged_prefill)
    module = (
        "vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer_fallback"
        if flaggems_vllm.vendor_name == "metax"
        else "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"
    )
    import vllm._custom_ops  # noqa: F401 - registers torch.ops._C

    return pytest.importorskip(
        module,
        reason="vLLM QSA is required for the native cross-check",
    )


class QsaPrefillCase:
    """Build one packed prefill launch and its independent Torch reference."""

    def __init__(
        self,
        *,
        query_lengths=(7, 0, 13),
        compressed_lengths=(1536, 17, 2048),
        dtype=torch.bfloat16,
        device=None,
        metadata_dtype=torch.int32,
        fixture="packed",
        seq_len_slack=0,
        decode_query_len=1,
        zero_scores=False,
        operands=None,
        **settings,
    ):
        self.fixture = fixture
        self._reference_scores = None
        self.device = cfg.device if device is None else device
        if operands is None:
            if fixture == "upstream_prefill":
                operands = make_upstream_prefill_inputs(
                    seq_len_slack=seq_len_slack, dtype=dtype, device=self.device
                )
            elif fixture == "upstream_split":
                operands = make_upstream_split_prefill_inputs(
                    decode_query_len, device=self.device
                )
            elif fixture == "no_complete_blocks":
                operands = make_upstream_no_complete_blocks_inputs(device=self.device)
            else:
                operands = make_inputs(
                    query_lengths,
                    compressed_lengths,
                    dtype=dtype,
                    device=self.device,
                    **settings,
                )
        (
            self.q,
            self.k_cache,
            self.page_table,
            self.query_start_loc,
            self.visible_blocks,
            self.token_topk,
            self.compress_ratio,
            self.max_query_len,
            self.block_indices,
            self.max_seq_len,
        ) = operands
        self.page_table = self.page_table.to(metadata_dtype)
        self.query_start_loc = self.query_start_loc.to(metadata_dtype)
        if zero_scores:
            self.q.zero_()

    def outputs(self):
        return torch.full_like(self.block_indices, -17)

    def score_args(self):
        return (
            self.q,
            self.k_cache,
            self.page_table,
            self.query_start_loc,
            self.visible_blocks,
        )

    def launch_args(self, output=None):
        return (
            *self.score_args(),
            self.token_topk,
            self.compress_ratio,
            self.max_query_len,
            self.block_indices if output is None else output,
            self.max_seq_len,
        )

    def run_kernel(self):
        output = self.outputs()
        pointer = output.data_ptr()
        result = flaggems_vllm.qsa_select_paged_prefill(*self.launch_args(output))
        assert result is None
        assert output.data_ptr() == pointer
        return output

    def run_reference(self):
        output = self.outputs()
        if self.fixture == "packed":
            _torch_select_from_scores(
                self.reference_scores(), self.visible_blocks, output
            )
        else:
            torch_select(*self.launch_args(output))
        return output

    def reference_scores(self):
        if self._reference_scores is None:
            if self.fixture in (
                "upstream_prefill",
                "upstream_split",
                "no_complete_blocks",
            ):
                self._reference_scores = upstream_torch_logits(*self.score_args())
            else:
                width = min(
                    self.page_table.shape[1] * self.k_cache.shape[1],
                    (self.max_seq_len + self.compress_ratio - 1) // self.compress_ratio,
                )
                self._reference_scores = torch_logits(*self.score_args(), width=width)
        return self._reference_scores


def _assert_matches(actual, expected, case) -> None:
    """Check selection values, valid counts, unique indices and -1 padding."""
    scores = case.reference_scores()
    dtype, dim = case.q.dtype, case.q.shape[-1]
    if case.fixture in ("upstream_prefill", "upstream_split", "no_complete_blocks"):
        for output in (actual, expected):
            assert_upstream_selection(
                scores, case.visible_blocks, output, dtype=dtype, head_dim=dim
            )
    else:
        fp8 = dtype == torch.float8_e4m3fn
        _assert_selection_outputs(
            scores,
            case.visible_blocks,
            (actual, expected),
            rtol=FP8_RTOL if fp8 else BF16_RTOL,
            atol=FP8_ATOL_PER_SQRT_DIM * dim**0.5 if fp8 else BF16_ATOL,
        )
    assert_native_selection(
        scores, case.visible_blocks, actual, expected, dtype=dtype, head_dim=dim
    )


# Each entry describes a batch layout or a public API boundary. The native
# comparison uses the same table; only unsupported native resource cases skip.
CASES = [
    pytest.param(dict(query_lengths=(1,), compressed_lengths=(17,)), id="single-short"),
    pytest.param(
        dict(
            query_lengths=(7, 0, 13),
            compressed_lengths=(1536, 17, 2048),
            query_base=19,
            padded=True,
        ),
        id="ragged-strided",
    ),
    pytest.param(
        dict(
            query_lengths=(33, 19),
            compressed_lengths=(1537, 4097),
            k=1024,
            page_size=64,
            query_base=61,
        ),
        id="topk1024",
    ),
    pytest.param(
        dict(query_lengths=(17,), compressed_lengths=(4097,), k=2048), id="topk2048"
    ),
    pytest.param(
        dict(
            query_lengths=(39, 34),
            compressed_lengths=(4096, 8192),
            query_base=113,
            budget_mb=1,
        ),
        id="cross-request-chunks",
    ),
    pytest.param(
        dict(query_lengths=(7,), compressed_lengths=(1025,), head_dim=8),
        id="dim8-scored",
    ),
    *[
        pytest.param(
            dict(
                query_lengths=(7,),
                compressed_lengths=(1537,),
                visible=[0, 1, 511, 512, 513, 1024, 1537],
                zero_scores=True,
                page_size=page,
            ),
            id=f"ties-page{page}",
        )
        for page in (16, 64)
    ],
    *[
        pytest.param(
            dict(
                query_lengths=lengths,
                compressed_lengths=(17,),
                visible=visible,
                num_heads=heads,
                head_dim=dim,
            ),
            id=f"{name}-h{heads}-d{dim}",
        )
        for name, lengths, visible in (
            ("empty", (0,), []),
            ("select-all", (5,), [0, 1, 3, 16, 17]),
        )
        for heads, dim in ((4, 128), (1, 1), (5, 96))
    ],
    *[
        pytest.param(
            dict(
                query_lengths=(4, 0, 5),
                compressed_lengths=(1025, 16, 1537),
                query_base=37,
                padded=True,
                visible=[0, 1, 511, 1025, 512, 513, 800, 1024, 1537],
                num_heads=heads,
                head_dim=dim,
                budget_mb=budget,
            ),
            id=f"h{heads}-d{dim}-budget{budget}",
        )
        for heads, dim in ((1, 7), (3, 24), (5, 96), (8, 256))
        for budget in (0, 512)
    ],
    *[
        pytest.param(
            dict(fixture="upstream_prefill", seq_len_slack=slack, budget_mb=budget),
            id=f"upstream-slack{slack}-budget{budget}",
        )
        for slack in (0, 1792)
        for budget in (0, 512)
    ],
    *[
        pytest.param(
            dict(fixture="upstream_split", decode_query_len=length),
            id=f"split-decode{length}",
        )
        for length in (1, 2, 3, 4)
    ],
    pytest.param(dict(fixture="no_complete_blocks"), id="no-complete-blocks"),
    *[
        pytest.param(
            dict(
                query_lengths=(rows,), compressed_lengths=(context,), k=k, query_base=53
            ),
            id=f"topk-r{rows}-k{k}",
        )
        for rows, context, k in (
            (1, 4096, 1024),
            (1, 8192, 2048),
            (65, 8192, 512),
            (65, 8192, 1024),
            (65, 8192, 2048),
        )
    ],
    *[
        pytest.param(
            dict(
                query_lengths=(3, 7),
                compressed_lengths=(1025, 1537),
                query_base=19,
                num_heads=heads,
                head_dim=dim,
            ),
            id=f"native-h{heads}-d{dim}",
        )
        for heads, dim in ((1, 32), (3, 64))
    ],
    pytest.param(dict(metadata_dtype=torch.int64), id="metadata-int64"),
]

# Benchmark scenarios shared with benchmark/test_qsa_select_paged_prefill.py;
# accuracy below keeps a representative subset to bound the optest budget.
PERFORMANCE_SCENARIOS = [
    ("first_chunk", (16384,), 16384, 2712, 88),
    ("budget_exact", (16384,), 32768, 2712, 88),
    ("dominant_long", (16331,), 33842, 2712, 88),
    ("tail112", (16368,), 32853, 2712, 88),
    ("tail113", (16369,), 32851, 2712, 88),
    ("two_balanced", (10371, 5958), 32932, 2712, 88),
    ("two_skewed", (16330, 54), 32822, 2712, 88),
    ("short_tail", (2316,), 33843, 2712, 88),
    ("compact", (3200,) + (112,) * 38 + (96,) * 15, 4100, None, None),
    ("long100k", (16384,), 118784, None, None),
]

# The full performance matrix stays in benchmark/test_qsa_select_paged_prefill.py.
# Accuracy keeps representative large scenarios to bound the optest budget.
ACCURACY_PERFORMANCE_SCENARIOS = [
    scenario
    for scenario in PERFORMANCE_SCENARIOS
    if scenario[0] in {"first_chunk", "tail113", "two_skewed", "compact", "long100k"}
]

if not cfg.QUICK_MODE:
    CASES += [
        pytest.param(
            dict(
                query_lengths=(129, 67, 31),
                compressed_lengths=(8193, 4097, 1025),
                query_base=97,
                padded=True,
                page_size=64,
            ),
            id="ragged-long",
        ),
        pytest.param(
            dict(query_lengths=(512,), compressed_lengths=(16385,), k=1024),
            id="long-prefill",
        ),
        *[
            pytest.param(
                dict(
                    query_lengths=(4, 0, 5),
                    compressed_lengths=(1025, 16, 1537),
                    query_base=37,
                    padded=True,
                    num_heads=heads,
                    head_dim=dim,
                ),
                id=f"h{heads}-d{dim}",
            )
            for heads, dim in ((1, 1), (2, 16), (5, 40), (12, 192), (17, 33), (3, 160))
        ],
        *[
            pytest.param(
                dict(
                    query_lengths=queries,
                    compressed_lengths=tuple((maximum + 3) // 4 for _ in queries),
                    page_size=196,
                    visible=[
                        (maximum - query + row + 1) // 4
                        for query in queries
                        for row in range(query)
                    ],
                    physical_pages=physical,
                    table_columns=columns,
                ),
                id=f"perf-{name}",
            )
            for name, queries, maximum, physical, columns in (
                ACCURACY_PERFORMANCE_SCENARIOS
            )
        ],
    ]

DTYPES = [
    pytest.param(torch.bfloat16, id="bf16"),
    pytest.param(
        torch.float8_e4m3fn,
        id="fp8",
        marks=pytest.mark.skipif(
            flaggems_vllm.vendor_name not in ("nvidia", "mthreads", "metax")
            or (
                flaggems_vllm.vendor_name == "nvidia"
                and (
                    not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() < (9, 0)
                )
            ),
            reason="FP8 selection requires NVIDIA SM90+ fp8 dot or a validated vendor",
        ),
    ),
]


@pytest.fixture
def accelerator():
    if torch.device(cfg.device).type == "cpu":
        pytest.skip("QSA prefill requires an accelerator")
    if flaggems_vllm.vendor_name == "nvidia":
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
    else:
        yield


def _case(settings, dtype, monkeypatch) -> QsaPrefillCase:
    settings = dict(settings)
    fixture = settings.get("fixture", "packed")
    if fixture in ("upstream_split", "no_complete_blocks") and dtype != torch.bfloat16:
        pytest.skip("The upstream fixture uses BF16 inputs")
    budget = settings.pop("budget_mb", 512)
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", str(budget))
    return QsaPrefillCase(dtype=dtype, **settings)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.parametrize("settings", CASES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU prefill cases; the Ascend suite is below",
)
def test_qsa_select_paged_prefill_matches_torch_reference(
    accelerator, monkeypatch, settings, dtype, _ppu_caps
) -> None:
    case = _case(settings, dtype, monkeypatch)
    _assert_matches(case.run_kernel(), case.run_reference(), case)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("nvidia", "mthreads", "metax", "thead", "hygon")
    or (
        flaggems_vllm.vendor_name == "nvidia"
        and (
            not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0)
        )
    ),
    reason="Native vLLM QSA comparison requires NVIDIA, MThreads, or MetaX",
)
@pytest.mark.parametrize("settings", CASES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU prefill cases; the Ascend suite is below",
)
def test_qsa_select_paged_prefill_matches_vllm(
    accelerator, monkeypatch, settings, dtype, _ppu_caps
) -> None:
    if flaggems_vllm.vendor_name == "metax" and dtype == torch.float8_e4m3fn:
        pytest.skip("MetaX vllm_metax FP8 baseline mma_kernel cannot compile")
    reference = vllm_reference()
    case = _case(settings, dtype, monkeypatch)
    # Native vLLM scores every nonempty batch, including select-all inputs.
    # Restrict its cross-check to validated dot shapes; smaller dimensions
    # remain covered by the independent Torch test.
    if (
        case.fixture == "packed"
        and case.q.shape[0] > 0
        and case.q.shape[1:] not in ((4, 128), (1, 32), (3, 64), (5, 96), (8, 256))
    ):
        pytest.skip("Native cross-check is limited to validated head/dimension pairs")
    if dtype == torch.bfloat16 and case.q.shape[1:] == (8, 256):
        pytest.skip("Native BF16 H8/D256 resource guard")
    if flaggems_vllm.vendor_name in ("metax", "hygon"):
        monkeypatch.setenv(
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
            str(settings.get("budget_mb", 512)),
        )
    else:
        monkeypatch.setattr(
            reference.envs,
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
            settings.get("budget_mb", 512),
        )
    actual = case.run_kernel()
    expected = case.outputs()
    # Native vLLM indexes page-table columns with unit stride. Keep the
    # production input strided while comparing the same logical page IDs.
    native_args = list(case.launch_args(expected))
    native_args[2] = case.page_table.contiguous()
    reference.qsa_select_paged_prefill(*native_args)
    _assert_matches(actual, expected, case)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("nvidia", "mthreads", "metax", "thead", "hygon"),
    reason="NVIDIA/MThreads/MetaX wrapper error contract",
)
@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "mixed_dtype",
        "heads",
        "head_dim",
        "cache_dim",
        "dim_stride",
        "output_stride",
        "visible_dtype",
        "ratio",
        "k",
        "grad",
        "overlap",
    ],
)
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU prefill cases; the Ascend suite is below",
)
def test_qsa_select_paged_prefill_invalid_contract(accelerator, case) -> None:
    inputs = QsaPrefillCase(query_lengths=(8,), compressed_lengths=(1025,))
    error = NotImplementedError
    if case == "dtype":
        inputs.q = inputs.q.float()
        inputs.k_cache = inputs.k_cache.float()
    elif case == "mixed_dtype":
        inputs.k_cache = inputs.k_cache.to(torch.float8_e4m3fn)
        error = ValueError
    elif case == "heads":
        inputs.q = inputs.q[:, :0]
        error = ValueError
    elif case == "head_dim":
        inputs.q = inputs.q[..., :0]
        inputs.k_cache = inputs.k_cache[..., :0]
        error = ValueError
    elif case == "cache_dim":
        inputs.k_cache = inputs.k_cache[..., :64]
    elif case == "dim_stride":
        inputs.q = torch.empty((8, 4, 256), device=cfg.device, dtype=torch.bfloat16)[
            ..., ::2
        ]
    elif case == "output_stride":
        inputs.block_indices = torch.empty(
            (8, 1024), device=cfg.device, dtype=torch.int32
        )[:, ::2]
    elif case == "visible_dtype":
        inputs.visible_blocks = inputs.visible_blocks.long()
        error = ValueError
    elif case == "ratio":
        inputs.compress_ratio = 0
        error = ValueError
    elif case == "k":
        inputs.token_topk = 256 * inputs.compress_ratio
    elif case == "grad":
        inputs.q.requires_grad_(True)
    elif case == "overlap":
        inputs.visible_blocks = inputs.block_indices.view(-1)[:8]
        error = ValueError
    with pytest.raises(error):
        flaggems_vllm.qsa_select_paged_prefill(*inputs.launch_args())


def _ppu_device_capability(cls, device_id=0):
    from vllm.platforms.interface import DeviceCapability

    major, minor = torch.cuda.get_device_capability(device_id)
    return DeviceCapability(major=major, minor=minor)


@pytest.fixture
def _ppu_caps():
    if flaggems_vllm.vendor_name != "thead":
        yield
        return
    from vllm.platforms import current_platform

    with patch.object(
        type(current_platform),
        "get_device_capability",
        classmethod(_ppu_device_capability),
    ):
        yield


# ---------------------------------------------------------------------------
# Ascend (910B) coverage
#
# The Ascend implementation is packed-prefill shaped like the generic one but
# scores with a page-tiled cube kernel: ``query_start_loc`` gives the request
# boundaries, every row selects from ``[0, visible_blocks[row])`` compressed
# columns, and the output is int32 with ``-1`` padding.  These cases cover the
# two score-kernel block sizes (``width < 192`` falls back to BLOCK_N=32, the
# 910B fast path needs ``192 <= width <= 32768``), multi-token requests,
# underfilled rows and the other block Top-K values.
# ---------------------------------------------------------------------------

_ASCEND_DEVICE = flaggems_vllm.device
_ASCEND_MODULE = getattr(torch, _ASCEND_DEVICE, None)
_HAS_DEVICE = _ASCEND_MODULE is not None and _ASCEND_MODULE.is_available()
if not _HAS_DEVICE:
    _HAS_DEVICE = bool(flaggems_vllm.runtime.torch_device_fn.device_count())
_IS_ASCEND = _ASCEND_DEVICE == "npu"

_ASCEND_HEAD_DIM = 128
_ASCEND_NUM_HEADS = 4
_ASCEND_PAGE_SIZE = 192
_ASCEND_TOKEN_TOPK = 2048
_ASCEND_COMPRESS_RATIO = 4
_ASCEND_BLOCK_TOPK = _ASCEND_TOKEN_TOPK // _ASCEND_COMPRESS_RATIO


def ascend_make_inputs(
    contexts,
    *,
    dql=1,
    dqls=None,
    visible=None,
    num_heads=_ASCEND_NUM_HEADS,
    int8=False,
    seed=0,
    max_pages=None,
    num_blocks=None,
):
    """Synthetic Ascend prefill batch; returns the 10 args and the capacity.

    ``contexts[r]`` is the number of compressed columns request ``r`` uses;
    ``dqls[r]`` overrides the uniform ``dql`` for a ragged batch.
    """
    g = torch.Generator(device=_ASCEND_DEVICE).manual_seed(seed)
    if dqls is None:
        dqls = [dql] * len(contexts)
    assert len(dqls) == len(contexts)
    rows = sum(dqls)
    if max_pages is None:
        max_pages = max(2, max(contexts) // _ASCEND_PAGE_SIZE + 2)
    capacity = max_pages * _ASCEND_PAGE_SIZE
    if num_blocks is None:
        num_blocks = len(contexts) * max_pages
    q = torch.randn(
        rows,
        num_heads,
        _ASCEND_HEAD_DIM,
        generator=g,
        device=_ASCEND_DEVICE,
        dtype=torch.bfloat16,
    )
    k_cache = torch.randn(
        num_blocks,
        _ASCEND_PAGE_SIZE,
        1,
        _ASCEND_HEAD_DIM,
        generator=g,
        device=_ASCEND_DEVICE,
        dtype=torch.bfloat16,
    )
    if int8:
        # CANN QuantLightningIndexer contract: int8 q/k plus fp16 dequant
        # scales per token-head (q) and per column (k).
        q = (q * 32).round().clamp(-127, 127).to(torch.int8)
        k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
    perm = torch.randperm(num_blocks, generator=g, device=_ASCEND_DEVICE)
    page_table = perm.view(len(contexts), max_pages).to(torch.int32).contiguous()
    starts_list = [0]
    for length in dqls:
        starts_list.append(starts_list[-1] + length)
    starts = torch.tensor(starts_list, device=_ASCEND_DEVICE, dtype=torch.int32)
    vis = torch.tensor(
        [min(c, capacity) for c in contexts] if visible is None else visible,
        device=_ASCEND_DEVICE,
        dtype=torch.int32,
    )
    vis = vis.repeat_interleave(
        torch.tensor(dqls, device=_ASCEND_DEVICE, dtype=torch.int64)
    ).contiguous()
    out = torch.full(
        (rows, _ASCEND_BLOCK_TOPK), -1, device=_ASCEND_DEVICE, dtype=torch.int32
    )
    args = (
        q,
        k_cache,
        page_table,
        starts,
        vis,
        _ASCEND_TOKEN_TOPK,
        _ASCEND_COMPRESS_RATIO,
        max(dqls),
        out,
        max(contexts) * _ASCEND_COMPRESS_RATIO,
    )
    if int8:
        q_scale = (
            torch.rand(rows, num_heads, generator=g, device=_ASCEND_DEVICE) * 0.01
            + 0.001
        ).to(torch.float16)
        k_scale = (
            torch.rand(
                num_blocks,
                _ASCEND_PAGE_SIZE,
                1,
                generator=g,
                device=_ASCEND_DEVICE,
            )
            * 0.01
            + 0.001
        ).to(torch.float16)
        args = args + (q_scale, k_scale)
    return args, capacity


def ascend_reference_scores(args, capacity):
    """fp32 golden scores [rows, capacity]; -inf beyond each row's visibility."""
    q, k_cache, page_table, starts, visible = args[:5]
    q_scale = args[10] if len(args) > 10 else None
    k_scale = args[11] if len(args) > 10 else None
    rows = q.shape[0]
    base = int(starts[0])
    scores = torch.full((rows, capacity), float("-inf"), device=_ASCEND_DEVICE)
    cols = torch.arange(capacity, device=_ASCEND_DEVICE)
    pages = cols // _ASCEND_PAGE_SIZE
    offs = cols % _ASCEND_PAGE_SIZE
    for row in range(rows):
        owner = 0
        for request in range(page_table.shape[0]):
            if row >= int(starts[request + 1]) - base:
                owner = request + 1
        n = min(int(visible[row]), capacity)
        if n == 0:
            continue
        ids = page_table[owner][pages[:n]].long()
        keys = k_cache[ids, offs[:n], 0, :]
        dots = q[row].float() @ keys.float().T
        if q_scale is not None:
            dots = (
                dots
                * q_scale[row].float()[:, None]
                * k_scale[ids, offs[:n], 0].float()[None, :]
            )
        scores[row, :n] = torch.relu(dots).sum(0) / math.sqrt(_ASCEND_HEAD_DIM)
    return scores


def assert_ascend_selection(scores, visible, out, min_ratio=0.999):
    k = out.shape[1]
    for row in range(out.shape[0]):
        n = min(int(visible[row]), scores.shape[1])
        sel = out[row][out[row] >= 0].long()
        assert sel.numel() == min(n, k), f"row {row}: {sel.numel()} != {min(n, k)}"
        if sel.numel():
            assert torch.unique(sel).numel() == sel.numel(), f"row {row}: duplicate"
            assert int(sel.min()) >= 0 and int(sel.max()) < n, f"row {row}: OOB"
        if n < k:
            assert int(out[row][n:].min()) == -1, f"row {row}: padding"
        if n > k:
            top = torch.topk(scores[row, :n], k).values.sum()
            got = scores[row][sel].sum()
            assert float(got / top.clamp_min(1e-6)) >= min_ratio, row


# tools/ci_checks/check_operator_markers.py requires at least one function-level
# marker; the module-level `pytestmark` above already applies it to every case.
@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("contexts", [(1024,), (1024, 768)])
def test_ascend_prefill_narrow_width(contexts):
    # width < 4096 -> the conservative BLOCK_N=32 score kernel.
    args, capacity = ascend_make_inputs(contexts, seed=3)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_910b_fast_path_width(int8):
    # 192 <= width <= 32768 exercises the page-aligned BLOCK_N=192 kernel on 910B.
    args, capacity = ascend_make_inputs((4608, 4096), int8=int8, seed=5)
    op(*args)
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("dql", [2, 4])
def test_ascend_prefill_multi_token_requests(dql):
    args, capacity = ascend_make_inputs((2048, 1536), dql=dql, seed=7)
    op(*args)
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "contexts,dql", [((4096,), 16), ((2048, 1536), 17), ((1024,), 33)]
)
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_grouped_rows(contexts, dql, int8):
    # dql >= 16 packs 16 rows of one request into a single K tile; 17/33 leave
    # a per-row tail inside each request, and two requests exercise the
    # request boundary.  Per-row visibility differs inside a group on purpose.
    args, capacity = ascend_make_inputs(contexts, dql=dql, int8=int8, seed=41)
    rows = args[0].shape[0]
    # The operator derives its column count from max_seq_len, so visibility has
    # to stay inside that width; anything wider is outside the contract.
    hi = min(capacity, (max(contexts) + 63) // 64 * 64)
    vis = torch.randint(1, hi + 1, (rows,), device=_ASCEND_DEVICE, dtype=torch.int32)
    args = list(args)
    args[4] = vis
    args = tuple(args)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_grouped_skips_owners(monkeypatch):
    """A single-chunk grouped call must not build the owners buffer."""
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    args, capacity = ascend_make_inputs((4096, 2048), dql=16, seed=41)
    calls = []
    original = mod._build_owners

    def counting(*a, **k):
        calls.append(1)
        return original(*a, **k)

    monkeypatch.setattr(mod, "_build_owners", counting)
    assert op(*args) is None
    assert not calls
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_grouped_rows_nonzero_start():
    # Packed q/visible/output are zero-based while query_start_loc may start
    # above zero; the grouped kernel has to rebase every request offset.
    args, capacity = ascend_make_inputs((4096, 2048), dql=16, seed=113)
    args = list(args)
    args[3] = args[3] + 113
    args = tuple(args)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_radix_topk_workspace(monkeypatch):
    # Exercise persistent_topk's radix route for real: the QSA direct seg-sort
    # would otherwise serve this shape and the shared route would never run.
    # A 1 MiB workspace holds ~42 radix rows, so the 80-row call is batched.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    monkeypatch.setenv("FLAGGEMS_ASCEND_PTK_PATH", "radix")
    monkeypatch.setattr(mod, "_TLE_TOPK_OK", False)
    monkeypatch.setattr(
        mod,
        "_get_topk_workspace",
        lambda device, rows, protect=(): torch.empty(
            1024 * 1024, dtype=torch.uint8, device=device
        ),
    )
    calls = []
    shared = mod.persistent_topk

    def counting(*a, **k):
        calls.append(1)
        return shared(*a, **k)

    monkeypatch.setattr(mod, "persistent_topk", counting)
    args, capacity = ascend_make_inputs((8192,) * 40, dql=2, seed=43)
    assert args[0].shape[0] > 64  # wide enough to leave the TLE segsort window
    assert op(*args) is None
    assert calls, "the shared radix route was never reached"
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_dispatch_plan_is_shared(monkeypatch):
    # One owner decision for both stages: whichever way the plan goes, owners are
    # built exactly once (by the operator when the per-row kernel runs, never
    # when the packed tile does) and _score never has to rebuild them.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    builds = []
    original_build = mod._build_owners

    def counting(*a, **k):
        builds.append(1)
        return original_build(*a, **k)

    owners_seen = []
    original_score = mod._score

    def spy(*a, **k):
        owners_seen.append(k.get("owners") is not None)
        return original_score(*a, **k)

    monkeypatch.setattr(mod, "_build_owners", counting)
    monkeypatch.setattr(mod, "_score", spy)
    args, capacity = ascend_make_inputs([1024] * 16, dql=80, seed=91)
    assert op(*args) is None
    assert not builds, "uniform short batch must take the packed tile"
    assert owners_seen, "_score never ran"
    assert not any(owners_seen), "the packed path must not build owners"
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("dql", [512, 600], ids=["32_groups", "37_groups_tail"])
def test_ascend_prefill_int8_packed_lanes_exceed_groups(monkeypatch, dql):
    # One request gives grid = (1, 40).  At these row counts the packed kernel
    # uses the small-chunk 16-row tile: 512 rows is 32 groups (8 lanes idle in
    # the group phase) and 600 is 37 groups plus an 8-row tail, whose page tiles
    # the idle lanes still split.  Both are above the int8 min-rows gate, so
    # this pins the real packed route.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    plans = []
    original_plan = mod._would_group

    def spy(*a, **k):
        packed = original_plan(*a, **k)
        plans.append(packed)
        return packed

    monkeypatch.setattr(mod, "_would_group", spy)
    args, capacity = ascend_make_inputs([1024], dql=dql, int8=True, seed=101)
    assert op(*args) is None
    assert mod._SCORE_MAX_PROGRAMS == 40  # the 40 lanes the case describes
    assert plans and all(plans), plans  # operator + _score both say packed
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int8_uniform_short_batch_packs(monkeypatch):
    # Uniform short requests now take the packed tile (only skewed batches fall
    # back): 16 x 96 rows, G=64, so each request is one group plus a 32-row tail.
    # Pin both the route and int8 exactness on that path.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    plans = []
    original_plan = mod._would_group

    def spy(*a, **k):
        packed = original_plan(*a, **k)
        plans.append(packed)
        return packed

    monkeypatch.setattr(mod, "_would_group", spy)
    args, capacity = ascend_make_inputs([1024] * 16, dql=96, int8=True, seed=105)
    assert op(*args) is None
    assert plans and all(plans), plans
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_skewed_batch_routes_per_row(monkeypatch):
    # Ragged batch: one 1025-row request next to eight 16-row ones gives avg
    # 128 and max 1025, i.e. one row above 8*avg, so the skewed fallback arm
    # actually runs through op(): owners are built once and the per-row kernel
    # must still produce the contract selection.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    plans = []
    original_plan = mod._would_group

    def plan_spy(*a, **k):
        packed = original_plan(*a, **k)
        plans.append(packed)
        return packed

    builds = []
    original_build = mod._build_owners

    def build_spy(*a, **k):
        builds.append(1)
        return original_build(*a, **k)

    monkeypatch.setattr(mod, "_would_group", plan_spy)
    monkeypatch.setattr(mod, "_build_owners", build_spy)
    args, capacity = ascend_make_inputs(
        [1025] * 9, dqls=[1025] + [16] * 8, int8=True, seed=107
    )
    assert op(*args) is None
    assert plans and not any(plans), plans
    assert len(builds) == 1, builds
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "dqls, packed",
    [([300, 0, 300], True), ([300, 0, 100], False)],
    ids=["packed", "per_row"],
)
def test_ascend_prefill_zero_length_request(monkeypatch, dqls, packed):
    # query_start_loc may repeat (an empty request).  Inside a chunk that gives
    # 0 < lo == hi < ROWS: it must write nothing and must not leak the next
    # request's rows into the selection.  The 600-row mix takes the packed tile;
    # the 400-row mix goes per-row, which also checks that owners map an empty
    # request without skipping or duplicating the next one's rows.  The spy
    # keeps each id honest if the routing thresholds ever move.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    plans = []
    original_plan = mod._would_group

    def spy(*a, **k):
        route = original_plan(*a, **k)
        plans.append(route)
        return route

    monkeypatch.setattr(mod, "_would_group", spy)
    args, capacity = ascend_make_inputs([1024] * 3, dqls=dqls, int8=True, seed=109)
    assert op(*args) is None
    assert plans and all(route == packed for route in plans), plans
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int8_dispatch_plan_is_shared(monkeypatch):
    # int8 tile size is dtype-fixed (64 rows), so the operator and _score must
    # take it from the same helper: 2 requests x 32 rows is one short chunk the
    # operator used to believe would pack (32-row tile) while _score re-chose
    # the per-row kernel, leaving the owners build to the inner stage.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    builds = []
    original_build = mod._build_owners

    def counting(*a, **k):
        builds.append(1)
        return original_build(*a, **k)

    owners_seen = []
    original_score = mod._score

    def spy(*a, **k):
        owners_seen.append(k.get("owners") is not None)
        return original_score(*a, **k)

    monkeypatch.setattr(mod, "_build_owners", counting)
    monkeypatch.setattr(mod, "_score", spy)
    args, capacity = ascend_make_inputs([1024, 1024], dql=32, int8=True, seed=93)
    assert op(*args) is None
    assert len(builds) == 1, "owners must be built exactly once"
    assert owners_seen and all(owners_seen), "_score had to rebuild owners"
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "contexts, chunk_rows, dql",
    [
        ((1000, 1000), 256, 300),
        ((1281, 1281), 195, 300),
        ((1024, 1024, 1024), 256, 256),
    ],
    ids=["chunk256", "chunk195", "aligned256"],
)
def test_ascend_prefill_int8_unaligned_chunk_routing(
    monkeypatch, contexts, chunk_rows, dql
):
    # 300-row int8 requests (256 rows in the aligned case), a 1 MiB logits
    # budget.  The chunk size is
    # budget / (logits width * 4) where the width is round_up(max_seq_len, 64):
    # 1000 columns -> 1024 wide -> 256 rows per chunk (aligned), 1281 columns ->
    # 1344 wide -> 195 rows (not a multiple of 64, and the last chunk is 15
    # rows).  The first two leave a chunk boundary inside a request and one
    # chunk that carries a request tail plus the next request's head, and 256
    # also covers a chunk that is exactly one request's remaining rows.  The
    # aligned case makes every chunk exactly one request, so a neighbour hits
    # both the ``end < OFFSET`` (hi < 0) and ``start == OFFSET + ROWS``
    # (lo == ROWS) boundaries.  In chunk 0 the
    # starts array still lists request 1 (start=300) even though the chunk ends
    # at 256, so the packed kernel sees hi < lo and must yield zero groups;
    # before the clamp that relied on integer division truncating toward zero.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    plans = []
    original_plan = mod._would_group

    def plan_spy(*a, **k):
        packed = original_plan(*a, **k)
        plans.append(packed)
        return packed

    chunks = []
    original_score = mod._score

    def score_spy(*a, **k):
        out = k.get("output", a[5])
        chunks.append((int(k.get("offset", 0)), int(out.shape[0])))
        return original_score(*a, **k)

    monkeypatch.setattr(mod, "_would_group", plan_spy)
    monkeypatch.setattr(mod, "_score", score_spy)
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1")
    args, capacity = ascend_make_inputs(list(contexts), dql=dql, int8=True, seed=97)
    assert op(*args) is None

    # The recorded geometry is the contract: contiguous chunks of chunk_rows
    # that cover every row exactly once.
    assert [c[0] for c in chunks] == [
        sum(c[1] for c in chunks[:i]) for i in range(len(chunks))
    ], chunks
    assert sum(c[1] for c in chunks) == args[0].shape[0] and len(chunks) > 1
    assert chunks[0][1] == chunk_rows, chunks
    assert any(plans), "no chunk took the packed int8 tile"
    if chunk_rows % 64:
        assert not all(plans), "the short tail chunk should take the per-row kernel"
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])

    # Same batch, one chunk: the chunked result must agree.
    monkeypatch.delenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB")
    single = list(args)
    single[8] = torch.empty_like(args[8]).fill_(-1)
    assert op(*single) is None
    assert_ascend_selection(
        ascend_reference_scores(tuple(single), capacity), single[4], single[8]
    )
    assert torch.equal(single[8], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_logits_bucket_is_linear():
    # Row buckets advance by the scratch granularity, not to the next power of
    # two: long100k's 4510-row chunk used to round to 8192 (930 MiB of logits).
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    assert mod._scratch_rows(4510) == 4544
    buf = mod._get_logits(4510, 2, torch.device(_ASCEND_DEVICE), 0)
    assert buf.numel() == mod._scratch_rows(4510) * 2


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not _IS_ASCEND, reason="imports the Ascend implementation")
def test_ascend_prefill_logits_cache_stats(monkeypatch):
    # Counters must distinguish a hit, an allocation, a trim with a victim, and
    # an entry too large for the budget (which is never cached and has nothing
    # to evict).  Pure host test: _get_logits only allocates a CPU tensor.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    monkeypatch.setattr(mod, "_stream_key", lambda: ("cpu",))
    monkeypatch.setattr(mod, "_LOGITS_CACHE_OK", True)
    monkeypatch.setattr(mod, "_LOGITS_BUDGET", 1 << 20)
    monkeypatch.setattr(mod, "_LOGITS_CACHE", {})
    monkeypatch.setattr(
        mod, "_LOGITS_STATS", {"hit": 0, "new": 0, "evict_all": 0, "uncached": 0}
    )
    dev = torch.device("cpu")

    first = mod._get_logits(64, 16, dev, 0)
    assert mod._get_logits(64, 16, dev, 0) is first
    assert mod._logits_stats() == {
        "hit": 1,
        "new": 1,
        "evict_all": 0,
        "uncached": 0,
    }

    # A smaller entry that fits the budget but not next to the first: trim this
    # stream's victim, then cache the new entry.
    monkeypatch.setattr(mod, "_LOGITS_BUDGET", first.numel() + 511)
    mod._get_logits(64, 8, dev, 0)  # 512 elements: fits alone, not with first
    st = mod._logits_stats()
    assert (st["hit"], st["new"], st["evict_all"], st["uncached"]) == (1, 2, 1, 0)
    assert len(mod._LOGITS_CACHE) == 1

    # Oversized entry: allocated uncached WITHOUT trimming the usable entry.
    mod._get_logits(128, 16, dev, 0)  # 2048 > budget
    st = mod._logits_stats()
    assert (st["hit"], st["new"], st["evict_all"], st["uncached"]) == (1, 3, 1, 1)
    assert len(mod._LOGITS_CACHE) == 1

    # Oversized with no victim of this stream: still no eviction recorded.
    mod._LOGITS_CACHE.clear()
    mod._get_logits(1 << 20, 4, dev, 0)
    st = mod._logits_stats()
    assert (st["new"], st["evict_all"], st["uncached"]) == (4, 1, 2)

    # Disabled cache: every allocation is uncached, none is a hit.
    monkeypatch.setattr(mod, "_LOGITS_CACHE_OK", False)
    mod._get_logits(8, 8, dev, 0)
    st = mod._logits_stats()
    assert (st["hit"], st["new"], st["evict_all"], st["uncached"]) == (1, 5, 1, 3)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_pipeline_matches_serial(monkeypatch, int8):
    # The two-stream chunk pipeline rotates two logits slots and two scratch
    # sets; its per-chunk result must be identical to the serial loop.  One
    # megabyte of logits budget gives 256-row chunks, so 4096 rows is 16 chunks
    # and rows > _PIPE_CHUNK_ROWS keeps the pipeline engaged.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1")
    args, _capacity = ascend_make_inputs([1024] * 8, dql=512, int8=int8, seed=73)
    out = args[8]

    monkeypatch.setattr(mod, "_PIPE_ENABLED", False)
    out.fill_(-1)
    assert op(*args) is None
    serial = out.clone()

    streams = []
    shared_topk = mod._chunk_topk

    def recording(*a, **k):
        streams.append(torch.npu.current_stream().stream_id)
        return shared_topk(*a, **k)

    monkeypatch.setattr(mod, "_chunk_topk", recording)
    monkeypatch.setattr(mod, "_PIPE_ENABLED", True)
    out.fill_(-1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert op(*args) is None

    # A raising pipeline falls back to the serial loop and still returns the
    # right answer: assert the path itself ran (no fallback warning, one top-k
    # launch per chunk, and at least one launch on the pipeline side stream).
    assert not [
        w for w in caught if "chunk pipeline failed" in str(w.message)
    ], "chunk pipeline fell back to the serial loop"
    assert torch.equal(out, serial), "pipeline and serial chunks disagree"
    assert (out >= 0).sum(dim=1).eq(_ASCEND_BLOCK_TOPK).all()
    chunks = (4096 + 255) // 256  # rows / chunk_rows at a 1 MiB logits budget
    assert len(streams) == chunks, f"{len(streams)} top-k launches for {chunks} chunks"
    assert any(
        sid != torch.npu.current_stream().stream_id for sid in streams
    ), "top-k never ran on the pipeline side stream"


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_underfilled_and_mixed_rows():
    # visible <= block_topk rows must select everything; 0 selects nothing.
    visible = [0, 1, 511, _ASCEND_BLOCK_TOPK, _ASCEND_BLOCK_TOPK + 1, 1024]
    args, capacity = ascend_make_inputs((1024,) * len(visible), visible=visible, seed=9)
    out = args[8]
    out.fill_(-1)
    op(*args)
    for row, n in enumerate(visible):
        sel = out[row][out[row] >= 0]
        assert sel.numel() == min(n, _ASCEND_BLOCK_TOPK), f"row {row}: {sel.numel()}"
        if n <= _ASCEND_BLOCK_TOPK:
            expected = torch.arange(n, device=_ASCEND_DEVICE, dtype=torch.int64)
            assert torch.equal(torch.sort(sel.long()).values, expected), row
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], out)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("k_cfg", [(4096, 4), (8192, 4)])
def test_ascend_prefill_other_block_topk(k_cfg):
    token_topk, ratio = k_cfg
    args, capacity = ascend_make_inputs((3072,), seed=11)
    args = list(args)
    args[5] = token_topk
    args[6] = ratio
    args[8] = torch.full(
        (args[0].shape[0], token_topk // ratio),
        -1,
        device=_ASCEND_DEVICE,
        dtype=torch.int32,
    )
    op(*args)
    assert_ascend_selection(
        ascend_reference_scores(tuple(args), capacity), args[4], args[8]
    )


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_empty_batch():
    args, _ = ascend_make_inputs((1024,), seed=13)
    args = list(args)
    args[0] = args[0][:0]
    args[3] = args[3] - args[3][0]
    args[4] = args[4][:0]
    args[8] = args[8][:0]
    assert op(*args) is None


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "case, error",
    [
        ("dtype", NotImplementedError),
        ("grad", NotImplementedError),
        ("group_topk", NotImplementedError),
        ("visible_dtype", ValueError),
        ("output_shape", ValueError),
        ("zero_max_len", ValueError),
        ("int8_without_scales", ValueError),
        ("bf16_with_scales", ValueError),
    ],
)
def test_ascend_prefill_invalid_contract(case, error):
    if case == "int8_without_scales":
        args = list(ascend_make_inputs((1025,), int8=True, seed=17)[0][:10])
    elif case == "bf16_with_scales":
        args = list(ascend_make_inputs((1025,), seed=17)[0])
        args += list(ascend_make_inputs((1025,), int8=True, seed=17)[0][10:])
    else:
        args = list(ascend_make_inputs((1025,), seed=17)[0])
    if case == "dtype":
        args[0] = args[0].float()
        args[1] = args[1].float()
    elif case == "grad":
        args[0].requires_grad_(True)
    elif case == "group_topk":
        args[5] = 32768  # group top-k 8192 is outside 512/1024/2048
    elif case == "visible_dtype":
        args[4] = args[4].to(torch.int64)
    elif case == "output_shape":
        args[8] = torch.empty(
            (args[0].shape[0], 256), dtype=torch.int32, device=_ASCEND_DEVICE
        )
    else:
        args[7] = 0
    with pytest.raises(error):
        op(*args)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_topk_fallback(monkeypatch):
    # FlagTree builds without the TLE ranges kernel set _TLE_TOPK_OK=False and
    # must fall back to persistent_topk with a uint8 workspace.
    module = import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    args, capacity = ascend_make_inputs((3072, 2048), seed=19)
    out = args[8]
    assert op(*args) is None
    scores = ascend_reference_scores(args, capacity)
    assert_ascend_selection(scores, args[4], out)

    monkeypatch.setattr(module, "_TLE_TOPK_OK", False)
    out.fill_(-1)
    assert op(*args) is None
    assert_ascend_selection(scores, args[4], out)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("num_heads", [8, 20, 64])
def test_ascend_prefill_general_heads(num_heads):
    # Heads other than 4 cannot use the 910B fast path: the conservative
    # BLOCK_N=32 kernel pads the head tile to BLOCK_H and masks unused heads.
    args, capacity = ascend_make_inputs((4608, 4096), num_heads=num_heads, seed=21)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_generic_block_n(monkeypatch, int8):
    # The 910B gate also decides BLOCK_N on non-910 hardware; forcing it off must
    # keep the wide workload correct with the conservative 32-column tile.
    module = import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    args, capacity = ascend_make_inputs((4608, 4096), int8=int8, seed=23)
    compressed = math.ceil(args[9] / args[6])
    width = min(args[2].shape[1] * args[1].shape[1], math.ceil(compressed / 64) * 64)
    # The wide tile is the page width (192), not the old 256 padding.
    assert module._score_block_n(args[0], args[1], args[2], width) == 192
    monkeypatch.setattr(module, "_is_910b", lambda *_: False)
    assert module._score_block_n(args[0], args[1], args[2], width) == 32
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("bad_budget", ["-1", "invalid"])
def test_ascend_prefill_bad_logits_budget(monkeypatch, bad_budget):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", bad_budget)
    args, _ = ascend_make_inputs((1024,), seed=25)
    with pytest.raises(ValueError):
        op(*args)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int64_metadata():
    # The contract accepts int32/int64 metadata; the kernel must honour both.
    args, capacity = ascend_make_inputs((2048, 1024), seed=29)
    args = list(args)
    args[2] = args[2].long()
    args[3] = args[3].long()
    assert op(*args) is None
    assert_ascend_selection(
        ascend_reference_scores(tuple(args), capacity), args[4], args[8]
    )


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "contexts, dql", [((2048, 1024), 1), ((4096,), 2)], ids=["dql1", "dql2"]
)
def test_ascend_prefill_int8(contexts, dql):
    # INT8 variant: int8 q/k with per-head q_scale and per-column k_scale,
    # scored as relu(dot*qs*ks) per the CANN QuantLightningIndexer contract.
    args, capacity = ascend_make_inputs(contexts, dql=dql, int8=True, seed=31)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int8_grouped_chunks(monkeypatch):
    # Long int8 requests use the packed tile, which addresses q by packed
    # (absolute) row: a chunked call must re-base every per-chunk view, or the
    # chunks past the first read the wrong rows.
    args, capacity = ascend_make_inputs([1024] * 8, dql=1024, int8=True, seed=71)
    assert op(*args) is None
    expected = args[8].clone()
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], expected)

    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1")
    args = list(args)
    args[8].fill_(-1)
    assert op(*args) is None
    scores = ascend_reference_scores(tuple(args), capacity)
    assert_ascend_selection(scores, args[4], args[8])
    # int8 scores tie exactly, so chunks may pick a different (equally optimal)
    # index set; the captured score mass is the contract.
    assert (args[8] >= 0).sum(dim=1).equal((expected >= 0).sum(dim=1))
    for row in range(args[8].shape[0]):
        got = scores[row][args[8][row][args[8][row] >= 0].long()]
        want = scores[row][expected[row][expected[row] >= 0].long()]
        assert abs(float(got.sum()) - float(want.sum())) <= max(
            1e-6, 1e-5 * float(want.sum())
        ), row


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int8_underfilled():
    # Mixed short rows: visible <= block_topk selects everything, 0 selects
    # nothing, and the scale path must keep both.
    visible = [0, 1, 511, _ASCEND_BLOCK_TOPK, _ASCEND_BLOCK_TOPK + 1, 1024]
    args, capacity = ascend_make_inputs(
        (1024,) * len(visible), visible=visible, int8=True, seed=37
    )
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])
    counts = [int((args[8][row] >= 0).sum()) for row in range(len(visible))]
    assert counts == [min(n, _ASCEND_BLOCK_TOPK) for n in visible]


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
@pytest.mark.parametrize("fallback", [False, True], ids=["tle", "persistent"])
def test_ascend_prefill_multi_chunk(monkeypatch, int8, fallback):
    # budget 0 forces one row per chunk: the chunk loop must re-slice the
    # logits row_starts/visible/output views correctly and reproduce the
    # single-chunk result.
    if fallback:
        module = import_module(
            "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
        )
        monkeypatch.setattr(module, "_TLE_TOPK_OK", False)
    args, capacity = ascend_make_inputs([1024] * 8, int8=int8, seed=33)
    assert op(*args) is None
    expected = args[8].clone()
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], expected)

    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "0")
    args = list(args)
    args[8].fill_(-1)
    assert op(*args) is None
    assert_ascend_selection(
        ascend_reference_scores(tuple(args), capacity), args[4], args[8]
    )
    assert torch.equal(args[8], expected)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_select_all_skips_score(monkeypatch, int8):
    # width <= block_topk: every visible column is selected, so the scores
    # cannot change the result and the score kernel must not be launched.
    module = import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    args, _ = ascend_make_inputs((256, 400, 512), int8=int8, seed=35)

    def fail(*_args, **_kwargs):
        raise AssertionError("score kernel must not launch when width <= block_topk")

    monkeypatch.setattr(module, "_score", fail)
    assert op(*args) is None
    expected = torch.full(
        (3, _ASCEND_BLOCK_TOPK), -1, dtype=torch.int32, device=_ASCEND_DEVICE
    )
    for row, n in enumerate((256, 400, 512)):
        expected[row, :n] = torch.arange(n, device=_ASCEND_DEVICE)
    assert torch.equal(args[8], expected)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_scale_must_be_on_device():
    for index in (10, 11):
        args, _ = ascend_make_inputs((1024,), int8=True, seed=7)
        args = list(args)
        args[index] = args[index].cpu()
        with pytest.raises(ValueError):
            op(*args)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_scratch_cache_bounded(monkeypatch):
    module = import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    budget = 64 * 1024 * 1024
    monkeypatch.setattr(module, "_SCRATCH_BUDGET_BYTES", budget)
    module._scratch_reset()
    try:
        for rows in (8, 64, 128, 512, 1024, 2048):
            module._get_topk_workspace(_ASCEND_DEVICE, rows)
            module._get_row_starts(_ASCEND_DEVICE, rows)
        stats = module._scratch_stats()
        assert stats["bytes"] <= budget
        assert stats["entries"] <= 12
        capped = module._get_topk_workspace(_ASCEND_DEVICE, 2048)
        assert (
            capped.numel() == module._TOPK_WS_MAX_ROWS * module._TOPK_WS_BYTES_PER_ROW
        )
        a = module._get_topk_workspace(_ASCEND_DEVICE, 100)
        b = module._get_topk_workspace(_ASCEND_DEVICE, 120)
        assert a.data_ptr() == b.data_ptr()
    finally:
        module._scratch_reset()


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_two_streams_do_not_share_scratch():
    if not hasattr(torch.npu, "Stream"):
        pytest.skip("torch.npu.Stream unavailable")
    args1, cap1 = ascend_make_inputs((4096,), seed=21)
    args2, cap2 = ascend_make_inputs((4096,), seed=22)
    op(*args1)
    op(*args2)
    torch.npu.synchronize()
    expected1 = args1[8].clone()
    expected2 = args2[8].clone()
    s1, s2 = torch.npu.Stream(), torch.npu.Stream()
    for _ in range(3):
        # Reset on the same stream that writes the output, so the fill and the
        # operator's stores are ordered.
        with torch.npu.stream(s1):
            args1[8].fill_(-1)
            op(*args1)
        with torch.npu.stream(s2):
            args2[8].fill_(-1)
            op(*args2)
        torch.npu.synchronize()
        assert torch.equal(args1[8], expected1)
        assert torch.equal(args2[8], expected2)


_DEFAULT_PREFILL_MODULE = "flaggems_vllm.ops.qwen4.qsa_select_paged_prefill"
_VENDOR_PREFILL_MODULES = {
    "ascend": "_ascend.ops.qsa_select_paged_prefill",
    "enflame": "_enflame.ops.qwen4.qsa_select_paged_prefill",
}


@pytest.mark.qsa_select_paged_prefill
def test_top_level_export():
    expected = _VENDOR_PREFILL_MODULES.get(flaggems_vllm.vendor_name)
    if expected:
        assert op.__module__.endswith(expected)
    else:
        assert op.__module__ == _DEFAULT_PREFILL_MODULE
    assert "qsa_select_paged_prefill" not in dict(
        getattr(flaggems_vllm, "_FULL_CONFIG", {})
    )


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int8_exact_dot_cancellation():
    # Ranking inversion guard for the int8 contract (`int32 dot -> fp32
    # scale`).  Head 0 sees q = [127, 126]; one candidate column has
    # k = [-126, 127] (dot exactly 0) and another k = [1, -1] (dot 1, so
    # 0.01 after scaling).  A path that folds q_scale into fp16 q rounds
    # 127*0.01 to 1.2705 / 1.261 and the "zero" candidate scores 0.0303,
    # overtaking the 0.01 one and displacing it at the k=512 boundary.
    # Eight long requests keep the packed (grouped) score tile in play, which
    # is exactly the path a pre-dequantised fp16 variant would use.
    args, capacity = ascend_make_inputs([1025] * 8, dql=300, int8=True, seed=63)
    q, k_cache, table = args[0], args[1], args[2]
    q_scale, k_scale = args[10], args[11]
    page_size = k_cache.shape[1]

    def column(col: int, k0: int, k1: int, scale: float) -> None:
        page = int(table[0, col // page_size])
        k_cache[page, col % page_size, 0, :] = 0
        k_cache[page, col % page_size, 0, 0] = k0
        k_cache[page, col % page_size, 0, 1] = k1
        k_scale[page, col % page_size, 0] = scale

    q.fill_(0)
    q_scale.fill_(0)
    q[0, 0, 0], q[0, 0, 1] = 127, 126
    q_scale[0, 0] = 0.01
    for col in range(511):  # well above the boundary
        column(col, 2, -2, 1.0)
    column(511, -126, 127, 1.0)  # exact score 0
    column(512, 1, -1, 1.0)  # exact score 0.01
    for col in range(513, 1025):  # strictly between 0 and 0.01
        column(col, 1, -1, 0.5)

    out = args[8]
    out.fill_(-1)
    assert op(*args) is None
    got = set(out[0][out[0] >= 0].tolist())
    assert len(got) == _ASCEND_BLOCK_TOPK
    # By construction the top-512 is the 511 high columns plus B; A (exact 0)
    # only enters if the score of the cancelling dot is perturbed.
    assert set(range(511)) <= got
    assert 512 in got and 511 not in got  # B (0.01) must beat A (0)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int8_extreme_scales():
    # The int8 contract is an exact int32 dot followed by an fp32 dequant, so
    # the scales themselves are fp16 but their *products with q* may leave the
    # fp16 range: 127 * 1024 = 130048 > 65504 turns inf in fp16, and 127 * 1e-4
    # collapses to subnormals.  A pre-dequantised fp16 path loses those rows.
    args, capacity = ascend_make_inputs((4096, 2048), dql=8, int8=True, seed=61)
    q_scale, k_scale = args[10], args[11]
    heads = q_scale.shape[1]
    q_scale[0, :] = torch.tensor(
        [1024.0, 1e-4, 1.0, 0.5][:heads], dtype=q_scale.dtype, device=q_scale.device
    )
    k_scale[0, :, :] = 1e-3
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not _IS_ASCEND, reason="imports the Ascend implementation")
def test_ascend_prefill_skew_guard_boundaries(monkeypatch):
    # The short-request fallback fires only for a *skewed* batch: requests >= 8,
    # avg < 4*group_rows, and max_query_len > 8*avg.  Check the strict edges on
    # the host (the predicate's only device touch is `_score_block_n`; the q
    # values are never read).
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    monkeypatch.setattr(mod, "_score_block_n", lambda *a: 192)
    monkeypatch.setattr(mod, "_SCORE_GROUP_OK", True)

    def route(rows, requests, max_query_len, group_rows, dtype=torch.bfloat16):
        q = torch.empty((rows, 4, 128), dtype=dtype)
        cache = torch.empty((1, 192, 1, 128), dtype=dtype)
        table = torch.empty((requests, 1), dtype=torch.int32)
        return mod._would_group(
            q,
            cache,
            table,
            2048,
            rows,
            max_query_len,
            False,
            group_rows,
            requests=requests,
        )

    g = 64
    # avg == 4*g exactly is not "fewer", so the batch still packs.
    assert route(8 * 256, 8, 256, g)
    # Fewer than eight requests never takes the fallback.
    assert route(7 * 255, 7, 255, g)
    # max == 8*avg exactly is not "dominates", so it packs...
    assert route(8 * 255, 8, 2040, g)
    # ...one row above does not.
    assert not route(8 * 255, 8, 2041, g)
    # Integer division floors the average: 511 // 8 = 63, 8*63 = 504 < 511.
    assert not route(8 * 64 - 1, 8, 511, g)
    # The compact trace mix: 3200 rows next to 52 x 96 (53 requests, 154 avg).
    assert not route(3200 + 96 * 52, 53, 3200, g)
    # Uniform 96-row requests pack.
    assert route(96 * 16, 16, 96, g)
    # The tile floor is dtype-specific: 32 rows is one bf16 tile but shorter
    # than the fixed 64-row int8 tile, so only bf16 packs here.
    assert mod._group_rows_for_dtype(torch.int8, 32) == 64
    assert mod._group_rows_for_dtype(torch.bfloat16, 32) == 32
    assert route(16 * 32, 16, 32, 32, torch.bfloat16)
    assert not route(16 * 32, 16, 32, 64, torch.int8)
    # int8 also needs 512 rows (eight tiles) to amortise the packed tile.
    assert not route(8 * 63, 8, 63, g, torch.int8)
    assert route(8 * 64, 8, 64, g, torch.int8)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not _IS_ASCEND, reason="imports the Ascend implementation")
def test_ascend_prefill_logits_budget_alignment(monkeypatch):
    # Default chunk rows are derived from the logits budget in elements and
    # aligned down to the 64-row bucket, so every default width hits the cache;
    # an oversized request must not evict a usable entry; two pipeline slots
    # both fit the budget.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    monkeypatch.setattr(mod, "_stream_key", lambda: ("cpu",))
    monkeypatch.setattr(mod, "_LOGITS_CACHE", {})
    monkeypatch.setattr(
        mod, "_LOGITS_STATS", {"hit": 0, "new": 0, "evict_all": 0, "uncached": 0}
    )
    dev = torch.device("cpu")
    for width in (16896, 8512, 29696, 32768):
        mod._LOGITS_CACHE.clear()
        mod._LOGITS_STATS.update(hit=0, new=0, evict_all=0, uncached=0)
        max_rows = mod._LOGITS_BUDGET // width
        rows = max(1, (max_rows // 64) * 64)
        first = mod._get_logits(rows, width, dev, 0)
        assert mod._get_logits(rows, width, dev, 0) is first
        st = mod._logits_stats()
        assert st["hit"] == 1 and st["uncached"] == 0, (width, st)
        assert mod._scratch_rows(rows) * width <= mod._LOGITS_BUDGET

    mod._LOGITS_CACHE.clear()
    mod._LOGITS_STATS.update(hit=0, new=0, evict_all=0, uncached=0)
    mod._get_logits(100, 8192, dev, 0)
    assert len(mod._LOGITS_CACHE) == 1
    mod._get_logits(1400, 16896, dev, 0)  # > budget: uncached, no trim
    st = mod._logits_stats()
    assert len(mod._LOGITS_CACHE) == 1 and st["evict_all"] == 0 and st["uncached"] == 1

    mod._LOGITS_CACHE.clear()
    mod._LOGITS_STATS.update(hit=0, new=0, evict_all=0, uncached=0)
    half = ((mod._LOGITS_BUDGET // 2) // 16896 // 64) * 64
    mod._get_logits(half, 16896, dev, 0, 0)
    mod._get_logits(half, 16896, dev, 0, 1)
    st = mod._logits_stats()
    assert len(mod._LOGITS_CACHE) == 2
    assert st["evict_all"] == 0 and st["uncached"] == 0


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not _IS_ASCEND, reason="imports the Ascend implementation")
def test_ascend_prefill_workspace_caps(monkeypatch):
    # persistent_topk batches rows past Bmax=1638 (row_offset), so the QSA
    # workspace is capped there; the seg-sort gate shares the props pool budget.
    import importlib
    from collections import OrderedDict

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    monkeypatch.setattr(mod, "_stream_key", lambda: ("cpu",))
    monkeypatch.setattr(mod, "_SCRATCH", OrderedDict())
    monkeypatch.setattr(mod, "_SCRATCH_BYTES", 0)
    ws = mod._get_topk_workspace(torch.device("cpu"), 4300)
    assert ws.numel() == mod._TOPK_WS_MAX_ROWS * mod._TOPK_WS_BYTES_PER_ROW
    assert mod._TOPK_WS_MAX_ROWS == 1638
    assert mod._QSA_SEGSORT_BYTES == mod._PROPS_BUDGET
    assert not mod._qsa_can_direct(8192, 16896, 512)
    assert mod._qsa_can_direct(1303, 16896, 512)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_default_chunk_buckets_fit(monkeypatch):
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    seen = []
    original_score = mod._score

    def spy(*a, **k):
        out = k.get("output", a[5])
        seen.append((int(out.shape[0]), int(out.shape[1])))
        return original_score(*a, **k)

    monkeypatch.setattr(mod, "_score", spy)
    args, _ = ascend_make_inputs([16896], dql=1303, seed=111)
    assert op(*args) is None
    assert seen and seen[0][0] % 64 == 0
    assert seen[0][0] * seen[0][1] <= mod._LOGITS_BUDGET


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("width", [16384, 20480, 24576, 28672, 29696, 32768])
def test_ascend_prefill_segsort_wide_segments(width):
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill"
    )
    rows = 70
    g = torch.Generator(device=_ASCEND_DEVICE).manual_seed(1)
    logits = torch.randn((rows, width), generator=g, device=_ASCEND_DEVICE)
    lengths = torch.tensor(
        [100, 512, 513, 4096, 4097, width] + [width - 37] * (rows - 6),
        dtype=torch.int32,
        device=_ASCEND_DEVICE,
    )
    lengths = torch.clamp(lengths, max=width)
    starts = torch.zeros(rows, dtype=torch.int32, device=_ASCEND_DEVICE)
    out = torch.full((rows, 512), -1, dtype=torch.int32, device=_ASCEND_DEVICE)
    mod._run_segsort_route(logits, starts, lengths, out, rows, width, 512, width)
    for i in range(rows):
        n = int(lengths[i])
        if n <= 512:
            expected = torch.arange(n, dtype=torch.int32, device=_ASCEND_DEVICE)
            assert torch.equal(out[i, :n], expected)
            assert bool((out[i, n:] == -1).all())
        else:
            ref = torch.topk(logits[i, :n], 512).indices.to(torch.int32)
            assert torch.equal(torch.sort(out[i]).values, torch.sort(ref).values)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_radix_batches_rows_above_workspace():
    # width=1024 is below the seg-sort range -> persistent_topk; 1700 rows
    # exceeds the 1638-row radix batch, so the shared op must loop with the
    # row_offset phase and a capped workspace.
    args, capacity = ascend_make_inputs([1024], dql=1700, seed=113)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_select_all_above_grid_limit():
    # width <= block_topk takes the select-all fast path; >65535 rows used to
    # exceed Ascend's coreDim limit.  The kernel strides rows with a capped grid.
    args, capacity = ascend_make_inputs([256], dql=65536, seed=115)
    assert op(*args) is None
    out = args[8]
    n = min(256, capacity)
    cols = torch.arange(512, dtype=torch.int32, device=_ASCEND_DEVICE)
    expected = torch.where(cols < n, cols, torch.full_like(cols, -1))
    assert bool((out == expected[None, :]).all())


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("width", [16896, 8512, 29696])
def test_ascend_prefill_default_logits_cache_hits(monkeypatch, width):
    # The default chunk is aligned down to the 64-row bucket, so consecutive
    # calls on the same width hit the logits cache instead of allocating an
    # oversized uncached buffer every time.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    monkeypatch.setattr(mod, "_LOGITS_CACHE", {})
    monkeypatch.setattr(
        mod, "_LOGITS_STATS", {"hit": 0, "new": 0, "evict_all": 0, "uncached": 0}
    )
    chunk = max(1, (mod._LOGITS_BUDGET // width // 64) * 64)
    args, _ = ascend_make_inputs([width], dql=min(chunk + 1, 2600), seed=117)
    assert op(*args) is None
    assert op(*args) is None
    st = mod._logits_stats()
    assert st["hit"] >= 1 and st["uncached"] == 0, (width, st)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_radix_trivial_grid_limit():
    # Rows above 65535 used to exceed Ascend's coreDim in the trivial-row
    # fill kernel; it now strides rows with a capped grid.
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.persistent_topk"
    )
    rows = 65536
    lengths = torch.full((rows,), 100, dtype=torch.int32, device=_ASCEND_DEVICE)
    out = torch.full((rows, 512), -7, dtype=torch.int32, device=_ASCEND_DEVICE)
    mod._radix_hist_trivial_all[(min(rows, 65535),)](
        lengths, out, rows, 512, 1, TOPK=512, BLOCK=mod._BLOCK
    )
    torch.npu.synchronize()
    cols = torch.arange(512, dtype=torch.int32, device=_ASCEND_DEVICE)
    expected = torch.where(cols < 100, cols, torch.full_like(cols, -1))
    assert bool((out == expected[None, :]).all())


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_decode_reuse_warns_once(monkeypatch):
    # The branch may ship without the decode op; the import is attempted once
    # and disables the reuse instead of warning on every call.
    import importlib
    import sys

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    monkeypatch.setitem(
        sys.modules,
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode",
        None,
    )
    monkeypatch.setattr(mod, "_QSA_REUSE_DECODE", True)
    monkeypatch.setattr(mod, "_DECODE_OP", None)
    monkeypatch.setattr(mod, "_DECODE_IMPORT_TRIED", False)
    rows = 8
    q = torch.randn((rows, 4, 128), device=_ASCEND_DEVICE, dtype=torch.bfloat16)
    table = torch.arange(rows * 80, device=_ASCEND_DEVICE, dtype=torch.int32).view(
        rows, 80
    )
    starts = torch.arange(rows + 1, device=_ASCEND_DEVICE, dtype=torch.int32)
    vis = torch.full((rows,), 15360, dtype=torch.int32, device=_ASCEND_DEVICE)
    out = torch.empty((rows, 512), dtype=torch.int32, device=_ASCEND_DEVICE)
    k_cache = torch.randn(
        (rows * 80, 192, 1, 128), device=_ASCEND_DEVICE, dtype=torch.bfloat16
    )
    counts = []
    for _ in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert (
                op(q, k_cache, table, starts, vis, 2048, 4, 1, out, 15360 * 4) is None
            )
            counts.append(sum("decode-grouped reuse" in str(w.message) for w in caught))
    assert counts == [1, 0], counts
    assert not mod._QSA_REUSE_DECODE


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not _IS_ASCEND, reason="imports the Ascend implementation")
def test_ascend_prefill_invalid_env_falls_back():
    # A malformed workspace/group env must not break importing the package.
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["FLAGGEMS_QSA_WORKSPACE_MB"] = "invalid"
    env["FLAGGEMS_QSA_GROUP_ROWS"] = "invalid"
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    code = (
        "import flaggems_vllm, importlib; "
        "m = importlib.import_module("
        "'flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill'); "
        "print(m._WORKSPACE_MB, m._SCORE_GROUP_ROWS)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-500:]
    assert result.stdout.strip().splitlines()[-1] == "168 64", result.stdout


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not _IS_ASCEND, reason="imports the Ascend implementation")
def test_ascend_prefill_props_pool_evicts_same_stream(monkeypatch):
    import importlib
    from collections import OrderedDict

    tk = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill"
    )
    monkeypatch.setattr(tk, "_PROPS_CACHE", OrderedDict())
    monkeypatch.setattr(tk, "_PROPS_BYTES", 0)
    monkeypatch.setattr(tk, "_PROPS_BUDGET", 6 * 1024 * 1024)
    stream = ["s1"]
    monkeypatch.setattr(
        tk.torch.npu, "current_stream", lambda: stream[0], raising=False
    )
    dev = torch.device("cpu")
    tk._props_buffer(1024, 1, 512, dev)  # 4 MiB
    assert tk._PROPS_BYTES == 4 * 1024 * 1024
    tk._props_buffer(1280, 1, 512, dev)  # 5 MiB: evicts the same-stream entry
    assert tk._PROPS_BYTES == 5 * 1024 * 1024
    assert len(tk._PROPS_CACHE) == 1
    stream[0] = "s2"
    tk._props_buffer(1280, 1, 512, dev)  # 5 MiB: s1 is untouched -> uncached
    assert tk._PROPS_BYTES == 5 * 1024 * 1024
    assert len(tk._PROPS_CACHE) == 1

    # An oversized request must not evict anything.
    tk._PROPS_CACHE.clear()
    tk._PROPS_BYTES = 0
    stream[0] = "s1"
    tk._props_buffer(1024, 1, 512, dev)  # 4 MiB
    tk._props_buffer(2048, 1, 512, dev)  # 8 MiB > 6 MiB budget: uncached
    assert tk._PROPS_BYTES == 4 * 1024 * 1024
    assert len(tk._PROPS_CACHE) == 1

    # Another stream's occupancy can make a same-stream eviction futile; the
    # existing entries must stay put.
    tk._PROPS_CACHE.clear()
    tk._PROPS_BYTES = 0
    stream[0] = "s1"
    tk._props_buffer(768, 1, 512, dev)  # 3 MiB on s1
    stream[0] = "s2"
    tk._props_buffer(768, 1, 512, dev)  # 3 MiB on s2 (budget now full)
    stream[0] = "s1"
    tk._props_buffer(1024, 1, 512, dev)  # 4 MiB: other=3, 3+4 > 6 -> uncached
    assert tk._PROPS_BYTES == 6 * 1024 * 1024
    assert len(tk._PROPS_CACHE) == 2


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_single_request_g32_tile(int8):
    # requests=1, rows=4096, width=1024 exercises the single-request large
    # chunk path: _SINGLE_PACKED_GROUP_ROWS=32 with 20 CTAs.
    args, capacity = ascend_make_inputs([1024], dql=4096, int8=int8, seed=123)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_large_row_topk_routes(monkeypatch):
    # >65535 rows: the top-k prefill entry splits rows, persistent_topk sends
    # the legacy segmerge case to the batched radix route, and the seg-sort
    # kernels stride their (row, segment) work in a second grid round.
    import importlib

    tk = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill"
    )
    ptk = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.persistent_topk"
    )
    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    rows, width, k = 65536, 1024, 512
    g = torch.Generator(device=_ASCEND_DEVICE).manual_seed(3)
    logits = torch.randn((rows, width), generator=g, device=_ASCEND_DEVICE)
    starts = torch.zeros(rows, dtype=torch.int32, device=_ASCEND_DEVICE)
    ends = torch.full((rows,), width, dtype=torch.int32, device=_ASCEND_DEVICE)
    probe_rows = (0, 1, 65534, 65535)

    def check(out):
        for i in probe_rows:
            ref = torch.topk(logits[i], k).indices.to(torch.int32)
            assert torch.equal(torch.sort(out[i]).values, torch.sort(ref).values), i

    out = torch.empty((rows, k), dtype=torch.int32, device=_ASCEND_DEVICE)
    tk.top_k_per_row_prefill(logits, starts, ends, out, rows, width, 1, k)
    check(out)

    out.fill_(-1)
    ws = mod._get_topk_workspace(_ASCEND_DEVICE, rows)
    ptk.persistent_topk(logits, ends, out, ws, k=k, max_seq_len=width)
    check(out)

    out.fill_(-1)
    tk._run_segsort_route(logits, starts, ends, out, rows, width, k, width)
    check(out)
