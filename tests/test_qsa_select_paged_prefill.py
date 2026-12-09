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
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flaggems_vllm

from . import conftest as cfg

op_module = import_module("flaggems_vllm.ops.qsa_select_paged_prefill")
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


def assert_selection(logits, visible, output, *, rtol=2e-4, atol=2e-3):
    """Check count, range, uniqueness, padding and the selected score multiset."""
    k = output.shape[1]
    lengths = visible.cpu().tolist()
    for row, length in enumerate(lengths):
        selected = output[row]
        valid = selected[selected >= 0].long()
        count = min(length, k)
        assert valid.numel() == count, (row, length, selected)
        assert (selected >= -1).all(), (row, selected)
        assert (valid < length).all(), (row, valid, length)
        assert valid.unique().numel() == count, (row, valid)
        assert (selected == -1).sum().item() == k - count
        if count:
            actual = logits[row, valid].sort().values
            expected = logits[row, :length].topk(count).values.sort().values
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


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
    for row, length in enumerate(visible.cpu().tolist()):
        count = min(length, actual.shape[1])
        a = actual[row][actual[row] >= 0].long()
        b = native[row][native[row] >= 0].long()
        assert a.numel() == b.numel() == count
        assert (actual[row] == -1).sum() == (native[row] == -1).sum()
        scores = logits[row]
        if dtype == torch.float8_e4m3fn:
            scores = scores / head_dim**0.5
        torch.testing.assert_close(
            scores[a].sort().values,
            scores[b].sort().values,
            rtol=1e-3 if dtype == torch.float8_e4m3fn else 2e-4,
            atol=1e-3 if dtype == torch.float8_e4m3fn else 2e-3,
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
        torch_select(*self.launch_args(output))
        return output

    def reference_scores(self):
        if self.fixture in ("upstream_prefill", "upstream_split", "no_complete_blocks"):
            return upstream_torch_logits(*self.score_args())
        return torch_logits(*self.score_args())


def _assert_matches(actual, expected, case) -> None:
    """Check selection values, valid counts, unique indices and -1 padding."""
    scores = case.reference_scores()
    dtype, dim = case.q.dtype, case.q.shape[-1]
    for output in (actual, expected):
        if case.fixture in ("upstream_prefill", "upstream_split", "no_complete_blocks"):
            assert_upstream_selection(
                scores, case.visible_blocks, output, dtype=dtype, head_dim=dim
            )
        else:
            fp8 = dtype == torch.float8_e4m3fn
            assert_selection(
                scores,
                case.visible_blocks,
                output,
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

# Keep functional coverage aligned with the independent benchmark scenarios.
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
            for name, queries, maximum, physical, columns in PERFORMANCE_SCENARIOS
        ],
    ]

DTYPES = [
    pytest.param(torch.bfloat16, id="bf16"),
    pytest.param(
        torch.float8_e4m3fn,
        id="fp8",
        marks=pytest.mark.skipif(
            flaggems_vllm.vendor_name
            not in ("nvidia", "mthreads", "metax", "thead", "hygon"),
            reason="FP8 selection is currently validated on NVIDIA, MThreads, and MetaX",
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
            not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (9, 0)
        )
    ),
    reason="Native vLLM QSA comparison requires NVIDIA, MThreads, or MetaX",
)
@pytest.mark.parametrize("settings", CASES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_qsa_select_paged_prefill_matches_vllm(
    accelerator, monkeypatch, settings, dtype, _ppu_caps
) -> None:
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
# two score-kernel block sizes (``width < 4096`` falls back to BLOCK_N=32, the
# 910B fast path needs ``4096 <= width <= 25600``), multi-token requests,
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
    visible=None,
    num_heads=_ASCEND_NUM_HEADS,
    int8=False,
    seed=0,
    max_pages=None,
    num_blocks=None,
):
    """Synthetic Ascend prefill batch; returns the 10 args and the capacity.

    ``contexts[r]`` is the number of compressed columns request ``r`` uses.
    """
    g = torch.Generator(device=_ASCEND_DEVICE).manual_seed(seed)
    rows = len(contexts) * dql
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
    starts = (
        torch.arange(len(contexts) + 1, device=_ASCEND_DEVICE, dtype=torch.int32) * dql
    )
    vis = torch.tensor(
        [min(c, capacity) for c in contexts] if visible is None else visible,
        device=_ASCEND_DEVICE,
        dtype=torch.int32,
    )
    vis = vis.repeat_interleave(dql).contiguous()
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
        dql,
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
    # 4096 <= width <= 25600 exercises the page-aligned BLOCK_N=256 kernel on 910B.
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
    # persistent_topk's radix route batches rows by workspace capacity and does
    # not offset later batches, so one call's workspace must hold every row.
    monkeypatch.setenv("FLAGGEMS_ASCEND_PTK_PATH", "radix")
    args, capacity = ascend_make_inputs((8192,) * 40, dql=2, seed=43)
    assert args[0].shape[0] > 64  # wide enough to leave the TLE segsort window
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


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
        assert stats["entries"] <= 8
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


_VENDOR_PREFILL_MODULES = {
    "ascend": "_ascend.ops.qsa_select_paged_prefill",
    "hygon": "_hygon.ops.qsa_select_paged_prefill",
    "metax": "_metax.ops.qsa_select_paged_prefill",
}


@pytest.mark.qsa_select_paged_prefill
def test_top_level_export():
    expected = _VENDOR_PREFILL_MODULES.get(flaggems_vllm.vendor_name)
    if expected:
        assert op is not op_module.qsa_select_paged_prefill
        assert op.__module__.endswith(expected)
    else:
        assert op is op_module.qsa_select_paged_prefill
    assert "qsa_select_paged_prefill" not in dict(
        getattr(flaggems_vllm, "_FULL_CONFIG", {})
    )
