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

import math

import pytest
import torch

import flaggems_vllm

from . import base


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


try:
    import vllm._custom_ops  # noqa: F401 - registers torch.ops._C on plugin platforms

    if flaggems_vllm.vendor_name == "metax":
        from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer_fallback import (
            qsa_select_paged_prefill as vendor_qsa,
        )
    elif flaggems_vllm.vendor_name == "hygon":
        vendor_qsa = _hygon_qsa_select_paged_prefill
    else:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
            qsa_select_paged_prefill as vendor_qsa,
        )

    _HAS_VENDOR = True
    _VENDOR_ERROR = ""
except Exception as exc:
    vendor_qsa = None
    _HAS_VENDOR = False
    _VENDOR_ERROR = f"{type(exc).__name__}: {exc}"


HEAD_DIM = 128
NUM_HEADS = 4
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO
PAGE_SIZE = 196

# name, query lengths, maximum sequence length, physical pages, table columns
QSA_PREFILL_SCENARIOS = [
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


def _to_dtype(value, dtype):
    if dtype == torch.float8_e4m3fn and flaggems_vllm.vendor_name == "metax":
        result = torch.empty(value.shape, dtype=dtype, device=value.device)
        result.copy_(value.cpu().to(dtype))
        return result
    return value.to(dtype)


def make_inputs(scenario, dtype, device, seed=20261121, page_size=PAGE_SIZE):
    _, query_lengths, max_seq_len, physical_pages, table_columns = scenario
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = sum(query_lengths)
    compressed_lengths = [
        (max_seq_len + COMPRESS_RATIO - 1) // COMPRESS_RATIO for _ in query_lengths
    ]
    pages_per_request = [
        (length + page_size - 1) // page_size for length in compressed_lengths
    ]
    if physical_pages is None:
        physical_pages = sum(pages_per_request)
    if table_columns is None:
        table_columns = max(pages_per_request)

    q = torch.randn(
        rows,
        NUM_HEADS,
        HEAD_DIM,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    k_cache = torch.randn(
        physical_pages,
        page_size,
        1,
        HEAD_DIM,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    if dtype == torch.int8:
        # Ascend int8 variant: quantized q/k plus the per-token-head and
        # per-column dequant scales the operator contract requires.
        q = (q * 32).round().clamp(-127, 127).to(torch.int8)
        k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
        q_scale = (
            torch.rand(rows, NUM_HEADS, generator=generator, device=device) * 0.01
            + 0.001
        ).to(torch.float16)
        k_scale = (
            torch.rand(physical_pages, page_size, 1, generator=generator, device=device)
            * 0.01
            + 0.001
        ).to(torch.float16)
        scales = (q_scale, k_scale)
    else:
        q = _to_dtype(q, dtype)
        k_cache = _to_dtype(k_cache, dtype)
        scales = ()

    page_order = torch.randperm(physical_pages, generator=generator, device=device)
    page_table = torch.full(
        (len(query_lengths), table_columns), -1, dtype=torch.int32, device=device
    )
    cursor = 0
    for request, count in enumerate(pages_per_request):
        page_table[request, :count] = page_order[cursor : cursor + count]
        cursor += count

    starts = [0]
    visible_parts = []
    for query_len in query_lengths:
        starts.append(starts[-1] + query_len)
        prefix_len = max_seq_len - query_len
        visible_parts.append(
            torch.arange(
                prefix_len + 1,
                prefix_len + query_len + 1,
                dtype=torch.int32,
                device=device,
            )
            // COMPRESS_RATIO
        )
    query_start_loc = torch.tensor(starts, dtype=torch.int32, device=device)
    visible_blocks = torch.cat(visible_parts)
    block_indices = torch.empty((rows, BLOCK_TOPK), dtype=torch.int32, device=device)
    return (
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        TOKEN_TOPK,
        COMPRESS_RATIO,
        max(query_lengths),
        block_indices,
        max_seq_len,
        *scales,
    )


class QsaSelectPagedPrefillBenchmark(base.Benchmark):
    #: Cache page width; the Ascend subclass overrides it with 192.
    page_size = PAGE_SIZE

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = QSA_PREFILL_SCENARIOS
        self.shape_desc = (
            "name, query lengths, maximum sequence length, physical pages, "
            f"table columns (H=4, D=128, page={self.page_size}, block_topk=512)"
        )

    def get_input_iter(self, dtype):
        for scenario in self.shapes:
            yield make_inputs(scenario, dtype, self.device, page_size=self.page_size)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(
    not _HAS_VENDOR,
    reason=f"requires the vendor vLLM baseline: {_VENDOR_ERROR}".rstrip(": "),
)
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU benchmark scenarios; the Ascend cases are below",
)
def test_qsa_select_paged_prefill_perf_bf16():
    bench = QsaSelectPagedPrefillBenchmark(
        op_name="qsa_select_paged_prefill",
        torch_op=vendor_qsa,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_prefill)
    bench.run()


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(
    not _HAS_VENDOR,
    reason=f"requires the vendor vLLM baseline: {_VENDOR_ERROR}".rstrip(": "),
)
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU benchmark scenarios; the Ascend cases are below",
)
@pytest.mark.skipif(
    flaggems_vllm.vendor_name == "nvidia"
    and (not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0)),
    reason="FP8 benchmark requires NVIDIA SM90+ fp8 dot support",
)
@pytest.mark.skipif(
    flaggems_vllm.vendor_name == "metax",
    reason="MetaX vllm_metax FP8 baseline mma_kernel cannot compile",
)
@pytest.mark.skipif(
    flaggems_vllm.vendor_name == "hygon",
    reason="Hygon FP8 QSA prefill benchmark is skipped",
)
@pytest.mark.skipif(
    flaggems_vllm.vendor_name == "thead",
    reason="T-Head PPU has no FP8 QSA prefill tests",
)
def test_qsa_select_paged_prefill_perf_fp8():
    bench = QsaSelectPagedPrefillBenchmark(
        op_name="qsa_select_paged_prefill",
        torch_op=vendor_qsa,
        dtypes=[torch.float8_e4m3fn],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_prefill)
    bench.run()


# ---------------------------------------------------------------------------
# CANN lightning-indexer baseline (Ascend)
#
# The harness reports SpeedUp = baseline / gems, so the baseline has to be the
# vendor's fused op: ``npu_lightning_indexer`` (bf16) or
# ``npu_quant_lightning_indexer`` (int8, quantized q/K with explicit scales and
# the 64-head padding that op requires), called the way vllm-ascend's
# lightning_indexer model code calls it.  It lives next to its only caller
# instead of in a helper module; ``torch_npu`` is imported inside the functions
# so this file still imports on the non-NPU backends (the two tests below are
# NPU-gated).
# ---------------------------------------------------------------------------
_CANN_PADDED_HEADS_INT8 = 64


def _cann_row_block_table(page_table, rows, decode_query_len):
    if decode_query_len == 1:
        return page_table
    token_to_req = (
        torch.arange(rows, device=page_table.device, dtype=torch.int64)
        // decode_query_len
    )
    return page_table[token_to_req]


def _cann_check_contract(k_cache, page_table, block_topk):
    page_size = k_cache.shape[1]
    if page_size % 16 != 0:
        raise ValueError(
            f"CANN lightning indexer requires page_size % 16 == 0, "
            f"got {page_size} (Ascend QSA deployments use 192)"
        )
    if k_cache.shape[2] != 1 or k_cache.shape[3] != 128:
        raise ValueError(
            f"CANN lightning indexer requires a [pages, ps, 1, 128] cache, "
            f"got {tuple(k_cache.shape)}"
        )
    if not 1 <= block_topk <= 2048:
        raise ValueError(f"sparse_count must be in [1, 2048], got {block_topk}")
    if page_table.ndim != 2:
        raise ValueError("page_table must be two-dimensional")


def _cann_quant_indexer(
    q, q_scale, k_cache, k_scale, page_table, visible_blocks, block_topk, query_len
):
    import torch_npu  # noqa: F401  (registers the quant indexer op)

    rows, heads = q.shape[0], q.shape[1]
    if heads > _CANN_PADDED_HEADS_INT8:
        raise ValueError(f"CANN quant indexer supports at most 64 heads, got {heads}")
    score_weight = 1.0 / math.sqrt(q.shape[2])
    weights = torch.zeros(
        (rows, _CANN_PADDED_HEADS_INT8), dtype=torch.float16, device=q.device
    )
    weights[:, :heads] = score_weight
    if heads < _CANN_PADDED_HEADS_INT8:
        q_padded = torch.zeros(
            (rows, _CANN_PADDED_HEADS_INT8, q.shape[2]),
            dtype=q.dtype,
            device=q.device,
        )
        q_padded[:, :heads] = q
        scale_padded = torch.ones(
            (rows, _CANN_PADDED_HEADS_INT8), dtype=torch.float16, device=q.device
        )
        scale_padded[:, :heads] = q_scale.to(torch.float16)
    else:
        q_padded = q
        scale_padded = q_scale.to(torch.float16)

    groups = torch_npu.npu_quant_lightning_indexer(
        q_padded,
        k_cache,
        weights,
        scale_padded,
        k_scale.to(torch.float16),
        actual_seq_lengths_query=torch.arange(
            1, rows + 1, dtype=torch.int32, device=q.device
        ),
        actual_seq_lengths_key=visible_blocks,
        block_table=_cann_row_block_table(page_table, rows, query_len),
        query_quant_mode=0,
        key_quant_mode=0,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=block_topk,
        sparse_mode=0,
    )
    return groups.squeeze(1)


def _cann_packed_owners(query_start_loc, rows):
    """Row -> request index for packed prefill (offsets may start above zero)."""
    ends = (query_start_loc[1:] - query_start_loc[0]).to(torch.int64)
    row = torch.arange(rows, device=query_start_loc.device, dtype=torch.int64)
    owners = (row[:, None] >= ends[None, :]).sum(1)
    return owners.clamp_max(ends.numel() - 1)


def cann_qsa_select_paged_prefill(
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
    q_scale=None,
    k_scale=None,
) -> None:
    """CANN-op baseline with the (Ascend) ``qsa_select_paged_prefill`` contract.

    Every query row is scored against its request's physical pages with the
    row's own visible count; only the per-row block table differs from the
    decode baseline (packed requests come from ``query_start_loc``).  BF16
    routes to ``npu_lightning_indexer``; int8 (``q_scale`` [rows, heads],
    ``k_scale`` [pages, page_size, 1]) routes to
    ``npu_quant_lightning_indexer``.
    """
    del max_query_len, max_seq_len
    rows = q.shape[0]
    if rows == 0:
        return
    block_topk = token_topk // compress_ratio
    _cann_check_contract(k_cache, page_table, block_topk)
    owners = _cann_packed_owners(query_start_loc, rows)
    row_table = page_table.index_select(0, owners).contiguous()
    if q.dtype == torch.int8:
        if q_scale is None or k_scale is None:
            raise ValueError("int8 inputs require q_scale and k_scale")
        groups = _cann_quant_indexer(
            q, q_scale, k_cache, k_scale, row_table, visible_blocks, block_topk, 1
        )
        block_indices.copy_(groups)
        return
    import torch_npu  # noqa: F401

    weights = torch.full(
        (rows, q.shape[1]),
        1.0 / math.sqrt(q.shape[2]),
        dtype=torch.float32,
        device=q.device,
    )
    groups, _ = torch.ops.npu.npu_lightning_indexer.default(
        q,
        k_cache,
        weights,
        actual_seq_lengths_query=torch.arange(
            1, rows + 1, dtype=torch.int32, device=q.device
        ),
        actual_seq_lengths_key=visible_blocks,
        block_table=row_table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=block_topk,
        sparse_mode=0,
        pre_tokens=9223372036854775807,
        next_tokens=9223372036854775807,
        return_value=False,
    )
    block_indices.copy_(groups.squeeze(1))


# ---------------------------------------------------------------------------
# Ascend 910B coverage
# ---------------------------------------------------------------------------
ASCEND_PAGE_SIZE = 192
ASCEND_MAX_PAGES = 88
ASCEND_HEAD_DIM = 128
ASCEND_NUM_HEADS = 4
ASCEND_TOKEN_TOPK = 2048
ASCEND_COMPRESS_RATIO = 4
ASCEND_BLOCKS = 2712
ASCEND_BLOCK_TOPK = ASCEND_TOKEN_TOPK // ASCEND_COMPRESS_RATIO

# (num_requests, decode_query_len, compressed columns).  ``columns`` is bounded
# by the page-table capacity (88 * 192 = 16896 in the deployment trace).
ASCEND_CASES = [
    (1, 1, 8192),
    (1, 1, 16896),
    (8, 1, 8192),
    (8, 1, 16896),
    (32, 1, 8192),
    (32, 1, 16384),
    (64, 1, 8192),
    (64, 1, 16896),
    (128, 1, 8192),
    (128, 1, 16896),
    (256, 1, 8192),
    (256, 1, 16896),
    (512, 1, 8192),
    (512, 1, 16896),
    (64, 4, 8192),  # packed multi-token requests
    # Multi-token requests deep enough for the grouped (16-row) score tile.
    (16, 16, 8192),
    (16, 64, 8192),
    (8, 64, 16896),
]


def _ascend_inputs(config, dtype, device):
    num_requests, dql, columns = config
    rows = num_requests * dql
    capacity = ASCEND_MAX_PAGES * ASCEND_PAGE_SIZE
    columns = min(columns, capacity)
    q = torch.randn(
        rows, ASCEND_NUM_HEADS, ASCEND_HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        ASCEND_BLOCKS,
        ASCEND_PAGE_SIZE,
        1,
        ASCEND_HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
    )
    scales = ()
    if dtype == torch.int8:
        # Ascend int8 variant: quantized q/k plus CANN's per-token-head and
        # per-column dequant scales (fp16).
        q = (q * 32).round().clamp(-127, 127).to(torch.int8)
        k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
        q_scale = (torch.rand(rows, ASCEND_NUM_HEADS, device=device) * 0.01 + 0.001).to(
            torch.float16
        )
        k_scale = (
            torch.rand(ASCEND_BLOCKS, ASCEND_PAGE_SIZE, 1, device=device) * 0.01 + 0.001
        ).to(torch.float16)
        scales = (q_scale, k_scale)
    else:
        q = q.to(dtype)
        k_cache = k_cache.to(dtype)
    flat = torch.randperm(ASCEND_BLOCKS, device=device)
    entry = torch.arange(num_requests * ASCEND_MAX_PAGES, device=device)
    page_table = (
        flat[entry % ASCEND_BLOCKS].view(num_requests, ASCEND_MAX_PAGES).to(torch.int32)
    )
    starts = torch.arange(num_requests + 1, device=device, dtype=torch.int32) * dql
    low = max(ASCEND_BLOCK_TOPK + 1, columns // 2)
    visible = torch.randint(low, columns + 1, (rows,), device=device, dtype=torch.int32)
    block_indices = torch.empty(
        (rows, ASCEND_BLOCK_TOPK), dtype=torch.int32, device=device
    )
    return (
        q,
        k_cache,
        page_table,
        starts,
        visible,
        ASCEND_TOKEN_TOPK,
        ASCEND_COMPRESS_RATIO,
        dql,
        block_indices,
        columns * ASCEND_COMPRESS_RATIO,
        *scales,
    )


class QsaSelectPagedPrefillAscendBenchmark(QsaSelectPagedPrefillBenchmark):
    page_size = ASCEND_PAGE_SIZE

    def set_shapes(self, shape_file_path=None):
        # The trace scenarios the other backends run, unchanged (page 192),
        # followed by the packed-request / shared-pool cases that exercise the
        # 16-row tile at small request lengths.
        self.shapes = list(QSA_PREFILL_SCENARIOS) + list(ASCEND_CASES)
        self.shape_desc = (
            "trace scenarios (name, query lengths, max seq len, pages, table "
            f"columns) + packed cases (requests, dql, columns), page={self.page_size}"
        )

    def get_input_iter(self, dtype):
        for config in self.shapes:
            if len(config) == 5:  # shared trace scenario
                yield make_inputs(config, dtype, self.device, page_size=self.page_size)
            else:  # (num_requests, decode_query_len, compressed_columns)
                yield _ascend_inputs(config, dtype, self.device)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend NPU required")
def test_qsa_select_paged_prefill_ascend_perf_bf16():
    bench = QsaSelectPagedPrefillAscendBenchmark(
        op_name="qsa_select_paged_prefill",
        torch_op=cann_qsa_select_paged_prefill,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_prefill)
    bench.run()


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend NPU required")
def test_qsa_select_paged_prefill_ascend_perf_int8():
    bench = QsaSelectPagedPrefillAscendBenchmark(
        op_name="qsa_select_paged_prefill",
        torch_op=cann_qsa_select_paged_prefill,
        dtypes=[torch.int8],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_prefill)
    bench.run()
