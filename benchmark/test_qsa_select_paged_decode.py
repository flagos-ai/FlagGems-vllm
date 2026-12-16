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
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import triton

import flaggems_vllm

from . import base


def _hygon_qsa_select_paged_decode(
    q,
    k_cache,
    page_table,
    visible_blocks,
    token_topk,
    compress_ratio,
    decode_query_len,
    block_indices,
):
    rows = q.shape[0]
    requests = rows // decode_query_len
    token_to_req = torch.arange(
        requests, device=q.device, dtype=torch.int32
    ).repeat_interleave(decode_query_len)
    sequence_lengths = (
        visible_blocks.view(requests, decode_query_len).max(dim=1).values
        * compress_ratio
    ).to(torch.int32)
    query_positions = visible_blocks * compress_ratio - 1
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


def _ppu_device_capability(cls, device_id=0):
    from vllm.platforms.interface import DeviceCapability

    major, minor = torch.cuda.get_device_capability(device_id)
    return DeviceCapability(major=major, minor=minor)


try:
    if flaggems_vllm.vendor_name == "metax":
        from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer_fallback import (
            qsa_select_paged_decode as vllm_qsa_select_paged_decode,
        )
    elif flaggems_vllm.vendor_name == "hygon":
        from vllm.models.qwen4_exp.amd.ops.qsa import qsa_mqa_paged
        from vllm.platforms import current_platform

        current_platform.import_kernels()
        vllm_qsa_select_paged_decode = _hygon_qsa_select_paged_decode
    else:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
            qsa_select_paged_decode as vllm_qsa_select_paged_decode,
        )

    if flaggems_vllm.vendor_name == "thead":
        from vllm.platforms import current_platform

        assert current_platform.is_ppu(), "run PPU benchmarks with VLLM_PLUGINS=ppu"
        current_platform.import_kernels()
    _HAS_VLLM_QSA = True
    _VLLM_QSA_ERROR = ""
except Exception as exc:
    vllm_qsa_select_paged_decode = None
    _HAS_VLLM_QSA = False
    _VLLM_QSA_ERROR = f"{type(exc).__name__}: {exc}"


@pytest.fixture
def _scoped_ppu_device_capability():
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


HEAD_DIM = 128
NUM_HEADS = 4
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO
DECODE_QUERY_LEN = 1
PAGE_SIZE = 196
MAX_PAGES = 88
MIN_VISIBLE = 8192
COLUMNS = MAX_PAGES * PAGE_SIZE
NUM_BLOCKS_SHARED = 2712
NUM_BLOCKS_SMALL = 512
assert (
    COLUMNS > BLOCK_TOPK
), f"top-k degenerates into full selection: {COLUMNS=} <= {BLOCK_TOPK=}"


QSA_DECODE_SCENARIOS = [
    (1, NUM_BLOCKS_SHARED),
    (8, NUM_BLOCKS_SHARED),
    (32, NUM_BLOCKS_SHARED),
    (53, NUM_BLOCKS_SHARED),
    (56, NUM_BLOCKS_SHARED),
    (64, NUM_BLOCKS_SHARED),
    (128, NUM_BLOCKS_SHARED),
    (256, NUM_BLOCKS_SHARED),
    (320, NUM_BLOCKS_SHARED),
    (512, NUM_BLOCKS_SHARED),
    (32, NUM_BLOCKS_SMALL),
    (128, NUM_BLOCKS_SMALL),
    (256, NUM_BLOCKS_SMALL),
    (512, NUM_BLOCKS_SMALL),
]


def _to_dtype(value, dtype):
    if dtype == torch.float8_e4m3fn and flaggems_vllm.vendor_name == "metax":
        result = torch.empty(value.shape, dtype=dtype, device=value.device)
        result.copy_(value.cpu().to(dtype))
        return result
    return value.to(dtype)


class QsaSelectPagedDecodeBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = QSA_DECODE_SCENARIOS
        self.shape_desc = "num_requests, num_blocks (88x196 columns, block_topk=512)"

    def get_input_iter(self, dtype):
        for config in self.shapes:
            yield self.qsa_input_fn(config, dtype, self.device)

    def qsa_input_fn(self, config, dtype, device, seed=0, page_size=PAGE_SIZE):
        num_requests, num_blocks = config
        rows = num_requests * DECODE_QUERY_LEN
        columns = MAX_PAGES * page_size
        g = torch.Generator(device=device).manual_seed(seed)

        q = torch.randn(
            rows,
            NUM_HEADS,
            HEAD_DIM,
            generator=g,
            device=device,
            dtype=torch.bfloat16,
        )
        k_cache = torch.randn(
            num_blocks,
            page_size,
            1,
            HEAD_DIM,
            generator=g,
            device=device,
            dtype=torch.bfloat16,
        )
        scales = ()
        if dtype == torch.int8:
            q = (q * 32).round().clamp(-127, 127).to(torch.int8)
            k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
            q_scale = (
                torch.randn(rows, NUM_HEADS, generator=g, device=device).abs() * 0.01
                + 0.001
            ).to(torch.float16)
            k_scale = (
                torch.randn(num_blocks, page_size, 1, generator=g, device=device).abs()
                * 0.01
                + 0.001
            ).to(torch.float16)
            scales = (q_scale, k_scale)
        else:
            q = _to_dtype(q, dtype)
            k_cache = _to_dtype(k_cache, dtype)

        flat = torch.randperm(num_blocks, generator=g, device=device)
        entry_ids = torch.arange(num_requests * MAX_PAGES, device=device)
        page_table = (
            flat[entry_ids % num_blocks].view(num_requests, MAX_PAGES).to(torch.int32)
        )
        visible_blocks = torch.randint(
            MIN_VISIBLE,
            columns + 1,
            (rows,),
            generator=g,
            device=device,
            dtype=torch.int32,
        )
        block_indices = torch.empty(
            (rows, BLOCK_TOPK), dtype=torch.int32, device=device
        )
        return (
            q,
            k_cache,
            page_table,
            visible_blocks,
            TOKEN_TOPK,
            COMPRESS_RATIO,
            DECODE_QUERY_LEN,
            block_indices,
            *scales,
        )


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(
    not _HAS_VLLM_QSA,
    reason=f"requires the vendor vLLM baseline: {_VLLM_QSA_ERROR}".rstrip(": "),
)
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU benchmark; the Ascend cases are below",
)
def test_qsa_select_paged_decode_perf_bf16(_scoped_ppu_device_capability):
    bench = QsaSelectPagedDecodeBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=vllm_qsa_select_paged_decode,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_decode)
    bench.run()


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(
    not _HAS_VLLM_QSA,
    reason=f"requires the vendor vLLM baseline: {_VLLM_QSA_ERROR}".rstrip(": "),
)
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU benchmark; the Ascend cases are below",
)
def test_qsa_select_paged_decode_perf_fp8(_scoped_ppu_device_capability):
    bench = QsaSelectPagedDecodeBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=vllm_qsa_select_paged_decode,
        dtypes=[torch.float8_e4m3fn],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_decode)
    bench.run()


# ---------------------------------------------------------------------------
# Ascend 910B decode coverage
#
# Same operator contract and deployment shape trace (page 192, 88 table
# columns, 4 indexer heads, head_dim 128, token_topk 2048), bf16 and int8.
# The baseline is the vendor's fused indexer, inlined here: the harness
# reports SpeedUp = baseline / gems, so the denominator has to be the CANN op
# (``npu_lightning_indexer`` / ``npu_quant_lightning_indexer`` with its 64-head
# padding), called the way vllm-ascend's lightning_indexer model code calls it.
# ---------------------------------------------------------------------------
import math  # noqa: E402  (used by the inlined CANN baseline)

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


def _cann_bf16(q, k_cache, page_table, visible_blocks, block_topk, decode_query_len):
    import torch_npu  # noqa: F401  (registers torch.ops.npu)

    rows = q.shape[0]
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
        block_table=_cann_row_block_table(page_table, rows, decode_query_len),
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=block_topk,
        sparse_mode=0,
        pre_tokens=9223372036854775807,
        next_tokens=9223372036854775807,
        return_value=False,
    )
    return groups.squeeze(1)


def _cann_int8(
    q,
    q_scale,
    k_cache,
    k_scale,
    page_table,
    visible_blocks,
    block_topk,
    decode_query_len,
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
        block_table=_cann_row_block_table(page_table, rows, decode_query_len),
        query_quant_mode=0,
        key_quant_mode=0,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=block_topk,
        sparse_mode=0,
    )
    return groups.squeeze(1)


def cann_qsa_select_paged_decode(
    q,
    k_cache,
    page_table,
    visible_blocks,
    token_topk,
    compress_ratio,
    decode_query_len,
    block_indices,
    q_scale=None,
    k_scale=None,
) -> None:
    """CANN-op baseline with the (Ascend) qsa_select_paged_decode contract.

    bf16 inputs route to npu_lightning_indexer; int8 inputs (with q_scale
    [rows, heads] and k_scale [blocks, page_size, 1]) route to
    npu_quant_lightning_indexer with zero-weight head padding to 64.
    """
    rows = q.shape[0]
    if rows == 0:
        return
    block_topk = token_topk // compress_ratio
    _cann_check_contract(k_cache, page_table, block_topk)
    if q.dtype == torch.int8:
        if q_scale is None or k_scale is None:
            raise ValueError("int8 inputs require q_scale and k_scale")
        groups = _cann_int8(
            q,
            q_scale,
            k_cache,
            k_scale,
            page_table,
            visible_blocks,
            block_topk,
            decode_query_len,
        )
    else:
        groups = _cann_bf16(
            q,
            k_cache,
            page_table,
            visible_blocks,
            block_topk,
            decode_query_len,
        )
    block_indices.copy_(groups)


# vllm-ascend allocates the compressed cache with page_size=192 (the CANN
# lightning indexer requires a multiple of 16). The production scenarios and
# remaining input logic are shared with the other backends.
_ASCEND_PAGE_SIZE = 192


class QsaSelectPagedDecodeAscendBenchmark(QsaSelectPagedDecodeBenchmark):
    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        self.shape_desc = "num_requests, num_blocks (88x192 columns, block_topk=512)"

    def get_input_iter(self, dtype):
        for config in self.shapes:
            yield self.qsa_input_fn(
                config, dtype, self.device, page_size=_ASCEND_PAGE_SIZE
            )


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only benchmark")
def test_qsa_select_paged_decode_ascend_perf_bf16():
    bench = QsaSelectPagedDecodeAscendBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=cann_qsa_select_paged_decode,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_decode)
    bench.run()


# int8 (with dequant scales) is the Ascend stand-in for fp8, whose cast
# kernels are missing on torch_npu/910B.
@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only benchmark")
def test_qsa_select_paged_decode_ascend_perf_int8():
    bench = QsaSelectPagedDecodeAscendBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=cann_qsa_select_paged_decode,
        dtypes=[torch.int8],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_decode)
    bench.run()


def _c550_decode_inputs(shape, dtype, device):
    rows, width = shape
    q = torch.randn(rows, 4, 128, device=device, dtype=dtype) * 0.1
    k = torch.randn(32, 264, 1, 128, device=device, dtype=dtype) * 0.1
    pt = torch.full(
        (rows, triton.cdiv(width, 264)), -1, device=device, dtype=torch.int32
    )
    pt[:, :30] = torch.arange(30, device=device, dtype=torch.int32)
    lengths = torch.full((rows,), 7680, device=device, dtype=torch.int32)
    out = torch.empty(rows, 512, device=device, dtype=torch.int32)
    yield q, k, pt, lengths, 2048, 4, 1, out


def _original_c550_decode(q, k, pt, lengths, topk, ratio, query_len, out):
    mod = importlib.import_module("flaggems_vllm.ops.qwen4.qsa_select_paged_decode")
    block_topk = mod._validate_inputs(
        mod._METAX_SPEC, q, k, pt, lengths, topk, ratio, query_len, out
    )
    mod._check_persistent_topk()
    logits = mod._score_impl(
        replace(mod._METAX_SPEC, name="MetaX-original"), q, k, pt, lengths, query_len
    )
    mod._persistent_topk_impl(logits, lengths, out, block_topk)


class _C550DecodeEntryBenchmark(QsaSelectPagedDecodeBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1, 8192), (8, 8192), (20, 8192), (20, 262944)]
        self.shape_desc = "rows, compressed score capacity"

    def qsa_input_fn(self, config, dtype, device):
        return next(_c550_decode_inputs(config, dtype, device))


@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or "C550" not in torch.cuda.get_device_name(),
    reason="C550 production QSA layout",
)
@pytest.mark.qsa_select_paged_decode
def test_qsa_select_paged_decode_c550_entry():
    _C550DecodeEntryBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=_original_c550_decode,
        gems_op=flaggems_vllm.qsa_select_paged_decode,
        dtypes=[torch.bfloat16],
    ).run()
