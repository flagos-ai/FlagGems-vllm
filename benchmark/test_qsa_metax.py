# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Production-contract QSA scorer, selector and sparse attention on C550.

Prefill reference: installed vLLM scoring kernel with the deployed MetaX
R16/N64/K16/stage1/warp4 schedule, using the same caller workspace and raw
scores. The pipeline retains the same deterministic TopK on both sides.
Attention reference: unchanged shared FlagGems kernel with explicit C550
resource-compatible M16/N16/warp2/stage1 geometry; this is labelled a
compatible-main comparison, not an executable unmodified default on C550.
Selector reference: portable Triton deterministic sort, not a vendor TopK
whose tie/short-row order differs. No private data or paths are required.
"""

import math
from importlib import util
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm as fgv
from flaggems_vllm.ops.deterministic_ragged_topk import (
    deterministic_ragged_topk as portable_topk,
)

from . import base

pytestmark = pytest.mark.skipif(
    fgv.vendor_name != "metax" or "C550" not in torch.cuda.get_device_name(),
    reason="C550 actual QSA contract",
)


class QsaBenchmark(base.GenericBenchmark):
    def __init__(self, *args, shapes, **kwargs):
        self.actual_shapes = shapes
        super().__init__(*args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = self.actual_shapes
        self.shape_desc = "actual QSA rows/requests/active compressed columns"


def indexer_inputs(shape, dtype, device):
    rows, requests, width = shape
    page = 264
    active = math.ceil(width / page)
    q = torch.randn(rows, 4, 128, device=device, dtype=dtype) * 0.1
    cache = (
        torch.randn(requests * active, page, 1, 128, device=device, dtype=dtype) * 0.1
    )
    table = torch.full((requests, 996), -1, device=device, dtype=torch.int32)
    table[:, :active] = torch.randperm(
        requests * active, device=device, dtype=torch.int32
    ).view(requests, active)
    per = rows // requests
    start = torch.arange(0, rows + 1, per, device=device, dtype=torch.int32) + 17
    # 30K active context: each request's last query sees width compressed keys.
    visible = torch.cat(
        [
            (torch.arange(30720 - per, 30720, device=device, dtype=torch.int32) + 1)
            // 4
            for _ in range(requests)
        ]
    ).clamp(max=width)
    workspace = torch.empty(rows * width, device=device, dtype=torch.float32)
    yield q, cache, table, start, visible, workspace, per, width, 0, rows


def native_scorer():
    module = base.import_vllm_benchmark_baseline(
        "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"
    )
    kernel = module._qsa_mqa_paged_prefill_kernel

    def score(q, k, pt, start, visible, workspace, max_query_len, width, offset, count):
        logits = workspace[: count * width].view(count, width)
        kernel[
            (
                pt.shape[0],
                triton.cdiv(min(count, max_query_len), 16),
                triton.cdiv(width, 1024),
            )
        ](
            q,
            k,
            pt,
            start,
            visible,
            logits,
            *q.stride()[:-1],
            *k.stride()[:2],
            pt.stride(0),
            width,
            count,
            offset,
            pt.shape[1],
            PAGE_SIZE=k.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            TILE_R=16,
            BLOCK_N=64,
            K_TILES=16,
            STAGES=1,
            num_warps=4,
        )
        return logits

    return score


@pytest.mark.qsa_prefill_logits
def test_qsa_prefill_logits():
    print(
        "baseline=installed vLLM scorer, deployed C550 geometry, unscaled caller-owned workspace"
    )
    QsaBenchmark(
        op_name="qsa_prefill_logits",
        torch_op=native_scorer(),
        gems_op=fgv.qsa_prefill_logits,
        input_fn=indexer_inputs,
        dtypes=[torch.bfloat16],
        shapes=[(6144, 1, 7680), (8192, 4, 7680)],
    ).run()


def selection_inputs(shape, dtype, device):
    for values in indexer_inputs(shape, dtype, device):
        yield (*values, torch.empty((shape[0], 512), device=device, dtype=torch.int32))


def selection(scorer):
    def invoke(*args):
        logits = scorer(*args[:-1])
        out = args[-1]
        offset, count = args[-3:-1]
        fgv.deterministic_ragged_topk(
            logits, args[4][offset : offset + count], out, 512
        )
        return out

    return invoke


@pytest.mark.qsa_prefill_logits
@pytest.mark.deterministic_ragged_topk
def test_qsa_prefill_selection_pipeline():
    print(
        "baseline=installed vLLM scorer plus unchanged deterministic QSA TopK; raw-score/visible-prefix ABI"
    )
    QsaBenchmark(
        op_name="qsa_prefill_logits_pipeline",
        torch_op=selection(native_scorer()),
        gems_op=selection(fgv.qsa_prefill_logits),
        input_fn=selection_inputs,
        dtypes=[torch.bfloat16],
        shapes=[(6144, 1, 7680), (8192, 4, 7680)],
    ).run()


def topk_inputs(shape, dtype, device):
    rows, columns = shape
    logits = torch.randn(rows, columns, device=device, dtype=torch.float32)
    lengths = torch.full((rows,), min(columns, 7680), device=device, dtype=torch.int32)
    out = torch.empty(rows, 512, device=device, dtype=torch.int32)
    yield logits, lengths, out, 512


@pytest.mark.deterministic_ragged_topk
def test_qsa_selector():
    print("baseline=portable Triton exact sort; short rows keep natural order")
    QsaBenchmark(
        op_name="deterministic_ragged_topk",
        torch_op=portable_topk,
        gems_op=fgv.deterministic_ragged_topk,
        input_fn=topk_inputs,
        dtypes=[torch.float32],
        shapes=[(8, 7680), (20, 7680), (128, 7680)],
    ).run()


_ATTENTION_CACHE = None


def attention_inputs(shape, dtype, device):
    rows, requests, _ = shape
    page = 1056
    active = 30
    global _ATTENTION_CACHE
    if _ATTENTION_CACHE is None:
        if torch.cuda.mem_get_info()[0] < 43 * 1024**3:
            pytest.skip("actual sparse-stride QSA benchmark needs 43 GiB free")
        _ATTENTION_CACHE = torch.empty_strided(
            (3494, page, 2, 1, 256),
            (5744640, 512, 256, 256, 1),
            device=device,
            dtype=dtype,
        )
    raw = _ATTENTION_CACHE
    physical = torch.randperm(3494, device=device)[: requests * active]
    data = (
        torch.randn(requests * active, page, 2, 1, 256, device=device, dtype=dtype)
        * 0.1
    )
    raw.index_copy_(0, physical, data)
    k, v = raw[:, :, 0], raw[:, :, 1]
    table = torch.full((requests, 996), -1, device=device, dtype=torch.int32)
    table[:, :active] = physical.to(torch.int32).view(requests, active)
    q = torch.randn(rows, 8, 256, device=device, dtype=dtype) * 0.1
    gate = torch.randn(rows, 8, 256, device=device, dtype=dtype)
    request = torch.arange(rows, device=device, dtype=torch.int32) % requests
    # Ordered four-token groups and three local tails, with per-row counts.
    generator = torch.Generator().manual_seed(901)
    index = torch.full((rows, 2052), -1, dtype=torch.int32)
    for r in range(rows):
        groups = torch.randperm(7680, generator=generator)[:512]
        index[r, :2048] = (groups[:, None] * 4 + torch.arange(4)).flatten()
        index[r, 2048:2051] = torch.tensor([30717, 30718, 30719])
        index[r, -1] = 2048 + r % 4
        index[r, int(index[r, -1]) : 2051] = -1
    indices = index.to(device)
    out = torch.empty_like(q)
    yield q, k, v, indices, table, request, rows > 64, {"out": out, "output_gate": gate}


def compatible_main():
    import importlib

    original = importlib.import_module(
        "flaggems_vllm.ops.qwen4.qsa_sparse_paged_attention"
    )
    spec = util.spec_from_file_location(
        "qsa_compatible_main_reference", Path(original.__file__)
    )
    reference = util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    reference._QSA_MIN_BLOCK_M = 16
    reference._QSA_HEURISTICS = {
        "NUM_SPLITS": lambda a: (
            8 if not a["use_prefill_config"] and a["num_rows"] in (20, 64) else 1
        ),
        "LAUNCH_CONFIG": lambda a: (16, 2, 1),
    }
    return reference.qsa_sparse_paged_attention


@pytest.mark.qsa_sparse_paged_attention
def test_qsa_attention_c550():
    print(
        "baseline=unchanged shared main kernel with explicit C550-compatible launch geometry; not original defaults"
    )
    QsaBenchmark(
        op_name="qsa_sparse_paged_attention",
        torch_op=compatible_main(),
        gems_op=fgv.qsa_sparse_paged_attention,
        input_fn=attention_inputs,
        dtypes=[torch.bfloat16],
        shapes=[(20, 20, 7680), (6144, 1, 7680), (8192, 4, 7680)],
    ).run()
