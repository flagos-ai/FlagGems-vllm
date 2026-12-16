# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Existing QSA entries on C550. References retain their pre-change kernels.

The external migration test also loads frozen original entry modules. These
public benchmarks retain the original score/TopK routes without new APIs.
Attention main requires an explicitly labelled C550-compatible launch policy.
"""

import importlib
from dataclasses import replace
from importlib import util
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm as fgv

from . import base

pytestmark = pytest.mark.skipif(
    fgv.vendor_name != "metax" or "C550" not in torch.cuda.get_device_name(),
    reason="C550 QSA",
)


class QsaBenchmark(base.GenericBenchmark):
    def __init__(self, *args, shapes, **kwargs):
        self.actual_shapes = shapes
        super().__init__(*args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = self.actual_shapes
        self.shape_desc = "QSA rows/requests/active compressed columns"


def decode_inputs(shape, dtype, device):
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


def original_decode(q, k, pt, lengths, topk, ratio, query_len, out):
    mod = importlib.import_module("flaggems_vllm.ops.qwen4.qsa_select_paged_decode")
    block_topk = mod._validate_inputs(
        mod._METAX_SPEC, q, k, pt, lengths, topk, ratio, query_len, out
    )
    mod._check_persistent_topk()
    logits = mod._score_impl(
        replace(mod._METAX_SPEC, name="MetaX-original"), q, k, pt, lengths, query_len
    )
    mod._persistent_topk_impl(logits, lengths, out, block_topk)


@pytest.mark.qsa_select_paged_decode
def test_qsa_decode_existing_entry():
    QsaBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=original_decode,
        gems_op=fgv.qsa_select_paged_decode,
        input_fn=decode_inputs,
        dtypes=[torch.bfloat16],
        shapes=[(1, 8192), (8, 8192), (20, 8192), (20, 262944)],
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
