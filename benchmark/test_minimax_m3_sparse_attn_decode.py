# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare strided paged K/V attention with a PyTorch selected-page baseline."""

import pytest

import flaggems_vllm

from .test_minimax_m3_sparse_attn_ascend import SparseBenchmark, _reference

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="requires Ascend BF16 paged K/V"
)


def _decode(q, cache, ids, table, cu, seq, prefix, rows, heads, scale, out):
    flaggems_vllm.minimax_m3_sparse_attn_decode(
        q, cache, ids, table, seq, heads, scale, out, rows
    )


@pytest.mark.minimax_m3_sparse_attn_decode
def test_ascend_decode():
    SparseBenchmark(
        op_name="minimax_m3_sparse_attn_decode", torch_op=_reference, gems_op=_decode
    ).run()
