# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""KDA pre-WY benchmark against the existing KKT + triangular solve pipeline."""

import os
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from benchmark.base import Benchmark
from flaggems_vllm.ops.FLA.chunk_kda_fwd_intra import _chunk_kda_fwd_intra_reference
from tests.test_FLA.test_chunk_kda_fwd_intra import make_inputs, reference_tiles

# FLA serving shapes, a grouped-head workload, and packed/short boundary cases.
SHAPES = [
    (1, 8192, 96, 96, 128, 64),
    (2, 16384, 16, 16, 128, 64),
    (4, 2048, 16, 16, 128, 64),
    (4, 4096, 64, 64, 128, 64),
    (8, 2048, 32, 32, 256, 64),
    (8, 1024, 8, 8, 64, 64),
    (1, 64, 1, 1, 64, 64),
    (2, 1024, 2, 8, 128, 64),
    (1, 1000, 4, 4, 128, 64, 256, 244, 500),
    (1, 160, 2, 4, 60, 32, 31, 65, 64),
]


def baseline(q, k, gk, beta, scale, chunk_size=64, cu_seqlens=None, chunk_indices=None):
    return _chunk_kda_fwd_intra_reference(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
    )


def inputs_for_shape(shape, dtype):
    b, t, h, hv, k, bt, *lengths = shape
    return make_inputs(b, t, h, hv, k, dtype, bt, lengths or None)


class KDAIntraBenchmark(Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).resolve().parent / "core_shapes.yaml")
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_SHAPES = SHAPES
    DEFAULT_SHAPE_DESC = "B,T,H,HV,K,BT, optional packed sequence lengths"

    def set_more_shapes(self):
        return SHAPES

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            args, kwargs = inputs_for_shape(shape, dtype)
            ref = self.torch_op(*args, **kwargs)
            got = gems.chunk_kda_fwd_intra(*args, **kwargs)
            for out, expected in zip(got, ref):
                torch.testing.assert_close(out, expected, atol=0.003, rtol=0.03)
            reference_tiles(args, kwargs, got, sampled=True)
            yield (*args, kwargs)


@pytest.mark.chunk_kda_fwd_intra
def test_chunk_kda_fwd_intra_perf():
    ref = baseline
    root = os.environ.get("FLAGGEMS_KDA_FLA_ROOT")
    if root and gems.vendor_name == "ascend":
        from benchmark.kda_intra_fla_reference import FLA_COMMIT, resolve_fla_intra

        print(f"KDA baseline: FLA Ascend-Triton pre-WY source replay {FLA_COMMIT}")
        ref = resolve_fla_intra(root)
    else:
        print("KDA baseline: portable FlagGems-vllm KKT + solve_tril composition")
    bench = KDAIntraBenchmark(op_name="chunk_kda_fwd_intra", torch_op=ref)
    bench.set_gems(gems.chunk_kda_fwd_intra)
    bench.run()
