# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm

from . import base, consts
from .conftest import Config


def reference(x, w, cs, pos):
    x = x.view(-1, 8, 128).float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1 + w.float())
    phase = cs[pos].float()
    c = phase[:, :32, None].transpose(1, 2)
    s = phase[:, 32:, None].transpose(1, 2)
    a, b = y[..., :32], y[..., 32:64]
    result = torch.cat((a * c - b * s, b * c + a * s, y[..., 64:]), -1).bfloat16()
    result[:, 6:] = x[:, 6:].bfloat16()
    return result.view(-1, 1024)


def candidate(x, w, cs, pos):
    x = x.clone()
    flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(
        x, w, w, cs, pos, 4, 2, 64, 1e-6
    )
    return x


class OperatorBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:]

    def set_shapes(self, shape_file_path=None):
        self.shapes = [1, 4, 64, 4096, 8192]
        self.shape_desc = "synthetic operator dimensions"

    def get_input_iter(self, dtype):
        for m in self.shapes:
            x = torch.randn((m, 1024), device=self.device, dtype=dtype)
            w = torch.randn((128,), device=self.device, dtype=dtype) * 0.1
            cs = torch.randn((max(m, 1), 64), device=self.device, dtype=dtype)
            pos = torch.arange(m, device=self.device, dtype=torch.int64)
            yield (x, w, cs, pos)


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(
    flaggems_vllm.vendor_name in ("nvidia", "metax", "thead", "hygon", "mthreads"),
    reason="Use the native or native-component cache benchmark",
)
def test_perf_fused_minimax_m3_qknorm_rope_kv_insert():
    bench = OperatorBenchmark(
        op_name="fused_minimax_m3_qknorm_rope_kv_insert",
        torch_op=reference,
        gems_op=candidate,
        dtypes=[torch.bfloat16],
    )
    bench.run()


class NativeCacheBenchmark(base.Benchmark):
    """Compare the same native and logical BF16 cache layouts, including reset."""

    native_op = None

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(t, 8, b) for t in (16, 128, 192, 256) for b in (16, 64)]
        if flaggems_vllm.vendor_name in ("thead", "hygon"):
            self.shapes += [(t, q, 16) for t in (512, 1024) for q in (8, 16)]
        if flaggems_vllm.vendor_name == "hygon":
            self.shapes += [(t, q, 16) for t in (1, 4, 4096) for q in (8, 16)]
        self.shape_desc = "T, Q heads, KV block size (KV1, index-Q1, D128, R64)"

    def get_input_iter(self, dtype):
        from benchmark.minimax_m3_cache_benchmark_utils import make_case, validate

        for t, heads, block in self.shapes:
            src, (na, no), (ga, go), expected = make_case(
                torch,
                t,
                block,
                (heads, 1, 1),
                self.device,
                "head-major",
                native_op=self.native_op,
            )
            self.torch_op(src, na, ga)
            self.gems_op(src, na, ga)
            validate("native vs CPU", no, expected)
            validate("FlagGems vs CPU", go, expected)
            self.base_variant = f"Q{heads}_B{block}"
            yield src, na, ga


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("nvidia", "metax", "thead", "hygon"),
    reason="NVIDIA, MetaX, T-Head or Hygon required",
)
def test_perf_native_minimax_m3_cache():
    from benchmark.minimax_m3_cache_benchmark_utils import native

    native_op = None
    if not Config.query:
        try:
            native_op = native()
        except (ImportError, OSError, NotImplementedError) as exc:
            pytest.skip(f"Native MiniMax baseline unavailable: {exc}")

    def run_native(src, na, ga):
        na[0].copy_(src)
        native_op(*na)

    def run_gems(src, na, ga):
        ga[0].copy_(src)
        flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*ga)

    bench = NativeCacheBenchmark(
        op_name="fused_minimax_m3_qknorm_rope_kv_insert",
        torch_op=run_native,
        gems_op=run_gems,
        dtypes=[torch.bfloat16],
    )
    bench.native_op = native_op
    bench.run()


class MthreadsComponentsBenchmark(NativeCacheBenchmark):
    """Compare the same cache payload with installed MUSA components."""

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (t, q, 16) for t in (1, 16, 128, 512, 1024, 4096) for q in (8, 16)
        ]
        self.shape_desc = "T, Q heads, KV block size (MUSA native components)"

    def get_input_iter(self, dtype):
        from benchmark.minimax_m3_cache_benchmark_utils import (
            make_case,
            mthreads_components,
            validate,
        )

        for t, heads, block in self.shapes:
            src, (na, no), (ga, go), expected = make_case(
                torch, t, block, (heads, 1, 1), self.device, "logical"
            )
            try:
                prepared = mthreads_components(na)
            except (ImportError, OSError, NotImplementedError) as exc:
                pytest.skip(f"MUSA native components unavailable: {exc}")
            self.torch_op(src, na, ga, prepared=prepared)
            self.gems_op(src, na, ga, prepared=prepared)
            validate("MUSA components vs CPU", no, expected)
            validate("FlagGems vs CPU", go, expected)
            self.base_variant = f"MUSA_components_Q{heads}_B{block}"
            yield src, na, ga, {"prepared": prepared}


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA required")
def test_perf_mthreads_minimax_m3_components():
    def run_native(src, na, ga, prepared):
        na[0].copy_(src)
        prepared()

    def run_gems(src, na, ga, prepared):
        ga[0].copy_(src)
        flaggems_vllm.fused_minimax_m3_qknorm_rope_kv_insert(*ga)

    MthreadsComponentsBenchmark(
        op_name="fused_minimax_m3_qknorm_rope_kv_insert",
        torch_op=run_native,
        gems_op=run_gems,
        dtypes=[torch.bfloat16],
    ).run()
