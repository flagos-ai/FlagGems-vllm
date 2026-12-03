# SPDX-License-Identifier: Apache-2.0
"""Compare MetaX MegaMHC with the installed vllm-metax TileLang operator.

Run with ``--mode kernel`` for eager launches or ``--mode cudagraph`` for graph
replay. ``--level core`` covers 9 token counts and ``--level comprehensive``
covers 60.
"""

from functools import partial

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

from . import base
from .conftest import Config
from .consts import BenchLevel, BenchMode

CORE_TOKENS = (1, 24, 64, 128, 512, 1028, 2048, 3076, 16384)
COMPREHENSIVE_TOKENS = (
    1,
    2,
    4,
    8,
    16,
    *range(24, 257, 8),
    *range(272, 513, 16),
    1028,
    2048,
    3076,
    3805,
    4100,
    12991,
    13005,
    13021,
    16384,
)
SUPPORTED_MODES = (BenchMode.KERNEL, BenchMode.CUDAGRAPH)


def _native_operator():
    try:
        from vllm_metax.model_executor.kernels.mhc.tilelang import (
            mhc_fused_post_pre_tilelang,
        )
    except ImportError as error:
        raise RuntimeError(
            "The MegaMHC comparison requires vllm-metax with "
            "mhc_fused_post_pre_tilelang and its dependencies in this Python environment."
        ) from error
    return mhc_fused_post_pre_tilelang


def _candidate(x, residual, post, comb, fn, scale, base_value, norm, prepared):
    return flaggems_vllm.mega_mhc(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base_value,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        1,
        1,
        norm,
        1e-6,
        prepared=prepared,
    )


def _baseline(native, x, residual, post, comb, fn, scale, base_value, norm, prepared):
    del prepared
    return native(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base_value,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        1,
        1,
        norm,
        1e-6,
    )


class MetaxMegaMHCBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPE_DESC = "T"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = (
            COMPREHENSIVE_TOKENS
            if Config.bench_level is BenchLevel.COMPREHENSIVE
            else CORE_TOKENS
        )
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def get_input_iter(self, dtype):
        assert dtype is torch.bfloat16
        for tokens in self.shapes:
            generator = torch.Generator(device="cuda").manual_seed(20261111 + tokens)

            def randn(shape, tensor_dtype):
                return torch.randn(
                    shape, dtype=tensor_dtype, device="cuda", generator=generator
                )

            comb = torch.rand((tokens, 4, 4), device="cuda", generator=generator)
            for _ in range(3):
                comb /= comb.sum(-1, keepdim=True)
                comb /= comb.sum(-2, keepdim=True)
            values = (
                randn((tokens, 4096), torch.bfloat16),
                randn((tokens, 4, 4096), torch.bfloat16),
                randn((tokens, 4, 1), torch.float32).sigmoid_(),
                comb,
                randn((24, 16384), torch.float32).mul_(1e-2),
                randn((3,), torch.float32).mul_(0.1),
                randn((24,), torch.float32).mul_(0.1),
                randn((4096,), torch.float32).mul_(0.1).add_(1).bfloat16(),
            )
            prepared = flaggems_vllm.mega_mhc_prepare(values[4], max_decode_tokens=128)
            yield (*values, {"prepared": prepared})
            del values, prepared


@pytest.mark.megamhc(recommended_shapes=CORE_TOKENS, shape_desc="T")
def test_megamhc_metax():
    if flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available():
        pytest.skip("MegaMHC requires a MetaX C550")
    if not has_triton_tle():
        pytest.skip("MegaMHC requires a FlagTree build with TLE")
    if Config.mode not in SUPPORTED_MODES:
        pytest.skip("MegaMHC supports --mode kernel and --mode cudagraph")
    if torch.cuda.device_count() != 1:
        pytest.fail("Expose one MetaX C550 via CUDA_VISIBLE_DEVICES")
    benchmark = MetaxMegaMHCBenchmark(
        op_name="megamhc",
        torch_op=partial(_baseline, _native_operator()),
        gems_op=_candidate,
        dtypes=[torch.bfloat16],
    )
    benchmark.run()
