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

import inspect
import os
import sys
from functools import lru_cache, partial

# ruff: noqa: I001
os.environ["FLAGTREE_AABS"] = "0"

import pytest  # noqa: E402
import torch  # noqa: E402

import flaggems_vllm  # noqa: E402
from baseline.marlin_gemm import (  # noqa: E402
    DTYPES,
    GROUP_SIZE,
    MARLIN_GEMM_SHAPES,
    native,
    pack_flaggems_weights,
    pack_vllm_weights,
    quantize_uint4b8,
)
from benchmark.base import Benchmark  # noqa: E402
from benchmark.conftest import TEST_RESULTS  # noqa: E402
from flaggems_vllm.ops.marlin_gemm import UINT4B8_ID  # noqa: E402

marlin_gemm = flaggems_vllm.marlin_gemm
_marlin_gemm = sys.modules[marlin_gemm.__module__]._marlin_gemm

NATIVE_INT4_SHAPES = [
    (1, 512, 512),
    (16, 512, 1024),
    (64, 1024, 1024),
    (128, 2048, 2048),
]

IS_THEAD = flaggems_vllm.vendor_name == "thead"


def _has_marlin_cuda_kernel(name):
    return hasattr(
        torch.ops._C, name
    ) and torch._C._dispatch_has_kernel_for_dispatch_key(f"_C::{name}", "CUDA")


@lru_cache(maxsize=1)
def _native_marlin():
    if flaggems_vllm.vendor_name != "nvidia":
        return None, None, None
    try:
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new,
        )
        from vllm.scalar_type import scalar_types

        op = native()
    except (ImportError, OSError):
        return None, None, None
    if op is None or not all(
        _has_marlin_cuda_kernel(name) for name in ("marlin_gemm", "gptq_marlin_repack")
    ):
        return None, None, None
    return op, marlin_make_workspace_new, scalar_types


def _vllm_baseline_op(
    a, _, native_weights, b_scales, workspace, size_m, size_n, size_k, *, op, quant_type
):
    return op(
        a=a,
        c=None,
        b_q_weight=native_weights,
        b_bias=None,
        b_scales=b_scales,
        a_scales=None,
        global_scale=None,
        b_zeros=None,
        workspace=workspace,
        b_q_type=quant_type,
        size_m=size_m,
        size_n=size_n,
        size_k=size_k,
    )


def make_workspace(device):
    _, native_workspace, _ = _native_marlin()
    if native_workspace is not None:
        return native_workspace(torch.device(device), 4)
    props = flaggems_vllm.runtime.torch_device_fn.get_device_properties(device)
    cores = (
        getattr(props, "multi_processor_count", None)
        or getattr(props, "cube_core_num", None)
        or 64
    )
    return torch.zeros(cores * 4, dtype=torch.int32, device=device)


def _marlin_quantize_compat(helpers, w, quant_type, group_size):
    params = inspect.signature(helpers.marlin_quantize).parameters
    if "act_order" in params:
        return helpers.marlin_quantize(w, quant_type, group_size, False)
    return helpers.marlin_quantize(w, quant_type, group_size)


def _pack_thead_weights(codes):
    """Build the vLLM Marlin layout for the public T-Head entrypoint."""
    n, k = codes.shape
    tiles = codes.reshape(n // 64, 4, 2, 8, k // 16, 2, 4, 2)
    words = tiles.permute(4, 0, 3, 6, 1, 7, 2, 5).reshape(k // 16, n * 2, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=codes.device)
    return (words << shifts).sum(-1).to(torch.int32).contiguous()


class MarlinGemmBenchmark(Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = MARLIN_GEMM_SHAPES

    def get_input_iter(self, dtype):
        device = flaggems_vllm.runtime.device.name
        pack_weights = _pack_thead_weights if IS_THEAD else pack_flaggems_weights
        for m, n, k in self.shapes:
            q, scales = quantize_uint4b8(n, k, dtype, device)
            # Repack the same logical weights for the two nibble orders.
            weights = pack_weights(q)
            native_weights = pack_vllm_weights(q) if self.torch_op is not None else None
            a = torch.randn((m, k), dtype=dtype, device=device)
            workspace = make_workspace(device)
            yield a, weights, native_weights, scales, workspace, m, n, k

    def record_shapes(self, a, weights, _native_weights, scales, workspace, m, n, k):
        return {
            "baseline_key": [m, n, k],
            "a": list(a.shape),
            "b_q_weight": list(weights.shape),
            "b_scales": list(scales.shape),
        }


class NativeMarlinInt4Benchmark(Benchmark):
    def __init__(self, scheme, helpers, native_op, scalar_types):
        super().__init__(
            op_name="marlin_gemm",
            torch_op=native_op,
            dtypes=DTYPES,
        )
        self.scheme = scheme
        self.helpers = helpers
        self.scalar_types = scalar_types

    def set_shapes(self, shape_file_path=None):
        self.shapes = NATIVE_INT4_SHAPES

    def get_input_iter(self, dtype):
        device = flaggems_vllm.runtime.device.name
        for m, n, k in self.shapes:
            a = torch.randn((m, k), dtype=dtype, device=device)
            w = torch.randn((k, n), dtype=dtype, device=device)
            if self.scheme == "gptq":
                quant_type = self.scalar_types.uint4b8
                _, weights, scales, *_ = _marlin_quantize_compat(
                    self.helpers, w, quant_type, GROUP_SIZE
                )
                zeros = None
            else:
                quant_type = self.scalar_types.uint4
                _, weights, scales, zeros = self.helpers.awq_marlin_quantize(
                    w, quant_type, GROUP_SIZE
                )

            # Both implementations receive the same vLLM Marlin layout.
            yield (
                {
                    "a": a,
                    "c": None,
                    "b_q_weight": weights,
                    "b_bias": None,
                    "b_scales": scales,
                    "a_scales": None,
                    "global_scale": None,
                    "b_zeros": zeros,
                    "workspace": make_workspace(device),
                    "b_q_type": quant_type,
                    "size_m": m,
                    "size_n": n,
                    "size_k": k,
                    "use_fp32_reduce": True,
                },
            )

    def record_shapes(
        self, a, b_q_weight, b_scales, b_zeros, workspace, size_m, size_n, size_k, **_
    ):
        details = {
            "baseline_key": [size_m, size_n, size_k],
            "scheme": self.scheme,
            "a": list(a.shape),
            "b_q_weight": list(b_q_weight.shape),
            "b_scales": list(b_scales.shape),
        }
        if b_zeros is not None:
            details["b_zeros"] = list(b_zeros.shape)
        return details


@pytest.mark.marlin_gemm
@pytest.mark.parametrize("scheme", ["legacy", "gptq", "awq"])
def test_marlin_gemm(scheme):
    if (
        flaggems_vllm.device == "cpu"
        or not flaggems_vllm.runtime.torch_device_fn.is_available()
    ):
        pytest.skip("requires accelerator")
    native_op, _, scalar_types = _native_marlin()
    if scheme != "legacy":
        if flaggems_vllm.vendor_name != "nvidia" or native_op is None:
            pytest.skip("requires NVIDIA vLLM Marlin helpers and CUDA kernels")
        if scheme == "awq" and not _has_marlin_cuda_kernel("awq_marlin_repack"):
            pytest.skip("vLLM AWQ Marlin repack CUDA kernel unavailable")
        helpers = pytest.importorskip(
            "vllm.model_executor.layers.quantization.utils.marlin_utils_test"
        )
        bench = NativeMarlinInt4Benchmark(scheme, helpers, native_op, scalar_types)
        bench.set_gems(marlin_gemm)
        bench.run()
        return

    def gems_op(a, b_q_weight, _, b_scales, workspace, size_m, size_n, size_k):
        kwargs = dict(
            a=a,
            c=None,
            b_q_weight=b_q_weight,
            b_bias=None,
            b_scales=b_scales,
            a_scales=None,
            global_scale=None,
            b_zeros=None,
            workspace=workspace,
            b_q_type=UINT4B8_ID,
            size_m=size_m,
            size_n=size_n,
            size_k=size_k,
        )

        if IS_THEAD:
            return marlin_gemm(**kwargs)
        return _marlin_gemm(**kwargs, g_idx=None, perm=None)

    baseline_op = (
        partial(_vllm_baseline_op, op=native_op, quant_type=scalar_types.uint4b8)
        if native_op is not None
        else None
    )
    bench = MarlinGemmBenchmark(
        op_name="marlin_gemm",
        torch_op=baseline_op,
        dtypes=DTYPES,
    )
    bench.set_gems(gems_op)
    bench.run()

    for detail in TEST_RESULTS.get("marlin_gemm", {}).get("details", []):
        if any(row.get("latency_base") is None for row in detail["result"]):
            detail["native_baseline_skip_reason"] = (
                "No in-device Marlin baseline; use the fixed H800 data when available."
            )
