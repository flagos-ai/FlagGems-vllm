# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend performance test for ``fused_norm_rope``.

Shapes and inputs are reused verbatim from the H100 benchmark
(``benchmark/test_fused_norm_rope.py``): the same ``FusedNormRopeBenchmark``
class, ``make_inputs`` and ``core_shapes.yaml`` ``fused_norm_rope`` entries
(``[tokens, q_lora, 512, 64, 128]`` over tokens ``1/4/17/512/4096`` and
q_lora ``1536/2048``), so the Ascend shape list cannot drift from H100.

The comparison is the repository's equivalent-performance ("vs Base") column:
the Ascend kernel is timed locally and compared against the vLLM 0.32 H800
baseline under ``optest/data/op_vllm_perf_baseline.json``, normalised by this
chip's memory-bandwidth scaling factor. Run with::

    pytest benchmark/test_fused_norm_rope_ascend.py \
        --base-data /home/zhangbin/optest/data/op_vllm_perf_baseline.json

vLLM's CUDA kernel is not callable on Ascend, so ``torch_op`` resolves to
``None`` and only the equivalent comparison is reported.
"""

import pytest
import torch

import flaggems_vllm

try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except (ImportError, AttributeError):
    _NPU_AVAILABLE = False

# The H100 benchmark owns the shape list and the input builder. Importing it
# here keeps the Ascend shapes identical to H100 by construction.
from .test_fused_norm_rope import (  # noqa: E402
    FusedNormRopeBenchmark,
    vllm_fused_norm_rope,
)

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend" or not _NPU_AVAILABLE,
    reason="fused_norm_rope Ascend benchmark requires an available Ascend NPU",
)


@pytest.mark.fused_norm_rope
def test_perf_fused_norm_rope_ascend():
    """Default BF16 MLA-cache write path, H100 shapes."""
    bench = FusedNormRopeBenchmark(
        op_name="fused_norm_rope",
        torch_op=vllm_fused_norm_rope,
        gems_op=flaggems_vllm.fused_norm_rope,
        dtypes=[torch.bfloat16],
    )
    bench.base_variant = "bf16"
    bench.run()


@pytest.mark.fused_norm_rope
def test_perf_fused_norm_rope_ascend_fp8_cache():
    """Per-tensor FP8 MLA-cache path, H100 shapes."""
    bench = FusedNormRopeBenchmark(
        op_name="fused_norm_rope",
        torch_op=vllm_fused_norm_rope,
        gems_op=flaggems_vllm.fused_norm_rope,
        dtypes=[torch.bfloat16],
        mla_dtype="fp8",
    )
    bench.base_variant = "fp8"
    bench.run()
