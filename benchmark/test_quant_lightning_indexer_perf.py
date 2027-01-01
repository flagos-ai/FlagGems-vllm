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

"""29-case LLM inference performance benchmark for Quant LightningIndexer.

Executable dual-platform baseline wrappers live in
``tests/test_quant_lightning_indexer.py`` (``ascend_native_baseline`` and
``torch_reference_baseline``).
"""

# Baseline provenance:
# - Ascend: vllm-ascend native AscendC op ``torch.ops._C_ascend.npu_vllm_quant_lightning_indexer``
#   (CANN 9.1.0), aligned with sgl-kernel-npu@60c6762119af841895ec6197af5adff3aa465b37:
#   https://github.com/sgl-project/sgl-kernel-npu/blob/60c6762119af841895ec6197af5adff3aa465b37/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/quant_lightning_indexer.py#L14  # noqa: E501
#   Falls back cleanly to device-side PyTorch ``torch_reference_baseline`` when the
#   vllm-ascend native op is unavailable.
# - Hygon: device-side PyTorch composed golden ``torch_reference_baseline``
#   (``portable_reference`` + ``adapt_output`` using ``torch._int_mm``, FP16 DEQF16
#   rounding, ``torch.topk``, and 4x KPool expansion + tail append). Neither
#   vllm-plugin-das nor shipping LightOp provides a complete native INT8 paged DEQF16
#   indexer covering cmp_ratio=4 and arbitrary sparse_count in [1, 2048].

import warnings

import pytest
import torch

import flaggems_vllm
from tests.test_quant_lightning_indexer import (
    _IS_DUAL_VENDOR,
    CASES_30,
    ascend_native_baseline,
    candidate_call,
    has_ascend_native_baseline,
    make_case_inputs,
    prepare_ascend_metadata,
    torch_reference_baseline,
)

from . import base

pytestmark = pytest.mark.skipif(
    not _IS_DUAL_VENDOR,
    reason="requires Ascend or Hygon",
)

# Exclude T=0 empty query (unsupported by native AscendC metadata builder).
_BENCH_MATRIX = {k: v for k, v in CASES_30.items() if k != "B_empty_query"}
_BENCH_NAMES = list(_BENCH_MATRIX.keys())
_FALLBACK_WARNED = False


def _warn_fallback_once(message: str) -> None:
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        _FALLBACK_WARNED = True


def _reference(index, **kwargs):
    case = _BENCH_MATRIX[_BENCH_NAMES[index]]
    if flaggems_vllm.vendor_name == "ascend":
        if has_ascend_native_baseline():
            return ascend_native_baseline(kwargs, case)
        _warn_fallback_once(
            "vllm-ascend native npu_vllm_quant_lightning_indexer is unavailable; "
            "falling back to device-side PyTorch torch_reference_baseline."
        )
    return torch_reference_baseline(kwargs, case)


def _candidate(index, **kwargs):
    case = _BENCH_MATRIX[_BENCH_NAMES[index]]
    return candidate_call(kwargs, case)


class QuantLightningIndexerPerfBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            op_name="quant_lightning_indexer",
            torch_op=_reference,
            dtypes=[torch.int8],
        )
        self.set_gems(_candidate)
        self.matrix = _BENCH_MATRIX
        self.shape_desc = (
            "case, heads, output_kind, query, key, sparse_count, "
            "local_q_lengths, key_lengths"
        )

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = list(_BENCH_NAMES)

    def get_input_iter(self, dtype):
        del dtype
        for index, name in enumerate(self.shapes):
            case = self.matrix[name]
            inputs, _ = make_case_inputs(case, self.device)
            if flaggems_vllm.vendor_name == "ascend" and has_ascend_native_baseline():
                prepare_ascend_metadata(inputs, case)
            yield index, inputs

    def record_shapes(self, index, **kwargs):
        name = self.shapes[index]
        case = self.matrix[name]
        return dict(
            case=name,
            heads=case["heads"],
            output_kind=case["output_kind"],
            query=list(kwargs["query"].shape),
            key=list(kwargs["key"].shape),
            sparse_count=kwargs["sparse_count"],
            local_q_lengths=case["local_q_lengths"],
            key_lengths=case["key_lengths"],
        )


@pytest.mark.quant_lightning_indexer
def test_quant_lightning_indexer_perf():
    QuantLightningIndexerPerfBenchmark().run()
