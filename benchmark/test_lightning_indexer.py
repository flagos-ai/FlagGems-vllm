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

"""30-case LLM inference performance benchmark for TND LightningIndexer.

Vendor baselines compared against ``flaggems_vllm.lightning_indexer``:
- Ascend: ``torch_npu.npu_lightning_indexer`` (CANN fused operator used by
  ``vllm-ascend``), falling back to ``pytorch_indexer`` when unavailable.
- Hygon: ``pytorch_indexer`` in ``tests/lightning_indexer_hygon_utils.py``
  (pure PyTorch composite golden reference, with zero external
  ``vllm-plugin-das`` or ``lightop`` package dependency, because no single
  Hygon operator provides a complete 1:1 match for the full ``TND`` /
  ``PA_BSND`` / ``return_value`` / ``sparse_count`` contract).
"""

import warnings

import pytest
import torch

import flaggems_vllm
from tests.lightning_indexer_hygon_utils import (
    CASES_30,
    build_case_inputs,
    parse_dtype,
    pytorch_indexer,
)

from . import base

_FALLBACK_WARNED = False


def _has_ascend_native_baseline() -> bool:
    if flaggems_vllm.vendor_name != "ascend":
        return False
    try:
        import torch_npu
    except (ImportError, OSError):
        return False
    return hasattr(torch_npu, "npu_lightning_indexer")


def _warn_fallback(message: str) -> None:
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        _FALLBACK_WARNED = True


def _reference(_index, **kwargs):
    """Run the platform golden baseline (Ascend CANN / Hygon PyTorch reference)."""
    if flaggems_vllm.vendor_name == "ascend":
        if _has_ascend_native_baseline():
            import torch_npu

            return torch_npu.npu_lightning_indexer(**kwargs)
        _warn_fallback(
            "torch_npu.npu_lightning_indexer is unavailable; "
            "falling back to pytorch_indexer baseline."
        )
    return pytorch_indexer(**kwargs)


def _candidate(_index, **kwargs):
    return flaggems_vllm.lightning_indexer(**kwargs)


class LightningIndexerPerfBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            op_name="lightning_indexer",
            torch_op=_reference,
            dtypes=[torch.bfloat16, torch.float16],
        )
        self.set_gems(_candidate)
        self.matrix = CASES_30
        self.shape_desc = (
            "case, layout_key, query, key, weights_dtype, sparse_count, "
            "sparse_mode, return_value, local_q_lengths, key_lengths"
        )

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = list(self.matrix)

    def get_input_iter(self, dtype):
        for index, name in enumerate(self.shapes):
            case = self.matrix[name]
            if parse_dtype(case["query_dtype"]) != dtype:
                continue
            yield index, build_case_inputs(case, self.device)

    def record_shapes(self, index, **kwargs):
        name = self.shapes[index]
        case = self.matrix[name]
        return dict(
            case=name,
            layout_key=kwargs["layout_key"],
            query=list(kwargs["query"].shape),
            key=list(kwargs["key"].shape),
            weights_dtype=str(kwargs["weights"].dtype).replace("torch.", ""),
            sparse_count=kwargs["sparse_count"],
            sparse_mode=kwargs["sparse_mode"],
            return_value=kwargs["return_value"],
            local_q_lengths=case["local_q_lengths"],
            key_lengths=case["key_lengths"],
        )


@pytest.mark.lightning_indexer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in {"ascend", "hygon"}
    and flaggems_vllm.vendor_name != "enflame",
    reason="requires Ascend or Hygon",
)
def test_lightning_indexer_perf():
    LightningIndexerPerfBenchmark().run()
