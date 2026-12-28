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

"""Benchmark for top_k_top_p (Ascend / Enflame / Hygon sampling-filter kernel).

Production sampling profile: vocab=129280 fp32 logits at temperature 0.6,
top-p=0.95 with and without a top-k=20 pre-filter, across decode batch sizes.
On Ascend, the baseline is torch_npu's native npu_top_k_top_p, falling back to
the pure-PyTorch reference when that op is absent. On Hygon, HYGON-AI/lightop
provides sampling-from-probs ops rather than logits-filtering top_k_top_p, so
the baseline is the non-mutating PyTorch reference matching
tests/test_top_k_top_p.py::top_k_top_p_ref.
"""

from typing import Generator

import pytest
import torch

import flaggems_vllm

from . import base

if flaggems_vllm.vendor_name not in ("ascend", "enflame", "hygon"):
    pytest.skip(
        "top_k_top_p requires Ascend, Enflame, or Hygon", allow_module_level=True
    )

if flaggems_vllm.vendor_name in ("enflame", "hygon"):
    torch_npu = None
else:
    torch_npu = pytest.importorskip("torch_npu")

VOCAB_SIZE = 129280
BATCHES = (1, 4, 16, 24, 50, 64, 128)
TOP_K_CASES: tuple[int | None, ...] = (20, None)
TOP_P = 0.95
TEMPERATURE = 0.6

# Native baseline when the running torch_npu exposes it.
HAS_NATIVE_OP = hasattr(torch_npu, "npu_top_k_top_p")


def _native_top_k_top_p(logits, p, k, **_):
    return torch_npu.npu_top_k_top_p(logits, k=k, p=p)


def _ref_top_k_top_p(logits, p, k, **_):
    # Non-mutating equivalent of tests.test_top_k_top_p.top_k_top_p_ref so
    # repeated kernel-mode benchmark iterations see unchanged input logits.
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    if k is not None:
        top_k_mask = logits_sort.size(1) - k.to(torch.long)
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -float("inf"))
    if p is not None:
        probs_sort = logits_sort.softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))
    return torch.empty_like(logits).scatter_(dim=-1, index=logits_idx, src=logits_sort)


class TopKTopPBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "batch, vocab_size, top_k"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (batch, VOCAB_SIZE, top_k) for top_k in TOP_K_CASES for batch in BATCHES
        ]

    def get_input_iter(self, dtype) -> Generator:
        for i, (batch, vocab_size, top_k) in enumerate(self.shapes):
            torch.manual_seed(20260730 + batch)
            logits = torch.randn(
                (batch, vocab_size), dtype=torch.float32, device=self.device
            )
            scaled_logits = logits / TEMPERATURE
            k = (
                None
                if top_k is None
                else torch.full((batch,), top_k, dtype=torch.int32, device=self.device)
            )
            p = torch.full((batch,), TOP_P, dtype=torch.float32, device=self.device)

            yield scaled_logits, p, k, {
                "topk_len_override": top_k,
                "p_is_one_override": (TOP_P == 1.0),
            }


@pytest.mark.top_k_top_p
def test_top_k_top_p_perf():
    if flaggems_vllm.vendor_name == "enflame":
        from flaggems_vllm.runtime.backend._enflame.ops.top_k_top_p import top_k_top_p
    elif flaggems_vllm.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops.top_k_top_p import top_k_top_p
    else:
        from flaggems_vllm.runtime.backend._ascend.ops.top_k_top_p import top_k_top_p

    def gems_op(logits, p, k, **kwargs):
        return top_k_top_p(logits, p=p, k=k, **kwargs)

    if HAS_NATIVE_OP:
        # the replaced operator: torch_npu.npu_top_k_top_p
        torch_op = _native_top_k_top_p
        op_name = "top_k_top_p"
    elif flaggems_vllm.vendor_name == "hygon":
        torch_op = _ref_top_k_top_p
        op_name = "top_k_top_p"
    else:
        # extension-free environments: torch-chain reference instead
        from tests.test_top_k_top_p import top_k_top_p_ref

        def torch_op(logits, p, k, **_):
            return top_k_top_p_ref(logits, p=p, k=k)

        op_name = (
            "top_k_top_p"
            if flaggems_vllm.vendor_name == "enflame"
            else "top_k_top_p_vs_torch_ref"
        )

    benchmark = TopKTopPBenchmark(
        op_name=op_name,
        torch_op=torch_op,
        gems_op=gems_op,
        dtypes=[torch.float32],
    )
    benchmark.run()
