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

"""Matched-input shared-KV device timing; includes gather/attention/combine where used.

Baseline = installed vLLM-Ascend _C_ascend SFA with value=key (MLA absorb).
SpeedUp = baseline / candidate. Alternating-order rounds, median, cold L2.
Host allocations and Python dispatch are not included in this device metric.
"""

import math
import os
import statistics
from dataclasses import asdict, dataclass, field, replace

import pytest
import torch

import flaggems_vllm
from tests.sparse_flash_attention_utils import (
    CASES,
    GLM_CASES,
    GLM_PHASES,
    MODES,
    PAGED_SFA_CASES,
    PagedSFACase,
    load_vllm_sfa,
    make_glm_inputs,
    make_inputs,
    make_paged_sfa_inputs,
    vllm_inputs,
)

from .conftest import Config, emit_record_logger, update_result
from .consts import BenchmarkMetrics, BenchmarkResult, BenchMode

_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
pytestmark = [
    pytest.mark.sparse_flash_attention,
    # optest budgets the whole operator process, including cold compilation
    # of the layout, block size, dtype and split specializations below.
    pytest.mark.op_timeout(5400),
    pytest.mark.skipif(not _IS_ASCEND, reason="requires an Ascend NPU"),
]


@dataclass
class _SFAMetrics(BenchmarkMetrics):
    # Keep volatile measurements out of shape_detail (used for matching).
    timing: dict = field(default_factory=dict)


def _check_dtype(dtype):
    if Config.user_desired_dtypes and dtype not in Config.user_desired_dtypes:
        pytest.skip(f"{dtype} is not in --dtypes")


def _measure(inputs, details, *, rounds=2, target=None):
    from triton.backends.ascend.testing import do_bench_npu

    reference_op = load_vllm_sfa()
    reference_inputs = vllm_inputs(inputs)

    def candidate():
        return flaggems_vllm.sparse_flash_attention(**inputs)[0]

    def reference():
        return reference_op(**reference_inputs)[0]

    torch.testing.assert_close(
        candidate(), reference(), atol=0.01, rtol=0.01, equal_nan=False
    )
    # do_bench_npu takes iteration counts. Generic --warmup/--iter budgets
    # are in milliseconds, so record the fixed Ascend settings explicitly.
    options = dict(warmup=5, active=30, clear_l2_cache=True)
    torch.npu.synchronize()
    samples = {candidate: [], reference: []}
    for rep in range(rounds):
        order = (reference, candidate) if rep % 2 else (candidate, reference)
        for fn in order:
            latency = float(do_bench_npu(fn, **options)) * 1000
            assert math.isfinite(latency) and latency > 0, (
                details,
                fn.__name__,
                rep,
                latency,
            )
            samples[fn].append(latency)
    ours, ref = (statistics.median(samples[fn]) for fn in (candidate, reference))
    timing = dict(
        timer="do_bench_npu",
        requested_mode=Config.mode.value,
        requested_version=os.environ.get("GET_FLAGGEMS_VERSION", "auto"),
        rounds=rounds,
        order="candidate first on odd rounds",
        **options,
        candidate_us=samples[candidate],
        baseline_us=samples[reference],
        candidate_stdev_us=statistics.pstdev(samples[candidate]),
        baseline_stdev_us=statistics.pstdev(samples[reference]),
    )
    if target is not None:
        timing.update(target_speedup=target, target_met=ref / ours >= target)
    metrics = _SFAMetrics(
        shape_detail=dict(
            query=tuple(inputs["query"].shape),
            key=tuple(inputs["key"].shape),
            sparse_indices=tuple(inputs["sparse_indices"].shape),
            sparse_mode=inputs["sparse_mode"],
            baseline="vllm_ascend._C_ascend.npu_sparse_flash_attention",
            **details,
        ),
        latency_base=ref / 1000,
        latency=ours / 1000,
        speedup=ref / ours,
        timing=timing,
    )
    result = BenchmarkResult(
        op_name="sparse_flash_attention",
        dtype=str(inputs["query"].dtype),
        mode=BenchMode.KERNEL.value,
        level=Config.bench_level.value,
        result=[metrics],
    )
    print(f"SFA_RESULT {result.to_json()}")
    # One device timing mode and one configured level per pytest run.
    update_result(result.op_name, asdict(result), merge_by_dtype=True)
    emit_record_logger(result.to_json())


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_sparse_flash_attention_perf(case, mode):
    _check_dtype(torch.float16)
    inputs = make_inputs(case, mode, flaggems_vllm.device)
    _measure(inputs, dict(valid_kv_length=case[2], index_distribution=mode))


@pytest.mark.glm
@pytest.mark.sparse_flash_attention
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("phase", GLM_PHASES)
@pytest.mark.parametrize("case", GLM_CASES, ids=lambda case: case.name)
@torch.inference_mode()
def test_sparse_flash_attention_glm_perf(case, phase, dtype):
    _check_dtype(dtype)
    inputs = make_glm_inputs(case, phase, flaggems_vllm.device, dtype)
    _measure(
        inputs,
        dict(
            family="glm",
            case=case.name,
            phase=phase,
            query_lengths=(
                case.query_lens if phase == "prefill" else (1,) * len(case.query_lens)
            ),
            block_table=tuple(inputs["block_table"].shape),
            valid_kv_lengths=case.kv_valid_lengths,
            index_distribution="random",
        ),
        target=0.95,
    )


_MASK_CONTROLS = tuple(
    replace(case, name=f"{case.name}_{mode}", distribution=mode)
    for case in (PAGED_SFA_CASES[1], PAGED_SFA_CASES[3])
    for mode in ("full", "one_pad", "same_prefix_mode0")
)
_SPLIT_CONTROLS = tuple(
    PagedSFACase(f"decode_h2_t{t}", t, 1, 4096, 2048, 2, 42, "full")
    for t in (3, 4, 5, 8, 10)
)
_PREFILL_CONTROLS = (
    PagedSFACase("prefill_h64_k2048", 1, 2048, 4096, 2048, 64, 42, "full"),
)


@pytest.mark.parametrize(
    "case",
    PAGED_SFA_CASES + _MASK_CONTROLS + _SPLIT_CONTROLS + _PREFILL_CONTROLS,
    ids=lambda case: case.name,
)
@torch.inference_mode()
def test_sparse_flash_attention_paged_bf16_perf(case):
    _check_dtype(torch.bfloat16)
    inputs = make_paged_sfa_inputs(case, flaggems_vllm.device)
    _measure(
        inputs,
        dict(
            family="paged_bf16",
            case=case.name,
            shape=(case.batch, case.queries, case.kv, case.topk, case.heads, 512),
            index_distribution=case.distribution,
            seed=case.seed,
            selection="window" if case.topk == 128 else "without_replacement",
        ),
        rounds=4,
        target=1.0,
    )
