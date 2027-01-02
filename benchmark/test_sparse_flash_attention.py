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

"""Dual-platform performance benchmark for Sparse Flash Attention.

Ascend NPU:
    Baseline = installed vLLM-Ascend ``_C_ascend.npu_sparse_flash_attention``
    with value=key (MLA absorb). Alternating-order rounds, median, cold L2.
Hygon DCU:
    Baseline = vectorized PyTorch GPU reference for the shared-KV paged MLA
    ``sparse_flash_attention`` contract (the DTK 26.10 image does not ship a
    vendor SFA kernel with this signature). Two alternating-order rounds,
    cold-L2 CUDA event median across paged BF16/FP16 SFA cases.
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
_IS_HYGON = (
    flaggems_vllm.vendor_name == "hygon"
    and torch.cuda.is_available()
    and torch.version.hip is not None
)
_ASCEND_ONLY = pytest.mark.skipif(not _IS_ASCEND, reason="requires an Ascend NPU")
_HYGON_ONLY = pytest.mark.skipif(not _IS_HYGON, reason="requires a Hygon DCU")
pytestmark = [
    pytest.mark.sparse_flash_attention,
    pytest.mark.skipif(
        not (_IS_ASCEND or _IS_HYGON), reason="requires an Ascend NPU or a Hygon DCU"
    ),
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


@pytest.mark.sparse_flash_attention
@pytest.mark.op_timeout(5400)
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "case,mode",
    [
        pytest.param(case, mode, id=f"{mode}-case{i}")
        for mode in MODES
        for i, case in enumerate(CASES)
        if case != (16, 48000, 48000) or mode == "sorted_random"
    ],
)
@torch.inference_mode()
def test_sparse_flash_attention_perf(case, mode):
    _check_dtype(torch.float16)
    inputs = make_inputs(case, mode, flaggems_vllm.device)
    _measure(inputs, dict(valid_kv_length=case[2], index_distribution=mode))


@pytest.mark.op_timeout(5400)
@_ASCEND_ONLY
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


@pytest.mark.sparse_flash_attention
@pytest.mark.op_timeout(5400)
@_ASCEND_ONLY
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


# ============================================================================
# Hygon DCU benchmarks (sparse_flash_attention vs PyTorch GPU reference)
# ============================================================================


def _torch_paged_sfa_gpu_reference(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    query_rope,
    key_rope,
    sparse_block_size=1,
    layout_query="TND",
    layout_kv="PA_BSND",
    sparse_mode=3,
    attention_mode=2,
    return_softmax_lse=False,
):
    del value, attention_mode, return_softmax_lse
    assert layout_query == "TND" and layout_kv == "PA_BSND" and sparse_block_size == 1
    total_tokens, _, d_main = query.shape
    batch_size = actual_seq_lengths_query.shape[0]
    page_size = key.shape[1]
    q_ends = actual_seq_lengths_query.to(torch.int64)
    q_starts = torch.zeros_like(q_ends)
    if batch_size > 1:
        q_starts[1:] = q_ends[:-1]
    q_lens = q_ends - q_starts
    req_ids = torch.repeat_interleave(
        torch.arange(batch_size, device=query.device), q_lens
    )
    pos_in_req = torch.arange(total_tokens, device=query.device) - q_starts[req_ids]
    kv_lens = actual_seq_lengths_kv.to(torch.int64)[req_ids]
    ql_per_tok = q_lens[req_ids]
    if sparse_mode == 3:
        limit = (kv_lens - ql_per_tok + pos_in_req + 1).clamp(min=0)
    else:
        limit = kv_lens
    idx = sparse_indices[:, 0, :].to(torch.int64)
    valid = (idx >= 0) & (idx < limit[:, None])
    safe_idx = idx.clamp(min=0)
    pages = safe_idx // page_size
    offs = safe_idx % page_size
    max_pages = block_table.shape[1]
    valid = valid & (pages < max_pages)
    phys_page = block_table[req_ids[:, None], pages.clamp(max=max_pages - 1)].to(
        torch.int64
    )
    valid = valid & (phys_page >= 0)
    flat_slot = phys_page.clamp(min=0) * page_size + offs
    gathered_k = key.reshape(-1, d_main)[flat_slot]
    gathered_kr = key_rope.reshape(-1, query_rope.shape[-1])[flat_slot]
    scores = (
        torch.bmm(query.float(), gathered_k.float().transpose(1, 2))
        + torch.bmm(query_rope.float(), gathered_kr.float().transpose(1, 2))
    ) * scale_value
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    has_any = valid.any(dim=-1, keepdim=True)[:, None, :]
    scores = torch.where(has_any, scores, torch.zeros_like(scores))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(has_any, probs, torch.zeros_like(probs))
    return torch.bmm(probs, gathered_k.float()).to(query.dtype)


_HYGON_SFA_BENCH_CASES = (
    PagedSFACase("prefill_b64_h64_kv4096", 1, 64, 4096, 2048, 64, 42, "full"),
    PagedSFACase("prefill_b64_h64_kv2048", 1, 64, 2048, 2048, 64, 42, "full"),
    PagedSFACase("decode_b64_h64_k2048", 64, 1, 4096, 2048, 64, 42, "full"),
    PagedSFACase("decode_b64_h64_k128", 64, 1, 4096, 128, 64, 42, "window"),
    PagedSFACase("decode_b16_h32_k512", 16, 1, 4096, 512, 32, 42, "full"),
    PagedSFACase("decode_b128_h16_k1024", 128, 1, 4096, 1024, 16, 42, "full"),
    PagedSFACase("prefill_b2_q32_h32_k1024", 2, 32, 4096, 1024, 32, 42, "full"),
)


class HygonSparseFlashAttentionBenchmark:
    """Paired cold-L2 benchmark for Hygon DCU ``sparse_flash_attention``."""

    def __init__(self, dtype: torch.dtype, device=None):
        self.dtype = dtype
        self.device = device or flaggems_vllm.device
        self.l2_flush = None

    def _bench_ms(self, fn, warmup=4, iters=12):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            self.l2_flush.zero_()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
        return statistics.median(times)

    def _paired_bench(self, candidate_fn, baseline_fn, warmup, iters):
        samples = []
        for rep in range(2):
            funcs = (
                (candidate_fn, baseline_fn) if rep == 0 else (baseline_fn, candidate_fn)
            )
            pair = [self._bench_ms(fn, warmup=warmup, iters=iters) for fn in funcs]
            samples.append(pair if rep == 0 else pair[::-1])
        ours = statistics.median(x[0] for x in samples)
        ref = statistics.median(x[1] for x in samples)
        assert math.isfinite(ours) and ours > 0, "invalid candidate timing"
        assert math.isfinite(ref) and ref > 0, "invalid baseline timing"
        return ours, ref

    @torch.inference_mode()
    def run(self):
        self.l2_flush = torch.empty(
            64 * 1024 * 1024, dtype=torch.int32, device=self.device
        )
        for case in _HYGON_SFA_BENCH_CASES:
            inputs = make_paged_sfa_inputs(case, self.device)
            if self.dtype != torch.bfloat16:
                for key_name in ("query", "key", "query_rope", "key_rope"):
                    inputs[key_name] = inputs[key_name].to(self.dtype)
                inputs["value"] = inputs["key"]

            def candidate():
                return flaggems_vllm.sparse_flash_attention(**inputs)[0]

            def baseline():
                return _torch_paged_sfa_gpu_reference(**inputs)

            max_err = (candidate().float() - baseline().float()).abs().max().item()
            assert max_err <= 0.015, f"Accuracy mismatch {max_err}"

            ours_ms, ref_ms = self._paired_bench(
                candidate, baseline, warmup=4, iters=12
            )
            print(
                f"SFA_HYGON_RESULT case={case.name} dtype={self.dtype} "
                f"baseline=pytorch_gpu candidate_ms={ours_ms:.4f} "
                f"baseline_ms={ref_ms:.4f} speedup={ref_ms / ours_ms:.4f} "
                f"max_err={max_err:.5f}"
            )
            metrics = BenchmarkMetrics(
                shape_detail={
                    "case": case.name,
                    "op": "sparse_flash_attention",
                    "shape": (
                        case.batch,
                        case.queries,
                        case.kv,
                        case.topk,
                        case.heads,
                        512,
                    ),
                    "layout_query": inputs["layout_query"],
                    "layout_kv": inputs["layout_kv"],
                    "baseline": "pytorch_gpu",
                },
                latency_base=ref_ms,
                latency=ours_ms,
                speedup=ref_ms / ours_ms,
            )
            result = BenchmarkResult(
                op_name="sparse_flash_attention",
                dtype=str(self.dtype),
                mode=BenchMode.KERNEL.value,
                level=Config.bench_level.value,
                result=[metrics],
            )
            update_result(result.op_name, asdict(result), merge_by_dtype=True)
            emit_record_logger(result.to_json())
        torch.cuda.empty_cache()


@pytest.mark.op_timeout(5400)
@_HYGON_ONLY
@pytest.mark.sparse_flash_attention
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_sparse_flash_attention_hygon_perf(dtype):
    _check_dtype(dtype)
    HygonSparseFlashAttentionBenchmark(dtype).run()
