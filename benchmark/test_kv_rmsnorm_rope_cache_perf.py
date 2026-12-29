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

"""22-case dual-platform performance benchmark for kv_rmsnorm_rope_cache.

Benchmarks ``flaggems_vllm.kv_rmsnorm_rope_cache`` against:
- Ascend NPU: ``torch_npu.npu_kv_rmsnorm_rope_cache`` (AscendC).
- Hygon DCU / CUDA: official DTK ``aten::fuse_rmsnorm`` (or PyTorch
  ``F.rms_norm``) + RoPE + paged ``index_copy_`` composite.

Use ``--level core`` for the 8-case subset (6 fp16 + 2 bf16) or default
``--level comprehensive`` for all 22 cases (18 fp16 + 4 bf16).
"""

from __future__ import annotations

import os
from typing import Generator

import pytest
import torch

import flaggems_vllm
from tests.test_kv_rmsnorm_rope_cache import (
    CORE_PERF_CASE_NAMES,
    PERF_CASES,
    baseline_kv_rmsnorm_rope_cache,
    fresh_caches,
    make_inputs,
)

from . import base, consts
from .conftest import Config

try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except (ImportError, AttributeError):
    _NPU_AVAILABLE = False

_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"
_DEVICE_AVAILABLE = _NPU_AVAILABLE or torch.cuda.is_available() or _IS_ENFLAME
_OP_AVAILABLE = _DEVICE_AVAILABLE and hasattr(flaggems_vllm, "kv_rmsnorm_rope_cache")

pytestmark = [
    pytest.mark.kv_rmsnorm_rope_cache,
    pytest.mark.skipif(
        not _OP_AVAILABLE,
        reason=(
            "kv_rmsnorm_rope_cache benchmark requires an Ascend NPU, Hygon DCU, "
            "or Enflame GCU backend"
        ),
    ),
]

_CASE_MAP = {case.name: case for case in PERF_CASES}
_ALL_CASE_NAMES = [case.name for case in PERF_CASES]


def _baseline_call(case_idx, *args, **kwargs):
    del case_idx
    return baseline_kv_rmsnorm_rope_cache(*args, **kwargs)


def _candidate_call(case_idx, *args, **kwargs):
    del case_idx
    return flaggems_vllm.kv_rmsnorm_rope_cache(*args, **kwargs)


class KvRmsnormRopeCacheBenchmark(base.Benchmark):
    def __init__(self, *args, **kwargs):
        super().__init__(
            op_name="kv_rmsnorm_rope_cache",
            torch_op=_baseline_call,
            gems_op=_candidate_call,
            dtypes=[torch.float16, torch.bfloat16],
            *args,
            **kwargs,
        )
        self.shape_desc = "case, batch, seq, pattern, out_kv"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        if Config is not None and Config.bench_level == consts.BenchLevel.CORE:
            self.shapes = list(CORE_PERF_CASE_NAMES)
        else:
            self.shapes = list(_ALL_CASE_NAMES)

    def get_input_iter(self, dtype) -> Generator:
        for case_idx, name in enumerate(self.shapes):
            case = _CASE_MAP[name]
            if case.dtype != dtype:
                continue
            kv, gamma, cos, sin, index, n_pages = make_inputs(
                case.batch,
                case.seq_len,
                case.dtype,
                pattern=case.pattern,
                seed=case_idx,
                device=self.device,
            )
            k_cache, ckv_cache = fresh_caches(n_pages, case.dtype, device=self.device)
            yield (
                case_idx,
                kv,
                gamma,
                cos,
                sin,
                index,
                k_cache,
                ckv_cache,
                {
                    "k_rope_scale": None,
                    "c_kv_scale": None,
                    "k_rope_offset": None,
                    "c_kv_offset": None,
                    "epsilon": 1e-5,
                    "cache_mode": "PA_BNSD",
                    "is_output_kv": case.out_kv,
                },
            )

    def record_shapes(self, case_idx, *args, **kwargs):
        del args, kwargs
        case = _CASE_MAP[self.shapes[case_idx]]
        return dict(
            case=case.name,
            batch=case.batch,
            seq=case.seq_len,
            pattern=case.pattern,
            out_kv=case.out_kv,
        )


class _EnflameKvRmsnormRopeCacheBenchmark(base.Benchmark):
    _RMS_SIZE = 512
    _ROPE_SIZE = 64
    _PAGE_NUM = 493
    _PAGE_SIZE = 128
    _CASES = ((16384, 1), (3, 1), (64, 256))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shape_desc = "batch,seq"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = self._CASES

    def get_input_iter(self, dtype) -> Generator:
        device = flaggems_vllm.device
        for i, (batch_size, seq_len) in enumerate(self.shapes):
            torch.manual_seed(i)
            kv = torch.randn(
                batch_size, 1, seq_len, self._RMS_SIZE + self._ROPE_SIZE, dtype=dtype
            ).to(device)
            gamma = torch.ones(self._RMS_SIZE, dtype=dtype).to(device)
            cos = torch.randn(batch_size, 1, seq_len, self._ROPE_SIZE, dtype=dtype).to(
                device
            )
            sin = torch.randn(batch_size, 1, seq_len, self._ROPE_SIZE, dtype=dtype).to(
                device
            )
            k_cache = torch.zeros(
                self._PAGE_NUM, self._PAGE_SIZE, 1, self._ROPE_SIZE, dtype=dtype
            ).to(device)
            ckv_cache = torch.zeros(
                self._PAGE_NUM, self._PAGE_SIZE, 1, self._RMS_SIZE, dtype=dtype
            ).to(device)
            index = torch.arange(batch_size * seq_len, dtype=torch.int64).to(device)
            yield kv, gamma, cos, sin, index, k_cache, ckv_cache, {
                "k_rope_scale": None,
                "c_kv_scale": None,
                "k_rope_offset": None,
                "c_kv_offset": None,
                "epsilon": 1e-5,
                "cache_mode": "PA_BNSD",
                "is_output_kv": True,
            }


def test_kv_rmsnorm_rope_cache_perf():
    if _IS_ENFLAME:
        saved = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
        try:
            _EnflameKvRmsnormRopeCacheBenchmark(
                op_name="kv_rmsnorm_rope_cache",
                torch_op=None,
                gems_op=flaggems_vllm.kv_rmsnorm_rope_cache,
                dtypes=[torch.float16],
            ).run()
        finally:
            if saved is not None:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = saved
        return
    KvRmsnormRopeCacheBenchmark().run()
