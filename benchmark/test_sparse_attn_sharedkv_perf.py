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

"""Performance benchmark for sparse_attn_sharedkv (Ascend 6-case / Hygon 7-case vLLM-DAS)."""

from __future__ import annotations

from functools import lru_cache
from typing import Generator

import pytest
import torch

import flaggems_vllm
from tests.sparse_attn_sharedkv_utils import (
    CASES,
    HYGON_BENCH_CASES,
    make_hygon_bench_inputs,
    make_inputs,
    official_operator,
    output_tensor,
)

from . import base

_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
_IS_HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()
_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"

pytestmark = pytest.mark.skipif(
    not (_IS_ASCEND or _IS_HYGON or _IS_ENFLAME),
    reason="requires Ascend NPU, Hygon DCU, or Enflame GCU",
)


class AscendSparseAttnSharedKVBenchmark(base.Benchmark):
    def __init__(self, torch_op, gems_op):
        super().__init__(
            op_name="sparse_attn_sharedkv",
            torch_op=torch_op,
            gems_op=gems_op,
            dtypes=[torch.bfloat16],
        )
        self.shape_desc = "case(mode,Q,KV,ratio,topk)"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = list(CASES)

    def get_input_iter(self, dtype) -> Generator:
        del dtype
        for index, case in enumerate(self.shapes):
            inputs = make_inputs(case, self.device)
            inputs["host_q_lens"] = (case.q_len,)
            inputs["host_kv_lens"] = (case.kv_len,)
            yield index, inputs

    def record_shapes(self, index, **kwargs):
        del kwargs
        case = self.shapes[index]
        return dict(
            case=case.name,
            mode=case.mode,
            q=[case.q_len, 64, 512],
            kv_len=case.kv_len,
            cmp_ratio=case.cmp_ratio,
            topk=case.topk,
        )


@lru_cache(maxsize=1)
def _official_hygon_ops():
    """Return native vLLM / flash_mla DeepSeek-V4 reference callables (no fallbacks)."""
    try:
        from vllm.models.deepseek_v4.amd.rocm import (
            rocm_sparse_attn_decode,
            rocm_sparse_attn_prefill,
        )
        from vllm.models.deepseek_v4.common.ops import (
            combine_topk_swa_indices,
            dequantize_and_gather_k_cache,
        )
    except ImportError:
        return None
    try:
        from flash_mla import flash_mla_sparse_fwd
    except ImportError:
        flash_mla_sparse_fwd = None
    return {
        "decode": rocm_sparse_attn_decode,
        "prefill": rocm_sparse_attn_prefill,
        "dequant_gather": dequantize_and_gather_k_cache,
        "combine": combine_topk_swa_indices,
        "flash_mla_sparse_fwd": flash_mla_sparse_fwd,
    }


def _hygon_reference(index, **kwargs):
    del index
    ops = _official_hygon_ops()
    assert ops is not None
    case = kwargs["case"]
    if case.phase == "decode":
        ek = kwargs["ek"]
        ops["decode"](
            kwargs["q"],
            kwargs["ext_c"] if ek > 0 else None,
            kwargs["swa_c"],
            ek == 0,
            kwargs["eidx"].unsqueeze(1) if ek > 0 else None,
            kwargs["elen"] if ek > 0 else None,
            kwargs["sidx"].unsqueeze(1),
            kwargs["slen"],
            None,
            None,
            None,
            None,
            kwargs["sink"],
            kwargs["scale"],
            512,
            448,
            64,
            kwargs["out_b"],
        )
        return kwargs["out_b"]

    q = kwargs["q"]
    H = q.shape[1]
    ratio = kwargs["ratio"]
    kv_ws = kwargs["kv_ws"]
    if ratio > 1:
        ops["dequant_gather"](
            kv_ws,
            kwargs["cmp_c"],
            kwargs["sl"] // ratio,
            None,
            kwargs["cmp_bt"],
            kwargs["cbs"],
            0,
        )
    ops["dequant_gather"](
        kv_ws,
        kwargs["swa_c"],
        kwargs["sl"],
        kwargs["sl"],
        kwargs["swa_bt"],
        64,
        kwargs["N"],
    )
    cidx, clens = ops["combine"](
        kwargs["tidx"],
        kwargs["qsl"],
        kwargs["sl"],
        kwargs["sl"],
        128,
        ratio,
        kwargs["topk"],
        kwargs["M"],
        kwargs["N"],
    )
    official_fmla = ops["flash_mla_sparse_fwd"]
    if official_fmla is not None:
        if H != 64:
            qp, sp = kwargs["qp"], kwargs["sp"]
            qp[:, :H].copy_(q)
            sp[:H].copy_(kwargs["sink"])
        else:
            qp, sp = q, kwargs["sink"]
        out, _, _ = official_fmla(
            qp,
            kv_ws.view(-1, 1, 512),
            cidx.unsqueeze(1),
            kwargs["scale"],
            512,
            sp,
            clens,
        )
        return out[:, :H]
    ops["prefill"](
        q,
        kv_ws.view(-1, 1, 512),
        cidx.unsqueeze(1),
        clens,
        kwargs["scale"],
        512,
        448,
        64,
        kwargs["sink"],
        kwargs["out_b"],
    )
    return kwargs["out_b"]


def _hygon_candidate(index, **kwargs):
    del index
    case = kwargs["case"]
    if case.phase == "decode":
        ek = kwargs["ek"]
        flaggems_vllm.rocm_sparse_attn_decode(
            kwargs["q"],
            kwargs["ext_c"] if ek > 0 else None,
            kwargs["swa_c"],
            ek == 0,
            kwargs["eidx"].unsqueeze(1) if ek > 0 else None,
            kwargs["elen"] if ek > 0 else None,
            kwargs["sidx"].unsqueeze(1),
            kwargs["slen"],
            None,
            None,
            None,
            None,
            kwargs["sink"],
            kwargs["scale"],
            512,
            448,
            64,
            kwargs["out_v"],
        )
        return kwargs["out_v"]

    ratio = kwargs["ratio"]
    return flaggems_vllm.deepseek_v4_sparse_attn_prefill(
        kwargs["q"],
        kwargs["swa_c"],
        kwargs["swa_bt"],
        64,
        kwargs["qsl"],
        kwargs["sl"],
        kwargs["scale"],
        kwargs["sink"],
        kwargs["cmp_c"],
        kwargs["cmp_bt"],
        kwargs["cbs"],
        kwargs["tidx"] if ratio == 4 else None,
        ratio,
        128,
        kwargs["out_v"],
    )


class HygonSparseAttnSharedKVBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            op_name="sparse_attn_sharedkv",
            torch_op=_hygon_reference,
            gems_op=_hygon_candidate,
            dtypes=[torch.bfloat16],
        )
        self.shape_desc = "case(mode,phase,H,B)"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = list(HYGON_BENCH_CASES)

    def get_input_iter(self, dtype) -> Generator:
        del dtype
        for index, case in enumerate(self.shapes):
            yield index, make_hygon_bench_inputs(case, self.device, seed=0)

    def record_shapes(self, index, **kwargs):
        del kwargs
        case = self.shapes[index]
        return dict(
            case=case.name,
            mode=case.mode,
            phase=case.phase,
            heads=case.heads,
            batch=case.batch,
        )


@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@torch.inference_mode()
def test_sparse_attn_sharedkv_perf():
    if _IS_ASCEND:
        official = official_operator()
        if official is None:
            pytest.skip("requires the vLLM-Ascend SparseAttnSharedKV reference")

        def ascendc_op(index, **kwargs):
            del index
            kwargs.pop("host_q_lens", None)
            kwargs.pop("host_kv_lens", None)
            return output_tensor(official(**kwargs))

        def gems_op(index, **kwargs):
            del index
            return output_tensor(flaggems_vllm.sparse_attn_sharedkv(**kwargs))

        AscendSparseAttnSharedKVBenchmark(
            torch_op=ascendc_op,
            gems_op=gems_op,
        ).run()
    elif _IS_HYGON:
        if _official_hygon_ops() is None:
            pytest.skip("requires native vLLM DeepSeek-V4 ROCm reference operators")
        HygonSparseAttnSharedKVBenchmark().run()
    elif _IS_ENFLAME:
        # GCU has no AscendC baseline, so only FlagGems latency is recorded.
        def gems_op(index, **kwargs):
            del index
            return output_tensor(flaggems_vllm.sparse_attn_sharedkv(**kwargs))

        AscendSparseAttnSharedKVBenchmark(
            torch_op=None,
            gems_op=gems_op,
        ).run()
