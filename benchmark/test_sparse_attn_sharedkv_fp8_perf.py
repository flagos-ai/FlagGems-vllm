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

"""Benchmark packed and decoded caches with both schedules prepared before timing."""

from pathlib import Path

import pytest
import torch
import yaml

import flaggems_vllm
from tests.sparse_attn_sharedkv_utils import metadata_operator, official_operator
from tests.test_sparse_attn_sharedkv_fp8 import (
    ATOL,
    CASES,
    HEAD_DIM,
    KV_HEADS,
    Q_HEADS,
    RTOL,
    WINDOW,
    Fp8DecodeCase,
    make_inputs,
    reference_attention,
)

from . import base


def prepare_baseline(case, inputs, decoded):
    metadata = metadata_operator()(
        num_heads_q=Q_HEADS,
        num_heads_kv=KV_HEADS,
        head_dim=HEAD_DIM,
        cu_seqlens_q=inputs["cu_seqlens_q"],
        cu_seqlens_ori_kv=inputs["cu_seqlens_q"],
        seqused_q=torch.ones(case.batch, dtype=torch.int32, device=inputs["q"].device),
        seqused_kv=inputs["seqused_kv"],
        batch_size=case.batch,
        max_seqlen_q=1,
        max_seqlen_kv=int(inputs["seqused_kv"].max()),
        cmp_topk=case.topk if case.has_sparse else 0,
        cmp_ratio=case.cmp_ratio,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=inputs["ori_win_left"],
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_ND",
        has_ori_kv=True,
        has_cmp_kv=case.has_cmp,
        device=str(inputs["q"].device),
    )
    arguments = dict(inputs)
    arguments.update(
        {
            name: cache.bfloat16().unsqueeze(2).to(inputs["q"].device)
            for name, cache in decoded.items()
        },
        metadata=metadata,
    )
    if not case.has_sparse:
        arguments.pop("cmp_sparse_indices", None)
    return arguments


class PackedKVBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        if shape_file_path and Path(shape_file_path).is_file():
            with open(shape_file_path, encoding="utf-8") as stream:
                data = yaml.safe_load(stream) or {}
            entry = data.get(self.op_name)
            if isinstance(entry, dict) and entry.get("shapes"):
                parsed = []
                for idx, row in enumerate(entry["shapes"]):
                    if len(row) == 6:
                        parsed.append(Fp8DecodeCase(*row))
                    elif len(row) == 4:
                        batch, kv_len, cmp_ratio, topk = row
                        mode = (
                            "SWA"
                            if cmp_ratio <= 1
                            else ("SCFA" if topk > 0 else "CFA")
                        )
                        parsed.append(
                            Fp8DecodeCase(
                                f"{mode.lower()}_b{int(batch):03d}_{idx}",
                                mode,
                                int(batch),
                                int(kv_len),
                                int(cmp_ratio),
                                int(topk) if topk > 0 else 512,
                            )
                        )
                    else:
                        raise ValueError(
                            f"Unsupported sparse_attn_sharedkv_fp8 shape: {row}"
                        )
                self.shapes = tuple(parsed)
                return
        self.shapes = CASES

    def get_input_iter(self, dtype):
        from flaggems_vllm.runtime.backend._ascend.ops.sparse_attn_sharedkv_fp8 import (
            plan,
        )

        for case in self.shapes:
            inputs, decoded = make_inputs(case, self.device)
            expected = reference_attention(inputs, decoded)
            native = prepare_baseline(case, inputs, decoded)
            inputs["schedule"] = plan(
                case.batch,
                inputs["seqused_kv"],
                case.cmp_ratio,
                WINDOW,
                inputs["cmp_sparse_indices"],
                inputs["cmp_block_table"],
            )
            for op, args in ((self.gems_op, inputs), (self.torch_op, native)):
                output = op(**args)[0]
                assert output.dtype == torch.bfloat16
                torch.testing.assert_close(
                    output.float().cpu(), expected, atol=ATOL, rtol=RTOL
                )
            yield (case, inputs, native)

    def unpack_to_args_kwargs(self, input_tuple):
        return [input_tuple], {}

    def record_shapes(self, input_tuple):
        case, _, _ = input_tuple
        return (
            case.batch,
            case.kv_len,
            case.cmp_ratio,
            case.topk if case.has_sparse else 0,
        )

    def get_latency(self, op, *args, **kwargs):
        _, inputs, native = args[0]
        return super().get_latency(op, **(native if op is self.torch_op else inputs))


@pytest.mark.sparse_attn_sharedkv_fp8
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="requires the Ascend backend"
)
@torch.inference_mode()
def test_sparse_attn_sharedkv_fp8_perf():
    official = official_operator()
    if official is None or metadata_operator() is None:
        pytest.fail("vLLM-Ascend SparseAttnSharedKV BF16 baseline is unavailable")
    PackedKVBenchmark(
        op_name="sparse_attn_sharedkv_fp8",
        torch_op=official,
        gems_op=flaggems_vllm.sparse_attn_sharedkv,
        dtypes=[torch.bfloat16],
    ).run()
