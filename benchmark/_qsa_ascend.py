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

"""vLLM-Ascend v0.32 QSA BF16 reference entries for the two small operators."""

import importlib
from itertools import accumulate, groupby

import triton


def _vendor_fia(model, mask_ops, npu):
    def apply(q, k, v, compact, table, visible, q_lengths, kv_lengths, out):
        starts = tuple(accumulate(q_lengths, initial=0))
        first = 0
        for (q_len, kv_len), same_length in groupby(zip(q_lengths, kv_lengths)):
            count = sum(1 for _ in same_length)
            width = triton.cdiv(kv_len, 128) * 128
            capacity = max(
                1,
                min(
                    32,
                    model.QSA_FIA_QUERY_TILE // q_len,
                    model.QSA_FIA_MASK_BUDGET_BYTES // (q_len * width),
                ),
            )
            for start in range(first, first + count, capacity):
                stop = min(first + count, start + capacity)
                batch = stop - start
                sl = slice(starts[start], starts[stop])
                key, value, pages, width = model.prepare_qsa_fia_paged_kv(
                    k, v, table[start:stop], kv_len
                )
                if batch == 1 or q_len == 1:
                    kwargs = (
                        {"kv_lengths": list(kv_lengths[start:stop])}
                        if batch != 1
                        else {}
                    )
                    model.qsa_fia_attention(
                        q[sl],
                        key,
                        value,
                        compact[sl],
                        visible[sl],
                        kv_len,
                        out[sl],
                        block_table=pages,
                        **kwargs,
                    )
                    continue
                columns = compact.shape[1]
                workspace = mask_ops.get_qsa_fia_mask_workspace(
                    q.device,
                    model.QSA_FIA_QUERY_TILE,
                    model.QSA_FIA_MASK_BUDGET_BYTES,
                    triton.cdiv(columns - 2, 8) * 8,
                )
                mask, selection = mask_ops.build_qsa_fia_mask(
                    compact[sl], visible[sl], kv_len, width, workspace
                )
                result, _ = npu.npu_fused_infer_attention_score_v2(
                    query=q[sl].reshape(batch, q_len, 6 * 256),
                    key=key,
                    value=value,
                    atten_mask=mask.reshape(batch, 1, q_len, width),
                    actual_seq_qlen=[q_len] * batch,
                    actual_seq_kvlen=[kv_len] * batch,
                    num_query_heads=6,
                    num_key_value_heads=1,
                    softmax_scale=0.0625,
                    input_layout="BSH",
                    sparse_mode=0,
                    inner_precise=0,
                    block_table=pages,
                    block_size=128,
                    return_softmax_lse=False,
                )
                mask_ops.copy_qsa_fia_output(
                    result.reshape_as(q[sl]), selection, out[sl]
                )
            first += count
        return out

    return apply


def vendor_attention(path):
    if path not in ("fia", "gbsa"):
        raise ValueError(f"Unknown Ascend QSA path {path}")
    try:
        model = importlib.import_module(f"vllm_ascend.models.qwen4_exp.{path}")
        if path == "gbsa":
            from vllm_ascend.utils import enable_custom_op

            if not enable_custom_op():
                raise RuntimeError("Could not register the Ascend GBSA extension")
            return model.qsa_gbsa_attention
        mask_ops = importlib.import_module("vllm_ascend.ops.triton.qwen4_exp.fia")
        npu = importlib.import_module("torch_npu")
    except ImportError:
        return None
    return _vendor_fia(model, mask_ops, npu)
