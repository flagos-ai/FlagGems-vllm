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

import pytest
import torch

import flaggems_vllm

from .test_flash_mla_with_kvcache import generate_model1_fp8_kv_cache


@pytest.mark.flash_mla_with_kvcache
def test_gcu_model1_decode_masked_and_extra_cache():
    device = torch.device(flaggems_vllm.device)
    if device.type != "gcu":
        pytest.skip("Requires the GCU Model1 decode path")
    from flaggems_vllm.runtime.backend._enflame.ops.flash_mla_with_kvcache import (
        get_mla_metadata,
    )

    batch, queries, heads, width = 2, 2, 128, 512
    torch.manual_seed(71)
    q_cpu = (torch.randn(batch, queries, heads, width) * 0.25).bfloat16()
    sink_cpu = torch.randn(heads)
    sink_cpu[0] = float("inf")
    sink_cpu[1] = float("-inf")

    def make_pool(page, topk, lengths):
        cache = generate_model1_fp8_kv_cache(2, page, device="cpu")
        packed = cache.view(2, -1)
        data = packed[:, : page * 576].reshape(-1, 576)
        exponents = packed[:, page * 576 :].reshape(-1, 8)[:, :7].float() - 127
        fp8 = data[:, :448].contiguous().view(torch.float8_e4m3fn)
        nope = fp8.reshape(-1, 7, 64).float() * torch.exp2(exponents[..., None])
        rope = data[:, 448:].contiguous().view(torch.bfloat16).float()
        keys = torch.cat((nope.reshape(-1, 448).bfloat16().float(), rope), dim=-1)

        indices = torch.randint(2 * page, (batch, queries, topk), dtype=torch.int32)
        indices[1, 0, : topk // 2] = -1
        indices[1, 1, 0] = 2 * page
        lengths = torch.tensor(lengths, dtype=torch.int32)
        valid = (indices >= 0) & (indices < 2 * page)
        valid &= torch.arange(topk)[None, None, :] < lengths[:, None, None]
        selected = keys[indices.long().clamp(0, 2 * page - 1)]
        return cache, indices, lengths, selected, valid

    main, indices, lengths, selected, valid = make_pool(64, 128, [0, 93])
    extra, extra_ids, extra_lengths, extra_selected, extra_valid = make_pool(
        32, 64, [0, 49]
    )
    keys = torch.cat((selected, extra_selected), dim=-2)
    valid = torch.cat((valid, extra_valid), dim=-1)
    scale = width**-0.5
    logits = (q_cpu.float() @ keys.transpose(-1, -2)) * scale
    logits.masked_fill_(~valid[..., None, :], float("-inf"))
    expected_lse = logits.logsumexp(-1)
    norm = torch.logaddexp(expected_lse, sink_cpu)
    norm = torch.where(torch.isneginf(norm), 0.0, norm)
    expected_out = (torch.exp(logits - norm[..., None]) @ keys).bfloat16()
    expected_lse.masked_fill_(~valid.any(-1)[..., None], float("inf"))

    q_storage = torch.empty(
        (batch, queries, heads, 2 * width), dtype=q_cpu.dtype, device=device
    )
    q = q_storage[..., ::2]
    q.copy_(q_cpu)
    out = torch.empty((batch, heads, queries, width), dtype=q.dtype, device=device)
    out = out.transpose(1, 2)
    meta, _ = get_mla_metadata()
    actual, lse = flaggems_vllm.flash_mla_with_kvcache(
        q,
        main.to(device).view(torch.float8_e4m3fn),
        None,
        None,
        width,
        meta,
        softmax_scale=scale,
        is_fp8_kvcache=True,
        indices=indices.to(device),
        topk_length=lengths.to(device),
        attn_sink=sink_cpu.to(device),
        extra_k_cache=extra.to(device).view(torch.int8),
        extra_indices_in_kvcache=extra_ids.to(device),
        extra_topk_length=extra_lengths.to(device),
        out=out,
    )
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual.cpu(), expected_out, rtol=0.04, atol=0.004)
    torch.testing.assert_close(
        lse.cpu(), expected_lse.transpose(1, 2), rtol=0.01, atol=0.01
    )
