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

from . import accuracy_utils as utils

device = flaggems_vllm.device

QK_DIM = 576  # 512 (kv_lora_rank) + 64 (qk_rope_head_dim)
V_DIM = 512  # kv_lora_rank


def _reference_mla_prefill(q, k, v, cu_q, cu_k, scale, causal):
    total_q, num_heads, _ = q.shape
    _, num_kv_heads, _ = k.shape
    v_dim = v.shape[-1]
    group = num_heads // num_kv_heads
    out = torch.zeros(total_q, num_heads, v_dim, dtype=torch.float64)
    q = q.cpu().double()
    k = k.cpu().double()
    v = v.cpu().double()
    for b in range(cu_q.numel() - 1):
        qs, qe = int(cu_q[b]), int(cu_q[b + 1])
        ks, ke = int(cu_k[b]), int(cu_k[b + 1])
        for h in range(num_heads):
            kvh = h // group
            scores = q[qs:qe, h] @ k[ks:ke, kvh].T * scale
            if causal:
                rows = torch.arange(qe - qs)[:, None]
                cols = torch.arange(ke - ks)[None, :]
                scores = scores.masked_fill(cols > rows, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[qs:qe, h] = probs @ v[ks:ke, kvh]
    return out


@pytest.mark.mla_prefill
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("num_heads, num_kv_heads", [(8, 8), (8, 2)])
@pytest.mark.parametrize("seq_lens", [[17], [1, 7, 64], [33, 2, 19, 65]])
def test_mla_prefill(dtype, causal, num_heads, num_kv_heads, seq_lens):
    torch.manual_seed(0)
    total_q = sum(seq_lens)
    total_k = total_q
    cu_q = torch.tensor(
        [0] + torch.cumsum(torch.tensor(seq_lens), 0).tolist(),
        dtype=torch.int32,
        device=device,
    )
    cu_k = cu_q.clone()

    q = torch.randn(total_q, num_heads, QK_DIM, dtype=dtype, device=device)
    k = torch.randn(total_k, num_kv_heads, QK_DIM, dtype=dtype, device=device)
    v = torch.randn(total_k, num_kv_heads, V_DIM, dtype=dtype, device=device)

    scale = QK_DIM**-0.5
    ref = _reference_mla_prefill(q, k, v, cu_q.cpu(), cu_k.cpu(), scale, causal)
    out = flaggems_vllm.mla_prefill(
        q, k, v, cu_q, cu_k, max(seq_lens), scale, causal=causal
    )

    assert out.shape == (total_q, num_heads, V_DIM)
    utils.gems_assert_close(out.cpu(), ref, dtype, atol=1e-2)


@pytest.mark.mla_prefill
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mla_prefill_decode_shape(dtype):
    """q_len == 1 must attend to the whole cached prefix without a causal gap."""
    torch.manual_seed(1)
    num_heads, num_kv_heads = 4, 4
    prefix = 33
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, prefix], dtype=torch.int32, device=device)
    q = torch.randn(1, num_heads, QK_DIM, dtype=dtype, device=device)
    k = torch.randn(prefix, num_kv_heads, QK_DIM, dtype=dtype, device=device)
    v = torch.randn(prefix, num_kv_heads, V_DIM, dtype=dtype, device=device)
    scale = QK_DIM**-0.5
    ref = _reference_mla_prefill(q, k, v, cu.cpu(), cu_k.cpu(), scale, causal=False)
    out = flaggems_vllm.mla_prefill(q, k, v, cu, cu_k, 1, scale, causal=False)
    utils.gems_assert_close(out.cpu(), ref, dtype, atol=1e-2)


@pytest.mark.mla_prefill
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mla_prefill_batch_256(dtype):
    """Batch 256 crosses the GCU grid.y limit of 255."""
    torch.manual_seed(2)
    num_heads, num_kv_heads = 2, 1
    seq_lens = [1] * 256
    total_q = sum(seq_lens)
    cu_q = torch.tensor(
        [0] + torch.cumsum(torch.tensor(seq_lens), 0).tolist(),
        dtype=torch.int32,
        device=device,
    )
    cu_k = cu_q.clone()
    q = torch.randn(total_q, num_heads, QK_DIM, dtype=dtype, device=device)
    k = torch.randn(total_q, num_kv_heads, QK_DIM, dtype=dtype, device=device)
    v = torch.randn(total_q, num_kv_heads, V_DIM, dtype=dtype, device=device)
    scale = QK_DIM**-0.5
    ref = _reference_mla_prefill(q, k, v, cu_q.cpu(), cu_k.cpu(), scale, True)
    out = flaggems_vllm.mla_prefill(q, k, v, cu_q, cu_k, 1, scale, causal=True)
    assert out.shape == (total_q, num_heads, V_DIM)
    utils.gems_assert_close(out.cpu(), ref, dtype, atol=1e-2)


@pytest.mark.mla_prefill
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mla_prefill_out(dtype):
    torch.manual_seed(3)
    seq_lens = [4, 3]
    total = sum(seq_lens)
    num_heads = 2
    cu = torch.tensor(
        [0] + torch.cumsum(torch.tensor(seq_lens), 0).tolist(),
        dtype=torch.int32,
        device=device,
    )
    q = torch.randn(total, num_heads, QK_DIM, dtype=dtype, device=device)
    k = torch.randn(total, num_heads, QK_DIM, dtype=dtype, device=device)
    v = torch.randn(total, num_heads, V_DIM, dtype=dtype, device=device)
    scale = QK_DIM**-0.5
    ref = _reference_mla_prefill(q, k, v, cu.cpu(), cu.cpu(), scale, True)

    out = torch.empty(total, num_heads, V_DIM, dtype=dtype, device=device)
    actual = flaggems_vllm.mla_prefill(q, k, v, cu, cu, max(seq_lens), scale, out=out)
    assert actual is out
    utils.gems_assert_close(out.cpu(), ref, dtype, atol=1e-2)

    with pytest.raises(ValueError, match="shape"):
        flaggems_vllm.mla_prefill(
            q,
            k,
            v,
            cu,
            cu,
            max(seq_lens),
            scale,
            out=torch.empty(total, num_heads, V_DIM // 2, dtype=dtype, device=device),
        )
    with pytest.raises(ValueError, match="dtype"):
        flaggems_vllm.mla_prefill(
            q,
            k,
            v,
            cu,
            cu,
            max(seq_lens),
            scale,
            out=torch.empty(
                total, num_heads, V_DIM, dtype=torch.float32, device=device
            ),
        )
    with pytest.raises(ValueError, match="device"):
        flaggems_vllm.mla_prefill(
            q,
            k,
            v,
            cu,
            cu,
            max(seq_lens),
            scale,
            out=torch.empty(total, num_heads, V_DIM, dtype=dtype),
        )
    with pytest.raises(ValueError, match="alias"):
        flaggems_vllm.mla_prefill(q, k, v, cu, cu, max(seq_lens), scale, out=v)
    q_alias = q.view(-1)[: total * num_heads * V_DIM].view(total, num_heads, V_DIM)
    with pytest.raises(ValueError, match="alias"):
        flaggems_vllm.mla_prefill(q, k, v, cu, cu, max(seq_lens), scale, out=q_alias)
    overlapping = torch.empty(total, num_heads, 1, dtype=dtype, device=device).expand(
        total, num_heads, V_DIM
    )
    with pytest.raises(ValueError, match="overlap"):
        flaggems_vllm.mla_prefill(
            q, k, v, cu, cu, max(seq_lens), scale, out=overlapping
        )
