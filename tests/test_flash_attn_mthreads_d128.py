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

from types import SimpleNamespace

import pytest
import torch
import triton

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

pytestmark = [
    pytest.mark.flash_attn_varlen_func,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "mthreads",
        reason="MUSA TLE D=128 attention coverage",
    ),
]


def _make_paged(batch, qlen, hq, hk, seed=0, block_size=64, d=128):
    torch.manual_seed(seed)
    device = flaggems_vllm.device
    q = torch.randn((batch * qlen, hq, d), dtype=torch.bfloat16, device=device) * 0.5
    blocks_per_seq = triton.cdiv(qlen, block_size)
    total_blocks = batch * blocks_per_seq + 3
    k_storage = (
        torch.randn(
            (total_blocks, block_size, hk, d), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    v_storage = torch.randn_like(k_storage)
    perm = torch.randperm(total_blocks, dtype=torch.int32, device=device)
    table = perm[: batch * blocks_per_seq].reshape(batch, blocks_per_seq)
    cuq = torch.arange(0, (batch + 1) * qlen, qlen, dtype=torch.int32, device=device)
    usedk = torch.full((batch,), qlen, dtype=torch.int32, device=device)
    return q, k_storage, v_storage, table, cuq, usedk


def _reference_attention(q, k_cache, v_cache, table, cuq, usedk, scale):
    q_cpu = q.detach().cpu().float()
    k_cpu = k_cache.detach().cpu().float()
    v_cpu = v_cache.detach().cpu().float()
    table_cpu = table.detach().cpu().long().tolist()
    cuq_cpu = cuq.detach().cpu().tolist()
    usedk_cpu = usedk.detach().cpu().tolist()
    block_size = k_cache.shape[1]
    outputs = []
    for seq, klen in enumerate(usedk_cpu):
        q_start, q_end = cuq_cpu[seq], cuq_cpu[seq + 1]
        qb = q_cpu[q_start:q_end]
        nblocks = triton.cdiv(klen, block_size)
        blocks = table_cpu[seq][:nblocks]
        kb = k_cpu[blocks].reshape(-1, k_cpu.shape[2], k_cpu.shape[3])[:klen]
        vb = v_cpu[blocks].reshape(-1, v_cpu.shape[2], v_cpu.shape[3])[:klen]
        groups = qb.shape[1] // kb.shape[1]
        kb = kb.repeat_interleave(groups, dim=1)
        vb = vb.repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        qlen = qb.shape[0]
        mask = torch.triu(
            torch.ones((qlen, klen), dtype=torch.bool), diagonal=klen - qlen + 1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16).float()
        outputs.append(torch.einsum("hqk,khd->qhd", probs, vb))
    return torch.cat(outputs, dim=0).to(dtype=q.dtype, device=q.device)


def _call_attention(q, k, v, table, cuq, usedk, maxq, maxk, out=None):
    if out is None:
        out = torch.empty_like(q)
    result = flaggems_vllm.flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cuq,
        max_seqlen_q=maxq,
        max_seqlen_k=maxk,
        seqused_k=usedk,
        block_table=table,
        softmax_scale=q.shape[-1] ** -0.5,
        causal=True,
        fa_version=2,
        out=out,
    )
    return out if result is None else result


@pytest.mark.parametrize(
    "batch,qlen,hq,hk,d",
    [
        (1, 1097, 4, 1, 128),
        (2, 513, 8, 2, 128),
        (8, 129, 8, 2, 128),
        (2, 257, 4, 1, 256),
    ],
)
def test_mthreads_tle_paged_attention(batch, qlen, hq, hk, d):
    q, k, v, table, cuq, usedk = _make_paged(batch, qlen, hq, hk, d=d)
    out = _call_attention(q, k, v, table, cuq, usedk, qlen, qlen)
    torch_device_fn.synchronize()
    ref = _reference_attention(q, k, v, table, cuq, usedk, q.shape[-1] ** -0.5)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)


def test_mthreads_d128_capability_and_route_selection():
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention import (
        SUPPORTS_D128_TLE_ATTENTION,
        prefill,
    )
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.common import (
        supports_warp_tle,
    )

    assert isinstance(SUPPORTS_D128_TLE_ATTENTION, bool)
    if not SUPPORTS_D128_TLE_ATTENTION:
        pytest.skip("MUSA TLE warp primitives are unavailable")
    assert callable(prefill.launch_prefill)
    assert supports_warp_tle() is True

    q = torch.empty((1024, 4, 128), dtype=torch.bfloat16, device=flaggems_vllm.device)
    default, routes = prefill.cached_routes(q, q.shape[-1] ** -0.5, batch=1)
    assert default == "warp"
    assert "warp" in routes
    assert "warp_classified" in routes

    k = torch.empty((18, 64, 2, 128), dtype=torch.bfloat16, device=flaggems_vllm.device)
    v = torch.empty_like(k)
    table = torch.zeros((1, 17), dtype=torch.int32, device=flaggems_vllm.device)
    plan = SimpleNamespace(num_splits=1)
    scale = q.shape[-1] ** -0.5
    assert prefill.supports_cached(
        q, k, v, table, 1024, (-1, -1), 0, None, plan, maxk=1024, scale=scale
    )
    assert not prefill.supports_cached(
        q, k, v, table, 1024, (-1, -1), 0, None, plan, maxk=1024, scale=0.0
    )
    assert not prefill.supports_cached(
        q.to(torch.float16),
        k.to(torch.float16),
        v.to(torch.float16),
        table,
        1024,
        (-1, -1),
        0,
        None,
        plan,
        maxk=1024,
        scale=scale,
    )
    assert not prefill.supports_cached(
        q,
        k.to(torch.float16),
        v,
        table,
        1024,
        (-1, -1),
        0,
        None,
        plan,
        maxk=1024,
        scale=scale,
    )
    assert prefill.cached_routes(q.to(torch.float16), scale, batch=1) == (None, [])
    assert prefill.cached_routes(q, 0.0, batch=1) == (None, [])


def test_mthreads_tle_d128_graph_aba_replay():
    batch, qlen, hq, hk = 2, 513, 8, 2
    q_a, k_a, v_a, table, cuq, usedk = _make_paged(batch, qlen, hq, hk, seed=7)
    q_b, k_b, v_b, _, _, _ = _make_paged(batch, qlen, hq, hk, seed=11)
    q = q_a.clone()
    k = k_a.clone()
    v = v_a.clone()
    out = torch.empty_like(q)

    # Warm up before Graph capture; autotune requires a warmed shape.
    _call_attention(q, k, v, table, cuq, usedk, qlen, qlen, out=out)
    torch_device_fn.synchronize()

    graph = torch_device_fn.MUSAGraph()
    with torch_device_fn.graph(graph):
        _call_attention(q, k, v, table, cuq, usedk, qlen, qlen, out=out)

    ref_a = _reference_attention(
        q_a, k_a, v_a, table, cuq, usedk, q_a.shape[-1] ** -0.5
    )
    ref_b = _reference_attention(
        q_b, k_b, v_b, table, cuq, usedk, q_b.shape[-1] ** -0.5
    )

    for label, source, ref in (
        ("A", (q_a, k_a, v_a), ref_a),
        ("B", (q_b, k_b, v_b), ref_b),
        ("A-again", (q_a, k_a, v_a), ref_a),
    ):
        q.copy_(source[0])
        k.copy_(source[1])
        v.copy_(source[2])
        out.fill_(float("nan"))
        graph.replay()
        torch_device_fn.synchronize()
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2, msg=label)
