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

"""Correctness tests for triton_unified_attention."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from flaggems_vllm import runtime
from flaggems_vllm.ops.triton_unified_attention import triton_unified_attention
from flaggems_vllm.utils import triton_version_utils as version_utils

mod = import_module(  # noqa: flaggems_vllm_dispatch
    "flaggems_vllm.ops.triton_unified_attention"
)

pytestmark = pytest.mark.triton_unified_attention

CONFIGS = [
    # single-seq decode (query_len=1)
    {
        "num_seqs": 1,
        "query_lens": [1],
        "context_lens": [15],
        "num_query_heads": 8,
        "num_kv_heads": 8,
        "head_size": 64,
        "block_size": 16,
        "causal": True,
        "softcap": 0.0,
    },
    # single-seq prefill
    {
        "num_seqs": 1,
        "query_lens": [32],
        "context_lens": [0],
        "num_query_heads": 8,
        "num_kv_heads": 8,
        "head_size": 64,
        "block_size": 16,
        "causal": True,
        "softcap": 0.0,
    },
    # GQA: 32 query heads / 4 kv heads
    {
        "num_seqs": 1,
        "query_lens": [16],
        "context_lens": [48],
        "num_query_heads": 32,
        "num_kv_heads": 4,
        "head_size": 128,
        "block_size": 16,
        "causal": True,
        "softcap": 0.0,
    },
    # multi-seq batch decode
    {
        "num_seqs": 4,
        "query_lens": [1, 1, 1, 1],
        "context_lens": [63, 31, 127, 7],
        "num_query_heads": 16,
        "num_kv_heads": 4,
        "head_size": 64,
        "block_size": 16,
        "causal": True,
        "softcap": 0.0,
    },
    # multi-seq mixed prefill + decode
    {
        "num_seqs": 3,
        "query_lens": [8, 1, 4],
        "context_lens": [0, 64, 32],
        "num_query_heads": 8,
        "num_kv_heads": 2,
        "head_size": 128,
        "block_size": 16,
        "causal": True,
        "softcap": 0.0,
    },
    # softcap enabled
    {
        "num_seqs": 2,
        "query_lens": [1, 8],
        "context_lens": [50, 0],
        "num_query_heads": 8,
        "num_kv_heads": 2,
        "head_size": 64,
        "block_size": 16,
        "causal": True,
        "softcap": 30.0,
    },
    # realistic decode: B=8, long KV=4096, GQA 32:8
    {
        "num_seqs": 8,
        "query_lens": [1] * 8,
        "context_lens": [4095] * 8,
        "num_query_heads": 32,
        "num_kv_heads": 8,
        "head_size": 128,
        "block_size": 16,
        "causal": True,
        "softcap": 0.0,
    },
]

DTYPES = [torch.bfloat16, torch.float16]


def _make_inputs(config, dtype, device):
    """Create inputs matching the triton_unified_attention signature."""
    num_seqs = config["num_seqs"]
    query_lens = config["query_lens"]
    context_lens = config["context_lens"]
    num_query_heads = config["num_query_heads"]
    num_kv_heads = config["num_kv_heads"]
    head_size = config["head_size"]
    block_size = config["block_size"]

    total_q_tokens = sum(query_lens)
    max_seqlen_q = max(query_lens)

    seqused_k_list = [c + ql for c, ql in zip(context_lens, query_lens)]
    max_seqlen_k = max(seqused_k_list)

    cu_seqlens_q_list = [0]
    for ql in query_lens:
        cu_seqlens_q_list.append(cu_seqlens_q_list[-1] + ql)
    cu_seqlens_q = torch.tensor(cu_seqlens_q_list, dtype=torch.int32, device=device)
    seqused_k = torch.tensor(seqused_k_list, dtype=torch.int32, device=device)

    max_blocks_per_seq = max(
        (sl + block_size - 1) // block_size for sl in seqused_k_list
    )

    block_table = torch.zeros(
        (num_seqs, max_blocks_per_seq), dtype=torch.int32, device=device
    )
    physical_block_id = 0
    for i, sl in enumerate(seqused_k_list):
        num_blocks_for_seq = (sl + block_size - 1) // block_size
        for b in range(num_blocks_for_seq):
            block_table[i, b] = physical_block_id
            physical_block_id += 1
    total_physical_blocks = physical_block_id

    k_cache = torch.randn(
        total_physical_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=dtype,
        device=device,
    )
    v_cache = torch.randn(
        total_physical_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=dtype,
        device=device,
    )

    q = torch.randn(
        total_q_tokens, num_query_heads, head_size, dtype=dtype, device=device
    )
    out = torch.empty(
        total_q_tokens, num_query_heads, head_size, dtype=dtype, device=device
    )

    softmax_scale = 1.0 / (head_size**0.5)
    window_size = (-1, -1)
    causal = config["causal"]
    softcap = config["softcap"]

    return (
        q,
        k_cache,
        v_cache,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        block_table,
        softcap,
        None,
        None,
        None,
    )


def _reference_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
):
    """Pure-torch reference for paged attention."""
    num_seqs = len(seqused_k)
    block_size = k.shape[1]
    num_kv_heads = k.shape[2]
    head_size = q.shape[2]
    num_query_heads = q.shape[1]
    num_queries_per_kv = num_query_heads // num_kv_heads

    k_flat = k.reshape(-1, num_kv_heads, head_size)
    v_flat = v.reshape(-1, num_kv_heads, head_size)

    for i in range(num_seqs):
        q_start = cu_seqlens_q[i].item()
        q_end = cu_seqlens_q[i + 1].item()
        query_len = q_end - q_start
        seq_len = seqused_k[i].item()
        context_len = seq_len - query_len

        token_positions = torch.arange(seq_len, device=q.device)
        logical_blocks = token_positions // block_size
        offsets_in_block = token_positions % block_size
        physical_blocks = block_table[i, logical_blocks].long()
        flat_indices = physical_blocks * block_size + offsets_in_block

        k_seq = k_flat[flat_indices].to(torch.float32)
        v_seq = v_flat[flat_indices].to(torch.float32)

        k_expanded = k_seq.repeat_interleave(num_queries_per_kv, dim=1)
        v_expanded = v_seq.repeat_interleave(num_queries_per_kv, dim=1)

        q_seq = q[q_start:q_end].to(torch.float32)

        q_t = q_seq.permute(1, 0, 2)
        k_t = k_expanded.permute(1, 2, 0)
        v_t = v_expanded.permute(1, 0, 2)

        scores = torch.bmm(q_t, k_t) * softmax_scale

        if softcap > 0:
            scores = softcap * torch.tanh(scores / softcap)

        if causal:
            q_positions = torch.arange(query_len, device=q.device) + context_len
            kv_positions = torch.arange(seq_len, device=q.device)
            causal_mask = kv_positions[None, :] <= q_positions[:, None]
            scores.masked_fill_(~causal_mask.unsqueeze(0), float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_out = torch.bmm(attn_weights, v_t)

        out[q_start:q_end] = attn_out.permute(1, 0, 2).to(out.dtype)

    return out


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_triton_unified_attention(config, dtype):
    device = "cuda"
    inputs = _make_inputs(config, dtype, device)

    ref_out_tensor = inputs[3].clone()
    ref_inputs = list(inputs)
    ref_inputs[3] = ref_out_tensor
    _reference_attention(*ref_inputs)

    test_out = triton_unified_attention(*inputs)

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(test_out, ref_out_tensor, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("max_smem", [None, 65536, 232448])
def test_triton_unified_attention_decode_num_stages_lds_guard(monkeypatch, max_smem):
    monkeypatch.setattr(mod, "_device_max_shared_memory", lambda dev: max_smem)
    props = SimpleNamespace(multi_processor_count=80)
    probe = Mock(return_value=props)
    monkeypatch.setattr(mod.torch_device_fn, "get_device_properties", probe)
    if max_smem == 232448:
        assert mod._decode_num_stages(3, 64, 4096, "cuda") == 5
        assert mod._decode_num_stages(3, 2, 8192, "cuda") == 5
        assert mod._decode_num_stages(3, 256, 4096, "cuda") == 3
    else:
        assert mod._decode_num_stages(2, 64, 4096, "cuda") == 2
        assert mod._decode_num_stages(3, 2, 8192, "cuda") == 3
        probe.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError,
        KeyError,
        AttributeError,
        ImportError,
        TypeError,
        ValueError,
        AssertionError,
        OSError,
    ],
)
def test_unified_attention_retries_shared_memory_probe(monkeypatch, error):
    probe = Mock(side_effect=[error(), {"max_shared_mem": 65536}])
    active = SimpleNamespace(utils=SimpleNamespace(get_device_properties=probe))
    monkeypatch.setattr(
        import_module("triton.runtime.driver"), "driver", SimpleNamespace(active=active)
    )
    monkeypatch.setattr(version_utils, "_MAX_SHARED_MEM_CACHE", {})
    assert mod._max_shared_memory_bytes(0) is None
    assert mod._max_shared_memory_bytes(0) == 65536
    assert mod._max_shared_memory_bytes(0) == 65536
    assert probe.call_count == 2


@pytest.mark.parametrize(
    "error",
    [RuntimeError, AttributeError, TypeError, ValueError, AssertionError, OSError],
)
def test_unified_attention_device_resolution_failure(monkeypatch, error):
    monkeypatch.setattr(
        runtime.torch_device_fn, "current_device", Mock(side_effect=error)
    )
    assert mod._device_max_shared_memory("cuda") is None
    assert mod._device_max_shared_memory("cpu") is None
    assert mod._device_max_shared_memory("invalid-device") is None


@pytest.mark.parametrize(
    "max_smem,head_size,q_len,async_copy,enhance,v_dtype,stages",
    [
        (65536, 128, 1, False, "1", torch.bfloat16, 2),
        (65536, 256, 1, False, "1", torch.bfloat16, 2),
        (65536, 128, 1, True, "1", torch.bfloat16, 1),
        (65536, 256, 1, True, "1", torch.bfloat16, 1),
        (65536, 512, 1, False, "1", torch.bfloat16, 1),
        (65536, 96, 8, True, "1", torch.bfloat16, 1),
        (65536, 192, 8, True, "1", torch.bfloat16, 1),
        (65536, 512, 8, False, "1", torch.bfloat16, 1),
        (32768, 128, 1, False, "1", torch.bfloat16, 1),
        (None, 128, 1, False, "1", torch.bfloat16, 2),
        (None, 256, 1, True, "1", torch.bfloat16, 1),
        (232448, 128, 1, True, "1", torch.bfloat16, 5),
        (232448, 256, 1, True, "1", torch.bfloat16, 2),
        (232448, 128, 1, False, "0", torch.bfloat16, 3),
        (65536, 128, 1, False, "1", torch.float32, 1),
    ],
)
def test_unified_attention_launch_lds_guard(
    monkeypatch, max_smem, head_size, q_len, async_copy, enhance, v_dtype, stages
):
    monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", enhance)
    monkeypatch.setattr(mod.triton, "knobs", SimpleNamespace(), raising=False)
    monkeypatch.setattr(version_utils, "_is_sm90_nvidia_backend", lambda dev: True)
    monkeypatch.setattr(
        version_utils, "_pipeline_option_names", lambda: {"pipeline_merge_loads"}
    )
    monkeypatch.setattr(
        version_utils, "device_max_shared_memory_bytes", lambda d: max_smem
    )
    smem_probe = Mock(return_value=max_smem)
    monkeypatch.setattr(mod, "_device_max_shared_memory", smem_probe)
    monkeypatch.setattr(mod, "hip_use_async_copy_enabled", lambda: async_copy)
    monkeypatch.setattr(
        mod.torch_device_fn,
        "get_device_properties",
        lambda dev: SimpleNamespace(multi_processor_count=80),
    )
    kernel = MagicMock()
    monkeypatch.setattr(mod, "_paged_attn_fwd", kernel)

    q = torch.empty((8 * q_len, 16, head_size), dtype=torch.bfloat16)
    k = torch.empty((1, 16, 2, head_size), dtype=torch.bfloat16)
    mod.triton_unified_attention(
        q,
        k,
        torch.empty_like(k, dtype=v_dtype),
        torch.empty_like(q),
        torch.arange(9, dtype=torch.int32),
        q_len,
        torch.full((8,), 4096, dtype=torch.int32),
        4096,
        head_size**-0.5,
        False,
        (-1, -1),
        torch.zeros((8, 256), dtype=torch.int32),
        0.0,
        None,
        None,
        None,
    )
    launch = kernel.__getitem__.return_value.call_args.kwargs
    assert launch["num_stages"] == stages
    assert launch["num_warps"] == 4
    assert launch["TILE_KV"] == (64 if head_size <= 128 else 32)
    smem_probe.assert_called_once_with(q.device)
