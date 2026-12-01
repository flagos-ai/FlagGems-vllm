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

import random
import time
from typing import Optional

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils
from . import conftest as cfg

random.seed(time.time() // 100)


# Copied from transformers.models.llama.modeling_llama.rotate_half
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.cohere.modeling_cohere.rotate_half
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere/modeling_cohere.py
def rotate_interleave(x):
    """Rotates interleave the hidden dims of the input."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _torch_apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.Tensor] = None,
    rotary_interleaved: bool = False,
):
    q = q.float()
    k = k.float()
    if position_ids is None:
        cos = cos[None, : q.size(-3), None, :]
        sin = sin[None, : q.size(-3), None, :]
    else:
        cos = cos[position_ids].unsqueeze(-2)  # [bs, seq_len, 1, dim/2]
        sin = sin[position_ids].unsqueeze(-2)  # [bs, seq_len, 1, dim/2]
    if rotary_interleaved:
        cos = torch.repeat_interleave(cos, 2, dim=-1)  # [bs, seq_len, 1, dim]
        sin = torch.repeat_interleave(sin, 2, dim=-1)  # [bs, seq_len, 1, dim]
        rotate_fn = rotate_interleave
    else:
        cos = torch.cat([cos, cos], dim=-1)  # [bs, seq_len, 1, dim]
        sin = torch.cat([sin, sin], dim=-1)  # [bs, seq_len, 1, dim]
        rotate_fn = rotate_half

    q_embed = (q * cos) + (rotate_fn(q) * sin)
    k_embed = (k * cos) + (rotate_fn(k) * sin)

    return q_embed, k_embed


def _get_rope_cos_sin(max_seq_len, dim, dtype, base=10000, device=flaggems_vllm.device):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float().to(device) / dim))
    t = torch.arange(max_seq_len, device=device, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)

    return cos, sin


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("batch_size", [2] if cfg.TO_CPU else [4, 8])
@pytest.mark.parametrize("max_seq_len", [16] if cfg.TO_CPU else [512, 2048])
@pytest.mark.parametrize("q_heads,k_heads", [(8, 1), (6, 2), (1, 1), (8, 8)])
@pytest.mark.parametrize("head_dim", [8] if cfg.TO_CPU else [64, 96, 128, 256])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("rotary_interleaved", [True, False])
@pytest.mark.parametrize("has_pos_id", [True, False])
def test_apply_rotary_pos_emb(
    batch_size,
    max_seq_len,
    q_heads,
    k_heads,
    head_dim,
    dtype,
    has_pos_id,
    rotary_interleaved,
):
    seq_len = torch.randint(1, max_seq_len, (1,)).item()
    q = torch.randn(
        (batch_size, seq_len, q_heads, head_dim),
        dtype=dtype,
        device=flaggems_vllm.device,
    )
    k = torch.randn(
        (batch_size, seq_len, k_heads, head_dim),
        dtype=dtype,
        device=flaggems_vllm.device,
    )

    position_ids = torch.randint(
        0, max_seq_len, (batch_size, seq_len), device=flaggems_vllm.device
    )
    cos, sin = _get_rope_cos_sin(
        max_seq_len, head_dim, dtype, device=flaggems_vllm.device
    )

    ref_q = utils.to_reference(q, True)
    ref_k = utils.to_reference(k, True)
    ref_cos = utils.to_reference(cos, True)
    ref_sin = utils.to_reference(sin, True)
    ref_position_ids = utils.to_reference(position_ids)

    q_embed_ref, k_embed_ref = _torch_apply_rotary_pos_emb(
        q=ref_q,
        k=ref_k,
        cos=ref_cos,
        sin=ref_sin,
        position_ids=ref_position_ids if has_pos_id else None,
        rotary_interleaved=rotary_interleaved,
    )
    q_embed_out, k_embed_out = flaggems_vllm.apply_rotary_pos_emb(
        q=q,
        k=k,
        cos=cos,
        sin=sin,
        position_ids=position_ids if has_pos_id else None,
        rotary_interleaved=rotary_interleaved,
    )

    utils.gems_assert_close(q_embed_out, q_embed_ref, dtype)
    utils.gems_assert_close(k_embed_out, k_embed_ref, dtype)


def _rope_inputs(n_tokens, q_heads, k_heads, head_dim, dtype, max_position=4096):
    device = flaggems_vllm.device
    q = torch.randn((n_tokens, q_heads, head_dim), dtype=dtype, device=device)
    k = torch.randn((n_tokens, k_heads, head_dim), dtype=dtype, device=device)
    cos, sin = _get_rope_cos_sin(max_position, head_dim, dtype, device=device)
    position_ids = torch.randint(0, max_position, (n_tokens,), device=device)
    return q, k, cos, sin, position_ids


# Non-interleaved RoPE pairs element i with i + head_dim / 2, which another
# thread loads. In place, that thread may not have loaded yet when this one
# stores, so the result differs from run to run unless every load of a head is
# done before any store. Shapes are those where the missing barrier corrupted the
# output on H20 in 7 to 10 of 10 runs; the plain path is the one that exposes it,
# a single warp executes in lock step and hides it.
@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize(
    "n_tokens,q_heads,k_heads,head_dim",
    [
        (4096, 8, 1, 128),
        (4096, 32, 8, 128),
        (4096, 8, 8, 256),
        (512, 8, 1, 64),
        (64, 32, 8, 128),  # 2 warps: head_dim 128 with up to 128 tokens
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reorder_head_loop", [False, True])
def test_apply_rotary_pos_emb_inplace_matches_out_of_place(
    monkeypatch, n_tokens, q_heads, k_heads, head_dim, dtype, reorder_head_loop
):
    from flaggems_vllm.ops import rotary_embedding

    if reorder_head_loop and not rotary_embedding._HAS_REORDER_LOOP_LOADS:
        pytest.skip("needs a FlagTree that honors tle.range(..., reorder=...)")
    if not reorder_head_loop:
        # The plain loop at the default launch configuration.
        monkeypatch.setattr(rotary_embedding, "_HAS_REORDER_LOOP_LOADS", False)

    for _ in range(8):
        q, k, cos, sin, position_ids = _rope_inputs(
            n_tokens, q_heads, k_heads, head_dim, dtype
        )
        q_ref, k_ref = flaggems_vllm.apply_rotary_pos_emb(
            q.clone(), k.clone(), cos, sin, position_ids, rotary_interleaved=False
        )
        q_inplace, k_inplace = q.clone(), k.clone()
        flaggems_vllm.apply_rotary_pos_emb(
            q_inplace,
            k_inplace,
            cos,
            sin,
            position_ids,
            rotary_interleaved=False,
            inplace=True,
        )
        torch.testing.assert_close(q_inplace, q_ref, rtol=0, atol=0)
        torch.testing.assert_close(k_inplace, k_ref, rtol=0, atol=0)


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("rotary_interleaved", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_apply_rotary_pos_emb_inplace_matches_reference(rotary_interleaved, dtype):
    q, k, cos, sin, position_ids = _rope_inputs(257, 6, 2, 96, dtype)
    q_ref, k_ref = _torch_apply_rotary_pos_emb(
        q.unsqueeze(0),
        k.unsqueeze(0),
        cos,
        sin,
        position_ids=position_ids.unsqueeze(0),
        rotary_interleaved=rotary_interleaved,
    )
    q_out, k_out = q.clone(), k.clone()
    flaggems_vllm.apply_rotary_pos_emb(
        q_out,
        k_out,
        cos,
        sin,
        position_ids,
        rotary_interleaved=rotary_interleaved,
        inplace=True,
    )
    utils.gems_assert_close(q_out, q_ref.squeeze(0).to(dtype), dtype)
    utils.gems_assert_close(k_out, k_ref.squeeze(0).to(dtype), dtype)
