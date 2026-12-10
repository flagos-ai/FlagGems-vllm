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

from typing import List, Optional, Tuple

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils

device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name
IS_HOPPER = (
    vendor_name == "nvidia"
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 9
)


# Following varlen and paged attn tests are copied from
# https://github.com/vllm-project/flash-attention/blob/main/tests/test_vllm_flash_attn.py
def attn_bias_from_alibi_slopes(slopes, seqlen_q, seqlen_k, causal=False):
    device = slopes.device
    slopes = slopes.unsqueeze(-1).unsqueeze(-1)

    if causal:
        v = torch.arange(-seqlen_k + 1, 1, device=device, dtype=torch.float32)
        return v * slopes

    row_idx = torch.arange(seqlen_q, device=device, dtype=torch.long).unsqueeze(-1)
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    relative_pos = torch.abs(row_idx + seqlen_k - seqlen_q - col_idx)

    return -slopes * relative_pos.to(dtype=slopes.dtype)


def ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: List[int],
    kv_lens: List[int],
    block_tables: torch.Tensor,
    scale: float,
    attn_bias: torch.Tensor = None,
    sliding_window: Optional[int] = None,
    soft_cap: Optional[float] = None,
) -> torch.Tensor:
    num_seqs = len(query_lens)
    block_tables = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape

    outputs: List[torch.Tensor] = []
    start_idx = 0
    for i in range(num_seqs):
        query_len = query_lens[i]
        kv_len = kv_lens[i]
        # clone to avoid clobbering the query tensor
        q = query[start_idx : start_idx + query_len].clone()
        q *= scale

        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables[i, :num_kv_blocks]

        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
        k = k[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size)
        v = v[:kv_len]

        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)

        attn = torch.einsum("qhd,khd->hqk", q, k)
        empty_mask = torch.ones(query_len, kv_len, device=q.device)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        if sliding_window is not None:
            sliding_window_mask = (
                torch.triu(
                    empty_mask,
                    diagonal=kv_len - (query_len + sliding_window) + 1,
                )
                .bool()
                .logical_not()
            )
            mask |= sliding_window_mask
        if soft_cap is not None:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        attn.masked_fill_(mask, float("-inf"))

        if attn_bias is not None:
            attn = attn + attn_bias[i, :, :query_len, :kv_len]

        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        out = torch.einsum("hqk,khd->qhd", attn, v)

        outputs.append(out)
        start_idx += query_len

    return torch.cat(outputs, dim=0)


def make_paged_kv_cache(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    layout: str,
    device: str = device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Non-contiguous K/V caches: "interleaved" takes every other page, so the
    # page stride is still a multiple of 16; "padded" separates pages by one
    # element, so the page stride is odd.
    shape = (num_blocks, block_size, num_kv_heads, head_size)
    page_numel = block_size * num_kv_heads * head_size
    if layout == "interleaved":
        storage_shape = (num_blocks * 2, block_size, num_kv_heads, head_size)
        key_storage = torch.randn(*storage_shape, dtype=dtype, device=device)
        value_storage = torch.randn_like(key_storage)
        key_cache = key_storage[::2][:num_blocks]
        value_cache = value_storage[::2][:num_blocks]
    elif layout == "padded":
        storage_shape = (num_blocks, page_numel + 1)
        key_storage = torch.randn(*storage_shape, dtype=dtype, device=device)
        value_storage = torch.randn_like(key_storage)
        key_cache = key_storage[:, :page_numel].view(shape)
        value_cache = value_storage[:, :page_numel].view(shape)
    else:
        raise ValueError(f"unknown layout {layout}")

    assert key_cache.shape == shape
    assert value_cache.shape == shape
    assert key_cache.stride() == value_cache.stride()
    assert key_cache.stride(-1) == 1
    assert key_cache.stride(0) != page_numel
    return key_cache, value_cache


@pytest.mark.op_timeout(5400)
@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="Issue #2815: Not supported")
@pytest.mark.skipif(vendor_name == "hygon", reason="Issue #2816: Not working")
@pytest.mark.parametrize("seq_lens", [[(1, 1328), (5, 18), (129, 463)]])
@pytest.mark.parametrize("num_heads", [(4, 4), (8, 2), (16, 2)])
@pytest.mark.parametrize("head_size", [128, 192, 256])
@pytest.mark.parametrize("block_size", [32])
@pytest.mark.parametrize("sliding_window", [None])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("alibi", [False, True])
@pytest.mark.parametrize("soft_cap", [None, 10.0, 50.0])
@pytest.mark.parametrize("num_blocks", [32768, 2048])
# Hopper runs FA3 for optimize_init=False and the FA2 flash_attn_varlen_opt_func
# for optimize_init=True, so both implementations stay covered.
@pytest.mark.parametrize("optimize_init", [False, True])
@torch.inference_mode()
def test_flash_attn_varlen_func(
    monkeypatch,
    seq_lens: List[Tuple[int, int]],
    num_heads: Tuple[int, int],
    head_size: int,
    sliding_window: Optional[int],
    dtype: torch.dtype,
    block_size: int,
    alibi: bool,
    soft_cap: Optional[float],
    num_blocks: int,
    optimize_init: bool,
) -> None:
    # (Issue) numerical stability concern
    if alibi is True and soft_cap is not None:
        return

    with torch.device(flaggems_vllm.device):
        utils.init_seed(1234567890)

        if vendor_name == "cambricon":
            torch.manual_seed(123456)
            torch.mlu.manual_seed_all(123456)

        num_seqs = len(seq_lens)
        query_lens = [x[0] for x in seq_lens]
        kv_lens = [x[1] for x in seq_lens]
        num_query_heads = num_heads[0]
        num_kv_heads = num_heads[1]
        assert num_query_heads % num_kv_heads == 0
        max_query_len = max(query_lens)
        max_kv_len = max(kv_lens)
        window_size = (
            (sliding_window, sliding_window) if sliding_window is not None else (-1, -1)
        )
        scale = head_size**-0.5
        query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
        key_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
        )
        value_cache = torch.randn_like(key_cache)
        cu_query_lens = torch.tensor(
            [0] + query_lens, dtype=torch.int32, device=device
        ).cumsum(dim=0, dtype=torch.int32)
        seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)

        max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
        block_tables = torch.randint(
            0,
            num_blocks,
            (num_seqs, max_num_blocks_per_seq),
            dtype=torch.int32,
            device=device,
        )

        causal = True

        if alibi:
            # alibi_slopes = torch.rand(num_seqs, num_query_heads, device=device, dtype=torch.float32) * 0.3
            alibi_slopes = (
                torch.ones(
                    num_seqs,
                    num_query_heads,
                    device=device,
                    dtype=torch.float32,
                )
                * 0.3
            )
            attn_bias = attn_bias_from_alibi_slopes(
                alibi_slopes, max_query_len, max_kv_len, causal=causal
            )
        else:
            alibi_slopes, attn_bias = None, None

        if vendor_name == "cambricon" or (IS_HOPPER and not optimize_init):
            output = flaggems_vllm.flash_attn_varlen_func(
                q=query,
                k=key_cache,
                v=value_cache,
                cu_seqlens_q=cu_query_lens,
                seqused_k=seqused_k,
                max_seqlen_q=max_query_len,
                max_seqlen_k=max_kv_len,
                softmax_scale=scale,
                causal=causal,
                window_size=window_size,
                block_table=block_tables,
                softcap=soft_cap if soft_cap is not None else 0,
                alibi_slopes=alibi_slopes,
                fa_version=3 if IS_HOPPER else 2,
            )
        else:
            if optimize_init:
                output = flaggems_vllm.ops.flash_attn_varlen_opt_func(
                    q=query,
                    k=key_cache,
                    v=value_cache,
                    cu_seqlens_q=cu_query_lens,
                    seqused_k=seqused_k,
                    max_seqlen_q=max_query_len,
                    max_seqlen_k=max_kv_len,
                    softmax_scale=scale,
                    causal=causal,
                    window_size=window_size,
                    block_table=block_tables,
                    softcap=soft_cap if soft_cap is not None else 0,
                    alibi_slopes=alibi_slopes,
                    fa_version=2,
                )
            else:
                output = flaggems_vllm.ops.flash_attn_varlen_func(
                    q=query,
                    k=key_cache,
                    v=value_cache,
                    cu_seqlens_q=cu_query_lens,
                    seqused_k=seqused_k,
                    max_seqlen_q=max_query_len,
                    max_seqlen_k=max_kv_len,
                    softmax_scale=scale,
                    causal=causal,
                    window_size=window_size,
                    block_table=block_tables,
                    softcap=soft_cap if soft_cap is not None else 0,
                    alibi_slopes=alibi_slopes,
                    fa_version=2,
                )

        ref_output = ref_paged_attn(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            query_lens=query_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
            scale=scale,
            attn_bias=attn_bias,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
        )

        msg = f"{torch.max(torch.abs(output - ref_output))}"
        torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=1e-2, msg=msg)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="Issue #2815: Not supported")
@pytest.mark.skipif(vendor_name == "hygon", reason="Issue #2816: Not working")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
# flash_attn_varlen_opt_func only supports fa_version=2.
@pytest.mark.parametrize(
    "optimize_init, fa_version",
    [(False, 2), (True, 2)] + ([(False, 3)] if IS_HOPPER else []),
)
@pytest.mark.parametrize("layout", ["interleaved", "padded"])
@torch.inference_mode()
def test_flash_attn_varlen_func_noncontiguous_kv_cache(
    dtype: torch.dtype,
    optimize_init: bool,
    fa_version: int,
    layout: str,
) -> None:
    with torch.device(flaggems_vllm.device):
        utils.init_seed(1234567890)

        seq_lens = [(1, 1328), (5, 18), (129, 463)]
        query_lens = [x[0] for x in seq_lens]
        kv_lens = [x[1] for x in seq_lens]
        num_seqs = len(seq_lens)
        num_query_heads = 8
        num_kv_heads = 2
        head_size = 128
        block_size = 32
        num_blocks = 2048
        max_query_len = max(query_lens)
        max_kv_len = max(kv_lens)
        window_size = (-1, -1)
        scale = head_size**-0.5

        query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
        key_cache, value_cache = make_paged_kv_cache(
            num_blocks,
            block_size,
            num_kv_heads,
            head_size,
            dtype=dtype,
            layout=layout,
            device=device,
        )
        cu_query_lens = torch.tensor(
            [0] + query_lens, dtype=torch.int32, device=device
        ).cumsum(dim=0, dtype=torch.int32)
        seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)

        max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
        block_tables = torch.randint(
            0,
            num_blocks,
            (num_seqs, max_num_blocks_per_seq),
            dtype=torch.int32,
            device=device,
        )

        op = (
            flaggems_vllm.ops.flash_attn_varlen_opt_func
            if optimize_init
            else flaggems_vllm.ops.flash_attn_varlen_func
        )
        kwargs = dict(
            q=query,
            k=key_cache,
            v=value_cache,
            cu_seqlens_q=cu_query_lens,
            seqused_k=seqused_k,
            max_seqlen_q=max_query_len,
            max_seqlen_k=max_kv_len,
            softmax_scale=scale,
            causal=True,
            window_size=window_size,
            block_table=block_tables,
            softcap=0,
            fa_version=fa_version,
        )
        if fa_version == 3 and layout == "padded":
            # FA3 addresses paged K/V in whole token rows, so a page stride that
            # is not a multiple of the token stride must be rejected.
            with pytest.raises(NotImplementedError, match="page stride"):
                op(**kwargs)
            return

        output = op(**kwargs)

        ref_output = ref_paged_attn(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            query_lens=query_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
            scale=scale,
        )

        max_diff = torch.max(torch.abs(output - ref_output))
        msg = f"max_diff={max_diff}, k_stride={key_cache.stride()}"
        torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=1e-2, msg=msg)


@pytest.mark.skipif(vendor_name == "kunlunxin", reason="Issue #2815: Not working")
@pytest.mark.skipif(vendor_name == "hygon", reason="Issue #2816: Not working")
@pytest.mark.flash_attn_varlen_func
@pytest.mark.parametrize("seq_lens", [[(1, 1328), (1, 18), (1, 463)]])
@pytest.mark.parametrize("num_heads", [(8, 2)])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("block_size", [32])
@pytest.mark.parametrize("sliding_window", [None])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("soft_cap", [None, 10.0])
@pytest.mark.parametrize("num_blocks", [2048])
@torch.inference_mode()
def test_flash_attn_varlen_func_swap_qg(
    monkeypatch,
    seq_lens: List[Tuple[int, int]],
    num_heads: Tuple[int, int],
    head_size: int,
    sliding_window: Optional[int],
    dtype: torch.dtype,
    block_size: int,
    soft_cap: Optional[float],
    num_blocks: int,
) -> None:
    with torch.device(flaggems_vllm.device):
        utils.init_seed(1234567890)
        num_seqs = len(seq_lens)
        query_lens = [x[0] for x in seq_lens]
        kv_lens = [x[1] for x in seq_lens]
        num_query_heads = num_heads[0]
        num_kv_heads = num_heads[1]
        assert num_query_heads % num_kv_heads == 0
        max_query_len = max(query_lens)
        max_kv_len = max(kv_lens)
        window_size = (
            (sliding_window, sliding_window) if sliding_window is not None else (-1, -1)
        )
        scale = head_size**-0.5
        query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
        key_cache = torch.randn(
            num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
        )
        value_cache = torch.randn_like(key_cache)
        cu_query_lens = torch.tensor(
            [0] + query_lens, dtype=torch.int32, device=device
        ).cumsum(dim=0, dtype=torch.int32)
        seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)

        max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
        block_tables = torch.randint(
            0,
            num_blocks,
            (num_seqs, max_num_blocks_per_seq),
            dtype=torch.int32,
            device=device,
        )

        if vendor_name == "cambricon" or IS_HOPPER:
            output = flaggems_vllm.flash_attn_varlen_func(
                q=query,
                k=key_cache,
                v=value_cache,
                cu_seqlens_q=cu_query_lens,
                seqused_k=seqused_k,
                max_seqlen_q=max_query_len,
                max_seqlen_k=max_kv_len,
                softmax_scale=scale,
                causal=True,
                window_size=window_size,
                block_table=block_tables,
                softcap=soft_cap if soft_cap is not None else 0,
                fa_version=3 if IS_HOPPER else 2,
            )
        else:
            output = flaggems_vllm.ops.flash_attn_varlen_func(
                q=query,
                k=key_cache,
                v=value_cache,
                cu_seqlens_q=cu_query_lens,
                seqused_k=seqused_k,
                max_seqlen_q=max_query_len,
                max_seqlen_k=max_kv_len,
                softmax_scale=scale,
                causal=True,
                window_size=window_size,
                block_table=block_tables,
                softcap=soft_cap if soft_cap is not None else 0,
                fa_version=2,
            )

        ref_output = ref_paged_attn(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            query_lens=query_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
            scale=scale,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
        )

        torch.testing.assert_close(
            output, ref_output, atol=2e-2, rtol=1e-2
        ), f"{torch.max(torch.abs(output - ref_output))}"


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
# GQA ratio 1 and 5 are not packed, 4 is packed into one head group.
@pytest.mark.parametrize("num_heads", [(4, 4), (10, 2), (8, 2)])
@pytest.mark.parametrize("window_left", [-1, 0])
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_attention_sink(
    num_heads: Tuple[int, int],
    window_left: int,
) -> None:
    with torch.device(flaggems_vllm.device):
        utils.init_seed(1234567890)

        query_lens = [256, 64]
        kv_lens = [2256, 2064]
        num_query_heads, num_kv_heads = num_heads
        head_size = 128
        dtype = torch.bfloat16
        scale = head_size**-0.5

        query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
        key = torch.randn(sum(kv_lens), num_kv_heads, head_size, dtype=dtype)
        value = torch.randn_like(key)
        s_aux = torch.randn(num_query_heads, dtype=torch.bfloat16)
        cu_query_lens = torch.tensor(
            [0] + query_lens, dtype=torch.int32, device=device
        ).cumsum(dim=0, dtype=torch.int32)
        cu_kv_lens = torch.tensor(
            [0] + kv_lens, dtype=torch.int32, device=device
        ).cumsum(dim=0, dtype=torch.int32)

        output, lse = flaggems_vllm.flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_query_lens,
            cu_seqlens_k=cu_kv_lens,
            max_seqlen_q=max(query_lens),
            max_seqlen_k=max(kv_lens),
            softmax_scale=scale,
            causal=True,
            window_size=(window_left, -1),
            s_aux=s_aux,
            return_softmax_lse=True,
            fa_version=3,
        )

        # The sink adds exp(s_aux) to every softmax denominator.
        ref_outputs, ref_lses = [], []
        q_start = k_start = 0
        for query_len, kv_len in zip(query_lens, kv_lens):
            q = query[q_start : q_start + query_len].float()
            k = key[k_start : k_start + kv_len].float()
            v = value[k_start : k_start + kv_len].float()
            k = torch.repeat_interleave(k, num_query_heads // num_kv_heads, dim=1)
            v = torch.repeat_interleave(v, num_query_heads // num_kv_heads, dim=1)
            attn = torch.einsum("qhd,khd->hqk", q, k) * scale
            q_pos = torch.arange(query_len)[:, None] + kv_len - query_len
            k_pos = torch.arange(kv_len)[None, :]
            mask = k_pos > q_pos
            if window_left >= 0:
                mask |= k_pos < q_pos - window_left
            attn.masked_fill_(mask, float("-inf"))
            sink = s_aux.float()[:, None, None].expand(-1, query_len, 1)
            attn = torch.cat([attn, sink], dim=-1)
            probs = torch.softmax(attn, dim=-1)[..., :-1]
            ref_outputs.append(torch.einsum("hqk,khd->qhd", probs, v))
            ref_lses.append(torch.logsumexp(attn, dim=-1))
            q_start += query_len
            k_start += kv_len

        ref_output = torch.cat(ref_outputs).to(dtype)
        ref_lse = torch.cat(ref_lses, dim=-1)
        torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "nvidia", reason="Large dense KV regression")
@pytest.mark.parametrize("fa_version", [2, 3] if IS_HOPPER else [2])
# "later_start": the second sequence starts past 2**31 elements of the packed
# K/V. "within_sequence": a single sequence spans more than 2**31 elements.
@pytest.mark.parametrize("layout", ["later_start", "within_sequence"])
@torch.inference_mode()
def test_flash_attn_varlen_func_large_dense_kv_offset(
    fa_version: int, layout: str
) -> None:
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        pytest.skip("large dense KV regression requires 10 GiB free")
    with torch.device(flaggems_vllm.device):
        num_kv_heads, head_size = 8, 128
        long_kv_len = 2**31 // (num_kv_heads * head_size) + 64
        kv_lens = [long_kv_len, 512] if layout == "later_start" else [long_kv_len]
        dtype = torch.bfloat16
        scale = head_size**-0.5

        # Only the trailing tokens of the last sequence are non-zero, so the
        # reference attends over the full last sequence cheaply.
        key = torch.zeros(sum(kv_lens), num_kv_heads, head_size, dtype=dtype)
        value = torch.zeros_like(key)
        key[-512:].normal_()
        value[-512:].normal_()
        query = torch.randn(len(kv_lens), num_kv_heads, head_size, dtype=dtype)
        cu_kv_lens = torch.tensor(
            [0] + kv_lens, dtype=torch.int32, device=device
        ).cumsum(dim=0, dtype=torch.int32)

        output = flaggems_vllm.flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=torch.arange(
                len(kv_lens) + 1, dtype=torch.int32, device=device
            ),
            cu_seqlens_k=cu_kv_lens,
            max_seqlen_q=1,
            max_seqlen_k=max(kv_lens),
            softmax_scale=scale,
            causal=True,
            fa_version=fa_version,
        )

        k = key[-kv_lens[-1] :].float()
        v = value[-kv_lens[-1] :].float()
        attn = torch.einsum("hd,khd->hk", query[-1].float(), k) * scale
        ref_output = torch.einsum("hk,khd->hd", torch.softmax(attn, dim=-1), v)
        torch.testing.assert_close(
            output[-1], ref_output.to(dtype), atol=2e-2, rtol=1e-2
        )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
# Non-causal MHA short queries that stay on direct, plus unpacked multi-row
# queries (MHA and GQA ratio 5) large enough to leave the BM16 decode buckets.
@pytest.mark.parametrize(
    "batch_size, query_len, kv_len, num_heads, causal",
    [
        (64, 1, 2048, (32, 32), False),
        (16, 16, 4096, (32, 32), False),
        (16, 64, 4096, (32, 32), True),
        (16, 64, 4096, (40, 8), True),
        (4, 512, 8192, (40, 8), False),
    ],
)
@pytest.mark.parametrize("paged", [False, True])
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_matches_fa2(
    batch_size: int,
    query_len: int,
    kv_len: int,
    num_heads: Tuple[int, int],
    causal: bool,
    paged: bool,
) -> None:
    with torch.device(flaggems_vllm.device):
        utils.init_seed(1234567890)

        num_query_heads, num_kv_heads = num_heads
        head_size, block_size = 128, 16
        dtype = torch.bfloat16
        query = torch.randn(
            batch_size * query_len, num_query_heads, head_size, dtype=dtype
        )
        cu_query_lens = (
            torch.arange(batch_size + 1, dtype=torch.int32, device=device) * query_len
        )
        kwargs = dict(
            q=query,
            cu_seqlens_q=cu_query_lens,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            softmax_scale=head_size**-0.5,
            causal=causal,
            return_softmax_lse=True,
        )
        if paged:
            num_blocks = batch_size * kv_len // block_size
            key = torch.randn(
                num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
            )
            block_tables = torch.randperm(num_blocks, device=device).to(torch.int32)
            kwargs.update(
                block_table=block_tables.view(batch_size, -1),
                seqused_k=torch.full(
                    (batch_size,), kv_len, dtype=torch.int32, device=device
                ),
            )
        else:
            key = torch.randn(batch_size * kv_len, num_kv_heads, head_size, dtype=dtype)
            kwargs.update(
                cu_seqlens_k=torch.arange(
                    batch_size + 1, dtype=torch.int32, device=device
                )
                * kv_len
            )
        kwargs.update(k=key, v=torch.randn_like(key))

        output, lse = flaggems_vllm.flash_attn_varlen_func(**kwargs, fa_version=3)
        ref_output, ref_lse = flaggems_vllm.flash_attn_varlen_func(
            **kwargs, fa_version=2
        )
        torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "query_length,capacity,kv_lengths",
    [
        (1, 2048, [129, 0]),
        (512, 512, [512, 493]),
        (1024, 1024, [1024, 1015, 1021]),
        (1040, 1040, [0, 217, 1040]),
    ],
)
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_paged_capacity(query_length, capacity, kv_lengths):
    """Graph capacity can exceed the live KV lengths, including an empty split."""
    utils.init_seed(1234567)
    batch = len(kv_lengths)
    h, hk, dim, page = 8, 2, 128, 16
    q = torch.randn(batch * query_length, h, dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(
        batch * capacity // page, page, hk, dim, device=device, dtype=q.dtype
    )
    v = torch.randn_like(k)
    pages = torch.randperm(len(k), device=device, dtype=torch.int32).view(batch, -1)
    lengths = torch.tensor(kv_lengths, device=device, dtype=torch.int32)
    cu = torch.arange(batch + 1, device=device, dtype=torch.int32) * query_length
    out = torch.empty_like(q)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu,
        max_seqlen_q=query_length,
        max_seqlen_k=capacity,
        seqused_k=lengths,
        block_table=pages,
        causal=True,
        fa_version=3,
        out=out,
        return_softmax_lse=True,
    )
    got, lse = flaggems_vllm.flash_attn_varlen_func(**kwargs)
    if query_length == 1:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got, lse = flaggems_vllm.flash_attn_varlen_func(**kwargs)
        for _ in range(3):
            out.fill_(float("nan"))
            graph.replay()
            assert torch.isfinite(got).all()
    assert got.data_ptr() == out.data_ptr()
    for b, length in enumerate(kv_lengths):
        rows = slice(b * query_length, (b + 1) * query_length)
        if length == 0:
            assert torch.count_nonzero(got[rows]) == 0
            assert torch.isneginf(lse[:, rows]).all()
            continue

        def unpack(cache):
            tokens = cache[pages[b].long()].reshape(-1, hk, dim)[:length]
            return tokens.float().repeat_interleave(h // hk, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q[rows].float(), unpack(k)) * dim**-0.5
        q_pos = torch.arange(query_length, device=device) + length - query_length
        scores.masked_fill_(
            torch.arange(length, device=device) > q_pos[:, None], -torch.inf
        )
        ref_lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, -1).nan_to_num()
        ref = torch.einsum("hqk,khd->qhd", probs, unpack(v))
        utils.gems_assert_close(
            got[rows].float(), ref, dtype=torch.float32, atol=2e-2, rtol=1e-2
        )
        utils.gems_assert_close(
            lse[:, rows], ref_lse, dtype=torch.float32, atol=1e-3, rtol=1e-3
        )


def _make_paged_varlen_inputs(
    total_q: int,
    cu_seqlens_q_list: List[int],
    seqused_k_list: List[int],
    max_seqlen_k: int,
    num_heads: Tuple[int, int],
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    batch_size = len(seqused_k_list)
    num_query_heads, num_kv_heads = num_heads
    blocks_per_seq = (max_seqlen_k + block_size - 1) // block_size
    num_blocks = max(1, batch_size * blocks_per_seq)
    q = torch.randn(total_q, num_query_heads, head_size, device=device, dtype=dtype)
    k = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, device=device, dtype=dtype
    )
    v = torch.randn_like(k)
    pages = torch.randperm(num_blocks, device=device, dtype=torch.int32).view(
        batch_size, blocks_per_seq
    )
    cu_q = torch.tensor(cu_seqlens_q_list, device=device, dtype=torch.int32)
    seq_k = torch.tensor(seqused_k_list, device=device, dtype=torch.int32)
    return q, k, v, cu_q, seq_k, pages


def _assert_paged_varlen_matches_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    lse: Optional[torch.Tensor],
    cu_seqlens_q_list: List[int],
    seqused_k_list: List[int],
    block_table: torch.Tensor,
    causal: bool,
    scale: float,
    q_chunk_size: int = 64,
) -> None:
    num_heads = q.shape[1]
    num_kv_heads = k.shape[2]
    head_size = q.shape[2]
    gqa_ratio = num_heads // num_kv_heads

    for b, kv_len in enumerate(seqused_k_list):
        q_bos = cu_seqlens_q_list[b]
        q_eos = cu_seqlens_q_list[b + 1]
        q_len = q_eos - q_bos
        if q_len == 0:
            continue
        if kv_len == 0:
            assert torch.count_nonzero(output[q_bos:q_eos]) == 0
            if lse is not None:
                assert torch.isneginf(lse[:, q_bos:q_eos]).all()
            continue

        blocks_needed = (kv_len + k.shape[1] - 1) // k.shape[1]
        pages_b = block_table[b, :blocks_needed].long()
        k_b = (
            k[pages_b]
            .reshape(-1, num_kv_heads, head_size)[:kv_len]
            .float()
            .repeat_interleave(gqa_ratio, dim=1)
        )
        v_b = (
            v[pages_b]
            .reshape(-1, num_kv_heads, head_size)[:kv_len]
            .float()
            .repeat_interleave(gqa_ratio, dim=1)
        )
        k_positions = torch.arange(kv_len, device=q.device)
        for start in range(0, q_len, q_chunk_size):
            end = min(q_len, start + q_chunk_size)
            q_chunk = q[q_bos + start : q_bos + end].float()
            scores = torch.einsum("qhd,khd->hqk", q_chunk, k_b) * scale
            if causal:
                q_pos = (
                    torch.arange(start, end, device=q.device) + kv_len - q_len
                )
                scores.masked_fill_(k_positions > q_pos[:, None], -torch.inf)
            ref_lse = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1).nan_to_num()
            ref = torch.einsum("hqk,khd->qhd", probs, v_b)
            utils.gems_assert_close(
                output[q_bos + start : q_bos + end].float(),
                ref,
                dtype=torch.float32,
                atol=2e-2,
                rtol=1e-2,
            )
            if lse is not None:
                utils.gems_assert_close(
                    lse[:, q_bos + start : q_bos + end],
                    ref_lse,
                    dtype=torch.float32,
                    atol=1e-3,
                    rtol=1e-3,
                )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "cu_seqlens_q_list, seqused_k_list",
    [
        ([0, 1024, 1500], [1024, 1024]),
        ([0, 0, 1024], [1024, 1024]),
    ],
)
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_padded_q_prefill(
    cu_seqlens_q_list: List[int],
    seqused_k_list: List[int],
) -> None:
    """Padded-Q prefill with staged_kv must load cu_seqlens_q and leave tail untouched."""
    utils.init_seed(20261210)
    max_q, max_k, dim, block_size = 1024, 1024, 128, 16
    num_heads = (32, 8)
    total_q = len(seqused_k_list) * max_q
    q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=total_q,
        cu_seqlens_q_list=cu_seqlens_q_list,
        seqused_k_list=seqused_k_list,
        max_seqlen_k=max_k,
        num_heads=num_heads,
        head_size=dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    scale = dim**-0.5
    used_q = cu_seqlens_q_list[-1]

    out_zero = torch.zeros_like(q)
    got_zero, lse_zero = flaggems_vllm.flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        seqused_k=seq_k,
        block_table=pages,
        causal=True,
        softmax_scale=scale,
        out=out_zero,
        return_softmax_lse=True,
        fa_version=3,
    )
    assert got_zero.data_ptr() == out_zero.data_ptr()
    assert torch.count_nonzero(got_zero[used_q:]) == 0
    _assert_paged_varlen_matches_ref(
        q, k, v, got_zero, lse_zero, cu_seqlens_q_list, seqused_k_list, pages, True, scale
    )

    out_sentinel = torch.full_like(q, 3.5)
    got_sentinel, lse_sentinel = flaggems_vllm.flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        seqused_k=seq_k,
        block_table=pages,
        causal=True,
        softmax_scale=scale,
        out=out_sentinel,
        return_softmax_lse=True,
        fa_version=3,
    )
    utils.gems_assert_equal(
        got_sentinel[used_q:], torch.full_like(got_sentinel[used_q:], 3.5)
    )
    _assert_paged_varlen_matches_ref(
        q,
        k,
        v,
        got_sentinel,
        lse_sentinel,
        cu_seqlens_q_list,
        seqused_k_list,
        pages,
        True,
        scale,
    )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "total_q, cu_seqlens_q_list, seqused_k_list, max_seqlen_k, use_cuda_graph",
    [
        (2, [0, 0, 1], [0, 1024], 1024, True),
        (4, [0, 0, 1], [0, 1024], 1024, False),
        (2, [0, 0, 1], [0, 2048], 2048, True),
        (1, [0, 1], [0], 128, False),
        (2, [0, 1, 2], [0, 128], 128, False),
        (1, [0, 1], [0], 1024, True),
        (2, [0, 1, 2], [0, 2048], 2048, True),
        (1, [0, 1], [0], 4096, True),
    ],
)
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_padded_q_decode(
    total_q: int,
    cu_seqlens_q_list: List[int],
    seqused_k_list: List[int],
    max_seqlen_k: int,
    use_cuda_graph: bool,
) -> None:
    """Padded-Q and k_len=0 decode must index via cu_seqlens_q and leave tail untouched."""
    utils.init_seed(20261211)
    max_q, dim, block_size = 1, 128, 16
    num_heads = (32, 8)
    q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=total_q,
        cu_seqlens_q_list=cu_seqlens_q_list,
        seqused_k_list=seqused_k_list,
        max_seqlen_k=max_seqlen_k,
        num_heads=num_heads,
        head_size=dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    scale = dim**-0.5
    used_q = cu_seqlens_q_list[-1]
    out = torch.zeros_like(q)
    out[used_q:].fill_(3.5)

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seq_k,
        block_table=pages,
        causal=True,
        softmax_scale=scale,
        out=out,
        return_softmax_lse=True,
        fa_version=3,
    )
    got, lse = flaggems_vllm.flash_attn_varlen_func(**kwargs)
    assert got.data_ptr() == out.data_ptr()
    if used_q < total_q:
        utils.gems_assert_equal(
            got[used_q:], torch.full_like(got[used_q:], 3.5)
        )
    _assert_paged_varlen_matches_ref(
        q, k, v, got, lse, cu_seqlens_q_list, seqused_k_list, pages, True, scale
    )

    if use_cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got, lse = flaggems_vllm.flash_attn_varlen_func(**kwargs)
        for _ in range(3):
            out[:used_q].fill_(float("nan"))
            out[used_q:].fill_(3.5)
            graph.replay()
            assert torch.isfinite(got[:used_q]).all()
            if used_q < total_q:
                utils.gems_assert_equal(
                    got[used_q:], torch.full_like(got[used_q:], 3.5)
                )
        _assert_paged_varlen_matches_ref(
            q, k, v, got, lse, cu_seqlens_q_list, seqused_k_list, pages, True, scale
        )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "batch_size, query_len, kv_len",
    [
        (4, 512, 2048),
        (1, 1024, 2048),
    ],
)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_chunked_prefill_staged_kv(
    batch_size: int,
    query_len: int,
    kv_len: int,
    causal: bool,
    dtype: torch.dtype,
) -> None:
    """Chunked prefill (Q < KV) must match FP32 reference for causal and non-causal."""
    utils.init_seed(20261212)
    num_heads, dim, block_size = (32, 8), 128, 16
    cu_seqlens_q_list = [i * query_len for i in range(batch_size + 1)]
    seqused_k_list = [kv_len] * batch_size
    q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=batch_size * query_len,
        cu_seqlens_q_list=cu_seqlens_q_list,
        seqused_k_list=seqused_k_list,
        max_seqlen_k=kv_len,
        num_heads=num_heads,
        head_size=dim,
        block_size=block_size,
        dtype=dtype,
    )
    scale = dim**-0.5
    got, lse = flaggems_vllm.flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        seqused_k=seq_k,
        block_table=pages,
        causal=causal,
        softmax_scale=scale,
        return_softmax_lse=True,
        fa_version=3,
    )
    _assert_paged_varlen_matches_ref(
        q, k, v, got, lse, cu_seqlens_q_list, seqused_k_list, pages, causal, scale
    )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "batch_size, max_seqlen_k, seqused_k_list",
    [
        (2, 2048, [2048, 2048]),
        (2, 2048, [1500, 0]),
        (1, 4096, [4096]),
        (1, 4096, [2500]),
    ],
)
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_multitile_decode(
    batch_size: int,
    max_seqlen_k: int,
    seqused_k_list: List[int],
) -> None:
    """Multi-tile _decode_page_tile routes must match FP32 reference in eager and graph."""
    utils.init_seed(20261213)
    num_heads, dim, block_size = (32, 8), 128, 16
    cu_seqlens_q_list = list(range(batch_size + 1))
    q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=batch_size,
        cu_seqlens_q_list=cu_seqlens_q_list,
        seqused_k_list=seqused_k_list,
        max_seqlen_k=max_seqlen_k,
        num_heads=num_heads,
        head_size=dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    scale = dim**-0.5
    out = torch.empty_like(q)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seq_k,
        block_table=pages,
        causal=True,
        softmax_scale=scale,
        out=out,
        return_softmax_lse=True,
        fa_version=3,
    )
    got, lse = flaggems_vllm.flash_attn_varlen_func(**kwargs)
    _assert_paged_varlen_matches_ref(
        q, k, v, got, lse, cu_seqlens_q_list, seqused_k_list, pages, True, scale
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got, lse = flaggems_vllm.flash_attn_varlen_func(**kwargs)
    for _ in range(3):
        out.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(got).all()
    _assert_paged_varlen_matches_ref(
        q, k, v, got, lse, cu_seqlens_q_list, seqused_k_list, pages, True, scale
    )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "total_q, cu_seqlens_q_list, seqused_k_list, max_seqlen_q, max_seqlen_k, num_heads, head_dim",
    [
        (12, [0, 12], [2048], 12, 2048, (32, 8), 128),
        (12, [0, 12], [2048], 12, 2048, (4, 1), 256),
        (12, [0, 5, 12], [1024, 2048], 12, 2048, (32, 8), 128),
        (24, [0, 0, 5], [0, 2048], 12, 2048, (32, 8), 128),
        (9, [0, 5, 9], [0, 2048], 12, 2048, (32, 8), 128),
    ],
)
@pytest.mark.parametrize("causal", [True, False])
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_short_q_split_kv(
    total_q: int,
    cu_seqlens_q_list: List[int],
    seqused_k_list: List[int],
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads: Tuple[int, int],
    head_dim: int,
    causal: bool,
) -> None:
    """Short-Q multi-row (1 < Q <= 16) handles causal, non-causal, and varlen/padded Q."""
    utils.init_seed(20261214)
    block_size = 16
    q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=total_q,
        cu_seqlens_q_list=cu_seqlens_q_list,
        seqused_k_list=seqused_k_list,
        max_seqlen_k=max_seqlen_k,
        num_heads=num_heads,
        head_size=head_dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    scale = head_dim**-0.5
    used_q = cu_seqlens_q_list[-1]
    out = torch.zeros_like(q)
    out[used_q:].fill_(3.5)

    got, lse = flaggems_vllm.flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seq_k,
        block_table=pages,
        causal=causal,
        softmax_scale=scale,
        out=out,
        return_softmax_lse=True,
        fa_version=3,
    )
    if used_q < total_q:
        utils.gems_assert_equal(
            got[used_q:], torch.full_like(got[used_q:], 3.5)
        )
    _assert_paged_varlen_matches_ref(
        q, k, v, got, lse, cu_seqlens_q_list, seqused_k_list, pages, causal, scale
    )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "batch_size, query_len, kv_len, num_heads, head_dim",
    [
        (2, 1, 2048, (32, 8), 128),
        (1, 12, 8192, (4, 1), 256),
    ],
)
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_bounded_split_counter_cache(
    batch_size: int,
    query_len: int,
    kv_len: int,
    num_heads: Tuple[int, int],
    head_dim: int,
) -> None:
    """Repeated eager calls with out=None and num_splits=0 must not leak counter entries."""
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention import (
        launcher,
    )

    utils.init_seed(20261215)
    block_size = 16
    cu_seqlens_q_list = [i * query_len for i in range(batch_size + 1)]
    seqused_k_list = [kv_len] * batch_size
    base_q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=batch_size * query_len,
        cu_seqlens_q_list=cu_seqlens_q_list,
        seqused_k_list=seqused_k_list,
        max_seqlen_k=kv_len,
        num_heads=num_heads,
        head_size=head_dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    scale = head_dim**-0.5

    # Warm once before measuring cache growth across distinct tensor allocations.
    ref_out = flaggems_vllm.flash_attn_varlen_func(
        q=base_q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        seqused_k=seq_k,
        block_table=pages,
        causal=True,
        softmax_scale=scale,
        num_splits=0,
        fa_version=3,
    )
    _assert_paged_varlen_matches_ref(
        base_q, k, v, ref_out, None, cu_seqlens_q_list, seqused_k_list, pages, True, scale
    )

    decode_before = len(launcher._decode_split_counters)
    sched_before = len(launcher._split_scheduler_counters)
    # Retain allocated Q tensors so PyTorch does not immediately reuse data_ptr().
    distinct_qs = [base_q.clone() for _ in range(24)]
    for q_i in distinct_qs:
        got = flaggems_vllm.flash_attn_varlen_func(
            q=q_i,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            seqused_k=seq_k,
            block_table=pages,
            causal=True,
            softmax_scale=scale,
            num_splits=0,
            fa_version=3,
        )
        utils.gems_assert_close(
            got.float(), ref_out.float(), dtype=torch.float32, atol=2e-2, rtol=1e-2
        )

    assert len(launcher._decode_split_counters) - decode_before <= 1
    assert len(launcher._split_scheduler_counters) - sched_before <= 1


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "shape_name, cu_seqlens_q_list, seqused_k_list, num_heads, block_size",
    [
        ("tp1_short_prefill", [0, 1035], [1035], (16, 2), 32),
        ("tp1_batched_decode", list(range(257)), [1] * 256, (16, 2), 32),
        (
            "tp1_mixed_short_kv",
            [0, 1, 2, 3, 4, 46, 4152, 8258, 12364, 16384],
            [4110, 4108, 4107, 4107, 4106, 4106, 4106, 4106, 4020],
            (16, 2),
            32,
        ),
        ("tp1_mixed_long_kv", [0, 12, 16384], [32780, 16372], (16, 2), 32),
        (
            "tp1_short_q_long_kv",
            [0, 1, 2, 3, 67],
            [65560, 65555, 65550, 65546],
            (16, 2),
            32,
        ),
        ("tp1_large_q_long_kv", [0, 16384], [65536], (16, 2), 32),
        ("tp4_short_prefill", [0, 1036], [1036], (4, 1), 16),
        ("tp4_batched_decode", list(range(513)), [32] * 512, (4, 1), 16),
        (
            "tp4_mixed_short_kv",
            list(range(17))
            + [
                182,
                1217,
                2253,
                3287,
                4321,
                5355,
                6390,
                7424,
                8458,
                9494,
                10528,
                11562,
                12596,
                13631,
                14667,
                15702,
                16384,
            ],
            [
                1038,
                1035,
                1035,
                1037,
                1035,
                1035,
                1035,
                1035,
                1035,
                1035,
                1036,
                1035,
                1037,
                1035,
                1035,
                1035,
                1034,
                1035,
                1036,
                1034,
                1034,
                1034,
                1035,
                1034,
                1034,
                1036,
                1034,
                1034,
                1034,
                1035,
                1036,
                1035,
                682,
            ],
            (4, 1),
            16,
        ),
        ("tp4_mixed_long_kv", [0, 12, 16384], [65548, 16372], (4, 1), 16),
        ("tp4_short_q_long_kv", [0, 12], [32780], (4, 1), 16),
        ("tp4_large_q_long_kv", [0, 16384], [65536], (4, 1), 16),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_d256_cohort1_accuracy(
    shape_name: str,
    cu_seqlens_q_list: List[int],
    seqused_k_list: List[int],
    num_heads: Tuple[int, int],
    block_size: int,
    dtype: torch.dtype,
) -> None:
    """D=256 Cohort 1 shapes (FP16 and BF16) must match FP32 reference."""
    utils.init_seed(20261216)
    head_dim = 256
    total_q = cu_seqlens_q_list[-1]
    max_seqlen_q = max(
        b - a for a, b in zip(cu_seqlens_q_list[:-1], cu_seqlens_q_list[1:])
    )
    max_seqlen_k = max(seqused_k_list)
    q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=total_q,
        cu_seqlens_q_list=cu_seqlens_q_list,
        seqused_k_list=seqused_k_list,
        max_seqlen_k=max_seqlen_k,
        num_heads=num_heads,
        head_size=head_dim,
        block_size=block_size,
        dtype=dtype,
    )
    scale = head_dim**-0.5
    got, lse = flaggems_vllm.flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seq_k,
        block_table=pages,
        causal=True,
        softmax_scale=scale,
        return_softmax_lse=True,
        fa_version=3,
    )
    _assert_paged_varlen_matches_ref(
        q, k, v, got, lse, cu_seqlens_q_list, seqused_k_list, pages, True, scale
    )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize(
    "batch_size, query_len, kv_len, num_heads, head_dim",
    [
        (1, 512, 512, (32, 8), 128),
        (4, 512, 2048, (32, 8), 128),
        (1, 1036, 1036, (4, 1), 256),
    ],
)
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_persistent_fast_softmax_scale(
    batch_size: int,
    query_len: int,
    kv_len: int,
    num_heads: Tuple[int, int],
    head_dim: int,
) -> None:
    """Persistent fast-path cache must distinguish alternating softmax_scale values."""
    utils.init_seed(20261217)
    block_size = 16
    cu_q_list = [i * query_len for i in range(batch_size + 1)]
    seq_k_list = [kv_len] * batch_size
    q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=batch_size * query_len,
        cu_seqlens_q_list=cu_q_list,
        seqused_k_list=seq_k_list,
        max_seqlen_k=kv_len,
        num_heads=num_heads,
        head_size=head_dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    for scale in (head_dim**-0.5, 2.0, 0.05):
        got, lse = flaggems_vllm.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            seqused_k=seq_k,
            block_table=pages,
            causal=True,
            softmax_scale=scale,
            return_softmax_lse=True,
            fa_version=3,
        )
        _assert_paged_varlen_matches_ref(
            q, k, v, got, lse, cu_q_list, seq_k_list, pages, True, scale
        )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_persistent_fast_page_table_stride() -> None:
    """Persistent fast-path cache must distinguish block_table.stride(0) and max_seqlen_k."""
    utils.init_seed(20261218)
    dim, block_size, num_heads = 128, 16, (32, 8)
    scale = dim**-0.5

    cu1 = [0, 512]
    sk1 = [512]
    q1, k1, v1, cu_q1, seq_k1, bt1 = _make_paged_varlen_inputs(
        total_q=512,
        cu_seqlens_q_list=cu1,
        seqused_k_list=sk1,
        max_seqlen_k=512,
        num_heads=num_heads,
        head_size=dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    got1, lse1 = flaggems_vllm.flash_attn_varlen_func(
        q=q1,
        k=k1,
        v=v1,
        cu_seqlens_q=cu_q1,
        max_seqlen_q=512,
        max_seqlen_k=512,
        seqused_k=seq_k1,
        block_table=bt1,
        causal=False,
        softmax_scale=scale,
        return_softmax_lse=True,
        fa_version=3,
    )
    _assert_paged_varlen_matches_ref(
        q1, k1, v1, got1, lse1, cu1, sk1, bt1, False, scale
    )

    cu4 = [i * 512 for i in range(5)]
    sk4 = [2048] * 4
    q4, k4, v4, cu_q4, seq_k4, bt4 = _make_paged_varlen_inputs(
        total_q=2048,
        cu_seqlens_q_list=cu4,
        seqused_k_list=sk4,
        max_seqlen_k=2048,
        num_heads=num_heads,
        head_size=dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    for bt in (bt4, torch.nn.functional.pad(bt4, (0, 64), value=0)):
        got4, lse4 = flaggems_vllm.flash_attn_varlen_func(
            q=q4,
            k=k4,
            v=v4,
            cu_seqlens_q=cu_q4,
            max_seqlen_q=512,
            max_seqlen_k=2048,
            seqused_k=seq_k4,
            block_table=bt,
            causal=False,
            softmax_scale=scale,
            return_softmax_lse=True,
            fa_version=3,
        )
        _assert_paged_varlen_matches_ref(
            q4, k4, v4, got4, lse4, cu4, sk4, bt, False, scale
        )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("num_heads", [(24, 3), (12, 3)])
@pytest.mark.parametrize("causal", [True, False])
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_staged_kv_non_pow2_kv_heads(
    batch_size: int,
    num_heads: Tuple[int, int],
    causal: bool,
) -> None:
    """staged_kv packing must handle non-power-of-2 num_heads_k without OOB."""
    utils.init_seed(20261219)
    query_len, kv_len, dim, block_size = 1024, 1024, 128, 16
    cu_q_list = [i * query_len for i in range(batch_size + 1)]
    seq_k_list = [kv_len] * batch_size
    q, k, v, cu_q, seq_k, pages = _make_paged_varlen_inputs(
        total_q=batch_size * query_len,
        cu_seqlens_q_list=cu_q_list,
        seqused_k_list=seq_k_list,
        max_seqlen_k=kv_len,
        num_heads=num_heads,
        head_size=dim,
        block_size=block_size,
        dtype=torch.bfloat16,
    )
    scale = dim**-0.5
    got, lse = flaggems_vllm.flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        seqused_k=seq_k,
        block_table=pages,
        causal=causal,
        softmax_scale=scale,
        return_softmax_lse=True,
        fa_version=3,
    )
    _assert_paged_varlen_matches_ref(
        q, k, v, got, lse, cu_q_list, seq_k_list, pages, causal, scale
    )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_split_kv_decode_variants(
    batch_size: int,
    dtype: torch.dtype,
) -> None:
    """num_splits=0 split-KV decode works for D=256 paged and D=128 dense GQA."""
    utils.init_seed(20261220)
    # Part A: D=256 paged decode with max_k=1024, B<=2.
    dim_p, block_size_p, kv_len_p = 256, 32, 1024
    cu_q_list = list(range(batch_size + 1))
    seq_k_list = [kv_len_p] * batch_size
    q_p, k_p, v_p, cu_q_p, seq_k_p, pages_p = _make_paged_varlen_inputs(
        total_q=batch_size,
        cu_seqlens_q_list=cu_q_list,
        seqused_k_list=seq_k_list,
        max_seqlen_k=kv_len_p,
        num_heads=(16, 2),
        head_size=dim_p,
        block_size=block_size_p,
        dtype=dtype,
    )
    scale_p = dim_p**-0.5
    got_p, lse_p = flaggems_vllm.flash_attn_varlen_func(
        q=q_p,
        k=k_p,
        v=v_p,
        cu_seqlens_q=cu_q_p,
        max_seqlen_q=1,
        max_seqlen_k=kv_len_p,
        seqused_k=seq_k_p,
        block_table=pages_p,
        causal=True,
        softmax_scale=scale_p,
        num_splits=0,
        return_softmax_lse=True,
        fa_version=3,
    )
    _assert_paged_varlen_matches_ref(
        q_p, k_p, v_p, got_p, lse_p, cu_q_list, seq_k_list, pages_p, True, scale_p
    )

    # Part B: D=128 dense GQA decode with max_k=2048.
    dim_d, kv_len_d, num_heads_d, num_kv_heads_d = 128, 2048, 32, 8
    q_d = torch.randn(batch_size, num_heads_d, dim_d, device=device, dtype=dtype)
    k_d = torch.randn(
        batch_size * kv_len_d, num_kv_heads_d, dim_d, device=device, dtype=dtype
    )
    v_d = torch.randn_like(k_d)
    cu_q_d = torch.arange(batch_size + 1, device=device, dtype=torch.int32)
    cu_k_d = torch.arange(batch_size + 1, device=device, dtype=torch.int32) * kv_len_d
    scale_d = dim_d**-0.5
    got_d, lse_d = flaggems_vllm.flash_attn_varlen_func(
        q=q_d,
        k=k_d,
        v=v_d,
        cu_seqlens_q=cu_q_d,
        cu_seqlens_k=cu_k_d,
        max_seqlen_q=1,
        max_seqlen_k=kv_len_d,
        causal=True,
        softmax_scale=scale_d,
        num_splits=0,
        return_softmax_lse=True,
        fa_version=3,
    )
    gqa_ratio = num_heads_d // num_kv_heads_d
    for b in range(batch_size):
        k_b = (
            k_d[b * kv_len_d : (b + 1) * kv_len_d]
            .float()
            .repeat_interleave(gqa_ratio, dim=1)
        )
        v_b = (
            v_d[b * kv_len_d : (b + 1) * kv_len_d]
            .float()
            .repeat_interleave(gqa_ratio, dim=1)
        )
        scores = torch.einsum("qhd,khd->hqk", q_d[b : b + 1].float(), k_b) * scale_d
        ref_lse = torch.logsumexp(scores, dim=-1)
        ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_b)
        utils.gems_assert_close(
            got_d[b : b + 1].float(), ref, dtype=torch.float32, atol=2e-2, rtol=1e-2
        )
        utils.gems_assert_close(
            lse_d[:, b : b + 1], ref_lse, dtype=torch.float32, atol=1e-3, rtol=1e-3
        )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(not IS_HOPPER, reason="FA3 requires Hopper")
@torch.inference_mode()
def test_flash_attn_varlen_func_fa3_explicit_splits_non_tma_and_empty_total_q() -> None:
    """Explicit num_splits>1 with non-TMA Q/Out and total_q==0 with max_seqlen_q>1."""
    utils.init_seed(20261221)
    # Part A: non-TMA-aligned Q and Out with explicit num_splits=8, D=256.
    dim, kv_len, block_size = 256, 16384, 16
    q_nc = torch.randn(16, 16, 260, device=device, dtype=torch.bfloat16)[..., :dim]
    out_nc = torch.empty(16, 16, 260, device=device, dtype=torch.bfloat16)[..., :dim]
    num_blocks = kv_len // block_size
    k_p = torch.randn(num_blocks, block_size, 4, dim, device=device, dtype=torch.bfloat16)
    v_p = torch.randn_like(k_p)
    cu_q = torch.tensor([0, 16], device=device, dtype=torch.int32)
    seq_k = torch.tensor([kv_len], device=device, dtype=torch.int32)
    pages = torch.randperm(num_blocks, device=device, dtype=torch.int32).view(1, -1)
    scale = dim**-0.5
    got, lse = flaggems_vllm.flash_attn_varlen_func(
        q=q_nc,
        k=k_p,
        v=v_p,
        cu_seqlens_q=cu_q,
        max_seqlen_q=16,
        max_seqlen_k=kv_len,
        seqused_k=seq_k,
        block_table=pages,
        causal=True,
        softmax_scale=scale,
        num_splits=8,
        out=out_nc,
        return_softmax_lse=True,
        fa_version=3,
    )
    assert got.data_ptr() == out_nc.data_ptr()
    _assert_paged_varlen_matches_ref(
        q_nc, k_p, v_p, got, lse, [0, 16], [kv_len], pages, True, scale
    )

    # Part B: total_q == 0 with max_seqlen_q > 1 must not crash TensorDescriptor.
    q0 = torch.empty((0, 32, 128), device=device, dtype=torch.bfloat16)
    k0 = torch.randn(128, 16, 8, 128, device=device, dtype=torch.bfloat16)
    v0 = torch.randn_like(k0)
    cu0 = torch.tensor([0, 0, 0], device=device, dtype=torch.int32)
    sk0 = torch.tensor([1024, 1024], device=device, dtype=torch.int32)
    bt0 = torch.arange(128, device=device, dtype=torch.int32).view(2, 64)
    out0 = flaggems_vllm.flash_attn_varlen_func(
        q=q0,
        k=k0,
        v=v0,
        cu_seqlens_q=cu0,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
        seqused_k=sk0,
        block_table=bt0,
        causal=True,
        fa_version=3,
    )
    assert out0.shape == (0, 32, 128)
    out0_lse, lse0 = flaggems_vllm.flash_attn_varlen_func(
        q=q0,
        k=k0,
        v=v0,
        cu_seqlens_q=cu0,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
        seqused_k=sk0,
        block_table=bt0,
        causal=True,
        return_softmax_lse=True,
        fa_version=3,
    )
    assert out0_lse.shape == (0, 32, 128)
    assert lse0.shape == (32, 0)
