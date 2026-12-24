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
from typing import List, Optional, Tuple

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils
from . import conftest as cfg

device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name
PAGED_BLOCK_SIZE = 64 if vendor_name == "hygon" else 32
SMALL_PAGED_NUM_BLOCKS = 2048 * 32 // PAGED_BLOCK_SIZE
LARGE_PAGED_NUM_BLOCKS = 32768 * 32 // PAGED_BLOCK_SIZE
OPTIMIZE_INIT_CASES = [False] if vendor_name == "hygon" else [False, True]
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
@pytest.mark.parametrize("seq_lens", [[(1, 1328), (5, 18), (129, 463)]])
@pytest.mark.parametrize(
    "num_heads", [(8, 2)] if cfg.QUICK_MODE else [(4, 4), (8, 2), (16, 2)]
)
@pytest.mark.parametrize("head_size", [128, 256] if cfg.QUICK_MODE else [128, 192, 256])
@pytest.mark.parametrize("block_size", [PAGED_BLOCK_SIZE])
@pytest.mark.parametrize("sliding_window", [None])
@pytest.mark.parametrize(
    "dtype", [torch.float16] if cfg.QUICK_MODE else [torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize("alibi", [False] if cfg.QUICK_MODE else [False, True])
@pytest.mark.parametrize("soft_cap", [None] if cfg.QUICK_MODE else [None, 10.0, 50.0])
@pytest.mark.parametrize(
    "num_blocks",
    (
        [SMALL_PAGED_NUM_BLOCKS]
        if cfg.QUICK_MODE
        else [LARGE_PAGED_NUM_BLOCKS, SMALL_PAGED_NUM_BLOCKS]
    ),
)
# Hopper runs FA3 for optimize_init=False and the FA2 flash_attn_varlen_opt_func
# for optimize_init=True, so both implementations stay covered.
@pytest.mark.parametrize("optimize_init", OPTIMIZE_INIT_CASES)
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
@pytest.mark.parametrize(
    "dtype", [torch.float16] if cfg.QUICK_MODE else [torch.float16, torch.bfloat16]
)
# flash_attn_varlen_opt_func only supports fa_version=2.
@pytest.mark.parametrize(
    "optimize_init, fa_version",
    [(optimize_init, 2) for optimize_init in OPTIMIZE_INIT_CASES]
    + ([(False, 3)] if IS_HOPPER else []),
)
@pytest.mark.parametrize(
    "layout", ["padded"] if cfg.QUICK_MODE else ["interleaved", "padded"]
)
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
        block_size = PAGED_BLOCK_SIZE
        num_blocks = SMALL_PAGED_NUM_BLOCKS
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
@pytest.mark.flash_attn_varlen_func
@pytest.mark.parametrize("seq_lens", [[(1, 1328), (1, 18), (1, 463)]])
@pytest.mark.parametrize("num_heads", [(8, 2)])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("block_size", [PAGED_BLOCK_SIZE])
@pytest.mark.parametrize("sliding_window", [None])
@pytest.mark.parametrize(
    "dtype", [torch.float16] if cfg.QUICK_MODE else [torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize("soft_cap", [None] if cfg.QUICK_MODE else [None, 10.0])
@pytest.mark.parametrize("num_blocks", [SMALL_PAGED_NUM_BLOCKS])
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
@pytest.mark.skipif(vendor_name != "ascend", reason="Ascend paged attention")
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("softcap", [0.0, 1.5])
@torch.inference_mode()
def test_ascend_paged_alibi_softcap(causal, softcap):
    # Different slopes per query head and per batch catch GQA indexing errors.
    utils.init_seed(1234567890)
    slopes = torch.tensor([[0.0, 0.1], [0.2, 0.3]], device=device)
    q = torch.randn(6, 2, 256, dtype=torch.float16, device=device)
    k = torch.randn(4, 16, 1, 256, dtype=q.dtype, device=device)
    v = torch.randn_like(k)
    pages = torch.tensor([[2, 0], [3, 1]], device=device, dtype=torch.int32)
    out, lse = flaggems_vllm.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=torch.tensor([0, 3, 6], device=device, dtype=torch.int32),
        seqused_k=torch.tensor([19, 19], device=device, dtype=torch.int32),
        max_seqlen_q=3,
        max_seqlen_k=19,
        block_table=pages,
        softcap=softcap,
        alibi_slopes=slopes,
        causal=causal,
        return_softmax_lse=True,
    )
    keys, values = [
        t.cpu()[pages.cpu().long()].reshape(2, 32, 256)[:, :19].float() for t in (k, v)
    ]
    scores = torch.einsum("bqhd,bkd->bhqk", q.cpu().float().view(2, 3, 2, 256), keys)
    scores *= q.shape[-1] ** -0.5
    if softcap:
        scores = softcap * torch.tanh(scores / softcap)
    if causal:
        # FA2 starts the causal bias at zero, which matters for the returned LSE.
        scores += slopes.cpu()[:, :, None, None] * torch.arange(19)
        scores.masked_fill_(torch.ones(3, 19, dtype=torch.bool).triu(17), -torch.inf)
    else:
        scores += attn_bias_from_alibi_slopes(slopes.cpu(), 3, 19, causal=False)
    ref = torch.einsum("bhqk,bkd->bqhd", scores.softmax(-1), values)
    ref_lse = scores.logsumexp(-1).transpose(0, 1).reshape(2, 6)
    torch.testing.assert_close(
        out.cpu().float(), ref.flatten(0, 1), atol=2e-2, rtol=1e-2
    )
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=1e-4, rtol=1e-4)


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
def test_paged_kv_pipeline_options_are_not_inherited_across_backends():
    """A PPU must not pick up a pipeline option that was tuned on H20.

    _thead overrides only ``mha_block_128``; every other tile falls through to
    the NVIDIA entry, whose option would then override the PPU rule.
    """
    from flaggems_vllm.runtime.backend._nvidia import (
        heuristics_config_utils as nvidia_heuristics,
    )
    from flaggems_vllm.runtime.backend._thead import (
        heuristics_config_utils as thead_heuristics,
    )

    inherited = {
        name: entry
        for name, entry in nvidia_heuristics.HEURISTICS_CONFIGS.items()
        if name.startswith("mha_block_")
        and name not in thead_heuristics.HEURISTICS_CONFIGS
    }
    assert inherited, "the _thead heuristic overrides moved; update this test"
    for name in sorted(inherited):
        tuned_on_h20 = [
            field for field in inherited[name] if field.startswith("pipeline_")
        ]
        assert not tuned_on_h20, (
            f"{name} carries {tuned_on_h20} tuned on H20 and is not overridden in "
            "runtime/backend/_thead/heuristics_config_utils.py, so a PPU inherits "
            "those values; add a _thead entry for this tile"
        )


@pytest.mark.flash_attn_varlen_func
def test_paged_kv_pipeline_thead_prefill_head_dim_rule(monkeypatch):
    """A PPU prefill tile up to head_dim 128 reads its page ids synchronously."""
    from flaggems_vllm.ops import flash_api

    monkeypatch.setattr(flash_api, "pipeline_options", lambda **options: dict(options))
    assert flash_api._paged_kv_pipeline_thead(3, 128, 128, 1, 64) == {
        "pipeline_index_prefetch": False
    }
    assert flash_api._paged_kv_pipeline_thead(3, 128, 256, 1, 64) == {}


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
        torch.testing.assert_close(got[rows].float(), ref, atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(lse[:, rows], ref_lse, atol=1e-3, rtol=1e-3)


@pytest.mark.flash_attn_varlen_func
def test_paged_kv_num_stages_hygon_cap():
    """Legacy arguments retain three stages; wide paged K/V tiles use at most two."""
    from flaggems_vllm.ops.flash_api import (  # noqa: flaggems_vllm_dispatch
        paged_kv_num_stages,
    )
    from flaggems_vllm.runtime.backend._hygon.heuristics_config_utils import (  # noqa: flaggems_vllm_dispatch
        HEURISTICS_CONFIGS as HYGON_HEURISTICS,
    )

    for name, block_m, num_ctas, kv_iters in [
        ("mha_block_16", 16, 16, 64),
        ("mha_block_32", 32, 16, 64),
        ("mha_block_64", 64, 32, 32),
        ("mha_block_128", 128, 64, 64),
    ]:
        cfg = HYGON_HEURISTICS[name]
        base_stages = cfg["num_stages"]({})
        assert base_stages == 3
        assert cfg["BLOCK_N"]({}) == (32 if block_m == 128 else 64)
        assert cfg["paged_kv_max_stages"]({}) == 3
        assert cfg["num_stages"](()) == 3
        for args in (
            {"BLOCK_K": 256, "is_paged": True},
            {"head_size": 256},
            {"d": 256},
        ):
            assert cfg["BLOCK_N"](args) == 32
            assert cfg["num_stages"](args) == 2
            assert cfg["paged_kv_max_stages"](args) == 2
        # Non-paged wide heads (e.g. D=192/256 with num_stages=1) keep original BLOCK_N.
        non_paged_wide = {"head_size": 192, "BLOCK_K": 256, "is_paged": False}
        assert cfg["BLOCK_N"](non_paged_wide) == (32 if block_m == 128 else 64)
        assert (
            paged_kv_num_stages(base_stages, block_m, 128, num_ctas, 80, kv_iters) == 5
        )
        assert (
            paged_kv_num_stages(
                base_stages,
                block_m,
                128,
                num_ctas,
                80,
                kv_iters,
                max_stages=cfg["paged_kv_max_stages"]({}),
            )
            == 3
        )
    assert HYGON_HEURISTICS["mha_block_128"]["pipeline_merge_loads"]({}) == "off"


@pytest.mark.flash_attn_varlen_func
def test_fwd_params_args_and_heuristic_short_circuit(monkeypatch):
    """fwd_params.args() stays intact for mha_fwd/mha_varlan_fwd callers."""
    from unittest.mock import Mock

    from flaggems_vllm.ops import flash_api  # noqa: flaggems_vllm_dispatch

    values = tuple(range(len(flash_api.fwd_params.__slots__)))
    params = flash_api.fwd_params(*values)
    assert params.args() == values

    probe = Mock(side_effect=AssertionError("pipeline_options should not be called"))
    monkeypatch.setattr(flash_api, "pipeline_options", probe)
    assert flash_api.heuristic_pipeline_options({"BLOCK_M": lambda a: 16}, {}) == {}


@pytest.mark.flash_attn_varlen_func
@pytest.mark.parametrize(
    "limit,block_k,block_n,elem_bytes,async_copy,expected_n,expected_stages",
    [
        (65536, 128, 64, 2, False, 64, 3),
        (65536, 256, 64, 2, False, 32, 2),
        (65536, 128, 64, 2, True, 64, 1),
        (65536, 256, 32, 2, True, 32, 1),
        (65536, 256, 16, 2, True, 16, 2),
        (65536, 512, 64, 2, False, 32, 1),
        (65536, 128, 64, 4, False, 64, 1),
        (32768, 128, 64, 2, False, 64, 1),
        (None, 256, 64, 2, False, 32, 2),
        (None, 128, 64, 2, True, 64, 1),
        (232448, 256, 64, 2, True, 64, 5),
    ],
)
def test_guard_paged_kv_lds_config(
    monkeypatch,
    limit,
    block_k,
    block_n,
    elem_bytes,
    async_copy,
    expected_n,
    expected_stages,
):
    from flaggems_vllm.ops import flash_api  # noqa: flaggems_vllm_dispatch

    monkeypatch.setattr(flash_api, "device_max_shared_memory_bytes", lambda dev: limit)
    monkeypatch.setattr(flash_api, "hip_use_async_copy_enabled", lambda: async_copy)
    params = {"BLOCK_K": block_k, "BLOCK_N": block_n, "num_stages": 5}
    result = flash_api.guard_paged_kv_lds_config(params, elem_bytes, "cuda")
    assert result is params
    assert result == {
        "BLOCK_K": block_k,
        "BLOCK_N": expected_n,
        "num_stages": expected_stages,
    }


@pytest.mark.flash_attn_varlen_func
@pytest.mark.parametrize(
    "limit,head_size,is_paged,async_copy,expected_n,expected_stages",
    [
        (65536, 128, True, False, 64, 3),
        (65536, 128, True, True, 64, 1),
        (65536, 256, True, False, 32, 2),
        (65536, 256, True, True, 32, 1),
        (65536, 192, False, False, 64, 1),
        (None, 128, True, False, 64, 3),
        (None, 256, True, False, 32, 2),
        (232448, 192, True, False, 32, 2),
    ],
)
def test_resolve_varlen_fwd_hygon_config(
    monkeypatch, limit, head_size, is_paged, async_copy, expected_n, expected_stages
):
    from flaggems_vllm.ops import flash_api  # noqa: flaggems_vllm_dispatch
    from flaggems_vllm.runtime.backend._hygon.heuristics_config_utils import (  # noqa: flaggems_vllm_dispatch
        HEURISTICS_CONFIGS,
    )

    monkeypatch.setattr(flash_api, "device_max_shared_memory_bytes", lambda dev: limit)
    monkeypatch.setattr(flash_api, "hip_use_async_copy_enabled", lambda: async_copy)
    monkeypatch.setattr(flash_api, "pipeline_tuning_applies", lambda *a, **kw: False)
    cfg = HEURISTICS_CONFIGS["mha_block_16"]
    params = flash_api.resolve_varlen_fwd_config(
        cfg, head_size, 1, 4096, 1, 16, 80, is_paged, 2, "cuda"
    )
    assert params == {
        "BLOCK_M": 16,
        "BLOCK_N": expected_n,
        "BLOCK_K": 128 if head_size == 128 else 256,
        "num_warps": 4,
        "num_stages": expected_stages,
    }


@pytest.mark.flash_attn_varlen_func
def test_resolve_varlen_fwd_heuristic_args(monkeypatch):
    from flaggems_vllm.ops import flash_api  # noqa: flaggems_vllm_dispatch

    def tile_width(args):
        assert args == {"head_size": 96, "BLOCK_K": 128, "is_paged": True}
        return args["BLOCK_K"]

    cfg = {
        "BLOCK_M": lambda args: 16,
        "BLOCK_N": lambda args: args["BLOCK_K"] // 2,
        "BLOCK_K": tile_width,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 3,
        "paged_kv_max_stages": lambda args: 4 if args["is_paged"] else 1,
        "pipeline_merge_loads": lambda args: (
            "all" if args["head_size"] == 96 else "off"
        ),
    }
    monkeypatch.setattr(flash_api, "device_max_shared_memory_bytes", lambda dev: 232448)
    monkeypatch.setattr(flash_api, "pipeline_tuning_applies", lambda *a, **kw: True)
    monkeypatch.setattr(flash_api, "pipeline_options", lambda **options: options)
    params = flash_api.resolve_varlen_fwd_config(
        cfg, 96, 1, 4096, 1, 16, 80, True, 2, "cuda"
    )
    assert params["BLOCK_K"] == 128
    assert params["BLOCK_N"] == 64
    assert params["num_stages"] == 4
    assert params["pipeline_merge_loads"] == "all"


@pytest.mark.flash_attn_varlen_func
@pytest.mark.parametrize(
    "limit,enhance,paged,stages",
    [
        (232448, "1", True, 5),
        (232448, "0", True, 3),
        (None, "1", True, 3),
        (232448, "1", False, 1),
    ],
)
def test_resolve_varlen_fwd_pipeline_gate(monkeypatch, limit, enhance, paged, stages):
    from flaggems_vllm.ops import flash_api  # noqa: flaggems_vllm_dispatch
    from flaggems_vllm.runtime.backend._nvidia.heuristics_config_utils import (  # noqa: flaggems_vllm_dispatch
        HEURISTICS_CONFIGS,
    )
    from flaggems_vllm.utils import triton_version_utils as version_utils

    monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", enhance)
    monkeypatch.setattr(flash_api.triton, "knobs", SimpleNamespace(), raising=False)
    monkeypatch.setattr(version_utils, "_is_sm90_nvidia_backend", lambda dev: True)
    monkeypatch.setattr(
        version_utils, "_pipeline_option_names", lambda: {"pipeline_merge_loads"}
    )
    monkeypatch.setattr(
        version_utils, "device_max_shared_memory_bytes", lambda d: limit
    )
    monkeypatch.setattr(flash_api, "device_max_shared_memory_bytes", lambda dev: limit)
    monkeypatch.setattr(flash_api, "hip_use_async_copy_enabled", lambda: False)
    cfg = HEURISTICS_CONFIGS["mha_block_128"]
    params = flash_api.resolve_varlen_fwd_config(
        cfg, 128, 128, 4096, 1, 16, 80, paged, 2, "cuda"
    )
    assert params["num_stages"] == stages
    if enhance == "0":
        assert not any(key.startswith("pipeline_") for key in params)
    else:
        assert params["pipeline_merge_loads"] == "off"
