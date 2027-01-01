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
from flaggems_vllm.runtime import torch_device_fn

from . import accuracy_utils as utils

device = flaggems_vllm.device

BLOCK_SIZE_N = 64
FIXED_OVERHEAD = 5
METADATA_COLS = 8


def _ceil_div(a, b):
    return (a + b - 1) // b


def _sm_count():
    try:
        props = torch_device_fn.get_device_properties(torch.device(device))
        count = getattr(props, "multi_processor_count", None)
        if count is None:
            count = getattr(props, "multiProcessorCount", 1)
        return max(int(count), 1)
    except Exception:
        return 1


def _reference_mla_metadata(
    cache_seqlens,
    num_heads_per_head_k,
    num_heads_k,
    sm_count,
    num_heads_q=None,
    is_fp8_kvcache=False,
    topk=None,
):
    batch = len(cache_seqlens)
    if topk is not None:
        if not is_fp8_kvcache or num_heads_q is None:
            raise NotImplementedError
        s_q = num_heads_per_head_k * num_heads_k // num_heads_q
        blocks = _ceil_div(num_heads_q // num_heads_k, 2 * 64) * s_q
        num_sm_parts = max((sm_count // 2) // num_heads_k // max(blocks, 1), 1)
    else:
        if is_fp8_kvcache:
            raise NotImplementedError
        num_sm_parts = max(
            sm_count // num_heads_k // _ceil_div(num_heads_per_head_k, 64), 1
        )

    meta = [[0] * METADATA_COLS for _ in range(num_sm_parts)]
    num_splits = [0] * (batch + 1)

    def seq_of(i):
        return topk if topk is not None else int(cache_seqlens[i])

    def num_blocks_of(i):
        last_token = max(seq_of(i) - 1, 0)
        return last_token // BLOCK_SIZE_N + 1

    total = 0
    for i in range(batch):
        total += num_blocks_of(i) + FIXED_OVERHEAD
    payload = (total + num_sm_parts - 1) // num_sm_parts + FIXED_OVERHEAD

    now_idx = 0
    now_block = 0
    now_split = 0
    cum_splits = 0
    for part in range(num_sm_parts):
        meta[part][0] = now_idx
        meta[part][1] = now_block
        meta[part][4] = now_split
        remain = payload
        while now_idx < batch:
            num_blocks = num_blocks_of(now_idx)
            now_remain = num_blocks - now_block
            if remain >= now_remain + FIXED_OVERHEAD:
                cum_splits += now_split + 1
                num_splits[now_idx + 1] = cum_splits
                remain -= now_remain + FIXED_OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
            else:
                if remain - FIXED_OVERHEAD > 0:
                    now_block += remain - FIXED_OVERHEAD
                    now_split += 1
                    remain = 0
                break
        if now_block > 0:
            meta[part][2] = now_idx
            meta[part][3] = now_block
        else:
            meta[part][2] = now_idx - 1
            if now_idx >= 1:
                prev_seq = seq_of(now_idx - 1)
                meta[part][3] = 0 if prev_seq == 0 else num_blocks_of(now_idx - 1)
            else:
                meta[part][3] = 0

    return (
        torch.tensor(meta, dtype=torch.int32),
        torch.tensor(num_splits, dtype=torch.int32),
    )


@pytest.mark.get_mla_metadata
@pytest.mark.parametrize(
    "seq_lens, num_heads_per_head_k, num_heads_k",
    [
        ([1], 128, 1),
        ([64], 128, 1),
        ([65], 128, 1),
        ([4096], 128, 1),
        ([1, 63, 64, 65, 128], 128, 1),
        ([4096, 1, 512, 2048, 33], 128, 1),
        ([0, 1, 64, 65, 1000], 128, 1),
        ([1, 7, 64], 64, 1),
        ([100, 200, 300, 400], 256, 2),
        (list(range(1, 33)), 128, 1),
    ],
)
def test_get_mla_metadata(seq_lens, num_heads_per_head_k, num_heads_k):
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    metadata, num_splits = flaggems_vllm.get_mla_metadata(
        cache_seqlens, num_heads_per_head_k, num_heads_k
    )
    ref_metadata, ref_num_splits = _reference_mla_metadata(
        seq_lens, num_heads_per_head_k, num_heads_k, _sm_count()
    )

    assert metadata.device == cache_seqlens.device
    assert num_splits.device == cache_seqlens.device
    assert metadata.dtype == torch.int32
    assert num_splits.dtype == torch.int32
    assert metadata.shape[1] == METADATA_COLS
    assert num_splits.shape == (len(seq_lens) + 1,)
    utils.gems_assert_equal(metadata.cpu(), ref_metadata)
    utils.gems_assert_equal(num_splits.cpu(), ref_num_splits)
    assert int(num_splits[0]) == 0
    splits_list = num_splits.cpu().tolist()
    assert all(a <= b for a, b in zip(splits_list, splits_list[1:]))


@pytest.mark.get_mla_metadata
def test_get_mla_metadata_multi_split():
    # Long sequences are split across SM partitions; num_splits is cumulative.
    seq_lens = [4096, 4096, 1, 8192, 33]
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    metadata, num_splits = flaggems_vllm.get_mla_metadata(cache_seqlens, 128, 1)
    ref_metadata, ref_num_splits = _reference_mla_metadata(
        seq_lens, 128, 1, _sm_count()
    )
    utils.gems_assert_equal(metadata.cpu(), ref_metadata)
    utils.gems_assert_equal(num_splits.cpu(), ref_num_splits)
    per_request_splits = num_splits[1:] - num_splits[:-1]
    assert (per_request_splits >= 1).all()
    assert int(num_splits[-1]) == sum(
        int(end_idx - begin_idx + 1)
        for begin_idx, end_idx in metadata[:, [0, 2]].tolist()
        if begin_idx < len(seq_lens)
    )


@pytest.mark.get_mla_metadata
def test_get_mla_metadata_sparse_topk():
    seq_lens = [64, 1024, 4096]
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    metadata, num_splits = flaggems_vllm.get_mla_metadata(
        cache_seqlens,
        128,
        1,
        num_heads_q=128,
        is_fp8_kvcache=True,
        topk=2048,
    )
    ref_metadata, ref_num_splits = _reference_mla_metadata(
        seq_lens,
        128,
        1,
        _sm_count(),
        num_heads_q=128,
        is_fp8_kvcache=True,
        topk=2048,
    )
    utils.gems_assert_equal(metadata.cpu(), ref_metadata)
    utils.gems_assert_equal(num_splits.cpu(), ref_num_splits)


@pytest.mark.get_mla_metadata
def test_get_mla_metadata_keyword_alias():
    cache_seqlens = torch.tensor([1, 64, 65], dtype=torch.int32, device=device)
    meta_a, splits_a = flaggems_vllm.get_mla_metadata(cache_seqlens, 128, 1)
    meta_b, splits_b = flaggems_vllm.get_mla_metadata(
        cache_seqlens, num_q_tokens_per_head_k=128, num_heads_k=1
    )
    if flaggems_vllm.vendor_name == "enflame":
        # gems_assert_equal requires cpu refs under --ref cpu; compare cpu copies
        meta_a, splits_a = meta_a.cpu(), splits_a.cpu()
        meta_b, splits_b = meta_b.cpu(), splits_b.cpu()
    utils.gems_assert_equal(meta_a, meta_b)
    utils.gems_assert_equal(splits_a, splits_b)


@pytest.mark.get_mla_metadata
def test_get_mla_metadata_validation():
    cache_seqlens = torch.tensor([16, 64], dtype=torch.int32, device=device)
    with pytest.raises(ValueError):
        flaggems_vllm.get_mla_metadata(cache_seqlens.to(torch.int64), 128, 1)
    with pytest.raises(ValueError):
        flaggems_vllm.get_mla_metadata(cache_seqlens.view(1, 2), 128, 1)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.get_mla_metadata(cache_seqlens, 128, 1, is_fp8_kvcache=True)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.get_mla_metadata(
            cache_seqlens, 128, 1, num_heads_q=128, topk=2048
        )
