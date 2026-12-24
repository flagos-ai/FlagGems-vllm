# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm

_METAX = flaggems_vllm.vendor_name == "metax" and torch.cuda.is_available()


def _to_device(tensor):
    return torch.empty(
        tensor.shape, device=flaggems_vllm.device, dtype=tensor.dtype
    ).copy_(tensor)


def _fixture():
    generator = torch.Generator().manual_seed(17)
    cache = torch.randn((6, 64, 128), generator=generator).bfloat16()
    table = torch.tensor(
        [[-1, -1], [4, -1], [0, 0], [999, 4], [2, 2]], dtype=torch.int32
    )
    prefix = torch.tensor([0, 0, 67, 67, 205, 205], dtype=torch.int32)
    return cache, table, prefix


def _reference(cache, table, prefix, start, count, pad_to_block):
    rows = (count + 63) // 64 * 64 if pad_to_block else count
    out = torch.zeros((rows, 128), dtype=cache.dtype)
    ranges = prefix.tolist()
    for request, (begin, end) in enumerate(zip(ranges, ranges[1:])):
        for position in range(max(start, begin), min(start + count, end)):
            page, offset = divmod(position - begin, 64)
            if page < table.shape[1] and 0 <= table[request, page] < cache.shape[0]:
                out[position - start] = cache[table[request, page], offset]
    return out


@pytest.mark.paged_kv_block_gather_packed
@pytest.mark.skipif(
    not _METAX and flaggems_vllm.vendor_name != "enflame",
    reason="requires a MetaX GPU",
)
@pytest.mark.parametrize(
    "start,count,pad_to_block,strided",
    [(0, 205, False, False), (63, 181, True, True), (250, 9, True, False)],
)
def test_paged_kv_block_gather_packed(start, count, pad_to_block, strided):
    cache, table, prefix = _fixture()
    cache_device = _to_device(cache)
    table_device = _to_device(table)
    if strided:
        padded_cache = torch.empty(
            (6, 128, 1, 128), dtype=cache.dtype, device=cache_device.device
        )
        cache_device = padded_cache[:, ::2]
        cache_device.copy_(cache.unsqueeze(2))
        padded_table = torch.empty(
            (10, 2), dtype=table.dtype, device=table_device.device
        )
        table_device = padded_table[::2]
        table_device.copy_(table)

    actual = flaggems_vllm.paged_kv_block_gather_packed(
        cache_device,
        table_device,
        _to_device(prefix),
        count,
        start=start,
        pad_to_block=pad_to_block,
    )
    expected = _reference(cache, table, prefix, start, count, pad_to_block)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.paged_kv_block_gather_packed
@pytest.mark.skipif(
    not _METAX and flaggems_vllm.vendor_name != "enflame",
    reason="requires a MetaX GPU",
)
def test_paged_kv_block_gather_packed_graph_replay():
    cache, table, prefix = _fixture()
    # Include empty requests before, inside and beyond the selected window.
    prefix = torch.tensor([0] * 16 + prefix.tolist() + [205] * 12, dtype=torch.int32)
    updated_prefix = torch.tensor(
        [0] * 16 + [0, 31, 31, 153, 153, 221] + [221] * 12, dtype=torch.int32
    )
    table = torch.cat((table[:1].expand(16, -1), table, table[:1].expand(12, -1)))
    cache_device, table_device, prefix_device = map(_to_device, (cache, table, prefix))
    gather = flaggems_vllm.paged_kv_block_gather_packed

    gather(cache_device, table_device, prefix_device, 121, start=58, pad_to_block=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = gather(
            cache_device, table_device, prefix_device, 121, start=58, pad_to_block=True
        )
    updated_table = table.roll(1, dims=0)
    prefix_device.copy_(updated_prefix)
    table_device.copy_(updated_table)
    graph.replay()
    expected = _reference(cache, updated_table, updated_prefix, 58, 121, True)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.paged_kv_block_gather_packed
@pytest.mark.skipif(
    not _METAX and flaggems_vllm.vendor_name != "enflame",
    reason="requires a MetaX GPU",
)
def test_paged_kv_block_gather_packed_empty_and_validation():
    cache, table, prefix = map(_to_device, _fixture())
    gather = flaggems_vllm.paged_kv_block_gather_packed
    assert gather(cache, table, prefix, 0, pad_to_block=True).shape == (0, 128)
    assert gather(cache, table[:0], prefix[:1], 3).count_nonzero().item() == 0
    assert gather(cache[:0], table, prefix, 3).count_nonzero().item() == 0
    with pytest.raises(ValueError, match="nonnegative int32"):
        gather(cache, table, prefix, -1)
    with pytest.raises(ValueError, match="nonnegative int32"):
        gather(cache, table, prefix, 1, start=2**31 - 1)
    with pytest.raises(ValueError, match="cu_seq_lens"):
        gather(cache, table, prefix[:-1], 1)
    with pytest.raises(ValueError, match="block_table"):
        gather(cache, table.long(), prefix, 1)
    with pytest.raises(ValueError, match="cache"):
        gather(cache.float(), table, prefix, 1)
