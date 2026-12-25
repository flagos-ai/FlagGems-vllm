# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm

pytestmark = pytest.mark.skipif(
    (flaggems_vllm.vendor_name != "metax" and flaggems_vllm.vendor_name != "enflame")
    or not torch.cuda.is_available(),
    reason="MetaX C550 required",
)


def _inputs(width, shared_table):
    device = flaggems_vllm.device
    if (
        flaggems_vllm.vendor_name != "enflame"
        and "c550" not in torch.cuda.get_device_name(device).lower()
    ):
        pytest.skip("MetaX C550 required")
    rng = torch.Generator(device).manual_seed(663)
    q = torch.randn((4, 2, 32, 128), dtype=torch.bfloat16, device=device, generator=rng)
    kv = torch.randn((5, 64, 1, 128), dtype=q.dtype, device=device, generator=rng)
    weights = torch.randn((8, 32), dtype=torch.float32, device=device, generator=rng)
    pages = (width + 63) // 64
    table = torch.randint(
        0,
        kv.shape[0],
        (1 if shared_table else 4, pages),
        dtype=torch.int32,
        device=device,
        generator=rng,
    )
    if shared_table:
        table[0, pages // 2] = -1
        table[0, -1] = kv.shape[0]
        table = table.expand(4, -1)
    start = torch.tensor(
        [[-8, 63], [width // 2 - 17, width - 114], [0, 66], [70, width + 12]],
        dtype=torch.int32,
        device=device,
    )
    end = torch.tensor(
        [[65, 127], [width // 2 + 19, width + 42], [-1, 66], [36, width]],
        dtype=torch.int32,
        device=device,
    )
    return q, kv, weights, start, end, table


def _torch_reference(q, kv, weights, start, end, table, width):
    batch_size, queries = q.shape[:2]
    q = q.cpu().float().reshape(-1, 32, 128)
    kv, weights = kv.cpu().float(), weights.cpu()
    start, end = start.cpu().flatten(), end.cpu().flatten()
    table = table.cpu()
    result = torch.full((batch_size * queries, width), -torch.inf, dtype=torch.float32)
    for row in range(result.shape[0]):
        left, right = max(0, int(start[row])), min(width, int(end[row]))
        if left >= right:
            continue
        positions = torch.arange(left, right)
        pages = table[row // queries, positions // 64].long()
        valid = (pages >= 0) & (pages < kv.shape[0])
        positions, pages = positions[valid], pages[valid]
        keys = kv[pages, positions % 64, 0, :]
        result[row, positions] = ((keys @ q[row].T).relu() * weights[row]).sum(dim=1)
    return result


@pytest.mark.bf16_paged_mqa_prefill_logits
@pytest.mark.parametrize("width,shared_table", [(191, False), (8197, True)])
def test_bf16_paged_mqa_prefill_logits(width, shared_table):
    args = _inputs(width, shared_table)
    op = flaggems_vllm.bf16_paged_mqa_prefill_logits
    result = op(*args, width)
    assert result.dtype == torch.float32 and result.is_contiguous()
    torch.testing.assert_close(
        result.cpu(), _torch_reference(*args, width), atol=4e-4, rtol=1e-5
    )
    if shared_table:
        q, _, weights, start, end, table = args
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = op(*args, width)
        q.neg_()
        weights.neg_()
        start[0, 0] = width // 2
        end[0, 0] = width // 2 + 86
        end[2, 0] = 129
        table[0].copy_(table[0].roll(2))
        graph.replay()
        torch.testing.assert_close(
            result.cpu(), _torch_reference(*args, width), atol=4e-4, rtol=1e-5
        )


@pytest.mark.bf16_paged_mqa_prefill_logits
def test_bf16_paged_mqa_prefill_logits_empty_and_invalid():
    q, kv, weights, start, end, table = _inputs(191, False)
    op = flaggems_vllm.bf16_paged_mqa_prefill_logits
    assert op(q, kv, weights, start, end, table[:, :0], 0).shape == (8, 0)
    assert op(q[:0], kv, weights[:0], start[:0], end[:0], table[:0], 191).shape == (
        0,
        191,
    )
    with pytest.raises(ValueError, match="context bound"):
        op(q, kv, weights, start, end, table, 193)
    with pytest.raises(ValueError, match="dtype"):
        op(q, kv, weights, start.long(), end, table, 191)
    with pytest.raises(ValueError, match="layout"):
        op(q, kv, weights, start, end, table[:, ::2], 128)
