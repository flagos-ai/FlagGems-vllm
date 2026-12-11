# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flaggems_vllm import moe_align_block_size_compact, runtime
from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size_no_tle

from . import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    runtime.device.vendor_name != "metax", reason="MetaX compact alignment contract"
)


def oracle(ids, block, num_experts=None):
    n = ids.numel()
    sorted_ids = []
    experts = []
    for e in sorted(set(ids.reshape(-1).tolist())):
        if e < 0 or num_experts is not None and e >= num_experts:
            continue
        matches = torch.nonzero(ids.reshape(-1) == e).flatten().tolist()
        pad = (-len(matches)) % block
        sorted_ids.extend(matches + [n] * pad)
        experts.extend([e] * ((len(matches) + pad) // block))
    return sorted_ids, experts


@pytest.mark.parametrize(
    "m,e",
    [
        (2, 896),
        (3, 896),
        (5, 896),
        (32, 896),
        (57, 896),
        (64, 896),
        (3, 1024),
        (64, 1024),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.moe_align_block_size_compact
def test_prefix_and_graph(m, e, dtype):
    torch.manual_seed(5)
    x = torch.zeros((m, 16), dtype=dtype, device="cuda")
    allocated = moe_align_block_size_compact(x, 16, e)
    out = tuple(
        torch.full((t.numel() + 7,), -77, device="cuda", dtype=torch.int32)
        for t in allocated
    )
    for _ in range(2):
        moe_align_block_size_compact(x, 16, e, out=out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        moe_align_block_size_compact(x, 16, e, out=out)
    for cpu in [
        torch.randint(0, e, (m, 16), dtype=dtype),
        torch.full((m, 16), e - 1, dtype=dtype),
    ]:
        x.copy_(cpu)
        for t in out:
            t.fill_(-77)
        g.replay()
        a, b = oracle(cpu, 16)
        assert out[0][: len(a)].tolist() == a and out[1][: len(b)].tolist() == b
        assert out[2][0].item() == len(a)
        assert all(
            t[end:].eq(-77).all().item() for t, end in zip(out, [len(a), len(b), 1])
        )
        prod = moe_align_block_size_compact(x, 16, e)
        assert (
            prod[0][: len(a)].tolist() == a
            and prod[1][: len(b)].tolist() == b
            and prod[2].item() == len(a)
        )


@pytest.mark.moe_align_block_size_compact
def test_invalid_buffers():
    x = torch.zeros((2, 16), device="cuda", dtype=torch.int32)
    for e in (1, 5, 256, 1025):
        with pytest.raises(ValueError):
            moe_align_block_size_compact(x, 16, e)
    a, b, c = moe_align_block_size_compact(x, 16, 896)
    for out in [
        (a[:-1], b, c),
        (a, b[:-1], c),
        (a, b, a[:1]),
        (a, b, x.flatten()[:1]),
        (a, b.cpu(), c),
    ]:
        with pytest.raises(ValueError):
            moe_align_block_size_compact(x, 16, 896, out=out)


@pytest.mark.parametrize("m,e", [(2, 896), (64, 896), (2, 1024), (64, 1024)])
@pytest.mark.moe_align_block_size_compact
def test_tight_capacity(m, e):
    routes = m * 16
    active = min(routes, e)
    ids = torch.cat(
        [torch.arange(active), torch.zeros(routes - active, dtype=torch.int64)]
    ).reshape(m, 16)
    expected_ids, expected_experts = oracle(ids, 16, e)
    result = moe_align_block_size_compact(ids.cuda(), 16, e)
    assert result[0].numel() == len(expected_ids)
    assert result[1].numel() == len(expected_experts)
    assert result[2].item() == len(expected_ids)


@pytest.mark.parametrize("e", [896, 1024])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.moe_align_block_size_compact
def test_invalid_ids_are_ignored_during_graph(e, dtype):
    ids = torch.zeros((3, 16), dtype=dtype, device="cuda")
    out = moe_align_block_size_compact(ids, 16, e)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        moe_align_block_size_compact(ids, 16, e, out=out)
    for pattern in ("mixed", "invalid"):
        host = torch.full((3, 16), -1, dtype=dtype)
        if pattern == "mixed":
            host.view(-1)[::4] = e - 1
            host.view(-1)[1::4] = e
            host.view(-1)[2::4] = 0
        if dtype == torch.int64:
            host.view(-1)[3::4] = 2**32
        ids.copy_(host)
        for t in out:
            t.fill_(-77)
        g.replay()
        a, b = oracle(host, 16, e)
        utils.gems_assert_equal(
            out[0][: len(a)].cpu(), torch.tensor(a, dtype=torch.int32)
        )
        utils.gems_assert_equal(
            out[1][: len(b)].cpu(), torch.tensor(b, dtype=torch.int32)
        )
        assert out[2].item() == len(a)
        assert all(t[end:].eq(-77).all() for t, end in zip(out, [len(a), len(b), 1]))
        if e == 1024:
            alloc = moe_align_block_size_no_tle(ids, 16, e)
            utils.gems_assert_equal(
                alloc[0][: len(a)].cpu(), torch.tensor(a, dtype=torch.int32)
            )
            utils.gems_assert_equal(
                alloc[1][: len(b)].cpu(), torch.tensor(b, dtype=torch.int32)
            )
            assert alloc[2].item() == len(a)
            assert alloc[0][len(a) :].eq(ids.numel()).all()
            assert alloc[1][len(b) :].eq(-1).all()
