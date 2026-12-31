# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import inspect

import pytest
import torch

from flaggems_vllm import device
from flaggems_vllm.models.minimax_m3 import gather_nvfp4_index_k_fp8


def _reference(cache):
    """Decode on CPU with a lookup table independent of the Triton kernel."""
    raw = cache.flatten(1)
    packed = raw[:, :8192]
    scales = raw[:, 8192:].view(torch.float8_e4m3fn).float()
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 1024, 16)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    values = torch.cat((lut, -lut))[codes.long()] * scales.unsqueeze(-1)
    # vLLM applies maximum(x, -448) with Triton's default NaN suppression.
    values = values.nan_to_num(nan=-448.0).clamp(-448, 448)
    return values.to(torch.float8_e4m3fn).view(torch.uint8).view(-1, 128, 128)


def _indices(values):
    return torch.tensor(values, dtype=torch.int32, device=device)


@pytest.mark.gather_nvfp4_index_k_fp8
@pytest.mark.parametrize("software", [False, True])
def test_all_code_scale_pairs(monkeypatch, software):
    if software:
        module = inspect.getmodule(gather_nvfp4_index_k_fp8)
        assert module is not None
        monkeypatch.setattr(module, "kernel_supports_fp8_e4m3", lambda: False)
    # Every group contains all 16 E2M1 codes, including both signed zeros.
    raw = torch.empty(9216, dtype=torch.uint8)
    raw[:8192] = torch.arange(8).mul(34).add(16).repeat(1024)
    raw[8192:] = torch.arange(256).repeat(4)
    cache = raw.view(1, 128, 72)
    out = torch.empty((1, 128, 128), dtype=torch.float8_e4m3fn, device=device)
    result = gather_nvfp4_index_k_fp8(
        cache.to(device), _indices([[0]]), _indices([1]), _indices([0]), 1, out
    )
    assert result is out
    assert torch.equal(out.view(torch.uint8).cpu(), _reference(cache))


@pytest.mark.gather_nvfp4_index_k_fp8
@pytest.mark.parametrize("pad", [0, 32])
def test_ragged_pages(pad):
    rng = torch.Generator().manual_seed(42)
    raw = torch.randint(256, (40, 9216 + pad), generator=rng, dtype=torch.uint8)
    table = torch.randperm(40, generator=rng, dtype=torch.int32)[:39].view(3, 13)
    table[2, 1] = table[0, 0]  # A physical page shared by two requests.
    counts, offsets = [5, 0, 12], [14, 0, 1]
    expected = torch.full((20, 128, 128), 0xA5, dtype=torch.uint8)
    out = expected.to(device).view(torch.float8_e4m3fn)
    decoded = _reference(raw[:, :9216])
    for row, count, offset in zip(table, counts, offsets):
        expected[offset : offset + count] = decoded[row[:count].long()]
    args = (
        raw.to(device)[:, :9216].view(40, 128, 72),
        table.to(device)[:, :12],
        _indices(counts),
        _indices(offsets),
        12,
        out,
    )
    for _ in range(2):
        assert gather_nvfp4_index_k_fp8(*args) is out
        assert torch.equal(out.view(torch.uint8).cpu(), expected)


@pytest.mark.gather_nvfp4_index_k_fp8
@pytest.mark.parametrize("requests, bound", [(0, 1), (2, 0), (2, 1)])
def test_empty(requests, bound):
    cache = torch.empty((1, 128, 72), device=device, dtype=torch.uint8)
    table = _indices([[0]] * requests).view(requests, 1)
    counts = _indices([0] * requests)
    buf = torch.full((1, 128, 128), 42, device=device, dtype=torch.uint8)
    out = buf.view(torch.float8_e4m3fn)
    assert gather_nvfp4_index_k_fp8(cache, table, counts, counts, bound, out) is out
    assert (buf.cpu() == 42).all()


@pytest.mark.gather_nvfp4_index_k_fp8
def test_invalid_inputs():
    buf = torch.empty((1, 128, 128), device=device, dtype=torch.uint8)
    cache = buf[:, :72].view(1, 128, 72)
    out = buf.view(torch.float8_e4m3fn)
    meta = (_indices([[0]]), _indices([1]), _indices([0]), 1)
    with pytest.raises(ValueError, match="storage"):
        gather_nvfp4_index_k_fp8(cache, *meta, out)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        gather_nvfp4_index_k_fp8(cache, *meta, buf)
    with pytest.raises(NotImplementedError, match="contiguous"):
        gather_nvfp4_index_k_fp8(cache, *meta, out.transpose(1, 2))
    with pytest.raises(NotImplementedError, match="contiguous"):
        gather_nvfp4_index_k_fp8(buf[:, :, :72], *meta, out)
    with pytest.raises(ValueError, match="int32"):
        gather_nvfp4_index_k_fp8(cache, meta[0].long(), *meta[1:], out)


@pytest.mark.gather_nvfp4_index_k_fp8
def test_invalid_page_ids_do_not_write():
    cache = torch.zeros((1, 128, 72), device=device, dtype=torch.uint8)
    buf = torch.full((3, 128, 128), 42, device=device, dtype=torch.uint8)
    out = buf.view(torch.float8_e4m3fn)
    gather_nvfp4_index_k_fp8(
        cache, _indices([[-1, 0, 1]]), _indices([3]), _indices([0]), 3, out
    )
    assert (buf[0].cpu() == 42).all()
    assert (buf[1].cpu() == 0).all()
    assert (buf[2].cpu() == 42).all()
