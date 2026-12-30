# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flaggems_vllm.models import mimo_v2_6 as fgv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550 with a private TRITON_CACHE_DIR and TRITON_DISABLE_SWIZZLE=1",
)
MODE = "d16"


def _inputs(rows, length):
    # A reversed page table, constant zero logits, signed per-token V.
    # Exercise cancellation against native DiffKV with the same tile order.
    device = "cuda"
    data = torch.zeros(1040, 64, 1, 320, device=device, dtype=torch.bfloat16)
    key, value = data[..., :192], data[..., 192:]
    q = torch.zeros(rows, 8, 192, device=device, dtype=data.dtype)
    out = torch.full((rows, 8, 128), torch.nan, device=device, dtype=data.dtype)
    table = torch.arange(1039, -1, -1, device=device, dtype=torch.int32)[None, :]
    ends = torch.tensor([length], device=device, dtype=torch.int32)
    offsets = torch.tensor([0, rows], device=device, dtype=torch.int32)
    signal = (torch.arange(66560, device=device) % 7 - 3).to(data.dtype)
    value.copy_(signal.reshape(1040, 64, 1, 1).flip(0))
    v = value
    decode = MODE == "d16"
    window = MODE == "swas"
    block_q = {"d16": 2, "vf": 16, "swas": 8}[MODE]
    if MODE == "vf":
        # Construct vt32 independently. Timing excludes this caller-owned pack.
        v = signal.view(1, 2080, 1, 32).expand(1, 2080, 128, 32).contiguous()
    segments = 16 if decode else 1
    grid = (1, 1, 16) if decode else (rows // block_q + 1, 1)
    buf = {}
    for field, size in (("output", (128,)), ("max", ()), ("expsum", ())):
        buf["segm_" + field + "_ptr"] = (
            torch.full((1, 8, 16) + size, torch.nan, device=device, dtype=torch.float32)
            if decode
            else None
        )
    kw = dict(
        output_ptr=out,
        query_ptr=q,
        key_cache_ptr=key,
        value_cache_ptr=v,
        sink_ptr=torch.zeros(8, device=device, dtype=data.dtype) if window else None,
        block_tables_ptr=table,
        seq_lens_ptr=ends,
        alibi_slopes_ptr=None,
        scale=192**-0.5,
        softcap=0.0,
        num_query_heads=8,
        num_queries_per_kv=8,
        block_table_stride=table.stride(0),
        query_start_len_ptr=offsets,
        BLOCK_SIZE=64,
        TILE_SIZE=32,
        HEAD_SIZE_QK=192,
        HEAD_SIZE_QK_PADDED=256,
        HEAD_SIZE_V=128,
        HEAD_SIZE_V_PADDED=128,
        USE_ALIBI_SLOPES=False,
        USE_ALIBI_SQRT=False,
        USE_SOFTCAP=False,
        USE_SINKS=window,
        SLIDING_WINDOW=128 if window else 0,
        BLOCK_Q=block_q,
        num_seqs=1,
        BLOCK_M=block_q * 8,
        NUM_SEGMENTS_PER_SEQ=segments,
        IS_3D=decode,
        num_warps={"vf": 8, "swas": 4, "d16": 2}[MODE],
        num_stages=1,
        **buf,
    )
    if MODE == "vf":
        kw["scenario"] = "mla"
    for prefix, tensor, count in (
        ("query_stride_", q, 2),
        ("output_stride_", out, 2),
        ("stride_k_cache_", key, 4),
        ("stride_v_cache_", value, 4),
    ):
        for i in range(count):
            kw[prefix + str(i)] = tensor.stride(i)
    return grid, kw, value


@pytest.mark.mimo_d16
@pytest.mark.parametrize("rows,length", [(1, 65536), (1, 66560)])
def test_mimo_d16(rows, length):
    from vllm.v1.attention.ops.triton_unified_attention_diffkv import (
        kernel_unified_attention_diffkv,
    )

    grid, kw, original_v = _inputs(rows, length)
    native = kw.copy()
    native["output_ptr"] = torch.full_like(kw["output_ptr"], torch.nan)
    native_grid = grid
    fields = ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr")
    for field in fields:
        native[field] = torch.full_like(kw[field], torch.nan)
    # An integer prefix sum does not model C550's signed BF16 matrix
    # accumulation. Compare every element to the device reference instead.
    kernel_unified_attention_diffkv[native_grid](**native)
    fgv.mimo_d16(grid, **kw)
    for field in fields:
        assert torch.isfinite(kw[field]).all()
        torch.testing.assert_close(kw[field], native[field], atol=0, rtol=0)

    # Independent oracle. Only the last logical KV entry is nonzero.
    # Reverse physical paging puts that token at a known address.
    for field in fields:
        kw[field].fill_(torch.nan)
    last = length - 1
    original_v.zero_()
    original_v[1039 - last // 64, last % 64, 0, :] = 1
    fgv.mimo_d16(grid, **kw)
    expected = torch.zeros_like(kw["segm_output_ptr"])
    expected[:, :, -1, :] = 1
    torch.testing.assert_close(kw["segm_output_ptr"], expected, atol=0, rtol=0)
    assert torch.all(kw["segm_max_ptr"] == 0)
    assert torch.all(kw["segm_expsum_ptr"] == length // 16)
    with pytest.raises(ValueError):
        fgv.mimo_d16(grid, **dict(kw, SLIDING_WINDOW=17))
