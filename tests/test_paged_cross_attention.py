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

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import flaggems_vllm

DEVICE = flaggems_vllm.device
MUSA_AVAILABLE = DEVICE == "musa"
musa_only = pytest.mark.skipif(
    not MUSA_AVAILABLE, reason="Paged cross-attention is MUSA-specific"
)


def _make_kv_cache(
    *,
    num_blocks: int,
    page_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    layout: str,
    packed_stride: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if packed_stride:
        # Two logical layers share one physical page, so the page stride is
        # twice the size of a single layer's page.
        backing = (
            torch.randn(
                num_blocks,
                page_size,
                2,
                num_kv_heads,
                2 * head_size,
                dtype=dtype,
                device=DEVICE,
            )
            * 0.1
        )
        physical = backing[:, :, 0]
    elif layout == "nhd":
        physical = (
            torch.randn(
                num_blocks,
                page_size,
                num_kv_heads,
                2 * head_size,
                dtype=dtype,
                device=DEVICE,
            )
            * 0.1
        )
    elif layout == "hnd":
        physical = (
            torch.randn(
                num_blocks,
                num_kv_heads,
                page_size,
                2 * head_size,
                dtype=dtype,
                device=DEVICE,
            )
            * 0.1
        )
    else:
        raise ValueError(layout)

    if layout == "nhd" or packed_stride:
        kv_cache = physical.permute(0, 2, 1, 3)
    else:
        kv_cache = physical
    return kv_cache, physical


def _make_case(
    *,
    q_lens: list[int],
    seq_lens: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    page_size: int,
    dtype: torch.dtype,
    layout: str = "nhd",
    packed_stride: bool = False,
):
    assert len(q_lens) == len(seq_lens)
    num_reqs = len(q_lens)
    max_seq_len = max(max(seq_lens), 1)
    max_pages = (max_seq_len + page_size - 1) // page_size
    table_width = max_pages + 2
    num_blocks = num_reqs * table_width + 16

    q = torch.randn(sum(q_lens), num_heads, head_size, dtype=dtype, device=DEVICE) * 0.1
    kv_cache, _ = _make_kv_cache(
        num_blocks=num_blocks,
        page_size=page_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        layout=layout,
        packed_stride=packed_stride,
    )
    block_table = torch.empty(num_reqs, table_width, dtype=torch.int32, device=DEVICE)
    for row in range(num_reqs):
        block_table[row] = torch.arange(
            row * table_width,
            (row + 1) * table_width,
            dtype=torch.int32,
            device=DEVICE,
        )
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE)
    q_lens_t = torch.tensor(q_lens, dtype=torch.int32, device=DEVICE)
    q_req_idx = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32, device=DEVICE), q_lens_t
    )
    out = torch.empty_like(q)
    return {
        "q": q,
        "kv_cache": kv_cache,
        "block_table": block_table,
        "seq_lens": seq_lens_t,
        "q_req_idx": q_req_idx,
        "q_lens": q_lens,
        "max_seq_len": max_seq_len,
        "out": out,
    }


def _reference(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_lens: list[int],
    page_size: int,
) -> torch.Tensor:
    # Build the reference on CPU in FP32 so it is independent of the MUSA
    # implementation under test.
    q_cpu = q.detach().to(device="cpu", dtype=torch.float32)
    kv_cache_cpu = kv_cache.detach().to(device="cpu", dtype=torch.float32)
    block_table_cpu = block_table.detach().to(device="cpu")
    seq_lens_cpu = seq_lens.detach().to(device="cpu")
    total_q, num_heads, head_size = q_cpu.shape
    num_kv_heads = kv_cache_cpu.shape[1]
    head_ratio = num_heads // num_kv_heads
    outputs: list[torch.Tensor] = []
    offset = 0
    for row, q_len in enumerate(q_lens):
        seq_len = int(seq_lens_cpu[row].item())
        if seq_len == 0:
            outputs.append(
                torch.zeros(q_len, num_heads, head_size, dtype=torch.float32)
            )
            offset += q_len
            continue
        pages = kv_cache_cpu[block_table_cpu[row].long()]
        kv = pages.permute(0, 2, 1, 3).reshape(-1, num_kv_heads, 2 * head_size)[
            :seq_len
        ]
        key = kv[..., :head_size].transpose(0, 1)
        value = kv[..., head_size:].transpose(0, 1)
        if head_ratio > 1:
            key = key.repeat_interleave(head_ratio, dim=0)
            value = value.repeat_interleave(head_ratio, dim=0)
        query = q_cpu[offset : offset + q_len].transpose(0, 1).unsqueeze(0)
        result = F.scaled_dot_product_attention(
            query, key.unsqueeze(0), value.unsqueeze(0), is_causal=False
        )
        outputs.append(result.squeeze(0).transpose(0, 1))
        offset += q_len
    return torch.cat(outputs, dim=0)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype):
    if dtype == torch.float16:
        atol, rtol = 2e-4, 2e-4
    else:
        atol, rtol = 2e-3, 2e-3
    torch.testing.assert_close(
        actual.detach().to(device="cpu", dtype=torch.float32),
        expected.detach().to(device="cpu", dtype=torch.float32),
        atol=atol,
        rtol=rtol,
    )


@pytest.mark.paged_cross_attention
@musa_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["nhd", "hnd"])
@pytest.mark.parametrize("q_lens", [[1, 1, 1, 1], [4, 1, 1, 1]])
def test_paged_cross_attention_matches_reference(dtype, layout, q_lens):
    case = _make_case(
        q_lens=q_lens,
        seq_lens=[1500, 1500, 1500, 1500],
        num_heads=20,
        num_kv_heads=20,
        head_size=64,
        page_size=64,
        dtype=dtype,
        layout=layout,
    )
    expected = _reference(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_lens"],
        64,
    )
    assert expected.device.type == "cpu"
    assert expected.dtype == torch.float32
    actual = flaggems_vllm.paged_cross_attention(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_req_idx"],
        case["max_seq_len"],
    )
    _assert_close(actual, expected, dtype)


@pytest.mark.paged_cross_attention
@musa_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paged_cross_attention_decode_only(dtype):
    case = _make_case(
        q_lens=[1, 1, 1, 1],
        seq_lens=[1500, 1500, 1500, 1500],
        num_heads=20,
        num_kv_heads=20,
        head_size=64,
        page_size=64,
        dtype=dtype,
    )
    expected = _reference(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_lens"],
        64,
    )
    actual = flaggems_vllm.paged_cross_attention(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        None,
        case["max_seq_len"],
        decode_only=True,
    )
    _assert_close(actual, expected, dtype)


@pytest.mark.paged_cross_attention
@musa_only
@pytest.mark.parametrize("page_size", [16, 32, 128])
def test_paged_cross_attention_gqa_variable_lengths(page_size):
    case = _make_case(
        q_lens=[4, 1, 1, 1],
        seq_lens=[53, 1500, 0, 64],
        num_heads=8,
        num_kv_heads=2,
        head_size=64,
        page_size=page_size,
        dtype=torch.float16,
    )
    expected = _reference(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_lens"],
        page_size,
    )
    actual = flaggems_vllm.paged_cross_attention(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_req_idx"],
        case["max_seq_len"],
    )
    _assert_close(actual, expected, torch.float16)


@pytest.mark.paged_cross_attention
@musa_only
@pytest.mark.parametrize("head_size", [32, 128])
def test_paged_cross_attention_head_sizes(head_size):
    case = _make_case(
        q_lens=[1, 2],
        seq_lens=[100, 77],
        num_heads=4,
        num_kv_heads=4,
        head_size=head_size,
        page_size=64,
        dtype=torch.float16,
    )
    expected = _reference(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_lens"],
        64,
    )
    actual = flaggems_vllm.paged_cross_attention(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_req_idx"],
        case["max_seq_len"],
    )
    _assert_close(actual, expected, torch.float16)


@pytest.mark.paged_cross_attention
@musa_only
def test_paged_cross_attention_packed_block_stride():
    case = _make_case(
        q_lens=[1, 1, 1],
        seq_lens=[150, 150, 150],
        num_heads=8,
        num_kv_heads=8,
        head_size=64,
        page_size=64,
        dtype=torch.float16,
        packed_stride=True,
    )
    expected = _reference(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_lens"],
        64,
    )
    actual = flaggems_vllm.paged_cross_attention(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_req_idx"],
        case["max_seq_len"],
    )
    _assert_close(actual, expected, torch.float16)


@pytest.mark.paged_cross_attention
@musa_only
def test_paged_cross_attention_preallocated_out_and_inputs_unchanged():
    case = _make_case(
        q_lens=[1, 1],
        seq_lens=[80, 80],
        num_heads=4,
        num_kv_heads=4,
        head_size=64,
        page_size=64,
        dtype=torch.float16,
    )
    originals = {k: v.clone() for k, v in case.items() if isinstance(v, torch.Tensor)}
    result = flaggems_vllm.paged_cross_attention(
        case["q"],
        case["kv_cache"],
        case["block_table"],
        case["seq_lens"],
        case["q_req_idx"],
        case["max_seq_len"],
        out=case["out"],
    )
    assert result is case["out"]
    for key, before in originals.items():
        if key == "out":
            continue
        torch.testing.assert_close(case[key], before, atol=0, rtol=0)


@pytest.mark.paged_cross_attention
@musa_only
def test_paged_cross_attention_validation_errors():
    case = _make_case(
        q_lens=[1],
        seq_lens=[80],
        num_heads=4,
        num_kv_heads=4,
        head_size=64,
        page_size=64,
        dtype=torch.float16,
    )
    q = case["q"]
    kv = case["kv_cache"]
    bt = case["block_table"]
    sl = case["seq_lens"]
    qi = case["q_req_idx"]

    with pytest.raises(ValueError, match="FP16 or BF16"):
        flaggems_vllm.paged_cross_attention(
            q.float(), kv, bt, sl, qi, case["max_seq_len"]
        )
    with pytest.raises(TypeError, match="block_table"):
        flaggems_vllm.paged_cross_attention(
            q, kv, bt.long(), sl, qi, case["max_seq_len"]
        )
    with pytest.raises(ValueError, match="one entry per query token"):
        flaggems_vllm.paged_cross_attention(q, kv, bt, sl, qi[:0], case["max_seq_len"])
    with pytest.raises(ValueError, match="power of two"):
        bad_kv = torch.randn(
            kv.shape[0], kv.shape[1], 48, kv.shape[3], dtype=q.dtype, device=DEVICE
        )
        flaggems_vllm.paged_cross_attention(q, bad_kv, bt, sl, qi, case["max_seq_len"])
    with pytest.raises(ValueError, match="pages"):
        flaggems_vllm.paged_cross_attention(q, kv, bt, sl, qi, 4096)
    with pytest.raises(ValueError, match="max_seq_len"):
        flaggems_vllm.paged_cross_attention(q, kv, bt, sl, qi, 0)
    with pytest.raises(ValueError, match="max_seq_len"):
        flaggems_vllm.paged_cross_attention(q, kv, bt, sl, qi, True)
    with pytest.raises(TypeError, match="must be tensors"):
        flaggems_vllm.paged_cross_attention("not-a-tensor", kv, bt, sl, qi, 80)
    with pytest.raises(TypeError, match="q_req_idx"):
        flaggems_vllm.paged_cross_attention(q, kv, bt, sl, "not-a-tensor", 80)
    empty_kv = torch.empty(
        0, kv.shape[1], kv.shape[2], kv.shape[3], dtype=q.dtype, device=DEVICE
    )
    with pytest.raises(ValueError, match="at least one page"):
        flaggems_vllm.paged_cross_attention(q, empty_kv, bt, sl, qi, 80)
    zero_page_kv = torch.empty(
        kv.shape[0], kv.shape[1], 0, kv.shape[3], dtype=q.dtype, device=DEVICE
    )
    with pytest.raises(ValueError, match="block_size must be positive"):
        flaggems_vllm.paged_cross_attention(
            q, zero_page_kv, bt, sl, qi, case["max_seq_len"]
        )


@pytest.mark.paged_cross_attention
@musa_only
def test_paged_cross_attention_empty_batch():
    case = _make_case(
        q_lens=[1],
        seq_lens=[80],
        num_heads=4,
        num_kv_heads=4,
        head_size=64,
        page_size=64,
        dtype=torch.float16,
    )
    q = case["q"][:0]
    qi = case["q_req_idx"][:0]
    out = flaggems_vllm.paged_cross_attention(
        q,
        case["kv_cache"],
        case["block_table"][:0],
        case["seq_lens"][:0],
        qi,
        case["max_seq_len"],
    )
    assert out.shape == q.shape
    assert out.dtype == q.dtype


@pytest.mark.paged_cross_attention
@musa_only
@pytest.mark.parametrize("decode_only", [False, True])
def test_paged_cross_attention_fresh_empty_batch(decode_only):
    q = torch.empty(0, 4, 64, dtype=torch.float16, device=DEVICE)
    kv_cache = torch.empty(1, 4, 64, 128, dtype=torch.float16, device=DEVICE)
    block_table = torch.empty(0, 2, dtype=torch.int32, device=DEVICE)
    seq_lens = torch.empty(0, dtype=torch.int32, device=DEVICE)
    q_req_idx = (
        None if decode_only else torch.empty(0, dtype=torch.int32, device=DEVICE)
    )
    out = torch.empty_like(q)

    result = flaggems_vllm.paged_cross_attention(
        q,
        kv_cache,
        block_table,
        seq_lens,
        q_req_idx,
        80,
        out=out,
        decode_only=decode_only,
    )
    assert result is out
    assert result.shape == q.shape

    allocated = flaggems_vllm.paged_cross_attention(
        q,
        kv_cache,
        block_table,
        seq_lens,
        q_req_idx,
        80,
        decode_only=decode_only,
    )
    assert allocated.shape == q.shape


@pytest.mark.paged_cross_attention
@musa_only
def test_paged_cross_attention_musa_graph_replay():
    graph_cls = getattr(torch.musa, "MUSAGraph", None)
    if graph_cls is None:
        pytest.skip("torch.musa.MUSAGraph is unavailable")

    case = _make_case(
        q_lens=[1, 1, 1, 1],
        seq_lens=[150, 150, 150, 150],
        num_heads=4,
        num_kv_heads=4,
        head_size=64,
        page_size=64,
        dtype=torch.float16,
    )
    q = case["q"]
    kv = case["kv_cache"]
    bt = case["block_table"]
    sl = case["seq_lens"]
    out = case["out"]
    max_seq_len = case["max_seq_len"]

    flaggems_vllm.paged_cross_attention(
        q, kv, bt, sl, None, max_seq_len, out=out, decode_only=True
    )
    torch.musa.synchronize()
    expected = _reference(q, kv, bt, sl, case["q_lens"], 64)
    _assert_close(out, expected, torch.float16)

    graph = graph_cls()
    with torch.musa.graph(graph):
        flaggems_vllm.paged_cross_attention(
            q, kv, bt, sl, None, max_seq_len, out=out, decode_only=True
        )

    q.copy_(torch.randn_like(q) * 0.1)
    kv.copy_(torch.randn_like(kv) * 0.1)
    sl.copy_(torch.tensor([100, 150, 80, 150], dtype=torch.int32, device=DEVICE))
    bt.copy_(torch.stack([torch.roll(bt[row], shifts=1) for row in range(bt.shape[0])]))
    out.fill_(float("nan"))
    graph.replay()
    torch.musa.synchronize()

    expected = _reference(q, kv, bt, sl, case["q_lens"], 64)
    _assert_close(out, expected, torch.float16)


@pytest.mark.paged_cross_attention
def test_paged_cross_attention_rejects_non_musa_tensors():
    q = torch.zeros(1, 4, 64, dtype=torch.float16)
    kv = torch.zeros(2, 4, 64, 128, dtype=torch.float16)
    block_table = torch.zeros(1, 1, dtype=torch.int32)
    seq_lens = torch.tensor([1], dtype=torch.int32)
    out = torch.empty_like(q)
    with pytest.raises(NotImplementedError, match="MUSA"):
        flaggems_vllm.paged_cross_attention(
            q, kv, block_table, seq_lens, None, 1, out=out, decode_only=True
        )


@pytest.mark.paged_cross_attention
@musa_only
def test_paged_cross_attention_rejects_out_alias():
    case = _make_case(
        q_lens=[1, 1],
        seq_lens=[80, 80],
        num_heads=4,
        num_kv_heads=4,
        head_size=64,
        page_size=64,
        dtype=torch.float16,
    )
    with pytest.raises(ValueError, match="alias"):
        flaggems_vllm.paged_cross_attention(
            case["q"],
            case["kv_cache"],
            case["block_table"],
            case["seq_lens"],
            None,
            case["max_seq_len"],
            out=case["q"],
            decode_only=True,
        )


@pytest.mark.paged_cross_attention
@musa_only
def test_paged_cross_attention_rejects_device_mismatch():
    case = _make_case(
        q_lens=[1],
        seq_lens=[80],
        num_heads=4,
        num_kv_heads=4,
        head_size=64,
        page_size=64,
        dtype=torch.float16,
    )
    with pytest.raises(ValueError, match="share one device"):
        flaggems_vllm.paged_cross_attention(
            case["q"],
            case["kv_cache"],
            case["block_table"].cpu(),
            case["seq_lens"],
            None,
            case["max_seq_len"],
            out=case["out"],
            decode_only=True,
        )
