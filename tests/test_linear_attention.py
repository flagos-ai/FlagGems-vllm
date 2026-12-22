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


"""Shared MiniMax Lightning Attention inputs and accuracy checks."""

from dataclasses import dataclass

import pytest
import torch

import flaggems_vllm

pytestmark = pytest.mark.skipif(
    not hasattr(flaggems_vllm, "lightning_attention_decode"),
    reason="requires a Lightning Attention backend",
)


@dataclass(frozen=True)
class PrefixCase:
    group: str
    b: int
    h: int
    t: int
    d: int
    e: int
    dtype: torch.dtype = torch.float32
    state_dtype: torch.dtype = torch.float32


@dataclass(frozen=True)
class DecodeCase:
    group: str
    b: int
    h: int
    d: int
    dtype: torch.dtype = torch.float32
    block: int = 32
    state_dtype: torch.dtype = torch.float32
    cache_rows: int = 10749


# MiniMax-Text-01 TP8 serving trace shared with the Hopper and Ascend PRs.
MINIMAX_PREFIX_LENGTHS = (
    2,
    16,
    31,
    64,
    65,
    127,
    128,
    129,
    255,
    256,
    257,
    512,
    1023,
    1024,
    1025,
    1536,
    2048,
    4095,
    4096,
    4097,
    8191,
    8192,
    12185,
    16383,
    16384,
)
MINIMAX_DECODE_BATCHES = (
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    14,
    15,
    16,
    17,
    24,
    25,
    31,
    32,
    33,
    48,
    63,
    64,
    65,
    96,
    127,
    128,
)
# TP rank 0's measured MiniMax-Text-01 slopes; all ranks share the [H, 1, 1] layout.
_MINIMAX_TP8_SLOPES = (
    0.91701323,
    0.84090483,
    0.77111316,
    0.70711386,
    0.64842629,
    0.59460950,
    0.54525936,
    0.50000501,
)

PREFIX_CASES = [
    PrefixCase("minimax-tp8", 1, 8, t, 128, 128, state_dtype=torch.bfloat16)
    for t in MINIMAX_PREFIX_LENGTHS
]
DECODE_CASES = [
    DecodeCase("minimax-tp8", b, 8, 128, state_dtype=torch.bfloat16)
    for b in MINIMAX_DECODE_BATCHES
]


def case_id(case):
    tag = "p" if isinstance(case, PrefixCase) else "d"
    t = getattr(case, "t", 1)
    e = getattr(case, "e", case.d)
    return f"{tag}-{case.group}-b{case.b}h{case.h}t{t}d{case.d}e{e}"


def make_qkv(case, device):
    t = getattr(case, "t", 1)
    e = getattr(case, "e", case.d)
    return tuple(
        torch.randn(case.b, case.h, t, width, device=device, dtype=case.dtype).mul_(
            0.125
        )
        for width in (case.d, case.d, e)
    )


def make_slope(case, device):
    if case.group == "minimax-tp8":
        return torch.tensor(
            _MINIMAX_TP8_SLOPES, dtype=torch.float32, device=device
        ).view(case.h, 1, 1)
    return torch.linspace(0.002, 0.12, case.h, device=device)


def make_state(case, rows, device):
    e = getattr(case, "e", case.d)
    return torch.empty(rows, case.h, case.d, e, device=device, dtype=case.state_dtype)


def make_initial(case, device):
    return make_state(case, case.b, device).normal_(std=0.125)


def make_decode_inputs(case, device, *, active_only=False):
    # Exercise the far end of the model-sized cache allocation (above 2 GiB).
    slots = torch.arange(
        case.cache_rows - case.b, case.cache_rows, dtype=torch.int32, device=device
    )
    slope = make_slope(case, device)
    if active_only:
        initial = make_initial(case, "cpu").to(device)
    else:
        initial = make_state(case, case.cache_rows, device).normal_(std=0.125)
    return slope, slots, initial


def prefix_reference(q, k, v, slope, initial=None, dtype=torch.float64):
    """Dense causal reference inside each native 256-token history block."""
    q, k, v = (x.to(dtype) for x in (q, k, v))
    b, h, t, d = q.shape
    e = v.shape[-1]
    slope = slope.reshape(1, h, 1, 1).to(dtype)
    state = q.new_zeros((b, h, d, e)) if initial is None else initial.to(dtype)
    output, snapshots = [], []
    for start in range(0, t, 256):
        stop = min(start + 256, t)
        row = torch.arange(stop - start, device=q.device)
        age = row[:, None] - row[None, :]
        weight = torch.exp(-slope * age.clamp_min(0)) * (age >= 0)
        qs, ks, vs = (x[:, :, start:stop] for x in (q, k, v))
        inner = ((qs @ ks.transpose(-1, -2)) * weight) @ vs
        # Incoming state precedes the first token of this block.
        output.append(inner + (qs @ state) * torch.exp(-slope * (row[:, None] + 1)))
        snapshots.append(state)
        tail = torch.exp(-slope * (len(row) - 1 - row[:, None])) * vs
        state = torch.exp(-slope * len(row)) * state + ks.transpose(-1, -2) @ tail
    if initial is not None:
        state = state.to(initial.dtype).to(dtype)
    snapshots.append(state)
    y = torch.cat(output, dim=2) if output else q.new_empty((b, h, 0, e))
    return y, torch.stack(snapshots, dim=2)


def decode_reference(q, k, v, cache, slope, slots, dtype=torch.float32):
    """Compute live rows in requested precision and round persistent cache each step."""
    active = (slots >= 0) & (slots < cache.shape[0])
    idx = slots[active].long()
    old = cache[idx].to(dtype)
    state = torch.exp(-slope.to(dtype).reshape(1, -1, 1, 1)) * old
    keys = k[active, :, 0, :, None]
    values = v[active, :, 0, None, :]
    if keys.dtype == torch.bfloat16:
        outer = (keys * values).to(dtype)
    else:
        outer = keys.to(dtype) * values.to(dtype)
    state = state + outer
    result = torch.zeros(
        (q.shape[0], q.shape[1] * q.shape[-1]), device=q.device, dtype=q.dtype
    )
    result[active] = (
        (q[active].to(dtype) @ state).reshape(-1, result.shape[-1]).to(q.dtype)
    )
    cache[idx] = state.to(cache.dtype)
    return result


def assert_relative(actual, expected, limit):
    assert actual.shape == expected.shape
    if not actual.numel():
        return 0.0
    expected = expected.double()
    actual = actual.to(device=expected.device, dtype=torch.float64)
    error = (
        torch.linalg.vector_norm(actual - expected)
        / torch.linalg.vector_norm(expected).clamp_min(1e-12)
    ).item()
    assert error <= limit, f"relative L2 = {error:.7g}, limit={limit}"
    return error


@pytest.mark.lightning_attention
@pytest.mark.parametrize("t", [2, 65, 128, 256, 257, 1024, 4096, 8192, 16384])
def test_lightning_prefill(t, record_property, request):
    if request.config.getoption("--quick") and t not in (65, 257, 1024):
        pytest.skip("comprehensive shape")
    torch.manual_seed(932)
    device = flaggems_vllm.device
    case = next(case for case in PREFIX_CASES if case.t == t)
    q, k, v = make_qkv(case, device)
    slope = make_slope(case, device)
    initial = make_initial(case, device)
    before = initial.cpu().clone()
    out, history = flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=initial)
    expected, snapshots = prefix_reference(
        q.cpu(), k.cpu(), v.cpu(), slope.cpu(), before
    )
    assert out.dtype == q.dtype and history.dtype == torch.float32
    torch.testing.assert_close(initial.cpu(), before, rtol=0, atol=0)
    error = assert_relative(out, expected, 5e-4)
    boundaries = sorted({0, t - 1, *range(256, t, 256)})
    assert_relative(out[:, :, boundaries], expected[:, :, boundaries], 5e-4)
    state_error = max(
        assert_relative(actual, wanted, 0.001)
        for actual, wanted in zip(history.unbind(2), snapshots.unbind(2))
    )
    record_property("output_relative_l2", error)
    record_property("history_relative_l2", state_error)


@pytest.mark.lightning_attention
@pytest.mark.parametrize(
    "t,with_history", [(0, True), (1, True), (257, False), (321, True)]
)
def test_prefill_strides_and_continuation(t, with_history):
    torch.manual_seed(935)
    device = flaggems_vllm.device
    qk = [
        torch.randn(2, t, 3, 128, device=device, dtype=torch.bfloat16).transpose(1, 2)[
            ..., ::2
        ]
        for _ in range(2)
    ]
    v = torch.randn(2, 3, t, 21, device=device, dtype=torch.bfloat16)[..., 2:19]
    slope = torch.tensor([0, 1e-4, 0.01, 0, 0.5, 0], device=device)[::2].view(
        1, 3, 1, 1
    )
    initial = (
        torch.randn(2, 3, 17, 64, device=device).transpose(-1, -2) / 8
        if with_history
        else None
    )
    if initial is not None:
        initial = initial.transpose(-1, -2).contiguous().transpose(-1, -2)
    output, history = flaggems_vllm.lightning_attention(
        *qk, v, slope, kv_history=initial
    )
    expected, snapshots = prefix_reference(
        *(x.cpu() for x in (*qk, v, slope)),
        initial.cpu() if initial is not None else None,
    )
    torch.testing.assert_close(
        output.cpu(), expected.to(output.dtype), rtol=0.008, atol=0.004
    )
    torch.testing.assert_close(history.cpu(), snapshots.float(), rtol=0.001, atol=0.001)
    if t > 256:
        first, state = flaggems_vllm.lightning_attention(
            *(x[:, :, :256] for x in (*qk, v)),
            slope,
            kv_history=initial,
        )
        rest, end_state = flaggems_vllm.lightning_attention(
            *(x[:, :, 256:] for x in (*qk, v)),
            slope,
            kv_history=state[:, :, -1],
        )
        torch.testing.assert_close(
            torch.cat((first, rest), 2), output, rtol=0.008, atol=0.004
        )
        torch.testing.assert_close(
            end_state[:, :, -1], history[:, :, -1], rtol=0.001, atol=0.001
        )


@pytest.mark.lightning_attention
def test_prefill_decays_incoming_state_at_block_start():
    device = flaggems_vllm.device
    q, k, v = [torch.zeros(1, 1, 257, 64, device=device) for _ in range(3)]
    q[..., 0] = 1
    k[..., 255, 0] = 1
    v[..., 255, 0] = 4
    state = torch.zeros(1, 1, 64, 64, dtype=torch.bfloat16, device=device)
    state[..., 0, 0] = 4
    slope = -torch.tensor([0.5], device=device).log()
    out, history = flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=state)
    torch.testing.assert_close(out[0, 0, [0, 256], 0].cpu(), torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(
        history[0, 0, :, 0, 0].cpu(), torch.tensor([4.0, 4.0, 2.0])
    )


@pytest.mark.lightning_attention_decode
@pytest.mark.parametrize("b", [1, 3, 8, 32, 33, 64, 128])
def test_lightning_decode(b, record_property, request):
    if request.config.getoption("--quick") and b not in (1, 33):
        pytest.skip("comprehensive shape")
    torch.manual_seed(936)
    device = flaggems_vllm.device
    case = next(case for case in DECODE_CASES if case.b == b)
    qkv = make_qkv(case, device)
    slope, slots, initial = make_decode_inputs(case, device, active_only=True)
    cache = make_state(case, case.cache_rows, device)
    active, sentinel = cache[-b:], cache[-b - 1]
    assert (case.cache_rows - b) * cache.stride(0) * cache.element_size() > 2**31
    active.copy_(initial)
    sentinel.fill_(0.25)
    expected = initial.cpu().clone()
    cpu_inputs = tuple(x.cpu() for x in qkv)
    cpu_slope = slope.cpu()
    max_error = 0
    for _ in range(3):
        out = flaggems_vllm.lightning_attention_decode(*qkv, cache, slope, slots)
        reference = decode_reference(
            *cpu_inputs, expected, cpu_slope, torch.arange(b), dtype=torch.float64
        )
        assert out.shape == (b, case.h * case.d) and out.is_contiguous()
        assert out.dtype == qkv[0].dtype
        max_error = max(max_error, assert_relative(out, reference, 2e-4))
        assert_relative(active, expected, 2e-4)
    assert torch.all(sentinel == 0.25).item()
    record_property("output_relative_l2", max_error)


@pytest.mark.lightning_attention_decode
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_strided_cache_and_slots(dtype):
    torch.manual_seed(937)
    device = flaggems_vllm.device
    b, h, d = 5, 3, 64
    qkv = [
        torch.randn(b, h, 1, d * 2, device=device, dtype=dtype)[..., ::2]
        for _ in range(3)
    ]
    pool = torch.randn(7, h, d + 2, d, device=device, dtype=dtype)
    cache = pool[..., 1:-1, :].transpose(-2, -1)
    guard = pool[..., [0, -1], :].clone()
    slope = torch.linspace(0.0, 0.2, h * 2, device=device)[::2]
    slots = torch.tensor(
        [3, 0, -1, 0, 0, 0, 5, 0, 7], dtype=torch.int64, device=device
    )[::2]
    expected = cache.cpu().clone()
    ref = decode_reference(
        *(x.cpu() for x in qkv), expected, slope.cpu(), slots.cpu(), dtype=torch.float64
    )
    out = flaggems_vllm.lightning_attention_decode(
        *qkv, cache, slope, slots, BLOCK_SIZE=16
    )
    assert_relative(out, ref, 0.004 if dtype == torch.bfloat16 else 2e-6)
    assert_relative(cache, expected, 0.001 if dtype == torch.bfloat16 else 2e-6)
    torch.testing.assert_close(
        cache.cpu()[[1, 2, 4, 6]], expected[[1, 2, 4, 6]], rtol=0, atol=0
    )
    assert torch.count_nonzero(out[[1, 4]]).item() == 0
    torch.testing.assert_close(pool[..., [0, -1], :], guard, rtol=0, atol=0)


@pytest.mark.lightning_attention_decode
def test_decode_graph_reads_current_slots_and_state():
    device = flaggems_vllm.device
    q, k, v = [torch.randn(2, 2, 1, 64, device=device) for _ in range(3)]
    cache = torch.randn(4, 2, 64, 64, device=device, dtype=torch.bfloat16)
    slope = torch.tensor([0.01, 0.3], device=device)
    slots = torch.tensor([0, 3], device=device)
    flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots)
    for live_slots in ([2, -1], [1, 3]):
        slots.copy_(torch.tensor(live_slots, device=device))
        q.mul_(-0.5)
        k.add_(0.25)
        expected = cache.cpu().clone()
        ref = decode_reference(
            q.cpu(),
            k.cpu(),
            v.cpu(),
            expected,
            slope.cpu(),
            slots.cpu(),
            dtype=torch.float64,
        )
        graph.replay()
        assert_relative(out, ref, 2e-4)
        assert_relative(cache, expected, 2e-4)


@pytest.mark.lightning_attention_decode
def test_decode_output_precedes_cache_rounding():
    device = flaggems_vllm.device
    q, k, v = [torch.zeros(1, 1, 1, 64, device=device) for _ in range(3)]
    q[..., 0], k[..., 0], v[..., 0] = 1, 1, 1 / 256
    cache = torch.zeros(1, 1, 64, 64, device=device, dtype=torch.bfloat16)
    cache[..., 0, 0] = 1
    slope = torch.zeros(1, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    out = flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots)
    assert out[0, 0].item() == 1 + 1 / 256
    assert cache[0, 0, 0, 0].item() == 1


@pytest.mark.lightning_attention
@pytest.mark.lightning_attention_decode
def test_empty_batch_and_invalid_metadata():
    device = flaggems_vllm.device
    q = torch.empty(0, 1, 1, 64, device=device)
    slope = torch.zeros(1, device=device)
    slots = torch.empty(0, dtype=torch.int32, device=device)
    cache = torch.empty(0, 1, 64, 64, device=device)
    out, history = flaggems_vllm.lightning_attention(q, q, q, slope)
    assert out.shape == q.shape and history.shape == (0, 1, 2, 64, 64)
    assert flaggems_vllm.lightning_attention_decode(
        q, q, q, cache, slope, slots
    ).shape == (0, 64)
    with pytest.raises(NotImplementedError, match="block_size"):
        flaggems_vllm.lightning_attention(q, q, q, slope, block_size=128)
    with pytest.raises(NotImplementedError, match="D=64 or 128"):
        flaggems_vllm.lightning_attention(q[..., :32], q[..., :32], q, slope)
    with pytest.raises(ValueError, match="one integer slot"):
        flaggems_vllm.lightning_attention_decode(q, q, q, cache, slope, slots.float())


@pytest.mark.lightning_attention
def test_prefill_graph_reads_current_history_and_qkv():
    torch.manual_seed(938)
    device = flaggems_vllm.device
    case = PrefixCase("strided", 1, 2, 257, 64, 64)
    q, k, v = make_qkv(case, device)
    slope, initial = make_slope(case, device), make_initial(case, device)
    flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, history = flaggems_vllm.lightning_attention(
            q, k, v, slope, kv_history=initial
        )
    for _ in range(2):
        q.mul_(-0.5)
        k.add_(0.125)
        v.sub_(0.25)
        initial.mul_(0.75)
        expected, snapshots = prefix_reference(
            *(x.cpu() for x in (q, k, v, slope, initial))
        )
        graph.replay()
        assert_relative(out, expected, 5e-4)
        assert_relative(history, snapshots, 5e-4)


@pytest.mark.lightning_attention_decode
def test_decode_bfloat16_outer_product_rounding():
    device = flaggems_vllm.device
    q, k, v = [
        torch.zeros(1, 1, 1, 64, device=device, dtype=torch.bfloat16) for _ in range(3)
    ]
    q[..., 0] = 1
    k[..., 0], v[..., 0] = 129 / 128, 129 / 128
    cache = torch.zeros(1, 1, 64, 64, device=device)
    slope = torch.zeros(1, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots)
    assert cache[0, 0, 0, 0].item() == 1 + 2 / 128
