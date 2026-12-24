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

"""MiniMax single-token linear decode and KV state transition tests."""

import gc
import json
from dataclasses import dataclass

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn
from tests.test_lightning_attention import (
    IS_ASCEND,
    IS_MTHREADS,
    IS_THEAD,
    _align_native_decay,
    ascend_only,
    assert_backend_export,
    assert_distinct_cases,
    assert_relative,
    case_id,
    cuda_or_musa,
    make_graph,
    make_initial,
    make_qkv,
    make_slope,
    make_state,
    thead_only,
)

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name
    not in {"ascend", "enflame", "hygon", "metax", "mthreads", "nvidia", "thead"}
    or (
        flaggems_vllm.vendor_name == "nvidia"
        and not hasattr(flaggems_vllm, "linear_decode_forward")
    ),
    reason="requires a supported Lightning Attention backend",
)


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


# MiniMax-Text-01 TP8 batch sizes spanning Hopper SM-wave dispatch thresholds.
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

DECODE_CASES = [
    DecodeCase("minimax-tp8", b, 8, 128, state_dtype=torch.bfloat16)
    for b in MINIMAX_DECODE_BATCHES
]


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


def decode_reference(q, k, v, cache, slope, slots, dtype=torch.float32):
    """Compute live rows in requested precision and round persistent cache each step."""
    # MUSA lacks the FP64 operations needed for the reference. Transfer
    # only live cache rows so the model-sized pool stays on the accelerator.
    if IS_MTHREADS:
        q, k, v, slope, slots = (x.cpu() for x in (q, k, v, slope, slots))
    active = (slots >= 0) & (slots < cache.shape[0])
    idx = slots[active].long().to(cache.device)
    old = cache[idx].to(device=q.device, dtype=dtype)
    state = torch.exp(-slope.to(dtype).reshape(1, -1, 1, 1)) * old
    keys = k[active, :, 0, :, None]
    values = v[active, :, 0, None, :]
    # Promote both operands before multiplying, including BF16 inputs.
    state = state + keys.to(dtype) * values.to(dtype)
    result = torch.zeros(
        (q.shape[0], q.shape[1] * q.shape[-1]), device=q.device, dtype=q.dtype
    )
    result[active] = (
        (q[active].to(dtype) @ state).reshape(-1, result.shape[-1]).to(q.dtype)
    )
    cache[idx] = state.to(device=cache.device, dtype=cache.dtype)
    return result


@pytest.mark.linear_decode_forward
def test_backend_exports():
    fn = assert_backend_export("linear_decode_forward")
    if flaggems_vllm.vendor_name == "enflame":
        legacy = assert_backend_export("lightning_attention_decode")
        assert fn is legacy
        assert fn.__name__ == "lightning_attention_decode"
        assert fn.__module__.endswith(".ops.lightning_attention")
    else:
        assert fn.__name__ == "linear_decode_forward"
        assert fn.__module__.endswith(".ops.linear_decode_forward")


@pytest.mark.linear_decode_forward
def test_matrix_contains_distinct_cases():
    assert_distinct_cases(DECODE_CASES)


@pytest.mark.linear_decode_forward
@pytest.mark.parametrize("case", DECODE_CASES, ids=case_id)
def test_linear_decode_forward(case, record_property, request):
    if IS_THEAD and request.config.getoption("--quick") and case.b not in (1, 33):
        pytest.skip("comprehensive shape")
    if IS_ASCEND or IS_THEAD:
        record_property("output_relative_l2", _check_decode_cpu_reference(case))
        return

    native = pytest.importorskip("vllm.model_executor.layers.lightning_attn")
    gc.collect()
    torch_device_fn.empty_cache()
    torch.manual_seed(928)
    device = flaggems_vllm.device
    q, k, v = make_qkv(case, device)
    slope, slots, pool = make_decode_inputs(case, device)
    live = slots >= 0
    active_ids = slots[live].long()
    # make_decode_inputs places live slots at the end of the pool.
    unused_rows = case.cache_rows - case.b

    # Keep full 2.6 GiB initial snapshot on CPU and reuse a single GPU cache pool
    # across FlagGems and native runs to avoid >10 GiB peak VRAM allocations.
    initial_cpu = pool.cpu()
    expected_active = pool[active_ids].clone()
    compact_slots = torch.full_like(slots, -1)
    compact_slots[live] = torch.arange(
        active_ids.numel(), device=device, dtype=slots.dtype
    )

    outputs = []
    for _ in range(3):
        outputs.append(
            flaggems_vllm.linear_decode_forward(q, k, v, pool, slope, slots, case.block)
        )
    updated_active = pool[active_ids].clone()
    assert torch.equal(pool[:unused_rows].cpu(), initial_cpu[:unused_rows])

    pool.copy_(initial_cpu)
    # Each decode writes persistent state at cache precision; BF16 rounding can
    # propagate slightly across multi-step updates.
    state_limit = 0.0002 if pool.dtype == torch.bfloat16 else 2e-6
    out_limit = 0.002 if case.dtype == torch.bfloat16 else state_limit
    metrics = dict(output=0.0, state=0.0, native_output=0.0, native_state=0.0)
    for step_idx, y in enumerate(outputs):
        ref = decode_reference(
            q, k, v, expected_active, slope, compact_slots, dtype=torch.float64
        )
        native_y = native.linear_decode_forward_triton(
            q, k, v, pool, slope.contiguous(), slots.contiguous(), case.block
        )
        assert y.shape == (case.b, case.h * case.d) and y.dtype == case.dtype
        assert torch.count_nonzero(y[~live]).item() == 0
        metrics["output"] = max(metrics["output"], assert_relative(y, ref, out_limit))
        if IS_MTHREADS:
            metrics["native_reference_output"] = max(
                metrics.get("native_reference_output", 0.0),
                assert_relative(native_y[live], ref[live.cpu()], out_limit),
            )
        metrics["native_output"] = max(
            metrics["native_output"],
            assert_relative(
                y[live],
                native_y[live],
                0.008 if case.dtype == torch.bfloat16 else state_limit,
            ),
        )
        if step_idx == 2:
            metrics["state"] = assert_relative(
                updated_active, expected_active, state_limit
            )
            native_state = pool[active_ids]
            if IS_MTHREADS:
                metrics["native_reference_state"] = assert_relative(
                    native_state, expected_active, state_limit
                )
            metrics["native_state"] = assert_relative(
                updated_active,
                native_state,
                0.004 if case.dtype == torch.bfloat16 else state_limit,
            )
    record_property("relative_l2", json.dumps(metrics))


@pytest.mark.linear_decode_forward
@pytest.mark.parametrize("state_mode", ["transposed", "pitched"])
@cuda_or_musa
def test_decode_strided_cache_and_padding_slots(state_mode):
    torch.manual_seed(925)
    device = flaggems_vllm.device
    b, h, d = 5, 4, 128
    q, k, v = [
        torch.randn(b, 1, h, d, device=device, dtype=torch.bfloat16).transpose(1, 2)
        for _ in range(3)
    ]
    slope = torch.linspace(0.01, 0.2, h, device=device)
    slots = torch.tensor([3, -1, 0, -1, 5], dtype=torch.int32, device=device)
    if state_mode == "transposed":
        cache = torch.randn(7, h, d, d, device=device).transpose(-1, -2)
    else:
        full = torch.randn(7, h, d, d + 4, device=device)
        cache = full[..., 1 : 1 + d]
    expected = cache.contiguous().clone()
    y = flaggems_vllm.linear_decode_forward(q, k, v, cache, slope, slots, 16)
    ref = decode_reference(q, k, v, expected, slope, slots, dtype=torch.float64)
    assert torch.count_nonzero(y[slots < 0]).item() == 0
    assert_relative(y, ref, 0.002)
    assert_relative(
        cache[slots[slots >= 0].long()], expected[slots[slots >= 0].long()], 2e-6
    )


@pytest.mark.linear_decode_forward
@pytest.mark.skipif(not IS_MTHREADS, reason="requires the MUSA Decode layout")
@pytest.mark.parametrize(
    "batch, cache_offset",
    [
        (1, 0),
        (3, 0),
        (8, 0),
        (14, 8191),
        (16, 8191),
        (25, 8191),
        (48, 0),
        (128, 0),
    ],
)
def test_decode_packed_qkv_views(batch, cache_offset):
    torch.manual_seed(938)
    device = flaggems_vllm.device
    heads, dim = 8, 128
    packed = torch.randn(batch, heads, 3 * dim, device=device).mul_(0.125)
    views = tuple(x.unsqueeze(2) for x in packed.split(dim, dim=-1))
    dense = tuple(x.contiguous() for x in views)
    slopes = torch.linspace(0.5, 0.9, heads, device=device)
    slots = torch.arange(batch - 1, -1, -1, device=device, dtype=torch.int64)
    slots[1::3] = -1
    reference = torch.randn(batch + 1, heads, dim, dim, device=device).bfloat16()
    # Keep the reference compact while exercising packed input views across
    # the signed 32-bit byte offset boundary in the physical cache.
    cache = torch.empty(
        (cache_offset + batch + 1, heads, dim, dim),
        device=device,
        dtype=reference.dtype,
    )
    cache[cache_offset:].copy_(reference)
    cache_slots = torch.where(slots < 0, slots, slots + cache_offset)

    for _ in range(2):
        expected = flaggems_vllm.linear_decode_forward(*dense, reference, slopes, slots)
        actual = flaggems_vllm.linear_decode_forward(*views, cache, slopes, cache_slots)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(cache[cache_offset:], reference, rtol=0, atol=0)


@pytest.mark.linear_decode_forward
@cuda_or_musa
def test_decode_head_dim_32():
    device = flaggems_vllm.device
    q = torch.zeros(1, 2, 1, 32, device=device)
    slope = torch.zeros(2, device=device)
    cache = torch.zeros(2, 2, 32, 32, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    if flaggems_vllm.vendor_name in {"hygon", "mthreads"}:
        # These decode kernels also support 32-wide heads.
        output = flaggems_vllm.linear_decode_forward(q, q, q, cache, slope, slots)
        torch.testing.assert_close(output, q.reshape(1, 64))
        return
    with pytest.raises(NotImplementedError, match="64 or 128"):
        flaggems_vllm.linear_decode_forward(q, q, q, cache, slope, slots)


@pytest.mark.linear_decode_forward
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in {"nvidia", "metax", "thead"},
    reason="only these backends derive the tile width from BLOCK_SIZE",
)
def test_rejects_non_power_of_two_decode_tile():
    device = flaggems_vllm.device
    q = torch.zeros(1, 1, 1, 128, device=device)
    slope = torch.zeros(1, device=device)
    cache = torch.zeros(1, 1, 128, 128, device=device)
    slots = torch.zeros(1, device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="power of two"):
        flaggems_vllm.linear_decode_forward(q, q, q, cache, slope, slots, BLOCK_SIZE=3)


# Check the handoff from prefill to decode once, in the decode suite.
@pytest.mark.linear_decode_forward
def test_single_token_prefill_matches_decode():
    device = flaggems_vllm.device
    q = torch.zeros(1, 1, 1, 128, device=device)
    q[..., 0] = 1
    zero = torch.zeros_like(q)
    state = torch.zeros(1, 1, 128, 128, device=device)
    state[0, 0, 0, 0] = 4
    slope = -torch.tensor([0.5], device=device).log()
    y, history = flaggems_vllm.lightning_attention(
        q, zero, zero, slope, kv_history=state
    )
    single = flaggems_vllm.linear_decode_forward(
        q, zero, zero, state, slope, torch.tensor([0], device=device)
    )
    torch.testing.assert_close(y.flatten()[0].cpu(), torch.tensor(2.0))
    torch.testing.assert_close(y.reshape_as(single), single)
    torch.testing.assert_close(history[:, :, -1], state)


@pytest.mark.linear_decode_forward
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@cuda_or_musa
def test_vllm_minimax_prefix_and_decode(monkeypatch, state_dtype):
    if flaggems_vllm.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: vllm native lightning_attention miscomputes the "
            "partial-block state history for this shape; the FlagGems kernel "
            "matches prefix_reference"
        )
    layer = pytest.importorskip(
        "vllm.model_executor.layers.mamba.linear.minimax_linear_attn"
    )
    torch.manual_seed(930)
    device = flaggems_vllm.device
    t, h, d = 321, 3, 64
    q, k, v = [torch.randn(h, t, d, device=device) for _ in range(3)]
    s = torch.linspace(0.001, 0.2, h, device=device)
    initial = torch.randn(h, d, d, device=device, dtype=state_dtype)
    expected, actual = initial.clone(), initial.clone()
    prefix = layer.MiniMaxText01LinearKernel.jit_linear_forward_prefix
    native = pytest.importorskip("vllm.model_executor.layers.lightning_attn")

    def native_forward(q, k, v, ed, block_size, kv_history):
        y, history = native.lightning_attention(q, k, v, ed, block_size, kv_history)
        return _align_native_decay(native, y, history, q, ed), history

    monkeypatch.setattr(layer, "lightning_attention", native_forward)
    y0 = prefix(q, k, v, expected, s, 256)
    monkeypatch.setattr(layer, "lightning_attention", flaggems_vllm.lightning_attention)
    y1 = prefix(q, k, v, actual, s, 256)
    assert y1.shape == (t, h * d)
    assert_relative(y1, y0, 0.0025)
    assert_relative(actual, expected, 0.0025)
    q, k, v = [x[:, 0].unsqueeze(0) for x in (q, k, v)]
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    z0 = layer.linear_attention_decode(q, k, v, expected.unsqueeze(0), s, slots)
    monkeypatch.setattr(
        layer, "linear_decode_forward_triton", flaggems_vllm.linear_decode_forward
    )
    z1 = layer.linear_attention_decode(q, k, v, actual.unsqueeze(0), s, slots)
    assert_relative(z1, z0, 0.0025)
    assert_relative(actual, expected, 0.0025)


@pytest.mark.linear_decode_forward
@cuda_or_musa
def test_graph_reads_current_slots_and_state():
    torch.manual_seed(931)
    b, h, d = 3, 2, 64
    device = flaggems_vllm.device
    q, k, v = [torch.randn(b, h, 1, d, device=device) for _ in range(3)]
    cache = torch.randn(5, h, d, d, device=device)
    s = torch.linspace(0.02, 0.12, h, device=device)
    slots = torch.tensor([0, 1, 2], device=device)
    flaggems_vllm.linear_decode_forward(q, k, v, cache, s, slots)
    graph = make_graph()
    with torch_device_fn.graph(graph):
        y = flaggems_vllm.linear_decode_forward(q, k, v, cache, s, slots)
    for mapping in ([3, -1, 0], [2, 1, 4]):
        slots.copy_(torch.tensor(mapping, device=device))
        expected = cache.clone()
        # vLLM-MetaX enables reduced-precision FP32 matmul on import.
        # Match the FP64 reference used by the multi-step cache tests.
        dtype = torch.float64 if flaggems_vllm.vendor_name == "metax" else torch.float32
        ref = decode_reference(q, k, v, expected, s, slots, dtype=dtype)
        graph.replay()
        assert_relative(y, ref, 2e-6)
        assert_relative(cache, expected, 2e-6)


@pytest.mark.linear_decode_forward
@pytest.mark.skipif(not IS_MTHREADS, reason="requires MUSA graph replay")
@pytest.mark.parametrize(
    "batch, padded", [(3, True), (8, False), (8, True), (32, True), (64, True)]
)
def test_decode_bfloat16_state_across_timed_graph_steps(batch, padded):
    torch.manual_seed(932)
    case = DecodeCase("minimax-tp8", batch, 8, 128, state_dtype=torch.bfloat16)
    device = flaggems_vllm.device
    q, k, v = make_qkv(case, device)
    slope = make_slope(case, device)
    slots = torch.arange(case.b, dtype=torch.int32, device=device)
    if padded:
        slots = slots.flip(0)
        slots[::7] = -1
    initial = make_initial(case, device)
    cache = initial.clone()

    def decode():
        return flaggems_vllm.linear_decode_forward(
            q, k, v, cache, slope, slots, case.block
        )

    decode()
    cache.copy_(initial)
    graph = make_graph()
    with torch_device_fn.graph(graph):
        outputs = [decode() for _ in range(32)]
    cache.copy_(initial)
    graph.replay()
    initial_cpu = initial.cpu()
    expected = initial_cpu.clone()
    reference_inputs = tuple(x.cpu() for x in (q, k, v, slope, slots))
    q_cpu, k_cpu, v_cpu, slope_cpu, slots_cpu = reference_inputs
    for output in outputs:
        reference = decode_reference(
            q_cpu, k_cpu, v_cpu, expected, slope_cpu, slots_cpu, dtype=torch.float64
        )
        assert_relative(output, reference, 0.0002)
    assert_relative(cache, expected, 0.0002)
    if padded:
        untouched = torch.ones(batch, dtype=torch.bool)
        untouched[slots_cpu[slots_cpu >= 0].long()] = False
        assert torch.equal(cache.cpu()[untouched], initial_cpu[untouched])


@pytest.mark.linear_decode_forward
@cuda_or_musa
def test_tensor_device_with_another_current_device():
    if torch_device_fn.device_count() < 2:
        pytest.skip("requires two visible devices")
    device = torch.device(flaggems_vllm.device, 1)
    t = 1
    torch.manual_seed(935)
    q, k, v = [torch.randn(1, 4, t, 128, device=device).mul_(0.125) for _ in range(3)]
    state = torch.randn(1, 4, 128, 128, device=device).mul_(0.125)
    slope = torch.linspace(0.002, 0.1, 4, device=device)
    with torch_device_fn.device(0):
        expected = state.clone()
        slots = torch.zeros(1, dtype=torch.int64, device=device)
        reference = decode_reference(
            q, k, v, expected, slope, slots, dtype=torch.float64
        )
        actual = flaggems_vllm.linear_decode_forward(q, k, v, state, slope, slots)
        assert_relative(actual, reference, 2e-6)
        assert_relative(state, expected, 2e-6)
        assert actual.device == device
        assert torch_device_fn.current_device() == 0


@pytest.mark.linear_decode_forward
@pytest.mark.parametrize("offset", [-1, 0, 1])
@cuda_or_musa
def test_decode_sm_boundary(offset):
    device = torch.device(flaggems_vllm.device)
    sms = torch_device_fn.get_device_properties(device).multi_processor_count
    # At D=128 and BLOCK_SIZE=32, 4 CTAs launch per head; 2 * 4 * B >= sms switches
    # from narrow 2-warp tiles to 32-column 4-warp tiles around B = ceil(sms / 8).
    b = max(1, (sms + 7) // 8 + offset)
    torch.manual_seed(936)
    q, k, v = [torch.randn(b, 1, 1, 128, device=device).mul_(0.125) for _ in range(3)]
    cache = torch.randn(b, 1, 128, 128, device=device).mul_(0.125)
    expected = cache.clone()
    slots = torch.arange(b, device=device).flip(0)
    slope = torch.tensor([0.01], device=device)
    reference = decode_reference(q, k, v, expected, slope, slots, dtype=torch.float64)
    actual = flaggems_vllm.linear_decode_forward(q, k, v, cache, slope, slots)
    assert_relative(actual, reference, 2e-6)
    assert_relative(cache, expected, 2e-6)


def _check_decode_cpu_reference(case):
    torch.manual_seed(936 if IS_THEAD else 932)
    device = flaggems_vllm.device
    qkv = make_qkv(case, device)
    slope, slots, initial = make_decode_inputs(case, device, active_only=True)
    cache = make_state(case, case.cache_rows, device)
    active, sentinel = cache[-case.b :], cache[-case.b - 1]
    assert (case.cache_rows - case.b) * cache.stride(0) * cache.element_size() > 2**31
    active.copy_(initial)
    sentinel.fill_(0.25)
    expected = initial.cpu().clone()
    max_error = 0.0
    cpu_qkv, cpu_slope = tuple(x.cpu() for x in qkv), slope.cpu()
    cpu_slots = torch.arange(case.b)
    for _ in range(3):
        reference = decode_reference(
            *cpu_qkv, expected, cpu_slope, cpu_slots, dtype=torch.float64
        )
        result = flaggems_vllm.linear_decode_forward(
            *qkv, cache, slope, slots, case.block
        )
        assert result.dtype == reference.dtype
        if IS_THEAD:
            assert result.is_contiguous()
        max_error = max(max_error, assert_relative(result.cpu(), reference, 2e-4))
        assert_relative(active.cpu(), expected, 2e-4)
    assert torch.all(sentinel == 0.25).item()
    return max_error


@ascend_only
@pytest.mark.linear_decode_forward
@pytest.mark.parametrize("batch", [0, 3])
def test_ascend_decode_padding_strides_and_empty(batch):
    device = flaggems_vllm.device
    case = DecodeCase("minimax-tp8", batch, 8, 128)
    qkv = tuple(
        x.transpose(1, 3).contiguous().transpose(1, 3) for x in make_qkv(case, device)
    )
    slope = make_slope(case, device)
    cache = make_state(case, 4, device).normal_(std=0.125).transpose(-1, -2)
    slots = torch.tensor([2, -1, 0] if batch else [], device=device, dtype=torch.int64)
    state = cache.cpu().clone()
    expected = decode_reference(
        *(x.cpu() for x in qkv), state, slope.cpu(), slots.cpu(), dtype=torch.float64
    )
    actual = flaggems_vllm.linear_decode_forward(*qkv, cache, slope, slots)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(cache.cpu(), state, rtol=1e-3, atol=1e-3)
    if batch:
        assert torch.count_nonzero(actual[1]).item() == 0


@pytest.mark.linear_decode_forward
def test_decode_invalid_slots_leave_guard_rows_untouched():
    device = flaggems_vllm.device
    q = torch.ones(3, 1, 1, 128, device=device)
    # Surround the two valid slots with storage so off-by-one writes are visible.
    pool = torch.zeros(4, 1, 128, 128, device=device)
    slots = torch.tensor([-1, 2, 1], device=device, dtype=torch.int32)
    slope = torch.zeros(1, device=device)
    out = flaggems_vllm.linear_decode_forward(q, q, q, pool[1:3], slope, slots)
    expected = torch.zeros_like(pool)
    expected[2].fill_(1)
    torch.testing.assert_close(pool, expected, rtol=0, atol=0)
    assert torch.count_nonzero(out[:2]).item() == 0
    assert torch.all(out[2] == 128).item()


@thead_only
@pytest.mark.linear_decode_forward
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
    out = flaggems_vllm.linear_decode_forward(*qkv, cache, slope, slots, BLOCK_SIZE=16)
    assert_relative(out, ref, 0.004 if dtype == torch.bfloat16 else 2e-6)
    assert_relative(cache, expected, 0.001 if dtype == torch.bfloat16 else 2e-6)
    torch.testing.assert_close(
        cache.cpu()[[1, 2, 4, 6]], expected[[1, 2, 4, 6]], rtol=0, atol=0
    )
    assert torch.count_nonzero(out[[1, 4]]).item() == 0
    torch.testing.assert_close(pool[..., [0, -1], :], guard, rtol=0, atol=0)


@thead_only
@pytest.mark.linear_decode_forward
def test_decode_graph_reads_current_slots_and_state():
    device = flaggems_vllm.device
    q, k, v = [torch.randn(2, 2, 1, 64, device=device) for _ in range(3)]
    cache = torch.randn(4, 2, 64, 64, device=device, dtype=torch.bfloat16)
    slope = torch.tensor([0.01, 0.3], device=device)
    slots = torch.tensor([0, 3], device=device)
    flaggems_vllm.linear_decode_forward(q, k, v, cache, slope, slots)
    graph = make_graph()
    with torch_device_fn.graph(graph):
        out = flaggems_vllm.linear_decode_forward(q, k, v, cache, slope, slots)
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


@pytest.mark.linear_decode_forward
def test_decode_output_precedes_cache_rounding():
    device = flaggems_vllm.device
    q, k, v = [torch.zeros(1, 1, 1, 128, device=device) for _ in range(3)]
    q[..., 0], k[..., 0], v[..., 0] = 1, 1, 1 / 256
    cache = torch.zeros(1, 1, 128, 128, device=device, dtype=torch.bfloat16)
    cache[..., 0, 0] = 1
    slope = torch.zeros(1, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    out = flaggems_vllm.linear_decode_forward(q, k, v, cache, slope, slots)
    assert out[0, 0].item() == 1 + 1 / 256
    assert cache[0, 0, 0, 0].item() == 1


@thead_only
@pytest.mark.linear_decode_forward
def test_empty_batch_and_invalid_metadata():
    device = flaggems_vllm.device
    q = torch.empty(0, 1, 1, 64, device=device)
    slope = torch.zeros(1, device=device)
    slots = torch.empty(0, dtype=torch.int32, device=device)
    cache = torch.empty(0, 1, 64, 64, device=device)
    assert flaggems_vllm.linear_decode_forward(q, q, q, cache, slope, slots).shape == (
        0,
        64,
    )
    with pytest.raises(ValueError, match="one integer slot"):
        flaggems_vllm.linear_decode_forward(q, q, q, cache, slope, slots.float())


@pytest.mark.skipif(IS_ASCEND, reason="Ascend requires FP32 Q/K/V")
@pytest.mark.linear_decode_forward
def test_decode_bfloat16_outer_product_in_fp32():
    device = flaggems_vllm.device
    q, k, v = [
        torch.zeros(1, 1, 1, 64, device=device, dtype=torch.bfloat16) for _ in range(3)
    ]
    q[..., 0] = 1
    k[..., 0], v[..., 0] = 129 / 128, 129 / 128
    cache = torch.zeros(1, 1, 64, 64, device=device)
    slope = torch.zeros(1, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    flaggems_vllm.linear_decode_forward(q, k, v, cache, slope, slots)
    assert cache[0, 0, 0, 0].item() == (129 / 128) ** 2
