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

"""Functional tests for MiniMax Lightning Attention kernels."""

import gc
import json
from dataclasses import dataclass
from functools import lru_cache, partial
from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

IS_ASCEND = flaggems_vllm.vendor_name == "ascend"
IS_MTHREADS = flaggems_vllm.vendor_name == "mthreads"
IS_THEAD = flaggems_vllm.vendor_name == "thead"
cuda_or_musa = pytest.mark.skipif(IS_ASCEND or IS_THEAD, reason="requires CUDA or MUSA")
thead_only = pytest.mark.skipif(not IS_THEAD, reason="requires THead")
ascend_only = pytest.mark.skipif(not IS_ASCEND, reason="requires Ascend")

pytestmark = pytest.mark.skipif(
    (
        flaggems_vllm.vendor_name
        not in {"ascend", "hygon", "metax", "mthreads", "nvidia", "thead"}
        and flaggems_vllm.vendor_name != "enflame"
    )
    or (
        flaggems_vllm.vendor_name == "nvidia"
        and not hasattr(flaggems_vllm, "lightning_attention_decode")
    ),
    reason="requires a supported Lightning Attention backend",
)

if flaggems_vllm.vendor_name == "enflame":
    torch.set_float32_matmul_precision("highest")


def make_graph():
    if torch.device(flaggems_vllm.device).type == "musa":
        return torch_device_fn.MUSAGraph()
    if flaggems_vllm.vendor_name == "enflame":
        return torch_device_fn.GCUGraph()
    return torch_device_fn.CUDAGraph()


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


# Measured MiniMax-Text-01 TP8 shapes on vLLM: frequent sequence lengths, chunk
# boundaries, and decode batch sizes spanning Hopper SM-wave dispatch thresholds.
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
        # The first query decays the incoming state once (vLLM #61735).
        power = row[:, None] + 1
        output.append(inner + (qs @ state) * torch.exp(-slope * power))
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


def assert_relative(actual, expected, limit):
    assert actual.shape == expected.shape
    if not actual.numel():
        return 0.0
    if IS_MTHREADS:
        expected = expected.cpu()
    expected = expected.double()
    actual = actual.to(device=expected.device, dtype=torch.float64)
    error = (
        torch.linalg.vector_norm(actual - expected)
        / torch.linalg.vector_norm(expected).clamp_min(1e-12)
    ).item()
    assert error <= limit, f"relative L2 = {error:.7g}, limit={limit}"
    return error


@pytest.fixture(autouse=True)
def configure_metax_prefill(request, monkeypatch):
    """Fit vLLM's reference kernels in the C550's 64 KiB shared memory."""
    if flaggems_vllm.vendor_name != "metax" or "case" not in request.fixturenames:
        return
    if not isinstance(request.getfixturevalue("case"), PrefixCase):
        return
    native = pytest.importorskip("vllm.model_executor.layers.lightning_attn")
    for kernel in (native._fwd_diag_kernel, native._fwd_kv_parallel):
        monkeypatch.setattr(kernel, "run", partial(kernel.run, num_stages=1))

    # vLLM already indexes output columns by program_id(2). Launch two
    # 64-column tiles for E=128 without changing the reduction or the math.
    project = native._fwd_none_diag_kernel.run

    def project_tiled(*args, grid, E_FBLOCK, **kwargs):
        if E_FBLOCK == 128:
            grid = (*grid[:2], 2)
            E_FBLOCK = 64
        return project(*args, grid=grid, E_FBLOCK=E_FBLOCK, **kwargs)

    monkeypatch.setattr(native._fwd_none_diag_kernel, "run", project_tiled)


@pytest.mark.lightning_attention
@pytest.mark.lightning_attention_decode
def test_backend_exports():
    vendor = flaggems_vllm.vendor_name
    for name in ("lightning_attention", "lightning_attention_decode"):
        fn = getattr(flaggems_vllm, name)
        assert callable(fn) and fn is getattr(flaggems_vllm.ops, name)
        assert fn.__module__.startswith(f"flaggems_vllm.runtime.backend._{vendor}.")
        assert flaggems_vllm.__all__.count(name) == 1
        assert flaggems_vllm.ops.__all__.count(name) == 1


@pytest.mark.lightning_attention
@pytest.mark.lightning_attention_decode
def test_matrix_contains_distinct_cases():
    for cases in (PREFIX_CASES, DECODE_CASES):
        assert {c.group for c in cases} == {"minimax-tp8"}
        assert len(cases) == len({case_id(c) for c in cases}) == 25
        assert len(
            {tuple(v for k, v in vars(c).items() if k != "group") for c in cases}
        ) == len(cases)


@pytest.mark.lightning_attention
@pytest.mark.parametrize("case", PREFIX_CASES, ids=case_id)
def test_lightning_prefix(case, record_property, request):
    if (
        IS_THEAD
        and request.config.getoption("--quick")
        and case.t not in (65, 257, 1024)
    ):
        pytest.skip("comprehensive shape")
    torch.manual_seed(932 if IS_ASCEND or IS_THEAD else 927)
    device = flaggems_vllm.device
    q, k, v = make_qkv(case, device)
    slope = make_slope(case, device)
    initial = make_initial(case, device)
    if IS_ASCEND:
        _check_ascend_prefill((q, k, v), slope, initial)
        return

    if not IS_THEAD:
        native = pytest.importorskip("vllm.model_executor.layers.lightning_attn")
    old = initial.cpu().clone()
    y, states = flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=initial)
    ref, ref_s = prefix_reference(q.cpu(), k.cpu(), v.cpu(), slope.cpu(), old)
    assert y.dtype == case.dtype and states.dtype == torch.float32
    assert states.shape == ref_s.shape
    limit = 0.007 if case.dtype == torch.bfloat16 else 0.0025
    if IS_THEAD:
        limit = 5e-4
    state_limit = 0.001 if IS_THEAD else 0.0025
    output_error = assert_relative(y, ref, limit)
    snapshot_error = max(
        assert_relative(x, z, state_limit)
        for x, z in zip(states.unbind(2), ref_s.unbind(2))
    )
    # Isolated boundary hand-off errors could otherwise be diluted in a full norm.
    boundaries = sorted(
        {t for t in (0, 63, 64, 255, 256, 1471, 1472, case.t - 1) if 0 <= t < case.t}
    )
    if IS_THEAD:
        boundaries = sorted({0, case.t - 1, *range(256, case.t, 256)})
    assert_relative(y[:, :, boundaries], ref[:, :, boundaries], limit)
    torch.testing.assert_close(initial.cpu(), old, rtol=0, atol=0)

    if IS_THEAD:
        record_property("output_relative_l2", output_error)
        record_property("history_relative_l2", snapshot_error)
        return
    if flaggems_vllm.vendor_name == "enflame" and (
        case.t in (2, 16, 31, 257, 1025, 4097) or case.t > 16128
    ):
        pytest.skip(
            "enflame GCU: vllm native lightning_attention miscomputes "
            "partial-block state history and its none-diagonal launch exceeds "
            "the 255 grid.y limit above 16128 tokens"
        )
    native_y, native_s = native_prefix(
        native, q.float(), k.float(), v.float(), slope, kv_history=initial
    )
    native_y = _align_native_decay(native, native_y, native_s, q, slope)
    metrics = dict(
        output=output_error,
        max_snapshot=snapshot_error,
        native_output=assert_relative(
            y, native_y, 0.012 if case.dtype == torch.bfloat16 else 0.0025
        ),
        native_history=assert_relative(states, native_s, 0.003),
    )
    if IS_MTHREADS:
        assert native_s.shape == ref_s.shape
        metrics["native_reference_output"] = assert_relative(native_y, ref, 0.0025)
        metrics["native_reference_snapshot"] = max(
            assert_relative(x, z, 0.0025)
            for x, z in zip(native_s.unbind(2), ref_s.unbind(2))
        )
    record_property("relative_l2", json.dumps(metrics))


@pytest.mark.lightning_attention_decode
@pytest.mark.parametrize("case", DECODE_CASES, ids=case_id)
def test_lightning_decode(case, record_property, request):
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
            flaggems_vllm.lightning_attention_decode(
                q, k, v, pool, slope, slots, case.block
            )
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


@pytest.mark.lightning_attention
@pytest.mark.parametrize(
    "t,d,e,dtype", [(0, 64, 64, torch.float32), (67, 128, 17, torch.bfloat16)]
)
@cuda_or_musa
def test_prefix_empty_and_strided_layouts(t, d, e, dtype):
    torch.manual_seed(926)
    device = flaggems_vllm.device
    b, h = 2, 3
    q = torch.randn(b, t, h, d * 2, device=device, dtype=dtype)[..., ::2].transpose(
        1, 2
    )
    k = torch.randn(b, t, h, d, device=device, dtype=dtype).transpose(1, 2)
    v = torch.randn(b, h, t, e + 3, device=device, dtype=dtype)[..., 1 : 1 + e]
    s0 = torch.randn(b, h, e, d, device=device).transpose(-1, -2)
    slope = torch.linspace(0.01, 0.2, h, device=device)
    y, states = flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=s0)
    ref_y, ref_s = prefix_reference(q.cpu(), k.cpu(), v.cpu(), slope.cpu(), s0.cpu())
    assert_relative(y, ref_y, 0.007 if dtype == torch.bfloat16 else 0.0025)
    assert_relative(states, ref_s, 0.0025)


@pytest.mark.lightning_attention_decode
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
    y = flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots, 16)
    ref = decode_reference(q, k, v, expected, slope, slots, dtype=torch.float64)
    assert torch.count_nonzero(y[slots < 0]).item() == 0
    assert_relative(y, ref, 0.002)
    assert_relative(
        cache[slots[slots >= 0].long()], expected[slots[slots >= 0].long()], 2e-6
    )


@pytest.mark.lightning_attention_decode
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
        expected = flaggems_vllm.lightning_attention_decode(
            *dense, reference, slopes, slots
        )
        actual = flaggems_vllm.lightning_attention_decode(
            *views, cache, slopes, cache_slots
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(cache[cache_offset:], reference, rtol=0, atol=0)


@pytest.mark.lightning_attention
@pytest.mark.lightning_attention_decode
@cuda_or_musa
def test_unsupported_head_dim_raises():
    device = flaggems_vllm.device
    q = torch.zeros(1, 2, 1, 32, device=device)
    slope = torch.zeros(2, device=device)
    cache = torch.zeros(2, 2, 32, 32, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    with pytest.raises(NotImplementedError, match="64 or 128"):
        flaggems_vllm.lightning_attention(q, q, q, slope)
    if flaggems_vllm.vendor_name in {"hygon", "mthreads"}:
        # These decode kernels also support 32-wide heads.
        output = flaggems_vllm.lightning_attention_decode(q, q, q, cache, slope, slots)
        torch.testing.assert_close(output, q.reshape(1, 64))
        return
    with pytest.raises(NotImplementedError, match="64 or 128"):
        flaggems_vllm.lightning_attention_decode(q, q, q, cache, slope, slots)


@pytest.mark.lightning_attention
def test_rejects_short_slope_and_history():
    device = flaggems_vllm.device
    q = torch.zeros(1, 2, 1, 128, device=device)
    slope = torch.zeros(2, device=device)
    history = torch.zeros(1, 1, 128, 128, device=device)
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_attention(q, q, q, slope[:1])
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_attention(q, q, q, slope, kv_history=history)


@pytest.mark.lightning_attention_decode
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
        flaggems_vllm.lightning_attention_decode(
            q, q, q, cache, slope, slots, BLOCK_SIZE=3
        )


@pytest.mark.lightning_attention
@pytest.mark.lightning_attention_decode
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
    single = flaggems_vllm.lightning_attention_decode(
        q, zero, zero, state, slope, torch.tensor([0], device=device)
    )
    torch.testing.assert_close(y.flatten()[0].cpu(), torch.tensor(2.0))
    torch.testing.assert_close(y.reshape_as(single), single)
    torch.testing.assert_close(history[:, :, -1], state)


@pytest.mark.lightning_attention
@pytest.mark.lightning_attention_decode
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
        layer, "linear_decode_forward_triton", flaggems_vllm.lightning_attention_decode
    )
    z1 = layer.linear_attention_decode(q, k, v, actual.unsqueeze(0), s, slots)
    assert_relative(z1, z0, 0.0025)
    assert_relative(actual, expected, 0.0025)


@pytest.mark.lightning_attention
def test_block_boundary_and_chunked_continuation():
    device = flaggems_vllm.device
    q = torch.zeros(1, 1, 257, 128, device=device)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[..., 0] = 1
    k[0, 0, 255, 0] = 1
    v[0, 0, 255, 0] = 8
    initial = torch.zeros(1, 1, 128, 128, device=device)
    initial[..., 0, 0] = 4
    s = -torch.tensor([0.5], device=device).log()
    y, states = flaggems_vllm.lightning_attention(q, k, v, s, kv_history=initial)
    torch.testing.assert_close(y[0, 0, ::256, 0].cpu(), torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(
        states[0, 0, :, 0, 0].cpu(), torch.tensor([4.0, 8.0, 4.0])
    )
    first, h1 = flaggems_vllm.lightning_attention(
        q[:, :, :256], k[:, :, :256], v[:, :, :256], s, kv_history=initial
    )
    last, h2 = flaggems_vllm.lightning_attention(
        q[:, :, 256:], k[:, :, 256:], v[:, :, 256:], s, kv_history=h1[:, :, -1]
    )
    torch.testing.assert_close(torch.cat([first, last], dim=2), y)
    torch.testing.assert_close(h2[:, :, -1], states[:, :, -1])


@pytest.mark.lightning_attention_decode
@cuda_or_musa
def test_graph_reads_current_slots_and_state():
    torch.manual_seed(931)
    b, h, d = 3, 2, 64
    device = flaggems_vllm.device
    q, k, v = [torch.randn(b, h, 1, d, device=device) for _ in range(3)]
    cache = torch.randn(5, h, d, d, device=device)
    s = torch.linspace(0.02, 0.12, h, device=device)
    slots = torch.tensor([0, 1, 2], device=device)
    flaggems_vllm.lightning_attention_decode(q, k, v, cache, s, slots)
    graph = make_graph()
    with torch_device_fn.graph(graph):
        y = flaggems_vllm.lightning_attention_decode(q, k, v, cache, s, slots)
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


@pytest.mark.lightning_attention_decode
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
        return flaggems_vllm.lightning_attention_decode(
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


@pytest.mark.lightning_attention
@pytest.mark.parametrize(
    "t,d,has_initial",
    [
        (7, 128, True),
        (31, 64, False),
        (62, 128, True),
        (64, 64, True),
        (67, 128, True),
        (129, 128, True),
        (257, 64, False),
    ],
)
@cuda_or_musa
def test_prefix_graph_reads_current_operands(t, d, has_initial):
    device = flaggems_vllm.device
    shape = (1, 3, t, d)
    torch.manual_seed(933)
    q, k, v = [torch.randn(shape, device=device) for _ in range(3)]
    initial = torch.randn(1, 3, d, d, device=device) if has_initial else None
    slope = torch.rand(3, device=device)

    def run():
        return flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=initial)

    run()
    graph = make_graph()
    with torch_device_fn.graph(graph):
        y, history = run()
    for _ in range(6):
        for x in (q, k, v):
            x.normal_()
        slope.uniform_(0.0, 0.25)
        if initial is not None:
            initial.normal_()
        graph.replay()
        expected, states = prefix_reference(
            q.cpu(),
            k.cpu(),
            v.cpu(),
            slope.cpu(),
            initial.cpu() if has_initial else None,
        )
        assert_relative(y, expected, 0.0025)
        assert_relative(history, states, 0.0025)


@pytest.mark.lightning_attention
@pytest.mark.lightning_attention_decode
@pytest.mark.parametrize("decode", [False, True])
@cuda_or_musa
def test_tensor_device_with_another_current_device(decode):
    if torch_device_fn.device_count() < 2:
        pytest.skip("requires two visible devices")
    device = torch.device(flaggems_vllm.device, 1)
    t = 1 if decode else 257
    torch.manual_seed(935)
    q, k, v = [torch.randn(1, 4, t, 128, device=device).mul_(0.125) for _ in range(3)]
    state = torch.randn(1, 4, 128, 128, device=device).mul_(0.125)
    slope = torch.linspace(0.002, 0.1, 4, device=device)
    with torch_device_fn.device(0):
        if decode:
            expected = state.clone()
            slots = torch.zeros(1, dtype=torch.int64, device=device)
            reference = decode_reference(
                q, k, v, expected, slope, slots, dtype=torch.float64
            )
            actual = flaggems_vllm.lightning_attention_decode(
                q, k, v, state, slope, slots
            )
            assert_relative(actual, reference, 2e-6)
            assert_relative(state, expected, 2e-6)
        else:
            reference, expected = prefix_reference(
                q.cpu(), k.cpu(), v.cpu(), slope.cpu(), state.cpu()
            )
            actual, history = flaggems_vllm.lightning_attention(
                q, k, v, slope, kv_history=state
            )
            assert_relative(actual, reference, 0.0025)
            assert_relative(history, expected, 0.0025)
        assert actual.device == device
        assert torch_device_fn.current_device() == 0


@pytest.mark.lightning_attention_decode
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
    actual = flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots)
    assert_relative(actual, reference, 2e-6)
    assert_relative(cache, expected, 2e-6)


@pytest.mark.lightning_attention
@pytest.mark.parametrize("offset", [-1, 0, 1])
@cuda_or_musa
def test_prefix_sm_boundary(offset):
    device = torch.device(flaggems_vllm.device)
    sms = torch_device_fn.get_device_properties(device).multi_processor_count
    # At T=129 and E=128, a 64-column value tile launches six CTAs per head.
    h = (sms + 3) // 4 + offset
    torch.manual_seed(937)
    q, k, v = [torch.randn(1, h, 129, 128, device=device).mul_(0.125) for _ in range(3)]
    initial = torch.randn(1, h, 128, 128, device=device).mul_(0.125)
    slope = torch.linspace(0.002, 0.12, h, device=device)
    reference, expected = prefix_reference(
        q.cpu(), k.cpu(), v.cpu(), slope.cpu(), initial.cpu()
    )
    actual, history = flaggems_vllm.lightning_attention(
        q, k, v, slope, kv_history=initial
    )
    assert_relative(actual, reference, 0.0025)
    assert_relative(history, expected, 0.0025)


def _check_ascend_prefill(qkv, slope, initial):
    before = initial.cpu().clone() if initial is not None else None
    output, history = flaggems_vllm.lightning_attention(*qkv, slope, kv_history=initial)
    want_output, want_history = prefix_reference(
        *(x.cpu() for x in qkv), slope.cpu(), before
    )
    assert output.dtype == history.dtype == torch.float32
    if initial is not None:
        torch.testing.assert_close(initial.cpu(), before, rtol=0, atol=0)
    torch.testing.assert_close(output.cpu().double(), want_output, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        history.cpu().double(), want_history, rtol=1e-3, atol=1e-3
    )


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
        result = flaggems_vllm.lightning_attention_decode(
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
@pytest.mark.lightning_attention
@pytest.mark.parametrize("tokens", [1, 256, 257, 8064, 8065])
def test_ascend_prefill_dispatch_and_layout(tokens):
    device = flaggems_vllm.device
    case = PrefixCase("minimax-tp8", 1, 8, tokens, 128, 128)
    qkv = tuple(
        x.transpose(1, 2).contiguous().transpose(1, 2) for x in make_qkv(case, device)
    )
    _check_ascend_prefill(qkv, make_slope(case, device), None)


@ascend_only
@pytest.mark.lightning_attention
def test_ascend_prefill_rejects_wrong_block():
    device = flaggems_vllm.device
    case = PrefixCase("minimax-tp8", 1, 8, 2, 128, 128)
    with pytest.raises(NotImplementedError, match="block_size=256"):
        flaggems_vllm.lightning_attention(
            *make_qkv(case, device), make_slope(case, device), block_size=128
        )


@ascend_only
@pytest.mark.lightning_attention_decode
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
    actual = flaggems_vllm.lightning_attention_decode(*qkv, cache, slope, slots)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(cache.cpu(), state, rtol=1e-3, atol=1e-3)
    if batch:
        assert torch.count_nonzero(actual[1]).item() == 0


@thead_only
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
@pytest.mark.parametrize("tokens", [1, 256, 257])
def test_prefill_rounds_only_final_snapshot(tokens):
    device = flaggems_vllm.device
    q, k, v = [torch.zeros(1, 1, tokens, 128, device=device) for _ in range(3)]
    q[..., 0] = 1
    # The update survives FP32 accumulation but disappears on BF16 writeback.
    k[..., 0, 0] = 1
    v[..., 0, 0] = 1 / 512
    state = torch.zeros(1, 1, 128, 128, dtype=torch.bfloat16, device=device)
    state[..., 0, 0] = 1
    slope = torch.zeros(1, device=device)
    out, history = flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=state)
    assert history.dtype == torch.float32
    assert out[0, 0, -1, 0].item() == 1 + 1 / 512
    assert history[0, 0, -1, 0, 0].item() == 1
    if tokens > 256:
        assert history[0, 0, 1, 0, 0].item() == 1 + 1 / 512


@pytest.mark.lightning_attention_decode
def test_decode_invalid_slots_leave_guard_rows_untouched():
    device = flaggems_vllm.device
    q = torch.ones(3, 1, 1, 128, device=device)
    # Surround the two valid slots with storage so off-by-one writes are visible.
    pool = torch.zeros(4, 1, 128, 128, device=device)
    slots = torch.tensor([-1, 2, 1], device=device, dtype=torch.int32)
    slope = torch.zeros(1, device=device)
    out = flaggems_vllm.lightning_attention_decode(q, q, q, pool[1:3], slope, slots)
    expected = torch.zeros_like(pool)
    expected[2].fill_(1)
    torch.testing.assert_close(pool, expected, rtol=0, atol=0)
    assert torch.count_nonzero(out[:2]).item() == 0
    assert torch.all(out[2] == 128).item()


@thead_only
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


@thead_only
@pytest.mark.lightning_attention_decode
def test_decode_graph_reads_current_slots_and_state():
    device = flaggems_vllm.device
    q, k, v = [torch.randn(2, 2, 1, 64, device=device) for _ in range(3)]
    cache = torch.randn(4, 2, 64, 64, device=device, dtype=torch.bfloat16)
    slope = torch.tensor([0.01, 0.3], device=device)
    slots = torch.tensor([0, 3], device=device)
    flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots)
    graph = make_graph()
    with torch_device_fn.graph(graph):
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
    q, k, v = [torch.zeros(1, 1, 1, 128, device=device) for _ in range(3)]
    q[..., 0], k[..., 0], v[..., 0] = 1, 1, 1 / 256
    cache = torch.zeros(1, 1, 128, 128, device=device, dtype=torch.bfloat16)
    cache[..., 0, 0] = 1
    slope = torch.zeros(1, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    out = flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots)
    assert out[0, 0].item() == 1 + 1 / 256
    assert cache[0, 0, 0, 0].item() == 1


@thead_only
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


@thead_only
@pytest.mark.lightning_attention
def test_prefill_graph_reads_current_history_and_qkv():
    torch.manual_seed(938)
    device = flaggems_vllm.device
    case = PrefixCase("strided", 1, 2, 257, 64, 64)
    q, k, v = make_qkv(case, device)
    slope, initial = make_slope(case, device), make_initial(case, device)
    flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=initial)
    graph = make_graph()
    with torch_device_fn.graph(graph):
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


@pytest.mark.skipif(IS_ASCEND, reason="Ascend requires FP32 Q/K/V")
@pytest.mark.lightning_attention_decode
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
    flaggems_vllm.lightning_attention_decode(q, k, v, cache, slope, slots)
    assert cache[0, 0, 0, 0].item() == (129 / 128) ** 2


# From vLLM v0.24.0 (Apache-2.0, copyright the vLLM contributors).
# The BF16 single-block specialization needs a workgroup barrier on Hygon and MThreads.
@triton.jit
def _fwd_kv_reduce(
    S,
    KV,
    KV_HISTORY,
    b: tl.constexpr,
    h: tl.constexpr,
    n,
    d: tl.constexpr,
    e: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCK,
    D_FBLOCK: tl.constexpr,
    E_FBLOCK: tl.constexpr,
):
    off_bh = tl.program_id(0)  # batch-head index
    off_h = off_bh % h  # head index

    kv_offset = off_bh * NUM_BLOCK * d * e

    KV_block_ptr = (
        KV
        + kv_offset
        + tl.arange(0, D_FBLOCK)[:, None] * e
        + tl.arange(0, E_FBLOCK)[None, :]
    )

    s_ptrs = S + off_h
    s = tl.load(s_ptrs)

    kv_history_offset = off_bh * d * e
    KV_HISTORY_block_ptr = (
        KV_HISTORY
        + kv_history_offset
        + tl.arange(0, D_FBLOCK)[:, None] * e
        + tl.arange(0, E_FBLOCK)[None, :]
    )

    kv_pre = tl.load(KV_HISTORY_block_ptr).to(tl.float32)

    for i in range(NUM_BLOCK):
        block_size = min(n - i * BLOCK, BLOCK)
        block_decay = tl.exp(-s.to(tl.float32) * block_size)

        kv_cur = tl.load(KV_block_ptr).to(tl.float32)
        # All waves must read this tile before any wave overwrites it.
        tl.debug_barrier()
        tl.store(KV_block_ptr, kv_pre.to(KV_block_ptr.dtype.element_ty))

        kv_pre = block_decay * kv_pre + kv_cur
        KV_block_ptr += d * e

    tl.store(KV_HISTORY_block_ptr, kv_pre)


def needs_kv_barrier(tokens, kv_history):
    return (
        flaggems_vllm.vendor_name in {"hygon", "mthreads"}
        and 0 < tokens <= 256
        and kv_history is not None
        and kv_history.dtype == torch.bfloat16
    )


def native_prefix(native, q, k, v, slope, kv_history):
    if needs_kv_barrier(q.shape[2], kv_history):
        with patch.object(native, "_fwd_kv_reduce", _fwd_kv_reduce):
            return native.lightning_attention(q, k, v, slope, kv_history=kv_history)
    return native.lightning_attention(q, k, v, slope, kv_history=kv_history)


@lru_cache(maxsize=None)
def _native_needs_decay_fix(native, device):
    """Probe behavior because the vLLM #61735 fix may be backported."""
    q = torch.zeros(1, 1, 2, 64, device=device)
    q[..., 0] = 1
    zero = torch.zeros_like(q)
    initial = torch.ones(1, 1, 64, 64, device=device)
    slope = -torch.tensor([0.5], device=device).log()
    y, _ = native.lightning_attention(q, zero, zero, slope, kv_history=initial)
    first = y[0, 0, 0, 0].item()
    if first == pytest.approx(1.0):
        return True
    assert first == pytest.approx(0.5)
    return False


def _align_native_decay(native, y, history, q, slope):
    """Correct only the incoming-state term of older vLLM for accuracy checks."""
    if not _native_needs_decay_fix(native, q.device):
        return y
    # vLLM before #61735 uses decay**row instead of decay**(row + 1).
    # Use its own unmodified snapshots. Keep this correction out of timing.
    result = y.cpu().clone()
    slope = slope.cpu().reshape(1, -1, 1, 1)
    delta = torch.exp(-slope * torch.arange(256)[:, None]) * torch.expm1(-slope)
    history = history.cpu()
    for i, block in enumerate(q.cpu().split(256, dim=2)):
        length = block.shape[2]
        correction = (block @ history[:, :, i]) * delta[:, :, :length]
        result[:, :, i * 256 : i * 256 + length] += correction
    return result.to(y.device)
