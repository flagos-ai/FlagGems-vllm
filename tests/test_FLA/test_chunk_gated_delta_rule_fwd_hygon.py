"""Independent native/oracle regression for the selected Hygon implementation."""

import importlib
import os

import pytest
import torch

import flaggems_vllm
from tests.test_FLA.test_chunk_gated_delta_rule import (
    _assert_close,
    _make_inputs,
    _reference_chunk_gated_delta_rule,
    _strided_last_dim,
)

pytestmark = pytest.mark.chunk_gated_delta_rule_fwd

# Importing the Hygon kernels requires a Triton build with HIP support.
if flaggems_vllm.vendor_name != "hygon":
    pytest.skip("targets Hygon", allow_module_level=True)

native = importlib.import_module("flaggems_vllm.ops.FLA.chunk")
native_fwd = native.chunk_gated_delta_rule_fwd
opt = importlib.import_module(
    "flaggems_vllm.runtime.backend._hygon.ops.chunk_gated_delta_rule_fwd"
)


def compare(q, k, v, beta, g, initial=None, final=True, cu=None, scale=None):
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    kw = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial,
        output_final_state=final,
        cu_seqlens=cu,
    )
    frozen = [x.clone() for x in (q, k, v, g, beta)]
    state_before = initial.clone() if initial is not None else None
    a = native_fwd(**kw)
    b = opt.chunk_gated_delta_rule_fwd(**kw)
    assert len(a) == len(b) == 7
    for i in (0, 2, 4, 5, 6):
        if a[i] is None:
            assert b[i] is None
        else:
            torch.testing.assert_close(b[i], a[i], rtol=0.001, atol=0.001)
    ref, state = _reference_chunk_gated_delta_rule(
        q,
        k,
        v,
        beta,
        g,
        initial_state=initial,
        output_final_state=final,
        cu_seqlens=cu,
        head_first=False,
        scale=scale,
    )
    _assert_close(b[1], ref, v.dtype)
    rms = (
        (b[1].float() - ref.float()).square().mean().sqrt()
        / (ref.float().square().mean().sqrt() + 1e-8)
    ).item()
    assert rms < 0.01
    if final:
        _assert_close(b[3], state, v.dtype, final_state=True)
        rms = (
            (b[3].float() - state.float()).square().mean().sqrt()
            / (state.float().square().mean().sqrt() + 1e-8)
        ).item()
        assert rms < 0.01
    else:
        assert b[3] is None
    for old, x in zip(frozen, (q, k, v, g, beta)):
        torch.testing.assert_close(old, x, rtol=0, atol=0)
    if initial is not None:
        torch.testing.assert_close(state_before, initial, rtol=0, atol=0)
    return b


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("T", [1, 63, 65, 127, 129, 257])
@pytest.mark.parametrize("initial_final", [(False, False), (True, True)])
def test_tail_and_state(dtype, T, initial_final):
    torch.manual_seed(1234 + T)
    q, k, v, beta, g = _make_inputs(
        B=1, T=T, Hg=2, H=4, K=128, V=128, dtype=dtype, head_first=False
    )
    initial, final = initial_final
    state = (
        torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float32) * 0.125
        if initial
        else None
    )
    compare(q, k, v, beta, g, state, final)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "kind",
    [
        "zero_query",
        "zero_key",
        "zero_value",
        "beta_zero",
        "beta_one",
        "weak_decay",
        "strong_decay",
        "custom_scale",
    ],
)
def test_values(dtype, kind):
    torch.manual_seed(2026)
    q, k, v, beta, g = _make_inputs(
        B=1, T=129, Hg=2, H=4, K=128, V=128, dtype=dtype, head_first=False
    )
    scale = None
    if kind == "zero_query":
        q.zero_()
    if kind == "zero_key":
        k.zero_()
    if kind == "zero_value":
        v.zero_()
    if kind == "beta_zero":
        beta.zero_()
    if kind == "beta_one":
        beta.fill_(1)
    if kind == "weak_decay":
        g.fill_(-1e-4)
    if kind == "strong_decay":
        g.fill_(-20)
    if kind == "custom_scale":
        scale = 0.25
    compare(q, k, v, beta, g, scale=scale)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", ["noncontiguous", "varlen", "k64", "fp32_gate"])
def test_fallback_and_mixed_gate(dtype, kind):
    torch.manual_seed(9000)
    K = 64 if kind == "k64" else 128
    q, k, v, beta, g = _make_inputs(
        B=1,
        T=129,
        Hg=2,
        H=4,
        K=K,
        V=128,
        dtype=dtype,
        head_first=False,
        non_contiguous=kind == "noncontiguous",
    )
    cu = (
        torch.tensor([0, 13, 64, 129], device="cuda", dtype=torch.long)
        if kind == "varlen"
        else None
    )
    n = 1 if cu is None else 3
    state = torch.randn(n, 4, K, 128, device="cuda") * 0.125
    if kind == "noncontiguous":
        beta, g, state = map(_strided_last_dim, (beta, g, state))
    if kind == "fp32_gate":
        g, beta = g.float(), beta.float()
    compare(q, k, v, beta, g, state, True, cu)


def test_invalid_initial_state():
    q, k, v, beta, g = _make_inputs(
        B=1, T=64, Hg=2, H=4, K=128, V=128, dtype=torch.bfloat16, head_first=False
    )
    state = torch.empty(2, 4, 128, 128, device="cuda")
    for fn in (opt.chunk_gated_delta_rule_fwd,):
        with pytest.raises(ValueError, match="initial_state must have shape"):
            fn(q, k, v, g, beta, 128**-0.5, state, True)


def test_repeat_and_public_dispatch():
    q, k, v, beta, g = _make_inputs(
        B=1, T=256, Hg=4, H=8, K=128, V=128, dtype=torch.bfloat16, head_first=False
    )
    a = compare(q, k, v, beta, g)
    for _ in range(5):
        b = opt.chunk_gated_delta_rule_fwd(q, k, v, g, beta, 128**-0.5, None, True)
        torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
        torch.testing.assert_close(a[3], b[3], rtol=0, atol=0)
    # Integration test runs after the Hygon override is exported.
    assert flaggems_vllm.chunk_gated_delta_rule_fwd.__module__.endswith(
        ".chunk_gated_delta_rule_fwd"
    )
    for mode in ("native", "optimized"):
        os.environ["FLAGGEMS_HYGON_GDR_IMPL"] = mode
        b = flaggems_vllm.chunk_gated_delta_rule_fwd(
            q, k, v, g, beta, 128**-0.5, None, True
        )
        _assert_close(b[1], a[1], v.dtype)
        public_o, public_state = flaggems_vllm.chunk_gated_delta_rule(
            q, k, v, beta, g, head_first=False, output_final_state=True
        )
        _assert_close(public_o, a[1], v.dtype)
        _assert_close(public_state, a[3], v.dtype, final_state=True)
    os.environ.pop("FLAGGEMS_HYGON_GDR_IMPL", None)


def test_intermediate_protocol(monkeypatch):
    torch.manual_seed(77)
    q, k, v, beta, g = _make_inputs(
        B=1,
        T=129,
        Hg=2,
        H=4,
        K=128,
        V=128,
        dtype=torch.bfloat16,
        head_first=False,
    )
    monkeypatch.setattr(native, "SUPPRESS_LEVEL", 3)
    a = compare(q, k, v, beta, g)
    assert all(x is not None for x in a[4:])
    assert opt.select_path(q, k, v, g, beta, None, None) == "native"


@pytest.mark.parametrize("kind", ["nan_gate", "nan_query"])
def test_nonfinite_propagation(kind):
    q, k, v, beta, g = _make_inputs(
        B=1,
        T=129,
        Hg=2,
        H=4,
        K=128,
        V=128,
        dtype=torch.bfloat16,
        head_first=False,
    )
    if kind == "nan_gate":
        g[0, 0, 0] = float("nan")
    else:
        q[0, 64, 0, 0] = float("nan")
    a = native_fwd(q, k, v, g, beta, 128**-0.5, None, True)
    b = opt.chunk_gated_delta_rule_fwd(q, k, v, g, beta, 128**-0.5, None, True)
    for i in (0, 1, 2, 3):
        torch.testing.assert_close(torch.isnan(a[i]), torch.isnan(b[i]), rtol=0, atol=0)
        torch.testing.assert_close(a[i], b[i], rtol=0.15, atol=0.15, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_b1_h16_scope(dtype, monkeypatch):
    monkeypatch.setenv("FLAGGEMS_HYGON_GDR_IMPL", "optimized")
    torch.manual_seed(1616)
    q, k, v, beta, g = _make_inputs(
        B=1, T=257, Hg=4, H=16, K=128, V=128, dtype=dtype, head_first=False
    )
    initial = torch.randn(1, 16, 128, 128, device="cuda", dtype=torch.float32) * 0.125
    assert opt.select_path(q, k, v, g, beta, initial, None) == "gated_qk_fused_bv16_w4"
    compare(q, k, v, beta, g, initial, True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_readonly_query_key_alias(dtype):
    torch.manual_seed(8181)
    _, k, v, beta, g = _make_inputs(
        B=1, T=257, Hg=2, H=4, K=128, V=128, dtype=dtype, head_first=False
    )
    # q and k share the exact same storage, and both remain readonly.
    result = compare(k, k, v, beta, g)
    assert result[1].untyped_storage().data_ptr() != k.untyped_storage().data_ptr()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_concurrent_streams_private_scratch(dtype):
    calls, expected = [], []
    for seed, T in [(9191, 129), (9292, 257)]:
        torch.manual_seed(seed)
        q, k, v, beta, g = _make_inputs(
            B=1, T=T, Hg=2, H=4, K=128, V=128, dtype=dtype, head_first=False
        )
        state = torch.randn(1, 4, 128, 128, device="cuda") * 0.125
        calls.append((q, k, v, g, beta, 128**-0.5, state, True))
        expected.append(compare(q, k, v, beta, g, state, True))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    outputs = []
    for stream, args in zip(streams, calls):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            outputs.append(opt.chunk_gated_delta_rule_fwd(*args))
    for stream in streams:
        stream.synchronize()
    for actual, ref in zip(outputs, expected):
        _assert_close(actual[1], ref[1], dtype)
        _assert_close(actual[3], ref[3], dtype, final_state=True)
        torch.testing.assert_close(actual[2], ref[2], atol=0.001, rtol=0.001)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_initial_state_without_final_output(dtype):
    torch.manual_seed(4444)
    q, k, v, beta, g = _make_inputs(
        B=1,
        T=257,
        Hg=2,
        H=4,
        K=128,
        V=128,
        dtype=dtype,
        head_first=False,
    )
    state = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float32) * 0.125
    compare(q, k, v, beta, g, state, False)


def test_hygon_tle_capability_gates(monkeypatch):
    from types import SimpleNamespace

    from flaggems_vllm import runtime

    wy_fast = importlib.import_module("flaggems_vllm.ops.FLA.wy_fast")

    # Import the module rather than the public function with the same name.
    public_module = importlib.import_module("flaggems_vllm.ops.chunk_gated_delta_rule")
    monkeypatch.setenv("FLAGGEMS_CHUNK_GDR_RECOMPUTE_TLE", "1")
    monkeypatch.setattr(wy_fast, "HAS_TLE_RECOMPUTE_W_U", True)
    assert not wy_fast._use_tle_recompute_w_u(None)
    assert not public_module._can_use_tle_chunk_gated_delta_rule(
        None, None, None, None, None, None, True, None
    )
    monkeypatch.setattr(runtime, "device", SimpleNamespace(vendor_name="nvidia"))
    assert wy_fast._use_tle_recompute_w_u(None)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("final", [False, True])
def test_b4_production_shape(dtype, final, monkeypatch):
    """Check every batch against native and the independent token recurrence."""
    monkeypatch.setenv("FLAGGEMS_HYGON_GDR_IMPL", "optimized")
    torch.manual_seed(42048)
    q, k, v, beta, g = _make_inputs(
        B=4, T=2048, Hg=16, H=16, K=128, V=128, dtype=dtype, head_first=False
    )
    assert opt.select_path(q, k, v, g, beta, None, None) == "gated_qk_fused_bv16_w4"
    compare(q, k, v, beta, g, final=final)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_b4_other_shapes_retain_native(dtype):
    """The production extension does not enable unmeasured B4 workloads."""
    torch.manual_seed(44129)
    q, k, v, beta, g = _make_inputs(
        B=4, T=129, Hg=4, H=8, K=128, V=128, dtype=dtype, head_first=False
    )
    assert opt.select_path(q, k, v, g, beta, None, None) == "native"
    compare(q, k, v, beta, g)
