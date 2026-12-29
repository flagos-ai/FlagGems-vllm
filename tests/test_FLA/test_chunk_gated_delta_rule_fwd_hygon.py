"""Check the Hygon implementation against the shared token-by-token reference."""

import inspect

import pytest
import torch

import flaggems_vllm

# CI may select this file alone. Collect skipped tests on other backends
# without importing kernels that require a HIP-enabled Triton build.
pytestmark = [
    pytest.mark.chunk_gated_delta_rule_fwd,
    pytest.mark.skipif(flaggems_vllm.vendor_name != "hygon", reason="targets Hygon"),
]

if flaggems_vllm.vendor_name == "hygon":
    from tests.test_FLA.test_chunk_gated_delta_rule import _assert_close, _make_inputs
    from tests.test_FLA.test_chunk_gated_delta_rule_fwd import (
        naive_chunk_gated_delta_rule_fwd,
    )


@pytest.fixture(autouse=True)
def hygon_paths(monkeypatch):
    """Observe the registered operator's path without bypassing dispatch."""
    module = inspect.getmodule(flaggems_vllm.chunk_gated_delta_rule_fwd)
    assert module is not None and hasattr(
        module, "select_path"
    ), "Expected the Hygon GDR implementation to be registered"
    select = module.select_path
    paths = []

    def checked_path(*args, **kwargs):
        path = select(*args, **kwargs)
        paths.append(path)
        assert path != "native", "Hygon GDR fast path expected"
        return path

    monkeypatch.setattr(module, "select_path", checked_path)
    yield paths
    assert paths, "Hygon GDR path selection was not called"


def _check_intermediates(result, k, g, beta):
    # The token recurrence does not return the local gate sums or KKT inverse.
    assert len(result) == 7
    sums, _, inverse, _, w, h, v_new = result
    assert w is None and h is None and v_new is None

    batch, tokens, heads = g.shape
    bt = 64
    assert inverse.shape == (batch, tokens, heads, bt)
    assert inverse.dtype == k.dtype
    pad = -tokens % bt

    def blocks(x):
        x = x.flatten(2)
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        return x.reshape(batch, -1, bt, heads, x.size(-1) // heads).transpose(2, 3)

    prefix = blocks(g).float().cumsum(3)
    expected = prefix.squeeze(-1).transpose(2, 3).reshape(batch, -1, heads)
    torch.testing.assert_close(
        sums, expected[:, :tokens].to(g.dtype), rtol=0.001, atol=0.001
    )
    # In each chunk A = (I + tril(diag(beta) K K^T * decay, -1))^-1.
    keys = blocks(k.repeat_interleave(heads // k.size(2), dim=2))
    weighted = (keys * blocks(beta)).to(k.dtype).float()
    gram = weighted @ keys.float().transpose(-1, -2)
    decay = (prefix - prefix.transpose(-1, -2)).exp()
    lower = (gram * decay).tril(-1)
    eye = torch.eye(bt, device=k.device, dtype=torch.float32)
    ref = torch.linalg.solve_triangular(
        lower, eye.expand_as(lower), upper=False, unitriangular=True
    )
    ref = ref.transpose(2, 3).reshape(batch, -1, heads, bt)
    torch.testing.assert_close(inverse.float(), ref[:, :tokens], rtol=0.001, atol=0.001)


def compare(q, k, v, beta, g, initial=None, final=True, scale=None):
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
    )
    frozen = [x.clone() for x in (q, k, v, g, beta)]
    state_before = initial.clone() if initial is not None else None
    ref, state = naive_chunk_gated_delta_rule_fwd(q, k, v, g, beta, scale, initial)
    b = flaggems_vllm.chunk_gated_delta_rule_fwd(**kw)
    _check_intermediates(b, k, g, beta)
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
@pytest.mark.parametrize("T", [65, 127, 129, 257])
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
def test_fp32_gate(dtype):
    torch.manual_seed(9000)
    q, k, v, beta, g = _make_inputs(
        B=1, T=129, Hg=2, H=4, K=128, V=128, dtype=dtype, head_first=False
    )
    state = torch.randn(1, 4, 128, 128, device="cuda") * 0.125
    compare(q, k, v, beta.float(), g.float(), state)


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
    ref, state = naive_chunk_gated_delta_rule_fwd(q, k, v, g, beta, 128**-0.5, None)
    b = flaggems_vllm.chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, 128**-0.5, None, True
    )
    for actual, expected in ((b[1], ref), (b[3], state)):
        torch.testing.assert_close(torch.isnan(actual), torch.isnan(expected))
        torch.testing.assert_close(
            actual.float(), expected, rtol=0.15, atol=0.15, equal_nan=True
        )
    # A NaN gate affects only its head and chunk. Q never enters the solve.
    affected = torch.zeros_like(g, dtype=torch.bool)
    if kind == "nan_gate":
        affected[0, :64, 0] = True
    torch.testing.assert_close(torch.isnan(b[0]), affected)
    affected[:, 0] = False
    torch.testing.assert_close(torch.isnan(b[2]).any(-1), affected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_b1_h16_scope(dtype, monkeypatch, hygon_paths):
    monkeypatch.setenv("FLAGGEMS_HYGON_GDR_IMPL", "optimized")
    torch.manual_seed(1616)
    q, k, v, beta, g = _make_inputs(
        B=1, T=257, Hg=4, H=16, K=128, V=128, dtype=dtype, head_first=False
    )
    initial = torch.randn(1, 16, 128, 128, device="cuda", dtype=torch.float32) * 0.125
    compare(q, k, v, beta, g, initial, True)
    assert hygon_paths == ["gated_qk_fused_bv16_w4"]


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
            outputs.append(flaggems_vllm.chunk_gated_delta_rule_fwd(*args))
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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("final", [False, True])
def test_b4_production_shape(dtype, final, monkeypatch, hygon_paths):
    """Check every batch against the independent token recurrence."""
    monkeypatch.setenv("FLAGGEMS_HYGON_GDR_IMPL", "optimized")
    torch.manual_seed(42048)
    q, k, v, beta, g = _make_inputs(
        B=4, T=2048, Hg=16, H=16, K=128, V=128, dtype=dtype, head_first=False
    )
    compare(q, k, v, beta, g, final=final)
    assert hygon_paths == ["gated_qk_fused_bv16_w4"]
