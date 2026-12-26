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

"""MegaMHC Shifted on Hygon BW1101, including both SGLang rounding contracts."""

import pytest
import torch

import flaggems_vllm as gems

from .conftest import QUICK_MODE
from .test_mhc_shifted_post_pre import (
    COLLAPSE_EPS,
    _ieee_fp32_matmul,
    _inputs,
    _norm_ref,
    _sinkhorn_normalize_ref,
)

pytestmark = pytest.mark.skipif(gems.vendor_name != "hygon", reason="requires Hygon")


@pytest.fixture(scope="module")
def shifted_modules():
    # Inspect backend wiring and cached launch state only. All numerical
    # calls in these tests use the public operator selected by FlagGems.
    from flaggems_vllm.runtime.backend._hygon.mega.megamhc_shifted import (  # noqa: flaggems_vllm_dispatch
        _host,
        api,
        kernel,
    )

    return api, kernel, _host


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_export(shifted_modules):
    from flaggems_vllm.runtime.backend._hygon.ops.mhc_shifted_post_pre import (  # noqa: flaggems_vllm_dispatch
        mhc_shifted_post_pre_sglang,
    )

    api, _, _ = shifted_modules
    assert gems.mega_mhc_shifted is api.mega_mhc_shifted
    assert mhc_shifted_post_pre_sglang is gems.mega_mhc_shifted
    assert gems.mhc_shifted_post_pre is not gems.mega_mhc_shifted


@pytest.fixture
def mega_mhc_shifted():
    if not torch.cuda.is_available() or (
        torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"
    ):
        pytest.skip("requires a Hygon gfx938 device")
    return gems.mega_mhc_shifted


def _sglang_inputs(n):
    args = _inputs(n, 5120)
    args.update(
        rms_eps=1e-20,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_eps=1e-20,
    )
    args["post_layer_mix"] = args["post_layer_mix"].squeeze(-1)
    return args


def _check_sglang(args, actual):
    # Emulate a single FP32 FMA round with double temporaries. The input
    # products involve one BF16 operand. HCU truncates the post to BF16.
    x, residual = args["x"], args["residual"]
    post, comb = args["post_layer_mix"].view(-1, 4, 1), args["comb_res_mix"]
    r = comb[:, 0, :, None] * residual[:, 0, None, :].float()
    r = (r.double() + post.double() * x[:, None, :].double()).float()
    for i in range(1, 4):
        r = (
            r.double() + comb[:, i, :, None].double() * residual[:, i, None, :].double()
        ).float()
    r = (r.view(torch.int32) >> 16).to(torch.int16).view(torch.bfloat16)
    torch.testing.assert_close(actual[0], r, rtol=0, atol=0)
    layer = sum(r[:, i].float() * args["pre_mix"][:, i, None] for i in range(4))
    normed = _norm_ref(layer.bfloat16(), args["norm_weight"], args["norm_eps"])
    torch.testing.assert_close(actual[3], normed, atol=COLLAPSE_EPS, rtol=COLLAPSE_EPS)
    z = r.flatten(1).float()
    with _ieee_fp32_matmul():
        mixes = z @ args["fn"].t()
    mixes *= torch.rsqrt(z.square().mean(-1, keepdim=True) + args["rms_eps"])
    scale, base = args["hc_scale"], args["hc_base"]
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + args["hc_pre_eps"]
    post = (
        torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8]) * args["hc_post_mult_value"]
    )
    comb = _sinkhorn_normalize_ref(
        (mixes[:, 8:] * scale[2] + base[8:]).view(-1, 4, 4),
        args["sinkhorn_repeat"],
        args["hc_sinkhorn_eps"],
    )
    for i, ref in [(1, post.unsqueeze(-1)), (2, comb), (4, pre)]:
        torch.testing.assert_close(actual[i], ref, atol=1e-4, rtol=1e-4)
    assert actual[5].shape == (0, 5120) and actual[5].dtype == x.dtype
    assert all(y.is_contiguous() and y.device == x.device for y in actual)


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize(
    "n",
    (
        [8, 32, 232]
        if QUICK_MODE
        else [
            1,
            2,
            3,
            4,
            5,
            7,
            8,
            9,
            12,
            16,
            17,
            24,
            32,
            33,
            113,
            120,
            232,
            256,
            257,
            512,
            513,
            1024,
        ]
    ),
)
def test_megamhc_shifted_fp32(mega_mhc_shifted, n):
    args = _sglang_inputs(n)
    result = mega_mhc_shifted(**args)
    _check_sglang(args, result)
    for first, second in zip(result, mega_mhc_shifted(**args)):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize(
    "n",
    (
        [8, 16, 128]
        if QUICK_MODE
        else [3, 8, 9, 16, 24, 31, 32, 33, 113, 127, 128, 617, 1024]
    ),
)
@pytest.mark.parametrize("mega_boundary", [False, True], ids=["split", "mega"])
def test_megamhc_shifted_native_boundary(mega_mhc_shifted, n, mega_boundary):
    """The same number of rows can use either native rounding contract."""
    native = pytest.importorskip("sglang.kernels.ops.layernorm.mhc")
    a = _sglang_inputs(n)
    x, r = a["x"], a["residual"]
    pre, post, comb = a["pre_mix"], a["post_layer_mix"], a["comb_res_mix"]
    fn, scale, base = a["fn"], a["hc_scale"], a["hc_base"]
    norm = a["norm_weight"]
    if mega_boundary:
        backend = native.hcu_mega_mhc_backend()
        if backend is None:
            pytest.skip("requires HCU Mega mHC")
        ref_r, ref_y, triplet = native.mhc_mega_boundary(
            x,
            r,
            pre,
            post,
            comb,
            fn,
            scale,
            base,
            norm,
            1e-20,
            1e-6,
            1e-20,
            20,
            fn_packed=backend.mega_mhc_prepare_fn(fn),
        )
    else:
        light = pytest.importorskip("lightop")
        mhc_post = pytest.importorskip("aiter.ops.mhc").mhc_post
        envs = pytest.importorskip("sglang.srt.environ").envs
        ref_r = torch.empty_like(r)
        mhc_post(ref_r, x, r, post, comb)
        y = native.hc_combine(ref_r.flatten(1), pre, 4, r.dtype)
        ref_y = torch.empty_like(y)
        light.op.rms_norm_opt(ref_y, y, norm, 1e-20)
        if envs.SGLANG_DSV4_HC_BF16X3_MIN_ROWS.get() <= n <= 65536:
            parts = light.split_bf16_hc_weight(fn)
            stats = light.hc_mix_stats_sinkhorn_bf16x3
        else:
            parts = light.split_tf32_hc_weight(fn)
            stats = light.hc_mix_stats_sinkhorn_deepgemm
        triplet = stats(ref_r.flatten(1), parts, scale, base, 20, 1e-20, 1e-6)

    result = mega_mhc_shifted(**a, mega_boundary=mega_boundary)
    ref_pre, ref_post, ref_comb = triplet
    assert result[0].dtype == ref_r.dtype
    assert torch.equal(result[0].view(torch.int16), ref_r.view(torch.int16))
    torch.testing.assert_close(result[3], ref_y, rtol=1e-2, atol=1e-2)
    for i, ref in [(1, ref_post.unsqueeze(-1)), (2, ref_comb), (4, ref_pre)]:
        torch.testing.assert_close(result[i], ref, rtol=1e-4, atol=1e-4)
    assert result[5].shape == (0, 5120) and result[5].dtype == x.dtype
    assert all(t.is_contiguous() and t.device == x.device for t in result)


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_rounding_cache_key(mega_mhc_shifted):
    # Halfway between BF16 values with an odd lower significand.
    a = _sglang_inputs(16)
    a["residual"].zero_()
    a["x"].fill_(1)
    a["post_layer_mix"].fill_(1 + 1.5 / 128)
    for mega in (False, True, False):
        updated = mega_mhc_shifted(**a, mega_boundary=mega)[0]
        assert torch.all(updated == 1 + (2 if mega else 1) / 128)

    with pytest.raises(TypeError):
        mega_mhc_shifted(**a, mega_boundary="False")


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("n", [4, 24] if QUICK_MODE else [1, 4, 8, 12, 24, 32])
def test_megamhc_shifted_graph(mega_mhc_shifted, n):
    from benchmark.base import do_bench_cudagraph

    args = _sglang_inputs(n)
    args["post_layer_mix"] = args["post_layer_mix"].unsqueeze(-1)
    captured = []

    def step():
        args["fn"].neg_()
        args["x"].add_(0.125)
        captured[:] = mega_mhc_shifted(**args)
        return tuple(captured)

    do_bench_cudagraph(step, replay_count=3, return_mode="mean")
    _check_sglang(args, captured)


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_contract(mega_mhc_shifted):
    args = _sglang_inputs(0)
    assert [tuple(v.shape) for v in mega_mhc_shifted(**args)] == [
        (0, 4, 5120),
        (0, 4, 1),
        (0, 4, 4),
        (0, 5120),
        (0, 4),
        (0, 5120),
    ]
    args = _sglang_inputs(8)
    for change in (
        dict(pre_mix=None),
        dict(norm_weight=None),
        dict(capture_aux=True),
        dict(reduce_results=True),
        dict(x=args["x"].float()),
    ):
        with pytest.raises(NotImplementedError):
            mega_mhc_shifted(**{**args, **change})
    with pytest.raises(ValueError):
        mega_mhc_shifted(**{**args, "fn": args["fn"].bfloat16()})


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("n", [4] if QUICK_MODE else [1, 4, 8, 16, 113, 617])
def test_megamhc_shifted_offset_views(mega_mhc_shifted, n):
    """Contiguous inputs may have a nonzero, non-vector-aligned offset."""
    args = _sglang_inputs(n)
    original = mega_mhc_shifted(**args)
    for name in (
        "x",
        "residual",
        "fn",
        "hc_base",
        "norm_weight",
        "pre_mix",
        "post_layer_mix",
        "comb_res_mix",
        "hc_scale",
    ):
        value = args[name]
        buf = value.new_empty((value.numel() + 1,))
        args[name] = buf[1:].view_as(value).copy_(value)
    for _ in range(2):
        result = mega_mhc_shifted(**args)
        _check_sglang(args, result)
        assert torch.equal(result[0].view(torch.int16), original[0].view(torch.int16))


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("n", [4, 16])
def test_megamhc_shifted_carried_pre(mega_mhc_shifted, n):
    # Changing only the carried pre changes the layer input. Neither the
    # residual nor the new mixes depend on this value.
    args = _sglang_inputs(n)
    first = mega_mhc_shifted(**args)
    first_layer = first[3].clone()
    args["pre_mix"] = args["pre_mix"].roll(1, dims=-1)
    second = mega_mhc_shifted(**args)
    _check_sglang(args, second)
    assert torch.equal(first[3], first_layer)
    assert not torch.equal(first[3], second[3])
    for i in (0, 1, 2, 4):
        assert torch.equal(first[i], second[i])
    for i in range(5):
        assert first[i].data_ptr() != second[i].data_ptr()


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("n", [4, 16] if QUICK_MODE else [1, 4, 8, 16, 32, 186])
def test_megamhc_shifted_no_tle(mega_mhc_shifted, monkeypatch, n, shifted_modules):
    api, _, _ = shifted_modules

    args = _sglang_inputs(n)
    monkeypatch.setattr(api, "_HAS_TLE_EXTRACT", False)
    _check_sglang(args, mega_mhc_shifted(**args))


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("n", [4, 16])
def test_megamhc_shifted_launch_hooks(mega_mhc_shifted, n):
    """A cached plan must pick up newly attached hooks and the current stream."""
    import triton

    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    hook = getattr(runtime, "launch_enter_hook", None)
    if not hasattr(hook, "add") or not hasattr(hook, "remove"):
        pytest.skip("requires Triton launch hook chains")
    args = _sglang_inputs(n)
    mega_mhc_shifted(**args)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    seen = []

    def observe(metadata):
        info = metadata.get()
        if "mega_mhc_shifted" in info["name"]:
            seen.append(info["stream"])

    hook.add(observe)
    try:
        with torch.cuda.stream(stream):
            out = mega_mhc_shifted(**args)
    finally:
        hook.remove(observe)
    torch.cuda.current_stream().wait_stream(stream)
    assert seen and all(stream_id == stream.cuda_stream for stream_id in seen)
    _check_sglang(args, out)


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("n", [4, 16])
def test_megamhc_shifted_cached_constants(mega_mhc_shifted, n):
    args = _sglang_inputs(n)
    for repeat, eps in ((20, 1e-20), (5, 0.25), (1, 0.01), (20, 1e-20)):
        args.update(sinkhorn_repeat=repeat, norm_eps=eps, hc_post_mult_value=1.0 + eps)
        _check_sglang(args, mega_mhc_shifted(**args))


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("n", [4] if QUICK_MODE else [1, 4, 8, 24])
def test_megamhc_shifted_independent_graphs(mega_mhc_shifted, n):
    """Two graphs using the same specialization must not retain each other's scratch."""
    reference_stream = torch.cuda.current_stream()
    cases = []
    for stage in range(2):
        args = _sglang_inputs(n)
        args["x"].add_(0.25 * stage)
        stream = torch.cuda.Stream()
        stream.wait_stream(reference_stream)
        with torch.cuda.stream(stream):
            for _ in range(3):
                mega_mhc_shifted(**args)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = mega_mhc_shifted(**args)
        cases.append((args, stream, graph, result))
    for _ in range(6):
        for i, (args, stream, graph, _) in enumerate(cases):
            with torch.cuda.stream(stream):
                args["x"].add_(0.125 if i else -0.125)
                args["pre_mix"].mul_(0.875)
                graph.replay()
    for args, stream, graph, result in cases:
        reference_stream.wait_stream(stream)
        _check_sglang(args, result)


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_runtime_rows(mega_mhc_shifted, shifted_modules):
    """Runtime row counts must not be exact-value keys in LibEntry or Triton."""
    _, kernel, _ = shifted_modules

    for entry in (
        kernel._mega_mhc_shifted_project_kernel,
        kernel._mega_mhc_shifted_mix_kernel,
    ):
        rows = next(p for p in entry.jit_function.params if p.name == "n")
        assert not rows.is_constexpr
        assert rows.do_not_specialize
        assert rows.num in entry.do_not_specialize_indices


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("mega_boundary", [False, True])
def test_megamhc_shifted_dynamic_grid(
    mega_mhc_shifted, monkeypatch, mega_boundary, shifted_modules
):
    """Reuse dynamic plans across more distinct row counts than the old cache held."""
    api, kernel, _ = shifted_modules

    capacity = 257
    rows = range(512, 512 + capacity)
    args = _sglang_inputs(rows[-1])
    tensor_names = ("x", "residual", "post_layer_mix", "comb_res_mix", "pre_mix")
    device = args["x"].device.index
    entries = (
        kernel._mega_mhc_shifted_post_norm_kernel,
        kernel._mega_mhc_shifted_project_kernel,
        kernel._mega_mhc_shifted_mix_kernel,
    )
    cache_before = sum(len(entry.kernel_cache[device]) for entry in entries)
    monkeypatch.setattr(api, "_PLANS", {})
    binds = []
    original = api._bind

    def bind(*params, **meta):
        binds.append(params[0])
        return original(*params, **meta)

    monkeypatch.setattr(api, "_bind", bind)
    expected = mega_mhc_shifted(**args, mega_boundary=mega_boundary)
    # Change N without changing the backing allocations or input addresses.
    # Include a change in projection grid size and another in alignment of N.
    for n in rows:
        batch = dict(args)
        for name in tensor_names:
            batch[name] = args[name][:n]
        value = mega_mhc_shifted(**batch, mega_boundary=mega_boundary)
        if n in (rows[0], 639, 640, 641, rows[-1]):
            assert torch.equal(
                value[0].view(torch.int16), expected[0][:n].view(torch.int16)
            )
            for i, tol in ((1, 1e-4), (2, 1e-4), (3, 1e-2), (4, 1e-4)):
                torch.testing.assert_close(
                    value[i], expected[i][:n], atol=tol, rtol=tol
                )
            assert value[5].shape == (0, 5120)
    cache_after = sum(len(entry.kernel_cache[device]) for entry in entries)
    assert cache_after - cache_before < capacity
    assert 0 < len(binds) < capacity
    first = len(binds)
    for n in rows:
        batch = dict(args)
        for name in tensor_names:
            batch[name] = args[name][:n]
        mega_mhc_shifted(**batch, mega_boundary=mega_boundary)
    assert len(binds) == first


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_graph_per_grid(mega_mhc_shifted):
    """Reusing an executable must preserve each graph's own grid and arguments."""
    src = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(src)
    graphs = []
    with torch.cuda.stream(stream):
        for n in (17, 24, 31, 32):
            args = _sglang_inputs(n)
            mega_mhc_shifted(**args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = mega_mhc_shifted(**args)
            graphs.append((args, graph, out))
        for args, graph, out in reversed(graphs):
            args["x"].add_(0.25)
            graph.replay()
            _check_sglang(args, out)
    src.wait_stream(stream)


def _match_mega_bits(actual, expected):
    for x, ref in zip(actual, expected):
        assert (x.dtype, x.shape, x.device, x.stride()) == (
            ref.dtype,
            ref.shape,
            ref.device,
            ref.stride(),
        )
        assert torch.equal(x.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.megamhc_shifted
@pytest.mark.parametrize("mega,rows", [(True, (16, 17)), (False, (617, 641))])
def test_megamhc_shifted_cpp_rebind(
    mega_mhc_shifted, monkeypatch, mega, rows, shifted_modules
):
    """A hot call must use the live pointers, N, tensor metadata and stream."""
    api, _, _host = shifted_modules

    if not _host.ENABLED or _host.extension() is None:
        pytest.skip("optional HCU host extension unavailable")
    monkeypatch.setattr(api, "_PLANS", {})
    a, b = (_sglang_inputs(n) for n in rows)
    b["fn"] = torch.nn.Parameter(b["fn"], requires_grad=False)
    b["post_layer_mix"] = b["post_layer_mix"].unsqueeze(-1)
    first = mega_mhc_shifted(**a, mega_boundary=mega)
    with monkeypatch.context() as disabled:
        disabled.setattr(_host, "ENABLED", False)
        expected = mega_mhc_shifted(**b, mega_boundary=mega)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = mega_mhc_shifted(**b, mega_boundary=mega)
        again = mega_mhc_shifted(**a, mega_boundary=mega)
    torch.cuda.current_stream().wait_stream(stream)
    (plan,) = api._PLANS.values()
    assert plan.submit.calls == 2
    assert (plan.project is None) == mega
    _match_mega_bits(result, expected)
    _match_mega_bits(again, first)
    for x, y in zip(first[:5], again[:5]):
        assert x.data_ptr() != y.data_ptr()

    # All these cases match the row count, numeric settings and schedule.
    # None may submit on the cached fast path.
    for changed, error in (
        ({"post_layer_mix": a["post_layer_mix"].reshape(4, -1)}, ValueError),
        ({"pre_mix": None}, NotImplementedError),
        ({"hc_scale": a["hc_scale"].bfloat16()}, ValueError),
        ({"hc_base": a["hc_base"].cpu()}, ValueError),
        ({"comb_res_mix": a["comb_res_mix"].transpose(1, 2)}, NotImplementedError),
    ):
        with pytest.raises(error):
            mega_mhc_shifted(**{**a, **changed}, mega_boundary=mega)
    assert plan.submit.calls == 2


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_cpp_capture(mega_mhc_shifted, monkeypatch, shifted_modules):
    api, _, _host = shifted_modules

    if not _host.ENABLED or _host.extension() is None:
        pytest.skip("optional HCU host extension unavailable")
    monkeypatch.setattr(api, "_PLANS", {})
    args = _sglang_inputs(16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = mega_mhc_shifted(**args)
        # First capture may not build a C++ extension. A later eligible
        # Eager hit must still bind the host plan.
        pre = torch.cuda.CUDAGraph()
        with torch.cuda.graph(pre, stream=stream):
            a = mega_mhc_shifted(**args)
        pre.replay()
        _match_mega_bits(a, expected)
        _match_mega_bits(mega_mhc_shifted(**args), expected)
        (plan,) = api._PLANS.values()
        assert plan.submit.calls == 1
        post = torch.cuda.CUDAGraph()
        with torch.cuda.graph(post, stream=stream):
            b = mega_mhc_shifted(**args)
        args["x"].add_(0.125)
        post.replay()
        assert plan.submit.calls == 1
        _match_mega_bits(mega_mhc_shifted(**args), b)
        assert plan.submit.calls == 2
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.megamhc_shifted
def test_megamhc_shifted_cpp_fallback(mega_mhc_shifted, monkeypatch, shifted_modules):
    api, _, _host = shifted_modules

    monkeypatch.setattr(api, "_PLANS", {})
    monkeypatch.setattr(_host, "ENABLED", True)
    monkeypatch.setattr(_host, "extension", lambda: None)
    args = _sglang_inputs(16)
    base = mega_mhc_shifted(**args)
    _match_mega_bits(mega_mhc_shifted(**args), base)
    ((key, plan),) = api._PLANS.items()
    assert plan.submit is None
    assert _host._abi(plan.post, _host._MIX) is None

    # Pre-submit rejection is safe. A driver error must propagate and
    # must never retry the same chain through the Triton runner.
    api._PLANS[key] = plan._replace(submit=lambda inputs: None)
    _match_mega_bits(mega_mhc_shifted(**args), base)

    def submit_error(inputs):
        raise RuntimeError("HIP submission error")

    api._PLANS[key] = plan._replace(submit=submit_error)
    with pytest.raises(RuntimeError, match="HIP submission error"):
        mega_mhc_shifted(**args)
