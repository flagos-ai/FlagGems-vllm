# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Validate MThreads MegaMHC against vLLM's MUSA provider."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import flaggems_vllm

GRAPH_TOKENS = (1, 2, 4, 8, 16, *range(24, 257, 8), *range(272, 513, 16))
EAGER_TOKENS = (1028, 2048, 3076, 3805, 4100, 12991, 13005, 13021, 16384)
CORE_TOKENS = (1, 24, 64, 128, 512, 1028, 2048, 3076, 16384)
FIXED_LIBRARY = "FLAGGEMS_MTHREADS_MEGAMHC_FIXED_LIB"
RANGE_LIBRARY = "FLAGGEMS_MTHREADS_MEGAMHC_RANGE_LIB"
_KERNEL_AUDIT_TOKENS = (1, 16, 24, 128, 464, 2048, 13021)
_PARAMS = (1e-6, 1e-6, 1e-6, 2.0, 20)


def musa_device():
    if flaggems_vllm.vendor_name != "mthreads":
        pytest.skip("MegaMHC test requires MThreads")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MegaMHC test requires a MUSA device")
    return torch.device("musa", torch.musa.current_device())


def library_variable(tokens):
    if tokens in (128, 256):
        return FIXED_LIBRARY
    if tokens > 64:
        return RANGE_LIBRARY
    return None


def native_operator():
    pytest.importorskip("vllm_musa.deepseek_v4_mhc")
    module = pytest.importorskip("vllm.model_executor.kernels.mhc")
    native = getattr(module, "mhc_fused_post_pre_tilelang", None)
    if native is None:
        pytest.skip("vLLM does not expose the MUSA MegaMHC baseline")
    return native


def make_inputs(tokens, device):
    generator = torch.Generator(device=device).manual_seed(20261111 + tokens)

    def randn(shape, dtype=torch.float32):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    comb = torch.rand((tokens, 4, 4), device=device, generator=generator)
    for _ in range(3):
        comb /= comb.sum(-1, keepdim=True)
        comb /= comb.sum(-2, keepdim=True)
    return (
        randn((tokens, 4096), torch.bfloat16),
        randn((tokens, 4, 4096), torch.bfloat16),
        randn((tokens, 4, 1)).sigmoid(),
        comb,
        randn((24, 16384)).mul_(1e-2),
        randn((3,)).mul_(0.1),
        randn((24,)).mul_(0.1),
        randn((4096,)).mul_(0.1).add_(1).bfloat16(),
    )


def run_native(native, inputs):
    return native(*inputs[:7], *_PARAMS, 1, 1, inputs[7], 1e-6)


def run_candidate(inputs, context, out=None, **kwargs):
    return flaggems_vllm.mega_mhc(
        *inputs[:7],
        *_PARAMS,
        norm_weight=inputs[7],
        context=context,
        out=out,
        **kwargs,
    )


def assert_outputs(actual, expected, tokens):
    assert len(actual) == len(expected) == 4
    shapes = ((tokens, 4, 4096), (tokens, 4, 1), (tokens, 4, 4), (tokens, 4096))
    dtypes = (torch.bfloat16, torch.float32, torch.float32, torch.bfloat16)
    tolerances = (2e-2, 2e-2, 3e-2, 3e-2)
    for output, reference, shape, dtype, tolerance in zip(
        actual, expected, shapes, dtypes, tolerances
    ):
        assert output.shape == shape and output.dtype == dtype
        assert output.device == reference.device and output.is_contiguous()
        assert torch.isfinite(output).all().item()
        torch.testing.assert_close(
            output.float(), reference.float(), atol=tolerance, rtol=tolerance
        )


def _require_case(tokens):
    device = musa_device()
    variable = library_variable(tokens)
    if variable is not None and not os.getenv(variable):
        pytest.skip(f"set {variable} to the compiled MegaMHC library")
    return device


def capture_graph(call, stream, calls=1):
    call()
    stream.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=stream):
        for _ in range(calls):
            outputs = call()
    return graph, outputs


@pytest.mark.megamhc
@pytest.mark.parametrize("variable", (FIXED_LIBRARY, RANGE_LIBRARY))
def test_megamhc_musa_library_loads_without_warmup(variable):
    musa_device()
    library = os.getenv(variable)
    if not library:
        pytest.skip(f"set {variable} to the compiled MegaMHC library")
    loader = "import ctypes\nimport sys\nctypes.CDLL(sys.argv[1])"
    result = subprocess.run(
        [sys.executable, "-c", loader, str(Path(library).resolve())],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.megamhc
@pytest.mark.parametrize("tokens", (*GRAPH_TOKENS, *EAGER_TOKENS))
def test_megamhc_musa_matrix(tokens, pytestconfig):
    if pytestconfig.getoption("--quick") and tokens not in CORE_TOKENS:
        pytest.skip("use the core MegaMHC matrix in quick mode")
    device = _require_case(tokens)
    native = native_operator()
    stream = torch.musa.Stream(device=device)
    with torch.musa.stream(stream):
        inputs = make_inputs(tokens, device)
        changed = (-inputs[0], -inputs[1], *inputs[2:])
        context = flaggems_vllm.create_mega_mhc_context(*inputs)
        expected = run_native(native, inputs)
        changed_expected = run_native(native, changed)
        assert_outputs(run_candidate(inputs, context), expected, tokens)
        assert_outputs(run_candidate(changed, context), changed_expected, tokens)

        if tokens in GRAPH_TOKENS:
            out = tuple(torch.empty_like(value) for value in expected)
            graph, actual = capture_graph(
                lambda: run_candidate(inputs, context, out=out), stream
            )
            assert all(value is supplied for value, supplied in zip(actual, out))
            graph.replay()
            assert_outputs(actual, expected, tokens)
            inputs[0].copy_(changed[0])
            inputs[1].copy_(changed[1])
            graph.replay()
            assert_outputs(actual, changed_expected, tokens)


def _assert_single_kernel(call, stream, activity):
    annotation = "megamhc_public_call"
    for _ in range(2):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, activity]
        ) as profile:
            with torch.profiler.record_function(annotation):
                outputs = call()
            stream.synchronize()
        names = [
            event.name
            for event in profile.events()
            if event.name != annotation
            and any(
                kind in str(event.device_type).upper()
                for kind in ("MUSA", "PRIVATEUSE1")
            )
        ]
        del outputs
        if names:
            break
    assert len(names) == 1, f"expected one device kernel, got {names}"


@pytest.mark.megamhc
@pytest.mark.parametrize("tokens", _KERNEL_AUDIT_TOKENS)
def test_megamhc_musa_single_kernel(tokens):
    device = _require_case(tokens)
    activities = torch.profiler.ProfilerActivity
    activity = next(
        (
            getattr(activities, name)
            for name in ("MUSA", "PRIVATEUSE1", "PrivateUse1")
            if hasattr(activities, name)
        ),
        None,
    )
    if activity is None:
        pytest.skip("torch_musa does not expose a device profiler activity")

    stream = torch.musa.Stream(device=device)
    with torch.musa.stream(stream):
        inputs = make_inputs(tokens, device)
        context = flaggems_vllm.create_mega_mhc_context(*inputs)

        def call():
            return run_candidate(inputs, context)

        call()
        stream.synchronize()
        _assert_single_kernel(call, stream, activity)
        if tokens in GRAPH_TOKENS:
            graph, outputs = capture_graph(call, stream)

            def replay():
                graph.replay()
                return outputs

            _assert_single_kernel(replay, stream, activity)


@pytest.mark.megamhc
@pytest.mark.parametrize("tokens", (0, 17))
def test_megamhc_musa_rejects_unsupported_tokens(tokens):
    inputs = make_inputs(tokens, musa_device())
    with pytest.raises(NotImplementedError):
        flaggems_vllm.create_mega_mhc_context(*inputs)


@pytest.mark.megamhc
def test_megamhc_musa_rejects_incompatible_arguments():
    device = musa_device()
    stream = torch.musa.Stream(device=device)
    inputs = make_inputs(1, device)
    torch.musa.synchronize()
    context = flaggems_vllm.create_mega_mhc_context(*inputs)
    actual = run_candidate(inputs, context)
    with pytest.raises(ValueError):
        run_candidate(inputs, context, out=(inputs[1], *actual[1:]))
    with torch.musa.stream(stream), pytest.raises(ValueError):
        run_candidate(inputs, context)
    with pytest.raises(NotImplementedError):
        run_candidate(inputs, context, n_splits=2)
    with pytest.raises(NotImplementedError):
        run_candidate((inputs[0].float(), *inputs[1:]), context)
    noncontiguous = inputs[1].transpose(1, 2).contiguous().transpose(1, 2)
    with pytest.raises(NotImplementedError):
        run_candidate((inputs[0], noncontiguous, *inputs[2:]), context)
    with pytest.raises(ValueError):
        run_candidate((*inputs[:4], inputs[4].clone(), *inputs[5:]), context)
