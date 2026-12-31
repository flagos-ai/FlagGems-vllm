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

"""MegaMHC tests for Hopper, Ascend, Enflame, Hygon, MThreads, T-Head, and MetaX."""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import os
import subprocess
import sys
import threading
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.nn.functional as F
import yaml

import flaggems_vllm
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc import (
    DEEPSEEK_V4_FLASH_PROFILE,
    MegaMHCContext,
    MegaMHCTensorBinding,
    MegaMHCWorkspace,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc import api as megamhc_api
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc import (
    factory as megamhc_factory,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc import mega_mhc
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc.factory import (
    _create_context_from_prepared,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc.tle import (
    prepared_launcher as prepared_launcher_module,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc.tle.dispatch import (
    EAGER_TOKENS,
    GRAPH_TOKENS,
)
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

pytestmark = pytest.mark.megamhc
CORE_TOKENS = (1, 24, 64, 128, 512, 1028, 2048, 3076, 16384)
COMPREHENSIVE_TOKENS = (*GRAPH_TOKENS, *EAGER_TOKENS)


def test_megamhc_registered_export():
    for package in (flaggems_vllm, flaggems_vllm.ops):
        if hasattr(flaggems_vllm, "mega_mhc"):
            assert package.megamhc is flaggems_vllm.mega_mhc
            assert callable(package.megamhc)
            assert package.__all__.count("megamhc") == 1
        else:
            assert not hasattr(package, "megamhc")
            assert "megamhc" not in package.__all__


def _is_hopper() -> bool:
    return (
        flaggems_vllm.vendor_name == "nvidia"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
    )


@pytest.mark.megamhc
@pytest.mark.skipif(
    not (_is_hopper() and has_triton_tle(3, 6, 0)),
    reason="requires Hopper with FlagTree TLE",
)
def test_megamhc_is_exported_on_hopper():
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops import (
        megamhc as hopper_megamhc,
    )

    assert flaggems_vllm.create_mega_mhc_context is (
        hopper_megamhc.create_mega_mhc_context
    )
    assert flaggems_vllm.mega_mhc is hopper_megamhc.mega_mhc


def _make_inputs(tokens: int, device="cuda"):
    generator = torch.Generator(device=device).manual_seed(20261111 + tokens)

    def randn(shape, dtype):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    comb = torch.rand((tokens, 4, 4), device=device, generator=generator)
    for _ in range(3):
        comb /= comb.sum(-1, keepdim=True)
        comb /= comb.sum(-2, keepdim=True)
    return {
        "x": randn((tokens, 4096), torch.bfloat16),
        "residual": randn((tokens, 4, 4096), torch.bfloat16),
        "post": randn((tokens, 4, 1), torch.float32).sigmoid(),
        "comb": comb,
        "fn": randn((24, 16384), torch.float32).mul_(1e-2),
        "scale": randn((3,), torch.float32).mul_(0.1),
        "base": randn((24,), torch.float32).mul_(0.1),
        "norm": randn((4096,), torch.float32).mul_(0.1).add_(1).bfloat16(),
    }


def _reference(inputs):
    x = inputs["x"]
    residual = inputs["residual"]
    post = inputs["post"]
    new_residual = x.float().unsqueeze(1) * post
    new_residual += torch.einsum("tij,tih->tjh", inputs["comb"], residual.float())
    new_residual = new_residual.bfloat16()
    backend = getattr(torch.backends, x.device.type, None)
    matmul = getattr(backend, "matmul", None)
    old_allow_tf32 = getattr(matmul, "allow_tf32", None)
    if old_allow_tf32 is not None:
        matmul.allow_tf32 = False
    try:
        mixes = new_residual.flatten(1).float() @ inputs["fn"].mT
    finally:
        if old_allow_tf32 is not None:
            matmul.allow_tf32 = old_allow_tf32
    mixes *= torch.rsqrt(
        new_residual.float().square().sum((1, 2)) / (4 * 4096) + 1e-6
    ).unsqueeze(1)
    scales = torch.cat(
        (
            inputs["scale"][0].expand(4),
            inputs["scale"][1].expand(4),
            inputs["scale"][2].expand(16),
        )
    )
    mixes = mixes * scales + inputs["base"]
    pre = mixes[:, :4].sigmoid().unsqueeze(2) + 1e-6
    new_post = (mixes[:, 4:8].sigmoid() * 2.0).unsqueeze(2)
    new_comb = mixes[:, 8:].view(-1, 4, 4).softmax(dim=-1) + 1e-6
    new_comb /= new_comb.sum(dim=-2, keepdim=True) + 1e-6
    for _ in range(19):
        new_comb /= new_comb.sum(dim=-1, keepdim=True) + 1e-6
        new_comb /= new_comb.sum(dim=-2, keepdim=True) + 1e-6
    norm_input = (new_residual.float() * pre).sum(dim=1).bfloat16().float()
    y = (
        norm_input
        * torch.rsqrt(norm_input.square().mean(1) + 1e-6).unsqueeze(1)
        * inputs["norm"].float()
    ).bfloat16()
    return new_residual, new_post, new_comb, y


def _relative_diff(actual, expected):
    actual = actual.double()
    expected = expected.double()
    denominator = (actual.square() + expected.square()).sum()
    if float(denominator) == 0.0:
        return 0.0
    return float(1.0 - 2.0 * (actual * expected).sum() / denominator)


def _run_gpu_case(inputs, context, *, out=None, n_splits=1):
    return flaggems_vllm.mega_mhc(
        inputs["x"],
        inputs["residual"],
        inputs["post"],
        inputs["comb"],
        inputs["fn"],
        inputs["scale"],
        inputs["base"],
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        n_splits,
        1,
        inputs["norm"],
        1e-6,
        context=context,
        out=out,
    )


def _assert_gpu_outputs(actual, expected):
    tolerances = (2e-2, 2e-2, 3e-2, 3e-2)
    for result, reference, tol in zip(actual, expected, tolerances, strict=True):
        assert result.shape == reference.shape
        assert result.dtype == reference.dtype
        assert result.device == reference.device
        assert torch.isfinite(result).all()
        if result.device.type == "musa":
            assert result.is_contiguous()
            torch.testing.assert_close(
                result.float(), reference.float(), atol=tol, rtol=tol
            )
        else:
            assert _relative_diff(result, reference) < 5e-5


@pytest.mark.megamhc
@pytest.mark.skipif(
    not (_is_hopper() and has_triton_tle(3, 6, 0)),
    reason="requires Hopper with FlagTree TLE",
)
def test_megamhc_mixed_token_contexts_are_accurate():
    cases = []
    for tokens in (1, 64, 512):
        inputs = _make_inputs(tokens)
        context = flaggems_vllm.create_mega_mhc_context(
            inputs["x"],
            inputs["residual"],
            inputs["post"],
            inputs["comb"],
            inputs["fn"],
            inputs["scale"],
            inputs["base"],
            inputs["norm"],
        )
        assert context.supported_tokens == frozenset({tokens})
        cases.append((inputs, context, _reference(inputs)))

    for inputs, context, expected in (*reversed(cases), *cases):
        actual = _run_gpu_case(inputs, context)
        torch.cuda.synchronize()
        _assert_gpu_outputs(actual, expected)


@pytest.mark.skipif(
    not (_is_hopper() and has_triton_tle(3, 6, 0)),
    reason="requires Hopper with FlagTree TLE",
)
@pytest.mark.parametrize("tokens", (*GRAPH_TOKENS, *EAGER_TOKENS))
def test_megamhc_production_matrix(tokens, pytestconfig):
    if pytestconfig.getoption("--quick", default=False):
        pytest.skip("full dispatch matrix requires a non-quick run")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        inputs = _make_inputs(tokens)
        context = flaggems_vllm.create_mega_mhc_context(*inputs.values())
        _assert_gpu_outputs(_run_gpu_case(inputs, context), _reference(inputs))

        if tokens in GRAPH_TOKENS:
            from cuda.bindings import driver

            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=stream):
                actual = _run_gpu_case(inputs, context)
            handle = driver.CUgraph(graph.raw_cuda_graph())
            status, _, node_count = driver.cuGraphGetNodes(handle)
            assert status == driver.CUresult.CUDA_SUCCESS
            assert node_count == 1
            status, (node,), _ = driver.cuGraphGetNodes(handle, node_count)
            assert status == driver.CUresult.CUDA_SUCCESS
            status, node_type = driver.cuGraphNodeGetType(node)
            assert status == driver.CUresult.CUDA_SUCCESS
            assert node_type == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
            for _ in range(2):
                inputs["x"].neg_()
                graph.replay()
                _assert_gpu_outputs(actual, _reference(inputs))
        else:
            for _ in range(2):
                inputs["x"].neg_()
                _assert_gpu_outputs(_run_gpu_case(inputs, context), _reference(inputs))


@pytest.mark.skipif(
    not (_is_hopper() and has_triton_tle(3, 6, 0)),
    reason="requires Hopper with FlagTree TLE",
)
def test_megamhc_independent_eager_streams(pytestconfig):
    if pytestconfig.getoption("--quick", default=False):
        pytest.skip("independent stream coverage requires a non-quick run")

    cases = []
    for tokens in (1028, 2048):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            inputs = _make_inputs(tokens)
            context = flaggems_vllm.create_mega_mhc_context(*inputs.values())
        cases.append((stream, inputs, context))

    outputs = []
    for stream, inputs, context in reversed(cases):
        with torch.cuda.stream(stream):
            outputs.append(_run_gpu_case(inputs, context))

    for (stream, inputs, _), actual in zip(reversed(cases), outputs, strict=True):
        with torch.cuda.stream(stream):
            _assert_gpu_outputs(actual, _reference(inputs))


def _require_mp31():
    if flaggems_vllm.vendor_name != "mthreads":
        pytest.skip("MegaMHC test requires MThreads")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MegaMHC test requires a MUSA device")
    device = torch.device("musa", torch.musa.current_device())
    if torch.musa.get_device_capability(device) != (3, 1):
        pytest.skip("MegaMHC requires MP31")
    return device


def _capture_musa_graph(call, stream, calls=1):
    call()
    stream.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=stream):
        for _ in range(calls):
            outputs = call()
    return graph, outputs


# Exercise both modes for the entire benchmark matrix and ragged tile sizes.
@pytest.mark.parametrize(
    "tokens",
    (
        *COMPREHENSIVE_TOKENS,
        3,
        6,
        7,
        9,
        10,
        11,
        17,
        20,
        21,
        63,
        65,
        129,
        161,
        353,
        511,
        513,
        1029,
        2880,
        2881,
        4101,
        5760,
        5761,
        6720,
        6721,
    ),
)
def test_megamhc_musa_matrix(tokens, pytestconfig):
    device = _require_mp31()
    if pytestconfig.getoption("--quick", default=False) and tokens not in (
        *CORE_TOKENS,
        16,
        5761,
    ):
        pytest.skip("use the core MegaMHC matrix in quick mode")
    stream = torch.musa.Stream(device=device)
    with torch.musa.stream(stream):
        inputs = _make_inputs(tokens, device)
        changed = dict(
            inputs,
            x=-inputs["x"],
            residual=-inputs["residual"],
            post=1.0 - inputs["post"],
            comb=inputs["comb"].transpose(1, 2).contiguous(),
        )
        context = flaggems_vllm.create_mega_mhc_context(*inputs.values())
        expected = _reference(inputs)
        changed_expected = _reference(changed)
        _assert_gpu_outputs(_run_gpu_case(inputs, context), expected)
        _assert_gpu_outputs(_run_gpu_case(changed, context), changed_expected)

        out = tuple(torch.empty_like(value) for value in expected)
        graph, actual = _capture_musa_graph(
            lambda: _run_gpu_case(inputs, context, out=out), stream
        )
        assert all(value is supplied for value, supplied in zip(actual, out))
        graph.replay()
        _assert_gpu_outputs(actual, expected)
        for key in ("x", "residual", "post", "comb"):
            inputs[key].copy_(changed[key])
        graph.replay()
        _assert_gpu_outputs(actual, changed_expected)


@pytest.mark.parametrize("tokens", (129, 513))
def test_megamhc_musa_graph_queue_wraparound(tokens):
    device = _require_mp31()
    stream = torch.musa.Stream(device=device)
    with torch.musa.stream(stream):
        # Include a partial tile and alternate both queues across replays.
        inputs = _make_inputs(tokens, device)
        context = flaggems_vllm.create_mega_mhc_context(*inputs.values())
        graph, actual = _capture_musa_graph(
            lambda: _run_gpu_case(inputs, context), stream, calls=3
        )
        partials, state = context._scratch
        splits = partials.shape[2]
        for boundary in (2**31, 0):
            # Start two invocations before a signed or unsigned wrap.
            state.zero_()
            state[:, 0].fill_(boundary - 2 * splits)
            for _ in range(3):
                inputs["fn"].neg_()
                inputs["residual"].neg_()
                graph.replay()
                _assert_gpu_outputs(actual, _reference(inputs))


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


@pytest.mark.parametrize("tokens", (1, 16, 24, 128, 464, 2048, 3076, 13021))
def test_megamhc_musa_single_kernel(tokens):
    device = _require_mp31()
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
        inputs = _make_inputs(tokens, device)
        context = flaggems_vllm.create_mega_mhc_context(*inputs.values())

        def call():
            return _run_gpu_case(inputs, context)

        call()
        stream.synchronize()
        _assert_single_kernel(call, stream, activity)
        graph, outputs = _capture_musa_graph(call, stream)

        def replay():
            graph.replay()
            return outputs

        _assert_single_kernel(replay, stream, activity)


@pytest.mark.parametrize(
    ("tokens", "override", "expected"),
    [
        (1, None, True),
        (8, None, True),
        (8, "0", None),
        (8, "1", None),
        (9, None, True),
        (10, None, True),
        (10, "0", None),
        (11, None, True),
        (20, None, True),
        (20, "1", None),
        (21, None, False),
        (512, None, False),
        (512, "1", False),
        (513, None, True),
        (513, "0", None),
        (513, "1", None),
        (896, None, True),
        (928, None, True),
        (1024, None, True),
        (1028, None, True),
        (1056, None, True),
    ],
)
def test_megamhc_musa_llc_option(monkeypatch, tokens, override, expected):
    inputs = _make_inputs(tokens, _require_mp31())
    from triton.runtime import JITFunction

    properties = SimpleNamespace(major=3, minor=1, multi_processor_count=60)
    monkeypatch.setattr(torch.musa, "get_device_properties", lambda device: properties)
    key = "TRITON_MUSA_ENABLE_LLC_OPT"
    if override is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, override)
    warmup = Mock()
    monkeypatch.setattr(JITFunction, "warmup", warmup)
    flaggems_vllm.create_mega_mhc_context(*inputs.values())
    warmup.assert_called_once()
    if expected is None:
        assert "enable_llc_opt" not in warmup.call_args.kwargs
    else:
        assert warmup.call_args.kwargs["enable_llc_opt"] is expected
    assert os.environ.get(key) == override


@pytest.mark.parametrize(
    ("sms", "grid"),
    [(29, (128,)), (30, (1, 10, 3)), (59, (1, 10, 3)), (60, (1, 10, 6))],
)
def test_megamhc_musa_vector_wave(monkeypatch, sms, grid):
    inputs = _make_inputs(10, _require_mp31())
    from triton.runtime import JITFunction

    properties = SimpleNamespace(major=3, minor=1, multi_processor_count=sms)
    monkeypatch.setattr(torch.musa, "get_device_properties", lambda device: properties)
    warmup = Mock()
    monkeypatch.setattr(JITFunction, "warmup", warmup)
    flaggems_vllm.create_mega_mhc_context(*inputs.values())
    warmup.assert_called_once()
    assert warmup.call_args.kwargs["grid"] == grid


@pytest.mark.parametrize(
    ("tokens", "splits", "group"),
    [
        (1152, 4, 2),
        (1153, 2, 4),
        (2304, 2, 4),
        (2305, 2, 1),
        (2688, 2, 1),
        (2689, 2, 4),
        (4576, 2, 4),
        (4608, 2, 2),
        (4609, 2, 1),
        (5377, 2, 2),
    ],
)
def test_megamhc_musa_projection_schedule(monkeypatch, tokens, splits, group):
    inputs = _make_inputs(tokens, _require_mp31())
    from triton.runtime import JITFunction

    # Use a different SM count to catch hard-coded S5000 wave boundaries.
    properties = SimpleNamespace(major=3, minor=1, multi_processor_count=24)
    monkeypatch.setattr(torch.musa, "get_device_properties", lambda device: properties)
    warmup = Mock()
    monkeypatch.setattr(JITFunction, "warmup", warmup)
    ctx = flaggems_vllm.create_mega_mhc_context(*inputs.values())
    warmup.assert_called_once()
    assert ctx._scratch[0].shape[2] == splits
    assert warmup.call_args.kwargs["grid"] == (((tokens + 31) // 32) * splits,)
    assert warmup.call_args.args[-1] == group


def test_megamhc_musa_rejects_empty_input():
    inputs = _make_inputs(0, _require_mp31())
    with pytest.raises(NotImplementedError):
        flaggems_vllm.create_mega_mhc_context(*inputs.values())


def test_megamhc_musa_rejects_incompatible_arguments():
    device = _require_mp31()
    inputs = _make_inputs(1, device)
    context = flaggems_vllm.create_mega_mhc_context(*inputs.values())
    actual = _run_gpu_case(inputs, context)
    with pytest.raises(ValueError):
        _run_gpu_case(inputs, context, out=(inputs["residual"], *actual[1:]))
    with pytest.raises(ValueError):
        _run_gpu_case(inputs, context, out=(*actual[:3], actual[0][:, 1, :]))
    with torch.musa.stream(torch.musa.Stream(device=device)), pytest.raises(ValueError):
        _run_gpu_case(inputs, context)
    with pytest.raises(NotImplementedError):
        _run_gpu_case(inputs, context, n_splits=2)
    with pytest.raises(NotImplementedError):
        _run_gpu_case(dict(inputs, x=inputs["x"].float()), context)
    noncontiguous = inputs["residual"].transpose(1, 2).contiguous().transpose(1, 2)
    with pytest.raises(NotImplementedError):
        _run_gpu_case(dict(inputs, residual=noncontiguous), context)
    with pytest.raises(ValueError):
        _run_gpu_case(dict(inputs, fn=inputs["fn"].clone()), context)


# Host-side context, binding, workspace, and fail-closed contract tests.


class _RecordingLauncher:
    def __init__(
        self,
        *,
        supported_tokens=frozenset({1}),
        device=torch.device("cpu"),
        stream_handle=None,
        dynamic_alignments=None,
        static_alignments=(16, 16, 16, 16),
    ):
        self.calls = []
        self.supported_tokens = supported_tokens
        self.device = device
        self.stream_handle = stream_handle
        self.owner_thread_id = threading.get_ident()
        self._dynamic_alignments = {token: (16,) * 8 for token in supported_tokens}
        if dynamic_alignments is not None:
            self._dynamic_alignments.update(dynamic_alignments)
        self.static_alignments = static_alignments

    def dynamic_alignments(self, tokens):
        return self._dynamic_alignments[tokens]

    def launch(self, *args):
        self.calls.append(args)


class _RaisingLauncher(_RecordingLauncher):
    def launch(self, *args):
        super().launch(*args)
        raise RuntimeError("synthetic launch failure")


class _PreparedLauncher:
    def __init__(
        self,
        token_count,
        static_bound_values,
        *,
        dynamic_alignments=(16,) * 8,
        static_alignments=(16,) * 4,
        device=torch.device("cpu"),
        stream_handle=None,
        owner_thread_id=None,
    ):
        self.token_count = token_count
        self.static_bound_values = static_bound_values
        self.static_bound_snapshots = tuple(
            MegaMHCTensorBinding.from_tensor(value) for value in static_bound_values
        )
        self.dynamic_alignments = dynamic_alignments
        self.static_alignments = static_alignments
        self.device = device
        self.stream_handle = stream_handle
        self.owner_thread_id = (
            threading.get_ident() if owner_thread_id is None else owner_thread_id
        )
        self.validation_calls = 0
        self.static_validation_calls = 0
        self.runs = []

    def validate_environment(self):
        self.validation_calls += 1

    def validate_static_bindings(self, values):
        self.static_validation_calls += 1
        if any(
            not snapshot.matches(value)
            for snapshot, value in zip(self.static_bound_snapshots, values, strict=True)
        ):
            raise RuntimeError("static bound value changed after launcher preparation")

    def run_trusted(self, dynamic_values):
        self.runs.append(tuple(dynamic_values))


def _make_case(
    *,
    tokens=1,
    supported_tokens=None,
    profile=DEEPSEEK_V4_FLASH_PROFILE,
    stream_handle=None,
    launcher=None,
    trusted_fast_path=False,
):
    hidden = DEEPSEEK_V4_FLASH_PROFILE.hidden_size
    streams = DEEPSEEK_V4_FLASH_PROFILE.residual_streams
    projection_outputs = DEEPSEEK_V4_FLASH_PROFILE.projection_outputs
    tensors = {
        "x": torch.empty((tokens, hidden), dtype=torch.bfloat16),
        "residual": torch.empty((tokens, streams, hidden), dtype=torch.bfloat16),
        "post_layer_mix": torch.empty((tokens, streams, 1), dtype=torch.float32),
        "comb_res_mix": torch.empty((tokens, streams, streams), dtype=torch.float32),
        "fn": torch.empty((projection_outputs, streams * hidden), dtype=torch.float32),
        "hc_scale": torch.empty((3,), dtype=torch.float32),
        "hc_base": torch.empty((projection_outputs,), dtype=torch.float32),
        "norm_weight": torch.empty((hidden,), dtype=torch.bfloat16),
    }
    launcher = (
        _RecordingLauncher(
            supported_tokens=frozenset(
                {tokens} if supported_tokens is None else supported_tokens
            ),
            stream_handle=stream_handle,
        )
        if launcher is None
        else launcher
    )
    workspace = MegaMHCWorkspace(
        device=torch.device("cpu"),
        stream_handle=stream_handle,
        state={"sentinel": object()},
    )
    context = MegaMHCContext.bind(
        profile=profile,
        fn=tensors["fn"],
        hc_scale=tensors["hc_scale"],
        hc_base=tensors["hc_base"],
        norm_weight=tensors["norm_weight"],
        workspace=workspace,
        launcher=launcher,
        trusted_fast_path=trusted_fast_path,
    )
    return tensors, context, launcher


def _invoke(tensors, context, **overrides):
    arguments = {
        **tensors,
        "rms_eps": 1e-6,
        "hc_pre_eps": 1e-6,
        "hc_sinkhorn_eps": 1e-6,
        "hc_post_mult_value": 2.0,
        "sinkhorn_repeat": 20,
        "n_splits": 1,
        "tile_n": 1,
        "norm_eps": 1e-6,
        "context": context,
    }
    arguments.update(overrides)
    return mega_mhc(**arguments)


def _make_outputs(tensors):
    return (
        torch.empty_like(tensors["residual"]),
        torch.empty_like(tensors["post_layer_mix"]),
        torch.empty_like(tensors["comb_res_mix"]),
        torch.empty_like(tensors["x"]),
    )


def _static_values(tensors):
    return (
        tensors["fn"],
        tensors["hc_scale"],
        tensors["hc_base"],
        tensors["norm_weight"],
    )


def test_out_none_allocates_contract_and_enqueues_once():
    tensors, context, launcher = _make_case()

    outputs = _invoke(tensors, context)

    assert len(launcher.calls) == 1
    launch = launcher.calls[0]
    assert launch[0] is context.workspace
    expected_inputs = (
        tensors["x"],
        tensors["residual"],
        tensors["post_layer_mix"],
        tensors["comb_res_mix"],
    )
    assert all(
        actual is expected for actual, expected in zip(launch[1:5], expected_inputs)
    )
    assert all(actual is expected for actual, expected in zip(launch[5:], outputs))
    assert tuple(outputs[0].shape) == tuple(tensors["residual"].shape)
    assert outputs[0].dtype == torch.bfloat16
    assert tuple(outputs[1].shape) == (1, 4, 1)
    assert outputs[1].dtype == torch.float32
    assert tuple(outputs[2].shape) == (1, 4, 4)
    assert outputs[2].dtype == torch.float32
    assert tuple(outputs[3].shape) == tuple(tensors["x"].shape)
    assert outputs[3].dtype == torch.bfloat16


def test_supplied_out_is_returned_and_enqueued_once():
    tensors, context, launcher = _make_case()
    supplied = _make_outputs(tensors)

    outputs = _invoke(tensors, context, out=supplied)

    assert outputs is supplied
    assert len(launcher.calls) == 1
    assert all(
        actual is expected for actual, expected in zip(launcher.calls[0][5:], supplied)
    )


def test_trusted_fast_path_rejects_changed_static_object():
    tensors, context, launcher = _make_case(trusted_fast_path=True)

    with pytest.raises(RuntimeError, match="static tensor object changed"):
        _invoke(tensors, context, fn=tensors["fn"].clone())

    assert launcher.calls == []


def test_trusted_fast_path_rejects_same_object_with_rebound_storage():
    tensors, context, launcher = _make_case(trusted_fast_path=True)
    replacement = torch.empty_like(tensors["fn"])
    tensors["fn"].set_(replacement)

    with pytest.raises(RuntimeError, match="storage/pointer contract changed"):
        _invoke(tensors, context)

    assert launcher.calls == []


def test_trusted_fast_path_rejects_same_object_with_resized_layout():
    tensors, context, launcher = _make_case(trusted_fast_path=True)
    tensors["hc_base"].resize_(12, 2)

    with pytest.raises(RuntimeError, match="storage/pointer contract changed"):
        _invoke(tensors, context)

    assert launcher.calls == []


def test_trusted_fast_path_allows_static_content_update_without_rebinding():
    tensors, context, launcher = _make_case(trusted_fast_path=True)
    original_pointer = tensors["hc_base"].data_ptr()
    tensors["hc_base"].copy_(torch.ones_like(tensors["hc_base"]))

    _invoke(tensors, context)

    assert tensors["hc_base"].data_ptr() == original_pointer
    assert len(launcher.calls) == 1


def test_trusted_fast_path_rejects_dynamic_tensor_abi_mismatch():
    tensors, context, launcher = _make_case(trusted_fast_path=True)
    hidden = DEEPSEEK_V4_FLASH_PROFILE.hidden_size

    with pytest.raises(NotImplementedError, match="x.shape"):
        _invoke(
            tensors,
            context,
            x=torch.empty((1, hidden // 2), dtype=torch.bfloat16),
        )
    with pytest.raises(NotImplementedError, match="x.dtype"):
        _invoke(tensors, context, x=tensors["x"].float())
    with pytest.raises(NotImplementedError, match="residual.dtype"):
        _invoke(tensors, context, residual=tensors["residual"].float())
    with pytest.raises(NotImplementedError, match="post_layer_mix.shape"):
        _invoke(
            tensors,
            context,
            post_layer_mix=torch.empty((1, 4, 2), dtype=torch.float32),
        )
    with pytest.raises(NotImplementedError, match="comb_res_mix.dtype"):
        _invoke(tensors, context, comb_res_mix=tensors["comb_res_mix"].bfloat16())

    assert launcher.calls == []


def test_trusted_fast_path_rejects_dynamic_layout_mismatch():
    tensors, context, launcher = _make_case(tokens=2, trusted_fast_path=True)
    hidden = DEEPSEEK_V4_FLASH_PROFILE.hidden_size
    noncontiguous_x = torch.empty((hidden, 2), dtype=torch.bfloat16).t()
    assert not noncontiguous_x.is_contiguous()

    with pytest.raises(NotImplementedError, match="x must be contiguous"):
        _invoke(tensors, context, x=noncontiguous_x)

    offset_storage = torch.empty((2 * hidden + 8,), dtype=torch.bfloat16)
    offset_x = offset_storage[8:].view(2, hidden)
    assert offset_x.is_contiguous()
    assert offset_x.storage_offset() == 8
    assert offset_x.data_ptr() % 16 == 0
    with pytest.raises(NotImplementedError, match="storage_offset"):
        _invoke(tensors, context, x=offset_x)

    misaligned_buffer = bytearray(2 * hidden * 2 + 2)
    misaligned_x = torch.frombuffer(
        misaligned_buffer,
        dtype=torch.bfloat16,
        count=2 * hidden,
        offset=2,
    ).view(2, hidden)
    assert misaligned_x.storage_offset() == 0
    assert misaligned_x.data_ptr() % 16 != 0
    with pytest.raises(NotImplementedError, match="aligned"):
        _invoke(tensors, context, x=misaligned_x)

    assert launcher.calls == []


def test_context_rejects_calls_from_a_different_host_thread():
    tensors, context, launcher = _make_case(trusted_fast_path=True)
    errors = []

    def invoke_from_other_thread():
        try:
            _invoke(tensors, context)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    thread = threading.Thread(target=invoke_from_other_thread)
    thread.start()
    thread.join()

    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "different host thread" in str(errors[0])
    assert launcher.calls == []


def test_trusted_fast_path_still_validates_supplied_outputs():
    tensors, context, launcher = _make_case(trusted_fast_path=True)
    outputs = list(_make_outputs(tensors))
    outputs[3] = torch.empty(tensors["x"].shape, dtype=torch.float32)

    with pytest.raises(ValueError, match="y_bf16.dtype"):
        _invoke(tensors, context, out=tuple(outputs))

    assert launcher.calls == []


def test_trusted_fast_path_rejects_offset_supplied_output():
    tensors, context, launcher = _make_case(trusted_fast_path=True)
    outputs = list(_make_outputs(tensors))
    hidden = DEEPSEEK_V4_FLASH_PROFILE.hidden_size
    offset_storage = torch.empty((hidden + 8,), dtype=torch.bfloat16)
    outputs[3] = offset_storage[8:].view(1, hidden)
    assert outputs[3].is_contiguous()
    assert outputs[3].storage_offset() == 8

    with pytest.raises(ValueError, match="storage_offset"):
        _invoke(tensors, context, out=tuple(outputs))

    misaligned_buffer = bytearray(hidden * 2 + 2)
    outputs[3] = torch.frombuffer(
        misaligned_buffer,
        dtype=torch.bfloat16,
        count=hidden,
        offset=2,
    ).view(1, hidden)
    assert outputs[3].storage_offset() == 0
    assert outputs[3].data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="aligned"):
        _invoke(tensors, context, out=tuple(outputs))

    assert launcher.calls == []


def test_trusted_context_validates_static_contract_at_bind():
    tensors, _, launcher = _make_case()
    workspace = MegaMHCWorkspace(
        device=torch.device("cpu"), stream_handle=None, state={}
    )

    with pytest.raises(NotImplementedError, match="norm_weight.dtype"):
        MegaMHCContext.bind(
            profile=DEEPSEEK_V4_FLASH_PROFILE,
            fn=tensors["fn"],
            hc_scale=tensors["hc_scale"],
            hc_base=tensors["hc_base"],
            norm_weight=tensors["norm_weight"].float(),
            workspace=workspace,
            launcher=launcher,
            trusted_fast_path=True,
        )


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"n_splits": 2}, "n_splits"),
        ({"n_splits": 1.5}, "n_splits"),
        ({"tile_n": 2}, "tile_n"),
        ({"tile_n": 1.5}, "tile_n"),
        ({"sinkhorn_repeat": 19}, "sinkhorn_repeat"),
        ({"sinkhorn_repeat": 20.5}, "sinkhorn_repeat"),
        ({"hc_pre_eps": 1e-5}, "hc_pre_eps"),
    ],
)
def test_unsupported_numerical_contract_is_explicit(override, message):
    tensors, context, launcher = _make_case()

    with pytest.raises(NotImplementedError, match=message):
        _invoke(tensors, context, **override)

    assert launcher.calls == []


def test_unsupported_token_specialization_is_explicit():
    tensors, context, launcher = _make_case(tokens=2, supported_tokens=frozenset({1}))

    with pytest.raises(NotImplementedError, match="T=2"):
        _invoke(tensors, context)

    assert launcher.calls == []


def test_unsupported_profile_is_explicit():
    other_profile = replace(
        DEEPSEEK_V4_FLASH_PROFILE, model_revision="different-revision"
    )
    with pytest.raises(NotImplementedError, match="DeepSeek-V4-Flash"):
        _make_case(profile=other_profile)


def test_autograd_inputs_are_not_silently_detached():
    tensors, context, launcher = _make_case()
    grad_x = tensors["x"].clone().requires_grad_(True)

    with pytest.raises(NotImplementedError, match="must not require gradients"):
        _invoke(tensors, context, x=grad_x)

    assert launcher.calls == []


def test_poisoned_workspace_is_never_reused():
    tensors, context, launcher = _make_case()
    context.workspace.poisoned = True

    with pytest.raises(RuntimeError, match="workspace is poisoned"):
        _invoke(tensors, context)

    assert launcher.calls == []


def test_non_cuda_workspace_rejects_cuda_stream_handle():
    with pytest.raises(ValueError, match="non-CUDA"):
        _make_case(stream_handle=1234)


def test_supplied_out_must_be_a_four_tensor_tuple():
    tensors, context, launcher = _make_case()

    with pytest.raises(TypeError, match="tuple"):
        _invoke(tensors, context, out=list(_make_outputs(tensors)))
    with pytest.raises(ValueError, match="exactly four"):
        _invoke(tensors, context, out=_make_outputs(tensors)[:3])

    assert launcher.calls == []


def test_supplied_outputs_must_not_alias_inputs():
    tensors, context, launcher = _make_case()
    outputs = list(_make_outputs(tensors))
    outputs[3] = tensors["x"]

    with pytest.raises(ValueError, match="must not alias"):
        _invoke(tensors, context, out=tuple(outputs))

    assert launcher.calls == []


def test_supplied_outputs_must_not_share_storage():
    tensors, context, launcher = _make_case()
    outputs = list(_make_outputs(tensors))
    shared = torch.empty((16,), dtype=torch.float32)
    outputs[1] = shared[:4].view(1, 4, 1)
    outputs[2] = shared.view(1, 4, 4)

    with pytest.raises(ValueError, match="must not share storage"):
        _invoke(tensors, context, out=tuple(outputs))

    assert launcher.calls == []


def test_synchronous_launch_failure_poisons_workspace():
    failing_launcher = _RaisingLauncher()
    tensors, context, _ = _make_case(launcher=failing_launcher)

    with pytest.raises(RuntimeError, match="synthetic launch failure"):
        _invoke(tensors, context)

    assert len(failing_launcher.calls) == 1
    assert context.workspace.poisoned
    with pytest.raises(RuntimeError, match="workspace is poisoned"):
        _invoke(tensors, context)
    assert len(failing_launcher.calls) == 1


def test_workspace_rejects_different_current_cuda_device(monkeypatch):
    device = torch.device("cuda", 2)
    if device.type != "cuda":
        # Some accelerator plugins redirect torch.device("cuda") at import.
        device = SimpleNamespace(type="cuda", index=2)
    workspace = MegaMHCWorkspace(device=device, stream_handle=0xABC, state={})
    context = SimpleNamespace(
        workspace=workspace,
        owner_thread_id=threading.get_ident(),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    def unexpected_stream_query(_device):
        raise AssertionError("stream must not be queried on the wrong current device")

    monkeypatch.setattr(torch.cuda, "current_stream", unexpected_stream_query)
    with pytest.raises(RuntimeError, match="different CUDA device"):
        megamhc_api._validate_workspace(context)


def test_context_requires_at_least_one_compiled_token_specialization():
    tensors, _, _ = _make_case()
    launcher = _RecordingLauncher(supported_tokens=frozenset())
    workspace = MegaMHCWorkspace(
        device=torch.device("cpu"), stream_handle=None, state={}
    )

    with pytest.raises(ValueError, match="supported_tokens"):
        MegaMHCContext.bind(
            profile=DEEPSEEK_V4_FLASH_PROFILE,
            fn=tensors["fn"],
            hc_scale=tensors["hc_scale"],
            hc_base=tensors["hc_base"],
            norm_weight=tensors["norm_weight"],
            workspace=workspace,
            launcher=launcher,
        )


def test_context_rejects_nonpositive_token_specializations():
    tensors, _, _ = _make_case()
    launcher = _RecordingLauncher(supported_tokens=frozenset({0, 1}))
    workspace = MegaMHCWorkspace(
        device=torch.device("cpu"), stream_handle=None, state={}
    )

    with pytest.raises(ValueError, match="positive"):
        MegaMHCContext.bind(
            profile=DEEPSEEK_V4_FLASH_PROFILE,
            fn=tensors["fn"],
            hc_scale=tensors["hc_scale"],
            hc_base=tensors["hc_base"],
            norm_weight=tensors["norm_weight"],
            workspace=workspace,
            launcher=launcher,
        )


def test_context_rejects_fractional_token_specializations():
    tensors, _, _ = _make_case()
    launcher = _RecordingLauncher(supported_tokens=frozenset({1.5}))
    workspace = MegaMHCWorkspace(
        device=torch.device("cpu"), stream_handle=None, state={}
    )

    with pytest.raises(TypeError, match="exact integers"):
        MegaMHCContext.bind(
            profile=DEEPSEEK_V4_FLASH_PROFILE,
            fn=tensors["fn"],
            hc_scale=tensors["hc_scale"],
            hc_base=tensors["hc_base"],
            norm_weight=tensors["norm_weight"],
            workspace=workspace,
            launcher=launcher,
        )


def test_factory_derives_token_and_dispatches_exact_prepared_launcher():
    tensors, _, _ = _make_case()
    static_values = _static_values(tensors)
    prepared = _PreparedLauncher(1, static_values)
    context = _create_context_from_prepared(*static_values, prepared)

    assert context.supported_tokens == frozenset({1})
    assert context.launcher.dynamic_alignments(1) == (16,) * 8
    assert context.launcher.static_alignments == (16,) * 4
    assert prepared.validation_calls == 1
    assert prepared.static_validation_calls == 1
    _invoke(tensors, context)
    assert len(prepared.runs) == 1


def test_factory_rejects_launcher_bound_to_different_static_tensor():
    tensors, _, _ = _make_case()
    static_values = _static_values(tensors)
    rebound_values = (tensors["fn"].clone(), *static_values[1:])
    prepared = _PreparedLauncher(1, rebound_values)

    with pytest.raises(RuntimeError, match="different static tensors"):
        _create_context_from_prepared(*static_values, prepared)


def test_factory_rejects_static_storage_rebind_after_launcher_preparation():
    tensors, _, _ = _make_case()
    static_values = _static_values(tensors)
    prepared = _PreparedLauncher(1, static_values)
    replacement = tensors["fn"].clone()
    tensors["fn"].set_(replacement)

    with pytest.raises(RuntimeError, match="changed after launcher preparation"):
        _create_context_from_prepared(*static_values, prepared)


def test_factory_rejects_wrong_owner_and_invalid_alignment_contracts():
    tensors, _, _ = _make_case()
    static_values = _static_values(tensors)
    wrong_owner = _PreparedLauncher(
        1, static_values, owner_thread_id=threading.get_ident() + 1
    )
    with pytest.raises(RuntimeError, match="different host thread"):
        _create_context_from_prepared(*static_values, wrong_owner)

    invalid_alignment = _PreparedLauncher(
        1, static_values, dynamic_alignments=(16,) * 7 + (3,)
    )
    with pytest.raises(ValueError, match="powers of two"):
        _create_context_from_prepared(*static_values, invalid_alignment)


def test_factory_missing_token_is_explicit():
    tensors, _, _ = _make_case(tokens=2)
    static_values = _static_values(tensors)
    prepared = _PreparedLauncher(1, static_values)
    context = _create_context_from_prepared(*static_values, prepared)
    with pytest.raises(NotImplementedError, match="T=2"):
        _invoke(tensors, context)
    assert prepared.runs == []


@pytest.fixture
def prepared_launch_case(monkeypatch):
    """Exercise the real preparation path without a CUDA driver or JIT."""
    monkeypatch.delenv("FLAGTREE_LITE_DIST", raising=False)
    distributed = SimpleNamespace()
    monkeypatch.setitem(
        sys.modules, "triton.runtime", SimpleNamespace(_distributed=distributed)
    )
    driver = Mock()
    driver.active.get_current_device.return_value = 0
    monkeypatch.setitem(
        sys.modules, "triton.runtime.driver", SimpleNamespace(driver=driver)
    )

    compiled = MagicMock(spec=["metadata", "__getitem__"], metadata=SimpleNamespace())
    values = tuple(torch.empty(1, device="cpu") for _ in range(12))
    bound = {f"arg{i}": value for i, value in enumerate(values)}
    specialization = [("*fp32", 16)] * len(values)
    binder = Mock(return_value=(bound, specialization, {}))
    jit = SimpleNamespace(
        warmup=Mock(return_value=compiled),
        device_caches={0: (None, None, None, None, binder)},
    )
    spec = prepared_launcher_module.LaunchSpec(
        jit_function=jit,
        grid=(1,),
        args=values,
        kwargs={},
        token_count=1,
        dynamic_bound_indices=tuple(range(8)),
        dynamic_values=values[:8],
        dynamic_alignments=(16,) * 8,
        static_bound_indices=tuple(range(8, 12)),
        static_bound_values=values[8:],
        static_bound_alignments=(16,) * 4,
    )
    return distributed, spec, compiled, bound, specialization


@pytest.mark.parametrize("api", ["remote", "node", "both"])
def test_prepared_launch_uses_flagtree_binding_validator(prepared_launch_case, api):
    distributed, spec, compiled, bound, specialization = prepared_launch_case
    remote, node = Mock(), Mock()
    if api != "node":
        distributed.validate_remote_launch_bindings = remote
    if api != "remote":
        distributed.validate_node_launch_bindings = node

    prepared_launcher_module.prepare_launch_spec(spec)
    selected, unused = (node, remote) if api == "node" else (remote, node)
    selected.assert_called_once_with(compiled, bound, specialization)
    unused.assert_not_called()
    compiled.__getitem__.assert_called_once_with((1, 1, 1))


def test_prepared_launch_requires_binding_validator(prepared_launch_case):
    distributed, spec, *_ = prepared_launch_case
    distributed.validate_remote_launch_bindings = None
    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match="validate_remote_launch_bindings",
    ):
        prepared_launcher_module.prepare_launch_spec(spec)
    spec.jit_function.warmup.assert_not_called()


def test_prepared_launch_propagates_validation_failure(prepared_launch_case):
    distributed, spec, compiled, *_ = prepared_launch_case
    distributed.validate_remote_launch_bindings = Mock(
        side_effect=ValueError("invalid binding")
    )
    distributed.validate_node_launch_bindings = Mock()
    with pytest.raises(ValueError, match="invalid binding"):
        prepared_launcher_module.prepare_launch_spec(spec)
    distributed.validate_node_launch_bindings.assert_not_called()
    compiled.__getitem__.assert_not_called()


@pytest.mark.parametrize(("remote", "node"), [("binding", ""), ("", "binding")])
def test_prepared_launch_rejects_bound_buffers(prepared_launch_case, remote, node):
    distributed, spec, compiled, *_ = prepared_launch_case
    distributed.validate_remote_launch_bindings = Mock()
    compiled.metadata.tle_remote_buffer_bindings = remote
    compiled.metadata.tle_node_buffer_bindings = node
    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match="TLE remote or node bindings",
    ):
        prepared_launcher_module.prepare_launch_spec(spec)
    compiled.__getitem__.assert_not_called()


def _compiled_for_admission(
    *,
    num_warps=20,
    shared=0,
    cluster_dims=(1, 1, 1),
    launch_cooperative_grid=False,
    num_ctas=1,
):
    return SimpleNamespace(
        metadata=SimpleNamespace(
            num_warps=num_warps,
            shared=shared,
            cluster_dims=cluster_dims,
            launch_cooperative_grid=launch_cooperative_grid,
            num_ctas=num_ctas,
        )
    )


def _spec_for_admission(
    *,
    cooperative=False,
    cluster_dims=None,
):
    kwargs = {"num_ctas": 1}
    if cooperative:
        kwargs["launch_cooperative_grid"] = True
    if cluster_dims is not None:
        kwargs["cluster_dims"] = cluster_dims
    return SimpleNamespace(
        kwargs=kwargs,
        label="host-admission-test",
        requires_full_grid_residency=cooperative,
    )


def test_cooperative_full_grid_admission_accepts_exact_resident_capacity():
    occupancy_queries = []
    compiled = _compiled_for_admission(
        num_warps=20, shared=24576, launch_cooperative_grid=True
    )
    runtime = SimpleNamespace(
        cooperative_launch_supported=lambda device: device == 2,
        device_properties=lambda device: {"multiprocessor_count": 132},
        active_blocks_per_sm=lambda kernel, threads, shared: (
            occupancy_queries.append((kernel, threads, shared)) or 2
        ),
    )

    admission = prepared_launcher_module._admit_cooperative_grid(
        _spec_for_admission(cooperative=True),
        compiled,
        (264, 1, 1),
        runtime,
        2,
    )

    assert admission == prepared_launcher_module.CooperativeGridAdmission(
        grid_ctas=264,
        active_blocks_per_sm=2,
        multiprocessor_count=132,
        resident_cta_capacity=264,
    )
    assert occupancy_queries == [(compiled, 640, 24576)]


def test_cooperative_full_grid_admission_rejects_oversubscribed_grid():
    compiled = _compiled_for_admission(launch_cooperative_grid=True)
    runtime = SimpleNamespace(
        cooperative_launch_supported=lambda device: True,
        device_properties=lambda device: {"multiprocessor_count": 132},
        active_blocks_per_sm=lambda kernel, threads, shared: 2,
    )

    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match=r"265 CTAs.*264 resident CTAs",
    ):
        prepared_launcher_module._admit_cooperative_grid(
            _spec_for_admission(cooperative=True),
            compiled,
            (265, 1, 1),
            runtime,
            2,
        )


@pytest.mark.parametrize(("active_blocks", "resident_capacity"), [(2, 228), (0, 0)])
def test_factory_reports_insufficient_cooperative_residency_as_unsupported(
    monkeypatch, active_blocks, resident_capacity
):
    from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc.tle import (
        isolated_dispatch,
    )

    def prepare(_inputs, _outputs):
        runtime = SimpleNamespace(
            cooperative_launch_supported=lambda device: True,
            device_properties=lambda device: {"multiprocessor_count": 114},
            active_blocks_per_sm=lambda kernel, threads, shared: active_blocks,
        )
        return prepared_launcher_module._admit_cooperative_grid(
            _spec_for_admission(cooperative=True),
            _compiled_for_admission(num_warps=16, launch_cooperative_grid=True),
            (264, 1, 1),
            runtime,
            0,
        )

    cuda = SimpleNamespace(
        device=lambda device: nullcontext(),
        is_current_stream_capturing=lambda: False,
        get_device_capability=lambda device: (9, 0),
    )
    device = torch.device("cuda:0")
    if device.type != "cuda":
        device = SimpleNamespace(type="cuda", index=0)
    tensor = SimpleNamespace(device=device)
    monkeypatch.setattr(
        megamhc_factory,
        "torch",
        SimpleNamespace(Tensor=SimpleNamespace, cuda=cuda, empty_like=lambda t: t),
    )
    monkeypatch.setattr(isolated_dispatch, "prepare_isolated_safe_launcher", prepare)

    with pytest.raises(
        NotImplementedError,
        match=rf"264 CTAs.*114 SMs \({resident_capacity} resident CTAs\)",
    ) as failure:
        megamhc_factory.create_mega_mhc_context(*(tensor,) * 8)
    assert isinstance(
        failure.value.__cause__,
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
    )


def test_cooperative_full_grid_admission_rejects_unsupported_device_first():
    def unexpected_query(*args, **kwargs):
        raise AssertionError("occupancy must not be queried on unsupported devices")

    runtime = SimpleNamespace(
        cooperative_launch_supported=lambda device: False,
        device_properties=unexpected_query,
        active_blocks_per_sm=unexpected_query,
    )

    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match="does not support it",
    ):
        prepared_launcher_module._admit_cooperative_grid(
            _spec_for_admission(cooperative=True),
            _compiled_for_admission(launch_cooperative_grid=True),
            (1, 1, 1),
            runtime,
            2,
        )


def test_cooperative_full_grid_admission_rejects_noncooperative_compilation():
    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match="compiled kernel does not enable it",
    ):
        prepared_launcher_module._admit_cooperative_grid(
            _spec_for_admission(cooperative=True),
            _compiled_for_admission(),
            (264, 1, 1),
            SimpleNamespace(),
            2,
        )


def test_cooperative_full_grid_admission_rejects_multiple_compiled_ctas_per_program():
    runtime = SimpleNamespace(cooperative_launch_supported=lambda device: True)
    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match="one CTA per program",
    ):
        prepared_launcher_module._admit_cooperative_grid(
            _spec_for_admission(cooperative=True),
            _compiled_for_admission(launch_cooperative_grid=True, num_ctas=2),
            (264, 1, 1),
            runtime,
            2,
        )


@pytest.mark.parametrize(("num_warps", "shared"), [(0, 0), (20, 1.5)])
def test_compiled_launch_resources_reject_invalid_metadata(num_warps, shared):
    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match="num_warps/shared occupancy metadata",
    ):
        prepared_launcher_module._compiled_launch_resources(
            _compiled_for_admission(num_warps=num_warps, shared=shared)
        )


@pytest.mark.parametrize(
    ("cluster_size", "maximum_cluster_size"),
    [(16, 16), (8, 8)],
)
def test_cluster_admission_accepts_supported_cluster_sizes(
    cluster_size,
    maximum_cluster_size,
):
    cluster_dims = (cluster_size, 1, 1)
    compiled = _compiled_for_admission(
        num_warps=16,
        shared=32768,
        cluster_dims=cluster_dims,
    )
    queries = []
    runtime = SimpleNamespace(
        maximum_cluster_size=lambda kernel, threads, shared, grid, dims: (
            queries.append((kernel, threads, shared, grid, dims))
            or maximum_cluster_size
        )
    )

    admission = prepared_launcher_module._admit_cluster_launch(
        _spec_for_admission(cluster_dims=cluster_dims),
        compiled,
        (128, 1, 1),
        runtime,
    )

    assert admission == prepared_launcher_module.ClusterLaunchAdmission(
        cluster_dims=cluster_dims,
        required_cluster_size=cluster_size,
        maximum_cluster_size=maximum_cluster_size,
    )
    assert queries == [(compiled, 512, 32768, (128, 1, 1), cluster_dims)]


@pytest.mark.parametrize("maximum_cluster_size", [8, 0])
def test_cluster_admission_rejects_cluster_larger_than_device_limit(
    maximum_cluster_size,
):
    cluster_dims = (16, 1, 1)
    runtime = SimpleNamespace(
        maximum_cluster_size=lambda kernel, threads, shared, grid, dims: (
            maximum_cluster_size
        )
    )

    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match=rf"requires a 16-CTA cluster.*at most {maximum_cluster_size}",
    ):
        prepared_launcher_module._admit_cluster_launch(
            _spec_for_admission(cluster_dims=cluster_dims),
            _compiled_for_admission(num_warps=16, cluster_dims=cluster_dims),
            (128, 1, 1),
            runtime,
        )


def test_occupancy_query_preserves_zero_and_reports_resource_exhaustion(monkeypatch):
    from triton.runtime.errors import OutOfResources

    original_import = builtins.__import__
    driver = SimpleNamespace(
        cuOccupancyMaxActiveBlocksPerMultiprocessor=lambda *args: (0, 0)
    )

    def import_with_cuda_stub(name, *args, **kwargs):
        if name == "cuda.bindings":
            return SimpleNamespace(driver=driver)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_cuda_stub)
    compiled = SimpleNamespace(function=object(), _init_handles=lambda: None)
    assert prepared_launcher_module._active_blocks_per_sm(compiled, 640, 24576) == 0

    def out_of_resources():
        raise OutOfResources(24576, 16384, "shared memory")

    compiled._init_handles = out_of_resources
    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match="shared memory",
    ) as failure:
        prepared_launcher_module._active_blocks_per_sm(compiled, 640, 24576)
    assert isinstance(failure.value.__cause__, OutOfResources)


def test_cluster_capability_query_fails_closed_without_cuda_bindings(monkeypatch):
    original_import = builtins.__import__

    def reject_cuda_bindings(name, *args, **kwargs):
        if name == "cuda.bindings":
            raise ImportError("synthetic missing cuda.bindings")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_cuda_bindings)
    with pytest.raises(
        prepared_launcher_module.UnsupportedPreparedRuntimeError,
        match="cluster capability cannot be queried",
    ):
        prepared_launcher_module._maximum_cluster_size(
            _compiled_for_admission(num_warps=16, cluster_dims=(16, 1, 1)),
            512,
            0,
            (128, 1, 1),
            (16, 1, 1),
        )


if flaggems_vllm.vendor_name == "hygon":
    EPS = 1e-6
    POST_SCALE = 2.0
    SINKHORN_ROUNDS = 20
    MAX_DIFF = 5e-5
    OUTPUTS = ("new_residual", "new_post_mix", "new_comb_res_mix", "y_bf16")

    def make_inputs(tokens):
        return tuple(_make_inputs(tokens).values())

    def reference(inputs):
        from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch

        x, residual, post, comb, fn, scale, base, norm = inputs
        updated = mhc_post_torch(x, residual, post, comb)
        old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            next_post, next_comb, layer_input = mhc_pre_torch(
                updated, fn, scale, base, EPS, EPS, EPS, POST_SCALE, SINKHORN_ROUNDS
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32
        value = layer_input.float()
        normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + EPS)
        return updated, next_post, next_comb, (normalized * norm.float()).bfloat16()

    def difference(actual, expected):
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(
                f"Got {actual.shape} {actual.dtype}, expected {expected.shape} {expected.dtype}"
            )
        if not torch.isfinite(actual).all().item():
            return float("inf")
        actual, expected = actual.double(), expected.double()
        denominator = (actual.square() + expected.square()).sum().item()
        if denominator == 0:
            return 0.0
        return (actual - expected).square().sum().item() / denominator

    def invoke(op, inputs, **kwargs):
        *values, norm = inputs
        return op(
            *values,
            EPS,
            EPS,
            EPS,
            POST_SCALE,
            SINKHORN_ROUNDS,
            1,
            1,
            norm,
            EPS,
            **kwargs,
        )

    @pytest.fixture(scope="module")
    def megamhc_op():
        if torch.cuda.is_available():
            return flaggems_vllm.mega_mhc
        pytest.skip("MegaMHC currently requires a Hygon DCU with FlagTree")

    def verify(results, expected):
        for actual, target in zip(results, expected, strict=True):
            assert difference(actual, target) < MAX_DIFF

    @pytest.mark.parametrize("tokens", GRAPH_TOKENS)
    @torch.inference_mode()
    def test_megamhc_graph(megamhc_op, tokens):
        inputs = make_inputs(tokens)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            invoke(megamhc_op, inputs)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                results = invoke(megamhc_op, inputs)
            graph.replay()
            verify(results, reference(inputs))

            if tokens in (1, 64, 512):
                inputs[0].mul_(0.75)
                graph.replay()
                verify(results, reference(inputs))
            stream.synchronize()

    @pytest.mark.parametrize("tokens", EAGER_TOKENS)
    @torch.inference_mode()
    def test_megamhc_eager(megamhc_op, tokens):
        inputs = make_inputs(tokens)
        verify(invoke(megamhc_op, inputs), reference(inputs))

    def test_megamhc_hygon_entry(megamhc_op):
        from flaggems_vllm.runtime.backend._hygon.ops import megamhc

        assert megamhc_op is megamhc.mega_mhc
        assert flaggems_vllm.mega_mhc_prepare is megamhc.mega_mhc_prepare
        assert (
            flaggems_vllm.create_mega_mhc_workspace is megamhc.create_mega_mhc_workspace
        )

    def test_megamhc_empty(megamhc_op):
        outputs = invoke(megamhc_op, make_inputs(0))
        assert [tuple(out.shape) for out in outputs] == [
            (0, 4, 4096),
            (0, 4, 1),
            (0, 4, 4),
            (0, 4096),
        ]
        assert [out.dtype for out in outputs] == [
            torch.bfloat16,
            torch.float32,
            torch.float32,
            torch.bfloat16,
        ]

    @pytest.mark.parametrize("invalid", ("dtype", "layout", "gradient", "parameters"))
    def test_megamhc_unsupported(megamhc_op, invalid):
        x, *rest = make_inputs(2)
        *values, norm = rest
        rounds = 20
        if invalid == "dtype":
            x = x.float()
        elif invalid == "layout":
            x = x.T.contiguous().T
        elif invalid == "gradient":
            x.requires_grad_()
        else:
            rounds = 19
        with pytest.raises(NotImplementedError):
            megamhc_op(x, *values, 1e-6, 1e-6, 1e-6, 2.0, rounds, 1, 1, norm, 1e-6)

    @pytest.mark.parametrize(
        "tokens",
        (
            1,
            24,
            32,
            33,
            64,
            127,
            128,
            129,
            415,
            416,
            512,
            1028,
            2048,
            3076,
            4096,
            4097,
            16384,
        ),
    )
    @torch.inference_mode()
    def test_megamhc_prepared_graph(megamhc_op, tokens):
        inputs = make_inputs(tokens)
        prepare = flaggems_vllm.mega_mhc_prepare
        fn = inputs[4]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            prepared = prepare(fn)
            workspace = flaggems_vllm.create_mega_mhc_workspace(fn.device)
            kwargs = dict(prepared=prepared, workspace=workspace)
            expected = reference(inputs)
            verify(invoke(megamhc_op, inputs, **kwargs), expected)
            stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                first = invoke(megamhc_op, inputs, **kwargs)
                second = invoke(megamhc_op, inputs, **kwargs)

            for _ in range(3):
                inputs[0].mul_(0.75)
                graph.replay()
                expected = reference(inputs)
                verify(first, expected)
                verify(second, expected)

            fn.mul_(-1.5)
            assert prepare(fn, out=prepared) is prepared
            graph.replay()
            expected = reference(inputs)
            verify(first, expected)
            verify(second, expected)
            stream.synchronize()

    @pytest.mark.parametrize("tokens", (1, 24, 128, 512))
    @torch.inference_mode()
    def test_megamhc_independent_graphs(megamhc_op, tokens):
        # The layer owns one weight pack. Each runner owns its own graph and scratch.
        a = make_inputs(tokens)
        b = make_inputs(tokens)
        b[0].mul_(-2)
        b[1].neg_()
        inputs = (a, b[:4] + a[4:])
        fn = a[4]
        prepared = flaggems_vllm.mega_mhc_prepare(fn)
        streams = (torch.cuda.Stream(), torch.cuda.Stream())
        graphs = []
        for data, stream in zip(inputs, streams, strict=True):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                workspace = flaggems_vllm.create_mega_mhc_workspace(fn.device)
                kwargs = dict(prepared=prepared, workspace=workspace)
                invoke(megamhc_op, data, **kwargs)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = invoke(megamhc_op, data, **kwargs)
                graphs.append((graph, outputs, workspace))

        for index in range(3):
            if index:
                a[0].mul_(-0.75)
                fn.mul_(-1.25)
                assert flaggems_vllm.mega_mhc_prepare(fn, out=prepared) is prepared
            for stream, (graph, _, _) in zip(streams, graphs, strict=True):
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(8):
                        graph.replay()
            for stream, data, (_, outputs, workspace) in zip(
                streams, inputs, graphs, strict=True
            ):
                stream.synchronize()
                verify(outputs, reference(data))
                assert not workspace.arrivals.count_nonzero().item()

    @pytest.mark.parametrize("use_raw_stream", (True, False))
    @torch.inference_mode()
    def test_megamhc_workspace_owner(megamhc_op, monkeypatch, use_raw_stream):
        if not use_raw_stream:
            from flaggems_vllm.runtime.backend._hygon.mega.megamhc import api

            monkeypatch.setattr(api, "_CURRENT_STREAM", None)
        inputs = make_inputs(24)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            workspace = flaggems_vllm.create_mega_mhc_workspace(inputs[0].device)
            # Decode needs only the original FP32 weights and a workspace.
            invoke(megamhc_op, inputs, workspace=workspace)
            stream.synchronize()
            first = torch.cuda.CUDAGraph()
            with torch.cuda.graph(first, stream=stream):
                outputs = invoke(megamhc_op, inputs, workspace=workspace)
            with pytest.raises(RuntimeError, match="captured graph"):
                invoke(megamhc_op, inputs, workspace=workspace)

            other = flaggems_vllm.create_mega_mhc_workspace(inputs[0].device)
            second = torch.cuda.CUDAGraph()
            with torch.cuda.graph(second, stream=stream):
                with pytest.raises(RuntimeError, match="different graph"):
                    invoke(megamhc_op, inputs, workspace=workspace)
                other_outputs = invoke(megamhc_op, inputs, workspace=other)
            first.replay()
            second.replay()
            stream.synchronize()
        with pytest.raises(RuntimeError, match="different stream"):
            invoke(megamhc_op, inputs, workspace=workspace)
        expected = reference(inputs)
        verify(outputs, expected)
        verify(other_outputs, expected)

    @torch.inference_mode()
    def test_megamhc_weights_and_workspace_are_independent(megamhc_op):
        inputs = make_inputs(24)
        fn = inputs[4]
        prepared = flaggems_vllm.mega_mhc_prepare(fn)
        workspace = flaggems_vllm.create_mega_mhc_workspace(
            fn.device, max_decode_tokens=16
        )
        # No workspace or insufficient capacity takes the regular FP32 path.
        expected = reference(inputs)
        verify(invoke(megamhc_op, inputs, prepared=prepared), expected)
        verify(invoke(megamhc_op, inputs, workspace=workspace), expected)
        with pytest.raises(ValueError, match="weights"):
            flaggems_vllm.mega_mhc_prepare(fn.clone(), out=prepared)
        with pytest.raises(ValueError, match="capacity"):
            flaggems_vllm.create_mega_mhc_workspace(fn.device, max_decode_tokens=129)


requires_ascend = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="requires Ascend ACL Graph"
)


@dataclass(frozen=True)
class MhcCase:
    profile: str
    tokens: int
    hidden: int
    shifted: bool = False

    @property
    def id(self):
        return f"{self.profile}-t{self.tokens}"


def load_mhc_cases(*, quick=False, shape_file=None):
    path = (
        Path(shape_file)
        if shape_file
        else (Path(__file__).resolve().parents[1] / "benchmark" / "core_shapes.yaml")
    )
    config = yaml.safe_load(path.read_text())["mega_mhc"]
    cases = [MhcCase(*shape) for shape in config["shapes"]]
    if quick and "quick_tokens" in config:
        tokens = set(config["quick_tokens"])
        cases = [case for case in cases if case.tokens in tokens]
    assert cases, f"no MegaMHC shapes selected from {path}"
    return cases


def mhc_inputs(case, seed):
    rng = torch.Generator().manual_seed(seed)
    t, h = case.tokens, case.hidden
    x = torch.randn(t, h, dtype=torch.bfloat16, generator=rng)
    residual = torch.randn(t, 4, h, dtype=torch.bfloat16, generator=rng)
    post = torch.rand(t, 4, generator=rng)
    comb = torch.rand(t, 4, 4, generator=rng).softmax(-1)
    fn = torch.randn(24, 4 * h, generator=rng).mul_((4 * h) ** -0.5)
    scale = torch.tensor([0.1, 0.1, 0.1])
    base = torch.randn(24, generator=rng).mul_(0.1)
    norm_weight = torch.randn(h, generator=rng).mul_(0.1).add_(1).bfloat16()
    pre_mix = torch.rand(t, 4, generator=rng) if case.shifted else None
    return x, residual, post, comb, fn, scale, base, norm_weight, pre_mix


def mhc_eps(case):
    return 1e-20 if case.shifted else 1e-6


def _to_npu(inputs):
    return tuple(value.npu() if value is not None else None for value in inputs)


def mhc_reference(case, x, residual, post, comb, fn, scale, base, norm_weight, pre_mix):
    eps = 1e-6
    rms_eps = mhc_eps(case)
    post_shape = post.shape
    current = torch.bmm(comb.transpose(1, 2), residual.float())
    current = (current + post.reshape(-1, 4, 1) * x.float().unsqueeze(1)).bfloat16()
    flat = current.flatten(1).float()
    mixes = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, True) + rms_eps)
    pre, post, comb = mixes.split((4, 4, 16), dim=-1)
    pre = (pre * scale[0] + base[:4]).sigmoid() + eps
    post = (post * scale[1] + base[4:8]).sigmoid() * 2
    comb = (comb * scale[2] + base[8:]).view(-1, 4, 4).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    applied_pre = pre if pre_mix is None else pre_mix
    layer = (applied_pre.unsqueeze(-1) * current.float()).sum(1).bfloat16().float()
    layer = layer * torch.rsqrt(layer.square().mean(-1, True) + rms_eps)
    result = (
        current,
        post.reshape(post_shape),
        comb,
        (layer * norm_weight.float()).bfloat16(),
    )
    return result if pre_mix is None else (*result, pre)


def check_mhc(case, inputs, outputs, *, exact_comb=False):
    actual = tuple(tensor.cpu() for tensor in outputs)
    expected = mhc_reference(case, *inputs)
    # Keep BF16 activation rounding separate from absolute FP32 coefficient bounds.
    # The native pipeline and fused kernel are both checked against the CPU reference.
    names = ("current", "post", "comb", "output", "pre")
    tolerances = ((1e-2, 2e-2), (0, 6e-5), (0, 3e-5), (1e-2, 2e-2), (0, 2e-5))
    assert len(actual) == len(expected)
    for name, value, ref, (rtol, atol) in zip(names, actual, expected, tolerances):
        torch.testing.assert_close(
            value, ref, rtol=rtol, atol=atol, msg=lambda msg: f"{name}: {msg}"
        )
    if exact_comb:
        torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=1e-5)


def mhc_baseline(case, x, residual, post, comb, fn, scale, base, norm_weight, pre_mix):
    import torch_npu

    ops = torch.ops._C_ascend
    current = ops.npu_hc_post(
        x.unsqueeze(0), residual.unsqueeze(0), post.unsqueeze(0), comb.unsqueeze(0)
    ).squeeze(0)
    layer, new_post, new_comb, new_pre = ops.npu_hc_pre_v3(
        current,
        fn,
        scale,
        base,
        pre_mix,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        norm_eps=mhc_eps(case),
        hc_eps=1e-6,
    )
    layer, _ = torch_npu.npu_rms_norm(layer, norm_weight, epsilon=mhc_eps(case))
    result = (current, new_post, new_comb, layer)
    return result if pre_mix is None else (*result, new_pre)


def mhc_operations(case):
    baseline = os.environ.get("FLAGGEMS_MEGA_BASELINE", "native")
    require_candidate = os.environ.get("FLAGGEMS_MEGA_REQUIRE_CANDIDATE") == "1"
    candidate = getattr(flaggems_vllm, "mega_mhc", None)
    assert baseline in ("native", "torch"), f"Unknown Mega baseline: {baseline}"
    assert callable(candidate) or (
        candidate is None and not require_candidate
    ), "Missing public candidate: flaggems_vllm.mega_mhc"

    if baseline == "native":
        from vllm_ascend.utils import enable_custom_op

        enabled = enable_custom_op()
        assert enabled, "vLLM-Ascend custom operators could not be loaded"
        yield "native", partial(mhc_baseline, case), None
    else:
        yield "torch_npu_composite", partial(mhc_reference, case), None

    if candidate is not None:
        yield "candidate", partial(candidate, rms_eps=mhc_eps(case)), None


def capture_graph(fn, cpu_inputs, *, stream=None):
    inputs = tuple(
        tensor.npu() if tensor is not None else None for tensor in cpu_inputs
    )
    torch.npu.synchronize()
    with nullcontext() if stream is None else torch.npu.stream(stream):
        fn(*inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        outputs = fn(*inputs)
    return graph, inputs, outputs


def flagtree_graph_smoke():
    import triton
    import triton.language as tl

    @triton.jit
    def add_one(x, y, size: tl.constexpr):
        offsets = tl.arange(0, size)
        tl.store(y + offsets, tl.load(x + offsets) + 1)

    def run(x, output):
        add_one[(1,)](x, output, 128)
        return output

    x = torch.arange(128, dtype=torch.float32)
    graph, (static_x, _), y = capture_graph(run, (x, torch.empty_like(x)))
    static_x.fill_(4)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(y.cpu(), torch.full((128,), 5.0))
    graph.reset()


@torch.inference_mode()
def validate_graph(fn, case, make_inputs, check, *, prepare=None, stream=None):
    original = make_inputs(case, 2026)
    static_inputs = prepare(original) if prepare is not None else original
    graph, inputs, outputs = capture_graph(fn, static_inputs, stream=stream)
    for seed in (2026, 2027, 2028, 2026):
        if seed == 2026:
            cpu_inputs, prepared = original, static_inputs
        else:
            cpu_inputs = make_inputs(case, seed)
            prepared = prepare(cpu_inputs) if prepare is not None else cpu_inputs
        for dst, src in zip(inputs, prepared):
            if dst is not None:
                dst.copy_(src)
        graph.replay()
        torch.npu.synchronize()
        check(case, cpu_inputs, outputs)
    graph.reset()


def pytest_generate_tests(metafunc):
    if "ascend_case" in metafunc.fixturenames and flaggems_vllm.vendor_name == "ascend":
        cases = load_mhc_cases(quick=metafunc.config.getoption("--quick"))
        metafunc.parametrize("ascend_case", cases, ids=[case.id for case in cases])


@requires_ascend
def test_mega_mhc_graph(ascend_case):
    for _, fn, prepare in mhc_operations(ascend_case):
        validate_graph(fn, ascend_case, mhc_inputs, check_mhc, prepare=prepare)


@torch.inference_mode()
def _stress_pair_local_replay():
    from triton.runtime import driver

    from flaggems_vllm.runtime.backend._ascend.ops.megamhc import _launch_config

    utils = driver.active.utils
    cores = utils.get_aicore_num()
    graphs = []
    try:
        # Both originally used inter-program split-K. The shifted case also
        # leaves a partial tile and unequal work across the participating pairs.
        for case in (MhcCase("normal", 17, 4096), MhcCase("shifted", 73, 5120, True)):
            (workers,), _, opts = _launch_config(
                case.tokens,
                case.hidden,
                case.shifted,
                cores,
                utils.get_aivector_core_num(),
            )
            assert 1 < workers <= cores
            if case.shifted:
                assert case.tokens % opts["BLOCK_M"] != 0
            stream = torch.npu.Stream()
            fn = partial(flaggems_vllm.mega_mhc, rms_eps=mhc_eps(case))
            graph, inputs, outputs = capture_graph(
                fn, mhc_inputs(case, 3600), stream=stream
            )
            graphs.append((case, stream, graph, inputs, outputs))
        for seed in (*range(3600, 3616), 3600):
            changed = [mhc_inputs(case, seed) for case, *_ in graphs]
            for (_, stream, _, inputs, _), values in zip(graphs, changed):
                with torch.npu.stream(stream):
                    for dst, src in zip(inputs, values):
                        if dst is not None:
                            dst.copy_(src)
            # Enqueue on both streams before waiting on either one.
            for _, stream, graph, _, _ in graphs:
                with torch.npu.stream(stream):
                    graph.replay()
            torch.npu.synchronize()
            for (case, _, _, _, outputs), values in zip(graphs, changed):
                check_mhc(case, values, outputs)
    finally:
        for _, _, graph, _, _ in graphs:
            graph.reset()


@requires_ascend
def test_mega_mhc_cross_program_replay():
    # A device-side barrier can block synchronize() indefinitely. Bound the child
    # from a separate process so the deadline also applies inside native code.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.test_megamhc import _stress_pair_local_replay;"
            " _stress_pair_local_replay()",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=300,
    )


@requires_ascend
@pytest.mark.parametrize("tokens,hidden", [(384, 3968), (704, 2048), (4096, 2048)])
def test_mega_mhc_vector_tile_geometry(tokens, hidden):
    case = MhcCase("vector-tile", tokens, hidden)
    validate_graph(flaggems_vllm.mega_mhc, case, mhc_inputs, check_mhc)


@requires_ascend
@pytest.mark.parametrize("tokens", [192, 512])
def test_mega_mhc_slow_sinkhorn_graph(tokens):
    case = MhcCase("slow-sinkhorn", tokens, 4096)

    def inputs(case, seed):
        values = mhc_inputs(case, seed)
        if seed != 2026:
            # Keep the comb logits independent of projection rounding.
            values[5][2] = 0.0
            values[6][8:] = torch.tensor(
                [12, 2, -8, -4, 10, 0, 2, -8, -4, 5, 10, 0, 2, -2, 5, 0]
            )
        return values

    def check(case, values, outputs):
        check_mhc(case, values, outputs, exact_comb=bool(values[5][2] == 0))

    def run(*values):
        return flaggems_vllm.mega_mhc(*values, rms_eps=mhc_eps(case))

    validate_graph(run, case, inputs, check)


@requires_ascend
@pytest.mark.parametrize("shifted", [False, True])
def test_mega_mhc_empty_and_invalid_shape(shifted):
    case = MhcCase("empty", 0, 4096, shifted=shifted)
    cpu_inputs = mhc_inputs(case, 2026)
    inputs = _to_npu(cpu_inputs)
    result = flaggems_vllm.mega_mhc(*inputs)
    check_mhc(case, cpu_inputs, result)
    with pytest.raises(AssertionError, match="residual must have shape"):
        flaggems_vllm.mega_mhc(inputs[0], inputs[1][:, :3], *inputs[2:])


@requires_ascend
@pytest.mark.parametrize("shifted,tokens", [(False, 16), (True, 16), (False, 496)])
@torch.inference_mode()
def test_mega_mhc_prepared_context(shifted, tokens):
    case = MhcCase("prepared", tokens, 5120 if shifted else 4096, shifted=shifted)
    eps = mhc_eps(case)
    original = mhc_inputs(case, 2026)
    if not shifted:
        original = (*original[:2], original[2].unsqueeze(-1), *original[3:])
    inputs = _to_npu(original)
    new = mhc_inputs(case, 2027)
    post = new[2].reshape_as(original[2])
    changed = (*new[:2], post, new[3], *original[4:8], new[8])
    changed_npu = (*_to_npu(changed[:4]), *inputs[4:8], *_to_npu(changed[8:]))
    context = flaggems_vllm.create_mega_mhc_context(*inputs, rms_eps=eps)
    first = flaggems_vllm.mega_mhc(*inputs, rms_eps=eps, context=context)
    second = flaggems_vllm.mega_mhc(*changed_npu, rms_eps=eps, context=context)
    torch.npu.synchronize()
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(first, second))
    check_mhc(case, original, first)
    check_mhc(case, changed, second)

    with pytest.raises(AssertionError, match="must match the prepared context"):
        flaggems_vllm.mega_mhc(*inputs, rms_eps=eps * 2, context=context)
    with pytest.raises(AssertionError, match="weights or their storage changed"):
        flaggems_vllm.mega_mhc(
            *inputs[:4], inputs[4].clone(), *inputs[5:], rms_eps=eps, context=context
        )
    with torch.npu.stream(torch.npu.Stream()):
        with pytest.raises(AssertionError, match="context belongs to another stream"):
            flaggems_vllm.mega_mhc(*inputs, rms_eps=eps, context=context)

    # A contiguous slice can have an address that does not match the prepared kernel.
    unaligned = torch.empty(
        inputs[0].numel() + 1, device=inputs[0].device, dtype=inputs[0].dtype
    )
    unaligned = unaligned[1:].view_as(inputs[0])
    with pytest.raises(AssertionError, match="tensor alignment"):
        flaggems_vllm.mega_mhc(unaligned, *inputs[1:], rms_eps=eps, context=context)

    stream = torch.npu.Stream()
    graph_context = None

    def run(*values):
        nonlocal graph_context
        if graph_context is None:
            graph_context = flaggems_vllm.create_mega_mhc_context(*values, rms_eps=eps)
        return flaggems_vllm.mega_mhc(*values, rms_eps=eps, context=graph_context)

    graph, static_inputs, result = capture_graph(run, original, stream=stream)
    with torch.npu.stream(stream):
        try:
            graph.replay()
            torch.npu.synchronize()
            check_mhc(case, original, result)
            # An ordinary context must read an in-place weight update on replay.
            changed = (*changed[:4], new[4], *changed[5:])
            for dst, before, after in zip(static_inputs, original, changed):
                if after is not before:
                    dst.copy_(after)
            graph.replay()
            torch.npu.synchronize()
            check_mhc(case, changed, result)
        finally:
            graph.reset()


@requires_ascend
@torch.inference_mode()
def test_mega_mhc_shared_packed_weights(monkeypatch):
    from flaggems_vllm.runtime.backend._ascend.ops import megamhc

    assert not hasattr(flaggems_vllm, "pack_mega_mhc_weights")
    cases = [MhcCase("packed", 496, 4096), MhcCase("packed", 513, 4096, True)]
    original = [mhc_inputs(case, 2000) for case in cases]
    fn_cpu = original[0][4]
    fn = fn_cpu.npu()
    pack = Mock(wraps=megamhc._write_projection)
    monkeypatch.setattr(megamhc, "_write_projection", pack)
    short_case = MhcCase("direct", 1, 4096)
    short = _to_npu(mhc_inputs(short_case, 2000))
    direct = flaggems_vllm.create_mega_mhc_context(
        *short[:4], fn, *short[5:], rms_eps=mhc_eps(short_case), fixed_weights=True
    )
    direct.refresh_weights()
    pack.assert_not_called()
    fixed_context = None
    planes = None
    torch.npu.current_stream().synchronize()
    graphs = []
    try:
        # A dynamic context created after the two fixed contexts must still
        # observe fn.copy_() immediately, including in a previously captured graph.
        for index, fixed in ((0, True), (1, True), (0, False)):
            case, cpu = cases[index], original[index]
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                inputs = (*_to_npu(cpu[:4]), fn, *_to_npu(cpu[5:]))
                context = flaggems_vllm.create_mega_mhc_context(
                    *inputs, rms_eps=mhc_eps(case), fixed_weights=fixed
                )
                buffer = context._launch_tail[3]
                if planes is None:
                    fixed_context = context
                    planes = buffer
                    high = fn_cpu.bfloat16()
                    expected = torch.zeros((64, fn_cpu.shape[1]), dtype=torch.bfloat16)
                    expected[:24] = high
                    expected[32:56] = (fn_cpu - high.float()).bfloat16()
                    assert torch.equal(planes.cpu(), expected)
                assert (buffer is planes) == fixed
                call = partial(
                    flaggems_vllm.mega_mhc,
                    *inputs,
                    rms_eps=mhc_eps(case),
                    context=context,
                )
                call()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    outputs = call()
                graphs.append((graph, stream, call, outputs, index, fixed))
        assert pack.call_count == 1
        with pytest.raises(AssertionError, match="requires a fixed-weight context"):
            context.refresh_weights()  # The last context is dynamic.
        updated = fn_cpu.neg()
        fn.copy_(updated)
        for refreshed in (False, True):
            if refreshed:
                fixed_context.refresh_weights()
                assert pack.call_count == 2
            for graph, stream, *_ in graphs:
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    graph.replay()
            torch.npu.synchronize()
            for _, _, _, outputs, index, fixed in graphs:
                cpu = original[index]
                weight = fn_cpu if fixed and not refreshed else updated
                check_mhc(cases[index], (*cpu[:4], weight, *cpu[5:]), outputs)
    finally:
        for graph, *_ in graphs:
            graph.reset()


requires_ppu = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "thead" or not torch.cuda.is_available(),
    reason="requires T-Head PPU",
)

PPU_EPS = (1e-6, 1e-6, 1e-6, 2.0, 20)


@pytest.fixture(scope="module")
def vllm_reference():
    # Load the installed pure-torch reference without initializing vLLM's
    # serving runtime or requiring its CUDA/TileLang extensions on PPU.
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("vLLM is not installed")
    path = (
        Path(next(iter(spec.submodule_search_locations)))
        / "model_executor/kernels/mhc/torch.py"
    )
    if not path.is_file():
        pytest.skip("installed vLLM has no mHC torch reference")
    spec = importlib.util.spec_from_file_location("_vllm_mhc_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_ppu_inputs(tokens, hidden, streams, strided=False):
    gen = torch.Generator().manual_seed(20261117 + tokens)

    def randn(shape, dtype=torch.float32):
        return torch.randn(shape, generator=gen, dtype=dtype).cuda()

    mixes = streams * (streams + 2)
    x = randn((tokens, hidden), torch.bfloat16)
    residual = randn((tokens, streams, hidden), torch.bfloat16)
    post = randn((tokens, streams, 1)).sigmoid()
    comb = randn((tokens, streams, streams)).softmax(-1)
    if strided:
        comb = comb.mT
    fn = randn((mixes, streams * hidden)) * 0.01
    scale = randn((3,)) * 0.1
    base = randn((mixes,)) * 0.1
    norm = (randn((hidden,)) * 0.1 + 1).bfloat16()
    return x, residual, post, comb, fn, scale, base, norm


def ppu_reference(args, use_norm=True, *, eps=None, norm_eps=1e-6):
    x, residual, post, comb, fn, scale, base, norm = (a.cpu() for a in args)
    streams = residual.shape[1]
    new_residual = (
        x.float().unsqueeze(1) * post
        + torch.einsum("tij,tih->tjh", comb, residual.float())
    ).bfloat16()
    flat = new_residual.flatten(1).float()
    rms_eps, pre_eps, sink_eps, multiplier, repeats = PPU_EPS if eps is None else eps
    projection = (flat.double() @ fn.double().T).float() * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + rms_eps
    )
    p, q, c = projection.split((streams, streams, streams * streams), dim=-1)
    b_pre, b_post, b_comb = base.split((streams, streams, streams * streams))
    pre = (torch.sigmoid(p * scale[0] + b_pre) + pre_eps).unsqueeze(-1)
    new_post = (torch.sigmoid(q * scale[1] + b_post) * multiplier).unsqueeze(-1)
    new_comb = (c * scale[2] + b_comb).reshape(-1, streams, streams).softmax(
        -1
    ) + sink_eps
    new_comb /= new_comb.sum(-2, keepdim=True) + sink_eps
    for _ in range(1, repeats):
        new_comb /= new_comb.sum(-1, keepdim=True) + sink_eps
        new_comb /= new_comb.sum(-2, keepdim=True) + sink_eps
    y = (new_residual.float() * pre).sum(1).bfloat16()
    if use_norm:
        y = y.float()
        y = (
            y
            * torch.rsqrt(y.square().mean(-1, keepdim=True) + norm_eps)
            * norm.bfloat16().float()
        ).bfloat16()
    return new_residual, new_post, new_comb, y


def candidate(args, use_norm=True, *, packed_fn=None):
    return flaggems_vllm.mega_mhc(
        *args[:-1],
        *PPU_EPS,
        norm_weight=args[-1] if use_norm else None,
        packed_fn=packed_fn,
    )


def verify_ppu(result, expected):
    for actual, target in zip(result, expected, strict=True):
        if target.dtype is torch.float32:
            torch.testing.assert_close(
                actual.cpu(), target, rtol=3e-4, atol=2e-5, equal_nan=True
            )
        else:
            torch.testing.assert_close(
                actual.cpu(), target, rtol=0.016, atol=0.008, equal_nan=True
            )


@pytest.mark.parametrize(
    "tokens,hidden,streams",
    [
        (1, 4096, 4),
        (17, 259, 4),
        (3, 513, 2),
        (5, 127, 1),
        (3, 129, 8),
        (3, 16384, 8),
        (3, 1, 1),
        (3, 1, 8),
        (1029, 259, 1),
        (4097, 259, 4),
    ],
)
@pytest.mark.parametrize("strided", [False, True])
@requires_ppu
def test_mega_mhc(tokens, hidden, streams, strided):
    args = make_ppu_inputs(tokens, hidden, streams, strided=strided)
    verify_ppu(candidate(args), ppu_reference(args))


@requires_ppu
def test_mega_mhc_transposed_batch_combination():
    tokens, hidden, streams = 6, 259, 4
    x, residual, post, comb, fn, scale, base, norm = make_ppu_inputs(
        tokens, hidden, streams
    )
    # The transposed batch axes cannot be flattened into a single strided view.
    comb = comb.reshape(3, 2, streams, streams).transpose(0, 1)
    outputs = candidate(
        (
            x.reshape(2, 3, hidden),
            residual.reshape(2, 3, streams, hidden),
            post.reshape(2, 3, streams, 1),
            comb,
            fn,
            scale,
            base,
            norm,
        )
    )
    expected = ppu_reference(
        (
            x,
            residual,
            post,
            comb.reshape(tokens, streams, streams),
            fn,
            scale,
            base,
            norm,
        )
    )
    assert all(output.shape[:2] == (2, 3) for output in outputs)
    verify_ppu(tuple(output.flatten(0, 1) for output in outputs), expected)


@requires_ppu
def test_mega_mhc_graph_replay():
    args = make_ppu_inputs(13, 5120, 4)
    candidate(args, use_norm=False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = candidate(args, use_norm=False)
    for _ in range(2):
        args[0].mul_(-0.75)
        graph.replay()
        verify_ppu(out, ppu_reference(args, use_norm=False))


@pytest.mark.parametrize(
    "tokens,hidden",
    [(128, 4096), (256, 4096), (384, 4096), (512, 4096), (4097, 521), (8193, 521)],
)
@requires_ppu
def test_mega_mhc_projection_cancellation(tokens, hidden):
    streams = 4
    args = make_ppu_inputs(tokens, hidden, streams)
    x, residual, post, comb, fn, scale, base, norm = args
    x.zero_()
    residual.fill_(1)
    post.zero_()
    comb.copy_(torch.eye(streams, device=comb.device))
    fn.zero_()
    scale.fill_(1)
    base.zero_()
    norm.fill_(1)

    # The first post coefficient depends on a small FP32 remainder in each pair.
    # Converting the weights to two BF16 terms can erase the remainder.
    weight = 1.0 + 2**-9
    fn[streams, 0::2] = weight + 2**-19
    fn[streams, 1::2] = -weight

    rows = torch.tensor([0, tokens // 2, tokens - 1], device=x.device)

    def check(outputs):
        sampled = tuple(a[rows] if i < 4 else a for i, a in enumerate(args))
        verify_ppu(tuple(t[rows] for t in outputs), ppu_reference(sampled))

    check(candidate(args))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = candidate(args)
    for _ in range(2):
        fn.neg_()
        graph.replay()
        check(outputs)


@pytest.mark.parametrize(
    "hidden,streams,unaligned",
    [
        (256, 2, False),
        (256, 4, False),
        (512, 2, False),
        (512, 4, False),
        (512, 4, True),
        (768, 2, False),
        (768, 4, False),
        (4096, 4, False),
        (16384, 2, False),
        (521, 4, False),
        (259, 2, False),
    ],
)
@requires_ppu
def test_mega_mhc_prepacked_graph_replay(hidden, streams, unaligned):
    args = make_ppu_inputs(4097, hidden, streams, strided=True)
    if unaligned:
        x = args[0]
        offset_x = torch.empty(x.numel() + 1, device=x.device, dtype=x.dtype)[1:]
        offset_x = offset_x.view_as(x).copy_(x)
        args = (offset_x, *args[1:])
    packed = flaggems_vllm.pack_mega_mhc_weights(args[4])
    # Keep the original weights for the reference and change the input
    # weights after capture to verify the graph reads the packed snapshot.
    frozen_args = (*args[:4], args[4].clone(), *args[5:])
    candidate(args, packed_fn=packed)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = candidate(args, packed_fn=packed)

    args[4].neg_()
    sample_rows = [0, 1, 2, 3, 6, 7, 8, 63, 64, 2048, 4095, 4096]
    for _ in range(2):
        args[0].mul_(-0.75)
        graph.replay()
        sampled = tuple(
            value[sample_rows] if i < 4 else value
            for i, value in enumerate(frozen_args)
        )
        verify_ppu(
            tuple(value[sample_rows] for value in outputs), ppu_reference(sampled)
        )


@requires_ppu
def test_mega_mhc_empty():
    args = make_ppu_inputs(0, 127, 4)
    assert [t.shape for t in candidate(args)] == [
        (0, 4, 127),
        (0, 4, 1),
        (0, 4, 4),
        (0, 127),
    ]


@pytest.mark.parametrize(
    "tokens,hidden,streams,use_norm",
    [
        (127, 3072, 4, True),
        (129, 4104, 4, False),
        (257, 4096, 4, True),
        (385, 4096, 4, True),
        (385, 4088, 4, True),
        (385, 4104, 4, True),
        (385, 4096, 4, False),
        (385, 2048, 4, False),
        (385, 8192, 2, True),
        (385, 16384, 2, True),
        (385, 16384, 4, True),
        (129, 16384, 2, True),
    ],
)
@requires_ppu
def test_mega_mhc_short_graph_replay(tokens, hidden, streams, use_norm):
    args = make_ppu_inputs(tokens, hidden, streams, strided=True)
    graph = torch.cuda.CUDAGraph()
    # Warm up the device helper and Triton compilation before capture.
    candidate(args, use_norm=use_norm)
    with torch.cuda.graph(graph):
        outputs = candidate(args, use_norm=use_norm)
    for _ in range(3):
        args[0].mul_(-0.75)
        args[4].mul_(-0.5)
        graph.replay()
        verify_ppu(outputs, ppu_reference(args, use_norm=use_norm))


@pytest.mark.parametrize("repeats", [1, 31])
@pytest.mark.parametrize("streams,hidden", [(4, 4096), (2, 16384)])
@pytest.mark.parametrize("use_norm", [False, True])
@requires_ppu
def test_mega_mhc_sinkhorn_graph_replay(
    repeats, streams, hidden, use_norm, monkeypatch
):
    monkeypatch.setitem(globals(), "PPU_EPS", (*PPU_EPS[:-1], repeats))
    args = make_ppu_inputs(385, hidden, streams, strided=True)
    candidate(args, use_norm=use_norm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = candidate(args, use_norm=use_norm)
    for _ in range(3):
        args[0].mul_(-0.75)
        args[4].mul_(-0.5)
        graph.replay()
        verify_ppu(outputs, ppu_reference(args, use_norm=use_norm))


@pytest.mark.parametrize("tokens", [385, 4097])
@requires_ppu
def test_mega_mhc_broadcast_comb_graph_replay(tokens):
    args = make_ppu_inputs(tokens, 4096, 4)
    comb = args[3][:, :1, :1].expand(tokens, 4, 4)
    args = (*args[:3], comb, *args[4:])
    packed = flaggems_vllm.pack_mega_mhc_weights(args[4])
    candidate(args, packed_fn=packed)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = candidate(args, packed_fn=packed)
    rows = [0, tokens // 2, tokens - 1]
    for _ in range(3):
        args[0].mul_(-0.75)
        args[5].mul_(-0.5)
        graph.replay()
        sampled = tuple(value[rows] if i < 4 else value for i, value in enumerate(args))
        verify_ppu(tuple(value[rows] for value in outputs), ppu_reference(sampled))


@pytest.mark.parametrize(
    "outer,hidden,streams,norm_dtype",
    [
        ((), 127, 1, None),
        ((1,), 129, 2, torch.float64),
        ((0, 2), 129, 8, torch.float32),
        ((2, 3), 259, 8, torch.bfloat16),
        ((3, 43), 4096, 4, torch.bfloat16),
        ((3, 43), 4104, 4, torch.float32),
        ((3, 171), 768, 2, torch.float16),
        ((1, 1029), 259, 1, torch.float32),
        ((2, 1024), 4096, 4, torch.float32),
        ((4097,), 521, 4, torch.bfloat16),
    ],
)
@requires_ppu
def test_mega_mhc_vllm_reference(outer, hidden, streams, norm_dtype, vllm_reference):
    """Compare with vLLM's own post/pre, independently of our FP64 oracle."""
    tokens = 1
    for dim in outer:
        tokens *= dim
    args = list(make_ppu_inputs(tokens, hidden, streams, strided=True))
    args[0] = args[0].view(*outer, hidden)
    args[1] = args[1].view(*outer, streams, hidden)
    # vLLM accepts post coefficients with or without a final singleton.
    args[2] = args[2].view(*outer, streams)
    args[3] = args[3].view(*outer, streams, streams)
    norm = None
    if norm_dtype is not None:
        # Strided FP32/FP16 weights exercise vLLM's BF16 conversion as well.
        norm = torch.empty(2 * hidden, dtype=norm_dtype, device=args[0].device)[::2]
        norm.copy_(args[-1].float() + 0.0021)
    eps = (2e-4, 3e-3, 4e-3, 1.25, 3)
    norm_eps = 0.03

    def call():
        return flaggems_vllm.mega_mhc(
            *args[:-1],
            *eps,
            n_splits=3,
            tile_n=7,
            norm_weight=norm,
            norm_eps=norm_eps,
        )

    frozen = [t.cpu().clone() for t in args]
    outputs = call()
    for value, original in zip(args, frozen, strict=True):
        torch.testing.assert_close(value.cpu(), original, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call()
    for replay in (False, True):
        if replay:
            args[0].mul_(-0.75)
            args[4].neg_()
            args[2].mul_(-0.5)
            args[3].mul_(-0.75)
            args[5].neg_()
            args[6].add_(0.01)
            if norm is not None:
                norm.mul_(-0.8)
            graph.replay()
            outputs = captured
        cpu = [a.cpu() for a in args[:-1]]
        # The official torch pre uses view(-1, ...), which is ambiguous at zero.
        if tokens:
            updated = vllm_reference.mhc_post_torch(
                cpu[0], cpu[1], cpu[2].unsqueeze(-1), cpu[3]
            )
            post, comb, y = vllm_reference.mhc_pre_torch(updated, *cpu[4:], *eps)
            if norm is not None:
                value = y.float()
                y = (
                    value
                    * torch.rsqrt(value.square().mean(-1, keepdim=True) + norm_eps)
                    * norm.cpu().bfloat16().float()
                ).bfloat16()
            expected = (updated, post, comb, y)
            verify_ppu(outputs, expected)
        expected_shapes = (
            (*outer, streams, hidden),
            (*outer, streams, 1),
            (*outer, streams, streams),
            (*outer, hidden),
        )
        assert tuple(t.shape for t in outputs) == expected_shapes


@pytest.mark.parametrize("tokens", [129, 513])
@requires_ppu
def test_mega_mhc_without_tle(tokens, monkeypatch):
    mod = importlib.import_module("flaggems_vllm.runtime.backend._thead.ops.megamhc")
    monkeypatch.setattr(mod, "_supports_tle", lambda features: False)
    original_import = builtins.__import__

    def no_tle_module(name, *args, **kwargs):
        if name.endswith("megamhc_tle"):
            pytest.fail("basic fusion or weight packing imported the TLE module")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_tle_module)
    args = make_ppu_inputs(tokens, 4096, 4)
    packed = flaggems_vllm.pack_mega_mhc_weights(args[4])
    rows = [0, tokens // 2, tokens - 1]
    sampled = tuple(value[rows] if i < 4 else value for i, value in enumerate(args))
    outputs = candidate(args, packed_fn=packed)
    verify_ppu(tuple(value[rows] for value in outputs), ppu_reference(sampled))


@pytest.mark.parametrize(
    "pipeline,unsupported",
    [(True, "load"), (True, "gpu.alloc"), (True, "gpu.local_ptr"), (False, "load")],
)
@requires_ppu
def test_mega_mhc_checks_backend_tle_support(pipeline, unsupported, monkeypatch):
    mod = importlib.import_module("flaggems_vllm.runtime.backend._thead.ops.megamhc")
    tle_api = pytest.importorskip("triton.experimental.tle")
    if not mod.has_triton_tle_attrs(("load", "gpu.alloc", "gpu.local_ptr")):
        pytest.skip("requires the TLE Python primitives")
    if not callable(getattr(tle_api, "is_tle_supported", None)):
        pytest.skip("requires the backend TLE capability query")
    if unsupported != "load" and not tle_api.is_tle_supported("load"):
        pytest.skip("requires TLE load on the active backend")

    queried = []

    def supports(features):
        queried.append(features)
        return unsupported not in features

    def unexpected_launch(*args, **kwargs):
        pytest.fail("a pipeline launched without TLE load support")

    mod._supports_tle.cache_clear()
    try:
        monkeypatch.setattr(tle_api, "is_tle_supported", supports)
        if unsupported == "load":
            monkeypatch.setattr(mod, "_launch_pipeline", unexpected_launch)
            monkeypatch.setattr(mod, "_launch_short_pipeline", unexpected_launch)
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        sms = properties.multi_processor_count
        tokens = sms * 8 + 1 if pipeline else sms * 2 + 1
        args = make_ppu_inputs(tokens, 4096, 4)
        packed = flaggems_vllm.pack_mega_mhc_weights(args[4])
        rows = [0, tokens // 2, tokens - 1]
        sampled = tuple(value[rows] if i < 4 else value for i, value in enumerate(args))
        out = candidate(args, packed_fn=packed)
        verify_ppu(tuple(value[rows] for value in out), ppu_reference(sampled))
        assert any(unsupported in features for features in queried)
    finally:
        mod._supports_tle.cache_clear()


@pytest.mark.parametrize("tokens,hidden", [(127, 4096), (385, 4096), (129, 4224)])
@requires_ppu
def test_mega_mhc_short_prepacked_graph_replay(tokens, hidden):
    tle_api = pytest.importorskip("triton.experimental.tle")
    if not getattr(tle_api, "is_tle_supported", lambda _: False)("load"):
        pytest.skip("requires TLE load on the active backend")
    args = make_ppu_inputs(tokens, hidden, 4, strided=True)
    packed = flaggems_vllm.pack_mega_mhc_weights(args[4])
    frozen = (*args[:4], args[4].clone(), *args[5:])
    candidate(args, packed_fn=packed)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = candidate(args, packed_fn=packed)
    args[4].neg_()
    rows = [0, tokens // 2, tokens - 1]
    for _ in range(2):
        args[0].mul_(-0.75)
        graph.replay()
        sampled = tuple(
            value[rows] if i < 4 else value for i, value in enumerate(frozen)
        )
        verify_ppu(tuple(value[rows] for value in outputs), ppu_reference(sampled))


@pytest.mark.parametrize("tokens,hidden", [(129, 4104), (513, 521)])
@pytest.mark.parametrize("special", ["zero", "nan", "inf"])
@requires_ppu
def test_mega_mhc_special_values(tokens, hidden, special):
    args = make_ppu_inputs(tokens, hidden, 4)
    if special == "zero":
        args[0].zero_()
        args[1].zero_()
    else:
        args[0][tokens // 2, 0] = float(special)
    verify_ppu(candidate(args), ppu_reference(args))


@pytest.mark.parametrize("tokens", [0, 1])
@pytest.mark.parametrize("invalid", ["packed", "post", "norm", "fn", "repeats"])
@requires_ppu
def test_mega_mhc_invalid_inputs(tokens, invalid):
    args = list(make_ppu_inputs(tokens, 127, 4))
    kwargs = {}
    eps = PPU_EPS
    if invalid == "packed":
        kwargs["packed_fn"] = torch.empty(1, device=args[0].device)
    elif invalid == "post":
        args[2] = args[2].to(torch.bfloat16)
    elif invalid == "norm":
        args[-1] = args[-1][:-1]
    elif invalid == "fn":
        args[4] = args[4].t()
    else:
        eps = (*PPU_EPS[:-1], 0)
    with pytest.raises(ValueError):
        flaggems_vllm.mega_mhc(*args[:-1], *eps, norm_weight=args[-1], **kwargs)


@pytest.mark.parametrize("prepacked", [False, True])
@requires_ppu
def test_mega_mhc_concurrent_graphs(prepacked):
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    inputs = [make_ppu_inputs(1029, 768, 4), make_ppu_inputs(2049, 521, 2)]
    packed = [
        flaggems_vllm.pack_mega_mhc_weights(a[4]) if prepacked else None for a in inputs
    ]
    runs = []
    for stream, args, weights in zip(streams, inputs, packed, strict=True):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            candidate(args, packed_fn=weights)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = candidate(args, packed_fn=weights)
            runs.append((graph, outputs))
    torch.cuda.synchronize()
    for _ in range(8):
        for stream, args, (graph, _) in zip(streams, inputs, runs, strict=True):
            with torch.cuda.stream(stream):
                args[0].mul_(-0.75)
                if not prepacked:
                    args[4].neg_()
                graph.replay()
        torch.cuda.synchronize()
    for args, (_, outputs) in zip(inputs, runs, strict=True):
        rows = [0, args[0].shape[0] // 2, args[0].shape[0] - 1]
        sampled = tuple(value[rows] if i < 4 else value for i, value in enumerate(args))
        verify_ppu(tuple(value[rows] for value in outputs), ppu_reference(sampled))


# MetaX C550 accuracy and CUDA Graph replay.


_METAX_PROJECTIONS = 24
_METAX_EPS = 1e-6
_METAX_POST_SCALE = 2.0
_METAX_SINKHORN_ROUNDS = 20
_METAX_MAX_DIFF = 5e-5


def make_metax_inputs(tokens):
    return tuple(_make_inputs(tokens).values())


def _metax_reference(inputs):
    from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch

    x, residual, post, comb, fn, scale, base, norm = inputs
    updated = mhc_post_torch(x, residual, post, comb)
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        next_post, next_comb, layer_input = mhc_pre_torch(
            updated,
            fn,
            scale,
            base,
            _METAX_EPS,
            _METAX_EPS,
            _METAX_EPS,
            _METAX_POST_SCALE,
            _METAX_SINKHORN_ROUNDS,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32
    value = layer_input.float()
    normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + _METAX_EPS)
    return updated, next_post, next_comb, (normalized * norm.float()).bfloat16()


def _metax_difference(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(
            f"Got {actual.shape} {actual.dtype}, expected {expected.shape} {expected.dtype}"
        )
    if not torch.isfinite(actual).all().item():
        return float("inf")
    actual, expected = actual.double(), expected.double()
    denominator = (actual.square() + expected.square()).sum().item()
    if denominator == 0:
        return 0.0
    return (actual - expected).square().sum().item() / denominator


_METAX_GRAPH_TOKENS = (1, 2, 4, 8, 16, *range(24, 257, 8), *range(272, 513, 16))
_METAX_EAGER_TOKENS = (1028, 2048, 3076, 3805, 4100, 12991, 13005, 13021, 16384)


def invoke_metax(op, inputs, **kwargs):
    *values, norm = inputs
    return op(
        *values,
        _METAX_EPS,
        _METAX_EPS,
        _METAX_EPS,
        _METAX_POST_SCALE,
        _METAX_SINKHORN_ROUNDS,
        1,
        1,
        norm,
        _METAX_EPS,
        **kwargs,
    )


@pytest.fixture(scope="module")
def metax_megamhc_op():
    if flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available():
        pytest.skip("MegaMHC requires a MetaX C550")
    return flaggems_vllm.mega_mhc


def _verify_metax_outputs(results, expected):
    for actual, target in zip(results, expected, strict=True):
        assert _metax_difference(actual, target) < _METAX_MAX_DIFF


@pytest.mark.parametrize("tokens", _METAX_GRAPH_TOKENS)
@torch.inference_mode()
def test_megamhc_metax_graph(metax_megamhc_op, tokens):
    inputs = make_metax_inputs(tokens)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        invoke_metax(metax_megamhc_op, inputs)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = invoke_metax(metax_megamhc_op, inputs)
        graph.replay()
        _verify_metax_outputs(results, _metax_reference(inputs))

        if tokens in (1, 64, 512):
            inputs[0].mul_(0.75)
            graph.replay()
            _verify_metax_outputs(results, _metax_reference(inputs))
        stream.synchronize()


@pytest.mark.parametrize("tokens", _METAX_EAGER_TOKENS)
@torch.inference_mode()
def test_megamhc_metax_eager(metax_megamhc_op, tokens):
    inputs = make_metax_inputs(tokens)
    _verify_metax_outputs(
        invoke_metax(metax_megamhc_op, inputs), _metax_reference(inputs)
    )


def test_megamhc_metax_entry(metax_megamhc_op):
    from flaggems_vllm.runtime.backend import get_ops

    registered = dict(get_ops(flaggems_vllm.vendor_name))
    assert metax_megamhc_op is registered["mega_mhc"]
    assert flaggems_vllm.mega_mhc_prepare is registered["mega_mhc_prepare"]


def test_megamhc_metax_empty(metax_megamhc_op):
    outputs = invoke_metax(metax_megamhc_op, make_metax_inputs(0))
    assert [tuple(out.shape) for out in outputs] == [
        (0, 4, 4096),
        (0, 4, 1),
        (0, 4, 4),
        (0, 4096),
    ]
    assert [out.dtype for out in outputs] == [
        torch.bfloat16,
        torch.float32,
        torch.float32,
        torch.bfloat16,
    ]


@torch.inference_mode()
def test_megamhc_metax_coop_counter_crosses_int32_boundary(
    metax_megamhc_op, monkeypatch
):
    api = sys.modules[metax_megamhc_op.__module__]
    inputs = make_metax_inputs(1)
    block_m, splits, _, _ = api._plan(1)
    device = inputs[0].device
    capacity = torch.cuda.get_device_properties(device).multi_processor_count
    if not api.COOP_ENV or not 1 < splits <= capacity:
        pytest.skip("the active MetaX device does not select the cooperative path")

    # Keep captured workspaces intact even if an assertion fails.
    monkeypatch.setattr(api, "_WORKSPACE_CACHE", {})
    ready, flag = api._workspace(device, 1, block_m, splits, True)[-2:]
    assert ready.dtype == flag.dtype == torch.int64
    expected = _metax_reference(inputs)
    # Each call has two phases with S arrivals each. Cross the old signed
    # limit independently for the arrival counter and the published phase.
    for phase in ((1 << 31) // splits - 2, (1 << 31) - 2):
        ready.fill_(phase * splits)
        flag.fill_(phase)
        for _ in range(2):
            _verify_metax_outputs(invoke_metax(metax_megamhc_op, inputs), expected)
            phase += 2
            assert ready.item() == phase * splits
            assert flag.item() == phase


@pytest.mark.parametrize("splits, cooperative", [(1, False), (8, False), (8, True)])
@torch.inference_mode()
def test_megamhc_metax_rounds_before_rmsnorm(
    metax_megamhc_op, monkeypatch, splits, cooperative
):
    api = sys.modules[metax_megamhc_op.__module__]
    monkeypatch.setattr(api, "_plan", lambda _: (16, splits, 128, 4))
    monkeypatch.setattr(api, "COOP_ENV", cooperative)
    inputs = make_metax_inputs(1)
    _, residual, _, comb, _, _, _, norm = inputs
    for tensor in inputs:
        tensor.zero_()
    comb[0].fill_diagonal_(1.0)
    residual[:, 0].fill_(1.0)
    residual[:, 1].fill_(3.0 / 1024)
    norm.fill_(1.0)
    # (0.5 + EPS) * (1 + 3 / 1024) rounds to 0.5 in BF16. Using the
    # unrounded square sum would give 0.99609375 instead of 1.0.
    y = invoke_metax(metax_megamhc_op, inputs)[-1]
    torch.testing.assert_close(y, torch.ones_like(y), rtol=0, atol=0)


@pytest.mark.parametrize("invalid", ("dtype", "layout", "gradient", "parameters"))
def test_megamhc_metax_unsupported(metax_megamhc_op, invalid):
    x, *rest = make_metax_inputs(2)
    *values, norm = rest
    rounds = 20
    if invalid == "dtype":
        x = x.float()
    elif invalid == "layout":
        x = x.T.contiguous().T
    elif invalid == "gradient":
        x.requires_grad_()
    else:
        rounds = 19
    with pytest.raises(NotImplementedError):
        metax_megamhc_op(x, *values, 1e-6, 1e-6, 1e-6, 2.0, rounds, 1, 1, norm, 1e-6)


@pytest.mark.parametrize(
    "tokens",
    (
        1,
        24,
        32,
        33,
        64,
        127,
        128,
        129,
        208,
        209,
        416,
        417,
        512,
        1028,
        2048,
        3076,
        16384,
    ),
)
@torch.inference_mode()
def test_megamhc_metax_prepared_graph(metax_megamhc_op, tokens):
    inputs = make_metax_inputs(tokens)
    prepare = flaggems_vllm.mega_mhc_prepare
    fn = inputs[4]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepared = prepare(fn, max_decode_tokens=128 if tokens <= 129 else None)
        if tokens == 1:
            torch.testing.assert_close(
                prepared.packed[:, :_METAX_PROJECTIONS], fn.T.bfloat16(), rtol=0, atol=0
            )
            assert (
                torch.count_nonzero(prepared.packed[:, _METAX_PROJECTIONS:]).item() == 0
            )
        expected = _metax_reference(inputs)
        _verify_metax_outputs(
            invoke_metax(metax_megamhc_op, inputs, prepared=prepared), expected
        )
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            first = invoke_metax(metax_megamhc_op, inputs, prepared=prepared)
            second = invoke_metax(metax_megamhc_op, inputs, prepared=prepared)

        for _ in range(3):
            inputs[0].mul_(0.75)
            graph.replay()
            expected = _metax_reference(inputs)
            _verify_metax_outputs(first, expected)
            _verify_metax_outputs(second, expected)

        fn.mul_(-1.5)
        assert prepare(fn, out=prepared) is prepared
        graph.replay()
        expected = _metax_reference(inputs)
        _verify_metax_outputs(first, expected)
        _verify_metax_outputs(second, expected)
        stream.synchronize()
