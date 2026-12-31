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

"""Shared tests for the public NVIDIA, Hygon, Ascend and MetaX MegaMoE entry points."""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import importlib
import inspect
import json
import os
import socket
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, dataclass, fields
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import TestCase

_MEGAMOE_BACKEND = os.environ.get("DNN_VENDOR", "").lower()
if not _MEGAMOE_BACKEND:
    try:
        _MEGAMOE_BACKEND = "metax" if "metax" in version("torch").lower() else "nvidia"
    except PackageNotFoundError:
        _MEGAMOE_BACKEND = "nvidia"


_IS_ACCURACY_WORKER = "--accuracy-worker" in sys.argv
_IS_INT8_HYGON_ACCURACY_WORKER = "--int8-hygon-accuracy-worker" in sys.argv
_IS_FP8_HYGON_WORKER = "--ep8-worker" in sys.argv
if _IS_ACCURACY_WORKER or _IS_INT8_HYGON_ACCURACY_WORKER:
    _local_rank = os.environ.get("LOCAL_RANK", "0")
    _cache_root = Path(
        os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache")
    )
    os.environ["TRITON_CACHE_DIR"] = str(
        _cache_root.parent / f"{_cache_root.name}-megamoe-test-rank-{_local_rank}"
    )

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton import knobs  # noqa: E402

if _IS_ACCURACY_WORKER or _IS_INT8_HYGON_ACCURACY_WORKER:
    torch.cuda.set_device(int(_local_rank))


from baseline import megamoe_int8 as _int8_baseline  # noqa: E402

pytestmark = pytest.mark.megamoe
_W8A8_RTOL = _int8_baseline.W8A8_RTOL
_VLLM_ATOL = _int8_baseline.VLLM_ATOL


def _correctness(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float = _VLLM_ATOL,
    rtol: float = _W8A8_RTOL,
    rel_l2_limit: float = 0.005,
    cosine_min: float = 0.999,
) -> dict[str, Any]:
    # Return failures for the caller to gather before any rank raises.
    if actual.shape != expected.shape:
        return {
            "passed": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    # Long FP32 reductions can produce a cosine above one; use CPU FP64 for
    # norms and inner products so the accuracy check stays exact.
    actual = actual.cpu().double()
    expected = expected.cpu().double()
    delta = (actual - expected).abs_()
    expected_norm = float(torch.linalg.vector_norm(expected))
    actual_norm = float(torch.linalg.vector_norm(actual))
    relative_l2 = float(torch.linalg.vector_norm(delta)) / max(expected_norm, 1.0e-12)
    if actual_norm == 0.0 or expected_norm == 0.0:
        cosine = float(actual_norm == expected_norm)
    else:
        cosine = float(torch.sum(actual * expected)) / (actual_norm * expected_norm)

    finite = torch.isfinite(actual) & torch.isfinite(expected)
    limit = expected.abs().mul_(rtol).add_(atol)
    mismatches = ~finite | (delta > limit)
    count = int(torch.count_nonzero(mismatches))
    report = {
        "finite": bool(finite.all()),
        "relative_l2": relative_l2,
        "cosine_similarity": cosine,
        "max_absolute_error": float(delta.max()),
        "atol": atol,
        "rtol": rtol,
        "total_elements": actual.numel(),
        "mismatched_elements": count,
        "mismatched_tokens": int(torch.count_nonzero(mismatches.any(dim=1))),
        "passed": count == 0 and relative_l2 <= rel_l2_limit and cosine >= cosine_min,
    }
    if count:
        # Prioritize nonfinite entries, then the largest tolerance violation.
        excess = delta.sub_(limit).masked_fill_(~finite, float("inf"))
        token, channel = divmod(int(excess.argmax()), actual.shape[1])
        report["worst_mismatch"] = {
            "token": token,
            "channel": channel,
            "actual": float(actual[token, channel]),
            "expected": float(expected[token, channel]),
            "limit": float(limit[token, channel]),
        }
    return report


@pytest.mark.megamoe_int8
def test_megamoe_int8_rejects_isolated_error():
    expected = torch.ones((2, 2048), dtype=torch.bfloat16)
    actual = expected.clone()
    actual[1, 17] = 1.0625
    report = _correctness(actual, expected)
    assert report["relative_l2"] <= 0.005
    assert report["cosine_similarity"] >= 0.999
    assert not report["passed"]
    assert report["mismatched_elements"] == report["mismatched_tokens"] == 1
    assert report["worst_mismatch"]["token"] == 1
    assert report["worst_mismatch"]["channel"] == 17


@pytest.mark.megamoe_int8
def test_megamoe_int8_rejects_global_drift():
    expected = torch.ones((2, 2048), dtype=torch.bfloat16)
    report = _correctness(expected + 2**-7, expected)
    assert report["mismatched_elements"] == 0
    assert report["relative_l2"] > 0.005
    assert not report["passed"]


@pytest.mark.megamoe_int8
def test_megamoe_int8_elementwise_tolerances():
    expected = torch.ones((2, 2048), dtype=torch.float64)
    expected[0, :2] = torch.tensor([0.0, -1.0])
    actual = expected.clone()
    actual[0, 0] = _VLLM_ATOL
    actual[0, 1] -= _VLLM_ATOL + _W8A8_RTOL
    assert _correctness(actual, expected)["passed"]
    assert not _correctness(actual, expected, atol=0.0)["passed"]
    actual[0, :2] *= 1.0001
    report = _correctness(actual, expected)
    assert not report["passed"]
    assert report["mismatched_elements"] == 2
    assert report["mismatched_tokens"] == 1


@pytest.mark.megamoe_int8
def test_megamoe_int8_finite_and_shape_checks():
    zeros = torch.zeros((2, 16))
    assert _correctness(zeros, zeros)["passed"]
    tiny = torch.full_like(zeros, 1e-8)
    assert _correctness(tiny, tiny)["passed"]
    assert not _correctness(zeros, tiny)["passed"]
    assert not _correctness(zeros[:1], zeros)["passed"]
    for value in (float("inf"), float("nan")):
        invalid = zeros.clone()
        invalid[0, 0] = value
        for actual, expected in (
            (invalid, zeros),
            (zeros, invalid),
            (invalid, invalid),
        ):
            report = _correctness(actual, expected)
            assert not report["finite"]
            assert not report["passed"]
            assert report["mismatched_elements"] == 1


if _MEGAMOE_BACKEND == "metax":
    from benchmark import test_megamoe as benchmark_module
    from benchmark.test_megamoe import create_workspace
    from flaggems_vllm import megamoe
    from flaggems_vllm.runtime import device

    # These probes exercise individual JIT helpers and the workspace planner.
    # All full forwards go through the public megamoe entry point.
    from flaggems_vllm.runtime.backend._metax.mega.megamoe.kernel import (  # noqa: flaggems_vllm_dispatch
        _return_packet,
        _symmetric_int8,
        plan_workspace,
    )
    from flaggems_vllm.testing.megamoe import (
        assert_moe_output,
        make_inputs,
        reference,
        validate,
    )

    pytestmark = [
        pytest.mark.megamoe,
        pytest.mark.skipif(device.vendor_name != "metax", reason="MetaX EP kernel"),
    ]

    @pytest.fixture(scope="module")
    def bridge(tmp_path_factory):
        # Use the same explicit build as the benchmark, once per pytest process.
        # Keep the adapters out of the source tree and out of other tests' env.
        host = os.environ.get("MEGAMOE_HOST_LIB")
        device_lib = os.environ.get("MEGAMOE_DEVICE_LIB")
        sdk = Path(os.environ.get("MACA_PATH", "/opt/maca"))
        shmem_lib = os.environ.get("MXSHMEM_DEVICE_LIB")
        if not host or not device_lib:
            output = tmp_path_factory.mktemp("megamoe") / "bridge"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmark.test_megamoe",
                    "--prepare",
                    "build",
                    "--sdk",
                    str(sdk),
                    # Use the mxSHMEM archive target validated on MACA 3.8 C550.
                    # With "native" the adapter crashes during initialization.
                    "--arch",
                    "xcore1000",
                    "--output",
                    str(output),
                ],
                check=True,
                timeout=600,
            )
            host = str(output / "megamoe_host.so")
            device_lib = str(output / "megamoe_sync.bc")
        return host, (
            ("megamoe_sync", device_lib),
            ("mxshmem", shmem_lib or str(sdk / "lib/libmxshmem_device.bc")),
        )

    @pytest.fixture(scope="module")
    def shmem(bridge):
        # Even a local SDK device call requires an initialized SHMEM device state.
        torch.empty(1, device="cuda")
        host, _ = bridge
        library = ctypes.CDLL(host)
        library.mxshmem_broadcast_bytes_wrapper.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        library.mxshmem_all_success_wrapper.argtypes = [ctypes.c_int]
        library.mxshmem_all_success_wrapper.restype = ctypes.c_int
        with pytest.MonkeyPatch.context() as env:
            if "MXSHMEM_BOOTSTRAP" not in os.environ:
                env.setenv("MXSHMEM_BOOTSTRAP", "MPI")
            if "MXSHMEM_SYMMETRIC_SIZE" not in os.environ:
                env.setenv("MXSHMEM_SYMMETRIC_SIZE", "2G")
            library.mxshmem_init_wrapper()
            try:
                yield library
            finally:
                torch.cuda.synchronize()
                library.mxshmem_finalize_wrapper()

    @pytest.fixture
    def workspace(shmem, bridge):
        _, extern_libs = bridge
        with ExitStack() as stack:

            def build(*args, **kwargs):
                return stack.enter_context(
                    create_workspace(
                        *args, shmem=shmem, extern_libs=extern_libs, **kwargs
                    )
                )

            yield build

    @pytest.mark.parametrize(
        "t,h,i,experts,top_k",
        [
            (1, 128, 64, 4, 2),
            (7, 80, 70, 5, 3),
            (33, 256, 128, 8, 4),
        ],
    )
    def test_tensor_contract(t, h, i, experts, top_k, workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(t, h, i, experts, top_k)
        ws = workspace(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        y = megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs)
        expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(y.device)
        assert_moe_output(y, expected)

    def test_dynamic_routes_and_token_counts(workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(65, 128, 64, 8, 2)
        ws = workspace(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        for t, expert in [(65, 7), (3, 0), (33, 6), (0, 0), (65, 1)]:
            current = routes[:t].clone()
            current[:, 0] = expert
            current[:, 1] = -1
            y = megamoe(
                x[:t],
                w1,
                w2,
                weights[:t],
                current,
                s1,
                s2,
                workspace=ws,
                a1_scale=xs[:t],
            )
            expected = reference(
                x[:t], xs[:t], w1, w2, s1, s2, current, weights[:t]
            ).to(y.device)
            assert_moe_output(y, expected)

    def test_noncontiguous_inputs_and_expert_map(workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(9, 128, 64, 4, 2)
        x = x.T.contiguous().T
        routes = routes.T.contiguous().T
        weights = weights.T.contiguous().T
        permutation = torch.tensor([2, 0, 3, 1], device=x.device)
        mapping = torch.argsort(permutation).int()
        ws = workspace(
            x,
            w1[permutation],
            w2[permutation],
            weights,
            routes,
            s1[permutation],
            s2[permutation],
            a1_scale=xs,
            expert_map=mapping,
        )
        y = megamoe(
            x,
            w1[permutation],
            w2[permutation],
            weights,
            routes,
            s1[permutation],
            s2[permutation],
            workspace=ws,
            a1_scale=xs,
            expert_map=mapping,
        )
        expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(y.device)
        assert_moe_output(y, expected)

    def test_single_launch_and_bf16_input(workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(7, 128, 64, 4, 2)
        hidden = (x.float() * xs[:, None]).bfloat16()
        ws = workspace(hidden, w1, w2, weights, routes, s1, s2)
        megamoe(hidden, w1, w2, weights, routes, s1, s2, workspace=ws)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            y = megamoe(hidden, w1, w2, weights, routes, s1, s2, workspace=ws)
            torch.cuda.synchronize()
        assert (
            len(
                [
                    e
                    for e in prof.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA
                ]
            )
            == 1
        )
        cpu = hidden.float().cpu()
        amax = cpu.abs().amax(1)
        scale = torch.where(amax > 0, torch.div(amax, torch.tensor(127.0)), 1.0)
        q = torch.div(cpu, scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        expected = reference(q, scale, w1, w2, s1, s2, routes, weights).to(y.device)
        assert_moe_output(y, expected)

    def test_graph_replay_with_changing_routes(workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(7, 128, 64, 4, 2)
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        ws = workspace(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
            )
        for expert in (0, 3, 1, 2, 0):
            routes[:, 0] = expert
            routes[:, 1] = -1
            graph.replay()
            expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(x.device)
            assert_moe_output(out, expected)
            # The same routes must give identical eager and graph results.
            eager = megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs
            )
            report = _correctness(out, eager, atol=0.0, rtol=0.0)
            assert report["passed"], report

    def test_dense_workspace_occupancy_changes_and_graph(workspace, monkeypatch):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(19, 80, 70, 3, 2)
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        harness = importlib.import_module("benchmark.test_megamoe")
        query = harness.resident_blocks
        strided_w1 = w1.transpose(1, 2).contiguous().transpose(1, 2)

        def forbidden_query(*args):
            raise AssertionError("occupancy queried during an operator call")

        for limit, tokens in ((1, 19), (2, 3), (1, 0), (3, 19)):
            monkeypatch.setattr(harness, "resident_blocks", query)
            current_w1 = w1 if limit == 1 else strided_w1
            ws = workspace(
                x[:tokens],
                current_w1,
                w2,
                weights[:tokens],
                routes[:tokens],
                s1,
                s2,
                a1_scale=xs[:tokens],
                max_tokens=sms * 64,
                ctas_per_sm=limit,
            )
            assert ws.workers <= limit * sms
            monkeypatch.setattr(harness, "resident_blocks", forbidden_query)
            y = megamoe(
                x[:tokens],
                current_w1,
                w2,
                weights[:tokens],
                routes[:tokens],
                s1,
                s2,
                workspace=ws,
                a1_scale=xs[:tokens],
            )
            expected = reference(
                x[:tokens],
                xs[:tokens],
                w1,
                w2,
                s1,
                s2,
                routes[:tokens],
                weights[:tokens],
            ).to(y.device)
            assert_moe_output(y, expected)
        monkeypatch.setattr(harness, "resident_blocks", query)
        ws = workspace(
            x, w1, w2, weights, routes, s1, s2, a1_scale=xs, max_tokens=sms * 64
        )
        monkeypatch.setattr(harness, "resident_blocks", forbidden_query)
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
            )
            torch.cuda.synchronize()
        assert (
            len(
                [
                    event
                    for event in prof.events()
                    if event.device_type == torch.autograd.DeviceType.CUDA
                ]
            )
            == 1
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
            )
        for expert in (2, 0, 1):
            routes[:, 0] = expert
            routes[:, 1] = -1
            graph.replay()
            expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(x.device)
            assert_moe_output(out, expected)

    def test_zero_rows_out_and_unsupported_input(workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(7, 128, 64, 4, 2)
        x.zero_()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
        ws = workspace(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        result = megamoe(
            x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
        )
        assert result is out
        assert torch.count_nonzero(out) == 0
        with pytest.raises(ValueError, match="a1_scale"):
            megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws)
        with pytest.raises(NotImplementedError):
            megamoe(x.float(), w1, w2, weights, routes, s1, s2, workspace=ws)

    def test_public_backend_exports(workspace):
        import flaggems_vllm
        from flaggems_vllm.runtime.backend._metax.ops.megamoe import (  # noqa: flaggems_vllm_dispatch
            megamoe as backend_entry,
        )

        assert flaggems_vllm.megamoe is backend_entry
        assert "workspace" in inspect.signature(backend_entry).parameters
        assert not hasattr(flaggems_vllm, "create_megamoe_workspace")
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(3, 128, 64, 4, 2)
        ws = workspace(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        y = flaggems_vllm.megamoe(
            x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs
        )
        expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(y.device)
        assert_moe_output(y, expected)

    def test_batched_partials_and_empty_graph(workspace):
        # A small resident grid forces several ring generations on modest tensors.
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(2049, 80, 70, 3, 2)
        x = x.T.contiguous().T
        w1 = w1.transpose(1, 2).contiguous().transpose(1, 2)
        w2 = w2.transpose(1, 2).contiguous().transpose(1, 2)
        routes = routes.T.contiguous().T
        weights = weights.T.contiguous().T
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        ws = workspace(
            x,
            w1,
            w2,
            weights,
            routes,
            s1,
            s2,
            a1_scale=xs,
            max_tokens=max(2049, sms * 32),
            workers=8,
            local_output=True,
        )
        expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(x.device)
        out = torch.empty_like(x, dtype=torch.bfloat16)

        def run():
            megamoe(
                x,
                w1,
                w2,
                weights,
                routes,
                s1,
                s2,
                workspace=ws,
                a1_scale=xs,
                out=out,
            )

        run()
        assert_moe_output(out, expected)
        assert bool((ws.buffers[0][24:28] > 0).all()), "pipeline was not exercised"
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        saved_routes = routes.clone()
        for empty in (True, False, True, False):
            routes.copy_(torch.full_like(routes, -1) if empty else saved_routes)
            graph.replay()
            target = torch.zeros_like(expected) if empty else expected
            assert_moe_output(out, target)

    def test_workspace_reuse_without_caching_inputs(workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(7, 80, 70, 4, 2)
        ws = workspace(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        pointers = tuple(buffer.data_ptr() for buffer in ws.buffers)
        y = megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs)
        changed_w1 = w1.neg()
        changed_routes = routes[:5].flip(1)
        actual = megamoe(
            x[:5],
            changed_w1,
            w2,
            weights[:5],
            changed_routes,
            s1,
            s2,
            workspace=ws,
            a1_scale=xs[:5],
        )
        expected = reference(
            x[:5], xs[:5], changed_w1, w2, s1, s2, changed_routes, weights[:5]
        ).to(x.device)
        assert_moe_output(actual, expected)
        assert pointers == tuple(buffer.data_ptr() for buffer in ws.buffers)
        assert y.shape == x.shape

    def test_workspace_is_explicit_and_caller_owned(workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(3, 128, 64, 4, 2)
        first = workspace(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        second = workspace(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        assert first.buffers[0].data_ptr() != second.buffers[0].data_ptr()
        with pytest.raises(FrozenInstanceError):
            first.workers = 1
        with pytest.raises(TypeError, match="workspace"):
            megamoe(x, w1, w2, weights, routes, s1, s2, a1_scale=xs)
        for ws in (first, second, first):
            actual = megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs
            )
            expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(x.device)
            assert_moe_output(actual, expected)

    def test_workspace_capacity_and_fixed_launch(workspace, monkeypatch):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(8, 80, 70, 4, 2)
        ws = workspace(
            x[:7],
            w1,
            w2,
            weights[:7],
            routes[:7],
            s1,
            s2,
            a1_scale=xs[:7],
            max_tokens=7,
            workers=3,
            local_output=True,
        )
        harness = importlib.import_module("benchmark.test_megamoe")

        def forbidden_query(*args):
            raise AssertionError("occupancy queried during an operator call")

        monkeypatch.setattr(harness, "resident_blocks", forbidden_query)
        actual = megamoe(
            x[:7],
            w1,
            w2,
            weights[:7],
            routes[:7],
            s1,
            s2,
            workspace=ws,
            a1_scale=xs[:7],
        )
        expected = reference(x[:7], xs[:7], w1, w2, s1, s2, routes[:7], weights[:7]).to(
            x.device
        )
        assert_moe_output(actual, expected)
        assert ws.workers == 3
        with pytest.raises(ValueError, match="capacity"):
            megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs)

    @triton.jit
    def _quantization_probe(X, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        x = tl.load(X + row * WIDTH + cols, cols < WIDTH, other=0).to(tl.float32)
        q, scale = _symmetric_int8(x)
        tl.store(Q + row * WIDTH + cols, q, cols < WIDTH)
        tl.store(S + row, scale)

    @pytest.mark.parametrize("width", [9, 129])
    def test_formula_quantization_zero_ties_and_tail(width):
        cpu = torch.zeros((3, width), dtype=torch.bfloat16)
        cpu[1, :9] = torch.tensor([127, -127, 126.5, -126.5, 0.5, -0.5, 1.5, -1.5, 0])
        cpu[2, :4] = torch.tensor([1.828125, 0.9140625, -1.828125, -0.9140625])
        values = cpu.float()
        amax = values.abs().amax(1)
        expected_scale = torch.where(
            amax > 0, torch.div(amax, torch.tensor(127.0)), 1.0
        )
        expected_q = (
            torch.div(values, expected_scale[:, None])
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
        )
        x = cpu.cuda()
        q = torch.empty(x.shape, device=x.device, dtype=torch.int8)
        scale = torch.empty((3,), device=x.device, dtype=torch.float32)
        _quantization_probe[(3,)](x, q, scale, width, triton.next_power_of_2(width))
        torch.testing.assert_close(q.cpu(), expected_q, rtol=0, atol=0)
        torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0, atol=0)

    @pytest.mark.parametrize("workers", [1, 8])
    def test_rank_reduction_replay(workspace, workers):
        # A single producer still exercises both the serial and pipelined protocol.
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(17, 80, 70, 5, 3)
        ws = workspace(
            x,
            w1,
            w2,
            weights,
            routes,
            s1,
            s2,
            a1_scale=xs,
            max_tokens=33,
            workers=workers,
            rank_reduce=True,
        )
        out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
        megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
            )
        for expert in (4, -1, 0, 3, -1, 1):
            routes.fill_(-1)
            routes[:, 0] = expert
            x.neg_()
            for _ in range(5):
                graph.replay()
            expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(x.device)
            assert_moe_output(out, expected)
            if expert == -1:
                assert torch.count_nonzero(out) == 0
        for tokens in (0, 3, 17):
            y = megamoe(
                x[:tokens],
                w1,
                w2,
                weights[:tokens],
                routes[:tokens],
                s1,
                s2,
                workspace=ws,
                a1_scale=xs[:tokens],
            )
            expected = reference(
                x[:tokens],
                xs[:tokens],
                w1,
                w2,
                s1,
                s2,
                routes[:tokens],
                weights[:tokens],
            ).to(x.device)
            assert_moe_output(y, expected)

    def test_workspace_budget_too_small(workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(17, 128, 64, 4, 2)
        with pytest.raises(ValueError, match="workspace budget"):
            workspace(
                x,
                w1,
                w2,
                weights,
                routes,
                s1,
                s2,
                a1_scale=xs,
                workspace_budget_bytes=1,
            )

    @pytest.mark.parametrize("rank_reduce", [False, True])
    def test_workspace_budget_graph_replay(workspace, rank_reduce):
        # A single rank owns all routes. Two active slots overflow the pool,
        # while one slot fits. The odd token count leaves a partial final window.
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(193, 640, 128, 4, 2)
        args = (x, w1, w2, weights, routes, s1, s2)
        ws = workspace(
            *args,
            a1_scale=xs,
            workers=2,
            local_output=True,
            rank_reduce=rank_reduce,
            block_m=16,
            workspace_budget_bytes=1 << 20,
        )
        assert 0 < ws.window_tokens < len(x) and len(x) % ws.window_tokens
        assert (
            triton.cdiv(len(x), ws.bm) * ws.bm
            <= ws.buffers[8].shape[0]
            < routes.numel()
        )
        assert ws.buffers[11].data_ptr() == ws.expert_partials.data_ptr()

        original = routes.clone()
        out = torch.empty_like(x, dtype=torch.bfloat16)
        megamoe(*args, workspace=ws, a1_scale=xs, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            megamoe(*args, workspace=ws, a1_scale=xs, out=out)
        for active in (2, 1, 2, 0, 2):
            routes.fill_(-1)
            if active == 2:
                routes.copy_(original)
            elif active == 1:
                routes[:, 0] = 0
            x.neg_()
            ws.expert_partials.fill_(float("nan"))
            graph.replay()
            expected = reference(x, xs, w1, w2, s1, s2, routes, weights)
            assert_moe_output(out, expected)
            if active < 2:
                assert int(ws.buffers[0][1]) == active * triton.cdiv(len(x), ws.bm)

    def test_offset_peer_allocation(workspace):
        # Four-byte aligned peers are legal, but must not take the 32-byte IO path.
        storage = []

        def allocate(nbytes):
            allocation = torch.full(
                (nbytes + 64,), 0x5A, device="cuda", dtype=torch.uint8
            )
            target = allocation[4 : 4 + nbytes]
            target.zero_()
            storage.append((allocation, nbytes))
            return torch.tensor([target.data_ptr()], device="cuda", dtype=torch.int64)

        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(7, 128, 64, 4, 2)
        ws = workspace(
            x, w1, w2, weights, routes, s1, s2, a1_scale=xs, allocate_symmetric=allocate
        )
        assert ws.peer_alignment == 1
        out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
        megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
            )
        routes[:, 1] = -1
        graph.replay()
        expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(x.device)
        assert_moe_output(out, expected)
        for allocation, nbytes in storage:
            assert bool((allocation[:4] == 0x5A).all())
            assert bool((allocation[4 + nbytes :] == 0x5A).all())

    @pytest.mark.parametrize(
        "t,h,i,e,k,capacity",
        [
            (193, 640, 192, 8, 3, 257),
            (257, 1152, 384, 12, 4, 512),
            (129, 1536, 384, 16, 4, 768),
        ],
    )
    def test_resource_schedule_column_tail_graph(t, h, i, e, k, capacity, workspace):
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(t, h, i, e, k)
        ws = workspace(
            x,
            w1,
            w2,
            weights,
            routes,
            s1,
            s2,
            a1_scale=xs,
            max_tokens=capacity,
            workers=8,
            rank_reduce=True,
        )
        out = torch.empty_like(x, dtype=torch.bfloat16)
        megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
            )
        for expert in (0, e - 1, -1, 2):
            routes.fill_(-1)
            routes[:, 0] = expert
            x.neg_()
            graph.replay()
            expected = reference(x, xs, w1, w2, s1, s2, routes, weights).to(x.device)
            assert_moe_output(out, expected)
            assert torch.isfinite(out).all()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            graph.replay()
            torch.cuda.synchronize()
        events = [
            e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert len(events) == 1

    def test_resource_schedule_unroll_remainders(workspace):
        test_resource_schedule_column_tail_graph(129, 1408, 640, 16, 4, 768, workspace)

    @pytest.mark.parametrize("workers", [1, 2])
    def test_local_output_worker_boundary_graph(workspace, workers):
        # Twelve M16 blocks exceed both the pipeline threshold and one scratch batch.
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(96, 128, 64, 4, 2)
        routes[:, 0] = 0
        routes[:, 1] = 1
        ws = workspace(
            x,
            w1,
            w2,
            weights,
            routes,
            s1,
            s2,
            a1_scale=xs,
            workers=workers,
            local_output=True,
            rank_reduce=False,
            block_m=16,
        )
        assert ws.workers == workers and ws.local_output and not ws.rank_reduce
        out = torch.empty_like(x, dtype=torch.bfloat16)

        def check(actual, current_x, current_xs, current_routes, current_weights):
            expected = reference(
                current_x,
                current_xs,
                w1,
                w2,
                s1,
                s2,
                current_routes,
                current_weights,
            ).to(x.device)
            assert_moe_output(actual, expected)
            assert torch.isfinite(actual).all()

        ws.expert_partials.fill_(float("nan"))
        megamoe(x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out)
        check(out, x, xs, routes, weights)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
            )
        for first, second in ((0, 1), (2, 3), (-1, -1), (1, 0)):
            routes[:, 0] = first
            routes[:, 1] = second
            x.neg_()
            ws.expert_partials.fill_(float("nan"))
            graph.replay()
            check(out, x, xs, routes, weights)
        for tokens in (0, 16, 32, 96):
            ws.expert_partials.fill_(float("nan"))
            actual = megamoe(
                x[:tokens],
                w1,
                w2,
                weights[:tokens],
                routes[:tokens],
                s1,
                s2,
                workspace=ws,
                a1_scale=xs[:tokens],
            )
            check(actual, x[:tokens], xs[:tokens], routes[:tokens], weights[:tokens])
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            graph.replay()
            torch.cuda.synchronize()
        assert (
            len(
                [
                    e
                    for e in prof.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA
                ]
            )
            == 1
        )

    @triton.jit
    def _return_packet_probe(
        OUT,
        WORLD: tl.constexpr,
        CAPACITY: tl.constexpr,
        STRIPED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        task = tl.arange(0, BLOCK)
        packet = _return_packet(task, WORLD, CAPACITY, STRIPED)
        tl.store(OUT + task, packet, task < triton.cdiv(WORLD * CAPACITY, 16))

    @pytest.mark.parametrize(
        "world,capacity,striped",
        [(2, 32, True), (4, 64, True), (8, 16, True), (3, 33, False)],
    )
    def test_return_packet_order(world, capacity, striped):
        packets = triton.cdiv(world * capacity, 16)
        output = torch.empty((packets,), device="cuda", dtype=torch.int32)
        _return_packet_probe[(1,)](
            output, world, capacity, striped, triton.next_power_of_2(packets)
        )
        if striped:
            expected = [
                rank * (capacity // 16) + packet
                for packet in range(capacity // 16)
                for rank in range(world)
            ]
        else:
            expected = list(range(packets))
        actual = output.cpu().tolist()
        assert actual == expected
        assert sorted(actual) == list(range(packets))

    def test_output_accuracy_policy_rejects_invalid_results():
        expected = torch.ones((4, 4), dtype=torch.bfloat16)
        assert_moe_output(expected.clone(), expected)
        assert_moe_output(expected + 1 / 256, expected)
        for value in (
            expected + 1 / 128,
            expected * float("nan"),
            expected * float("inf"),
        ):
            with pytest.raises(AssertionError):
                assert_moe_output(value, expected)
        zero = torch.zeros_like(expected)
        assert_moe_output(zero, zero)
        with pytest.raises(AssertionError):
            assert_moe_output(torch.full_like(zero, 1e-30), zero)
        empty = expected[:0]
        assert_moe_output(empty, empty)
        with pytest.raises(AssertionError):
            assert_moe_output(expected[:1], expected)
        with pytest.raises(AssertionError):
            assert_moe_output(expected.float(), expected)

    def _cpu_block_reference(
        pool, scales, weights, w1, s1, w2, s2, experts, blocks, block_m
    ):
        """Evaluate the packed expert rows without requiring vendor vLLM extensions."""
        rows = blocks * block_m
        x = pool[:rows].cpu().int().view(blocks, block_m, -1)
        ids = experts.cpu().long()
        # The oracle packs gate and up in alternating groups of eight channels.
        gu = torch.bmm(x, w1.cpu().int()[ids].transpose(1, 2)).float()
        gu = gu * scales[:rows].cpu().view(blocks, block_m, 1) * s1.cpu()[ids]
        gu = gu.bfloat16().view(rows, -1, 2, 8).transpose(1, 2).reshape(rows, -1)
        gate, up = gu.float().chunk(2, dim=1)
        silu = (gate / (1 + torch.exp(-gate))).bfloat16()
        act = (silu.float() * up).bfloat16()
        amax = act.float().abs().amax(dim=1, keepdim=True)
        scale = torch.where(amax > 0, torch.div(amax, 127.0), 1.0)
        q = (act.float() / scale).round().clamp(-127, 127).to(torch.int8)
        partial = torch.bmm(
            q.int().view(blocks, block_m, -1), w2.cpu().int()[ids].transpose(1, 2)
        ).float()
        partial = partial * scale.view(blocks, block_m, 1) * s2.cpu()[ids]
        partial = partial.reshape(rows, -1) * weights[:rows].cpu().view(rows, 1)
        return (
            q.to(pool.device),
            scale.to(pool.device),
            partial.bfloat16().to(pool.device),
            act,
            gu,
        )

    @pytest.mark.parametrize("rank_reduce", [False, True])
    def test_strict_formula_and_dispatch_graph(workspace, shmem, rank_reduce):
        # Use the benchmark's exact checks with independent CPU intermediates.
        x, xs, w1, w2, s1, s2, routes, weights = make_inputs(17, 128, 128, 4, 2)
        ws = workspace(
            x,
            w1,
            w2,
            weights,
            routes,
            s1,
            s2,
            a1_scale=xs,
            workers=8,
            rank_reduce=rank_reduce,
        )
        out = torch.empty_like(x, dtype=torch.bfloat16)

        def run():
            megamoe(
                x, w1, w2, weights, routes, s1, s2, workspace=ws, a1_scale=xs, out=out
            )

        def check(phase):
            expected = reference(x, xs, w1, w2, s1, s2, routes, weights)
            assert_moe_output(out, expected)
            shared = {
                "input_int8": x.cpu().unsqueeze(0),
                "input_scales": xs.cpu().unsqueeze(0),
                "topk_idx": routes.cpu().unsqueeze(0),
                "topk_weights": weights.cpu().unsqueeze(0),
            }
            assert validate(
                ws,
                w1,
                w2,
                s1,
                s2,
                out,
                routes,
                {"output": expected},
                shared,
                shmem,
                True,
                phase,
                formula_reference=_cpu_block_reference,
            )

        run()
        check("eager")
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        x.neg_()
        routes[:, 0] = 3
        routes[:, 1] = -1
        graph.replay()
        check("graph_changed_inputs_and_routes")
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            graph.replay()
            torch.cuda.synchronize()
        events = [
            e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert len(events) == 1

    def test_dispatch_scales_with_work_and_resources():
        plans = [
            plan_workspace(
                capacity=1024 * scale,
                top_k=4,
                local_experts=16 * scale,
                hidden=768,
                intermediate=256,
                world_size=2,
                multiprocessors=32 * scale,
            )
            for scale in (1, 2, 3, 4, 7)
        ]
        first = plans[0]
        for scale, plan in zip((1, 2, 3, 4, 7), plans):
            assert (plan.bm, plan.bn, plan.bk, plan.stages) == (
                first.bm,
                first.bn,
                first.bk,
                first.stages,
            )
            assert (plan.local_output, plan.rank_reduce) == (
                first.local_output,
                first.rank_reduce,
            )
            assert plan.workers == first.workers * scale

    def test_dispatch_preserves_explicit_configuration():
        arguments = dict(
            capacity=257,
            top_k=3,
            local_experts=7,
            hidden=640,
            intermediate=192,
            world_size=2,
            multiprocessors=13,
            workers=3,
            local_output=False,
            rank_reduce=False,
            block_m=32,
            block_n=64,
            block_k=64,
            stages=3,
        )
        plan = plan_workspace(**arguments)
        assert (plan.bm, plan.bn, plan.bk, plan.stages, plan.workers) == (
            32,
            64,
            64,
            3,
            3,
        )
        assert not plan.local_output
        assert not plan.rank_reduce
        with pytest.raises(ValueError, match="positive CTA budget"):
            plan_workspace(**dict(arguments, workers=0))

    def test_metax_bridge_build(tmp_path, monkeypatch):
        import hashlib

        output = tmp_path / "build"
        calls = []

        def compile_source(command, *, input, check, timeout):
            assert check and timeout > 0
            assert command.count("-") == 1
            calls.append((command, input))

        monkeypatch.setattr(subprocess, "run", compile_source)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "test_megamoe.py",
                "build",
                "--arch",
                "xcore1000",
                "--sdk",
                str(tmp_path),
                "--output",
                str(output),
            ],
        )
        benchmark_module._prepare_bridge()
        (host, source), (device, device_source) = calls
        assert source == device_source
        assert b"mxshmem_init_wrapper" in source and b"flaggems_mxshmem_fence" in source
        assert "-shared" in host and "-DMEGAMOE_DEVICE_LIBRARY" in device
        build = json.loads((output / "build.json").read_text())
        assert build["source_sha256"] == hashlib.sha256(source).hexdigest()

    def test_metax_canonical_rank_slice(tmp_path, monkeypatch):
        files = {}
        for name, tensors in (
            ("shared", {"topk_idx": torch.arange(16).reshape(2, 1, 8)}),
            ("experts", {"l1_weight_int8": torch.arange(256)}),
        ):
            path = tmp_path / f"{name}.pt"
            torch.save(tensors, path)
            files[name] = {"name": path.name, "sha256": _int8_baseline.sha256(path)}
        shape = dict(
            hidden_size=2048,
            moe_intermediate_size=512,
            num_experts=256,
            num_experts_per_tok=8,
            tokens_per_rank_capacity=1,
        )
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"shape": shape, "files": files}))
        monkeypatch.setenv("MEGAMOE_DATA_VERIFY_SHA256", "1")
        load = benchmark_module._load_metax_data
        _, shared, local = load(tmp_path, 1, 2, 1)
        assert shared["topk_idx"].shape == (2, 1, 8)
        assert torch.equal(local["l1_weight_int8"], torch.arange(128, 256))
        with pytest.raises(ValueError, match="invalid EP rank"):
            load(tmp_path, 2, 2, 1)
        with pytest.raises(ValueError, match="tokens"):
            load(tmp_path, 1, 2, 2)
        del files["experts"]["sha256"]
        manifest.write_text(json.dumps({"shape": shape, "files": files}))
        with pytest.raises(ValueError, match="missing SHA256"):
            load(tmp_path, 1, 2, 1)

    @pytest.fixture
    def compare_arguments(tmp_path, monkeypatch):
        data = tmp_path / "data"
        data.mkdir()
        (data / "manifest.json").write_text(
            json.dumps(
                {
                    "shape": {
                        "hidden_size": 2048,
                        "moe_intermediate_size": 512,
                        "num_experts": 256,
                        "num_experts_per_tok": 8,
                    }
                }
            )
        )
        for name in ("host.so", "sync.bc", "shmem.bc"):
            (tmp_path / name).write_bytes(b"planning-only")
        monkeypatch.setenv("MACA_PATH", "/opt/maca")
        monkeypatch.setenv("MEGAMOE_DEVICE_LIB", str(tmp_path / "sync.bc"))
        monkeypatch.setenv("MXSHMEM_DEVICE_LIB", str(tmp_path / "shmem.bc"))
        return [
            "--data",
            str(data),
            "--model",
            str(tmp_path / "model"),
            "--host-lib",
            str(tmp_path / "host.so"),
            "--devices",
            "0,1,2,3,4,5,6,7",
            "--output",
            str(tmp_path / "results"),
        ]

    def test_official_benchmark_plans_full_graph_matrix(compare_arguments):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmark.test_megamoe",
                *compare_arguments,
                "--dry-run",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        output = Path(compare_arguments[-1])
        manifest = json.loads((output / "manifest.json").read_text())
        plan = json.loads((output / "launch-plan.json").read_text())
        assert manifest["full_53_shape_ep248"]
        assert manifest["modes"] == ["graph"]
        assert (manifest["warmup"], manifest["iterations"], manifest["repeats"]) == (
            20,
            100,
            5,
        )
        assert len(manifest["tokens"]) == 53
        assert manifest["tokens"] == list(benchmark_module.COMPREHENSIVE_TOKENS)
        assert str(root / "baseline/megamoe_int8.py") in manifest["source_sha256"]
        assert [(v["ep"], v["role"]) for v in plan["launches"]] == [
            (ep, role) for ep in (2, 4, 8) for role in ("baseline", "candidate")
        ]
        for launch in plan["launches"]:
            command = launch["command"]
            assert "--graph-profile" in command
            assert "artifacts/" not in " ".join(command)
            worker = (
                "graph_baseline.py"
                if launch["role"] == "baseline"
                else "graph_candidate.py"
            )
            assert command.count("--worker") == 1
            assert command[command.index("--worker") + 1] == worker.removesuffix(
                ".py"
            ).replace("_", "-")
            assert "--rank-launcher" in command
            assert any(value.endswith("benchmark/test_megamoe.py") for value in command)
            if launch["role"] == "candidate":
                assert "--check-formula" in command
        assert plan["dry_run"] and not (output / "summary.json").exists()

    @pytest.mark.parametrize(
        "extra",
        [
            ["--devices", "0,0,1,2,3,4,5,6"],
            ["--devices", "0,1"],
            ["--tokens", "3"],
        ],
    )
    def test_matrix_rejects_invalid_selection(compare_arguments, extra):
        with pytest.raises(SystemExit) as error:
            benchmark_module.main([*compare_arguments, *extra, "--dry-run"])
        assert error.value.code == 2

    @pytest.mark.parametrize("bad_names", [[], ["_megamoe", "copy"], ["gemm"]])
    def test_profiles_require_one_complete_megamoe_kernel(tmp_path, bad_names):
        for role in ("baseline", "candidate"):
            folder = tmp_path / f"audit-{role}"
            folder.mkdir()
            for rank in range(2):
                record = {
                    "tokens": 1,
                    "profile_kernel_names": (
                        ["native"] if role == "baseline" else ["_megamoe"]
                    ),
                }
                (folder / f"np2-rank{rank}.jsonl").write_text(
                    (json.dumps(record) + "\n") * (5 if role == "baseline" else 1)
                )
        benchmark_module.validate_kernel_profiles(tmp_path, 2, [1])
        (tmp_path / "audit-candidate/np2-rank1.jsonl").write_text(
            json.dumps({"tokens": 1, "profile_kernel_names": bad_names}) + "\n"
        )
        with pytest.raises(AssertionError):
            benchmark_module.validate_kernel_profiles(tmp_path, 2, [1])

    def _paired_benchmark(monkeypatch, tmp_path, complete):
        bench = importlib.import_module("benchmark.test_megamoe")
        monkeypatch.setattr(
            bench,
            "Config",
            SimpleNamespace(
                mode=bench.BenchMode.KERNEL,
                warm_up=bench.DEFAULT_WARMUP_TIME,
                repetition=bench.DEFAULT_ITER_TIME,
            ),
        )
        for key in ("MEGAMOE_DATA_DIR", "MEGAMOE_MODEL_DIR", "MEGAMOE_HOST_LIB"):
            monkeypatch.setenv(key, str(tmp_path))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
        monkeypatch.setenv("MEGAMOE_BENCHMARK_OUTPUT", str(tmp_path / "results"))
        calls = []

        def execute(command, **kwargs):
            calls.append(command)
            output = Path(command[command.index("--output") + 1])
            output.mkdir()
            report = {"complete": complete, "results": {"graph": {}}}
            for ep in (2, 4, 8):
                report["results"]["graph"][str(ep)] = {
                    "complete": complete,
                    "rows": [
                        {
                            "tokens_per_rank": 1,
                            "vllm_ms": 2.0,
                            "megamoe_ms": 1.0,
                            "correctness": True,
                            "baseline_valid": True,
                            "timing_valid": True,
                        }
                    ],
                }
            (output / "summary.json").write_text(json.dumps(report))

        monkeypatch.setattr(bench.subprocess, "run", execute)
        instance = bench.MegaMoEBenchmark()
        instance.shapes = [(1, 2048, 512, 256, 8, ep) for ep in (2, 4, 8)]
        return bench, instance, calls

    def test_framework_reports_distinct_sides_from_one_pair(monkeypatch, tmp_path):
        bench, instance, calls = _paired_benchmark(monkeypatch, tmp_path, True)
        for ep in (2, 4, 8):
            shape = (1, 2048, 512, 256, 8, ep)
            assert instance.get_latency(bench._baseline_latency, *shape) == 2.0
            assert instance.get_latency(bench._candidate_latency, *shape) == 1.0
        assert len(calls) == 1

    def test_framework_rejects_incomplete_matrix(monkeypatch, tmp_path):
        bench, instance, calls = _paired_benchmark(monkeypatch, tmp_path, False)
        with pytest.raises(RuntimeError, match="Incomplete paired benchmark"):
            instance.get_latency(bench._candidate_latency, 1, 2048, 512, 256, 8, 2)
        assert len(calls) == 1

    def test_summary_outputs_are_written_atomically(tmp_path):
        row = dict(
            tokens_per_rank=1,
            vllm_ms=2.0,
            megamoe_ms=1.0,
            speedup=2.0,
            correctness=True,
            baseline_valid=True,
            timing_valid=True,
        )
        result = {"ranks": 2, "complete": True, "rows": [row]}
        benchmark_module._summary_write_report(tmp_path, result)
        assert json.loads((tmp_path / "summary-np2.json").read_text()) == result
        csv = (tmp_path / "summary-np2.csv").read_text()
        assert "tokens_per_rank,vllm_ms,megamoe_ms,speedup" in csv
        assert "1,2.0,1.0,2.0,True,True,True" in csv
        assert not list(tmp_path.glob("*.tmp"))

else:
    # The worker cache and CUDA device must be selected before these imports.
    # isort: off
    import flaggems_vllm  # noqa: E402
    from baseline import megamoe_fp8 as _fp8_baseline  # noqa: E402

    _IS_ASCEND = flaggems_vllm.vendor_name == "ascend"
    from flaggems_vllm.testing.megamoe import StandaloneNvshmem  # noqa: E402
    from flaggems_vllm.testing.megamoe import (  # noqa: E402
        ascend_reference,
        check_ascend_output,
        configure_descriptor_allocator,
        interleave_l1_gate_up_rows,
        make_ascend_inputs,
        make_context,
        pool_tokens,
        require_ascend,
        run_ascend_workers,
        shmem_rendezvous,
    )
    from flaggems_vllm.utils.triton_version_utils import has_triton_tle  # noqa: E402

    # isort: on

    HYGON_CANONICAL_DATA = _int8_baseline.DEFAULT_DATA_DIR

    def _is_hopper():
        return (
            flaggems_vllm.vendor_name == "nvidia"
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] == 9
        )

    def _hygon_arch() -> str:
        if flaggems_vllm.vendor_name != "hygon" or not torch.cuda.is_available():
            return ""
        properties = torch.cuda.get_device_properties(0)
        return str(getattr(properties, "gcnArchName", "")).split(":", 1)[0]

    def _is_hygon_gfx936() -> bool:
        return _hygon_arch() == "gfx936"

    def _is_hygon_gfx938() -> bool:
        return _hygon_arch() == "gfx938"

    def _run_torchrun(worker_arguments, *, num_ranks=2, timeout=900):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            master_port = listener.getsockname()[1]
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--master-addr",
            "127.0.0.1",
            "--master-port",
            str(master_port),
            "--nproc-per-node",
            str(num_ranks),
            *worker_arguments,
        ]
        repo_root = str(Path(__file__).resolve().parent.parent)
        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH")
        if existing_pythonpath:
            entries = existing_pythonpath.split(os.pathsep)
            if repo_root not in entries:
                env["PYTHONPATH"] = os.pathsep.join([repo_root, existing_pythonpath])
        else:
            env["PYTHONPATH"] = repo_root
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        if completed.returncode:
            pytest.fail(completed.stdout + completed.stderr)

    @pytest.mark.skipif(
        not (_is_hopper() and has_triton_tle(3, 6, 0)),
        reason="requires Hopper with FlagTree TLE",
    )
    def test_megamoe_fp8_is_exported_on_hopper():
        from flaggems_vllm.runtime.backend._nvidia.hopper.ops import (  # noqa: flaggems_vllm_dispatch
            megamoe as hopper_megamoe,
        )

        assert callable(hopper_megamoe.megamoe_fp8)
        assert flaggems_vllm.megamoe_fp8 is hopper_megamoe.megamoe_fp8

    @dataclass(frozen=True)
    class _AccuracyConfig:
        num_ranks: int = 2
        tokens: int = 2
        hidden: int = 128
        intermediate: int = 128
        num_experts: int = 2
        topk: int = 1
        stages: int = 2
        max_recv: int = 128

    def _make_accuracy_inputs(config: _AccuracyConfig, rank: int, device):
        generator = torch.Generator().manual_seed(20261105)
        fp8 = torch.float8_e4m3fn

        inputs = torch.randn(
            config.num_ranks,
            config.tokens,
            config.hidden,
            generator=generator,
        ).mul_(0.25)
        input_scales = (
            torch.rand(
                config.num_ranks,
                config.tokens,
                config.hidden // 128,
                generator=generator,
            )
            .mul_(0.25)
            .add_(0.75)
        )
        w1_logical = torch.randn(
            config.num_experts,
            2 * config.intermediate,
            config.hidden,
            generator=generator,
        ).mul_(0.125)
        w1_scales = (
            torch.rand(
                config.num_experts,
                config.intermediate // 64,
                config.hidden // 128,
                generator=generator,
            )
            .mul_(0.25)
            .add_(0.75)
        )
        w2 = torch.randn(
            config.num_experts,
            config.hidden,
            config.intermediate,
            generator=generator,
        ).mul_(0.125)
        w2_scales = (
            torch.rand(
                config.num_experts,
                config.hidden // 128,
                config.intermediate // 128,
                generator=generator,
            )
            .mul_(0.25)
            .add_(0.75)
        )

        inputs = inputs.to(device=device, dtype=fp8)
        input_scales = input_scales.to(device)
        w1_logical = w1_logical.to(device=device, dtype=fp8)
        w1_scales = w1_scales.to(device)
        w2 = w2.to(device=device, dtype=fp8)
        w2_scales = w2_scales.to(device)
        w1_packed = interleave_l1_gate_up_rows(w1_logical)

        topk_all = torch.empty(
            config.num_ranks,
            config.tokens,
            config.topk,
            dtype=torch.int64,
        )
        for source_rank in range(config.num_ranks):
            topk_all[source_rank].fill_(1 - source_rank)
        topk_weights = torch.tensor(
            [[0.75], [1.25]], dtype=torch.float32, device=device
        )

        local_slice = slice(rank, rank + 1)
        operands = (
            inputs[rank].contiguous(),
            input_scales[rank].contiguous(),
            topk_all[rank].to(device),
            topk_weights,
            w1_packed[local_slice].contiguous(),
            w1_scales[local_slice].contiguous(),
            w2[local_slice].contiguous(),
            w2_scales[local_slice].contiguous(),
        )
        reference_inputs = (
            inputs[rank],
            input_scales[rank],
            topk_all[rank].to(device),
            topk_weights,
            w1_logical,
            w1_scales,
            w2,
            w2_scales,
        )
        return operands, reference_inputs, topk_all

    def _reference_megamoe(
        input_fp8,
        input_scales,
        topk_ids,
        topk_weights,
        w1,
        w1_scales,
        w2,
        w2_scales,
    ):
        tokens, hidden = input_fp8.shape
        intermediate = w2.shape[-1]
        output = torch.zeros(
            tokens, hidden, dtype=torch.float32, device=input_fp8.device
        )

        for token in range(tokens):
            for route in range(topk_ids.shape[1]):
                expert = int(topk_ids[token, route])
                l1 = torch.zeros(
                    2 * intermediate, dtype=torch.float32, device=input_fp8.device
                )
                for n_block in range((2 * intermediate) // 128):
                    n_start = n_block * 128
                    for k_block in range(hidden // 128):
                        k_start = k_block * 128
                        product = (
                            input_fp8[token, k_start : k_start + 128].float()
                            @ w1[
                                expert,
                                n_start : n_start + 128,
                                k_start : k_start + 128,
                            ]
                            .float()
                            .T
                        )
                        l1[n_start : n_start + 128] += product * (
                            input_scales[token, k_block]
                            * w1_scales[expert, n_block, k_block]
                        )

                gate, up = l1.chunk(2)
                swiglu = gate / (1.0 + torch.exp(-gate)) * up
                route_weight = topk_weights[token, route]
                segments = swiglu.reshape(intermediate // 64, 64)
                amax = segments.abs().amax(dim=1) * route_weight.abs()
                scaled = amax / 448.0
                segment_scales = torch.where(
                    scaled > 0,
                    torch.exp2(torch.ceil(torch.log2(scaled))),
                    torch.ones_like(scaled),
                )
                quantized = (segments * (route_weight / segment_scales)[:, None]).to(
                    torch.float8_e4m3fn
                )

                partial = torch.zeros(
                    hidden, dtype=torch.float32, device=input_fp8.device
                )
                for n_block in range(hidden // 128):
                    n_start = n_block * 128
                    for k_block in range(intermediate // 128):
                        k_start = k_block * 128
                        weight_scale = w2_scales[expert, n_block, k_block]
                        low = (
                            quantized[2 * k_block].float()
                            @ w2[
                                expert,
                                n_start : n_start + 128,
                                k_start : k_start + 64,
                            ]
                            .float()
                            .T
                        )
                        high = (
                            quantized[2 * k_block + 1].float()
                            @ w2[
                                expert,
                                n_start : n_start + 128,
                                k_start + 64 : k_start + 128,
                            ]
                            .float()
                            .T
                        )
                        partial[n_start : n_start + 128] += weight_scale * (
                            low * segment_scales[2 * k_block]
                            + high * segment_scales[2 * k_block + 1]
                        )
                output[token] += partial.to(torch.bfloat16).float()

        return output.to(torch.bfloat16)

    def _run_accuracy_worker() -> None:
        config = _AccuracyConfig()
        with StandaloneNvshmem() as runtime:
            assert runtime.world_size == config.num_ranks
            configure_descriptor_allocator(runtime.device)
            operands, reference_inputs, topk_all = _make_accuracy_inputs(
                config, runtime.rank, runtime.device
            )
            pool_size = pool_tokens(topk_all, config)
            context = make_context(config, runtime, pool_size)
            output = flaggems_vllm.megamoe_fp8(
                *operands,
                context,
                stages=config.stages,
            )
            torch.cuda.synchronize(runtime.device)
            reference = _reference_megamoe(*reference_inputs)

            relative_l2 = (
                output.float() - reference.float()
            ).norm() / reference.float().norm().clamp_min(1e-12)
            cosine = torch.nn.functional.cosine_similarity(
                output.float().flatten(), reference.float().flatten(), dim=0
            )
            assert float(relative_l2) < 0.02, relative_l2
            assert float(cosine) > 0.999, cosine

    @pytest.mark.skipif(
        not (_is_hopper() and has_triton_tle(3, 6, 0)),
        reason="requires Hopper with FlagTree TLE",
    )
    def test_megamoe_fp8_accuracy(monkeypatch):
        if torch.cuda.device_count() < 2:
            pytest.skip("requires two visible Hopper GPUs")

        # This single-node accuracy case communicates through CUDA P2P.
        monkeypatch.setenv("NVSHMEM_REMOTE_TRANSPORT", "none")
        _run_torchrun(
            [str(Path(__file__).resolve()), "--accuracy-worker"],
        )

    def _run_int8_hygon_accuracy_worker(args) -> None:
        required = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
        missing = [name for name in required if name not in os.environ]
        if missing:
            raise RuntimeError(
                f"run with torchrun; missing environment variables: {missing}"
            )
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if world_size != args.world_size:
            raise ValueError(
                f"torchrun WORLD_SIZE={world_size} does not match --world-size={args.world_size}"
            )

        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        runtime = None
        try:
            if rank == 0:
                _int8_baseline.compile_host_library(args.host_library)
            dist.barrier()
            runtime = _int8_baseline.DushmemRuntime(
                ctypes.CDLL(str(args.host_library)), rank, world_size, local_rank
            )
            runtime.initialize()

            _, shared_cpu, local_cpu = _int8_baseline.load_canonical(
                args.data_dir,
                rank,
                world_size,
                args.tokens,
                verify=False,
            )
            weights = _int8_baseline.make_weights(local_cpu, device)
            context = _int8_baseline.make_context(
                runtime, args.tokens, device, args.ncta, args.sync_max_spins
            )
            input_int8 = (
                shared_cpu["input_int8"][rank, : args.tokens].contiguous().to(device)
            )
            input_scales = (
                shared_cpu["input_scales"][rank, : args.tokens].contiguous().to(device)
            )
            topk_ids = (
                shared_cpu["topk_idx"][rank, : args.tokens].contiguous().to(device)
            )
            topk_weights = (
                shared_cpu["topk_weights"][rank, : args.tokens].contiguous().to(device)
            )

            expected = _int8_baseline.cpu_reference(
                shared_cpu,
                local_cpu,
                rank,
                world_size,
                args.tokens,
            )
            dist.barrier()
            output = flaggems_vllm.megamoe_int8(
                input_int8,
                input_scales,
                topk_ids,
                topk_weights,
                weights,
                context,
            )
            context.raise_if_sync_failed()
            # The integer CPU reference matched all 8,388,608 BF16 outputs at
            # two ranks x 2048 tokens, so it needs no absolute error floor.
            correctness = _correctness(output, expected, atol=0.0)
            gathered_correctness = [None] * world_size
            dist.all_gather_object(gathered_correctness, correctness)
            if not all(item["passed"] for item in gathered_correctness):
                raise AssertionError(
                    f"MegaMoE INT8 correctness failed: {gathered_correctness}"
                )
        finally:
            if runtime is not None:
                torch.cuda.synchronize(device)
                dist.barrier()
                runtime.close()
            if dist.is_initialized():
                dist.destroy_process_group()

    @pytest.mark.megamoe_int8
    @pytest.mark.skipif(not _is_hygon_gfx936(), reason="requires Hygon gfx936")
    def test_megamoe_int8_accuracy(monkeypatch):
        """Verify multi-rank W8A8 MegaMoE accuracy against the exact integer CPU reference."""

        if torch.cuda.device_count() < 2:
            pytest.skip("requires two visible Hygon GPUs")
        if not (HYGON_CANONICAL_DATA / "manifest.json").is_file():
            pytest.skip(f"canonical W8A8 data not found at {HYGON_CANONICAL_DATA}")
        monkeypatch.setenv("DUSHMEM_REMOTE_TRANSPORT", "none")
        _run_torchrun(
            [
                str(Path(__file__).resolve()),
                "--int8-hygon-accuracy-worker",
                "--world-size",
                "2",
                "--tokens",
                "2",
                "--data-dir",
                str(HYGON_CANONICAL_DATA),
                "--ncta",
                "8",
            ],
            timeout=1200,
        )

    from flaggems_vllm.runtime import device  # noqa: E402

    # The Hygon contract tests inspect the original signatures, JIT parameters
    # and synchronization primitives even on hosts without Hygon dispatch.
    from flaggems_vllm.runtime.backend import (  # noqa: E402, flaggems_vllm_dispatch
        _hygon,
    )
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe import (  # noqa: E402, flaggems_vllm_dispatch
        HygonFP8MegaMoELocalScratchPool,
        HygonFP8MegaMoEWeights,
        HygonFP8MegaMoEWorkspace,
        MegaMoEContext,
        MegaMoETileConfig,
        MegaMoEWeights,
        default_tile_config,
        kernel,
        megamoe_fp8,
        megamoe_int8,
        prepare_hidden,
        prepare_megamoe_int8,
    )
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8 import (  # noqa: E402, flaggems_vllm_dispatch
        _bucket_geometry,
        _disable_hcu_buffer_ops,
        _persistent_fp8_megamoe,
        _prepare_bitmap_dispatch,
        _prepare_routed_dispatch,
    )

    _local_epoch_barrier = kernel._local_epoch_barrier

    # The native EP baseline is written against the HCU vLLM build, so it is only
    # imported on Hygon. Other vLLM versions do not provide the classes it extends.
    if flaggems_vllm.vendor_name == "hygon":
        from flaggems_vllm.testing.megamoe_hygon_baseline import (  # noqa: E402
            COMMUNICATION_BACKEND,
            VLLM_REQUIRED_VERSION,
            HcuNativeEpInt8Baseline,
            NativeEpContract,
            PrequantizedHcuTritonExperts,
        )

    _requires_hygon_baseline = pytest.mark.skipif(
        flaggems_vllm.vendor_name != "hygon",
        reason="the native EP baseline is only available on Hygon",
    )

    @triton.jit
    def _hygon_local_barrier_fault_probe(
        done,
        released,
        sync_status,
        result,
        EPOCH: tl.constexpr,
        DECLARED_NCTA: tl.constexpr,
        NCTA_POW2: tl.constexpr,
        MAX_SPINS: tl.constexpr,
    ):
        ready = _local_epoch_barrier(
            done,
            released,
            sync_status,
            EPOCH,
            0,
            DECLARED_NCTA,
            NCTA_POW2,
            MAX_SPINS,
        )
        tl.store(result + tl.program_id(0), tl.where(ready, 1, -1))

    @triton.jit
    def _hygon_local_barrier_visibility_probe(
        payload,
        observed,
        done,
        released,
        sync_status,
        WIDTH: tl.constexpr,
        NCTA: tl.constexpr,
        NCTA_POW2: tl.constexpr,
        ITERATIONS: tl.constexpr,
        MAX_SPINS: tl.constexpr,
    ):
        """Exercise multi-warp producer visibility across a reusable grid barrier."""

        pid = tl.program_id(0)
        offsets = tl.arange(0, WIDTH)
        peer = (pid + 1) % NCTA
        for iteration in tl.range(0, ITERATIONS):
            epoch = iteration + 1
            values = epoch * 1_000_000 + pid * WIDTH + offsets
            tl.store(payload + pid * WIDTH + offsets, values)
            _local_epoch_barrier(
                done,
                released,
                sync_status,
                epoch,
                0,
                NCTA,
                NCTA_POW2,
                MAX_SPINS,
            )
            peer_values = tl.load(payload + peer * WIDTH + offsets)
            destination = (iteration * NCTA + pid) * WIDTH + offsets
            tl.store(observed + destination, peer_values)
            _local_epoch_barrier(
                done,
                released,
                sync_status,
                epoch,
                1,
                NCTA,
                NCTA_POW2,
                MAX_SPINS,
            )

    @pytest.mark.megamoe
    @pytest.mark.megamoe_int8
    def test_megamoe_int8_python_contract():
        assert list(inspect.signature(megamoe_int8).parameters) == [
            "input_int8",
            "input_scales",
            "topk_ids",
            "topk_weights",
            "weights",
            "context",
            "output",
        ]
        assert [field.name for field in fields(MegaMoEWeights)] == [
            "w1_gate_t",
            "w1_up_t",
            "w2_t",
            "w1_gate_scale",
            "w1_up_scale",
            "w2_scale",
        ]
        context_fields = {field.name for field in fields(MegaMoEContext)}
        assert {
            "rank",
            "world_size",
            "tokens_per_rank",
            "tile",
            "q_local",
            "q_table",
            "route_queue",
            "sync_status",
            "output",
            "epoch",
            "lock",
            "_poisoned",
        } <= context_fields
        assert callable(MegaMoEContext.raise_if_sync_failed)

    @pytest.mark.megamoe_int8
    def test_hygon_barrier_uses_cooperative_fail_closed_launch():
        assert "prepare_megamoe_int8" in inspect.getsource(megamoe_int8)
        launch_source = inspect.getsource(prepare_megamoe_int8)
        publish_source = kernel._publish_epoch.src
        local_barrier_source = kernel._local_epoch_barrier.src
        rank_barrier_source = kernel._rank_epoch_barrier.src
        kernel_source = kernel.hcu_megamoe.src
        assert "launch_cooperative_grid=True" in launch_source
        assert "tl.atomic_cas" in publish_source
        assert "tl.abs(observed) < epoch" in publish_source
        assert "spins < MAX_SPINS" in local_barrier_source
        assert "_publish_epoch" in local_barrier_source
        assert "-epoch" in local_barrier_source
        assert "spins < MAX_SPINS" in rank_barrier_source
        assert "_publish_epoch" in rank_barrier_source
        assert "-epoch" in rank_barrier_source
        assert local_barrier_source.count("tl.debug_barrier()") == 2
        assert rank_barrier_source.count("tl.debug_barrier()") == 2
        local_publish = local_barrier_source.index("tl.atomic_xchg(")
        local_success = local_barrier_source.rindex("success = decision == epoch")
        local_release = local_barrier_source.rindex("return success")
        assert local_barrier_source.index("tl.debug_barrier()") < local_publish
        assert (
            local_success
            < local_barrier_source.rindex("tl.debug_barrier()")
            < local_release
        )
        rank_single_cta = rank_barrier_source.index("if NCTA == 1:")
        rank_single_cta_ready = rank_barrier_source.index("local_ready = True")
        rank_success = rank_barrier_source.rindex("success = decision == epoch")
        rank_release = rank_barrier_source.rindex("return success")
        assert (
            rank_single_cta
            < rank_barrier_source.index("tl.debug_barrier()")
            < rank_single_cta_ready
        )
        assert (
            rank_success
            < rank_barrier_source.rindex("tl.debug_barrier()")
            < rank_release
        )
        assert kernel_source.count("if not local_ready:") == 6
        assert kernel_source.count("if not rank_ready:") == 2

    @pytest.mark.megamoe_int8
    @pytest.mark.skipif(not _is_hygon_gfx936(), reason="requires Hygon gfx936")
    def test_hygon_local_barrier_missing_cta_fails_closed():
        """A missing CTA must publish abort instead of fake success or hanging."""

        launched_ncta = 8
        declared_ncta = launched_ncta + 1
        device = torch.device("cuda:0")
        done = torch.zeros(declared_ncta, dtype=torch.int32, device=device)
        released = torch.zeros(1, dtype=torch.int32, device=device)
        sync_status = torch.zeros(1, dtype=torch.int32, device=device)
        result = torch.zeros(launched_ncta, dtype=torch.int32, device=device)

        _hygon_local_barrier_fault_probe[(launched_ncta,)](
            done,
            released,
            sync_status,
            result,
            EPOCH=1,
            DECLARED_NCTA=declared_ncta,
            NCTA_POW2=16,
            MAX_SPINS=128,
            num_warps=4,
            launch_cooperative_grid=True,
        )
        torch.cuda.synchronize(device)

        assert done.cpu().tolist() == [1] * launched_ncta + [0]
        assert int(released.item()) == -1
        assert int(sync_status.item()) == 1
        assert result.cpu().tolist() == [-1] * launched_ncta

    @pytest.mark.megamoe_int8
    @pytest.mark.skipif(not _is_hygon_gfx936(), reason="requires Hygon gfx936")
    def test_hygon_local_barrier_preserves_multi_warp_visibility():
        """Every producer warp must finish before a peer CTA consumes its row."""

        ncta = 8
        width = 4096
        iterations = 32
        device = torch.device("cuda:0")
        payload = torch.full((ncta, width), -1, dtype=torch.int32, device=device)
        observed = torch.full(
            (iterations, ncta, width), -1, dtype=torch.int32, device=device
        )
        done = torch.zeros((2, ncta), dtype=torch.int32, device=device)
        released = torch.zeros(2, dtype=torch.int32, device=device)
        sync_status = torch.zeros(1, dtype=torch.int32, device=device)

        _hygon_local_barrier_visibility_probe[(ncta,)](
            payload,
            observed,
            done,
            released,
            sync_status,
            WIDTH=width,
            NCTA=ncta,
            NCTA_POW2=ncta,
            ITERATIONS=iterations,
            MAX_SPINS=1_000_000,
            num_warps=8,
            launch_cooperative_grid=True,
        )
        torch.cuda.synchronize(device)

        epochs = torch.arange(1, iterations + 1, dtype=torch.int32)[:, None, None]
        peers = (torch.arange(ncta, dtype=torch.int32) + 1) % ncta
        columns = torch.arange(width, dtype=torch.int32)[None, None, :]
        expected = epochs * 1_000_000 + peers[None, :, None] * width + columns
        torch.testing.assert_close(observed.cpu(), expected)
        assert int(sync_status.item()) == 0
        assert done.cpu().tolist() == [[iterations] * ncta] * 2
        assert released.cpu().tolist() == [iterations, iterations]

    @pytest.mark.megamoe
    @pytest.mark.megamoe_int8
    @pytest.mark.parametrize(
        "tokens,expected",
        [
            (1, MegaMoETileConfig(32, 64, 128, 64, 32, 4)),
            (4, MegaMoETileConfig(32, 64, 128, 64, 32, 4)),
            (5, MegaMoETileConfig(32, 128, 128, 64, 32, 4)),
            (64, MegaMoETileConfig(32, 128, 128, 64, 32, 4)),
            (65, MegaMoETileConfig(32, 128, 128, 64, 32, 8)),
            (256, MegaMoETileConfig(32, 128, 128, 64, 32, 8)),
            (257, MegaMoETileConfig(64, 128, 128, 256, 8, 8)),
            (512, MegaMoETileConfig(64, 128, 128, 256, 8, 8)),
            (513, MegaMoETileConfig(128, 128, 128, 64, 64, 8)),
            (16384, MegaMoETileConfig(128, 128, 128, 64, 64, 8)),
        ],
    )
    def test_default_tile_config_boundaries(tokens, expected):
        assert default_tile_config(tokens) == expected

    @pytest.mark.megamoe
    @pytest.mark.megamoe_int8
    @pytest.mark.parametrize(
        "tokens,error",
        [
            (False, TypeError),
            (1.0, TypeError),
            (0, ValueError),
            (-1, ValueError),
            (16385, ValueError),
        ],
    )
    def test_default_tile_config_rejects_unsupported_values(tokens, error):
        with pytest.raises(error):
            default_tile_config(tokens)

    @pytest.mark.megamoe
    @pytest.mark.megamoe_int8
    def test_prepacked_weight_descriptor_is_frozen():
        marker = object()
        weights = MegaMoEWeights(marker, marker, marker, marker, marker, marker)
        with pytest.raises(FrozenInstanceError):
            weights.w2_t = object()

    @pytest.mark.megamoe
    @pytest.mark.megamoe_int8
    @_requires_hygon_baseline
    def test_native_ep_baseline_contract_is_device_independent():
        """The paired benchmark contract must remain inspectable without HCU."""

        contract = NativeEpContract(
            world_size=4,
            rank=2,
            tokens_per_rank=64,
            hidden_size=2048,
            intermediate_size=512,
            num_experts=256,
            top_k=8,
        )
        assert contract.experts_per_rank == 64
        assert contract.local_expert_begin == 128
        assert contract.local_expert_end == 192
        assert VLLM_REQUIRED_VERSION == "0.18.1"
        assert COMMUNICATION_BACKEND == "allgather_reducescatter"
        assert HcuNativeEpInt8Baseline.first_input_quantization_in_timed_region is False
        assert HcuNativeEpInt8Baseline.intermediate_quantization_in_timed_region is True

        source = inspect.getsource(PrequantizedHcuTritonExperts.apply)
        assert "ignore_invalid_experts=True" in source

    @pytest.mark.megamoe
    @pytest.mark.megamoe_int8
    @_requires_hygon_baseline
    def test_native_ep_baseline_contract_rejects_unsupported_world_size():
        with pytest.raises(ValueError, match="world_size"):
            NativeEpContract(
                world_size=3,
                rank=0,
                tokens_per_rank=8,
                hidden_size=2048,
                intermediate_size=512,
                num_experts=256,
                top_k=8,
            )

    def _hygon_exports():
        # Keep the ops import lazy. The export test isolates unrelated TLE/HIP
        # dependencies when running on another vendor.
        from flaggems_vllm.runtime.backend._hygon import (  # noqa: flaggems_vllm_dispatch
            ops,
        )

        return ops, ops.megamoe

    @pytest.mark.megamoe
    @pytest.mark.megamoe_int8
    def test_hygon_public_export_smoke():
        """Hygon dispatch must expose exactly the backend implementation."""

        if device.vendor_name != "hygon":
            pytest.skip("public MegaMoE dispatch is installed only on Hygon")

        _, backend = _hygon_exports()

        assert callable(backend.megamoe_int8)
        assert backend.prepare_megamoe_int8 is prepare_megamoe_int8
        assert flaggems_vllm.megamoe_int8 is backend.megamoe_int8

    @pytest.mark.megamoe_int8
    def test_hygon_megamoe_input_tile_width():
        tile = default_tile_config(480)
        assert tile._input_tile_width(2048) == 256
        assert tile._input_tile_width(1152) == 128
        with pytest.raises(ValueError, match="tile.block_q"):
            tile._input_tile_width(1120)

    @pytest.mark.megamoe_int8
    def test_hygon_megamoe_prepack_axes():
        h, i = _int8_baseline.MODEL_HIDDEN, _int8_baseline.MODEL_INTERMEDIATE
        gu = torch.randint(-127, 128, (2, 2 * i, h), dtype=torch.int8)
        down = torch.randint(-127, 128, (2, h, i), dtype=torch.int8)
        buffers = dict(
            l1_weight_int8=gu,
            l2_weight_int8=down,
            l1_weight_scale=torch.ones(2, 2 * i),
            l2_weight_scale=torch.ones(2, h),
        )
        packed = _int8_baseline.make_weights(buffers, "cpu")
        for w, original in zip(
            (packed.w1_gate_t, packed.w1_up_t, packed.w2_t),
            (gu[:, :i], gu[:, i:], down),
        ):
            assert w.is_contiguous()
            assert w.shape == (2, original.shape[-1] // 128, original.shape[1], 128)
            assert torch.equal(w.transpose(1, 2).reshape_as(original), original)

    @pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend")
    def test_megamoe_is_exported():
        require_ascend(1)
        import flaggems_vllm as fg
        from flaggems_vllm.runtime.backend._ascend.ops.megamoe import (  # noqa: flaggems_vllm_dispatch
            megamoe,
            prepare_megamoe,
        )

        assert fg.megamoe is megamoe
        assert fg.prepare_megamoe is prepare_megamoe
        assert {"megamoe", "prepare_megamoe"}.isdisjoint(fg.ops.__all__)

    @pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend")
    @pytest.mark.parametrize("ep", [2, 4], ids=["ep2", "ep4"])
    def test_megamoe_accuracy(tmp_path, ep):
        require_ascend(ep)
        run_ascend_workers(ep, __name__, tmp_path)
        expected = sorted(
            (name, f"torch.{dtype}", graph)
            for name, tokens, _, _, _, _, strided, _ in _ASCEND_CASES
            for dtype in ("float32", "bfloat16", "float16")
            if name == "strided" or dtype == "float32"
            for graph in ((False, True) if strided and tokens else (False,))
        )
        for rank in range(ep):
            report = json.loads((tmp_path / f"rank{rank}.json").read_text())
            assert (
                sorted((r["case"], r["dtype"], r["graph"]) for r in report) == expected
            )

    # name, tokens, hidden, intermediate, local experts, topk, strided, ragged
    _ASCEND_CASES = [
        ("aligned", 7, 256, 128, 2, 2, False, False),
        ("strided", 7, 257, 129, 2, 2, True, False),
        ("tiny", 1, 1, 1, 2, 1, True, False),
        ("empty", 0, 257, 129, 2, 2, True, False),
        ("ragged", 7, 257, 129, 2, 2, True, True),
        ("wide_topk", 1, 256, 128, 20, 33, True, False),
        ("large_tokens", 16385, 256, 128, 1, 1, False, False),
        ("balanced", 7, 256, 128, 2, 2, False, False),
        ("remote", 7, 256, 128, 2, 2, False, False),
        ("hotspot", 7, 256, 128, 2, 2, False, False),
        ("atomic", 128, 256, 128, 2, 2, False, False),
    ]

    def _strided(value):
        import torch

        backing = torch.empty(
            (value.shape[1] * 2, value.shape[0] * 2),
            dtype=value.dtype,
            device=value.device,
        )
        view = backing[::2, ::2].t()
        view.copy_(value)
        return view

    def _check_ascend_layers(fg, group, rank, ep):
        """The worker owns SHMEM, each layer owns weights, one workspace runs both."""
        from contextlib import closing
        from unittest.mock import patch

        import shmem

        shape = (64 if ep == 2 else 7, 512, 512, 2 * ep, 2, ep)
        x, ids, probs, w1, w2 = make_ascend_inputs(shape, 0, rank)
        attr = shmem.InitAttr()
        attr.my_rank, attr.n_ranks = rank, ep
        attr.local_mem_size = 128 << 20
        attr.ip_port = shmem_rendezvous()
        attr.option_attr.data_op_engine_type = shmem.OpEngineType.MTE
        shmem.set_conf_store_tls(False, "")
        status = shmem.aclshmem_init(attr)
        assert status == 0
        try:
            opts = dict(
                group=group, capacity_tokens=4096, topk=shape[4], rendezvous=None
            )
            # One wrong PE must reject the borrowed heap on every rank.
            with patch.object(shmem, "my_pe", return_value=1 if rank == 0 else rank):
                with pytest.raises(ValueError, match="SHMEM rank"):
                    fg.prepare_megamoe(w1, w2, **opts)
            with closing(fg.prepare_megamoe(w1, w2, **opts)) as ws:
                # Another arena on the same worker must not finalize our heap.
                with closing(fg.prepare_megamoe(w1, w2, **opts)) as other:
                    assert other.returned.data_ptr() != ws.returned.data_ptr()
                small = x[:1], ids[:1], probs[:1]
                ws.compile(*small)
                assert ws.local_slots.numel() == ep * shape[4] * shape[1]
                assert ws.merged_packed.shape == (64, shape[1])
                assert ws.merged_headers.shape == (64, 8)

                def scratch_ptrs():
                    return (
                        ws.merged_packed.data_ptr(),
                        ws.merged_headers.data_ptr(),
                        ws.local_slots.data_ptr(),
                    )

                inputs = (*small, w1[::-1], w2[::-1])
                layer = ws.pack_weights(*inputs[3:])
                graph = torch.npu.NPUGraph()
                try:
                    with torch.npu.graph(graph):
                        captured = fg.megamoe(*small, ws, weights=layer)
                    # Grow past the atomic threshold and route every token to rank 0.
                    ws.compile(x, ids, probs)
                    assert (
                        ws.local_slots.numel()
                        == ep * opts["capacity_tokens"] * shape[1]
                    )
                    assert ws.merged_packed.shape[0] == ws._max_pool_rows > ws.pool_rows
                    assert ws.merged_headers.shape == (ws._max_pool_rows, 8)
                    grown = scratch_ptrs()
                    ws.compile(x, ids, probs)
                    assert scratch_ptrs() == grown
                    ids.copy_(
                        torch.arange(shape[4], device=ids.device, dtype=ids.dtype)
                    )
                    reference = (x, ids, probs, w1, w2)
                    check_ascend_output(
                        fg.megamoe(x, ids, probs, ws),
                        ascend_reference(reference, shape, rank),
                        reference,
                    )
                    x.mul_(0.5)
                    ids.add_(shape[4])
                    graph.replay()
                    torch.npu.synchronize()
                    check_ascend_output(
                        captured,
                        ascend_reference(inputs, (1, *shape[1:]), rank),
                        inputs,
                    )
                finally:
                    graph.reset()
            assert shmem.aclshmemx_init_status() == shmem.InitStatus.INITIALIZED
        finally:
            shmem.aclshmem_finalize()

    def _run_ascend_accuracy_worker(directory):
        import torch.distributed as dist
        import torch_npu  # noqa: F401

        rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(rank)
        dist.init_process_group("hccl")
        import flaggems_vllm as fg
        from tests.accuracy_utils import gems_log_logger, gems_log_prefix

        ep = dist.get_world_size()
        entry = fg.megamoe
        dispatch_log = f"{gems_log_prefix(entry)} MEGAMOE"
        records = []
        try:
            for name, tokens, h, i, e, k, layout, ragged in _ASCEND_CASES:
                t = 0 if ragged and rank == 0 else tokens
                shape = (t, h, i, e * ep, k, ep)
                x, ids, probabilities, w1, w2 = make_ascend_inputs(
                    shape,
                    0,
                    rank,
                    name if name in ("balanced", "remote", "hotspot") else "random",
                )
                if layout:
                    x, ids = _strided(x), _strided(ids.long())
                    w1, w2 = ([_strided(w) for w in values] for values in (w1, w2))
                if name == "aligned":
                    with pytest.raises(ValueError, match="capacity_tokens"):
                        fg.prepare_megamoe(
                            w1,
                            w2,
                            group=dist.group.WORLD,
                            capacity_tokens=0,
                            topk=shape[4],
                        )
                ws = fg.prepare_megamoe(
                    w1,
                    w2,
                    group=dist.group.WORLD,
                    capacity_tokens=max(1, tokens),
                    topk=shape[4],
                    rendezvous=shmem_rendezvous(),
                )
                try:
                    if name == "aligned":
                        with pytest.raises(RuntimeError, match="compile collectively"):
                            entry(x, ids, probabilities, ws)
                    dtypes = (
                        (torch.float32, torch.bfloat16, torch.float16)
                        if name == "strided"
                        else (torch.float32,)
                    )
                    for dtype in dtypes:
                        probs = probabilities.to(dtype)
                        if layout:
                            probs = _strided(probs)
                        inputs = (x, ids, probs, w1, w2)
                        ws.compile(x, ids, probs)
                        with TestCase().assertLogs(
                            gems_log_logger(entry), "DEBUG"
                        ) as logs:
                            result = entry(x, ids, probs, ws)
                        assert dispatch_log in [
                            record.getMessage() for record in logs.records
                        ]
                        torch.npu.synchronize()
                        check = check_ascend_output(
                            result, ascend_reference(inputs, shape, rank), inputs
                        )
                        records.append(
                            dict(case=name, dtype=str(dtype), graph=False, **check)
                        )
                        if layout and tokens:
                            graph = torch.npu.NPUGraph()
                            with torch.npu.graph(graph):
                                result = entry(x, ids, probs, ws)
                            x.mul_(0.5)
                            ids.add_(1).remainder_(e * ep)
                            probs.mul_(0.75)
                            expected = ascend_reference(inputs, shape, rank)
                            graph.replay()
                            torch.npu.synchronize()
                            check = check_ascend_output(result, expected, inputs)
                            records.append(
                                dict(case=name, dtype=str(dtype), graph=True, **check)
                            )
                            del result, graph
                        assert not bool(ws.errors.any())
                    with pytest.raises(NotImplementedError, match="rank-two strided"):
                        entry(x.flatten(), ids, probs, ws)
                finally:
                    ws.close()
            _check_ascend_layers(fg, dist.group.WORLD, rank, ep)
            Path(directory).mkdir(parents=True, exist_ok=True)
            (Path(directory) / f"rank{rank}.json").write_text(
                json.dumps(records, indent=2)
            )
        finally:
            dist.destroy_process_group()

    # ===========================================================================
    # Hygon BW1101 (gfx938) FP8 MegaMoE full-element accuracy & deep tests
    # ===========================================================================

    # Real-inference EP8 shape coverage on BW1101 (gfx938):
    # 6 Decode Graph buckets (including C=1/C=4/C=8 active-row densities inside
    # the T=8 capture bucket) + 38 Prefill Eager token counts = 44 shapes total.
    _HYGON_FP8_INFERENCE_SHAPES = tuple(
        (case_id, tokens, active_rows, mode != "graph")
        for case_id, tokens, active_rows, mode in _fp8_baseline.INFERENCE_SHAPES
    )

    def _fp8_hygon_inputs(
        rows, seed, expert_pool=None, *, mask_edges=False, active_rows=None
    ):
        generator = torch.Generator().manual_seed(seed)
        hidden = torch.randn((rows, 5120), dtype=torch.bfloat16, generator=generator)
        num_experts = 384 if expert_pool is None else expert_pool.numel()
        ids = torch.rand((rows, num_experts), generator=generator).topk(6).indices
        if expert_pool is not None:
            ids = expert_pool[ids]
        weights = torch.randn((rows, 6), generator=generator).softmax(dim=1)
        if mask_edges:
            # Test each mask independently, including a token with no live routes.
            hidden[0].zero_()
            ids[1::4, 0] = -1
            weights[2::4, 1] = 0
            ids[3::4, :] = -1
        else:
            live_rows = rows if active_rows is None else active_rows
            assert 1 <= live_rows <= rows
            if live_rows < rows:
                # Pad inactive graph-bucket rows the same way Decode Graph does.
                hidden[live_rows:].zero_()
                ids[live_rows:] = -1
                weights[live_rows:].zero_()
            ordered = ids[:live_rows].sort(dim=1).values
            assert (ordered[:, 1:] != ordered[:, :-1]).all()
            assert (
                (ids[:live_rows] >= 0)
                & (ids[:live_rows] < 384)
                & (weights[:live_rows] > 0)
            ).all()
        return hidden.cuda(), ids.cuda(), weights.cuda()

    def _fp8_hygon_random_weights(device, seed):
        generator = torch.Generator(device=device).manual_seed(seed)
        for n, k in ((4608, 5120), (5120, 2304)):
            w = torch.empty((48, n, k), dtype=torch.float8_e4m3fn, device=device)
            for expert in range(48):
                values = torch.randn(
                    (n, k), device=device, generator=generator, dtype=torch.bfloat16
                )
                w[expert].copy_((values * 24).to(torch.float8_e4m3fn))
            yield w
            yield torch.rand(
                (48, n), device=device, generator=generator
            ) * 0.0004 + 0.0003

    def _gather_cpu(tensor):
        local = tensor.cpu().contiguous()
        buffers = [torch.empty_like(local) for _ in range(8)]
        dist.all_gather(buffers, local)
        return torch.cat(buffers)

    def _fp8_hygon_reference(inputs, weights, rank, *, output_scale=1.0):
        # Pure PyTorch FP32 mathematical reference (no Triton kernels, independent
        # of packing, IPC and scratch). Batch routes by expert; only active slots
        # travel back.
        hidden, experts, mixing = inputs
        device = hidden.device
        rows = len(hidden)
        w1, s1, w2, s2 = weights
        activations = _gather_cpu(hidden).to(device).float()
        ids = _gather_cpu(experts)
        valid = (ids >= 0) & (ids < 384) & (_gather_cpu(mixing) != 0)
        owned = valid & (ids // 48 == rank)
        source_rows = owned.nonzero(as_tuple=True)[0]
        local_ids = ids[owned] % 48
        fp8 = torch.float8_e4m3fn
        qscale = activations.abs().amax(1).clamp_min(1.0e-4) / 448.0
        qa = (activations / qscale[:, None]).clamp(-448.0, 448.0).to(fp8).float()
        # FP8 geometry depends on the bucket capacity, not the active route count.
        dense = rows * 8 * 6 >= 13 * 384
        group = 384 if dense else 128
        partials = torch.empty(
            (len(local_ids), 5120), dtype=torch.bfloat16, device=device
        )
        for expert in local_ids.unique().tolist():
            positions = (local_ids == expert).nonzero(as_tuple=True)[0]
            gate_up, down = w1[expert].float(), w2[expert].float()
            for batch in positions.split(256):
                idx = source_rows[batch].to(device)
                projection = qa[idx] @ gate_up.T
                gate, up = (projection * qscale[idx, None] * s1[expert]).chunk(2, dim=1)
                gate = gate.clamp_max(10.0)
                up = up.clamp(-10.0, 10.0)
                z = (gate * up) * torch.reciprocal(1.0 + torch.exp(-gate))
                z = z.reshape(-1, group)
                peak = z.abs().amax(1, keepdim=True).clamp_min(1.0e-4)
                unscaled = z.bfloat16().float() if dense else z
                qz = (
                    ((unscaled * 448.0) * torch.reciprocal(peak))
                    .clamp(-448.0, 448.0)
                    .to(fp8)
                )
                dequantized = (qz.float() * (peak / 448.0)).reshape(len(batch), -1)
                contribution = (dequantized @ down.T) * s2[expert]
                partials[batch.to(device)] = contribution.bfloat16()

        # Gloo sends source-major rows in slot order. Undo the owner-major
        # receive order explicitly before combining all six slots in FP32.
        send_sizes = owned.reshape(8, -1).sum(1).tolist()
        live = valid.reshape(8, -1)[rank].nonzero(as_tuple=True)[0]
        owners = experts.cpu().flatten()[live] // 48
        recv_sizes = torch.bincount(owners, minlength=8).tolist()
        received = torch.empty((len(live), 5120), dtype=torch.float32)
        dist.all_to_all_single(received, partials.cpu().float(), recv_sizes, send_sizes)
        slots = torch.zeros((rows * 6, 5120), dtype=torch.float32)
        slots[live[owners.argsort(stable=True)]] = received
        combined = torch.zeros((rows, 5120), dtype=torch.float32)
        mixing = mixing.cpu()
        for slot in range(6):
            combined += slots[slot::6] * mixing[:, slot : slot + 1]
        out_bf16 = combined.bfloat16()
        if output_scale != 1.0:
            out_bf16 = (out_bf16.float() * float(output_scale)).bfloat16()
        return out_bf16.float()

    # Bounds against pure PyTorch FP32 reference (same qA2 group geometry).
    # Allow two BF16 relative spacings plus an absolute floor near cancellation.
    # Enforce both whole-tensor relative L2 / cosine (matching the Hopper MegaMoE
    # accuracy test above) and per-row L2 / element-wise atol+rtol / max_abs caps.
    _ROW_L2_LIMIT = 1.0 / 64
    _COSINE_MIN = 0.999
    _RTOL = 1.0 / 64
    _ATOL = 3.0 / 256
    _MAX_ABS = 1.0 / 64

    # Native DeepGEMM bounds live in baseline.megamoe_fp8 as a single source of truth.
    _NATIVE_ROW_L2_LIMIT = 0.05

    def _fp8_native_bounds():
        return (
            _fp8_baseline.FP8_NATIVE_ATOL,
            _fp8_baseline.FP8_NATIVE_RTOL,
            _fp8_baseline.FP8_NATIVE_REL_L2_LIMIT,
        )

    def _fp8_hygon_measure_error(
        actual,
        expected,
        output_scale,
        *,
        atol=_ATOL,
        rtol=_RTOL,
        max_abs=_MAX_ABS,
    ):
        assert actual.shape == expected.shape and actual.ndim == 2
        assert actual.shape[1] == 5120
        magnitude = abs(output_scale)
        # Reuse CPU FP64 whole-tensor norm/cosine/finite/atol+rtol check.
        base_report = _correctness(
            actual.detach(),
            expected,
            atol=atol * magnitude,
            rtol=rtol,
        )
        actual_d = actual.detach().cpu().double()
        expected_d = expected.cpu().double()
        finite = torch.isfinite(actual_d) & torch.isfinite(expected_d)
        error = (actual_d - expected_d).abs().masked_fill(~finite, float("inf"))
        bound = atol * magnitude + rtol * expected_d.abs()
        norm = expected_d.norm(dim=1)
        zero = norm == 0
        bad = ~finite | (error > bound) | (zero[:, None] & (error != 0))
        row_l2 = error.norm(dim=1) / norm.masked_fill(zero, 1.0)
        row_l2[zero] = 0
        all_finite = base_report["finite"]
        if not all_finite:
            index = int((~finite).int().argmax())
        elif error.max() > max_abs * magnitude:
            index = int(error.argmax())
        elif bad.any():
            excess = error - bound
            index = int(excess.masked_fill(~bad, -torch.inf).argmax())
        else:
            worst = int(row_l2.argmax())
            index = worst * actual_d.shape[1] + int(error[worst].argmax())
        row, col = divmod(index, actual_d.shape[1])
        return {
            "checked_elements": base_report["total_elements"],
            "finite": all_finite,
            "relative_l2": base_report["relative_l2"] if all_finite else None,
            "worst_row_relative_l2": float(row_l2.max()) if all_finite else None,
            "cosine": base_report["cosine_similarity"] if all_finite else None,
            "max_absolute_error": (
                base_report["max_absolute_error"] if all_finite else None
            ),
            "out_of_tolerance": int(bad.sum()),
            "row": row,
            "channel": col,
            "actual": float(actual_d[row, col]) if finite[row, col] else None,
            "expected": float(expected_d[row, col]) if finite[row, col] else None,
        }

    def _fp8_hygon_assert_error(
        metrics,
        tokens,
        output_scale,
        *,
        rel_l2_limit=_ROW_L2_LIMIT,
        row_l2_limit=_ROW_L2_LIMIT,
        cosine_min=_COSINE_MIN,
        max_abs_limit=_MAX_ABS,
    ):
        assert metrics["checked_elements"] == tokens * 5120, metrics
        assert metrics["finite"], metrics
        assert metrics["relative_l2"] <= rel_l2_limit, metrics
        assert metrics["worst_row_relative_l2"] <= row_l2_limit, metrics
        assert metrics["cosine"] >= cosine_min, metrics
        assert metrics["max_absolute_error"] <= max_abs_limit * abs(
            output_scale
        ), metrics
        assert metrics["out_of_tolerance"] == 0, metrics

    def _fp8_hygon_assert_native_error(metrics, tokens, output_scale):
        native_atol, _, native_rel_l2 = _fp8_native_bounds()
        _fp8_hygon_assert_error(
            metrics,
            tokens,
            output_scale,
            rel_l2_limit=native_rel_l2,
            row_l2_limit=_NATIVE_ROW_L2_LIMIT,
            cosine_min=_COSINE_MIN,
            max_abs_limit=native_atol,
        )

    def _route_coverage(inputs, active_rows=None):
        _, ids, weights = inputs
        ids = ids.cpu()
        valid = (ids >= 0) & (ids < 384) & (weights.cpu() != 0)
        counts = valid.sum(dim=1)
        live_rows = ids.shape[0] if active_rows is None else active_rows
        return {
            "experts_hit": ids[valid].unique().numel(),
            "min_routes": int(counts.min()),
            "max_routes": int(counts.max()),
            "active_rows": int(live_rows),
            "active_min_routes": int(counts[:live_rows].min()),
            "padded_max_routes": (
                int(counts[live_rows:].max()) if live_rows < ids.shape[0] else 0
            ),
        }

    def _accuracy(
        call,
        inputs,
        workspace,
        *,
        expected_outputs,
        changed_inputs,
        eager_only,
        output_scale,
        baseline="torch_fp32",
        on_before_launch=None,
        extra_replays=0,
        active_rows=None,
    ):
        checks = []
        measure_kwargs = (
            dict(
                atol=_fp8_native_bounds()[0],
                rtol=_fp8_native_bounds()[1],
                max_abs=_fp8_native_bounds()[0],
            )
            if baseline == "deepgemm_native"
            else {}
        )

        def check(output, idx, stage):
            metrics = _fp8_hygon_measure_error(
                output, expected_outputs[idx], output_scale, **measure_kwargs
            )
            checks.append(dict(stage=stage, **metrics))

        routes = [
            _route_coverage(batch, active_rows=active_rows)
            for batch in (inputs, changed_inputs)
        ]
        if on_before_launch is not None:
            on_before_launch()
        eager = call().clone()
        check(eager, 0, "eager")
        graph = None
        graph_equal = None
        torch.cuda.synchronize()
        dist.barrier()
        if not eager_only:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = call()
            if on_before_launch is not None:
                on_before_launch()
            graph.replay()
            graph_equal = torch.equal(result, eager)
            check(result, 0, "graph")

        for target, value in zip(inputs, changed_inputs):
            target.copy_(value)
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(1 + extra_replays):
            if on_before_launch is not None:
                on_before_launch()
            if graph is None:
                check(call(), 1, "changed_eager")
            else:
                graph.replay()
                check(result, 1, "changed_graph")
        if graph is not None:
            graph.reset()
        return {
            "baseline": baseline,
            "checks": checks,
            "routes": routes,
            "graph_matches_eager": graph_equal,
            "sync_status": int(workspace.sync_status.item()),
        }

    _HYGON_FP8_EP8_SUITES = {
        "boundaries": {
            "tokens": (1, 8, 32, 33, 42, 43, 96, 97, 103, 104, 200, 201, 304, 1024),
            "route_edges": False,
            "shared_pool": False,
            "contention": False,
            "output_scale": 1.0,
            "check_output_scale_bitwise": False,
        },
        "route_edges": {
            "tokens": (8, 97, 104, 256),
            "route_edges": True,
            "shared_pool": False,
            "contention": False,
            "output_scale": 1.0,
            "check_output_scale_bitwise": False,
        },
        "shared_pool_graph": {
            "tokens": (8, 16, 24, 32, 256, 1024),
            "route_edges": False,
            "shared_pool": True,
            "contention": False,
            "output_scale": 1.0,
            "check_output_scale_bitwise": False,
        },
        "contention": {
            "tokens": (8, 16, 24, 32, 256, 1024),
            "route_edges": False,
            "shared_pool": False,
            "contention": True,
            "output_scale": 1.0,
            "check_output_scale_bitwise": False,
        },
        "output_scale": {
            "tokens": (8, 32, 256, 1024),
            "route_edges": False,
            "shared_pool": False,
            "contention": False,
            "output_scale": 1.5,
            "check_output_scale_bitwise": True,
        },
    }

    def _run_hygon_fp8_worker(args):
        if args.mode in (
            "adversarial",
            "multilayer_graph_and_guards",
            "determinism_pathological_lifecycle",
        ):
            _run_hygon_fp8_deep_worker(args)
            return

        rank = int(os.environ["LOCAL_RANK"])
        if rank == 0 and os.environ.get("MEGAMOE_EP8_STACKS") == "1":
            faulthandler.dump_traceback_later(40, repeat=True)
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        dist.init_process_group("gloo", timeout=timedelta(seconds=120))
        try:
            import flaggems_vllm

            device = torch.device("cuda", rank)
            weights = tuple(_fp8_hygon_random_weights(device, 387223 + rank))
            if args.mode == "inference_44":
                # Cover all 44 real-inference shapes (6 Decode Graph + 38 Prefill
                # Eager). Prefer installed Hygon native deepgemm.mega.mega_moe as
                # ground-truth baseline, falling back to pure PyTorch FP32 when
                # the vendor library is unavailable.
                native_baseline = (
                    _fp8_baseline.HygonFP8NativeMegaMoEBaseline.try_create(
                        weights,
                        max_tokens=1024,
                        group=dist.group.WORLD,
                        cuda_graph_max_tokens_per_rank=1024,
                    )
                )
                baseline_name = (
                    "deepgemm_native" if native_baseline is not None else "torch_fp32"
                )
                try:
                    local_pool = HygonFP8MegaMoELocalScratchPool(1024, device=device)
                    pool = torch.randperm(
                        384, generator=torch.Generator().manual_seed(4201)
                    )[:12]
                    w1_in = weights[0].clone()
                    w2_in = weights[2].clone()
                    w1_ptr, w2_ptr = w1_in.data_ptr(), w2_in.data_ptr()
                    with HygonFP8MegaMoEWorkspace(
                        8, local_scratch_pool=local_pool
                    ) as pack_ws:
                        shared_packed = pack_ws.prepare_weights_in_place(
                            w1_in, weights[1], w2_in, weights[3]
                        )
                    assert shared_packed._storage[0].data_ptr() == w1_ptr
                    assert shared_packed._storage[2].data_ptr() == w2_ptr
                    assert shared_packed._storage[2].ndim == 11
                    assert not hasattr(shared_packed, "_compact_storage")

                    for case_idx, (
                        case_id,
                        tokens,
                        active_rows,
                        eager_only,
                    ) in enumerate(_HYGON_FP8_INFERENCE_SHAPES):
                        if rank == 0:
                            print(
                                f"Running real-inference FP8 MegaMoE EP8 "
                                f"[{case_idx + 1}/{len(_HYGON_FP8_INFERENCE_SHAPES)}] "
                                f"{case_id} (T={tokens}, active={active_rows}, "
                                f"graph={not eager_only}, baseline={baseline_name})",
                                flush=True,
                            )
                        original = _fp8_hygon_inputs(
                            tokens,
                            10037 + case_idx * 97 + rank,
                            active_rows=active_rows,
                        )
                        if case_idx % 2 == 1:
                            original = (
                                original[0],
                                original[1].to(torch.int32),
                                original[2],
                            )
                        alternate = _fp8_hygon_inputs(
                            tokens,
                            6129 + case_idx * 97 + rank,
                            pool,
                            active_rows=active_rows,
                        )
                        alternate = (
                            alternate[0],
                            alternate[1].to(original[1].dtype),
                            alternate[2],
                        )
                        if native_baseline is not None:
                            references = tuple(
                                native_baseline.run(batch, output_scale=1.0)
                                for batch in (original, alternate)
                            )
                        else:
                            references = tuple(
                                _fp8_hygon_reference(
                                    batch, weights, rank, output_scale=1.0
                                )
                                for batch in (original, alternate)
                            )
                        with HygonFP8MegaMoEWorkspace(
                            tokens, local_scratch_pool=local_pool
                        ) as workspace:
                            assert workspace._persistent_sync.ncta == 256
                            workspace.warmup(*original, shared_packed, output_scale=1.0)

                            def candidate():
                                return flaggems_vllm.megamoe_fp8(
                                    *original,
                                    shared_packed,
                                    workspace,
                                    output_scale=1.0,
                                )

                            record = _accuracy(
                                candidate,
                                original,
                                workspace,
                                eager_only=eager_only,
                                expected_outputs=references,
                                baseline=baseline_name,
                                changed_inputs=alternate,
                                output_scale=1.0,
                                active_rows=active_rows,
                            )
                            torch.cuda.synchronize()
                            dist.barrier()
                        record.update(
                            case_id=case_id,
                            tokens=tokens,
                            active_rows=active_rows,
                            eager_only=eager_only,
                            rank=rank,
                        )
                        path = args.output / f"{case_id}-rank{rank}.json"
                        path.write_text(json.dumps(record, indent=2) + "\n")
                finally:
                    if native_baseline is not None:
                        native_baseline.close()
                return

            suite = _HYGON_FP8_EP8_SUITES[args.mode]
            suite_tokens = suite["tokens"]
            route_edges = suite["route_edges"]
            shared_pool = suite["shared_pool"]
            contention = suite["contention"]
            output_scale = suite["output_scale"]
            check_output_scale_bitwise = suite["check_output_scale_bitwise"]

            frozen = {}
            native_baseline = (
                None
                if route_edges
                else _fp8_baseline.HygonFP8NativeMegaMoEBaseline.try_create(
                    weights,
                    max_tokens=max(suite_tokens),
                    group=dist.group.WORLD,
                    cuda_graph_max_tokens_per_rank=max(suite_tokens),
                )
            )
            baseline_name = (
                "deepgemm_native" if native_baseline is not None else "torch_fp32"
            )
            # Compute baseline references before allocating candidate IPC
            # workspaces; retain both inputs for exact reuse.
            pool = torch.randperm(384, generator=torch.Generator().manual_seed(4201))[
                :12
            ]
            if route_edges:
                # One owner receives all six contributions; seven ranks own none.
                pool = torch.arange(6)
            try:
                for tokens in suite_tokens:
                    original = _fp8_hygon_inputs(
                        tokens, 10037 + rank, mask_edges=route_edges
                    )
                    if tokens in (33, 304):
                        original = (
                            original[0],
                            original[1].to(torch.int32),
                            original[2],
                        )
                    alternate = _fp8_hygon_inputs(tokens, 6129 + rank, pool)
                    alternate = (
                        alternate[0],
                        alternate[1].to(original[1].dtype),
                        alternate[2],
                    )
                    if native_baseline is not None:
                        references = tuple(
                            native_baseline.run(batch, output_scale=output_scale)
                            for batch in (original, alternate)
                        )
                    else:
                        references = tuple(
                            _fp8_hygon_reference(
                                batch, weights, rank, output_scale=output_scale
                            )
                            for batch in (original, alternate)
                        )
                    frozen[tokens] = (original, alternate, references)
            finally:
                if native_baseline is not None:
                    native_baseline.close()
                    native_baseline = None

            with ExitStack() as workspaces:
                cases = []
                local_pool = (
                    HygonFP8MegaMoELocalScratchPool(max(suite_tokens), device=device)
                    if shared_pool
                    else None
                )
                shared_packed = None
                for tokens in suite_tokens:
                    if rank == 0:
                        print(
                            f"Loading public FP8 MegaMoE on EP8, T={tokens}", flush=True
                        )
                    inputs = frozen[tokens][0]
                    workspace = workspaces.enter_context(
                        HygonFP8MegaMoEWorkspace(tokens, local_scratch_pool=local_pool)
                    )
                    assert workspace._persistent_sync.ncta == 256
                    if tokens in (42, 43):
                        # At top-6, these buckets straddle the 256 route-slot limit.
                        assert workspace._mask_words == (8 if tokens == 42 else 0)
                    if tokens <= 103:
                        # Sparse path fuses W1 + qA2 in registers (no activation scratch).
                        assert workspace._activation.numel() == 16
                        assert workspace._w1_piece_peaks.numel() == 16
                    if tokens <= 96:
                        # Compact M=16 W2 computes ratios on-the-fly from a2_scale.
                        assert workspace._activation_peaks.numel() == 16

                    if shared_packed is None:
                        if shared_pool:
                            w1_in = weights[0].clone()
                            w2_in = weights[2].clone()
                            w1_ptr, w2_ptr = w1_in.data_ptr(), w2_in.data_ptr()
                            shared_packed = workspace.prepare_weights_in_place(
                                w1_in, weights[1], w2_in, weights[3]
                            )
                            assert shared_packed._storage[0].data_ptr() == w1_ptr
                            assert shared_packed._storage[2].data_ptr() == w2_ptr
                        else:
                            shared_packed = workspace.prepare_weights(*weights)
                        # Single universal 11-D MM16 W2 layout (no dual W2 copy).
                        assert shared_packed._storage[2].ndim == 11
                        assert not hasattr(shared_packed, "_compact_storage")
                    packed = shared_packed

                    workspace.warmup(*inputs, packed, output_scale=output_scale)
                    if check_output_scale_bitwise:
                        workspace.warmup(*inputs, packed, output_scale=1.0)
                    cases.append((tokens, inputs, workspace, packed))

                interference_stream = None
                interference_out = None
                if contention:
                    interference_stream = torch.cuda.Stream(device=device)
                    gen = torch.Generator(device=device).manual_seed(9001 + rank)
                    int_a = torch.randn(
                        (512, 5120), dtype=torch.bfloat16, device=device, generator=gen
                    )
                    int_b = torch.randn(
                        (5120, 2304), dtype=torch.bfloat16, device=device, generator=gen
                    )
                    interference_out = torch.empty(
                        (512, 2304), dtype=torch.bfloat16, device=device
                    )
                    copy_src = torch.ones(
                        (4 * 1024 * 1024,), dtype=torch.uint8, device=device
                    )
                    copy_dst = torch.empty_like(copy_src)
                    # Warm up the interference GEMM outside the measured launches.
                    with torch.cuda.stream(interference_stream):
                        torch.matmul(int_a, int_b, out=interference_out)
                        copy_dst.copy_(copy_src)
                    interference_stream.synchronize()

                    def submit_interference():
                        with torch.cuda.stream(interference_stream):
                            for _ in range(4):
                                torch.matmul(int_a, int_b, out=interference_out)
                                copy_dst.copy_(copy_src)

                else:
                    submit_interference = None

                for tokens, inputs, workspace, packed in cases:
                    if rank == 0:
                        print(
                            f"Running public FP8 MegaMoE on EP8, T={tokens}", flush=True
                        )

                    def candidate():
                        return flaggems_vllm.megamoe_fp8(
                            *inputs,
                            packed,
                            workspace,
                            output_scale=output_scale,
                        )

                    bitwise_equal = None
                    bitwise_max_abs = None
                    if check_output_scale_bitwise:
                        unscaled = flaggems_vllm.megamoe_fp8(
                            *inputs, packed, workspace, output_scale=1.0
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        scaled = flaggems_vllm.megamoe_fp8(
                            *inputs,
                            packed,
                            workspace,
                            output_scale=output_scale,
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        expected_scaled = unscaled.mul(output_scale)
                        bitwise_equal = bool(torch.equal(scaled, expected_scaled))
                        bitwise_max_abs = float(
                            (scaled.float() - expected_scaled.float()).abs().max()
                        )
                    record = _accuracy(
                        candidate,
                        inputs,
                        workspace,
                        eager_only=tokens > 32,
                        expected_outputs=frozen[tokens][2],
                        baseline=baseline_name,
                        changed_inputs=frozen[tokens][1],
                        on_before_launch=submit_interference,
                        extra_replays=5 if contention else 0,
                        output_scale=output_scale,
                    )
                    if check_output_scale_bitwise:
                        record["output_scale"] = output_scale
                        record["bitwise_equal_to_mul"] = bitwise_equal
                        record["bitwise_max_abs_diff"] = bitwise_max_abs
                    if interference_stream is not None:
                        interference_stream.synchronize()
                        record["interference_finite"] = bool(
                            torch.isfinite(interference_out).all()
                        )
                        record["gpu_max_hw_queues"] = os.environ.get(
                            "GPU_MAX_HW_QUEUES"
                        )
                    record.update(tokens=tokens, rank=rank)
                    path = args.output / f"t{tokens}-rank{rank}.json"
                    path.write_text(json.dumps(record, indent=2) + "\n")
        finally:
            dist.destroy_process_group()

    def _launch_hygon_fp8_ep8(output, mode, *, timeout=900):
        if not _is_hygon_gfx938():
            pytest.skip("requires one gfx938 device")
        if torch.cuda.device_count() < 8:
            pytest.skip("requires eight gfx938 devices")
        worker_args = [
            str(Path(__file__).resolve()),
            "--ep8-worker",
            "--mode",
            mode,
            "--output",
            str(output),
        ]
        _run_torchrun(worker_args, num_ranks=8, timeout=timeout)

    def _check_inference_44_results(output, *, scale=1.0):
        assert len(_HYGON_FP8_INFERENCE_SHAPES) == 44
        for case_id, tokens, active_rows, eager_only in _HYGON_FP8_INFERENCE_SHAPES:
            for rank in range(8):
                result = json.loads((output / f"{case_id}-rank{rank}.json").read_text())
                assert result["case_id"] == case_id
                assert result["rank"] == rank and result["tokens"] == tokens
                assert result["active_rows"] == active_rows
                assert result["eager_only"] == eager_only
                assert result["sync_status"] == 0, result
                if not eager_only:
                    assert result["graph_matches_eager"], result
                original, changed = result["routes"]
                assert original["active_rows"] == active_rows, result
                assert original["active_min_routes"] == 6, result
                assert original["padded_max_routes"] == 0, result
                assert changed["active_rows"] == active_rows, result
                assert changed["active_min_routes"] == 6, result
                assert changed["padded_max_routes"] == 0, result
                assert changed["experts_hit"] <= 12, result
                if active_rows == tokens:
                    assert original["min_routes"] == 6, result
                    assert changed["min_routes"] == 6, result
                steps = (
                    ["eager", "changed_eager"]
                    if eager_only
                    else ["eager", "graph", "changed_graph"]
                )
                assert [c["stage"] for c in result["checks"]] == steps
                assert_fn = (
                    _fp8_hygon_assert_native_error
                    if result["baseline"] == "deepgemm_native"
                    else _fp8_hygon_assert_error
                )
                for n, check in enumerate(result["checks"]):
                    assert_fn(
                        dict(
                            check,
                            baseline=result["baseline"],
                            case_id=case_id,
                            rank=rank,
                            tokens=tokens,
                            step=n,
                        ),
                        tokens,
                        scale,
                    )

    def _check_results(output, tokens, *, scale=1.0, edges=False, contention=False):
        for token in tokens:
            for rank in range(8):
                result = json.loads((output / f"t{token}-rank{rank}.json").read_text())
                assert result["rank"] == rank and result["tokens"] == token
                assert result["sync_status"] == 0, result
                if contention:
                    assert result["gpu_max_hw_queues"] is None, result
                    assert result["interference_finite"], result
                if scale != 1.0:
                    assert result["bitwise_equal_to_mul"], result
                    assert result["bitwise_max_abs_diff"] == 0.0, result
                if token <= 32:
                    assert result["graph_matches_eager"], result
                original, changed = result["routes"]
                if edges:
                    assert original["min_routes"] == 0, result
                    assert changed["experts_hit"] == 6, result
                else:
                    assert original["min_routes"] == 6, result
                    assert changed["experts_hit"] <= 12, result
                assert changed["min_routes"] == 6, result
                steps = ["eager", "graph"] if token <= 32 else ["eager"]
                kind = "changed_graph" if token <= 32 else "changed_eager"
                steps.extend([kind] * (6 if contention else 1))
                assert [c["stage"] for c in result["checks"]] == steps
                assert_fn = (
                    _fp8_hygon_assert_native_error
                    if result.get("baseline") == "deepgemm_native"
                    else _fp8_hygon_assert_error
                )
                for n, check in enumerate(result["checks"]):
                    assert_fn(
                        dict(
                            check,
                            baseline=result.get("baseline", "torch_fp32"),
                            rank=rank,
                            tokens=token,
                            step=n,
                        ),
                        token,
                        scale,
                    )

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8(tmp_path):
        # Compact slots, M16/M32, quantization group and M32/M64 transitions.
        _launch_hygon_fp8_ep8(tmp_path, "boundaries")
        _check_results(tmp_path, _HYGON_FP8_EP8_SUITES["boundaries"]["tokens"])

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8_inference_shapes(tmp_path):
        # Full 44 real-inference shape coverage (6 Decode Graph + 38 Prefill Eager):
        # compares against installed Hygon native deepgemm.mega.mega_moe when
        # available, falling back to pure PyTorch FP32 reference otherwise.
        _launch_hygon_fp8_ep8(tmp_path, "inference_44", timeout=1200)
        _check_inference_44_results(tmp_path)

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8_route_edges(tmp_path):
        _launch_hygon_fp8_ep8(tmp_path, "route_edges")
        _check_results(
            tmp_path, _HYGON_FP8_EP8_SUITES["route_edges"]["tokens"], edges=True
        )

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8_shared_pool_graph(tmp_path):
        _launch_hygon_fp8_ep8(tmp_path, "shared_pool_graph")
        _check_results(tmp_path, _HYGON_FP8_EP8_SUITES["shared_pool_graph"]["tokens"])

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8_multistream_contention(tmp_path):
        _launch_hygon_fp8_ep8(tmp_path, "contention")
        _check_results(
            tmp_path, _HYGON_FP8_EP8_SUITES["contention"]["tokens"], contention=True
        )

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8_output_scale_contract(tmp_path):
        _launch_hygon_fp8_ep8(tmp_path, "output_scale")
        _check_results(
            tmp_path, _HYGON_FP8_EP8_SUITES["output_scale"]["tokens"], scale=1.5
        )

    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_error_detection():
        # Row 1 was never covered by the old three-row check at T=8.
        ref = torch.ones((8, 5120))
        ref[1, 7] = 0
        ref[2].zero_()
        _fp8_hygon_assert_error(_fp8_hygon_measure_error(ref, ref, 1.0), 8, 1.0)
        for row, col, value in (
            (
                1,
                7,
                0.013,
            ),  # Near zero: inside the global max, outside element tolerance.
            (
                1,
                8,
                1.02,
            ),  # Inside relative tolerance + floor, outside the absolute cap.
            (2, 9, 1.0e-6),  # A fully masked row must stay exactly zero.
            (1, 7, float("nan")),
            (1, 7, float("inf")),
        ):
            actual = ref.clone()
            actual[row, col] = value
            check = _fp8_hygon_measure_error(actual, ref, 1.0)
            assert (check["row"], check["channel"]) == (row, col)
            with pytest.raises(AssertionError):
                _fp8_hygon_assert_error(check, 8, 1.0)
        actual = ref.clone()
        actual[1].fill_(0.25)
        ref[1].fill_(0.245)
        check = _fp8_hygon_measure_error(actual, ref, 1.0)
        assert check["out_of_tolerance"] == 0
        with pytest.raises(AssertionError):
            _fp8_hygon_assert_error(check, 8, 1.0)
        zeros = torch.zeros((8, 5120))
        zero_check = _fp8_hygon_measure_error(zeros, zeros, 0.0)
        assert zero_check["relative_l2"] == 0.0 and zero_check["cosine"] == 1.0
        _fp8_hygon_assert_error(zero_check, 8, 0.0)
        bad_zero = zeros.clone()
        bad_zero[0, 0] = 1.0e-6
        with pytest.raises(AssertionError):
            _fp8_hygon_assert_error(
                _fp8_hygon_measure_error(bad_zero, zeros, 0.0), 8, 0.0
            )
        bad_cosine = dict(zero_check, cosine=_COSINE_MIN - 1.0e-4)
        with pytest.raises(AssertionError):
            _fp8_hygon_assert_error(bad_cosine, 8, 1.0)
        # Also verify _correctness with FP8 native tolerances.
        _FP8_NATIVE_ATOL = _fp8_baseline.FP8_NATIVE_ATOL
        _FP8_NATIVE_RTOL = _fp8_baseline.FP8_NATIVE_RTOL
        _FP8_NATIVE_REL_L2_LIMIT = _fp8_baseline.FP8_NATIVE_REL_L2_LIMIT

        fp8_ref = torch.ones((8, 5120), dtype=torch.bfloat16)
        fp8_bad = fp8_ref.clone()
        fp8_bad[3, 19] = 1.25
        fp8_rep = _correctness(
            fp8_bad,
            fp8_ref,
            atol=_FP8_NATIVE_ATOL,
            rtol=_FP8_NATIVE_RTOL,
            rel_l2_limit=_FP8_NATIVE_REL_L2_LIMIT,
        )
        assert fp8_rep["relative_l2"] <= _FP8_NATIVE_REL_L2_LIMIT
        assert not fp8_rep["passed"]
        assert fp8_rep["mismatched_elements"] == fp8_rep["mismatched_tokens"] == 1
        assert fp8_rep["worst_mismatch"]["token"] == 3
        assert fp8_rep["worst_mismatch"]["channel"] == 19

    @pytest.mark.megamoe_fp8_hygon
    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    def test_megamoe_fp8_hygon_workspace_limits():
        with pytest.raises(ValueError, match="rows per rank"):
            HygonFP8MegaMoEWorkspace(0)
        with pytest.raises(ValueError, match="rows per rank"):
            HygonFP8MegaMoEWorkspace(1025)
        with pytest.raises(ValueError, match="rows per rank"):
            HygonFP8MegaMoELocalScratchPool(0, device="cuda")
        with pytest.raises(ValueError, match="rows per rank"):
            HygonFP8MegaMoELocalScratchPool(1025, device="cuda")

    def _fp8_hygon_prep_outputs(hidden, ids, weights):
        return (
            torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
            torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device),
            torch.empty_like(ids, dtype=torch.int64),
            torch.empty_like(ids, dtype=torch.int32),
            torch.empty_like(weights),
        )

    def _fp8_hygon_prep_check(inputs, outputs, placement):
        hidden, ids, weights = inputs
        quantized, scales, remapped_ids, active_ids, route_weights = outputs
        x = hidden.float()
        expected_scales = x.abs().amax(dim=1).clamp_min(1.0e-4) / 448.0
        torch.testing.assert_close(scales, expected_scales, rtol=2e-7, atol=0)
        normalized = (x / expected_scales[:, None]).clamp(-448.0, 448.0)

        # The hardware reciprocal can select either FP8 neighbor at a midpoint.
        # Check distance to the independently rounded value in FP8 ULPs.
        reference = normalized.to(torch.float8_e4m3fn).float()
        actual = quantized.float()
        _, exponent = torch.frexp(reference.abs())
        ulp = torch.exp2((exponent - 4).float()).clamp_min(2.0**-9)
        assert torch.isfinite(actual).all()
        assert ((actual - reference).abs() <= ulp).all()
        # Away from a midpoint the selected FP8 value must agree.
        distance = (normalized - reference).abs()
        stable = distance < 0.20 * ulp
        assert torch.equal(actual[stable], reference[stable])
        assert torch.count_nonzero(actual[0]) == 0

        expected_ids = ids
        if placement is not None:
            expected_ids = torch.where(ids >= 0, placement[ids.clamp_min(0)], ids)
        torch.testing.assert_close(remapped_ids, expected_ids.long(), rtol=0, atol=0)
        torch.testing.assert_close(
            active_ids,
            torch.where(weights != 0, expected_ids, -1).int(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(route_weights, weights, rtol=0, atol=0)

    @pytest.mark.megamoe_fp8_hygon
    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.parametrize(
        ("rows", "remap"),
        [(1, False), (17, True), (1024, True)],
        ids=["zero", "tail", "long"],
    )
    @pytest.mark.parametrize(
        "route_dtype", (torch.int32, torch.int64), ids=["i32", "i64"]
    )
    def test_megamoe_fp8_hygon_prepare_hidden(rows, remap, route_dtype):
        hidden, ids, weights = _fp8_hygon_inputs(rows, seed=21, mask_edges=True)
        inputs = hidden, ids.to(route_dtype), weights
        outputs = _fp8_hygon_prep_outputs(*inputs)
        placement = torch.arange(383, -1, -1, device="cuda") if remap else None

        prepare_hidden(*inputs, *outputs, placement=placement)
        _fp8_hygon_prep_check(inputs, outputs, placement)

    @pytest.mark.megamoe_fp8_hygon
    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    def test_megamoe_fp8_hygon_prepare_hidden_graph():
        inputs = _fp8_hygon_inputs(17, seed=21, mask_edges=True)
        changed = _fp8_hygon_inputs(17, seed=42, mask_edges=True)
        outputs = _fp8_hygon_prep_outputs(*inputs)
        placement = torch.arange(383, -1, -1, device="cuda")
        epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
        status = torch.zeros_like(epoch)

        def prepare():
            prepare_hidden(
                *inputs,
                *outputs,
                placement=placement,
                device_epoch=epoch,
                sync_status=status,
            )

        prepare()
        epoch.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare()

        graph.replay()
        _fp8_hygon_prep_check(inputs, outputs, placement)
        assert epoch.item() == 1
        for destination, source in zip(inputs, changed):
            destination.copy_(source)
        graph.replay()
        _fp8_hygon_prep_check(inputs, outputs, placement)
        assert epoch.item() == 2
        assert status.item() == 0

        epoch.fill_(0x3FFFFFFE)
        graph.replay()
        assert epoch.item() == 0x3FFFFFFE
        assert status.item() == 1

    def _poison_pool_nan(pool):
        raw = pool._raw
        n4 = (raw.numel() // 4) * 4
        raw[:n4].view(torch.int32).fill_(0x7FC07FC0)
        if n4 < raw.numel():
            raw[n4:].fill_(0x7F)

    def _run_hygon_fp8_deep_worker(args):
        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        dist.init_process_group("gloo", timeout=timedelta(seconds=300))
        try:
            import flaggems_vllm

            device = torch.device("cuda", rank)
            weights = tuple(_fp8_hygon_random_weights(device, 487223 + rank))
            pool = HygonFP8MegaMoELocalScratchPool(1024, device=device)
            with HygonFP8MegaMoEWorkspace(8, local_scratch_pool=pool) as ws0:
                packed = ws0.prepare_weights(*weights)
                # 1. prepare_weights_in_place bitwise parity & scratch reuse
                w1_c, w2_c = weights[0].clone(), weights[2].clone()
                w1_ptr, w2_ptr = w1_c.data_ptr(), w2_c.data_ptr()
                scratch = torch.full(
                    (max(w1_c[0].numel(), w2_c[0].numel()),),
                    0xA5,
                    dtype=torch.uint8,
                    device=device,
                )
                packed_ip = ws0.prepare_weights_in_place(
                    w1_c, weights[1], w2_c, weights[3], scratch=scratch
                )
                assert packed_ip._storage[0].data_ptr() == w1_ptr
                assert packed_ip._storage[2].data_ptr() == w2_ptr
                assert torch.equal(
                    packed._storage[0].view(torch.uint8),
                    packed_ip._storage[0].view(torch.uint8),
                )
                assert torch.equal(
                    packed._storage[2].view(torch.uint8),
                    packed_ip._storage[2].view(torch.uint8),
                )

            out_summary = {"rank": rank, "mode": args.mode, "checks": []}

            if args.mode == "adversarial":
                # WHOLE_TOKEN combine boundary (255,256,257) + placement + 6 adversarial route patterns
                perm = torch.arange(383, -1, -1, dtype=torch.int64, device=device)
                for tok in (
                    1,
                    8,
                    32,
                    42,
                    43,
                    96,
                    97,
                    103,
                    104,
                    200,
                    201,
                    255,
                    256,
                    257,
                ):
                    with HygonFP8MegaMoEWorkspace(tok, local_scratch_pool=pool) as ws:
                        h, ids, w = _fp8_hygon_inputs(tok, 15001 + tok * 17 + rank)
                        # Cross-rank placement permutation
                        ws.warmup(h, ids, w, packed, placement=perm)
                        remapped = perm[ids]
                        ref_pl = _fp8_hygon_reference((h, remapped, w), weights, rank)
                        _poison_pool_nan(pool)
                        torch.cuda.synchronize()
                        dist.barrier()
                        y_pl = flaggems_vllm.megamoe_fp8(
                            h, ids, w, packed, ws, placement=perm
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        m_pl = _fp8_hygon_measure_error(y_pl, ref_pl, 1.0)
                        _fp8_hygon_assert_error(m_pl, tok, 1.0)
                        assert int(ws.sync_status.item()) == 0
                        out_summary["checks"].append(
                            {"case": f"placement_poison_T{tok}", **m_pl}
                        )

                        # All-masked (blocks == 0) with NaN-poisoned pool
                        ws.warmup(h, ids, w, packed)
                        all_m = (h, torch.full_like(ids, -1), w)
                        _poison_pool_nan(pool)
                        torch.cuda.synchronize()
                        dist.barrier()
                        y_z = flaggems_vllm.megamoe_fp8(*all_m, packed, ws).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        assert (
                            torch.isfinite(y_z).all() and torch.count_nonzero(y_z) == 0
                        )
                        assert int(ws.sync_status.item()) == 0

                        # All 6 slots on Rank 0 experts {0..5} (extreme skew + multi-lap wrap)
                        ids_r0 = (
                            torch.arange(6, dtype=torch.int64, device=device)
                            .unsqueeze(0)
                            .expand(tok, 6)
                            .contiguous()
                        )
                        ref_r0 = _fp8_hygon_reference((h, ids_r0, w), weights, rank)
                        y_r0 = flaggems_vllm.megamoe_fp8(
                            h, ids_r0, w, packed, ws
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        m_r0 = _fp8_hygon_measure_error(y_r0, ref_r0, 1.0)
                        _fp8_hygon_assert_error(m_r0, tok, 1.0)
                        assert int(ws.sync_status.item()) == 0
                        out_summary["checks"].append(
                            {"case": f"all6_r0_T{tok}", **m_r0}
                        )

                        # Single live slot in cluster (rank 0 row 0 slot 5 -> expert 383/r7)
                        ids_1s = torch.full_like(ids, -1)
                        if rank == 0:
                            ids_1s[0, 5] = 383
                        ref_1s = _fp8_hygon_reference((h, ids_1s, w), weights, rank)
                        y_1s = flaggems_vllm.megamoe_fp8(
                            h, ids_1s, w, packed, ws
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        m_1s = _fp8_hygon_measure_error(y_1s, ref_1s, 1.0)
                        _fp8_hygon_assert_error(m_1s, tok, 1.0)
                        assert int(ws.sync_status.item()) == 0

                        # Duplicate expert IDs within same token
                        ids_dup = torch.empty_like(ids)
                        ex_a = (rank * 48 + 7) % 384
                        ex_b = ((rank + 3) % 8) * 48 + 19
                        ids_dup[:, 0::2] = ex_a
                        ids_dup[:, 1::2] = ex_b
                        ref_dup = _fp8_hygon_reference((h, ids_dup, w), weights, rank)
                        y_dup = flaggems_vllm.megamoe_fp8(
                            h, ids_dup, w, packed, ws
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        m_dup = _fp8_hygon_measure_error(y_dup, ref_dup, 1.0)
                        _fp8_hygon_assert_error(m_dup, tok, 1.0)
                        assert int(ws.sync_status.item()) == 0
                        out_summary["checks"].append(
                            {"case": f"dup_ex_T{tok}", **m_dup}
                        )

            elif args.mode == "multilayer_graph_and_guards":
                # 1. Multi-layer single HIP Graph (16 sequential calls, 1 pool, NaN poison)
                for tok in (8, 32, 104, 256):
                    with ExitStack() as st_ctx:
                        wss = [
                            st_ctx.enter_context(
                                HygonFP8MegaMoEWorkspace(tok, local_scratch_pool=pool)
                            )
                            for _ in range(4)
                        ]
                        inps = [
                            _fp8_hygon_inputs(tok, 21001 + tok * 19 + i * 7 + rank)
                            for i in range(4)
                        ]
                        alts = [
                            _fp8_hygon_inputs(tok, 25001 + tok * 23 + i * 11 + rank)
                            for i in range(4)
                        ]
                        for ws_i, inp_i in zip(wss, inps):
                            ws_i.warmup(*inp_i, packed)
                        eager = [
                            flaggems_vllm.megamoe_fp8(*inp_i, packed, ws_i).clone()
                            for _ in range(4)
                            for ws_i, inp_i in zip(wss, inps)
                        ]
                        torch.cuda.synchronize()
                        dist.barrier()
                        g = torch.cuda.CUDAGraph()
                        g_outs = [
                            torch.empty(
                                (tok, 5120), dtype=torch.bfloat16, device=device
                            )
                            for _ in range(16)
                        ]
                        with torch.cuda.graph(g):
                            idx = 0
                            for _ in range(4):
                                for ws_i, inp_i in zip(wss, inps):
                                    g_outs[idx].copy_(
                                        flaggems_vllm.megamoe_fp8(*inp_i, packed, ws_i)
                                    )
                                    idx += 1
                        _poison_pool_nan(pool)
                        torch.cuda.synchronize()
                        dist.barrier()
                        g.replay()
                        torch.cuda.synchronize()
                        dist.barrier()
                        for a, b in zip(eager, g_outs):
                            assert torch.equal(a, b)
                        for inp_i, alt_i in zip(inps, alts):
                            for d_t, s_t in zip(inp_i, alt_i):
                                d_t.copy_(s_t)
                        refs = [
                            _fp8_hygon_reference(inp_i, weights, rank) for inp_i in inps
                        ]
                        _poison_pool_nan(pool)
                        torch.cuda.synchronize()
                        dist.barrier()
                        g.replay()
                        torch.cuda.synchronize()
                        dist.barrier()
                        for k_i in range(16):
                            m = _fp8_hygon_measure_error(
                                g_outs[k_i], refs[k_i % 4], 1.0
                            )
                            _fp8_hygon_assert_error(m, tok, 1.0)
                        g.reset()
                        for ws_i in wss:
                            assert int(ws_i.sync_status.item()) == 0
                        out_summary["checks"].append(
                            {"case": f"graph16_T{tok}", "ok": True}
                        )

                # 2. output_scale in {0.0, -1.5, 1.5} bitwise contract
                for tok in (8, 256):
                    with HygonFP8MegaMoEWorkspace(tok, local_scratch_pool=pool) as ws:
                        inp = _fp8_hygon_inputs(tok, 31001 + tok + rank)
                        ws.warmup(*inp, packed, output_scale=1.0)
                        base_y = flaggems_vllm.megamoe_fp8(
                            *inp, packed, ws, output_scale=1.0
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        for sc in (0.0, -1.5, 1.5):
                            ws.warmup(*inp, packed, output_scale=sc)
                            y_sc = flaggems_vllm.megamoe_fp8(
                                *inp, packed, ws, output_scale=sc
                            ).clone()
                            torch.cuda.synchronize()
                            dist.barrier()
                            assert torch.equal(y_sc, base_y.mul(sc))
                            ref_sc = _fp8_hygon_reference(
                                inp, weights, rank, output_scale=sc
                            )
                            _fp8_hygon_assert_error(
                                _fp8_hygon_measure_error(y_sc, ref_sc, sc), tok, sc
                            )
                            assert int(ws.sync_status.item()) == 0
                        out_summary["checks"].append(
                            {"case": f"scales_T{tok}", "ok": True}
                        )

                # 3. Epoch overflow guard (0x3FFFFFFD -> valid -> 0x3FFFFFFE -> sync_status=1 + all NaN)
                for tok in (8, 256):
                    with HygonFP8MegaMoEWorkspace(tok, local_scratch_pool=pool) as ws:
                        inp = _fp8_hygon_inputs(tok, 33001 + tok + rank)
                        ws.warmup(*inp, packed)
                        ref = _fp8_hygon_reference(inp, weights, rank)
                        ws._epoch.fill_(0x3FFFFFFD)
                        torch.cuda.synchronize()
                        dist.barrier()
                        y_ok = flaggems_vllm.megamoe_fp8(*inp, packed, ws).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        _fp8_hygon_assert_error(
                            _fp8_hygon_measure_error(y_ok, ref, 1.0), tok, 1.0
                        )
                        assert int(ws._epoch.item()) == 0x3FFFFFFE
                        assert int(ws.sync_status.item()) == 0
                        y_ov = flaggems_vllm.megamoe_fp8(*inp, packed, ws).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        assert int(ws._epoch.item()) == 0x3FFFFFFE
                        assert int(ws.sync_status.item()) == 1
                        assert torch.isnan(y_ov).all()
                        out_summary["checks"].append(
                            {"case": f"epoch_guard_T{tok}", "ok": True}
                        )

                # 4. Negative API guards
                with HygonFP8MegaMoEWorkspace(8, local_scratch_pool=pool) as ws:
                    h, ids, w = _fp8_hygon_inputs(8, 35001 + rank)
                    ws.warmup(h, ids, w, packed)
                    for bad_sc in (float("nan"), float("inf"), float("-inf")):
                        with pytest.raises(ValueError, match="finite"):
                            flaggems_vllm.megamoe_fp8(
                                h, ids, w, packed, ws, output_scale=bad_sc
                            )
                    with pytest.raises(NotImplementedError):
                        flaggems_vllm.megamoe_fp8(
                            h, ids, w, packed, ws, activation_clamp=8.0
                        )
                    with pytest.raises(ValueError):
                        flaggems_vllm.megamoe_fp8(h.half(), ids, w, packed, ws)
                    with pytest.raises(ValueError):
                        flaggems_vllm.megamoe_fp8(
                            h.T.contiguous().T, ids, w, packed, ws
                        )
                    h_big = torch.randn(
                        (8 * 5120 + 1,), dtype=torch.bfloat16, device=device
                    )
                    h_unaligned = h_big[1:].view(8, 5120)
                    assert h_unaligned.data_ptr() % 16 != 0
                    with pytest.raises(ValueError, match="16-byte-aligned"):
                        flaggems_vllm.megamoe_fp8(h_unaligned, ids, w, packed, ws)
                    with pytest.raises(RuntimeError, match="warm up"):
                        flaggems_vllm.megamoe_fp8(
                            h, ids, w, packed, ws, output_scale=2.25
                        )
                with pytest.raises(ValueError, match="open"):
                    flaggems_vllm.megamoe_fp8(h, ids, w, packed, ws)
                out_summary["checks"].append(
                    {"case": "api_negative_guards", "ok": True}
                )

            elif args.mode == "determinism_pathological_lifecycle":
                # 1. Run-to-run bitwise determinism (Decode G=128 & Prefill G=384 skew)
                for tok in (32, 256):
                    with HygonFP8MegaMoEWorkspace(tok, local_scratch_pool=pool) as ws:
                        h, ids, w = _fp8_hygon_inputs(tok, 41001 + tok * 13 + rank)
                        ids = (ids % 6) * 8 + (ids // 6) % 2
                        ws.warmup(h, ids, w, packed, output_scale=1.5)
                        _poison_pool_nan(pool)
                        torch.cuda.synchronize()
                        dist.barrier()
                        base = flaggems_vllm.megamoe_fp8(
                            h, ids, w, packed, ws, output_scale=1.5
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        for _ in range(5):
                            _poison_pool_nan(pool)
                            torch.cuda.synchronize()
                            dist.barrier()
                            cur = flaggems_vllm.megamoe_fp8(
                                h, ids, w, packed, ws, output_scale=1.5
                            ).clone()
                            torch.cuda.synchronize()
                            dist.barrier()
                            assert torch.equal(base, cur), f"non-det T={tok}"
                            assert int(ws.sync_status.item()) == 0
                        out_summary["checks"].append(
                            {"case": f"determinism_6x_T{tok}", "ok": True}
                        )

                # 2. Pathological IEEE-754 regimes (neg-gate exp(+inf), subnormals,
                #    signed +/-0.0, canceling +/-50 weights, +/-448 saturation)
                for tok in (32, 256):
                    with HygonFP8MegaMoEWorkspace(tok, local_scratch_pool=pool) as ws:
                        h0, ids0, w0 = _fp8_hygon_inputs(tok, 43001 + tok * 19 + rank)
                        ws.warmup(h0, ids0, w0, packed, output_scale=1.0)
                        cases = [
                            (
                                "neg_gate_extreme",
                                (h0.float() * 80.0).to(torch.bfloat16),
                                ids0,
                                w0,
                            ),
                            ("subnormal_1e38", torch.full_like(h0, 1e-38), ids0, w0),
                            (
                                "signed_zero",
                                torch.where(
                                    (torch.arange(tok, device=device)[:, None] % 2)
                                    == 0,
                                    torch.zeros_like(h0),
                                    -torch.zeros_like(h0),
                                ),
                                ids0,
                                w0,
                            ),
                            (
                                "cancel_pm50_w",
                                h0,
                                ids0,
                                torch.where(
                                    (torch.arange(6, device=device)[None, :] % 2) == 0,
                                    torch.full_like(w0, 50.0),
                                    torch.full_like(w0, -50.0),
                                ),
                            ),
                            (
                                "sat_pm448",
                                h0.sign().mul(448.0).to(torch.bfloat16),
                                ids0,
                                w0,
                            ),
                        ]
                        for cname, hc, idsc, wc in cases:
                            hc = hc.contiguous()
                            wc = wc.contiguous()
                            _poison_pool_nan(pool)
                            torch.cuda.synchronize()
                            dist.barrier()
                            yc = flaggems_vllm.megamoe_fp8(
                                hc, idsc, wc, packed, ws
                            ).clone()
                            torch.cuda.synchronize()
                            dist.barrier()
                            assert torch.isfinite(
                                yc
                            ).all(), f"non-finite {cname} T={tok}"
                            assert int(ws.sync_status.item()) == 0
                            if cname == "signed_zero":
                                assert torch.count_nonzero(yc) == 0
                            else:
                                refc = _fp8_hygon_reference(
                                    (hc, idsc, wc), weights, rank
                                )
                                mc = _fp8_hygon_measure_error(yc, refc, 1.0)
                                if cname in (
                                    "neg_gate_extreme",
                                    "cancel_pm50_w",
                                    "sat_pm448",
                                ):
                                    assert mc["worst_row_relative_l2"] <= 0.015625, mc
                                else:
                                    _fp8_hygon_assert_error(mc, tok, 1.0)
                            out_summary["checks"].append(
                                {"case": f"ieee754_{cname}_T{tok}", "ok": True}
                            )

                # 3. Multi-cycle IPC slab + Decode/Prefill HIP Graph lifecycle zero-leak
                cap_stream = torch.cuda.Stream(device=device)
                fd_start = len(os.listdir("/proc/self/fd"))
                alloc_c1 = None
                for cyc in range(6):
                    for tok in (32, 256):
                        with HygonFP8MegaMoEWorkspace(
                            tok, local_scratch_pool=pool
                        ) as ws:
                            h, ids, w = _fp8_hygon_inputs(
                                tok, 47001 + cyc * 97 + tok + rank
                            )
                            ids_i32 = ids.to(torch.int32).contiguous()
                            gh, gids, gw = h.clone(), ids_i32.clone(), w.clone()
                            ws.warmup(gh, gids, gw, packed, output_scale=1.5)
                            cap_stream.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(cap_stream):
                                for _ in range(2):
                                    flaggems_vllm.megamoe_fp8(
                                        gh, gids, gw, packed, ws, output_scale=1.5
                                    )
                            torch.cuda.current_stream().wait_stream(cap_stream)
                            torch.cuda.synchronize()
                            dist.barrier()
                            gr = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(gr, stream=cap_stream):
                                gout = flaggems_vllm.megamoe_fp8(
                                    gh, gids, gw, packed, ws, output_scale=1.5
                                )
                            torch.cuda.synchronize()
                            dist.barrier()
                            _poison_pool_nan(pool)
                            torch.cuda.synchronize()
                            dist.barrier()
                            gr.replay()
                            torch.cuda.synchronize()
                            yg = gout.clone()
                            dist.barrier()
                            ye = flaggems_vllm.megamoe_fp8(
                                gh, gids, gw, packed, ws, output_scale=1.5
                            ).clone()
                            torch.cuda.synchronize()
                            dist.barrier()
                            assert torch.equal(
                                yg, ye
                            ), f"graph!=eager cyc={cyc} T={tok}"
                            assert int(ws.sync_status.item()) == 0
                            del gr
                    if cyc == 0:
                        alloc_c1 = torch.cuda.memory_allocated(device)
                fd_end = len(os.listdir("/proc/self/fd"))
                alloc_end = torch.cuda.memory_allocated(device)
                assert fd_end == fd_start, f"FD drift {fd_start} -> {fd_end}"
                assert alloc_end == alloc_c1, f"VRAM drift {alloc_c1} -> {alloc_end}"
                out_summary["checks"].append(
                    {"case": "ipc_graph_lifecycle_6cyc_zero_leak", "ok": True}
                )

            (args.output / f"{args.mode}-rank{rank}.json").write_text(
                json.dumps(out_summary, indent=2) + "\n"
            )
        finally:
            dist.destroy_process_group()

    def _launch_hygon_fp8_deep(output, mode):
        _launch_hygon_fp8_ep8(output, mode, timeout=600)
        for r in range(8):
            rec = json.loads((output / f"{mode}-rank{r}.json").read_text())
            assert rec["rank"] == r and len(rec["checks"]) > 0

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8_adversarial_routing_and_placement(tmp_path):
        _launch_hygon_fp8_deep(tmp_path, "adversarial")

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8_multilayer_graph_scales_and_guards(tmp_path):
        _launch_hygon_fp8_deep(tmp_path, "multilayer_graph_and_guards")

    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_ep8_determinism_pathological_and_lifecycle(tmp_path):
        _launch_hygon_fp8_deep(tmp_path, "determinism_pathological_lifecycle")

    @pytest.mark.megamoe_fp8_hygon
    @pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
    def test_megamoe_fp8_hygon_gfx938_capability_guard(monkeypatch):
        """Export only megamoe_fp8 via _hygon/ops and reject non-gfx938 calls."""
        from types import SimpleNamespace

        hygon_ops, hygon_ops_megamoe = _hygon_exports()

        assert not hasattr(_hygon, "ARCH_MAP")
        assert flaggems_vllm.megamoe_fp8 is hygon_ops.megamoe_fp8
        assert not hasattr(flaggems_vllm, "HygonFP8MegaMoEWorkspace")
        assert not hasattr(flaggems_vllm, "HygonFP8MegaMoELocalScratchPool")
        assert "megamoe_fp8" in hygon_ops.__all__
        assert "HygonFP8MegaMoEWorkspace" not in hygon_ops.__all__
        assert "HygonFP8MegaMoELocalScratchPool" not in hygon_ops.__all__
        assert not hasattr(hygon_ops_megamoe, "megamoe_fp8")
        assert hasattr(HygonFP8MegaMoEWorkspace, "raise_if_sync_failed")

        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda idx=0: SimpleNamespace(
                gcnArchName="gfx936:sramecc+:xnack-", major=9, minor=0
            ),
        )
        with pytest.raises(NotImplementedError, match="gfx938"):
            flaggems_vllm.megamoe_fp8(None, None, None, None, None)

    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_hygon_fp8_exports():
        from unittest.mock import patch

        # Hygon ops eagerly imports unrelated kernels that need TLE or HIP.
        # Always exercise the real package on Hygon and the real MegaMoE exports.
        unavailable = []
        if flaggems_vllm.vendor_name != "hygon":
            if not has_triton_tle():
                unavailable.extend(("causal_conv1d_fn", "causal_conv1d_update"))
            if importlib.util.find_spec("triton.language.extra.hip") is None:
                unavailable.append("megapreattention")

        with ExitStack() as imports:
            if unavailable:
                stubs = {
                    f"{_hygon.__name__}.ops.{name}": SimpleNamespace(**{name: None})
                    for name in unavailable
                }
                imports.enter_context(patch.dict(sys.modules, stubs))
                imports.enter_context(patch.dict(vars(_hygon)))

            hygon_ops, hygon_ops_megamoe = _hygon_exports()

            assert "megamoe_fp8" in hygon_ops.__all__
            assert hygon_ops.megamoe_fp8 is megamoe_fp8
            assert not hasattr(hygon_ops_megamoe, "megamoe_fp8")

    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_hygon_arch_isolation(monkeypatch):
        """Verify gfx936/gfx938 arch detection and FP8 MegaMoE entry guard isolation."""

        monkeypatch.setattr(flaggems_vllm, "vendor_name", "hygon")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.version, "hip", "6.0")

        # Simulate gfx936: FP8 entry raises NotImplementedError.
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda idx=0: SimpleNamespace(
                gcnArchName="gfx936:sramecc+:xnack-", major=9, minor=0
            ),
        )
        assert _is_hygon_gfx936() and not _is_hygon_gfx938()
        with pytest.raises(NotImplementedError, match="gfx938"):
            megamoe_fp8(None, None, None, None, None)

        # Simulate gfx938: architecture helper classifies as gfx938, not gfx936.
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda idx=0: SimpleNamespace(
                gcnArchName="gfx938:sramecc+:xnack-", major=9, minor=0
            ),
        )
        assert _is_hygon_gfx938() and not _is_hygon_gfx936()

    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    @pytest.mark.parametrize(
        ("tokens", "expected"),
        [
            (1, (128, 16, True, False, False)),
            (42, (128, 16, True, False, False)),
            (43, (128, 16, False, False, False)),
            (96, (128, 16, False, False, False)),
            (97, (128, 32, False, False, True)),
            (103, (128, 32, False, False, True)),
            (104, (384, 32, False, True, True)),
            (200, (384, 32, False, True, True)),
            (201, (384, 64, False, True, True)),
            (1024, (384, 64, False, True, True)),
        ],
    )
    def test_megamoe_fp8_hygon_bucket_geometry(tokens, expected):
        _, _, quant_group, block_m, _, _, compact, _, _, needs_act, needs_ratios = (
            _bucket_geometry(tokens)
        )
        assert (quant_group, block_m, compact, needs_act, needs_ratios) == expected

    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_dynamic_token_parameters():
        """Exact lengths must not specialize the JIT on value or alignment."""
        for probe, lengths in (
            (_prepare_bitmap_dispatch, ("ROWS", "MAX_BLOCKS")),
            (_prepare_routed_dispatch, ("ROWS", "MAX_BLOCKS")),
            (_persistent_fp8_megamoe, ("TOKENS",)),
        ):
            params = {p.name: p for p in probe.params}
            for name in lengths:
                param = params[name]
                assert not param.is_constexpr
                assert param.do_not_specialize
                assert param.do_not_specialize_on_alignment

        # The slot count is derived from TOKENS. Only layout choices stay static.
        main = {p.name: p for p in _persistent_fp8_megamoe.params}
        assert "RANK_SLOTS" not in main
        for name in ("COMPACT", "BITMAP_STRIDE", "WHOLE_TOKEN"):
            assert main[name].is_constexpr

    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_weights_descriptor_is_frozen():
        weights = HygonFP8MegaMoEWeights(_storage=())
        with pytest.raises(FrozenInstanceError):
            weights._storage = ()

    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_scopes_use_buffer_ops():
        hcu_knobs = getattr(knobs, "hcu", None)
        if hcu_knobs is None or not hasattr(hcu_knobs, "use_buffer_ops"):
            pytest.skip("requires FlagTree HCU knobs.hcu.use_buffer_ops")

        with hcu_knobs.scope():
            hcu_knobs.use_buffer_ops = True
            assert hcu_knobs.use_buffer_ops is True
            with _disable_hcu_buffer_ops():
                assert hcu_knobs.use_buffer_ops is False
            assert hcu_knobs.use_buffer_ops is True

            with pytest.raises(RuntimeError, match="sentinel"):
                with _disable_hcu_buffer_ops():
                    assert hcu_knobs.use_buffer_ops is False
                    raise RuntimeError("sentinel")
            assert hcu_knobs.use_buffer_ops is True

    @pytest.mark.megamoe
    @pytest.mark.megamoe_fp8_hygon
    def test_megamoe_fp8_hygon_raise_if_sync_failed(monkeypatch):
        """raise_if_sync_failed must report self._epoch and raise RuntimeError, not AttributeError."""
        monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
        ws = object.__new__(HygonFP8MegaMoEWorkspace)
        ws.device = torch.device("cpu")
        ws._slab = object()
        ws._epoch = torch.tensor([7], dtype=torch.int32)
        ws.sync_status = torch.tensor([0], dtype=torch.int32)

        ws.raise_if_sync_failed()

        ws.sync_status.fill_(1)
        with pytest.raises(RuntimeError, match=r"status=1, epoch=7"):
            ws.raise_if_sync_failed()

        ws._slab = None
        with pytest.raises(RuntimeError, match="closed"):
            ws.raise_if_sync_failed()

    if __name__ == "__main__":
        if _IS_ACCURACY_WORKER:
            _run_accuracy_worker()
        elif _IS_INT8_HYGON_ACCURACY_WORKER:
            cli = argparse.ArgumentParser(description=__doc__)
            cli.add_argument(
                "--int8-hygon-accuracy-worker", action="store_true", required=True
            )
            cli.add_argument(
                "--world-size",
                type=int,
                choices=_int8_baseline.SUPPORTED_WORLD_SIZES,
                required=True,
            )
            cli.add_argument("--tokens", type=int, required=True)
            cli.add_argument(
                "--data-dir", type=Path, default=_int8_baseline.DEFAULT_DATA_DIR
            )
            cli.add_argument("--ncta", type=int, choices=range(1, 81), default=80)
            cli.add_argument("--sync-max-spins", type=int, default=100_000_000)
            cli.add_argument(
                "--host-library",
                type=Path,
                default=_int8_baseline.DEFAULT_HOST_LIBRARY,
            )
            _run_int8_hygon_accuracy_worker(cli.parse_args())
        elif _IS_FP8_HYGON_WORKER:
            cli = argparse.ArgumentParser(description=__doc__)
            cli.add_argument("--ep8-worker", action="store_true", required=True)
            cli.add_argument("--mode", required=True)
            cli.add_argument("--output", type=Path, required=True)
            _run_hygon_fp8_worker(cli.parse_args())
        elif "--ascend-worker" in sys.argv:
            _run_ascend_accuracy_worker(sys.argv[-1])
