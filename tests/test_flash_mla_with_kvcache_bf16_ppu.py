# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PPU BF16 sparse-decode tests with real pipeline and legacy launch checks.

The original helpers and host invariants are retained in the non-collected
validation base. Candidate calls exercise the registered top-level API with
generic schedule metadata. Input generators and numerical criteria are shared
unchanged with that base; launch observations identify the actual kernels.
"""

import functools
import hashlib
import importlib
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import flaggems_vllm

from . import _flashmla_bf16_validation_base as base

pytestmark = [
    pytest.mark.flash_mla_with_kvcache,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "thead", reason="T-Head BF16 backend tests"
    ),
]
# Fixtures needed by the original public/host invariants exported below.
gpu_modules = base.gpu_modules


def _scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _tensor_metadata(value):
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "data_ptr": value.data_ptr(),
    }


class LaunchRecorder:
    """Observe an actual launch request without changing its implementation."""

    def __init__(self, name, target, counts, records):
        self.name, self.target = name, target
        self.counts, self.records = counts, records

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __getitem__(self, grid):
        launch = self.target[grid]

        def observed(*args, **kwargs):
            names = getattr(self.target, "arg_names", ())
            if not names:
                names = getattr(getattr(self.target, "fn", None), "arg_names", ())
            arguments = dict(zip(names, args))
            arguments.update(kwargs)
            record = {
                "kernel": self.name,
                "grid": (
                    [_scalar(x) for x in grid] if isinstance(grid, tuple) else str(grid)
                ),
                "scalars": {
                    k: _scalar(v)
                    for k, v in arguments.items()
                    if not isinstance(v, torch.Tensor)
                },
                "tensors": {
                    k: _tensor_metadata(v)
                    for k, v in arguments.items()
                    if isinstance(v, torch.Tensor)
                },
            }
            result = launch(*args, **kwargs)
            self.counts[self.name] += 1
            self.records.append(record)
            return result

        return observed


@pytest.fixture(scope="module")
def modules():
    if flaggems_vllm.vendor_name != "thead" or not torch.cuda.is_available():
        pytest.skip("Requires PPU and a full PR1502 compiler; CPU collect is allowed")
    vendor = importlib.import_module(base.VENDOR_NAME)
    public = base.registered_public_api()
    if not hasattr(vendor, "_load_pr1049_pipeline"):
        pytest.fail(
            "Requires the integrated BF16 pipeline backend; check the package source"
        )
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    torch.set_num_threads(4)
    native_function = native.flash_mla_with_kvcache

    @functools.wraps(native_function)
    def completed_native_reference(*args, **kwargs):
        # Validation-only completion fence, matching the audited standalone
        # validator. Never synchronize within a graph capture.
        answer = native_function(*args, **kwargs)
        if not torch.cuda.is_current_stream_capturing():
            query = args[0] if args else kwargs["q"]
            torch.cuda.synchronize(query.device)
        return answer

    with patch.object(
        native, "flash_mla_with_kvcache", completed_native_reference
    ), patch.dict(
        os.environ,
        {"FLAGGEMS_FLASHMLA_SPARSE_TLE": "1", "FLAGGEMS_FLASHMLA_SPARSE_PIPE": "0"},
    ):
        pipeline = vendor._load_pr1049_pipeline()
        assert pipeline._tle_ring_supported("asm"), "Missing complete PR1502 support"
        assert pipeline.RESCALE_THR == 0
        assert pipeline.M_FLOOR == float("-inf")
        yield SimpleNamespace(
            native=native, public=public, vendor=vendor, pipeline=pipeline
        )


@pytest.fixture(scope="module")
def evidence_directory(request, tmp_path_factory):
    requested = request.config.getoption("--output", default=None)
    if requested:
        output = Path(requested).resolve()
        directory = output.with_name(output.stem + ".pipeline-details")
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = tmp_path_factory.mktemp("flashmla-pipeline-details")
    return directory


def observe_kernels(modules, counts, records):
    stack = ExitStack()
    for name in ("_schedule", "_attention", "_combine"):
        stack.enter_context(
            patch.object(
                modules.vendor,
                name,
                LaunchRecorder(
                    "legacy." + name, getattr(modules.vendor, name), counts, records
                ),
            )
        )
    for name in ("_mla_kernel", "_mla_kernel_pipe", "_combine_kernel"):
        stack.enter_context(
            patch.object(
                modules.pipeline,
                name,
                LaunchRecorder(name, getattr(modules.pipeline, name), counts, records),
            )
        )
    if hasattr(modules.pipeline, "TRITON_FWD_KERNELS"):
        plain = modules.pipeline.TRITON_FWD_KERNELS
        stack.enter_context(
            patch.dict(
                plain,
                {
                    warps: LaunchRecorder(
                        f"plain_triton_w{warps}", target, counts, records
                    )
                    for warps, target in plain.items()
                },
            )
        )
    return stack


def expected_route(inputs, out=None):
    """Test-side metadata contract, independent of the candidate selector."""
    q, kv = inputs["q"], inputs["kv"]
    batch = q.shape[0]
    return (
        (batch == 8 or batch >= 12)
        and q.is_contiguous()
        and kv.is_contiguous()
        and q.data_ptr() % 16 == 0
        and kv.data_ptr() % 16 == 0
        and (out is None or out.data_ptr() % 16 == 0)
    )


def assert_launches(
    modules, inputs, counts, records, *, calls, legacy_schedules, out=None
):
    batch = inputs["q"].shape[0]
    pipeline_route = expected_route(inputs, out)
    assert counts["_mla_kernel_pipe"] == 0
    assert not any(count for key, count in counts.items() if key.startswith("plain_"))
    if pipeline_route:
        assert counts["_mla_kernel"] == calls
        assert not any(
            count for key, count in counts.items() if key.startswith("legacy.")
        )
        device = inputs["q"].device.index
        n_sm = modules.pipeline._mma_sm_count(device)
        nsplit, chunk, bh = modules.pipeline._plan(batch, 64, 576, 2048, n_sm)
        assert counts["_combine_kernel"] == calls * int(nsplit > 1)
        for record in records:
            if record["kernel"] != "_mla_kernel":
                continue
            scalars, tensors = record["scalars"], record["tensors"]
            assert scalars["nsplit"] == nsplit and scalars["chunk"] == chunk
            assert scalars["QK_WARPS"] == scalars["PV_WARPS"] == 8
            assert scalars["RESCALE_THR"] == 0 and scalars["M_FLOOR"] == "-inf"
            assert scalars["KV_I64"] == (inputs["kv"].numel() >= 2**31)
            assert record["grid"] == [min(batch * nsplit * (64 // bh), n_sm)]
            assert tensors["q"]["shape"] == [batch, 64, 576]
            assert tensors["kv"]["shape"] == [inputs["kv"].shape[0] * 64, 1, 576]
            assert tensors["indices"]["shape"] == [batch, 1, 2048]
            for name in ("q", "kv", "indices"):
                assert tensors[name]["data_ptr"] == inputs[name].data_ptr()
            if out is not None:
                assert tensors["output"]["data_ptr"] == out.data_ptr()
    else:
        assert counts["_mla_kernel"] == counts["_combine_kernel"] == 0
        assert counts["legacy._attention"] == calls
        assert counts["legacy._schedule"] == legacy_schedules
        assert counts["legacy._combine"] == calls * int(batch % 20 != 0)


def run_case(
    request,
    directory,
    modules,
    *,
    batch,
    mode="full",
    pages=64,
    seed=20261106,
    sink="none",
    out_argument=False,
    padded_pages=False,
    layout=None,
    cpu=None,
):
    if cpu is None:
        cpu = base.make_cpu_inputs(
            batch,
            mode=mode,
            pages=pages,
            seed=seed,
            sink=sink,
            padded_pages=padded_pages,
        )
    reference = base.fp32_reference(cpu)
    native_inputs = base.to_device(cpu)
    inputs = dict(native_inputs)
    retained_storage = []
    if layout in ("q_offset", "kv_offset"):
        name = layout.split("_")[0]
        original = inputs[name]
        storage = torch.empty(original.numel() + 1, device="cuda", dtype=original.dtype)
        inputs[name] = storage[1:].view(original.shape).copy_(original)
        retained_storage.append(storage)
        assert inputs[name].data_ptr() % 16 == 2
    shape = (batch, 1, 64, 512)
    out = None
    if layout == "out_offset":
        storage = torch.full(
            (batch * 64 * 512 + 2,), -97, device="cuda", dtype=torch.bfloat16
        )
        out = storage[1:-1].view(shape)
        retained_storage.append(storage)
        assert out.data_ptr() % 16 == 2
    elif out_argument:
        out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    # Unaligned candidate input views use the same logical values as the
    # aligned native reference. Native is never asked to accept a new layout.
    native = base.invoke(modules.native, native_inputs)
    base.output_contract(native, native_inputs)
    metadata = base.get_mla_metadata()[0]
    counts, records = Counter(), []
    with observe_kernels(modules, counts, records):
        first = base.invoke(modules.public, inputs, metadata=metadata, out=out)
        torch.cuda.synchronize()
        base.output_contract(first, inputs, out)
        first_cpu = base.cpu_answer(first)
        repeat = base.invoke(modules.public, inputs, metadata=metadata, out=out)
        torch.cuda.synchronize()
        base.output_contract(repeat, inputs, out)
    assert_launches(
        modules,
        inputs,
        counts,
        records,
        calls=2,
        legacy_schedules=int(batch != 8),
        out=out,
    )
    canaries_ok = True
    if layout == "out_offset":
        canaries_ok = (
            retained_storage[-1][0].item() == -97
            and retained_storage[-1][-1].item() == -97
        )
    pair = base.compare_pair(first_cpu, native)
    reused = base.compare_pair(repeat, native)
    strict = {
        "native": base.compare_pair(native, reference),
        "candidate": base.compare_pair(first_cpu, reference),
    }
    packet = {
        "scope": "real pipeline/legacy dispatch with unchanged native and FP32 criteria",
        "configuration": {
            "batch": batch,
            "mode": mode,
            "pages": pages,
            "seed": seed,
            "sink": sink,
            "layout": layout,
            "padded_pages": padded_pages,
        },
        "expected_pipeline": expected_route(inputs, out),
        "kernel_counts": dict(counts),
        "actual_launch_records": records,
        "inputs": base.input_evidence(cpu),
        "native_reference_layout": (
            "original aligned input values"
            if layout in ("q_offset", "kv_offset")
            else "same input layout"
        ),
        "native_equivalence": pair,
        "metadata_reuse_equivalence": reused,
        "fp32_reference": strict,
        "native_equivalence_passed": pair["passed"] and reused["passed"],
        "strict_fp32_reference_passed": all(
            value["passed"] for value in strict.values()
        ),
        "out_canaries_unchanged": canaries_ok,
    }
    failures = None
    if (
        not packet["native_equivalence_passed"]
        or not packet["strict_fp32_reference_passed"]
        or not canaries_ok
    ):
        failures = {
            "inputs": cpu,
            "native": base.cpu_answer(native),
            "candidate": first_cpu,
            "reused": base.cpu_answer(repeat),
            "fp32_reference": reference,
        }
    base.persist(request, directory, packet, failures)
    assert canaries_ok, "Output writes changed a canary"
    base.require_diagnostics(packet)


# These parameter sets reproduce every one of the original 173 precision packets.
@pytest.mark.parametrize("batch", (*base.BUCKETS, 20, 60, 72, 88, 96, 104, 112, 128))
def test_pipeline_batch_native_equivalence(request, evidence_directory, modules, batch):
    run_case(request, evidence_directory, modules, batch=batch)


@pytest.mark.parametrize(
    "mode",
    (
        "empty",
        "empty_first",
        "short",
        "leading_empty_tiles",
        "holes",
        "cross_page",
        "duplicates",
    ),
)
@pytest.mark.parametrize("batch", (2, 4, 8, 12, 16, 24, 48, 64, 72, 128))
def test_pipeline_sparse_edges(request, evidence_directory, modules, mode, batch):
    run_case(request, evidence_directory, modules, batch=batch, mode=mode)


@pytest.mark.parametrize("sink", ("finite", "positive_inf", "negative_inf"))
@pytest.mark.parametrize(
    "batch", (2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 60, 64, 72, 128)
)
def test_pipeline_sink(request, evidence_directory, modules, sink, batch):
    run_case(request, evidence_directory, modules, batch=batch, sink=sink)


def test_pipeline_full_pool(request, evidence_directory, modules):
    run_case(request, evidence_directory, modules, batch=8, pages=3296)


def test_pipeline_out_buffer(request, evidence_directory, modules):
    run_case(request, evidence_directory, modules, batch=8, out_argument=True)


@pytest.mark.parametrize("batch", (2, 4, 8, 12, 16, 24, 40, 48, 64, 72, 128))
def test_pipeline_padded_page_stride(request, evidence_directory, modules, batch):
    run_case(request, evidence_directory, modules, batch=batch, padded_pages=True)


@pytest.mark.parametrize("batch", (1, 2, 4, 8, 12, 16, 24, 40, 48, 56, 64, 72, 128))
@pytest.mark.parametrize("schedule", ("fresh", "reuse"))
def test_pipeline_changed_input_graph(
    request, evidence_directory, modules, batch, schedule
):
    implementations = {"native": modules.native, "candidate": modules.public}
    original = base.make_cpu_inputs(batch, seed=20261106)
    static = base.to_device(original)
    metadata = {
        name: base.metadata_for(module)[0] for name, module in implementations.items()
    }
    out_buffers = {
        name: torch.empty((batch, 1, 64, 512), dtype=torch.bfloat16, device="cuda")
        for name in implementations
    }

    def call(name):
        meta = metadata[name] if schedule == "reuse" else None
        return base.invoke(
            implementations[name], static, metadata=meta, out=out_buffers[name]
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name in implementations:
            call(name)
            call(name)
    torch.cuda.current_stream().wait_stream(stream)
    graphs, outputs, counts, records = {}, {}, Counter(), []
    with observe_kernels(modules, counts, records):
        for name in implementations:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs[name] = call(name)
            graphs[name] = graph
    assert_launches(
        modules,
        static,
        counts,
        records,
        calls=1,
        legacy_schedules=int(schedule == "fresh" and batch != 8),
        out=out_buffers["candidate"],
    )
    rows, failures = [], []
    for replay in range(2):
        changed = base.make_cpu_inputs(batch, seed=20262107 + replay)
        flags = {
            key: not torch.equal(original[key], changed[key])
            for key in ("q", "kv", "indices")
        }
        assert all(flags.values())
        for key in ("q", "kv", "indices"):
            static[key].copy_(changed[key])
        reference = base.fp32_reference(changed)
        native_eager = base.invoke(modules.native, static)
        torch.cuda.synchronize()
        for name in implementations:
            for output in outputs[name]:
                output.fill_(float("nan"))
            graphs[name].replay()
        torch.cuda.synchronize()
        pairs = {
            name: base.compare_pair(value, native_eager)
            for name, value in outputs.items()
        }
        strict = {
            name: base.compare_pair(value, reference) for name, value in outputs.items()
        }
        row = {
            "replay": replay,
            "input_changes": flags,
            "inputs": base.input_evidence(changed),
            "output_and_lse_poisoned": True,
            "native_equivalence": pairs,
            "fp32_reference": strict,
            "native_equivalence_passed": all(v["passed"] for v in pairs.values()),
            "strict_fp32_reference_passed": all(v["passed"] for v in strict.values()),
        }
        rows.append(row)
        if (
            not row["native_equivalence_passed"]
            or not row["strict_fp32_reference_passed"]
        ):
            failures.append(
                {
                    "inputs": changed,
                    "outputs": {n: base.cpu_answer(v) for n, v in outputs.items()},
                    "native_eager": base.cpu_answer(native_eager),
                    "fp32_reference": reference,
                }
            )
    packet = {
        "scope": "changed-input CUDA graph replay; real kernel names and unchanged thresholds",
        "batch": batch,
        "schedule": schedule,
        "capture_kernel_counts": dict(counts),
        "actual_launch_records": records,
        "replays": rows,
        "native_equivalence_passed": all(
            row["native_equivalence_passed"] for row in rows
        ),
        "strict_fp32_reference_passed": all(
            row["strict_fp32_reference_passed"] for row in rows
        ),
    }
    base.persist(request, evidence_directory, packet, failures or None)
    base.require_diagnostics(packet)


@pytest.mark.parametrize("batch", (8, 24, 64))
@pytest.mark.parametrize("layout", ("q_offset", "kv_offset", "out_offset"))
def test_pipeline_alignment_guard_uses_real_legacy(
    request, evidence_directory, modules, batch, layout
):
    run_case(
        request,
        evidence_directory,
        modules,
        batch=batch,
        layout=layout,
        out_argument=True,
    )


@pytest.mark.parametrize("batch", (8, 24, 64, 128))
def test_pipeline_direct_backend_honors_out_and_lse(
    request, evidence_directory, modules, batch
):
    cpu = base.make_cpu_inputs(batch, seed=20261109, amplitude=0.1)
    inputs = base.to_device(cpu)
    expected = base.fp32_reference(cpu)
    native = base.invoke(modules.native, inputs)
    out = torch.full(
        (batch, 1, 64, 512), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    lse = torch.full((batch, 64, 1), float("nan"), device="cuda", dtype=torch.float32)
    pointers = (out.data_ptr(), lse.data_ptr())
    metadata = base.get_mla_metadata()[0]
    counts, records = Counter(), []
    with observe_kernels(modules, counts, records):
        modules.vendor.sparse_decode_v32_bf16_thead(
            inputs["q"],
            inputs["kv"],
            inputs["indices"],
            attn_sink=None,
            out=out,
            lse=lse,
            sm_scale=0.0625,
            sched_meta=metadata,
        )
    torch.cuda.synchronize()
    assert (out.data_ptr(), lse.data_ptr()) == pointers
    assert_launches(
        modules, inputs, counts, records, calls=1, legacy_schedules=0, out=out
    )
    main = next(r for r in records if r["kernel"] == "_mla_kernel")
    assert main["tensors"]["lse"]["data_ptr"] == pointers[1]
    assert main["tensors"]["output"]["shape"] == [batch, 64, 512]
    assert main["tensors"]["lse"]["shape"] == [batch, 64]
    pair = base.compare_pair((out, lse), native)
    strict = {
        "native": base.compare_pair(native, expected),
        "candidate": base.compare_pair((out, lse), expected),
    }
    packet = {
        "scope": "preallocated output and LSE are written by real pipeline kernels",
        "kernel_counts": dict(counts),
        "actual_launch_records": records,
        "native_equivalence": pair,
        "fp32_reference": strict,
        "native_equivalence_passed": pair["passed"],
        "strict_fp32_reference_passed": all(v["passed"] for v in strict.values()),
    }
    failures = (
        None
        if pair["passed"] and packet["strict_fp32_reference_passed"]
        else {
            "inputs": cpu,
            "native": base.cpu_answer(native),
            "candidate": base.cpu_answer((out, lse)),
            "fp32_reference": expected,
        }
    )
    base.persist(request, evidence_directory, packet, failures)
    base.require_diagnostics(packet)


@pytest.mark.parametrize("batch", (8, 24))
@pytest.mark.parametrize("corruption", ("pipeline_owner", "native_opaque"))
def test_pipeline_rejects_foreign_metadata_before_launch(modules, corruption, batch):
    inputs = base.to_device(base.make_cpu_inputs(batch, amplitude=0.1))
    metadata = base.get_mla_metadata()[0]
    if corruption == "pipeline_owner":
        metadata._pr1049_bf16_decode_owner = ("not-owned",)
    else:
        metadata.tile_scheduler_metadata = torch.empty(
            (20, 8), dtype=torch.int32, device="cuda"
        )
        metadata.num_splits = torch.empty(
            (batch + 1,), dtype=torch.int32, device="cuda"
        )
    counts, records = Counter(), []
    with observe_kernels(modules, counts, records), pytest.raises(
        ValueError, match="unowned|changed|owner"
    ):
        base.invoke(modules.public, inputs, metadata=metadata)
    assert not counts and not records


@pytest.mark.parametrize("batch", (8, 24))
@pytest.mark.parametrize("first_pipeline", (True, False))
def test_pipeline_and_legacy_share_owned_metadata(
    request, evidence_directory, modules, first_pipeline, batch
):
    cpu = base.make_cpu_inputs(batch, seed=20261110, amplitude=0.1)
    inputs = base.to_device(cpu)
    expected = base.fp32_reference(cpu)
    native = base.invoke(modules.native, inputs)
    native_fp32 = base.compare_pair(native, expected)
    storage = torch.empty(inputs["q"].numel() + 1, device="cuda", dtype=torch.bfloat16)
    offset_q = storage[1:].view(inputs["q"].shape).copy_(inputs["q"])
    assert offset_q.data_ptr() % 16 == 2
    metadata = base.get_mla_metadata()[0]
    out = torch.empty((batch, 1, 64, 512), device="cuda", dtype=torch.bfloat16)
    sequence = (True, False, True) if first_pipeline else (False, True, False)
    rows, failures = [], []
    schedule_seen = False
    for pipeline_route in sequence:
        actual = inputs if pipeline_route else {**inputs, "q": offset_q}
        counts, records = Counter(), []
        with observe_kernels(modules, counts, records):
            answer = base.invoke(modules.public, actual, metadata=metadata, out=out)
        torch.cuda.synchronize()
        base.output_contract(answer, actual, out)
        assert_launches(
            modules,
            actual,
            counts,
            records,
            calls=1,
            legacy_schedules=int(
                batch != 8 and not pipeline_route and not schedule_seen
            ),
            out=out,
        )
        schedule_seen |= not pipeline_route
        pair = base.compare_pair(answer, native)
        strict = base.compare_pair(answer, expected)
        rows.append(
            {
                "pipeline": pipeline_route,
                "counts": dict(counts),
                "launches": records,
                "native_equivalence": pair,
                "fp32_reference": {"native": native_fp32, "candidate": strict},
            }
        )
        if not pair["passed"] or not strict["passed"]:
            failures.append(
                {
                    "inputs": cpu,
                    "candidate": base.cpu_answer(answer),
                    "native": base.cpu_answer(native),
                    "fp32_reference": expected,
                }
            )
    packet = {
        "scope": "pipeline/legacy routing transitions preserve one owned metadata object",
        "batch": batch,
        "stages": rows,
        "native_fp32": native_fp32,
        "native_equivalence_passed": all(
            r["native_equivalence"]["passed"] for r in rows
        ),
        "strict_fp32_reference_passed": native_fp32["passed"]
        and all(r["fp32_reference"]["candidate"]["passed"] for r in rows),
    }
    base.persist(request, evidence_directory, packet, failures or None)
    base.require_diagnostics(packet)


def _persist_oracle_only(request, directory, packet, failures=None):
    """Keep oracle-only evidence separate; never invent native equivalence."""
    identity = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:16]
    packet.update(
        nodeid=request.node.nodeid,
        criteria=base.CRITERIA,
        native_reference_executed=False,
    )
    if failures:
        path = directory / (identity + ".oracle-only-failed.pt")
        with path.open("xb") as stream:
            torch.save(failures, stream)
        packet["failed_tensors"] = str(path)
    path = directory / (identity + ".oracle-only.json")
    with path.open("x") as stream:
        json.dump(packet, stream, indent=2, allow_nan=False)
        stream.write("\n")
    base.cfg.TEST_RESULTS.setdefault(request.node.nodeid, {})[
        "pipeline_oracle_only"
    ] = packet


@pytest.mark.parametrize("mode", ("positive_oob", "extreme_negative_finite"))
def test_pipeline_additional_mask_and_range_oracle(
    request, evidence_directory, modules, mode
):
    cpu = base.make_cpu_inputs(24, seed=20261111, amplitude=0.1)
    if mode == "positive_oob":
        cpu["indices"][:, :, ::17] = cpu["kv"].shape[0] * 64 + 7
        cpu["indices"][:, :, 1::17] = -11
    else:
        # Exact BF16 powers of two give a finite dot far below the old -1e30
        # max floor. This input is checked against the independent FP32 oracle.
        cpu["q"].fill_(2.0**50)
        cpu["kv"].fill_(-(2.0**50))
    reference = base.fp32_reference(cpu)
    inputs = base.to_device(cpu)
    counts, records = Counter(), []
    with observe_kernels(modules, counts, records):
        answer = base.invoke(modules.public, inputs)
    torch.cuda.synchronize()
    assert_launches(modules, inputs, counts, records, calls=1, legacy_schedules=0)
    check = base.compare_pair(answer, reference)
    packet = {
        "scope": "candidate-only FP32 oracle; no unverified native-OOB invocation",
        "case": mode,
        "inputs": base.input_evidence(cpu),
        "fp32_reference": check,
        "kernel_counts": dict(counts),
        "actual_launch_records": records,
    }
    failures = (
        None
        if check["passed"]
        else {
            "inputs": cpu,
            "candidate": base.cpu_answer(answer),
            "fp32_reference": reference,
        }
    )
    _persist_oracle_only(request, evidence_directory, packet, failures)
    assert check["passed"], "Candidate does not match the unchanged FP32 criteria"


def test_pipeline_large_pool_uses_i64_offsets(request, evidence_directory, modules):
    """Heavy gate: roughly4.4GB BF16 KV, so run only after small gates pass."""
    batch, pages = 24, 60000
    cpu = base.make_cpu_inputs(batch, pages=pages, seed=20261112, amplitude=0.1)
    cpu["indices"][:, :, -1] = pages * 64 - 1
    assert cpu["kv"].numel() >= 2**31
    assert int(cpu["indices"][0, 0, -1]) * 576 >= 2**31
    run_case(
        request,
        evidence_directory,
        modules,
        batch=batch,
        pages=pages,
        seed=20261112,
        out_argument=True,
        cpu=cpu,
    )


# Original public/host invariants are real aliases, not copied or reimplemented.
test_bf16_ppu_host_guard_rejects_unsupported = (
    base.test_bf16_ppu_host_guard_rejects_unsupported
)
test_bf16_ppu_host_rejects_native_opaque_schedule = (
    base.test_bf16_ppu_host_rejects_native_opaque_schedule
)
test_bf16_ppu_host_static_b8_matches_all_dynamic_schedule_rows = (
    base.test_bf16_ppu_host_static_b8_matches_all_dynamic_schedule_rows
)
test_bf16_ppu_host_static_b8_scope_is_exact = (
    base.test_bf16_ppu_host_static_b8_scope_is_exact
)
test_bf16_ppu_host_static_metadata_no_allocation_and_ownership = (
    base.test_bf16_ppu_host_static_metadata_no_allocation_and_ownership
)
test_bf16_ppu_host_real_storage_alias_guard = (
    base.test_bf16_ppu_host_real_storage_alias_guard
)
test_bf16_comparator_rejects_uniform_magnitude_error = (
    base.test_bf16_comparator_rejects_uniform_magnitude_error
)
test_bf16_oracle_empty_duplicate_and_sink_semantics = (
    base.test_bf16_oracle_empty_duplicate_and_sink_semantics
)
test_bf16_ppu_public_unsupported = base.test_bf16_ppu_public_unsupported
test_bf16_ppu_public_output_alias_rejected = (
    base.test_bf16_ppu_public_output_alias_rejected
)
test_bf16_ppu_public_metadata_ownership = base.test_bf16_ppu_public_metadata_ownership
