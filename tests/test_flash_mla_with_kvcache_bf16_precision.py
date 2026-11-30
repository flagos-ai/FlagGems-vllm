# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Full-H64 native-equivalence regressions for BF16 sparse decode.

The historical B8/3296-page case is generated locally, including its exact
post-capture mutation. Every output and LSE element is checked with the existing
criteria. Native-equivalence cases record FP32 comparisons as diagnostics:
the native reference itself has known failures against those stricter checks.
Explicit oracle cases separately gate finite-score and scale edge semantics.
Set FLAGGEMS_BF16_REQUIRE_FP32=1 to make the unrounded FP32 diagnostics gate
native-equivalence cases as well; this includes the historical H64 case.
"""

import math
import os
from pathlib import Path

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
gpu_modules = base.gpu_modules

VALID_COUNTS = (0, 1, 19, 63, 64, 65, 127, 2048)
INPUT_NAMES = ("q", "kv", "indices")
KNOWN_FOCUS = (3, 0, 55, 336)
# Logical bytes from the original full-H64 failure, before and after mutation.
# These constants detect accidental changes to the reproducer's RNG or masks.
KNOWN_HASHES = {
    "original": {
        "q": "8a029437d7cdf34b176ea4d1c799914a7816a1322de58929ab62d56e04e8fed5",
        "kv": "1321b83b24bad7d627077f4344b608ce4cb9a2859083187b6456111f217e2e2d",
        "indices": "2f3931b52ac22b5a2e8bdd053c9ce9cf7217e34841bbfad4714433ce93efd006",
    },
    "changed": {
        "q": "7be38b5abcc6cd976dbaae24021aba31f2c893029a99a1113592239c873fc80b",
        "kv": "3dcb7b52c614ec2268a08718c68600854e12b4bc1cad16ba667b0292e97ff17e",
        "indices": "7e236caf7570fe039cc140e54d9646d35df7f4bf81aeffc5872692df2ba7cc7d",
    },
}


@pytest.fixture(scope="module")
def evidence_directory(request, tmp_path_factory):
    requested = request.config.getoption("--output", default=None)
    if requested:
        output = Path(requested).resolve()
        directory = output.with_name(output.stem + ".h64-precision-details")
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = tmp_path_factory.mktemp("flashmla-h64-precision-details")
    return directory


def _allocation_signature(inputs):
    return {
        name: (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype)
        for name, value in inputs.items()
        if value is not None
    }


def _change_inputs_in_place(inputs):
    """Exact historical mutation; arithmetic stays on the original device."""
    allocations = _allocation_signature(inputs)
    before = {name: inputs[name].reshape(-1)[:1024].clone() for name in INPUT_NAMES}
    inputs["q"].neg_()
    inputs["kv"].mul_(0.75)
    indices = inputs["indices"]
    pool = inputs["kv"].numel() // 576
    valid = (indices >= 0) & (indices < pool)
    indices.copy_(torch.where(valid, (indices + 113) % pool, indices))
    indices[0, 0] = torch.arange(2048, dtype=torch.int32, device=indices.device) % pool
    indices[1, 0].fill_(-1)
    changes = {
        name: not torch.equal(before[name], inputs[name].reshape(-1)[:1024])
        for name in INPUT_NAMES
    }
    assert all(changes.values()), "Q, KV and index contents must all change"
    assert _allocation_signature(inputs) == allocations
    return {"contents_changed": changes, "same_addresses_and_strides": True}


def _check_known_hashes(evidence, stage):
    assert {
        name: evidence[name]["sha256_logical_bytes"] for name in INPUT_NAMES
    } == KNOWN_HASHES[stage], "Historical H64 input bytes changed"


def _diagnostic_scalar(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


def _run_precision_case(
    request,
    directory,
    modules,
    *,
    pages,
    seed,
    count_rotation=0,
    known=False,
    repeats=2,
    unaligned=False,
    ring=None,
):
    cpu = base.make_cpu_inputs(8, pages=pages, mode="short", seed=seed, amplitude=1.0)
    if count_rotation:
        cpu["indices"] = cpu["indices"].roll(count_rotation, dims=0)
    counts = (cpu["indices"] >= 0).sum(dim=-1).flatten().tolist()
    assert sorted(counts) == list(VALID_COUNTS)
    # All 64 query heads remain active, including the historical bad head 55.
    assert (cpu["q"] != 0).any(dim=-1).all()
    original_evidence = base.input_evidence(cpu)
    if known:
        _check_known_hashes(original_evidence, "original")
    reference = base.fp32_reference(cpu)
    inputs = base.to_device(cpu)
    del cpu
    if unaligned:
        storage = torch.empty(
            inputs["q"].numel() + 1, dtype=torch.bfloat16, device="cuda"
        )
        offset = storage[1:].view_as(inputs["q"])
        offset.copy_(inputs["q"])
        inputs["q"] = offset
    allocations = _allocation_signature(inputs)
    eager_metadata = base.get_mla_metadata()[0]
    graph_metadata = base.get_mla_metadata()[0]
    eager_out = torch.empty((8, 1, 64, 512), dtype=torch.bfloat16, device="cuda")
    graph_out = torch.empty_like(eager_out)
    assert modules.vendor.uses_pr1049_pipeline(
        inputs["q"], inputs["kv"], eager_out
    ) == (not unaligned)
    if ring is not None:
        pipeline = modules.vendor._load_pr1049_pipeline()
        assert pipeline._flash_mla_sparse_ring() == ring
        assert pipeline._can_use_tle_flash_mla_sparse_fwd(
            inputs["q"], inputs["kv"], ring
        )

    def eager():
        return base.invoke(
            modules.public, inputs, metadata=eager_metadata, out=eager_out
        )

    def capture_call():
        return base.invoke(
            modules.public, inputs, metadata=graph_metadata, out=graph_out
        )

    # Complete the native call before candidate compilation/launch, as in the
    # standalone reproducer. No function or registered API is replaced.
    native = base.invoke(modules.native, inputs)
    torch.cuda.synchronize()
    base.output_contract(native, inputs)
    original_native = base.cpu_answer(native)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            eager()
            capture_call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_answer = capture_call()
    torch.cuda.synchronize()
    graph_pointers = tuple(value.data_ptr() for value in graph_answer)
    rows, failures = [], []

    def measure(stage, repeat, expected, native_cpu):
        eager_out.fill_(float("nan"))
        eager_answer = eager()
        torch.cuda.synchronize()
        base.output_contract(eager_answer, inputs, eager_out)
        eager_cpu = base.cpu_answer(eager_answer)
        for value in graph_answer:
            value.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        base.output_contract(graph_answer, inputs, graph_out)
        assert tuple(value.data_ptr() for value in graph_answer) == graph_pointers
        assert _allocation_signature(inputs) == allocations
        graph_cpu = base.cpu_answer(graph_answer)
        native_checks = {
            "eager": base.compare_pair(eager_cpu, native_cpu),
            "graph": base.compare_pair(graph_cpu, native_cpu),
        }
        graph_eager = base.compare_pair(graph_cpu, eager_cpu)
        diagnostics = {
            name: base.compare_pair(answer, expected)
            for name, answer in (
                ("native", native_cpu),
                ("eager", eager_cpu),
                ("graph", graph_cpu),
            )
        }
        row = {
            "stage": stage,
            "repeat": repeat,
            "native_equivalence": native_checks,
            "graph_eager_equivalence": graph_eager,
            "fp32_reference": diagnostics,
            "native_equivalence_passed": all(
                v["passed"] for v in native_checks.values()
            ),
            "strict_fp32_reference_passed": all(
                v["passed"] for v in diagnostics.values()
            ),
            "graph_output_and_lse_poisoned": True,
        }
        if known:
            row["historical_focus"] = {
                "index": list(KNOWN_FOCUS),
                "native": _diagnostic_scalar(native_cpu[0][KNOWN_FOCUS]),
                "eager": _diagnostic_scalar(eager_cpu[0][KNOWN_FOCUS]),
                "graph": _diagnostic_scalar(graph_cpu[0][KNOWN_FOCUS]),
                "fp32": _diagnostic_scalar(expected[0][KNOWN_FOCUS]),
            }
        rows.append(row)
        if not row["native_equivalence_passed"] or not graph_eager["passed"]:
            failures.append(
                {
                    "stage": stage,
                    "repeat": repeat,
                    "native": native_cpu,
                    "eager": eager_cpu,
                    "graph": graph_cpu,
                    "fp32_reference": expected,
                }
            )

    measure("original", 0, reference, original_native)
    mutation = _change_inputs_in_place(inputs)
    changed_cpu = {
        name: value.detach().cpu() if value is not None else None
        for name, value in inputs.items()
    }
    changed_evidence = base.input_evidence(changed_cpu)
    if known:
        _check_known_hashes(changed_evidence, "changed")
    reference = base.fp32_reference(changed_cpu)
    for repeat in range(repeats):
        native = base.invoke(modules.native, inputs)
        torch.cuda.synchronize()
        base.output_contract(native, inputs)
        measure("changed", repeat, reference, base.cpu_answer(native))

    packet = {
        "scope": "all 64 heads, every output and LSE element, registered public API",
        "configuration": {
            "batch": 8,
            "pages": pages,
            "seed": seed,
            "amplitude": 1.0,
            "valid_counts": counts,
            "count_rotation": count_rotation,
            "known_h64_regression": known,
            "unaligned_legacy": unaligned,
            "requested_ring": ring,
        },
        "original_inputs": original_evidence,
        "changed_inputs": changed_evidence,
        "input_mutation": mutation,
        "fp32_is_diagnostic_only": os.environ.get("FLAGGEMS_BF16_REQUIRE_FP32") != "1",
        "stages": rows,
        "native_equivalence_passed": all(r["native_equivalence_passed"] for r in rows),
        "graph_eager_equivalence_passed": all(
            r["graph_eager_equivalence"]["passed"] for r in rows
        ),
        "strict_fp32_reference_passed": all(
            r["strict_fp32_reference_passed"] for r in rows
        ),
    }
    failed_tensors = (
        {"changed_inputs": changed_cpu, "outputs": failures} if failures else None
    )
    base.persist(request, directory, packet, failed_tensors)
    base.require_diagnostics(packet)
    assert packet[
        "graph_eager_equivalence_passed"
    ], "Changed-input graph differs from eager"


@pytest.mark.parametrize("unaligned", [False, True], ids=["pipeline", "legacy"])
def test_bf16_known_h64_changed_input_precision(
    request, evidence_directory, gpu_modules, unaligned
):
    _run_precision_case(
        request,
        evidence_directory,
        gpu_modules,
        pages=3296,
        seed=20261117,
        known=True,
        repeats=5,
        unaligned=unaligned,
    )


@pytest.mark.parametrize(
    "pages,seed,count_rotation",
    ((64, 20261117, 0), (64, 20261118, 3), (3296, 20261118, 0), (3296, 20261119, 5)),
)
def test_bf16_h64_neighboring_sparse_precision(
    request, evidence_directory, gpu_modules, pages, seed, count_rotation
):
    _run_precision_case(
        request,
        evidence_directory,
        gpu_modules,
        pages=pages,
        seed=seed,
        count_rotation=count_rotation,
    )


def _run_scale_oracle_case(request, directory, modules, cpu, *, scale, unaligned):
    """Check finite-score extremes independently of native kernel behavior."""
    counts = (cpu["indices"] >= 0).sum(dim=-1).flatten().tolist()
    assert counts == list(VALID_COUNTS)
    reference = base.fp32_reference(cpu, scale=scale)
    inputs = base.to_device(cpu)
    if unaligned:
        storage = torch.empty(
            inputs["q"].numel() + 1, dtype=torch.bfloat16, device="cuda"
        )
        inputs["q"] = storage[1:].view_as(inputs["q"]).copy_(inputs["q"])
        assert inputs["q"].data_ptr() % 16 == 2
    allocations = _allocation_signature(inputs)
    out = torch.full((8, 1, 64, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    assert modules.vendor.uses_pr1049_pipeline(inputs["q"], inputs["kv"], out) == (
        not unaligned
    )
    metadata = base.get_mla_metadata()[0]

    def call():
        return base.invoke(
            modules.public, inputs, metadata=metadata, out=out, softmax_scale=scale
        )

    answer = call()
    torch.cuda.synchronize()
    base.output_contract(answer, inputs, out)
    eager = base.cpu_answer(answer)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
        call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_answer = call()
    for value in graph_answer:
        value.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    base.output_contract(graph_answer, inputs, out)
    assert _allocation_signature(inputs) == allocations
    replayed = base.cpu_answer(graph_answer)
    checks = {
        "eager": base.compare_pair(eager, reference),
        "graph": base.compare_pair(replayed, reference),
    }
    graph_eager = base.compare_pair(replayed, eager)
    passed = all(check["passed"] for check in checks.values())
    packet = {
        "scope": "independent FP32 oracle for full-H64 finite-scale edge cases",
        "native_reference_executed": False,
        "configuration": {
            "scale": scale,
            "unaligned_legacy": unaligned,
            "valid_counts": counts,
        },
        "inputs": base.input_evidence(cpu),
        "fp32_reference": checks,
        "strict_fp32_reference_passed": passed,
        "graph_eager_equivalence": graph_eager,
        "graph_output_and_lse_poisoned": True,
    }
    failures = (
        None
        if passed and graph_eager["passed"]
        else {
            "inputs": cpu,
            "eager": eager,
            "graph": replayed,
            "fp32_reference": reference,
        }
    )
    base.persist(request, directory, packet, failures)
    assert passed, "Finite-scale oracle failed; see diagnostic JSON"
    assert graph_eager["passed"], "Finite-scale graph differs from eager"


@pytest.mark.parametrize("unaligned", (False, True), ids=("pipeline", "legacy"))
@pytest.mark.parametrize("kv_sign", (-1, 1), ids=("negative_logits", "positive_logits"))
def test_bf16_extreme_finite_logits_oracle(
    request, evidence_directory, gpu_modules, unaligned, kv_sign
):
    cpu = base.make_cpu_inputs(8, mode="short", seed=20261130)
    # Scores stay finite in FP32, but cancellation inside an FMA can leave a
    # large residual when subtracting the row maximum in base-two coordinates.
    cpu["q"].fill_(2.0**50)
    cpu["kv"].fill_(kv_sign * (2.0**50))
    _run_scale_oracle_case(
        request,
        evidence_directory,
        gpu_modules,
        cpu,
        scale=0.0625,
        unaligned=unaligned,
    )


@pytest.mark.parametrize("unaligned", (False, True), ids=("pipeline", "legacy"))
@pytest.mark.parametrize("scale", (0.0, -0.0625), ids=("zero_scale", "negative_scale"))
def test_bf16_nonpositive_finite_scale_oracle(
    request, evidence_directory, gpu_modules, unaligned, scale
):
    cpu = base.make_cpu_inputs(8, mode="short", seed=20261130, amplitude=0.1)
    _run_scale_oracle_case(
        request,
        evidence_directory,
        gpu_modules,
        cpu,
        scale=scale,
        unaligned=unaligned,
    )


def test_bf16_known_h64_pipe_changed_input_precision(
    request, evidence_directory, gpu_modules, monkeypatch
):
    pipeline = gpu_modules.vendor._load_pr1049_pipeline()
    if not pipeline._tle_ring_supported("pipe"):
        pytest.skip("Compiler does not support the optional TLE pipe primitives")
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", "1")
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_PIPE", "1")
    _run_precision_case(
        request,
        evidence_directory,
        gpu_modules,
        pages=3296,
        seed=20261117,
        known=True,
        repeats=5,
        ring="pipe",
    )
