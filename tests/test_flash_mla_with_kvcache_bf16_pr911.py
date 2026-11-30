# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PR911 independent BF16 accuracy gates; native parity is recorded separately.

The captured matrix contains 20 physical geometries, not captured tensor values.
Four active heads reconstruct the GLM TP16 caller; full H64 is supplemental.
Known failures are ordinary failing tests, never xfail or a vendor-error waiver.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

import flaggems_vllm

from . import _flashmla_bf16_validation_base as base
from . import conftest as cfg
from .flashmla_bf16_pr911_utils import (
    REFERENCE_PROVENANCE,
    compare_pr911_pair,
    pr911_reference,
)
from .test_flash_mla_with_kvcache_bf16_precision import (
    _change_inputs_in_place,
    _check_known_hashes,
)

pytestmark = [
    pytest.mark.flash_mla_with_kvcache,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "thead", reason="T-Head BF16 sparse decode"
    ),
]
gpu_modules = base.gpu_modules
CASES_PATH = Path(__file__).parent / "data/flashmla_bf16_captured_shapes.json"
CAPTURED = json.loads(CASES_PATH.read_text())["cases"]
if cfg.QUICK_MODE:
    CAPTURED = CAPTURED[::5]


@pytest.fixture(scope="module")
def evidence_directory(request, tmp_path_factory):
    requested = request.config.getoption("--output", default=None)
    if requested:
        output = Path(requested).resolve()
        directory = output.with_name(output.stem + ".pr911-details")
        directory.mkdir(parents=True, exist_ok=False)
        return directory
    return tmp_path_factory.mktemp("flashmla-bf16-pr911")


def _benchmark_inputs(config):
    path = Path(__file__).parents[1] / "benchmark/flashmla_glm_inputs.py"
    spec = importlib.util.spec_from_file_location("_pr911_captured_inputs", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    case = {k: v for k, v in config.items() if k not in ("seed", "evidence_class")}
    tensors = helper.make_inputs(case, "bf16", device="cpu", seed=config["seed"])
    return {k: tensors[k] for k in ("q", "kv", "indices")} | {"sink": None}


def _output_buffer(batch, unaligned=False):
    size = batch * 64 * 512
    storage = torch.empty(size + int(unaligned), dtype=torch.bfloat16, device="cuda")
    return storage[int(unaligned) :].view(batch, 1, 64, 512)


def _check_case(
    request,
    directory,
    modules,
    cpu,
    *,
    case_metadata,
    active_heads=64,
    scale=0.0625,
    change_inputs=False,
    unaligned=False,
    unaligned_out=False,
    ring="asm",
    known=False,
    acceptance="pr911",
):
    if acceptance not in ("pr911", "native"):
        raise ValueError("Unknown BF16 acceptance criterion")
    source_root = Path(__file__).parents[1] / "src"
    for module in (modules.public, modules.vendor):
        assert Path(module.__file__).resolve().is_relative_to(source_root)
    if known:
        _check_known_hashes(base.input_evidence(cpu), "original")
    if active_heads == 4:
        cpu["q"][:, :, 4:].zero_()
    original_evidence = base.input_evidence(cpu)
    expected = pr911_reference(cpu, scale)
    inputs = base.to_device(cpu)
    del cpu
    if unaligned:
        storage = torch.empty(
            inputs["q"].numel() + 1, dtype=torch.bfloat16, device="cuda"
        )
        q = storage[1:].view_as(inputs["q"])
        q.copy_(inputs["q"])
        inputs["q"] = q
    batch = inputs["q"].shape[0]
    eager_meta = base.get_mla_metadata()[0]
    graph_meta = base.get_mla_metadata()[0]
    eager_out = _output_buffer(batch, unaligned_out)
    graph_out = _output_buffer(batch, unaligned_out)
    expected_pipeline = modules.vendor.uses_pr1049_pipeline(
        inputs["q"], inputs["kv"], eager_out
    )
    if unaligned or unaligned_out:
        assert not expected_pipeline
    if ring == "pipe":
        pipeline = modules.vendor._load_pr1049_pipeline()
        if not pipeline._can_use_tle_flash_mla_sparse_fwd(
            inputs["q"], inputs["kv"], ring
        ):
            pytest.skip("Compiler does not provide the optional pipe path")
        assert pipeline._flash_mla_sparse_ring() == "pipe"

    def eager():
        return base.invoke(
            modules.public,
            inputs,
            metadata=eager_meta,
            out=eager_out,
            softmax_scale=scale,
        )

    def graph_call():
        return base.invoke(
            modules.public,
            inputs,
            metadata=graph_meta,
            out=graph_out,
            softmax_scale=scale,
        )

    native = base.invoke(modules.native, inputs, softmax_scale=scale)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            eager()
            graph_call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = graph_call()
    torch.cuda.synchronize()
    graph_pointers = tuple(value.data_ptr() for value in captured)
    stages, failed_outputs = [], []

    def measure(label, reference, native_answer):
        eager_out.fill_(float("nan"))
        current = eager()
        torch.cuda.synchronize()
        base.output_contract(current, inputs, eager_out)
        eager_cpu = base.cpu_answer(current)
        for value in captured:
            value.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        base.output_contract(captured, inputs, graph_out)
        assert tuple(value.data_ptr() for value in captured) == graph_pointers
        graph_cpu = base.cpu_answer(captured)
        fresh_out = _output_buffer(batch, True) if unaligned_out else None
        if fresh_out is not None:
            fresh_out.fill_(float("nan"))
        fresh = base.invoke(modules.public, inputs, out=fresh_out, softmax_scale=scale)
        torch.cuda.synchronize()
        base.output_contract(fresh, inputs, fresh_out)
        answers = {
            "native": base.cpu_answer(native_answer),
            "candidate_eager": eager_cpu,
            "candidate_graph": graph_cpu,
            "candidate_fresh_metadata": base.cpu_answer(fresh),
        }
        independent = {
            name: compare_pr911_pair(answer, reference)
            for name, answer in answers.items()
        }
        native_checks = {
            name: base.compare_pair(answer, answers["native"])
            for name, answer in answers.items()
            if name != "native"
        }
        graph_check = base.compare_pair(graph_cpu, eager_cpu)
        active_checks = {
            name: compare_pr911_pair(
                (answer[0][:, :, :active_heads], answer[1][:, :active_heads]),
                (reference[0][:, :, :active_heads], reference[1][:, :active_heads]),
            )
            for name, answer in answers.items()
        }
        active_native_checks = {
            name: compare_pr911_pair(
                (answer[0][:, :, :active_heads], answer[1][:, :active_heads]),
                (
                    answers["native"][0][:, :, :active_heads],
                    answers["native"][1][:, :active_heads],
                ),
            )
            for name, answer in answers.items()
            if name != "native"
        }
        passed = all(
            check["passed"]
            for name, check in (*independent.items(), *active_checks.items())
            if name != "native"
        )
        row = {
            "stage": label,
            "pr911_bf16_reference": independent,
            "candidate_independent_passed": passed,
            "native_equivalence": native_checks,
            "graph_eager_equivalence": graph_check,
            "poisoned_graph_output_and_lse": True,
            "effective_head_checks": active_checks,
            "native_effective_head_checks": active_native_checks,
        }
        stages.append(row)
        if (
            not passed
            or not graph_check["passed"]
            or not all(
                c["passed"]
                for c in (*native_checks.values(), *active_native_checks.values())
            )
        ):
            failed_outputs.append(
                {
                    "stage": label,
                    "outputs": answers,
                    "upstream_bf16_reference": reference,
                }
            )

    measure("original", expected, native)
    mutation = changed_evidence = None
    if change_inputs:
        mutation = _change_inputs_in_place(inputs)
        changed = {
            name: value.detach().cpu() if value is not None else None
            for name, value in inputs.items()
        }
        changed_evidence = base.input_evidence(changed)
        if known and active_heads == 64:
            _check_known_hashes(changed_evidence, "changed")
        reference = pr911_reference(changed, scale)
        native = base.invoke(modules.native, inputs, softmax_scale=scale)
        torch.cuda.synchronize()
        measure("changed_same_addresses", reference, native)

    packet = {
        "nodeid": request.node.nodeid,
        "case": case_metadata,
        "active_heads": active_heads,
        "all_returned_heads_checked": 64,
        "effective_head_cosine_also_gated": True,
        "reference_provenance": REFERENCE_PROVENANCE,
        "criteria": base.CRITERIA,
        "fp8_scale_exception_applied": False,
        "registered_public_api": True,
        "pipeline_expected": expected_pipeline,
        "ring": ring,
        "unaligned_q": unaligned,
        "unaligned_output": unaligned_out,
        "fresh_metadata_out_mode": (
            "unaligned_preallocated" if unaligned_out else "out_none"
        ),
        "original_inputs": original_evidence,
        "changed_inputs": changed_evidence,
        "mutation": mutation,
        "stages": stages,
        "candidate_independent_passed": all(
            s["candidate_independent_passed"] for s in stages
        ),
        "native_independent_passed": all(
            s["pr911_bf16_reference"]["native"]["passed"] for s in stages
        ),
        "native_equivalence_passed": all(
            check["passed"]
            for s in stages
            for check in s["native_equivalence"].values()
        ),
        "graph_eager_passed": all(
            s["graph_eager_equivalence"]["passed"] for s in stages
        ),
        "native_effective_head_passed": all(
            check["passed"]
            for s in stages
            for check in s["native_effective_head_checks"].values()
        ),
        "acceptance_criterion": acceptance,
    }
    packet["acceptance_passed"] = packet["graph_eager_passed"] and (
        packet["candidate_independent_passed"]
        if acceptance == "pr911"
        else packet["native_equivalence_passed"]
        and packet["native_effective_head_passed"]
    )
    identity = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:16]
    if failed_outputs:
        tensor_path = directory / (identity + ".failed-outputs.pt")
        torch.save(failed_outputs, tensor_path)
        packet["failed_outputs"] = str(tensor_path)
    target = directory / (identity + ".json")
    with target.open("x") as stream:
        json.dump(packet, stream, indent=2, allow_nan=False)
    cfg.TEST_RESULTS.setdefault(request.node.nodeid, {})["bf16_pr911"] = packet
    print(
        f"BF16_ACCEPTANCE {request.node.nodeid}: criterion={acceptance} "
        f"accepted={packet['acceptance_passed']} "
        f"independent={packet['candidate_independent_passed']} "
        f"native_compat={packet['native_equivalence_passed'] and packet['native_effective_head_passed']} "
        f"evidence={target}",
        flush=True,
    )
    assert packet["graph_eager_passed"], "Graph replay differs from eager"
    if acceptance == "pr911":
        assert packet["candidate_independent_passed"], (
            "Independent upstream BF16-reference criterion failed; "
            "native parity does not waive this gate. See diagnostic JSON."
        )
    else:
        assert (
            packet["native_equivalence_passed"]
            and packet["native_effective_head_passed"]
        ), (
            "Native equivalence failed for complete or effective-head outputs. "
            "See diagnostic JSON."
        )


@pytest.mark.parametrize("config", CAPTURED, ids=lambda c: c["id"])
@pytest.mark.parametrize("active_heads", [4, 64], ids=["active4", "active64"])
def test_pr911_captured_shapes(
    request, evidence_directory, gpu_modules, monkeypatch, config, active_heads
):
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", "1")
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_PIPE", "0")
    _check_case(
        request,
        evidence_directory,
        gpu_modules,
        _benchmark_inputs(config),
        case_metadata={"population": "captured_geometry", **config},
        active_heads=active_heads,
    )


@pytest.mark.parametrize("path", ["asm", "legacy", "pipe"])
@pytest.mark.parametrize("active_heads", [4, 64], ids=["active4", "active64"])
def test_pr911_historical_h64(
    request, evidence_directory, gpu_modules, monkeypatch, path, active_heads
):
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", "1")
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_PIPE", str(int(path == "pipe")))
    _check_case(
        request,
        evidence_directory,
        gpu_modules,
        base.make_cpu_inputs(8, pages=3296, mode="short", seed=20261117),
        case_metadata={"population": "historical_regression", "amplitude": 1.0},
        active_heads=active_heads,
        change_inputs=True,
        unaligned=path == "legacy",
        ring="pipe" if path == "pipe" else "asm",
        known=True,
    )


EDGES = [
    ("empty", "none", 0.0625, False, False),
    ("short", "none", 0.0625, False, False),
    ("leading_empty_tiles", "none", 0.0625, False, False),
    ("holes", "none", 0.0625, False, False),
    ("duplicates", "none", 0.0625, False, False),
    ("cross_page", "none", 0.0625, False, False),
    ("full", "finite", 0.0625, False, False),
    ("full", "positive_inf", 0.0625, False, False),
    ("full", "negative_inf", 0.0625, False, False),
    ("full", "none", 0.0, False, False),
    ("full", "none", -0.0625, False, False),
    ("full", "none", 0.0625, True, False),
    ("full", "none", 0.0625, False, True),
]


@pytest.mark.parametrize("mode,sink,scale,padded,offset_out", EDGES)
def test_pr911_supported_edges(
    request,
    evidence_directory,
    gpu_modules,
    monkeypatch,
    mode,
    sink,
    scale,
    padded,
    offset_out,
):
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", "1")
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_PIPE", "0")
    batch = 40 if offset_out else 8
    cpu = base.make_cpu_inputs(
        batch, pages=64, mode=mode, sink=sink, amplitude=0.1, padded_pages=padded
    )
    _check_case(
        request,
        evidence_directory,
        gpu_modules,
        cpu,
        case_metadata={
            "population": "supported_boundary",
            "mode": mode,
            "sink": sink,
            "scale": scale,
            "padded_pages": padded,
            "amplitude": 0.1,
        },
        scale=scale,
        unaligned_out=offset_out,
    )
