# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 single-rank sparse decode; launch with tools/run_glm_flashmla_benchmark.py."""

import hashlib
import importlib
import json
import statistics
from collections import Counter
from pathlib import Path

import pytest
import torch

from .base import Benchmark
from .conftest import update_result
from .flashmla_glm_inputs import fp32_reference, load_cases, make_inputs

CRITERIA = {
    "out": {"atol": 1e-3, "rtol": 2.01 / 128, "cos_diff": 5e-6},
    "lse": {"atol": 1e-6, "rtol": 8.01 / 65536, "cos_diff": 1e-7},
}


def compare_pair(actual, expected):
    """Native agreement and FP32 diagnostics use the same, explicitly stored criteria."""
    result = {}
    for name, got, want in zip(("out", "lse"), actual, expected):
        got, want = got.detach().cpu().float(), want.detach().cpu().float()
        if got.shape != want.shape:
            raise ValueError(f"{name}: mismatched shapes {got.shape}, {want.shape}")
        masks_ok = all(
            torch.equal(fn(got), fn(want))
            for fn in (torch.isnan, torch.isposinf, torch.isneginf)
        )
        finite = torch.isfinite(got) & torch.isfinite(want)
        a, b = got[finite], want[finite]
        absolute = (a - b).abs()
        relative = absolute / (b.abs() + 1e-6)
        criteria = CRITERIA[name]
        bad = (absolute >= criteria["atol"]) & (relative >= criteria["rtol"])
        # Upstream FlashMLA uses 1 - 2<a,b>/(||a||^2+||b||^2), NOT
        # normalized cosine similarity: the latter misses magnitude errors.
        ad, bd = a.double(), b.double()
        reference_square_sum = float((bd * bd).sum())
        if reference_square_sum < 1e-12:
            cosine_diff = 0.0
        else:
            cosine_diff = 1 - 2 * float((ad * bd).sum()) / (
                reference_square_sum + float((ad * ad).sum())
            )
        result[name] = {
            "passed": masks_ok
            and not bool(bad.any())
            and abs(cosine_diff) <= criteria["cos_diff"],
            "nonfinite_masks_match": masks_ok,
            "bad_finite_elements": int(bad.sum()),
            "max_abs": float(absolute.max()) if a.numel() else 0.0,
            "max_rel": float(relative.max()) if a.numel() else 0.0,
            "cosine_diff": cosine_diff,
        }
    result["passed"] = all(result[k]["passed"] for k in ("out", "lse"))
    return result


class Invocation:
    """Both implementations get their own metadata and identical lifecycle."""

    def __init__(
        self, module, inputs, case, kv_format, schedule, metadata_factory=None
    ):
        self.module, self.inputs, self.case = module, inputs, case
        self.kv_format, self.schedule = kv_format, schedule
        self.metadata_factory = metadata_factory or module.get_mla_metadata
        self.meta = self.metadata_factory()[0] if schedule == "reuse" else None

    def __call__(self):
        metadata = self.meta if self.meta is not None else self.metadata_factory()[0]
        return self.module.flash_mla_with_kvcache(
            self.inputs["q"],
            self.inputs["kv"],
            None,
            None,
            512,
            metadata,
            softmax_scale=self.case["softmax_scale"],
            causal=False,
            is_fp8_kvcache=self.kv_format == "fp8",
            indices=self.inputs["indices"],
            attn_sink=None,
        )


class KernelCounter:
    def __init__(self, name, target, counts):
        self.name, self.target, self.counts = name, target, counts

    def __getitem__(self, grid):
        launch = self.target[grid]

        def counted(*args, **kwargs):
            self.counts[self.name] += 1
            return launch(*args, **kwargs)

        return counted


def describe_schedule_strategy(vendor, case, schedule):
    """Record metadata lifetime separately from candidate scheduling work."""
    if schedule not in {"fresh", "reuse"}:
        raise ValueError("Unknown metadata lifecycle")
    result = {
        "metadata_lifecycle": schedule,
        "native": "runtime_schedule",
        "candidate": None,
        "candidate_static_predicate": None,
        "candidate_schedule_launches_expected_preflight": None,
    }
    if vendor is None:
        return result
    predicate = getattr(vendor, "uses_static_b8_schedule", None)
    if predicate is not None and not callable(predicate):
        raise RuntimeError("Static schedule predicate is not callable")
    is_static = predicate(case["batch"], case["topk"]) if predicate else False
    if type(is_static) is not bool:
        raise RuntimeError("Static schedule predicate must return bool")
    if is_static:
        block_n = getattr(vendor.BLOCK_N, "value", vendor.BLOCK_N)
        if (
            case["batch"],
            case["topk"],
            vendor.PARTS,
            block_n,
            vendor.SCHEDULE_OVERHEAD,
        ) != (8, 2048, 20, 64, 1):
            raise RuntimeError(
                "Static schedule is outside the audited B8 configuration"
            )
    result.update(
        candidate="static_b8_constexpr" if is_static else "runtime_schedule",
        candidate_static_predicate="uses_static_b8_schedule" if predicate else None,
        candidate_schedule_launches_expected_preflight=(
            0 if is_static else (2 if schedule == "fresh" else 1)
        ),
    )
    pipeline_predicate = getattr(vendor, "uses_pr1049_pipeline", None)
    pipeline_loader = getattr(vendor, "_load_pr1049_pipeline", None)
    if pipeline_predicate is not None or pipeline_loader is not None:
        if not callable(pipeline_predicate) or not callable(pipeline_loader):
            raise RuntimeError("Incomplete PR1049 dispatch policy")
        # The public API allocates out. Resolve this layout-dependent policy
        # against both actual output buffers in the untimed preflight.
        result["candidate_route_policy"] = "actual_input_and_output_layout"
        result["candidate_pipeline_predicate"] = "uses_pr1049_pipeline"
    return result


def validate_candidate_counts(counts, strategy):
    """Validate two untimed public calls using the kernels' actual names."""
    if strategy["candidate"] == "pr1049_host_plan":
        expected = {
            "_schedule": 0,
            "_attention": 0,
            "_combine": 0,
            "pr1049_safe_pipeline._mla_kernel": 0,
            "pr1049_safe_pipeline._mla_kernel_pipe": 0,
            "pr1049_safe_pipeline._triton_fwd_kernel": 0,
            "pr1049_safe_pipeline._combine_kernel": (
                2 if strategy["candidate_host_plan_result"][0] > 1 else 0
            ),
            # Host function invocations, including cache hits; not GPU launches.
            "pr1049_safe_pipeline._plan": 2,
        }
        expected[strategy["candidate_attention_kernel"]] = 2
    else:
        expected = {
            "_attention": 2,
            "_schedule": strategy["candidate_schedule_launches_expected_preflight"],
        }
        if strategy["candidate"] == "static_b8_constexpr":
            expected["_combine"] = 2
        if strategy.get("candidate_pipeline_predicate"):
            expected.update(
                {
                    "pr1049_safe_pipeline." + name: 0
                    for name in (
                        "_mla_kernel",
                        "_mla_kernel_pipe",
                        "_combine_kernel",
                        "_triton_fwd_kernel",
                        "_plan",
                    )
                }
            )
    for name, expected_count in expected.items():
        actual = counts.get(name, 0)
        if type(actual) is not int or actual != expected_count:
            raise RuntimeError(
                f"Unexpected candidate path or schedule lifecycle: {dict(counts)}; "
                f"strategy={strategy}"
            )


def candidate_preflight(
    module,
    vendor,
    inputs,
    case,
    kv_format,
    schedule,
    strategy=None,
    *,
    dispatch,
    metadata_factory,
):
    if kv_format != "bf16":
        raise ValueError("This development candidate requires BF16 KV")
    if not dispatch._usable() or not vendor.can_use_v32_bf16_thead(
        inputs["q"], inputs["kv"], inputs["indices"], None, None
    ):
        raise RuntimeError(
            "PPU V32 fast path rejected the case; benchmark must not fall back"
        )
    if (
        module.flash_mla_with_kvcache is not dispatch.flash_mla_with_kvcache
        or dispatch.can_use_v32_bf16_thead is not vendor.can_use_v32_bf16_thead
        or dispatch.sparse_decode_v32_bf16_thead
        is not vendor.sparse_decode_v32_bf16_thead
    ):
        raise RuntimeError(
            "Registered public dispatch is not bound to the expected PPU BF16 override"
        )
    actual_strategy = describe_schedule_strategy(vendor, case, schedule)
    if strategy is not None and strategy != actual_strategy:
        raise RuntimeError("Candidate scheduling strategy changed before preflight")
    counts = Counter()
    originals = [
        (vendor, name, name, getattr(vendor, name))
        for name in ("_schedule", "_attention", "_combine")
    ]
    pipeline = None
    plan_calls = []
    if actual_strategy.get("candidate_pipeline_predicate"):
        pipeline = vendor._load_pr1049_pipeline()
        pipeline_source = file_ref(pipeline.__file__)
        expected_pipeline_path = str(
            Path(vendor.__file__).resolve().with_name(vendor._PR1049_PIPELINE_FILE)
        )
        if (
            pipeline_source["path"] != expected_pipeline_path
            or pipeline_source["sha256"] != vendor._PR1049_PIPELINE_SHA256
        ):
            raise RuntimeError("Imported PR1049 helper differs from pinned sibling")
        actual_strategy["candidate_pipeline_source"] = pipeline_source
        ring = pipeline._flash_mla_sparse_ring()
        if ring not in {"asm", "pipe"}:
            raise RuntimeError("Unknown PR1049 ring")
        for name in (
            "_mla_kernel",
            "_mla_kernel_pipe",
            "_combine_kernel",
            "_triton_fwd_kernel",
        ):
            originals.append(
                (
                    pipeline,
                    name,
                    "pr1049_safe_pipeline." + name,
                    getattr(pipeline, name),
                )
            )
        original_plan = pipeline._plan

        def counted_plan(*args, **kwargs):
            counts["pr1049_safe_pipeline._plan"] += 1
            plan = original_plan(*args, **kwargs)
            plan_calls.append((args, kwargs, plan))
            return plan

    try:
        for owner, name, label, kernel in originals:
            setattr(owner, name, KernelCounter(label, kernel, counts))
        if pipeline is not None:
            pipeline._plan = counted_plan
        call = Invocation(module, inputs, case, kv_format, schedule, metadata_factory)
        first_answer = call()
        answer = call()
        torch.cuda.synchronize()
    finally:
        for owner, name, label, kernel in originals:
            setattr(owner, name, kernel)
        if pipeline is not None:
            pipeline._plan = original_plan
    if pipeline is not None:
        if pipeline._flash_mla_sparse_ring() != ring:
            raise RuntimeError("PR1049 ring changed during preflight")
        eligibility = [
            vendor.uses_pr1049_pipeline(inputs["q"], inputs["kv"], result[0])
            for result in (first_answer, answer)
        ]
        if any(type(value) is not bool for value in eligibility):
            raise RuntimeError("PR1049 dispatch predicate must return bool")
        if eligibility[0] != eligibility[1]:
            raise RuntimeError("PR1049 dispatch changed between public calls")
        if eligibility[0]:
            # _plan is a cached pure host function. Count the two public-call
            # invocations, never claim these are GPU schedule launches.
            if len(plan_calls) != 2:
                raise RuntimeError("Expected exactly two PR1049 host plan calls")
            device_index = inputs["q"].device.index
            if device_index is None:
                device_index = pipeline.torch_device_fn.current_device()
            n_sm = pipeline._mma_sm_count(device_index)
            expected_args = (case["batch"], 64, 576, case["topk"], n_sm)
            plans = []
            for args, kwargs, plan in plan_calls:
                if args != expected_args or kwargs:
                    raise RuntimeError("PR1049 host plan received unexpected inputs")
                if (
                    not isinstance(plan, tuple)
                    or len(plan) != 3
                    or any(type(value) is not int or value <= 0 for value in plan)
                    or plan[2] not in (16, 32, 64)
                ):
                    raise RuntimeError("Invalid PR1049 host plan result")
                plans.append(plan)
            if plans[0] != plans[1]:
                raise RuntimeError("PR1049 host plan changed between public calls")
            actual_strategy.update(
                legacy_candidate=actual_strategy["candidate"],
                candidate="pr1049_host_plan",
                candidate_static_predicate=None,
                candidate_schedule_launches_expected_preflight=0,
                candidate_attention_kernel=(
                    "pr1049_safe_pipeline._mla_kernel_pipe"
                    if ring == "pipe"
                    else "pr1049_safe_pipeline._mla_kernel"
                ),
                candidate_pipeline_ring=ring,
                candidate_host_plan_calls_expected_preflight=2,
                candidate_host_plan_result=list(plans[0]),
                candidate_host_plan_note=(
                    "Host _plan calls including lru_cache hits; not GPU kernels"
                ),
            )
        counts["pr1049_safe_pipeline._plan"] += 0
    validate_candidate_counts(counts, actual_strategy)
    if strategy is not None:
        strategy.clear()
        strategy.update(actual_strategy)
    labels = [label for _, _, label, _ in originals]
    if pipeline is not None:
        labels.append("pr1049_safe_pipeline._plan")
    return answer, {name: counts[name] for name in labels}


def output_contract(answer, case):
    out, lse = answer
    if (
        tuple(out.shape) != (case["batch"], 1, 64, 512)
        or out.dtype != torch.bfloat16
        or tuple(lse.shape) != (case["batch"], 64, 1)
        or lse.dtype != torch.float32
    ):
        raise RuntimeError("Wrong output shape or dtype")


def graph_check(modules, inputs, case, kv_format, schedule, seed, metadata_factories):
    """Replay with changed Q/KV/indices, separately from benchmark buffers and time."""
    static = {key: inputs[key].clone() for key in ("q", "kv", "indices")}
    calls = {
        name: Invocation(
            mod, static, case, kv_format, schedule, metadata_factories[name]
        )
        for name, mod in modules.items()
    }
    graphs, outputs = {}, {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for fn in calls.values():
            fn()
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    for name, fn in calls.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[name] = fn()
        graphs[name] = graph
    changed = make_inputs(case, kv_format, device="cuda", seed=seed + 10001)
    changed_flags = {key: not torch.equal(static[key], changed[key]) for key in static}
    if not changed_flags["q"] or not changed_flags["kv"]:
        raise RuntimeError("Graph validation did not change Q and KV")
    for key in static:
        static[key].copy_(changed[key])
    # A fresh eager native call on changed inputs is an independent replay reference.
    expected = Invocation(modules["native"], changed, case, kv_format, "fresh")()
    torch.cuda.synchronize()
    checks = {}
    for name in modules:
        for tensor in outputs[name]:
            tensor.fill_(float("nan"))
        graphs[name].replay()
        torch.cuda.synchronize()
        checks[name] = compare_pair(outputs[name], expected)
    return {
        "passed": all(x["passed"] for x in checks.values()),
        "q_kv_indices_changed": all(changed_flags.values()),
        "changed_tensors": changed_flags,
        "indices_note": (
            "changed"
            if changed_flags["indices"]
            else "unchanged under these seeds/valid_counts; not claimed as changed"
        ),
        "outputs_poisoned": True,
        "schedule_mode": schedule,
        "checks_vs_changed_native_eager": checks,
    }


def file_ref(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def summarize(values):
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "stdev_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min_ms": min(values),
        "max_ms": max(values),
        "rounds_ms": values,
    }


@pytest.mark.flash_mla_with_kvcache
def test_glm_flash_mla_with_kvcache(request):
    spec_path = request.config.getoption("--glm-spec", default=None)
    if not spec_path:
        pytest.skip(
            "Use tools/run_glm_flashmla_benchmark.py to supply an explicit GLM experiment"
        )
    spec = json.loads(Path(spec_path).read_text())
    cases = load_cases(spec["cases_file"])
    native = importlib.import_module("flash_mla.flash_mla_interface")
    modules = {"native": native}
    metadata_factories = {"native": native.get_mla_metadata}
    vendor = dispatch = metadata_module = None
    if spec["implementation"] == "compare":
        if (
            spec["kv_format"] != "bf16"
            or spec.get("candidate_kind") != "ppu_v32_bf16_pr_derived"
        ):
            raise ValueError(
                "This checkout only compares the explicit PR-derived BF16 candidate"
            )
        candidate = importlib.import_module("flaggems_vllm")
        metadata_module = importlib.import_module(
            "flaggems_vllm.ops.flash_mla_with_kvcache"
        )
        dispatch = importlib.import_module(
            "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache"
        )
        vendor = importlib.import_module(
            "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_v32_bf16"
        )
        expected_root = Path(__file__).resolve().parents[1] / "src"
        if (
            Path(candidate.__file__).resolve()
            != expected_root / "flaggems_vllm/__init__.py"
            or Path(metadata_module.__file__).resolve()
            != expected_root / "flaggems_vllm/ops/flash_mla_with_kvcache.py"
            or Path(dispatch.__file__).resolve()
            != expected_root
            / "flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache.py"
            or Path(vendor.__file__).resolve()
            != expected_root
            / "flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache_v32_bf16.py"
        ):
            raise RuntimeError(
                "Candidate was imported from another checkout or implementation"
            )
        if candidate.flash_mla_with_kvcache is not dispatch.flash_mla_with_kvcache:
            raise RuntimeError(
                "The public FlashMLA export is not the registered PPU override"
            )
        modules["candidate"] = candidate
        metadata_factories["candidate"] = metadata_module.get_mla_metadata
    snapshot_ref = spec.get("source_snapshot", {})
    snapshot_path = Path(snapshot_ref["path"])
    if file_ref(snapshot_path)["sha256"] != snapshot_ref["sha256"]:
        raise RuntimeError("Frozen source snapshot hash mismatch")
    snapshot = json.loads(snapshot_path.read_text())
    imported_sources = [
        native.__file__,
        importlib.import_module("flash_mla_cuda").__file__,
        Path(__file__).with_name("base.py"),
    ]
    if vendor:
        imported_sources.extend(
            [
                modules["candidate"].__file__,
                metadata_module.__file__,
                dispatch.__file__,
                vendor.__file__,
            ]
        )
    for source in imported_sources:
        reference = file_ref(source)
        frozen = snapshot["files"].get(reference["path"])
        if not frozen or reference["sha256"] != frozen["sha256"]:
            raise RuntimeError(
                "Imported implementation differs from frozen source: " + str(source)
            )
    for key, source in (
        ("native", native.__file__),
        ("native_extension", importlib.import_module("flash_mla_cuda").__file__),
    ):
        if file_ref(source)["sha256"] != spec["native_fingerprints"][key]["sha256"]:
            raise RuntimeError("Native baseline changed since the run snapshot")
    timer = Benchmark("glm_flash_mla_with_kvcache", lambda: None, [torch.bfloat16])
    report = {
        "status": "running",
        "scope": spec,
        "criteria": CRITERIA,
        "timing_implementation": file_ref(Path(__file__).with_name("base.py")),
        "timing_unit": "ms",
        "native": file_ref(native.__file__),
        "native_extension": file_ref(
            importlib.import_module("flash_mla_cuda").__file__
        ),
        "candidate": file_ref(modules["candidate"].__file__) if vendor else None,
        "candidate_dispatch": file_ref(dispatch.__file__) if vendor else None,
        "candidate_metadata": file_ref(metadata_module.__file__) if vendor else None,
        "candidate_public_symbol": (
            "flaggems_vllm.flash_mla_with_kvcache" if vendor else None
        ),
        "candidate_kernel": file_ref(vendor.__file__) if vendor else None,
        "candidate_configuration": (
            {
                name: getattr(getattr(vendor, name), "value", getattr(vendor, name))
                for name in ("PARTS", "BLOCK_N", "SCHEDULE_OVERHEAD", "COMBINE_WARPS")
                if hasattr(vendor, name)
            }
            if vendor
            else None
        ),
        "measurement_scope": "complete public operator; input preparation and validation excluded",
        "schedule_note": (
            "fresh/reuse describes metadata object lifetime for both arms; native retains runtime scheduling. "
            "Aligned B8 and B>=12 use the BF16 pipeline host plan; other layouts retain Gems scheduling. "
            "See each case's observed schedule_strategy."
        ),
        "warmup_note": "Explicit warmup_calls precede measurement. Framework --warmup is unused in cudagraph mode.",
        "cases": [],
        "errors": [],
    }
    result_path = Path(spec["result_file"])
    try:
        for index, case in enumerate(cases):
            print(
                f"GLM_CASE {case['id']} {spec['kv_format']} {spec['schedule']}",
                flush=True,
            )
            inputs = make_inputs(
                case, spec["kv_format"], device="cuda", seed=spec["seed"] + index
            )
            row = {
                "case": case,
                "inputs": inputs["metadata"],
                "status": "validating",
                "schedule_strategy": describe_schedule_strategy(
                    vendor, case, spec["schedule"]
                ),
            }
            report["cases"].append(row)
            calls = {
                name: Invocation(
                    mod,
                    inputs,
                    case,
                    spec["kv_format"],
                    spec["schedule"],
                    metadata_factories[name],
                )
                for name, mod in modules.items()
            }
            answers = {"native": calls["native"]()}
            if vendor:
                answers["candidate"], row["candidate_path_counts_before_timing"] = (
                    candidate_preflight(
                        modules["candidate"],
                        vendor,
                        inputs,
                        case,
                        spec["kv_format"],
                        spec["schedule"],
                        strategy=row["schedule_strategy"],
                        dispatch=dispatch,
                        metadata_factory=metadata_factories["candidate"],
                    )
                )
            torch.cuda.synchronize()
            for answer in answers.values():
                output_contract(answer, case)
            expected = fp32_reference(inputs, scale=case["softmax_scale"])
            row["fp32_reference"] = {
                name: compare_pair(answer, expected) for name, answer in answers.items()
            }
            row["native_equivalence"] = (
                compare_pair(answers["candidate"], answers["native"])
                if vendor
                else None
            )
            if vendor and not row["native_equivalence"]["passed"]:
                raise RuntimeError(
                    f"Candidate disagrees with native in {case['id']}; timing refused"
                )
            row["graph_validation"] = graph_check(
                modules,
                inputs,
                case,
                spec["kv_format"],
                spec["schedule"],
                spec["seed"] + index,
                metadata_factories,
            )
            if not row["graph_validation"]["passed"]:
                raise RuntimeError(
                    f"Changed-input graph replay failed for {case['id']}"
                )
            if spec["require_fp32"] and not all(
                x["passed"] for x in row["fp32_reference"].values()
            ):
                raise RuntimeError(
                    f"Strict FP32 reference check failed for {case['id']}"
                )
            for fn in calls.values():
                for _ in range(spec["warmup_calls"]):
                    fn()
            torch.cuda.synchronize()
            timings = {name: [] for name in modules}
            row["round_measurements_ms"] = timings
            row["round_order"] = []
            for round_index in range(spec["rounds"]):
                order = (
                    list(modules) if round_index % 2 == 0 else list(reversed(modules))
                )
                row["round_order"].append(order)
                for name in order:
                    value = float(timer.get_latency(calls[name]))
                    if not (0 < value < float("inf")):
                        raise RuntimeError("Nonfinite or nonpositive timing")
                    timings[name].append(value)
                    print(
                        f"GLM_TIMING {case['id']} round={round_index + 1} {name}={value * 1000:.3f} us",
                        flush=True,
                    )
            row["timings"] = {
                name: summarize(values) for name, values in timings.items()
            }
            row["speedup"] = (
                (
                    row["timings"]["native"]["median_ms"]
                    / row["timings"]["candidate"]["median_ms"]
                )
                if vendor
                else None
            )
            row["latency_reduction_percent"] = (
                (100 * (1 - 1 / row["speedup"])) if vendor else None
            )
            row["status"] = "measured"
            del calls, answers, inputs, expected
            torch.cuda.synchronize()
        report["status"] = "measured"
    except BaseException as error:
        report["status"] = "failed"
        report["errors"].append(repr(error))
        raise
    finally:
        report["strict_fp32_all_passed"] = bool(report["cases"]) and all(
            row.get("fp32_reference")
            and all(v["passed"] for v in row["fp32_reference"].values())
            for row in report["cases"]
        )
        with result_path.open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        update_result("glm_flash_mla_with_kvcache", report)
