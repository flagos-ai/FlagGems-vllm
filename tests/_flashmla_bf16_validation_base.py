# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PPU BF16 sparse decode: native equivalence gates and separate FP32 diagnostics.

Use the repository's --record json/--output options with a new output path.
Detailed immutable JSON and failing tensors are saved beside that report.
Set FLAGGEMS_BF16_REQUIRE_FP32=1 to additionally gate on strict FP32 diagnostics;
otherwise a passing pytest case only means the documented native-equivalence
gate passed. It never changes an unsuccessful FP32 diagnostic to success.
"""

import ast
import hashlib
import importlib
import inspect
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.flash_mla_with_kvcache import get_mla_metadata

from . import conftest as cfg
from .flashmla_bf16_test_utils import (
    BUCKETS,
    CRITERIA,
    compare_pair,
    fp32_reference,
    input_evidence,
    make_cpu_inputs,
    to_device,
)

API_NAME = "flaggems_vllm"
GENERIC_API_NAME = "flaggems_vllm.ops.flash_mla_with_kvcache"
REGISTERED_API_NAME = "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache"
VENDOR_NAME = "flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_v32_bf16"
pytestmark = pytest.mark.flash_mla_with_kvcache


def registered_public_api():
    """Use the same registered entry point and metadata factory as vLLM."""
    public = importlib.import_module(API_NAME)
    generic = importlib.import_module(GENERIC_API_NAME)
    registered = importlib.import_module(REGISTERED_API_NAME)
    assert public is flaggems_vllm
    assert public.flash_mla_with_kvcache is registered.flash_mla_with_kvcache
    assert get_mla_metadata is generic.get_mla_metadata
    assert public.flash_mla_with_kvcache is not generic.flash_mla_with_kvcache
    return public


def metadata_for(module):
    if module is flaggems_vllm:
        return get_mla_metadata()
    return module.get_mla_metadata()


@pytest.fixture(scope="module")
def gpu_modules():
    if flaggems_vllm.vendor_name != "thead" or not torch.cuda.is_available():
        pytest.skip("Requires a T-Head PPU and the native FlashMLA wheel")
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    public = registered_public_api()
    vendor = importlib.import_module(VENDOR_NAME)
    torch.set_num_threads(4)
    return SimpleNamespace(native=native, public=public, vendor=vendor)


@pytest.fixture(scope="module")
def evidence_directory(request, tmp_path_factory):
    requested = request.config.getoption("--output", default=None)
    if requested:
        output = Path(requested).resolve()
        directory = output.with_name(output.stem + ".bf16-details")
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = tmp_path_factory.mktemp("flashmla-bf16-details")
    return directory


def invoke(
    module, inputs, metadata=None, out=None, head_dim_v=512, num_splits=None, **kwargs
):
    if metadata is None:
        metadata = metadata_for(module)[0]
    values = dict(
        softmax_scale=0.0625,
        causal=False,
        is_fp8_kvcache=False,
        indices=inputs["indices"],
        attn_sink=inputs["sink"],
        out=out,
    )
    values.update(kwargs)
    return module.flash_mla_with_kvcache(
        inputs["q"],
        inputs["kv"],
        None,
        None,
        head_dim_v,
        metadata,
        num_splits=num_splits,
        **values,
    )


class KernelCounter:
    def __init__(self, name, target, counts):
        self.name, self.target, self.counts = name, target, counts

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __getitem__(self, grid):
        launch = self.target[grid]

        def counted(*args, **kwargs):
            result = launch(*args, **kwargs)
            self.counts[self.name] += 1
            return result

        return counted


def observe_kernels(vendor, counts):
    stack = ExitStack()
    for name in ("_schedule", "_attention", "_combine"):
        stack.enter_context(
            patch.object(
                vendor, name, KernelCounter(name, getattr(vendor, name), counts)
            )
        )
    return stack


def output_contract(answer, inputs, out=None):
    result, lse = answer
    batch = inputs["q"].shape[0]
    assert result.shape == (batch, 1, 64, 512)
    assert lse.shape == (batch, 64, 1)
    assert result.dtype == torch.bfloat16 and lse.dtype == torch.float32
    assert result.device == lse.device == inputs["q"].device
    assert result.is_contiguous() and lse.is_contiguous()
    if out is not None:
        assert result.data_ptr() == out.data_ptr()


def persist(request, directory, packet, failures=None):
    identity = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:16]
    packet.update(nodeid=request.node.nodeid, criteria=CRITERIA)
    if failures:
        target = directory / (identity + ".failed-tensors.pt")
        with target.open("xb") as stream:
            torch.save(failures, stream)
        packet["failed_tensors"] = str(target)
    target = directory / (identity + ".json")
    with target.open("x") as stream:
        json.dump(packet, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    cfg.TEST_RESULTS.setdefault(request.node.nodeid, {})["bf16_precision"] = packet
    print(
        f"BF16_DIAGNOSTIC {request.node.nodeid}: "
        f"native={packet.get('native_equivalence_passed')} "
        f"strict_fp32={packet.get('strict_fp32_reference_passed')} "
        f"evidence={target}",
        flush=True,
    )


def cpu_answer(answer):
    return tuple(tensor.detach().cpu() for tensor in answer)


def require_diagnostics(packet):
    assert packet[
        "native_equivalence_passed"
    ], "Candidate differs from native; see diagnostic JSON"
    if os.environ.get("FLAGGEMS_BF16_REQUIRE_FP32") == "1":
        assert packet[
            "strict_fp32_reference_passed"
        ], "Strict FP32 reference failed; see diagnostic JSON"


def run_native_case(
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
):
    cpu = make_cpu_inputs(
        batch, mode=mode, pages=pages, seed=seed, sink=sink, padded_pages=padded_pages
    )
    expected = fp32_reference(cpu)
    inputs = to_device(cpu)
    shape = (batch, 1, 64, 512)
    out_a = (
        torch.full(shape, float("nan"), dtype=torch.bfloat16, device="cuda")
        if out_argument
        else None
    )
    out_b = (
        torch.full(shape, float("nan"), dtype=torch.bfloat16, device="cuda")
        if out_argument
        else None
    )
    counts = Counter()
    a = invoke(modules.native, inputs, out=out_a)
    meta = get_mla_metadata()[0]
    with observe_kernels(modules.vendor, counts):
        b = invoke(modules.public, inputs, metadata=meta, out=out_b)
        torch.cuda.synchronize()
        output_contract(b, inputs, out_b)
        first_candidate = cpu_answer(b)
        schedule_first = counts["_schedule"]
        reused = invoke(modules.public, inputs, metadata=meta, out=out_b)
        torch.cuda.synchronize()
    output_contract(a, inputs, out_a)
    output_contract(b, inputs, out_b)
    expected_schedule_calls = 0 if batch == 8 else 1
    assert schedule_first == counts["_schedule"] == expected_schedule_calls
    assert counts["_attention"] == 2
    assert counts["_combine"] == (0 if batch % modules.vendor.PARTS == 0 else 2)
    pair = compare_pair(first_candidate, a)
    reused_pair = compare_pair(reused, a)
    oracle = {
        "native": compare_pair(a, expected),
        "candidate": compare_pair(first_candidate, expected),
    }
    packet = {
        "scope": "native BF16 equivalence; separate strict FP32 diagnostics",
        "configuration": {
            "batch": batch,
            "mode": mode,
            "pages": pages,
            "sink": sink,
            "out_argument": out_argument,
            "padded_pages": padded_pages,
            "seed": seed,
            "softmax_scale": 0.0625,
        },
        "inputs": input_evidence(cpu),
        "candidate_kernel_counts": dict(counts),
        "candidate_schedule_strategy": (
            "static_b8" if batch == 8 else "cached_gpu_table"
        ),
        "candidate_schedule_reused": expected_schedule_calls == 1,
        "candidate_metadata_reused": True,
        "native_equivalence": pair,
        "metadata_reuse_equivalence": reused_pair,
        "fp32_reference": oracle,
        "native_equivalence_passed": pair["passed"] and reused_pair["passed"],
        "strict_fp32_reference_passed": all(row["passed"] for row in oracle.values()),
    }
    failures = None
    if (
        not packet["native_equivalence_passed"]
        or not packet["strict_fp32_reference_passed"]
    ):
        failures = {
            "inputs": cpu,
            "native": cpu_answer(a),
            "candidate": first_candidate,
            "candidate_reused": cpu_answer(reused),
            "fp32_reference": expected,
        }
    persist(request, directory, packet, failures)
    require_diagnostics(packet)


@pytest.mark.parametrize("batch", (*BUCKETS, 20, 60, 72, 88, 96, 104, 112, 128))
def test_bf16_ppu_batch_native_equivalence(
    request, evidence_directory, gpu_modules, batch
):
    run_native_case(request, evidence_directory, gpu_modules, batch=batch)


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
def test_bf16_ppu_sparse_edges(request, evidence_directory, gpu_modules, mode, batch):
    run_native_case(request, evidence_directory, gpu_modules, batch=batch, mode=mode)


@pytest.mark.parametrize("sink", ("finite", "positive_inf", "negative_inf"))
@pytest.mark.parametrize(
    "batch", (2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 60, 64, 72, 128)
)
def test_bf16_ppu_sink(request, evidence_directory, gpu_modules, sink, batch):
    run_native_case(request, evidence_directory, gpu_modules, batch=batch, sink=sink)


def test_bf16_ppu_full_pool(request, evidence_directory, gpu_modules):
    run_native_case(request, evidence_directory, gpu_modules, batch=8, pages=3296)


def test_bf16_ppu_out_buffer(request, evidence_directory, gpu_modules):
    run_native_case(
        request, evidence_directory, gpu_modules, batch=8, out_argument=True
    )


@pytest.mark.parametrize("batch", (2, 4, 12, 16, 24, 40, 48, 64, 72, 128))
def test_bf16_ppu_padded_page_stride(request, evidence_directory, gpu_modules, batch):
    run_native_case(
        request, evidence_directory, gpu_modules, batch=batch, padded_pages=True
    )


@pytest.mark.parametrize("batch", (1, 2, 4, 8, 12, 16, 24, 40, 48, 56, 64, 72, 128))
@pytest.mark.parametrize("schedule", ("fresh", "reuse"))
def test_bf16_ppu_changed_input_graph(
    request, evidence_directory, gpu_modules, batch, schedule
):
    modules = {"native": gpu_modules.native, "candidate": gpu_modules.public}
    original = make_cpu_inputs(batch, seed=20261106)
    static = to_device(original)
    metadata = {name: metadata_for(module)[0] for name, module in modules.items()}

    def call(name):
        meta = metadata[name] if schedule == "reuse" else None
        return invoke(modules[name], static, metadata=meta)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name in modules:
            call(name)
            call(name)
    torch.cuda.current_stream().wait_stream(stream)
    graphs, outputs = {}, {}
    counts = Counter()
    with observe_kernels(gpu_modules.vendor, counts):
        for name in modules:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs[name] = call(name)
            graphs[name] = graph
    assert counts["_attention"] == 1
    assert counts["_schedule"] == int(schedule == "fresh" and batch != 8)
    rows, failure_payloads = [], []
    for replay in range(2):
        changed = make_cpu_inputs(batch, seed=20262107 + replay)
        flags = {
            key: not torch.equal(original[key], changed[key])
            for key in ("q", "kv", "indices")
        }
        assert all(flags.values()), "Graph test inputs must actually change"
        for key in ("q", "kv", "indices"):
            static[key].copy_(changed[key])
        expected = fp32_reference(changed)
        eager_native = invoke(gpu_modules.native, static)
        torch.cuda.synchronize()
        for name in modules:
            for value in outputs[name]:
                value.fill_(float("nan"))
            graphs[name].replay()
        torch.cuda.synchronize()
        pairs = {
            name: compare_pair(answer, eager_native) for name, answer in outputs.items()
        }
        strict = {
            name: compare_pair(answer, expected) for name, answer in outputs.items()
        }
        row = {
            "replay": replay,
            "input_changes": flags,
            "inputs": input_evidence(changed),
            "output_and_lse_poisoned": True,
            "checks_vs_changed_native": pairs,
            "fp32_reference": strict,
            "native_equivalence_passed": all(
                value["passed"] for value in pairs.values()
            ),
            "strict_fp32_reference_passed": all(
                value["passed"] for value in strict.values()
            ),
        }
        rows.append(row)
        if (
            not row["native_equivalence_passed"]
            or not row["strict_fp32_reference_passed"]
        ):
            failure_payloads.append(
                {
                    "replay": replay,
                    "inputs": changed,
                    "outputs": {
                        name: cpu_answer(answer) for name, answer in outputs.items()
                    },
                    "native_eager": cpu_answer(eager_native),
                    "fp32_reference": expected,
                }
            )
    packet = {
        "scope": "changed-input CUDA Graph replay against fresh native BF16",
        "batch": batch,
        "schedule": schedule,
        "capture_kernel_counts": dict(counts),
        "replays": rows,
        "native_equivalence_passed": all(
            row["native_equivalence_passed"] for row in rows
        ),
        "strict_fp32_reference_passed": all(
            row["strict_fp32_reference_passed"] for row in rows
        ),
    }
    persist(request, evidence_directory, packet, failure_payloads)
    require_diagnostics(packet)


def fake_tensor(shape, dtype=torch.bfloat16, device="cuda:0", contiguous=True):
    tensor = Mock(spec=torch.Tensor)
    tensor.shape, tensor.ndim, tensor.dtype = tuple(shape), len(shape), dtype
    tensor.device, tensor.requires_grad = torch.device(device), False
    tensor.is_contiguous.return_value = contiguous
    strides, stride = [], 1
    for dim in reversed(shape):
        strides.insert(0, stride)
        stride *= dim
    tensor.stride.side_effect = lambda axis=None: (
        tuple(strides) if axis is None else strides[axis]
    )
    return tensor


def guard_arguments():
    return dict(
        q=fake_tensor((8, 1, 64, 576)),
        kv=fake_tensor((64, 64, 1, 576)),
        indices=fake_tensor((8, 1, 2048), torch.int32),
        out=fake_tensor((8, 1, 64, 512)),
        lse=fake_tensor((8, 64, 1), torch.float32),
    )


@pytest.mark.parametrize(
    "invalid",
    (
        "non_ppu",
        "q_cpu",
        "q_dtype",
        "q_batch_zero",
        "q_sq",
        "q_heads",
        "q_dim",
        "q_noncontiguous",
        "q_grad",
        "kv_dtype",
        "kv_page",
        "kv_heads",
        "kv_dim",
        "kv_device",
        "kv_stride",
        "kv_grad",
        "indices_dtype",
        "indices_shape",
        "indices_noncontiguous",
        "out_dtype",
        "out_shape",
        "out_device",
        "lse_dtype",
        "lse_noncontiguous",
        "sink_dtype",
        "sink_shape",
        "dynamic_topk",
        "not_tensor",
    ),
)
def test_bf16_ppu_host_guard_rejects_unsupported(invalid):
    vendor = importlib.import_module(VENDOR_NAME)
    values = guard_arguments()
    with patch.object(vendor, "_is_thead_device", return_value=True), patch.object(
        torch._C, "_overlaps", return_value=False
    ):
        assert vendor.can_use_v32_bf16_thead(**values)
        replacements = {
            "q_cpu": ("q", fake_tensor((8, 1, 64, 576), device="cpu")),
            "q_dtype": ("q", fake_tensor((8, 1, 64, 576), torch.float32)),
            "q_batch_zero": ("q", fake_tensor((0, 1, 64, 576))),
            "q_sq": ("q", fake_tensor((8, 2, 64, 576))),
            "q_heads": ("q", fake_tensor((8, 1, 128, 576))),
            "q_dim": ("q", fake_tensor((8, 1, 64, 512))),
            "q_noncontiguous": ("q", fake_tensor((8, 1, 64, 576), contiguous=False)),
            "kv_dtype": ("kv", fake_tensor((64, 64, 1, 576), torch.float32)),
            "kv_page": ("kv", fake_tensor((64, 32, 1, 576))),
            "kv_heads": ("kv", fake_tensor((64, 64, 2, 576))),
            "kv_dim": ("kv", fake_tensor((64, 64, 1, 656))),
            "kv_device": ("kv", fake_tensor((64, 64, 1, 576), device="cuda:1")),
            "indices_dtype": ("indices", fake_tensor((8, 1, 2048), torch.int64)),
            "indices_shape": ("indices", fake_tensor((8, 1, 1024), torch.int32)),
            "indices_noncontiguous": (
                "indices",
                fake_tensor((8, 1, 2048), torch.int32, contiguous=False),
            ),
            "out_dtype": ("out", fake_tensor((8, 1, 64, 512), torch.float32)),
            "out_shape": ("out", fake_tensor((8, 1, 64, 576))),
            "out_device": ("out", fake_tensor((8, 1, 64, 512), device="cuda:1")),
            "lse_dtype": ("lse", fake_tensor((8, 64, 1), torch.bfloat16)),
            "lse_noncontiguous": (
                "lse",
                fake_tensor((8, 64, 1), torch.float32, contiguous=False),
            ),
            "sink_dtype": ("attn_sink", fake_tensor((64,), torch.bfloat16)),
            "sink_shape": ("attn_sink", fake_tensor((32,), torch.float32)),
            "dynamic_topk": ("topk_length", fake_tensor((8,), torch.int32)),
            "not_tensor": ("kv", None),
        }
        if invalid == "non_ppu":
            with patch.object(vendor, "_is_thead_device", return_value=False):
                assert not vendor.can_use_v32_bf16_thead(**values)
            return
        if invalid in ("q_grad", "kv_grad"):
            values[invalid.split("_")[0]].requires_grad = True
        elif invalid == "kv_stride":
            values["kv"].stride.side_effect = lambda axis: {0: 64 * 576, 1: 575, -1: 1}[
                axis
            ]
        else:
            key, value = replacements[invalid]
            values[key] = value
        assert not vendor.can_use_v32_bf16_thead(**values)


def test_bf16_ppu_host_rejects_native_opaque_schedule():
    vendor = importlib.import_module(VENDOR_NAME)
    metadata = SimpleNamespace(tile_scheduler_metadata=object(), num_splits=object())
    with pytest.raises(ValueError, match="unowned|changed"):
        vendor._schedule_storage(fake_tensor((8, 1, 64, 576)), 8, 2048, metadata)


def reference_greedy_schedule(batch, tiles, parts, overhead):
    """Original dynamic schedule's budget walk, independent of the closed form."""
    budget = (batch * (tiles + overhead) + parts - 1) // parts + overhead
    current_request, current_tile, current_split, total_splits = 0, 0, 0, 0
    prefix = [None] * (batch + 1)
    prefix[0] = 0
    rows = []
    for _ in range(parts):
        first, lo, split = current_request, current_tile, current_split
        remaining = budget
        while current_request < batch:
            tail = tiles - current_tile
            if remaining >= tail + overhead:
                total_splits += current_split + 1
                prefix[current_request + 1] = total_splits
                remaining -= tail + overhead
                current_request += 1
                current_tile, current_split = 0, 0
            else:
                if remaining > overhead:
                    current_tile += remaining - overhead
                    current_split += 1
                break
        last = current_request if current_tile else current_request - 1
        hi = current_tile if current_tile else tiles
        rows.append((first, lo, last, hi, split))
    return rows, prefix


def jit_function_ast(kernel):
    tree = ast.parse(inspect.getsource(kernel.fn))
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef))


def test_bf16_ppu_host_static_b8_matches_all_dynamic_schedule_rows():
    vendor = importlib.import_module(VENDOR_NAME)
    reference_rows, reference_prefix = reference_greedy_schedule(8, 32, 20, 1)
    function = jit_function_ast(vendor._static_b8_partition)
    function.decorator_list = []
    namespace = {
        "tl": SimpleNamespace(
            minimum=min,
            where=lambda condition, left, right: left if condition else right,
        )
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), vendor.__file__, "exec"),
        namespace,
    )
    actual_rows = [namespace[function.name](pid) for pid in range(20)]
    assert actual_rows == reference_rows
    assert actual_rows[-1] == (8, 0, 7, 32, 0)

    # The active B8 route now uses one CTA per original partial, rather than
    # the old20-row request loop. Compare exact boundaries and global IDs to
    # that original greedy reference, not to a duplicate of the new formula.
    function = jit_function_ast(vendor._static_b8_fragment)
    function.decorator_list = []
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), vendor.__file__, "exec"),
        namespace,
    )
    actual_fragments = [namespace[function.name](pid) for pid in range(24)]
    expected_fragments = []
    for first, lo, last, hi, first_split in reference_rows:
        for row in range(first, last + 1):
            begin, end = (lo if row == first else 0), (hi if row == last else 32)
            split = reference_prefix[row] + (first_split if row == first else 0)
            expected_fragments.append((row, begin, end, split))
    expected_fragments.sort(key=lambda item: (-(item[2] - item[1]), item[3]))
    assert actual_fragments == expected_fragments
    actual_prefix = [
        min(split for row, _, _, split in actual_fragments if row == request)
        for request in range(8)
    ] + [1 + max(split for _, _, _, split in actual_fragments)]
    assert actual_prefix == reference_prefix == [0, 3, 6, 9, 12, 15, 18, 21, 24]

    combine = jit_function_ast(vendor._combine)
    branch = next(
        node
        for node in ast.walk(combine)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "STATIC_B8"
    )
    combine_prefix = compile(
        ast.Module(body=branch.body, type_ignores=[]), vendor.__file__, "exec"
    )
    for row in range(8):
        local = {"b": row}
        exec(combine_prefix, local)
        assert (local["first"], local["end"]) == (
            reference_prefix[row],
            reference_prefix[row + 1],
        )

    # Every tile and each partial result are assigned exactly once; changing
    # the reduction split boundaries would invalidate the roundoff comparison.
    tiles, partials = Counter(), Counter()
    for row, begin, end, split in actual_fragments:
        tiles.update((row, tile) for tile in range(begin, end))
        partials[split] += 1
    assert tiles == Counter({(row, tile): 1 for row in range(8) for tile in range(32)})
    assert partials == Counter({index: 1 for index in range(24)})


def test_bf16_ppu_host_static_b8_scope_is_exact():
    vendor = importlib.import_module(VENDOR_NAME)
    assert vendor.uses_static_b8_schedule(8, 2048)
    for batch in (0, 1, 2, 4, 12, 16, 24, 32, 40, 48, 56, 64):
        assert not vendor.uses_static_b8_schedule(batch, 2048)
    for topk in (64, 1024, 4096):
        assert not vendor.uses_static_b8_schedule(8, topk)
    for name, value in (
        ("PARTS", 19),
        ("SCHEDULE_OVERHEAD", 2),
        ("BLOCK_N", SimpleNamespace(value=32)),
    ):
        with patch.object(vendor, name, value):
            assert not vendor.uses_static_b8_schedule(8, 2048)


def test_bf16_ppu_host_static_metadata_no_allocation_and_ownership():
    vendor = importlib.import_module(VENDOR_NAME)
    q = fake_tensor((8, 1, 64, 576))
    metadata = SimpleNamespace(tile_scheduler_metadata=None, num_splits=None)
    with patch.object(
        torch, "empty", side_effect=AssertionError("Unexpected GPU allocation")
    ), patch.object(vendor, "_schedule", new=None):
        assert vendor._schedule_storage(q, 8, 2048, metadata) == (None, None)
        assert metadata.tile_scheduler_metadata is metadata.num_splits is None
        key = metadata._thead_v32_bf16_schedule_key
        assert key[0] == "thead-v32-bf16-static-b8-lpt24-v1"
        stale = SimpleNamespace(
            tile_scheduler_metadata=None,
            num_splits=None,
            _thead_v32_bf16_schedule_key=("thead-v32-bf16-static-b8-v1",) + key[1:],
        )
        with pytest.raises(ValueError, match="unowned|changed"):
            vendor._schedule_storage(q, 8, 2048, stale)
        assert vendor._schedule_storage(q, 8, 2048, metadata) == (None, None)
        assert metadata._thead_v32_bf16_schedule_key == key
        for batch, topk, device in (
            (4, 2048, "cuda:0"),
            (8, 1024, "cuda:0"),
            (8, 2048, "cuda:1"),
        ):
            with pytest.raises(ValueError, match="unowned|changed"):
                vendor._schedule_storage(
                    fake_tensor((batch, 1, 64, 576), device=device),
                    batch,
                    topk,
                    metadata,
                )
        for field in ("tile_scheduler_metadata", "num_splits"):
            with patch.object(metadata, field, object()):
                with pytest.raises(ValueError, match="device buffers"):
                    vendor._schedule_storage(q, 8, 2048, metadata)


def test_bf16_ppu_host_real_storage_alias_guard():
    """Use real CPU storage; only the device metadata property is a test double."""
    vendor = importlib.import_module(VENDOR_NAME)

    class HostCudaMetadataTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")

    def tensor(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="cpu").as_subclass(
            HostCudaMetadataTensor
        )

    q, kv = tensor((8, 1, 64, 576)), tensor((64, 64, 1, 576))
    indices = tensor((8, 1, 2048), torch.int32)
    out, lse = tensor((8, 1, 64, 512)), tensor((8, 64, 1), torch.float32)
    with patch.object(vendor, "_is_thead_device", return_value=True):
        assert vendor.can_use_v32_bf16_thead(q, kv, indices, out, lse)
        alias_out = q.reshape(-1)[: out.numel()].view_as(out)
        assert torch._C._overlaps(q, alias_out)
        assert not vendor.can_use_v32_bf16_thead(q, kv, indices, alias_out, lse)
        alias_lse = indices.view(torch.float32).reshape(-1)[: lse.numel()].view_as(lse)
        assert torch._C._overlaps(indices, alias_lse)
        assert not vendor.can_use_v32_bf16_thead(q, kv, indices, out, alias_lse)
        overlapping_output = (
            out.view(torch.float32).reshape(-1)[: lse.numel()].view_as(lse)
        )
        assert torch._C._overlaps(out, overlapping_output)
        assert not vendor.can_use_v32_bf16_thead(
            q, kv, indices, out, overlapping_output
        )


def test_bf16_comparator_rejects_uniform_magnitude_error():
    expected = (torch.ones((64, 512)), torch.ones((64,)))
    actual = (expected[0] * 1.01, expected[1].clone())
    checked = compare_pair(actual, expected)
    assert checked["out"]["bad_finite_elements"] == 0
    assert checked["out"]["energy_cosine_difference"] > CRITERIA["out"]["cos_diff_tol"]
    assert not checked["passed"]


def test_bf16_oracle_empty_duplicate_and_sink_semantics():
    empty = make_cpu_inputs(1, mode="empty")
    out, lse = fp32_reference(empty)
    assert torch.count_nonzero(out) == 0 and torch.isposinf(lse).all()
    repeated = make_cpu_inputs(1, mode="duplicates", sink="positive_inf")
    out, lse = fp32_reference(repeated)
    assert torch.count_nonzero(out) == 0 and torch.isfinite(lse).all()


@pytest.mark.parametrize(
    "case",
    (
        "causal",
        "topk_length",
        "extra_k_cache",
        "extra_indices_in_kvcache",
        "extra_topk_length",
        "head_dim_v",
        "num_splits",
        "softmax_scale",
        "is_fp8_kvcache",
    ),
)
def test_bf16_ppu_public_unsupported(gpu_modules, case):
    inputs = to_device(make_cpu_inputs(1))
    if case in ("causal", "is_fp8_kvcache"):
        value = True
    elif case == "head_dim_v":
        value = 576
    elif case == "softmax_scale":
        value = float("nan")
    else:
        value = torch.empty((1,), dtype=torch.int32, device="cuda")
    with pytest.raises(NotImplementedError):
        invoke(gpu_modules.public, inputs, **{case: value})


def test_bf16_ppu_public_output_alias_rejected(gpu_modules):
    inputs = to_device(make_cpu_inputs(1))
    out = inputs["q"].reshape(-1)[: 64 * 512].view(1, 1, 64, 512)
    with pytest.raises(NotImplementedError):
        invoke(gpu_modules.public, inputs, out=out)


def test_bf16_ppu_public_metadata_ownership(gpu_modules):
    inputs = to_device(make_cpu_inputs(8))
    with pytest.raises(NotImplementedError):
        invoke(
            gpu_modules.public,
            inputs,
            metadata=gpu_modules.native.get_mla_metadata()[0],
        )
    meta = get_mla_metadata()[0]
    meta.tile_scheduler_metadata = torch.empty(
        (20, 8), dtype=torch.int32, device="cuda"
    )
    meta.num_splits = torch.empty((9,), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="unowned|changed"):
        invoke(gpu_modules.public, inputs, metadata=meta)
    meta = get_mla_metadata()[0]
    invoke(gpu_modules.public, inputs, metadata=meta)
    smaller = {**inputs, "q": inputs["q"][:4], "indices": inputs["indices"][:4]}
    with pytest.raises((ValueError, AssertionError)):
        invoke(gpu_modules.public, smaller, metadata=meta)
