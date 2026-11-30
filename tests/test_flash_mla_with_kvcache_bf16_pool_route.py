# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pool routing tests for the aligned B>=12 pipeline strategy.

Original threshold and unaligned-wide tests are preserved. Aligned B20 pool
changes are measured through actual pipeline launches, while offset outputs
retain the old 64/128 schedule-rebuild contract. No numerical criterion changes.
"""

import importlib
from collections import Counter
from pathlib import Path

import pytest
import torch

import flaggems_vllm

from . import _flashmla_bf16_validation_base as base
from . import test_flash_mla_with_kvcache_bf16_ppu as pipeline_tests

pytestmark = [
    pytest.mark.flash_mla_with_kvcache,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "thead", reason="T-Head BF16 backend tests"
    ),
]
gpu_modules = pipeline_tests.modules


@pytest.fixture(scope="module")
def evidence_directory(request, tmp_path_factory):
    requested = request.config.getoption("--output", default=None)
    if requested:
        output = Path(requested).resolve()
        directory = output.with_name(output.stem + ".pipeline12-pool-details")
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = tmp_path_factory.mktemp("flashmla-pipeline12-pool-details")
    return directory


@pytest.mark.parametrize("batch", (20, 40, 80, 120))
def test_bf16_pool_dispatch_exact_boundary(batch):
    vendor = importlib.import_module(base.VENDOR_NAME)
    assert vendor.block_n_for_batch(batch, batch * 17408) == 128
    assert vendor.block_n_for_batch(batch, batch * 17408 + 1) == 64
    assert vendor.rowmax_mode_for_batch(batch, 128) == 2


@pytest.mark.parametrize("batch", (1, 2, 4, 8, 12, 16, 24, 32, 64, 128))
def test_bf16_pool_dispatch_nonwhole_stays_narrow(batch):
    vendor = importlib.import_module(base.VENDOR_NAME)
    for pool_tokens in (2048, batch * 17408, batch * 17408 + 1):
        assert vendor.block_n_for_batch(batch, pool_tokens) == 64


@pytest.mark.parametrize("batch", (40, 80, 120))
@pytest.mark.parametrize("sink", ("none", "finite"))
def test_bf16_wide_unaligned_out_preserves_canaries(
    request, evidence_directory, gpu_modules, batch, sink
):
    """Wide tiles must support a BF16 output offset by one element."""
    modules = gpu_modules
    cpu = base.make_cpu_inputs(
        batch, pages=64, seed=20261109 + batch, amplitude=0.1, sink=sink
    )
    expected = base.fp32_reference(cpu)
    inputs = base.to_device(cpu)
    assert modules.vendor.block_n_for_batch(batch, inputs["kv"].shape[0] * 64) == 128
    shape = (batch, 1, 64, 512)
    numel = batch * 64 * 512
    sentinel = -97.0  # Exactly representable in BF16.
    storage = torch.full((numel + 2,), sentinel, dtype=torch.bfloat16, device="cuda")
    out = storage[1 : 1 + numel].view(shape)
    out.fill_(float("nan"))
    assert out.is_contiguous()
    assert out.data_ptr() % 8 == 2
    assert modules.vendor.can_use_v32_bf16_thead(
        inputs["q"],
        inputs["kv"],
        inputs["indices"],
        out,
        None,
        attn_sink=inputs["sink"],
    )
    # Native receives its default newly allocated output. Only the candidate
    # is required to write the explicitly unaligned output buffer in this test.
    native = base.invoke(modules.native, inputs)
    base.output_contract(native, inputs)
    native_cpu = base.cpu_answer(native)
    metadata = base.get_mla_metadata()[0]
    counts = Counter()
    canaries = []
    with base.observe_kernels(modules.vendor, counts):
        result = base.invoke(modules.public, inputs, metadata=metadata, out=out)
        torch.cuda.synchronize()
        base.output_contract(result, inputs, out)
        first = base.cpu_answer(result)
        canaries.append((storage[0].item(), storage[-1].item()))
        repeated = base.invoke(modules.public, inputs, metadata=metadata, out=out)
        torch.cuda.synchronize()
        base.output_contract(repeated, inputs, out)
        canaries.append((storage[0].item(), storage[-1].item()))
    assert counts["_schedule"] == 1
    assert counts["_attention"] == 2
    assert counts["_combine"] == 0
    assert metadata._thead_v32_bf16_schedule_key[4] == 128
    comparisons = {
        "first": base.compare_pair(first, native_cpu),
        "reused": base.compare_pair(repeated, native_cpu),
    }
    oracle = {
        "native": base.compare_pair(native_cpu, expected),
        "candidate": base.compare_pair(first, expected),
    }
    canaries_unchanged = all(pair == (sentinel, sentinel) for pair in canaries)
    packet = {
        "scope": "BK128 whole requests with one-BF16-element-offset out and canaries",
        "configuration": {"batch": batch, "sink": sink, "pages": 64, "tile_n": 128},
        "native_equivalence_passed": all(x["passed"] for x in comparisons.values()),
        "strict_fp32_reference_passed": all(x["passed"] for x in oracle.values()),
        "native_equivalence": comparisons,
        "fp32_reference": oracle,
        "out_pointer_mod8": out.data_ptr() % 8,
        "out_honored": True,
        "canaries_expected": [sentinel, sentinel],
        "canaries_after_each_call": canaries,
        "canaries_unchanged": canaries_unchanged,
        "candidate_kernel_counts": dict(counts),
        "inputs": base.input_evidence(cpu),
    }
    failures = None
    if (
        not canaries_unchanged
        or not packet["native_equivalence_passed"]
        or not packet["strict_fp32_reference_passed"]
    ):
        failures = {
            "inputs": cpu,
            "native": native_cpu,
            "candidate": first,
            "reused": base.cpu_answer(repeated),
            "fp32_reference": expected,
            "output_storage_with_canaries": storage.detach().cpu(),
        }
    base.persist(request, evidence_directory, packet, failures)
    assert canaries_unchanged, "Candidate wrote beyond the provided output tensor"
    base.require_diagnostics(packet)


@pytest.mark.parametrize(
    "start_wide", (True, False), ids=("small-to-large", "large-to-small")
)
def test_pipeline12_aligned_pool_preserves_owned_metadata(
    request, evidence_directory, gpu_modules, start_wide
):
    """Same original B20 inputs/out; both pool sizes now use real pipeline kernels."""
    modules = gpu_modules
    batch = 20
    wide_pages = batch * 17408 // 64
    pages = (wide_pages, wide_pages + 1)
    if not start_wide:
        pages = tuple(reversed(pages))
    metadata = base.get_mla_metadata()[0]
    metadata_identity = id(metadata)
    out = torch.empty((batch, 1, 64, 512), device="cuda", dtype=torch.bfloat16)
    native_out = torch.empty_like(out)
    assert out.data_ptr() % 16 == 0
    totals = Counter()
    rows, failures = [], {}
    first_owner = None
    for step, page_count in enumerate(pages):
        cpu = base.make_cpu_inputs(
            batch, pages=page_count, seed=20261109 + step, amplitude=0.1
        )
        expected = base.fp32_reference(cpu)
        inputs = base.to_device(cpu)
        native = base.invoke(modules.native, inputs, out=native_out)
        base.output_contract(native, inputs, native_out)
        native_cpu = base.cpu_answer(native)
        counts, records = Counter(), []
        with pipeline_tests.observe_kernels(modules, counts, records):
            result = base.invoke(modules.public, inputs, metadata=metadata, out=out)
            torch.cuda.synchronize()
            base.output_contract(result, inputs, out)
            first = base.cpu_answer(result)
            owner = getattr(metadata, "_pr1049_bf16_decode_owner", None)
            assert owner is not None
            if first_owner is None:
                first_owner = owner
            assert owner == first_owner
            assert id(metadata) == metadata_identity
            assert metadata.tile_scheduler_metadata is None
            assert metadata.num_splits is None
            assert getattr(metadata, "_thead_v32_bf16_schedule_key", None) is None
            repeated = base.invoke(modules.public, inputs, metadata=metadata, out=out)
            torch.cuda.synchronize()
            base.output_contract(repeated, inputs, out)
            assert metadata._pr1049_bf16_decode_owner == first_owner
            assert metadata.tile_scheduler_metadata is None
            assert metadata.num_splits is None
        assert pipeline_tests.expected_route(inputs, out)
        pipeline_tests.assert_launches(
            modules, inputs, counts, records, calls=2, legacy_schedules=0, out=out
        )
        totals.update(counts)
        comparisons = {
            "first": base.compare_pair(first, native_cpu),
            "reused": base.compare_pair(repeated, native_cpu),
        }
        oracle = {
            "native": base.compare_pair(native_cpu, expected),
            "candidate": base.compare_pair(first, expected),
        }
        rows.append(
            {
                "pool_pages": page_count,
                "pool_tokens": page_count * 64,
                "legacy_tile_n_if_fallback": modules.vendor.block_n_for_batch(
                    batch, page_count * 64
                ),
                "metadata_object_id": metadata_identity,
                "pipeline_owner": owner,
                "legacy_gpu_schedule_created": False,
                "kernel_counts": dict(counts),
                "actual_launch_records": records,
                "out_pointer": out.data_ptr(),
                "native_equivalence": comparisons,
                "fp32_reference": oracle,
                "inputs": base.input_evidence(cpu),
            }
        )
        if not all(
            value["passed"] for value in (*comparisons.values(), *oracle.values())
        ):
            failures[f"pool-{page_count}"] = {
                "inputs": cpu,
                "native": native_cpu,
                "candidate": first,
                "reused": base.cpu_answer(repeated),
                "fp32_reference": expected,
            }
    assert totals["_mla_kernel"] == 4
    assert not any(
        count for name, count in totals.items() if name.startswith("legacy.")
    )
    packet = {
        "scope": "aligned B20 pool changes keep pipeline owner with zero legacy schedules",
        "native_equivalence_passed": all(
            value["passed"]
            for row in rows
            for value in row["native_equivalence"].values()
        ),
        "strict_fp32_reference_passed": all(
            value["passed"] for row in rows for value in row["fp32_reference"].values()
        ),
        "candidate_kernel_counts": dict(totals),
        "metadata_identity_preserved": True,
        "pipeline_owner_preserved": True,
        "legacy_gpu_schedule_created": False,
        "out_honored": True,
        "stages": rows,
    }
    base.persist(request, evidence_directory, packet, failures or None)
    base.require_diagnostics(packet)


@pytest.mark.parametrize("start_wide", (True, False), ids=("128-to-64", "64-to-128"))
def test_pipeline12_unaligned_pool_rebuilds_legacy_metadata(
    request, evidence_directory, gpu_modules, start_wide
):
    """Offset out forces the real legacy route and both schedule-width transitions."""
    modules = gpu_modules
    batch = 20
    wide_pages = batch * 17408 // 64
    pages = (wide_pages, wide_pages + 1)
    if not start_wide:
        pages = tuple(reversed(pages))
    metadata = base.get_mla_metadata()[0]
    metadata_identity = id(metadata)
    storage = torch.full(
        (batch * 64 * 512 + 2,), -97.0, device="cuda", dtype=torch.bfloat16
    )
    out = storage[1:-1].view(batch, 1, 64, 512)
    assert out.data_ptr() % 16 == 2
    canaries = []
    native_out = torch.empty_like(out)
    counts = Counter()
    rows = []
    old_storage = []
    failures = {}
    with base.observe_kernels(modules.vendor, counts):
        for step, page_count in enumerate(pages):
            cpu = base.make_cpu_inputs(
                batch, pages=page_count, seed=20261109 + step, amplitude=0.1
            )
            expected = base.fp32_reference(cpu)
            inputs = base.to_device(cpu)
            native = base.invoke(modules.native, inputs, out=native_out)
            base.output_contract(native, inputs, native_out)
            native_cpu = base.cpu_answer(native)
            result = base.invoke(modules.public, inputs, metadata=metadata, out=out)
            torch.cuda.synchronize()
            base.output_contract(result, inputs, out)
            canaries.append((storage[0].item(), storage[-1].item()))
            assert id(metadata) == metadata_identity
            assert counts["_schedule"] == step + 1
            tile_n = modules.vendor.block_n_for_batch(batch, page_count * 64)
            key = metadata._thead_v32_bf16_schedule_key
            assert key[4] == tile_n
            current_storage = (
                metadata.tile_scheduler_metadata,
                metadata.num_splits,
            )
            if old_storage:
                # Keep old storage alive so allocator address reuse cannot make
                # a correct regeneration appear to have reused old buffers.
                for previous, current in zip(old_storage[-1], current_storage):
                    assert previous is not current
                    assert previous.data_ptr() != current.data_ptr()
            old_storage.append(current_storage)
            first = base.cpu_answer(result)
            schedule_count = counts["_schedule"]
            repeated = base.invoke(modules.public, inputs, metadata=metadata, out=out)
            torch.cuda.synchronize()
            base.output_contract(repeated, inputs, out)
            canaries.append((storage[0].item(), storage[-1].item()))
            assert counts["_schedule"] == schedule_count
            assert metadata._thead_v32_bf16_schedule_key == key
            assert metadata.tile_scheduler_metadata is current_storage[0]
            assert metadata.num_splits is current_storage[1]
            comparisons = {
                "first": base.compare_pair(first, native_cpu),
                "reused": base.compare_pair(repeated, native_cpu),
            }
            oracle = {
                "native": base.compare_pair(native_cpu, expected),
                "candidate": base.compare_pair(first, expected),
            }
            rows.append(
                {
                    "pool_pages": page_count,
                    "pool_tokens": page_count * 64,
                    "tile_n": tile_n,
                    "metadata_object_id": metadata_identity,
                    "schedule_key": key,
                    "storage_pointers": [x.data_ptr() for x in current_storage],
                    "schedule_calls": schedule_count,
                    "out_pointer": out.data_ptr(),
                    "native_equivalence": comparisons,
                    "fp32_reference": oracle,
                    "inputs": base.input_evidence(cpu),
                }
            )
            if not all(x["passed"] for x in (*comparisons.values(), *oracle.values())):
                failures[f"pool-{page_count}"] = {
                    "inputs": cpu,
                    "native": native_cpu,
                    "candidate": first,
                    "reused": base.cpu_answer(repeated),
                    "fp32_reference": expected,
                }
    assert counts["_schedule"] == 2
    assert counts["_attention"] == 4
    assert counts["_combine"] == 0
    canaries_unchanged = all(pair == (-97.0, -97.0) for pair in canaries)
    packet = {
        "scope": "out-offset legacy route preserves real64/128 schedule rebuilding",
        "out_pointer_mod16": out.data_ptr() % 16,
        "canaries_after_each_call": canaries,
        "canaries_unchanged": canaries_unchanged,
        "expected_pipeline": False,
        "native_equivalence_passed": all(
            value["passed"]
            for row in rows
            for value in row["native_equivalence"].values()
        ),
        "strict_fp32_reference_passed": all(
            value["passed"] for row in rows for value in row["fp32_reference"].values()
        ),
        "candidate_kernel_counts": dict(counts),
        "metadata_identity_preserved": True,
        "metadata_storage_regenerated_on_width_change": True,
        "out_honored": True,
        "stages": rows,
    }
    if not canaries_unchanged:
        failures["output-canaries"] = {
            "storage": storage.detach().cpu(),
            "canaries": canaries,
        }
    base.persist(request, evidence_directory, packet, failures or None)
    assert canaries_unchanged, "Legacy output wrote outside its view"
    base.require_diagnostics(packet)
