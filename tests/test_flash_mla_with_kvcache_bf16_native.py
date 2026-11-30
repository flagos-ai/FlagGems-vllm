# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native-compatibility qualification for the current GLM BF16 decode geometry.

Reuse the complete PR911 case matrix, including negative scales, with native
FlashMLA as the acceptance reference. Both all 64 returned heads and the active
head subset must pass, along with graph/eager equivalence. Independent BF16
reference results remain recorded; passing this suite establishes native
compatibility on these synthetic inputs, not independent numerical accuracy
or full-model accuracy on captured production tensors.
"""

import pytest

from . import _flashmla_bf16_validation_base as base
from . import test_flash_mla_with_kvcache_bf16_pr911 as pr911
from .test_flash_mla_with_kvcache_bf16_pr911 import (
    CAPTURED,
    EDGES,
    _benchmark_inputs,
    _check_case,
)

evidence_directory = pr911.evidence_directory
gpu_modules = pr911.gpu_modules
pytestmark = pr911.pytestmark


@pytest.mark.parametrize("config", CAPTURED, ids=lambda c: c["id"])
@pytest.mark.parametrize("active_heads", [4, 64], ids=["active4", "active64"])
def test_native_captured_shapes(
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
        acceptance="native",
    )


@pytest.mark.parametrize("path", ["asm", "legacy", "pipe"])
@pytest.mark.parametrize("active_heads", [4, 64], ids=["active4", "active64"])
def test_native_historical_h64(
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
        acceptance="native",
    )


@pytest.mark.parametrize("mode,sink,scale,padded,offset_out", EDGES)
def test_native_supported_edges(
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
        acceptance="native",
    )
