# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest collection and accelerator fixtures."""

import ast
import atexit
import importlib
import os
import sys
import traceback
from functools import lru_cache
from pathlib import Path

import pytest

_TLE_BOOTSTRAP = None


@lru_cache(maxsize=32)
def _requires_mamba_mixer2(expression, keyword=False):
    """Only narrow collection when every matching branch requires Mamba2."""
    if "mamba_mixer2" not in expression.lower():
        return False
    try:
        selector = ast.parse(expression.strip(), mode="eval").body
    except SyntaxError:
        return False  # Let pytest interpret its full selector syntax.

    def requires(node, positive=True):
        if isinstance(node, ast.Name):
            if keyword:
                return positive and "mamba_mixer2" in node.id.lower()
            return positive and node.id == "mamba_mixer2"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return requires(node.operand, not positive)
        if isinstance(node, ast.BoolOp):
            conjunction = isinstance(node.op, ast.And) == positive
            combine = any if conjunction else all
            return combine(requires(term, positive) for term in node.values)
        return False

    return requires(selector)


def pytest_ignore_collect(collection_path, config):
    # All Mamba2 accuracy and performance cases live in these two modules.
    # Import-time skips in unrelated modules precede pytest's -m/-k filtering.
    if _requires_mamba_mixer2(config.option.markexpr) or _requires_mamba_mixer2(
        config.option.keyword, keyword=True
    ):
        if collection_path.is_file() and collection_path.suffix == ".py":
            if collection_path.name not in ("__init__.py", "test_mamba_mixer2.py"):
                return True
    return None


@pytest.fixture(scope="module")
def require_mamba_mixer2_accelerator():
    import flaggems_vllm as gems

    if gems.device == "cpu" or not gems.runtime.torch_device_fn.is_available():
        pytest.fail("mamba_mixer2 requires an available accelerator", pytrace=False)


def _cleanup_tle():
    global _TLE_BOOTSTRAP
    tle, _TLE_BOOTSTRAP = _TLE_BOOTSTRAP, None
    if tle is not None:
        import torch.distributed as dist

        try:
            tle.cleanup_communicator()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def _init_tle():
    global _TLE_BOOTSTRAP
    tle = importlib.import_module("triton.experimental.tle.language")
    if not tle.communication.enabled:
        raise RuntimeError("GEMM reduce-scatter requires a matching FlagCX runtime")
    _TLE_BOOTSTRAP = tle
    # Also covers failures while importing a child conftest, before configure.
    atexit.register(_cleanup_tle)
    try:
        if tle.get_mem_pool() is None:
            raise RuntimeError("TLE bootstrap did not provide a memory pool")
    except BaseException:
        # Report before collective teardown or torchrun termination can hide it.
        print(
            f"[rank {os.getenv('RANK', '?')}] TLE bootstrap failed:",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc()
        _cleanup_tle()
        raise


# Root conftest loads before tests/benchmark import FlagGems-vllm. Preserve the
# BW tutorial's TLE-before-operator import order for explicit distributed runs.
# Ordinary tests and collection-only commands never initialize communication.
if (
    int(os.environ.get("WORLD_SIZE", "1")) > 1
    and not {"--collect-only", "--collectonly", "--co", "--help", "-h"}.intersection(
        sys.argv[1:]
    )
    and any(
        Path(arg.split("::", 1)[0]).name == "test_fused_matmul_reduce_scatter.py"
        for arg in sys.argv[1:]
    )
):
    import torch
    import torch.distributed as dist

    if torch.version.hip is not None and not dist.is_initialized():
        _init_tle()


def pytest_unconfigure(config):
    _cleanup_tle()


def pytest_addoption(parser):
    parser.addoption(
        "--repro-ascend-report",
        default=None,
        help="JSON report for same-process Ascend TensorView/fallback reproduction",
    )


def pytest_sessionfinish(session, exitstatus):
    report_path = session.config.getoption("--repro-ascend-report")
    if not report_path:
        return
    import json

    path = Path(report_path)
    existing = json.loads(path.read_text()) if path.exists() else {}
    mode = os.environ.get("FLAGGEMS_ASCEND_REPRO_MODE", "ascend_execution")
    tracer = session.config.pluginmanager.get_plugin("repro_ascend_trace")
    recorder = session.config.pluginmanager.get_plugin("repro_ascend_recorder")
    existing[mode] = {
        "exit_status": int(exitstatus),
        "nodes": recorder.nodes if recorder is not None else {},
        "dispatch_events": tracer.events if tracer is not None else [],
    }
    path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")


@pytest.fixture(scope="session")
def _gemm_rs_group():
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("launch with torchrun and at least two ranks")
    import torch
    import torch.distributed as dist

    owns_group = not dist.is_initialized()
    if owns_group and torch.version.hip is not None:
        _init_tle()
    if not torch.cuda.is_available():
        pytest.fail("GEMM reduce-scatter requires CUDA/HIP GPUs")
    if torch.cuda.device_count() < int(os.environ["LOCAL_WORLD_SIZE"]):
        pytest.fail("not enough visible GPUs for the local workers")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)

    from flaggems_vllm.ops.fused_matmul_reduce_scatter import _validate_device

    _validate_device(device)
    tle = importlib.import_module("triton.experimental.tle.language")
    if not tle.communication.enabled:
        pytest.fail("GEMM reduce-scatter requires a matching FlagCX runtime")
    if owns_group and _TLE_BOOTSTRAP is None:
        dist.init_process_group("nccl", device_id=device)
    try:
        yield dist.group.WORLD, device
    finally:
        if owns_group and _TLE_BOOTSTRAP is None:
            dist.destroy_process_group()


@pytest.fixture
def gemm_rs_context(_gemm_rs_group):
    from flaggems_vllm import clear_fused_matmul_reduce_scatter_cache, use_symm_mem

    # Function scope lets registration tests verify the original dispatcher
    # between collective cases, even when both live in the same test module.
    with use_symm_mem():
        try:
            yield _gemm_rs_group
        finally:
            clear_fused_matmul_reduce_scatter_cache()
