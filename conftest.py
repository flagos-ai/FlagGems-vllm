# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest collection and accelerator fixtures."""

import ast
import atexit
import importlib
import importlib.util
import os
import sys
import traceback
from functools import lru_cache
from pathlib import Path

import pytest

_TLE_BOOTSTRAP = None
_CALL_PASSED = pytest.StashKey[bool]()


@lru_cache(maxsize=32)
def _requires_operator(expression, operator, keyword=False):
    """Only narrow collection when every matching branch requires the selected operator."""
    if operator not in expression.lower():
        return False
    try:
        selector = ast.parse(expression.strip(), mode="eval").body
    except SyntaxError:
        return False  # Let pytest interpret its full selector syntax.

    def requires(node, positive=True):
        if isinstance(node, ast.Name):
            if keyword:
                return positive and operator in node.id.lower()
            return positive and node.id == operator
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return requires(node.operand, not positive)
        if isinstance(node, ast.BoolOp):
            conjunction = isinstance(node.op, ast.And) == positive
            combine = any if conjunction else all
            return combine(requires(term, positive) for term in node.values)
        return False

    return requires(selector)


def pytest_ignore_collect(collection_path, config):
    # Import-time skips in unrelated modules precede pytest's -m/-k filtering.
    if not collection_path.is_file() or collection_path.suffix != ".py":
        return None
    marker = config.option.markexpr.strip()
    if marker == "moe_permute":
        if collection_path.name not in ("__init__.py", "test_moe_permute.py"):
            return True
    else:
        for operator in (
            "moe_unpermute",
            "mamba_mixer2",
            "quantize_and_insert_k_cache",
            "run_kda_projection_overlap",
        ):
            if _requires_operator(marker, operator) or _requires_operator(
                config.option.keyword, operator, keyword=True
            ):
                if collection_path.name not in ("__init__.py", f"test_{operator}.py"):
                    return True
    return None


def _bootstrap_ascend_custom_ops():
    # Child conftests import FlagGems, which can register CANN's built-in
    # Compressor tiling before vLLM-Ascend's custom OPP is visible.
    if importlib.util.find_spec("torch_npu") is None:
        return
    try:
        from vllm_ascend.utils import bootstrap_custom_op_env
    except ImportError:
        return  # vLLM-Ascend is optional, and older versions lack this helper.
    bootstrap_custom_op_env()


def pytest_addoption(parser, pluginmanager):
    _bootstrap_ascend_custom_ops()
    parser.addoption(
        "--repro-ascend-report",
        default=None,
        help="JSON report for same-process Ascend TensorView/fallback reproduction",
    )

    # External optest runners pass -vs. Use fd capture before child conftests
    # import vendor libraries, including those that bypass Python's streams.
    capture = pluginmanager.get_plugin("capturemanager")
    if capture is None or capture._method == "fd":
        return
    if "--query" in pluginmanager.get_plugin("pytestconfig").invocation_params.args:
        return  # Benchmark query mode prints the requested shapes directly.
    capture.stop_global_capturing()
    capture._method = "fd"
    capture.start_global_capturing()


def pytest_configure(config):
    # Vendor libraries use print, native stderr and logging as well as warnings.
    # Keep pytest's failure representation, including the exception and reason.
    config.option.showcapture = "no"
    config.option.disable_warnings = True
    if config.option.tbstyle == "auto":
        config.option.tbstyle = "short"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call":
        item.stash[_CALL_PASSED] = report.passed and not hasattr(report, "wasxfail")
    elif report.when == "teardown":
        report.op_call_passed = item.stash.get(_CALL_PASSED, False)


@pytest.hookimpl(tryfirst=True)
def pytest_report_teststatus(report):
    if report.failed and report.when in ("collect", "setup", "teardown"):
        return "failed", "F", "FAILED"
    # A successful call may still fail during fixture teardown.
    if report.passed and not hasattr(report, "wasxfail"):
        if report.when == "call":
            return "", "", ""
        if report.when == "teardown" and getattr(report, "op_call_passed", False):
            return "passed", ".", "PASSED"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_finish(session):
    # Collection failures bypass pytest_report_teststatus in the terminal
    # reporter. Move them before it prints collection totals and tracebacks.
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        errors = reporter.stats.pop("error", [])
        if errors:
            reporter.stats.setdefault("failed", []).extend(errors)


@pytest.hookimpl(tryfirst=True)
def pytest_terminal_summary(terminalreporter):
    # Tests can explicitly enable warnings again (e.g. simplefilter("always")).
    terminalreporter.stats.pop("warnings", None)


def _require_musa_vllm():
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("vllm")
    except PackageNotFoundError:
        pytest.fail("MThreads reference requires vLLM 0.32.0+musa", pytrace=False)
    if installed != "0.32.0+musa":
        pytest.fail(f"Expected vLLM 0.32.0+musa, found {installed}", pytrace=False)

    from vllm.platforms import current_platform

    if not current_platform.is_musa():
        pytest.fail(
            f"Expected vLLM MUSA platform, found {current_platform}", pytrace=False
        )


def _require_thead_vllm():
    from vllm.platforms import current_platform

    if not getattr(current_platform, "is_ppu", lambda: False)():
        pytest.fail(
            f"Expected a vLLM PPU platform, found {current_platform}", pytrace=False
        )


@pytest.fixture(scope="module")
def require_mamba_mixer2_accelerator():
    import flaggems_vllm as gems

    if gems.device == "cpu" or not gems.runtime.torch_device_fn.is_available():
        pytest.fail("mamba_mixer2 requires an available accelerator", pytrace=False)
    if gems.vendor_name == "mthreads":
        _require_musa_vllm()
    elif gems.vendor_name == "thead":
        _require_thead_vllm()


@pytest.fixture(scope="module")
def require_moe_unpermute_accelerator():
    import flaggems_vllm as gems

    if gems.vendor_name not in (
        "nvidia",
        "mthreads",
        "hygon",
        "thead",
        "metax",
        "ascend",
    ):
        pytest.skip(f"moe_unpermute does not support {gems.vendor_name}")
    if gems.device == "cpu" or not gems.runtime.torch_device_fn.is_available():
        pytest.fail(
            f"moe_unpermute requires an available {gems.vendor_name} accelerator",
            pytrace=False,
        )


@pytest.fixture(scope="module")
def require_quantize_and_insert_k_cache_accelerator():
    import flaggems_vllm as gems
    from baseline.quantize_and_insert_k_cache import SUPPORTED_VENDORS

    if gems.vendor_name not in SUPPORTED_VENDORS:
        pytest.skip(f"quantize_and_insert_k_cache does not support {gems.vendor_name}")
    if not gems.runtime.torch_device_fn.is_available() or gems.device == "cpu":
        pytest.fail(
            f"quantize_and_insert_k_cache requires an available {gems.vendor_name} accelerator"
        )
    if gems.vendor_name == "mthreads":
        _require_musa_vllm()
    elif gems.vendor_name == "thead":
        _require_thead_vllm()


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
