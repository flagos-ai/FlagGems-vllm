# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-side tests for FlagTree option discovery and launch eligibility."""

import subprocess
from dataclasses import dataclass
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import triton

from flaggems_vllm import runtime
from flaggems_vllm.utils import triton_version_utils as utils

PROBE_ERRORS = (
    RuntimeError,
    KeyError,
    AttributeError,
    ImportError,
    TypeError,
    ValueError,
    AssertionError,
    OSError,
    OverflowError,
    subprocess.SubprocessError,
)


@dataclass(frozen=True)
class Target:
    backend: str
    arch: object = 90


@dataclass
class PlainOptions:
    num_stages: int = 3


@dataclass
class PipelineOptions(PlainOptions):
    pipeline_merge_loads: str = "all"
    pipeline_index_prefetch: bool = True


@pytest.fixture(autouse=True)
def backend(monkeypatch):
    monkeypatch.delenv("FLAGTREE_PIPELINE_ENHANCE", raising=False)
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    monkeypatch.setattr(triton, "knobs", SimpleNamespace(), raising=False)
    monkeypatch.setattr(utils, "_PIPELINE_OPTION_NAMES_CACHE", {})
    monkeypatch.setattr(utils, "_MAX_SHARED_MEM_CACHE", {})
    monkeypatch.setattr(runtime, "device", SimpleNamespace(vendor_name="nvidia"))
    monkeypatch.setattr(
        runtime,
        "torch_device_fn",
        SimpleNamespace(
            current_device=Mock(return_value=2),
            get_device_capability=Mock(return_value=(9, 0)),
            get_device_properties=Mock(
                return_value=SimpleNamespace(multi_processor_count=80)
            ),
        ),
    )
    active = SimpleNamespace(
        get_current_target=Mock(return_value=Target("cuda", 90)),
        utils=SimpleNamespace(
            get_device_properties=Mock(return_value={"max_shared_mem": 232448})
        ),
    )
    monkeypatch.setattr(
        import_module("triton.runtime.driver"), "driver", SimpleNamespace(active=active)
    )
    compiler = SimpleNamespace(parse_options=Mock(return_value=PipelineOptions()))
    monkeypatch.setattr(
        import_module("triton.compiler.compiler"),
        "make_backend",
        lambda target: compiler,
    )
    return active, compiler


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, True),
        ("", False),
        ("0", False),
        ("no", False),
        ("n", False),
        ("FALSE", False),
        ("off", False),
        ("1", True),
        ("y", True),
        ("Y", True),
        ("yes", True),
        ("YES", True),
        ("True", True),
        ("ON", True),
    ],
)
def test_pipeline_enhance_enabled(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", value)
    assert utils.pipeline_enhance_enabled() is expected


def test_pipeline_knob_override(monkeypatch, backend):
    active, _ = backend
    triton.knobs.hcu = SimpleNamespace(pipeline_enhance=True)
    triton.knobs.nvidia = SimpleNamespace(pipeline_enhance=False)
    triton.knobs.ppu = SimpleNamespace(pipeline_enhance=False)
    monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", "1")
    assert not utils.pipeline_enhance_enabled()
    assert utils.pipeline_options(pipeline_merge_loads="off") == {}

    # T-Head PPU uses GPUTarget("cuda", ...) with vendor_name == "thead".
    runtime.device.vendor_name = "thead"
    triton.knobs.nvidia.pipeline_enhance = True
    assert not utils.pipeline_enhance_enabled()
    triton.knobs.ppu.pipeline_enhance = True
    monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", "0")
    assert utils.pipeline_enhance_enabled()

    # Hygon HIP uses knobs.hcu.
    runtime.device.vendor_name = "hygon"
    active.get_current_target.return_value = Target("hip", "gfx936")
    monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", "0")
    assert utils.pipeline_enhance_enabled()

    # Unrelated target does not inherit nvidia/hcu/ppu overrides.
    runtime.device.vendor_name = "metax"
    active.get_current_target.return_value = Target("maca", 550)
    assert not utils.pipeline_enhance_enabled()


def test_hip_use_async_copy_enabled(monkeypatch):
    assert not utils.hip_use_async_copy_enabled()
    for value in ("", "0", "no", "n", "false", "off"):
        monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", value)
        assert not utils.hip_use_async_copy_enabled()
    for value in ("1", "y", "Y", "yes", "YES", "true", "ON"):
        monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", value)
        assert utils.hip_use_async_copy_enabled()

    # Vendor-specific knob dispatch: amd ignores hcu knob, hygon ignores amd knob.
    triton.knobs.hcu = SimpleNamespace(use_async_copy=True)
    triton.knobs.amd = SimpleNamespace(use_async_copy=False)
    runtime.device.vendor_name = "amd"
    assert not utils.hip_use_async_copy_enabled()
    runtime.device.vendor_name = "hygon"
    monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", "0")
    assert utils.hip_use_async_copy_enabled()
    triton.knobs.hcu.use_async_copy = False
    monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", "yes")
    assert not utils.hip_use_async_copy_enabled()


def test_pipeline_options_runtime_switch(monkeypatch, backend):
    _, compiler = backend
    options = {"pipeline_merge_loads": "off", "pipeline_unknown": True, "num_stages": 5}
    monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", "0")
    assert utils.pipeline_options(**options) == {}
    assert not utils.pipeline_tuning_applies("pipeline_merge_loads")
    compiler.parse_options.assert_not_called()
    monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", "1")
    assert utils.pipeline_options(**options) == {"pipeline_merge_loads": "off"}
    assert utils.has_pipeline_options()
    assert utils.has_pipeline_options("pipeline_merge_loads", "pipeline_index_prefetch")
    assert not utils.has_pipeline_options("pipeline_merge_loads", "pipeline_unknown")
    assert not utils.pipeline_tuning_applies("pipeline_unknown")
    compiler.parse_options.assert_called_once_with({})


@pytest.mark.parametrize("error", PROBE_ERRORS)
def test_pipeline_probe_retries_after_driver_failure(backend, error):
    active, compiler = backend
    failing = True

    def get_target():
        if failing:
            raise error()
        return Target("cuda", 90)

    active.get_current_target.side_effect = get_target
    assert utils.pipeline_options(pipeline_merge_loads="any") == {}
    assert not utils.has_pipeline_options()
    failing = False
    assert utils.pipeline_options(pipeline_merge_loads="any") == {
        "pipeline_merge_loads": "any"
    }
    assert utils.has_pipeline_options()
    compiler.parse_options.assert_called_once_with({})


def test_pipeline_probe_tracks_target_and_skips_unhashable_cache(backend):
    active, compiler = backend
    compiler.parse_options.side_effect = [
        RuntimeError(),
        PipelineOptions(),
        PlainOptions(),
        PipelineOptions(),
        PlainOptions(),
    ]
    assert not utils.has_pipeline_options()
    assert utils.has_pipeline_options("pipeline_merge_loads")
    active.get_current_target.return_value = Target("cuda", 80)
    assert not utils.has_pipeline_options()
    assert utils.pipeline_options(pipeline_merge_loads="any") == {}
    active.get_current_target.return_value = Target("cuda", 90)
    assert utils.has_pipeline_options()
    active.get_current_target.return_value = SimpleNamespace(backend="hip", arch=936)
    assert utils.has_pipeline_options()
    assert not utils.has_pipeline_options()
    assert compiler.parse_options.call_count == 5


@pytest.mark.parametrize(
    "failure",
    [error() for error in PROBE_ERRORS]
    + [
        subprocess.CalledProcessError(1, ["nvidia-smi"]),
        {},
        {"max_shared_mem": None},
        {"max_shared_mem": True},
        {"max_shared_mem": False},
        {"max_shared_mem": 65536.5},
        {"max_shared_mem": "bad"},
        {"max_shared_mem": 0},
        {"max_shared_mem": -1},
    ],
)
def test_max_shared_memory_retries_invalid_results(backend, failure):
    active, _ = backend
    probe = active.utils.get_device_properties
    probe.side_effect = [
        failure,
        {"max_shared_mem": "65536"},
        {"max_shared_mem": 232448},
    ]
    assert utils.max_shared_memory_bytes(0) is None
    assert utils.max_shared_memory_bytes(0) == 65536
    assert utils.max_shared_memory_bytes(0) == 65536
    assert utils.max_shared_memory_bytes(1) == 232448
    assert probe.call_count == 3


def test_max_shared_memory_rejects_bad_indices_and_invalidates_on_driver_switch(
    monkeypatch, backend
):
    active, _ = backend
    for bad_index in (True, False, -1, "0", None):
        assert utils.max_shared_memory_bytes(bad_index) is None
    active.utils.get_device_properties.assert_not_called()

    assert utils.max_shared_memory_bytes(0) == 232448
    assert utils.max_shared_memory_bytes(0) == 232448
    active.utils.get_device_properties.assert_called_once_with(0)

    # Replacing driver.active must invalidate cached limits.
    new_active = SimpleNamespace(
        get_current_target=Mock(return_value=Target("hip", "gfx936")),
        utils=SimpleNamespace(
            get_device_properties=Mock(return_value={"max_shared_mem": 65536})
        ),
    )
    monkeypatch.setattr(
        import_module("triton.runtime.driver"),
        "driver",
        SimpleNamespace(active=new_active),
    )
    assert utils.max_shared_memory_bytes(0) == 65536
    new_active.utils.get_device_properties.assert_called_once_with(0)


def test_device_index_resolution(backend):
    active, _ = backend
    for device in (2, "cuda:2", torch.device("cuda:2"), "cuda", None):
        assert utils.device_max_shared_memory_bytes(device) == 232448
    active.utils.get_device_properties.assert_called_once_with(2)
    assert runtime.torch_device_fn.current_device.call_count == 2
    for device in (
        True,
        False,
        -1,
        "cpu",
        "cpu:0",
        torch.device("cpu"),
        "meta",
        "invalid-device",
        object(),
    ):
        assert utils.device_max_shared_memory_bytes(device) is None
    runtime.torch_device_fn.current_device.return_value = False
    assert utils.device_max_shared_memory_bytes() is None
    runtime.torch_device_fn.current_device.return_value = -1
    assert utils.device_max_shared_memory_bytes() is None


@pytest.mark.parametrize("error", PROBE_ERRORS)
def test_current_device_query_failure(error):
    runtime.torch_device_fn.current_device.side_effect = error
    assert utils.device_max_shared_memory_bytes() is None


@pytest.mark.parametrize(
    "vendor,target,arch,capability,limit,expected",
    [
        ("nvidia", "cuda", 90, (9, 0), 232448, True),
        ("nvidia", "cuda", 100, (10, 0), 166000, True),
        ("nvidia", "cuda", 90, (9, 0), 101376, False),
        ("nvidia", "cuda", 90, (9, 0), 65537, False),
        ("nvidia", "cuda", 90, (9, 0), None, False),
        ("nvidia", "cuda", 90, (9, 0), 65536, False),
        ("nvidia", "cuda", 90, (9, 0), 32768, False),
        ("nvidia", "cuda", 80, (9, 0), 232448, False),
        ("nvidia", "cuda", 90, (8, 0), 232448, False),
        ("nvidia", "cuda", True, (9, 0), 232448, False),
        ("nvidia", "hip", 90, (9, 0), 232448, False),
        ("hygon", "hip", "gfx936", (9, 0), 65536, False),
        ("thead", "cuda", 90, (9, 0), 232448, False),
        ("metax", "maca", 550, (9, 0), 131072, False),
        ("metax", "cuda", 90, (9, 0), 232448, False),
    ],
)
def test_pipeline_tuning_applies(
    monkeypatch, backend, vendor, target, arch, capability, limit, expected
):
    active, _ = backend
    monkeypatch.setenv("FLAGTREE_PIPELINE_ENHANCE", "1")
    runtime.device.vendor_name = vendor
    runtime.torch_device_fn.get_device_capability.return_value = capability
    active.get_current_target.return_value = Target(target, arch)
    active.utils.get_device_properties.return_value = {"max_shared_mem": limit}
    assert utils.pipeline_tuning_applies("pipeline_merge_loads", device=3) is expected
    if expected:
        runtime.torch_device_fn.get_device_capability.assert_called_once_with(3)
        active.utils.get_device_properties.assert_called_once_with(3)


def test_pipeline_tuning_fails_closed_on_capability_error():
    runtime.torch_device_fn.get_device_capability.side_effect = RuntimeError
    assert not utils.pipeline_tuning_applies("pipeline_merge_loads")


def test_pipeline_tuning_fails_closed_without_vendor(monkeypatch):
    monkeypatch.setattr(runtime, "device", SimpleNamespace())
    assert not utils.pipeline_tuning_applies("pipeline_merge_loads")


def test_sparse_attention_pipeline_gate(monkeypatch, backend):
    active, _ = backend
    sparse = import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.ops.sparse_attention"
    )
    monkeypatch.setattr(sparse, "torch_device_fn", runtime.torch_device_fn)
    assert sparse._pipeline_launch_options(32, 32, 256, 0) == {"num_stages": 2}
    assert sparse._pipeline_launch_options(32, 32, 512, 0) == {
        "pipeline_index_prefetch": False
    }
    active.utils.get_device_properties.return_value = {"max_shared_mem": 65536}
    assert sparse._pipeline_launch_options(32, 32, 256, 1) == {}
    runtime.device.vendor_name = "metax"
    assert sparse._pipeline_launch_options(32, 32, 512, 0) == {}
