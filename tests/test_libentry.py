# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import hashlib
from unittest.mock import call, patch

import pytest
import torch
import triton
from triton import language as tl

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner

pytestmark = [
    pytest.mark.libentry,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@triton.jit
def _scale_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(y_ptr + offsets, x * 2.0, mask=mask)


def _launch(entry, **options):
    x = torch.randn(256, device=flaggems_vllm.device)
    y = torch.empty_like(x)
    entry[(1,)](x, y, 256, BLOCK=256, **options)
    torch.testing.assert_close(y, x * 2.0)
    return x, y


def _entries(entry):
    return entry.kernel_cache[torch_device_fn.current_device()]


@pytest.mark.parametrize("cache_binding", [False, True])
def test_compile_options_get_separate_entries(cache_binding):
    """A launch must run a kernel built with the options it asked for."""
    entry = libentry(cache_binding=cache_binding)(_scale_kernel)

    for num_stages in (2, 5):
        _launch(entry, num_stages=num_stages)

    built = sorted(
        kernel.metadata.num_stages for kernel, *_ in _entries(entry).values()
    )
    assert built == [2, 5]


def test_repeated_launch_reuses_its_entry():
    entry = libentry()(_scale_kernel)

    for _ in range(3):
        _launch(entry, num_warps=4, num_stages=2)

    assert len(_entries(entry)) == 1


@pytest.mark.parametrize("cache_binding", [False, True])
def test_cached_launch_binds_positional_and_keyword_arguments(cache_binding):
    entry = libentry(cache_binding=cache_binding)(_scale_kernel)
    _launch(entry)
    x = torch.arange(256, dtype=torch.float32, device=flaggems_vllm.device)
    y = torch.empty_like(x)
    for args, kwargs in [
        ((x,), {"n": 256, "y_ptr": y, "BLOCK": 256}),
        ((), {"BLOCK": 256, "y_ptr": y, "n": 256, "x_ptr": x}),
    ]:
        y.fill_(float("nan"))
        entry[(1,)](*args, **kwargs)
        torch.testing.assert_close(y, x * 2.0)
        assert len(_entries(entry)) == 1


@pytest.mark.parametrize("cache_binding", [False, True])
def test_cached_launch_distinguishes_dtype_and_alignment(cache_binding):
    entry = libentry(cache_binding=cache_binding)(_scale_kernel)
    for index, (dtype, offset) in enumerate(
        [(torch.float32, 0), (torch.float16, 0), (torch.float16, 1)], start=1
    ):
        x = torch.randn(257, device=flaggems_vllm.device, dtype=dtype)[offset:][:256]
        y = torch.empty_like(x)
        assert (x.data_ptr() % entry.divisibility == 0) == (offset == 0)
        for _ in range(2):
            entry[(1,)](x, y, 256, BLOCK=256)
            torch.testing.assert_close(y, x * 2.0)
            assert len(_entries(entry)) == index


@pytest.mark.skipif(flaggems_vllm.vendor_name != "hygon", reason="HCU specialization")
def test_hcu_tensor_specialization_is_evaluated_per_argument(monkeypatch):
    from triton.backends.hcu.compiler import HIPBackend

    if not hasattr(HIPBackend, "get_tensor_specialization"):
        pytest.skip("HCU compiler does not expose tensor specialization")
    entry = libentry()(_scale_kernel)
    x = torch.empty(16, device=flaggems_vllm.device)
    y = torch.empty_like(x)
    # Both tensors have the same dtype and alignment. Only the backend's
    # specialization distinguishes them here.
    monkeypatch.setattr(HIPBackend, "get_tensor_specialization", lambda arg: arg is x)
    assert entry.key([x], [], []) != entry.key([y], [], [])


@pytest.mark.parametrize("cache_binding", [False, True])
def test_failed_model_identity_is_rechecked_only_on_entry_miss(
    monkeypatch, cache_binding
):
    from flaggems_vllm.flagtune.inference import cost_model

    # This exercises the AUTO fuse without downloading a model.
    pytest.importorskip("triton.flagtune")
    for name in ("USE_FLAGTUNE", "USE_FLAGTUNE_COST_MODEL", "FLAGTUNE_INCLUDE"):
        monkeypatch.delenv(name, raising=False)
    tuner = libtuner(
        configs=[triton.Config({"BLOCK": 256})],
        key=["n"],
        flagtune_op_name="test_scale",
        flagtune_op_id="tests/scale",
        flagtune_variant="general",
    )(_scale_kernel)
    entry = libentry(cache_binding=cache_binding)(tuner)
    x = torch.randn(256, device=flaggems_vllm.device)
    y = torch.empty_like(x)
    key = cost_model.failure_key(tuner, {"x_ptr": x, "y_ptr": y, "n": 256})
    monkeypatch.setattr(cost_model, "_COST_MODEL_DISABLED_OPS", {key})
    key_lookup = patch.object(cost_model, "failure_key", wraps=cost_model.failure_key)
    fuse_lookup = patch.object(
        cost_model, "is_auto_disabled", wraps=cost_model.is_auto_disabled
    )
    with key_lookup as lookup, fuse_lookup as check:
        for expected_checks in (2, 1):
            y.fill_(float("nan"))
            entry[(1,)](x, y, 256)
            assert lookup.call_count == expected_checks
            assert check.call_args_list == [call(*key)] * expected_checks
            lookup.reset_mock()
            check.reset_mock()
            torch.testing.assert_close(y, x * 2.0)
            assert len(_entries(entry)) == 1


def test_entry_is_independent_of_option_order():
    entry = libentry()(_scale_kernel)

    _launch(entry, num_warps=4, num_stages=2)
    _launch(entry, num_stages=2, num_warps=4)

    assert len(_entries(entry)) == 1


def test_grid_does_not_split_entries():
    """`grid` steers the launch, not the build."""
    entry = libentry()(_scale_kernel)
    x = torch.randn(512, device=flaggems_vllm.device)
    y = torch.empty_like(x)

    for grid in ((1,), (2,)):
        entry[grid](x, y, 256, BLOCK=256, num_warps=4)

    assert len(_entries(entry)) == 1


def test_key_rebuilds_an_option_free_entry():
    """Callers outside this module index `kernel_cache` with `key`."""
    entry = libentry()(_scale_kernel)

    x, y = _launch(entry)

    assert entry.key([x, y, 256], [], [256]) in _entries(entry)


def test_key_with_options_rebuilds_an_entry():
    entry = libentry()(_scale_kernel)
    options = {"num_warps": 4}

    x, y = _launch(entry, **options)

    entry_key = entry.key([x, y, 256], [], [256])
    assert entry_key not in _entries(entry)
    assert entry_key + entry._launch_options_key(options) in _entries(entry)


@triton.jit
def _copy_descriptor_tile(src, dst, bucket):
    tile = src.load([0, 0])
    offsets = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
    tl.store(dst + offsets, tile + bucket[0])


@pytest.mark.skipif(flaggems_vllm.vendor_name != "nvidia", reason="NVIDIA TMA")
def test_cached_binding_rebinds_descriptor_and_tuple():
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("TMA requires SM90 or newer")
    descriptor = pytest.importorskip("triton.tools.tensor_descriptor").TensorDescriptor
    entry = libentry(cache_binding=True)(_copy_descriptor_tile)
    if entry._binding_plans is None:
        pytest.skip("Requires the full-argument Triton launch ABI")
    results = []
    for value, (width, bucket, count) in enumerate(
        [(16, (1, 0), 1), (16, (1, 0), 1), (32, (1, 0), 2), (32, (2, 0), 3)]
    ):
        x = torch.full(
            (16, width), value, device=flaggems_vllm.device, dtype=torch.bfloat16
        )
        y = torch.empty_like(x[:, :16], memory_format=torch.contiguous_format)
        src = descriptor(x, list(x.shape), list(x.stride()), [16, 16])
        entry[(1,)](src, y, bucket=bucket)
        results.append((y, x[:, :16] + bucket[0]))
        assert len(_entries(entry)) == count
    assert len(entry._binding_plans) == 1
    for output, expected in results:
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


def _tuner(cache_version=None):
    configs = [triton.Config({"BLOCK": 128}), triton.Config({"BLOCK": 256})]
    return libtuner(configs=configs, key=["n"], cache_version=cache_version)(
        _scale_kernel
    )


def test_unversioned_tuner_keeps_its_table_name():
    """Tuning tables written before `cache_version` existed must stay valid."""
    tuner = _tuner()

    legacy_hash = hashlib.md5(
        f"{tuner.cache_key}{tuner.configs_hash}".encode("utf-8")
    ).hexdigest()[:32]
    assert tuner.kernel_hash == legacy_hash


def test_cache_version_names_a_separate_table():
    """`prune_configs_by` runs only on a cache miss, so a changed pruning rule
    needs a new table or shapes tuned under the old rule keep their result."""
    unversioned, first, second = _tuner(), _tuner("v1"), _tuner("v2")

    assert first.config_table_name != unversioned.config_table_name
    assert first.config_table_name != second.config_table_name
    # The same version names the same table, so a restart still finds it.
    assert _tuner("v1").config_table_name == first.config_table_name
