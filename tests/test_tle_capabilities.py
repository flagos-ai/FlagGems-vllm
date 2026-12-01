# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import sys
from importlib import import_module, util
from types import ModuleType, SimpleNamespace

import pytest
import torch

from flaggems_vllm.utils.tle_capabilities import (
    supports_sparse_mla_tle,
    supports_topk_tle,
)


def _language():
    def api(*args, **kwargs):
        raise AssertionError("capability check executed an optional API")

    return SimpleNamespace(
        cumsum=api,
        pipe=api,
        gpu=SimpleNamespace(
            alloc=api, local_ptr=api, copy=api, warp_specialize=api, smem=object()
        ),
    )


@pytest.mark.parametrize(
    "predicate,missing",
    [
        (supports_topk_tle, "cumsum"),
        (supports_topk_tle, "gpu"),
        (supports_topk_tle, "gpu.alloc"),
        (supports_topk_tle, "gpu.local_ptr"),
        (supports_topk_tle, "gpu.smem"),
        (supports_sparse_mla_tle, "pipe"),
        (supports_sparse_mla_tle, "gpu"),
        (supports_sparse_mla_tle, "gpu.alloc"),
        (supports_sparse_mla_tle, "gpu.local_ptr"),
        (supports_sparse_mla_tle, "gpu.copy"),
        (supports_sparse_mla_tle, "gpu.warp_specialize"),
        (supports_sparse_mla_tle, "gpu.smem"),
    ],
)
def test_missing_used_api_rejects_tle_without_mutation(predicate, missing):
    language = _language()
    assert predicate(language)
    owner, _, attr = missing.rpartition(".")
    target = language.gpu if owner else language
    delattr(target, attr)
    before = vars(target).copy()
    assert not predicate(language)
    assert vars(target) == before


@pytest.mark.parametrize("predicate", [supports_topk_tle, supports_sparse_mla_tle])
def test_optional_language_absence(predicate):
    assert not predicate(None)


@pytest.mark.parametrize("attr", ["cumsum", "pipe"])
def test_non_callable_api_rejects_only_its_consumer(attr):
    language = _language()
    setattr(language, attr, object())
    assert supports_topk_tle(language) is (attr != "cumsum")
    assert supports_sparse_mla_tle(language) is (attr != "pipe")


@pytest.fixture(params=["prefill", "decode"])
def load_topk_module(request, monkeypatch):
    """Import fresh JIT functions without changing the already loaded operators."""
    original = import_module(f"flaggems_vllm.ops.top_k_per_row_{request.param}")
    version_utils = import_module("flaggems_vllm.utils.triton_version_utils")
    experimental = import_module("triton.experimental")
    monkeypatch.setattr(version_utils, "has_triton_tle", lambda *args: True)
    monkeypatch.setenv("FLAGGEMS_FORCE_TLE", "1")

    def load(language):
        package = ModuleType("triton.experimental.tle")
        package.language = language
        spec = util.spec_from_file_location(
            f"{original.__name__}_test", original.__file__
        )
        module = util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        # Keep the fake capabilities local to this operator import. The Triton
        # compiler itself imports the real TLE language when lowering tl.range.
        with monkeypatch.context() as import_patch:
            import_patch.setattr(experimental, "tle", package, raising=False)
            import_patch.setitem(sys.modules, package.__name__, package)
            import_patch.setitem(sys.modules, f"{package.__name__}.language", language)
            spec.loader.exec_module(module)
        return module

    return request.param, load


@pytest.mark.parametrize(
    "missing,non_callable",
    [
        (name, False)
        for name in ("cumsum", "gpu", "gpu.alloc", "gpu.local_ptr", "gpu.smem")
    ]
    + [(name, True) for name in ("cumsum", "gpu.alloc", "gpu.local_ptr")],
)
def test_incomplete_tle_does_not_break_non_tle_cache_key(
    load_topk_module, missing, non_callable
):
    phase, load = load_topk_module
    language = _language()
    owner, _, attr = missing.rpartition(".")
    target = language.gpu if owner else language
    if non_callable:
        setattr(target, attr, None)
    else:
        delattr(target, attr)
    before = vars(target).copy()
    module = load(language)
    assert module.HAS_TLE is False
    # Exercise Triton's real dependency walk, including disabled constexpr branches.
    assert getattr(module, f"non_tle_top_k_per_row_{phase}").cache_key
    assert module.tle is None
    assert vars(target) == before


def test_complete_tle_remains_enabled(load_topk_module):
    _, load = load_topk_module
    language = _language()
    module = load(language)
    assert module.HAS_TLE is True
    assert module.tle is language


def test_attn_res_missing_tle_load_uses_non_tle_cache_key(monkeypatch):
    original = import_module("flaggems_vllm.ops.attn_res")
    version_utils = import_module("flaggems_vllm.utils.triton_version_utils")
    experimental = import_module("triton.experimental")
    language = _language()
    package = ModuleType("triton.experimental.tle")
    package.language = language
    spec = util.spec_from_file_location(f"{original.__name__}_test", original.__file__)
    module = util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setattr(version_utils, "_triton_version_at_least", lambda *args: True)

    with monkeypatch.context() as import_patch:
        import_patch.setattr(experimental, "tle", package, raising=False)
        import_patch.setitem(sys.modules, package.__name__, package)
        import_patch.setitem(sys.modules, f"{package.__name__}.language", language)
        spec.loader.exec_module(module)

    assert module._HAS_TLE_LOAD is False
    assert module.tle is None
    assert module._attn_res_post_kernel.cache_key


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_incomplete_tle_topk_matches_reference(load_topk_module):
    phase, load = load_topk_module
    language = _language()
    del language.gpu.alloc
    module = load(language)
    rows, vocab, top_k = 2, 4096, 32
    logits = torch.randn(rows, vocab, device="cuda")
    indices = torch.full((rows, top_k), -1, device="cuda", dtype=torch.int32)
    if phase == "prefill":
        starts, ends = [0, 17], [vocab, 4001]
        module.top_k_per_row_prefill(
            logits,
            torch.tensor(starts, device="cuda", dtype=torch.int32),
            torch.tensor(ends, device="cuda", dtype=torch.int32),
            indices,
            rows,
            *logits.stride(),
            top_k,
        )
    else:
        starts, ends = [0, 0], [4000, 4001]
        module.top_k_per_row_decode(
            logits,
            2,
            torch.tensor([4001], device="cuda", dtype=torch.int32),
            indices,
            rows,
            *logits.stride(),
            top_k,
        )
    for row, (start, end) in enumerate(zip(starts, ends)):
        selected = indices[row].long()
        assert torch.all((selected >= 0) & (selected < end - start))
        assert selected.unique().numel() == top_k
        actual = logits[row, start + selected].sort(descending=True).values
        expected = logits[row, start:end].topk(top_k).values
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _fake_tle(monkeypatch, **attrs):
    """Replace ``triton.experimental.tle`` and ``.language`` for one test."""
    experimental = import_module("triton.experimental")
    package = ModuleType("triton.experimental.tle")
    package.language = SimpleNamespace(range=object())
    package.is_tle_supported = lambda primitives: True
    for name, value in attrs.items():
        setattr(package, name, value)
    monkeypatch.setattr(experimental, "tle", package, raising=False)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, f"{package.__name__}.language", package.language)
    return package


def _uncached(name):
    """The function behind its lru_cache, so each case sees its own TLE."""
    return getattr(
        import_module("flaggems_vllm.utils.triton_version_utils"), name
    ).__wrapped__


@pytest.mark.parametrize(
    "attrs,expected",
    [
        # A FlagTree that predates reorder=k has the keyword but no query.
        ({}, False),
        ({"is_range_reorder_supported": lambda: False}, False),
        ({"is_range_reorder_supported": lambda: True}, True),
        ({"is_range_reorder_supported": None}, False),
        # tle.range must be in the whitelist of the backend the kernel routes to.
        (
            {
                "is_range_reorder_supported": lambda: True,
                "is_tle_supported": lambda p: False,
            },
            False,
        ),
        ({"is_range_reorder_supported": lambda: True, "is_tle_supported": None}, False),
    ],
)
def test_range_reorder_follows_the_flagtree_query(monkeypatch, attrs, expected):
    _fake_tle(monkeypatch, **attrs)
    assert _uncached("has_tle_range_reorder")(0, 0, 0) is expected


def test_range_reorder_query_errors_read_as_unsupported(monkeypatch):
    def broken():
        raise RuntimeError("broken capability query")

    _fake_tle(monkeypatch, is_range_reorder_supported=broken)
    assert _uncached("has_tle_range_reorder")(0, 0, 0) is False


def test_range_reorder_needs_the_minimum_version(monkeypatch):
    _fake_tle(monkeypatch, is_range_reorder_supported=lambda: True)
    version_utils = import_module("flaggems_vllm.utils.triton_version_utils")
    monkeypatch.setattr(version_utils.triton, "__version__", "3.5.0")
    assert _uncached("has_tle_range_reorder")(3, 6, 0) is False
    monkeypatch.setattr(version_utils.triton, "__version__", "3.6.0+flagtree")
    assert _uncached("has_tle_range_reorder")(3, 6, 0) is True


def test_range_reorder_without_the_tle_package_is_unsupported(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton.experimental.tle", None)
    assert _uncached("has_tle_range_reorder")(0, 0, 0) is False


@pytest.mark.parametrize("supported", [False, True])
def test_range_reorder_language_is_only_handed_out_when_supported(
    monkeypatch, supported
):
    package = _fake_tle(monkeypatch, is_range_reorder_supported=lambda: supported)
    version_utils = import_module("flaggems_vllm.utils.triton_version_utils")
    monkeypatch.setattr(version_utils, "has_tle_range_reorder", lambda *a: supported)
    language = version_utils.tle_range_reorder_language(3, 6, 0)
    assert language is (package.language if supported else None)
