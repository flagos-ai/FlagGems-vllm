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

"""Regression tests for optional vendor features during package import."""

import sys
from importlib import import_module, util
from types import ModuleType, SimpleNamespace

import pytest
import triton

import flaggems_vllm


def test_cambricon_core_count_is_lazy(monkeypatch):
    backend = import_module("flaggems_vllm.runtime.backend._cambricon")
    if flaggems_vllm.vendor_name == "cambricon":
        from flag_gems.runtime.backend._cambricon.utils import TOTAL_CORE_NUM

        assert backend.TOTAL_CORE_NUM == TOTAL_CORE_NUM > 0

    # Even a host without torch_mlu must be able to import the descriptor.
    monkeypatch.setitem(sys.modules, "flag_gems.runtime.backend._cambricon.utils", None)
    spec = util.spec_from_file_location("_test_cambricon", backend.__file__)
    descriptor = util.module_from_spec(spec)
    spec.loader.exec_module(descriptor)
    assert descriptor.vendor_info.vendor_name == "cambricon"
    with pytest.raises(AttributeError):
        getattr(descriptor, "unknown_property")
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.runtime.backend._cambricon.utils",
        SimpleNamespace(TOTAL_CORE_NUM=17),
    )
    assert descriptor.TOTAL_CORE_NUM == 17


def test_ascend_lazy_tensorview_probe(monkeypatch):
    tv = import_module("flaggems_vllm.runtime.backend._ascend.tensorview")
    monkeypatch.setattr(tv, "device", SimpleNamespace(vendor_name="ascend"))
    monkeypatch.delenv("FLAGGEMS_ASCEND_TENSORVIEW", raising=False)

    # Some FlagTree versions raise RuntimeError for a missing backend primitive.
    def unavailable(name):
        if name == "make_partition_view":
            raise RuntimeError("missing backend primitive")
        raise AttributeError(name)

    parent = triton
    for part in ("experimental", "tle", "language", "dsa", "ascend"):
        module = ModuleType(f"{parent.__name__}.{part}")
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setitem(vars(parent), part, module)
        parent = module
    parent.UB = object()
    tle = triton.experimental.tle
    tle.__getattr__ = unavailable
    for name in tv._REQUIRED_TLE:
        if name != "make_partition_view":
            setattr(tle, name, lambda **kwargs: None)
    result, reason = tv._probe_tensorview()
    assert result is None
    assert "make_partition_view" in reason
    tle.make_partition_view = lambda **kwargs: None
    assert tv._probe_tensorview() == (tle, None)


@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend raw TLE")
@pytest.mark.parametrize("missing", ["cann", "other"])
def test_ascend_quantize_missing_dialect(monkeypatch, missing):
    tle = pytest.importorskip("triton.experimental.tle")
    raw = pytest.importorskip("triton.experimental.tle.raw")
    pytest.importorskip("triton.experimental.tle.language.raw")
    op = import_module("flaggems_vllm.runtime.backend._ascend.ops.per_token_quant_int8")

    def dialect(**kwargs):
        assert kwargs["name"] == "cann"
        raise KeyError(missing)

    monkeypatch.setitem(vars(tle), "dsa", SimpleNamespace(ascend=SimpleNamespace(UB=1)))
    monkeypatch.setattr(raw, "dialect", dialect)
    spec = util.spec_from_file_location("_test_quantize", op.__file__)
    fresh = util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, fresh)
    if missing != "cann":
        with pytest.raises(KeyError, match=missing):
            spec.loader.exec_module(fresh)
        return
    spec.loader.exec_module(fresh)
    assert fresh._HAS_RAW_QUANTIZE is False
    assert not fresh._supports_row_tiles(None)
