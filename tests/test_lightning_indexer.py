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

"""Accuracy and regression tests for dual-platform TND LightningIndexer."""

from __future__ import annotations

import builtins
import importlib
import itertools
import math
import sys

import pytest
import torch

import flaggems_vllm
from tests import conftest as test_config
from tests.lightning_indexer_hygon_utils import (
    CASES_30,
    _paged_inputs,
    assert_index_multisets_equal,
    build_case_inputs,
    pytorch_indexer,
)
from tests.lightning_indexer_utils import CASES as ASCEND_LEGACY_CASES
from tests.lightning_indexer_utils import (
    HAS_VLLM_ASCEND_REFERENCE,
    QUICK_CASE_IDS,
    get_reference,
    is_torch_fallback_feasible,
)
from tests.lightning_indexer_utils import make_inputs as make_ascend_legacy_inputs

_requires_hygon = pytest.mark.skipif(
    flaggems_vllm.vendor_name not in {"hygon", "enflame"}, reason="requires Hygon"
)
_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
_IS_DUAL_VENDOR = flaggems_vllm.vendor_name in {"ascend", "hygon"}
_LIGHTNING_INDEXER = getattr(flaggems_vllm, "lightning_indexer", None)

try:
    _ASCEND_MODULE = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.lightning_indexer"
    )
except ImportError:
    _ASCEND_MODULE = None


@pytest.mark.lightning_indexer
@pytest.mark.skipif(
    not _IS_ASCEND and flaggems_vllm.vendor_name != "enflame",
    reason="requires an Ascend NPU",
)
@pytest.mark.parametrize("case", ASCEND_LEGACY_CASES, ids=lambda case: case.case_id)
@torch.inference_mode()
def test_lightning_indexer_matches_reference(case):
    if test_config.QUICK_MODE and case.case_id not in QUICK_CASE_IDS:
        pytest.skip("excluded by --quick")
    if not HAS_VLLM_ASCEND_REFERENCE and not is_torch_fallback_feasible(case):
        pytest.skip("long prefill Torch fallback is intentionally bounded")
    assert callable(_LIGHTNING_INDEXER)

    values = make_ascend_legacy_inputs(case, flaggems_vllm.device)
    reference, _ = get_reference()
    expected = reference(**values)
    actual = _LIGHTNING_INDEXER(**values)
    if flaggems_vllm.vendor_name == "enflame":
        flaggems_vllm.runtime.torch_device_fn.synchronize()
    else:
        torch.npu.synchronize()
    assert_index_multisets_equal(actual, expected, inputs_dict=values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
def test_lightning_indexer_requires_tle_toolchain(monkeypatch):
    vendor = flaggems_vllm.vendor_name
    backend = importlib.import_module(
        f"flaggems_vllm.runtime.backend._{vendor}.ops.lightning_indexer"
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")

    if vendor == "ascend":
        for attr in ("al", "libdevice", "tle", "pipe", "_TLE_IMPORT_ERROR"):
            monkeypatch.setattr(backend, attr, None)
    else:
        for attr in ("_hcu_tle", "_TLE_IMPORT_ERROR"):
            monkeypatch.setattr(backend, attr, None)

    for name in list(sys.modules):
        if name == "triton.experimental.tle" or name.startswith(
            "triton.experimental.tle."
        ):
            monkeypatch.delitem(sys.modules, name, raising=False)

    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "triton.experimental.tle" or name.startswith(
            "triton.experimental.tle."
        ):
            raise ModuleNotFoundError(f"No module named '{name}'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    values = _paged_inputs((1,), (513,), 64, flaggems_vllm.device)
    with pytest.raises(RuntimeError, match="FlagTree .*TLE") as exc_info:
        flaggems_vllm.lightning_indexer(**values)
    assert isinstance(exc_info.value.__cause__, ImportError)
    assert backend._TLE_IMPORT_ERROR is exc_info.value.__cause__

    if vendor == "ascend":
        # Also verify the regular-impl TLE path (non-power-of-two heads / sparse_count > 512).
        regular_values = _paged_inputs((1,), (513,), 24, flaggems_vllm.device)
        with pytest.raises(RuntimeError, match="FlagTree .*TLE") as reg_exc:
            flaggems_vllm.lightning_indexer(**regular_values, sparse_count=1024)
        assert isinstance(reg_exc.value.__cause__, ImportError)
        assert backend._TLE_IMPORT_ERROR is reg_exc.value.__cause__


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@pytest.mark.parametrize(
    "query_lengths,key_lengths,heads,strided,table_width",
    [
        ((0,), (0,), 64, False, 1),
        ((1,), (130,), 64, False, 4),
        ((1,), (513,), 64, False, 8),
        ((1, 0), (130, 2050), 64, False, 17),
        ((1, 2), (130, 1025), 32, True, 9),
        ((3, 3), (1024, 2050), 16, False, 17),
    ],
)
@torch.inference_mode()
def test_lightning_indexer_device_paths(
    monkeypatch, version, query_lengths, key_lengths, heads, strided, table_width
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    values = _paged_inputs(
        query_lengths,
        key_lengths,
        heads,
        flaggems_vllm.device,
        strided=strided,
        table_width=table_width,
    )
    actual = flaggems_vllm.lightning_indexer(**values)
    expected = pytorch_indexer(**values)
    assert_index_multisets_equal(actual, expected, inputs_dict=values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize(
    "q_lens,k_lens,heads,page,q_dtype,w_dtype,sparse_count,sparse_mode",
    [
        ((1, 2), (12, 300), 64, 128, torch.bfloat16, torch.bfloat16, 1, 3),
        ((2,), (400,), 16, 128, torch.bfloat16, torch.float32, 129, 3),
        ((1, 3), (500, 2600), 64, 64, torch.bfloat16, torch.float32, 2048, 3),
        ((2,), (2500,), 24, 48, torch.float16, torch.float16, 1000, 0),
        ((1, 2), (300, 4500), 7, 128, torch.float16, torch.float32, 3072, 3),
        ((1,), (5000,), 1, 256, torch.bfloat16, torch.float32, 8192, 0),
    ],
)
@torch.inference_mode()
def test_lightning_indexer_extended_pa_bsnd(
    monkeypatch,
    version,
    q_lens,
    k_lens,
    heads,
    page,
    q_dtype,
    w_dtype,
    sparse_count,
    sparse_mode,
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    values = _paged_inputs(
        q_lens,
        k_lens,
        heads,
        flaggems_vllm.device,
        page=page,
        q_dtype=q_dtype,
        w_dtype=w_dtype,
    )
    kwargs = dict(
        **values,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        return_value=False,
    )
    actual = flaggems_vllm.lightning_indexer(**kwargs)
    expected = pytorch_indexer(**kwargs)
    assert_index_multisets_equal(actual, expected, inputs_dict=kwargs)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize("return_value", [False, True])
@pytest.mark.parametrize(
    "q_lens,k_lens,heads,q_dtype,w_dtype,sparse_count,sparse_mode",
    [
        ((0,), (0,), 16, torch.bfloat16, torch.bfloat16, 64, 3),
        ((2,), (0,), 16, torch.float16, torch.float32, 64, 3),
        ((2, 3), (15, 320), 32, torch.bfloat16, torch.float32, 64, 3),
        ((2, 2), (600, 2400), 19, torch.float16, torch.float16, 1024, 0),
        ((1, 2), (200, 3500), 8, torch.bfloat16, torch.bfloat16, 4096, 3),
    ],
)
@torch.inference_mode()
def test_lightning_indexer_tnd_key_and_return_value(
    monkeypatch,
    version,
    return_value,
    q_lens,
    k_lens,
    heads,
    q_dtype,
    w_dtype,
    sparse_count,
    sparse_mode,
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    torch.manual_seed(512)
    t1 = sum(q_lens)
    t2 = sum(k_lens)
    q = torch.randn((t1, heads, 128), dtype=torch.float32).to(q_dtype).to(device)
    k = (
        torch.randn((max(1, t2), 1, 128), dtype=torch.float32)
        .to(q_dtype)
        .to(device)[:t2]
    )
    w = torch.randn((t1, heads), dtype=torch.float32).to(w_dtype).to(device)
    q_ends = torch.tensor(
        list(itertools.accumulate(q_lens)), dtype=torch.int32, device=device
    )
    k_ends = torch.tensor(
        list(itertools.accumulate(k_lens)), dtype=torch.int32, device=device
    )
    kwargs = dict(
        query=q,
        key=k,
        weights=w,
        actual_seq_lengths_query=q_ends,
        actual_seq_lengths_key=k_ends,
        layout_query="TND",
        layout_key="TND",
        sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        return_value=return_value,
    )
    actual = flaggems_vllm.lightning_indexer(**kwargs)
    expected = pytorch_indexer(**kwargs)
    assert_index_multisets_equal(actual, expected, inputs_dict=kwargs)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize("name,case", CASES_30.items(), ids=CASES_30.keys())
@torch.inference_mode()
def test_lightning_indexer_30cases(monkeypatch, version, name, case):
    if test_config.QUICK_MODE and name not in {
        "R1",
        "R4",
        "R11",
        "R17",
        "R25",
        "R28",
        "R30",
    }:
        pytest.skip("excluded by --quick")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    values = build_case_inputs(case, flaggems_vllm.device)
    actual = flaggems_vllm.lightning_indexer(**values)
    expected = pytorch_indexer(**values)
    assert_index_multisets_equal(actual, expected, inputs_dict=values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend")
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize(
    "rows,page_size,key_count", [(1, 128, 4), (2, 128, 4), (2, 16, 4), (2, 128, 130)]
)
def test_lightning_indexer_ascend_short_rows_are_sorted(
    monkeypatch, version, rows, page_size, key_count
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    device = flaggems_vllm.device
    query = torch.ones((rows, 16, 128), device=device, dtype=torch.bfloat16)
    pages = math.ceil(key_count / page_size)
    key = torch.zeros((pages, page_size, 1, 128), device=device, dtype=torch.bfloat16)
    scores = torch.arange(1, key_count + 1, dtype=torch.bfloat16)
    if key_count == 4:
        scores = torch.tensor([1, 2, 4, 3], dtype=torch.bfloat16)
    key.view(-1, 128)[:key_count, 0] = scores.to(device)
    weights = torch.ones((rows, 16), device=device, dtype=torch.bfloat16)
    result, values = flaggems_vllm.lightning_indexer(
        query,
        key,
        weights,
        actual_seq_lengths_query=torch.tensor([rows], device=device, dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor(
            [key_count], device=device, dtype=torch.int32
        ),
        block_table=torch.arange(pages, device=device, dtype=torch.int32).view(
            1, pages
        ),
    )
    expected = torch.full((rows, 1, 512), -1, dtype=torch.int32)
    for row in range(rows):
        valid = key_count - rows + row + 1
        expected[row, 0, :valid] = torch.argsort(scores[:valid], descending=True)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    assert values.shape == (0,) and values.dtype == torch.bfloat16


@pytest.mark.lightning_indexer
@pytest.mark.skipif(
    not _IS_ASCEND and flaggems_vllm.vendor_name != "enflame",
    reason="requires an Ascend NPU",
)
def test_lightning_indexer_rejects_unsupported_layout():
    assert callable(_LIGHTNING_INDEXER)
    inputs = make_ascend_legacy_inputs(ASCEND_LEGACY_CASES[0], flaggems_vllm.device)
    inputs["layout_query"] = "BSND"
    with pytest.raises(NotImplementedError, match="TND query"):
        _LIGHTNING_INDEXER(**inputs)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
def test_lightning_indexer_rejects_unsupported_arguments(monkeypatch, version):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    values = _paged_inputs((1,), (16,), 64, flaggems_vllm.device)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.lightning_indexer(**values, sparse_count=2049)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.lightning_indexer(**values, sparse_count=9216)
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_indexer(**values, sparse_count=0)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.lightning_indexer(**values, layout_query="BSND")
    with pytest.raises(NotImplementedError):
        flaggems_vllm.lightning_indexer(**values, layout_key="BSND")
    with pytest.raises(NotImplementedError):
        flaggems_vllm.lightning_indexer(**values, sparse_mode=2)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.lightning_indexer(**values, return_value=True)
    tnd_inputs = dict(
        query=values["query"],
        key=values["key"][0],
        weights=values["weights"],
        actual_seq_lengths_query=values["actual_seq_lengths_query"],
        actual_seq_lengths_key=values["actual_seq_lengths_key"],
        block_table=values["block_table"],
        layout_query="TND",
        layout_key="TND",
    )
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_indexer(**tnd_inputs)
    values["actual_seq_lengths_key"] = values["actual_seq_lengths_key"].long()
    with pytest.raises(TypeError):
        flaggems_vllm.lightning_indexer(**values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@pytest.mark.parametrize(
    "query_ends,key_lengths",
    [
        ((2, 1), (16, 16)),
        ((1, 1), (16, 16)),
        ((1, 2), (-1, 16)),
        ((1, 2), (16, 129)),
    ],
)
def test_lightning_indexer_rejects_invalid_length_contents(
    monkeypatch, version, query_ends, key_lengths
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    values = _paged_inputs((1, 1), (16, 16), 64, flaggems_vllm.device, table_width=1)
    device = values["query"].device
    values["actual_seq_lengths_query"] = torch.tensor(
        query_ends, dtype=torch.int32, device=device
    )
    values["actual_seq_lengths_key"] = torch.tensor(
        key_lengths, dtype=torch.int32, device=device
    )
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_indexer(**values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
def test_lightning_indexer_v0_does_not_initialize_operator_extensions(monkeypatch):
    if flaggems_vllm.vendor_name == "enflame":
        pytest.skip("Hygon backend module check; enflame implements its own backend")
    vendor = flaggems_vllm.vendor_name
    backend = importlib.import_module(
        f"flaggems_vllm.runtime.backend._{vendor}.ops.lightning_indexer"
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")

    def forbidden():
        raise AssertionError("v0 initialized an operator extension")

    initializer = "_init_ascend_tle" if vendor == "ascend" else "_init_hcu_tle"
    monkeypatch.setattr(backend, initializer, forbidden)
    values = _paged_inputs((1,), (513,), 64, flaggems_vllm.device)
    actual = flaggems_vllm.lightning_indexer(**values)
    expected = pytorch_indexer(**values)
    assert_index_multisets_equal(actual, expected, inputs_dict=values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="requires Hygon backend"
)
@torch.inference_mode()
def test_lightning_indexer_hygon_defaults_to_v0(monkeypatch):
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.lightning_indexer"
    )
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)

    def forbidden():
        raise AssertionError("default Hygon path should use v0 without TLE")

    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    values = _paged_inputs((1,), (513,), 64, flaggems_vllm.device)
    actual = flaggems_vllm.lightning_indexer(**values)
    expected = pytorch_indexer(**values)
    assert_index_multisets_equal(actual, expected, inputs_dict=values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="requires Hygon backend"
)
@torch.inference_mode()
def test_lightning_indexer_hygon_no_recompile_on_dynamic_shapes(monkeypatch):
    backend = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.lightning_indexer"
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    device = flaggems_vllm.device

    def cache_size(kernel):
        if hasattr(kernel, "device_caches"):
            return sum(len(entry[0]) for entry in kernel.device_caches.values())
        return sum(len(entries) for entries in kernel.cache.values())

    # Warm up once with a 4096-key decode batch.
    warm = _paged_inputs((1,), (4096,), 64, device, table_width=40)
    out = flaggems_vllm.lightning_indexer(**warm)
    assert_index_multisets_equal(out, pytorch_indexer(**warm), inputs_dict=warm)
    scores_before = cache_size(backend._paged_scores)
    radix_before = cache_size(backend._hygon_radix_topk)

    # Varying active_max (including %16=0 vs %16!=0), batch size B, and table_width
    # must reuse the compiled kernels without triggering recompilation.
    for q_lens, k_lens, tw in [
        ((1,), (4099,), 40),
        ((1,), (4100,), 40),
        ((1,), (4103,), 40),
        ((1,), (4107,), 48),
        ((1, 1), (2050, 4111), 48),
        ((1, 1, 1), (512, 1024, 4115), 52),
    ]:
        values = _paged_inputs(q_lens, k_lens, 64, device, table_width=tw)
        actual = flaggems_vllm.lightning_indexer(**values)
        assert_index_multisets_equal(
            actual, pytorch_indexer(**values), inputs_dict=values
        )

    assert cache_size(backend._paged_scores) == scores_before
    assert cache_size(backend._hygon_radix_topk) == radix_before


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@torch.inference_mode()
def test_lightning_indexer_zero_d2h_host_metadata(monkeypatch):
    device = flaggems_vllm.device
    q_lens = (1, 2)
    k_lens = (130, 600)
    values = _paged_inputs(q_lens, k_lens, 32, device, table_width=8)
    host_q_ends = list(itertools.accumulate(q_lens))
    host_k_lens = list(k_lens)
    expected = pytorch_indexer(**values)

    def forbid_cpu(self, *args, **kwargs):
        raise AssertionError(
            "unexpected D2H .cpu() call when host metadata is supplied"
        )

    # 1) Scalar upper bound max_key_len avoids all D2H syncs on both backends.
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", forbid_cpu)
        actual_bound = flaggems_vllm.lightning_indexer(**values, max_key_len=640)
    assert_index_multisets_equal(actual_bound, expected, inputs_dict=values)

    # 2) Explicit host_seq_lengths_query/key avoids D2H syncs (including Ascend TLE).
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", forbid_cpu)
        actual_host = flaggems_vllm.lightning_indexer(
            **values,
            host_seq_lengths_query=host_q_ends,
            host_seq_lengths_key=host_k_lens,
        )
    assert_index_multisets_equal(actual_host, expected, inputs_dict=values)

    # 3) TND layout with return_value=True and max_key_len also requires zero D2H.
    t1, t2 = 3, 700
    tnd_q = torch.randn((t1, 16, 128), dtype=torch.float32).bfloat16().to(device)
    tnd_k = torch.randn((t2, 1, 128), dtype=torch.float32).bfloat16().to(device)
    tnd_w = torch.randn((t1, 16), dtype=torch.float32).bfloat16().to(device)
    tnd_kwargs = dict(
        query=tnd_q,
        key=tnd_k,
        weights=tnd_w,
        actual_seq_lengths_query=torch.tensor([1, 3], dtype=torch.int32, device=device),
        actual_seq_lengths_key=torch.tensor(
            [200, 700], dtype=torch.int32, device=device
        ),
        layout_query="TND",
        layout_key="TND",
        sparse_count=64,
        sparse_mode=3,
        return_value=True,
    )
    tnd_expected = pytorch_indexer(**tnd_kwargs)
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", forbid_cpu)
        tnd_actual = flaggems_vllm.lightning_indexer(**tnd_kwargs, max_key_len=600)
    assert_index_multisets_equal(tnd_actual, tnd_expected, inputs_dict=tnd_kwargs)

    # 4) Validation checks on optional host metadata arguments.
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_indexer(**values, host_seq_lengths_query=host_q_ends)
    with pytest.raises(TypeError):
        flaggems_vllm.lightning_indexer(**values, max_key_len=True)
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_indexer(**values, max_key_len=-1)
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_indexer(**values, max_key_len=999999)
    with pytest.raises(ValueError):
        flaggems_vllm.lightning_indexer(
            **values,
            host_seq_lengths_query=host_q_ends,
            host_seq_lengths_key=host_k_lens,
            max_key_len=100,
        )


@pytest.mark.lightning_indexer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon", reason="requires Hygon backend"
)
@torch.inference_mode()
def test_lightning_indexer_hygon_cuda_graph_capture(monkeypatch):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    device = flaggems_vllm.device
    values = _paged_inputs((1, 1), (1024, 1536), 32, device, table_width=16)

    # Warm up Triton compilation outside graph capture.
    _ = flaggems_vllm.lightning_indexer(**values, max_key_len=2048)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out = flaggems_vllm.lightning_indexer(**values, max_key_len=2048)

    # Replay with updated on-device sequence lengths (short + long rows) and zero host sync.
    values["actual_seq_lengths_key"].copy_(
        torch.tensor([300, 1400], dtype=torch.int32, device=device)
    )
    graph.replay()
    torch.cuda.synchronize()
    expected = pytorch_indexer(**values)
    assert_index_multisets_equal(captured_out, expected, inputs_dict=values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@torch.inference_mode()
def test_lightning_indexer_baseline_fallback(monkeypatch):
    """Verify benchmark baseline works without external vendor packages."""
    from benchmark import test_lightning_indexer as bench_mod

    device = flaggems_vllm.device
    values = build_case_inputs(CASES_30["R3"], device)
    expected = pytorch_indexer(**values)

    if flaggems_vllm.vendor_name == "ascend":
        with monkeypatch.context() as mp:
            mp.setattr(bench_mod, "_FALLBACK_WARNED", False)
            mp.setattr(bench_mod, "_has_ascend_native_baseline", lambda: False)
            with pytest.warns(RuntimeWarning, match="pytorch_indexer"):
                fallback_out = bench_mod._reference(0, **values)
        assert_index_multisets_equal(fallback_out, expected, inputs_dict=values)
    else:
        hygon_ref = bench_mod._reference(0, **values)
        assert_index_multisets_equal(hygon_ref, expected, inputs_dict=values)


@pytest.mark.lightning_indexer
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in {"hygon", "nvidia"}, reason="requires a GPU"
)
@pytest.mark.parametrize("name", ["R1", "R6", "R28", "R29"])
@torch.inference_mode()
def test_lightning_indexer_generic(name):
    from flaggems_vllm.ops.lightning_indexer import lightning_indexer as generic

    values = build_case_inputs(CASES_30[name], flaggems_vllm.device)
    expected = pytorch_indexer(**values)
    assert_index_multisets_equal(generic(**values), expected, inputs_dict=values)
