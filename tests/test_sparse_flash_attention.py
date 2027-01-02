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

"""Paged MLA accuracy and regression tests.

optest selects -m sparse_flash_attention. Use -m sfa_regression for the
extended matrix, or run this file without a marker to check both suites.
Set GET_FLAGGEMS_VERSION=v1 to omit explicit v0 calls, the dependency
subprocess that builds its reference with v0, and workspace alignment.
Leave the variable unset for the full regression suite.
"""

import builtins
import importlib
import importlib.util
import inspect
import math
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

import flaggems_vllm
from tests.sparse_flash_attention_utils import (
    CASES,
    GLM_CASES,
    GLM_PHASES,
    MODES,
    contract_cpu_reference,
    cpu_reference,
    hygon_sparse_fwd_reference,
    load_vllm_sfa,
    make_contract_inputs,
    make_glm_inputs,
    make_inputs,
    vllm_reference,
)

_IS_ASCEND = flaggems_vllm.vendor_name == "ascend" and hasattr(torch, "npu")
_IS_HYGON = (
    flaggems_vllm.vendor_name == "hygon"
    and torch.cuda.is_available()
    and torch.version.hip is not None
)
_ASCEND_ONLY = pytest.mark.skipif(not _IS_ASCEND, reason="requires an Ascend NPU")
_HYGON_ONLY = pytest.mark.skipif(not _IS_HYGON, reason="requires a Hygon DCU")
# The two vendors keep separate tests; the module-level skip only selects them.
# Operator markers stay on the cases and functions (_matrix_case below), never on
# the module, so the optest and the extended regression selectors stay disjoint.
pytestmark = pytest.mark.skipif(
    not (_IS_ASCEND or _IS_HYGON), reason="requires an Ascend NPU or a Hygon DCU"
)
_V1_ONLY = os.environ.get("GET_FLAGGEMS_VERSION") == "v1"
_SKIP_V0 = pytest.mark.skipif(_V1_ONLY, reason="explicit v0 excluded from a v1 run")


def _matrix_case(*values, core):
    # Keep the two selectors disjoint. A module-level operator mark would
    # pull every regression case back into optest, even with a second mark.
    mark = pytest.mark.sparse_flash_attention if core else pytest.mark.sfa_regression
    return pytest.param(*values, marks=mark)


def _contract_case(*, core=False, **config):
    return _matrix_case(config, core=core)


try:
    import flash_mla.flash_mla_interface as _DAS_FLASHMLA

    _HAS_DAS_FLASHMLA = True
except ImportError:
    _DAS_FLASHMLA = None
    _HAS_DAS_FLASHMLA = False


def _ascend_module():
    return importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._ascend.ops.sparse_flash_attention"
    )


def _hygon_native_module():
    return importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops.flashmla_sparse"
    )


def _has_tle_pipeline():
    sfa = _ascend_module()
    try:
        sfa._load_tle_kernels()
    except sfa.cfg._TLEUnavailable:
        return False
    return True


# check_operator_markers.py and flagos-optest inspect function-level decorators.
# optest budgets the whole operator process, including cold compilation of the
# layout, block size, dtype and split specializations below.
@pytest.mark.op_timeout(5400)
@_ASCEND_ONLY
@pytest.mark.sparse_flash_attention
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_sparse_flash_attention_accuracy(case, mode):
    inputs = make_inputs(case, mode, flaggems_vllm.device)
    actual = flaggems_vllm.sparse_flash_attention(**inputs)[0]
    expected = vllm_reference(inputs)
    assert (
        actual.dtype == inputs["query"].dtype and actual.shape == inputs["query"].shape
    )
    torch.testing.assert_close(
        actual.to(expected.dtype), expected, atol=0.01, rtol=0.01, equal_nan=False
    )
    expected_cpu = cpu_reference(inputs, 128)
    torch.testing.assert_close(
        actual.float().cpu(),
        expected_cpu,
        atol=0.01,
        rtol=0.01,
        equal_nan=False,
    )
    torch.testing.assert_close(
        expected.float().cpu(),
        expected_cpu,
        atol=0.01,
        rtol=0.01,
        equal_nan=False,
    )


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize("batch", [1, 3, 8, 25])
@torch.inference_mode()
def test_sparse_flash_attention_mutated_inputs_and_workspace_reuse(batch):
    inputs = make_inputs((batch, 2560, 2560), "duplicates", flaggems_vllm.device)
    for step in range(3):
        if step:
            inputs["query"].add_(0.01)
            inputs["sparse_indices"].copy_(inputs["sparse_indices"].roll(step, 2))
            inputs["block_table"].copy_(inputs["block_table"].roll(1, 1))
        actual = flaggems_vllm.sparse_flash_attention(**inputs)[0]
        torch.testing.assert_close(
            actual.float().cpu(),
            cpu_reference(inputs, 128),
            atol=0.01,
            rtol=0.01,
            equal_nan=False,
        )


# One large-offset gather is enough for optest. Exercise both head counts
# and the pipeline's 64-bit addressing in the extended matrix.
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "heads,batch",
    [
        pytest.param(
            4,
            batch,
            marks=[pytest.mark.glm, pytest.mark.sfa_regression],
            id=f"h4-{batch}",
        )
        for batch in (1, 8)
    ]
    + [
        pytest.param(128, 1, marks=pytest.mark.sparse_flash_attention, id="h128-1"),
        pytest.param(128, 8, marks=pytest.mark.sfa_regression, id="h128-8"),
    ],
)
@torch.inference_mode()
def test_sparse_flash_attention_large_physical_offset(batch, heads):
    inputs = make_inputs((batch, 2560, 2560), "duplicates", flaggems_vllm.device)
    inputs["query"] = inputs["query"][:, :heads].contiguous()
    inputs["query_rope"] = inputs["query_rope"][:, :heads].contiguous()
    # The last page starts at element 2**31; only its 128 rows are accessed.
    inputs["key"] = torch.empty(
        (32769, 128, 1, 512), dtype=torch.float16, device=flaggems_vllm.device
    )
    inputs["key_rope"] = torch.empty(
        (32769, 128, 1, 64), dtype=torch.float16, device=flaggems_vllm.device
    )
    inputs["value"] = inputs["key"]
    inputs["key"][-1].normal_(0, 0.5)
    inputs["key_rope"][-1].normal_(0, 0.5)
    inputs["block_table"].fill_(32768)
    actual = flaggems_vllm.sparse_flash_attention(**inputs)[0]
    torch.testing.assert_close(
        actual[:, :2].float().cpu(),
        cpu_reference(inputs),
        atol=0.01,
        rtol=0.01,
        equal_nan=False,
    )


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize("scale", [0.0, -0.25, 0.125])
@torch.inference_mode()
def test_sparse_flash_attention_scale(scale):
    inputs = make_inputs((3, 2560, 2560), "random", flaggems_vllm.device)
    inputs["scale_value"] = scale
    actual = flaggems_vllm.sparse_flash_attention(**inputs)[0]
    torch.testing.assert_close(
        actual.float().cpu(),
        cpu_reference(inputs, 128),
        atol=0.01,
        rtol=0.01,
        equal_nan=False,
    )


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
def test_sparse_flash_attention_empty():
    inputs = make_inputs((1, 2560, 2560), "random", flaggems_vllm.device)
    for name in ("query", "query_rope", "sparse_indices", "block_table"):
        inputs[name] = inputs[name][:0]
    with pytest.raises(ValueError, match="nonempty"):
        flaggems_vllm.sparse_flash_attention(**inputs)


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "kind",
    [
        "cpu",
        "bf16",
        "fp32",
        "heads",
        "independent_value",
        "pre_tokens",
        "no_lengths",
        "mode",
        "indices_dtype",
        "rope",
        "table",
        "scale",
        "grad",
    ],
)
def test_sparse_flash_attention_unsupported(kind):
    inputs = make_inputs((1, 2560, 2560), "random", flaggems_vllm.device)
    error = NotImplementedError
    if kind == "cpu":
        inputs = {
            k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
        }
    elif kind in ("bf16", "fp32"):
        inputs["query"] = inputs["query"].to(
            torch.bfloat16 if kind == "bf16" else torch.float32
        )
        if kind == "bf16":
            error = ValueError
    elif kind == "heads":
        inputs["query"] = inputs["query"][:, :65]
    elif kind == "independent_value":
        inputs["value"] = torch.randn_like(inputs["key"])
    elif kind == "pre_tokens":
        inputs["pre_tokens"] = 10
    elif kind == "no_lengths":
        inputs["actual_seq_lengths_query"] = None
        error = ValueError
    elif kind == "mode":
        inputs["attention_mode"] = 0
    elif kind == "indices_dtype":
        inputs["sparse_indices"] = inputs["sparse_indices"].long()
    elif kind == "rope":
        inputs["query_rope"] = inputs["query_rope"][:, :64]
        error = ValueError
    elif kind == "table":
        inputs["block_table"] = inputs["block_table"][:0]
        error = ValueError
    elif kind == "scale":
        inputs["scale_value"] = float("nan")
        error = ValueError
    elif kind == "grad":
        inputs["query"].requires_grad_()
    with pytest.raises(error):
        flaggems_vllm.sparse_flash_attention(**inputs)[0]


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "properties,expected",
    [
        ({"cube_core_num": 20, "vector_core_num": 40}, (20, 40)),
        ({"cube_core_num": 0, "vector_core_num": 0}, RuntimeError),
        ({}, RuntimeError),
        ({"cube_core_num": 24, "vector_core_num": 24}, NotImplementedError),
    ],
)
def test_sparse_flash_attention_core_query(monkeypatch, properties, expected):
    device = torch.device("npu:0")

    def device_properties(queried_device):
        assert queried_device == device
        return SimpleNamespace(**properties)

    monkeypatch.setattr(torch.npu, "get_device_properties", device_properties)
    if isinstance(expected, tuple):
        assert _ascend_module()._get_core_num(device) == expected
    else:
        with pytest.raises(expected):
            _ascend_module()._get_core_num(device)


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
def test_sparse_flash_attention_core_query_failure(monkeypatch):
    def unavailable(device):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(torch.npu, "get_device_properties", unavailable)
    with pytest.raises(RuntimeError, match="Cannot query physical NPU core counts"):
        _ascend_module()._get_core_num(torch.device("npu:0"))


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "version,error,pattern",
    [
        ("v2", NotImplementedError, "v2 is reserved"),
        ("V1", ValueError, "GET_FLAGGEMS_VERSION"),
        ("", ValueError, "GET_FLAGGEMS_VERSION"),
    ],
)
def test_sparse_flash_attention_rejects_version(monkeypatch, version, error, pattern):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    with pytest.raises(error, match=pattern):
        flaggems_vllm.sparse_flash_attention(None, None, None, None, 1.0)


@pytest.mark.sfa_regression
@_ASCEND_ONLY
@torch.inference_mode()
def test_sparse_flash_attention_switches_version_and_v0_isolation(monkeypatch):
    sfa = _ascend_module()
    has_pipeline = _has_tle_pipeline()
    sfa._default_tle_kernels.cache_clear()
    load_tle_kernels = sfa._load_tle_kernels
    load_count = 0

    def load():
        nonlocal load_count
        load_count += 1
        return load_tle_kernels()

    monkeypatch.setattr(sfa, "_load_tle_kernels", load)
    inputs = make_inputs(CASES[1], "random", flaggems_vllm.device)
    inputs["sparse_block_size"] = 1
    expected_output, expected_max, expected_sum = contract_cpu_reference(inputs)
    inputs["return_softmax_lse"] = True
    # Default dispatch probes once, including when the pipeline is absent.
    versions = [(None, 1), (None, 1), ("v1", 2)]
    if not _V1_ONLY:
        versions.append(("v0", 2))
    for version, expected_load_count in versions:
        if version is None:
            monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
        else:
            monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
        if version == "v1" and not has_pipeline:
            with pytest.raises(sfa.cfg._TLEUnavailable):
                flaggems_vllm.sparse_flash_attention(**inputs)
            assert load_count == expected_load_count
            continue
        output, softmax_max, softmax_sum = flaggems_vllm.sparse_flash_attention(
            **inputs
        )
        torch.testing.assert_close(
            output.float().cpu(), expected_output, atol=0.01, rtol=0.01
        )
        torch.testing.assert_close(
            (softmax_max.cpu(), softmax_sum.cpu()),
            (expected_max, expected_sum),
            atol=0.01,
            rtol=0.01,
        )
        assert load_count == expected_load_count


@pytest.mark.sfa_regression
@_SKIP_V0
@_ASCEND_ONLY
def test_sparse_flash_attention_missing_pipeline_dependencies():
    # Remove PIPE before package registration. A v0 call must not import the
    # pipeline, and an implicit v1 must fall back even on the first import.
    code = textwrap.dedent(
        """
        import os
        import sys
        import torch
        import importlib
        try:
            import triton.experimental.tle as tle
            import triton.language.extra.cann.extension as cann
            pipe = tle.dsa.ascend.PIPE
        except (ImportError, AttributeError, OSError):
            pipe = None
        if pipe is not None:
            del tle.dsa.ascend.PIPE
        import flaggems_vllm as gm
        from tests.sparse_flash_attention_utils import make_contract_inputs

        inputs = make_contract_inputs(gm.device, heads=2, qlens=(1,), klens=(128,))
        with torch.inference_mode():
            expected = gm.sparse_flash_attention(**inputs)
            assert not any(name.endswith(".sparse_flash_attention.pipeline") for name in sys.modules)
            sfa = importlib.import_module(
                "flaggems_vllm.runtime.backend._ascend.ops.sparse_flash_attention"
            )
            for missing in (("PIPE", "sort") if pipe is not None else ("PIPE",)):
                if missing == "sort":
                    tle.dsa.ascend.PIPE = pipe
                    if hasattr(cann, "sort"):
                        del cann.sort
                sfa._default_tle_kernels.cache_clear()
                os.environ.pop("GET_FLAGGEMS_VERSION", None)
                for _ in range(2):
                    actual = gm.sparse_flash_attention(**inputs)
                    torch.testing.assert_close(actual, expected)
                assert sfa._default_tle_kernels.cache_info().misses == 1
                os.environ["GET_FLAGGEMS_VERSION"] = "v1"
                try:
                    gm.sparse_flash_attention(**inputs)
                except RuntimeError as exc:
                    assert missing in str(exc) and exc.__cause__ is not None
                else:
                    raise AssertionError(f"v1 must report missing {missing}")
    """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, GET_FLAGGEMS_VERSION="v0"),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr + result.stdout


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
def test_sparse_flash_attention_does_not_hide_kernel_errors(monkeypatch):
    def broken():
        raise RuntimeError("unexpected initialization error")

    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    sfa = _ascend_module()
    sfa._default_tle_kernels.cache_clear()
    monkeypatch.setattr(sfa, "_load_tle_kernels", broken)
    with pytest.raises(RuntimeError, match="unexpected initialization error"):
        flaggems_vllm.sparse_flash_attention(None, None, None, None, 1.0)


# Keep representative dense, paged, ragged, masked and block-sparse inputs
# in optest. Sweep additional block and batch sizes separately.
CONTRACT_CASES = (
    [
        _contract_case(core=True, heads=h, return_softmax_stats=True, kv_layout="TND")
        for h in (1, 2, 4, 8, 16, 32, 64, 128)
    ]
    + [
        _contract_case(
            core=True,
            query_layout="BSND",
            kv_layout="BSND",
            return_softmax_stats=True,
            mode=0,
            omitted_lengths=True,
            qlens=(3, 3),
            klens=(211, 211),
        ),
        _contract_case(
            query_layout="BSND",
            kv_layout="BSND",
            return_softmax_stats=True,
            sparse_block=4,
        ),
        _contract_case(
            core=True,
            query_layout="BSND",
            kv_layout="PA_BSND",
            page_size=16,
            return_softmax_stats=True,
            sparse_block=8,
        ),
        _contract_case(
            core=True,
            qlens=(0, 2, 0, 3),
            klens=(128, 211, 0, 173),
            return_softmax_stats=True,
        ),
        _contract_case(core=True, klens=(0, 173), return_softmax_stats=True),
        _contract_case(core=True, all_padding=True, return_softmax_stats=True),
        _contract_case(num_sparse_blocks=137, page_size=48, mode=0),
        _contract_case(
            num_sparse_blocks=1024, heads=64, klens=(2560, 2111), qlens=(1, 1), mode=0
        ),
        _contract_case(
            num_sparse_blocks=4096, heads=32, klens=(5001,), qlens=(1,), mode=0
        ),
    ]
    + [
        _contract_case(
            core=sb in (4, 128),
            sparse_block=sb,
            page_size=256,
            return_softmax_stats=True,
        )
        for sb in (1, 2, 4, 8, 16, 32, 64, 128)
    ]
    + [
        _contract_case(
            heads=128,
            num_sparse_blocks=2048,
            klens=(2560,) * n,
            qlens=(1,) * n,
            dtype=torch.bfloat16,
            mode=0,
        )
        for n in (1, 4, 8, 16)
    ]
    + [
        _contract_case(
            heads=128,
            num_sparse_blocks=2048,
            klens=(2560,) * n,
            qlens=(0, 2) * (n // 2),
            return_softmax_stats=True,
        )
        for n in (4, 8, 16)
    ]
    + [
        _contract_case(
            dtype=torch.bfloat16, kv_layout="TND", return_softmax_stats=True
        ),
        _contract_case(
            core=True,
            query_layout="BSND",
            kv_layout="BSND",
            dtype=torch.bfloat16,
            return_softmax_stats=True,
        ),
    ]
    + [
        _contract_case(all_padding=True, return_softmax_stats=True, sparse_block=sb)
        for sb in (2, 4)
    ]
    + [
        _contract_case(
            core=True,
            heads=128,
            num_sparse_blocks=2048,
            klens=(2560,) * n,
            qlens=(1,) * n,
            all_padding=True,
            return_softmax_stats=True,
        )
        for n in (1, 4, 8, 16)
    ]
)


@_ASCEND_ONLY
@pytest.mark.parametrize("config", CONTRACT_CASES)
@torch.inference_mode()
def test_sparse_flash_attention_vllm_contract(config):
    inputs = make_contract_inputs(flaggems_vllm.device, **config)
    _assert_sfa_contract(inputs)


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
def test_sparse_flash_attention_signature_matches_vllm():
    import inspect

    signature = inspect.signature(flaggems_vllm.sparse_flash_attention)
    schema = load_vllm_sfa()._schema
    assert list(signature.parameters) == [x.name for x in schema.arguments]
    for argument in schema.arguments:
        parameter = signature.parameters[argument.name]
        if argument.has_default_value():
            assert parameter.default == argument.default_value
        else:
            assert parameter.default is inspect.Parameter.empty
        assert (parameter.kind is inspect.Parameter.KEYWORD_ONLY) == argument.kwarg_only


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize("batch", [1, 4, 8, 16, 25])
@torch.inference_mode()
def test_sparse_flash_attention_runtime_path_changes(batch):
    """Revalidate mutable inputs; exercise mixed paths and workspace reuse."""
    inputs = make_inputs((batch, 2560, 2560), "random", flaggems_vllm.device)
    inputs["sparse_block_size"] = 1
    saved = inputs["sparse_indices"].clone()
    for phase in range(4):
        inputs["sparse_indices"].copy_(saved)
        if phase in (1, 2):
            inputs["sparse_indices"][..., -17:] = -1
        if phase == 2:
            inputs["sparse_indices"][0].fill_(-1)
            if batch > 20:
                inputs["sparse_indices"][20].copy_(saved[20])
        actual = flaggems_vllm.sparse_flash_attention(**inputs)[0]
        expected = contract_cpu_reference(inputs)[0]
        reference = load_vllm_sfa()(**inputs)[0]
        torch.testing.assert_close(
            actual.float().cpu(), expected, atol=0.01, rtol=0.01, equal_nan=False
        )
        torch.testing.assert_close(
            actual, reference, atol=0.01, rtol=0.01, equal_nan=False
        )
    if batch == 4:
        inputs["actual_seq_lengths_query"].copy_(
            torch.tensor([0, 2, 2, 4], device=flaggems_vllm.device, dtype=torch.int32)
        )
        actual = flaggems_vllm.sparse_flash_attention(**inputs)[0]
        expected = contract_cpu_reference(inputs)[0]
        torch.testing.assert_close(
            actual.float().cpu(), expected, atol=0.01, rtol=0.01, equal_nan=False
        )
        torch.testing.assert_close(
            actual, load_vllm_sfa()(**inputs)[0], atol=0.01, rtol=0.01, equal_nan=False
        )


_STRIDED_FIELDS = (
    "query",
    "key",
    "query_rope",
    "key_rope",
    "sparse_indices",
    "block_table",
    "actual_seq_lengths_query",
    "actual_seq_lengths_kv",
)


# Only the KV strides specialize the gather kernel. Sweep those layouts in
# regression and keep the other views in optest alongside the slice cases.
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "layout,field",
    [
        _matrix_case(
            layout,
            field,
            core=layout == "slice" or field not in ("key", "key_rope", "all"),
        )
        for layout in ("slice", "transpose", "expand")
        for field in (*_STRIDED_FIELDS, "all")
    ],
)
@torch.inference_mode()
def test_sparse_flash_attention_strided(field, layout):
    inputs = make_inputs((4, 6400, 2560), "random", flaggems_vllm.device)
    for name in _STRIDED_FIELDS if field == "all" else (field,):
        x = inputs[name]
        if layout == "slice" or x.ndim == 1:
            shape = list(x.shape)
            shape[-1] = 2 * shape[-1] + 1
            storage = torch.zeros(shape, dtype=x.dtype, device=x.device)
            view = storage[..., 1::2]
            view.copy_(x)
        elif layout == "transpose":
            view = x.transpose(0, -1).contiguous().transpose(0, -1)
        else:
            # Broadcast the last dimension; preserve valid index/length ranges.
            view = x[..., :1].contiguous().expand_as(x)
        inputs[name] = view
    inputs["value"] = inputs["key"]
    reference_inputs = {
        k: v.contiguous() if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }
    reference_inputs["value"] = reference_inputs["key"]
    expected = load_vllm_sfa()(**reference_inputs)
    actual = flaggems_vllm.sparse_flash_attention(**inputs)
    torch.testing.assert_close(
        actual[0], expected[0], atol=0.01, rtol=0.01, equal_nan=False
    )


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@torch.inference_mode()
def test_sparse_flash_attention_large_strided_copy():
    # Exercise a layout copy larger than a single grid of 1024-element tiles.
    storage = torch.empty(
        (65536, 2048), dtype=torch.float16, device=flaggems_vllm.device
    ).uniform_(-1, 1)
    view = storage[:, ::2]
    actual = _ascend_module()._sfa_make_contiguous(view)
    assert actual.is_contiguous() and actual.data_ptr() != view.data_ptr()
    torch.testing.assert_close(actual, view, atol=0, rtol=0)


@pytest.mark.sfa_regression
@_ASCEND_ONLY
@pytest.mark.parametrize("axis_pair", [(0, 0), (1, 1), (0, 1), (0, None)])
@torch.inference_mode()
def test_sparse_flash_attention_strided_native_rows(axis_pair):
    inputs = make_inputs((16, 2560, 2560), "random", flaggems_vllm.device)
    inputs["return_softmax_lse"] = True
    for name, axis in zip(("key", "key_rope"), axis_pair):
        if axis is None:
            continue
        x = inputs[name]
        shape = list(x.shape)
        shape[axis] = shape[axis] * 2 + 1
        storage = torch.empty(shape, dtype=x.dtype, device=x.device)
        slices = [slice(None)] * x.ndim
        slices[axis] = slice(1, None, 2)
        view = storage[tuple(slices)]
        view.copy_(x)
        inputs[name] = view
    inputs["value"] = inputs["key"]
    for phase in range(3):
        inputs["key"].add_(0.01)
        if phase == 1:
            inputs["sparse_indices"][..., -17:] = -1
            inputs["sparse_indices"][0].fill_(-1)
        if phase == 2:
            inputs["actual_seq_lengths_kv"].fill_(1024)
        _assert_sfa_contract(inputs)


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_sparse_flash_attention_long_selection_updates(dtype):
    inputs = make_inputs((16, 48000, 48000), "random", flaggems_vllm.device)
    for name in ("query", "query_rope", "key", "key_rope"):
        inputs[name] = inputs[name].to(dtype)
    inputs["value"] = inputs["key"]
    inputs["return_softmax_lse"] = True
    saved = inputs["sparse_indices"].clone()
    for phase in range(4):
        inputs["query"].add_(0.01)
        if phase == 1:
            inputs["sparse_indices"][..., -17:] = -1
        elif phase == 2:
            inputs["sparse_indices"].copy_(saved.flip(-1))
        elif phase == 3:
            inputs["actual_seq_lengths_kv"].fill_(1024)
        _assert_sfa_contract(inputs)


# The GLM benchmark checks these same outputs before timing. Keep the
# standalone shape, dtype and device checks available for accuracy-only runs.
@pytest.mark.sfa_regression
@_ASCEND_ONLY
@pytest.mark.glm
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("phase", GLM_PHASES)
@pytest.mark.parametrize("case", GLM_CASES, ids=lambda case: case.name)
@torch.inference_mode()
def test_sparse_flash_attention_glm_accuracy(case, phase, dtype):
    inputs = make_glm_inputs(case, phase, flaggems_vllm.device, dtype)
    actual = flaggems_vllm.sparse_flash_attention(**inputs)[0]
    expected = vllm_reference(inputs)
    assert inputs["value"] is inputs["key"]
    assert actual.shape == inputs["query"].shape
    assert actual.dtype == dtype and actual.device == inputs["query"].device
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01, equal_nan=False)


def _assert_sfa_contract(inputs):
    actual = flaggems_vllm.sparse_flash_attention(**inputs)
    # Native paged statistics depend on which vendor implementation was loaded.
    # Compare its attention output and check our statistics against the
    # independent FP32 formula, including when paged native stats are unavailable.
    return_stats = inputs.get("return_softmax_lse", False)
    native_stats = return_stats and inputs["layout_kv"] != "PA_BSND"
    reference = load_vllm_sfa()(**dict(inputs, return_softmax_lse=native_stats))
    expected = contract_cpu_reference(
        dict(inputs, sparse_block_size=inputs.get("sparse_block_size", 1))
    )
    assert isinstance(actual, tuple) and len(actual) == 3
    assert actual[0].shape == inputs["query"].shape
    assert actual[0].dtype == inputs["query"].dtype
    torch.testing.assert_close(
        actual[0], reference[0], atol=0.01, rtol=0.01, equal_nan=False
    )
    torch.testing.assert_close(
        reference[0].float().cpu(), expected[0], atol=0.01, rtol=0.01, equal_nan=False
    )
    for index, (result, cpu) in enumerate(zip(actual, expected)):
        assert result.device == inputs["query"].device
        if index:
            assert result.dtype == torch.float32
            if not return_stats:
                assert result.shape == reference[index].shape == (0,)
                continue
        assert result.shape == cpu.shape
        torch.testing.assert_close(
            result.float().cpu(), cpu, atol=0.01, rtol=0.01, equal_nan=False
        )
        if index and native_stats:
            torch.testing.assert_close(
                reference[index].float().cpu(),
                cpu,
                atol=0.01,
                rtol=0.01,
                equal_nan=False,
            )


GLM_CONTRACT_CASES = [
    _contract_case(
        heads=1, page_size=48, num_sparse_blocks=256, qlens=(1,), klens=(701,)
    ),
    _contract_case(
        heads=2, page_size=48, num_sparse_blocks=257, qlens=(2,), klens=(701,)
    ),
    _contract_case(
        core=True,
        heads=4,
        page_size=128,
        num_sparse_blocks=2048,
        qlens=(3,),
        klens=(4099,),
    ),
    _contract_case(
        core=True,
        heads=4,
        page_size=128,
        num_sparse_blocks=2048,
        qlens=(0, 2, 0, 3),
        klens=(4099, 4113, 0, 4201),
    ),
    _contract_case(
        core=True,
        heads=4,
        page_size=128,
        num_sparse_blocks=2048,
        qlens=(7, 9),
        klens=(4099, 4107),
    ),
    _contract_case(
        core=True,
        heads=4,
        page_size=128,
        num_sparse_blocks=2048,
        query_layout="BSND",
        qlens=(2, 3),
        klens=(4099, 4113),
    ),
    _contract_case(
        heads=8, page_size=128, num_sparse_blocks=2048, qlens=(1,), klens=(4099,)
    ),
    _contract_case(
        heads=16, page_size=128, num_sparse_blocks=2048, qlens=(3,), klens=(4099,)
    ),
    _contract_case(
        heads=32, page_size=64, num_sparse_blocks=2051, qlens=(4,), klens=(4113,)
    ),
    _contract_case(
        core=True,
        heads=64,
        page_size=128,
        num_sparse_blocks=2048,
        qlens=(5,),
        klens=(4101,),
    ),
]


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.glm
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "config",
    GLM_CONTRACT_CASES,
    ids=lambda config: (
        f"h{config['heads']}-t{sum(config['qlens'])}-"
        f"{config.get('query_layout', 'TND').lower()}"
    ),
)
@torch.inference_mode()
def test_sparse_flash_attention_glm_causal_padding_and_stats(config, dtype):
    inputs = make_contract_inputs(
        flaggems_vllm.device, **config, dtype=dtype, mode=3, return_softmax_stats=True
    )
    inputs["scale_value"] = 1.0 / math.sqrt(576)
    _assert_sfa_contract(inputs)
    inputs["sparse_indices"][..., -17:] = -1
    inputs["sparse_indices"][-1].fill_(-1)
    _assert_sfa_contract(inputs)


# Cover state reuse and the last partial block in BF16 in optest.
# The FP16 variants exercise the same transitions in the extended suite.
_GLM_UPDATE_DTYPES = [
    pytest.param(torch.float16, marks=pytest.mark.sfa_regression, id="fp16"),
    pytest.param(torch.bfloat16, marks=pytest.mark.sparse_flash_attention, id="bf16"),
]


@_ASCEND_ONLY
@pytest.mark.glm
@pytest.mark.parametrize("dtype", _GLM_UPDATE_DTYPES)
@pytest.mark.parametrize("qlens", [(8, 9), (22, 23)], ids=["t17", "t45"])
@torch.inference_mode()
def test_sparse_flash_attention_glm_large_query_updates(dtype, qlens):
    # T17 crosses the small-query boundary; T45 gives each of the 20 Cube
    # cores two or three queries, exercising pipeline state reuse and tails.
    # The requests have different page tables and KV lengths.
    num_tokens = sum(qlens)
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        dtype=dtype,
        heads=64,
        page_size=128,
        num_sparse_blocks=2048,
        qlens=qlens,
        klens=(2560, 2573),
        mode=0,
        return_softmax_stats=True,
    )
    inputs["scale_value"] = 1.0 / math.sqrt(576)
    saved_indices = inputs["sparse_indices"].clone()
    _assert_sfa_contract(inputs)

    # Reuse every allocation while changing full selections to causal,
    # partially padded and entirely padded selections.
    inputs["sparse_mode"] = 3
    inputs["sparse_indices"][..., -17:] = -1
    inputs["sparse_indices"][0].fill_(-1)
    _assert_sfa_contract(inputs)

    inputs["query"].add_(0.015625)
    inputs["query_rope"].sub_(0.03125)
    inputs["key"].add_(0.0625)
    inputs["key_rope"].sub_(0.015625)
    inputs["block_table"].copy_(inputs["block_table"].roll(1, 1))
    inputs["actual_seq_lengths_query"].copy_(
        torch.tensor([3, num_tokens], dtype=torch.int32, device=flaggems_vllm.device)
    )
    inputs["actual_seq_lengths_kv"].copy_(
        torch.tensor([1024, 0], dtype=torch.int32, device=flaggems_vllm.device)
    )
    _assert_sfa_contract(inputs)

    # Return to full selections after masked execution, catching stale
    # prepared indices, query metadata, and unreinitialized pipeline state.
    inputs["sparse_mode"] = 0
    inputs["sparse_indices"].copy_(saved_indices)
    inputs["actual_seq_lengths_query"].copy_(
        torch.tensor(
            [qlens[0], num_tokens], dtype=torch.int32, device=flaggems_vllm.device
        )
    )
    inputs["actual_seq_lengths_kv"].copy_(
        torch.tensor([2560, 2573], dtype=torch.int32, device=flaggems_vllm.device)
    )
    _assert_sfa_contract(inputs)


@_ASCEND_ONLY
@pytest.mark.glm
@pytest.mark.parametrize("dtype", _GLM_UPDATE_DTYPES)
@pytest.mark.parametrize("tokens", [1, 4])
@torch.inference_mode()
def test_sparse_flash_attention_glm_selection_tail(monkeypatch, dtype, tokens):
    sfa = _ascend_module()
    combine = sfa._launch_combine
    tails = []

    def observe(*args, **kwargs):
        if kwargs.get("packed_meta"):
            tails.append(args[9])
        return combine(*args, **kwargs)

    monkeypatch.setattr(sfa, "_launch_combine", observe)
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        dtype=dtype,
        heads=32,
        page_size=64,
        num_sparse_blocks=2051,
        qlens=(tokens,),
        klens=(4160,),
        mode=0,
        return_softmax_stats=True,
    )
    # All entries are valid and distinct. Make the irregular tail dominate
    # attention so truncating the last three entries cannot pass tolerance.
    inputs["sparse_indices"][..., :2048] = torch.arange(
        2048, dtype=torch.int32, device=flaggems_vllm.device
    )
    tail = torch.tensor(
        [2050, 3000, 4159], dtype=torch.int64, device=flaggems_vllm.device
    )
    inputs["sparse_indices"][..., -3:] = tail.int()
    inputs["query"].fill_(1)
    inputs["query_rope"].zero_()
    inputs["key"].zero_()
    inputs["key_rope"].zero_()
    physical = inputs["block_table"][0, tail // 64].long() * 64 + tail % 64
    inputs["key"].view(-1, 512)[physical] = 0.5
    inputs["scale_value"] = 1.0 / math.sqrt(576)
    _assert_sfa_contract(inputs)
    if sfa._get_core_num(inputs["query"].device)[0] == 20:
        expect_tail = (
            tokens == 4
            and os.environ.get("GET_FLAGGEMS_VERSION") != "v0"
            and _has_tle_pipeline()
        )
        assert tails == ([3] if expect_tail else [])


@pytest.mark.sfa_regression
@pytest.mark.parametrize("version", [pytest.param("v0", marks=_SKIP_V0), "v1"])
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "sparse_block_size,num_sparse_blocks,page_size",
    [(64, 1, 64), (64, 3, 64), (128, 1, 128), (128, 3, 128)],
)
@torch.inference_mode()
def test_sparse_flash_attention_single_block_entry_gather(
    monkeypatch, version, sparse_block_size, num_sparse_blocks, page_size
):
    """Check scalar expansion, padded multi-entry expansion and v0 parity."""
    if version == "v1" and not _has_tle_pipeline():
        pytest.skip("v1 requires Ascend TLE PIPE and CANN sort")
    sfa = _ascend_module()
    run = sfa._run_pipeline
    launches = []

    def observe(ctx, outputs, kernels, num_vec, plan, *args):
        launches.append((plan.prepare_chunk, plan.inline_prep))
        return run(ctx, outputs, kernels, num_vec, plan, *args)

    monkeypatch.setattr(sfa, "_run_pipeline", observe)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        dtype=torch.bfloat16,
        heads=16,
        page_size=page_size,
        num_sparse_blocks=num_sparse_blocks,
        sparse_block=sparse_block_size,
        qlens=(8, 8),
        klens=(1024, 1024),
        mode=3,
        return_softmax_stats=True,
    )
    inputs["scale_value"] = 1.0 / math.sqrt(576)
    _assert_sfa_contract(inputs)
    if version == "v0":
        assert not launches
    elif sfa._get_core_num(inputs["query"].device)[0] == 20:
        entries = 1 if num_sparse_blocks == 1 else 4
        assert launches == [(entries * sparse_block_size, num_sparse_blocks == 1)]


@pytest.mark.sfa_regression
@pytest.mark.skipif(
    _V1_ONLY, reason="check workspace alignment in the full regression suite"
)
@_ASCEND_ONLY
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize("tokens", [15, 16, 17])
@torch.inference_mode()
def test_sparse_flash_attention_workspace_alignment(monkeypatch, version, tokens):
    """Offset KV views must preserve scratch alignment and bank spacing."""
    if version == "v1" and not _has_tle_pipeline():
        pytest.skip("v1 requires Ascend TLE PIPE and CANN sort")
    sfa = _ascend_module()
    allocate = sfa._allocate_bank_spaced_buffers
    allocations = []

    def check_buffers(ctx, specs):
        buffers = allocate(ctx, specs)
        allocations.append(len(buffers))
        for i, buf in enumerate(buffers):
            assert buf.data_ptr() % 512 == 0
            if i:
                distance = buf.data_ptr() - buffers[i - 1].data_ptr()
                assert (
                    distance % sfa.cfg.SCRATCH_PERIOD_BYTES
                    == sfa.cfg.SCRATCH_STEP_BYTES
                )
        return buffers

    monkeypatch.setattr(sfa, "_allocate_bank_spaced_buffers", check_buffers)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        dtype=torch.bfloat16,
        heads=2,
        qlens=(tokens,),
        klens=(256,),
        num_sparse_blocks=128,
        mode=0,
        return_softmax_stats=True,
    )
    inputs["scale_value"] = 1.0 / 24
    key = inputs["key"]
    ref = contract_cpu_reference(inputs)
    offsets = (0, 1, 2, 4, 16)
    storage = torch.empty(
        key.numel() + max(offsets), dtype=key.dtype, device=key.device
    )
    for offset in offsets:
        view = storage[offset : offset + key.numel()].view_as(key)
        view.copy_(key)
        assert view.is_contiguous() and view.storage_offset() == offset
        actual = flaggems_vllm.sparse_flash_attention(
            **dict(inputs, key=view, value=view)
        )
        for got, expected in zip(actual, ref):
            torch.testing.assert_close(
                got.float().cpu(), expected, atol=0.01, rtol=0.01
            )
    if tokens >= 16:
        assert len(allocations) == len(offsets)
        if sfa._get_core_num(key.device)[0] == 20:
            assert set(allocations) == ({7} if version == "v1" else {4})


@pytest.mark.sfa_regression
@_ASCEND_ONLY
@pytest.mark.parametrize("layout", ["BSND", "TND"])
@torch.inference_mode()
def test_sparse_flash_attention_bounds_nonpaged_lengths(layout):
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        heads=2,
        qlens=(8, 8, 8),
        klens=(128, 128, 128),
        query_layout=layout,
        kv_layout=layout,
        num_sparse_blocks=128,
        mode=0,
    )
    key = inputs["key"].view(3, 128, 512)
    for index in range(3):
        key[index].fill_(index + 1)
    indices = inputs["sparse_indices"].view(3, 8, -1)
    indices.fill_(-1)
    indices[:, :, 0] = 0
    if layout == "BSND":
        indices[0, :, 0] = 128
        lengths, expected = [129, -1, 128], [0, 0, 3]
    else:
        # A backwards end empties request 1. Request 2 starts at the
        # previous high-water mark, and its end is bounded by storage.
        indices[2, 1:, 0] = 256
        lengths, expected = [128, 64, 385], [1, 0, 2]
    inputs["actual_seq_lengths_kv"].copy_(torch.tensor(lengths, dtype=torch.int32))
    output = flaggems_vllm.sparse_flash_attention(**inputs)[0].view(3, 8, 2, 512).cpu()
    assert output[:, 0, 0, 0].tolist() == expected
    if layout == "TND":
        assert torch.count_nonzero(output[2, 1:]) == 0


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "tokens,splits",
    [(2, None), (3, 4), (5, 4), (8, 1), (64, 1)],
)
def test_sparse_flash_attention_small_head_plan(tokens, splits):
    ctx = SimpleNamespace(
        num_query_tokens=tokens,
        num_query_heads=2,
        num_sparse_blocks=2048,
        sparse_block_size=1,
    )
    plan = _ascend_module()._plan_pipeline(ctx, 20, True, None, 4096)
    if splits is None:
        assert plan is None
    else:
        assert plan.splits == splits
        assert plan.programs == min(20, tokens * splits)
        assert plan.cross_query == (tokens > 20)


@pytest.mark.sparse_flash_attention
@pytest.mark.parametrize("tokens", [5, 8])
@_ASCEND_ONLY
@torch.inference_mode()
def test_sparse_flash_attention_small_head_split(tokens):
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        dtype=torch.bfloat16,
        heads=2,
        num_sparse_blocks=2048,
        qlens=(1,) * tokens,
        klens=(4096,) * tokens,
        mode=0,
        return_softmax_stats=True,
    )
    inputs["scale_value"] = 1 / 24
    _assert_sfa_contract(inputs)


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize("remainder", [1, 2, 3, 4, 5])
def test_sparse_flash_attention_tail_budget(remainder):
    sfa = _ascend_module()
    ctx = SimpleNamespace(
        num_query_heads=32,
        num_query_tokens=4,
        num_sparse_blocks=2048 + remainder,
        sparse_block_size=1,
    )
    plan = sfa._plan_pipeline(ctx, 20, True, None, 4096)
    assert plan.tail_rows == (remainder if remainder <= 4 else 0)
    ctx.num_query_tokens = 2048
    for heads in (2, 64):
        ctx.num_query_heads = heads
        plan = sfa._plan_pipeline(ctx, 20, True, None, 4096)
        assert plan.splits == 1
        assert plan.partial_bytes <= sfa.cfg.MAX_TAIL_PARTIAL_BYTES
        if heads == 64 or remainder == 5:
            assert (plan.main_rows, plan.tail_rows, plan.partial_bytes) == (2560, 0, 0)
        else:
            assert plan.tail_rows == remainder
            assert plan.partial_bytes == 2048 * 16 * 514 * 4


@pytest.mark.sparse_flash_attention
@pytest.mark.parametrize("second_index", [2, -1])
@_ASCEND_ONLY
@torch.inference_mode()
def test_sparse_flash_attention_causal_prefix(second_index):
    # Position one can see exactly two entries. Filtering first and then
    # taking two valid entries would incorrectly include the third entry.
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        heads=2,
        qlens=(128,),
        klens=(128,),
        num_sparse_blocks=128,
        mode=3,
    )
    inputs["query"].zero_()
    inputs["query_rope"].zero_()
    inputs["key"].zero_()
    inputs["key"][0, 0].fill_(1)
    inputs["key"][0, 1].fill_(3)
    row = inputs["sparse_indices"][1, 0]
    row.fill_(-1)
    row[:3].copy_(torch.tensor([0, second_index, 1], dtype=torch.int32))
    output = flaggems_vllm.sparse_flash_attention(**inputs)[0]
    assert (output[1].cpu() == 1).all()


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@torch.inference_mode()
def test_sparse_flash_attention_nope():
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        dtype=torch.bfloat16,
        heads=2,
        qlens=(16,),
        klens=(512,),
        num_sparse_blocks=128,
        mode=3,
        return_softmax_stats=True,
    )
    inputs["scale_value"] = 1 / 24
    inputs["query_rope"].zero_()
    inputs["key_rope"].zero_()
    expected = contract_cpu_reference(inputs)
    with pytest.raises(ValueError, match="both"):
        flaggems_vllm.sparse_flash_attention(**dict(inputs, query_rope=None))
    actual = flaggems_vllm.sparse_flash_attention(
        **dict(inputs, query_rope=None, key_rope=None)
    )
    # Some vLLM-Ascend tilers require both RoPE tensors. Zero RoPE adds
    # nothing to the attention scores at the same scale.
    native = load_vllm_sfa()(**dict(inputs, return_softmax_lse=False))[0]
    torch.testing.assert_close(actual[0], native, atol=0.01, rtol=0.01)
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value.float().cpu(), reference, atol=0.01, rtol=0.01)


@pytest.mark.sparse_flash_attention
@pytest.mark.parametrize("tokens,rows", [(4, 2048), (21, 2048), (16, 4096)])
@_ASCEND_ONLY
@torch.inference_mode()
def test_sparse_flash_attention_tile_masks(tokens, rows):
    # Cover split and cross-query launches, plus multi-chunk preparation.
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        dtype=torch.bfloat16,
        heads=2,
        qlens=(tokens,),
        klens=(4352,),
        num_sparse_blocks=rows,
        mode=3,
        return_softmax_stats=True,
    )
    inputs["scale_value"] = 1 / 24
    indices = inputs["sparse_indices"].view(tokens, rows)
    indices[0::7].fill_(-1)
    indices[1::7, -1] = -1
    indices[2::7, 512:1024] = -1
    indices[3::7, ::3] = -1
    indices[4::7, 33:] = -1
    indices[5::7, 1:512] = 0
    if rows >= 4096:
        indices[1, :2048] = -1
        indices[2, 2048:] = -1
        indices[3, :4096] = -1
    expected = contract_cpu_reference(inputs)
    for result, reference in zip(
        flaggems_vllm.sparse_flash_attention(**inputs), expected
    ):
        torch.testing.assert_close(
            result.float().cpu(), reference, atol=0.01, rtol=0.01
        )


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize("rows,boundary", [(128, 64), (2048, 512)])
@torch.inference_mode()
def test_sparse_flash_attention_prefix_boundaries(rows, boundary):
    # Exercise both inline single-tile and standalone multi-tile preparation.
    # Alternating holes force the generic mask across group and tile boundaries.
    inputs = make_contract_inputs(
        flaggems_vllm.device,
        dtype=torch.bfloat16,
        heads=2,
        qlens=(24, 24),
        klens=(44, boundary + 12),
        num_sparse_blocks=rows,
        mode=3,
        return_softmax_stats=True,
    )
    inputs["scale_value"] = 1 / 24
    indices = torch.full((48, 1, rows), -1, dtype=torch.int32)
    for token in range(48):
        end = (21 if token < 24 else boundary - 11) + token % 24
        indices[token, 0, :end] = torch.arange(end).flip(0)
        if token % 2:
            indices[token, 0, 5] = -1
    inputs["sparse_indices"].copy_(indices)
    for result, reference in zip(
        flaggems_vllm.sparse_flash_attention(**inputs), contract_cpu_reference(inputs)
    ):
        torch.testing.assert_close(
            result.float().cpu(), reference, atol=0.01, rtol=0.01
        )


@pytest.mark.sparse_flash_attention
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "tokens,heads,blocks,block_size,expect_sort,expect_inline",
    [
        (16, 128, 2048, 1, False, False),
        (40, 128, 2048, 1, False, False),
        (41, 128, 2048, 1, True, False),
        (16, 16, 3, 64, False, False),
        (16, 16, 1, 64, False, True),
    ],
)
def test_sparse_flash_attention_pipeline_plan_heuristics(
    tokens, heads, blocks, block_size, expect_sort, expect_inline
):
    ctx = SimpleNamespace(
        num_query_tokens=tokens,
        num_query_heads=heads,
        num_sparse_blocks=blocks,
        sparse_block_size=block_size,
    )
    plan = _ascend_module()._plan_pipeline(ctx, 20, True, None, 48000)
    assert plan is not None
    assert plan.allow_exact_sort is expect_sort
    assert plan.inline_prep is expect_inline


# ============================================================================
# Hygon DCU tests (sparse_flash_attention + flash_mla_sparse_fwd)
# ============================================================================


@pytest.mark.flash_mla_sparse_fwd
@_HYGON_ONLY
def test_hygon_flash_mla_sparse_version_contract_and_v0_tle_isolation(monkeypatch):
    device = flaggems_vllm.device
    q = torch.randn(4, 64, 576, device=device, dtype=torch.bfloat16) * 0.1
    kv = torch.randn(256, 1, 576, device=device, dtype=torch.bfloat16) * 0.1
    idx = torch.randint(0, 256, (4, 1, 128), device=device, dtype=torch.int32)

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v2")
    with pytest.raises(NotImplementedError):
        flaggems_vllm.flash_mla_sparse_fwd(q, kv, idx, 576**-0.5)

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "invalid")
    with pytest.raises(ValueError):
        flaggems_vllm.flash_mla_sparse_fwd(q, kv, idx, 576**-0.5)

    # Verify Hygon sparse MLA never imports triton.experimental.tle in v0,
    # and does import it in v1.
    real_import = builtins.__import__
    imported = []

    def guarded(name, globals=None, *args, **kwargs):
        caller = (globals or {}).get("__name__", "")
        if name.startswith("triton.experimental.tle") and caller.startswith(
            "flaggems_vllm"
        ):
            imported.append(name)
        return real_import(name, globals, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    flaggems_vllm.flash_mla_sparse_fwd(q, kv, idx, 576**-0.5)
    torch.cuda.synchronize()
    assert imported == [], f"v0 unexpectedly imported TLE: {imported}"

    imported.clear()
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    flaggems_vllm.flash_mla_sparse_fwd(q, kv, idx, 576**-0.5)
    torch.cuda.synchronize()
    assert imported, "v1 did not import triton.experimental.tle"


@pytest.mark.sparse_flash_attention
@pytest.mark.flash_mla_sparse_fwd
@_HYGON_ONLY
@torch.inference_mode()
def test_hygon_sfa_exports_isolated_and_signature_parity():
    hygon_ops = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops"
    )
    generic_sparse = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.ops.flashmla_sparse"
    )
    hygon_sparse_fwd = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops.flashmla_sparse"
    )
    hygon_sfa = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops.sparse_flash_attention"
    )

    assert hygon_sfa.__all__ == ["sparse_flash_attention"]
    assert hygon_sparse_fwd.__all__ == ["flash_mla_sparse_fwd"]
    assert flaggems_vllm.flash_mla_sparse_fwd is hygon_sparse_fwd.flash_mla_sparse_fwd
    # Ensure no duplicate flash_mla_sparse_fwd.py module collides with #1455.
    assert (
        importlib.util.find_spec(  # noqa: flaggems_vllm_dispatch
            "flaggems_vllm.runtime.backend._hygon.ops.flash_mla_sparse_fwd"
        )
        is None
    )
    for forbidden in (
        "FlashMLASchedMeta",
        "get_mla_metadata",
        "is_flashmla_dense_supported",
        "is_flashmla_sparse_supported",
        "compute_global_topk_indices_and_lens",
        "triton_convert_req_index_to_global_index",
    ):
        assert (
            forbidden not in hygon_ops.__all__
        ), f"{forbidden} must not be exported from _hygon/ops/__init__.py"

    assert inspect.signature(flaggems_vllm.flash_mla_sparse_fwd) == inspect.signature(
        generic_sparse.flash_mla_sparse_fwd
    )
    if _HAS_DAS_FLASHMLA:
        assert list(
            inspect.signature(flaggems_vllm.flash_mla_sparse_fwd).parameters
        ) == list(inspect.signature(_DAS_FLASHMLA.flash_mla_sparse_fwd).parameters)


@pytest.mark.sparse_flash_attention
@pytest.mark.op_timeout(5400)
@_HYGON_ONLY
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                heads=16,
                num_sparse_blocks=256,
                page_size=64,
                sparse_block=1,
                query_layout="TND",
                kv_layout="PA_BSND",
                qlens=(2, 3),
                klens=(512, 576),
                mode=3,
                return_softmax_stats=True,
            ),
            id="tnd_pa_bsnd_bf16_sbs1_ps64_causal",
        ),
        pytest.param(
            dict(
                dtype=torch.float16,
                heads=32,
                num_sparse_blocks=128,
                sparse_block=1,
                query_layout="BSND",
                kv_layout="BSND",
                qlens=(2, 2),
                klens=(256, 256),
                mode=0,
                return_softmax_stats=True,
                omitted_lengths=True,
            ),
            id="bsnd_bsnd_fp16_sbs1_noncausal",
        ),
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                heads=16,
                num_sparse_blocks=32,
                page_size=64,
                sparse_block=4,
                query_layout="TND",
                kv_layout="PA_BSND",
                qlens=(2, 3),
                klens=(211, 173),
                mode=3,
                return_softmax_stats=True,
            ),
            id="tnd_pa_bsnd_bf16_sbs4_ps64_causal",
        ),
        pytest.param(
            dict(
                dtype=torch.float16,
                heads=64,
                num_sparse_blocks=16,
                page_size=128,
                sparse_block=16,
                query_layout="TND",
                kv_layout="PA_BSND",
                qlens=(1, 4),
                klens=(300, 260),
                mode=3,
                return_softmax_stats=True,
            ),
            id="tnd_pa_bsnd_fp16_sbs16_ps128_causal",
        ),
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                heads=32,
                num_sparse_blocks=16,
                page_size=96,
                sparse_block=16,
                query_layout="TND",
                kv_layout="PA_BSND",
                qlens=(2, 2),
                klens=(220, 250),
                mode=3,
                return_softmax_stats=True,
            ),
            id="tnd_pa_bsnd_bf16_sbs16_nonpow2_ps96",
        ),
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                heads=16,
                num_sparse_blocks=64,
                page_size=48,
                sparse_block=1,
                query_layout="TND",
                kv_layout="PA_BSND",
                qlens=(3, 2),
                klens=(180, 140),
                mode=0,
                return_softmax_stats=True,
            ),
            id="tnd_pa_bsnd_bf16_sbs1_nonpow2_ps48",
        ),
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                heads=16,
                num_sparse_blocks=64,
                sparse_block=1,
                query_layout="TND",
                kv_layout="TND",
                qlens=(2, 3),
                klens=(190, 160),
                mode=3,
                return_softmax_stats=True,
            ),
            id="tnd_tnd_bf16_sbs1_causal",
        ),
        pytest.param(
            dict(
                dtype=torch.float16,
                heads=32,
                num_sparse_blocks=16,
                sparse_block=8,
                query_layout="TND",
                kv_layout="TND",
                qlens=(2, 1),
                klens=(160, 120),
                mode=0,
                return_softmax_stats=True,
            ),
            id="tnd_tnd_fp16_sbs8_noncausal",
        ),
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                heads=16,
                num_sparse_blocks=16,
                sparse_block=4,
                query_layout="BSND",
                kv_layout="BSND",
                qlens=(2, 2),
                klens=(180, 160),
                mode=3,
                return_softmax_stats=True,
            ),
            id="bsnd_bsnd_bf16_sbs4_causal",
        ),
        pytest.param(
            dict(
                dtype=torch.bfloat16,
                heads=16,
                num_sparse_blocks=16,
                page_size=64,
                sparse_block=1,
                query_layout="TND",
                kv_layout="PA_BSND",
                qlens=(2, 2),
                klens=(128, 128),
                mode=3,
                return_softmax_stats=False,
                all_padding=True,
            ),
            id="tnd_pa_bsnd_all_padding",
        ),
    ],
)
@torch.inference_mode()
def test_hygon_sfa_contract_accuracy(monkeypatch, version, config):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs = make_contract_inputs(flaggems_vllm.device, **config)
    inputs["scale_value"] = 1.0 / math.sqrt(576)
    actual = flaggems_vllm.sparse_flash_attention(**inputs)
    expected = contract_cpu_reference(inputs)
    assert isinstance(actual, tuple) and len(actual) == 3
    if config.get("return_softmax_stats"):
        for tensor, ref in zip(actual, expected):
            torch.testing.assert_close(
                tensor.float().cpu(), ref, atol=0.01, rtol=0.01, equal_nan=False
            )
    else:
        torch.testing.assert_close(
            actual[0].float().cpu(), expected[0], atol=0.01, rtol=0.01, equal_nan=False
        )
        assert actual[1].numel() == 0 and actual[2].numel() == 0


@pytest.mark.flash_mla_sparse_fwd
@pytest.mark.op_timeout(5400)
@_HYGON_ONLY
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize(
    "s_q,h_q,d_qk,s_kv,topk,dtype,sink,tlen",
    [
        (0, 64, 576, 128, 128, torch.bfloat16, False, False),
        (1, 64, 576, 4096, 2048, torch.bfloat16, False, False),
        (4, 64, 576, 4096, 2048, torch.bfloat16, False, False),
        (8, 128, 576, 4096, 2048, torch.bfloat16, True, True),
        (9, 64, 512, 2048, 640, torch.bfloat16, True, True),
        (4, 64, 512, 9000, 8320, torch.bfloat16, True, False),
        (65, 64, 576, 4096, 2048, torch.bfloat16, False, False),
        (17, 32, 576, 1024, 300, torch.bfloat16, True, True),
        (17, 96, 512, 1024, 256, torch.bfloat16, True, True),
        (5, 16, 576, 512, 128, torch.bfloat16, True, False),
        (5, 8, 512, 512, 100, torch.bfloat16, False, True),
        (7, 64, 576, 2048, 512, torch.float16, True, True),
        (7, 64, 512, 2048, 512, torch.float16, False, False),
        (4, 64, 576, 128, 17, torch.bfloat16, False, False),
    ],
)
@torch.inference_mode()
def test_hygon_sfa_sparse_fwd_matrix(
    monkeypatch, version, s_q, h_q, d_qk, s_kv, topk, dtype, sink, tlen
):
    device = flaggems_vllm.device
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    torch.manual_seed(100 + s_q + h_q + d_qk + topk)
    q = torch.randn(s_q, h_q, d_qk, device=device, dtype=dtype) * 0.1
    kv = torch.randn(s_kv, 1, d_qk, device=device, dtype=dtype) * 0.1
    indices = torch.randint(0, s_kv, (s_q, 1, topk), device=device, dtype=torch.int32)
    if s_q >= 2 and topk >= 4:
        indices[0, 0, :] = -1
        indices[1, 0, 0] = -2147483648
        indices[1, 0, 1] = s_kv
        indices[1, 0, 2] = 2147483647
    attn_sink = None
    if sink:
        attn_sink = torch.randn(h_q, device=device, dtype=torch.float32)
        if h_q >= 2:
            attn_sink[0] = float("inf")
            attn_sink[1] = float("-inf")
    topk_length = None
    if tlen:
        topk_length = torch.randint(
            0, topk + 1, (s_q,), device=device, dtype=torch.int32
        )
        if s_q >= 1:
            topk_length[0] = 0
    sm_scale = d_qk**-0.5

    out, ml, lse = flaggems_vllm.flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, 512, attn_sink, topk_length
    )
    ref_o, ref_ml, ref_lse = hygon_sparse_fwd_reference(
        q, kv, indices, sm_scale, 512, attn_sink, topk_length
    )
    assert out.shape == (s_q, h_q, 512) and out.dtype == dtype
    assert ml.shape == (s_q, h_q) and ml.dtype == torch.float32
    assert lse.shape == (s_q, h_q) and lse.dtype == torch.float32
    if s_q > 0:
        torch.testing.assert_close(out, ref_o, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(ml, ref_ml, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
        if (
            _HAS_DAS_FLASHMLA
            and dtype == torch.bfloat16
            and h_q in (16, 64, 128)
            and topk >= 64
            and topk % 64 == 0
        ):
            # Pass a cloned indices buffer because FlashMLA-das may sort
            # indices in place on gfx936. Compare out and lse against
            # FlashMLA-das (its small-batch d_qk=576 split-KV kernel leaves
            # the 2nd return tensor uninitialized while out/lse are exact;
            # max_logits is verified against hygon_sparse_fwd_reference above).
            das_o, _, das_lse = _DAS_FLASHMLA.flash_mla_sparse_fwd(
                q, kv, indices.clone(), sm_scale, 512, attn_sink, topk_length
            )
            torch.testing.assert_close(out, das_o, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(lse, das_lse, atol=1e-3, rtol=1e-3)


@pytest.mark.flash_mla_sparse_fwd
@_HYGON_ONLY
@pytest.mark.parametrize("version", ["v0", "v1"])
@torch.inference_mode()
def test_hygon_sfa_sparse_fwd_over_2gib_kv(monkeypatch, version):
    device = flaggems_vllm.device
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    torch.manual_seed(777)
    s_kv = 2_100_000  # 2.1M * 576 * 2B = 2.42 GiB (> 2 GiB)
    q = torch.randn(4, 64, 576, device=device, dtype=torch.bfloat16) * 0.1
    kv = torch.empty((s_kv, 1, 576), device=device, dtype=torch.bfloat16)
    kv[:256].normal_(0, 0.1)
    kv[-256:].normal_(0, 0.1)
    indices = torch.empty((4, 1, 128), device=device, dtype=torch.int32)
    indices[:, 0, :64] = torch.arange(64, device=device, dtype=torch.int32)
    indices[:, 0, 64:] = torch.arange(s_kv - 64, s_kv, device=device, dtype=torch.int32)
    out, ml, lse = flaggems_vllm.flash_mla_sparse_fwd(q, kv, indices, 576**-0.5)
    sel = torch.cat([kv[:64], kv[-64:]], dim=0)
    compact_idx = (
        torch.arange(128, device=device, dtype=torch.int32)
        .view(1, 1, 128)
        .expand(4, 1, 128)
        .contiguous()
    )
    ref_o, ref_ml, ref_lse = hygon_sparse_fwd_reference(q, sel, compact_idx, 576**-0.5)
    torch.testing.assert_close(out, ref_o, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(ml, ref_ml, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)


@pytest.mark.flash_mla_sparse_fwd
@_HYGON_ONLY
@pytest.mark.parametrize(
    "arch_name,expect_gfx936",
    [
        ("gfx936", True),
        ("gfx936:sramecc+:xnack-", True),
        ("gfx938", False),
        ("gfx938:sramecc+:xnack-", False),
        ("unknown", False),
    ],
)
def test_hygon_flash_mla_sparse_arch_dispatch(monkeypatch, arch_name, expect_gfx936):
    mod = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops.flashmla_sparse"
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(gcnArchName=arch_name),
    )
    called = []

    def fake_gfx936(*args, **kwargs):
        called.append("gfx936")
        return ("gfx936",)

    def fake_default(*args, **kwargs):
        called.append("default")
        return ("default",)

    monkeypatch.setattr(mod, "_flash_mla_sparse_fwd_gfx936", fake_gfx936)
    monkeypatch.setattr(mod, "_flash_mla_sparse_fwd_default", fake_default)
    q = torch.empty((1, 64, 576), device=flaggems_vllm.device, dtype=torch.bfloat16)
    kv = torch.empty((16, 1, 576), device=flaggems_vllm.device, dtype=torch.bfloat16)
    idx = torch.zeros((1, 1, 16), device=flaggems_vllm.device, dtype=torch.int32)
    res = flaggems_vllm.flash_mla_sparse_fwd(q, kv, idx, 576**-0.5)
    expected = "gfx936" if expect_gfx936 else "default"
    assert called == [expected] and res == (expected,)


@pytest.mark.sparse_flash_attention
@_HYGON_ONLY
@pytest.mark.parametrize("version", ["v0", "v1"])
@torch.inference_mode()
def test_hygon_sfa_dynamic_batch_topk_zero_recompilation(monkeypatch, version):
    """Varying batch (requests) and topk (sparse_count) must not recompile SFA."""
    sfa_mod = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops.sparse_flash_attention"
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)

    def _compiled_kernel_count(jit_fn):
        if hasattr(jit_fn, "device_caches"):
            return sum(len(entry[0]) for entry in jit_fn.device_caches.values())
        if hasattr(jit_fn, "cache"):
            return sum(len(entry) for entry in jit_fn.cache.values())
        raise AssertionError("Unable to inspect Triton JITFunction cache")

    def _run_case(qlens, topk):
        klens = tuple(max(topk + 64, 256) for _ in qlens)
        inputs = make_contract_inputs(
            flaggems_vllm.device,
            dtype=torch.bfloat16,
            heads=16,
            num_sparse_blocks=topk,
            page_size=64,
            query_layout="TND",
            kv_layout="PA_BSND",
            qlens=qlens,
            klens=klens,
            mode=3,
            return_softmax_stats=True,
        )
        inputs["scale_value"] = 1.0 / math.sqrt(576)
        actual = flaggems_vllm.sparse_flash_attention(**inputs)
        expected = contract_cpu_reference(inputs)
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(
                got.float().cpu(), ref, atol=0.01, rtol=0.01, equal_nan=False
            )

    # Warm up both small-batch (<=128, split-KV) and large-batch (>128) buckets.
    _run_case((2, 3), 128)
    _run_case((1,) * 160, 64)

    partials_before = _compiled_kernel_count(sfa_mod._sfa_attention_partials)
    merge_before = _compiled_kernel_count(sfa_mod._sfa_merge_partials)
    assert partials_before > 0 and merge_before > 0

    # Vary requests (1, 3, 7, 17, 165) and topk (96, 192, 256, 320, 512):
    # zero new Triton kernel compilations may occur.
    for qlens, topk in [
        ((4,), 256),
        ((1, 2, 3), 96),
        ((1, 2, 1, 2, 1, 1, 2), 320),
        ((1,) * 17, 512),
        ((1,) * 165, 192),
    ]:
        _run_case(qlens, topk)

    assert _compiled_kernel_count(sfa_mod._sfa_attention_partials) == partials_before
    assert _compiled_kernel_count(sfa_mod._sfa_merge_partials) == merge_before


@pytest.mark.flash_mla_sparse_fwd
@_HYGON_ONLY
@torch.inference_mode()
def test_hygon_sfa_dynamic_shape_zero_recompilation_and_abi_fallback(monkeypatch):
    device = flaggems_vllm.device
    native = _hygon_native_module()
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    monkeypatch.setattr(native, "_FAST_LAUNCH_ENABLED", True)
    native._NATIVE_CACHE.clear()
    native._MERGE_CACHE.clear()

    def _compiled_kernel_count(jit_fn):
        if hasattr(jit_fn, "device_caches"):
            return sum(len(entry[0]) for entry in jit_fn.device_caches.values())
        if hasattr(jit_fn, "cache"):
            return sum(len(entry) for entry in jit_fn.cache.values())
        raise AssertionError("Unable to inspect Triton JITFunction cache")

    kv = torch.randn(4096, 1, 576, device=device, dtype=torch.bfloat16) * 0.1
    # Warmup one single-split shape (s_q=128) and one split-KV shape (s_q=4).
    for s_q, topk in [(128, 256), (4, 1024)]:
        q = torch.randn(s_q, 64, 576, device=device, dtype=torch.bfloat16) * 0.1
        idx = torch.randint(0, 4096, (s_q, 1, topk), device=device, dtype=torch.int32)
        flaggems_vllm.flash_mla_sparse_fwd(q, kv, idx, 576**-0.5)
    native_compiled_before = _compiled_kernel_count(native._sfa_native_gfx936_kernel)
    merge_compiled_before = _compiled_kernel_count(native._merge_mla_partials)
    assert native_compiled_before > 0 and merge_compiled_before > 0
    native_count_after_warmup = len(native._NATIVE_CACHE)
    merge_count_after_warmup = len(native._MERGE_CACHE)
    fast_launch_active = native_count_after_warmup > 0
    if fast_launch_active:
        assert native_count_after_warmup == 2
        assert merge_count_after_warmup == 1

    # Varying s_q, topk, and splits within the same split bucket must not recompile.
    for s_q, topk in [(96, 512), (160, 1024), (5, 2048), (6, 1536)]:
        q = torch.randn(s_q, 64, 576, device=device, dtype=torch.bfloat16) * 0.1
        idx = torch.randint(0, 4096, (s_q, 1, topk), device=device, dtype=torch.int32)
        flaggems_vllm.flash_mla_sparse_fwd(q, kv, idx, 576**-0.5)
    assert (
        _compiled_kernel_count(native._sfa_native_gfx936_kernel)
        == native_compiled_before
    )
    assert _compiled_kernel_count(native._merge_mla_partials) == merge_compiled_before
    if fast_launch_active:
        assert len(native._NATIVE_CACHE) == native_count_after_warmup
        assert len(native._MERGE_CACHE) == merge_count_after_warmup

    # Simulate HIPLauncher ABI mismatch and verify transparent fallback succeeds.
    q = torch.randn(4, 64, 576, device=device, dtype=torch.bfloat16) * 0.1
    idx = torch.randint(0, 4096, (4, 1, 256), device=device, dtype=torch.int32)
    ref_o, ref_ml, ref_lse = hygon_sparse_fwd_reference(q, kv, idx, 576**-0.5)

    def broken_launch(*args, **kwargs):
        raise TypeError("simulated HIPLauncher ABI drift")

    monkeypatch.setattr(native, "_FAST_LAUNCH_ENABLED", True)
    if native._NATIVE_CACHE:
        bad_key = next(iter(native._NATIVE_CACHE))
        _, coop, scratch_args, func, pmeta, c_args = native._NATIVE_CACHE[bad_key]
        native._NATIVE_CACHE[bad_key] = (
            broken_launch,
            coop,
            scratch_args,
            func,
            pmeta,
            c_args,
        )
    out, ml, lse = flaggems_vllm.flash_mla_sparse_fwd(q, kv, idx, 576**-0.5)
    torch.testing.assert_close(out, ref_o, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(ml, ref_ml, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
