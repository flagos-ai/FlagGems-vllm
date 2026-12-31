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

"""Reference and accuracy tests for the Ascend and platform-agnostic compressor."""

from __future__ import annotations

import builtins
import functools
import importlib
import sys
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

import flaggems_vllm
from tests import compressor_cases as case_registry
from tests import conftest as test_config
from tests.compressor_cases import (
    ALL_CASES,
    DeepSeekV4CompressorCase,
    ascendc_norm_rope_dtype,
    assert_kv_cache_close,
    clone_inputs,
    clone_mutable_inputs,
    compressor_torch,
    make_hygon_inputs,
    make_inputs,
    reference_compress_norm_rope_store,
    reference_deepseek_v4_compressor,
    reference_hcu_linear_bf16_fp32,
    reference_save_partial_states,
    split_operator_inputs,
    valid_output_rows,
    written_kv_slots,
)

_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
_IS_HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()
_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"

# The AscendC baseline comes from the vllm-ascend custom operator library.
_HAS_ASCENDC = False
if _IS_ASCEND:
    try:
        from vllm_ascend.utils import enable_custom_op as _enable_vllm_ascend_custom_op

        _HAS_ASCENDC = bool(_enable_vllm_ascend_custom_op())
    except Exception:
        _HAS_ASCENDC = False
_HAS_ASCENDC = (
    _HAS_ASCENDC
    and hasattr(torch.ops, "_C_ascend")
    and hasattr(torch.ops._C_ascend, "compressor")
)

VERSIONS = ("v0", "v1")
QUICK_CASES = ("Prefill2", "Prefill0_b2", "decode3", "decode5", "prefill_b2_nonzero_c1")

# The registry always passes cu_seqlens, start_pos and a page table. These variants
# switch one optional input off or on: seqused limits every request to a prefix of
# its tokens, no_cu drops cu_seqlens, no_start starts at position 0, and no_table
# maps logical blocks to physical blocks directly. Without cu_seqlens or without a
# page table the cache rows of different requests would coincide, so those two
# variants only use single-request cases.
_SEQUSED = {
    "Prefill2": (2000,),
    "prefill_b2_nonzero_c1": (300, 700),
    "decode5": (1, 2, 3, 0, 3, 2, 1, 0),
}
OPTIONAL_INPUT_CASES = (
    ("Prefill2", "seqused"),
    ("prefill_b2_nonzero_c1", "seqused"),
    ("decode5", "seqused"),
    ("Prefill2", "no_cu"),
    ("Prefill2", "no_start"),
    ("decode5", "no_start"),
    ("Prefill0_b2", "no_start"),
    ("Prefill2", "no_table"),
    ("Prefill0", "no_table"),
    ("decode0_start8195", "no_table"),
)
_CASES = [(name, None) for name in ALL_CASES] + list(OPTIONAL_INPUT_CASES)
_CASE_IDS = [
    name if variant is None else f"{name}-{variant}" for name, variant in _CASES
]
# The native AscendC operator takes only what vLLM hands it (seen on CANN 9.1.0 /
# 9.2.1): without a page table or without cu_seqlens on a prefill batch its tiling
# fails, a request with seqused == 0 raises an AI Core exception, and the three
# _rank3 (BSH) cases trigger a device failure that aborts subsequent kernels.
# Those inputs are compared with the torch reference only.
ASCENDC_CASES = [
    (name, variant)
    for name, variant in _CASES
    if variant not in ("no_table", "no_cu")
    and not name.endswith("_rank3")
    and (name, variant) != ("decode5", "seqused")
]

# Triton kernels and the reference differ in fp32 accumulation order, so compare
# with the same tolerance the source repository used against the AscendC operator.
RTOL = 0.05
ATOL = 0.05


def _ascend_module():
    # The registered entry is the Ascend backend function; take its module.
    return importlib.import_module(flaggems_vllm.compressor.__module__)


def _synchronize():
    getattr(torch, flaggems_vllm.device).synchronize()


def _variant_inputs(case_name, variant, device):
    if variant in ("no_table", "no_cu", "seqused") or case_name.endswith("_rank3"):
        inputs = make_inputs(case_name, device=device, seed=42)
    else:
        inputs = make_inputs(
            case_name,
            device=device,
            seed=42,
            norm_rope_dtype=ascendc_norm_rope_dtype(),
        )
    if variant == "seqused":
        values = _SEQUSED[case_name]
        inputs["seqused"] = torch.tensor(values, dtype=torch.int32, device=device)
    elif variant == "no_cu":
        inputs["cu_seqlens"] = None
    elif variant == "no_start":
        inputs["start_pos"] = None
    elif variant == "no_table":
        inputs["state_block_table"] = None
    return inputs


def _reference_layout(inputs):
    """(start position, used tokens, compressed groups) per request as the reference sees them."""
    if inputs["x"].dim() == 3:
        used = [inputs["x"].shape[1]] * inputs["x"].shape[0]
    elif inputs["cu_seqlens"] is not None:
        cumulative = inputs["cu_seqlens"].cpu().tolist()
        used = [
            cumulative[index + 1] - cumulative[index]
            for index in range(len(cumulative) - 1)
        ]
    else:
        used = [inputs["x"].shape[0]]
    if inputs["seqused"] is not None:
        used = inputs["seqused"].cpu().tolist()
    starts = (
        [0] * len(used)
        if inputs["start_pos"] is None
        else inputs["start_pos"].cpu().tolist()
    )
    ratio = inputs["cmp_ratio"]
    groups = [
        max((start + max(count, 0)) // ratio - start // ratio, 0)
        for start, count in zip(starts, used)
    ]
    return starts, used, groups


def _valid_rows(inputs):
    """Number of output rows the reference fills; every later row must stay zero."""
    return sum(_reference_layout(inputs)[2])


@functools.lru_cache(maxsize=None)
def _torch_golden(case_name, variant):
    """Golden output and golden cache of the CPU reference; inputs are seeded, so once per case.

    The inputs are drawn on the device and moved to the CPU: the device generator gives other
    values than the CPU generator, and the operator under test draws on the device.
    """
    with torch.inference_mode(False):
        golden_inputs = {
            key: value.cpu() if torch.is_tensor(value) else value
            for key, value in _variant_inputs(
                case_name, variant, flaggems_vllm.device
            ).items()
        }
        golden_output = compressor_torch(**golden_inputs)
    return golden_inputs, golden_output


def _assert_outputs_close(actual, expected, inputs):
    valid_rows = _valid_rows(inputs)
    actual_rows = actual.reshape(-1, actual.shape[-1])
    expected_rows = expected.reshape(-1, expected.shape[-1])
    torch.testing.assert_close(
        actual_rows[:valid_rows].float(),
        expected_rows[:valid_rows].float(),
        rtol=RTOL,
        atol=ATOL,
    )
    padding = actual_rows[valid_rows:]
    if padding.numel():
        torch.testing.assert_close(padding, torch.zeros_like(padding), rtol=0, atol=0)


def _skip_unless_selected(case_name, variant):
    if test_config.QUICK_MODE and (variant is not None or case_name not in QUICK_CASES):
        pytest.skip("excluded by --quick")


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("case_name, variant", _CASES, ids=_CASE_IDS)
def test_build_compressor_metadata_matches_the_reference_layout(case_name, variant):
    """The CPU builder follows the row layout of the torch reference for the same inputs."""
    inputs = _variant_inputs(case_name, variant, "cpu")
    table = inputs["state_block_table"]
    metadata = _ascend_module().build_compressor_metadata(
        x_shape=tuple(inputs["x"].shape),
        rope_rows=inputs["rope_sin"].shape[0],
        state_block_table_batch=None if table is None else table.shape[0],
        cu_seqlens=inputs["cu_seqlens"],
        seqused=inputs["seqused"],
        start_pos=inputs["start_pos"],
        cmp_ratio=inputs["cmp_ratio"],
    )
    starts, used, groups = _reference_layout(inputs)
    assert metadata.start_vals == tuple(starts)
    assert metadata.seq_used == tuple(used)
    if inputs["x"].dim() == 3:
        batch, seq_len, _ = inputs["x"].shape
        out_per_batch = -(-seq_len // inputs["cmp_ratio"])
        assert metadata.token_bases == tuple(index * seq_len for index in range(batch))
        assert metadata.output_bases == tuple(
            index * out_per_batch for index in range(batch)
        )
        assert metadata.max_groups == tuple(
            min(group, out_per_batch) for group in groups
        )
        assert metadata.flat_rows == batch * out_per_batch
        assert metadata.out_per_batch == out_per_batch
    else:
        rope_rows = inputs["rope_sin"].shape[0]
        if inputs["cu_seqlens"] is not None:
            cumulative = inputs["cu_seqlens"].tolist()
            assert metadata.token_bases == tuple(cumulative[:-1])
        else:
            assert metadata.token_bases == (0,)
        assert metadata.flat_rows == rope_rows
        assert metadata.out_per_batch == 0
        bases, expected_groups, cursor = [], [], 0
        for group in groups:
            bases.append(cursor)
            taken = max(min(group, rope_rows - cursor), 0)
            expected_groups.append(taken)
            cursor += taken
        assert metadata.output_bases == tuple(bases)
        assert metadata.max_groups == tuple(expected_groups)
    assert sum(metadata.max_groups) == metadata.cursor == _valid_rows(inputs)


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend NPU")
def test_build_compressor_metadata_rejects_invalid_arguments():
    build = _ascend_module().build_compressor_metadata
    valid = dict(
        rope_rows=4,
        state_block_table_batch=None,
        cu_seqlens=None,
        seqused=None,
        start_pos=None,
        cmp_ratio=4,
    )
    with pytest.raises(ValueError):
        build(x_shape=(2, 2, 2, 2), **valid)
    with pytest.raises(ValueError):
        build(x_shape=(8, 16), **{**valid, "cmp_ratio": 0})
    with pytest.raises(ValueError):  # several requests need cu_seqlens
        build(x_shape=(8, 16), **{**valid, "state_block_table_batch": 3})


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case_name, variant", _CASES, ids=_CASE_IDS)
@torch.inference_mode()
def test_compressor_matches_torch_golden(monkeypatch, version, case_name, variant):
    _skip_unless_selected(case_name, variant)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs = _variant_inputs(case_name, variant, flaggems_vllm.device)
    golden_inputs, golden_output = _torch_golden(case_name, variant)
    tensor_inputs, config = split_operator_inputs(clone_inputs(inputs))

    actual = flaggems_vllm.compressor(**tensor_inputs, **config)
    _synchronize()

    _assert_outputs_close(actual.cpu(), golden_output, inputs)
    # The reference also updates state_cache in place with the same projections.
    torch.testing.assert_close(
        tensor_inputs["state_cache"].cpu(),
        golden_inputs["state_cache"],
        rtol=RTOL,
        atol=ATOL,
    )


_ASCENDC_FP32_CACHE: dict[tuple[torch.dtype, str], bool] = {}


def _with_fp32_norm_rope(inputs: dict[str, object]) -> dict[str, object]:
    out = dict(inputs)
    for key in ("norm_weight", "rope_sin", "rope_cos"):
        val = out.get(key)
        if torch.is_tensor(val) and val.dtype != torch.float32:
            out[key] = val.to(torch.float32)
    return out


def _call_ascendc_aligned(inputs: dict[str, object]):
    x = inputs["x"]
    assert torch.is_tensor(x)
    cache_key = (x.dtype, str(x.device))
    if _ASCENDC_FP32_CACHE.get(cache_key, False):
        aligned = _with_fp32_norm_rope(inputs)
        official_inputs = clone_inputs(aligned)
        return (
            aligned,
            official_inputs,
            torch.ops._C_ascend.compressor(**official_inputs),
        )

    official_inputs = clone_inputs(inputs)
    try:
        out = torch.ops._C_ascend.compressor(**official_inputs)
        _ASCENDC_FP32_CACHE[cache_key] = False
        return inputs, official_inputs, out
    except RuntimeError:
        aligned = _with_fp32_norm_rope(inputs)
        official_inputs = clone_inputs(aligned)
        out = torch.ops._C_ascend.compressor(**official_inputs)
        _ASCENDC_FP32_CACHE[cache_key] = True
        return aligned, official_inputs, out


@pytest.mark.compressor
@pytest.mark.skipif(
    not _HAS_ASCENDC, reason="vllm-ascend custom operators are unavailable"
)
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case_name, variant", ASCENDC_CASES)
@torch.inference_mode()
def test_compressor_matches_ascendc(monkeypatch, version, case_name, variant):
    _skip_unless_selected(case_name, variant)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    raw_inputs = _variant_inputs(case_name, variant, flaggems_vllm.device)
    inputs, official_inputs, official_output = _call_ascendc_aligned(raw_inputs)
    tensor_inputs, config = split_operator_inputs(clone_inputs(inputs))

    actual = flaggems_vllm.compressor(**tensor_inputs, **config)
    _synchronize()

    _assert_outputs_close(actual.cpu(), official_output.cpu(), inputs)
    torch.testing.assert_close(
        tensor_inputs["state_cache"].float(),
        official_inputs["state_cache"].float(),
        rtol=RTOL,
        atol=ATOL,
    )


# Token counts and widths that leave a tail tile: T = 33 is one tile of 32 plus one
# row, T = 65 two tiles plus one, and H = 96 and D = 48 leave a tail in the width of
# every kernel on the Ascend backend.
_TAIL_SPECS = {
    "tail_t33": (1, 512, 33, 128, 128, 64, 4, 2, 5),
    "tail_t65": (1, 4096, 65, 512, 128, 64, 4, 2, 5),
    "tail_odd": (2, 96, (33, 30), 48, 64, 16, 4, 2, (3, 7)),
}
_TAIL_CASES = ("tail_t33", "tail_t65", "tail_odd")


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case_name", _TAIL_CASES)
@torch.inference_mode()
def test_compressor_handles_tail_tiles(monkeypatch, version, case_name):
    """T, H and D that are not multiples of the block sizes still give the torch reference."""
    monkeypatch.setitem(case_registry.CASE_SPECS, case_name, _TAIL_SPECS[case_name])
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs = make_inputs(case_name, device=flaggems_vllm.device, seed=7)
    with torch.inference_mode(False):
        golden_inputs = {
            key: value.cpu() if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }
        golden_output = compressor_torch(**golden_inputs)
    tensor_inputs, config = split_operator_inputs(clone_inputs(inputs))

    actual = _ascend_module().compressor(**tensor_inputs, **config)
    _synchronize()

    _assert_outputs_close(actual.cpu(), golden_output, inputs)
    torch.testing.assert_close(
        tensor_inputs["state_cache"].cpu(),
        golden_inputs["state_cache"],
        rtol=RTOL,
        atol=ATOL,
    )


_WORKSPACE_CASES = (
    ("Prefill2", None),
    ("Prefill0_b2", None),
    ("decode5", None),
    ("prefill_b2_nonzero_c1", None),
    ("Prefill2", "seqused"),
)


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case_name, variant", _WORKSPACE_CASES)
@torch.inference_mode()
def test_compressor_workspace_and_graph(monkeypatch, version, case_name, variant):
    """A preallocated buffer, a prepared workspace and a captured graph give the plain result."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    module = _ascend_module()
    inputs = _variant_inputs(case_name, variant, flaggems_vllm.device)
    golden_inputs, golden_output = _torch_golden(case_name, variant)
    tensor_inputs, config = split_operator_inputs(clone_inputs(inputs))
    merged = {**tensor_inputs, **config}

    out = torch.empty_like(golden_output, device=flaggems_vllm.device)
    workspace = module.prepare_compressor_workspace(**merged, out=out)
    assert module.compressor_prepared(workspace) is out
    _synchronize()
    _assert_outputs_close(out.cpu(), golden_output, inputs)
    torch.testing.assert_close(
        tensor_inputs["state_cache"].cpu(),
        golden_inputs["state_cache"],
        rtol=RTOL,
        atol=ATOL,
    )

    module.capture_compressor_graph(workspace)
    out.zero_()
    assert module.compressor_graph_replay(workspace) is out
    _synchronize()
    _assert_outputs_close(out.cpu(), golden_output, inputs)


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("version", VERSIONS)
@torch.inference_mode()
def test_compressor_rejects_unsupported_arguments(monkeypatch, version):
    """Bad arguments raise before any kernel runs, so the cache is left untouched."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    module = _ascend_module()
    inputs = make_inputs("decode3", device=flaggems_vllm.device, seed=42)
    tensor_inputs, config = split_operator_inputs(inputs)
    cache_before = tensor_inputs["state_cache"].clone()
    x = inputs["x"]
    rows, head_dim = inputs["rope_sin"].shape[0], inputs["norm_weight"].shape[0]
    device, dtype = x.device, x.dtype

    def call(**overrides):
        return module.compressor(**{**tensor_inputs, **config, **overrides})

    noncontiguous_norm = torch.empty((2 * head_dim,), dtype=dtype, device=device)[::2]
    bad_values = {
        "coff": 3,
        "rotary_mode": 3,
        "cache_mode": 2,
        "cmp_ratio": 0,
        "norm_eps": 0,
        "rope_head_dim": 63,
        "wkv": tensor_inputs["wkv"][:, :64],
        "state_cache": tensor_inputs["state_cache"].half(),
        "start_pos": tensor_inputs["start_pos"].float(),
        "out": torch.empty((rows - 1, head_dim), dtype=dtype, device=device),
        "norm_weight": noncontiguous_norm,
    }
    for name, value in bad_values.items():
        with pytest.raises(ValueError):
            call(**{name: value})
        _synchronize()
        torch.testing.assert_close(
            tensor_inputs["state_cache"], cache_before, rtol=0, atol=0
        )
    for bad in (None, tensor_inputs["x"].float()):
        with pytest.raises(TypeError):
            call(x=bad)

    metadata = module.build_compressor_metadata
    host_inputs = dict(
        rope_rows=rows,
        state_block_table_batch=inputs["state_block_table"].shape[0],
        seqused=None,
        start_pos=inputs["start_pos"].cpu(),
        cmp_ratio=inputs["cmp_ratio"],
    )
    with pytest.raises(ValueError):  # built for fewer requests
        module.prepare_compressor_workspace(
            **tensor_inputs,
            **config,
            metadata=metadata(
                x_shape=tuple(x.shape),
                cu_seqlens=torch.tensor([0, 3, 6, x.shape[0]], dtype=torch.int32),
                **host_inputs,
            ),
        )
    workspace = module.prepare_compressor_workspace(
        **tensor_inputs,
        **config,
        metadata=metadata(
            x_shape=tuple(x.shape),
            cu_seqlens=inputs["cu_seqlens"].cpu(),
            **host_inputs,
        ),
    )
    module.compressor_prepared(workspace)
    _synchronize()
    _assert_outputs_close(
        workspace.output.cpu(), _torch_golden("decode3", None)[1], inputs
    )

    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    assert module.compressor_version() == "v1"
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v2")
    with pytest.raises(NotImplementedError):
        call()
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v9")
    with pytest.raises(ValueError):
        call()


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("case_name", ("Prefill2", "decode5", "prefill_b2_nonzero_c1"))
@torch.inference_mode()
def test_compressor_v0_never_imports_tle(monkeypatch, case_name):
    """v0 runs the standard Triton kernels; only the v1 backend needs the TLE module."""
    module = _ascend_module()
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
    inputs = _variant_inputs(case_name, None, flaggems_vllm.device)
    golden_output = _torch_golden(case_name, None)[1]
    tensor_inputs, config = split_operator_inputs(clone_inputs(inputs))

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    actual = module.compressor(**tensor_inputs, **config)
    _synchronize()
    assert imported == []
    _assert_outputs_close(actual.cpu(), golden_output, inputs)

    imported.clear()
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    module.compressor(**tensor_inputs, **config)
    _synchronize()
    assert imported, "v1 did not import triton.experimental.tle"


def _compiled_count(kernel, dev_idx: int) -> int:
    if hasattr(kernel, "cache"):
        return len(kernel.cache[dev_idx])
    return len(kernel.device_caches[dev_idx][0])


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend NPU")
@torch.inference_mode()
def test_compressor_dynamic_shape_zero_recompilation(monkeypatch):
    """Varying T and B within the same structural regime must not recompile kernels."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    module = _ascend_module()
    dev_idx = 0

    def run_seq(seq_lens):
        name = f"dyn_cmp_{'_'.join(map(str, seq_lens))}"
        spec = (
            len(seq_lens),
            512,
            tuple(seq_lens),
            128,
            64,
            64,
            4,
            2,
            (0,) * len(seq_lens),
        )
        monkeypatch.setitem(case_registry.CASE_SPECS, name, spec)
        inputs = make_inputs(name, device=flaggems_vllm.device, seed=17)
        tensor_inputs, config = split_operator_inputs(clone_inputs(inputs))
        actual = module.compressor(**tensor_inputs, **config)
        _synchronize()
        return actual, inputs

    run_seq((140, 140))
    kernels = (
        module._project_kernel,
        module._update_cache_kernel,
        module._compress_norm_rope_kernel,
    )
    counts_before = [_compiled_count(k, dev_idx) for k in kernels]

    for seq_lens in ((141, 145), (100, 110, 120)):
        actual, inputs = run_seq(seq_lens)
        with torch.inference_mode(False):
            golden_inputs = {
                k: v.cpu() if torch.is_tensor(v) else v for k, v in inputs.items()
            }
            golden_out = compressor_torch(**golden_inputs)
        _assert_outputs_close(actual.cpu(), golden_out, inputs)

    counts_after = [_compiled_count(k, dev_idx) for k in kernels]
    assert (
        counts_after == counts_before
    ), f"Unexpected recompilation on dynamic T/B: before={counts_before}, after={counts_after}"


def _small_strided_inputs(dtype, layout, cmp_ratio=4, coff=2, rotary_mode=2):
    batch, length, hidden, head, block = (
        2 if layout == "batch_strided" else 1,
        5,
        512,
        128,
        8,
    )
    if cmp_ratio == 128:
        length, block = 129, 256
    generator = torch.Generator().manual_seed(127)
    rank3 = layout == "batch_strided"
    shape = (batch, length, hidden) if rank3 else (length, hidden)
    source = torch.randn(shape, generator=generator).to(dtype) * 0.1
    if rank3:
        storage = torch.empty(
            (length, batch, hidden * 2), device=flaggems_vllm.device, dtype=dtype
        )
        x = storage.permute(1, 0, 2)[..., ::2]
    elif layout == "column_strided":
        storage = torch.empty(
            (length, hidden * 2), device=flaggems_vllm.device, dtype=dtype
        )
        x = storage[:, ::2]
    else:
        x = torch.empty(shape, device=flaggems_vllm.device, dtype=dtype)
    x.copy_(source)
    per_request = (length + cmp_ratio - 1) // cmp_ratio
    rows = batch * per_request if rank3 else length // cmp_ratio
    rope_shape = (batch, per_request, 64) if rank3 else (rows, 64)
    width = coff * head
    table = torch.arange(1, batch + 1, dtype=torch.int32).reshape(batch, 1)
    return dict(
        x=x,
        wkv=(torch.randn((width, hidden), generator=generator).to(dtype) * 0.1).to(
            x.device
        ),
        wgate=(torch.randn((width, hidden), generator=generator).to(dtype) * 0.1).to(
            x.device
        ),
        state_cache=(
            torch.randn((batch + 1, block, 2 * width), generator=generator) * 0.01
        ).to(x.device),
        ape=(torch.randn((cmp_ratio, width), generator=generator) * 0.01).to(x.device),
        norm_weight=torch.ones((head,), dtype=dtype, device=x.device),
        rope_sin=torch.full(rope_shape, 0.1, dtype=dtype, device=x.device),
        rope_cos=torch.full(rope_shape, 0.9, dtype=dtype, device=x.device),
        state_block_table=table.to(x.device),
        cu_seqlens=(
            None
            if rank3
            else torch.tensor([0, length], dtype=torch.int32, device=x.device)
        ),
        seqused=None,
        start_pos=torch.zeros((batch,), dtype=torch.int32, device=x.device),
        rope_head_dim=64,
        cmp_ratio=cmp_ratio,
        coff=coff,
        norm_eps=1e-6,
        rotary_mode=rotary_mode,
        cache_mode=1,
    )


def _cpu_compressor_inputs(inputs):
    return {
        key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="Ascend workspace")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contiguous", "column_strided", "batch_strided"])
@pytest.mark.parametrize(
    "cmp_ratio,coff,rotary_mode", [(4, 2, 2), (4, 1, 1), (128, 1, 2)]
)
def test_compressor_prepared_reads_live_input(
    dtype, layout, cmp_ratio, coff, rotary_mode
):
    implementation = _ascend_module()
    inputs = _small_strided_inputs(dtype, layout, cmp_ratio, coff, rotary_mode)
    workspace = implementation.prepare_compressor_workspace(**inputs)
    initial_state = inputs["state_cache"].clone()
    source = inputs["x"].cpu()
    for scale in [0.5, -0.25]:
        inputs["x"].copy_(source * scale + 0.0625)
        inputs["state_cache"].copy_(initial_state)
        reference_inputs = _cpu_compressor_inputs(inputs)
        expected = compressor_torch(**reference_inputs)
        actual = implementation.compressor_prepared(workspace)
        _synchronize()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.01, atol=0.01)
        torch.testing.assert_close(
            inputs["state_cache"].cpu(),
            reference_inputs["state_cache"],
            rtol=1e-4,
            atol=1e-4,
        )


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="Ascend workspace graph")
@pytest.mark.parametrize("layout", ["column_strided", "batch_strided"])
def test_compressor_prepared_strided_graph(layout):
    implementation = _ascend_module()
    inputs = _small_strided_inputs(torch.bfloat16, layout)
    workspace = implementation.prepare_compressor_workspace(**inputs)
    initial_state = inputs["state_cache"].clone()
    implementation.compressor_prepared(workspace)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = implementation.compressor_prepared(workspace)
    source = inputs["x"].cpu()
    for scale in [0.5, -0.25]:
        inputs["x"].copy_(source * scale + 0.0625)
        inputs["state_cache"].copy_(initial_state)
        reference_inputs = _cpu_compressor_inputs(inputs)
        expected = compressor_torch(**reference_inputs)
        actual.fill_(float("nan"))
        graph.replay()
        _synchronize()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.01, atol=0.01)
        torch.testing.assert_close(
            inputs["state_cache"].cpu(),
            reference_inputs["state_cache"],
            rtol=1e-4,
            atol=1e-4,
        )


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ASCEND, reason="Ascend cache bounds")
@pytest.mark.parametrize("page", [-1, 0, 3])
@pytest.mark.parametrize("tokens,start", [(1, 0), (1, 3), (5, 0)])
def test_compressor_invalid_page_preserves_backing_storage(page, tokens, start):
    inputs = _small_strided_inputs(torch.bfloat16, "contiguous")
    inputs["x"] = inputs["x"][:tokens]
    inputs["cu_seqlens"] = torch.tensor(
        [0, tokens], dtype=torch.int32, device=inputs["x"].device
    )
    inputs["start_pos"].fill_(start)
    backing = torch.full((5, 8, 512), 0.125, device=inputs["x"].device)
    inputs["state_cache"] = backing[1:4]
    inputs["state_block_table"].fill_(page)
    before = backing.cpu()
    reference_inputs = _cpu_compressor_inputs(inputs)
    expected = compressor_torch(**reference_inputs)
    actual = flaggems_vllm.compressor(**inputs)
    _synchronize()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.01, atol=0.01)
    torch.testing.assert_close(backing.cpu(), before, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Hygon DCU vLLM-DAS DeepSeek-V4 compressor tests
# ---------------------------------------------------------------------------


def _hygon_mod():
    # The registered entry is the Hygon backend function; take its module.
    return importlib.import_module(flaggems_vllm.deepseek_v4_compressor.__module__)


UNIT_CASES = [
    # All 4 kv_cache formats across C4 (overlap=True) and C128 (overlap=False)
    DeepSeekV4CompressorCase(
        "bf16_c4_ragged",
        "bf16",
        3,
        (12, 7, 16),
        (0, 5, 4),
        256,
        512,
        64,
        4,
        True,
        pad_tokens=3,
    ),
    DeepSeekV4CompressorCase(
        "bf16_c128_chunked",
        "bf16",
        2,
        (132, 64),
        (0, 64),
        256,
        512,
        64,
        128,
        False,
        pad_tokens=2,
    ),
    DeepSeekV4CompressorCase(
        "fp8_sparse_c4_ragged",
        "fp8_sparse",
        3,
        (16, 9, 8),
        (0, 3, 8),
        256,
        512,
        64,
        4,
        True,
        pad_tokens=2,
    ),
    DeepSeekV4CompressorCase(
        "fp8_sparse_c128_chunked",
        "fp8_sparse",
        2,
        (130, 128),
        (0, 128),
        256,
        512,
        64,
        128,
        False,
        pad_tokens=1,
    ),
    DeepSeekV4CompressorCase(
        "fp8_indexer_c4_ragged",
        "fp8_indexer",
        3,
        (12, 5, 8),
        (0, 7, 0),
        256,
        128,
        64,
        4,
        True,
        pad_tokens=2,
    ),
    DeepSeekV4CompressorCase(
        "fp8_indexer_c128_chunked",
        "fp8_indexer",
        2,
        (130, 64),
        (0, 64),
        256,
        128,
        64,
        128,
        False,
    ),
    DeepSeekV4CompressorCase(
        "mxfp4_indexer_c4_ragged",
        "mxfp4_indexer",
        3,
        (12, 5, 8),
        (0, 7, 0),
        256,
        128,
        64,
        4,
        True,
        pad_tokens=2,
    ),
    DeepSeekV4CompressorCase(
        "mxfp4_indexer_c128_chunked",
        "mxfp4_indexer",
        2,
        (130, 64),
        (0, 64),
        256,
        128,
        64,
        128,
        False,
    ),
    # NN weight layout + FP16 + rope_head_dim=0 + direct-to-LDS prefill (>=256 tokens, H%64==0, 2P%256==0)
    DeepSeekV4CompressorCase(
        "fp8_sparse_c4_direct_nt",
        "fp8_sparse",
        2,
        (160, 160),
        (0, 0),
        512,
        512,
        64,
        4,
        True,
        pad_tokens=4,
    ),
    DeepSeekV4CompressorCase(
        "fp8_sparse_c4_direct_nn",
        "fp8_sparse",
        2,
        (160, 160),
        (0, 0),
        512,
        512,
        64,
        4,
        True,
        weight_nn=True,
    ),
    DeepSeekV4CompressorCase(
        "bf16_c4_direct_fp16",
        "bf16",
        2,
        (160, 160),
        (0, 0),
        512,
        512,
        64,
        4,
        True,
        dtype=torch.float16,
    ),
    DeepSeekV4CompressorCase(
        "bf16_c4_no_rope", "bf16", 2, (12, 8), (0, 4), 256, 128, 0, 4, True
    ),
    # Decode Split-K path (short T, large H=2048)
    DeepSeekV4CompressorCase(
        "fp8_sparse_c4_decode_splitk",
        "fp8_sparse",
        16,
        (1,) * 16,
        (15,) * 16,
        2048,
        512,
        64,
        4,
        True,
    ),
    DeepSeekV4CompressorCase(
        "mxfp4_indexer_c128_decode_splitk",
        "mxfp4_indexer",
        8,
        (1,) * 8,
        (127,) * 8,
        2048,
        128,
        64,
        128,
        False,
    ),
]


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize(
    "shape_cfg", [(1, 2048, 1024), (17, 2048, 1024), (300, 512, 2048)]
)
@pytest.mark.parametrize("weight_nn", [False, True])
def test_hcu_linear_bf16_fp32(monkeypatch, version, shape_cfg, weight_nn):
    device = torch.device("cuda")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    num_tokens, hidden, out_dim = shape_cfg
    gen = torch.Generator(device="cpu").manual_seed(11 + num_tokens)
    x = (
        (torch.randn((num_tokens, hidden), generator=gen) * 0.2)
        .to(torch.bfloat16)
        .to(device)
    )
    w_nt = (
        (torch.randn((out_dim, hidden), generator=gen) * (hidden**-0.5))
        .to(torch.bfloat16)
        .to(device)
    )
    w = w_nt.t().contiguous() if weight_nn else w_nt

    expected = reference_hcu_linear_bf16_fp32(x, w, allow_nn=weight_nn).to(device)
    backend = _hygon_mod()
    actual = backend.hcu_linear_bf16_fp32(x, w, allow_nn=weight_nn)
    actual_generic = _hygon_mod().hcu_linear_bf16_fp32(x, w, allow_nn=weight_nn)

    assert actual.dtype == torch.float32
    assert actual.shape == (num_tokens, out_dim)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_generic, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize(
    "num_tokens,head_size,ratio", [(17, 1024, 4), (300, 512, 128), (12, 256, 4)]
)
def test_save_partial_states(monkeypatch, version, num_tokens, head_size, ratio):
    device = torch.device("cuda")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    block_size = 64
    state_width = head_size
    num_blocks = (num_tokens + block_size - 1) // block_size + 2
    gen = torch.Generator(device="cpu").manual_seed(23 + num_tokens)

    kv = torch.randn((num_tokens, head_size), generator=gen, dtype=torch.float32).to(
        device
    )
    score = torch.randn((num_tokens, head_size), generator=gen, dtype=torch.float32).to(
        device
    )
    ape = torch.randn((ratio, head_size), generator=gen, dtype=torch.float32).to(device)
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    # Mark trailing 2 slots as CUDA-graph PAD sentinels (-1)
    slots[-2:] = -1

    cache_ref = torch.randn(
        (num_blocks, block_size, 2 * state_width), generator=gen, dtype=torch.float32
    ).to(device)
    cache_act = cache_ref.clone()
    cache_gen = cache_ref.clone()

    reference_save_partial_states(
        kv, score, ape, positions, cache_ref, slots, block_size, state_width, ratio
    )
    backend = _hygon_mod()
    backend.save_partial_states(
        kv,
        score,
        ape,
        positions,
        cache_act,
        slots,
        block_size,
        state_width,
        ratio,
        pdl_kwargs=None,
    )
    _hygon_mod().save_partial_states(
        kv,
        score,
        ape,
        positions,
        cache_gen,
        slots,
        block_size,
        state_width,
        ratio,
        pdl_kwargs=None,
    )

    torch.testing.assert_close(cache_act, cache_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(cache_gen, cache_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
@pytest.mark.parametrize("case", UNIT_CASES, ids=[c.name for c in UNIT_CASES])
@pytest.mark.parametrize("version", ["v0", "v1"])
def test_compress_norm_rope_store_fine_grained(monkeypatch, case, version):
    device = torch.device("cuda")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    base = make_hygon_inputs(case, device, seed=101)
    ref_in = clone_mutable_inputs(base)
    act_in = clone_mutable_inputs(base)
    gen_in = clone_mutable_inputs(base)

    common = dict(
        num_actual=base["num_actual"],
        token_to_req_indices=base["token_to_req_indices"],
        positions=base["positions"],
        slot_mapping=base["slot_mapping"],
        block_table=base["block_table"],
        block_size=base["block_size"],
        state_width=base["state_width"],
        cos_sin_cache=base["cos_sin_cache"],
        k_cache_metadata=base["k_cache_metadata"],
        head_dim=base["head_dim"],
        rope_head_dim=base["rope_head_dim"],
        compress_ratio=base["compress_ratio"],
        overlap=base["overlap"],
        use_fp4_cache=base["use_fp4_cache"],
        rms_norm_weight=base["rms_norm_weight"],
        rms_norm_eps=base["rms_norm_eps"],
        quant_block=base["quant_block"],
        token_stride=base["token_stride"],
        scale_dim=base["scale_dim"],
    )

    reference_compress_norm_rope_store(
        state_cache=ref_in["state_cache"], kv_cache=ref_in["kv_cache"], **common
    )

    backend = _hygon_mod()
    if case.kv_cache_mode == "bf16":
        backend.compress_norm_rope_store_bf16(
            state_cache=act_in["state_cache"],
            kv_cache=act_in["kv_cache"],
            **common,
        )
    elif case.compress_ratio >= 128:
        backend.compress_norm_rope_store_two_stage_triton(
            state_cache=act_in["state_cache"],
            kv_cache=act_in["kv_cache"],
            pdl_kwargs=None,
            num_decode_tokens=0,
            compress_scratch=None,
            **common,
        )
    else:
        backend.compress_norm_rope_store_triton(
            state_cache=act_in["state_cache"],
            kv_cache=act_in["kv_cache"],
            pdl_kwargs=None,
            **common,
        )

    _hygon_mod().compress_norm_rope_store_triton(
        state_cache=gen_in["state_cache"],
        kv_cache=gen_in["kv_cache"],
        pdl_kwargs=None,
        **common,
    )

    assert_kv_cache_close(
        act_in["kv_cache"], ref_in["kv_cache"], base, strict_quant=True
    )
    assert_kv_cache_close(
        gen_in["kv_cache"], ref_in["kv_cache"], base, strict_quant=True
    )

    # For Sparse FP8 UE8M0, verify the 8th scale padding byte is zeroed on written slots.
    if case.kv_cache_mode == "fp8_sparse":
        kv_c = act_in["kv_cache"].detach().cpu()
        kv_bs = int(kv_c.shape[1])
        pad_idx = (case.head_dim - case.rope_head_dim) // case.quant_block
        for slot in written_kv_slots(base):
            flat = kv_c[slot // kv_bs].reshape(-1)
            sc_off = kv_bs * case.token_stride + (slot % kv_bs) * case.scale_dim
            assert int(flat[sc_off + pad_idx].item()) == 0


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
@pytest.mark.parametrize("case", UNIT_CASES, ids=[c.name for c in UNIT_CASES])
@pytest.mark.parametrize("version", ["v0", "v1"])
def test_deepseek_v4_compressor_end_to_end(monkeypatch, case, version):
    device = torch.device("cuda")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    base = make_hygon_inputs(case, device, seed=303)
    ref_in = clone_mutable_inputs(base)
    act_in = clone_mutable_inputs(base)
    gen_in = clone_mutable_inputs(base)

    reference_deepseek_v4_compressor(ref_in)
    flaggems_vllm.deepseek_v4_compressor(**act_in)
    _hygon_mod().deepseek_v4_compressor(**gen_in)

    torch.testing.assert_close(
        act_in["state_cache"], ref_in["state_cache"], rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(
        gen_in["state_cache"], ref_in["state_cache"], rtol=2e-2, atol=2e-2
    )
    assert_kv_cache_close(
        act_in["kv_cache"], ref_in["kv_cache"], base, strict_quant=False
    )
    assert_kv_cache_close(
        gen_in["kv_cache"], ref_in["kv_cache"], base, strict_quant=False
    )


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
def test_portable_mxfp4_ties_to_even_bit_exact():
    """Verify _fp32x2_to_fp4x2_portable matches IEEE round-to-nearest-even at every E2M1 boundary."""
    device = torch.device("cuda")
    pack_fp4x2 = _hygon_mod()._fp32x2_to_fp4x2_portable

    @triton.jit
    def _pack_test_kernel(even_ptr, odd_ptr, out_ptr, N: tl.constexpr):
        offs = tl.arange(0, N)
        e = tl.load(even_ptr + offs)
        o = tl.load(odd_ptr + offs)
        tl.store(out_ptr + offs, pack_fp4x2(e, o))

    # Every tie boundary (+/-) plus interior & overflow values
    vals = torch.tensor(
        [
            0.0,
            -0.0,
            0.25,
            0.2501,
            0.7499,
            0.75,
            1.25,
            1.2501,
            1.7499,
            1.75,
            2.5,
            2.5001,
            3.4999,
            3.5,
            5.0,
            5.0001,
            -0.25,
            -0.2501,
            -0.75,
            -1.25,
            -1.75,
            -2.5,
            -3.5,
            -5.0,
            6.0,
            -6.0,
            100.0,
            -100.0,
            0.5,
            -1.5,
            3.0,
            -4.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    even = vals[0::2].contiguous()
    odd = vals[1::2].contiguous()
    out = torch.empty((even.numel(),), dtype=torch.uint8, device=device)
    _pack_test_kernel[(1,)](even, odd, out, N=16)

    from tests.compressor_cases import _quantize_e2m1_nibble_cpu

    exp_lo = _quantize_e2m1_nibble_cpu(even.cpu())
    exp_hi = _quantize_e2m1_nibble_cpu(odd.cpu())
    expected = (exp_hi << 4) | exp_lo
    assert torch.equal(out.cpu(), expected)


def _compiled_kernels(kernel, dev_idx: int) -> list:
    if hasattr(kernel, "cache"):
        return list(kernel.cache[dev_idx].values())
    return list(kernel.device_caches[dev_idx][0].values())


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
def test_dynamic_shape_zero_recompilation(monkeypatch):
    """Changing num_actual / batch size must never recompile Triton kernels."""
    device = torch.device("cuda")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    backend = _hygon_mod()
    dev_idx = device.index or 0

    # Warm up at T=300 (exercises direct-to-LDS on gfx936 + compress kernel)
    def run_case(seq_len: int):
        case = DeepSeekV4CompressorCase(
            f"dyn_{seq_len}",
            "fp8_sparse",
            2,
            (seq_len, seq_len),
            (0, 0),
            512,
            512,
            64,
            4,
            True,
        )
        inp = make_hygon_inputs(case, device, seed=500 + seq_len)
        flaggems_vllm.deepseek_v4_compressor(**inp)
        return inp

    run_case(150)
    if flaggems_vllm.vendor_name == "hygon":
        before_direct = len(backend._DIRECT_COMPILED_CACHE)
        before_cmp = len(
            _compiled_kernels(backend._compress_norm_rope_store_hygon_kernel, dev_idx)
        )
        before_rmap = len(
            _compiled_kernels(backend._row_map_from_slots_kernel, dev_idx)
        )
    else:
        before_cmp = len(
            _compiled_kernels(
                _hygon_mod()._compress_norm_rope_store_generic_kernel, dev_idx
            )
        )

    for seq_len in (151, 153, 157):
        inp = run_case(seq_len)
        ref_in = clone_mutable_inputs(
            make_hygon_inputs(
                DeepSeekV4CompressorCase(
                    f"dyn_{seq_len}",
                    "fp8_sparse",
                    2,
                    (seq_len, seq_len),
                    (0, 0),
                    512,
                    512,
                    64,
                    4,
                    True,
                ),
                device,
                seed=500 + seq_len,
            )
        )
        reference_deepseek_v4_compressor(ref_in)
        assert_kv_cache_close(
            inp["kv_cache"], ref_in["kv_cache"], inp, strict_quant=False
        )

    if flaggems_vllm.vendor_name == "hygon":
        assert len(backend._DIRECT_COMPILED_CACHE) == before_direct
        assert (
            len(
                _compiled_kernels(
                    backend._compress_norm_rope_store_hygon_kernel, dev_idx
                )
            )
            == before_cmp
        )
        assert (
            len(_compiled_kernels(backend._row_map_from_slots_kernel, dev_idx))
            == before_rmap
        )
    else:
        assert (
            len(
                _compiled_kernels(
                    _hygon_mod()._compress_norm_rope_store_generic_kernel, dev_idx
                )
            )
            == before_cmp
        )


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
def test_64bit_pointer_range_and_no_pointer_range_32(monkeypatch):
    """state_cache_ptr and k_cache_ptr must never specialize to tt.pointer_range = 32."""
    device = torch.device("cuda")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    backend = _hygon_mod()

    case = DeepSeekV4CompressorCase(
        "ptr64", "fp8_sparse", 1, (8,), (0,), 256, 512, 64, 4, True
    )
    inp = make_hygon_inputs(case, device, seed=77)
    flaggems_vllm.deepseek_v4_compressor(**inp)

    if flaggems_vllm.vendor_name == "hygon":
        kernels = [
            backend._compress_norm_rope_store_hygon_kernel,
        ]
        # Trigger save_partial_states compilation too
        backend.save_partial_states(
            torch.zeros((4, 1024), dtype=torch.float32, device=device),
            torch.zeros((4, 1024), dtype=torch.float32, device=device),
            inp["ape"],
            inp["positions"][:4],
            inp["state_cache"],
            inp["slot_mapping"][:4],
            inp["block_size"],
            inp["state_width"],
            inp["compress_ratio"],
        )
        kernels.append(backend._save_partial_states_hygon_kernel)
    else:
        kernels = [
            _hygon_mod()._save_partial_states_generic_kernel,
            _hygon_mod()._compress_norm_rope_store_generic_kernel,
        ]

    dev_idx = device.index or 0
    for kernel in kernels:
        compiled_list = _compiled_kernels(kernel, dev_idx)
        assert compiled_list, f"expected compiled entry for {kernel}"
        for compiled in compiled_list:
            ttir = compiled.asm.get("ttir", "")
            for line in ttir.splitlines():
                if "tt.func" not in line:
                    continue
                for param in ("state_cache_ptr", "k_cache_ptr"):
                    idx = line.find(f"%{param}:")
                    if idx == -1:
                        continue
                    param_end = line.find("loc(", idx)
                    param_decl = line[idx:param_end] if param_end != -1 else line[idx:]
                    assert (
                        "pointer_range = 32" not in param_decl
                    ), f"{kernel} emitted 32-bit pointer_range for {param}: {param_decl}"


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
def test_version_dispatch_and_v0_tle_isolation(monkeypatch):
    """v0 must never import triton.experimental.tle; v2 -> NotImplementedError; v9 -> ValueError."""
    device = torch.device("cuda")
    case = DeepSeekV4CompressorCase(
        "iso", "bf16", 2, (160, 160), (0, 0), 512, 512, 64, 4, True
    )
    inp = make_hygon_inputs(case, device, seed=88)

    # Clear cached TLE modules and verify v0 does not re-import them.
    saved = {
        k: v for k, v in sys.modules.items() if k.startswith("triton.experimental.tle")
    }
    for k in list(saved):
        sys.modules.pop(k, None)
    try:
        monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
        flaggems_vllm.deepseek_v4_compressor(**clone_mutable_inputs(inp))
        tle_loaded = [k for k in sys.modules if k.startswith("triton.experimental.tle")]
        assert not tle_loaded, f"v0 unexpectedly imported TLE modules: {tle_loaded}"
    finally:
        sys.modules.update(saved)

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v2")
    with pytest.raises(NotImplementedError):
        flaggems_vllm.deepseek_v4_compressor(**clone_mutable_inputs(inp))

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v9")
    with pytest.raises(ValueError):
        flaggems_vllm.deepseek_v4_compressor(**clone_mutable_inputs(inp))


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_HYGON, reason="requires Hygon DCU")
def test_zero_tokens_and_raw_slot_tensor_metadata(monkeypatch):
    """num_actual == 0 is a no-op; raw Tensor k_cache_metadata and validation errors work."""
    device = torch.device("cuda")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    case = DeepSeekV4CompressorCase(
        "edge", "bf16", 1, (8,), (0,), 256, 512, 64, 4, True
    )
    inp = make_hygon_inputs(case, device, seed=99)

    # num_actual == 0 must leave caches untouched
    zero_in = clone_mutable_inputs(inp)
    zero_in["num_actual"] = 0
    flaggems_vllm.deepseek_v4_compressor(**zero_in)
    assert torch.equal(zero_in["state_cache"], inp["state_cache"])
    assert torch.equal(zero_in["kv_cache"], inp["kv_cache"])

    # Raw Tensor k_cache_metadata works identically to SimpleNamespace(slot_mapping=...)
    raw_in = clone_mutable_inputs(inp)
    raw_in["k_cache_metadata"] = inp["k_cache_metadata"].slot_mapping
    ref_in = clone_mutable_inputs(inp)
    reference_deepseek_v4_compressor(ref_in)
    flaggems_vllm.deepseek_v4_compressor(**raw_in)
    assert_kv_cache_close(
        raw_in["kv_cache"], ref_in["kv_cache"], inp, strict_quant=False
    )

    # Invalid metadata type raises TypeError
    bad_in = clone_mutable_inputs(inp)
    bad_in["k_cache_metadata"] = SimpleNamespace()
    with pytest.raises(TypeError):
        flaggems_vllm.deepseek_v4_compressor(**bad_in)

    # Wrong BF16 dtype to compress_norm_rope_store_bf16 raises TypeError
    fp8_in = make_hygon_inputs(
        DeepSeekV4CompressorCase(
            "bad_bf16", "fp8_sparse", 1, (8,), (0,), 256, 512, 64, 4, True
        ),
        device,
        seed=100,
    )
    backend = _hygon_mod()
    with pytest.raises(TypeError):
        backend.compress_norm_rope_store_bf16(
            state_cache=fp8_in["state_cache"],
            num_actual=fp8_in["num_actual"],
            token_to_req_indices=fp8_in["token_to_req_indices"],
            positions=fp8_in["positions"],
            slot_mapping=fp8_in["slot_mapping"],
            block_table=fp8_in["block_table"],
            block_size=fp8_in["block_size"],
            state_width=fp8_in["state_width"],
            cos_sin_cache=fp8_in["cos_sin_cache"],
            kv_cache=fp8_in["kv_cache"],
            k_cache_metadata=fp8_in["k_cache_metadata"],
            rms_norm_weight=fp8_in["rms_norm_weight"],
            rms_norm_eps=fp8_in["rms_norm_eps"],
            head_dim=fp8_in["head_dim"],
            rope_head_dim=fp8_in["rope_head_dim"],
            compress_ratio=fp8_in["compress_ratio"],
            overlap=fp8_in["overlap"],
        )


# ---------------------------------------------------------------------------
# Enflame GCU tests (preserved from main)
# ---------------------------------------------------------------------------

_ENFLAME_CASES = ALL_CASES[:4] if test_config.QUICK_MODE else ALL_CASES


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ENFLAME, reason="requires Enflame GCU")
@pytest.mark.parametrize("case_name", _ENFLAME_CASES)
def test_compressor_gcu_matches_torch_golden(case_name):
    inputs = make_inputs(case_name, device=flaggems_vllm.device, seed=42)
    tensor_inputs, config = split_operator_inputs(clone_inputs(inputs))
    golden_inputs = {
        key: value.cpu() if torch.is_tensor(value) else value
        for key, value in clone_inputs(inputs).items()
    }
    with torch.no_grad():
        triton_output = flaggems_vllm.compressor(**tensor_inputs, **config)
        golden_output = compressor_torch(**golden_inputs)
    torch.cuda.synchronize()
    valid_rows = valid_output_rows(inputs)
    torch.testing.assert_close(
        triton_output.reshape(-1, triton_output.shape[-1])[:valid_rows].float(),
        golden_output.reshape(-1, golden_output.shape[-1])[:valid_rows].float(),
        rtol=RTOL,
        atol=ATOL,
    )
    padding = triton_output.reshape(-1, triton_output.shape[-1])[valid_rows:]
    if padding.numel():
        torch.testing.assert_close(padding, torch.zeros_like(padding), rtol=0, atol=0)
    torch.testing.assert_close(
        tensor_inputs["state_cache"].cpu(),
        golden_inputs["state_cache"],
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ENFLAME, reason="requires Enflame GCU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contiguous", "column_strided", "batch_strided"])
@pytest.mark.parametrize(
    "cmp_ratio,coff,rotary_mode", [(4, 2, 2), (4, 1, 1), (128, 1, 2)]
)
def test_compressor_gcu_prepared_reads_live_input(
    dtype, layout, cmp_ratio, coff, rotary_mode
):
    implementation = importlib.import_module(flaggems_vllm.compressor.__module__)
    inputs = _small_strided_inputs(dtype, layout, cmp_ratio, coff, rotary_mode)
    workspace = implementation.prepare_compressor_workspace(**inputs)
    initial_state = inputs["state_cache"].clone()
    source = inputs["x"].cpu()
    for scale in [0.5, -0.25]:
        inputs["x"].copy_(source * scale + 0.0625)
        inputs["state_cache"].copy_(initial_state)
        reference_inputs = _cpu_compressor_inputs(inputs)
        expected = compressor_torch(**reference_inputs)
        actual = implementation.compressor_prepared(workspace)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.01, atol=0.01)
        torch.testing.assert_close(
            inputs["state_cache"].cpu(),
            reference_inputs["state_cache"],
            rtol=1e-4,
            atol=1e-4,
        )


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ENFLAME, reason="requires Enflame GCU")
@pytest.mark.parametrize("layout", ["column_strided", "batch_strided"])
def test_compressor_gcu_prepared_strided_graph(layout):
    implementation = importlib.import_module(flaggems_vllm.compressor.__module__)
    inputs = _small_strided_inputs(torch.bfloat16, layout)
    workspace = implementation.prepare_compressor_workspace(**inputs)
    initial_state = inputs["state_cache"].clone()
    implementation.compressor_prepared(workspace)
    graph = torch.gcu.GCUGraph()
    with torch.gcu.graph(graph):
        actual = implementation.compressor_prepared(workspace)
    source = inputs["x"].cpu()
    for scale in [0.5, -0.25]:
        inputs["x"].copy_(source * scale + 0.0625)
        inputs["state_cache"].copy_(initial_state)
        reference_inputs = _cpu_compressor_inputs(inputs)
        expected = compressor_torch(**reference_inputs)
        actual.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.01, atol=0.01)
        torch.testing.assert_close(
            inputs["state_cache"].cpu(),
            reference_inputs["state_cache"],
            rtol=1e-4,
            atol=1e-4,
        )


@pytest.mark.compressor
@pytest.mark.skipif(not _IS_ENFLAME, reason="requires Enflame GCU")
@pytest.mark.parametrize("page", [-1, 0, 3])
@pytest.mark.parametrize("tokens,start", [(1, 0), (1, 3), (5, 0)])
def test_compressor_gcu_invalid_page_preserves_backing_storage(page, tokens, start):
    inputs = _small_strided_inputs(torch.bfloat16, "contiguous")
    inputs["x"] = inputs["x"][:tokens]
    inputs["cu_seqlens"] = torch.tensor(
        [0, tokens], dtype=torch.int32, device=inputs["x"].device
    )
    inputs["start_pos"].fill_(start)
    backing = torch.full((5, 8, 512), 0.125, device=inputs["x"].device)
    inputs["state_cache"] = backing[1:4]
    inputs["state_block_table"].fill_(page)
    before = backing.cpu()
    reference_inputs = _cpu_compressor_inputs(inputs)
    expected = compressor_torch(**reference_inputs)
    actual = flaggems_vllm.compressor(**inputs)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.01, atol=0.01)
    torch.testing.assert_close(backing.cpu(), before, rtol=0, atol=0)
