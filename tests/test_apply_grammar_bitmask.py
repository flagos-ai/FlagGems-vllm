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

import importlib
import logging

import pytest
import torch

import flaggems_vllm
from baseline import apply_grammar_bitmask as baseline
from flaggems_vllm.utils.device_info import kernel_supports_fp8_e4m3

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device
NEG_INF = -float("inf")
BASIC_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.float64)
FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
)
BLOCK_BOUNDARY_VOCABS = (
    [1_023, 8_193] if cfg.QUICK_MODE else [1_023, 8_192, 8_193, 16_385]
)
STRIDE_SWEEP = [1, 5] if cfg.QUICK_MODE else [1, 2, 5]


def _dtype_id(dtype):
    return str(dtype).split(".")[-1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _assert_close(result, expected, *, dtype, equal_nan=False):
    """Exact comparison that also works with ``pytest --ref cpu``."""
    utils.gems_assert_close(
        result,
        utils.to_reference(expected),
        dtype=dtype,
        equal_nan=equal_nan,
        rtol=0,
        atol=0,
    )


# A case is the tuple
# (logits, grammar_req_indices, cu_num_logits, bitmask, mask_stride,
#  indices_ws, bitmask_ws, storage).  ``storage`` is set for padded logits
# views so the checker also verifies that padding stays untouched.
def _make_case(**kwargs):
    args, storage = baseline.make_case(device=DEVICE, **kwargs)
    return (*args, storage)


def _reference(case):
    """Torch counterpart of vLLM's fixed-block mapping plus kernel."""
    logits, req_indices, cu_num_logits, bitmask, mask_stride, _, _, _ = case
    dtype = logits.dtype
    is_fp8 = dtype in FP8_DTYPES
    # Triton saturates -inf to the finite minimum for fp8; PyTorch
    # masked_fill_ does not support fp8 tensors.
    expected = logits.to(torch.float32).clone() if is_fp8 else logits.clone()
    fill = torch.finfo(dtype).min if is_fp8 else NEG_INF
    cu = cu_num_logits.tolist()
    packed = bitmask.detach().cpu().long()
    tokens = torch.arange(logits.shape[1])
    row = 0
    for req_idx in req_indices.tolist():
        active = cu[req_idx + 1] - cu[req_idx]
        for position in range(mask_stride):
            if position < active:
                allowed = (
                    ((packed[row, tokens // 32] >> (tokens % 32)) & 1)
                    .bool()
                    .to(expected.device)
                )
                expected[cu[req_idx] + position].masked_fill_(~allowed, fill)
            row += 1
    return expected.to(dtype) if is_fp8 else expected


def _call(case):
    logits, req_indices, cu_num_logits, bitmask, mask_stride, idx_ws, mask_ws, _ = case
    assert (
        flaggems_vllm.apply_grammar_bitmask(
            logits,
            req_indices,
            cu_num_logits,
            bitmask,
            mask_stride,
            idx_ws,
            mask_ws,
        )
        is None
    )


def _check(case):
    logits, req_indices, _, bitmask, mask_stride, idx_ws, mask_ws, storage = case
    expected = _reference(case)
    vllm_baseline = None
    if mask_stride > 0 and logits.device.type == "cuda" and _vllm_native_supported():
        # With a vLLM baseline available, validate the baseline against the
        # torch reference first, then check gems against the baseline below.
        vllm_baseline = _native_reference(case)
        fill = torch.finfo(logits.dtype).min if logits.dtype in FP8_DTYPES else NEG_INF
        if (expected == fill).any():
            assert (vllm_baseline == fill).any()
        _assert_close(vllm_baseline, expected, dtype=expected.dtype, equal_nan=True)
    expected_storage = storage.clone() if storage is not None else None
    _call(case)

    num_masks = bitmask.shape[0]
    assert idx_ws[:num_masks].cpu().tolist() == baseline.mapping(
        req_indices, mask_stride
    )
    _assert_close(
        mask_ws[:num_masks, : bitmask.shape[1]].cpu(),
        bitmask.detach().cpu(),
        dtype=torch.int32,
    )
    # Without a vLLM baseline, gems correctness is checked against torch.
    reference = vllm_baseline if vllm_baseline is not None else expected
    if storage is not None:
        expected_storage[:, : logits.shape[1]] = reference
        _assert_close(storage, expected_storage, dtype=storage.dtype)
    else:
        _assert_close(logits, reference, dtype=logits.dtype, equal_nan=True)


def _require_device_dtype(dtype):
    if dtype == torch.bfloat16 and not flaggems_vllm.runtime.device.support_bf16:
        pytest.skip("backend does not support bfloat16")
    if flaggems_vllm.vendor_name == "enflame" and dtype == torch.float64:
        pytest.skip(
            "enflame GCU has no native FP64 arithmetic; float64 kernels and storage are unsupported"
        )
    if dtype == torch.float64 and not getattr(
        flaggems_vllm.runtime.device, "support_fp64", True
    ):
        pytest.skip("backend does not support float64")
    if dtype in FP8_DTYPES:
        if not kernel_supports_fp8_e4m3():
            pytest.skip("runtime does not support fp8")
        try:
            torch.empty(1, dtype=dtype, device=DEVICE)
        except Exception as exc:
            pytest.skip(f"device does not support {dtype}: {exc}")


# ---------------------------------------------------------------------------
# Layout cases
# ---------------------------------------------------------------------------
# (num_reqs, mask_stride, vocab_size, grammar_req_indices, cu_counts,
#  row_padding)
_SIMPLE_CASES = [
    # speculative positions: request 1 has fewer logits than mask_stride
    (2, 4, 128, None, (2, 3), 0),
    # inactive rows: request 0 contributes no logits
    (2, 3, 64, None, (0, 3), 0),
    # irregular cu counts with non-contiguous grammar requests
    (4, 3, 96, (1, 3), (1, 1, 3, 1), 0),
    # permuted request indices: bitmask rows follow grammar index order
    (3, 1, 64, (2, 0), (1, 2, 1), 0),
    # multi-tile vocabulary
    (2, 1, 9000, None, None, 0),
    # row padding plus multi-tile vocabulary
    (2, 1, 9000, None, None, 13),
    # large mask_stride
    (2, 16, 128, None, (3, 16), 0),
    # diffusion/zero mask_stride is a no-op
    (2, 0, 32, None, (1, 1), 0),
    # vocabularies around tile boundaries
    *[(2, 1, v, None, None, 0) for v in BLOCK_BOUNDARY_VOCABS],
    # mask_stride recompilations
    *[(2, s, 96, None, (s, max(1, s - 2)), 0) for s in STRIDE_SWEEP],
]


# Benchmark shapes as one-dimensional case rows:
# (num_reqs, mask_stride, active, vocab_size, num_grammar)
_SMALL_BENCHMARK_CASES = [
    (1, 1, 1, 151_936, 1),  # small_json_decode
    (1, 4, 4, 128_256, 1),  # small_spec4_decode
    (8, 1, 1, 128_256, 8),  # small_json_batch8
]
_LARGE_BENCHMARK_CASES = [
    (32, 1, 1, 151_936, 32),  # medium_json_32
    (64, 1, 1, 128_256, 16),  # medium_mixed_64
    (32, 4, 4, 128_256, 32),  # medium_spec4_32
    (32, 4, 1, 128_256, 32),  # medium_spec4_trimmed_32
    (128, 1, 1, 128_256, 128),  # medium_json_128
    (512, 1, 1, 151_936, 64),  # large_mixed_512
    (512, 1, 1, 32_000, 512),  # large_json_512_32k
    (256, 1, 1, 129_280, 256),  # large_json_256_dsv3
    (128, 4, 4, 128_256, 128),  # large_spec4_128
    (32, 8, 8, 262_144, 32),  # large_spec8_wide_32
]
_BENCHMARK_CASES = _SMALL_BENCHMARK_CASES + (
    [] if cfg.QUICK_MODE else _LARGE_BENCHMARK_CASES
)
_BENCHMARK_LAYOUT_CASES = [
    (
        num_reqs,
        mask_stride,
        vocab_size,
        [(index * num_reqs) // num_grammar for index in range(num_grammar)],
        (active,) * num_reqs,
        0,
    )
    for num_reqs, mask_stride, active, vocab_size, num_grammar in _BENCHMARK_CASES
]
_CASE_ARGS = _SIMPLE_CASES + _BENCHMARK_LAYOUT_CASES


@pytest.mark.parametrize("case_args", _CASE_ARGS)
@pytest.mark.apply_grammar_bitmask
def test_cases(case_args):
    num_reqs, mask_stride, vocab_size, req_indices, cu_counts, row_padding = case_args
    _check(
        _make_case(
            num_reqs=num_reqs,
            mask_stride=mask_stride,
            vocab_size=vocab_size,
            grammar_req_indices=req_indices,
            cu_counts=cu_counts,
            row_padding=row_padding,
        )
    )


# ---------------------------------------------------------------------------
# Dtypes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", (*BASIC_DTYPES, *FP8_DTYPES), ids=_dtype_id)
@pytest.mark.apply_grammar_bitmask
def test_dtypes(dtype):
    _require_device_dtype(dtype)
    case = _make_case(
        num_reqs=3,
        mask_stride=1,
        vocab_size=70,
        grammar_req_indices=(0, 2),
        dtype=dtype,
    )
    _check(case)
    assert case[5][:2].cpu().tolist() == [0, 2]

    if dtype in FP8_DTYPES:
        # float8 logits saturate the masked -inf like vLLM's Triton kernel.
        logits = torch.tensor(
            [
                [0.5, -1.0, 2.0, 3.0, -2.5, 1.25],
                [1.5, 0.0, -0.5, 2.5, 4.0, -3.0],
            ],
            device=DEVICE,
        ).to(dtype)
        bitmask = baseline.packed_bitmask(
            [
                [(1 << 0) | (1 << 2) | (1 << 3)],
                [(1 << 0) | (1 << 4) | (1 << 5)],
            ]
        )
        _check(
            _make_case(
                num_reqs=2,
                mask_stride=1,
                vocab_size=6,
                logits=logits,
                bitmask=bitmask,
                dtype=dtype,
            )
        )
        min_value = torch.finfo(dtype).min
        assert logits[0, [0, 2, 3]].to(torch.float32).tolist() == [0.5, 2.0, 3.0]
        assert logits[1, [0, 4, 5]].to(torch.float32).tolist() == [1.5, 4.0, -3.0]
        assert logits[0, [1, 4, 5]].to(torch.float32).tolist() == [min_value] * 3
        assert logits[1, [1, 2, 3]].to(torch.float32).tolist() == [min_value] * 3
    elif dtype in (torch.float16, torch.bfloat16):
        # Explicit fp16/bf16 bitmask coverage, including non-finite logits.
        logits = torch.tensor(
            [
                [float("nan"), 1.5, float("inf"), NEG_INF, 2.0, -3.0],
                [0.0, -0.0, 4.0, float("nan"), float("inf"), 5.0],
            ],
            device=DEVICE,
        ).to(dtype)
        bitmask = baseline.packed_bitmask(
            [
                [(1 << 0) | (1 << 2) | (1 << 3)],
                [(1 << 0) | (1 << 4) | (1 << 5)],
            ]
        )
        _check(
            _make_case(
                num_reqs=2,
                mask_stride=1,
                vocab_size=6,
                logits=logits,
                bitmask=bitmask,
                dtype=dtype,
            )
        )
        assert torch.isnan(logits[0, 0])
        assert logits[0, 2] == float("inf") and logits[0, 3] == NEG_INF
        assert torch.isneginf(logits[0, [1, 4, 5]]).all()
        assert logits[1, 0] == 0.0
        assert logits[1, 4] == float("inf") and logits[1, 5] == 5.0
        assert torch.isneginf(logits[1, [1, 2, 3]]).all()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
@pytest.mark.apply_grammar_bitmask
def test_edges():
    # Word boundaries: bit 31 sets the int32 sign bit, bits past vocab ignored.
    logits = torch.zeros((1, 70), device=DEVICE)
    bitmask = baseline.packed_bitmask([[(1 << 0) | (1 << 31), 1 << 0, 1 << 5]])
    _check(
        _make_case(
            num_reqs=1, mask_stride=1, vocab_size=70, logits=logits, bitmask=bitmask
        )
    )
    assert torch.isfinite(logits[0]).nonzero().flatten().tolist() == [0, 31, 32, 69]

    # Non-contiguous bitmask rows and bits beyond vocab in the last word.
    vocab_size = 70
    words = (vocab_size + 31) // 32
    raw = baseline.random_bitmask(2, words + 2, seed=13)
    raw[:, words:] = 0
    bitmask = raw[:, :words]
    assert bitmask.stride(0) == words + 2
    bitmask[:, -1] |= ~((1 << (vocab_size - 32 * (words - 1))) - 1)
    _check(
        _make_case(num_reqs=2, mask_stride=1, vocab_size=vocab_size, bitmask=bitmask)
    )

    # Bitmask resident on the accelerator device.
    bitmask = baseline.random_bitmask(2, words, seed=14).to(DEVICE)
    _check(_make_case(num_reqs=2, mask_stride=1, vocab_size=70, bitmask=bitmask))

    # Non-finite logits: all allowed.
    logits = torch.tensor(
        [
            [float("nan"), float("inf"), NEG_INF, 1.5, -2.0],
            [0.0, -0.0, 3.0, float("nan"), 4.0],
        ],
        device=DEVICE,
    )
    _check(
        _make_case(
            num_reqs=2,
            mask_stride=1,
            vocab_size=5,
            logits=logits,
            bitmask=torch.full((2, 1), -1, dtype=torch.int32),
        )
    )
    assert torch.isnan(logits[0, 0]) and torch.isnan(logits[1, 3])
    assert torch.isinf(logits[0, 1]) and torch.isneginf(logits[0, 2])

    # All forbidden.
    logits = torch.tensor(
        [[float("nan"), float("inf"), NEG_INF], [1.0, 2.0, 3.0]], device=DEVICE
    )
    _check(
        _make_case(
            num_reqs=2,
            mask_stride=1,
            vocab_size=3,
            logits=logits,
            bitmask=torch.zeros((2, 1), dtype=torch.int32),
        )
    )
    assert torch.isneginf(logits).all()

    # Single-token vocabulary.
    logits = torch.tensor([[float("nan")], [float("inf")], [NEG_INF]], device=DEVICE)
    _check(
        _make_case(
            num_reqs=3,
            mask_stride=1,
            vocab_size=1,
            logits=logits,
            bitmask=baseline.packed_bitmask([[1], [0], [0]]),
        )
    )
    assert torch.isnan(logits[0, 0])
    assert logits[1, 0] == NEG_INF and logits[2, 0] == NEG_INF

    # Oversized workspaces keep their untouched regions intact.
    indices_ws = torch.full((5,), -1, dtype=torch.int32, device=DEVICE)
    bitmask_ws = torch.full((4, words + 3), -1, dtype=torch.int32, device=DEVICE)
    _check(
        _make_case(
            num_reqs=2,
            mask_stride=1,
            vocab_size=70,
            seed=8,
            workspaces=(indices_ws, bitmask_ws),
        )
    )
    assert indices_ws[2:].cpu().tolist() == [-1, -1, -1]
    assert (bitmask_ws[2:] == -1).all() and (bitmask_ws[:2, words:] == -1).all()

    # Offset and strided workspace slices.
    vocab_size = 96
    words = (vocab_size + 31) // 32
    num_masks = 3
    index_base = torch.full((num_masks + 8,), -7, dtype=torch.int32, device=DEVICE)
    bitmask_base = torch.full(
        (num_masks + 4, words + 5), -7, dtype=torch.int32, device=DEVICE
    )
    _check(
        _make_case(
            num_reqs=3,
            mask_stride=1,
            vocab_size=vocab_size,
            seed=16,
            workspaces=(
                index_base[3 : 3 + num_masks],
                bitmask_base[1 : 1 + num_masks, 2 : 2 + words],
            ),
        )
    )
    assert (index_base[:3] == -7).all() and (index_base[6:] == -7).all()
    assert (bitmask_base[0] == -7).all() and (bitmask_base[4:] == -7).all()
    assert (bitmask_base[:, :2] == -7).all()
    assert (bitmask_base[:, 2 + words :] == -7).all()

    # Idempotent masking.
    case = _make_case(num_reqs=3, mask_stride=1, vocab_size=128, seed=15)
    _check(case)
    logits = case[0]
    once = logits.clone()
    _call(case)
    _assert_close(logits, once, dtype=logits.dtype)

    # No-op inputs leave logits and workspaces untouched.
    indices_ws = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    bitmask_ws = torch.zeros((1, 1), dtype=torch.int32, device=DEVICE)
    workspaces = (indices_ws, bitmask_ws)
    no_requests = _make_case(
        num_reqs=2,
        mask_stride=1,
        vocab_size=32,
        grammar_req_indices=(),
        workspaces=workspaces,
    )
    logits = no_requests[0]
    expected = logits.clone()
    _call(no_requests)
    _assert_close(logits, expected, dtype=logits.dtype)
    assert (indices_ws == 0).all() and (bitmask_ws == 0).all()
    for kwargs in (
        dict(num_reqs=1, mask_stride=1, vocab_size=32, cu_counts=(0,)),
        dict(num_reqs=2, mask_stride=1, vocab_size=0),
    ):
        _call(_make_case(workspaces=workspaces, **kwargs))
        assert (indices_ws == 0).all() and (bitmask_ws == 0).all()


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------
@pytest.mark.apply_grammar_bitmask
def test_invalid_inputs():
    logits = torch.randn((2, 64), device=DEVICE)
    bitmask = baseline.random_bitmask(2, 2, seed=9)
    base = dict(
        logits=logits,
        grammar_req_indices=baseline.cpu_int32([0, 1]),
        cu_num_logits=baseline.int32_tensor([0, 1, 2], DEVICE),
        grammar_bitmask=bitmask,
        mask_stride=1,
        logits_indices=torch.zeros(2, dtype=torch.int32, device=DEVICE),
        bitmask=torch.zeros((2, 2), dtype=torch.int32, device=DEVICE),
    )
    invalid = [
        (dict(mask_stride=1.0), TypeError),
        (dict(mask_stride=-1), ValueError),
        (dict(logits=logits.t()), ValueError),
        (dict(logits=logits.to(torch.int32)), TypeError),
        (dict(logits=logits.to("meta")), NotImplementedError),
        (dict(logits=logits.cpu()), NotImplementedError),
        (dict(logits=logits[:1].expand(2, 64)), ValueError),
        (
            dict(grammar_req_indices=torch.tensor([0, 1], dtype=torch.int64)),
            TypeError,
        ),
        (dict(grammar_req_indices=baseline.cpu_int32([0, 1]).to(DEVICE)), ValueError),
        (
            dict(
                cu_num_logits=baseline.int32_tensor([0, 1, 2], DEVICE).to(torch.int64)
            ),
            TypeError,
        ),
        (dict(cu_num_logits=baseline.cpu_int32([0, 1, 2])), ValueError),
        (dict(cu_num_logits=baseline.int32_tensor([0], DEVICE)), ValueError),
        (dict(grammar_bitmask=bitmask.to(torch.float32)), TypeError),
        (dict(grammar_bitmask=bitmask[:, :1]), ValueError),
        (dict(grammar_bitmask=baseline.random_bitmask(3, 2, seed=10)), ValueError),
        (
            dict(mask_stride=2, grammar_bitmask=baseline.random_bitmask(3, 2, seed=10)),
            ValueError,
        ),
        (dict(grammar_req_indices=baseline.cpu_int32([0, 5])), ValueError),
        (dict(logits_indices=torch.zeros(2, device=DEVICE)), TypeError),
        (
            dict(logits_indices=torch.zeros(1, dtype=torch.int32, device=DEVICE)),
            ValueError,
        ),
        (
            dict(bitmask=torch.zeros((2, 2), device=DEVICE)),
            TypeError,
        ),
        (
            dict(bitmask=torch.zeros((2, 1), dtype=torch.int32, device=DEVICE)),
            ValueError,
        ),
        (
            dict(
                bitmask=torch.zeros((1, 2), dtype=torch.int32, device=DEVICE).expand(
                    2, 2
                )
            ),
            ValueError,
        ),
    ]
    for overrides, error in invalid:
        params = {**base, **overrides}
        with pytest.raises(error):
            flaggems_vllm.apply_grammar_bitmask(
                params["logits"],
                params["grammar_req_indices"],
                params["cu_num_logits"],
                params["grammar_bitmask"],
                params["mask_stride"],
                params["logits_indices"],
                params["bitmask"],
            )


# ---------------------------------------------------------------------------
# vLLM master native differential (NVIDIA)
# ---------------------------------------------------------------------------
def _vllm_native_supported():
    # The vLLM GPU baseline uses the structured-outputs worker; only run it on
    # that CUDA device path.
    return torch.device(DEVICE).type == "cuda" and baseline.native() is not None


def _native_reference(case):
    logits, req_indices, cu_num_logits, bitmask, mask_stride, idx_ws, mask_ws, _ = case
    native_op = baseline.native()
    native = logits.clone()
    native_op(native, req_indices, cu_num_logits, bitmask, mask_stride, idx_ws, mask_ws)
    return native


# ---------------------------------------------------------------------------
# Ascend-specific launcher behavior
# ---------------------------------------------------------------------------
def _ascend_op_module():
    if flaggems_vllm.vendor_name != "ascend":
        pytest.skip("Ascend-specific behavior")
    return importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.apply_grammar_bitmask"
    )


@pytest.mark.apply_grammar_bitmask
def test_ascend_ub_overflow_fallback(monkeypatch, caplog):
    """An oversized tile must fall back to a smaller one and stay correct."""
    mod = _ascend_op_module()
    case = _make_case(num_reqs=2, mask_stride=1, vocab_size=70, seed=21)
    monkeypatch.setattr(
        mod, "_BLOCK_SIZE_FALLBACKS", (16384, *mod._BLOCK_SIZE_FALLBACKS)
    )
    with caplog.at_level(logging.WARNING, logger=mod.logger.name):
        _check(case)
    assert "BLOCK_SIZE=16384 overflows the Ascend unified buffer" in caplog.text


@pytest.mark.apply_grammar_bitmask
def test_ascend_ub_overflow_markers():
    mod = _ascend_op_module()
    for message in (
        "ub overflow, requires 2098688 bits",
        "Unified Buffer capacity exceeded",
        "unifiedbuffer allocation failed",
    ):
        assert mod._is_ub_overflow_error(RuntimeError(message))
    assert not mod._is_ub_overflow_error(RuntimeError("unrelated compile error"))


@pytest.mark.apply_grammar_bitmask
def test_ascend_vector_core_count_retries_after_failure(monkeypatch):
    mod = _ascend_op_module()
    device_index = 0x5A5A
    mod._VECTOR_CORE_CACHE.pop(device_index, None)
    attempts = {"triton": 0}

    def fake_triton_props(idx):
        attempts["triton"] += 1
        if attempts["triton"] == 1:
            raise RuntimeError("driver not ready")
        return {"num_vectorcore": 37}

    def fake_torch_props(idx):
        raise RuntimeError("fallback unavailable")

    monkeypatch.setattr(
        mod.triton_driver.active.utils, "get_device_properties", fake_triton_props
    )
    monkeypatch.setattr(
        mod.runtime.torch_device_fn, "get_device_properties", fake_torch_props
    )
    assert mod._vector_core_count(device_index) == 1
    assert mod._vector_core_count(device_index) == 37
    assert mod._vector_core_count(device_index) == 37
    assert attempts["triton"] == 2
