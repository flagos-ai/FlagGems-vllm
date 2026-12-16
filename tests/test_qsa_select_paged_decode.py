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

from unittest.mock import patch

import pytest
import torch

import flaggems_vllm
from benchmark.test_qsa_select_paged_decode import (
    QSA_DECODE_SCENARIOS,
    _hygon_qsa_select_paged_decode,
    _ppu_device_capability,
    _to_dtype,
)

from . import accuracy_utils as utils
from . import conftest as cfg

qsa_select_paged_decode = flaggems_vllm.qsa_select_paged_decode

pytestmark = pytest.mark.qsa_select_paged_decode


try:
    if flaggems_vllm.vendor_name == "metax":
        from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer_fallback import (
            qsa_select_paged_decode as vllm_qsa_select_paged_decode,
        )
    elif flaggems_vllm.vendor_name == "hygon":
        from vllm.platforms import current_platform

        current_platform.import_kernels()
        vllm_qsa_select_paged_decode = _hygon_qsa_select_paged_decode
    else:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
            qsa_select_paged_decode as vllm_qsa_select_paged_decode,
        )

    _HAS_VLLM_QSA = True
    _VLLM_QSA_ERROR = ""
except Exception as exc:
    vllm_qsa_select_paged_decode = None
    _HAS_VLLM_QSA = False
    _VLLM_QSA_ERROR = f"{type(exc).__name__}: {exc}"


@pytest.fixture(scope="module", autouse=True)
def _scoped_ppu_device_capability():
    if flaggems_vllm.vendor_name != "thead":
        yield
        return

    from vllm.platforms import current_platform

    assert current_platform.is_ppu(), "run PPU tests with VLLM_PLUGINS=ppu"
    current_platform.import_kernels()
    with patch.object(
        type(current_platform),
        "get_device_capability",
        classmethod(_ppu_device_capability),
    ):
        yield


device = flaggems_vllm.device
_device_module = getattr(torch, device, None)
_HAS_DEVICE = _device_module is not None and _device_module.is_available()
if not _HAS_DEVICE:
    _HAS_DEVICE = bool(flaggems_vllm.runtime.torch_device_fn.device_count())

PAGE_SIZE = 16
HEAD_DIM = 128
DTYPES = (torch.bfloat16, torch.float8_e4m3fn)

# vLLM QSA decode coverage: requests, decode query length, heads, max pages.
VLLM_DECODE_SHAPES = (
    [(4, 1, 4, 128)]
    if cfg.QUICK_MODE
    else [
        (1, 1, 4, 64),
        (4, 1, 4, 128),
        (16, 1, 4, 128),
        (16, 2, 4, 128),
        (8, 4, 4, 128),
        (8, 1, 8, 128),
        (80, 1, 4, 128),
        (64, 1, 4, 512),
        (8, 1, 4, 1024),
        (32, 1, 4, 2048),
    ]
)
VLLM_BASELINE_SHAPES = {(4, 1, 4, 128), (16, 2, 4, 128), (80, 1, 4, 128)}
VLLM_BASELINE_CASES = [
    shape for shape in VLLM_DECODE_SHAPES if shape in VLLM_BASELINE_SHAPES
]

# The benchmark owns the production active set; quick mode only filters tests.
PRODUCTION_SCENARIOS = QSA_DECODE_SCENARIOS
if cfg.QUICK_MODE:
    PRODUCTION_SCENARIOS = PRODUCTION_SCENARIOS[:1]

GENERAL_CASES = [
    (shape, 2048, dtype) for shape in VLLM_DECODE_SHAPES for dtype in DTYPES
]
if not cfg.QUICK_MODE:
    GENERAL_CASES += [
        ((4, 1, 4, 128), token_topk, dtype)
        for token_topk in (4096, 8192)
        for dtype in DTYPES
    ]
PRODUCTION_CASES = [
    (scenario, dtype) for scenario in PRODUCTION_SCENARIOS for dtype in DTYPES
]


def make_inputs(
    num_requests,
    decode_query_len,
    num_heads,
    max_pages,
    token_topk,
    compress_ratio,
    dtype,
    seed,
    min_visible=None,
    max_visible=None,
    page_size=PAGE_SIZE,
    num_blocks=None,
):
    """
    Build synthetic inputs with per-row compressed visibility.

    With DQL>1, later query rows intentionally see one extra compressed column,
    exercising speculative/per-row visibility rather than shared-KV decode.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    rows = num_requests * decode_query_len
    block_topk = token_topk // compress_ratio
    columns = max_pages * page_size
    if num_blocks is None:
        num_blocks = 2712 if page_size == 196 else num_requests * max_pages

    q = torch.randn(
        rows,
        num_heads,
        HEAD_DIM,
        generator=g,
        device=device,
        dtype=torch.bfloat16,
    )
    k_cache = torch.randn(
        num_blocks,
        page_size,
        1,
        HEAD_DIM,
        generator=g,
        device=device,
        dtype=torch.bfloat16,
    )
    scales = ()
    if dtype == torch.int8:
        q = (q * 32).round().clamp(-127, 127).to(torch.int8)
        k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
        q_scale = (
            torch.randn(rows, num_heads, generator=g, device=device).abs() * 0.01
            + 0.001
        ).to(torch.float16)
        k_scale = (
            torch.randn(num_blocks, page_size, 1, generator=g, device=device).abs()
            * 0.01
            + 0.001
        ).to(torch.float16)
        scales = (q_scale, k_scale)
    else:
        q = _to_dtype(q, dtype)
        k_cache = _to_dtype(k_cache, dtype)

    perm = torch.randperm(num_blocks, generator=g, device=device)
    entry_ids = torch.arange(num_requests * max_pages, device=device)
    page_table = (
        perm[entry_ids % num_blocks].view(num_requests, max_pages).to(torch.int32)
    )

    lo = min_visible if min_visible is not None else block_topk
    vis_req = torch.randint(
        lo,
        columns + 1,
        (num_requests,),
        generator=g,
        device=device,
        dtype=torch.int32,
    )
    visible_blocks = (
        vis_req.repeat_interleave(decode_query_len)
        + torch.arange(decode_query_len, device=device, dtype=torch.int32).repeat(
            num_requests
        )
    ).clamp_(max=columns)
    if max_visible is not None:
        visible_blocks = visible_blocks.clamp(max=max_visible)

    block_indices = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)
    return (
        q,
        k_cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices,
        *scales,
    )


@torch.no_grad()
def reference_scores(args):
    """Return fp32 scores, including dequantization for scaled int8 inputs."""
    q, k_cache, page_table, visible_blocks, _, _, decode_query_len, _ = args[:8]
    q_scale = args[8] if len(args) > 8 else None
    k_scale = args[9] if len(args) > 8 else None
    rows, _, head_dim = q.shape
    page_size = k_cache.shape[1]
    columns = page_table.shape[1] * page_size
    k_flat = k_cache.view(k_cache.shape[0], page_size, head_dim)
    page_table = page_table.long()
    qf = q.float()
    scores = torch.empty(rows, columns, dtype=torch.float32, device=q.device)
    for row in range(rows):
        keys = k_flat[page_table[row // decode_query_len]]
        keys = keys.reshape(columns, head_dim).float()
        dots = keys @ qf[row].T
        if q_scale is not None:
            scales = k_scale[page_table[row // decode_query_len]].reshape(columns)
            dots = dots * scales[:, None] * q_scale[row].float()[None, :]
        scores[row] = torch.relu(dots).sum(-1)
        scores[row, int(visible_blocks[row].item()) :] = float("-inf")
    return scores


def assert_structural_full(block_indices, visible_blocks):
    """Check rows with visible >= block_topk and no -1 padding."""
    assert block_indices.dtype == torch.int32
    for row in range(block_indices.shape[0]):
        indices = block_indices[row]
        visible = int(visible_blocks[row].item())
        assert int(indices.min()) >= 0, f"row {row}: unwritten entry"
        assert int(indices.max()) < visible, f"row {row}: index out of range"
        assert indices.unique().numel() == indices.numel(), f"row {row}: duplicates"


def assert_score_capture_full(block_indices, scores, block_topk, min_ratio):
    """Check score capture for full rows without -1 padding."""
    assert (block_indices >= 0).all(), "use assert_rows for underfilled rows"
    top_values = torch.topk(scores, block_topk, dim=1).values.sum(-1)
    selected = torch.gather(scores, 1, block_indices.long()).sum(-1)
    ratios = selected / top_values.clamp_min(1e-6)
    minimum = ratios.min().item()
    assert minimum >= min_ratio, (
        f"score capture ratio {minimum:.6f} < {min_ratio} "
        f"(worst row {ratios.argmin().item()})"
    )


def assert_rows(block_indices, visible_blocks, scores, block_topk, min_ratio):
    for row_index in range(block_indices.shape[0]):
        visible = int(visible_blocks[row_index].item())
        row = block_indices[row_index]
        selected = row[row >= 0]
        assert selected.numel() == min(visible, block_topk), f"row {row_index}: count"
        if selected.numel():
            assert int(selected.min()) >= 0 and int(selected.max()) < visible
            assert (
                selected.unique().numel() == selected.numel()
            ), f"row {row_index}: duplicates"
        if visible < block_topk:
            assert int(row[visible:].min().item()) == -1, f"row {row_index}: padding"
            # Every visible block is required; order is unspecified.
            expected = torch.arange(visible, device=device, dtype=torch.int64)
            utils.gems_assert_equal(
                utils.to_reference(torch.sort(selected.long()).values),
                utils.to_reference(expected),
            )
        else:
            top_sum = torch.topk(scores[row_index], block_topk).values.sum()
            selected_sum = scores[row_index][selected.long()].sum()
            ratio = (selected_sum / top_sum.clamp_min(1e-6)).item()
            assert ratio >= min_ratio, f"row {row_index}: capture {ratio:.6f}"


def assert_vendor_agreement(args, scores):
    if not _HAS_VLLM_QSA:
        pytest.skip(f"requires the vendor vLLM baseline ({_VLLM_QSA_ERROR})")
    decode_query_len = args[6]
    if flaggems_vllm.vendor_name == "thead" and decode_query_len != 1:
        pytest.skip(
            "vendor PPU score is incorrect for DQL>1; FlagGems is already "
            "validated against the FP32 reference in this test"
        )

    vendor_args = list(args)
    vendor_args[-1] = torch.empty_like(args[-1])
    vllm_qsa_select_paged_decode(*vendor_args)

    block_topk = args[4] // args[5]
    min_ratio = 1 - 1e-4 if args[0].dtype == torch.bfloat16 else 0.99
    assert_structural_full(vendor_args[-1], args[3])
    assert_score_capture_full(vendor_args[-1], scores, block_topk, min_ratio)

    selected = torch.gather(scores, 1, args[-1].long()).sum(-1)
    vendor_selected = torch.gather(scores, 1, vendor_args[-1].long()).sum(-1)
    tolerance = 1e-3 if args[0].dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(
        selected,
        vendor_selected,
        rtol=tolerance,
        atol=1e-2 if args[0].dtype == torch.bfloat16 else 1e-1,
        msg="captured-score mismatch between FlagGems and the vendor baseline",
    )


@pytest.mark.qsa_select_paged_decode
@pytest.mark.parametrize("shape, token_topk, dtype", GENERAL_CASES)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_accuracy(shape, token_topk, dtype):
    num_requests, decode_query_len, num_heads, max_pages = shape
    args = make_inputs(
        num_requests,
        decode_query_len,
        num_heads,
        max_pages,
        token_topk,
        4,
        dtype,
        seed=1000 + sum(shape) + token_topk,
    )
    qsa_select_paged_decode(*args)

    block_topk = token_topk // 4
    scores = reference_scores(args)
    min_ratio = 1 - 1e-4 if dtype == torch.bfloat16 else 0.99
    assert_structural_full(args[-1], args[3])
    assert_score_capture_full(args[-1], scores, block_topk, min_ratio)

    if dtype == torch.bfloat16 and shape in VLLM_BASELINE_SHAPES:
        assert_vendor_agreement(args, scores)


@pytest.mark.parametrize("scenario, dtype", PRODUCTION_CASES)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_production_vs_vendor(scenario, dtype):
    num_requests, num_blocks = scenario
    args = make_inputs(
        num_requests,
        1,
        4,
        88,
        2048,
        4,
        dtype,
        seed=100 + num_requests + num_blocks,
        min_visible=8192,
        page_size=196,
        num_blocks=num_blocks,
    )
    qsa_select_paged_decode(*args)

    scores = reference_scores(args)
    min_ratio = 1 - 1e-4 if dtype == torch.bfloat16 else 0.99
    assert_structural_full(args[-1], args[3])
    assert_score_capture_full(args[-1], scores, 512, min_ratio)
    assert_vendor_agreement(args, scores)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_strict_sets():
    args = make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=29, min_visible=1024)
    qsa_select_paged_decode(*args)
    assert_structural_full(args[-1], args[3])
    scores = reference_scores(args)
    boundary = torch.topk(scores, 513, dim=1).values
    gap = (boundary[:, -2] - boundary[:, -1]).min().item()
    if gap < 1e-3:
        pytest.skip(f"top-k boundary gap {gap:.2e} is too close for strict sets")
    reference = torch.topk(scores, 512, dim=1).indices
    utils.gems_assert_equal(
        utils.to_reference(torch.sort(args[-1].long(), dim=1).values),
        utils.to_reference(torch.sort(reference, dim=1).values),
    )


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_underfilled_rows():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=7))
    args[3] = torch.tensor([0, 32, 199, 200], dtype=torch.int32, device=device)
    args[-1] = torch.empty_like(args[-1])
    qsa_select_paged_decode(*args)
    assert_rows(args[-1], args[3], reference_scores(args), 512, 1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_boundary_visible():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=7))
    args[3] = torch.tensor([511, 512, 513, 1024], dtype=torch.int32, device=device)
    args[-1] = torch.empty_like(args[-1])
    qsa_select_paged_decode(*args)
    assert_rows(args[-1], args[3], reference_scores(args), 512, 1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_mixed_fill_rows():
    args = list(make_inputs(16, 1, 4, 128, 2048, 4, torch.bfloat16, seed=11))
    visible_blocks = args[3].clone()
    visible_blocks[::2] = torch.randint(1, 512, (8,), device=device, dtype=torch.int32)
    args[3] = visible_blocks
    args[-1] = torch.empty_like(args[-1])
    qsa_select_paged_decode(*args)
    assert_rows(args[-1], args[3], reference_scores(args), 512, 1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_unsupported_dtype():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[0] = args[0].to(torch.float16)
    args[1] = args[1].to(torch.float16)
    with pytest.raises(NotImplementedError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_unsupported_block_topk():
    args = make_inputs(4, 1, 4, 512, 32768, 4, torch.bfloat16, seed=0)
    with pytest.raises(NotImplementedError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_bad_output_shape():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[-1] = torch.empty((4, 256), dtype=torch.int32, device=device)
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_non_contiguous_output():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    output = torch.empty((4, 1024), dtype=torch.int32, device=device)
    args[-1] = output[:, ::2]
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_non_dense_output():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    output = torch.empty((4, 1024), dtype=torch.int32, device=device)
    args[-1] = output[:, :512]
    assert args[-1].stride(-1) == 1
    assert not args[-1].is_contiguous()
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(
    (not _HAS_DEVICE) or flaggems_vllm.vendor_name != "thead",
    reason="requires an accelerator and the PPU-specific empty-cache guard",
)
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_empty_k_cache():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[1] = args[1][:0]
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_invalid_token_topk():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[4] = 2047
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_invalid_decode_query_len():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[6] = 3
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_bad_page_table_rows():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[2] = args[2][:-1]
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(
    flaggems_vllm.device == "npu",
    reason="CUDA/MUSA/MACA/PPU decode cases; the Ascend suite is below",
)
def test_qsa_select_paged_decode_bad_visible_shape():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[3] = args[3][:-1]
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


# ---------------------------------------------------------------------------
# Ascend 910B decode coverage
#
# Same operator contract, different score kernel: page width 192, bf16/int8
# (no fp8 on 910B), page/group lanes, the grouped score+select route, the
# seg-sort top-k route and its persistent_topk fallback.  Those cases live at
# the end of this file so the CUDA/MUSA/MACA/PPU cases above stay untouched;
# the PR-side cases skip on Ascend and these skip elsewhere.
# ---------------------------------------------------------------------------

# Ascend top-k backends: TLE top_k_per_row_decode and the persistent_topk fallback.
_ASCEND_TOPK_PATHS = ["tle", "persistent"] if device == "npu" else ["auto"]


def _ascend_force_topk_path(topk_path, monkeypatch):
    """Pin the Ascend op's top-k backend for one test case."""
    if topk_path == "auto":
        return
    # importlib, not "import ... as": the package __init__ re-exports the
    # *function* under the same name, and attribute-based imports bind the
    # function, not the module.
    import importlib

    _mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )

    if topk_path == "tle" and not _mod._TLE_TOPK_ENABLED:
        pytest.skip("TLE custom ops unavailable in this flagtree build")
    monkeypatch.setattr(_mod, "_TLE_TOPK_ENABLED", topk_path == "tle")


# (token_topk, compress_ratio) — production-legal block_topk values are
# 512 and 2048 (vllm Qwen4Exp config validation)
_ASCEND_TOPKS = [(2048, 4)] if cfg.QUICK_MODE else [(2048, 4), (8192, 4)]


# (shape, topk_cfg) pairs; combos whose column count is below block_topk
# are the underfilled case, covered by test_qsa_select_paged_decode_ascend_underfilled_rows
_ASCEND_ACCURACY_CASES = [
    (shape, topk_cfg)
    for shape in VLLM_DECODE_SHAPES
    for topk_cfg in _ASCEND_TOPKS
    if shape[3] * PAGE_SIZE >= topk_cfg[0] // topk_cfg[1]
]


# tools/ci_checks/check_operator_markers.py requires at least one function-level
# marker; the module-level `pytestmark` above already applies it to every case.
@pytest.mark.qsa_select_paged_decode
@pytest.mark.parametrize("topk_path", _ASCEND_TOPK_PATHS)
@pytest.mark.parametrize("shape, topk_cfg", _ASCEND_ACCURACY_CASES)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_ascend_accuracy(
    shape, topk_cfg, topk_path, monkeypatch
):
    _ascend_force_topk_path(topk_path, monkeypatch)
    num_requests, dql, num_heads, max_pages = shape
    token_topk, compress_ratio = topk_cfg
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        token_topk,
        compress_ratio,
        torch.bfloat16,
        seed=hash((shape, topk_cfg)) % 10000,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[-1]
    assert_structural_full(block_indices, args[3])
    scores = reference_scores(args)
    # bf16 tensor-core vs fp32 reference rounding may flip near-tied
    # boundary columns; the captured-score ratio absorbs those exchanges.
    assert_score_capture_full(block_indices, scores, block_topk, min_ratio=1 - 1e-4)


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(device != "npu", reason="Ascend grouped path")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_grouped_path(monkeypatch):
    """Page-192 / 9-group shape exercises the grouped score+select path.

    The production gate only enables it for wide batches, so lower the row
    threshold here to cover the same kernel with a cheap batch.
    """
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    if not mod._GROUPED_ENABLED:
        pytest.skip("TLE custom ops unavailable in this build")
    monkeypatch.setattr(mod, "_grouped_min_rows", lambda: 1)
    if mod._grouped_geometry(8, 16896, 192, 1, 512, False, True) is None:
        pytest.skip("grouped geometry unavailable in this build")
    calls = []
    real = mod._run_grouped_score_select

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "_run_grouped_score_select", counted)
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        8,
        1,
        4,
        88,
        token_topk,
        compress_ratio,
        torch.bfloat16,
        seed=1234,
        page_size=192,
        num_blocks=2712,
    )
    qsa_select_paged_decode(*args)
    assert calls, "grouped path was not taken"
    assert_structural_full(args[-1], args[3])
    scores = reference_scores(args)
    assert_score_capture_full(args[-1], scores, block_topk, min_ratio=1 - 1e-4)


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(device != "npu", reason="Ascend grouped path")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_grouped_eight_groups(monkeypatch):
    """Page-192 / 80-page shape is the eight-group grouped geometry.

    The fused merge must include the 8th group only through got_b; passing its
    length as a third way double-counts it (this shape caught that bug when the
    row threshold dropped below 56).
    """
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    if not mod._GROUPED_ENABLED:
        pytest.skip("TLE custom ops unavailable in this build")
    # Exercise the grouped path regardless of the production row threshold.
    monkeypatch.setattr(mod, "_grouped_min_rows", lambda: 1)
    if mod._grouped_geometry(8, 15360, 192, 1, 512, False, True) is None:
        pytest.skip("eight-group geometry unavailable in this build")
    calls = []
    real = mod._run_grouped_score_select

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "_run_grouped_score_select", counted)
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        8,
        1,
        4,
        80,
        token_topk,
        compress_ratio,
        torch.bfloat16,
        seed=4321,
        page_size=192,
        num_blocks=512,
    )
    qsa_select_paged_decode(*args)
    assert calls, "grouped path was not taken"
    assert_structural_full(args[-1], args[3])
    scores = reference_scores(args)
    assert_score_capture_full(args[-1], scores, block_topk, min_ratio=1 - 1e-4)


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(device != "npu", reason="Ascend grouped path")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_grouped_three_lanes(monkeypatch):
    """Small grouped batches can use three group lanes when they fill a wave.

    After BLOCK_N=192 the three-lane band is 48..79 rows (64 measured -6% vs
    two); rows=32 stays at two.  Run a 64-row shape through the grouped path
    and check the selection.
    """
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    if not mod._GROUPED_ENABLED:
        pytest.skip("TLE custom ops unavailable in this build")
    assert mod._grouped_gsplit(64, 20) == 3
    assert mod._grouped_gsplit(32, 20) == 2
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        64,
        1,
        4,
        88,
        token_topk,
        compress_ratio,
        torch.bfloat16,
        seed=1357,
        page_size=192,
        num_blocks=2712,
    )
    qsa_select_paged_decode(*args)
    assert_structural_full(args[-1], args[3])
    scores = reference_scores(args)
    assert_score_capture_full(args[-1], scores, block_topk, min_ratio=1 - 1e-4)


@pytest.mark.skipif(device != "npu", reason="Ascend routing rule")
@pytest.mark.parametrize(
    "columns,safe",
    [
        (14336, True),
        (14337, False),
        (15360, False),
        (16384, False),
        (16385, True),
        (16896, True),
        (20480, True),
        (28672, True),
        (28673, False),
        (32768, False),
        (32769, False),
    ],
)
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_tle_topk_safe_geometry(columns, safe):
    """Eight seg-sort segments overflow the shared merge's way count."""
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    assert mod._tle_topk_safe(columns) is safe


@pytest.mark.parametrize("shape", VLLM_BASELINE_CASES)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_ascend_strict_sets(shape):
    """Exact index-set equality, with min_visible=2K so the selection
    boundary stays far above the exact-zero score ties."""
    num_requests, dql, num_heads, max_pages = shape
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        2048,
        4,
        torch.bfloat16,
        seed=hash(shape) % 10000,
        min_visible=1024,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[-1]
    assert_structural_full(block_indices, args[3])
    scores = reference_scores(args)
    ref_idx = torch.topk(scores, 512, dim=1).indices
    res_sorted = torch.sort(block_indices.long(), dim=1).values
    ref_sorted = torch.sort(ref_idx, dim=1).values
    utils.gems_assert_equal(
        utils.to_reference(res_sorted), utils.to_reference(ref_sorted)
    )


# int8 (with dequant scales) is the Ascend stand-in for fp8: fp8 cast
# kernels are missing on torch_npu/910B, so the int8 variant runs there.
_ASCEND_INT8_OK = device == "npu"


@pytest.mark.parametrize(
    "shape",
    VLLM_BASELINE_CASES + ([] if cfg.QUICK_MODE else [(32, 1, 4, 512)]),
)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(not _ASCEND_INT8_OK, reason="int8 variant is Ascend-only")
@pytest.mark.parametrize("topk_path", _ASCEND_TOPK_PATHS)
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_accuracy_int8(shape, topk_path, monkeypatch):
    _ascend_force_topk_path(topk_path, monkeypatch)
    num_requests, dql, num_heads, max_pages = shape
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        token_topk,
        compress_ratio,
        torch.int8,
        seed=hash(shape) % 10000,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[7]
    assert_structural_full(block_indices, args[3])
    # int8 dots are exact in fp32; fp16 scale rounding may flip near-tied
    # boundary columns, absorbed by the captured-score ratio.
    assert_score_capture_full(
        block_indices, reference_scores(args), block_topk, min_ratio=0.99
    )


@pytest.mark.parametrize("shape", VLLM_BASELINE_CASES)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(not _ASCEND_INT8_OK, reason="int8 variant is Ascend-only")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_strict_sets_int8(shape):
    """Exact index-set equality for int8 (dots are integer-exact in fp32)."""
    num_requests, dql, num_heads, max_pages = shape
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        2048,
        4,
        torch.int8,
        seed=hash(shape) % 10000,
        min_visible=1024,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[7]
    assert_structural_full(block_indices, args[3])
    scores = reference_scores(args)
    ref_idx = torch.topk(scores, 512, dim=1).indices
    res_sorted = torch.sort(block_indices.long(), dim=1).values
    ref_sorted = torch.sort(ref_idx, dim=1).values
    utils.gems_assert_equal(
        utils.to_reference(res_sorted), utils.to_reference(ref_sorted)
    )


@pytest.mark.parametrize("num_blocks", (1, 2, 3))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.int8))
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_page_tail(num_blocks, dtype):
    """Interior-page K tile (no mask) must not change the selection.

    ``num_blocks`` of 2-3 keeps the page table on/near the last physical page,
    so the unmasked interior K tile and the masked last-page path both run;
    ``num_blocks=1`` disables the unmasked path via the host guard.  Repeated
    physical pages create exact score ties, so the check is the tie-robust
    capture ratio rather than exact index-set equality.
    """
    args = make_inputs(
        8,
        1,
        4,
        88,
        2048,
        4,
        dtype,
        seed=101,
        min_visible=1024,
        page_size=192,
        num_blocks=num_blocks,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[7]
    assert_structural_full(block_indices, args[3])
    scores = reference_scores(args)
    assert_score_capture_full(block_indices, scores, 512, min_ratio=1 - 1e-4)


@pytest.mark.parametrize("num_blocks", (2, 3, 8))
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_small_page_cache(num_blocks):
    """Caches with fewer pages than one K tile spans stay in bounds.

    page_size=16 with BLOCK_N=128 spans eight pages, so a two-page cache can
    only take the masked K-tile path.  Repeated physical pages create exact
    ties, hence the tie-robust capture ratio.
    """
    args = make_inputs(
        8,
        1,
        4,
        128,
        2048,
        4,
        torch.bfloat16,
        seed=303,
        min_visible=1024,
        page_size=16,
        num_blocks=num_blocks,
    )
    qsa_select_paged_decode(*args)
    block_indices = args[7]
    assert_structural_full(block_indices, args[3])
    assert_score_capture_full(
        block_indices, reference_scores(args), 512, min_ratio=1 - 1e-4
    )


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_eight_segment_width():
    """columns=15360 is eight 2048-wide segments; the shared seg-sort merge
    drops part of the last way, so this width must ride persistent_topk."""
    args = make_inputs(
        8,
        1,
        4,
        80,
        2048,
        4,
        torch.bfloat16,
        seed=406,
        min_visible=4096,
        page_size=192,
        num_blocks=640,
    )
    qsa_select_paged_decode(*args)
    block_indices = args[7]
    assert_structural_full(block_indices, args[3])
    assert_score_capture_full(
        block_indices, reference_scores(args), 512, min_ratio=1 - 1e-4
    )


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_multi_tile_page():
    """page_size=384 needs two 256-row tiles per page; both stay in bounds."""
    args = make_inputs(
        8,
        1,
        4,
        16,
        2048,
        4,
        torch.bfloat16,
        seed=404,
        min_visible=1024,
        page_size=384,
        num_blocks=64,
    )
    qsa_select_paged_decode(*args)
    block_indices = args[7]
    assert_structural_full(block_indices, args[3])
    assert_score_capture_full(
        block_indices, reference_scores(args), 512, min_ratio=1 - 1e-4
    )


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_large_pool_masked_load():
    """Pools past the fast-path cutoff take the masked 192-row K load."""
    args = make_inputs(
        8,
        1,
        4,
        128,
        2048,
        4,
        torch.bfloat16,
        seed=407,
        min_visible=1024,
        page_size=16,
        num_blocks=8300,  # > _INTERIOR_UNMASKED_MAX_PAGES, ~34 MiB at page 16
    )
    qsa_select_paged_decode(*args)
    block_indices = args[7]
    assert_structural_full(block_indices, args[3])
    assert_score_capture_full(
        block_indices, reference_scores(args), 512, min_ratio=1 - 1e-4
    )


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_strided_cache():
    """A page-major cache view must score the same as the dense layout."""
    args = make_inputs(
        8,
        1,
        4,
        16,
        2048,
        4,
        torch.bfloat16,
        seed=405,
        min_visible=1024,
        page_size=192,
        num_blocks=64,
    )
    dense = args[1]
    strided = dense.permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3)
    assert tuple(strided.shape) == tuple(dense.shape)
    assert not strided.is_contiguous()

    out_dense = torch.full_like(args[7], -1)
    out_strided = torch.full_like(args[7], -1)
    dense_args = list(args)
    dense_args[1] = dense
    dense_args[7] = out_dense
    strided_args = list(args)
    strided_args[1] = strided
    strided_args[7] = out_strided

    qsa_select_paged_decode(*dense_args)
    qsa_select_paged_decode(*strided_args)
    utils.gems_assert_equal(
        utils.to_reference(torch.sort(out_dense.long(), dim=1).values),
        utils.to_reference(torch.sort(out_strided.long(), dim=1).values),
    )


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_page_split_grid(monkeypatch):
    """Page lanes may only change the schedule, never the selection.

    With 32 rows the 20-core grid runs 4 page lanes per row while the 40-core
    grid collapses to one lane; both must return the same indices.
    """
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    base = list(
        make_inputs(
            32,
            1,
            4,
            88,
            2048,
            4,
            torch.bfloat16,
            seed=202,
            min_visible=1024,
            page_size=192,
            num_blocks=2712,
        )
    )
    results = []
    last_args = None
    for cores in (20, 40):
        monkeypatch.setattr(mod, "_score_programs", lambda _idx, c=cores: c)
        args = list(base)
        args[7] = torch.full_like(base[7], -1)
        qsa_select_paged_decode(*args)
        results.append(torch.sort(args[7].long(), dim=1).values.cpu())
        last_args = args

    utils.gems_assert_equal(
        utils.to_reference(results[0]), utils.to_reference(results[1])
    )
    scores = reference_scores(last_args)
    assert_score_capture_full(last_args[7], scores, 512, min_ratio=1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_ascend_underfilled_rows():
    # Production short-context case (vllm reference semantics): rows whose
    # visible column count is below block_topk must select ALL visible
    # columns and pad the remaining slots with -1 (the real caller hands us
    # an uninitialized output buffer).
    args = list(
        make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=7, max_visible=200)
    )
    args[-1] = torch.empty_like(args[-1])  # uninitialized, like vllm
    qsa_select_paged_decode(*args)

    block_indices, visible_blocks = args[-1], args[3]
    for r in range(block_indices.shape[0]):
        v = int(visible_blocks[r].item())
        assert v < 512
        row = block_indices[r]
        sel = row[row >= 0]
        assert sel.numel() == v, f"row {r}: {sel.numel()} != visible {v}"
        expected = torch.arange(v, device=device, dtype=torch.int64)
        utils.gems_assert_equal(
            utils.to_reference(torch.sort(sel.long()).values),
            utils.to_reference(expected),
        )
        assert int(row[v:].min().item()) == -1, f"row {r}: padding != -1"


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_all_columns_selected():
    # columns (16 pages * 16) = 256 <= block_topk 512: every visible column is
    # selected, so the operator takes the score/top-k-free path and must still
    # produce [0, visible) + -1 padding.
    args = list(
        make_inputs(
            4,
            1,
            4,
            16,
            2048,
            4,
            torch.bfloat16,
            seed=23,
            min_visible=1,
            max_visible=16 * PAGE_SIZE,
        )
    )
    assert args[2].shape[1] * args[1].shape[1] <= 512
    args[-1] = torch.empty_like(args[-1])  # uninitialized, like vllm
    qsa_select_paged_decode(*args)

    block_indices, visible_blocks = args[-1], args[3]
    for r in range(block_indices.shape[0]):
        v = int(visible_blocks[r].item())
        row = block_indices[r]
        sel = row[row >= 0]
        assert sel.numel() == v, f"row {r}: {sel.numel()} != visible {v}"
        expected = torch.arange(v, device=device, dtype=torch.int64)
        utils.gems_assert_equal(
            utils.to_reference(torch.sort(sel.long()).values),
            utils.to_reference(expected),
        )
        assert int(row[v:].min().item()) == -1, f"row {r}: padding != -1"


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_ascend_mixed_fill_rows():
    args = list(make_inputs(16, 1, 4, 128, 2048, 4, torch.bfloat16, seed=11))
    visible_blocks = args[3].clone()
    visible_blocks[::2] = torch.randint(1, 512, (8,), device=device, dtype=torch.int32)
    args[3] = visible_blocks
    args[-1] = torch.empty_like(args[-1])
    qsa_select_paged_decode(*args)

    block_indices = args[-1]
    scores = reference_scores(args)
    for r in range(16):
        v = int(visible_blocks[r].item())
        row = block_indices[r]
        sel = row[row >= 0]
        assert sel.numel() == min(v, 512)
        assert int(row[min(v, 512) :].min().item()) == -1 if v < 512 else True
        if v < 512:
            expected = torch.arange(v, device=device, dtype=torch.int64)
            utils.gems_assert_equal(
                utils.to_reference(torch.sort(sel.long()).values),
                utils.to_reference(expected),
            )
        else:
            # normal row: captured-score ratio against the fp32 reference
            top_sum = torch.topk(scores[r], 512).values.sum()
            sel_sum = scores[r][sel.long()].sum()
            assert (sel_sum / top_sum).item() >= 1 - 1e-4


# Production scenarios captured from Qwen3.8-Flash-Next serving runs.
# (num_requests, max_pages, min_visible, page_size), with columns 512~8448.
_ASCEND_SCENARIOS = [
    # columns=512; many rows under-filled (visible < 512)
    (1, 32, 256, 16),
    (19, 32, 256, 16),
    (30, 32, 256, 16),
    (48, 32, 256, 16),
    (63, 32, 256, 16),
    # columns=1280
    (1, 80, 1024, 16),
    (6, 80, 1024, 16),
    (10, 80, 1024, 16),
    (61, 80, 1024, 16),
    # columns=4352
    (1, 272, 4096, 16),
    (2, 272, 4096, 16),
    (5, 272, 4096, 16),
    (7, 272, 4096, 16),
    (10, 272, 4096, 16),
    (19, 272, 4096, 16),
    (30, 272, 4096, 16),
    (48, 272, 4096, 16),
    (61, 272, 4096, 16),
    (63, 272, 4096, 16),
    # columns=8448
    (1, 528, 8192, 16),
    (2, 528, 8192, 16),
    (3, 528, 8192, 16),
    (4, 528, 8192, 16),
    (5, 528, 8192, 16),
    (6, 528, 8192, 16),
    (7, 528, 8192, 16),
]
# The page_size=16 production scenarios run in bf16, plus int8 on Ascend.
_ASCEND_PRODUCTION_DTYPES = [torch.bfloat16]
if _ASCEND_INT8_OK and not cfg.QUICK_MODE:
    _ASCEND_PRODUCTION_DTYPES.append(torch.int8)
_ASCEND_PRODUCTION_CASES = [
    (scen, dtype) for scen in _ASCEND_SCENARIOS for dtype in _ASCEND_PRODUCTION_DTYPES
]


@pytest.mark.parametrize(
    "scen, dtype",
    (
        [((1, 32, 256, 16), torch.bfloat16)]
        if cfg.QUICK_MODE
        else _ASCEND_PRODUCTION_CASES
    ),
)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_production_shapes(scen, dtype):
    """Every production scenario must satisfy the per-row contract."""
    num_requests, max_pages, min_visible, page_size = scen
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        num_requests,
        1,
        4,
        max_pages,
        token_topk,
        compress_ratio,
        dtype,
        seed=hash(scen) % 10000,
        min_visible=min_visible,
        page_size=page_size,
    )
    qsa_select_paged_decode(*args)

    block_indices, visible_blocks = args[7], args[3]
    scores = reference_scores(args)
    min_ratio = 0.99 if dtype != torch.bfloat16 else 1 - 1e-4
    assert_rows(block_indices, visible_blocks, scores, block_topk, min_ratio)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_ascend_unsupported_dtype():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[0] = args[0].to(torch.float16)
    args[1] = args[1].to(torch.float16)
    with pytest.raises(NotImplementedError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_ascend_unsupported_block_topk():
    # token_topk // compress_ratio = 8192 exceeds the supported maximum 4096
    args = make_inputs(4, 1, 4, 512, 32768, 4, torch.bfloat16, seed=0)
    with pytest.raises(NotImplementedError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_ascend_bad_output_shape():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[-1] = torch.full((4, 256), -1, dtype=torch.int32, device=device)
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_one_sided_scale():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args.append(torch.ones((4, 4), dtype=torch.float16, device=device))
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_head_dim_mismatch():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[1] = args[1][..., :64].contiguous()
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_output_row_stride():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    wide = torch.full((4, 1024), -1, dtype=torch.int32, device=device)
    args[7] = wide[:, :512]
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_qsa_select_paged_decode_cross_device_operand():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[1] = args[1].cpu()
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


def _ascend_backend_module():
    import importlib

    return importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )


@pytest.mark.skipif(not (_HAS_DEVICE and device == "npu"), reason="Ascend NPU required")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_ascend_decode_grouped_workspace_dtype():
    mod = _ascend_backend_module()
    dev = torch.empty(1, device=device).device
    ws = mod._get_grouped_ws(dev, 8, 4, 2048, 9)
    assert ws.dtype == mod._GROUPED_WS_DTYPE
    if ws.dtype == torch.float32:
        # 1 + 2^-8 is not representable in bf16; the fp32 workspace must keep it.
        ws[0] = 1 + 1 / 256
        assert float(ws[0]) == 1 + 1 / 256


@pytest.mark.skipif(not (_HAS_DEVICE and device == "npu"), reason="Ascend NPU required")
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_ascend_decode_scratch_cache_bounded(monkeypatch):
    mod = _ascend_backend_module()
    dev = torch.empty(1, device=device).device
    monkeypatch.setattr(mod, "_GROUPED_WS_DTYPE", torch.float32)
    budget = 64 * 1024 * 1024
    monkeypatch.setattr(mod, "_SCRATCH_BUDGET_BYTES", budget)
    mod._scratch_reset()
    try:
        for rows in (8, 16, 64, 128, 512, 1024):
            mod._get_grouped_ws(dev, rows, 4, 2048, 9)
            mod._get_grouped_props(dev, rows, 11, 512)
        stats = mod._scratch_stats()
        assert stats["bytes"] <= budget
        assert stats["entries"] <= 8
        # Same acquisition order as _run_grouped_score_select, all pinned:
        # the budget must still hold and the uncached buffers must be usable.
        ws = mod._get_grouped_ws(dev, 128, 4, 2048, 9)
        ws[0] = 5.0
        assert float(ws[0]) == 5.0
        held = {mod._grouped_ws_key(dev, 128, 4, 2048, 9)}
        props = mod._get_grouped_props(dev, 128, 11, 512, protect=held)
        held.add(mod._grouped_props_key(dev, 128, 11, 512))
        got = mod._get_grouped_got(dev, 128, protect=held)
        held.add(mod._grouped_got_key(dev, 128))
        starts = mod._get_row_starts(dev, 128, protect=held)
        assert mod._scratch_stats()["bytes"] <= budget
        props[0, 0, 0] = 7.0
        got[0, 0] = 3
        starts[0] = 1
        assert float(props[0, 0, 0]) == 7.0
        assert int(got[0, 0]) == 3 and int(starts[0]) == 1
        # A new batch size in the same 64-row bucket reuses the allocation.
        a = mod._get_grouped_ws(dev, 100, 4, 2048, 9)
        b = mod._get_grouped_ws(dev, 120, 4, 2048, 9)
        assert a.data_ptr() == b.data_ptr()
        # Budget exactly one workspace: the pinned sequence must keep the
        # workspace cached, leave the later buffers uncached, and stay in budget.
        mod._scratch_reset()
        exact = 128 * 9 * 4 * 2048 * 4
        monkeypatch.setattr(mod, "_SCRATCH_BUDGET_BYTES", exact)
        ws = mod._get_grouped_ws(dev, 128, 4, 2048, 9)
        held = {mod._grouped_ws_key(dev, 128, 4, 2048, 9)}
        props = mod._get_grouped_props(dev, 128, 11, 512, protect=held)
        got = mod._get_grouped_got(dev, 128, protect=held)
        starts = mod._get_row_starts(dev, 128, protect=held)
        assert mod._scratch_stats()["bytes"] <= exact
        assert mod._scratch_stats()["entries"] == 1
        assert mod._get_grouped_ws(dev, 128, 4, 2048, 9).data_ptr() == ws.data_ptr()
        props[0, 0, 0] = 2.5
        assert float(props[0, 0, 0]) == 2.5
    finally:
        mod._scratch_reset()


@pytest.mark.skipif(
    not (_HAS_DEVICE and device == "npu" and hasattr(torch, "npu")),
    reason="Ascend NPU required",
)
@pytest.mark.parametrize(
    "rows,max_pages,grouped",
    [(16, 128, False), (8, 88, True)],
    ids=["per-page", "grouped"],
)
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_ascend_decode_two_streams_do_not_share_scratch(
    monkeypatch, rows, max_pages, grouped
):
    if not hasattr(torch.npu, "Stream"):
        pytest.skip("torch.npu.Stream unavailable")
    mod = _ascend_backend_module()
    page_size = 192 if grouped else PAGE_SIZE
    args1 = make_inputs(
        rows,
        1,
        4,
        max_pages,
        2048,
        4,
        torch.bfloat16,
        seed=11,
        page_size=page_size,
    )
    args2 = make_inputs(
        rows,
        1,
        4,
        max_pages,
        2048,
        4,
        torch.bfloat16,
        seed=12,
        page_size=page_size,
    )
    # Derive the geometry from the tensors the operator will actually see.
    actual_page = args1[1].shape[1]
    columns = args1[2].shape[1] * actual_page
    geometry = mod._grouped_geometry(rows, columns, actual_page, 1, 512, False, True)
    if grouped and geometry is None:
        pytest.skip("grouped path unavailable on this build")
    calls = []
    original = mod._run_grouped_score_select

    def counted(*a, **k):
        calls.append(1)
        return original(*a, **k)

    monkeypatch.setattr(mod, "_run_grouped_score_select", counted)
    qsa_select_paged_decode(*args1)
    qsa_select_paged_decode(*args2)
    torch.npu.synchronize()
    expected1 = args1[7].clone()
    expected2 = args2[7].clone()
    # Judge the concurrent phase, not the warmup: a compile fallback after
    # warmup must not be able to satisfy the route assertion.
    calls.clear()
    s1, s2 = torch.npu.Stream(), torch.npu.Stream()
    for round_index in range(3):
        # The reset must be ordered on the stream that writes the output.
        with torch.npu.stream(s1):
            args1[7].fill_(-1)
            qsa_select_paged_decode(*args1)
        with torch.npu.stream(s2):
            args2[7].fill_(-1)
            qsa_select_paged_decode(*args2)
        torch.npu.synchronize()
        assert torch.equal(args1[7], expected1)
        assert torch.equal(args2[7], expected2)
        if grouped:
            assert len(calls) == 2 * (
                round_index + 1
            ), "both concurrent grouped calls must take the grouped route"
    if not grouped:
        assert not calls, "per-page case must not take the grouped route"


def _ascend_tie_grouped_inputs(rows):
    """Grouped-path inputs where bf16 rounding would invert the top-k.

    Column c is even -> per-head dots [1+1/256, 0, 0, 0];
    column c is odd  -> [1, 1/512, 0, 0].  In fp32 the even columns win;
    quantising each head's product to bf16 rounds 1+1/256 to 1.0 and makes the
    odd columns win, so this also guards the default fp32 workspace.
    """
    dev = torch.empty(1, device=device).device
    q = torch.zeros(rows, 4, 128, dtype=torch.bfloat16, device=dev)
    q[:, 0, 0] = 1.0
    q[:, 0, 1] = 1.0
    q[:, 1, 2] = 1.0
    pages, page_size = 88, 192
    k = torch.zeros(pages, page_size, 1, 128, dtype=torch.bfloat16, device=dev)
    even = torch.arange(0, page_size, 2)
    odd = torch.arange(1, page_size, 2)
    k[:, even, 0, 0] = 1.0
    k[:, even, 0, 1] = 1 / 256
    k[:, odd, 0, 0] = 1.0
    k[:, odd, 0, 2] = 1 / 512
    table = (
        torch.arange(pages, dtype=torch.int32, device=dev)
        .view(1, pages)
        .repeat(rows, 1)
    )
    visible = torch.full((rows,), 1024, dtype=torch.int32, device=dev)
    out = torch.full((rows, 512), -1, dtype=torch.int32, device=dev)
    return (q, k, table, visible, 2048, 4, 1, out)


@pytest.mark.skipif(not (_HAS_DEVICE and device == "npu"), reason="Ascend NPU required")
@pytest.mark.parametrize("manual_sync", [True, False], ids=["manual", "auto"])
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend-only decode tests")
def test_ascend_decode_grouped_fp32_keeps_near_tie_order(monkeypatch, manual_sync):
    mod = _ascend_backend_module()
    rows = 8 if manual_sync else 256
    if not manual_sync:
        # The auto-sync grouped path only starts at 256 rows.
        monkeypatch.setenv("FLAGGEMS_ASCEND_QSA_GROUPED_SYNC", "0")
    if mod._grouped_geometry(rows, 88 * 192, 192, 1, 512, False, True) is None:
        pytest.skip("grouped path unavailable on this build")
    if mod._grouped_manual_sync() != manual_sync:
        pytest.skip("requested grouped sync mode unavailable")
    if rows < mod._grouped_min_rows():
        pytest.skip("row count below the grouped threshold")
    monkeypatch.setattr(mod, "_GROUPED_WS_DTYPE", torch.float32)
    mod._scratch_reset()

    def fail(*_a, **_k):
        raise AssertionError("grouped path expected, per-page kernel ran")

    monkeypatch.setattr(mod, "_qsa_mqa_paged_score_page_kernel", fail)
    args = _ascend_tie_grouped_inputs(rows)
    try:
        qsa_select_paged_decode(*args)
        torch.npu.synchronize()
        expected = torch.arange(0, 1024, 2, dtype=torch.int32, device=args[7].device)
        for row in range(rows):
            sel = args[7][row]
            assert sel.numel() == 512
            assert torch.equal(sel.sort().values, expected), row
    finally:
        mod._scratch_reset()


@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax", reason="MetaX QSA exact selection"
)
@pytest.mark.parametrize(
    "rows,width,short", [(1, 262944, False), (8, 262944, True), (20, 262944, False)]
)
def test_metax_internal_exact_topk_entry_graph(rows, width, short, monkeypatch):
    import importlib
    import math

    internal = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.ops._qsa_topk"
    )
    calls = []
    original = internal._select

    def traced(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(internal, "_select", traced)
    torch.manual_seed(382)
    q = torch.randn(rows, 4, 128, device=device, dtype=torch.bfloat16) * 0.1
    cache = torch.randn(96, 264, 1, 128, device=device, dtype=torch.bfloat16) * 0.1
    table = torch.full(
        (rows, (width + 263) // 264), -1, device=device, dtype=torch.int32
    )
    table[:, :96] = torch.arange(96, device=device, dtype=torch.int32)
    lengths = torch.full(
        (rows,), 313 if short else 7680, device=device, dtype=torch.int32
    )
    out = torch.empty(rows, 512, device=device, dtype=torch.int32)

    def run():
        qsa_select_paged_decode(q, cache, table, lengths, 2048, 4, 1, out)

    score_mod = importlib.import_module(
        "flaggems_vllm.ops.qwen4.qsa_select_paged_decode"
    )
    workspace = score_mod._get_logits(rows, table.shape[1] * 264, q.device)
    workspace.fill_(float("nan"))

    def check():
        max_visible = int(lengths.max().item())
        actual_scores = workspace[:, :max_visible].cpu()
        fp64 = torch.einsum(
            "rhd,nd->rhn",
            q.cpu().double(),
            cache.cpu().reshape(-1, 128).double(),
        ).clamp_min(0).sum(1) / math.sqrt(128)
        expected = torch.full((rows, 512), -1, dtype=torch.int32)
        for row, length in enumerate(lengths.cpu().tolist()):
            torch.testing.assert_close(
                actual_scores[row, :length],
                fp64[row, :length].float(),
                atol=2e-6,
                rtol=2e-5,
            )
            if length <= 512:
                expected[row, :length] = torch.arange(length, dtype=torch.int32)
            else:
                expected[row] = torch.argsort(
                    actual_scores[row, :length], descending=True, stable=True
                )[:512].int()
        assert torch.equal(out.cpu(), expected)

    run()
    assert calls, "public QSA entry did not reach the internal selector"
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for phase in range(2):
        q.normal_(std=0.1)
        lengths.copy_(
            torch.tensor(
                [
                    (
                        [0, 511, 512, 513, 8191, 8192, 8193, 12672, 12673, 20517][
                            (r + phase) % 10
                        ]
                    )
                    for r in range(rows)
                ],
                device=device,
                dtype=torch.int32,
            )
        )
        workspace.fill_(float("nan"))
        graph.replay()
        check()
    # Complete ties: ascending ID; values remain unchanged across replay.
    q.zero_()
    lengths.fill_(7680)
    graph.replay()
    if not short:
        assert torch.equal(
            out, torch.arange(512, device=device, dtype=torch.int32).expand(rows, -1)
        )


@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX QSA dispatch")
@pytest.mark.parametrize("mode", ["narrow", "no_tle", "k1024"])
def test_metax_qsa_existing_legacy_dispatch(mode, monkeypatch):
    import importlib

    mod = importlib.import_module("flaggems_vllm.ops.qwen4.qsa_select_paged_decode")
    cap = importlib.import_module("flaggems_vllm.runtime.backend._metax.ops._qsa_topk")
    if mode == "no_tle":
        monkeypatch.setattr(cap, "has_triton_tle_attrs", lambda attrs: False)
    calls = []
    legacy = mod._persistent_topk_impl

    def traced(*args):
        calls.append(1)
        return legacy(*args)

    monkeypatch.setattr(mod, "_persistent_topk_impl", traced)
    k = 1024 if mode == "k1024" else 512
    width = 32 if mode == "narrow" else 996
    q = torch.randn(2, 4, 128, device=device, dtype=torch.bfloat16)
    cache = torch.randn(4, 264, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.zeros(2, width, device=device, dtype=torch.int32)
    lengths = torch.full((2,), 313, device=device, dtype=torch.int32)
    out = torch.empty(2, k, device=device, dtype=torch.int32)
    qsa_select_paged_decode(q, cache, table, lengths, k * 4, 4, 1, out)
    assert calls, "existing non-target provider was not selected"
    assert torch.equal(
        out[:, :313].sort(1).values,
        torch.arange(313, device=device, dtype=torch.int32).expand(2, -1),
    )
    assert torch.equal(out[:, 313:], torch.full_like(out[:, 313:], -1))


@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX QSA dispatch")
def test_metax_qsa_existing_execution_error_no_retry(monkeypatch):
    import importlib

    mod = importlib.import_module("flaggems_vllm.ops.qwen4.qsa_select_paged_decode")
    internal = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.ops._qsa_topk"
    )

    def failed(logits, lengths, output, k):
        output.fill_(-23)
        raise RuntimeError("selection execution failed")

    def forbidden(*args):
        raise AssertionError("retry after execution")

    monkeypatch.setattr(internal, "_select", failed)
    monkeypatch.setattr(mod, "_persistent_topk_impl", forbidden)
    q = torch.zeros(1, 4, 128, device=device, dtype=torch.bfloat16)
    cache = torch.zeros(1, 264, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.zeros(1, 996, device=device, dtype=torch.int32)
    lengths = torch.tensor([200], device=device, dtype=torch.int32)
    out = torch.empty(1, 512, device=device, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="selection execution failed"):
        qsa_select_paged_decode(q, cache, table, lengths, 2048, 4, 1, out)
    assert torch.equal(out, torch.full_like(out, -23))
