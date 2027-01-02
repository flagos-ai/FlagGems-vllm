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

"""Unified dual-platform (Ascend NPU + Hygon DCU) accuracy and contract tests
for ``sparse_attn_sharedkv``.
"""

from __future__ import annotations

import builtins
import importlib
import inspect
from types import SimpleNamespace

import pytest
import torch

import flaggems_vllm
from tests import conftest as test_config
from tests.sparse_attn_sharedkv_utils import (
    ATOL,
    CASES,
    RTOL,
    ascend_reference_attention,
    build_ragged_csr,
    make_fp8_584,
    make_inputs,
    official_operator,
    output_tensor,
    ref_decode,
    ref_prefill_gathered,
    ref_prefill_paged,
    shape_label,
)

_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
_IS_HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()
_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"

npu_only = pytest.mark.skipif(not _IS_ASCEND, reason="requires an Ascend NPU")
hygon_only = pytest.mark.skipif(not _IS_HYGON, reason="requires a Hygon DCU")
gcu_only = pytest.mark.skipif(not _IS_ENFLAME, reason="requires an Enflame GCU")

ASCEND_VERSIONS = ("v0", "v1", "v2")
HYGON_VERSIONS = ("v0", "v1")
HYGON_MODES = ("swa", "c128a", "c4a")
_QUICK_HYGON_VERSIONS = ("v1",)
_QUICK_HYGON_DECODE_FMTS = ("bf16", "fp8")
_QUICK_HYGON_DECODE_HEADS = (16, 64)
_QUICK_HYGON_DECODE_BATCHES = (12,)
_QUICK_HYGON_GATHERED_HEADS = (64,)
_QUICK_HYGON_GATHERED_TOPK = (128, 704)
_QUICK_HYGON_PAGED_FMTS = ("bf16", "fp8")
_QUICK_HYGON_PAGED_HEADS = (64,)


def _skip_in_quick_mode(condition: bool) -> None:
    if test_config.QUICK_MODE and condition:
        pytest.skip("covered in full test mode")


def _ascend_mod():
    # The registered entry is the Ascend backend function; take its module.
    return importlib.import_module(flaggems_vllm.sparse_attn_sharedkv.__module__)


def _hygon_mod():
    # Wiring helper: this module is inspected whatever the active vendor is, so the
    # registered top-level entry (only bound under Hygon) cannot be used here.
    return importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops.sparse_attn_sharedkv"
    )


def _compiled_count(kernel, dev_idx: int) -> int:
    if hasattr(kernel, "kernel_cache"):
        return len(kernel.kernel_cache[dev_idx])
    if hasattr(kernel, "cache"):
        return len(kernel.cache[dev_idx])
    return len(kernel.device_caches[dev_idx][0])


# ---------------------------------------------------------------------------
# Platform-agnostic contract tests
# ---------------------------------------------------------------------------


@npu_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
def test_sparse_attn_sharedkv_rejects_cpu():
    module = _ascend_mod()
    with pytest.raises(NotImplementedError, match="Ascend NPU"):
        module.sparse_attn_sharedkv(torch.empty((1, 64, 512)))


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
def test_hygon_sparse_attn_sharedkv_rejects_cpu():
    op = _hygon_mod()
    with pytest.raises(NotImplementedError, match="HIP/DCU"):
        op.rocm_sparse_attn_decode(
            torch.empty((1, 16, 512), dtype=torch.bfloat16),
            None,
            torch.empty((1, 64, 512), dtype=torch.bfloat16),
            True,
            None,
            None,
            torch.zeros((1, 1, 16), dtype=torch.int32),
            torch.ones((1,), dtype=torch.int32),
            None,
            None,
            None,
            None,
            None,
            512**-0.5,
            512,
            448,
            64,
            torch.empty((1, 16, 512), dtype=torch.bfloat16),
        )


@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
def test_sparse_attn_sharedkv_case_labels():
    for case in CASES:
        label = shape_label(case)
        assert case.name in label or case.mode in label


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
def test_exact_vllm_das_signatures():
    op = _hygon_mod()
    hygon_ops = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops"
    )
    assert not hasattr(op, "get_mla_metadata")
    assert not hasattr(op, "FlashMLASchedMeta")
    assert "get_mla_metadata" not in hygon_ops.__all__
    assert "FlashMLASchedMeta" not in hygon_ops.__all__
    expected = {
        "rocm_sparse_attn_decode": [
            "q",
            "kv_cache",
            "swa_k_cache",
            "swa_only",
            "topk_indices",
            "topk_lens",
            "swa_indices",
            "swa_lens",
            "swa_ragged_indices",
            "swa_ragged_indptr",
            "topk_ragged_indices",
            "topk_ragged_indptr",
            "attn_sink",
            "scale",
            "head_dim",
            "nope_head_dim",
            "rope_head_dim",
            "output",
            "extra_cache_nan_free",
            "adaptive_splits",
            "inv_rope_positions",
            "inv_rope_cos_sin_cache",
            "output_mxfp8",
        ],
        "bf16_sparse_attn_decode": [
            "q",
            "kv_cache",
            "swa_k_cache",
            "swa_only",
            "topk_indices",
            "topk_lens",
            "swa_indices",
            "swa_lens",
            "swa_ragged_indices",
            "swa_ragged_indptr",
            "topk_ragged_indices",
            "topk_ragged_indptr",
            "attn_sink",
            "scale",
            "head_dim",
            "nope_head_dim",
            "rope_head_dim",
            "output",
            "extra_cache_nan_free",
            "adaptive_splits",
        ],
        "flash_mla_with_kvcache": [
            "q",
            "k_cache",
            "block_table",
            "cache_seqlens",
            "head_dim_v",
            "tile_scheduler_metadata",
            "num_splits",
            "softmax_scale",
            "causal",
            "is_fp8_kvcache",
            "indices",
            "attn_sink",
            "extra_k_cache",
            "extra_indices_in_kvcache",
            "topk_length",
            "extra_topk_length",
        ],
        "rocm_sparse_attn_prefill": [
            "q",
            "kv",
            "indices",
            "topk_length",
            "scale",
            "head_dim",
            "nope_head_dim",
            "rope_head_dim",
            "attn_sink",
            "output",
            "ragged_indices",
            "ragged_indptr",
        ],
        "flash_mla_sparse_fwd": [
            "q",
            "kv",
            "indices",
            "sm_scale",
            "d_v",
            "attn_sink",
            "topk_length",
            "config",
            "softmax_scale",
            "backend",
        ],
        "gather_bf16_k_cache": [
            "out",
            "k_cache",
            "seq_lens",
            "gather_lens",
            "block_table",
            "block_size",
            "offset",
        ],
        "dequantize_and_gather_k_cache": [
            "out",
            "k_cache",
            "seq_lens",
            "gather_lens",
            "block_table",
            "block_size",
            "offset",
            "use_fnuz",
        ],
        "combine_topk_swa_indices": [
            "topk_indices",
            "query_start_loc",
            "seq_lens",
            "gather_lens",
            "window_size",
            "compress_ratio",
            "topk",
            "M",
            "N",
            "out",
            "left_visible",
            "right_visible",
            "max_image_tokens",
        ],
        "compute_global_topk_indices_and_lens": [
            "topk_indices",
            "token_to_req_indices",
            "block_table",
            "block_size",
            "is_valid_token",
        ],
        "compute_global_topk_ragged_indices_and_indptr": [
            "topk_indices",
            "token_to_req_indices",
            "block_table",
            "block_size",
            "is_valid_token",
        ],
        "deepseek_v4_sparse_attn_prefill": [
            "q",
            "swa_k_cache",
            "swa_block_table",
            "swa_block_size",
            "query_start_loc",
            "seq_lens",
            "scale",
            "attn_sink",
            "compressed_k_cache",
            "compressed_block_table",
            "compressed_block_size",
            "topk_indices",
            "compress_ratio",
            "window_size",
            "output",
        ],
    }
    for name, params in expected.items():
        actual = list(inspect.signature(getattr(op, name)).parameters)
        assert actual == params, f"{name}: {actual} != {params}"


# ---------------------------------------------------------------------------
# Ascend NPU tests
# ---------------------------------------------------------------------------


@npu_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", ASCEND_VERSIONS)
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@torch.inference_mode()
def test_sparse_attn_sharedkv_accuracy(monkeypatch, version, case):
    official = official_operator()
    if official is None:
        pytest.skip("requires the vLLM-Ascend SparseAttnSharedKV reference")
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs = make_inputs(case, flaggems_vllm.device)
    expected = output_tensor(official(**inputs))
    actual, lse = flaggems_vllm.sparse_attn_sharedkv(
        **inputs,
        host_q_lens=(case.q_len,),
        host_kv_lens=(case.kv_len,),
    )
    torch.npu.synchronize()
    torch.testing.assert_close(
        actual.float().cpu(), expected.float().cpu(), atol=ATOL, rtol=RTOL
    )
    assert lse.numel() == 0 and lse.dtype == torch.float32
    assert actual.shape == inputs["q"].shape and actual.dtype == torch.bfloat16


def _make_ascend_ragged_inputs(
    q_lens: tuple[int, ...],
    kv_lens: tuple[int, ...],
    mode: str,
    dtype: torch.dtype,
    device: str,
    pad_q: int = 0,
    seed: int = 101,
) -> dict[str, object]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    B = len(q_lens)
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    T = cu[-1] + pad_q
    max_kv = max(kv_lens)
    ori_cols = max(1, (max_kv + 127) // 128)
    ori_pages = ori_cols * B
    q = (torch.randn((T, 64, 512), generator=gen) * 0.25).to(dtype).to(device)
    ori_kv = (
        (torch.randn((ori_pages, 128, 1, 512), generator=gen) * 0.25)
        .to(dtype)
        .to(device)
    )
    ori_bt = (
        torch.randperm(ori_pages, generator=gen, dtype=torch.int32)
        .view(B, ori_cols)
        .to(device)
    )
    cu_q = torch.tensor(cu, dtype=torch.int32, device=device)
    seq_kv = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    sinks = torch.randn((64,), generator=gen, dtype=torch.float32).to(device)

    cmp_kv = cmp_bt = sp_idx = None
    cmp_ratio = 0
    if mode in ("CFA", "SCFA"):
        cmp_ratio = 128 if mode == "CFA" else 4
        max_cmp = max(1, max_kv // cmp_ratio)
        cmp_cols = max(1, (max_cmp + 127) // 128)
        cmp_pages = cmp_cols * B
        cmp_kv = (
            (torch.randn((cmp_pages, 128, 1, 512), generator=gen) * 0.25)
            .to(dtype)
            .to(device)
        )
        cmp_bt = (
            torch.randperm(cmp_pages, generator=gen, dtype=torch.int32)
            .view(B, cmp_cols)
            .to(device)
        )
        if mode == "SCFA":
            sp_cpu = torch.full((T, 1, 512), -1, dtype=torch.int32)
            for b in range(B):
                for off in range(q_lens[b]):
                    r = cu[b] + off
                    vis = kv_lens[b] - q_lens[b] + off + 1
                    c_lim = vis // 4
                    cnt = min(c_lim, 512)
                    if cnt > 0:
                        sp_cpu[r, 0, :cnt] = torch.randperm(
                            c_lim, generator=gen, dtype=torch.int32
                        )[:cnt]
            sp_idx = sp_cpu.to(device)

    return {
        "q": q,
        "ori_kv": ori_kv,
        "cmp_kv": cmp_kv,
        "cmp_sparse_indices": sp_idx,
        "ori_block_table": ori_bt,
        "cmp_block_table": cmp_bt,
        "cu_seqlens_q": cu_q,
        "seqused_kv": seq_kv,
        "sinks": sinks,
        "softmax_scale": 512**-0.5,
        "cmp_ratio": cmp_ratio,
    }


@npu_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", ("v0", "v1"))
@pytest.mark.parametrize("mode", ("SWA", "CFA", "SCFA"))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@torch.inference_mode()
def test_sparse_attn_sharedkv_ragged_multibatch_and_padded(
    monkeypatch, version, mode, dtype
):
    """Multi-batch ragged prefill with trailing padded Q rows (BF16 & FP16)."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    # T = 110 + 180 + 14 = 304 (padded); for SWA v1 also exercise multi-batch TLE T=700
    q_lens = (310, 370) if (mode == "SWA" and version == "v1") else (110, 180)
    kv_lens = (420, 512) if (mode == "SWA" and version == "v1") else (290, 410)
    pad_q = 20 if (mode == "SWA" and version == "v1") else 14
    inputs = _make_ascend_ragged_inputs(
        q_lens, kv_lens, mode, dtype, flaggems_vllm.device, pad_q=pad_q, seed=211
    )
    actual, lse = flaggems_vllm.sparse_attn_sharedkv(**inputs)
    torch.npu.synchronize()
    assert lse.numel() == 0
    rows = [
        0,
        1,
        q_lens[0] - 1,
        q_lens[0],
        sum(q_lens) - 1,
        sum(q_lens),
        sum(q_lens) + pad_q - 1,
    ]
    expected = ascend_reference_attention(
        inputs["q"],
        inputs["ori_kv"],
        inputs["ori_block_table"],
        inputs["cu_seqlens_q"],
        inputs["seqused_kv"],
        inputs["sinks"],
        inputs["softmax_scale"],
        cmp_kv=inputs["cmp_kv"],
        cmp_block_table=inputs["cmp_block_table"],
        cmp_sparse_indices=inputs["cmp_sparse_indices"],
        cmp_ratio=inputs["cmp_ratio"],
        rows=rows,
    )
    torch.testing.assert_close(
        actual[rows].float().cpu(), expected.float(), atol=ATOL, rtol=RTOL
    )


@npu_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", ("v0", "v1"))
@torch.inference_mode()
def test_sparse_attn_sharedkv_batched_decode_wide_and_empty(monkeypatch, version):
    """Batched decode (B=16/32), wide 40K CFA extra-pass prefill, and empty T=0."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    dev = flaggems_vllm.device

    # 1. Batched decode B=24 (exercises HB64 fast_bn path)
    for mode in ("SWA", "CFA", "SCFA"):
        inputs = _make_ascend_ragged_inputs(
            (1,) * 24,
            tuple(128 + i * 37 for i in range(24)),
            mode,
            torch.bfloat16,
            dev,
            seed=301,
        )
        actual, _ = flaggems_vllm.sparse_attn_sharedkv(**inputs)
        torch.npu.synchronize()
        rows = [0, 7, 15, 23]
        expected = ascend_reference_attention(
            inputs["q"],
            inputs["ori_kv"],
            inputs["ori_block_table"],
            inputs["cu_seqlens_q"],
            inputs["seqused_kv"],
            inputs["sinks"],
            inputs["softmax_scale"],
            cmp_kv=inputs["cmp_kv"],
            cmp_block_table=inputs["cmp_block_table"],
            cmp_sparse_indices=inputs["cmp_sparse_indices"],
            cmp_ratio=inputs["cmp_ratio"],
            rows=rows,
        )
        torch.testing.assert_close(
            actual[rows].float().cpu(), expected.float(), atol=ATOL, rtol=RTOL
        )

    # 2. >32K CFA extra-pass prefill (KV=40960 -> 320 compressed tokens > big_cmp_n=256)
    gen = torch.Generator(device="cpu").manual_seed(401)
    T, kv_len = 64, 40960
    q = (torch.randn((T, 64, 512), generator=gen) * 0.25).bfloat16().to(dev)
    ori_kv = (torch.randn((8, 128, 1, 512), generator=gen) * 0.25).bfloat16().to(dev)
    cmp_kv = (torch.randn((4, 128, 1, 512), generator=gen) * 0.25).bfloat16().to(dev)
    ori_bt = (torch.arange(kv_len // 128, dtype=torch.int32) % 8).view(1, -1).to(dev)
    cmp_bt = (torch.arange(3, dtype=torch.int32) % 4).view(1, -1).to(dev)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=dev)
    seq_kv = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    sinks = torch.randn((64,), generator=gen, dtype=torch.float32).to(dev)
    actual_cfa, _ = flaggems_vllm.sparse_attn_sharedkv(
        q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_block_table=ori_bt,
        cmp_block_table=cmp_bt,
        cu_seqlens_q=cu_q,
        seqused_kv=seq_kv,
        sinks=sinks,
        softmax_scale=512**-0.5,
        cmp_ratio=128,
    )
    torch.npu.synchronize()
    rows = [0, 31, 63]
    expected_cfa = ascend_reference_attention(
        q,
        ori_kv,
        ori_bt,
        cu_q,
        seq_kv,
        sinks,
        512**-0.5,
        cmp_kv=cmp_kv,
        cmp_block_table=cmp_bt,
        cmp_ratio=128,
        rows=rows,
    )
    torch.testing.assert_close(
        actual_cfa[rows].float().cpu(), expected_cfa.float(), atol=ATOL, rtol=RTOL
    )

    # 3. Empty T=0
    out0, lse0 = flaggems_vllm.sparse_attn_sharedkv(
        q[:0],
        ori_kv=ori_kv,
        ori_block_table=ori_bt,
        cu_seqlens_q=torch.tensor([0, 0], dtype=torch.int32, device=dev),
        seqused_kv=seq_kv,
        sinks=sinks,
        softmax_scale=512**-0.5,
    )
    assert out0.shape == (0, 64, 512) and lse0.numel() == 0


@npu_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@torch.inference_mode()
def test_sparse_attn_sharedkv_validation_and_device_bounds(monkeypatch):
    """Input validation, default version check, and safe device-side bounds."""
    module = _ascend_mod()
    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    assert module.sparse_attn_sharedkv_version() == "v1"

    case = CASES[0]
    inputs = make_inputs(case, flaggems_vllm.device)

    bad_layout = dict(inputs, layout_q="BSND")
    with pytest.raises(NotImplementedError, match="TND"):
        flaggems_vllm.sparse_attn_sharedkv(
            **bad_layout,
            host_q_lens=(case.q_len,),
            host_kv_lens=(case.kv_len,),
        )

    with pytest.raises(ValueError, match="together"):
        flaggems_vllm.sparse_attn_sharedkv(**inputs, host_q_lens=(case.q_len,))

    with pytest.raises(ValueError, match="ori_block_table capacity"):
        flaggems_vllm.sparse_attn_sharedkv(
            **inputs,
            host_q_lens=(1,),
            host_kv_lens=(inputs["ori_block_table"].shape[1] * 128 + 1,),
        )

    small_cmp_bt = dict(
        inputs, cmp_block_table=torch.zeros((1, 1), dtype=torch.int32, device="npu")
    )
    with pytest.raises(ValueError, match="cmp_block_table capacity"):
        flaggems_vllm.sparse_attn_sharedkv(
            **small_cmp_bt,
            host_q_lens=(1,),
            host_kv_lens=(case.kv_len,),
        )

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v9")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        flaggems_vllm.sparse_attn_sharedkv(**inputs)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")

    # Device-side out-of-range page IDs must never corrupt ori_kv or emit NaN.
    cpu = _legacy_small_case()
    cpu["ori_block_table"][0, 0] = -1
    cpu["ori_block_table"][0, 1] = 99
    args = {
        key: value.to("npu") if isinstance(value, torch.Tensor) else value
        for key, value in cpu.items()
    }
    before = args["ori_kv"].clone()
    out, _ = flaggems_vllm.sparse_attn_sharedkv(**args)
    torch.npu.synchronize()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(args["ori_kv"], before, rtol=0, atol=0)


def _legacy_small_case():
    generator = torch.Generator().manual_seed(932)
    return dict(
        q=(torch.randn(1, 64, 512, generator=generator) * 0.2).bfloat16(),
        ori_kv=(torch.randn(2, 128, 1, 512, generator=generator) * 0.2).bfloat16(),
        ori_block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        seqused_kv=torch.tensor([17], dtype=torch.int32),
        sinks=torch.linspace(-1, 1, 64),
        softmax_scale=0.0,
    )


def _legacy_small_oracle(cpu):
    length = int(cpu["seqused_kv"][0])
    rows = []
    for logical in range(max(0, length - 128), length):
        page = int(cpu["ori_block_table"][0, logical // 128])
        rows.append(cpu["ori_kv"][page, logical % 128, 0].double())
    kv = torch.stack(rows)
    logits = cpu["q"][0].double() @ kv.T * 512**-0.5
    denominator = torch.logaddexp(
        torch.logsumexp(logits, dim=-1), cpu["sinks"].double()
    )
    return (torch.exp(logits - denominator[:, None]) @ kv)[None]


@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@npu_only
def test_sparse_attn_sharedkv_legacy_small_oracle_graph():
    cpu = _legacy_small_case()
    args = {
        key: value.to("npu") if isinstance(value, torch.Tensor) else value
        for key, value in cpu.items()
    }
    for _ in range(2):
        actual, lse = flaggems_vllm.sparse_attn_sharedkv(**args)
    torch.npu.synchronize()
    torch.testing.assert_close(
        actual.cpu().double(), _legacy_small_oracle(cpu), rtol=2e-2, atol=2e-3
    )
    assert lse.numel() == 0
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual, lse = flaggems_vllm.sparse_attn_sharedkv(**args)
    for length in (133, 29):
        cpu["q"] *= 0.8
        cpu["ori_kv"] *= 0.9
        cpu["seqused_kv"][0] = length
        cpu["ori_block_table"][0] = cpu["ori_block_table"][0].flip(0)
        cpu["sinks"] += 0.1
        for key in ("q", "ori_kv", "seqused_kv", "ori_block_table", "sinks"):
            args[key].copy_(cpu[key])
        actual.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            actual.cpu().double(), _legacy_small_oracle(cpu), rtol=2e-2, atol=2e-3
        )
        assert torch.isfinite(actual).all()


@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@npu_only
@pytest.mark.parametrize(
    "invalid, message",
    [
        ("page_negative", "physical page id"),
        ("page_upper", "physical page id"),
        ("query_start", "start at 0"),
        ("query_decreasing", "monotonically"),
        ("query_upper", "within"),
        ("query_end", "must equal"),
        ("kv_negative", "non-negative"),
        ("kv_upper", "exceeds ori_block_table capacity"),
        ("compressed_upper", "compressed KV length"),
    ],
)
def test_sparse_attn_sharedkv_legacy_invalid_host_metadata(invalid, message):
    cpu = _legacy_small_case()
    cpu["ori_block_table"] = torch.zeros((1, 65), dtype=torch.int32)
    cpu["seqused_kv"] = torch.tensor([8193], dtype=torch.int32)
    cpu["metadata"] = torch.zeros(1024, dtype=torch.int32)
    if invalid.startswith("page_"):
        cpu["ori_block_table"][0, -1] = -1 if invalid == "page_negative" else 2
    elif invalid.startswith("query_"):
        values = {
            "query_start": [1, 1],
            "query_decreasing": [0, -1],
            "query_upper": [0, 2],
            "query_end": [0, 0],
        }
        cpu["cu_seqlens_q"] = torch.tensor(values[invalid], dtype=torch.int32)
    elif invalid == "kv_negative":
        cpu["seqused_kv"][0] = -1
    elif invalid == "kv_upper":
        cpu["seqused_kv"][0] = 65 * 128 + 1
    else:
        cpu["cmp_ratio"] = 4
        cpu["cmp_kv"] = torch.zeros((1, 128, 1, 512), dtype=torch.bfloat16)
        cpu["cmp_block_table"] = torch.zeros((1, 1), dtype=torch.int32)
    args = {
        key: value.to("npu") if isinstance(value, torch.Tensor) else value
        for key, value in cpu.items()
    }
    before = args["ori_kv"].clone()
    with pytest.raises(ValueError, match=message):
        flaggems_vllm.sparse_attn_sharedkv(
            **args, host_q_lens=(1,), host_kv_lens=(8193,)
        )
    torch.testing.assert_close(args["ori_kv"], before, rtol=0, atol=0)


@npu_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", ("v0", "v1"))
@pytest.mark.parametrize("mode", ("SWA", "CFA", "SCFA"))
@torch.inference_mode()
def test_sparse_attn_sharedkv_nan_in_unused_kv_slots(monkeypatch, version, mode):
    """Unused KV slots containing NaN must never contaminate outputs via 0.0 * NaN."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    dev = flaggems_vllm.device
    for q_lens, kv_lens, pad_q in (((1,), (195,), 0), ((64,), (210,), 8)):
        inputs = _make_ascend_ragged_inputs(
            q_lens, kv_lens, mode, torch.bfloat16, dev, pad_q=pad_q, seed=777
        )
        # Poison unused tail slots in the last ori page (indices >= kv_lens[0] % 128)
        ori_last_pg = int(inputs["ori_block_table"][0, kv_lens[0] // 128].item())
        inputs["ori_kv"][ori_last_pg, kv_lens[0] % 128 :] = float("nan")
        if inputs["cmp_kv"] is not None:
            ratio = inputs["cmp_ratio"]
            c_lim = kv_lens[0] // ratio
            cmp_last_pg = int(inputs["cmp_block_table"][0, c_lim // 128].item())
            inputs["cmp_kv"][cmp_last_pg, c_lim % 128 :] = float("nan")
            if mode == "SCFA":
                # Poison slot 0 (which SIMD fallback index=offs_n would read if unmasked)
                inputs["cmp_sparse_indices"][:, 0, 10:] = -1
                if c_lim > 10:
                    inputs["cmp_sparse_indices"][:, 0, :10] = torch.arange(
                        1, 11, dtype=torch.int32, device=dev
                    )
                    cmp_pg0 = int(inputs["cmp_block_table"][0, 0].item())
                    inputs["cmp_kv"][cmp_pg0, 0] = float("nan")

        actual, _ = flaggems_vllm.sparse_attn_sharedkv(**inputs)
        torch.npu.synchronize()
        assert torch.isfinite(actual).all(), f"NaN leaked in {version}/{mode}/{q_lens}"
        rows = [0] if q_lens[0] == 1 else [0, 1, 31, 63, 64, 71]
        expected = ascend_reference_attention(
            inputs["q"],
            inputs["ori_kv"],
            inputs["ori_block_table"],
            inputs["cu_seqlens_q"],
            inputs["seqused_kv"],
            inputs["sinks"],
            inputs["softmax_scale"],
            cmp_kv=inputs["cmp_kv"],
            cmp_block_table=inputs["cmp_block_table"],
            cmp_sparse_indices=inputs["cmp_sparse_indices"],
            cmp_ratio=inputs["cmp_ratio"],
            rows=rows,
        )
        torch.testing.assert_close(
            actual[rows].float().cpu(), expected.float(), atol=ATOL, rtol=RTOL
        )


@npu_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@torch.inference_mode()
def test_sparse_attn_sharedkv_v0_never_imports_tle(monkeypatch):
    """v0 runs pure standard Triton kernels; only v1/v2 imports Ascend TLE."""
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
    inputs = _make_ascend_ragged_inputs(
        (64,), (256,), "SCFA", torch.bfloat16, flaggems_vllm.device, seed=501
    )

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    actual, _ = flaggems_vllm.sparse_attn_sharedkv(**inputs)
    torch.npu.synchronize()
    assert imported == []
    assert torch.isfinite(actual).all()

    imported.clear()
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    flaggems_vllm.sparse_attn_sharedkv(**inputs)
    torch.npu.synchronize()
    assert imported, "v1 did not import triton.experimental.tle"


@npu_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@torch.inference_mode()
def test_sparse_attn_sharedkv_dynamic_shape_zero_recompilation(monkeypatch):
    """Varying T and B within the same structural regime must not recompile kernels."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    module = _ascend_mod()
    dev_idx = int(torch.npu.current_device())

    def run_swa_prefill(q_lens, kv_lens):
        inp = _make_ascend_ragged_inputs(
            q_lens, kv_lens, "SWA", torch.bfloat16, flaggems_vllm.device, seed=601
        )
        out, _ = flaggems_vllm.sparse_attn_sharedkv(**inp)
        torch.npu.synchronize()
        return out, inp

    # Warm up multi-batch SWA TLE regime (T >= n_cube * 32, fixed TOKEN_BURST=32)
    run_swa_prefill((340, 340), (400, 420))
    kernels = (module._pack_ori_exact_kernel, module._prefill_swa_tle_kernel)
    before = [_compiled_count(k, dev_idx) for k in kernels]

    for q_lens, kv_lens in (
        ((341, 355), (410, 450)),
        ((220, 240, 260), (300, 320, 350)),
    ):
        out, inp = run_swa_prefill(q_lens, kv_lens)
        rows = [0, q_lens[0], sum(q_lens) - 1]
        exp = ascend_reference_attention(
            inp["q"],
            inp["ori_kv"],
            inp["ori_block_table"],
            inp["cu_seqlens_q"],
            inp["seqused_kv"],
            inp["sinks"],
            inp["softmax_scale"],
            rows=rows,
        )
        torch.testing.assert_close(
            out[rows].float().cpu(), exp.float(), atol=ATOL, rtol=RTOL
        )

    after = [_compiled_count(k, dev_idx) for k in kernels]
    assert (
        after == before
    ), f"Unexpected Ascend recompilation on dynamic T/B: before={before}, after={after}"


# ---------------------------------------------------------------------------
# Hygon DCU vLLM-DAS tests
# ---------------------------------------------------------------------------


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
def test_hygon_version_selection_and_v0_tle_isolation(monkeypatch):
    """v0 must never import triton.experimental.tle; v1 default; v2 reserved; v9 invalid."""
    op = _hygon_mod()
    q = torch.randn((2, 16, 512), dtype=torch.bfloat16, device="cuda")
    kv = torch.randn((4, 64, 512), dtype=torch.bfloat16, device="cuda")
    idx = torch.zeros((2, 1, 16), dtype=torch.int32, device="cuda")
    lens = torch.full((2,), 16, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
    assert op._resolve_version() == "v1"

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v2")
    with pytest.raises(NotImplementedError, match="reserved"):
        op.rocm_sparse_attn_decode(
            q,
            None,
            kv,
            True,
            None,
            None,
            idx,
            lens,
            None,
            None,
            None,
            None,
            None,
            512**-0.5,
            512,
            448,
            64,
            out,
        )
    with pytest.raises(NotImplementedError, match="reserved"):
        op.rocm_sparse_attn_prefill(
            q,
            kv.view(-1, 1, 512),
            idx,
            lens,
            512**-0.5,
            512,
            448,
            64,
            None,
            out,
        )
    with pytest.raises(NotImplementedError, match="reserved"):
        op.deepseek_v4_sparse_attn_prefill(
            q,
            kv,
            torch.zeros((1, 2), dtype=torch.int32, device="cuda"),
            64,
            torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
            torch.tensor([2], dtype=torch.int32, device="cuda"),
            512**-0.5,
        )

    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "V0")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        op.rocm_sparse_attn_decode(
            q,
            None,
            kv,
            True,
            None,
            None,
            idx,
            lens,
            None,
            None,
            None,
            None,
            None,
            512**-0.5,
            512,
            448,
            64,
            out,
        )

    # Verify v0 never imports triton.experimental.tle from our module; v1 does.
    real_import = builtins.__import__
    imported = []

    def guarded(name, globals=None, *args, **kwargs):
        caller = (globals or {}).get("__name__", "")
        if name.startswith("triton.experimental.tle") and caller == op.__name__:
            imported.append(name)
        return real_import(name, globals, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", guarded)
        mp.setenv("GET_FLAGGEMS_VERSION", "v0")
        op.rocm_sparse_attn_decode(
            q,
            None,
            kv,
            True,
            None,
            None,
            idx,
            lens,
            None,
            None,
            None,
            None,
            None,
            512**-0.5,
            512,
            448,
            64,
            out,
        )
        assert torch.isfinite(out).all()
        assert imported == [], f"v0 unexpectedly imported TLE: {imported}"

        mp.setenv("GET_FLAGGEMS_VERSION", "v1")
        op.rocm_sparse_attn_decode(
            q,
            None,
            kv,
            True,
            None,
            None,
            idx,
            lens,
            None,
            None,
            None,
            None,
            None,
            512**-0.5,
            512,
            448,
            64,
            out,
        )
        assert imported, "v1 did not import triton.experimental.tle"

    # Simulate unavailable TLE under v1 -> NotImplementedError.
    def block_tle(name, *args, **kwargs):
        if name.startswith("triton.experimental.tle"):
            raise ImportError("blocked TLE for test")
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setenv("GET_FLAGGEMS_VERSION", "v1")
        mp.setattr(builtins, "__import__", block_tle)
        with pytest.raises(NotImplementedError, match="FlagTree TLE"):
            op.rocm_sparse_attn_decode(
                q,
                None,
                kv,
                True,
                None,
                None,
                idx,
                lens,
                None,
                None,
                None,
                None,
                None,
                512**-0.5,
                512,
                448,
                64,
                out,
            )

    # patch/unpatch require explicit target module (no implicit vllm import in src/)
    with pytest.raises(ValueError, match="explicitly"):
        op.patch_vllm_deepseek_v4()
    with pytest.raises(ValueError, match="explicitly"):
        op.unpatch_vllm_deepseek_v4()


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
def test_hygon_composite_helpers_bf16_and_fp8(monkeypatch, version):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    op = _hygon_mod()
    torch.manual_seed(11)
    swa_bf16 = torch.randn((8, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    swa_fp8, swa_deq = make_fp8_584(swa_bf16)
    swa_fp8.view(8, -1)[1, 64 * 576 + 3 * 8 : 64 * 576 + 3 * 8 + 7] = 0
    swa_deq[1, 3, :448] = 0
    # UE8M0 scale byte 255 (NaN/inf sentinel) must dequantize safely to 0.0
    swa_fp8.view(8, -1)[1, 64 * 576 + 4 * 8 : 64 * 576 + 4 * 8 + 7] = 255
    swa_deq[1, 4, :448] = 0

    bt = torch.tensor([[2, 0, 5], [1, 3, 4]], dtype=torch.int32, device="cuda")
    sl = torch.tensor([150, 140], dtype=torch.int32, device="cuda")
    gl = torch.tensor([90, 140], dtype=torch.int32, device="cuda")

    out_bf16 = torch.zeros((2, 200, 512), dtype=torch.bfloat16, device="cuda")
    op.gather_bf16_k_cache(out_bf16, swa_bf16, sl, gl, bt, 64, 10)
    out_fp8 = torch.zeros((2, 200, 512), dtype=torch.bfloat16, device="cuda")
    op.dequantize_and_gather_k_cache(out_fp8, swa_fp8, sl, gl, bt, 64, 10)

    for r in range(2):
        s_len, g_len = int(sl[r]), int(gl[r])
        for i in range(g_len):
            lp, off = divmod(s_len - g_len + i, 64)
            pb = int(bt[r, lp])
            assert torch.equal(out_bf16[r, 10 + i], swa_bf16[pb, off])
            assert torch.equal(out_fp8[r, 10 + i], swa_deq[pb, off])

    # Out-of-bounds block_table entries must safely zero-fill instead of OOB reads
    bad_bt = torch.tensor([[-1, 999, 0]], dtype=torch.int32, device="cuda")
    bad_sl = torch.tensor([140], dtype=torch.int32, device="cuda")
    oob_bf16 = torch.ones((1, 140, 512), dtype=torch.bfloat16, device="cuda")
    op.gather_bf16_k_cache(oob_bf16, swa_bf16, bad_sl, None, bad_bt, 64, 0)
    assert (oob_bf16[0, :128] == 0).all()
    assert torch.equal(oob_bf16[0, 128:140], swa_bf16[0, :12])
    oob_fp8 = torch.ones((1, 140, 512), dtype=torch.bfloat16, device="cuda")
    op.dequantize_and_gather_k_cache(oob_fp8, swa_fp8, bad_sl, None, bad_bt, 64, 0)
    assert (oob_fp8[0, :128] == 0).all()
    assert torch.equal(oob_fp8[0, 128:140], swa_deq[0, :12])

    qsl = torch.tensor([0, 3, 7], dtype=torch.int32, device="cuda")
    topk_in = torch.randint(0, 30, (7, 16), dtype=torch.int32, device="cuda")
    cidx, clens = op.combine_topk_swa_indices(topk_in, qsl, sl, gl, 128, 4, 16, 200, 40)
    assert cidx.shape == (7, 256) and clens.shape == (7,)
    assert int(clens[0]) == min(148 // 4, 16) + min(148, 128)

    loc = torch.tensor(
        [[0, 65, -1, 130], [1, -1, -1, 128]], dtype=torch.int32, device="cuda"
    )
    t2r = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    valid_t = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
    gidx, glens = op.compute_global_topk_indices_and_lens(loc, t2r, bt, 64, valid_t)
    assert gidx[0].tolist() == [2 * 64 + 0, 0 * 64 + 1, -1, 5 * 64 + 2]
    assert glens.tolist() == [3, 0]
    rag, indptr, rlens = op.compute_global_topk_ragged_indices_and_indptr(
        loc, t2r, bt, 64, valid_t
    )
    assert rlens.tolist() == [3, 0] and indptr.tolist() == [0, 3, 3]
    assert rag[:3].tolist() == [2 * 64 + 0, 0 * 64 + 1, 5 * 64 + 2]

    # Multi-chunk (>1024) stream-compaction & Triton prefix-sum verification
    n_big = 1500
    loc_big = torch.randint(-1, 180, (n_big, 4), dtype=torch.int32, device="cuda")
    t2r_big = torch.zeros((n_big,), dtype=torch.int32, device="cuda")
    val_big = torch.ones((n_big,), dtype=torch.int32, device="cuda")
    rag_big, indptr_big, lens_big = op.compute_global_topk_ragged_indices_and_indptr(
        loc_big, t2r_big, bt, 64, val_big
    )
    exp_indptr = torch.zeros((n_big + 1,), dtype=torch.int32)
    exp_indptr[1:] = torch.cumsum(lens_big.cpu(), dim=0, dtype=torch.int32)
    assert torch.equal(indptr_big.cpu(), exp_indptr)
    assert (rag_big[: int(exp_indptr[-1])] >= 0).all()

    # Wide topk (>1024) multi-chunk per-row compaction with interleaved -1 slots
    loc_wide = torch.randint(-2, 180, (3, 1400), dtype=torch.int32, device="cuda")
    t2r_wide = torch.tensor([0, 1, 0], dtype=torch.int32, device="cuda")
    val_wide = torch.tensor([1, 1, 0], dtype=torch.int32, device="cuda")
    gidx_w, _ = op.compute_global_topk_indices_and_lens(
        loc_wide, t2r_wide, bt, 64, val_wide
    )
    rag_w, indptr_w, lens_w = op.compute_global_topk_ragged_indices_and_indptr(
        loc_wide, t2r_wide, bt, 64, val_wide
    )
    for r in range(3):
        st, ed = int(indptr_w[r]), int(indptr_w[r + 1])
        exp_row = [x for x in gidx_w[r].cpu().tolist() if x >= 0]
        assert ed - st == int(lens_w[r]) == len(exp_row)
        assert rag_w[st:ed].cpu().tolist() == exp_row


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
@pytest.mark.parametrize("fmt", ("bf16", "fp16", "fp8"))
@pytest.mark.parametrize("H", (8, 16, 24, 64))
@pytest.mark.parametrize("B", (1, 12))
@pytest.mark.parametrize("mode", HYGON_MODES)
def test_hygon_decode_all_formats_heads_and_modes(
    monkeypatch, version, fmt, H, B, mode
):
    _skip_in_quick_mode(
        version not in _QUICK_HYGON_VERSIONS
        or fmt not in _QUICK_HYGON_DECODE_FMTS
        or H not in _QUICK_HYGON_DECODE_HEADS
        or B not in _QUICK_HYGON_DECODE_BATCHES
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    op = _hygon_mod()
    torch.manual_seed(100 + H + B)
    scale = 512**-0.5
    q_dtype = torch.float16 if fmt == "fp16" else torch.bfloat16
    swa_raw = torch.randn((10, 64, 512), dtype=q_dtype, device="cuda") * 0.4
    ext_raw = torch.randn((10, 64, 512), dtype=q_dtype, device="cuda") * 0.4
    if fmt == "fp8":
        # Inject NaN into the unquantized BF16 RoPE segment [448:] of extra cache
        ext_raw[0, 1, 448:464] = float("nan")
        swa_c, swa_deq = make_fp8_584(swa_raw)
        ext_c, ext_deq = make_fp8_584(ext_raw)
    else:
        swa_c, swa_deq = swa_raw, swa_raw
        ext_c, ext_deq = ext_raw, ext_raw
        ext_c[0, 1, :32] = float("nan")

    q = torch.randn((B, H, 512), dtype=q_dtype, device="cuda") * 0.4
    sink = (
        torch.randn((H + 8,), dtype=torch.float32, device="cuda")
        if (H % 16 == 0)
        else None
    )
    swa_idx = torch.randint(0, 10 * 64, (B, 128), dtype=torch.int32, device="cuda")
    swa_len = torch.randint(1, 129, (B,), dtype=torch.int32, device="cuda")
    if B > 1:
        swa_len[-1] = 0
        swa_idx[0, 3] = -1

    ek = {"swa": 0, "c128a": 48, "c4a": 256}[mode]
    ext_idx = (
        torch.randint(0, 10 * 64, (B, max(ek, 1)), dtype=torch.int32, device="cuda")
        if ek > 0
        else None
    )
    ext_len = (
        torch.randint(0, ek + 1, (B,), dtype=torch.int32, device="cuda")
        if ek > 0
        else None
    )
    if ek > 0:
        ext_idx[0, 0] = 1
        ext_len[0] = max(int(ext_len[0]), 4)
        if B > 1:
            ext_len[-1] = 0

    ref_o, ref_lse = ref_decode(
        q,
        swa_deq,
        ext_deq if ek > 0 else None,
        swa_idx,
        swa_len,
        ext_idx,
        ext_len,
        scale,
        sink,
    )
    tol = 0.025 if q_dtype == torch.bfloat16 else 0.01

    out = torch.empty_like(q)
    ret_dense = flaggems_vllm.rocm_sparse_attn_decode(
        q,
        ext_c if ek > 0 else None,
        swa_c,
        ek == 0,
        ext_idx.unsqueeze(1) if ek > 0 else None,
        ext_len,
        swa_idx.unsqueeze(1),
        swa_len,
        None,
        None,
        None,
        None,
        sink,
        scale,
        512,
        448,
        64,
        out,
        extra_cache_nan_free=False,
    )
    assert ret_dense == 0
    torch.testing.assert_close(out.cpu(), ref_o, atol=tol, rtol=tol)

    s_rag, s_ip = build_ragged_csr(swa_idx, swa_len)
    e_rag, e_ip = build_ragged_csr(ext_idx, ext_len) if ek > 0 else (None, None)
    out_r = torch.empty_like(q)
    ret_rag = flaggems_vllm.rocm_sparse_attn_decode(
        q,
        ext_c if ek > 0 else None,
        swa_c,
        ek == 0,
        None,
        None,
        swa_idx.unsqueeze(1),
        swa_len,
        s_rag,
        s_ip,
        e_rag,
        e_ip,
        sink,
        scale,
        512,
        448,
        64,
        out_r,
        extra_cache_nan_free=False,
    )
    assert ret_rag == 0
    torch.testing.assert_close(out_r.cpu(), ref_o, atol=tol, rtol=tol)

    out_fm, lse_fm = op.flash_mla_with_kvcache(
        q.unsqueeze(1),
        swa_c.unsqueeze(2),
        tile_scheduler_metadata=None,
        softmax_scale=scale,
        is_fp8_kvcache=(fmt == "fp8"),
        indices=swa_idx.unsqueeze(1),
        topk_length=swa_len,
        attn_sink=sink,
        extra_k_cache=ext_c.unsqueeze(2) if ek > 0 else None,
        extra_indices_in_kvcache=ext_idx.unsqueeze(1) if ek > 0 else None,
        extra_topk_length=ext_len,
    )
    torch.testing.assert_close(out_fm.squeeze(1).cpu(), ref_o, atol=tol, rtol=tol)
    assert lse_fm.shape == (B, H, 1)
    valid_lse = torch.isfinite(ref_lse)
    torch.testing.assert_close(
        lse_fm.squeeze(-1).cpu()[valid_lse], ref_lse[valid_lse], atol=0.05, rtol=0.02
    )
    assert torch.isneginf(lse_fm.squeeze(-1).cpu()[~valid_lse]).all()

    if fmt == "fp8":
        with pytest.raises(TypeError):
            flaggems_vllm.bf16_sparse_attn_decode(
                q,
                None,
                swa_c,
                True,
                None,
                None,
                swa_idx.unsqueeze(1),
                swa_len,
                None,
                None,
                None,
                None,
                sink,
                scale,
                512,
                448,
                64,
                out,
            )
    elif H == 16 and B == 1 and mode == "swa":
        out_b = torch.empty_like(q)
        flaggems_vllm.bf16_sparse_attn_decode(
            q,
            None,
            swa_c,
            True,
            None,
            None,
            swa_idx.unsqueeze(1),
            swa_len,
            None,
            None,
            None,
            None,
            sink,
            scale,
            512,
            448,
            64,
            out_b,
        )
        torch.testing.assert_close(out_b.cpu(), ref_o, atol=tol, rtol=tol)


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
def test_hygon_decode_mtp4_and_empty_and_h128(monkeypatch, version):
    _skip_in_quick_mode(version not in _QUICK_HYGON_VERSIONS)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    op = _hygon_mod()
    torch.manual_seed(55)
    scale = 512**-0.5
    swa = torch.randn((8, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    q = torch.randn((3, 4, 128, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    idx = torch.randint(0, 8 * 64, (3, 4, 96), dtype=torch.int32, device="cuda")
    lens = torch.tensor([64, 96, 32], dtype=torch.int32, device="cuda")
    sink = torch.randn((128,), dtype=torch.float32, device="cuda")
    out, lse = op.flash_mla_with_kvcache(
        q,
        swa.unsqueeze(2),
        softmax_scale=scale,
        indices=idx,
        topk_length=lens,
        attn_sink=sink,
    )
    ref_o, ref_lse = ref_decode(
        q.reshape(12, 128, 512),
        swa,
        None,
        idx.reshape(12, 96),
        lens.unsqueeze(1).expand(3, 4).reshape(12),
        None,
        None,
        scale,
        sink,
    )
    torch.testing.assert_close(
        out.reshape(12, 128, 512).cpu(), ref_o, atol=0.025, rtol=0.025
    )
    torch.testing.assert_close(
        lse.transpose(1, 2).reshape(12, 128).cpu(), ref_lse, atol=0.05, rtol=0.02
    )

    q0 = torch.empty((0, 64, 512), dtype=torch.bfloat16, device="cuda")
    o0 = torch.empty_like(q0)
    flaggems_vllm.rocm_sparse_attn_decode(
        q0,
        None,
        swa,
        True,
        None,
        None,
        torch.empty((0, 1, 128), dtype=torch.int32, device="cuda"),
        torch.empty((0,), dtype=torch.int32, device="cuda"),
        None,
        None,
        None,
        None,
        sink[:64],
        scale,
        512,
        448,
        64,
        o0,
    )
    assert o0.shape == (0, 64, 512)


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
@pytest.mark.parametrize("H", (8, 16, 64))
@pytest.mark.parametrize("topk", (128, 256, 384, 704))
@pytest.mark.parametrize("use_sink", (True, False))
def test_hygon_prefill_gathered_and_flash_mla_sparse_fwd(
    monkeypatch, version, H, topk, use_sink
):
    _skip_in_quick_mode(
        version not in _QUICK_HYGON_VERSIONS
        or H not in _QUICK_HYGON_GATHERED_HEADS
        or topk not in _QUICK_HYGON_GATHERED_TOPK
        or not use_sink
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    op = _hygon_mod()
    torch.manual_seed(200 + H + topk)
    S_Q, S_KV, scale = 19, 900, 512**-0.5
    q = torch.randn((S_Q, H, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    kv = torch.randn((S_KV, 1, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    idx = torch.randint(0, S_KV, (S_Q, 1, topk), dtype=torch.int32, device="cuda")
    lens = torch.randint(1, topk + 1, (S_Q,), dtype=torch.int32, device="cuda")
    lens[-1] = 0
    idx[0, 0, 5] = -1
    sink = torch.randn((H,), dtype=torch.float32, device="cuda") if use_sink else None

    ref_o, ref_mx, ref_lse = ref_prefill_gathered(q, kv, idx, lens, scale, sink)

    out_fm, mx_fm, lse_fm = op.flash_mla_sparse_fwd(
        q, kv, idx, sm_scale=scale, attn_sink=sink, topk_length=lens
    )
    torch.testing.assert_close(out_fm.cpu(), ref_o, atol=0.025, rtol=0.025)
    valid = torch.isfinite(ref_mx)
    torch.testing.assert_close(mx_fm.cpu()[valid], ref_mx[valid], atol=0.05, rtol=0.02)
    torch.testing.assert_close(
        lse_fm.cpu()[valid], ref_lse[valid], atol=0.05, rtol=0.02
    )
    assert (
        torch.isneginf(mx_fm[-1].cpu()).all() and torch.isposinf(lse_fm[-1].cpu()).all()
    )
    assert (out_fm[-1] == 0).all()

    out_d = torch.empty_like(q)
    flaggems_vllm.rocm_sparse_attn_prefill(
        q, kv, idx, lens, scale, 512, 448, 64, sink, out_d
    )
    torch.testing.assert_close(out_d.cpu(), ref_o, atol=0.025, rtol=0.025)

    r_idx, r_ip = build_ragged_csr(idx.squeeze(1), lens)
    out_r = torch.empty_like(q)
    flaggems_vllm.rocm_sparse_attn_prefill(
        q,
        kv,
        idx,
        None,
        scale,
        512,
        448,
        64,
        sink,
        out_r,
        ragged_indices=r_idx,
        ragged_indptr=r_ip,
    )
    torch.testing.assert_close(out_r.cpu(), ref_o, atol=0.025, rtol=0.025)


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
@pytest.mark.parametrize("fmt", ("bf16", "fp16", "fp8"))
@pytest.mark.parametrize("H", (16, 64))
@pytest.mark.parametrize("mode", HYGON_MODES)
def test_hygon_fused_paged_prefill_multibatch_ragged(
    monkeypatch, version, fmt, H, mode
):
    _skip_in_quick_mode(
        version not in _QUICK_HYGON_VERSIONS
        or fmt not in _QUICK_HYGON_PAGED_FMTS
        or H not in _QUICK_HYGON_PAGED_HEADS
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    torch.manual_seed(300 + H)
    scale = 512**-0.5
    q_dtype = torch.float16 if fmt == "fp16" else torch.bfloat16
    swa_raw = torch.randn((16, 64, 512), dtype=q_dtype, device="cuda") * 0.4
    cmp_raw = torch.randn((64, 2, 512), dtype=q_dtype, device="cuda") * 0.4
    if fmt == "fp8":
        swa_c, swa_deq = make_fp8_584(swa_raw)
        cmp_c, cmp_deq = make_fp8_584(cmp_raw)
    else:
        swa_c, swa_deq = swa_raw, swa_raw
        cmp_c, cmp_deq = cmp_raw, cmp_raw

    T = 95
    q = torch.randn((T, H, 512), dtype=q_dtype, device="cuda") * 0.4
    qsl = torch.tensor([5, 40, 97], dtype=torch.int32, device="cuda")
    sl = torch.tensor([160, 220], dtype=torch.int32, device="cuda")
    swa_bt = torch.tensor(
        [[0, 1, 2, 3], [4, 5, -1, 7]], dtype=torch.int32, device="cuda"
    )
    cmp_bt = (
        torch.arange(28, dtype=torch.int32, device="cuda").unsqueeze(0).repeat(2, 1)
    )
    sink = torch.randn((H,), dtype=torch.float32, device="cuda")
    ratio = {"swa": 1, "c128a": 128, "c4a": 4}[mode]
    topk = (
        torch.randint(0, 55, (T, 40), dtype=torch.int32, device="cuda")
        if mode == "c4a"
        else None
    )
    if topk is not None:
        topk[:, 0] = -1

    actual = flaggems_vllm.deepseek_v4_sparse_attn_prefill(
        q,
        swa_c,
        swa_bt,
        64,
        qsl,
        sl,
        scale,
        sink,
        compressed_k_cache=None if ratio == 1 else cmp_c,
        compressed_block_table=None if ratio == 1 else cmp_bt,
        compressed_block_size=0 if ratio == 1 else 2,
        topk_indices=topk,
        compress_ratio=ratio,
        window_size=128,
    )
    expected = ref_prefill_paged(
        q,
        swa_deq,
        swa_bt,
        64,
        qsl,
        sl,
        scale,
        sink,
        None if ratio == 1 else cmp_deq,
        None if ratio == 1 else cmp_bt,
        0 if ratio == 1 else 2,
        topk,
        ratio,
        128,
    )
    tol = 0.025 if q_dtype == torch.bfloat16 else 0.01
    torch.testing.assert_close(actual.cpu(), expected, atol=tol, rtol=tol)


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
@pytest.mark.parametrize(
    "window_size,ratio,use_topk", ((100, 1, False), (300, 128, False), (64, 8, True))
)
def test_hygon_fused_paged_prefill_generalized_window_and_ratio(
    monkeypatch, version, window_size, ratio, use_topk
):
    _skip_in_quick_mode(version not in _QUICK_HYGON_VERSIONS)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    torch.manual_seed(404 + window_size)
    T, H, scale = 48, 32, 512**-0.5
    q = torch.randn((T, H, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    swa_c = torch.randn((16, 32, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    cmp_c = torch.randn((8, 16, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    swa_bt = torch.arange(16, dtype=torch.int32, device="cuda").unsqueeze(0)
    cmp_bt = torch.arange(8, dtype=torch.int32, device="cuda").unsqueeze(0)
    qsl = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    sl = torch.tensor([420], dtype=torch.int32, device="cuda")
    topk = (
        torch.randint(0, 60, (T, 32), dtype=torch.int32, device="cuda")
        if use_topk
        else None
    )
    sink = torch.randn((H,), dtype=torch.float32, device="cuda")

    actual = flaggems_vllm.deepseek_v4_sparse_attn_prefill(
        q,
        swa_c,
        swa_bt,
        32,
        qsl,
        sl,
        scale,
        sink,
        None if ratio == 1 else cmp_c,
        None if ratio == 1 else cmp_bt,
        0 if ratio == 1 else 16,
        topk,
        ratio,
        window_size,
    )
    expected = ref_prefill_paged(
        q,
        swa_c,
        swa_bt,
        32,
        qsl,
        sl,
        scale,
        sink,
        None if ratio == 1 else cmp_c,
        None if ratio == 1 else cmp_bt,
        0 if ratio == 1 else 16,
        topk,
        ratio,
        window_size,
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0.025, rtol=0.025)


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
@pytest.mark.parametrize(
    "fmt,q_dtype",
    (("bf16", torch.bfloat16), ("fp8", torch.bfloat16), ("fp8", torch.float16)),
)
def test_hygon_fused_paged_prefill_long_kv_and_active_page_fp8(
    monkeypatch, version, fmt, q_dtype
):
    _skip_in_quick_mode(
        version not in _QUICK_HYGON_VERSIONS or q_dtype == torch.float16
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    torch.manual_seed(505)
    T, H, scale = 320, 16, 512**-0.5
    q = torch.randn((T, H, 512), dtype=q_dtype, device="cuda") * 0.4
    swa_raw = torch.randn((8, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    cmp_raw = torch.randn((8, 32, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    if fmt == "fp8":
        swa_c, swa_deq = make_fp8_584(swa_raw)
        cmp_c, cmp_deq = make_fp8_584(cmp_raw)
    else:
        swa_c, swa_deq = swa_raw, swa_raw
        cmp_c, cmp_deq = cmp_raw, cmp_raw
    swa_bt = (torch.arange(260, dtype=torch.int32, device="cuda") % 8).unsqueeze(0)
    cmp_bt = (torch.arange(6, dtype=torch.int32, device="cuda") % 8).unsqueeze(0)
    qsl = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    sl = torch.tensor([16384], dtype=torch.int32, device="cuda")
    sink = torch.randn((H,), dtype=torch.float32, device="cuda")

    actual = flaggems_vllm.deepseek_v4_sparse_attn_prefill(
        q, swa_c, swa_bt, 64, qsl, sl, scale, sink, cmp_c, cmp_bt, 32, None, 128, 128
    )
    rows = [0, 15, 127, 128, 255, 319]
    expected = ref_prefill_paged(
        q,
        swa_deq.to(q_dtype),
        swa_bt,
        64,
        qsl,
        sl,
        scale,
        sink,
        cmp_deq.to(q_dtype),
        cmp_bt,
        32,
        None,
        128,
        128,
        rows=rows,
    )
    assert actual.dtype == q_dtype
    torch.testing.assert_close(actual[rows].cpu(), expected, atol=0.025, rtol=0.025)


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
def test_hygon_fused_paged_prefill_large_batch_64_ragged(monkeypatch, version):
    _skip_in_quick_mode(version not in _QUICK_HYGON_VERSIONS)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    torch.manual_seed(606)
    B, H, scale = 64, 16, 512**-0.5
    qls = [1 if i % 3 else 4 for i in range(B)]
    cu = [0]
    for ql in qls:
        cu.append(cu[-1] + ql)
    T = cu[-1]
    q = torch.randn((T, H, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    swa_c = torch.randn((6, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    swa_bt = (
        (torch.arange(4, dtype=torch.int32, device="cuda") % 6)
        .unsqueeze(0)
        .repeat(B, 1)
    )
    qsl = torch.tensor(cu, dtype=torch.int32, device="cuda")
    sl = torch.tensor(
        [128 + (i % 64) for i in range(B)], dtype=torch.int32, device="cuda"
    )
    sink = torch.randn((H,), dtype=torch.float32, device="cuda")
    actual = flaggems_vllm.deepseek_v4_sparse_attn_prefill(
        q, swa_c, swa_bt, 64, qsl, sl, scale, sink, compress_ratio=1, window_size=128
    )
    rows = [0, 1, 15, 16, T // 2, T - 1]
    expected = ref_prefill_paged(
        q, swa_c, swa_bt, 64, qsl, sl, scale, sink, ratio=1, window_size=128, rows=rows
    )
    torch.testing.assert_close(actual[rows].cpu(), expected, atol=0.025, rtol=0.025)

    out0 = flaggems_vllm.deepseek_v4_sparse_attn_prefill(
        q[:0],
        swa_c,
        swa_bt,
        64,
        torch.zeros((B + 1,), dtype=torch.int32, device="cuda"),
        sl,
        scale,
        sink,
    )
    assert out0.shape == (0, H, 512)


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
def test_hygon_hip_graph_capture_and_mutation_replay(monkeypatch, version):
    _skip_in_quick_mode(version not in _QUICK_HYGON_VERSIONS)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    torch.manual_seed(707)
    scale = 512**-0.5
    swa = torch.randn((12, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    ext = torch.randn((12, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    q = torch.randn((12, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    s_idx = torch.randint(0, 12 * 64, (12, 1, 128), dtype=torch.int32, device="cuda")
    s_len = torch.full((12,), 64, dtype=torch.int32, device="cuda")
    e_idx = torch.randint(0, 12 * 64, (12, 1, 64), dtype=torch.int32, device="cuda")
    e_len = torch.full((12,), 32, dtype=torch.int32, device="cuda")
    sink = torch.randn((64,), dtype=torch.float32, device="cuda")
    out_g = torch.empty_like(q)

    def run_dec():
        flaggems_vllm.rocm_sparse_attn_decode(
            q,
            ext,
            swa,
            False,
            e_idx,
            e_len,
            s_idx,
            s_len,
            None,
            None,
            None,
            None,
            sink,
            scale,
            512,
            448,
            64,
            out_g,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run_dec()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        run_dec()

    for new_sl, new_el in ((128, 64), (17, 5)):
        s_len.fill_(new_sl)
        e_len.fill_(new_el)
        g.replay()
        out_e = torch.empty_like(q)
        flaggems_vllm.rocm_sparse_attn_decode(
            q,
            ext,
            swa,
            False,
            e_idx,
            e_len,
            s_idx,
            s_len,
            None,
            None,
            None,
            None,
            sink,
            scale,
            512,
            448,
            64,
            out_e,
        )
        assert torch.equal(out_g, out_e)
        ref_o, _ = ref_decode(
            q, swa, ext, s_idx.squeeze(1), s_len, e_idx.squeeze(1), e_len, scale, sink
        )
        torch.testing.assert_close(out_g.cpu(), ref_o, atol=0.025, rtol=0.025)


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
def test_hygon_dynamic_shape_zero_recompilation(monkeypatch):
    """Varying B / T within the same structural regime must not recompile DCU kernels."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")
    op = _hygon_mod()
    dev_idx = int(torch.cuda.current_device())
    scale = 512**-0.5

    # 1. Decode direct path: vary B in (10, 11, 13)
    swa = torch.randn((16, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    sink = torch.randn((64,), dtype=torch.float32, device="cuda")

    def run_dec(B: int):
        q = torch.randn((B, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
        s_idx = torch.randint(0, 16 * 64, (B, 1, 128), dtype=torch.int32, device="cuda")
        s_len = torch.full((B,), 96, dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        flaggems_vllm.rocm_sparse_attn_decode(
            q,
            None,
            swa,
            True,
            None,
            None,
            s_idx,
            s_len,
            None,
            None,
            None,
            None,
            sink,
            scale,
            512,
            448,
            64,
            out,
        )
        return out

    run_dec(10)
    before_dec = _compiled_count(op._decode_direct_v1_kernel, dev_idx)
    for B in (11, 13, 19):
        assert torch.isfinite(run_dec(B)).all()
    after_dec = _compiled_count(op._decode_direct_v1_kernel, dev_idx)
    assert (
        after_dec == before_dec
    ), f"Unexpected DCU decode recompilation: before={before_dec}, after={after_dec}"

    # 2. Fused paged prefill: vary T and B across multi-batch SWA
    def run_pre(q_lens):
        B = len(q_lens)
        cu = [0]
        for ql in q_lens:
            cu.append(cu[-1] + ql)
        T = cu[-1]
        q = torch.randn((T, 16, 512), dtype=torch.bfloat16, device="cuda") * 0.4
        bt = torch.arange(6, dtype=torch.int32, device="cuda").unsqueeze(0).repeat(B, 1)
        qsl = torch.tensor(cu, dtype=torch.int32, device="cuda")
        sl = torch.tensor([ql + 64 for ql in q_lens], dtype=torch.int32, device="cuda")
        return flaggems_vllm.deepseek_v4_sparse_attn_prefill(
            q, swa, bt, 64, qsl, sl, scale, sink[:16], compress_ratio=1, window_size=128
        )

    run_pre((140, 140))
    before_pre = _compiled_count(op._grouped_paged_attn_v1, dev_idx)
    for q_lens in ((141, 145), (100, 110, 120)):
        assert torch.isfinite(run_pre(q_lens)).all()
    after_pre = _compiled_count(op._grouped_paged_attn_v1, dev_idx)
    assert (
        after_pre == before_pre
    ), f"Unexpected DCU prefill recompilation: before={before_pre}, after={after_pre}"


@hygon_only
@pytest.mark.op_timeout(1800)
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("version", HYGON_VERSIONS)
def test_hygon_live_vllm_deepseek_v4_dropin(monkeypatch, version):
    _skip_in_quick_mode(version not in _QUICK_HYGON_VERSIONS)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    vllm_rocm = pytest.importorskip("vllm.models.deepseek_v4.amd.rocm")
    op = _hygon_mod()

    class _DummyWS:
        def get_simultaneous(self, *specs):
            return [
                torch.empty(shape, dtype=dtype, device="cuda") for shape, dtype in specs
            ]

    torch.manual_seed(808)
    orig_ws = vllm_rocm.current_workspace_manager
    vllm_rocm.current_workspace_manager = lambda: _DummyWS()
    swa_bf16 = torch.randn((16, 64, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    swa_fp8, _ = make_fp8_584(swa_bf16)
    cmp_bf16 = torch.randn((64, 2, 512), dtype=torch.bfloat16, device="cuda") * 0.4
    cmp_fp8, _ = make_fp8_584(cmp_bf16)
    dec_params = inspect.signature(
        vllm_rocm.DeepseekV4ROCMAiterMLAAttention._forward_decode
    ).parameters
    dec_has_positions = "positions" in dec_params
    dec_has_adaptive_splits = "adaptive_splits" in dec_params

    def _call_decode(layer, q_dec, cmp_c, swa_meta, attn_meta, swa_only, out_buf):
        args = [q_dec]
        if dec_has_positions:
            args.append(None)
        args.extend(
            [
                None if swa_only else cmp_c,
                swa_meta,
                attn_meta,
                swa_only,
                out_buf,
            ]
        )
        if dec_has_adaptive_splits:
            args.append(False)
        return layer._forward_decode(*args)

    try:
        for swa_c, cmp_c in ((swa_bf16, cmp_bf16), (swa_fp8, cmp_fp8)):
            H = 16
            sink = torch.randn((H,), dtype=torch.float32, device="cuda")
            for ratio, topk in ((1, 0), (128, 2), (4, 32)):
                swa_only = ratio <= 1
                q_dec = (
                    torch.randn((2, H, 512), dtype=torch.bfloat16, device="cuda") * 0.4
                )
                q_pre = (
                    torch.randn((64, H, 512), dtype=torch.bfloat16, device="cuda") * 0.4
                )
                qsl_cpu = torch.tensor([0, 1, 2, 30, 66], dtype=torch.int32)
                pre_sl = torch.tensor([150, 200], dtype=torch.int32, device="cuda")
                swa_bt = torch.tensor(
                    [[0, 1, 2, 3]] * 4, dtype=torch.int32, device="cuda"
                )
                s_idx = torch.randint(
                    0, 16 * 64, (2, 1, 128), dtype=torch.int32, device="cuda"
                )
                s_len = torch.tensor([128, 90], dtype=torch.int32, device="cuda")
                s_rag, s_ip = vllm_rocm.build_ragged_indices_from_dense(
                    s_idx.reshape(2, -1), s_len
                )
                topk_buf = torch.full(
                    (66, max(topk, 1)), -1, dtype=torch.int32, device="cuda"
                )
                if ratio == 4:
                    topk_buf[:2, :16] = torch.arange(
                        16, dtype=torch.int32, device="cuda"
                    )
                    for r in range(64):
                        b = 0 if r < 28 else 1
                        pos = (int(pre_sl[b]) - (28 if b == 0 else 36)) + (
                            r if b == 0 else r - 28
                        )
                        cnt = min((pos + 1) // 4, topk)
                        if cnt > 0:
                            topk_buf[2 + r, :cnt] = torch.arange(
                                cnt, dtype=torch.int32, device="cuda"
                            )

                def _chunk_plan(compress_ratio, prefill_chunk_size):
                    del prefill_chunk_size
                    n_cmp = (
                        0
                        if compress_ratio <= 1
                        else (200 + compress_ratio - 1) // compress_ratio
                    )
                    return [(0, 2, n_cmp, n_cmp + 200)]

                swa_meta = SimpleNamespace(
                    num_decodes=2,
                    num_prefills=2,
                    num_decode_tokens=2,
                    num_prefill_tokens=64,
                    block_size=64,
                    block_table=swa_bt,
                    prefill_seq_lens=pre_sl,
                    prefill_gather_lens=pre_sl,
                    prefill_left_visible=None,
                    prefill_right_visible=None,
                    get_prefill_chunk_plan=_chunk_plan,
                    query_start_loc=qsl_cpu.cuda(),
                    query_start_loc_cpu=qsl_cpu,
                    decode_swa_indices=s_idx,
                    decode_swa_lens=s_len,
                    decode_swa_ragged_indices=s_rag,
                    decode_swa_ragged_indptr=s_ip,
                    token_to_req_indices=torch.arange(
                        2, dtype=torch.int32, device="cuda"
                    ),
                    is_valid_token=torch.ones((2,), dtype=torch.int32, device="cuda"),
                )
                if swa_only:
                    attn_meta = None
                else:
                    c_idx = torch.randint(
                        0, 64 * 2, (2, 1, 2), dtype=torch.int32, device="cuda"
                    )
                    c_len = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
                    c_rag, c_ip = vllm_rocm.build_ragged_indices_from_dense(
                        c_idx.reshape(2, -1), c_len
                    )
                    attn_meta = SimpleNamespace(
                        block_size=2 * ratio,
                        block_table=torch.arange(28, dtype=torch.int32, device="cuda")
                        .unsqueeze(0)
                        .repeat(4, 1),
                        c128a_global_decode_topk_indices=c_idx,
                        c128a_decode_topk_lens=c_len,
                        c128a_decode_topk_ragged_indices=c_rag,
                        c128a_decode_topk_ragged_indptr=c_ip,
                        c128a_prefill_topk_indices=torch.arange(
                            max(topk, 1), dtype=torch.int32, device="cuda"
                        )
                        .unsqueeze(0)
                        .expand(64, max(topk, 1))
                        .contiguous(),
                    )

                layer = object.__new__(vllm_rocm.DeepseekV4ROCMAiterMLAAttention)
                layer.scale, layer.head_dim = 512**-0.5, 512
                layer.nope_head_dim, layer.rope_head_dim = 448, 64
                layer.window_size, layer.compress_ratio = 128, ratio
                layer.max_model_len, layer.max_num_batched_tokens = 256, 128
                layer.PREFILL_CHUNK_SIZE = 4
                layer.attn_sink = sink
                layer.swa_cache_layer = SimpleNamespace(kv_cache=swa_c, prefix="swa")
                layer.topk_indices_buffer = topk_buf
                layer._use_aiter_sparse_mla = False
                layer.kv_cache_dtype = "auto"
                layer._has_kv_transfer = False
                layer.rotary_emb = SimpleNamespace(cos_sin_cache=None)
                layer.max_image_tokens = 0

                op.unpatch_vllm_deepseek_v4(vllm_rocm)
                assert op.patch_vllm_deepseek_v4(
                    vllm_rocm, fuse_prefill=False, fuse_decode=False
                )
                od_c, op_c = torch.empty_like(q_dec), torch.empty_like(q_pre)
                _call_decode(layer, q_dec, cmp_c, swa_meta, attn_meta, swa_only, od_c)
                layer._forward_prefill(
                    q_pre,
                    torch.arange(64, device="cuda"),
                    None if swa_only else cmp_c,
                    swa_c,
                    op_c,
                    attn_meta,
                    swa_meta,
                )

                assert op.unpatch_vllm_deepseek_v4(vllm_rocm)
                assert op.patch_vllm_deepseek_v4(
                    vllm_rocm, fuse_prefill=True, fuse_decode=True
                )
                od_f, op_f = torch.empty_like(q_dec), torch.empty_like(q_pre)
                _call_decode(layer, q_dec, cmp_c, swa_meta, attn_meta, swa_only, od_f)
                layer._forward_prefill(
                    q_pre,
                    torch.arange(64, device="cuda"),
                    None if swa_only else cmp_c,
                    swa_c,
                    op_f,
                    attn_meta,
                    swa_meta,
                )

                torch.testing.assert_close(od_f, od_c, atol=0.025, rtol=0.025)
                torch.testing.assert_close(op_f, op_c, atol=0.025, rtol=0.025)
                assert op.unpatch_vllm_deepseek_v4(vllm_rocm)
    finally:
        op.unpatch_vllm_deepseek_v4(vllm_rocm)
        vllm_rocm.current_workspace_manager = orig_ws


# ---------------------------------------------------------------------------
# Enflame GCU tests (preserved from main)
# ---------------------------------------------------------------------------


def _gcu_legacy_small_case():
    generator = torch.Generator().manual_seed(932)
    return dict(
        q=(torch.randn(1, 64, 512, generator=generator) * 0.2).bfloat16(),
        ori_kv=(torch.randn(2, 128, 1, 512, generator=generator) * 0.2).bfloat16(),
        ori_block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        seqused_kv=torch.tensor([17], dtype=torch.int32),
        sinks=torch.linspace(-1, 1, 64),
        softmax_scale=0.0,
    )


def _gcu_legacy_small_oracle(cpu):
    length = int(cpu["seqused_kv"][0])
    rows = []
    for logical in range(max(0, length - 128), length):
        page = int(cpu["ori_block_table"][0, logical // 128])
        rows.append(cpu["ori_kv"][page, logical % 128, 0].double())
    kv = torch.stack(rows)
    logits = cpu["q"][0].double() @ kv.T * 512**-0.5
    denominator = torch.logaddexp(
        torch.logsumexp(logits, dim=-1), cpu["sinks"].double()
    )
    return (torch.exp(logits - denominator[:, None]) @ kv)[None]


@gcu_only
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@torch.inference_mode()
def test_sparse_attn_sharedkv_gcu_accuracy(case):
    official = official_operator()
    if official is None:
        pytest.skip("requires the Enflame SparseAttnSharedKV reference")
    inputs = make_inputs(case, flaggems_vllm.device)
    expected = output_tensor(official(**inputs))
    actual, lse = flaggems_vllm.sparse_attn_sharedkv(
        **inputs,
        host_q_lens=(case.q_len,),
        host_kv_lens=(case.kv_len,),
    )
    torch.gcu.synchronize()
    torch.testing.assert_close(
        actual.float().cpu(), expected.float().cpu(), atol=ATOL, rtol=RTOL
    )
    assert lse.numel() == 0 and lse.dtype == torch.float32
    assert actual.shape == inputs["q"].shape and actual.dtype == torch.bfloat16


@gcu_only
@pytest.mark.sparse_attn_sharedkv
@torch.inference_mode()
def test_sparse_attn_sharedkv_gcu_rejects_unsupported_layout():
    case = CASES[0]
    inputs = make_inputs(case, flaggems_vllm.device)
    inputs["layout_q"] = "BSND"
    with pytest.raises(NotImplementedError, match="TND"):
        flaggems_vllm.sparse_attn_sharedkv(
            **inputs,
            host_q_lens=(case.q_len,),
            host_kv_lens=(case.kv_len,),
        )


@gcu_only
@pytest.mark.sparse_attn_sharedkv
@torch.inference_mode()
def test_sparse_attn_sharedkv_gcu_rejects_partial_host_lengths():
    case = CASES[0]
    inputs = make_inputs(case, flaggems_vllm.device)
    with pytest.raises(ValueError, match="together"):
        flaggems_vllm.sparse_attn_sharedkv(**inputs, host_q_lens=(case.q_len,))


@gcu_only
@pytest.mark.sparse_attn_sharedkv
def test_sparse_attn_sharedkv_gcu_legacy_small_oracle_graph():
    cpu = _gcu_legacy_small_case()
    target_device = flaggems_vllm.device
    args = {
        key: value.to(target_device) if isinstance(value, torch.Tensor) else value
        for key, value in cpu.items()
    }
    for _ in range(2):
        actual, lse = flaggems_vllm.sparse_attn_sharedkv(**args)
    torch.gcu.synchronize()
    torch.testing.assert_close(
        actual.cpu().double(), _gcu_legacy_small_oracle(cpu), rtol=2e-2, atol=2e-3
    )
    assert lse.numel() == 0
    graph = torch.gcu.GCUGraph()
    graph_context = torch.gcu.graph(graph)
    with graph_context:
        actual, lse = flaggems_vllm.sparse_attn_sharedkv(**args)
    for length in (133, 29):
        cpu["q"] *= 0.8
        cpu["ori_kv"] *= 0.9
        cpu["seqused_kv"][0] = length
        cpu["ori_block_table"][0] = cpu["ori_block_table"][0].flip(0)
        cpu["sinks"] += 0.1
        for key in ("q", "ori_kv", "seqused_kv", "ori_block_table", "sinks"):
            args[key].copy_(cpu[key])
        actual.fill_(float("nan"))
        graph.replay()
        torch.gcu.synchronize()
        torch.testing.assert_close(
            actual.cpu().double(), _gcu_legacy_small_oracle(cpu), rtol=2e-2, atol=2e-3
        )
        assert torch.isfinite(actual).all()


@gcu_only
@pytest.mark.sparse_attn_sharedkv
@pytest.mark.parametrize(
    "invalid, message",
    [
        ("page_negative", "physical page id"),
        ("page_upper", "physical page id"),
        ("query_start", "start at 0"),
        ("query_decreasing", "monotonically"),
        ("query_upper", "within"),
        ("query_end", "must equal"),
        ("kv_negative", "non-negative"),
        ("kv_upper", "exceeds ori_block_table capacity"),
        ("compressed_upper", "compressed KV length"),
    ],
)
def test_sparse_attn_sharedkv_gcu_legacy_invalid_host_metadata(invalid, message):
    cpu = _gcu_legacy_small_case()
    cpu["ori_block_table"] = torch.zeros((1, 65), dtype=torch.int32)
    cpu["seqused_kv"] = torch.tensor([8193], dtype=torch.int32)
    cpu["metadata"] = torch.zeros(1024, dtype=torch.int32)
    if invalid.startswith("page_"):
        cpu["ori_block_table"][0, -1] = -1 if invalid == "page_negative" else 2
    elif invalid.startswith("query_"):
        values = {
            "query_start": [1, 1],
            "query_decreasing": [0, -1],
            "query_upper": [0, 2],
            "query_end": [0, 0],
        }
        cpu["cu_seqlens_q"] = torch.tensor(values[invalid], dtype=torch.int32)
    elif invalid == "kv_negative":
        cpu["seqused_kv"][0] = -1
    elif invalid == "kv_upper":
        cpu["seqused_kv"][0] = 65 * 128 + 1
    else:
        cpu["cmp_ratio"] = 4
        cpu["cmp_kv"] = torch.zeros((1, 128, 1, 512), dtype=torch.bfloat16)
        cpu["cmp_block_table"] = torch.zeros((1, 1), dtype=torch.int32)
    target_device = flaggems_vllm.device
    args = {
        key: value.to(target_device) if isinstance(value, torch.Tensor) else value
        for key, value in cpu.items()
    }
    before = args["ori_kv"].clone()
    with pytest.raises(ValueError, match=message):
        flaggems_vllm.sparse_attn_sharedkv(
            **args, host_q_lens=(1,), host_kv_lens=(8193,)
        )
    torch.testing.assert_close(args["ori_kv"], before, rtol=0, atol=0)
