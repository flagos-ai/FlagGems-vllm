# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Precision tests for the MetaX ``flaggems_vllm.fused_norm_rope``.

The reference math is the same torch decomposition the vLLM DeepSeek-V3.2
fused-kernel tests use (RMSNorm / LayerNorm / interleaved RoPE / UE8M0 FP8
quant / cache insert), so these cases check the C550 kernel against the exact
operator contract rather than against another vendor kernel.

The module is gated on the MetaX vendor so the portable and Hopper suites stay
unaffected; the actual reference helpers live in ``tests/test_fused_norm_rope``
to keep one source of truth for the expected numerics.
"""

import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE
from .test_fused_norm_rope import (
    MODEL_CONFIGS,
    MODEL_IDS,
    EPS,
    _build_case,
    _call_case,
    _verify_main_case,
    assert_bf16,
    rms_norm,
    rope,
)

pytestmark = [
    pytest.mark.fused_norm_rope,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
        reason="fused_norm_rope MetaX precision tests require a MetaX device",
    ),
]

NUM_TOKENS = [1, 4] if QUICK_MODE else [1, 4, 17, 512]


def test_metax_implementation_selected():
    """The vendor override must shadow the portable kernel on this backend."""
    assert "._metax." in flaggems_vllm.fused_norm_rope.__module__, (
        "flaggems_vllm.fused_norm_rope is not the MetaX implementation: "
        f"{flaggems_vllm.fused_norm_rope.__module__}"
    )


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("mla_dtype", ["bfloat16", "fp8"])
@pytest.mark.parametrize("index_interleave", [True, False])
def test_accuracy_fused_norm_rope_metax(
    cfg, num_tokens, mla_dtype, index_interleave
):
    """Q/KV/indexer norms + RoPE + both cache-insert paths on C550."""
    case = _build_case(
        cfg,
        num_tokens,
        mla_dtype=mla_dtype,
        index_interleave=index_interleave,
        seed=17,
    )
    _verify_main_case(
        case,
        cfg,
        num_tokens,
        mla_dtype,
        index_interleave,
        flaggems_vllm.fused_norm_rope,
    )


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_accuracy_fused_norm_rope_metax_no_indexer(cfg, num_tokens):
    """Shared (no-indexer) layer: q + kv/MLA only; top-k buffer untouched."""
    case = _build_case(cfg, num_tokens, has_indexer=False, seed=19)
    q_out = _call_case(case)

    assert_bf16(q_out, rms_norm(case["q_c"], case["qw"]), "q_c rmsnorm")
    cache = case["mla_cache"][0, :num_tokens]
    assert_bf16(cache[:, : cfg.kv_lora], rms_norm(case["kv_c"], case["kvw"]), "MLA kv")
    assert_bf16(
        cache[:, cfg.kv_lora :],
        rope(case["k_pe"].float(), case["pos"], case["mla_cos_sin"], True),
        "MLA k_pe",
    )
    assert (case["topk"] == 7).all(), "topk buffer should be untouched"


@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("has_indexer", [False, True])
def test_accuracy_fused_norm_rope_metax_materializes_outputs(cfg, has_indexer):
    """PCP: local normalized/rotated rows are materialized without cache writes."""
    num_tokens = 17
    case = _build_case(
        cfg,
        num_tokens,
        has_indexer=has_indexer,
        slot_is_negative=True,
        with_outputs=True,
        seed=23,
    )
    case["outputs"]["index_k_out"] = None
    q_out = _call_case(case)
    out = case["outputs"]

    assert q_out.data_ptr() == out["q_c_out"].data_ptr()
    assert_bf16(q_out, rms_norm(case["q_c"], case["qw"]), "PCP q norm")
    assert_bf16(out["kv_c_out"], rms_norm(case["kv_c"], case["kvw"]), "PCP kv norm")
    assert_bf16(
        out["k_pe_out"],
        rope(case["k_pe"].float(), case["pos"], case["mla_cos_sin"], True),
        "PCP k_pe RoPE",
    )
    assert not case["mla_cache"].any(), "non-owner rank wrote the MLA KV cache"
    if case["idx_cache"] is not None:
        assert not case["idx_cache"].any(), "non-owner rank wrote the indexer K cache"
    if has_indexer:
        assert (case["topk"] == -1).all(), "topk buffer not cleared on non-owner rank"
    else:
        assert (case["topk"] == 7).all(), "topk buffer should be untouched"


def test_accuracy_fused_norm_rope_metax_empty():
    """Zero tokens returns an empty normalized-Q buffer."""
    cfg = MODEL_CONFIGS[1]
    case = _build_case(cfg, 0)
    q_out = _call_case(case)
    assert q_out.shape == (0, cfg.q_lora)
