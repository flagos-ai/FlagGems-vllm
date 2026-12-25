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

"""Accuracy and contract tests for Ascend BSND FlashAttention.

Tests all three Ascend BSND implementations (`pure_tle`, `cann_fp32`,
`cann_fp16_bm256`) and auto-routed `flaggems_vllm.flash_attention_forward`
through the top-level `flaggems_vllm` API.
"""

from __future__ import annotations

import math
from typing import Optional

import pytest
import torch

import flaggems_vllm
from tests import conftest as cfg

_IS_ASCEND = flaggems_vllm.vendor_name == "ascend" and hasattr(torch, "npu")
_HAS_BSND = hasattr(flaggems_vllm, "flash_attention_bsnd")

pytestmark = [
    pytest.mark.flash_attention_bsnd,
    pytest.mark.skipif(not _IS_ASCEND, reason="requires an Ascend NPU"),
    pytest.mark.skipif(
        not _HAS_BSND,
        reason="flaggems_vllm.flash_attention_bsnd requires Triton TLE Ascend PIPE",
    ),
]

ALL_IMPLS = ("pure_tle", "cann_fp32", "cann_fp16_bm256")


def _reference_attention_bsnd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    learnable_sink: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    causal: bool = False,
    q_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked FP32 reference returning (out [B,Sq,Hq,D], lse [B,Hq,Sq])."""
    b, sq, hq, d = q.shape
    _, skv, hkv, _ = k.shape
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    gqa = hq // hkv
    diag_shift = skv - sq

    q_f = q.permute(0, 2, 1, 3).float()  # [B, Hq, Sq, D]
    k_f = k.permute(0, 2, 1, 3).float()  # [B, Hkv, Skv, D]
    v_f = v.permute(0, 2, 1, 3).float()  # [B, Hkv, Skv, D]
    if gqa > 1:
        k_f = k_f.repeat_interleave(gqa, dim=1)
        v_f = v_f.repeat_interleave(gqa, dim=1)
    k_t = k_f.transpose(-2, -1)  # [B, Hq, D, Skv]

    sink_f = (
        learnable_sink.float().view(1, hq, 1, 1) if learnable_sink is not None else None
    )
    out = torch.empty((b, hq, sq, d), device=q.device, dtype=torch.float32)
    lse = torch.empty((b, hq, sq), device=q.device, dtype=torch.float32)

    kv_pos = torch.arange(skv, device=q.device).view(1, 1, 1, skv)

    for qs in range(0, sq, q_chunk):
        qe = min(qs + q_chunk, sq)
        scores = torch.matmul(q_f[:, :, qs:qe, :], k_t) * scale
        if causal:
            q_pos = torch.arange(qs, qe, device=q.device).view(1, 1, qe - qs, 1)
            mask = kv_pos > (q_pos + diag_shift)
            scores = scores.masked_fill(mask, float("-inf"))

        if sink_f is not None:
            sink_col = sink_f.expand(b, hq, qe - qs, 1)
            scores_aug = torch.cat([scores, sink_col], dim=-1)
            row_lse = torch.logsumexp(scores_aug, dim=-1)
            probs = torch.softmax(scores_aug, dim=-1)[..., :-1]
        else:
            row_lse = torch.logsumexp(scores, dim=-1)
            all_masked = torch.isneginf(row_lse)
            safe_scores = scores.masked_fill(all_masked.unsqueeze(-1), 0.0)
            probs = torch.softmax(safe_scores, dim=-1)
            probs = probs.masked_fill(all_masked.unsqueeze(-1), 0.0)

        out[:, :, qs:qe, :] = torch.matmul(probs, v_f)
        lse[:, :, qs:qe] = row_lse

    return out.permute(0, 2, 1, 3).contiguous(), lse


def _make_inputs(
    b: int,
    sq: int,
    skv: int,
    hq: int,
    hkv: int,
    d: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    sink_mode: str = "normal",
    seed: int = 42,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((b, sq, hq, d), generator=gen, dtype=torch.float32).to(
        device=flaggems_vllm.device, dtype=dtype
    )
    k = torch.randn((b, skv, hkv, d), generator=gen, dtype=torch.float32).to(
        device=flaggems_vllm.device, dtype=dtype
    )
    v = torch.randn((b, skv, hkv, d), generator=gen, dtype=torch.float32).to(
        device=flaggems_vllm.device, dtype=dtype
    )
    if sink_mode == "none":
        sink = None
    elif sink_mode == "normal":
        sink = torch.randn((hq,), generator=gen, dtype=torch.float32).to(
            device=flaggems_vllm.device, dtype=torch.float32
        )
    elif sink_mode == "extreme":
        vals = torch.linspace(-10.0, 10.0, hq, dtype=torch.float32)
        sink = vals.to(device=flaggems_vllm.device)
    else:
        raise ValueError(f"Unknown sink_mode={sink_mode!r}")
    return q, k, v, sink


def _assert_out_close(actual: torch.Tensor, ref_fp32: torch.Tensor, impl: str):
    assert not torch.isnan(actual).any(), f"{impl}: NaN in output"
    assert not torch.isinf(actual).any(), f"{impl}: Inf in output"
    act_f = actual.float()
    diff = (act_f - ref_fp32).abs()
    max_abs = diff.max().item()
    ref_norm = ref_fp32.norm().item()
    if ref_norm > 1e-6:
        cos = torch.nn.functional.cosine_similarity(
            act_f.reshape(-1), ref_fp32.reshape(-1), dim=0
        ).item()
        assert cos > 0.9999, f"{impl}: cosine={cos:.6f} (max_abs={max_abs:.5f})"
    tol = 0.025 if impl == "cann_fp16_bm256" else 0.015
    assert max_abs <= tol, f"{impl}: max_abs={max_abs:.5f} > {tol}"


def _assert_lse_close(actual_lse: torch.Tensor, ref_lse: torch.Tensor, impl: str):
    assert actual_lse.dtype == torch.float32
    assert actual_lse.shape == ref_lse.shape
    assert not torch.isnan(actual_lse).any(), f"{impl}: NaN in lse"
    ref_neginf = torch.isneginf(ref_lse)
    act_neginf = torch.isneginf(actual_lse)
    assert torch.equal(
        act_neginf, ref_neginf
    ), f"{impl}: -inf mismatch in lse on empty causal rows"
    finite = ~ref_neginf
    if finite.any():
        max_err = (actual_lse[finite] - ref_lse[finite]).abs().max().item()
        tol = 0.02 if impl == "cann_fp16_bm256" else 0.005
        assert max_err <= tol, f"{impl}: lse max_err={max_err:.6f} > {tol}"


def _call_or_skip_unavailable(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as exc:
        if "backend unavailable" in str(exc):
            pytest.skip(str(exc))
        raise


@pytest.mark.parametrize("impl", ALL_IMPLS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sink_mode", ["none", "normal", "extreme"])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128, 3, 3),
        (1, 127, 129, 3, 3),
        (1, 317, 513, 3, 3),
        (2, 512, 512, 3, 3),
        (1, 512, 512, 8, 2),
        (1, 257, 1025, 3, 3),
        (1, 640, 256, 3, 3),
    ],
)
@pytest.mark.flash_attention_bsnd
@torch.inference_mode()
def test_flash_attention_bsnd_bf16_accuracy(impl, causal, sink_mode, shape):
    b, sq, skv, hq, hkv = shape
    q, k, v, sink = _make_inputs(
        b, sq, skv, hq, hkv, dtype=torch.bfloat16, sink_mode=sink_mode
    )
    out, lse = _call_or_skip_unavailable(
        flaggems_vllm.flash_attention_bsnd,
        q,
        k,
        v,
        learnable_sink=sink,
        causal=causal,
        impl=impl,
        return_lse=True,
    )
    ref_out, ref_lse = _reference_attention_bsnd(
        q, k, v, learnable_sink=sink, causal=causal
    )
    assert out.shape == q.shape and out.dtype == q.dtype
    _assert_out_close(out, ref_out, impl)
    _assert_lse_close(lse, ref_lse, impl)


@pytest.mark.parametrize("impl", ("auto", "pure_tle"))
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sink_mode", ["none", "normal"])
@pytest.mark.flash_attention_bsnd
@torch.inference_mode()
def test_flash_attention_bsnd_fp16(impl, causal, sink_mode):
    q, k, v, sink = _make_inputs(
        1, 317, 513, 4, 2, dtype=torch.float16, sink_mode=sink_mode
    )
    out, lse = flaggems_vllm.flash_attention_bsnd(
        q,
        k,
        v,
        learnable_sink=sink,
        causal=causal,
        impl=impl,
        return_lse=True,
    )
    ref_out, ref_lse = _reference_attention_bsnd(
        q, k, v, learnable_sink=sink, causal=causal
    )
    assert out.shape == q.shape and out.dtype == torch.float16
    _assert_out_close(out, ref_out, impl)
    _assert_lse_close(lse, ref_lse, impl)


@pytest.mark.parametrize("impl", ALL_IMPLS)
@pytest.mark.flash_attention_bsnd
@torch.inference_mode()
def test_flash_attention_bsnd_noncontiguous_view(impl):
    q_full, k_full, v_full, sink = _make_inputs(
        1, 600, 600, 4, 4, dtype=torch.bfloat16, sink_mode="normal"
    )
    # Create a genuinely strided BSND view with stride(-1) == 1.
    q = q_full[:, ::2, :, :]
    k = k_full[:, ::2, :, :]
    v = v_full[:, ::2, :, :]
    assert not q.is_contiguous() and q.stride(-1) == 1

    out = _call_or_skip_unavailable(
        flaggems_vllm.flash_attention_bsnd,
        q,
        k,
        v,
        learnable_sink=sink,
        causal=True,
        impl=impl,
    )
    ref_out, _ = _reference_attention_bsnd(q, k, v, learnable_sink=sink, causal=True)
    _assert_out_close(out, ref_out, impl)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.flash_attention_bsnd
@torch.inference_mode()
def test_flash_attention_forward_routing_and_lse(causal, dtype):
    b, sq, skv, hq, hkv = 2, 317, 513, 4, 2
    q, k, v, _ = _make_inputs(b, sq, skv, hq, hkv, dtype=dtype, sink_mode="none")
    scale = 1.0 / math.sqrt(128)
    out, lse, seed, offset, debug_mask = flaggems_vllm.flash_attention_forward(
        q,
        k,
        v,
        None,
        None,
        sq,
        skv,
        0.0,
        causal,
        False,
        scale=scale,
    )
    assert seed is None and offset is None and debug_mask is None
    ref_out, ref_lse = _reference_attention_bsnd(q, k, v, scale=scale, causal=causal)
    _assert_out_close(out, ref_out, "cann_fp16_bm256")
    _assert_lse_close(lse, ref_lse, "cann_fp16_bm256")


@pytest.mark.parametrize("impl", ALL_IMPLS)
@pytest.mark.flash_attention_bsnd
@torch.inference_mode()
def test_flash_attention_bsnd_env_override(monkeypatch, impl):
    monkeypatch.setenv("FLAGGEMS_ASCEND_FA_BSND_IMPL", impl)
    q, k, v, sink = _make_inputs(
        1, 256, 512, 3, 3, dtype=torch.bfloat16, sink_mode="normal"
    )
    out = _call_or_skip_unavailable(
        flaggems_vllm.flash_attention_bsnd,
        q,
        k,
        v,
        learnable_sink=sink,
        causal=False,
        impl="auto",
    )
    ref_out, _ = _reference_attention_bsnd(q, k, v, learnable_sink=sink, causal=False)
    _assert_out_close(out, ref_out, impl)


@pytest.mark.parametrize("impl", ALL_IMPLS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.flash_attention_bsnd
@torch.inference_mode()
def test_flash_attention_bsnd_long_seq(impl, causal):
    sq = 2048 if cfg.QUICK_MODE else 4096
    q, k, v, sink = _make_inputs(
        1, sq, sq, 3, 3, dtype=torch.bfloat16, sink_mode="normal"
    )
    out, lse = _call_or_skip_unavailable(
        flaggems_vllm.flash_attention_bsnd,
        q,
        k,
        v,
        learnable_sink=sink,
        causal=causal,
        impl=impl,
        return_lse=True,
    )
    ref_out, ref_lse = _reference_attention_bsnd(
        q, k, v, learnable_sink=sink, causal=causal, q_chunk=256
    )
    _assert_out_close(out, ref_out, impl)
    _assert_lse_close(lse, ref_lse, impl)


@pytest.mark.flash_attention_bsnd
@torch.inference_mode()
def test_flash_attention_bsnd_validation_errors():
    q, k, v, sink = _make_inputs(
        1, 128, 128, 3, 3, dtype=torch.bfloat16, sink_mode="normal"
    )
    with pytest.raises(ValueError):
        flaggems_vllm.flash_attention_bsnd(q, k, v, impl="unknown_impl")

    q64 = torch.randn((1, 128, 3, 64), device=q.device, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.flash_attention_bsnd(q64, q64, q64)

    q16, k16, v16, _ = _make_inputs(
        1, 128, 128, 3, 3, dtype=torch.float16, sink_mode="none"
    )
    for cann_impl in ("cann_fp32", "cann_fp16_bm256"):
        with pytest.raises(NotImplementedError):
            flaggems_vllm.flash_attention_bsnd(q16, k16, v16, impl=cann_impl)

    bad_sink = torch.zeros((2,), device=q.device, dtype=torch.float32)
    with pytest.raises(ValueError):
        flaggems_vllm.flash_attention_bsnd(q, k, v, learnable_sink=bad_sink)
