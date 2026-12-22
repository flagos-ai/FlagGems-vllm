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

"""Compare packed KV decode against independent FP32 paged attention."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

import flaggems_vllm

from .accuracy_utils import gems_assert_close

SEED = 43
Q_HEADS = 64
KV_HEADS = 1
HEAD_DIM = 512
NOPE_BYTES = 448
# e4m3's largest finite magnitude, the divisor the ue8m0 scale rule uses.
# Numerically equal to NOPE_BYTES, which is a byte count: keep them apart.
FP8_MAX = 448.0
SCALE_GROUPS = 7
PAGE_SIZE = 128
TOKEN_RECORD = 576
PAGE_STRIDE = (
    (PAGE_SIZE * (TOKEN_RECORD + 8) + TOKEN_RECORD - 1) // TOKEN_RECORD * TOKEN_RECORD
)
SOFTMAX_SCALE = HEAD_DIM**-0.5
WINDOW = 128
ATOL = RTOL = 2e-2


@dataclasses.dataclass(frozen=True)
class Fp8DecodeCase:
    name: str
    mode: str
    batch: int
    kv_len: int
    cmp_ratio: int = 1
    topk: int = 512

    @property
    def has_cmp(self) -> bool:
        return self.cmp_ratio > 1

    @property
    def has_sparse(self) -> bool:
        return self.mode == "SCFA"


CASES = (
    Fp8DecodeCase("swa_b001", "SWA", 1, 8193),
    Fp8DecodeCase("swa_b008", "SWA", 8, 8193),
    Fp8DecodeCase("swa_b032", "SWA", 32, 8193),
    Fp8DecodeCase("scfa_b002", "SCFA", 2, 8193, 4),
    Fp8DecodeCase("scfa_b008", "SCFA", 8, 8193, 4),
    Fp8DecodeCase("scfa_b032", "SCFA", 32, 8193, 4),
    Fp8DecodeCase("cfa_b008", "CFA", 8, 8193, 128),
    Fp8DecodeCase("cfa_b032", "CFA", 32, 8193, 128),
    # A prefix wider than the index list CFA does not use: 70000 / 128 = 546
    # columns, so a path that sized itself by the index list would drop the tail.
    Fp8DecodeCase("cfa_long_prefix", "CFA", 2, 70000, 128),
    Fp8DecodeCase("short_window", "SWA", 4, 70),
    Fp8DecodeCase("mixed_lengths", "SCFA", 5, 4096, 4),
)


def pack_fp8(values: torch.Tensor) -> torch.Tensor:
    """[pages, PAGE_SIZE, HEAD_DIM] BF16 -> the packed FP8 pages, on the host.

    The NoPE half is quantised per 64-value group with a power-of-two (ue8m0)
    scale; the RoPE half is already BF16 and is copied. The scales go in the
    page's trailing block, eight bytes per token.
    """
    pages = values.shape[0]
    groups = (
        values[:, :, :NOPE_BYTES].float().reshape(pages, PAGE_SIZE, SCALE_GROUPS, 64)
    )
    peak = torch.clamp_min(groups.abs().amax(-1) / FP8_MAX, 1e-4)
    scales = torch.exp2(peak.log2().ceil())
    quantized = (groups / scales[..., None]).reshape(pages, PAGE_SIZE, NOPE_BYTES)
    raw = torch.zeros((pages, PAGE_STRIDE), dtype=torch.uint8)
    body = raw[:, : PAGE_SIZE * TOKEN_RECORD].view(pages, PAGE_SIZE, TOKEN_RECORD)
    body[:, :, :NOPE_BYTES] = quantized.to(torch.float8_e4m3fn).view(torch.uint8)
    body[:, :, NOPE_BYTES:] = values[:, :, NOPE_BYTES:].contiguous().view(torch.uint8)
    scale_block = raw[:, PAGE_SIZE * TOKEN_RECORD : PAGE_SIZE * (TOKEN_RECORD + 8)]
    scale_block.view(pages, PAGE_SIZE, 8)[:, :, :SCALE_GROUPS] = (
        scales.log2() + 127
    ).to(torch.uint8)
    return raw


def unpack_fp8(raw: torch.Tensor) -> torch.Tensor:
    """Decode E4M3FN bytes and apply each UE8M0 scale directly in FP32."""
    pages = raw.shape[0]
    body = raw[:, : PAGE_SIZE * TOKEN_RECORD].reshape(pages, PAGE_SIZE, TOKEN_RECORD)
    scale_block = raw[:, PAGE_SIZE * TOKEN_RECORD : PAGE_SIZE * (TOKEN_RECORD + 8)]
    exponent = scale_block.reshape(pages, PAGE_SIZE, 8)[:, :, :SCALE_GROUPS]
    scale = torch.exp2(exponent.float() - 127).masked_fill(exponent == 255, torch.nan)
    groups = (
        body[:, :, :NOPE_BYTES]
        .view(torch.float8_e4m3fn)
        .float()
        .reshape(pages, PAGE_SIZE, SCALE_GROUPS, 64)
    )
    nope = (groups * scale[..., None]).reshape(pages, PAGE_SIZE, NOPE_BYTES)
    rope = body[:, :, NOPE_BYTES:].contiguous().view(torch.bfloat16)
    return torch.cat((nope, rope.float()), -1)


def _paged_values(token_count: int, generator: torch.Generator) -> torch.Tensor:
    page_count = max(1, math.ceil(token_count / PAGE_SIZE))
    values = torch.randn(
        (page_count, PAGE_SIZE, HEAD_DIM), generator=generator, dtype=torch.float32
    )
    return (values / 10).clamp_(-1, 1).to(torch.bfloat16)


def make_inputs(case: Fp8DecodeCase, device: str = "npu") -> dict[str, object]:
    """Build one set of packed inputs and decode its pages on the host."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    lengths = [case.kv_len - 37 * index for index in range(case.batch)]
    lengths = [max(1, length) for length in lengths]

    q = torch.randn(
        (case.batch, Q_HEADS, HEAD_DIM), generator=generator, dtype=torch.float32
    )
    q = q.clamp_(-1, 1).to(torch.bfloat16).to(device)

    win_values = _paged_values(PAGE_SIZE * 2 * case.batch, generator)
    win_table = torch.zeros(
        (case.batch, max(1, math.ceil(max(lengths) / PAGE_SIZE))), dtype=torch.int32
    )
    for request, length in enumerate(lengths):
        first = max(0, length - WINDOW) // PAGE_SIZE
        last = (length - 1) // PAGE_SIZE
        win_table[request, first] = 2 * request
        win_table[request, last] = 2 * request + 1

    cmp_kv = cmp_table = cmp_indices = None
    cmp_values = None
    if case.has_cmp:
        cmp_lengths = [length // case.cmp_ratio for length in lengths]
        cmp_tokens = PAGE_SIZE * 2 * case.batch + max(cmp_lengths)
        cmp_values = _paged_values(cmp_tokens, generator)
        columns = max(1, math.ceil(max(cmp_lengths) / PAGE_SIZE))
        cmp_table = torch.zeros((case.batch, columns), dtype=torch.int32)
        indices = torch.full((case.batch, KV_HEADS, case.topk), -1, dtype=torch.int32)
        for request, length in enumerate(cmp_lengths):
            needed = max(1, math.ceil(length / PAGE_SIZE))
            cmp_table[request, :needed] = torch.randperm(
                cmp_values.shape[0], generator=generator, dtype=torch.int32
            )[:needed]
            count = min(case.topk, length)
            if count and case.has_sparse:
                picked = torch.randperm(length, generator=generator, dtype=torch.int32)
                indices[request, 0, :count] = picked[:count].sort().values
        if case.has_sparse:
            cmp_indices = indices.to(device)
        cmp_kv = pack_fp8(cmp_values)

    sinks = torch.randn((Q_HEADS,), generator=generator, dtype=torch.float32)
    win_kv = pack_fp8(win_values)
    inputs = {
        "q": q,
        "ori_kv": win_kv.to(device),
        "ori_block_table": win_table.to(device),
        "cmp_kv": cmp_kv.to(device) if cmp_kv is not None else None,
        "cmp_block_table": None if cmp_table is None else cmp_table.to(device),
        "cmp_sparse_indices": cmp_indices,
        "cu_seqlens_q": torch.arange(case.batch + 1, dtype=torch.int32, device=device),
        "seqused_kv": torch.tensor(lengths, dtype=torch.int32, device=device),
        "sinks": sinks.to(device),
        "softmax_scale": SOFTMAX_SCALE,
        "cmp_ratio": case.cmp_ratio,
        "ori_mask_mode": 4,
        "cmp_mask_mode": 3,
        "ori_win_left": WINDOW - 1,
        "ori_win_right": 0,
        "layout_q": "TND",
        "layout_kv": "PA_ND",
    }
    decoded = {"ori_kv": unpack_fp8(win_kv)}
    if cmp_kv is not None:
        decoded["cmp_kv"] = unpack_fp8(cmp_kv)
    return inputs, decoded


def reference_attention(inputs, decoded):
    """One query per request. The sink contributes to the denominator only."""
    q = inputs["q"].float().cpu()
    sinks = inputs["sinks"].cpu()[:, None]
    ratio = inputs["cmp_ratio"]
    outputs = []
    for row, length in enumerate(inputs["seqused_kv"].tolist()):
        positions = torch.arange(max(0, length - WINDOW), length)
        pages = inputs["ori_block_table"][row].cpu()[positions // PAGE_SIZE]
        kv = decoded["ori_kv"][pages, positions % PAGE_SIZE]
        if ratio > 1:
            indices = inputs["cmp_sparse_indices"]
            if indices is None:
                positions = torch.arange(length // ratio)
            else:
                positions = indices[row, 0].long().cpu()
                positions = positions[(positions >= 0) & (positions < length // ratio)]
            pages = inputs["cmp_block_table"][row].cpu()[positions // PAGE_SIZE]
            compressed = decoded["cmp_kv"][pages, positions % PAGE_SIZE]
            kv = torch.cat((kv, compressed))
        scores = (q[row] @ kv.T) * inputs["softmax_scale"]
        if kv.shape[0] == 0:
            outputs.append(torch.zeros((Q_HEADS, HEAD_DIM), dtype=torch.float32))
            continue
        posinf_sink = torch.isposinf(sinks) & (sinks > 0)
        safe_sinks = sinks.masked_fill(posinf_sink, -torch.inf)
        weights = torch.cat((scores, safe_sinks), dim=-1).softmax(dim=-1)[:, :-1]
        weights = weights.masked_fill(posinf_sink, 0.0)
        outputs.append(weights @ kv)
    return torch.stack(outputs)


def _is_ascend_npu() -> bool:
    if flaggems_vllm.vendor_name != "ascend":
        return False
    try:
        return bool(torch.npu.is_available())
    except AttributeError:
        return False


_IS_ASCEND = _is_ascend_npu()
npu_only = pytest.mark.skipif(not _IS_ASCEND, reason="requires an Ascend NPU")


def _module():
    return __import__(
        "flaggems_vllm.runtime.backend._ascend.ops.sparse_attn_sharedkv_fp8",
        fromlist=["sparse_attn_sharedkv_fp8"],
    )


@npu_only
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_accuracy(case):
    inputs, decoded = make_inputs(case, flaggems_vllm.device)
    expected = reference_attention(inputs, decoded)
    actual, lse = flaggems_vllm.sparse_attn_sharedkv(**inputs)
    torch.npu.synchronize()
    gems_assert_close(
        actual.float().cpu(),
        expected.float().cpu(),
        torch.float32,
        atol=ATOL,
        rtol=RTOL,
    )
    assert lse.numel() == 0 and lse.dtype == torch.float32
    assert actual.shape == inputs["q"].shape and actual.dtype == torch.bfloat16


@npu_only
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_window_bank_reuse():
    # Three waves with one shorter queue. Reuse both KV and probability banks.
    case = Fp8DecodeCase("window_bank_reuse", "SWA", 41, 2048)
    inputs, decoded = make_inputs(case, flaggems_vllm.device)
    schedule = _module().plan(case.batch, inputs["seqused_kv"], 1, WINDOW)
    generator = torch.Generator().manual_seed(SEED + 1)
    for _ in range(3):
        query = torch.randn(inputs["q"].shape, generator=generator).clamp_(-1, 1)
        inputs["q"].copy_(query.bfloat16())
        expected = reference_attention(inputs, decoded)
        actual, _ = flaggems_vllm.sparse_attn_sharedkv(**inputs, schedule=schedule)
        gems_assert_close(
            actual.float().cpu(), expected, torch.float32, atol=ATOL, rtol=RTOL
        )


@npu_only
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_is_selected_by_the_cache():
    """A packed FP8 cache reaches the FP8 path through the public entry."""
    module = _module()
    inputs, _ = make_inputs(CASES[0], flaggems_vllm.device)
    assert module.is_packed_fp8_cache(inputs["ori_kv"])
    assert not module.is_packed_fp8_cache(
        torch.empty((2, 128, 1, 512), dtype=torch.bfloat16, device=flaggems_vllm.device)
    )


@pytest.mark.sparse_attn_sharedkv_fp8
def test_pack_and_unpack_are_exact():
    """e4m3 times a power-of-two scale survives the round trip in BF16."""
    generator = torch.Generator(device="cpu").manual_seed(7)
    values = torch.randn((3, 128, 512), generator=generator)
    values = (values / 10).clamp_(-1, 1).to(torch.bfloat16)
    packed = pack_fp8(values)
    assert packed.shape == (3, PAGE_STRIDE) and packed.dtype == torch.uint8
    decoded = unpack_fp8(packed)
    # The RoPE half is copied, so it must come back bit for bit.
    assert torch.equal(decoded[:, :, 448:], values[:, :, 448:])
    assert torch.equal(decoded, unpack_fp8(pack_fp8(decoded.bfloat16())))


@npu_only
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_rejects_cpu():
    module = _module()
    with pytest.raises(NotImplementedError, match="Ascend NPU"):
        module.sparse_attn_sharedkv_fp8(
            torch.empty((1, 64, 512), dtype=torch.bfloat16),
            ori_kv=torch.empty((1, PAGE_STRIDE), dtype=torch.uint8),
            ori_block_table=torch.zeros((1, 1), dtype=torch.int32),
            cu_seqlens_q=torch.zeros((2,), dtype=torch.int32),
            seqused_kv=torch.ones((1,), dtype=torch.int32),
            sinks=torch.zeros((64,), dtype=torch.float32),
        )


@npu_only
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_rejects_lse_request():
    inputs, _ = make_inputs(CASES[0], flaggems_vllm.device)
    with pytest.raises(NotImplementedError, match="LSE"):
        flaggems_vllm.sparse_attn_sharedkv(**inputs, return_softmax_lse=True)


@npu_only
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_schedule_must_match_decode_step():
    case = Fp8DecodeCase("cfa", "CFA", 2, 1024, 128)
    inputs, _ = make_inputs(case, flaggems_vllm.device)
    lengths = inputs["seqused_kv"]
    window_only = _module().plan(case.batch, lengths, 1, WINDOW)
    with pytest.raises(ValueError, match="decode schedule"):
        flaggems_vllm.sparse_attn_sharedkv(**inputs, schedule=window_only)

    schedule = _module().plan(
        case.batch,
        lengths,
        case.cmp_ratio,
        WINDOW,
        cmp_block_table=inputs["cmp_block_table"],
    )
    wider = dict(inputs, cmp_block_table=inputs["cmp_block_table"].repeat(1, 2))
    with pytest.raises(ValueError, match="capacity changed"):
        flaggems_vllm.sparse_attn_sharedkv(**wider, schedule=schedule)
    wider_plan = _module().plan(
        case.batch,
        lengths,
        case.cmp_ratio,
        WINDOW,
        cmp_block_table=wider["cmp_block_table"],
    )
    with pytest.raises(ValueError, match="capacity changed"):
        flaggems_vllm.sparse_attn_sharedkv(
            **wider, schedule=wider_plan, max_model_len=1024
        )
    next_step = dict(inputs, seqused_kv=lengths - 1)
    with pytest.raises(ValueError, match="decode schedule"):
        flaggems_vllm.sparse_attn_sharedkv(**next_step, schedule=schedule)
    lengths.sub_(1)
    with pytest.raises(ValueError, match="decode schedule"):
        flaggems_vllm.sparse_attn_sharedkv(**inputs, schedule=schedule)


@npu_only
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_schedule_rejects_changed_topk():
    case = Fp8DecodeCase("scfa", "SCFA", 2, 2048, 4)
    inputs, _ = make_inputs(case, flaggems_vllm.device)
    indices = inputs["cmp_sparse_indices"]
    schedule = _module().plan(
        case.batch, inputs["seqused_kv"], case.cmp_ratio, WINDOW, indices
    )
    for replacement in (None, indices[:, :, :128].contiguous()):
        with pytest.raises(ValueError, match="sparse index list|topk"):
            flaggems_vllm.sparse_attn_sharedkv(
                **dict(inputs, cmp_sparse_indices=replacement), schedule=schedule
            )


@npu_only
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_metadata_matches_cache_addressing():
    inputs, _ = make_inputs(CASES[1], flaggems_vllm.device)
    with pytest.raises(TypeError, match="ori_block_table must be int32"):
        flaggems_vllm.sparse_attn_sharedkv(
            **dict(inputs, ori_block_table=inputs["ori_block_table"].long())
        )
    with pytest.raises(ValueError, match="seqused_kv"):
        flaggems_vllm.sparse_attn_sharedkv(
            **dict(inputs, seqused_kv=inputs["seqused_kv"][:-1])
        )


@npu_only
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_empty_batch():
    device = flaggems_vllm.device
    out, lse = flaggems_vllm.sparse_attn_sharedkv(
        torch.empty((0, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device),
        ori_kv=torch.empty((1, PAGE_STRIDE), dtype=torch.uint8, device=device),
        ori_block_table=torch.empty((0, 1), dtype=torch.int32, device=device),
        cu_seqlens_q=torch.zeros((1,), dtype=torch.int32, device=device),
        seqused_kv=torch.empty((0,), dtype=torch.int32, device=device),
        sinks=torch.zeros((Q_HEADS,), dtype=torch.float32, device=device),
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=WINDOW - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_ND",
    )
    assert out.shape == (0, Q_HEADS, HEAD_DIM) and out.dtype == torch.bfloat16
    assert lse.numel() == 0 and lse.dtype == torch.float32


@npu_only
@pytest.mark.parametrize("batch", [2, 34], ids=["splitk_b002", "requests_b034"])
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_scfa_invalid_indices(batch):
    """Leading, middle, trailing, all-(-1), and OOB SCFA indices must be masked."""
    case = Fp8DecodeCase(f"scfa_invalid_b{batch}", "SCFA", batch, 4096, 4, 512)
    inputs, decoded = make_inputs(case, flaggems_vllm.device)
    indices = inputs["cmp_sparse_indices"].clone()
    # Leading -1, middle -1, trailing -1, all -1, and OOB >= seqused // cmp_ratio.
    indices[0, 0, :64] = -1
    indices[0, 0, 192:256] = -1
    indices[0, 0, 448:] = -1
    indices[1, 0, :] = -1
    if batch >= 8:
        max_cmp = int(inputs["seqused_kv"][2].item()) // case.cmp_ratio
        indices[2, 0, :32] = max_cmp
        indices[2, 0, 32:64] = max_cmp + 99
        indices[3, 0, 128:384] = -1
    inputs["cmp_sparse_indices"] = indices
    expected = reference_attention(inputs, decoded)
    actual, _ = flaggems_vllm.sparse_attn_sharedkv(**inputs)
    torch.npu.synchronize()
    gems_assert_close(
        actual.float().cpu(),
        expected.float().cpu(),
        torch.float32,
        atol=ATOL,
        rtol=RTOL,
    )


@npu_only
@pytest.mark.parametrize(
    "case",
    [
        Fp8DecodeCase("swa_extreme", "SWA", 4, 256),
        Fp8DecodeCase("scfa_splitk_extreme", "SCFA", 2, 2048, 4, 512),
        Fp8DecodeCase("scfa_req_extreme", "SCFA", 34, 2048, 4, 512),
        Fp8DecodeCase("cfa_extreme", "CFA", 34, 4096, 128),
    ],
    ids=lambda c: c.name,
)
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_softmax_stability(case):
    """Peaked large-positive/negative logits, extreme sinks, and empty rows stay finite."""
    inputs, decoded = make_inputs(case, flaggems_vllm.device)
    # Amplify Q to force logits well above +40 / below -40 (overflowing unshifted exp).
    inputs["q"] = (inputs["q"].float() * 48.0).to(torch.bfloat16)
    sinks = inputs["sinks"].clone()
    sinks[0:8] = -float("inf")
    sinks[8:16] = float("inf")
    sinks[16:24] = 60.0
    sinks[24:32] = -60.0
    inputs["sinks"] = sinks
    # Include an empty request (seqused_kv == 0) to verify zero-denominator guard.
    seqused = inputs["seqused_kv"].clone()
    seqused[-1] = 0
    inputs["seqused_kv"] = seqused
    expected = reference_attention(inputs, decoded)
    actual, _ = flaggems_vllm.sparse_attn_sharedkv(**inputs)
    torch.npu.synchronize()
    assert torch.isfinite(actual).all()
    gems_assert_close(
        actual.float().cpu(),
        expected.float().cpu(),
        torch.float32,
        atol=ATOL,
        rtol=RTOL,
    )


@npu_only
@pytest.mark.parametrize(
    "case",
    [
        Fp8DecodeCase("scfa_reuse_splitk", "SCFA", 2, 4096, 4, 512),
        Fp8DecodeCase("scfa_reuse_req", "SCFA", 34, 4096, 4, 512),
        Fp8DecodeCase("cfa_reuse", "CFA", 34, 4096, 128),
    ],
    ids=lambda c: c.name,
)
@torch.inference_mode()
@pytest.mark.sparse_attn_sharedkv_fp8
def test_sparse_attn_sharedkv_fp8_schedule_reuse_across_layers(case):
    """Reusing one DecodeSchedule across layers must read live tables and SCFA indices."""
    device = flaggems_vllm.device
    inputs, decoded = make_inputs(case, device)
    schedule = _module().plan(
        case.batch,
        inputs["seqused_kv"],
        case.cmp_ratio,
        WINDOW,
        inputs["cmp_sparse_indices"],
        inputs["cmp_block_table"],
    )
    expected_layer0 = reference_attention(inputs, decoded)
    actual_layer0, _ = flaggems_vllm.sparse_attn_sharedkv(**inputs, schedule=schedule)
    torch.npu.synchronize()
    gems_assert_close(
        actual_layer0.float().cpu(),
        expected_layer0.float().cpu(),
        torch.float32,
        atol=ATOL,
        rtol=RTOL,
    )

    # Layer 1 shares the same schedule & seqused_kv, but swaps block tables and SCFA indices.
    inputs_layer1 = dict(inputs)
    inputs_layer1["ori_block_table"] = (
        inputs["ori_block_table"].roll(1, dims=0).contiguous()
    )
    if inputs["cmp_block_table"] is not None:
        inputs_layer1["cmp_block_table"] = (
            inputs["cmp_block_table"].roll(1, dims=0).contiguous()
        )
    if inputs["cmp_sparse_indices"] is not None:
        layer1_indices = inputs["cmp_sparse_indices"].roll(1, dims=0).clone()
        layer1_indices[:, :, ::4] = -1
        inputs_layer1["cmp_sparse_indices"] = layer1_indices.contiguous()

    expected_layer1 = reference_attention(inputs_layer1, decoded)
    actual_layer1, _ = flaggems_vllm.sparse_attn_sharedkv(
        **inputs_layer1, schedule=schedule
    )
    torch.npu.synchronize()
    gems_assert_close(
        actual_layer1.float().cpu(),
        expected_layer1.float().cpu(),
        torch.float32,
        atol=ATOL,
        rtol=RTOL,
    )
    ref_diff = float((expected_layer0 - expected_layer1).abs().max())
    actual_diff = float(
        (actual_layer0.float().cpu() - actual_layer1.float().cpu()).abs().max()
    )
    assert ref_diff > 5e-3 and actual_diff > 5e-3
