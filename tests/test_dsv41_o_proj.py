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

"""Functional tests for flaggems_vllm.dsv41_o_proj.

Reference: ``ref_dsv41_o_proj``, pure torch, written step by step so the math
is easy to read. Mirrors the kernel's quantization exactly -> tight comparison.
"""

import importlib
import io
import math

import pytest
import torch

import flaggems_vllm

from . import conftest as cfg
from .accuracy_utils import gems_assert_close, to_reference

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448.0
QUANT_BLOCK = 128
NOPE_DIM, ROPE_DIM = 448, 64
HEAD_DIM = NOPE_DIM + ROPE_DIM  # 512
MAX_POSITION = 8192


def nvidia_capability():
    if (
        flaggems_vllm.vendor_name != "nvidia"
        or not torch.cuda.is_available()
        or torch.version.hip is not None
    ):
        return None
    return tuple(torch.cuda.get_device_capability())


CAPABILITY = nvidia_capability()
HOPPER = CAPABILITY is not None and CAPABILITY[0] == 9
FP8_GPU = CAPABILITY is not None and CAPABILITY >= (8, 9)
ASCEND = flaggems_vllm.vendor_name == "ascend" and torch.npu.is_available()
HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()
METAX = flaggems_vllm.vendor_name == "metax" and torch.cuda.is_available()
MTHREADS = flaggems_vllm.vendor_name == "mthreads" and torch.musa.is_available()
THEAD = flaggems_vllm.vendor_name == "thead" and torch.cuda.is_available()
requires_thead = pytest.mark.skipif(not THEAD, reason="requires T-Head PPU")
# Hopper runs the tuned kernels, any other NVIDIA GPU with FP8 tensor cores the
# portable path; both are tested here, and tests of the Hopper-only kernels say so.
# Hygon DCU runs its own backend operator; those tests are named *_hygon_*.
requires_hopper = pytest.mark.skipif(not HOPPER, reason="requires NVIDIA Hopper GPU")
pytestmark = [
    pytest.mark.dsv41_o_proj,
    pytest.mark.skipif(
        not (
            FP8_GPU
            or ASCEND
            or HYGON
            or METAX
            or MTHREADS
            or THEAD
            or flaggems_vllm.vendor_name == "enflame"
        ),
        reason="requires an NVIDIA GPU with FP8 tensor cores (compute capability "
        "8.9+), Ascend NPU, Hygon DCU, MetaX, MThreads GPU or T-Head PPU",
    ),
]


@pytest.fixture(autouse=True)
def _backend_gate(request):
    # Hygon and MetaX tests exercise their respective INT8 transports.
    if "_metax_" in request.node.name:
        if not METAX:
            pytest.skip("requires MetaX")
    elif "_hygon_" in request.node.name:
        if not HYGON:
            pytest.skip("requires Hygon DCU")
    elif HYGON or METAX:
        pytest.skip("covered by backend-specific tests")


# --------------------------------------------------------------------------
# Torch reference (tests only; never imported by production code)
# --------------------------------------------------------------------------
def ref_inverse_rope(o, positions, cos_sin_cache, nope_dim, rope_dim):
    """Inverse GPT-J (interleaved) RoPE on the last ``rope_dim`` dims of each head.

    For each pair (x0, x1) = (x[2i], x[2i+1]) with angle theta_i(pos):
        forward RoPE : y0 = x0*c - x1*s,  y1 = x1*c + x0*s
        inverse RoPE : x0 = y0*c + y1*s,  x1 = y1*c - y0*s   (rotate by -theta)
    cos_sin_cache[pos] = [cos_0..cos_{d/2-1} | sin_0..sin_{d/2-1}].
    """
    x = o.float()
    nope, rope = x[..., :nope_dim], x[..., nope_dim:]
    half = rope_dim // 2
    cs = cos_sin_cache[positions]  # [T, rope_dim]
    cos = cs[:, :half].unsqueeze(1)  # [T, 1, half]
    sin = cs[:, half:].unsqueeze(1)
    y0, y1 = rope[..., 0::2], rope[..., 1::2]
    x0 = y0 * cos + y1 * sin
    x1 = y1 * cos - y0 * sin
    rope_out = torch.stack((x0, x1), dim=-1).flatten(-2)
    return torch.cat((nope, rope_out), dim=-1)


def ref_quant_per_block(x, block=QUANT_BLOCK, eps=1e-10):
    """Per-``block`` absmax FP8 quant along the last dim, same as the Triton kernel."""
    shape = x.shape
    xb = x.view(*shape[:-1], shape[-1] // block, block)
    scale = xb.abs().amax(dim=-1).clamp_min(eps) / FP8_MAX  # [..., K/128]
    q = (xb / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(shape), scale


def ref_dequant(q, scale, block=QUANT_BLOCK):
    shape = q.shape
    qb = q.float().view(*shape[:-1], shape[-1] // block, block)
    return (qb * scale.unsqueeze(-1)).view(shape)


def ref_dequant_weight(w3, ws3, block=QUANT_BLOCK):
    """w3: [G, N, K] fp8, ws3: [G, N/128, K/128] fp32 -> [G, N, K] fp32."""
    s = ws3.repeat_interleave(block, dim=1).repeat_interleave(block, dim=2)
    return w3.float() * s


def ref_dsv41_o_proj(
    attn_out,
    positions,
    cos_sin_cache,
    w3,
    ws3,
    n_groups,
    heads_per_group,
    o_lora_rank,
    quantize_activation=True,
):
    """Step-by-step reference. Returns z [T, G * o_lora_rank] in fp32."""
    # PPU Torch can lower division by 448 to reciprocal multiplication.
    # A one-ulp scale error moves exact E4M3 midpoints off their tie.
    if ASCEND or MTHREADS or THEAD:
        attn_out, positions, cos_sin_cache = (
            t.cpu() for t in (attn_out, positions, cos_sin_cache)
        )
        w3, ws3 = w3.view(torch.uint8).cpu().view(torch.float8_e4m3fn), ws3.cpu()
    T = attn_out.shape[0]
    n_heads = n_groups * heads_per_group
    o = attn_out[:, :n_heads]  # drop padded heads
    x = ref_inverse_rope(o, positions, cos_sin_cache, NOPE_DIM, ROPE_DIM)
    x = x.reshape(T, n_groups, heads_per_group * HEAD_DIM)  # [T, G, K]
    if quantize_activation:
        q, s = ref_quant_per_block(x)
        x = ref_dequant(q, s)
    w = ref_dequant_weight(w3, ws3)  # [G, N, K]
    z = torch.einsum("bhr,hdr->bhd", x, w)  # [T, G, N]
    return z.reshape(T, n_groups * o_lora_rank)


# --------------------------------------------------------------------------
# Input construction
# --------------------------------------------------------------------------
def make_cos_sin_cache(max_position, rope_dim, base=10000.0, device="cuda"):
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim)
    )
    t = torch.arange(max_position, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(device)


def per_block_cast_to_fp8(w, block=QUANT_BLOCK):
    """[N, K] -> fp8 [N, K], fp32 scale [N/128, K/128] (128x128 blocks)."""
    n, k = w.shape
    wb = w.float().view(n // block, block, k // block, block)
    scale = wb.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4) / FP8_MAX
    q = (wb / scale).to(torch.float8_e4m3fn).view(n, k)
    return q, scale.view(n // block, k // block)


def make_inputs(
    num_tokens, n_groups, heads_per_group, o_lora_rank, pad_heads=0, seed=0
):
    device = flaggems_vllm.device
    torch.manual_seed(seed)
    n_heads = n_groups * heads_per_group
    k = heads_per_group * HEAD_DIM
    attn_out = torch.randn(
        num_tokens, n_heads + pad_heads, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    positions = torch.randint(
        0, MAX_POSITION, (num_tokens,), dtype=torch.int64, device=device
    )
    cos_sin_cache = make_cos_sin_cache(MAX_POSITION, ROPE_DIM, device=device)
    weight_device = "cpu" if ASCEND else device
    w = torch.randn(n_groups * o_lora_rank, k, device=weight_device) / math.sqrt(k)
    w_fp8, w_scale = per_block_cast_to_fp8(w)  # 2D, as loaded by vLLM
    if ASCEND:
        w_fp8 = w_fp8.view(torch.uint8).to(device).view(torch.float8_e4m3fn)
        w_scale = w_scale.to(device)
    return attn_out, positions, cos_sin_cache, w_fp8, w_scale


def call_gems(attn_out, positions, cos_sin_cache, w, ws, n_groups, hpg, rank, **kw):
    return flaggems_vllm.dsv41_o_proj(
        attn_out,
        positions,
        cos_sin_cache,
        w,
        ws,
        n_groups=n_groups,
        heads_per_group=hpg,
        o_lora_rank=rank,
        **kw,
    )


# gems_assert_close(reduce_dim=K) allows an absolute error of 1e-4 * K (about 0.4
# here) on values of order 1, so also bound the error of every (token, group) row.
# BF16 output rounding alone is about 2e-3; FP8 cast differences can reach 1.2e-2.
MAX_REL_ERR = 1.5e-2


def assert_relative_close(res, ref, n_groups, rank, max_rel=MAX_REL_ERR):
    res = res.float().to(ref.device).view(-1, n_groups, rank)
    ref = ref.float().view(-1, n_groups, rank)
    rel = (res - ref).norm(dim=-1) / ref.norm(dim=-1)
    assert rel.max().item() < max_rel, f"worst relative error {rel.max().item():.4e}"


# (n_groups, heads_per_group, o_lora_rank)
#   flash TP1: 64 heads  -> 8 groups;  pro TP1: 128 heads -> 16 groups
#   TP splits keep 8 heads per group and shrink n_groups.
GROUP_CONFIGS = [(8, 8, 1024), (16, 8, 1024), (2, 8, 1024)]
TOKENS = [1, 7, 32, 96, 257] if cfg.QUICK_MODE else [1, 2, 7, 32, 64, 96, 257, 2048]
if cfg.QUICK_MODE:
    GROUP_CONFIGS = GROUP_CONFIGS[:1]


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
@pytest.mark.dsv41_o_proj  # also on pytestmark; spelled out here for CI marker checks
@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("n_groups, hpg, rank", GROUP_CONFIGS)
def test_dsv41_o_proj_accuracy(num_tokens, n_groups, hpg, rank):
    attn_out, pos, csc, w, ws = make_inputs(num_tokens, n_groups, hpg, rank)
    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)

    ref = ref_dsv41_o_proj(
        to_reference(attn_out),
        to_reference(pos),
        to_reference(csc),
        to_reference(w.view(n_groups, rank, -1)),
        to_reference(ws.view(n_groups, rank // QUANT_BLOCK, -1)),
        n_groups,
        hpg,
        rank,
    )
    gems_assert_close(
        res.to(ref.device),
        ref.to(torch.bfloat16),
        torch.bfloat16,
        reduce_dim=hpg * HEAD_DIM,
    )
    assert_relative_close(res, ref, n_groups, rank)


@pytest.mark.parametrize("num_tokens", [1, 64])
def test_dsv41_o_proj_quant_error_sanity(num_tokens):
    """Against an un-quantized activation: only FP8 activation error remains."""
    n_groups, hpg, rank = GROUP_CONFIGS[0]
    attn_out, pos, csc, w, ws = make_inputs(num_tokens, n_groups, hpg, rank)
    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank).float()
    ref = ref_dsv41_o_proj(
        attn_out,
        pos,
        csc,
        w.view(n_groups, rank, -1),
        ws.view(n_groups, rank // QUANT_BLOCK, -1),
        n_groups,
        hpg,
        rank,
        quantize_activation=False,
    )
    rel = (res.to(ref.device) - ref).norm() / ref.norm()
    assert rel < 5e-2, f"relative L2 error too large: {rel:.4f}"


def test_dsv41_o_proj_padded_heads():
    """vLLM pads query heads; only the first G*hpg heads must be read."""
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(32, n_groups, hpg, rank, pad_heads=16)
    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    attn_out[:, n_groups * hpg :] = float("nan")  # garbage in padding
    res2 = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    torch.testing.assert_close(res, res2, atol=0, rtol=0)


def test_dsv41_o_proj_3d_weight_and_out():
    """DeepGEMM post-processing stores wo_a as 3D; also check ``out=``."""
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(16, n_groups, hpg, rank)
    res2d = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    out = torch.empty_like(res2d)
    res3d = call_gems(
        attn_out,
        pos,
        csc,
        w.view(n_groups, rank, -1),
        ws.view(n_groups, rank // QUANT_BLOCK, -1),
        n_groups,
        hpg,
        rank,
        out=out,
    )
    assert res3d.data_ptr() == out.data_ptr()
    torch.testing.assert_close(res2d, res3d, atol=0, rtol=0)


def test_dsv41_o_proj_empty():
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(0, n_groups, hpg, rank)
    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    assert res.shape == (0, n_groups * rank)


def _bf16_weight(w, ws, n_groups, rank):
    """BF16 wo_a without scales, the layout vLLM keeps for an unquantized wo_a."""
    device = w.device
    if ASCEND:
        w, ws = w.view(torch.uint8).cpu().view(torch.float8_e4m3fn), ws.cpu()
    w3 = ref_dequant_weight(
        w.view(n_groups, rank, -1), ws.view(n_groups, rank // QUANT_BLOCK, -1)
    )
    return w3.to(device=device, dtype=torch.bfloat16).view(w.shape)


def ref_dsv41_o_proj_bf16(attn_out, positions, cos_sin_cache, w16, n_groups, hpg, rank):
    """vLLM's non-quantizing branch: rotate into BF16, then a BF16 x BF16 GEMM."""
    if ASCEND or MTHREADS:
        attn_out, positions, cos_sin_cache, w16 = (
            t.cpu() for t in (attn_out, positions, cos_sin_cache, w16)
        )
    T = attn_out.shape[0]
    x = ref_inverse_rope(
        attn_out[:, : n_groups * hpg], positions, cos_sin_cache, NOPE_DIM, ROPE_DIM
    )
    x = x.to(torch.bfloat16).float().reshape(T, n_groups, hpg * HEAD_DIM)
    w = w16.float().view(n_groups, rank, -1)
    return torch.einsum("bhr,hdr->bhd", x, w).reshape(T, n_groups * rank)


@pytest.mark.parametrize(
    "num_tokens", [1, 7, 32, 96, 257] + ([] if cfg.QUICK_MODE else [2048])
)
@pytest.mark.parametrize("n_groups, hpg, rank", [*GROUP_CONFIGS, (1, 8, 1024)])
def test_dsv41_o_proj_bf16_weight(num_tokens, n_groups, hpg, rank):
    """A BF16 wo_a takes the non-quantizing path; only BF16 rounding remains."""
    attn_out, pos, csc, w, ws = make_inputs(
        num_tokens, n_groups, hpg, rank, pad_heads=4
    )
    w16 = _bf16_weight(w, ws, n_groups, rank)
    res = call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank)
    ref = ref_dsv41_o_proj_bf16(attn_out, pos, csc, w16, n_groups, hpg, rank)
    # FP32 accumulation of BF16 products; the BF16 output rounding dominates.
    assert_relative_close(res, ref, n_groups, rank, max_rel=5e-3)
    w3 = w16.view(n_groups, rank, -1)
    res3 = call_gems(attn_out, pos, csc, w3, None, n_groups, hpg, rank)
    assert torch.equal(res3, res)


@pytest.mark.skipif(
    not (ASCEND or MTHREADS or THEAD or flaggems_vllm.vendor_name == "enflame"),
    reason="requires Ascend, MThreads or T-Head",
)
@pytest.mark.parametrize(
    "weight_dtype,groups,tokens",
    [("fp8", 1, 1), ("fp8", 8, 1), ("fp8", 1, 7), ("bf16", 2, 7), ("fp8", 8, 512)],
)
def test_dsv41_o_proj_strided_heads(weight_dtype, groups, tokens):
    """Exercise decode and prefill on views with noncontiguous heads and padded tokens."""
    hpg, rank = 8, 1024
    wide, pos, csc, w, ws = make_inputs(
        tokens, groups, hpg, rank, pad_heads=groups * hpg + 4
    )
    o = wide[:, ::2, :]
    if weight_dtype == "bf16":
        w = _bf16_weight(w, ws, groups, rank)
        ws = None
        ref = ref_dsv41_o_proj_bf16(o, pos, csc, w, groups, hpg, rank)
        tol = 5e-3
    else:
        ref = ref_dsv41_o_proj(
            o,
            pos,
            csc,
            w.view(groups, rank, -1),
            ws.view(groups, rank // QUANT_BLOCK, -1),
            groups,
            hpg,
            rank,
        )
        tol = MAX_REL_ERR
    res = call_gems(o, pos.to(torch.int32), csc, w, ws, groups, hpg, rank)
    assert_relative_close(res, ref, groups, rank, max_rel=tol)


@pytest.mark.skipif(
    not (ASCEND or MTHREADS or THEAD or flaggems_vllm.vendor_name == "enflame"),
    reason="requires Ascend, MThreads or T-Head",
)
@pytest.mark.parametrize("tokens", [1, 4])
def test_dsv41_o_proj_weight_updates_and_out_validation(tokens):
    groups, hpg, rank = 1, 8, 128
    o, pos, csc, w, ws = make_inputs(tokens, groups, hpg, rank)
    args = (o, pos, csc, w, ws, groups, hpg, rank)
    original = call_gems(*args)
    ws.mul_(2)
    torch.testing.assert_close(call_gems(*args), original * 2, rtol=0, atol=0)
    # Model loaders can replace storage without incrementing the mutation counter.
    ws.data = ws * 0.5
    torch.testing.assert_close(call_gems(*args), original, rtol=0, atol=0)
    saved_weight = w.view(torch.uint8).clone().view(w.dtype)
    w.view(torch.uint8).zero_()
    torch.testing.assert_close(
        call_gems(*args), torch.zeros_like(original), rtol=0, atol=0
    )
    w.data = saved_weight
    torch.testing.assert_close(call_gems(*args), original, rtol=0, atol=0)
    with pytest.raises(ValueError):
        call_gems(*args, out=original[:, :-1])
    # This output is contiguous and has the correct shape, but aliases the input.
    with pytest.raises(ValueError):
        call_gems(*args, out=o.flatten()[: tokens * rank].view(tokens, rank))


@pytest.mark.skipif(
    not (ASCEND or MTHREADS or THEAD or flaggems_vllm.vendor_name == "enflame"),
    reason="requires Ascend, MThreads or T-Head",
)
@pytest.mark.parametrize("tokens,groups,hpg", [(1, 1, 8), (257, 2, 1)])
def test_dsv41_o_proj_fp8_block_scales_and_nan(tokens, groups, hpg):
    rank = 256
    o, pos, cache, w, ws = make_inputs(tokens, groups, hpg, rank, seed=123)
    w3 = w.view(groups, rank, hpg * HEAD_DIM)
    ws3 = ws.view(groups, rank // QUANT_BLOCK, -1)
    ws3[:, 0, 0] = -0.0
    ws3[:, 1, 1].neg_()
    args = (o, pos, cache, w3, ws3, groups, hpg, rank)
    before = call_gems(*args)
    reference = ref_dsv41_o_proj(*args)
    assert_relative_close(before, reference, groups, rank)

    # A live NaN enters every output channel of its group, including channels
    # with a zero weight scale. Other groups and tokens stay independent.
    o[-1, 0, 7] = float("nan")
    after = call_gems(*args).view(tokens, groups, rank)
    before = before.view_as(after)
    assert torch.isnan(after[-1, 0]).all()
    assert torch.equal(after[:-1], before[:-1])
    assert torch.equal(after[-1, 1:], before[-1, 1:])


@requires_thead
@pytest.mark.parametrize("tokens,groups", [(1, 1), (31, 4), (7, 16), (64, 4), (257, 1)])
def test_dsv41_o_proj_thead_e4m3(tokens, groups):
    # Select a single input with unit scale. This covers both sign bits,
    # subnormals and the two NaN encodings without cancellation or tolerances.
    rank = 1024 if groups == 16 else 256
    x, pos, cache, w, ws = make_inputs(tokens, groups, 8, rank)
    x.zero_()
    x[:, ::8, 0] = 1
    x[:, ::8, 1] = FP8_MAX
    ws.fill_(1)
    payload = torch.arange(256, dtype=torch.uint8).repeat(groups * (rank // 256))
    w.view(torch.uint8).zero_()[:, 0] = payload.to(w.device)
    y = call_gems(x, pos, cache, w, ws, groups, 8, rank)
    expected = payload.view(torch.float8_e4m3fn).to(torch.bfloat16)
    torch.testing.assert_close(
        y.cpu(), expected.expand(tokens, -1), rtol=0, atol=0, equal_nan=True
    )

    # 3.0625 / 448 = 7 / 1024. The first element lands exactly halfway
    # between 88 and 96. Round-to-nearest-even must choose 96.
    x[:, ::8, 0] = 0.62890625
    x[:, ::8, 1] = 3.0625
    w.view(torch.uint8)[:, 0] = 0x38  # E4M3 +1
    y = call_gems(x, pos, cache, w, ws, groups, 8, rank)
    assert (y == 96 * 7 / 1024).all()


@requires_thead
def test_dsv41_o_proj_thead_weight_cache(monkeypatch):
    module = importlib.import_module(
        "flaggems_vllm.runtime.backend._thead.ops.dsv41_o_proj"
    )
    assert flaggems_vllm.dsv41_o_proj is module.dsv41_o_proj
    x, pos, cache, w, ws = make_inputs(33, 2, 8, 256)
    launches = []
    unpack = module._unpack_weight.run

    def record(*args, **kwargs):
        launches.append(torch.cuda.current_stream())
        return unpack(*args, **kwargs)

    monkeypatch.setattr(module._unpack_weight, "run", record)

    def run(weight, scale):
        return call_gems(x, pos, cache, weight, scale, 2, 8, 256)

    first = run(w, ws)
    x.neg_()
    second = run(w, ws)
    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(second, -first)
    assert len(launches) == 1
    # New tensor identities sharing storage and version must also miss.
    alias = ws.detach()
    assert torch.equal(run(w, alias), second)
    assert len(launches) == 2
    w_alias = w.detach()
    assert torch.equal(run(w_alias, alias), second)
    assert len(launches) == 3
    alias.mul_(2)
    assert torch.equal(run(w_alias, alias), second * 2)
    assert len(launches) == 4
    w_alias.view(torch.uint8).zero_()
    assert torch.count_nonzero(run(w_alias, alias)) == 0
    assert len(launches) == 5


@requires_thead
@pytest.mark.parametrize(
    "inference_weight,inference_scale", [(True, True), (True, False), (False, True)]
)
def test_dsv41_o_proj_thead_inference_updates(inference_weight, inference_scale):
    x, p, c, w, ws = make_inputs(96, 2, 8, 256)
    with torch.inference_mode():
        if inference_weight:
            w = w.view(torch.uint8).clone().view(w.dtype)
        if inference_scale:
            ws = ws.clone()
        assert (
            w.is_inference() == inference_weight
            and ws.is_inference() == inference_scale
        )
        args = (x, p, c, w, ws, 2, 8, 256)
        y = call_gems(*args)
        ws.mul_(2)
        assert torch.equal(call_gems(*args), y * 2)
        w.view(torch.uint8).zero_()
        assert torch.count_nonzero(call_gems(*args)) == 0


@requires_thead
def test_dsv41_o_proj_thead_cache_layout_switch():
    # A model can alternate between a transposed panel, a direct read and
    # the usual grouped prefill layout using the very same scale and weight.
    x, p, c, w, ws = make_inputs(257, 4, 1, 384)
    ref = ref_dsv41_o_proj(x, p, c, w.view(4, 384, -1), ws.view(4, 3, -1), 4, 1, 384)
    for t in (64, 7, 257, 97):
        actual = call_gems(x[:t], p[:t], c, w, ws, 4, 1, 384)
        assert_relative_close(actual, ref[:t], 4, 384)


@requires_thead
def test_dsv41_o_proj_thead_stream_and_graph():
    x, p, c, w, ws = make_inputs(96, 2, 8, 256)
    args = (x, p, c, w, ws, 2, 8, 256)
    expected = call_gems(*args)
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        actual = call_gems(*args)
    torch.cuda.current_stream().wait_stream(other)
    assert torch.equal(actual, expected)
    # A capture must include the unpack even when an eager cache entry exists.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=other):
        captured = call_gems(*args)
    ws.mul_(2)
    graph.replay()
    assert torch.equal(captured, expected * 2)
    w.view(torch.uint8).zero_()
    graph.replay()
    assert torch.count_nonzero(captured) == 0


@pytest.mark.skipif(not MTHREADS, reason="requires MThreads GPU")
@pytest.mark.parametrize("groups,rank", [(16, 512), (17, 256)])
def test_dsv41_o_proj_mthreads_partial_column_tile(groups, rank):
    # The short-batch kernel projects five 32-column slices per CTA. Exercise
    # partial rows and columns, both with and without four-group scheduling.
    tokens, hpg = 97, 1
    o, pos, cache, w, ws = make_inputs(tokens, groups, hpg, rank, pad_heads=2)
    w = w.view(groups, rank, -1)
    ws = ws.view(groups, rank // QUANT_BLOCK, -1)
    ws[:, -1, 0].neg_()
    ws[:, 0, 1].zero_()
    storage = torch.full(
        (tokens * groups * rank + 128,), 73, device=o.device, dtype=o.dtype
    )
    out = storage[:-128].view(tokens, groups * rank)
    args = (o, pos, cache, w, ws, groups, hpg, rank)
    assert call_gems(*args, out=out) is out
    assert_relative_close(out, ref_dsv41_o_proj(*args), groups, rank)
    assert (storage[-128:] == 73).all()


@pytest.mark.skipif(not ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("tokens,groups", [(1, 8), (1, 16), (32, 8), (128, 16)])
def test_dsv41_o_proj_ascend_fp8_weight_updates(tokens, groups):
    # Select K=0 of each group to check all finite E4M3 codes exactly.
    hpg, rank = 8, 1024
    x, pos, cache, w, ws = make_inputs(tokens, groups, hpg, rank)
    x.zero_()
    x[:, ::hpg, 0] = 1
    raw = w.view(torch.uint8)
    codes = torch.arange(256, dtype=torch.uint8, device="cpu")
    codes[127::128] = 0
    column = codes.repeat(groups * rank // 256)
    raw[:, 0] = column.to(x.device)
    ws[:, 0] = -1
    ws[-1, -1] = 0
    args = (x, pos.to(torch.int32), cache, w, ws, groups, hpg, rank)
    expected = -column.view(torch.float8_e4m3fn).to(torch.bfloat16)
    first = call_gems(*args)
    assert torch.equal(first.cpu(), expected.expand(tokens, -1))

    # Both NaN payloads poison their own output, even under a zero scale.
    raw[0, 0] = 127
    raw[-1, -1] = 255
    changed = call_gems(*args).cpu()
    assert changed[:, [0, -1]].isnan().all()
    assert torch.equal(changed[:, 1:-1], first.cpu()[:, 1:-1])
    raw[0, 0] = 0
    raw[-1, -1] = 0
    assert torch.equal(call_gems(*args), first)
    ws.mul_(2)
    assert torch.equal(call_gems(*args), first * 2)
    buf = torch.full((tokens * groups * rank + 32,), 73, device=x.device, dtype=x.dtype)
    out = buf[16:-16].view(tokens, -1)
    assert call_gems(*args, out=out) is out
    assert torch.equal(out, first * 2)
    assert (buf[:16] == 73).all() and (buf[-16:] == 73).all()


@pytest.mark.skipif(not ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize(
    "tokens,groups",
    [(128, 1), (32, 8), (128, 16), (257, 8), (512, 8), (1024, 1), (4096, 16)],
)
def test_dsv41_o_proj_ascend_dense_replay(tokens, groups):
    # The extra head forces the strided implementation on the same inputs.
    # Replacing activations exercises replays that reuse a decoded weight.
    hpg, rank = 8, 1024
    x, pos, cache, w, ws = make_inputs(tokens, groups, hpg, rank, pad_heads=1)
    dense = x[:, : groups * hpg].contiguous()
    x[:, -1] = float("nan")
    args = (pos, cache, w, ws, groups, hpg, rank)
    expected = call_gems(x, *args)
    actual = call_gems(dense, *args)
    replay = call_gems(-dense, *args)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(replay, -expected, atol=0, rtol=0)


@pytest.mark.skipif(not ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("groups,pad_heads", [(8, 1), (9, 1), (16, 0)])
def test_dsv41_o_proj_ascend_prefill_chunk_boundaries(groups, pad_heads):
    tokens, hpg, rank = 4096, 8, 256
    x, pos, cache, w, ws = make_inputs(tokens, groups, hpg, rank, pad_heads=pad_heads)
    out = torch.empty((tokens, groups * rank), device=x.device, dtype=x.dtype)
    assert call_gems(x, pos, cache, w, ws, groups, hpg, rank, out=out) is out
    # Check every output group on the caller stream, including the token
    # boundaries used when the group count cannot be split evenly.
    idx = torch.tensor(
        [i for n in range(0, tokens + 1, 512) for i in (n - 1, n) if 0 <= i < tokens],
        device=x.device,
    )
    ref = ref_dsv41_o_proj(
        x[idx],
        pos[idx],
        cache,
        w.view(groups, rank, -1),
        ws.view(groups, rank // QUANT_BLOCK, -1),
        groups,
        hpg,
        rank,
    )
    assert_relative_close(out[idx], ref, groups, rank)


@pytest.mark.skipif(
    not ASCEND or not hasattr(getattr(torch, "npu", None), "NPUGraph"),
    reason="requires Ascend graph capture",
)
def test_dsv41_o_proj_ascend_graph_replays_current_weights():
    groups, hpg, rank = 1, 8, 128
    args = make_inputs(1, groups, hpg, rank)
    out = torch.empty((1, rank), device=args[0].device, dtype=torch.bfloat16)
    original = call_gems(*args, groups, hpg, rank, out=out).clone()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        call_gems(*args, groups, hpg, rank, out=out)
    args[-1].mul_(2)
    graph.replay()
    torch.testing.assert_close(out, original * 2, atol=0, rtol=0)


@pytest.mark.skipif(not ASCEND, reason="requires Ascend NPU")
@pytest.mark.parametrize("groups,hpg,rank", [(2, 1, 128), (1, 8, 1024)])
def test_dsv41_o_proj_ascend_reuses_weight_across_streams(groups, hpg, rank):
    # At 33 tokens only the single-group case still uses fused projection.
    x, pos, table, w, ws = make_inputs(33, groups, hpg, rank)
    w = w.view(groups, rank, -1)
    ws = ws.view(groups, rank // QUANT_BLOCK, -1)
    # Isolate the rotated features so a stale positions buffer changes the result.
    x[..., :NOPE_DIM].zero_()
    inputs = [(x * (i + 1), torch.full_like(pos, 37 * i)) for i in range(4)]
    caller, other = torch.npu.current_stream(), torch.npu.Stream()
    other.wait_stream(caller)
    outputs = []
    for i, stream in enumerate((caller, other)):
        with torch.npu.stream(stream):
            for activation, positions in inputs[2 * i : 2 * i + 2]:
                outputs.append(
                    call_gems(activation, positions, table, w, ws, groups, hpg, rank)
                )
    caller.wait_stream(other)
    assert len({out.data_ptr() for out in outputs}) == len(outputs)
    for (activation, positions), out in zip(inputs, outputs):
        ref = ref_dsv41_o_proj(activation, positions, table, w, ws, groups, hpg, rank)
        assert_relative_close(out, ref, groups, rank)


@pytest.mark.skipif(not ASCEND, reason="requires Ascend NPU")
def test_dsv41_o_proj_ascend_weight_serialization():
    groups, hpg, rank = 1, 8, 128
    o, pos, cache, weight, scale = make_inputs(1, groups, hpg, rank)
    weight = torch.nn.Parameter(weight, requires_grad=False)
    call_gems(o, pos, cache, weight, scale, groups, hpg, rank)

    buffer = io.BytesIO()
    torch.save(weight, buffer)
    buffer.seek(0)
    restored = torch.load(buffer, map_location="cpu", weights_only=True)
    assert restored.dtype == weight.dtype
    assert torch.equal(restored.view(torch.uint8), weight.view(torch.uint8).cpu())


def test_dsv41_o_proj_unsupported():
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(4, n_groups, hpg, rank)
    w16 = _bf16_weight(w, ws, n_groups, rank)
    with pytest.raises(ValueError):  # a BF16 wo_a takes no scale
        call_gems(attn_out, pos, csc, w16, ws, n_groups, hpg, rank)
    with pytest.raises(NotImplementedError):  # FP8 wo_a needs its scale
        call_gems(attn_out, pos, csc, w, None, n_groups, hpg, rank)
    with pytest.raises(NotImplementedError):  # FP16 wo_a
        call_gems(attn_out, pos, csc, w16.half(), None, n_groups, hpg, rank)
    with pytest.raises(NotImplementedError):  # packed UE8M0 scales (SM100 recipe)
        call_gems(attn_out, pos, csc, w, ws.view(torch.int32), n_groups, hpg, rank)
    with pytest.raises(NotImplementedError):  # non-bf16 activation
        call_gems(attn_out.half(), pos, csc, w, ws, n_groups, hpg, rank)


def _two_kernel_result(monkeypatch, attn_out, pos, csc, w, ws, n_groups, hpg, rank):
    op_module = importlib.import_module("flaggems_vllm.ops.dsv41_o_proj")
    with monkeypatch.context() as context:
        context.setattr(op_module, "_SINGLE_LAUNCH_MAX_TOKENS_X_GROUPS", 0)
        return call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)


@requires_hopper
@pytest.mark.parametrize("num_tokens", [1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 128, 256])
@pytest.mark.parametrize("n_groups, hpg, rank", [*GROUP_CONFIGS, (1, 8, 1024)])
def test_dsv41_o_proj_single_launch_matches_two_kernels(
    num_tokens, n_groups, hpg, rank, monkeypatch
):
    op_module = importlib.import_module("flaggems_vllm.ops.dsv41_o_proj")
    monkeypatch.setattr(op_module, "_SINGLE_LAUNCH_MAX_TOKENS_X_GROUPS", 1 << 30)
    attn_out, pos, csc, w, ws = make_inputs(
        num_tokens, n_groups, hpg, rank, pad_heads=4
    )
    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    ref = _two_kernel_result(
        monkeypatch, attn_out, pos, csc, w, ws, n_groups, hpg, rank
    )
    if n_groups == 1:
        # fp8_einsum's split-K path sums BF16 partials, which rounds a little more.
        assert_relative_close(res, ref, n_groups, rank)
    else:
        assert torch.equal(res, ref)


@requires_hopper
def test_dsv41_o_proj_single_launch_is_stable():
    """Every CTA must wait for all of phase 1: a race would show up as a mismatch."""
    n_groups, hpg, rank = GROUP_CONFIGS[0]
    for num_tokens in (1, 32, 128):
        attn_out, pos, csc, w, ws = make_inputs(num_tokens, n_groups, hpg, rank)
        ref = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
        for _ in range(100):
            res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
            assert torch.equal(res, ref)


@requires_hopper
def test_dsv41_o_proj_single_launch_cudagraph_replay():
    n_groups, hpg, rank = GROUP_CONFIGS[0]
    attn_out, pos, csc, w, ws = make_inputs(32, n_groups, hpg, rank)
    ref = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    out = torch.empty_like(ref)
    call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank, out=out)
    for _ in range(20):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref)


@requires_hopper
def test_dsv41_o_proj_single_launch_repeat_launch_reuses_compiled_kernel(monkeypatch):
    launcher = importlib.import_module(
        "flaggems_vllm.runtime.backend._nvidia.hopper.ops.dsv41_o_proj_single_launch"
    )
    if not hasattr(launcher, "_dsv41_o_proj_single_launch_kernel"):
        # The kernel is only defined when Triton TLE is available; without it the
        # op never takes the single-launch path and there is nothing to reuse.
        pytest.skip("single-launch kernel requires Triton TLE")
    n_groups, hpg, rank = GROUP_CONFIGS[0]
    attn_out, pos, csc, w, ws = make_inputs(32, n_groups, hpg, rank)
    ref = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    # Going back through Triton's argument matching would now raise.
    monkeypatch.setattr(launcher, "_dsv41_o_proj_single_launch_kernel", None)
    assert torch.equal(call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank), ref)


@requires_hopper
def test_dsv41_o_proj_single_launch_reused_kernel_respects_specialization():
    """Same shapes, but an alignment or dtype that needs a different compiled kernel."""
    n_groups, hpg, rank = GROUP_CONFIGS[0]
    attn_out, pos, csc, w, ws = make_inputs(32, n_groups, hpg, rank)
    ref = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)

    unaligned = torch.empty(
        attn_out.numel() + 1, dtype=attn_out.dtype, device=attn_out.device
    )[1:].view_as(attn_out)
    unaligned.copy_(attn_out)
    assert unaligned.data_ptr() % 16 != 0
    res = call_gems(unaligned, pos, csc, w, ws, n_groups, hpg, rank)
    # Compiled separately for unaligned loads, which can round a few values differently.
    assert_relative_close(res, ref, n_groups, rank)

    res = call_gems(attn_out, pos.to(torch.int32), csc, w, ws, n_groups, hpg, rank)
    assert torch.equal(res, ref)


@pytest.fixture
def fake_capability(monkeypatch):
    """Make the op believe the GPU has another compute capability (None: not an NVIDIA
    CUDA device). The kernels still run on the real GPU, so this tests which path the
    op picks, not how another GPU lowers it."""
    if not FP8_GPU:
        pytest.skip("requires an NVIDIA GPU with FP8 tensor cores")
    module = importlib.import_module("flaggems_vllm.ops.dsv41_o_proj")

    def set_capability(capability):
        monkeypatch.setattr(module, "_capability", lambda device: capability)
        return module

    return set_capability


def test_dsv41_o_proj_rejects_unsupported_devices(fake_capability):
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(4, n_groups, hpg, rank)
    w16 = _bf16_weight(w, ws, n_groups, rank)
    fake_capability((8, 0))  # BF16 tensor cores, but no FP8 ones
    with pytest.raises(NotImplementedError, match="FP8 wo_a needs.*8.9"):
        call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank)  # BF16 still runs
    fake_capability((7, 5))
    with pytest.raises(NotImplementedError, match="BF16 wo_a needs.*8.0"):
        call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank)
    fake_capability(None)  # not an NVIDIA CUDA device
    with pytest.raises(NotImplementedError, match="NVIDIA CUDA"):
        call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)


@pytest.mark.parametrize("num_tokens", [1, 7, 33, 96, 257, 1024])
@pytest.mark.parametrize("n_groups, hpg, rank", GROUP_CONFIGS)
def test_dsv41_o_proj_portable_fp8_path(
    num_tokens, n_groups, hpg, rank, fake_capability, monkeypatch
):
    """Any other FP8-capable GPU runs plain Triton: no Hopper-only kernel is touched."""
    attn_out, pos, csc, w, ws = make_inputs(num_tokens, n_groups, hpg, rank)
    hopper_res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)

    def hopper_only(*args, **kwargs):
        raise AssertionError("a Hopper-only kernel ran on a non-Hopper GPU")

    module = fake_capability((12, 0))  # consumer Blackwell
    monkeypatch.setattr(module, "fp8_einsum", hopper_only)
    monkeypatch.setattr(module, "_single_launch_path", hopper_only)
    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)

    ref = ref_dsv41_o_proj(
        attn_out,
        pos,
        csc,
        w.view(n_groups, rank, -1),
        ws.view(n_groups, rank // QUANT_BLOCK, -1),
        n_groups,
        hpg,
        rank,
    )
    assert_relative_close(res, ref, n_groups, rank)
    # Same quantization as the Hopper paths; only the accumulation order differs.
    assert_relative_close(res, hopper_res.float(), n_groups, rank, max_rel=1e-2)


def test_dsv41_o_proj_portable_fp8_path_padded_heads_out_and_wo_b(
    fake_capability, monkeypatch
):
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(40, n_groups, hpg, rank, pad_heads=16)
    module = fake_capability((8, 9))  # Ada
    monkeypatch.setattr(module, "fp8_einsum", lambda *a, **k: 1 / 0)
    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    attn_out[:, n_groups * hpg :] = float("nan")  # garbage in padding
    out = torch.empty_like(res)
    res2 = call_gems(
        attn_out,
        pos,
        csc,
        w.view(n_groups, rank, -1),
        ws.view(n_groups, rank // QUANT_BLOCK, -1),
        n_groups,
        hpg,
        rank,
        out=out,
    )
    assert res2.data_ptr() == out.data_ptr()
    torch.testing.assert_close(res, res2, atol=0, rtol=0)
    seen = []
    flat = call_gems(
        attn_out,
        pos,
        csc,
        w,
        ws,
        n_groups,
        hpg,
        rank,
        wo_b_proj=lambda z: seen.append(z.shape) or z[:, :64],
    )
    assert seen == [(40, n_groups * rank)] and flat.shape == (40, 64)
    with pytest.raises(ValueError, match="contiguous"):
        call_gems(attn_out, pos, csc, w, ws.t().contiguous().t(), n_groups, hpg, rank)


@pytest.mark.parametrize("capability", [(8, 0), (12, 0)])
def test_dsv41_o_proj_bf16_path_has_no_hopper_requirement(capability, fake_capability):
    n_groups, hpg, rank = 8, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(40, n_groups, hpg, rank, pad_heads=4)
    w16 = _bf16_weight(w, ws, n_groups, rank)
    fake_capability(capability)
    res = call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank)
    ref = ref_dsv41_o_proj_bf16(attn_out, pos, csc, w16, n_groups, hpg, rank)
    assert_relative_close(res, ref, n_groups, rank, max_rel=5e-3)


def test_dsv41_o_proj_rejects_weight_on_other_device():
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(4, n_groups, hpg, rank)
    with pytest.raises(ValueError, match="same device"):
        call_gems(attn_out, pos, csc, w, ws.cpu(), n_groups, hpg, rank)


def test_dsv41_o_proj_rejects_autograd():
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(4, n_groups, hpg, rank)
    attn_out.requires_grad_()
    with pytest.raises(NotImplementedError, match="autograd"):
        call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)


def test_dsv41_o_proj_is_exported():
    assert callable(flaggems_vllm.dsv41_o_proj)


def test_dsv41_o_proj_wo_b_proj():
    """wo_b gets the flattened z once, and its result is what the op returns."""
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(16, n_groups, hpg, rank)
    z = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    seen = []

    def wo_b(flat):
        seen.append(flat)
        return flat[:, :128] * 2

    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank, wo_b_proj=wo_b)
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], z, atol=0, rtol=0)
    torch.testing.assert_close(res, z[:, :128] * 2, atol=0, rtol=0)


def test_dsv41_o_proj_wo_b_proj_with_out():
    """``out`` holds z; the callback's result is still what the op returns."""
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(16, n_groups, hpg, rank)
    z = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    out = torch.empty_like(z)
    res = call_gems(
        attn_out,
        pos,
        csc,
        w,
        ws,
        n_groups,
        hpg,
        rank,
        out=out,
        wo_b_proj=lambda flat: flat[:, :128],
    )
    torch.testing.assert_close(out, z, atol=0, rtol=0)
    assert res.shape == (16, 128)


def test_dsv41_o_proj_wo_b_proj_empty():
    """Zero tokens still go through wo_b, as they do in vLLM."""
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(0, n_groups, hpg, rank)
    seen = []

    def wo_b(flat):
        seen.append(flat.shape)
        return flat[:, :128]

    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank, wo_b_proj=wo_b)
    assert seen == [(0, n_groups * rank)]
    assert res.shape == (0, 128)


# --------------------------------------------------------------------------
# Against exact activations and the given weights, INT8 activation quant plus the
# 128x128 INT8 requant of wo_a leave about 1.3% per (token, group) row on random data.
HYGON_MAX_REL_ERR = 3e-2
HYGON_TOKENS = (
    [1, 7, 16, 17, 32, 96, 257]
    if cfg.QUICK_MODE
    else [1, 7, 16, 17, 32, 64, 96, 128, 257, 300, 1024, 2048]
)
HYGON_GROUP_CONFIGS = [*GROUP_CONFIGS, (1, 8, 1024)]


def _hygon_module():
    return importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.ops.dsv41_o_proj"
    )


def _dequant_2d(w, ws, n_groups, rank):
    k = w.shape[-1]
    return ref_dequant_weight(
        w.view(n_groups, rank, k), ws.view(n_groups, rank // QUANT_BLOCK, -1)
    )


def _hygon_ref(attn_out, pos, csc, w3_f32, n_groups, hpg, rank):
    """Exact activations: inverse RoPE in fp32, then the einsum with fp32 weights."""
    T = attn_out.shape[0]
    x = ref_inverse_rope(attn_out[:, : n_groups * hpg], pos, csc, NOPE_DIM, ROPE_DIM)
    x = x.reshape(T, n_groups, hpg * HEAD_DIM)
    return torch.einsum("bhr,hdr->bhd", x, w3_f32).reshape(T, n_groups * rank)


def _as_bf16_weight(w, ws, n_groups, rank):
    """BF16 wo_a without scales, as vllm_hcu loads it."""
    return _dequant_2d(w, ws, n_groups, rank).to(torch.bfloat16).view(w.shape)


@pytest.mark.parametrize("weight_dtype", ["fp8", "bf16"])
@pytest.mark.parametrize("num_tokens", HYGON_TOKENS)
@pytest.mark.parametrize("n_groups, hpg, rank", HYGON_GROUP_CONFIGS)
def test_dsv41_o_proj_hygon_accuracy(num_tokens, n_groups, hpg, rank, weight_dtype):
    attn_out, pos, csc, w, ws = make_inputs(
        num_tokens, n_groups, hpg, rank, pad_heads=4
    )
    if weight_dtype == "bf16":
        # Not quantized, as in vLLM: only the BF16 rounding of x and z remains.
        w16 = _as_bf16_weight(w, ws, n_groups, rank)
        res = call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank)
        ref = ref_dsv41_o_proj_bf16(attn_out, pos, csc, w16, n_groups, hpg, rank)
        assert_relative_close(res, ref, n_groups, rank, max_rel=5e-3)
        return
    w3 = _dequant_2d(w, ws, n_groups, rank)
    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    ref = _hygon_ref(attn_out, pos, csc, w3, n_groups, hpg, rank)
    assert_relative_close(res, ref, n_groups, rank, max_rel=HYGON_MAX_REL_ERR)


@pytest.fixture
def clean_call_plans():
    """Launch recipes are cached per input signature. A test that patches the plan
    tables must not leave recipes built from patched tables behind."""
    module = _hygon_module()
    module._call_plan.cache_clear()
    yield module
    module._call_plan.cache_clear()


@pytest.mark.parametrize("num_tokens", [1, 17, 96, 300])
@pytest.mark.parametrize("n_groups", [1, 8])
def test_dsv41_o_proj_hygon_bf16_variants_agree(
    num_tokens, n_groups, monkeypatch, clean_call_plans
):
    """Fused rope, rope tail buffer and split over heads give the same BF16 result."""
    module = _hygon_module()
    hpg, rank = 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(
        num_tokens, n_groups, hpg, rank, pad_heads=4
    )
    w16 = _as_bf16_weight(w, ws, n_groups, rank)
    ref = ref_dsv41_o_proj_bf16(attn_out, pos, csc, w16, n_groups, hpg, rank)
    plans = [
        (True, (1, 4, 2), (32, 128, 128, 4, 1, 1, 1)),
        (False, (2, 8, 2), (32, 128, 128, 4, 1, 1, 1)),
        (True, (1, 4, 2), (16, 64, 64, 4, 2, 8, 1)),
        (False, (4, 2, 1), (64, 256, 64, 8, 1, 4, 2)),
    ]
    first = None
    for plan in plans:
        monkeypatch.setattr(module, "_bf16_plan", lambda *args, plan=plan: plan)
        module._call_plan.cache_clear()
        res = call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank)
        assert_relative_close(res, ref, n_groups, rank, max_rel=5e-3)
        if first is None:
            first = res
        else:
            assert_relative_close(res, first.float(), n_groups, rank, max_rel=1e-3)


def test_dsv41_o_proj_hygon_bf16_strided_heads():
    """Heads that are not 512 apart take the copy path and give the same result."""
    n_groups, hpg, rank = 8, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(40, n_groups, hpg, rank)
    w16 = _as_bf16_weight(w, ws, n_groups, rank)
    wide = torch.zeros(
        attn_out.shape[0],
        attn_out.shape[1],
        2 * HEAD_DIM,
        dtype=attn_out.dtype,
        device=attn_out.device,
    )
    wide[..., :HEAD_DIM] = attn_out
    strided = wide[..., :HEAD_DIM]
    assert strided.stride(1) != HEAD_DIM
    res = call_gems(strided, pos, csc, w16, None, n_groups, hpg, rank)
    ref = ref_dsv41_o_proj_bf16(attn_out, pos, csc, w16, n_groups, hpg, rank)
    assert_relative_close(res, ref, n_groups, rank, max_rel=5e-3)
    assert torch.equal(wide[..., :HEAD_DIM], attn_out)  # input left untouched


def test_dsv41_o_proj_hygon_bf16_split_is_deterministic_and_replays():
    module = _hygon_module()
    hpg, rank = 8, 1024
    for num_tokens, n_groups in ((1, 1), (32, 1), (32, 8)):
        plan = module._bf16_plan(num_tokens, n_groups, hpg, rank)
        assert plan[2][5] > 1, plan
        attn_out, pos, csc, w, ws = make_inputs(num_tokens, n_groups, hpg, rank)
        w16 = _as_bf16_weight(w, ws, n_groups, rank)
        ref = call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank)
        for _ in range(50):
            assert torch.equal(
                call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank), ref
            )
        counters = module._tile_counters(
            torch.cuda.current_stream(attn_out.device), attn_out.device
        )
        assert counters.sum().item() == 0
        out = torch.empty_like(ref)
        call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call_gems(attn_out, pos, csc, w16, None, n_groups, hpg, rank, out=out)
        for _ in range(10):
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, ref)


@pytest.mark.parametrize("num_tokens", [1, 16, 33, 128])
@pytest.mark.parametrize("n_groups", [1, 8])
def test_dsv41_o_proj_hygon_paths_agree(
    num_tokens, n_groups, monkeypatch, clean_call_plans
):
    """The fused and two-kernel paths quantize identically."""
    module = _hygon_module()
    hpg, rank = 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(num_tokens, n_groups, hpg, rank)
    plans = {
        "fused": ("fused", 16, 128, 2, 4),
        "two": ("two", (1, 4, 1), (32, 128, 4)),
    }
    results = {}
    for name, plan in plans.items():
        monkeypatch.setattr(module, "_plan", lambda *args, plan=plan: plan)
        module._call_plan.cache_clear()
        results[name] = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    assert_relative_close(
        results["fused"], results["two"].float(), n_groups, rank, max_rel=2e-3
    )


def test_dsv41_o_proj_hygon_split_k_is_deterministic():
    """The last program of a tile sums the split parts in a fixed order."""
    module = _hygon_module()
    for num_tokens, n_groups in ((1, 1), (32, 1), (1, 8), (128, 1)):
        plan = module._plan(num_tokens, n_groups, 8, 1024)
        assert plan[0] == "fused" and plan[3] > 1, plan
        attn_out, pos, csc, w, ws = make_inputs(num_tokens, n_groups, 8, 1024)
        ref = call_gems(attn_out, pos, csc, w, ws, n_groups, 8, 1024)
        for _ in range(100):
            res = call_gems(attn_out, pos, csc, w, ws, n_groups, 8, 1024)
            assert torch.equal(res, ref)
        counters = module._tile_counters(
            torch.cuda.current_stream(attn_out.device), attn_out.device
        )
        assert counters.sum().item() == 0  # every tile handed its counter back


def test_dsv41_o_proj_hygon_cudagraph_replay():
    n_groups, hpg, rank = 1, 8, 1024
    for num_tokens in (32, 300):  # fused split-K, then two kernels
        attn_out, pos, csc, w, ws = make_inputs(num_tokens, n_groups, hpg, rank)
        ref = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
        out = torch.empty_like(ref)
        call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank, out=out)
        for _ in range(20):
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, ref)


def test_dsv41_o_proj_hygon_weight_cache_follows_updates():
    n_groups, hpg, rank = 8, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(4, n_groups, hpg, rank)
    first = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    cached = w._flaggems_dsv41_o_proj_int8[1]
    call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    assert w._flaggems_dsv41_o_proj_int8[1] is cached
    ws.mul_(2.0)  # in place: the cached INT8 copy must be rebuilt
    second = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    assert w._flaggems_dsv41_o_proj_int8[1] is not cached
    assert torch.equal(second, first * 2)


def test_dsv41_o_proj_hygon_int32_positions_and_layouts():
    n_groups, hpg, rank = 8, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(40, n_groups, hpg, rank, pad_heads=4)
    ref = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    res = call_gems(attn_out, pos.to(torch.int32), csc, w, ws, n_groups, hpg, rank)
    assert torch.equal(res, ref)
    w3 = w.view(n_groups, rank, -1)
    ws3 = ws.view(n_groups, rank // QUANT_BLOCK, -1)
    out = torch.empty_like(ref)
    res = call_gems(attn_out, pos, csc, w3, ws3, n_groups, hpg, rank, out=out)
    assert res is out and torch.equal(out, ref)
    seen = []

    def wo_b(flat):
        seen.append(flat.shape)
        return flat[:, :128]

    res = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank, wo_b_proj=wo_b)
    assert seen == [(40, n_groups * rank)] and res.shape == (40, 128)
    empty = call_gems(attn_out[:0], pos[:0], csc, w, ws, n_groups, hpg, rank)
    assert empty.shape == (0, n_groups * rank)


def test_dsv41_o_proj_hygon_rejects_unsupported():
    n_groups, hpg, rank = 2, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(4, n_groups, hpg, rank)
    w16 = _as_bf16_weight(w, ws, n_groups, rank)
    with pytest.raises(ValueError):  # BF16 wo_a takes no scale
        call_gems(attn_out, pos, csc, w16, ws, n_groups, hpg, rank)
    with pytest.raises(NotImplementedError):  # FP8 wo_a needs its scale
        call_gems(attn_out, pos, csc, w, None, n_groups, hpg, rank)
    with pytest.raises(NotImplementedError):
        call_gems(attn_out, pos, csc, w16.half(), None, n_groups, hpg, rank)
    with pytest.raises(NotImplementedError):
        call_gems(attn_out.half(), pos, csc, w, ws, n_groups, hpg, rank)
    with pytest.raises(NotImplementedError):
        call_gems(
            attn_out, pos, csc, w, ws, n_groups, hpg, rank, nope_dim=480, rope_dim=32
        )


def test_dsv41_o_proj_hygon_call_cache_hits_and_values_follow_inputs():
    """Checks and launch parameters are cached per input signature; values are not."""
    module = _hygon_module()
    n_groups, hpg, rank = 8, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(40, n_groups, hpg, rank)
    first = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    hits = module._call_plan.cache_info().hits
    other_pos = torch.roll(pos, 1)  # same signature, different values
    second = call_gems(attn_out, other_pos, csc, w, ws, n_groups, hpg, rank)
    assert module._call_plan.cache_info().hits == hits + 1
    assert not torch.equal(first, second)
    w3 = _dequant_2d(w, ws, n_groups, rank)
    ref = _hygon_ref(attn_out, other_pos, csc, w3, n_groups, hpg, rank)
    assert_relative_close(second, ref, n_groups, rank, max_rel=HYGON_MAX_REL_ERR)
    attn_out.mul_(0.5)  # new values in the same buffer
    third = call_gems(attn_out, other_pos, csc, w, ws, n_groups, hpg, rank)
    assert module._call_plan.cache_info().hits == hits + 2
    ref = _hygon_ref(attn_out, other_pos, csc, w3, n_groups, hpg, rank)
    assert_relative_close(third, ref, n_groups, rank, max_rel=HYGON_MAX_REL_ERR)


def test_dsv41_o_proj_hygon_alignment_and_bad_inputs_after_caching():
    """Pointer alignment selects its own compiled kernel, and a cached good signature
    never lets a bad call through."""
    n_groups, hpg, rank = 8, 8, 1024
    attn_out, pos, csc, w, ws = make_inputs(40, n_groups, hpg, rank)
    ref = call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank)
    padded = torch.zeros(pos.numel() + 1, dtype=pos.dtype, device=pos.device)
    padded[1:] = pos
    assert padded[1:].data_ptr() % 16 != 0  # int64, one element in: 8 bytes off
    assert torch.equal(
        call_gems(attn_out, padded[1:], csc, w, ws, n_groups, hpg, rank), ref
    )
    assert torch.equal(call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank), ref)
    with pytest.raises(ValueError):  # positions dtype
        call_gems(attn_out, pos.to(torch.float32), csc, w, ws, n_groups, hpg, rank)
    with pytest.raises(ValueError):  # positions length
        call_gems(attn_out, pos[:-1], csc, w, ws, n_groups, hpg, rank)
    with pytest.raises(ValueError):  # out has the wrong shape
        bad = torch.empty(3, 3, dtype=torch.bfloat16, device=pos.device)
        call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank, out=bad)
    with pytest.raises(ValueError):  # weight scale of the wrong shape
        call_gems(attn_out, pos, csc, w, ws[:-1], n_groups, hpg, rank)
    with pytest.raises(ValueError):  # non-contiguous weight
        call_gems(attn_out, pos, csc, w.t().contiguous().t(), ws, n_groups, hpg, rank)
    assert torch.equal(call_gems(attn_out, pos, csc, w, ws, n_groups, hpg, rank), ref)


@pytest.mark.parametrize("num_tokens", [1, 16, 33, 128, 512])
@pytest.mark.parametrize("n_groups, hpg, rank", [(1, 8, 1024), (8, 8, 1024)])
@pytest.mark.parametrize("weight_dtype", ["fp8", "bf16"])
def test_dsv41_o_proj_metax_accuracy(num_tokens, n_groups, hpg, rank, weight_dtype):
    attn, pos, cache, weight, scale = make_inputs(
        num_tokens, n_groups, hpg, rank, pad_heads=4
    )
    if weight_dtype == "bf16":
        weight = _as_bf16_weight(weight, scale, n_groups, rank)
        scale = None
        ref = ref_dsv41_o_proj_bf16(attn, pos, cache, weight, n_groups, hpg, rank)
    else:
        ref = ref_dsv41_o_proj(
            attn,
            pos,
            cache,
            weight.view(n_groups, rank, -1),
            scale.view(n_groups, rank // QUANT_BLOCK, -1),
            n_groups,
            hpg,
            rank,
        )
    out = torch.empty_like(ref, dtype=torch.bfloat16)
    result = call_gems(
        attn,
        pos,
        cache,
        weight,
        scale,
        n_groups,
        hpg,
        rank,
        out=out,
        wo_b_proj=lambda z: (z, z[:, :1]),
    )
    assert result[0] is out
    assert torch.equal(result[1], out[:, :1])
    assert_relative_close(
        out, ref, n_groups, rank, max_rel=0.025 if scale is not None else 0.005
    )


def test_dsv41_o_proj_metax_cache_updates_and_empty():
    from flaggems_vllm.runtime.backend._metax.ops.dsv41_o_proj import dsv41_o_proj

    assert flaggems_vllm.dsv41_o_proj is dsv41_o_proj
    groups, hpg, rank = 1, 8, 128
    attn, pos, cache, weight, scale = make_inputs(2, groups, hpg, rank)
    weight = weight.view(groups, rank, -1)
    scale = scale.view(groups, rank // QUANT_BLOCK, -1)
    args = (attn, pos, cache, weight, scale, groups, hpg, rank)
    original = call_gems(*args)
    torch.testing.assert_close(call_gems(*args), original, rtol=0, atol=0)
    scale.mul_(2)
    torch.testing.assert_close(call_gems(*args), original * 2, rtol=0, atol=0)
    out = torch.empty((0, groups * rank), dtype=torch.bfloat16, device=attn.device)
    empty_args = (attn[:0], pos[:0], *args[2:])
    assert call_gems(*empty_args, out=out, wo_b_proj=lambda z: (z,))[0] is out


@pytest.mark.parametrize("num_tokens, groups", [(512, 8), (1024, 16)])
def test_dsv41_o_proj_metax_bf16_prefill(num_tokens, groups):
    hpg, rank = 8, 1024
    device = flaggems_vllm.device
    generator = torch.Generator(device=device).manual_seed(0)
    attn = torch.randn(
        num_tokens,
        groups * hpg + 4,
        HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    pos = torch.arange(num_tokens, dtype=torch.int32, device=device)
    cache = make_cos_sin_cache(MAX_POSITION, ROPE_DIM, device=device)
    weight = torch.randn(
        groups,
        rank,
        hpg * HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    expected = ref_dsv41_o_proj_bf16(attn, pos, cache, weight, groups, hpg, rank)
    actual = call_gems(attn, pos, cache, weight, None, groups, hpg, rank)
    assert_relative_close(actual, expected, groups, rank, max_rel=0.005)
