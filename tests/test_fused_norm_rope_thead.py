# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Accuracy tests for the T-Head PPU ``flaggems_vllm.fused_norm_rope``.

The reference math is the same torch decomposition the vLLM DeepSeek-V3.2
fused-kernel tests use. Inputs live on the PPU; references are recomputed on
the CPU in float32 so the comparison does not depend on a second PPU kernel.
The PPU specialization writes FP8 caches as ``uint8`` (the backend cannot
lower ``float8_e4m3fn``), so the cache checks compare byte encodings.
"""

from typing import NamedTuple

import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE

_DEVICE_AVAILABLE = torch.cuda.is_available()

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
EPS = 1e-6
MAX_POS = 8192

pytestmark = [
    pytest.mark.fused_norm_rope,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "thead" or not _DEVICE_AVAILABLE,
        reason="fused_norm_rope PPU path requires an available T-Head PPU",
    ),
]


class ModelConfig(NamedTuple):
    q_lora: int
    kv_lora: int
    rope_dim: int
    index_head_dim: int


MODEL_CONFIGS = [
    ModelConfig(2048, 512, 64, 128),  # GLM-5.2
    ModelConfig(1536, 512, 64, 128),  # DeepSeek-V3.2
]
MODEL_IDS = ["glm5.2", "dsv3.2"]
NUM_TOKENS = [1, 17] if QUICK_MODE else [1, 4, 17, 512]


# ── reference helpers (CPU, float32) ─────────────────────────────────────────


def make_cos_sin(max_pos: int, rot_dim: int, device) -> torch.Tensor:
    half = rot_dim // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
    )
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    ms = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(ms + EPS) * w.float()


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
    return (xf - mean) * torch.rsqrt(var + EPS) * w.float() + b.float()


def rope(
    x: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor, interleave: bool
) -> torch.Tensor:
    rot = cos_sin.shape[-1]
    half = rot // 2
    cs = cos_sin[pos.long()]
    cos, sin = cs[..., :half], cs[..., half:]
    out = x.float().clone()
    r = out[..., :rot]
    if interleave:
        x1, x2 = r[..., 0::2].clone(), r[..., 1::2].clone()
        r[..., 0::2] = x1 * cos - x2 * sin
        r[..., 1::2] = x2 * cos + x1 * sin
    else:
        x1, x2 = r[..., :half].clone(), r[..., half:].clone()
        r[..., :half] = x1 * cos - x2 * sin
        r[..., half:] = x2 * cos + x1 * sin
    return out


def ue8m0_quant(vals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = vals.float().abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax, min=1e-4) / FP8_MAX
    scale = torch.exp2(torch.ceil(torch.log2(scale)))
    q = (vals.float() / scale).to(FP8)
    return q, scale.squeeze(-1)


def _cpu(t: torch.Tensor) -> torch.Tensor:
    return t.detach().float().cpu()


def _fp8_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    def key(t):
        u = t.contiguous().view(torch.uint8).to(torch.int64)
        return torch.where(u >= 0x80, 0xFF - u, u + 0x80)

    return int((key(a) - key(b)).abs().max().item())


def assert_bf16(got: torch.Tensor, ref_fp32: torch.Tensor, msg: str):
    torch.testing.assert_close(
        _cpu(got), _cpu(ref_fp32), rtol=1e-2, atol=1e-2, msg=lambda m: f"{msg}: {m}"
    )


def assert_fp8(got: torch.Tensor, ref: torch.Tensor, msg: str):
    assert _fp8_ulp(got, ref) <= 1, f"{msg}: >1 fp8 ULP"


def _indexer_cache_views(cache: torch.Tensor, block_size: int, head_dim: int):
    flat = cache.reshape(-1)
    vals = flat[: block_size * head_dim].view(FP8).view(block_size, head_dim)
    scales = flat[block_size * head_dim :].view(torch.float32)
    return vals, scales


# ── case construction ────────────────────────────────────────────────────────


def _build_case(
    cfg: ModelConfig,
    num_tokens: int,
    *,
    mla_dtype: str = "bfloat16",
    has_indexer: bool = True,
    index_interleave: bool = True,
    slot_is_negative: bool = False,
    with_outputs: bool = False,
    seed: int = 0,
):
    torch.manual_seed(seed)
    dev = flaggems_vllm.device
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64) % MAX_POS

    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    if has_indexer:
        ik = torch.randn(
            num_tokens, cfg.index_head_dim, device=dev, dtype=torch.bfloat16
        )
        ikw = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
        ikb = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    else:
        ik = ikw = ikb = None

    mla_cos_sin = make_cos_sin(MAX_POS, cfg.rope_dim, dev)
    idx_cos_sin = make_cos_sin(MAX_POS, cfg.rope_dim, dev)

    block_size = MAX_POS
    mla_dim = cfg.kv_lora + cfg.rope_dim
    fp8_mla = mla_dtype == "fp8"
    if fp8_mla:
        mla_cache = torch.zeros(1, block_size, mla_dim, device=dev, dtype=torch.uint8)
        mla_k_scale = torch.tensor([0.3], device=dev, dtype=torch.float32)
    else:
        mla_cache = torch.zeros(
            1, block_size, mla_dim, device=dev, dtype=torch.bfloat16
        )
        mla_k_scale = None
    idx_row = cfg.index_head_dim + cfg.index_head_dim // 128 * 4
    if has_indexer:
        idx_cache = torch.zeros(1, block_size, idx_row, device=dev, dtype=torch.uint8)
    else:
        idx_cache = None
    slot = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    if slot_is_negative:
        slot = torch.full_like(slot, -1)
    topk = torch.full((num_tokens, 2048), 7, device=dev, dtype=torch.int32)

    return {
        "pos": pos,
        "q_c": q_c,
        "kv_c": kv_c,
        "k_pe": k_pe,
        "qw": qw,
        "kvw": kvw,
        "ik": ik,
        "ikw": ikw,
        "ikb": ikb,
        "mla_cos_sin": mla_cos_sin,
        "idx_cos_sin": idx_cos_sin,
        "mla_cache": mla_cache,
        "mla_k_scale": mla_k_scale,
        "idx_cache": idx_cache,
        "slot": slot,
        "topk": topk,
        "idx_row": idx_row,
        "block_size": block_size,
        "mla_dtype": mla_dtype,
        "has_indexer": has_indexer,
        "index_interleave": index_interleave,
        "outputs": {
            "q_c_out": torch.empty_like(q_c) if with_outputs else None,
            "kv_c_out": torch.empty_like(kv_c) if with_outputs else None,
            "k_pe_out": torch.empty_like(k_pe) if with_outputs else None,
            "index_k_out": (
                torch.empty_like(ik) if (with_outputs and ik is not None) else None
            ),
        },
    }


def _call_case(case):
    out = case["outputs"]
    return flaggems_vllm.fused_norm_rope(
        case["pos"],
        case["q_c"],
        case["qw"],
        EPS,
        case["kv_c"],
        case["kvw"],
        EPS,
        case["k_pe"],
        case["mla_cos_sin"],
        case["ik"],
        case["ikw"],
        case["ikb"],
        EPS,
        case["idx_cos_sin"],
        case["topk"],
        slot_mapping=(
            case["slot"]
            if case["idx_cache"] is not None or case["mla_cache"] is not None
            else None
        ),
        indexer_k_cache=case["idx_cache"],
        mla_kv_cache=case["mla_cache"],
        mla_kv_cache_dtype=case["mla_dtype"],
        mla_k_scale=case["mla_k_scale"],
        has_indexer=case["has_indexer"],
        index_rope_interleave=case["index_interleave"],
        q_c_out=out["q_c_out"],
        kv_c_out=out["kv_c_out"],
        k_pe_out=out["k_pe_out"],
        index_k_out=out["index_k_out"],
    )


# ── accuracy ─────────────────────────────────────────────────────────────────


def _verify_main_case(case, cfg, num_tokens, mla_dtype, index_interleave):
    q_out = _call_case(case)

    assert_bf16(q_out, rms_norm(case["q_c"].cpu(), case["qw"].cpu()), "q_c rmsnorm")

    kv_ref = rms_norm(case["kv_c"].cpu(), case["kvw"].cpu())
    kpe_ref = rope(
        case["k_pe"].cpu(), case["pos"].cpu(), case["mla_cos_sin"].cpu(), True
    )
    if mla_dtype == "fp8":
        cache = case["mla_cache"][0, :num_tokens].cpu().view(FP8)
        scale = case["mla_k_scale"].item()
        assert_fp8(cache[:, : cfg.kv_lora], (kv_ref / scale).to(FP8), "MLA kv fp8")
        assert_fp8(cache[:, cfg.kv_lora :], (kpe_ref / scale).to(FP8), "MLA k_pe fp8")
    else:
        cache = case["mla_cache"][0, :num_tokens]
        assert_bf16(cache[:, : cfg.kv_lora], kv_ref, "MLA kv bf16")
        assert_bf16(cache[:, cfg.kv_lora :], kpe_ref, "MLA k_pe bf16")

    ik_ref = layer_norm(case["ik"].cpu(), case["ikw"].cpu(), case["ikb"].cpu())
    ik_ref = rope(
        ik_ref, case["pos"].cpu(), case["idx_cos_sin"].cpu(), index_interleave
    )
    q_ref, s_ref = ue8m0_quant(ik_ref)
    vals, scales = _indexer_cache_views(
        case["idx_cache"][0].cpu(), case["block_size"], cfg.index_head_dim
    )
    assert_fp8(vals[:num_tokens], q_ref, "indexer-K fp8")
    torch.testing.assert_close(scales[:num_tokens], s_ref, rtol=0, atol=0)

    assert (case["topk"] == -1).all().item(), "topk buffer not cleared on indexer layer"


@pytest.mark.fused_norm_rope
@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("index_interleave", [True, False])
@pytest.mark.parametrize("mla_dtype", ["bfloat16", "fp8"])
def test_fused_norm_rope(num_tokens, index_interleave, mla_dtype, cfg):
    case = _build_case(
        cfg, num_tokens, mla_dtype=mla_dtype, index_interleave=index_interleave
    )
    _verify_main_case(case, cfg, num_tokens, mla_dtype, index_interleave)


@pytest.mark.fused_norm_rope
@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_fused_norm_rope_no_indexer(num_tokens, cfg):
    case = _build_case(cfg, num_tokens, has_indexer=False)
    q_out = _call_case(case)

    assert_bf16(q_out, rms_norm(case["q_c"].cpu(), case["qw"].cpu()), "q norm")
    cache = case["mla_cache"][0, :num_tokens]
    assert_bf16(
        cache[:, : cfg.kv_lora],
        rms_norm(case["kv_c"].cpu(), case["kvw"].cpu()),
        "MLA kv",
    )
    assert_bf16(
        cache[:, cfg.kv_lora :],
        rope(case["k_pe"].cpu(), case["pos"].cpu(), case["mla_cos_sin"].cpu(), True),
        "MLA k_pe",
    )
    assert (case["topk"] == 7).all().item(), "topk buffer should be untouched"


@pytest.mark.fused_norm_rope
@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("has_indexer", [False, True])
def test_fused_norm_rope_materializes_outputs(has_indexer, cfg):
    num_tokens = 17
    case = _build_case(
        cfg,
        num_tokens,
        has_indexer=has_indexer,
        slot_is_negative=True,
        with_outputs=True,
        seed=6,
    )
    # vLLM skips the indexer program entirely when the MLA slot is negative.
    case["outputs"]["index_k_out"] = None
    q_out = _call_case(case)
    out = case["outputs"]

    assert q_out.data_ptr() == out["q_c_out"].data_ptr()
    assert_bf16(q_out, rms_norm(case["q_c"].cpu(), case["qw"].cpu()), "PCP q norm")
    assert_bf16(
        out["kv_c_out"], rms_norm(case["kv_c"].cpu(), case["kvw"].cpu()), "PCP kv"
    )
    assert_bf16(
        out["k_pe_out"],
        rope(case["k_pe"].cpu(), case["pos"].cpu(), case["mla_cos_sin"].cpu(), True),
        "PCP k_pe",
    )
    assert not case["mla_cache"].any().item(), "non-owner rank wrote the MLA cache"
    if case["idx_cache"] is not None:
        assert not case["idx_cache"].any().item(), "non-owner wrote the indexer cache"
    if has_indexer:
        assert (case["topk"] == -1).all().item(), "topk not cleared on non-owner rank"
    else:
        assert (case["topk"] == 7).all().item(), "topk should be untouched"


@pytest.mark.fused_norm_rope
@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("has_indexer", [False, True])
def test_fused_norm_rope_materializes_without_caches(has_indexer, cfg):
    num_tokens = 17
    case = _build_case(cfg, num_tokens, has_indexer=has_indexer, with_outputs=True)
    out = case["outputs"]
    q_out = flaggems_vllm.fused_norm_rope(
        case["pos"],
        case["q_c"],
        case["qw"],
        EPS,
        case["kv_c"],
        case["kvw"],
        EPS,
        case["k_pe"],
        case["mla_cos_sin"],
        case["ik"],
        case["ikw"],
        case["ikb"],
        EPS,
        case["idx_cos_sin"],
        case["topk"],
        has_indexer=has_indexer,
        index_rope_interleave=True,
        q_c_out=out["q_c_out"],
        kv_c_out=out["kv_c_out"],
        k_pe_out=out["k_pe_out"],
        index_k_out=out["index_k_out"],
    )
    assert q_out.data_ptr() == out["q_c_out"].data_ptr()
    assert_bf16(q_out, rms_norm(case["q_c"].cpu(), case["qw"].cpu()), "PCP q norm")
    assert_bf16(
        out["kv_c_out"], rms_norm(case["kv_c"].cpu(), case["kvw"].cpu()), "PCP kv"
    )
    assert_bf16(
        out["k_pe_out"],
        rope(case["k_pe"].cpu(), case["pos"].cpu(), case["mla_cos_sin"].cpu(), True),
        "PCP k_pe",
    )
    if has_indexer:
        ref = rope(
            layer_norm(case["ik"].cpu(), case["ikw"].cpu(), case["ikb"].cpu()),
            case["pos"].cpu(),
            case["idx_cos_sin"].cpu(),
            True,
        )
        assert_bf16(out["index_k_out"], ref, "PCP indexer-K")


@pytest.mark.fused_norm_rope
@pytest.mark.parametrize("cfg", MODEL_CONFIGS, ids=MODEL_IDS)
@pytest.mark.parametrize("num_tokens", [1, 17] if QUICK_MODE else [1, 17, 512])
def test_fused_norm_rope_ds_mla(num_tokens, cfg):
    case = _build_case(cfg, num_tokens, has_indexer=False, seed=5)
    mla_cache = torch.zeros(
        1, MAX_POS, 656, device=flaggems_vllm.device, dtype=torch.uint8
    )

    flaggems_vllm.fused_norm_rope(
        case["pos"],
        case["q_c"],
        case["qw"],
        EPS,
        case["kv_c"],
        case["kvw"],
        EPS,
        case["k_pe"],
        case["mla_cos_sin"],
        None,
        None,
        None,
        EPS,
        None,
        case["topk"],
        slot_mapping=case["slot"],
        indexer_k_cache=None,
        mla_kv_cache=mla_cache,
        mla_kv_cache_dtype="fp8_ds_mla",
        mla_k_scale=None,
        has_indexer=False,
    )

    kv_ref = rms_norm(case["kv_c"].cpu(), case["kvw"].cpu())
    kpe_ref = rope(
        case["k_pe"].cpu(), case["pos"].cpu(), case["mla_cos_sin"].cpu(), True
    )
    tiles = kv_ref.view(num_tokens, 4, 128)
    ref_scale = torch.clamp(tiles.abs().amax(dim=-1) / FP8_MAX, min=1e-4)
    ref_scale = torch.exp2(torch.ceil(torch.log2(ref_scale)))
    ref_nope = (tiles / ref_scale[..., None]).reshape(num_tokens, cfg.kv_lora).to(FP8)

    cache = mla_cache[0, :num_tokens].cpu()
    nope = cache[:, : cfg.kv_lora].view(FP8)
    scales = cache.view(torch.float32)[:, cfg.kv_lora // 4 : cfg.kv_lora // 4 + 4]
    rope_off = cfg.kv_lora // 2 + 8
    rope_vals = cache.view(torch.bfloat16)[:, rope_off : rope_off + cfg.rope_dim]

    torch.testing.assert_close(scales, ref_scale, rtol=0, atol=0)
    assert_fp8(nope, ref_nope, "ds_mla NoPE fp8")
    assert_bf16(rope_vals, kpe_ref, "ds_mla RoPE bf16")
    assert (case["topk"] == 7).all().item(), "topk buffer should be untouched"


@pytest.mark.fused_norm_rope
def test_fused_norm_rope_packed_indexer_block_stride():
    """Indexer writes use their HMA block stride and independent slot map."""
    cfg = MODEL_CONFIGS[1]
    dev = flaggems_vllm.device
    num_tokens = block_size = 2
    torch.manual_seed(7)
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    ik = torch.randn(num_tokens, cfg.index_head_dim, device=dev, dtype=torch.bfloat16)
    ikw = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    ikb = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    cos_sin = make_cos_sin(32, cfg.rope_dim, dev)

    idx_row = cfg.index_head_dim + cfg.index_head_dim // 128 * 4
    packed_block_stride = block_size * idx_row + 64
    backing = torch.zeros(2 * packed_block_stride, device=dev, dtype=torch.uint8)
    idx_cache = torch.as_strided(
        backing, (2, block_size, idx_row), (packed_block_stride, idx_row, 1)
    )
    mla_cache = torch.zeros(
        1, block_size, cfg.kv_lora + cfg.rope_dim, device=dev, dtype=torch.bfloat16
    )
    topk = torch.zeros(num_tokens, 8, device=dev, dtype=torch.int32)

    flaggems_vllm.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        cos_sin,
        topk,
        slot_mapping=torch.arange(num_tokens, device=dev, dtype=torch.int64),
        indexer_slot_mapping=torch.arange(
            block_size, block_size + num_tokens, device=dev, dtype=torch.int64
        ),
        indexer_k_cache=idx_cache,
        mla_kv_cache=mla_cache,
        has_indexer=True,
    )

    ik_ref = rope(
        layer_norm(ik.cpu(), ikw.cpu(), ikb.cpu()), pos.cpu(), cos_sin.cpu(), False
    )
    q_ref, s_ref = ue8m0_quant(ik_ref)
    packed = idx_cache[1].cpu().reshape(-1)
    values = packed[: block_size * cfg.index_head_dim].view(FP8)
    values = values.view(block_size, cfg.index_head_dim)
    scales = packed[block_size * cfg.index_head_dim :].view(torch.float32)
    assert_fp8(values, q_ref, "packed indexer-K fp8")
    torch.testing.assert_close(scales, s_ref, rtol=0, atol=0)
    assert (backing[block_size * idx_row : packed_block_stride] == 0).all().item()


@pytest.mark.fused_norm_rope
def test_fused_norm_rope_shuffled_indexer_cache():
    """The shuffled indexer layout maps each row to its permuted byte offsets."""
    cfg = MODEL_CONFIGS[1]
    dev = flaggems_vllm.device
    num_tokens = block_size = 16
    torch.manual_seed(11)
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)
    q_c = torch.randn(num_tokens, cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kv_c = torch.randn(num_tokens, cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_tokens, cfg.rope_dim, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(cfg.q_lora, device=dev, dtype=torch.bfloat16)
    kvw = torch.randn(cfg.kv_lora, device=dev, dtype=torch.bfloat16)
    ik = torch.randn(num_tokens, cfg.index_head_dim, device=dev, dtype=torch.bfloat16)
    ikw = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    ikb = torch.randn(cfg.index_head_dim, device=dev, dtype=torch.float32)
    cos_sin = make_cos_sin(32, cfg.rope_dim, dev)
    idx_row = cfg.index_head_dim + 4
    idx_cache = torch.zeros(1, block_size, idx_row, device=dev, dtype=torch.uint8)
    mla_cache = torch.zeros(
        1, block_size, cfg.kv_lora + cfg.rope_dim, device=dev, dtype=torch.bfloat16
    )
    topk = torch.zeros(num_tokens, 8, device=dev, dtype=torch.int32)

    flaggems_vllm.fused_norm_rope(
        pos,
        q_c,
        qw,
        EPS,
        kv_c,
        kvw,
        EPS,
        k_pe,
        cos_sin,
        ik,
        ikw,
        ikb,
        EPS,
        cos_sin,
        topk,
        slot_mapping=torch.arange(num_tokens, device=dev, dtype=torch.int64),
        indexer_k_cache=idx_cache,
        mla_kv_cache=mla_cache,
        indexer_cache_shuffled=True,
        has_indexer=True,
    )

    ik_ref = rope(
        layer_norm(ik.cpu(), ikw.cpu(), ikb.cpu()), pos.cpu(), cos_sin.cpu(), False
    )
    q_ref, s_ref = ue8m0_quant(ik_ref)
    flat = idx_cache[0].cpu().reshape(-1)
    head_dim = cfg.index_head_dim
    block_tile, head_tile = 16, 16
    offs = torch.arange(head_dim)
    row = torch.arange(block_size)[:, None]
    value_off = (
        (row // block_tile) * block_tile * head_dim
        + (row % block_tile) * head_tile
        + (offs[None, :] // head_tile) * block_tile * head_tile
        + (offs[None, :] % head_tile)
    )
    got = flat[value_off.reshape(-1)].view(FP8).view(block_size, head_dim)
    assert_fp8(got, q_ref, "shuffled indexer-K fp8")
    scales = flat[block_size * head_dim :].view(torch.float32)
    torch.testing.assert_close(scales, s_ref, rtol=0, atol=0)


@pytest.mark.fused_norm_rope
def test_fused_norm_rope_empty_and_unsupported():
    cfg = MODEL_CONFIGS[1]
    case = _build_case(cfg, 0)
    q_out = _call_case(case)
    assert q_out.shape == (0, cfg.q_lora)

    case = _build_case(cfg, 4)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.fused_norm_rope(
            case["pos"],
            case["q_c"],
            case["qw"],
            EPS,
            case["kv_c"],
            case["kvw"],
            EPS,
            case["k_pe"],
            case["mla_cos_sin"],
            case["ik"],
            case["ikw"],
            case["ikb"],
            EPS,
            case["idx_cos_sin"],
            case["topk"],
            slot_mapping=case["slot"],
            mla_kv_cache=case["mla_cache"],
            mla_kv_cache_dtype="nvfp4_ds_mla",
        )
