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


"""DeepSeek V4.1 grouped output projection on T-Head PPU-ZW810E.

The PPU target has no native E4M3 dot. Decode and short batches widen the
E4M3 payload to FP16 and apply FP32 scales to 128-wide partial products.
Prefill applies the same E4M3 quantizer and folds both operands' scales into
BF16 tiles before the FP32-accumulating product. Only decoded model weights
are reusable. The BF16 weight path keeps the activation unquantized.
"""

import logging
import weakref
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

from flaggems_vllm.ops.dsv41_o_proj import _as_grouped_weight, _bf16_o_proj
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

logger = logging.getLogger(__name__)


if has_triton_tle_attrs(("load",)):
    import triton.experimental.tle.language as tle
else:
    tle = None

_WEIGHT_CACHE = WeakTensorKeyDictionary()
_SHORT_CACHE = WeakTensorKeyDictionary()


def dsv41_o_proj(
    attn_out,
    positions,
    cos_sin_cache,
    wo_a_weight,
    wo_a_weight_scale,
    *,
    n_groups,
    heads_per_group,
    o_lora_rank,
    nope_dim=448,
    rope_dim=64,
    out=None,
    wo_b_proj=None,
):
    """Inverse GPT-J RoPE, optional per-128 E4M3 quantization and grouped wo_a."""
    logger.debug("GEMS_THEAD DSV41_O_PROJ")
    device = attn_out.device
    if device.type != "cuda":
        raise NotImplementedError("the T-Head projection requires a PPU tensor")
    if (nope_dim, rope_dim) != (448, 64):
        raise NotImplementedError("dsv41_o_proj requires 448 non-RoPE and 64 RoPE dims")
    if min(n_groups, heads_per_group, o_lora_rank) <= 0 or o_lora_rank % 128:
        raise ValueError("group dimensions must be positive and rank a multiple of 128")
    heads = n_groups * heads_per_group
    if attn_out.ndim != 3 or attn_out.shape[2] != 512 or attn_out.shape[1] < heads:
        raise ValueError("expected [tokens, padded_heads, 512] with enough live heads")
    if attn_out.dtype != torch.bfloat16 or attn_out.stride(2) != 1:
        raise NotImplementedError("attention must be BF16 with contiguous features")
    tokens = attn_out.shape[0]
    if (
        positions.shape != (tokens,)
        or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
    ):
        raise ValueError("positions must be a contiguous integer vector of length T")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != 64
        or (tokens and not cos_sin_cache.shape[0])
        or cos_sin_cache.stride(1) != 1
        or cos_sin_cache.dtype != torch.float32
    ):
        raise ValueError("expected an FP32 [positions, 64] cache with unit last stride")
    inputs = (attn_out, positions, cos_sin_cache, wo_a_weight)
    if wo_a_weight.dtype == torch.bfloat16:
        if wo_a_weight_scale is not None:
            raise ValueError("a BF16 wo_a takes no weight_scale")
    elif wo_a_weight.dtype == torch.float8_e4m3fn:
        if wo_a_weight_scale is None or wo_a_weight_scale.dtype != torch.float32:
            raise NotImplementedError("an E4M3 wo_a requires FP32 128x128 block scales")
        inputs += (wo_a_weight_scale,)
    else:
        raise NotImplementedError("wo_a must use BF16 or FP8 E4M3")
    if any(x.device != device for x in inputs):
        raise ValueError("all inputs must be on the same device")
    if any(x.requires_grad for x in inputs) or (out is not None and out.requires_grad):
        raise NotImplementedError("dsv41_o_proj does not support autograd")
    if any(not x.is_contiguous() for x in inputs[3:]):
        raise ValueError("wo_a weight and scale must be contiguous")
    w, ws = _as_grouped_weight(
        wo_a_weight, wo_a_weight_scale, n_groups, o_lora_rank, heads_per_group * 512
    )
    if wo_b_proj is not None and not callable(wo_b_proj):
        raise TypeError("wo_b_proj must be callable")
    shape = (tokens, n_groups * o_lora_rank)
    if out is None:
        out = torch.empty(shape, device=device, dtype=torch.bfloat16)
    else:
        if (
            out.shape != shape
            or out.dtype != torch.bfloat16
            or out.device != device
            or not out.is_contiguous()
        ):
            raise ValueError(f"out must be contiguous {shape} BF16 on {device}")
        if tokens and any(torch._C._overlaps(out, x) for x in inputs):
            raise ValueError("out must not share storage with any input")
    if tokens:
        o = attn_out if heads == attn_out.shape[1] else attn_out[:, :heads]
        context = (
            nullcontext()
            if torch.cuda.current_device() == device.index
            else torch.cuda.device(device)
        )
        with context:
            if ws is None:
                z = out.view(tokens, n_groups, o_lora_rank).transpose(0, 1)
                _bf16_o_proj(o, positions, cos_sin_cache, w, z, nope_dim, rope_dim)
            else:
                _fp8_o_proj(
                    o,
                    positions,
                    cos_sin_cache,
                    w,
                    ws,
                    out,
                    wo_a_weight,
                    wo_a_weight_scale,
                )
    return out if wo_b_proj is None else wo_b_proj(out)


def _weight_key(weight, owner, scale_owner, transpose):
    # Inference tensors have no mutation counter. During capture every
    # replay has to read the current model data on the capturing stream.
    if (
        owner.is_inference()
        or scale_owner.is_inference()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    return (
        owner._version,
        scale_owner._version,
        owner.data_ptr(),
        scale_owner.data_ptr(),
        weight.shape,
        weight.device,
        transpose,
        torch.cuda.current_stream().cuda_stream,
    )


def _short_weight(weight, owner, scale_owner, panels):
    # One-shot views and new parameter versions take the direct E4M3 path.
    # Pack only on reuse. The weak key is the caller's tensor, not a
    # temporary grouped view. No activations or intermediate outputs survive.
    key = _weight_key(weight, owner, scale_owner, panels)
    raw = weight.view(torch.uint8)
    if key is None:
        return raw, None
    entry = _SHORT_CACHE.get(owner)
    if entry is None or entry[0]() is not scale_owner or entry[1] != key:
        _SHORT_CACHE[owner] = (weakref.ref(scale_owner), key, None)
        return raw, None
    if entry[2] is not None:
        return entry[2]
    groups, rank, k = weight.shape
    packed = torch.empty_like(raw)
    nan_cols = torch.empty((groups, rank), device=weight.device, dtype=torch.uint8)
    _pack_short[(groups * rank,)](
        raw, packed, nan_cols, k, panels, num_warps=4, num_stages=1
    )
    _SHORT_CACHE[owner] = (entry[0], key, (packed, nan_cols))
    return packed, nan_cols


def _prepare_weight(weight, scale, owner, scale_owner, transpose):
    key = _weight_key(weight, owner, scale_owner, transpose)
    if key is not None:
        entry = _WEIGHT_CACHE.get(owner)
        if entry is not None and entry[0]() is scale_owner and entry[1] == key:
            return entry[2]

    groups, rank, k = weight.shape
    shape = (groups, k, rank) if transpose else weight.shape
    decoded = torch.empty(shape, device=weight.device, dtype=torch.bfloat16)
    _unpack_weight[(weight.numel() // 4096,)](
        weight.view(torch.uint8),
        scale,
        decoded,
        rank,
        k,
        transpose,
        num_warps=8,
        num_stages=1,
    )
    if key is not None:
        _WEIGHT_CACHE[owner] = (weakref.ref(scale_owner), key, decoded)
    return decoded


def _gemm_config(t, g, n):
    # BM, BN, BK, warps, stages. PPU-ZW810E offline tuning.
    if g >= 4 and t <= 128:
        if n % 256:
            return (64 if t <= 64 else 128), 128, 32, 4, 5
        if t <= 64:
            return 64, 256, 16, 8, 8
        return 128, 256, 32, 8, 4 if g <= 8 else 5
    if t <= 32:
        return (16 if t <= 16 else 32), 64, 64, 4, 3
    if g == 1 and t <= 128:
        return 64, 64, 64, 4, 3
    if g == 1 and t >= 1024 and n % 256 == 0:
        return 128, 256, 32, 8, 4
    if t > 128 and n % 256 == 0:
        return 64, 256, 64, 8, 3 if t % 64 == 0 else 4
    if t >= 1024:
        return 128, 64, 64, 4, 3
    if t == 128:
        return 128, 128, 32, 4, 4
    return 64, 128, 64, 4, 3


def _fp8_o_proj(o, positions, cache, weight, weight_scale, output, owner, scale_owner):
    groups, rank, k = weight.shape
    tokens = o.shape[0]
    hpg = k // 512
    decode = tokens == 1 and k == 4096
    stream_weight = (
        tokens <= 32
        and groups >= 4
        and weight.numel() < 2**31
        and weight.data_ptr() % 16 == 0
    )
    if decode or stream_weight:
        splits = 4 if groups > 8 and k == 4096 and rank == 1024 else 1
        if tokens > 1 and k == 4096 and rank == 1024:
            w, nan_cols = _short_weight(weight, owner, scale_owner, splits > 1)
        else:
            w, nan_cols = weight.view(torch.uint8), None
        xs = torch.empty(
            (groups, tokens, k // 128), device=o.device, dtype=torch.float32
        )
    else:
        # Split the 32 or 64 full 128 x 256 tiles into 40 or 80 equally
        # sized K intervals to reduce the last partial wave on ZW810E.
        stream_k = (
            k == 4096
            and rank == 1024
            and (
                (tokens == 128 and groups in (8, 16))
                or (tokens == 1024 and groups == 1 and tle is not None)
            )
        )
        transpose = stream_k or (groups >= 4 and tokens <= 128)
        w = _prepare_weight(weight, weight_scale, owner, scale_owner, transpose)
        xs = None
    dtype = torch.float16 if xs is not None else torch.bfloat16
    x = torch.empty((groups, tokens, k), device=o.device, dtype=dtype)
    _quantize[(tokens * groups * hpg,)](
        o,
        positions,
        cache,
        x,
        xs,
        tokens,
        groups,
        hpg,
        o.stride(0),
        o.stride(1),
        cache.stride(0),
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if decode:
        _decode_gemv[(rank // 2, groups)](
            x,
            xs,
            w,
            weight_scale,
            output,
            rank,
            num_warps=8,
            num_stages=1,
        )
        return
    if stream_weight:
        # On the wider projection, four independent K ranges keep enough
        # tiles in flight to cover the cost of reading the whole weight.
        partial = (
            torch.empty(
                (splits, tokens, groups, rank), dtype=torch.float32, device=o.device
            )
            if splits > 1
            else output
        )
        _short_gemm[(rank // 128 * splits, groups)](
            x,
            xs,
            w,
            weight_scale,
            partial,
            nan_cols,
            tokens,
            groups,
            rank,
            k,
            splits,
            num_warps=4,
            num_stages=3,
        )
        if splits > 1:
            _merge_short[(tokens * groups,)](
                partial,
                output,
                tokens * groups * rank,
                splits,
                nan_cols,
                groups,
                num_warps=4,
                num_stages=1,
            )
        return
    if stream_k:
        partial = torch.empty(
            (2, tokens, groups, rank), dtype=torch.float32, device=o.device
        )
        aiu = groups == 1 and x.data_ptr() % 128 == 0 and w.data_ptr() % 128 == 0
        workers = tokens // 128 * groups * 5
        _streamk_gemm[(workers,)](
            x,
            w,
            partial,
            tokens,
            groups,
            aiu,
            num_warps=8,
            num_stages=3 if aiu else (5 if groups == 16 else 4),
        )
        _merge_streamk[(tokens * groups,)](
            partial,
            output,
            output.numel(),
            num_warps=4,
            num_stages=1,
        )
        return
    bm, bn, bk, warps, stages = _gemm_config(tokens, groups, rank)
    tiles = triton.cdiv(tokens, bm) * (rank // bn)
    grid = (tiles * groups,) if transpose else (tiles, groups)
    aiu = (
        tle is not None
        and tokens > 32
        and not transpose
        and max(tokens, rank) * k < 2**31
        and x.data_ptr() % 128 == 0
        and w.data_ptr() % 128 == 0
    )
    _grouped_gemm[grid](
        x,
        w,
        output,
        tokens,
        groups,
        rank,
        k,
        bm,
        bn,
        bk,
        aiu,
        transpose,
        num_warps=warps,
        num_stages=stages,
    )


@triton.jit
def _round_e4m3(v):
    # Round once, directly from FP32. E4M3 subnormals are multiples of 2^-9.
    bits = v.to(tl.int32, bitcast=True)
    normal = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576
    sub = (v + 24576.0) - 24576.0
    return tl.where(tl.abs(v) < 0.015625, sub, normal.to(tl.float32, bitcast=True))


@triton.jit
def _quantize_blocks(v, X, XS, base, BLOCKS: tl.constexpr):
    # Positive FP32 bit patterns sort NaNs above infinity. A nonfinite
    # input therefore propagates to every column in its token and group.
    mag = tl.max(tl.abs(v).to(tl.int32, bitcast=True), 1)
    peak = mag.to(tl.float32, bitcast=True)
    scale = tl.div_rn(tl.where(peak < 1e-10, 1e-10, peak), 448.0)
    # Share one reciprocal per block, then correct the quotient using the
    # FP32 residual before rounding to E4M3. Ties must not move by one ulp.
    inv = tl.div_rn(1.0, scale)
    approx = v * inv[:, None]
    err = tl.fma(-scale[:, None], approx, v)
    q = _round_e4m3(tl.fma(err, inv[:, None], approx))
    if XS is None:
        q = q * scale[:, None]
    else:
        tl.store(XS + base + tl.arange(0, BLOCKS), scale)
    tl.store(
        X + base * 128 + tl.arange(0, BLOCKS * 128),
        tl.reshape(q, (BLOCKS * 128,)),
        cache_modifier=".cg" if XS is None else "",
    )


@libentry()
@triton.jit
def _quantize(
    O,
    Pos,
    Cache,
    X,
    XS,
    T: tl.constexpr,
    G: tl.constexpr,
    H: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SC: tl.constexpr,
):
    pid = tl.program_id(0)
    if T % 16 == 0 and G >= 4 and XS is None:
        # Group-major writes stay close together within a 16-token strip.
        t = pid // (16 * G * H) * 16 + pid // H % 16
        h = pid // (16 * H) % G * H + pid % H
    else:
        t = pid // (G * H)
        h = pid % (G * H)
    src = O + t.to(tl.int64) * ST + h.to(tl.int64) * SH
    base = (((h // H).to(tl.int64) * T + t) * H + h % H) * 4

    # Each warp handles one head. Only its final 128-wide block uses RoPE.
    prefix = tl.load(src + tl.arange(0, 256)).to(tl.float32)
    _quantize_blocks(tl.reshape(prefix, (2, 128)), X, XS, base, 2)
    col = tl.arange(0, 128)
    mid = tl.load(src + 256 + col).to(tl.float32)
    _quantize_blocks(mid[None, :], X, XS, base + 2, 1)
    tail = tl.load(src + 384 + col).to(tl.float32)
    p = tl.load(Pos + t).to(tl.int64)
    idx = p * SC + tl.maximum(col - 64, 0) // 2
    cos = tl.load(Cache + idx, col >= 64, 1.0)
    sin = tl.load(Cache + idx + 32, col >= 64, 0.0)
    even, odd = tl.split(tl.reshape(tail, (64, 2)))
    other = tl.reshape(tl.join(odd, even), (128,))
    rot = tail * cos + other * tl.where((col & 1) == 0, sin, -sin)
    v = tl.where(col >= 64, rot, tail)
    _quantize_blocks(v[None, :], X, XS, base + 3, 1)


@triton.jit
def _decode_weight(b):
    # Preserve E4M3 sign, exponent and significand in binary16. Its exponent
    # bias is eight larger, so this represents w / 256 even for subnormals.
    # Each byte's magnitude is <= 127. Adding one therefore flags only
    # the two NaN codes and cannot carry across lanes. PRMT separates the
    # signs and the magnitudes of four values into two packed FP16 pairs.
    return tl.inline_asm_elementwise(
        "{ .reg .b32 v, r, s, z<2>, d<2>;\n"
        "ppu.and.b32 v,$2,0x7f7f7f7f;\n"
        "ppu.add.u32 r,v,0x01010101;\n"
        "ppu.lop3.b32 v,v,r,0x80808080,0xf8;\n"
        "ppu.and.b32 s,$2,0x80808080;\n"
        "ppu.prmt.b32 z0,v,0,0x4140; ppu.prmt.b32 z1,v,0,0x4342;\n"
        "ppu.shl.b32 z0,z0,7; ppu.shl.b32 z1,z1,7;\n"
        "ppu.prmt.b32 d0,0,s,0x5140; ppu.prmt.b32 d1,0,s,0x7362;\n"
        "ppu.or.b32 $0,z0,d0; ppu.or.b32 $1,z1,d1; }",
        "=r,=r,r",
        [b],
        dtype=tl.float16,
        is_pure=True,
        pack=4,
    )


@libentry()
@triton.jit
def _pack_short(W, Packed, NaNCols, K: tl.constexpr, PANELS: tl.constexpr):
    # Reorder the bits in each E4M3 byte as sign, low mantissa bit, and
    # the remaining six bits. Two PRMTs then expand four bytes to FP16 pairs.
    row = tl.program_id(0)
    k = tl.arange(0, K)
    raw = tl.load(W + row * K + k).to(tl.uint32)
    packed = (raw & 128) | ((raw & 1) << 6) | ((raw & 126) >> 1)
    if PANELS:
        offset = (
            (row // 128 * (K // 128) + k // 128) * 128 * 128 + row % 128 * 128 + k % 128
        )
    else:
        offset = row * K + k
    tl.store(Packed + offset, packed.to(tl.uint8))
    # One NaN anywhere along K poisons exactly this output column, even
    # when the matching activation or scale is zero.
    tl.store(NaNCols + row, tl.max(((raw & 127) == 127).to(tl.int32), axis=0))


@triton.jit
def _decode_packed(p):
    # As in _decode_weight, finite elements represent weight / 256.
    # The per-column NaN mask is applied once after the reduction.
    return tl.inline_asm_elementwise(
        "{ .reg .b32 h, l;\n"
        "ppu.and.b32 h,$2,0xbfbfbfbf;\n"
        "ppu.shl.b32 l,$2,1; ppu.and.b32 l,l,0x80808080;\n"
        "ppu.prmt.b32 $0,l,h,0x5140; ppu.prmt.b32 $1,l,h,0x7362; }",
        "=r,=r,r",
        [p],
        dtype=tl.float16,
        is_pure=True,
        pack=4,
    )


@libentry()
@triton.jit
def _short_gemm(
    X,
    XS,
    W,
    WS,
    Z,
    NaNCols,
    T: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
):
    # One pass over the E4M3 weights. All 32 rows of the tile reuse the
    # same weight block and one FP32 weight scale per iteration.
    g = tl.program_id(1)
    if NaNCols is not None and SPLITS > 1:
        # Consecutive programs stream the adjacent K ranges of one panel.
        tile = tl.program_id(0) // SPLITS
        split = tl.program_id(0) % SPLITS
    else:
        tile = tl.program_id(0) % (N // 128)
        split = tl.program_id(0) // (N // 128)
    SWAP: tl.constexpr = SPLITS > 1 and NaNCols is None
    X += g * T * K
    W += g * N * K
    rows = tl.arange(0, 32)
    cols = tile * 128 + tl.arange(0, 128)
    if SWAP:
        acc = tl.zeros((128, 32), tl.float32)
    else:
        acc = tl.zeros((32, 128), tl.float32)
    blocks: tl.constexpr = K // (128 * SPLITS)
    for i in range(blocks):
        block = split * blocks + i
        k = block * 128 + tl.arange(0, 128)
        if NaNCols is not None and SPLITS > 1:
            panel = tile * (K // 128) + block
            offset = (
                panel * 16384 + (cols % 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
            )
        else:
            offset = cols[:, None] * K + k[None, :]
        b = tl.load(W + offset, cache_modifier=".cg")
        if NaNCols is None:
            w = _decode_weight(b)
        else:
            w = _decode_packed(b)
        a = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < T, 0)
        sx = tl.load(XS + (g * T + rows) * (K // 128) + block, rows < T, 0.0)
        sw = tl.load(WS + (g * (N // 128) + tile) * (K // 128) + block)
        if SWAP:
            acc = tl.fma(tl.dot(w, tl.trans(a)), (sx * sw)[None, :], acc)
        else:
            acc = tl.fma(tl.dot(a, tl.trans(w)), (sx * sw)[:, None], acc)
    out = Z + ((split * T + rows) * G + g)[:, None] * N + cols[None, :]
    if SWAP:
        acc = tl.trans(acc)
    if SPLITS == 1:
        if NaNCols is not None:
            bad = tl.load(NaNCols + g * N + cols) != 0
            acc = tl.where(bad[None, :], float("nan"), acc)
        acc = acc * 256.0
    tl.store(out, acc, rows[:, None] < T)


@libentry()
@triton.jit
def _merge_short(
    Part,
    Out,
    SIZE: tl.constexpr,
    SPLITS: tl.constexpr,
    NaNCols=None,
    G: tl.constexpr = 1,
):
    # Deterministic FP32 reduction over disjoint partials for rank 1024.
    cols = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    blocks = tl.arange(0, SPLITS)
    x = tl.load(Part + blocks[:, None] * SIZE + cols[None, :])
    y = tl.sum(x, axis=0) * 256.0
    if NaNCols is not None:
        y = tl.where(tl.load(NaNCols + cols % (G * 1024)) != 0, float("nan"), y)
    tl.store(Out + cols, y)


@libentry()
@triton.jit
def _decode_gemv(X, XS, W, WS, Z, N: tl.constexpr):
    # Two adjacent output channels share all 32 scales. Stream each E4M3
    # weight once and reduce the full K dimension without partial buffers.
    tile = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    rows = group * N + tile * 2 + tl.arange(0, 2)
    k = tl.arange(0, 4096)
    blocks = tl.arange(0, 32)
    x = tl.load(X + group * 4096 + k).to(tl.float32)
    b = tl.load(W + rows[:, None] * 4096 + k[None, :])
    w = _decode_weight(b).to(tl.float32)
    sx = tl.load(XS + group * 32 + blocks)
    sw = tl.load(WS + (group * (N // 128) + tile // 64) * 32 + blocks)
    part = tl.sum(tl.reshape(w * x[None, :], (2, 32, 128)), axis=2)
    tl.store(Z + rows, tl.sum(part * (sx * sw)[None, :], axis=1) * 256.0)


@libentry()
@triton.jit
def _unpack_weight(
    W, WS, Decoded, N: tl.constexpr, K: tl.constexpr, TRANSPOSE: tl.constexpr
):
    # Each 64 x 64 tile lies within one 128 x 128 scale block. A square
    # tile keeps both reads and transposed writes contiguous across lanes.
    tile = tl.program_id(0).to(tl.int64)
    row = tile // (K // 64) * 64
    block = tile % (K // 64)
    n = row + tl.arange(0, 64)
    k = block * 64 + tl.arange(0, 64)
    b = tl.load(W + n[:, None] * K + k[None, :])
    w = _decode_weight(b).to(tl.float32) * 256.0
    scale = tl.load(WS + row // 128 * (K // 128) + block // 2)
    decoded = (w * scale).to(tl.bfloat16)
    if TRANSPOSE:
        dst = Decoded + row // N * K * N
        tl.store(
            dst + k[:, None] * N + (n % N)[None, :],
            tl.trans(decoded),
            cache_modifier=".cg",
        )
    else:
        tl.store(Decoded + n[:, None] * K + k[None, :], decoded, cache_modifier=".cg")


@libentry()
@triton.jit
def _streamk_gemm(X, W, Partial, T: tl.constexpr, G: tl.constexpr, AIU: tl.constexpr):
    # A tile has 128 K blocks. Five workers cover every four tiles, so
    # each tile has exactly two producers: one starts at K=0, one finishes
    # at K=4096. They write disjoint planes, with no atomics or inter-CTA wait.
    worker = tl.program_id(0)
    tiles: tl.constexpr = T // 128 * G * 4
    workers: tl.constexpr = tiles * 5 // 4
    begin = worker * (tiles * 128) // workers
    end = (worker + 1) * (tiles * 128) // workers
    while begin < end:
        tile = begin // 128
        start = begin % 128
        stop = tl.minimum(end - tile * 128, 128)
        group = tile % G
        row = tile // G // 4 * 128
        col = tile // G % 4 * 256
        m = row + tl.arange(0, 128)
        n = col + tl.arange(0, 256)
        x = X + group * T * 4096
        w = W + group * 4096 * 1024
        if AIU:
            xp = tl.make_block_ptr(
                x, (T, 4096), (4096, 1), (row, start * 32), (128, 32), (1, 0)
            )
            wp = tl.make_block_ptr(
                w, (4096, 1024), (1024, 1), (start * 32, col), (32, 256), (1, 0)
            )
        acc = tl.zeros((128, 256), tl.float32)
        for block in range(start, stop):
            if AIU:
                a = tle.load(xp, is_async=True)
                b = tle.load(wp, is_async=True)
                xp = tl.advance(xp, (0, 32))
                wp = tl.advance(wp, (32, 0))
            else:
                # Keep the K block explicitly tile-relative. On PPU 2.1
                # this bounds the index in the pipelined global loads.
                k = (block % 128) * 32 + tl.arange(0, 32)
                a = tl.load(x + m[:, None] * 4096 + k[None, :])
                b = tl.load(w + k[:, None] * 1024 + n[None, :])
            acc = tl.dot(a, b, acc)
        plane = (start != 0).to(tl.int32) * T * G * 1024
        offsets = (m * G + group)[:, None] * 1024 + n[None, :]
        tl.store(Partial + plane + offsets, acc)
        begin += stop - start


@libentry()
@triton.jit
def _merge_streamk(Partial, Out, SIZE: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Out + i, tl.load(Partial + i) + tl.load(Partial + SIZE + i))


@libentry()
@triton.jit
def _grouped_gemm(
    X,
    W,
    Z,
    T: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    AIU: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    if TRANSPOSE:
        # Interleave groups for short batches, where only one row tile
        # reads each weight panel. Long batches reuse panels across rows.
        pid = tl.program_id(0) // G
        g = tl.program_id(0) % G
    else:
        pid = tl.program_id(0)
        g = tl.program_id(1)
    nn: tl.constexpr = N // BN
    first = pid // (8 * nn) * 8
    size = tl.minimum(tl.cdiv(T, BM) - first, 8)
    mid = first + (pid % (8 * nn)) % size
    nid = (pid % (8 * nn)) // size
    m = mid * BM + tl.arange(0, BM)
    n = nid * BN + tl.arange(0, BN)
    if G * max(T * K, N * K, T * N) >= 2**31:
        m = m.to(tl.int64)
        n = n.to(tl.int64)
        g = g.to(tl.int64)
    x = X + g * T * K
    w = W + g * N * K
    if AIU:
        xb = tl.make_block_ptr(x, (T, K), (K, 1), (mid * BM, 0), (BM, BK), (1, 0))
        wb = tl.make_block_ptr(w, (K, N), (1, K), (0, nid * BN), (BK, BN), (0, 1))
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(K // BK):
        if AIU:
            if T % BM == 0:
                a = tle.load(xb, is_async=True)
            else:
                a = tle.load(
                    xb, is_async=True, boundary_check=(0,), padding_option="zero"
                )
            b = tle.load(wb, is_async=True)
            xb = tl.advance(xb, (0, BK))
            wb = tl.advance(wb, (BK, 0))
        else:
            if TRANSPOSE and BM == 64:
                # Stagger group reads by four K tiles while visiting every
                # tile exactly once. All rows in a group use the same order.
                k = (i + g * 4) % (K // BK) * BK + tl.arange(0, BK)
            else:
                k = i * BK + tl.arange(0, BK)
            a = tl.load(x + m[:, None] * K + k[None, :], m[:, None] < T, 0)
            if TRANSPOSE:
                if K * N >= 2**31:
                    k = k.to(tl.int64)
                b = tl.load(w + k[:, None] * N + n[None, :])
            else:
                b = tl.load(w + n[None, :] * K + k[:, None])
        acc = tl.dot(a, b, acc)
    dst = Z + (m * G + g)[:, None] * N + n[None, :]
    tl.store(dst, acc, m[:, None] < T)
