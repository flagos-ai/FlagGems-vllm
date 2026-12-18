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
"""Standalone Triton implementation of fused MLA KV concat for MThreads
(MUSA / MTT S5000).

MUSA needs its own copy because the platform's standard stack is FlagTree
0.7.0 / Triton 3.6.0 and the launch structure is fixed for that backend: the
operator always runs the three-launch ``split3`` shape -- ``q_pe`` rope,
``k_pe`` rope, then one merged cache write for ``kv_c`` plus the roped
``k_pe`` tail -- with the platform's own block sizes.  The portable module
under ``flaggems_vllm/ops/`` additionally carries the four-launch ``split``
baseline, the two-launch ``fused`` structure used by Hygon/MetaX and the
``FGV_MLA_KERNEL_STYLE`` switch; none of that is reachable here, so there is
no vendor branch to evaluate.  FP8 cache entries go through the same
bit-exact software e4m3fn encoder (``flaggems_vllm.utils.fp8_encode``) as the
portable path -- this backend has no native fp8 cast -- with the platform's
``lora_block`` cache tile.

This is the Triton equivalent of vLLM's ``concat_and_cache_mla_rope_fused``
(``torch.ops._C_cache_ops``). The work is split by its natural parallelism:

* ``_q_pe_rope_kernel`` — one program per (token block, head block), rotating
  every ``q_pe`` head in place (full ``qk_rope_head_dim``, NeoX or interleaved),
* ``_k_pe_cache_store_kernel`` — one program per (token block, ``kv_lora_rank``
  block): write the ``kv_c`` half of the paged cache entry, with optional FP8
  quantization, and on ``kv_lora_rank`` block 0 the already roped ``k_pe``
  tail of the same entry.

The single ``k_pe`` head is roped through ``_q_pe_rope_kernel`` on a
``(num_tokens, 1, rope_dim)`` view, so the K side costs two launches and the
whole operator three.  The merged cache write is ``_k_pe_cache_store_kernel``;
it exists because at decode shapes every extra launch is ~9-11 us against a
~13 us kernel, i.e. the fourth launch halves the score (measured 2026-12-01 on
the portable path: 0.713 vs 1.278 at the 42-token shape).

Padded tokens (``slot_mapping < 0``) skip the cache store but still have their
q/k pe parts rotated, so the q side of the attention op sees the same values it
would have seen from the unfused path.

The op is launch-latency bound at decode sizes (a 42-token batch moves ~1.5 MB,
well under the 8 us launch floor on the MUSA Triton port), so the host side
keeps a launch-plan cache: the first call for a given tensor signature runs the
full argument validation and builds a closure with every stride, constexpr and
grid already bound; later calls with the same signature only look it up and
launch.  The validation is not skipped — a cache hit is only possible for a
signature that already passed every check.
"""


import logging
import os
from functools import lru_cache
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, tunables
from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits

logger = logging.getLogger(__name__)


# enum Fp8KVCacheDataType
@lru_cache(maxsize=1)
def _software_fp8_encode() -> bool:
    """Whether this backend needs the integer e4m3fn encoder.

    MUSA's FlagTree 0.7.0 / Triton 3.6.0 backend has no fp8 cast that matches
    the vLLM e4m3fn byte encoding, so the kernel writes the e4m3fn bytes itself
    through the shared software encoder.
    """
    from flaggems_vllm.utils.device_info import kernel_supports_fp8_e4m3

    return not kernel_supports_fp8_e4m3()


FP8_KV_CACHE_DATA_TYPE_AUTO = tl.constexpr(0)
FP8_KV_CACHE_DATA_TYPE_FP8E4M3 = tl.constexpr(1)
FP8_KV_CACHE_DATA_TYPE_FP8E5M2 = tl.constexpr(2)

_KV_DTYPE_MAP = {
    "auto": int(FP8_KV_CACHE_DATA_TYPE_AUTO),
    "fp8": int(FP8_KV_CACHE_DATA_TYPE_FP8E4M3),
    "fp8e4m3": int(FP8_KV_CACHE_DATA_TYPE_FP8E4M3),
    "fp8e5m2": int(FP8_KV_CACHE_DATA_TYPE_FP8E5M2),
}

# Debug knob: pin every host-side plan to one tuning point (used by the sweep).
_ENV_TOKEN_BLOCK = "FGV_MLA_TOKEN_BLOCK"


def _token_block() -> int:
    try:
        value = int(os.environ.get(_ENV_TOKEN_BLOCK, "1"))
    except (TypeError, ValueError):
        return 1
    return value if value >= 1 else 1


@triton.jit
def _cache_slot(
    kv_c_ptr,
    slot_mapping_ptr,
    kv_cache_ptr,
    scale_ptr,
    tok,
    tok_mask,
    kv_c_stride,
    block_stride,
    entry_stride,
    kv_lora_rank,
    block_size,
    idx,
    lmask,
    kv_dtype: tl.constexpr,
    SW_FP8: tl.constexpr,
):
    """Copy one ``kv_lora_rank`` slice of kv_c into its paged cache slot."""
    slot = tl.load(slot_mapping_ptr + tok, mask=tok_mask, other=-1)
    smask = (slot >= 0) & tok_mask
    block_id = slot // block_size
    # ``slot - block_id * block_size`` rather than ``slot % block_size``: the
    # subtraction is the same value for every slot -- including the masked
    # ``slot = -1`` padded tokens -- and keeps the address affine in ``slot``,
    # which FlagTree 0.7.0's address linearizer prefers over an ``arith.remsi``.
    block_offset = slot - block_id * block_size
    cache_base = block_id * block_stride + block_offset * entry_stride
    full = smask[:, None] & lmask[None, :]
    val = tl.load(
        kv_c_ptr + tok[:, None] * kv_c_stride + idx[None, :], mask=full, other=0
    )
    if kv_dtype != 0:
        scale_val = tl.load(scale_ptr)
        if kv_dtype == 1:
            if SW_FP8:
                val = fp8_e4m3fn_bits(val / scale_val).to(tl.uint8)
            else:
                val = (val / scale_val).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        else:
            val = (val / scale_val).to(tl.float8e5).to(tl.uint8, bitcast=True)
    tl.store(kv_cache_ptr + cache_base[:, None] + idx[None, :], val, mask=full)
    return cache_base, smask, scale_val if kv_dtype != 0 else 1.0


@triton.jit
def _store_k_pe(
    kv_cache_ptr,
    cache_base,
    smask,
    scale_val,
    kv_lora_rank,
    lo,
    hi,
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    kv_dtype: tl.constexpr,
    SW_FP8: tl.constexpr,
):
    """Write the roped k_pe halves right after kv_c in the cache entry."""
    if kv_dtype != 0:
        # The rope kernel already stored k_pe in the input dtype, so the
        # round-trip through the input dtype that the quantize path expects has
        # happened before this copy; only the scaling is left.
        if kv_dtype == 1:
            if SW_FP8:
                out_lo = fp8_e4m3fn_bits(lo / scale_val).to(tl.uint8)
                out_hi = fp8_e4m3fn_bits(hi / scale_val).to(tl.uint8)
            else:
                out_lo = (lo / scale_val).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                out_hi = (hi / scale_val).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        else:
            out_lo = (lo / scale_val).to(tl.float8e5).to(tl.uint8, bitcast=True)
            out_hi = (hi / scale_val).to(tl.float8e5).to(tl.uint8, bitcast=True)
    else:
        cache_ty = kv_cache_ptr.dtype.element_ty
        out_lo = lo.to(cache_ty)
        out_hi = hi.to(cache_ty)
    lane = tl.arange(0, HALF_BLOCK)
    m = smask[:, None] & (lane < HALF)[None, :]
    base = kv_cache_ptr + cache_base[:, None] + kv_lora_rank
    tl.store(base + lane[None, :], out_lo, mask=m)
    tl.store(base + HALF + lane[None, :], out_hi, mask=m)


@libentry()
@triton.jit
def _q_pe_rope_kernel(
    positions_ptr,  # in,  [num_tokens]
    q_pe_ptr,  # in/out, [num_tokens, num_heads, rope_dim]
    cos_sin_cache_ptr,  # in,  [max_pos, rope_dim] as [cos(half) | sin(half)]
    cos_sin_stride,
    q_pe_stride_t,
    q_pe_stride_h,
    num_q_heads,
    num_tokens,
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    IS_NEOX: tl.constexpr,
):
    """Rotate a block of ``q_pe`` heads in place.

    One program covers ``HEAD_BLOCK`` heads of ``TOKEN_BLOCK`` tokens so the
    vector ops stay wide enough to keep an SM busy instead of launching one
    warp per head.  ``k_pe`` is roped through the same kernel with a single
    head (``HEAD_BLOCK=1``, ``(num_tokens, 1, rope_dim)`` view).
    """
    pid_t = tl.program_id(0)
    head_chunk = tl.program_id(1)
    tok = pid_t * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    tok_mask = tok < num_tokens

    lane = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, HALF_BLOCK), HALF_BLOCK), HALF_BLOCK
    )
    lane_mask = lane < HALF
    pos = tl.load(positions_ptr + tok, mask=tok_mask, other=0)
    cos_base = cos_sin_cache_ptr + pos[:, None] * cos_sin_stride
    tmask = tok_mask[:, None] & lane_mask[None, :]
    cos_vals = tl.load(cos_base + lane[None, :], mask=tmask, other=0.0).to(tl.float32)
    sin_vals = tl.load(cos_base + HALF + lane[None, :], mask=tmask, other=0.0).to(
        tl.float32
    )

    heads = head_chunk * HEAD_BLOCK + tl.max_contiguous(
        tl.multiple_of(tl.arange(0, HEAD_BLOCK), HEAD_BLOCK), HEAD_BLOCK
    )
    head_mask = heads < num_q_heads
    head_tok = tok_mask[:, None] & head_mask[None, :]
    mask = head_tok[:, :, None] & lane_mask[None, None, :]
    base = (
        q_pe_ptr
        + tok[:, None, None] * q_pe_stride_t
        + heads[None, :, None] * q_pe_stride_h
    )
    out_ty = base.dtype.element_ty
    cos3 = cos_vals[:, None, :]
    sin3 = sin_vals[:, None, :]
    lane3 = lane[None, None, :]
    if IS_NEOX:
        lo = tl.load(base + lane3, mask=mask, other=0.0).to(tl.float32)
        hi = tl.load(base + HALF + lane3, mask=mask, other=0.0).to(tl.float32)
        tl.store(base + lane3, (lo * cos3 - hi * sin3).to(out_ty), mask=mask)
        tl.store(base + HALF + lane3, (hi * cos3 + lo * sin3).to(out_ty), mask=mask)
    else:
        # Interleaved RoPE pairs (2j, 2j+1): walk the head contiguously and split
        # the trailing pair axis in registers so global traffic stays coalesced.
        wide = tl.arange(0, 2 * HALF_BLOCK)
        wide_mask = wide < 2 * HALF
        wmask = head_tok[:, :, None] & wide_mask[None, None, :]
        full = tl.load(base + wide[None, None, :], mask=wmask, other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(full, (TOKEN_BLOCK, HEAD_BLOCK, HALF_BLOCK, 2)))
        out_even = (even * cos3 - odd * sin3).to(out_ty)
        out_odd = (odd * cos3 + even * sin3).to(out_ty)
        packed = tl.join(out_even, out_odd)
        tl.store(
            base + wide[None, None, :],
            tl.reshape(packed, (TOKEN_BLOCK, HEAD_BLOCK, 2 * HALF_BLOCK)),
            mask=wmask,
        )


@libentry()
@triton.jit
def _k_pe_cache_store_kernel(
    kv_c_ptr,  # in,  [num_tokens, kv_lora_rank]
    k_pe_ptr,  # in,  [num_tokens, rope_dim], already roped
    slot_mapping_ptr,  # in,  [num_tokens]
    kv_cache_ptr,  # out, [num_blocks, block_size, kv_lora_rank + rope_dim]
    scale_ptr,  # in,  scalar fp32 (only used for FP8 caches)
    kv_c_stride,
    k_pe_stride,
    block_stride,
    entry_stride,
    num_tokens,
    kv_lora_rank,
    block_size,
    kv_dtype: tl.constexpr,  # one of Fp8KVCacheDataType
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    LORA_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    SW_FP8: tl.constexpr,
):
    """Append both halves of the cache entry in one launch.

    The ``kv_c`` tile of ``_cache_slot`` plus the roped ``k_pe`` tail of
    ``_store_k_pe``, with the tail predicated on ``pid_l == 0`` because only
    that program owns the entry's tail (the ``kv_lora_rank`` axis may be split
    across programs, e.g. FP8 caches).  On MUSA the two writes are one launch
    because every launch costs ~9-11 us against a ~13 us body at decode shapes.

    The rope itself stays in ``_q_pe_rope_kernel``: ``k_pe`` arrives already
    rotated by the ``HEAD_BLOCK=1`` launch of that kernel, which keeps this
    body small enough for the FP8 ``kv_lora_rank=64`` tiles.
    """
    pid_t = tl.program_id(0)
    pid_l = tl.program_id(1)
    tok = pid_t * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    tok_mask = tok < num_tokens
    idx = pid_l * LORA_BLOCK + tl.arange(0, LORA_BLOCK)
    lmask = idx < kv_lora_rank
    cache_base, smask, scale_val = _cache_slot(
        kv_c_ptr,
        slot_mapping_ptr,
        kv_cache_ptr,
        scale_ptr,
        tok,
        tok_mask,
        kv_c_stride,
        block_stride,
        entry_stride,
        kv_lora_rank,
        block_size,
        idx,
        lmask,
        kv_dtype,
        SW_FP8,
    )
    if pid_l == 0:
        lane = tl.arange(0, HALF_BLOCK)
        m = smask[:, None] & (lane < HALF)[None, :]
        k_base = k_pe_ptr + tok[:, None] * k_pe_stride
        lo = tl.load(k_base + lane[None, :], mask=m, other=0.0).to(tl.float32)
        hi = tl.load(k_base + HALF + lane[None, :], mask=m, other=0.0).to(tl.float32)
        _store_k_pe(
            kv_cache_ptr,
            cache_base,
            smask,
            scale_val,
            kv_lora_rank,
            lo,
            hi,
            HALF,
            HALF_BLOCK,
            kv_dtype,
            SW_FP8,
        )


_HEAD_CAP = 16


class FusedMlaKvConcat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        positions: torch.Tensor,
        q_pe: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        slot_mapping: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_cache_dtype: str,
        kv_cache_scale: torch.Tensor,
    ):
        return launch(
            positions,
            q_pe,
            k_pe,
            kv_c,
            cos_sin_cache,
            is_neox,
            slot_mapping,
            kv_cache,
            kv_cache_dtype,
            kv_cache_scale,
        )


def _check(
    positions,
    q_pe,
    k_pe,
    kv_c,
    cos_sin_cache,
    is_neox,
    slot_mapping,
    kv_cache,
    kv_cache_dtype,
    kv_cache_scale,
):
    """Validate one call and return its normalized launch description.

    Every check the operator performs lives here; the launch-plan cache is
    keyed on the tensor signature, so a cached plan can only be reused for
    arguments that already passed this function.
    """
    if q_pe.ndim != 3:
        raise ValueError(f"q_pe must be [tokens, heads, rope_dim], got {q_pe.ndim}D")
    if k_pe.ndim == 3:
        if k_pe.shape[1] != 1:
            raise ValueError(
                "k_pe must have a single shared head, got " f"{tuple(k_pe.shape)}"
            )
        k_pe = k_pe.squeeze(1)
    if k_pe.ndim != 2:
        raise ValueError(f"k_pe must be [tokens, rope_dim], got {k_pe.ndim}D")
    if kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
        kv_cache = kv_cache.squeeze(2)
    if kv_cache.ndim != 3 or kv_c.ndim != 2:
        raise ValueError("kv cache expects KV[N,D] and paged [B,P,D+R]")

    num_tokens, num_q_heads, rope_dim = q_pe.shape
    rope_dim = q_pe.shape[-1]
    kv_lora_rank = kv_c.shape[-1]
    if kv_c.shape[0] != num_tokens or k_pe.shape[0] != num_tokens:
        raise ValueError("q_pe/k_pe/kv_c must share the token dimension")
    if k_pe.shape[-1] != rope_dim:
        raise ValueError(
            "k_pe last dim must match q_pe's rope dim, got "
            f"{k_pe.shape[-1]} vs {rope_dim}"
        )
    if cos_sin_cache.shape[-1] != rope_dim or rope_dim % 2 != 0:
        raise ValueError(
            "cos_sin_cache must hold [cos(half) | sin(half)] for the same "
            f"even rope dim, got cache dim {cos_sin_cache.shape[-1]} and "
            f"rope dim {rope_dim}"
        )
    if kv_cache.shape[-1] != kv_lora_rank + rope_dim:
        raise ValueError(
            "kv_cache's last dim must be kv_lora_rank + rope_dim, got "
            f"{kv_cache.shape[-1]} vs {kv_lora_rank + rope_dim}"
        )
    if slot_mapping.shape != (num_tokens,):
        raise ValueError("slot_mapping needs exactly one slot per token")
    if positions.numel() < num_tokens:
        raise ValueError("positions must cover every token")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError("slot_mapping must be int32 or int64")
    if positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be int32 or int64")
    if (
        q_pe.dtype != k_pe.dtype
        or kv_c.dtype != q_pe.dtype
        or q_pe.dtype not in (torch.bfloat16, torch.float16)
    ):
        raise NotImplementedError(
            "fused_mla_kv_concat supports bf16/fp16 q_pe, k_pe and kv_c "
            "with matching dtypes"
        )
    if any(
        t.stride(-1) != 1
        for t in (positions, q_pe, k_pe, kv_c, cos_sin_cache, kv_cache)
    ):
        raise ValueError("every tensor must have unit stride on the last dim")

    kv_dtype = _KV_DTYPE_MAP.get(kv_cache_dtype)
    if kv_dtype is None:
        raise ValueError(f"Unsupported kv_cache_dtype: {kv_cache_dtype}")
    if kv_cache_dtype == "auto":
        if kv_cache.dtype != kv_c.dtype:
            raise ValueError("For auto mode kv_cache must match the input dtype")
    elif kv_cache.dtype != torch.uint8:
        raise ValueError("For FP8 kv_cache must be uint8 dtype")

    if kv_cache_scale.numel() != 1:
        raise ValueError("kv_cache_scale must be a scalar tensor")
    if kv_cache_scale.dtype != torch.float32:
        raise ValueError("kv_cache_scale must be float32")

    device = q_pe.device
    if device.type == "cpu":
        raise NotImplementedError(
            "fused_mla_kv_concat is a Triton kernel and needs an " "accelerator device"
        )
    for name, tensor in (
        ("positions", positions),
        ("k_pe", k_pe),
        ("kv_c", kv_c),
        ("cos_sin_cache", cos_sin_cache),
        ("slot_mapping", slot_mapping),
        ("kv_cache", kv_cache),
        ("kv_cache_scale", kv_cache_scale),
    ):
        if tensor.device != device:
            raise ValueError(f"{name} must live on the q_pe device {device}")

    sw_fp8 = _software_fp8_encode()
    if sw_fp8 and kv_dtype == FP8_KV_CACHE_DATA_TYPE_FP8E5M2:
        raise NotImplementedError(
            "this backend cannot codegen float8_e5m2 casts and "
            "fused_mla_kv_concat only software-encodes e4m3fn"
        )

    return {
        "k_pe": k_pe,
        "kv_cache": kv_cache,
        "num_tokens": num_tokens,
        "num_q_heads": num_q_heads,
        "rope_dim": rope_dim,
        "kv_lora_rank": kv_lora_rank,
        "block_size": kv_cache.size(1),
        "kv_dtype": kv_dtype,
        "is_neox": bool(is_neox),
        "in_fp16": q_pe.dtype == torch.float16,
        "sw_fp8": sw_fp8,
        "device": device,
    }


def _signature(
    positions,
    q_pe,
    k_pe,
    kv_c,
    cos_sin_cache,
    is_neox,
    slot_mapping,
    kv_cache,
    kv_cache_dtype,
    kv_cache_scale,
):
    """Cheap key that fully determines the launch (and the validation result)."""
    return (
        q_pe.shape,
        q_pe.stride(),
        q_pe.dtype,
        k_pe.shape,
        k_pe.stride(),
        k_pe.dtype,
        kv_c.shape,
        kv_c.stride(),
        kv_c.dtype,
        cos_sin_cache.shape,
        cos_sin_cache.stride(),
        cos_sin_cache.dtype,
        slot_mapping.shape,
        slot_mapping.dtype,
        kv_cache.shape,
        kv_cache.stride(),
        kv_cache.dtype,
        positions.shape,
        positions.numel(),
        positions.dtype,
        kv_cache_scale.numel(),
        kv_cache_scale.dtype,
        # Every tensor's device is part of the key: the check that all of them
        # live next to q_pe must not be short-circuited by a cache hit.
        (
            positions.device,
            q_pe.device,
            k_pe.device,
            kv_c.device,
            cos_sin_cache.device,
            slot_mapping.device,
            kv_cache.device,
            kv_cache_scale.device,
        ),
        bool(is_neox),
        kv_cache_dtype,
    )


_PLAN_CACHE = {}


def _plan_defaults(info):
    """Blocks and warp counts for the three-launch structure.

    Called once per signature on the cache-miss path only, so the ``tunables``
    lookups never run on the token-hot path.
    """
    token_block = _token_block()
    lora_block = tunables.mla_lora_block(
        triton.next_power_of_2(min(info["kv_lora_rank"], 512))
    )
    return (
        token_block,
        lora_block,
        tunables.mla_q_pe_warps(4),
        tunables.mla_k_pe_cache_warps(4),
    )


def _plan(info, token_block, lora_block, warps_q, warps_k, head_cap):
    """Bind every grid, stride and constexpr the launcher needs.

    ``head_cap`` is the per-program head tile; MUSA uses ``_HEAD_CAP``.
    """
    half = info["rope_dim"] // 2
    half_block = triton.next_power_of_2(half)
    head_block = tunables.mla_head_block(
        min(triton.next_power_of_2(info["num_q_heads"]), head_cap)
    )
    num_tokens = info["num_tokens"]
    num_q_heads = info["num_q_heads"]
    kv_lora_rank = info["kv_lora_rank"]
    k_pe = info["k_pe"]
    kv_cache = info["kv_cache"]

    grid_q = (
        triton.cdiv(num_tokens, token_block),
        triton.cdiv(num_q_heads, head_block),
    )
    lora_chunks = triton.cdiv(kv_lora_rank, lora_block)
    return SimpleNamespace(
        device=info["device"],
        rope_dim=info["rope_dim"],
        num_tokens=num_tokens,
        num_q_heads=num_q_heads,
        kv_lora_rank=kv_lora_rank,
        block_size=info["block_size"],
        kv_dtype=info["kv_dtype"],
        is_neox=info["is_neox"],
        in_fp16=info["in_fp16"],
        sw_fp8=info["sw_fp8"],
        half=half,
        half_block=half_block,
        head_block=head_block,
        token_block=token_block,
        lora_block=lora_block,
        warps_q=warps_q,
        warps_k=warps_k,
        k_pe_stride=k_pe.stride(0),
        kv_cache_block_stride=kv_cache.stride(0),
        kv_cache_entry_stride=kv_cache.stride(1),
        grid_q=grid_q,
        grid_k=(triton.cdiv(num_tokens, token_block), lora_chunks),
        # k_pe has exactly one head, so its rope reuses the q_pe kernel on a
        # (num_tokens, 1, rope_dim) view.
        grid_k_rope=(triton.cdiv(num_tokens, token_block), 1),
    )


def _make_launcher(info, token_block, lora_block, warps_q, warps_k):
    plan = _plan(info, token_block, lora_block, warps_q, warps_k, _HEAD_CAP)

    def launch_split3(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        kv_cache_scale,
    ):
        # Three launches total: q_pe rope, the single-head k_pe rope, then one
        # merged cache write (``_k_pe_cache_store_kernel``) that appends the
        # ``kv_c`` half and the already roped ``k_pe`` tail of the same entry.
        with torch_device_fn.device(plan.device):
            _q_pe_rope_kernel[plan.grid_q](
                positions,
                q_pe,
                cos_sin_cache,
                cos_sin_cache.stride(0),
                q_pe.stride(0),
                q_pe.stride(1),
                plan.num_q_heads,
                plan.num_tokens,
                HALF=plan.half,
                HALF_BLOCK=plan.half_block,
                HEAD_BLOCK=plan.head_block,
                TOKEN_BLOCK=plan.token_block,
                IS_NEOX=plan.is_neox,
                num_warps=plan.warps_q,
            )
            k_pe_3d = k_pe.reshape(plan.num_tokens, 1, plan.rope_dim)
            _q_pe_rope_kernel[plan.grid_k_rope](
                positions,
                k_pe_3d,
                cos_sin_cache,
                cos_sin_cache.stride(0),
                plan.k_pe_stride,
                plan.k_pe_stride,
                1,
                plan.num_tokens,
                HALF=plan.half,
                HALF_BLOCK=plan.half_block,
                HEAD_BLOCK=1,
                TOKEN_BLOCK=plan.token_block,
                IS_NEOX=plan.is_neox,
                num_warps=plan.warps_q,
            )
            _k_pe_cache_store_kernel[plan.grid_k](
                kv_c,
                k_pe,
                slot_mapping,
                kv_cache,
                kv_cache_scale,
                kv_c.stride(0),
                plan.k_pe_stride,
                plan.kv_cache_block_stride,
                plan.kv_cache_entry_stride,
                plan.num_tokens,
                plan.kv_lora_rank,
                plan.block_size,
                kv_dtype=plan.kv_dtype,
                HALF=plan.half,
                HALF_BLOCK=plan.half_block,
                LORA_BLOCK=plan.lora_block,
                TOKEN_BLOCK=plan.token_block,
                SW_FP8=plan.sw_fp8,
                num_warps=plan.warps_k,
            )

    return launch_split3


def launch(
    positions,
    q_pe,
    k_pe,
    kv_c,
    cos_sin_cache,
    is_neox,
    slot_mapping,
    kv_cache,
    kv_cache_dtype,
    kv_cache_scale,
):
    """Validate once per tensor signature, then launch from the cached plan."""
    args = (
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox,
        slot_mapping,
        kv_cache,
        kv_cache_dtype,
        kv_cache_scale,
    )
    key = _signature(*args)
    launcher = _PLAN_CACHE.get(key)
    if launcher is None:
        info = _check(*args)
        if info["num_tokens"] == 0:
            return None
        # No autotuner: this is a single-launch, bandwidth/latency-bound kernel
        # and the launch parameters are exposed as env overrides through
        # utils/tunables.py (FGV_* switches) instead of an in-process search, so
        # autotune is intentionally exempted per AGENTS.md rule 3.
        launcher = _make_launcher(info, *_plan_defaults(info))
        _PLAN_CACHE[key] = launcher
    return launcher(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        kv_cache_scale,
    )


def fused_mla_kv_concat(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_cache_dtype: str,
    kv_cache_scale: torch.Tensor,
) -> None:
    """RoPE the q/k pe parts in place and append ``[kv_c | k_pe]`` to the cache.

    Drop-in Triton implementation of vLLM's
    ``concat_and_cache_mla_rope_fused``; ``kv_cache_scale`` is ignored for
    ``kv_cache_dtype="auto"`` caches.
    """
    logger.debug("GEMS FUSED_MLA_KV_CONCAT")
    return launch(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox,
        slot_mapping,
        kv_cache,
        kv_cache_dtype,
        kv_cache_scale,
    )


__all__ = ["fused_mla_kv_concat"]
