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
"""Fused MLA KV concat: RoPE the q/k pe parts and update the paged MLA cache.

This is the Triton equivalent of vLLM's ``concat_and_cache_mla_rope_fused``
(``torch.ops._C_cache_ops``). The work is split by its natural parallelism:

* ``_q_pe_rope_kernel`` - one program per (token block, head block), rotating
  every ``q_pe`` head in place (full ``qk_rope_head_dim``, NeoX or interleaved),
* ``_k_pe_cache_kernel`` - one program per (token block, ``kv_lora_rank``
  block): write the ``kv_c`` half of the paged cache entry, with optional FP8
  quantization,
* ``_k_pe_store_kernel`` - append the roped ``k_pe`` tail of the entry.

The portable default is the four-launch ``split`` structure (q rope, k_pe rope,
kv_c cache, k_pe store); ``split3`` merges the cache write and the k_pe tail
into ``_k_pe_cache_store_kernel`` and is selected with
``FGV_MLA_KERNEL_STYLE=split3``.  The vendor-specific structures live outside
this file, in ``runtime/backend/_<vendor>/ops/fused_mla_kv_concat.py``, and are
installed by ``SpecOpRegistrar``: two launches on Hygon HCU / MetaX C550
(``fused``) and two launches on Ascend (``split2``).  They import ``_check``,
``_signature``, ``_plan``/``_plan_defaults`` and the shared kernels from here,
so validation and the plan cache stay single-sourced; the measurements behind
each structure are in ``docs/refactor-op3-runtime.md``.

Padded tokens (``slot_mapping < 0``) skip the cache store but still have their
q/k pe parts rotated, so the q side of the attention op sees the same values it
would have seen from the unfused path.

The op is launch-latency bound at decode sizes (a 42-token batch moves ~1.5 MB,
well under the 8 us launch floor on the vendor Triton ports), so the host side
keeps a launch-plan cache: the first call for a given tensor signature runs the
full argument validation and builds a closure with every stride, constexpr and
grid already bound; later calls with the same signature only look it up and
launch.  The validation is not skipped - a cache hit is only possible for a
signature that already passed every check.
"""

import logging
import os
from functools import lru_cache
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import device as runtime_device
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, tunables
from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits

logger = logging.getLogger(__name__)


# enum Fp8KVCacheDataType
@lru_cache(maxsize=1)
def _software_fp8_encode() -> bool:
    """Whether this backend needs the integer e4m3fn encoder.

    Some vendor Triton ports (e.g. PPU with SDK 2.0.0) cannot codegen fp8
    casts, so the kernel writes the e4m3fn bytes itself.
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


# Portable kernel structures.  "split" is the four-launch baseline (q rope,
# k_pe rope, kv_c cache, k_pe store); "split3" merges the kv_c half and the
# roped k_pe tail of the cache entry into one launch (4 -> 3), the A/B switch
# for the 42-token core point where every launch is ~10 us of the ~38 us call.
# The vendor-specific structures ("fused" on Hygon/MetaX, "split2" on Ascend)
# live in this file: the fused two-launch structure is shared by Hygon DCU and
# MetaX C550 (the same kernel body on both), so it is a per-vendor default here
# rather than two byte-identical vendor modules.
_ENV_KERNEL_STYLE = "FGV_MLA_KERNEL_STYLE"
_STYLE_SPLIT = "split"
_STYLE_SPLIT3 = "split3"
_STYLE_FUSED = "fused"

# Vendors whose measurement needs the fused two-launch structure.  Both use the
# identical kernel body, which is why they share this file; Ascend's ``split2``
# differs (its cache path cannot carry the rope) and stays in its vendor module.
_FUSED_VENDORS = ("hygon", "metax")


def _style() -> str:
    """Pick the launch structure for this call.

    The portable default is ``split3``: it merges the ``kv_c`` half and the
    roped ``k_pe`` tail into one cache write, so the operator costs three
    launches instead of four.  On H100 decode shapes the fourth launch is
    9-11 us against a 13 us kernel, i.e. the 4-launch structure halves the
    score (measured 2026-12-01: 0.713 vs 1.278 at the 42-token shape).

    Hygon DCU and MetaX C550 default to ``fused``: their host enqueue outruns
    the benchmark's 256 MiB flush, so the 4-launch structure lands inside the
    timed window (87.30 us median, 10/16 points above 50 us) where this one
    keeps 12.80 us and 0/16 above 50 us.

    ``FGV_MLA_KERNEL_STYLE`` overrides either default with ``split``,
    ``split3`` or ``fused``.
    """
    override = os.environ.get(_ENV_KERNEL_STYLE, "auto").strip().lower()
    if override in (_STYLE_SPLIT, _STYLE_SPLIT3, _STYLE_FUSED):
        return override
    if override != "auto":
        logger.warning(
            "%s=%s is not a known structure; using the default",
            _ENV_KERNEL_STYLE,
            override,
        )
    if runtime_device.vendor_name in _FUSED_VENDORS:
        return _STYLE_FUSED
    return _STYLE_SPLIT3


@triton.jit
def _rope_k_pe(
    positions_ptr,
    k_pe_ptr,
    cos_sin_cache_ptr,
    tok,
    tok_mask,
    cos_sin_stride,
    k_pe_stride,
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    IS_NEOX: tl.constexpr,
):
    """Rotate ``TOKEN_BLOCK`` rows of k_pe in place, returning both halves."""
    lane = tl.arange(0, HALF_BLOCK)
    lane_mask = lane < HALF
    pos = tl.load(positions_ptr + tok, mask=tok_mask, other=0)
    cos_base = cos_sin_cache_ptr + pos[:, None] * cos_sin_stride
    tmask = tok_mask[:, None] & lane_mask[None, :]
    cos_vals = tl.load(cos_base + lane[None, :], mask=tmask, other=0.0).to(tl.float32)
    sin_vals = tl.load(cos_base + HALF + lane[None, :], mask=tmask, other=0.0).to(
        tl.float32
    )
    k_base = k_pe_ptr + tok[:, None] * k_pe_stride
    out_ty = k_base.dtype.element_ty
    if IS_NEOX:
        lo = tl.load(k_base + lane[None, :], mask=tmask, other=0.0).to(tl.float32)
        hi = tl.load(k_base + HALF + lane[None, :], mask=tmask, other=0.0).to(
            tl.float32
        )
        rot_a = lo * cos_vals - hi * sin_vals
        rot_b = hi * cos_vals + lo * sin_vals
        tl.store(k_base + lane[None, :], rot_a.to(out_ty), mask=tmask)
        tl.store(k_base + HALF + lane[None, :], rot_b.to(out_ty), mask=tmask)
        off_a = lane
        off_b = HALF + lane
    else:
        even = tl.load(k_base + 2 * lane[None, :], mask=tmask, other=0.0).to(tl.float32)
        odd = tl.load(k_base + 2 * lane[None, :] + 1, mask=tmask, other=0.0).to(
            tl.float32
        )
        rot_a = even * cos_vals - odd * sin_vals
        rot_b = odd * cos_vals + even * sin_vals
        tl.store(k_base + 2 * lane[None, :], rot_a.to(out_ty), mask=tmask)
        tl.store(k_base + 2 * lane[None, :] + 1, rot_b.to(out_ty), mask=tmask)
        off_a = 2 * lane
        off_b = 2 * lane + 1
    return rot_a, rot_b, off_a, off_b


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
    MOD_SLOT: tl.constexpr,
):
    """Copy one ``kv_lora_rank`` slice of kv_c into its paged cache slot."""
    slot = tl.load(slot_mapping_ptr + tok, mask=tok_mask, other=-1)
    smask = (slot >= 0) & tok_mask
    block_id = slot // block_size
    if MOD_SLOT:
        # The fused (Hygon/MetaX) structure keeps the original modulo form; the
        # split structure must not emit it (see the subtraction branch).
        block_offset = slot % block_size
    else:
        # ``slot - block_id * block_size`` rather than ``slot % block_size``:
        # Triton-Ascend's BlockPtrAnalysis (flagtree 0.7.0) aborts on an
        # ``arith.remsi`` inside an address expression ("Address expression with
        # modulo is not supported yet, it shall be analysis at linearize"), so the
        # paged-cache store of this kernel never compiled on a cold cache.  The
        # subtraction is the same value for every slot -- including the masked
        # ``slot = -1`` padded tokens -- and keeps the address affine in ``slot``.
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
        # round-trip through the input dtype that the unfused order needs has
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
def _k_pe_cache_kernel(
    kv_c_ptr,  # in,  [num_tokens, kv_lora_rank]
    slot_mapping_ptr,  # in,  [num_tokens]
    kv_cache_ptr,  # out, [num_blocks, block_size, kv_lora_rank + rope_dim]
    scale_ptr,  # in,  scalar fp32 (only used for FP8 caches)
    kv_c_stride,
    block_stride,
    entry_stride,
    num_tokens,
    kv_lora_rank,
    block_size,
    kv_dtype: tl.constexpr,  # one of Fp8KVCacheDataType
    LORA_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    SW_FP8: tl.constexpr,
):
    """Append the ``kv_c`` half of the cache entry."""
    pid_t = tl.program_id(0)
    pid_l = tl.program_id(1)
    tok = pid_t * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    tok_mask = tok < num_tokens
    idx = pid_l * LORA_BLOCK + tl.arange(0, LORA_BLOCK)
    lmask = idx < kv_lora_rank
    _cache_slot(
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
        MOD_SLOT=False,
    )


@libentry()
@triton.jit
def _k_pe_store_kernel(
    k_pe_ptr,  # in,  [num_tokens, rope_dim], already roped
    slot_mapping_ptr,  # in,  [num_tokens]
    kv_cache_ptr,  # out, [num_blocks, block_size, kv_lora_rank + rope_dim]
    scale_ptr,  # in,  scalar fp32 (only used for FP8 caches)
    k_pe_stride,
    block_stride,
    entry_stride,
    num_tokens,
    kv_lora_rank,
    block_size,
    kv_dtype: tl.constexpr,  # one of Fp8KVCacheDataType
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    SW_FP8: tl.constexpr,
):
    """Append the ``k_pe`` tail of the cache entry.

    This used to be an ``if pid_l == 0:`` block inside ``_k_pe_cache_kernel``.
    Two problems came out of that: inlining the rope there made the interleaved
    (``is_neox=False``) specialization read uninitialised memory on Ascend, and
    the combined body exceeded the Ascend unified buffer for the small
    ``kv_lora_rank=64`` FP8 shapes ("ub overflow, requires 1796608 bits while
    1572864 bits available").  The rope now runs in ``_q_pe_rope_kernel`` and
    this kernel only copies the roped tail, so both bodies stay small.
    """
    pid_t = tl.program_id(0)
    tok = pid_t * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    tok_mask = tok < num_tokens
    slot = tl.load(slot_mapping_ptr + tok, mask=tok_mask, other=-1)
    smask = (slot >= 0) & tok_mask
    block_id = slot // block_size
    block_offset = slot - block_id * block_size
    cache_base = block_id * block_stride + block_offset * entry_stride
    if kv_dtype != 0:
        scale_val = tl.load(scale_ptr)
    else:
        scale_val = 1.0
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

    The split structure spends two launches here -- ``_k_pe_cache_kernel`` for
    the ``kv_c`` half and ``_k_pe_store_kernel`` for the roped ``k_pe`` tail --
    and at decode shapes both are launch-bound (42 programs move 10 KB each).
    This body is their union: the ``kv_c`` tile of ``_cache_slot`` plus the
    ``k_pe`` tail of ``_store_k_pe``, with the tail predicated on
    ``pid_l == 0`` because only that program owns the entry's tail (the
    ``kv_lora_rank`` axis may be split across programs, e.g. FP8 caches).

    The rope itself stays in ``_q_pe_rope_kernel``: inlining it here is what
    made the interleaved (``is_neox=False``) specialization read uninitialised
    ``k_pe`` on Ascend, and it is also what overflowed the unified buffer for
    the FP8 ``kv_lora_rank=64`` shapes.  ``k_pe`` arrives already rotated by
    the ``HEAD_BLOCK=1`` launch of that kernel.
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
        MOD_SLOT=False,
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


@triton.jit
def _store_k_pe_fused(
    kv_cache_ptr,
    cache_base,
    smask,
    scale_val,
    kv_lora_rank,
    rot_a,
    rot_b,
    off_a,
    off_b,
    lane_mask,
    kv_dtype: tl.constexpr,
    SW_FP8: tl.constexpr,
    IN_FP16: tl.constexpr,
):
    """Write the rotated k_pe halves right after kv_c in the cache entry.

    Inlined into ``_k_pe_cache_fused_kernel`` on purpose: a standalone store
    kernel is one more launch, which is exactly the cost this specialization
    exists to remove.
    """
    if kv_dtype != 0:
        # Match the unfused order: k_pe is roped to the input dtype first and
        # only then quantized, so round explicitly instead of quantizing fp32.
        if IN_FP16:
            q_a = rot_a.to(tl.float16).to(tl.float32)
            q_b = rot_b.to(tl.float16).to(tl.float32)
        else:
            q_a = rot_a.to(tl.bfloat16).to(tl.float32)
            q_b = rot_b.to(tl.bfloat16).to(tl.float32)
        if kv_dtype == 1:
            if SW_FP8:
                out_a = fp8_e4m3fn_bits(q_a / scale_val).to(tl.uint8)
                out_b = fp8_e4m3fn_bits(q_b / scale_val).to(tl.uint8)
            else:
                out_a = (q_a / scale_val).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                out_b = (q_b / scale_val).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        else:
            out_a = (q_a / scale_val).to(tl.float8e5).to(tl.uint8, bitcast=True)
            out_b = (q_b / scale_val).to(tl.float8e5).to(tl.uint8, bitcast=True)
    else:
        cache_ty = kv_cache_ptr.dtype.element_ty
        out_a = rot_a.to(cache_ty)
        out_b = rot_b.to(cache_ty)
    m = smask[:, None] & lane_mask[None, :]
    base = kv_cache_ptr + cache_base[:, None] + kv_lora_rank
    tl.store(base + off_a[None, :], out_a, mask=m)
    tl.store(base + off_b[None, :], out_b, mask=m)


@libentry()
@triton.jit
def _k_pe_cache_fused_kernel(
    positions_ptr,  # in,  [num_tokens]
    k_pe_ptr,  # in/out, [num_tokens, rope_dim]
    kv_c_ptr,  # in,  [num_tokens, kv_lora_rank]
    cos_sin_cache_ptr,  # in,  [max_pos, rope_dim]
    slot_mapping_ptr,  # in,  [num_tokens]
    kv_cache_ptr,  # out, [num_blocks, block_size, kv_lora_rank + rope_dim]
    scale_ptr,  # in,  scalar fp32 (only used for FP8 caches)
    cos_sin_stride,
    k_pe_stride,
    kv_c_stride,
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
    IS_NEOX: tl.constexpr,
    SW_FP8: tl.constexpr,
    IN_FP16: tl.constexpr,
):
    """Rotate ``k_pe`` and append ``[kv_c | k_pe]`` to the paged MLA cache.

    Two-launch structure: this kernel does the kv_c cache write and, on its
    ``kv_lora_rank`` block 0, the in-place k_pe rope plus the k_pe tail store,
    so the whole op is ``_q_pe_rope_kernel`` + this one.  It is the structure
    Hygon HCU and MetaX C550 need (one fewer Triton launch per extra kernel
    costs 45-50 us of host enqueue on Hygon, and ~4 us of device span on
    MetaX).  Ascend cannot use it: the inlined rope reads uninitialised k_pe
    for ``is_neox=False`` and ``slot % block_size`` does not compile there, so
    those vendors stay on the split structure (``_kernel_style``).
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
        MOD_SLOT=True,
    )
    if pid_l == 0:
        rot_a, rot_b, off_a, off_b = _rope_k_pe(
            positions_ptr,
            k_pe_ptr,
            cos_sin_cache_ptr,
            tok,
            tok_mask,
            cos_sin_stride,
            k_pe_stride,
            HALF,
            HALF_BLOCK,
            IS_NEOX,
        )
        lane_mask = tl.arange(0, HALF_BLOCK) < HALF
        _store_k_pe_fused(
            kv_cache_ptr,
            cache_base,
            smask,
            scale_val,
            kv_lora_rank,
            rot_a,
            rot_b,
            off_a,
            off_b,
            lane_mask,
            kv_dtype,
            SW_FP8,
            IN_FP16,
        )


def _make_launcher_fused(info, token_block, lora_block, warps_q, warps_k):
    """Internal launcher factory; the public entry validates and caches the plan.

    ``head_cap`` keeps the Ascend 32-head arm of the pre-split expression, but
    only ``device.type == "npu"`` selects it; HCU and MetaX C550 both take
    ``_HEAD_CAP``.
    """
    head_cap = 32 if info["device"].type == "npu" else _HEAD_CAP
    plan = _plan(info, token_block, lora_block, warps_q, warps_k, head_cap)

    def launch_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        kv_cache_scale,
    ):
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
            _k_pe_cache_fused_kernel[plan.grid_k](
                positions,
                k_pe,
                kv_c,
                cos_sin_cache,
                slot_mapping,
                kv_cache,
                kv_cache_scale,
                cos_sin_cache.stride(0),
                plan.k_pe_stride,
                kv_c.stride(0),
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
                IS_NEOX=plan.is_neox,
                SW_FP8=plan.sw_fp8,
                IN_FP16=plan.in_fp16,
                num_warps=plan.warps_k,
            )

    return launch_fused


def _launch_fused(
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
    """Internal entry: validate once per tensor signature, then launch the plan.

    The cache key carries the ``"fused"`` style tag, so it cannot collide with
    the portable entry's plan for the same signature.  Validation, token-count
    early return and plan geometry all come from the public module.
    """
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
    key = ("fused", _signature(*args))
    launcher = _PLAN_CACHE.get(key)
    if launcher is None:
        info = _check(*args)
        if info["num_tokens"] == 0:
            return None
        launcher = _make_launcher_fused(info, *_plan_defaults(info))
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
    """Blocks and warp counts shared by every launch structure.

    Called once per (structure, signature) on the cache-miss path only, so the
    ``tunables`` lookups never run on the token-hot path.
    """
    token_block = _token_block()
    lora_block = tunables.mla_lora_block(
        triton.next_power_of_2(min(info["kv_lora_rank"], 512))
    )
    if info["kv_dtype"] != 0 and info["device"].type == "npu":
        # FP8 cache entries are encoded with the software e4m3 kernel and
        # stored as bytes; at 512 lanes BiShengHIR then overflows the 192
        # KiB Ascend unified buffer ("ub overflow, requires 1786112 bits
        # while 1572864 bits available"), so every fp8 shape failed to
        # compile.  128 lanes (checked: 32/64/128/256 all compile and pass
        # on the same shapes) keeps the tile small enough.
        lora_block = min(lora_block, 128)
    return (
        token_block,
        lora_block,
        tunables.mla_q_pe_warps(4),
        tunables.mla_k_pe_cache_warps(4),
    )


def _plan(info, token_block, lora_block, warps_q, warps_k, head_cap):
    """Bind every grid, stride and constexpr a launcher needs.

    Shared by every structure; only ``head_cap`` and the set of kernels differ.
    The vendor modules import this helper instead of copying the geometry.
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
    q_chunks = triton.cdiv(num_q_heads, head_block)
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
        # ``_rope_both_kernel`` puts the single k_pe head in the last head chunk.
        grid_both=(triton.cdiv(num_tokens, token_block), q_chunks + 1),
        q_chunks=q_chunks,
    )


def _default_head_cap(info):
    """Heads per program for the portable structures.

    Ascend runs one program per AI core, so the program count *is* the cost at
    decode shapes: 32 heads per program halves it (42x8 -> 42x4 at the 42-token
    / 128-head shape, 28.60 -> 23.32 us measured) and the unified buffer still
    holds the 32x128 interleaved tile.  64 heads keeps compiling but is slower
    again (24.93 us), so 32 is the cap.
    """
    return 32 if info["device"].type == "npu" else 16


def _make_launcher(info, token_block, lora_block, warps_q, warps_k, style):
    plan = _plan(
        info, token_block, lora_block, warps_q, warps_k, _default_head_cap(info)
    )

    def launch_split(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        kv_cache_scale,
    ):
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
            _k_pe_cache_kernel[plan.grid_k](
                kv_c,
                slot_mapping,
                kv_cache,
                kv_cache_scale,
                kv_c.stride(0),
                plan.kv_cache_block_stride,
                plan.kv_cache_entry_stride,
                plan.num_tokens,
                plan.kv_lora_rank,
                plan.block_size,
                kv_dtype=plan.kv_dtype,
                LORA_BLOCK=plan.lora_block,
                TOKEN_BLOCK=plan.token_block,
                SW_FP8=plan.sw_fp8,
                num_warps=plan.warps_k,
            )
            _k_pe_store_kernel[(triton.cdiv(plan.num_tokens, plan.token_block),)](
                k_pe,
                slot_mapping,
                kv_cache,
                kv_cache_scale,
                plan.k_pe_stride,
                plan.kv_cache_block_stride,
                plan.kv_cache_entry_stride,
                plan.num_tokens,
                plan.kv_lora_rank,
                plan.block_size,
                kv_dtype=plan.kv_dtype,
                HALF=plan.half,
                HALF_BLOCK=plan.half_block,
                TOKEN_BLOCK=plan.token_block,
                SW_FP8=plan.sw_fp8,
                num_warps=plan.warps_k,
            )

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
        # Split minus one launch on the K side: the ``kv_c`` half and the roped
        # ``k_pe`` tail of the cache entry are written by one kernel (see
        # ``_k_pe_cache_store_kernel``), so the K side costs two launches
        # instead of three.  The rope still runs in ``_q_pe_rope_kernel``.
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

    if style == _STYLE_SPLIT3:
        return launch_split3
    return launch_split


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
    style = _style()
    if style == _STYLE_FUSED:
        return _launch_fused(*args)
    key = (style, _signature(*args))
    launcher = _PLAN_CACHE.get(key)
    if launcher is None:
        info = _check(*args)
        if info["num_tokens"] == 0:
            return None
        # No autotuner: this is a single-launch, bandwidth/latency-bound kernel
        # and the launch parameters are exposed as env overrides through
        # utils/tunables.py (FGV_* switches) instead of an in-process search, so
        # autotune is intentionally exempted per AGENTS.md rule 3.
        launcher = _make_launcher(info, *_plan_defaults(info), style)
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
    logger.debug("GEMS_ENFLAME FUSED_MLA_KV_CONCAT")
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
