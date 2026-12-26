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

"""One shared q/k pe rope launch and one cache store replace the portable four.

Two launches: ``_rope_both_kernel`` rotates q_pe and k_pe together (the k_pe
single head rides in the last head chunk), and ``_k_pe_cache_store_kernel``
writes both halves of the cache entry.  Measured at the 42-token core point:
two launches 30.9 us against 38.2 us for the portable four-launch structure --
a launch costs ~4-5 us of fixed time on Ascend, so the extra two launches eat
~10% of the call.  The two-launch *fused* structure used by Hygon/MetaX is not
an option here: inlining the rope into the cache kernel reads uninitialised
``k_pe`` for ``is_neox=False``, and its ``slot % block_size`` address
expression fails to compile (BlockPtrAnalysis).

The bodies stay in this vendor file; validation, the plan cache, the plan
geometry and ``_k_pe_cache_store_kernel`` are byte-identical local copies of
the portable operator's helpers, so this module has no dependency on the
operator package.  ``head_cap`` is 32 here (16 on the other vendors) and the
fp8-cache ``lora_block`` clamp to 128 is applied by the plan helper, both
unchanged from the pre-split code.

``FGV_MLA_KERNEL_STYLE`` is deliberately not consulted: on Ascend this module
is what the operator runs.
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

# Ascend does not reassociate the encoder's ``* 512`` into the caller's
# division, so the materialisation barrier is dead weight here: dropping it
# is bit-identical on 910B4 and cuts 10-14% off the fp8 cache path (kernel
# 0.0583 -> 0.0524 ms at 42 tokens).
from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits

logger = logging.getLogger(__name__)


# Reused scratch buffers for the Ascend + TRITON_ALL_BLOCKS_PARALLEL=1 path.
# The buffer only ever backs one launch at a time (same stream, launch then
# copy back), so reusing it avoids paying an allocation + first-touch page
# fault on every call.  Keyed by (shape, dtype, device index); a differently
# shaped call gets its own buffer.
_SCRATCH_CACHE = {}


def _scratch_for(ref):
    key = (tuple(ref.shape), ref.dtype, ref.device.index)
    buf = _SCRATCH_CACHE.get(key)
    if buf is None:
        buf = torch.empty_like(ref)
        _SCRATCH_CACHE[key] = buf
    return buf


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
                val = fp8_e4m3fn_bits(val / scale_val, barrier=False).to(tl.uint8)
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
                out_lo = fp8_e4m3fn_bits(lo / scale_val, barrier=False).to(tl.uint8)
                out_hi = fp8_e4m3fn_bits(hi / scale_val, barrier=False).to(tl.uint8)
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
    This is the byte-identical copy of the portable plan geometry so the
    Ascend module can be delivered without the operator package.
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


# No-autotune exemption: TOKEN_BLOCK, LORA_BLOCK and the warp counts come from
# the shared ``_plan_defaults``, and ``head_cap`` is the measured constant below;
# the two-launch structure is the optimisation, so a timed sweep would only
# re-derive constants the plan already owns.

# Ascend runs one program per AI core, so ``head_cap`` is 32 here: it halves the
# program count at decode shapes (42x8 -> 42x4 at the 42-token / 128-head
# shape, 28.60 -> 23.32 us measured) and the unified buffer still holds the
# 32x128 interleaved tile.  64 heads is slower again (24.93 us).
_HEAD_CAP = 32


@libentry()
@triton.jit
def _rope_both_kernel(
    positions_ptr,  # in,  [num_tokens]
    q_pe_ptr,  # in,   [num_tokens, num_heads, rope_dim]
    q_pe_out_ptr,  # out, same layout as q_pe
    k_pe_ptr,  # in/out, [num_tokens, rope_dim]
    cos_sin_cache_ptr,  # in,  [max_pos, rope_dim] as [cos(half) | sin(half)]
    cos_sin_stride,
    q_pe_stride_t,
    q_pe_stride_h,
    k_pe_stride_t,
    num_q_heads,
    num_tokens,
    Q_CHUNKS: tl.constexpr,
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    IS_NEOX: tl.constexpr,
):
    """Rope ``q_pe`` and ``k_pe`` in one launch.

    Program ``(pid_t, pid_h)`` rotates ``HEAD_BLOCK`` q heads while
    ``pid_h == Q_CHUNKS`` handles the single ``k_pe`` head of the same tokens,
    so the two in-place ropes that used to be two launches become one.  The q
    path and the k path touch disjoint tensors, which is what makes the merge
    safe here -- unlike inlining the rope into the cache kernel, where the
    cache write would read ``k_pe`` before the rope kernel had produced it.
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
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

    # The two halves are written as two separate bodies on purpose: Ascend's
    # BlockPtrAnalysis rejects a program-id branch that *selects a pointer*
    # ("ConvertTritonIRToLinalgIR PassManager::run failed"), while branching on
    # the program id and running different address arithmetic in each branch
    # compiles.  They touch disjoint tensors, so no ordering is implied.
    if pid_h < Q_CHUNKS:
        heads = pid_h * HEAD_BLOCK + tl.max_contiguous(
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
        out_base = (
            q_pe_out_ptr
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
            tl.store(out_base + lane3, (lo * cos3 - hi * sin3).to(out_ty), mask=mask)
            tl.store(
                out_base + HALF + lane3, (hi * cos3 + lo * sin3).to(out_ty), mask=mask
            )
        else:
            wide = tl.arange(0, 2 * HALF_BLOCK)
            wide_mask = wide < 2 * HALF
            wmask = head_tok[:, :, None] & wide_mask[None, None, :]
            full = tl.load(base + wide[None, None, :], mask=wmask, other=0.0).to(
                tl.float32
            )
            even, odd = tl.split(
                tl.reshape(full, (TOKEN_BLOCK, HEAD_BLOCK, HALF_BLOCK, 2))
            )
            out_even = (even * cos3 - odd * sin3).to(out_ty)
            out_odd = (odd * cos3 + even * sin3).to(out_ty)
            packed = tl.join(out_even, out_odd)
            tl.store(
                out_base + wide[None, None, :],
                tl.reshape(packed, (TOKEN_BLOCK, HEAD_BLOCK, 2 * HALF_BLOCK)),
                mask=wmask,
            )
    else:
        # ``k_pe`` has a single head, so its rope is a 2-D body over
        # (TOKEN_BLOCK, rope_dim); no head axis means no wasted lanes.
        base_k = k_pe_ptr + tok[:, None] * k_pe_stride_t
        out_kty = base_k.dtype.element_ty
        kmask = tok_mask[:, None] & lane_mask[None, :]
        if IS_NEOX:
            lo_k = tl.load(base_k + lane[None, :], mask=kmask, other=0.0).to(tl.float32)
            hi_k = tl.load(base_k + HALF + lane[None, :], mask=kmask, other=0.0).to(
                tl.float32
            )
            tl.store(
                base_k + lane[None, :],
                (lo_k * cos_vals - hi_k * sin_vals).to(out_kty),
                mask=kmask,
            )
            tl.store(
                base_k + HALF + lane[None, :],
                (hi_k * cos_vals + lo_k * sin_vals).to(out_kty),
                mask=kmask,
            )
        else:
            wide_k = tl.arange(0, 2 * HALF_BLOCK)
            kmask_w = tok_mask[:, None] & (wide_k < 2 * HALF)[None, :]
            full_k = tl.load(base_k + wide_k[None, :], mask=kmask_w, other=0.0).to(
                tl.float32
            )
            even_k, odd_k = tl.split(tl.reshape(full_k, (TOKEN_BLOCK, HALF_BLOCK, 2)))
            out_even_k = (even_k * cos_vals - odd_k * sin_vals).to(out_kty)
            out_odd_k = (odd_k * cos_vals + even_k * sin_vals).to(out_kty)
            packed_k = tl.join(out_even_k, out_odd_k)
            tl.store(
                base_k + wide_k[None, :],
                tl.reshape(packed_k, (TOKEN_BLOCK, 2 * HALF_BLOCK)),
                mask=kmask_w,
            )


@libentry()
@triton.jit
def _rope_both_kernel_cached(
    positions_ptr,  # in,  [num_tokens]
    q_pe_ptr,  # in,   [num_tokens, num_heads, rope_dim]
    q_pe_out_ptr,  # out, same layout as q_pe
    k_pe_ptr,  # in/out, [num_tokens, rope_dim]
    cos_sin_cache_ptr,  # in,  [max_pos, rope_dim] as [cos(half) | sin(half)]
    cos_sin_stride,
    q_pe_stride_t,
    q_pe_stride_h,
    k_pe_stride_t,
    kv_c_ptr,  # in,  [num_tokens, kv_lora_rank] (STORE_CACHE only)
    slot_mapping_ptr,  # in,  [num_tokens] (STORE_CACHE only)
    kv_cache_ptr,  # out, [num_blocks, block_size, kv_lora_rank + rope_dim]
    kv_cache_scale_ptr,  # in,  scalar fp32, unused for auto caches
    kv_c_stride,
    block_stride,
    entry_stride,
    kv_lora_rank,
    block_size,
    num_q_heads,
    num_tokens,
    Q_CHUNKS: tl.constexpr,
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    LORA_BLOCK: tl.constexpr,
    STORE_CACHE: tl.constexpr,
    IS_NEOX: tl.constexpr,
):
    """Rope ``q_pe`` and ``k_pe`` in one launch.

    Program ``(pid_t, pid_h)`` rotates ``HEAD_BLOCK`` q heads while
    ``pid_h == Q_CHUNKS`` handles the single ``k_pe`` head of the same tokens,
    so the two in-place ropes that used to be two launches become one.  The q
    path and the k path touch disjoint tensors, which is what makes the merge
    safe here -- unlike inlining the rope into the cache kernel, where the
    cache write would read ``k_pe`` before the rope kernel had produced it.

    ``STORE_CACHE`` folds the cache store of ``_k_pe_cache_store_kernel`` into
    the single k_pe program: it roped ``k_pe`` in registers, so it can write the
    entry's k_pe tail without a second launch or a cross-program dependency.
    Only the narrow decode-shaped gate in ``_merge_cache_path`` turns this on, and
    there ``LORA_BLOCK`` covers the whole ``kv_lora_rank`` (one program owns the
    kv_c half of the entry); every other shape compiles the old body.
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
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

    # The two halves are written as two separate bodies on purpose: Ascend's
    # BlockPtrAnalysis rejects a program-id branch that *selects a pointer*
    # ("ConvertTritonIRToLinalgIR PassManager::run failed"), while branching on
    # the program id and running different address arithmetic in each branch
    # compiles.  They touch disjoint tensors, so no ordering is implied.
    if pid_h < Q_CHUNKS:
        heads = pid_h * HEAD_BLOCK + tl.max_contiguous(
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
        out_base = (
            q_pe_out_ptr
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
            tl.store(out_base + lane3, (lo * cos3 - hi * sin3).to(out_ty), mask=mask)
            tl.store(
                out_base + HALF + lane3, (hi * cos3 + lo * sin3).to(out_ty), mask=mask
            )
        else:
            wide = tl.arange(0, 2 * HALF_BLOCK)
            wide_mask = wide < 2 * HALF
            wmask = head_tok[:, :, None] & wide_mask[None, None, :]
            full = tl.load(base + wide[None, None, :], mask=wmask, other=0.0).to(
                tl.float32
            )
            even, odd = tl.split(
                tl.reshape(full, (TOKEN_BLOCK, HEAD_BLOCK, HALF_BLOCK, 2))
            )
            out_even = (even * cos3 - odd * sin3).to(out_ty)
            out_odd = (odd * cos3 + even * sin3).to(out_ty)
            packed = tl.join(out_even, out_odd)
            tl.store(
                out_base + wide[None, None, :],
                tl.reshape(packed, (TOKEN_BLOCK, HEAD_BLOCK, 2 * HALF_BLOCK)),
                mask=wmask,
            )
    else:
        # ``k_pe`` has a single head, so its rope is a 2-D body over
        # (TOKEN_BLOCK, rope_dim); no head axis means no wasted lanes.
        base_k = k_pe_ptr + tok[:, None] * k_pe_stride_t
        out_kty = base_k.dtype.element_ty
        kmask = tok_mask[:, None] & lane_mask[None, :]
        if IS_NEOX:
            lo_k = tl.load(base_k + lane[None, :], mask=kmask, other=0.0).to(tl.float32)
            hi_k = tl.load(base_k + HALF + lane[None, :], mask=kmask, other=0.0).to(
                tl.float32
            )
            tl.store(
                base_k + lane[None, :],
                (lo_k * cos_vals - hi_k * sin_vals).to(out_kty),
                mask=kmask,
            )
            tl.store(
                base_k + HALF + lane[None, :],
                (hi_k * cos_vals + lo_k * sin_vals).to(out_kty),
                mask=kmask,
            )
        else:
            wide_k = tl.arange(0, 2 * HALF_BLOCK)
            kmask_w = tok_mask[:, None] & (wide_k < 2 * HALF)[None, :]
            full_k = tl.load(base_k + wide_k[None, :], mask=kmask_w, other=0.0).to(
                tl.float32
            )
            even_k, odd_k = tl.split(tl.reshape(full_k, (TOKEN_BLOCK, HALF_BLOCK, 2)))
            out_even_k = (even_k * cos_vals - odd_k * sin_vals).to(out_kty)
            out_odd_k = (odd_k * cos_vals + even_k * sin_vals).to(out_kty)
            packed_k = tl.join(out_even_k, out_odd_k)
            tl.store(
                base_k + wide_k[None, :],
                tl.reshape(packed_k, (TOKEN_BLOCK, 2 * HALF_BLOCK)),
                mask=kmask_w,
            )
            if STORE_CACHE:
                # The same program just produced the roped k_pe halves, so it
                # can append the whole entry without waiting for another
                # launch: kv_c is copied and the tail comes from registers.
                idx = tl.arange(0, LORA_BLOCK)
                lmask = idx < kv_lora_rank
                cache_slot = _cache_slot(
                    kv_c_ptr,
                    slot_mapping_ptr,
                    kv_cache_ptr,
                    kv_cache_scale_ptr,
                    tok,
                    tok_mask,
                    kv_c_stride,
                    block_stride,
                    entry_stride,
                    kv_lora_rank,
                    block_size,
                    idx,
                    lmask,
                    kv_dtype=0,
                    SW_FP8=False,
                    MOD_SLOT=False,
                )
                cache_base, smask = cache_slot[0], cache_slot[1]
                # ``_store_k_pe`` copies the two halves of an already-roped
                # k_pe, but here the values are still in even/odd order, so
                # write them interleaved instead (the same order ``packed_k``
                # stores into k_pe just above).
                tail_base = kv_cache_ptr + cache_base[:, None] + kv_lora_rank
                lane2 = tl.arange(0, HALF_BLOCK)
                tail_mask = smask[:, None] & (lane2 < HALF)[None, :]
                even_off = (2 * lane2)[None, :]
                tl.store(tail_base + even_off, out_even_k, mask=tail_mask)
                tl.store(tail_base + even_off + 1, out_odd_k, mask=tail_mask)


def _head_cap(info):
    """32 heads per program on Ascend, 16 elsewhere (the pre-split rule)."""
    return _HEAD_CAP if info["device"].type == "npu" else 16


# Decode-shaped merge gate.  Only the 42-token MLA point (128 q heads, rope dim
# 128, interleaved, auto cache) folds the cache store into the rope kernel; the
# plan must also cover kv_lora_rank with a single LORA_BLOCK chunk so that one
# program owns the whole kv_c half of the entry.  Every other shape keeps the
# two-launch body byte-identically.
_MERGE_CACHE_TOKENS = 64


def _merge_cache_path(info):
    return (
        info["device"].type == "npu"
        and info["kv_dtype"] == 0
        and not info["is_neox"]
        and info["rope_dim"] == 128
        and info["num_q_heads"] == 128
        and info["kv_lora_rank"] == 512
        and info["num_tokens"] <= _MERGE_CACHE_TOKENS
    )


def _make_launcher(info, token_block, lora_block, warps_q, warps_k):
    plan = _plan(info, token_block, lora_block, warps_q, warps_k, _head_cap(info))
    merge_cache = _merge_cache_path(info) and plan.lora_block >= plan.kv_lora_rank

    def launch_split2(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        kv_cache_scale,
    ):
        # Two launches for the whole operator: ``_rope_both_kernel`` rotates
        # q_pe and k_pe together, ``_k_pe_cache_store_kernel`` writes both
        # halves of the cache entry.  At decode token counts every launch here
        # costs ~4-5 us of fixed cost, which is most of the gap to the
        # bandwidth ceiling, so cutting the launch count is the optimisation
        # that matters (see ascend/reports/20261130-op3-point.md).
        # Ascend + TRITON_ALL_BLOCKS_PARALLEL=1 miscompiles an in-place
        # read/write of one buffer across many programs: token 0's q_pe rows
        # stay unwritten, deterministically (tl.debug_barrier() does not help,
        # a separate output buffer does).  flag_gems exports that variable on
        # import, so production always has it.  Write q_pe through a scratch
        # buffer and copy the q_pe result back; k_pe/cache are unaffected.
        # Cost: one empty_like(q_pe) + a q_pe copy, npu + ABP=1 only.
        needs_out = (
            plan.device.type == "npu"
            and os.environ.get("TRITON_ALL_BLOCKS_PARALLEL") == "1"
        )
        logger.debug(
            "fused_mla_kv_concat: device=%s abp=%r scratch=%s",
            plan.device.type,
            os.environ.get("TRITON_ALL_BLOCKS_PARALLEL"),
            needs_out,
        )
        # The kernel writes every q_pe element (all tokens/heads/lanes; the
        # masks only trim out-of-range lanes), so copying the whole q_pe back
        # never publishes stale cached data.
        q_pe_out = _scratch_for(q_pe) if needs_out else q_pe
        with torch_device_fn.device(plan.device):
            if merge_cache:
                _rope_both_kernel_cached[plan.grid_both](
                    positions,
                    q_pe,
                    q_pe_out,
                    k_pe,
                    cos_sin_cache,
                    cos_sin_cache.stride(0),
                    q_pe.stride(0),
                    q_pe.stride(1),
                    plan.k_pe_stride,
                    kv_c,
                    slot_mapping,
                    kv_cache,
                    kv_cache_scale,
                    kv_c.stride(0),
                    plan.kv_cache_block_stride,
                    plan.kv_cache_entry_stride,
                    plan.kv_lora_rank,
                    plan.block_size,
                    plan.num_q_heads,
                    plan.num_tokens,
                    Q_CHUNKS=plan.q_chunks,
                    HALF=plan.half,
                    HALF_BLOCK=plan.half_block,
                    HEAD_BLOCK=plan.head_block,
                    TOKEN_BLOCK=plan.token_block,
                    LORA_BLOCK=plan.lora_block,
                    STORE_CACHE=True,
                    IS_NEOX=plan.is_neox,
                    num_warps=plan.warps_q,
                )
            else:
                # Shapes outside the merge gate compile the original kernel
                # body with the original argument list, so their codegen and
                # launch cost are unchanged.
                _rope_both_kernel[plan.grid_both](
                    positions,
                    q_pe,
                    q_pe_out,
                    k_pe,
                    cos_sin_cache,
                    cos_sin_cache.stride(0),
                    q_pe.stride(0),
                    q_pe.stride(1),
                    plan.k_pe_stride,
                    plan.num_q_heads,
                    plan.num_tokens,
                    Q_CHUNKS=plan.q_chunks,
                    HALF=plan.half,
                    HALF_BLOCK=plan.half_block,
                    HEAD_BLOCK=plan.head_block,
                    TOKEN_BLOCK=plan.token_block,
                    IS_NEOX=plan.is_neox,
                    num_warps=plan.warps_q,
                )
            if q_pe_out is not q_pe:
                q_pe.copy_(q_pe_out)
            if not merge_cache:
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

    return launch_split2


def _launch(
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
    """Validate once per tensor signature, then launch the cached plan."""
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
    key = ("split2", _signature(*args))
    launcher = _PLAN_CACHE.get(key)
    if launcher is None:
        info = _check(*args)
        if info["num_tokens"] == 0:
            return None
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

    Ascend two-launch implementation; ``kv_cache_scale`` is ignored for
    ``kv_cache_dtype="auto"`` caches.
    """
    logger.debug("GEMS FUSED_MLA_KV_CONCAT (ascend split2)")
    return _launch(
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
