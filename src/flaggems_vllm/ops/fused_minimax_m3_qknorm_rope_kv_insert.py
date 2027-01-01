# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagGems/Triton MiniMax M3 preprocessing and paged KV insertion.

The main FP8 cache has identity scale, matching MiniMax M3 sparse attention's
reader. Norm and RoPE remain FP32 until the final BF16/FP8 store. This module
uses no vLLM compiled extension and does not quantize query tensors.
"""

import logging
from contextlib import nullcontext
from threading import local

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import device, torch_device_fn
from flaggems_vllm.runtime.backend import register_op_wrapper
from flaggems_vllm.utils import libentry
from flaggems_vllm.utils.fp8_encode import fp8_e4m3fn_bits
from flaggems_vllm.utils.libentry import major_version, minor_version

logger = logging.getLogger(__name__)

# Short contiguous batches benefit from one program per head and token.
_ASCEND_SINGLE_ROW_MAX_TOKENS = 64


@triton.jit
def _native_warp_sumsq(x):
    """Mirror the CUDA reference's four values per lane and XOR reduction."""
    matrix = tl.reshape(x, (32, 4))
    lanes = tl.arange(0, 32)
    x0 = tl.reshape(tl.gather(matrix, tl.full((32, 1), 0, tl.int32), 1), (32,))
    x1 = tl.reshape(tl.gather(matrix, tl.full((32, 1), 1, tl.int32), 1), (32,))
    x2 = tl.reshape(tl.gather(matrix, tl.full((32, 1), 2, tl.int32), 1), (32,))
    x3 = tl.reshape(tl.gather(matrix, tl.full((32, 1), 3, tl.int32), 1), (32,))
    sumsq = x0 * x0
    sumsq = tl.fma(x1, x1, sumsq)
    sumsq = tl.fma(x2, x2, sumsq)
    sumsq = tl.fma(x3, x3, sumsq)
    for shift in tl.static_range(5):
        sumsq += tl.gather(sumsq, lanes ^ (16 >> shift), 0)
    return tl.sum(tl.where(lanes == 0, sumsq, 0.0), 0)


@libentry()
@triton.jit
def _fused_minimax_m3_grouped_kernel(
    qkv,
    q_weight,
    k_weight,
    iq_weight,
    ik_weight,
    cos_sin,
    positions,
    slot_mapping,
    index_slot_mapping,
    kv_cache,
    index_cache,
    q_out,
    iq_out,
    KV_BLOCK_STRIDE: tl.constexpr,
    KV_KIND_STRIDE: tl.constexpr,
    KV_TOKEN_STRIDE: tl.constexpr,
    KV_HEAD_STRIDE: tl.constexpr,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    NIQ: tl.constexpr,
    ROT: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_INDEX: tl.constexpr,
    INSERT_KV: tl.constexpr,
    HAS_Q_OUT: tl.constexpr,
    HAS_IQ_OUT: tl.constexpr,
    FP8_KV: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    ROUND_FP32: tl.constexpr,
    PRESERVE_ROPE_ZERO_SIGN: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    first_head = tl.program_id(1) * BLOCK_HEAD
    head = first_head + tl.arange(0, BLOCK_HEAD)
    d = tl.arange(0, 128)
    V_END: tl.constexpr = NQ + 2 * NKV
    IQ_END: tl.constexpr = V_END + NIQ
    HEADS: tl.constexpr = IQ_END + 1 if HAS_INDEX else V_END
    valid = head < HEADS
    src_base = qkv + token * HEADS * 128 + head[:, None] * 128
    x = tl.load(src_base + d[None, :], valid[:, None], other=0).to(tl.float32)
    is_q = head < NQ
    is_k = (head >= NQ) & (head < NQ + NKV)
    is_v = (head >= NQ + NKV) & (head < V_END)
    is_iq = (head >= V_END) & (head < IQ_END)
    is_ik = head == IQ_END

    # The groups reuse one position, RoPE row and each participating weight.
    qw = tl.load(q_weight + d, first_head < NQ, other=0).to(tl.float32)
    kw = tl.load(
        k_weight + d,
        (first_head < NQ + NKV) & (first_head + BLOCK_HEAD > NQ),
        other=0,
    ).to(tl.float32)
    weights = tl.where(is_q[:, None], qw[None, :], kw[None, :])
    if HAS_INDEX:
        iqw = tl.load(
            iq_weight + d,
            (first_head < IQ_END) & (first_head + BLOCK_HEAD > V_END),
            other=0,
        ).to(tl.float32)
        ikw = tl.load(
            ik_weight + d,
            (first_head <= IQ_END) & (first_head + BLOCK_HEAD > IQ_END),
            other=0,
        ).to(tl.float32)
        weights = tl.where(is_iq[:, None], iqw[None, :], weights)
        weights = tl.where(is_ik[:, None], ikw[None, :], weights)
    variance = tl.sum(x * x, axis=1) / 128.0 + EPS
    if ROUND_FP32:
        # Approximate reciprocal square root can cross an E4M3 rounding
        # midpoint. Match the CPU reference's separate FP32 sqrt and divide.
        rms = tl.div_rn(1.0, tl.sqrt_rn(variance))
    else:
        rms = tl.rsqrt(variance)
    norm = (x * rms[:, None]) * (1.0 + weights)
    partner_d = tl.where(d < ROT, d ^ (ROT // 2), d)
    partner = tl.gather(
        norm, tl.broadcast_to(partner_d[None, :], (BLOCK_HEAD, 128)), axis=1
    )
    pos = tl.load(positions + token)
    phase = d % (ROT // 2)
    c = tl.load(cos_sin + pos * ROT + phase, d < ROT, other=1).to(tl.float32)
    s = tl.load(cos_sin + pos * ROT + ROT // 2 + phase, d < ROT, other=0).to(tl.float32)
    if ROUND_FP32:
        first = norm * c[None, :] - partner * s[None, :]
        second = norm * c[None, :] + partner * s[None, :]
    else:
        if PRESERVE_ROPE_ZERO_SIGN:
            # Avoid lowering negation to +0.0 - x on HCU and PPU. That
            # maps +0.0 to +0.0 instead of flipping its sign before the FMA.
            partner_bits = partner.to(tl.uint32, bitcast=True)
            neg_partner = (partner_bits ^ 0x80000000).to(tl.float32, bitcast=True)
        else:
            neg_partner = -partner
        first = tl.fma(norm, c[None, :], neg_partner * s[None, :])
        second = tl.fma(norm, c[None, :], partner * s[None, :])
    result = tl.where(
        d[None, :] < ROT, tl.where(d[None, :] < ROT // 2, first, second), norm
    )
    result = tl.where(is_v[:, None], x, result)

    store_qkv = valid & ~is_v
    if HAS_Q_OUT:
        tl.store(
            q_out + token * NQ * 128 + head[:, None] * 128 + d[None, :],
            result,
            is_q[:, None],
        )
        store_qkv &= ~is_q
    if HAS_IQ_OUT:
        tl.store(
            iq_out + token * NIQ * 128 + (head[:, None] - V_END) * 128 + d[None, :],
            result,
            is_iq[:, None],
        )
        store_qkv &= ~is_iq
    tl.store(src_base + d[None, :], result, store_qkv[:, None])

    if INSERT_KV:
        # Only groups intersecting a cache-writing head need to read slots or
        # encode E4M3 bytes. Most Q-only groups can finish at the query store.
        if (first_head < V_END) & (first_head + BLOCK_HEAD > NQ):
            slot = tl.load(slot_mapping + token).to(tl.int64)
            if slot >= 0:
                kv_head = tl.where(is_k, head - NQ, head - (NQ + NKV))
                kind = tl.where(is_k, 0, 1)
                offset = (
                    (slot // BLOCK_SIZE) * KV_BLOCK_STRIDE
                    + kind * KV_KIND_STRIDE
                    + (slot % BLOCK_SIZE) * KV_TOKEN_STRIDE
                    + kv_head * KV_HEAD_STRIDE
                )
                if FP8_KV:
                    cached = fp8_e4m3fn_bits(result).to(tl.uint8)
                else:
                    cached = result
                tl.store(
                    kv_cache + offset[:, None] + d[None, :],
                    cached,
                    (is_k | is_v)[:, None],
                )
        if HAS_INDEX:
            if (first_head <= IQ_END) & (first_head + BLOCK_HEAD > IQ_END):
                index_slot = tl.load(index_slot_mapping + token).to(tl.int64)
                if index_slot >= 0:
                    tl.store(
                        index_cache
                        + index_slot * 128
                        + tl.broadcast_to(d[None, :], (BLOCK_HEAD, 128)),
                        result,
                        is_ik[:, None],
                    )


@libentry()
@triton.jit
def _fused_minimax_m3_kernel(
    qkv,
    q_weight,
    k_weight,
    iq_weight,
    ik_weight,
    cos_sin,
    positions,
    slot_mapping,
    index_slot_mapping,
    kv_cache,
    index_cache,
    q_out,
    iq_out,
    KV_BLOCK_STRIDE: tl.constexpr,
    KV_KIND_STRIDE: tl.constexpr,
    KV_TOKEN_STRIDE: tl.constexpr,
    KV_HEAD_STRIDE: tl.constexpr,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    NIQ: tl.constexpr,
    ROT: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_INDEX: tl.constexpr,
    INSERT_KV: tl.constexpr,
    HAS_Q_OUT: tl.constexpr,
    HAS_IQ_OUT: tl.constexpr,
    FP8_KV: tl.constexpr,
    NATIVE_WARP_REDUCTION: tl.constexpr = True,
    SOFTWARE_FP8: tl.constexpr = False,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    packed_heads: tl.constexpr = NQ + 2 * NKV + (NIQ + 1 if HAS_INDEX else 0)
    src = qkv + token.to(tl.int64) * packed_heads * 128 + head * 128 + d
    x = tl.load(src).to(tl.float32)
    is_v = (head >= NQ + NKV) & (head < NQ + 2 * NKV)

    if is_v:
        result = x
    else:
        # Load within each branch: Ascend's lowering cannot merge pointers
        # with different base allocations across this control flow.
        if head < NQ:
            weights = tl.load(q_weight + d)
        elif head < NQ + NKV:
            weights = tl.load(k_weight + d)
        elif HAS_INDEX and head < NQ + 2 * NKV + NIQ:
            weights = tl.load(iq_weight + d)
        else:
            weights = tl.load(ik_weight + d)
        weights = weights.to(tl.float32)
        if NATIVE_WARP_REDUCTION:
            sumsq = _native_warp_sumsq(x)
        else:
            sumsq = tl.sum(x * x, axis=0)
        rms = tl.rsqrt(sumsq / 128.0 + EPS)
        normalized = (x * rms) * (1.0 + weights)

        # NeoX pairs the two halves of the rotary prefix. The remaining
        # dimensions retain their RMSNorm values.
        partner_d = tl.where(d < ROT, d ^ (ROT // 2), d)
        partner = tl.gather(normalized, partner_d, 0)
        pos = tl.load(positions + token)
        phase_d = d % (ROT // 2)
        c = tl.load(cos_sin + pos * ROT + phase_d, mask=d < ROT, other=1).to(tl.float32)
        s = tl.load(cos_sin + pos * ROT + ROT // 2 + phase_d, mask=d < ROT, other=0).to(
            tl.float32
        )
        # Explicit FMA preserves the native fused-RoPE rounding order.
        first = tl.fma(normalized, c, -partner * s)
        second = tl.fma(normalized, c, partner * s)
        result = tl.where(d < ROT, tl.where(d < ROT // 2, first, second), normalized)

        if HAS_Q_OUT and head < NQ:
            tl.store(q_out + token.to(tl.int64) * NQ * 128 + head * 128 + d, result)
        elif HAS_IQ_OUT and head >= NQ + 2 * NKV and head < NQ + 2 * NKV + NIQ:
            index_head = head - NQ - 2 * NKV
            tl.store(
                iq_out + token.to(tl.int64) * NIQ * 128 + index_head * 128 + d, result
            )
        else:
            tl.store(src, result)

    if INSERT_KV:
        if head >= NQ and head < NQ + 2 * NKV:
            slot = tl.load(slot_mapping + token).to(tl.int64)
            if slot >= 0:
                is_key = head < NQ + NKV
                kv_head = tl.where(is_key, head - NQ, head - NQ - NKV)
                kind = tl.where(is_key, 0, 1)
                target = (
                    (slot // BLOCK_SIZE) * KV_BLOCK_STRIDE
                    + kind * KV_KIND_STRIDE
                    + (slot % BLOCK_SIZE) * KV_TOKEN_STRIDE
                    + kv_head * KV_HEAD_STRIDE
                    + d
                )
                if FP8_KV:
                    if SOFTWARE_FP8:
                        encoded = fp8_e4m3fn_bits(result).to(tl.uint8)
                    else:
                        encoded = result.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                    tl.store(kv_cache + target, encoded)
                else:
                    tl.store(kv_cache + target, result)
        elif HAS_INDEX and head == NQ + 2 * NKV + NIQ:
            index_slot = tl.load(index_slot_mapping + token).to(tl.int64)
            if index_slot >= 0:
                tl.store(index_cache + index_slot * 128 + d, result)


def _launch_minimax_m3(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: torch.Tensor | None,
    index_k_norm_weight: torch.Tensor | None,
    num_index_heads: int,
    slot_mapping: torch.Tensor | None,
    index_slot_mapping: torch.Tensor | None,
    kv_cache: torch.Tensor | None,
    index_cache: torch.Tensor | None,
    block_size: int,
    q_out: torch.Tensor | None,
    index_q_out: torch.Tensor | None,
    kv_cache_dtype: str,
) -> None:
    """Same mutation/gather contract as vLLM's MiniMax M3 fused wrapper."""
    if qkv.device.type not in ("cuda", "npu", "musa") or qkv.dtype != torch.bfloat16:
        raise NotImplementedError(
            "M3 cache writer requires CUDA, Ascend or MUSA BF16 QKV"
        )
    assert num_heads > 0 and num_kv_heads > 0 and num_index_heads >= 0
    assert eps >= 0
    ascend_main = qkv.device.type == "npu" and num_index_heads == 0 and kv_cache is None
    if ascend_main:
        if qkv.ndim != 2 or qkv.stride(1) != 1 or qkv.stride(0) < qkv.shape[1]:
            raise ValueError(
                "Expected disjoint packed QKV rows with unit feature stride"
            )
    else:
        assert qkv.is_contiguous()
    assert positions.dtype == torch.int64 and positions.device == qkv.device
    assert positions.is_contiguous()
    assert positions.numel() >= qkv.shape[0]
    assert cos_sin_cache.dtype == qkv.dtype and cos_sin_cache.is_contiguous()
    assert cos_sin_cache.device == qkv.device
    assert rotary_dim in (8, 16, 32, 64, 128)
    assert cos_sin_cache.ndim == 2 and cos_sin_cache.shape[1] == rotary_dim
    has_index = num_index_heads > 0
    insert_kv = kv_cache is not None
    packed_heads = (
        num_heads + 2 * num_kv_heads + (num_index_heads + 1 if has_index else 0)
    )
    assert qkv.ndim == 2 and qkv.shape[1] == packed_heads * 128
    for weight in (q_norm_weight, k_norm_weight):
        assert (
            weight.dtype == qkv.dtype
            and weight.numel() == 128
            and weight.is_contiguous()
        )
        assert weight.device == qkv.device
    if has_index:
        for weight in (index_q_norm_weight, index_k_norm_weight):
            assert (
                weight is not None
                and weight.dtype == qkv.dtype
                and weight.numel() == 128
            )
            assert weight.is_contiguous() and weight.device == qkv.device
    fp8_kv = kv_cache_dtype in ("fp8", "fp8_e4m3")
    if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
        raise NotImplementedError(
            "MiniMax M3 FlagGems supports BF16 or FP8 E4M3 main KV only"
        )
    if qkv.device.type == "npu" and fp8_kv:
        raise NotImplementedError("Ascend MiniMax supports BF16 KV cache only")
    if insert_kv:
        assert block_size > 0
        assert has_index and slot_mapping is not None and index_cache is not None
        assert slot_mapping.dtype == torch.int64 and slot_mapping.device == qkv.device
        assert slot_mapping.numel() >= qkv.shape[0] and slot_mapping.is_contiguous()
        if device.vendor_name in ("thead", "hygon", "mthreads") and kv_cache.ndim == 4:
            # The vendor vLLM packs K and V along the last dimension. A metadata
            # view provides the same strides as the logical cache ABI.
            assert kv_cache.shape[1:] == (num_kv_heads, block_size, 256)
            assert kv_cache.stride(-1) == 1
            kv_cache = kv_cache.view(
                kv_cache.shape[0], num_kv_heads, block_size, 2, 128
            ).permute(0, 3, 2, 1, 4)
        assert kv_cache.ndim == 5 and kv_cache.shape[1] == 2
        assert (
            kv_cache.shape[2:] == (block_size, num_kv_heads, 128)
            and kv_cache.stride(-1) == 1
        )
        assert kv_cache.dtype == (torch.uint8 if fp8_kv else qkv.dtype)
        assert kv_cache.device == index_cache.device == qkv.device
        assert index_cache.dtype == qkv.dtype and index_cache.is_contiguous()
        assert index_cache.ndim >= 2 and index_cache.shape[-1] == 128
        if index_slot_mapping is None:
            index_slot_mapping = slot_mapping
        assert (
            index_slot_mapping.dtype == torch.int64
            and index_slot_mapping.device == qkv.device
        )
        assert (
            index_slot_mapping.numel() >= qkv.shape[0]
            and index_slot_mapping.is_contiguous()
        )
        cache_strides = kv_cache.stride()[:4]
    else:
        cache_strides = (0, 0, 0, 0)
    for output, heads in ((q_out, num_heads), (index_q_out, num_index_heads)):
        if output is not None:
            assert output.dtype == qkv.dtype and output.is_contiguous()
            assert (
                output.device == qkv.device
                and output.numel() == qkv.shape[0] * heads * 128
            )
    if ascend_main and q_out is not None and q_out.numel():
        if any(
            torch._C._overlaps(q_out, tensor)
            for tensor in (qkv, q_norm_weight, k_norm_weight, cos_sin_cache, positions)
        ):
            raise ValueError("Ascend q_out must not share storage with inputs")
    if index_q_out is not None:
        assert has_index
    if qkv.shape[0] == 0:
        return
    kernel = _fused_minimax_m3_kernel
    head_programs = packed_heads
    extra_meta = ()
    num_warps = 1
    if device.vendor_name in ("thead", "hygon", "mthreads"):
        if device.vendor_name == "thead":
            from flaggems_vllm.runtime.backend._thead.ops.fused_minimax_m3_qknorm_rope_kv_insert import (  # noqa: E501
                launch_config,
            )
        elif device.vendor_name == "hygon":
            from flaggems_vllm.runtime.backend._hygon.ops.fused_minimax_m3_qknorm_rope_kv_insert import (  # noqa: E501
                launch_config,
            )
        else:
            from flaggems_vllm.runtime.backend._mthreads.ops.fused_minimax_m3_qknorm_rope_kv_insert import (  # noqa: E501
                launch_config,
            )

        block_head, num_warps = launch_config(qkv.shape[0], packed_heads)
        head_programs = triton.cdiv(packed_heads, block_head)
        kernel = _fused_minimax_m3_grouped_kernel
        extra_meta = (
            block_head,
            device.vendor_name == "mthreads" and fp8_kv,
            device.vendor_name in ("hygon", "thead"),
        )
        logger.debug(
            "GEMS_%s FUSED_MINIMAX_M3_QKNORM_ROPE_KV_INSERT",
            device.vendor_name.upper(),
        )
    elif device.vendor_name == "metax":
        # Reuse the public mutation schema and validation; only the kernel
        # launch is vendor-specific. Avoid registering a second custom op.
        from flaggems_vllm.runtime.backend._metax.ops.fused_minimax_m3_qknorm_rope_kv_insert import (  # noqa: E501
            _fused_minimax_m3_kernel as metax_kernel,
        )
        from flaggems_vllm.runtime.backend._metax.ops.fused_minimax_m3_qknorm_rope_kv_insert import (  # noqa: E501
            use_dual_q,
        )

        group_q = use_dual_q(num_heads, fp8_kv)
        logger.debug("GEMS_METAX MINIMAX_M3 %s", "DUAL_Q" if group_q else "SINGLE_Q")
        kernel = metax_kernel
        head_programs -= num_heads // 2 if group_q else 0
        extra_meta = (group_q,)
    elif qkv.device.type == "npu":
        logger.debug("GEMS_ASCEND FUSED_MINIMAX_M3_QKNORM_ROPE_KV_INSERT")
        # Ascend has no CUDA warp; use a vector reduction while preserving the
        # packed ABI's FP32 norm/RoPE and final BF16 store.
        extra_meta = (False,)
    else:
        logger.debug("GEMS FUSED_MINIMAX_M3_QKNORM_ROPE_KV_INSERT")
        # Ampere cannot lower a native E4M3 cast. The byte encoder preserves
        # the same KV cache format on these devices.
        if device.vendor_name == "nvidia" and fp8_kv:
            extra_meta = (True, torch.cuda.get_device_capability(qkv.device) < (8, 9))
    grid = (qkv.shape[0], head_programs)
    tensors = (
        qkv,
        q_norm_weight,
        k_norm_weight,
        index_q_norm_weight if has_index else q_norm_weight,
        index_k_norm_weight if has_index else k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        index_slot_mapping,
        kv_cache,
        index_cache,
        q_out,
        index_q_out,
    )
    meta = (
        *cache_strides,
        num_heads,
        num_kv_heads,
        num_index_heads,
        rotary_dim,
        float(eps),
        block_size,
        has_index,
        insert_kv,
        q_out is not None,
        index_q_out is not None,
        fp8_kv,
        *extra_meta,
    )
    with torch_device_fn.device(qkv.device):
        if ascend_main and (
            not qkv.is_contiguous() or qkv.shape[0] > _ASCEND_SINGLE_ROW_MAX_TOKENS
        ):
            from flaggems_vllm.models.minimax_m3.ascend.ops.fused_minimax_m3_qknorm_rope_kv_insert import (
                _main_qk_norm_rope,
            )

            _main_qk_norm_rope(
                qkv,
                q_norm_weight,
                k_norm_weight,
                cos_sin_cache,
                positions,
                num_heads,
                num_kv_heads,
                rotary_dim,
                eps,
                q_out,
            )
            return
        if kernel is _fused_minimax_m3_grouped_kernel:
            return _launch_grouped(grid, tensors, meta, num_warps)
        kernel[grid](*tensors, *meta, num_warps=num_warps, enable_fp_fusion=False)


_grouped_launch = local()
# Same compiled launch ABI as LibEntry.run.
_FULL_LAUNCH_ABI = (3, 3) <= (major_version, minor_version) <= (3, 9)


def _launch_grouped(grid, tensors, meta, num_warps):
    # Validation fixes pointer dtypes for each cache format. Only reuse the
    # last aligned, fully populated launch. Meta includes strides and FP8 mode.
    # Retain no input tensors and always submit on the current stream.
    key = None
    kernel = _fused_minimax_m3_grouped_kernel
    alignment = kernel.divisibility
    if _FULL_LAUNCH_ABI and all(
        t is not None and t.data_ptr() % alignment == 0 for t in tensors
    ):
        key = (tensors[0].device, grid, num_warps, meta)
        previous = getattr(_grouped_launch, "last", None)
        if previous is not None and previous[0] == key:
            previous[1](*tensors, *meta)
            return
    if device.vendor_name == "hygon":
        from flaggems_vllm.runtime.backend._hygon.ops.fused_minimax_m3_qknorm_rope_kv_insert import (  # noqa: E501
            flat_memory_lowering,
        )

        # Buffer addressing specializes on storage size. Cache only flat
        # kernels, for which the same layout can use a different allocation.
        compiler_context = flat_memory_lowering()
    else:
        compiler_context = nullcontext(True)
    with compiler_context as can_cache:
        compiled, _ = kernel[grid](
            *tensors, *meta, num_warps=num_warps, enable_fp_fusion=False
        )
    if can_cache and key is not None:
        _grouped_launch.last = (key, compiled[(*grid, 1)])


def _fused_minimax_m3_op(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: torch.Tensor | None,
    index_k_norm_weight: torch.Tensor | None,
    num_index_heads: int,
    slot_mapping: torch.Tensor | None,
    index_slot_mapping: torch.Tensor | None,
    kv_cache: torch.Tensor | None,
    index_cache: torch.Tensor | None,
    block_size: int,
    q_out: torch.Tensor | None,
    index_q_out: torch.Tensor | None,
    kv_cache_dtype: str,
) -> None:
    return _minimax_m3_impl.implementation(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        num_heads,
        num_kv_heads,
        rotary_dim,
        eps,
        index_q_norm_weight,
        index_k_norm_weight,
        num_index_heads,
        slot_mapping,
        index_slot_mapping,
        kv_cache,
        index_cache,
        block_size,
        q_out,
        index_q_out,
        kv_cache_dtype,
    )


_fused_minimax_m3_op = torch.library.custom_op(
    "flaggems_vllm::fused_minimax_m3_qknorm_rope_kv_insert",
    _fused_minimax_m3_op,
    mutates_args=("qkv", "kv_cache", "index_cache", "q_out", "index_q_out"),
)


def fused_minimax_m3_qknorm_rope_kv_insert(
    qkv,
    q_norm_weight,
    k_norm_weight,
    cos_sin_cache,
    positions,
    num_heads,
    num_kv_heads,
    rotary_dim,
    eps,
    index_q_norm_weight=None,
    index_k_norm_weight=None,
    num_index_heads=0,
    slot_mapping=None,
    index_slot_mapping=None,
    kv_cache=None,
    index_cache=None,
    block_size=0,
    q_out=None,
    index_q_out=None,
    kv_cache_dtype="auto",
):
    # Supply all arguments to the internal op. Optional mutable tensors with
    # schema defaults otherwise hit a PyTorch 2.11 version-counter bug when
    # trailing None/default arguments are omitted by dispatcher canonicalization.
    return _fused_minimax_m3_op(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        num_heads,
        num_kv_heads,
        rotary_dim,
        eps,
        index_q_norm_weight,
        index_k_norm_weight,
        num_index_heads,
        slot_mapping,
        index_slot_mapping,
        kv_cache,
        index_cache,
        block_size,
        q_out,
        index_q_out,
        kv_cache_dtype,
    )


_minimax_m3_impl = register_op_wrapper(
    fused_minimax_m3_qknorm_rope_kv_insert, _launch_minimax_m3
)


__all__ = ["fused_minimax_m3_qknorm_rope_kv_insert"]


@_fused_minimax_m3_op.register_fake
def _fake_fused_minimax_m3(*args, **kwargs):
    # All results are mutations of existing buffers, including optional
    # gathered Q/index-Q. This keeps the same compile boundary as native.
    return None
