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

"""Hygon HCU (gfx936) split-KV dense MLA decode with tiered fallback.

Dispatch order for supported single-token causal BF16/FP16 decode shapes:
1. Direct-LDS split-KV kernel (``flash_mla_splitk_dlds_kernel``) using pure
   public ``tle.gpu.shared_linear_layout`` allocations over plain unswizzled KV
   cache (no env vars, no caller pre-swizzling). Gated by public TLE API
   availability and a one-time cached compile probe keyed by shape-critical
   parameters (probe skipped during CUDA graph capture; OOM and unrelated
   errors are re-raised).
2. Stock pure-Triton 2-loop peeled ``block_ptr`` split-KV kernel
   (``flash_mla_splitk_attn_kernel``) with ``tl.exp2``, constexpr ``HEAD_DIM``
   strides, ``sched_latency="mmac5-ds10"``, and wave-quantized ``num_splits``.
3. Portable ``flash_mla_generic`` fallback for unsupported shapes, dtypes, or
   compile/API incompatibilities.
"""

import functools
import logging
import math

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language.gpu as tle_gpu
except Exception:
    tle_gpu = None

from flaggems_vllm.ops.flash_mla import _force_triton_flash_mla
from flaggems_vllm.ops.flash_mla import flash_mla as flash_mla_generic
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_LOG2E = 1.4426950408889634
_BLOCK_H = 64
_BLOCK_N = 16
_NUM_WARPS = 4
_NUM_STAGES = 1
_MIN_SPLITS = 1
_MAX_SPLITS = 16
_KPACK = 4
_DEFAULT_NUM_CUS = 80
_CTAS_PER_CU = 2
_DLDS_RESCALE_TOL = 6.0
_COMBINE_BLOCK_H_SMALL = 64
_COMBINE_BLOCK_D_SMALL = 256
_COMBINE_WARPS_SMALL = 4
_COMBINE_BLOCK_H_LARGE = 128
_COMBINE_BLOCK_D_LARGE = 128
_COMBINE_WARPS_LARGE = 8

# Canonical direct-LDS caller-swizzle bases for [16, 256] (sw3) and [16, 64] (kpe).
_SW3_256_BASES = (
    (0, 1),
    (0, 2),
    (0, 4),
    (0, 8),
    (0, 16),
    (4, 0),
    (8, 0),
    (1, 8),
    (2, 16),
    (0, 32),
    (0, 64),
    (0, 128),
)
_KPE_64_BASES = (
    (0, 1),
    (0, 2),
    (0, 4),
    (0, 8),
    (0, 16),
    (0, 32),
    (1, 8),
    (2, 0),
    (4, 0),
    (8, 0),
)

_NUM_CUS_CACHE: dict[int, int] = {}
_DIRECT_LDS_PROBE_CACHE: dict[tuple[int, torch.dtype, int, int, int, bool], bool] = {}


@functools.lru_cache(maxsize=1)
def _has_direct_lds_api() -> bool:
    """True when public TLE exposes ``shared_linear_layout`` smem primitives.

    Uses only public TLE API checks (no private pass/option/version probes);
    actual compiler/arch support is validated once by a cached compile probe.
    """
    if tle_gpu is None:
        return False
    return all(
        hasattr(tle_gpu, name)
        for name in ("shared_linear_layout", "alloc", "local_ptr", "smem")
    )


@functools.lru_cache(maxsize=1)
def _hcu_compile_option_names() -> frozenset[str]:
    """Return supported HIPOptions field names on the active HCU backend."""
    try:
        from triton.backends import backends

        opts_cls = getattr(backends["hcu"].compiler, "HIPOptions", None)
    except Exception:
        opts_cls = None
    if opts_cls is None:
        try:
            from triton.backends.hcu.compiler import HIPOptions as opts_cls
        except Exception:
            opts_cls = None
    fields = getattr(opts_cls, "__dataclass_fields__", None)
    return frozenset(fields) if fields else frozenset()


def _is_compile_or_api_error(exc: BaseException) -> bool:
    """True for compile/API incompatibility errors safe to fall back from."""
    if isinstance(exc, torch.OutOfMemoryError):
        return False
    comp_err = getattr(triton, "CompilationError", None)
    if comp_err is not None and isinstance(exc, comp_err):
        return True
    if isinstance(exc, (TypeError, AttributeError, ValueError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        return any(
            tok in msg
            for tok in (
                "direct-LDS",
                "shared_linear_layout",
                "PassManager",
                "CompilationError",
                "pv_fast",
                "unsupported",
                "HSACO",
                "mlir",
            )
        )
    return False


def _get_device_index(device: torch.device) -> int:
    return int(
        device.index if device.index is not None else torch.cuda.current_device()
    )


def _is_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _get_num_cus(device: torch.device) -> int:
    dev_idx = _get_device_index(device)
    cached = _NUM_CUS_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        num_cus = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
    except Exception:
        num_cus = _DEFAULT_NUM_CUS
    num_cus = max(1, num_cus)
    _NUM_CUS_CACHE[dev_idx] = num_cus
    return num_cus


def _choose_num_splits(
    n_head_groups: int,
    b: int,
    max_seqlen_pad: int,
    block_size: int,
    device: torch.device,
    *,
    is_direct_lds: bool,
) -> tuple[int, int]:
    """Select split count via a wave-quantization cost model.

    Minimizes ``waves * tiles_per_split + combine_overhead`` across candidate
    split counts while keeping ``split_len`` page-aligned to
    ``lcm(_BLOCK_N, block_size)``.
    """
    page_align = math.lcm(_BLOCK_N, block_size)
    wave_ctas = _CTAS_PER_CU * _get_num_cus(device)
    base_ctas = max(1, n_head_groups * b)
    base_overhead = 50 if is_direct_lds else 25
    per_split_overhead = 10 if is_direct_lds else 6

    best_ns = 1
    best_split_len = math.ceil(max_seqlen_pad / page_align) * page_align
    best_cost = float("inf")

    for ns in range(_MIN_SPLITS, _MAX_SPLITS + 1):
        split_len = math.ceil(math.ceil(max_seqlen_pad / ns) / page_align) * page_align
        tiles_per_split = math.ceil(split_len / _BLOCK_N)
        waves = math.ceil((base_ctas * ns) / wave_ctas)
        overhead = 0 if ns == 1 else (base_overhead + per_split_overhead * ns)
        cost = waves * tiles_per_split + overhead
        if cost < best_cost:
            best_cost = cost
            best_ns = ns
            best_split_len = split_len

    return best_ns, best_split_len


@triton.jit
def flash_mla_splitk_dlds_kernel(
    Q,
    Kv_cache,
    Req_to_tokens,
    B_seq_len,
    O_accum,
    LSE_accum,
    sm_scale_log2e,
    split_len,
    stride_q_b,
    stride_q_h,
    stride_bt_b,
    stride_oa_split,
    stride_oa_b,
    stride_oa_h,
    stride_lse_split,
    stride_lse_b,
    head_num,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RESCALE_TOL: tl.constexpr,
    OUT_DIRECT: tl.constexpr,
    SW3_BASES: tl.constexpr,
    KPE_BASES: tl.constexpr,
):
    """Tier 1: plain-KV direct-LDS kernel with kPE-first overlap and safe tail."""
    m_id = tl.program_id(0)
    b_id = tl.program_id(1)
    s_id = tl.program_id(2)

    HALF_DV: tl.constexpr = HEAD_DIM_V // 2
    ROPE_DIM: tl.constexpr = HEAD_DIM - HEAD_DIM_V
    offs_h = m_id * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < head_num

    seq_len = tl.load(B_seq_len + b_id)
    kv_start = s_id * split_len
    kv_end = tl.minimum(kv_start + split_len, seq_len)
    n_tok = tl.maximum(kv_end - kv_start, 0)
    n_full = n_tok // BLOCK_N
    rem = n_tok - n_full * BLOCK_N

    offs_n = tl.arange(0, BLOCK_N)
    offs_half = tl.arange(0, HALF_DV)
    offs_kpe = tl.arange(0, ROPE_DIM)

    q_row = b_id * stride_q_b + offs_h[:, None] * stride_q_h
    q0 = tl.load(Q + q_row + offs_half[None, :], mask=mask_h[:, None], other=0.0)
    q1 = tl.load(
        Q + q_row + (HALF_DV + offs_half)[None, :], mask=mask_h[:, None], other=0.0
    )
    q_pe = tl.load(
        Q + q_row + (HEAD_DIM_V + offs_kpe)[None, :], mask=mask_h[:, None], other=0.0
    )

    # Bijective sw3/kpe read permutation over plain [16, 256] / [16, 64] tiles.
    r_qk = offs_n[:, None]
    c_qk = offs_half[None, :]
    rr_qk = (c_qk // 128) + ((r_qk % 2) * 2) + (((c_qk // 32) % 4) * 4)
    c07_qk = c_qk % 8
    c3_qk = (c_qk // 8) % 2
    c4_qk = (c_qk // 16) % 2
    c7_qk = (c_qk // 128) % 2
    r0_qk = r_qk % 2
    c3n_qk = c3_qk + c7_qk - 2 * c3_qk * c7_qk
    c4n_qk = c4_qk + r0_qk - 2 * c4_qk * r0_qk
    cc_qk = c07_qk + c3n_qk * 8 + c4n_qk * 16 + (r_qk // 2) * 32
    qk_off = rr_qk * HEAD_DIM + cc_qk

    pe_c07 = (offs_kpe % 8)[None, :]
    pe_c3 = ((offs_kpe // 8) % 2)[None, :]
    pe_r0 = (offs_n % 2)[:, None]
    pe_c3n = pe_c3 + pe_r0 - 2 * pe_c3 * pe_r0
    pe_col = pe_c07 + pe_c3n * 8 + (offs_kpe // 16)[None, :] * 16
    pe_off = tl.max_contiguous(
        tl.multiple_of(offs_n[:, None] * HEAD_DIM + pe_col, [1, 4]), [1, 4]
    )

    sw3_layout: tl.constexpr = tle_gpu.shared_linear_layout(offset_bases=SW3_BASES)
    kpe_layout: tl.constexpr = tle_gpu.shared_linear_layout(offset_bases=KPE_BASES)
    sA = tle_gpu.alloc(
        (BLOCK_N, HALF_DV), q0.dtype, scope=tle_gpu.smem, layout=sw3_layout
    )
    sB = tle_gpu.alloc(
        (BLOCK_N, HALF_DV), q0.dtype, scope=tle_gpu.smem, layout=sw3_layout
    )
    sPE = tle_gpu.alloc(
        (BLOCK_N, ROPE_DIM), q0.dtype, scope=tle_gpu.smem, layout=kpe_layout
    )

    e_max = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, HALF_DV], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, HALF_DV], dtype=tl.float32)
    bt_base = Req_to_tokens + b_id * stride_bt_b

    # Hot loop: strictly full tiles [0, n_full), unmasked direct-to-LDS loads.
    for tile in tl.range(0, n_full, num_stages=1):
        tok = kv_start + tile * BLOCK_N
        page_id = tl.load(bt_base + tok // PAGE_SIZE)
        row_start = page_id * PAGE_SIZE + (tok % PAGE_SIZE)
        kv_row_base = Kv_cache + row_start * HEAD_DIM

        kPE_raw = tl.load(kv_row_base + HEAD_DIM_V + pe_off, cache_modifier=".cg")
        tl.store(tle_gpu.local_ptr(sPE), kPE_raw)
        kA_raw = tl.load(kv_row_base + qk_off, cache_modifier=".ca")
        tl.store(tle_gpu.local_ptr(sA), kA_raw)
        kB_raw = tl.load(kv_row_base + qk_off + HALF_DV, cache_modifier=".ca")
        tl.store(tle_gpu.local_ptr(sB), kB_raw)

        kPE = tl.load(tle_gpu.local_ptr(sPE))
        qk = tl.dot(q_pe, tl.trans(kPE))
        kA = tl.load(tle_gpu.local_ptr(sA))
        kB = tl.load(tle_gpu.local_ptr(sB))
        qk = tl.dot(q0, tl.trans(kA), acc=qk)
        qk = tl.dot(q1, tl.trans(kB), acc=qk)

        qk = qk * sm_scale_log2e
        local_max = tl.max(qk, axis=1)
        new_max = tl.where(local_max > e_max + RESCALE_TOL, local_max, e_max)
        re_scale = tl.exp2(e_max - new_max)
        p = tl.exp2(qk - new_max[:, None])
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        if tl.max(new_max - e_max) > 0.0:
            acc0 = acc0 * re_scale[:, None]
            acc1 = acc1 * re_scale[:, None]
        e_max = new_max
        p_bf16 = p.to(kA.dtype, fp_downcast_rounding="rtz")
        acc0 = tl.dot(p_bf16, kA, acc=acc0)
        acc1 = tl.dot(p_bf16, kB, acc=acc1)

    # Tail tile: masked raw load so NaN-poisoned or unmapped tail rows are never read.
    if rem > 0:
        tok = kv_start + n_full * BLOCK_N
        valid_n = offs_n < rem
        page_id = tl.load(bt_base + tok // PAGE_SIZE)
        row_start = page_id * PAGE_SIZE + (tok % PAGE_SIZE)
        tail_row_ptr = Kv_cache + (row_start + offs_n[:, None]) * HEAD_DIM
        tail_mask = valid_n[:, None]
        k0_t = tl.load(tail_row_ptr + offs_half[None, :], mask=tail_mask, other=0.0)
        k1_t = tl.load(
            tail_row_ptr + (HALF_DV + offs_half)[None, :], mask=tail_mask, other=0.0
        )
        kpe_t = tl.load(
            tail_row_ptr + (HEAD_DIM_V + offs_kpe)[None, :], mask=tail_mask, other=0.0
        )
        qk = tl.dot(q0, tl.trans(k0_t))
        qk = tl.dot(q1, tl.trans(k1_t), acc=qk)
        qk = tl.dot(q_pe, tl.trans(kpe_t), acc=qk)
        qk = qk * sm_scale_log2e
        qk = tl.where(valid_n[None, :], qk, float("-inf"))
        local_max = tl.max(qk, axis=1)
        new_max = tl.maximum(e_max, local_max)
        re_scale = tl.exp2(e_max - new_max)
        p = tl.exp2(qk - new_max[:, None])
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        acc0 = acc0 * re_scale[:, None]
        acc1 = acc1 * re_scale[:, None]
        e_max = new_max
        p_bf16 = p.to(k0_t.dtype, fp_downcast_rounding="rtz")
        acc0 = tl.dot(p_bf16, k0_t, acc=acc0)
        acc1 = tl.dot(p_bf16, k1_t, acc=acc1)

    valid_rows = e_sum > 0.0
    safe_sum = tl.where(valid_rows, e_sum, 1.0)
    inv = (1.0 / safe_sum)[:, None]
    oa_base = (
        O_accum
        + s_id * stride_oa_split
        + b_id * stride_oa_b
        + offs_h[:, None] * stride_oa_h
    )
    tl.store(
        oa_base + offs_half[None, :],
        (acc0 * inv).to(O_accum.dtype.element_ty),
        mask=mask_h[:, None],
    )
    tl.store(
        oa_base + (HALF_DV + offs_half)[None, :],
        (acc1 * inv).to(O_accum.dtype.element_ty),
        mask=mask_h[:, None],
    )
    if not OUT_DIRECT:
        lse = tl.where(valid_rows, tl.log2(safe_sum) + e_max, float("-inf"))
        tl.store(
            LSE_accum + s_id * stride_lse_split + b_id * stride_lse_b + offs_h,
            lse,
            mask=mask_h,
        )


@triton.jit
def flash_mla_splitk_attn_kernel(
    Q,
    Kv_cache,
    Req_to_tokens,
    B_seq_len,
    O_accum,
    LSE_accum,
    sm_scale_log2e,
    split_len,
    stride_q_b,
    stride_q_h,
    stride_bt_b,
    stride_oa_split,
    stride_oa_b,
    stride_oa_h,
    stride_lse_split,
    stride_lse_b,
    head_num,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_ROWS: tl.constexpr,
    PV_FIRST: tl.constexpr,
    OUT_DIRECT: tl.constexpr,
):
    """Tier 2: stock pure-Triton 2-loop peeled block_ptr split-KV kernel."""
    m_id = tl.program_id(0)
    b_id = tl.program_id(1)
    s_id = tl.program_id(2)

    HALF_DV: tl.constexpr = HEAD_DIM_V // 2
    ROPE_DIM: tl.constexpr = HEAD_DIM - HEAD_DIM_V
    offs_h = m_id * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < head_num

    seq_len = tl.load(B_seq_len + b_id)
    kv_start = s_id * split_len
    kv_end = tl.minimum(kv_start + split_len, seq_len)
    n_tok = tl.maximum(kv_end - kv_start, 0)
    n_full = n_tok // BLOCK_N
    rem = n_tok - n_full * BLOCK_N

    offs_c = tl.arange(0, HALF_DV)
    offs_kpe = tl.arange(0, ROPE_DIM)
    q_row = b_id * stride_q_b + offs_h[:, None] * stride_q_h
    q0 = tl.load(Q + q_row + offs_c[None, :], mask=mask_h[:, None], other=0.0)
    q1 = tl.load(
        Q + q_row + (HALF_DV + offs_c)[None, :], mask=mask_h[:, None], other=0.0
    )
    q_pe = tl.load(
        Q + q_row + (HEAD_DIM_V + offs_kpe)[None, :], mask=mask_h[:, None], other=0.0
    )

    e_max = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, HALF_DV], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, HALF_DV], dtype=tl.float32)
    bt_base = Req_to_tokens + b_id * stride_bt_b

    for tile in tl.range(0, n_full, num_stages=1):
        tok = kv_start + tile * BLOCK_N
        page_id = tl.load(bt_base + tok // PAGE_SIZE)
        row_start = page_id * PAGE_SIZE + (tok % PAGE_SIZE)
        bp_lo = tl.make_block_ptr(
            Kv_cache,
            [KV_ROWS, HEAD_DIM_V],
            [HEAD_DIM, 1],
            [row_start, 0],
            [BLOCK_N, HALF_DV],
            (1, 0),
        )
        bp_hi = tl.make_block_ptr(
            Kv_cache + HALF_DV,
            [KV_ROWS, HEAD_DIM_V],
            [HEAD_DIM, 1],
            [row_start, 0],
            [BLOCK_N, HALF_DV],
            (1, 0),
        )
        bp_pe = tl.make_block_ptr(
            Kv_cache + HEAD_DIM_V,
            [KV_ROWS, ROPE_DIM],
            [HEAD_DIM, 1],
            [row_start, 0],
            [BLOCK_N, ROPE_DIM],
            (1, 0),
        )
        k0 = tl.load(bp_lo)
        k1 = tl.load(bp_hi)
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), acc=qk)
        k_pe = tl.load(bp_pe)
        qk = tl.dot(q_pe, tl.trans(k_pe), acc=qk)
        qk = qk * sm_scale_log2e

        local_max = tl.max(qk, axis=1)
        new_max = tl.maximum(e_max, local_max)
        re_scale = tl.exp2(e_max - new_max)
        p = tl.exp2(qk - new_max[:, None])
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        acc0 = acc0 * re_scale[:, None]
        acc1 = acc1 * re_scale[:, None]
        e_max = new_max
        p_bf16 = p.to(k0.dtype, fp_downcast_rounding="rtz")
        if PV_FIRST:
            acc1 = tl.dot(p_bf16, k1, acc=acc1)
            acc0 = tl.dot(p_bf16, k0, acc=acc0)
        else:
            acc0 = tl.dot(p_bf16, k0, acc=acc0)
            acc1 = tl.dot(p_bf16, k1, acc=acc1)

    if rem > 0:
        tok = kv_start + n_full * BLOCK_N
        offs_n = tl.arange(0, BLOCK_N)
        valid_n = offs_n < rem
        page_id = tl.load(bt_base + tok // PAGE_SIZE)
        row_start = page_id * PAGE_SIZE + (tok % PAGE_SIZE)
        tail_row_ptr = Kv_cache + (row_start + offs_n[:, None]) * HEAD_DIM
        tail_mask = valid_n[:, None]
        k0 = tl.load(tail_row_ptr + offs_c[None, :], mask=tail_mask, other=0.0)
        k1 = tl.load(
            tail_row_ptr + (HALF_DV + offs_c)[None, :], mask=tail_mask, other=0.0
        )
        k_pe = tl.load(
            tail_row_ptr + (HEAD_DIM_V + offs_kpe)[None, :], mask=tail_mask, other=0.0
        )
        qk = tl.dot(q0, tl.trans(k0))
        qk = tl.dot(q1, tl.trans(k1), acc=qk)
        qk = tl.dot(q_pe, tl.trans(k_pe), acc=qk)
        qk = qk * sm_scale_log2e
        qk = tl.where(valid_n[None, :], qk, float("-inf"))
        local_max = tl.max(qk, axis=1)
        new_max = tl.maximum(e_max, local_max)
        re_scale = tl.exp2(e_max - new_max)
        p = tl.exp2(qk - new_max[:, None])
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        acc0 = acc0 * re_scale[:, None]
        acc1 = acc1 * re_scale[:, None]
        e_max = new_max
        p_bf16 = p.to(k0.dtype, fp_downcast_rounding="rtz")
        acc0 = tl.dot(p_bf16, k0, acc=acc0)
        acc1 = tl.dot(p_bf16, k1, acc=acc1)

    valid_rows = e_sum > 0.0
    safe_sum = tl.where(valid_rows, e_sum, 1.0)
    inv = (1.0 / safe_sum)[:, None]
    oa_base = (
        O_accum
        + s_id * stride_oa_split
        + b_id * stride_oa_b
        + offs_h[:, None] * stride_oa_h
    )
    tl.store(
        oa_base + offs_c[None, :],
        (acc0 * inv).to(O_accum.dtype.element_ty),
        mask=mask_h[:, None],
    )
    tl.store(
        oa_base + (HALF_DV + offs_c)[None, :],
        (acc1 * inv).to(O_accum.dtype.element_ty),
        mask=mask_h[:, None],
    )
    if not OUT_DIRECT:
        lse = tl.where(valid_rows, tl.log2(safe_sum) + e_max, float("-inf"))
        tl.store(
            LSE_accum + s_id * stride_lse_split + b_id * stride_lse_b + offs_h,
            lse,
            mask=mask_h,
        )


@triton.jit
def flash_mla_splitk_combine_kernel(
    O_accum,
    LSE_accum,
    O,
    stride_oa_split,
    stride_oa_b,
    stride_oa_h,
    stride_lse_split,
    stride_lse_b,
    stride_o_b,
    stride_o_h,
    head_num,
    HEAD_DIM_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b_id = tl.program_id(0)
    hb = tl.program_id(1)
    db = tl.program_id(2)

    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < head_num
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM_V

    max_lse = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(
            LSE_accum + s * stride_lse_split + b_id * stride_lse_b + offs_h,
            mask=mask_h,
            other=float("-inf"),
        )
        max_lse = tl.maximum(max_lse, lse_s)

    safe_max = tl.where(max_lse != float("-inf"), max_lse, 0.0)

    sum_w = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(
            LSE_accum + s * stride_lse_split + b_id * stride_lse_b + offs_h,
            mask=mask_h,
            other=float("-inf"),
        )
        active = mask_h & (lse_s > float("-inf"))
        w = tl.where(active, tl.exp2(lse_s - safe_max), 0.0)
        sum_w += w
        o_s = tl.load(
            O_accum
            + s * stride_oa_split
            + b_id * stride_oa_b
            + offs_h[:, None] * stride_oa_h
            + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc += w[:, None] * o_s

    safe_sum = tl.where(sum_w > 0.0, sum_w, 1.0)
    out = acc / safe_sum[:, None]
    tl.store(
        O + b_id * stride_o_b + offs_h[:, None] * stride_o_h + offs_d[None, :],
        out.to(O.dtype.element_ty),
        mask=mask_h[:, None] & mask_d[None, :],
    )


def _supports_hygon_splitk(
    q: torch.Tensor,
    block_table: torch.Tensor,
    blocked_k: torch.Tensor,
    max_seqlen_pad: int,
    block_size: int,
    b: int,
    s_q: int,
    cache_seqlens: torch.Tensor,
    h_q: int,
    h_kv: int,
    d: int,
    dv: int,
    causal: bool,
) -> bool:
    half_dv = dv // 2
    rope_dim = d - dv
    if not (
        causal is True
        and s_q == 1
        and b > 0
        and h_q > 0
        and h_kv == 1
        and d > dv > 0
        and (dv % 2) == 0
        and half_dv >= 16
        and (half_dv & (half_dv - 1)) == 0
        and rope_dim >= 16
        and (rope_dim & (rope_dim - 1)) == 0
        and max_seqlen_pad > 0
        and block_size >= _BLOCK_N
        and (block_size % _BLOCK_N) == 0
        and q.device.type == "cuda"
        and blocked_k.device == q.device
        and block_table.device == q.device
        and cache_seqlens.device == q.device
        and q.dtype in (torch.bfloat16, torch.float16)
        and blocked_k.dtype == q.dtype
        and blocked_k.numel() < 2**31
    ):
        return False
    if (
        q.dim() not in (3, 4)
        or q.shape[0] != b
        or q.shape[-2] != h_q
        or q.shape[-1] != d
    ):
        return False
    if q.dim() == 4 and q.shape[1] != s_q:
        return False
    if block_table.dim() != 2 or block_table.shape[0] != b or block_table.shape[1] < 1:
        return False
    if cache_seqlens.dim() != 1 or cache_seqlens.shape[0] != b:
        return False
    return blocked_k.shape[-1] == d


def _launch_combine(
    o_accum: torch.Tensor,
    lse_accum: torch.Tensor,
    b: int,
    s_q: int,
    h_q: int,
    dv: int,
    num_splits: int,
) -> torch.Tensor:
    if num_splits == 1:
        return o_accum.view([b, s_q, h_q, dv])

    if num_splits <= 3:
        cbh = _COMBINE_BLOCK_H_SMALL
        cbd = _COMBINE_BLOCK_D_SMALL
        cnw = _COMBINE_WARPS_SMALL
    else:
        cbh = _COMBINE_BLOCK_H_LARGE
        cbd = _COMBINE_BLOCK_D_LARGE
        cnw = _COMBINE_WARPS_LARGE

    o = torch.empty([b * s_q, h_q, dv], dtype=o_accum.dtype, device=o_accum.device)
    grid_combine = (b, triton.cdiv(h_q, cbh), triton.cdiv(dv, cbd))
    flash_mla_splitk_combine_kernel[grid_combine](
        o_accum,
        lse_accum,
        o,
        o_accum.stride(0),
        o_accum.stride(1),
        o_accum.stride(2),
        lse_accum.stride(0),
        lse_accum.stride(1),
        o.stride(0),
        o.stride(1),
        h_q,
        HEAD_DIM_V=dv,
        NUM_SPLITS=num_splits,
        BLOCK_H=cbh,
        BLOCK_D=cbd,
        num_warps=cnw,
        num_stages=1,
    )
    return o.view([b, s_q, h_q, dv])


def _run_hygon_direct_lds(
    q_flat: torch.Tensor,
    kv_flat: torch.Tensor,
    block_table_c: torch.Tensor,
    cache_seqlens_c: torch.Tensor,
    max_seqlen_pad: int,
    block_size: int,
    b: int,
    s_q: int,
    h_q: int,
    d: int,
    dv: int,
    n_head_groups: int,
    sm_scale_log2e: float,
    opt_names: frozenset[str],
    num_splits: int,
    split_len: int,
) -> torch.Tensor:
    o_accum = torch.empty(
        [num_splits, b, h_q, dv], dtype=q_flat.dtype, device=q_flat.device
    )
    if num_splits == 1:
        lse_accum = torch.empty([1], dtype=torch.float32, device=q_flat.device)
        stride_lse_split = 0
        stride_lse_b = 0
    else:
        lse_accum = torch.empty(
            [num_splits, b, h_q], dtype=torch.float32, device=q_flat.device
        )
        stride_lse_split = lse_accum.stride(0)
        stride_lse_b = lse_accum.stride(1)

    extra_opts = {}
    if "kpack" in opt_names:
        extra_opts["kpack"] = _KPACK
    if "waves_per_eu" in opt_names:
        extra_opts["waves_per_eu"] = 0

    grid_attn = (n_head_groups, b, num_splits)
    flash_mla_splitk_dlds_kernel[grid_attn](
        q_flat,
        kv_flat,
        block_table_c,
        cache_seqlens_c,
        o_accum,
        lse_accum,
        sm_scale_log2e,
        split_len,
        q_flat.stride(0),
        q_flat.stride(1),
        block_table_c.stride(0),
        o_accum.stride(0),
        o_accum.stride(1),
        o_accum.stride(2),
        stride_lse_split,
        stride_lse_b,
        h_q,
        BLOCK_H=_BLOCK_H,
        BLOCK_N=_BLOCK_N,
        PAGE_SIZE=block_size,
        HEAD_DIM_V=dv,
        HEAD_DIM=d,
        RESCALE_TOL=_DLDS_RESCALE_TOL,
        OUT_DIRECT=(num_splits == 1),
        SW3_BASES=_SW3_256_BASES,
        KPE_BASES=_KPE_64_BASES,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
        **extra_opts,
    )
    return _launch_combine(o_accum, lse_accum, b, s_q, h_q, dv, num_splits)


def _run_hygon_bp2(
    q_flat: torch.Tensor,
    kv_flat: torch.Tensor,
    block_table_c: torch.Tensor,
    cache_seqlens_c: torch.Tensor,
    max_seqlen_pad: int,
    block_size: int,
    b: int,
    s_q: int,
    h_q: int,
    d: int,
    dv: int,
    kv_rows: int,
    n_head_groups: int,
    sm_scale_log2e: float,
    opt_names: frozenset[str],
    kv_nbytes: int,
) -> torch.Tensor:
    num_splits, split_len = _choose_num_splits(
        n_head_groups,
        b,
        max_seqlen_pad,
        block_size,
        q_flat.device,
        is_direct_lds=False,
    )
    o_accum = torch.empty(
        [num_splits, b, h_q, dv], dtype=q_flat.dtype, device=q_flat.device
    )
    if num_splits == 1:
        lse_accum = torch.empty([1], dtype=torch.float32, device=q_flat.device)
        stride_lse_split = 0
        stride_lse_b = 0
    else:
        lse_accum = torch.empty(
            [num_splits, b, h_q], dtype=torch.float32, device=q_flat.device
        )
        stride_lse_split = lse_accum.stride(0)
        stride_lse_b = lse_accum.stride(1)

    extra_opts = {}
    if "kpack" in opt_names:
        extra_opts["kpack"] = _KPACK
    if "waves_per_eu" in opt_names:
        extra_opts["waves_per_eu"] = 1
    if "sched_latency" in opt_names:
        extra_opts["sched_latency"] = "mmac5-ds10"

    grid_attn = (n_head_groups, b, num_splits)
    flash_mla_splitk_attn_kernel[grid_attn](
        q_flat,
        kv_flat,
        block_table_c,
        cache_seqlens_c,
        o_accum,
        lse_accum,
        sm_scale_log2e,
        split_len,
        q_flat.stride(0),
        q_flat.stride(1),
        block_table_c.stride(0),
        o_accum.stride(0),
        o_accum.stride(1),
        o_accum.stride(2),
        stride_lse_split,
        stride_lse_b,
        h_q,
        BLOCK_H=_BLOCK_H,
        BLOCK_N=_BLOCK_N,
        PAGE_SIZE=block_size,
        HEAD_DIM_V=dv,
        HEAD_DIM=d,
        KV_ROWS=kv_rows,
        PV_FIRST=(kv_nbytes >= 2**31),
        OUT_DIRECT=(num_splits == 1),
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
        **extra_opts,
    )
    return _launch_combine(o_accum, lse_accum, b, s_q, h_q, dv, num_splits)


def _run_hygon_splitk(
    q: torch.Tensor,
    block_table: torch.Tensor,
    blocked_k: torch.Tensor,
    max_seqlen_pad: int,
    block_size: int,
    b: int,
    s_q: int,
    cache_seqlens: torch.Tensor,
    h_q: int,
    h_kv: int,
    d: int,
    dv: int,
) -> torch.Tensor:
    _ = h_kv
    opt_names = _hcu_compile_option_names()
    kv_rows = blocked_k.numel() // d
    n_head_groups = triton.cdiv(h_q, _BLOCK_H)
    sm_scale_log2e = (1.0 / math.sqrt(d)) * _LOG2E

    q_flat = q.contiguous().view([-1, h_q, d])
    kv_flat = blocked_k.contiguous().view([-1, d])
    block_table_c = block_table.contiguous()
    cache_seqlens_c = cache_seqlens.contiguous()

    # Tier 1: pure public TLE direct-LDS over plain KV cache.
    if _has_direct_lds_api() and d == 576 and dv == 512:
        ns_dlds, split_len_dlds = _choose_num_splits(
            n_head_groups,
            b,
            max_seqlen_pad,
            block_size,
            q.device,
            is_direct_lds=True,
        )
        probe_key = (
            _get_device_index(q.device),
            q.dtype,
            d,
            dv,
            block_size,
            ns_dlds > 1,
        )
        cached = _DIRECT_LDS_PROBE_CACHE.get(probe_key)
        if cached is True:
            return _run_hygon_direct_lds(
                q_flat,
                kv_flat,
                block_table_c,
                cache_seqlens_c,
                max_seqlen_pad,
                block_size,
                b,
                s_q,
                h_q,
                d,
                dv,
                n_head_groups,
                sm_scale_log2e,
                opt_names,
                ns_dlds,
                split_len_dlds,
            )
        if cached is None and not _is_stream_capturing():
            try:
                out = _run_hygon_direct_lds(
                    q_flat,
                    kv_flat,
                    block_table_c,
                    cache_seqlens_c,
                    max_seqlen_pad,
                    block_size,
                    b,
                    s_q,
                    h_q,
                    d,
                    dv,
                    n_head_groups,
                    sm_scale_log2e,
                    opt_names,
                    ns_dlds,
                    split_len_dlds,
                )
            except Exception as exc:
                if not _is_compile_or_api_error(exc):
                    raise
                logger.warning(
                    "flash_mla: hygon direct-LDS path unavailable (%s); "
                    "falling back to stock split-kv kernel",
                    exc,
                )
                _DIRECT_LDS_PROBE_CACHE[probe_key] = False
            else:
                _DIRECT_LDS_PROBE_CACHE[probe_key] = True
                return out

    # Tier 2: stock pure-Triton 2-loop peeled block_ptr split-KV kernel.
    return _run_hygon_bp2(
        q_flat,
        kv_flat,
        block_table_c,
        cache_seqlens_c,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        h_q,
        d,
        dv,
        kv_rows,
        n_head_groups,
        sm_scale_log2e,
        opt_names,
        blocked_k.nbytes,
    )


def flash_mla(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
):
    """Hygon HCU MLA decode entry point with tiered split-KV and generic fallback."""
    logger.debug("GEMS_HYGON FLASH_MLA")
    if not _force_triton_flash_mla() and _supports_hygon_splitk(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    ):
        try:
            with torch_device_fn.device(q.device):
                return _run_hygon_splitk(
                    q,
                    block_table,
                    blocked_k,
                    max_seqlen_pad,
                    block_size,
                    b,
                    s_q,
                    cache_seqlens,
                    h_q,
                    h_kv,
                    d,
                    dv,
                )
        except Exception as exc:
            if not _is_compile_or_api_error(exc):
                raise
            logger.warning(
                "flash_mla: hygon split-kv path unavailable (%s); "
                "falling back to generic kernel",
                exc,
            )

    # Tier 3: portable generic Triton implementation.
    return flash_mla_generic(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    )
