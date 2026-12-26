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

"""Hygon HCU (gfx936) split-KV dense MLA decode implementation of ``flash_mla``.

Splits KV sequences across workgroups to saturate all 80 CUs, uses ``BLOCK_N=16``
and split-PV ``[64, 256]`` accumulators via ``tl.make_block_ptr`` to eliminate
VGPR register spills, and folds softmax rescales with a lazy reference-max update.
When the HCU compiler provides ``triton.language.extra.hip`` direct-LDS primitives
and ``HIPOptions`` compile options, QK and KPE loads use swizzled direct-to-LDS
addressing; otherwise it runs standard ``block_ptr`` loads or falls back to the
generic kernel for unsupported shapes. The split-KV hot path enables the HCU
in-thread-transpose lowering when the environment does not override it, which
moves the K transpose out of shared memory and cuts most VGPR spills.
"""

import contextlib
import functools
import logging
import math
import os

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import hip as tl_hip
except Exception:
    tl_hip = None

from flaggems_vllm.ops.flash_mla import _force_triton_flash_mla
from flaggems_vllm.ops.flash_mla import flash_mla as flash_mla_generic
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BLOCK_H = 64
_BLOCK_N = 16
_NUM_WARPS = 4
_NUM_STAGES = 1
_MIN_SPLITS = 1
_MAX_SPLITS = 16
_DV2_MAX_PAD = 12288
_RESCALE_TOL = 4.0
_KPACK = 4
_WAVES_PER_EU = 0
_COMBINE_BLOCK_H = 64
_COMBINE_BLOCK_D = 256

_hcu_direct_lds_load = getattr(tl_hip, "direct_lds_load", None)
_hcu_pv_dot = getattr(tl_hip, "pv_dot", None)
_hcu_dot_operand_nocvt = getattr(tl_hip, "dot_operand_nocvt", None)
_hcu_lane_any = getattr(tl_hip, "lane_any", None)

_DIRECT_LDS_READY = all(
    fn is not None
    for fn in (
        _hcu_direct_lds_load,
        _hcu_pv_dot,
        _hcu_dot_operand_nocvt,
        _hcu_lane_any,
    )
)
_LANE_ANY_READY = _hcu_lane_any is not None
_BASE_HCU_OPTS = (
    ("waves_per_eu", _WAVES_PER_EU),
    ("kpack", _KPACK),
    ("use_in_thread_transpose", True),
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


@triton.jit
def flash_mla_splitk_attn_kernel(
    Q,
    Kv_cache,
    Req_to_tokens,
    B_seq_len,
    O_accum,
    LSE_accum,
    sm_scale,
    split_len,
    stride_q_b,
    stride_q_h,
    stride_kv_bs,
    stride_block_table_b,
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
    CACHE_MOD: tl.constexpr,
    KV_ROWS: tl.constexpr,
    RESCALE_TOL: tl.constexpr,
    USE_DIRECT_LDS: tl.constexpr,
    USE_LANE_ANY: tl.constexpr,
):
    m_id = tl.program_id(0)
    b_id = tl.num_programs(1) - 1 - tl.program_id(1)
    s_id = tl.program_id(2)

    HALF_DV: tl.constexpr = HEAD_DIM_V // 2
    head_base = m_id * BLOCK_H
    offs_h = head_base + tl.arange(0, BLOCK_H)
    mask_h = offs_h < head_num

    seq_len = tl.load(B_seq_len + b_id)
    kv_start = s_id * split_len
    kv_end = tl.minimum(kv_start + split_len, seq_len)
    n_tiles = tl.cdiv(tl.maximum(kv_end - kv_start, 0), BLOCK_N)

    offs_n = tl.arange(0, BLOCK_N)
    offs_c = tl.arange(0, HALF_DV)
    offs_kpe = tl.arange(0, HEAD_DIM - HEAD_DIM_V)

    q_row = b_id * stride_q_b
    q_pieces = []
    for c in tl.static_range(0, HEAD_DIM_V, HALF_DV):
        q_pieces = q_pieces + [
            tl.load(
                Q + q_row + offs_h[:, None] * stride_q_h + (c + offs_c)[None, :],
                mask=mask_h[:, None],
                other=0.0,
            )
        ]
    q_pe = tl.load(
        Q + q_row + offs_h[:, None] * stride_q_h + (HEAD_DIM_V + offs_kpe)[None, :],
        mask=mask_h[:, None],
        other=0.0,
    )

    e_max = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_H, HALF_DV], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_H, HALF_DV], dtype=tl.float32)
    offs_half = tl.arange(0, HALF_DV)

    for tile in tl.range(0, n_tiles, num_stages=1):
        tok = kv_start + tile * BLOCK_N
        valid_n = (tok + offs_n) < kv_end
        page_id = tl.load(
            Req_to_tokens + b_id * stride_block_table_b + tok // PAGE_SIZE
        )
        row_start = page_id * PAGE_SIZE + (tok % PAGE_SIZE)

        if USE_DIRECT_LDS:
            # Swizzled global load patterns lowered to direct-to-LDS via HCU builtins
            # for conflict-free QK/PV matrix reads.
            kv_row_base = Kv_cache + row_start * stride_kv_bs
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
            qk_off = rr_qk * stride_kv_bs + cc_qk

            kA_qk = _hcu_direct_lds_load(
                kv_row_base + qk_off,
                cache_modifier=".ca",
                layout="sw3",
                p_nocvt=True,
            )
            kB_qk = _hcu_direct_lds_load(
                kv_row_base + qk_off + HALF_DV,
                cache_modifier=".ca",
                layout="sw3",
                p_nocvt=True,
            )

            pe_c07_e = (offs_kpe % 8)[None, :]
            pe_c3_e = ((offs_kpe // 8) % 2)[None, :]
            pe_r0_e = (offs_n % 2)[:, None]
            pe_c3n_e = pe_c3_e + pe_r0_e - 2 * pe_c3_e * pe_r0_e
            pe_col_e = pe_c07_e + pe_c3n_e * 8 + (offs_kpe // 16)[None, :] * 16
            pe_off_e = tl.max_contiguous(
                tl.multiple_of(offs_n[:, None] * stride_kv_bs + pe_col_e, [1, 4]),
                [1, 4],
            )
            k_pe_tile_early = _hcu_direct_lds_load(
                kv_row_base + HEAD_DIM_V + pe_off_e,
                cache_modifier=CACHE_MOD,
                layout="kpe",
            )

            qk = tl.dot(q_pieces[0], tl.trans(kA_qk))
            qk = tl.dot(q_pieces[1], tl.trans(kB_qk), acc=qk)
            qk = tl.dot(q_pe, tl.trans(k_pe_tile_early), acc=qk)
        else:
            bp_lo = tl.make_block_ptr(
                base=Kv_cache,
                shape=[KV_ROWS, HEAD_DIM_V],
                strides=[HEAD_DIM, 1],
                offsets=[row_start, 0],
                block_shape=[BLOCK_N, HALF_DV],
                order=(1, 0),
            )
            bp_hi = tl.make_block_ptr(
                base=Kv_cache + HALF_DV,
                shape=[KV_ROWS, HEAD_DIM_V],
                strides=[HEAD_DIM, 1],
                offsets=[row_start, 0],
                block_shape=[BLOCK_N, HALF_DV],
                order=(1, 0),
            )
            kA = tl.load(bp_lo, cache_modifier=CACHE_MOD)
            kB = tl.load(bp_hi, cache_modifier=CACHE_MOD)
            qk = tl.dot(q_pieces[0], tl.trans(kA))
            qk = tl.dot(q_pieces[1], tl.trans(kB), acc=qk)
            bp_pe = tl.make_block_ptr(
                base=Kv_cache + HEAD_DIM_V,
                shape=[KV_ROWS, HEAD_DIM - HEAD_DIM_V],
                strides=[HEAD_DIM, 1],
                offsets=[row_start, 0],
                block_shape=[BLOCK_N, HEAD_DIM - HEAD_DIM_V],
                order=(1, 0),
            )
            k_pe_mat = tl.trans(tl.load(bp_pe, cache_modifier=CACHE_MOD))
            qk = tl.dot(q_pe, k_pe_mat, acc=qk)

        qk = qk * sm_scale
        qk = tl.where(valid_n[None, :], qk, float("-inf"))

        # Lazy reference-max update keeps exp(qk - e_max) bounded while
        # skipping most accumulator rescales in the hot loop.
        local_max = tl.max(qk, axis=1)
        new_max = tl.where(local_max > e_max + RESCALE_TOL, local_max, e_max)
        re_scale = tl.exp(e_max - new_max)
        p = tl.exp(qk - new_max[:, None])
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        if USE_LANE_ANY:
            need_rescale = _hcu_lane_any(new_max - e_max)
        else:
            need_rescale = tl.max(new_max - e_max) > 0.0
        if need_rescale:
            acc_lo = acc_lo * re_scale[:, None]
            acc_hi = acc_hi * re_scale[:, None]
        e_max = new_max

        if USE_DIRECT_LDS:
            p_bf16 = _hcu_dot_operand_nocvt(
                p.to(kA_qk.dtype, fp_downcast_rounding="rtz"),
                in_regs=True,
            )
            acc_lo = _hcu_pv_dot(
                p_bf16,
                kA_qk,
                acc=acc_lo,
                layout="sw3",
                tile_mode="default",
                imm=True,
                sched_barrier=6,
                p_in_regs=True,
                p_nocvt=True,
            )
            acc_hi = _hcu_pv_dot(
                p_bf16,
                kB_qk,
                acc=acc_hi,
                layout="sw3",
                tile_mode="default",
                imm=True,
                sched_barrier=6,
                p_in_regs=True,
                p_nocvt=True,
            )
        else:
            p_bf16 = p.to(kA.dtype, fp_downcast_rounding="rtz")
            acc_lo = tl.dot(p_bf16, kA, acc=acc_lo)
            acc_hi = tl.dot(p_bf16, kB, acc=acc_hi)

    valid_rows = e_sum > 0.0
    lse = tl.where(valid_rows, tl.log(e_sum) + e_max, float("-inf"))
    # Locally-normalized partial: combine weights by exp(lse_s - max_lse).
    safe_e_sum = tl.where(valid_rows, e_sum, 1.0)
    inv = (1.0 / safe_e_sum)[:, None]

    out_lo = acc_lo * inv
    out_hi = acc_hi * inv
    oa_base = (
        O_accum
        + s_id * stride_oa_split
        + b_id * stride_oa_b
        + offs_h[:, None] * stride_oa_h
    )
    tl.store(
        oa_base + offs_half[None, :],
        out_lo.to(O_accum.dtype.element_ty),
        mask=mask_h[:, None],
    )
    tl.store(
        oa_base + (HALF_DV + offs_half)[None, :],
        out_hi.to(O_accum.dtype.element_ty),
        mask=mask_h[:, None],
    )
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
        w = tl.where(mask_h, tl.exp(lse_s - safe_max), 0.0)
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


@contextlib.contextmanager
def _hygon_in_thread_transpose():
    """Enable the HCU in-thread-transpose lowering for the split-KV launch."""
    key = "TRITON_HIP_USE_IN_THREAD_TRANSPOSE"
    prev = os.environ.get(key)
    if prev is None:
        os.environ[key] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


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
    opt_names = _hcu_compile_option_names()
    use_direct_lds = (
        _DIRECT_LDS_READY
        and "use_in_thread_transpose" in opt_names
        and d == 576
        and dv == 512
    )
    use_lane_any = _LANE_ANY_READY
    kv_rows = blocked_k.numel() // d

    if 2048 <= max_seqlen_pad < 3072:
        split_target = 768
    else:
        split_target = 2048 if max_seqlen_pad <= _DV2_MAX_PAD else 4096

    num_splits = max(
        _MIN_SPLITS, min(_MAX_SPLITS, math.ceil(max_seqlen_pad / split_target))
    )
    split_len = math.ceil(max_seqlen_pad / num_splits)
    page_align = math.lcm(_BLOCK_N, block_size)
    split_len = math.ceil(split_len / page_align) * page_align
    cache_mod = ".cg" if max_seqlen_pad <= _DV2_MAX_PAD else ""

    q_flat = q.contiguous().view([-1, h_q, d])
    kv_flat = blocked_k.contiguous().view([-1, d])
    block_table_c = block_table.contiguous()
    cache_seqlens_c = cache_seqlens.contiguous()

    o_accum = torch.empty([num_splits, b, h_q, dv], dtype=q.dtype, device=q.device)
    lse_accum = torch.empty([num_splits, b, h_q], dtype=torch.float32, device=q.device)

    sm_scale = 1.0 / math.sqrt(d)
    grid_attn = (triton.cdiv(h_q, _BLOCK_H), b, num_splits)
    extra_opts = {k: v for k, v in _BASE_HCU_OPTS if k in opt_names}
    if use_direct_lds and "schedule_hint" in opt_names:
        extra_opts["schedule_hint"] = "memory-bound-attention"

    with _hygon_in_thread_transpose():
        flash_mla_splitk_attn_kernel[grid_attn](
            q_flat,
            kv_flat,
            block_table_c,
            cache_seqlens_c,
            o_accum,
            lse_accum,
            sm_scale,
            split_len,
            q_flat.stride(0),
            q_flat.stride(1),
            kv_flat.stride(-2),
            block_table_c.stride(0),
            o_accum.stride(0),
            o_accum.stride(1),
            o_accum.stride(2),
            lse_accum.stride(0),
            lse_accum.stride(1),
            h_q,
            BLOCK_H=_BLOCK_H,
            BLOCK_N=_BLOCK_N,
            PAGE_SIZE=block_size,
            HEAD_DIM_V=dv,
            HEAD_DIM=d,
            CACHE_MOD=cache_mod,
            KV_ROWS=kv_rows,
            RESCALE_TOL=_RESCALE_TOL,
            USE_DIRECT_LDS=use_direct_lds,
            USE_LANE_ANY=use_lane_any,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
            **extra_opts,
        )

    if num_splits == 1:
        return o_accum.view([b, s_q, h_q, dv])

    o = torch.empty([b * s_q, h_q, dv], dtype=q.dtype, device=q.device)
    grid_combine = (
        b,
        triton.cdiv(h_q, _COMBINE_BLOCK_H),
        triton.cdiv(dv, _COMBINE_BLOCK_D),
    )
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
        BLOCK_H=_COMBINE_BLOCK_H,
        BLOCK_D=_COMBINE_BLOCK_D,
        num_warps=4,
        num_stages=1,
    )
    return o.view([b, s_q, h_q, dv])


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
    """Hygon HCU MLA decode entry point with generic Triton fallback."""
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
        except Exception as exc:  # noqa: BLE001 - fall back to portable kernel
            logger.warning(
                "flash_mla: hygon split-kv path unavailable (%s); "
                "falling back to generic kernel",
                exc,
            )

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
