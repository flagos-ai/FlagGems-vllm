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

"""Iluvatar BI-V150 Gluon decode implementation of ``flash_mla``.

Uses explicit Gluon layouts for the Iluvatar TCU and SME:

* Q stays resident in registers (``DotOperandLayout``); KV tiles are async-copied
  by SME into ``SwizzledSharedLayout(use_tcu=True)`` buffers.
* Attention scores are computed transposed (``S^T = V @ Q^T``) so per-iteration
  shared-memory loads stay contiguous without transposed gathers.
* The ``[1, 4]`` MMA warp layout avoids splitting keys across warps, keeping
  online-softmax reductions intra-warp (16 query heads per warp, 64 heads/block).
* Each KV tile pipelines two DV halves (``v0``/``v1``) to overlap SME prefetch
  with PV MMA within 32 KB/block shared memory.
* Softmax uses base-2 exponentials (scale pre-multiplied by ``log2(e)``).
"""

import logging
import math
import os

import torch

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language import iluvatar as ilv

    _HAS_ILV_GLUON = hasattr(ilv, "ivcore11")
except Exception:  # pragma: no cover - older FlagTree without Gluon
    gluon = None
    gl = None
    ilv = None
    _HAS_ILV_GLUON = False

from flaggems_vllm.ops.flash_mla import _force_triton_flash_mla
from flaggems_vllm.ops.flash_mla import flash_mla as flash_mla_generic
from flaggems_vllm.ops.flash_mla import prepare_flash_mla_decode
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_LOG2E = math.log2(math.e)

if _HAS_ILV_GLUON:

    @gluon.jit
    def flash_mla_gluon_kernel(
        Q,
        K,
        BT,
        LENS,
        OUT,
        stride_qb,
        stride_qh,
        stride_krow,
        stride_btb,
        stride_ob,
        stride_oh,
        scale,
        BLOCK_H: gl.constexpr,
        BLOCK_N: gl.constexpr,
        PAGE_SIZE: gl.constexpr,
        DV: gl.constexpr,
        ROPE: gl.constexpr,
    ):
        pid_h = gl.program_id(0)
        pid_b = gl.program_id(1)
        DVH: gl.constexpr = DV // 2

        mma: gl.constexpr = ilv.IluvatarMMALayout(
            version=[1, 0], warps_per_cta=[1, 4], instr_shape=[16, 16, 16]
        )
        dotA: gl.constexpr = gl.DotOperandLayout(0, mma, 2, use_sme=0)
        dotB: gl.constexpr = gl.DotOperandLayout(1, mma, 2, use_sme=0)
        head_acc: gl.constexpr = gl.SliceLayout(dim=1, parent=mma)
        # SME source layouts: each warp owns one 16-row x 64-byte tile.
        sme_vh: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8],
            threads_per_warp=[16, 4],
            warps_per_cta=[1, 4],
            order=[1, 0],
            load_type=1,
            sme_warps_per_cta=[1, 4],
        )
        sme_kpe: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8],
            threads_per_warp=[16, 4],
            warps_per_cta=[2, 2],
            order=[1, 0],
            load_type=1,
            sme_warps_per_cta=[1, 2],
        )
        sh_tcu: gl.constexpr = gl.SwizzledSharedLayout(
            vec=32, per_phase=1, max_phase=1, order=[1, 0], use_tcu=True
        )
        out_blk: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8],
            threads_per_warp=[8, 8],
            warps_per_cta=[4, 1],
            order=[1, 0],
        )

        v0_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_N, DVH], sh_tcu)
        v1_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_N, DVH], sh_tcu)
        kpe_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_N, ROPE], sh_tcu)

        kr = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=sme_vh))
        kc_v = gl.arange(0, DVH, layout=gl.SliceLayout(dim=0, parent=sme_vh))
        kpr = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=sme_kpe))
        kc_r = gl.arange(0, ROPE, layout=gl.SliceLayout(dim=0, parent=sme_kpe))

        seq_len = gl.load(LENS + pid_b)
        bt_base = BT + pid_b * stride_btb
        last_page = (seq_len - 1) // PAGE_SIZE

        row_v = gl.expand_dims(kr, 1) * stride_krow
        row_r = gl.expand_dims(kpr, 1) * stride_krow

        # Prologue: issue tile 0 (v0+kpe, then v1) before Q loads.
        page0 = gl.load(bt_base)
        row0 = page0.to(gl.int64) * PAGE_SIZE * stride_krow
        ilv.ivcore11.async_copy.async_copy_global_to_shared(
            v0_smem, K + row0 + row_v + gl.expand_dims(kc_v, 0), stride_krow
        )
        ilv.ivcore11.async_copy.async_copy_global_to_shared(
            kpe_smem,
            K + row0 + row_r + gl.expand_dims(kc_r, 0) + DV,
            stride_krow,
        )
        ilv.ivcore11.async_copy.commit_group()
        ilv.ivcore11.async_copy.async_copy_global_to_shared(
            v1_smem, K + row0 + row_v + gl.expand_dims(kc_v, 0) + DVH, stride_krow
        )
        ilv.ivcore11.async_copy.commit_group()

        # Q is loaded while the first SME copies are in flight.
        h0 = pid_h * BLOCK_H
        q_base = Q + pid_b * stride_qb
        dh_o = gl.arange(0, DVH, layout=gl.SliceLayout(dim=1, parent=dotB))
        h_o = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(dim=0, parent=dotB))
        qB0 = gl.load(
            q_base + (h0 + gl.expand_dims(h_o, 0)) * stride_qh + gl.expand_dims(dh_o, 1)
        )
        qB1 = gl.load(
            q_base
            + (h0 + gl.expand_dims(h_o, 0)) * stride_qh
            + gl.expand_dims(dh_o, 1)
            + DVH
        )
        r_o = gl.arange(0, ROPE, layout=gl.SliceLayout(dim=1, parent=dotB))
        qpeB = gl.load(
            q_base
            + (h0 + gl.expand_dims(h_o, 0)) * stride_qh
            + gl.expand_dims(r_o, 1)
            + DV
        )

        m_i = gl.full(
            [BLOCK_H],
            float("-inf"),
            gl.float32,
            layout=gl.SliceLayout(dim=0, parent=mma),
        )
        l_i = gl.zeros([BLOCK_H], gl.float32, layout=gl.SliceLayout(dim=0, parent=mma))
        acc0 = gl.zeros([BLOCK_H, DVH], gl.float32, layout=mma)
        acc1 = gl.zeros([BLOCK_H, DVH], gl.float32, layout=mma)
        nvec = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=mma))

        for n_start in range(0, seq_len, BLOCK_N):
            ilv.ivcore11.async_copy.wait_group(1)
            v0A = v0_smem.load(dotA)
            sT = gl.zeros([BLOCK_N, BLOCK_H], gl.float32, layout=mma)
            sT = ilv.ivcore11.mma(v0A, qB0, sT)
            kpeA = kpe_smem.load(dotA)
            sT = ilv.ivcore11.mma(kpeA, qpeB, sT)
            ilv.ivcore11.async_copy.wait_group(0)
            v1A = v1_smem.load(dotA)
            sT = ilv.ivcore11.mma(v1A, qB1, sT)
            sT = sT * scale
            valid = (n_start + nvec) < seq_len
            sT = gl.where(gl.expand_dims(valid, 1), sT, float("-inf"))

            # Start the next tile's block-table lookup before softmax so its
            # global load overlaps with softmax and PV0 MMA on newer FlagTree.
            n_next = n_start + BLOCK_N
            pid_n = gl.minimum(n_next // PAGE_SIZE, last_page)
            row_in_n = gl.minimum(n_next - pid_n * PAGE_SIZE, PAGE_SIZE - BLOCK_N)
            page_n = gl.load(bt_base + pid_n)
            rn = (page_n.to(gl.int64) * PAGE_SIZE + row_in_n.to(gl.int64)) * stride_krow

            m_new = gl.maximum(m_i, gl.max(sT, axis=0))
            alpha = gl.exp2(m_i - m_new)
            pT = gl.exp2(sT - gl.expand_dims(m_new, 0))
            alpha_acc = gl.convert_layout(alpha, head_acc)
            a2 = gl.expand_dims(alpha_acc, 1)
            acc0 = acc0 * a2
            acc1 = acc1 * a2
            p = gl.permute(pT, 1, 0)
            pA = gl.convert_layout(p.to(gl.bfloat16), dotA)
            v0B = v0_smem.load(dotB)
            acc0 = ilv.ivcore11.mma(pA, v0B, acc0)
            l_i = l_i * alpha + gl.sum(pT, axis=0)
            m_i = m_new

            # Prefetch the next KV tile into the freed half buffers.
            ilv.ivcore11.async_copy.async_copy_global_to_shared(
                v0_smem, K + rn + row_v + gl.expand_dims(kc_v, 0), stride_krow
            )
            ilv.ivcore11.async_copy.async_copy_global_to_shared(
                kpe_smem,
                K + rn + row_r + gl.expand_dims(kc_r, 0) + DV,
                stride_krow,
            )
            ilv.ivcore11.async_copy.commit_group()
            v1B = v1_smem.load(dotB)
            acc1 = ilv.ivcore11.mma(pA, v1B, acc1)
            ilv.ivcore11.async_copy.async_copy_global_to_shared(
                v1_smem,
                K + rn + row_v + gl.expand_dims(kc_v, 0) + DVH,
                stride_krow,
            )
            ilv.ivcore11.async_copy.commit_group()

        ilv.ivcore11.async_copy.wait_group(0)
        l_acc = gl.convert_layout(l_i, head_acc)
        denom = gl.expand_dims(l_acc, 1)
        o0 = acc0 / denom
        o1 = acc1 / denom
        orow = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(dim=1, parent=out_blk))
        ocol = gl.arange(0, DVH, layout=gl.SliceLayout(dim=0, parent=out_blk))
        o_base = OUT + pid_b * stride_ob + (h0 + gl.expand_dims(orow, 1)) * stride_oh
        offs = gl.expand_dims(ocol, 0)
        gl.store(o_base + offs, gl.convert_layout(o0.to(gl.bfloat16), out_blk))
        gl.store(o_base + offs + DVH, gl.convert_layout(o1.to(gl.bfloat16), out_blk))


def _use_gluon_decode(
    q,
    blocked_k,
    block_size,
    s_q,
    h_q,
    h_kv,
    d,
    dv,
    causal,
    cache_seqlens,
):
    return (
        _HAS_ILV_GLUON
        and not _force_triton_flash_mla()
        and q.device.type != "cpu"
        and q.dtype == torch.bfloat16
        and blocked_k.dtype == torch.bfloat16
        and cache_seqlens.dtype == torch.int32
        and causal
        and s_q == 1
        and h_kv == 1
        and d == 576
        and dv == 512
        and h_q % 64 == 0
        and block_size >= 16
        and block_size % 16 == 0
        and os.environ.get("FLAGGEMS_VLLM_FLASH_MLA_ILV_GLUON", "1") != "0"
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
    """Iluvatar BI-V150 MLA decode entry point with generic Triton fallback."""
    if (
        b > 0
        and h_q > 0
        and _use_gluon_decode(
            q, blocked_k, block_size, s_q, h_q, h_kv, d, dv, causal, cache_seqlens
        )
    ):
        try:
            (
                batch_size,
                q_sq,
                head_num,
                head_dim,
                q_c,
                blocked_k_c,
                block_table_c,
                cache_seqlens_c,
                sm_scale,
                o,
            ) = prepare_flash_mla_decode(
                q,
                block_table,
                blocked_k,
                b,
                s_q,
                cache_seqlens,
                h_q,
                h_kv,
                d,
                dv,
                causal,
                require_single_token=True,
                backend_tag="iluvatar",
            )
            grid = (head_num // 64, batch_size)
            with torch_device_fn.device(q_c.device):
                flash_mla_gluon_kernel[grid](
                    q_c,
                    blocked_k_c,
                    block_table_c,
                    cache_seqlens_c,
                    o,
                    q_c.stride(0),
                    q_c.stride(1),
                    blocked_k_c.stride(0),
                    block_table_c.stride(0),
                    o.stride(0),
                    o.stride(1),
                    sm_scale * _LOG2E,
                    BLOCK_H=64,
                    BLOCK_N=16,
                    PAGE_SIZE=block_size,
                    DV=dv,
                    ROPE=head_dim - dv,
                    num_warps=4,
                )
            return o.view([batch_size, q_sq, h_q, dv])
        except Exception as exc:  # noqa: BLE001 - fall back to portable kernel
            logger.warning(
                "flash_mla: iluvatar gluon decode unavailable (%s); "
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
