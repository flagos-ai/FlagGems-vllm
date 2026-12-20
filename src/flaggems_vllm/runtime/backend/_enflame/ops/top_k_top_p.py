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

"""GCU top-k / top-p filtering for [batch, vocab] FP32 sampling logits.

Each row refines the threshold inside a shrinking value interval using
comparison-based buckets, gathers the surviving candidates into a small
scratch buffer, and finishes the exact rank/cutoff selection on-chip. The
mask kernel then writes every row from the original logits.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.language.extra.gcu import libdevice

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_GRID_X_MAX = 65535
_MAX_VOCAB = 262144
_BLOCK = 16384
_CAP = 2048
_BUCKETS = 16
_R_STAGES = 3


@triton.jit
def _order_key(values):
    # Ascending unsigned order key for finite FP32 values.
    raw = values.to(tl.uint32, bitcast=True)
    return tl.where((raw & 0x80000000) != 0, ~raw, raw ^ 0x80000000)


@triton.jit
def _stats_kernel(
    logits_ptr,
    k_ptr,
    state_ptr,
    cand_v_ptr,
    cand_i_ptr,
    n,
    k_stride,
    BLOCK: tl.constexpr,
    CAP: tl.constexpr,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    R_STAGES: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * n
    lane = tl.arange(0, BLOCK)
    num_chunks = tl.cdiv(n, BLOCK)
    vmax = tl.full((), -float("inf"), tl.float32)
    vmin = tl.full((), float("inf"), tl.float32)
    for c in tl.range(0, num_chunks):
        cols = c * BLOCK + lane
        valid = cols < n
        v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
        vmax = tl.maximum(vmax, tl.max(tl.where(valid, v, -float("inf")), axis=0))
        vmin = tl.minimum(vmin, tl.min(tl.where(valid, v, float("inf")), axis=0))
    tl.store(state_ptr + row * 4, vmax)
    tl.store(state_ptr + row * 4 + 1, vmin)
    if HAS_K:
        ki = tl.load(k_ptr + row * k_stride)
        ki = tl.minimum(tl.maximum(ki, 1), n)
        ki_f = ki.to(tl.float32)
        need = ki_f
        lo = vmin
        hi = vmax
        hi_strict = tl.zeros((), tl.int32)
        resolved = tl.zeros((), tl.int32)
        tkv = tl.zeros((), tl.float32)
        bins = tl.arange(0, K)
        oneu = tl.full((), 1, tl.uint32)
        for st in tl.range(0, R_STAGES):
            if resolved == 0:
                width = (hi - lo) / K
                acc = tl.zeros((K,), tl.float32)
                tot = tl.zeros((), tl.float32)
                for c in tl.range(0, num_chunks):
                    cols = c * BLOCK + lane
                    valid = cols < n
                    v = tl.load(logits_ptr + base + cols, mask=valid, other=-1e30)
                    upper = tl.where(hi_strict == 0, v <= hi, v < hi)
                    inm = valid & (v >= lo) & upper
                    one = tl.where(inm, 1.0, 0.0)
                    tot += tl.sum(one, axis=0)
                    for j in tl.static_range(1, K):
                        s = tl.sum(tl.where(v >= lo + j * width, one, 0.0), axis=0)
                        acc = tl.where(bins == j, acc + s, acc)
                svec = tl.where(bins == 0, tot, acc)
                cond = (svec >= need) & (svec > 0.0)
                jstar_raw = tl.max(tl.where(cond, bins, -1), axis=0)
                bad = jstar_raw < 0
                jstar = tl.where(bad, 0, jstar_raw)
                s_j = tl.sum(tl.where(bins == jstar, svec, 0.0), axis=0)
                snext = tl.sum(tl.where(bins == jstar + 1, svec, 0.0), axis=0)
                cb = s_j - snext
                need_new = tl.where(bad, tot, need - snext)
                jf = jstar.to(tl.float32)
                nlo = lo + jf * width
                nhi = tl.where(jstar < (K - 1), lo + (jf + 1.0) * width, hi)
                nstrict = tl.where(jstar < (K - 1), 1, hi_strict)
                nlo = tl.where(bad, lo, nlo)
                nhi = tl.where(bad, hi, nhi)
                nstrict = tl.where(bad, hi_strict, nstrict)
                lo = nlo
                hi = nhi
                hi_strict = nstrict
                need = need_new
                if cb <= 1.0:
                    resolved = 1
                    tkv = lo
                else:
                    if cb <= CAP:
                        cnt = tl.zeros((), tl.int32)
                        for c in tl.range(0, num_chunks):
                            cols = c * BLOCK + lane
                            valid = cols < n
                            v = tl.load(
                                logits_ptr + base + cols, mask=valid, other=-1e30
                            )
                            upper = tl.where(hi_strict == 0, v <= hi, v < hi)
                            match = valid & (v >= lo) & upper
                            pre = tl.cumsum(match.to(tl.int32), axis=0)
                            pos = cnt + pre - 1
                            wpos = match & (pos < CAP)
                            tl.store(cand_v_ptr + row * STRIDE + pos, v, mask=wpos)
                            if HAS_P:
                                tl.store(
                                    cand_i_ptr + row * STRIDE + pos,
                                    cols,
                                    mask=wpos,
                                )
                            cnt += tl.sum(match.to(tl.int32), axis=0)
                        resolved = 1
                        lanes = tl.arange(0, CAP)
                        lv = lanes < cnt
                        cv = tl.load(
                            cand_v_ptr + row * STRIDE + lanes, mask=lv, other=0.0
                        )
                        keys = tl.where(lv, _order_key(cv), tl.zeros((CAP,), tl.uint32))
                        thr = tl.zeros((), tl.uint32)
                        for i in tl.range(0, 32):
                            bit = 31 - i
                            cand = thr | (oneu << bit)
                            cge = tl.sum(((keys >= cand) & lv).to(tl.float32), axis=0)
                            thr = tl.where(cge >= need, cand, thr)
                        raw = tl.where((thr & 0x80000000) != 0, thr ^ 0x80000000, ~thr)
                        tkv = raw.to(tl.float32, bitcast=True)
        if resolved == 0:
            thr = tl.zeros((), tl.uint32)
            for i in tl.range(0, 32):
                bit = 31 - i
                cand = thr | (oneu << bit)
                acc_cnt = tl.zeros((), tl.float32)
                for c in tl.range(0, num_chunks):
                    cols = c * BLOCK + lane
                    valid = cols < n
                    v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
                    key = _order_key(v)
                    acc_cnt += tl.sum(tl.where(valid & (key >= cand), 1.0, 0.0), axis=0)
                thr = tl.where(acc_cnt >= ki_f, cand, thr)
            raw = tl.where((thr & 0x80000000) != 0, thr ^ 0x80000000, ~thr)
            tkv = raw.to(tl.float32, bitcast=True)
        tl.store(state_ptr + row * 4 + 2, tkv)


@triton.jit
def _topp_kernel(
    logits_ptr,
    p_ptr,
    state_ptr,
    cand_v_ptr,
    cand_i_ptr,
    idx_ptr,
    n,
    BLOCK: tl.constexpr,
    CAP: tl.constexpr,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    HAS_K: tl.constexpr,
    R_STAGES: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * n
    lane = tl.arange(0, BLOCK)
    num_chunks = tl.cdiv(n, BLOCK)
    vmax = tl.load(state_ptr + row * 4)
    vmin = tl.load(state_ptr + row * 4 + 1)
    if HAS_K:
        tkv = tl.load(state_ptr + row * 4 + 2)
    else:
        tkv = tl.zeros((), tl.float32)
    pval = tl.load(p_ptr + row)
    pval = tl.minimum(tl.maximum(pval, 0.0), 1.0)
    target = tl.zeros((), tl.float32)
    lo = vmin
    hi = vmax
    hi_strict = tl.zeros((), tl.int32)
    resolved = tl.zeros((), tl.int32)
    above_w = tl.zeros((), tl.float32)
    above_c = tl.zeros((), tl.float32)
    tpv = tl.zeros((), tl.float32)
    idx_cut = tl.zeros((), tl.int32)
    bins = tl.arange(0, K)
    oneu = tl.full((), 1, tl.uint32)
    if pval >= 1.0:
        tmin = tl.full((), float("inf"), tl.float32)
        for c in tl.range(0, num_chunks):
            cols = c * BLOCK + lane
            valid = cols < n
            v = tl.load(logits_ptr + base + cols, mask=valid, other=1e30)
            keep = valid
            if HAS_K:
                keep = keep & (v >= tkv)
            tmin = tl.minimum(tmin, tl.min(tl.where(keep, v, float("inf")), axis=0))
        tpv = tmin
        idx_cut = tl.zeros((), tl.int32)
        resolved = tl.full((), 1, tl.int32)
    for st in tl.range(0, R_STAGES):
        if resolved == 0:
            width = (hi - lo) / K
            acc_w = tl.zeros((K,), tl.float32)
            comp_w = tl.zeros((K,), tl.float32)
            acc_c = tl.zeros((K,), tl.float32)
            tot_w = tl.zeros((), tl.float32)
            comp_t = tl.zeros((), tl.float32)
            tot_c = tl.zeros((), tl.float32)
            for c in tl.range(0, num_chunks):
                cols = c * BLOCK + lane
                valid = cols < n
                v = tl.load(logits_ptr + base + cols, mask=valid, other=-1e30)
                upper = tl.where(hi_strict == 0, v <= hi, v < hi)
                inm = valid & (v >= lo) & upper
                if HAS_K:
                    inm = inm & (v >= tkv)
                w = tl.where(inm, libdevice.exp(v - vmax), 0.0)
                cw = tl.where(inm, 1.0, 0.0)
                stot = tl.sum(w, axis=0)
                yt = stot - comp_t
                tt = tot_w + yt
                comp_t = (tt - tot_w) - yt
                tot_w = tt
                tot_c += tl.sum(cw, axis=0)
                sv = tl.zeros((K,), tl.float32)
                for j in tl.static_range(1, K):
                    ge = v >= lo + j * width
                    s = tl.sum(tl.where(ge, w, 0.0), axis=0)
                    sc = tl.sum(tl.where(ge, cw, 0.0), axis=0)
                    sv = tl.where(bins == j, s, sv)
                    acc_c = tl.where(bins == j, acc_c + sc, acc_c)
                yw = sv - comp_w
                tw = acc_w + yw
                comp_w = (tw - acc_w) - yw
                acc_w = tw
            tot_eff = tot_w - comp_t
            svec_w = tl.where(bins == 0, tot_eff, acc_w - comp_w)
            svec_c = tl.where(bins == 0, tot_c, acc_c)
            if st == 0:
                target = pval * tot_eff
            above_eff = above_w - above_c
            need_sel = target - above_eff
            cond = (svec_w >= need_sel) & (svec_w > 0.0)
            jstar_raw = tl.max(tl.where(cond, bins, -1), axis=0)
            bad = jstar_raw < 0
            jstar = tl.where(bad, 0, jstar_raw)
            wnext = tl.sum(tl.where(bins == jstar + 1, svec_w, 0.0), axis=0)
            cnext = tl.sum(tl.where(bins == jstar + 1, svec_c, 0.0), axis=0)
            c_bucket = tl.sum(tl.where(bins == jstar, svec_c, 0.0), axis=0) - cnext
            jf = jstar.to(tl.float32)
            nlo = lo + jf * width
            nhi = tl.where(jstar < (K - 1), lo + (jf + 1.0) * width, hi)
            nstrict = tl.where(jstar < (K - 1), 1, hi_strict)
            nlo = tl.where(bad, lo, nlo)
            nhi = tl.where(bad, hi, nhi)
            nstrict = tl.where(bad, hi_strict, nstrict)
            lo = nlo
            hi = nhi
            hi_strict = nstrict
            ya = wnext - above_c
            ta = above_w + ya
            above_c = (ta - above_w) - ya
            above_w = ta
            if c_bucket <= CAP:
                cnt = tl.zeros((), tl.int32)
                for c in tl.range(0, num_chunks):
                    cols = c * BLOCK + lane
                    valid = cols < n
                    v = tl.load(logits_ptr + base + cols, mask=valid, other=-1e30)
                    upper = tl.where(hi_strict == 0, v <= hi, v < hi)
                    match = valid & (v >= lo) & upper
                    if HAS_K:
                        match = match & (v >= tkv)
                    pre = tl.cumsum(match.to(tl.int32), axis=0)
                    pos = cnt + pre - 1
                    wpos = match & (pos < CAP)
                    tl.store(cand_v_ptr + row * STRIDE + pos, v, mask=wpos)
                    tl.store(cand_i_ptr + row * STRIDE + pos, cols, mask=wpos)
                    cnt += tl.sum(match.to(tl.int32), axis=0)
                resolved = 1
                lanes = tl.arange(0, CAP)
                lv = lanes < cnt
                cv = tl.load(cand_v_ptr + row * STRIDE + lanes, mask=lv, other=0.0)
                ci = tl.load(cand_i_ptr + row * STRIDE + lanes, mask=lv, other=0)
                keys = tl.where(lv, _order_key(cv), tl.zeros((CAP,), tl.uint32))
                wv = tl.where(lv, libdevice.exp(cv - vmax), 0.0)
                thr = tl.zeros((), tl.uint32)
                found = tl.zeros((), tl.int32)
                above_eff = above_w - above_c
                need_c = target - above_eff
                for i in tl.range(0, 32):
                    bit = 31 - i
                    cand = thr | (oneu << bit)
                    wsum = tl.sum(tl.where(lv & (keys >= cand), wv, 0.0), axis=0)
                    ok = (wsum >= need_c) & (wsum > 0.0)
                    thr = tl.where(ok, cand, thr)
                    found = tl.where(ok, 1, found)
                if found == 0:
                    mn_key = tl.min(
                        tl.where(lv, keys, tl.full((CAP,), 0xFFFFFFFF, tl.uint32)),
                        axis=0,
                    )
                    raw = tl.where(
                        (mn_key & 0x80000000) != 0, mn_key ^ 0x80000000, ~mn_key
                    )
                    tpv = raw.to(tl.float32, bitcast=True)
                    idx_cut = tl.zeros((), tl.int32)
                else:
                    eq_mask = lv & (keys == thr)
                    gt_mask = lv & (keys > thr)
                    eq_count = tl.sum(eq_mask.to(tl.float32), axis=0)
                    eq_weight = tl.max(tl.where(eq_mask, wv, 0.0), axis=0)
                    gt_sum = tl.sum(tl.where(gt_mask, wv, 0.0), axis=0)
                    safe_w = tl.where(eq_weight > 0.0, eq_weight, 1.0)
                    keep_ties = tl.math.ceil((need_c - gt_sum) / safe_w).to(tl.int32)
                    eq_i32 = eq_count.to(tl.int32)
                    keep_ties = tl.minimum(tl.maximum(keep_ties, 1), eq_i32)
                    idx_c = tl.zeros((), tl.int32)
                    if keep_ties < eq_i32:
                        cut = tl.zeros((), tl.int32)
                        for i in tl.range(0, 18):
                            bit = 17 - i
                            candc = cut | (1 << bit)
                            cge = tl.sum(
                                (eq_mask & (ci >= candc)).to(tl.float32), axis=0
                            )
                            cut = tl.where(cge >= keep_ties.to(tl.float32), candc, cut)
                        idx_c = cut
                    raw = tl.where((thr & 0x80000000) != 0, thr ^ 0x80000000, ~thr)
                    tpv = raw.to(tl.float32, bitcast=True)
                    idx_cut = idx_c
    if resolved == 0:
        thr = tl.zeros((), tl.uint32)
        for i in tl.range(0, 32):
            bit = 31 - i
            cand = thr | (oneu << bit)
            wsum = tl.zeros((), tl.float32)
            for c in tl.range(0, num_chunks):
                cols = c * BLOCK + lane
                valid = cols < n
                v = tl.load(logits_ptr + base + cols, mask=valid, other=-1e30)
                keep = valid
                if HAS_K:
                    keep = keep & (v >= tkv)
                key = _order_key(v)
                w = tl.where(keep, libdevice.exp(v - vmax), 0.0)
                wsum += tl.sum(tl.where(keep & (key >= cand), w, 0.0), axis=0)
            ok = (wsum >= target) & (wsum > 0.0)
            thr = tl.where(ok, cand, thr)
        raw = tl.where((thr & 0x80000000) != 0, thr ^ 0x80000000, ~thr)
        tpv = raw.to(tl.float32, bitcast=True)
        idx_cut = tl.zeros((), tl.int32)
    tl.store(state_ptr + row * 4 + 3, tpv)
    tl.store(idx_ptr + row, idx_cut)


@triton.jit
def _mask_kernel(
    logits_ptr,
    out_ptr,
    state_ptr,
    idx_ptr,
    n,
    BLOCK: tl.constexpr,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
    ROW_LOOP: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    num_chunks = tl.cdiv(n, BLOCK)
    if ROW_LOOP:
        row = tl.program_id(0)
        base = row * n
        tkv = tl.zeros((), tl.float32)
        tpv = tl.zeros((), tl.float32)
        idx_cut = tl.zeros((), tl.int32)
        if HAS_K:
            tkv = tl.load(state_ptr + row * 4 + 2)
        if HAS_P:
            tpv = tl.load(state_ptr + row * 4 + 3)
            idx_cut = tl.load(idx_ptr + row)
        for c in tl.range(0, num_chunks):
            cols = c * BLOCK + lane
            valid = cols < n
            v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
            keep = valid
            if HAS_K:
                keep = keep & (v >= tkv)
            if HAS_P:
                keep = keep & ((v > tpv) | ((v == tpv) & (cols >= idx_cut)))
            tl.store(
                out_ptr + base + cols,
                tl.where(keep, v, -float("inf")),
                mask=valid,
            )
    else:
        pid = tl.program_id(0)
        row = pid // num_chunks
        chunk = pid % num_chunks
        base = row * n
        cols = chunk * BLOCK + lane
        valid = cols < n
        tkv = tl.zeros((), tl.float32)
        tpv = tl.zeros((), tl.float32)
        idx_cut = tl.zeros((), tl.int32)
        if HAS_K:
            tkv = tl.load(state_ptr + row * 4 + 2)
        if HAS_P:
            tpv = tl.load(state_ptr + row * 4 + 3)
            idx_cut = tl.load(idx_ptr + row)
        v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
        keep = valid
        if HAS_K:
            keep = keep & (v >= tkv)
        if HAS_P:
            keep = keep & ((v > tpv) | ((v == tpv) & (cols >= idx_cut)))
        tl.store(
            out_ptr + base + cols,
            tl.where(keep, v, -float("inf")),
            mask=valid,
        )


def top_k_top_p(
    logits: torch.Tensor,
    p: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
    *,
    topk_len_override: int | None = None,
    p_is_one_override: bool | None = None,
) -> torch.Tensor:
    """Return top-k / top-p filtered logits without modifying the input."""
    logger.debug("GEMS_ENFLAME TOP_K_TOP_P")
    if p is None and k is None:
        raise ValueError("p and k cannot both be None")
    if not torch.is_tensor(logits) or logits.ndim != 2:
        raise NotImplementedError("top_k_top_p requires rank-2 logits")
    if logits.dtype != torch.float32:
        raise NotImplementedError("top_k_top_p requires FP32 logits")
    if logits.device.type != runtime.device.name:
        raise NotImplementedError(
            "top_k_top_p requires a %s logits tensor" % runtime.device.name
        )
    if not logits.is_contiguous():
        raise NotImplementedError("top_k_top_p requires contiguous logits")
    m, n = logits.shape
    if m > _GRID_X_MAX or n == 0 or n > _MAX_VOCAB or m * n >= (1 << 31):
        raise NotImplementedError(
            "top_k_top_p requires batch <= 65535 and 1 <= vocab <= 262144"
        )
    k_i32 = None
    k_stride = 1
    if k is not None:
        if k.shape != (m,) or k.device != logits.device or not k.is_contiguous():
            raise NotImplementedError("unsupported k metadata")
        if k.dtype == torch.int32:
            k_i32 = k
        elif k.dtype == torch.int64:
            # Zero-copy low-word view; GCU int64 scalar loads mis-stride.
            k_i32 = k.view(torch.int32)[::2]
            k_stride = 2
        else:
            raise NotImplementedError("k must be int32 or int64")
    if p is not None:
        if (
            p.shape != (m,)
            or p.device != logits.device
            or p.dtype != torch.float32
            or not p.is_contiguous()
        ):
            raise NotImplementedError("unsupported p metadata")
    if m == 0:
        return logits.clone()
    has_k = k is not None
    has_p = p is not None
    block = min(_BLOCK, max(64, triton.next_power_of_2(n)))
    num_chunks = triton.cdiv(n, block)
    device = logits.device
    out = torch.empty_like(logits)
    state = torch.empty((m * 4,), dtype=torch.float32, device=device)
    cap_max = _CAP if m <= 4096 else 256
    cap_k = min(256, cap_max)
    cap_p = cap_max
    cand_v = torch.empty((m * cap_max,), dtype=torch.float32, device=device)
    cand_i = torch.empty((m * cap_max,), dtype=torch.int32, device=device)
    idx = torch.empty((m,), dtype=torch.int32, device=device)
    k_arg = k_i32 if has_k else idx
    p_arg = p if has_p else out
    with torch_device_fn.device(logits.device):
        _stats_kernel[(m,)](
            logits,
            k_arg,
            state,
            cand_v,
            cand_i,
            n,
            k_stride,
            BLOCK=block,
            CAP=cap_k,
            STRIDE=cap_max,
            K=_BUCKETS,
            HAS_K=has_k,
            HAS_P=has_p,
            R_STAGES=_R_STAGES,
            num_warps=1,
        )
        if has_p:
            _topp_kernel[(m,)](
                logits,
                p_arg,
                state,
                cand_v,
                cand_i,
                idx,
                n,
                BLOCK=block,
                CAP=cap_p,
                STRIDE=cap_max,
                K=_BUCKETS,
                HAS_K=has_k,
                R_STAGES=_R_STAGES,
                num_warps=1,
            )
        if m >= 32:
            _mask_kernel[(m,)](
                logits,
                out,
                state,
                idx,
                n,
                BLOCK=block,
                HAS_K=has_k,
                HAS_P=has_p,
                ROW_LOOP=True,
                num_warps=1,
            )
        else:
            _mask_kernel[(m * num_chunks,)](
                logits,
                out,
                state,
                idx,
                n,
                BLOCK=block,
                HAS_K=has_k,
                HAS_P=has_p,
                ROW_LOOP=False,
                num_warps=1,
            )
    return out
