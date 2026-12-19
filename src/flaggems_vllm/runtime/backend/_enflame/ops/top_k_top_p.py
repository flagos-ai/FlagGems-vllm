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

The filter is computed from per-row order-key thresholds instead of sorting:
a 32-bit greedy search finds the k-th largest FP32 order key, the surviving
weights give the softmax normalizer, and a second greedy search finds the
top-p cutoff key whose tail weight first reaches p * Z. The final mask kernel
writes every row from the original logits (masked entries become -inf).
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_GRID_X_MAX = 65535
_MAX_VOCAB = 262144
_THRESHOLD_BLOCK = 8192


@triton.jit
def _order_key(values):
    # Ascending unsigned order key for finite FP32 values.
    raw = values.to(tl.uint32, bitcast=True)
    return tl.where((raw & 0x80000000) != 0, ~raw, raw ^ 0x80000000)


@triton.jit
def _stats_kernel(
    logits_ptr,
    k_ptr,
    w_ptr,
    tk_ptr,
    z_ptr,
    n,
    num_chunks,
    k_stride,
    BLOCK: tl.constexpr,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * n
    lane = tl.arange(0, BLOCK)
    tk = tl.zeros((), tl.uint32)
    if HAS_K:
        ki = tl.load(k_ptr + row * k_stride)
        one = tl.full((), 1, tl.uint32)
        threshold = tl.zeros((), tl.uint32)
        for i in tl.range(0, 32):
            bit = 31 - i
            cand = threshold | (one << bit)
            cnt = tl.zeros((), tl.int32)
            for c in tl.range(0, num_chunks):
                cols = c * BLOCK + lane
                valid = cols < n
                v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
                key = _order_key(v)
                cnt += tl.sum((valid & (key >= cand)).to(tl.int32), axis=0)
            threshold = tl.where(cnt >= ki, cand, threshold)
        tk = threshold
        tl.store(tk_ptr + row, tk.to(tl.int32, bitcast=True))
    if HAS_P:
        mval = tl.full((), -float("inf"), tl.float32)
        for c in tl.range(0, num_chunks):
            cols = c * BLOCK + lane
            valid = cols < n
            v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
            mval = tl.maximum(mval, tl.max(tl.where(valid, v, -float("inf")), axis=0))
        zval = tl.zeros((), tl.float32)
        for c in tl.range(0, num_chunks):
            cols = c * BLOCK + lane
            valid = cols < n
            v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
            keep = valid
            if HAS_K:
                keep = keep & (_order_key(v) >= tk)
            wv = tl.where(keep, tl.exp(v - mval), 0.0)
            tl.store(w_ptr + base + cols, wv, mask=valid)
            zval += tl.sum(wv, axis=0)
        tl.store(z_ptr + row, zval)


@triton.jit
def _topp_kernel(
    logits_ptr,
    w_ptr,
    p_ptr,
    z_ptr,
    tp_ptr,
    idx_ptr,
    n,
    num_chunks,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * n
    lane = tl.arange(0, BLOCK)
    pval = tl.load(p_ptr + row)
    pval = tl.minimum(tl.maximum(pval, 0.0), 1.0)
    zval = tl.load(z_ptr + row)
    target = pval * zval
    one = tl.full((), 1, tl.uint32)
    threshold = tl.zeros((), tl.uint32)
    for i in tl.range(0, 32):
        bit = 31 - i
        cand = threshold | (one << bit)
        wsum = tl.zeros((), tl.float32)
        for c in tl.range(0, num_chunks):
            cols = c * BLOCK + lane
            valid = cols < n
            v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
            key = _order_key(v)
            wv = tl.load(w_ptr + base + cols, mask=valid, other=0.0)
            wsum += tl.sum(tl.where(valid & (key >= cand), wv, 0.0), axis=0)
        threshold = tl.where((wsum >= target) & (wsum > 0.0), cand, threshold)
    gt_sum = tl.zeros((), tl.float32)
    eq_count = tl.zeros((), tl.int32)
    eq_weight = tl.zeros((), tl.float32)
    for c in tl.range(0, num_chunks):
        cols = c * BLOCK + lane
        valid = cols < n
        v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
        key = _order_key(v)
        wv = tl.load(w_ptr + base + cols, mask=valid, other=0.0)
        is_gt = valid & (key > threshold)
        is_eq = valid & (key == threshold)
        gt_sum += tl.sum(tl.where(is_gt, wv, 0.0), axis=0)
        eq_count += tl.sum(is_eq.to(tl.int32), axis=0)
        eq_weight = tl.maximum(eq_weight, tl.max(tl.where(is_eq, wv, 0.0), axis=0))
    safe_weight = tl.where(eq_weight > 0.0, eq_weight, 1.0)
    keep_ties = tl.math.ceil((target - gt_sum) / safe_weight).to(tl.int32)
    keep_ties = tl.minimum(tl.maximum(keep_ties, 1), eq_count)
    idx_cut = tl.zeros((), tl.int32)
    if keep_ties < eq_count:
        remaining = keep_ties
        found = tl.zeros((), tl.int32)
        cut = tl.zeros((), tl.int32)
        for step in tl.range(0, num_chunks):
            if found == 0:
                ci = num_chunks - 1 - step
                cols = ci * BLOCK + lane
                valid = cols < n
                v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
                key = _order_key(v)
                eq = valid & (key == threshold)
                n_eq = tl.sum(eq.to(tl.int32), axis=0)
                if n_eq >= remaining:
                    x = tl.zeros((), tl.int32)
                    for b in tl.static_range(12, -1, -1):
                        cand_x = x | (1 << b)
                        cnt = tl.sum((eq & (lane >= cand_x)).to(tl.int32), axis=0)
                        x = tl.where(cnt >= remaining, cand_x, x)
                    cut = ci * BLOCK + x
                    found = 1
                else:
                    remaining = remaining - n_eq
        idx_cut = cut
    tl.store(tp_ptr + row, threshold.to(tl.int32, bitcast=True))
    tl.store(idx_ptr + row, idx_cut)


@triton.jit
def _mask_kernel(
    logits_ptr,
    out_ptr,
    tk_ptr,
    tp_ptr,
    idx_ptr,
    n,
    BLOCK: tl.constexpr,
    HAS_K: tl.constexpr,
    HAS_P: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = cols < n
    base = row * n
    v = tl.load(logits_ptr + base + cols, mask=valid, other=0.0)
    key = _order_key(v)
    keep = valid
    if HAS_K:
        tk = tl.load(tk_ptr + row).to(tl.uint32, bitcast=True)
        keep = keep & (key >= tk)
    if HAS_P:
        tp = tl.load(tp_ptr + row).to(tl.uint32, bitcast=True)
        idx_cut = tl.load(idx_ptr + row)
        keep = keep & ((key > tp) | ((key == tp) & (cols >= idx_cut)))
    out = tl.where(keep, v, -float("inf"))
    tl.store(out_ptr + base + cols, out, mask=valid)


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
    block = min(_THRESHOLD_BLOCK, max(64, triton.next_power_of_2(n)))
    num_chunks = triton.cdiv(n, block)
    device = logits.device
    out = torch.empty_like(logits)
    tk = torch.empty((m,), dtype=torch.int32, device=device)
    tp = torch.empty((m,), dtype=torch.int32, device=device) if has_p else tk
    idx = torch.empty((m,), dtype=torch.int32, device=device) if has_p else tk
    z = torch.empty((m,), dtype=torch.float32, device=device) if has_p else out
    w = torch.empty_like(logits) if has_p else out
    k_arg = k_i32 if has_k else tk
    p_arg = p if has_p else out
    with torch_device_fn.device(logits.device):
        _stats_kernel[(m,)](
            logits,
            k_arg,
            w,
            tk,
            z,
            n,
            num_chunks,
            k_stride,
            BLOCK=block,
            HAS_K=has_k,
            HAS_P=has_p,
            num_warps=1,
        )
        if has_p:
            _topp_kernel[(m,)](
                logits,
                w,
                p_arg,
                z,
                tp,
                idx,
                n,
                num_chunks,
                BLOCK=block,
                num_warps=1,
            )
        _mask_kernel[(m, num_chunks)](
            logits,
            out,
            tk,
            tp,
            idx,
            n,
            BLOCK=block,
            HAS_K=has_k,
            HAS_P=has_p,
            num_warps=1,
        )
    return out
