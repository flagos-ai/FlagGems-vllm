# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging

import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _sum2_combine(ak, aq, bk, bq):
    return ak + bk, aq + bq


@triton.jit
def _ple_gate_norm_kernel(
    key_ptr,
    value_ptr,
    hidden_ptr,
    nk_ptr,
    nq_ptr,
    ncw_ptr,
    gated_ptr,
    normed_ptr,
    key_rs,
    value_rs,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    CHUNK0: tl.constexpr,
    CHUNK1: tl.constexpr,
    OFF0: tl.constexpr,
    OFF1: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    base = s * H
    dtype: tl.constexpr = key_ptr.dtype.element_ty
    inv_H: tl.constexpr = 1.0 / H
    inv_sqrt_H: tl.constexpr = 1.0 / (H**0.5)

    if CHUNK0 > 0:
        off0 = tl.arange(0, CHUNK0)
        nk0 = tl.load(nk_ptr + base + OFF0 + off0).to(tl.float32)
        nq0 = tl.load(nq_ptr + base + OFF0 + off0).to(tl.float32)
        ncw0 = tl.load(ncw_ptr + base + OFF0 + off0).to(tl.float32)
    if CHUNK1 > 0:
        off1 = tl.arange(0, CHUNK1)
        nk1 = tl.load(nk_ptr + base + OFF1 + off1).to(tl.float32)
        nq1 = tl.load(nq_ptr + base + OFF1 + off1).to(tl.float32)
        ncw1 = tl.load(ncw_ptr + base + OFF1 + off1).to(tl.float32)

    sumsq_k = 0.0
    sumsq_q = 0.0
    if CHUNK0 > 0:
        k0 = tl.load(key_ptr + t * key_rs + base + OFF0 + off0).to(tl.float32)
        q0 = tl.load(hidden_ptr + t * HC * H + base + OFF0 + off0).to(tl.float32)
        sk0, sq0 = tl.reduce((k0 * k0, q0 * q0), axis=0, combine_fn=_sum2_combine)
        sumsq_k += sk0
        sumsq_q += sq0
    if CHUNK1 > 0:
        k1 = tl.load(key_ptr + t * key_rs + base + OFF1 + off1).to(tl.float32)
        q1 = tl.load(hidden_ptr + t * HC * H + base + OFF1 + off1).to(tl.float32)
        sk1, sq1 = tl.reduce((k1 * k1, q1 * q1), axis=0, combine_fn=_sum2_combine)
        sumsq_k += sk1
        sumsq_q += sq1

    rms_k = tl.rsqrt(sumsq_k * inv_H + eps)
    rms_q = tl.rsqrt(sumsq_q * inv_H + eps)

    dot = 0.0
    if CHUNK0 > 0:
        k0n = (k0 * rms_k * (1.0 + nk0)).to(dtype)
        q0n = (q0 * rms_q * (1.0 + nq0)).to(dtype)
        p0 = (k0n.to(tl.float32) * q0n.to(tl.float32)).to(dtype)
        dot += tl.sum(p0.to(tl.float32))
    if CHUNK1 > 0:
        k1n = (k1 * rms_k * (1.0 + nk1)).to(dtype)
        q1n = (q1 * rms_q * (1.0 + nq1)).to(dtype)
        p1 = (k1n.to(tl.float32) * q1n.to(tl.float32)).to(dtype)
        dot += tl.sum(p1.to(tl.float32))

    d = (dot * inv_sqrt_H).to(dtype).to(tl.float32)
    sign = tl.where(d < 0, -1.0, 0.0)
    sign = tl.where(d > 0, 1.0, sign)
    magnitude = tl.sqrt(tl.maximum(tl.abs(d), 1e-6)).to(dtype)
    g = tl.sigmoid(sign * magnitude).to(dtype).to(tl.float32)

    sumsq_g = 0.0
    if CHUNK0 > 0:
        v0 = tl.load(value_ptr + t * value_rs + OFF0 + off0).to(tl.float32)
        gated0 = (g * v0).to(dtype)
        gf0 = gated0.to(tl.float32)
        sumsq_g += tl.sum(gf0 * gf0)
    if CHUNK1 > 0:
        v1 = tl.load(value_ptr + t * value_rs + OFF1 + off1).to(tl.float32)
        gated1 = (g * v1).to(dtype)
        gf1 = gated1.to(tl.float32)
        sumsq_g += tl.sum(gf1 * gf1)

    rms_g = tl.rsqrt(sumsq_g * inv_H + eps)

    if CHUNK0 > 0:
        normed0 = gf0 * rms_g * (1.0 + ncw0)
        o0 = t * HC * H + base + OFF0 + off0
        tl.store(gated_ptr + o0, gated0)
        tl.store(normed_ptr + o0, normed0)
    if CHUNK1 > 0:
        normed1 = gf1 * rms_g * (1.0 + ncw1)
        o1 = t * HC * H + base + OFF1 + off1
        tl.store(gated_ptr + o1, gated1)
        tl.store(normed_ptr + o1, normed1)


def launch_ple_gate_norm(
    key, query, value, key_weight, query_weight, conv_weight, gated, normalized, eps
):
    logger.debug("GEMS_METAX PLE_GATE_NORM")
    tokens, branches, hidden = key.shape
    _ple_gate_norm_kernel[(tokens, branches)](
        key,
        value,
        query,
        key_weight,
        query_weight,
        conv_weight,
        gated,
        normalized,
        branches * hidden,
        hidden,
        eps,
        H=hidden,
        HC=branches,
        CHUNK0=2048,
        CHUNK1=512,
        OFF0=0,
        OFF1=2048,
        num_warps=2,
    )
