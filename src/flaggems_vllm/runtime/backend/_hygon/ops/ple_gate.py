# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import triton
import triton.language as tl


@triton.jit
def _ple_gate_tiled_kernel(
    key_ptr,  # [T, HC*H] with row stride key_rs
    value_ptr,  # [T, H] with row stride value_rs
    hidden_ptr,  # [T, HC*H]
    nk_ptr,  # [HC*H] norm_key weight
    nq_ptr,  # [HC*H] norm_query weight
    ncw_ptr,  # [HC*H] norm_conv weight
    gated_ptr,  # [T, HC*H] out
    normed_ptr,  # [T, HC*H] out
    key_rs,
    value_rs,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
):
    t = (tl.program_id(0) // HC).to(tl.int64)
    s = tl.program_id(0) % HC
    # Five unmasked 512-column segments share the same row reductions.
    lanes0 = tl.arange(0, 512) + 0
    lanes1 = tl.arange(0, 512) + 512
    lanes2 = tl.arange(0, 512) + 1024
    lanes3 = tl.arange(0, 512) + 1536
    lanes4 = tl.arange(0, 512) + 2048
    offs0 = s * H + lanes0
    offs1 = s * H + lanes1
    offs2 = s * H + lanes2
    offs3 = s * H + lanes3
    offs4 = s * H + lanes4
    dtype: tl.constexpr = key_ptr.dtype.element_ty

    k0 = tl.load(key_ptr + t * key_rs + offs0).to(tl.float32)
    k1 = tl.load(key_ptr + t * key_rs + offs1).to(tl.float32)
    k2 = tl.load(key_ptr + t * key_rs + offs2).to(tl.float32)
    k3 = tl.load(key_ptr + t * key_rs + offs3).to(tl.float32)
    k4 = tl.load(key_ptr + t * key_rs + offs4).to(tl.float32)
    q0 = tl.load(hidden_ptr + t * HC * H + offs0).to(tl.float32)
    q1 = tl.load(hidden_ptr + t * HC * H + offs1).to(tl.float32)
    q2 = tl.load(hidden_ptr + t * HC * H + offs2).to(tl.float32)
    q3 = tl.load(hidden_ptr + t * HC * H + offs3).to(tl.float32)
    q4 = tl.load(hidden_ptr + t * HC * H + offs4).to(tl.float32)
    nk0 = tl.load(nk_ptr + offs0).to(tl.float32)
    nk1 = tl.load(nk_ptr + offs1).to(tl.float32)
    nk2 = tl.load(nk_ptr + offs2).to(tl.float32)
    nk3 = tl.load(nk_ptr + offs3).to(tl.float32)
    nk4 = tl.load(nk_ptr + offs4).to(tl.float32)
    nq0 = tl.load(nq_ptr + offs0).to(tl.float32)
    nq1 = tl.load(nq_ptr + offs1).to(tl.float32)
    nq2 = tl.load(nq_ptr + offs2).to(tl.float32)
    nq3 = tl.load(nq_ptr + offs3).to(tl.float32)
    nq4 = tl.load(nq_ptr + offs4).to(tl.float32)

    # Match eager materialization at each intermediate tensor boundary.
    rk = tl.rsqrt(
        tl.sum((k0 * k0) + (k1 * k1) + (k2 * k2) + (k3 * k3) + (k4 * k4)) / H + eps
    )
    k_n0 = (k0 * rk * (1.0 + nk0)).to(dtype)
    k_n1 = (k1 * rk * (1.0 + nk1)).to(dtype)
    k_n2 = (k2 * rk * (1.0 + nk2)).to(dtype)
    k_n3 = (k3 * rk * (1.0 + nk3)).to(dtype)
    k_n4 = (k4 * rk * (1.0 + nk4)).to(dtype)
    rq = tl.rsqrt(
        tl.sum((q0 * q0) + (q1 * q1) + (q2 * q2) + (q3 * q3) + (q4 * q4)) / H + eps
    )
    q_n0 = (q0 * rq * (1.0 + nq0)).to(dtype)
    q_n1 = (q1 * rq * (1.0 + nq1)).to(dtype)
    q_n2 = (q2 * rq * (1.0 + nq2)).to(dtype)
    q_n3 = (q3 * rq * (1.0 + nq3)).to(dtype)
    q_n4 = (q4 * rq * (1.0 + nq4)).to(dtype)
    products0 = (k_n0.to(tl.float32) * q_n0.to(tl.float32)).to(dtype)
    products1 = (k_n1.to(tl.float32) * q_n1.to(tl.float32)).to(dtype)
    products2 = (k_n2.to(tl.float32) * q_n2.to(tl.float32)).to(dtype)
    products3 = (k_n3.to(tl.float32) * q_n3.to(tl.float32)).to(dtype)
    products4 = (k_n4.to(tl.float32) * q_n4.to(tl.float32)).to(dtype)
    dot = (
        tl.sum(
            (products0.to(tl.float32))
            + (products1.to(tl.float32))
            + (products2.to(tl.float32))
            + (products3.to(tl.float32))
            + (products4.to(tl.float32))
        )
        .to(dtype)
        .to(tl.float32)
    )
    d = dot / tl.sqrt(float(H))
    d = d.to(dtype).to(tl.float32)
    sign = tl.where(d < 0, -1.0, 0.0)
    sign = tl.where(d > 0, 1.0, sign)
    magnitude = tl.sqrt(tl.maximum(tl.abs(d), 1e-6)).to(dtype)
    g = tl.sigmoid(sign * magnitude)
    g = g.to(dtype).to(tl.float32)

    v0 = tl.load(value_ptr + t * value_rs + lanes0).to(tl.float32)
    v1 = tl.load(value_ptr + t * value_rs + lanes1).to(tl.float32)
    v2 = tl.load(value_ptr + t * value_rs + lanes2).to(tl.float32)
    v3 = tl.load(value_ptr + t * value_rs + lanes3).to(tl.float32)
    v4 = tl.load(value_ptr + t * value_rs + lanes4).to(tl.float32)
    gated0 = (g * v0).to(dtype)
    gated1 = (g * v1).to(dtype)
    gated2 = (g * v2).to(dtype)
    gated3 = (g * v3).to(dtype)
    gated4 = (g * v4).to(dtype)
    gf0 = gated0.to(tl.float32)
    gf1 = gated1.to(tl.float32)
    gf2 = gated2.to(tl.float32)
    gf3 = gated3.to(tl.float32)
    gf4 = gated4.to(tl.float32)
    ncw0 = tl.load(ncw_ptr + offs0).to(tl.float32)
    ncw1 = tl.load(ncw_ptr + offs1).to(tl.float32)
    ncw2 = tl.load(ncw_ptr + offs2).to(tl.float32)
    ncw3 = tl.load(ncw_ptr + offs3).to(tl.float32)
    ncw4 = tl.load(ncw_ptr + offs4).to(tl.float32)
    rc = tl.rsqrt(
        tl.sum((gf0 * gf0) + (gf1 * gf1) + (gf2 * gf2) + (gf3 * gf3) + (gf4 * gf4)) / H
        + eps
    )
    normed0 = gf0 * rc * (1.0 + ncw0)
    normed1 = gf1 * rc * (1.0 + ncw1)
    normed2 = gf2 * rc * (1.0 + ncw2)
    normed3 = gf3 * rc * (1.0 + ncw3)
    normed4 = gf4 * rc * (1.0 + ncw4)

    tl.store(gated_ptr + t * HC * H + offs0, gated0)
    tl.store(gated_ptr + t * HC * H + offs1, gated1)
    tl.store(gated_ptr + t * HC * H + offs2, gated2)
    tl.store(gated_ptr + t * HC * H + offs3, gated3)
    tl.store(gated_ptr + t * HC * H + offs4, gated4)
    tl.store(normed_ptr + t * HC * H + offs0, normed0)
    tl.store(normed_ptr + t * HC * H + offs1, normed1)
    tl.store(normed_ptr + t * HC * H + offs2, normed2)
    tl.store(normed_ptr + t * HC * H + offs3, normed3)
    tl.store(normed_ptr + t * HC * H + offs4, normed4)


@triton.jit
def _ple_gate_kernel(
    key_ptr,  # [T, HC*H] with row stride key_rs
    value_ptr,  # [T, H] with row stride value_rs
    hidden_ptr,  # [T, HC*H]
    nk_ptr,  # [HC*H] norm_key weight
    nq_ptr,  # [HC*H] norm_query weight
    ncw_ptr,  # [HC*H] norm_conv weight
    gated_ptr,  # [T, HC*H] out
    normed_ptr,  # [T, HC*H] out
    key_rs,
    value_rs,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
):
    t = (tl.program_id(0) // HC).to(tl.int64)
    s = tl.program_id(0) % HC
    lanes = tl.arange(0, 4096)
    mask = lanes < H
    offs = s * H + lanes
    dtype: tl.constexpr = key_ptr.dtype.element_ty

    k = tl.load(key_ptr + t * key_rs + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(hidden_ptr + t * HC * H + offs, mask=mask, other=0.0).to(tl.float32)
    nk = tl.load(nk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    nq = tl.load(nq_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Match eager materialization at each intermediate tensor boundary.
    k_n = (k * tl.rsqrt(tl.sum(k * k) / H + eps) * (1.0 + nk)).to(dtype)
    q_n = (q * tl.rsqrt(tl.sum(q * q) / H + eps) * (1.0 + nq)).to(dtype)
    products = (k_n.to(tl.float32) * q_n.to(tl.float32)).to(dtype)
    dot = tl.sum(products.to(tl.float32)).to(dtype).to(tl.float32)
    d = dot / tl.sqrt(float(H))
    d = d.to(dtype).to(tl.float32)
    sign = tl.where(d < 0, -1.0, 0.0)
    sign = tl.where(d > 0, 1.0, sign)
    magnitude = tl.sqrt(tl.maximum(tl.abs(d), 1e-6)).to(dtype)
    g = tl.sigmoid(sign * magnitude)
    g = g.to(dtype).to(tl.float32)

    v = tl.load(value_ptr + t * value_rs + lanes, mask=mask, other=0.0).to(tl.float32)
    gated = (g * v).to(dtype)
    gf = gated.to(tl.float32)
    ncw = tl.load(ncw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = gf * tl.rsqrt(tl.sum(gf * gf) / H + eps) * (1.0 + ncw)

    tl.store(gated_ptr + t * HC * H + offs, gated, mask=mask)
    tl.store(normed_ptr + t * HC * H + offs, normed, mask=mask)


def launch_ple_gate(
    key, query, value, key_weight, query_weight, conv_weight, gated, normalized, eps
):
    # The masked row avoids the five-way accumulation chain for large FP16 batches.
    if key.dtype == torch.float16 and key.shape[0] > 128:
        _ple_gate_kernel[(key.shape[0] * 4,)](
            key,
            value,
            query,
            key_weight,
            query_weight,
            conv_weight,
            gated,
            normalized,
            key.stride(0),
            value.stride(0),
            eps,
            H=2560,
            HC=4,
            num_warps=1,
        )
        return
    _ple_gate_tiled_kernel[(key.shape[0] * 4,)](
        key,
        value,
        query,
        key_weight,
        query_weight,
        conv_weight,
        gated,
        normalized,
        key.stride(0),
        value.stride(0),
        eps,
        H=2560,
        HC=4,
        num_warps=1,
    )
