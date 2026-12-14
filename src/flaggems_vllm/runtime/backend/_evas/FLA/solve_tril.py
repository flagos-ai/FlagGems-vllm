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

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501

import logging
import os

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from .block_ptr import load_masked_block, make_masked_block_ptr, store_masked_block
from .index import prepare_chunk_indices
from .utils import input_guard

logger = logging.getLogger(__name__)

FLA_TRIL_PRECISION = os.environ.get("FLA_TRIL_PRECISION", "ieee")
ALLOWED_TRIL_PRECISIONS = ["ieee", "tf32", "tf32x3"]
assert (
    FLA_TRIL_PRECISION in ALLOWED_TRIL_PRECISIONS
), f"FLA_TRIL_PRECISION must be one of {ALLOWED_TRIL_PRECISIONS}, but got {FLA_TRIL_PRECISION}"


@triton.jit
def _solve_tril_16x16_local(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    TOTAL_T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    i_t,
    i_bh,
):
    CAPACITY: tl.constexpr = B * TOTAL_T if IS_VARLEN else TOTAL_T
    i_bh = tl.minimum(tl.maximum(i_bh, 0), B * H - 1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        bos = tl.minimum(tl.maximum(bos, 0), CAPACITY)
        eos = tl.minimum(tl.maximum(eos, bos), CAPACITY)
        T = eos - bos
    else:
        T = TOTAL_T
        bos = i_b.to(tl.int64) * T
        eos = bos + T
    bos = bos.to(tl.int64)
    i_t = tl.minimum(tl.maximum(i_t, 0), tl.maximum(tl.cdiv(CAPACITY, BT) - 1, 0))
    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    A = A + (bos * H + i_h) * BT
    Ai = Ai + (bos * H + i_h) * 16

    offset = (i_t * 16) % BT
    p_A = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * 16, offset), (16, 16), (1, 0)
    )
    # [16, 16]
    b_A = load_masked_block(p_A, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )
    b_A = -tl.where(m_A, b_A, 0)

    for i in range(2, min(16, T - i_t * 16)):
        # [16]
        b_a = -tl.load(A + (i_t * 16 + i) * H * BT + o_i + offset)
        b_a = b_a + tl.sum(b_a[:, None] * b_A, 0)
        b_A = tl.where((o_i == i)[:, None], b_a, b_A)
    b_A += m_I
    p_Ai = make_masked_block_ptr(
        Ai, (T, 16), (H * 16, 1), (i_t * 16, 0), (16, 16), (1, 0)
    )
    store_masked_block(
        p_Ai,
        b_A.to(p_Ai[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )


@libentry()
@triton.jit
def solve_tril_16x16_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    _solve_tril_16x16_local(
        A,
        Ai,
        cu_seqlens,
        chunk_indices,
        T,
        B,
        H,
        BT,
        IS_VARLEN,
        DOT_PRECISION,
        i_t,
        i_bh,
    )


@triton.jit
def _merge_16x16_to_32x32_inverse_local(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    TOTAL_T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    i_t,
    i_bh,
):
    CAPACITY: tl.constexpr = B * TOTAL_T if IS_VARLEN else TOTAL_T
    i_bh = tl.minimum(tl.maximum(i_bh, 0), B * H - 1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        bos = tl.minimum(tl.maximum(bos, 0), CAPACITY)
        eos = tl.minimum(tl.maximum(eos, bos), CAPACITY)
        T = eos - bos
    else:
        T = TOTAL_T
        bos = i_b.to(tl.int64) * T
        eos = bos + T

    bos = bos.to(tl.int64)
    i_t = tl.minimum(tl.maximum(i_t, 0), tl.maximum(tl.cdiv(CAPACITY, BT) - 1, 0))
    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    A += (bos * H + i_h) * BT
    Ai += (bos * H + i_h) * BT

    p_A_11 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT, 0), (16, 16), (1, 0)
    )
    p_A_22 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 16, 16), (16, 16), (1, 0)
    )
    b_Ai_11 = load_masked_block(
        p_A_11, boundary_check=(0, 1), padding_option="zero"
    ).to(tl.float32)
    b_Ai_22 = load_masked_block(
        p_A_22, boundary_check=(0, 1), padding_option="zero"
    ).to(tl.float32)
    # [16, 16]
    b_Ai_11 = -tl.where(m_A, b_Ai_11, 0)
    b_Ai_22 = -tl.where(m_A, b_Ai_22, 0)

    for i in range(2, min(16, T - i_t * BT)):
        b_a_11 = -tl.load(A + (i_t * BT + i) * H * BT + o_i)
        b_a_11 += tl.sum(b_a_11[:, None] * b_Ai_11, 0)
        b_Ai_11 = tl.where((o_i == i)[:, None], b_a_11, b_Ai_11)
    for i in range(16 + 2, min(32, T - i_t * BT)):
        b_a_22 = -tl.load(A + (i_t * BT + i) * H * BT + o_i + 16)
        b_a_22 += tl.sum(b_a_22[:, None] * b_Ai_22, 0)
        b_Ai_22 = tl.where((o_i == i - 16)[:, None], b_a_22, b_Ai_22)

    b_Ai_11 += m_I
    b_Ai_22 += m_I

    p_A_21 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 16, 0), (16, 16), (1, 0)
    )
    b_A_21 = load_masked_block(p_A_21, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )
    b_Ai_21 = -tl.dot(
        tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION),
        b_Ai_11,
        input_precision=DOT_PRECISION,
    )

    p_Ai_11 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT, 0), (16, 16), (1, 0)
    )
    p_Ai_21 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 16, 0), (16, 16), (1, 0)
    )
    p_Ai_22 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 16, 16), (16, 16), (1, 0)
    )
    store_masked_block(
        p_Ai_11,
        b_Ai_11.to(p_Ai_11[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_22,
        b_Ai_22.to(p_Ai_22[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_21,
        b_Ai_21.to(p_Ai_21[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )


@libentry()
@triton.jit
def merge_16x16_to_32x32_inverse_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    _merge_16x16_to_32x32_inverse_local(
        A,
        Ai,
        cu_seqlens,
        chunk_indices,
        T,
        B,
        H,
        BT,
        IS_VARLEN,
        DOT_PRECISION,
        i_t,
        i_bh,
    )


@triton.jit
def _merge_16x16_to_64x64_inverse_local(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    TOTAL_T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    i_t,
    i_bh,
):
    CAPACITY: tl.constexpr = B * TOTAL_T if IS_VARLEN else TOTAL_T
    i_bh = tl.minimum(tl.maximum(i_bh, 0), B * H - 1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        bos = tl.minimum(tl.maximum(bos, 0), CAPACITY)
        eos = tl.minimum(tl.maximum(eos, bos), CAPACITY)
        T = eos - bos
    else:
        T = TOTAL_T
        bos = i_b.to(tl.int64) * T
        eos = bos + T

    bos = bos.to(tl.int64)
    i_t = tl.minimum(tl.maximum(i_t, 0), tl.maximum(tl.cdiv(CAPACITY, BT) - 1, 0))
    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    A += (bos * H + i_h) * BT
    Ai += (bos * H + i_h) * BT

    p_A_11 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT, 0), (16, 16), (1, 0)
    )
    p_A_22 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 16, 16), (16, 16), (1, 0)
    )
    p_A_33 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 32, 32), (16, 16), (1, 0)
    )
    p_A_44 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 48, 48), (16, 16), (1, 0)
    )
    b_Ai_11 = load_masked_block(
        p_A_11, boundary_check=(0, 1), padding_option="zero"
    ).to(tl.float32)
    b_Ai_22 = load_masked_block(
        p_A_22, boundary_check=(0, 1), padding_option="zero"
    ).to(tl.float32)
    b_Ai_33 = load_masked_block(
        p_A_33, boundary_check=(0, 1), padding_option="zero"
    ).to(tl.float32)
    b_Ai_44 = load_masked_block(
        p_A_44, boundary_check=(0, 1), padding_option="zero"
    ).to(tl.float32)
    # [16, 16]
    b_Ai_11 = -tl.where(m_A, b_Ai_11, 0)
    b_Ai_22 = -tl.where(m_A, b_Ai_22, 0)
    b_Ai_33 = -tl.where(m_A, b_Ai_33, 0)
    b_Ai_44 = -tl.where(m_A, b_Ai_44, 0)

    for i in range(2, min(16, T - i_t * BT)):
        b_a_11 = -tl.load(A + (i_t * BT + i) * H * BT + o_i)
        b_a_11 += tl.sum(b_a_11[:, None] * b_Ai_11, 0)
        b_Ai_11 = tl.where((o_i == i)[:, None], b_a_11, b_Ai_11)
    for i in range(16 + 2, min(32, T - i_t * BT)):
        b_a_22 = -tl.load(A + (i_t * BT + i) * H * BT + o_i + 16)
        b_a_22 += tl.sum(b_a_22[:, None] * b_Ai_22, 0)
        b_Ai_22 = tl.where((o_i == i - 16)[:, None], b_a_22, b_Ai_22)
    for i in range(32 + 2, min(48, T - i_t * BT)):
        b_a_33 = -tl.load(A + (i_t * BT + i) * H * BT + o_i + 32)
        b_a_33 += tl.sum(b_a_33[:, None] * b_Ai_33, 0)
        b_Ai_33 = tl.where((o_i == i - 32)[:, None], b_a_33, b_Ai_33)
    for i in range(48 + 2, min(64, T - i_t * BT)):
        b_a_44 = -tl.load(A + (i_t * BT + i) * H * BT + o_i + 48)
        b_a_44 += tl.sum(b_a_44[:, None] * b_Ai_44, 0)
        b_Ai_44 = tl.where((o_i == i - 48)[:, None], b_a_44, b_Ai_44)
    b_Ai_11 += m_I
    b_Ai_22 += m_I
    b_Ai_33 += m_I
    b_Ai_44 += m_I

    p_A_21 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 16, 0), (16, 16), (1, 0)
    )
    p_A_31 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 32, 0), (16, 16), (1, 0)
    )
    p_A_32 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 32, 16), (16, 16), (1, 0)
    )
    p_A_41 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 48, 0), (16, 16), (1, 0)
    )
    p_A_42 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 48, 16), (16, 16), (1, 0)
    )
    p_A_43 = make_masked_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 48, 32), (16, 16), (1, 0)
    )
    b_A_21 = load_masked_block(p_A_21, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )
    b_A_31 = load_masked_block(p_A_31, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )
    b_A_32 = load_masked_block(p_A_32, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )
    b_A_41 = load_masked_block(p_A_41, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )
    b_A_42 = load_masked_block(p_A_42, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )
    b_A_43 = load_masked_block(p_A_43, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )
    b_Ai_21 = -tl.dot(
        tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION),
        b_Ai_11,
        input_precision=DOT_PRECISION,
    )
    b_Ai_32 = -tl.dot(
        tl.dot(b_Ai_33, b_A_32, input_precision=DOT_PRECISION),
        b_Ai_22,
        input_precision=DOT_PRECISION,
    )
    b_Ai_43 = -tl.dot(
        tl.dot(b_Ai_44, b_A_43, input_precision=DOT_PRECISION),
        b_Ai_33,
        input_precision=DOT_PRECISION,
    )

    b_Ai_31 = -tl.dot(
        b_Ai_33,
        tl.dot(b_A_31, b_Ai_11, input_precision=DOT_PRECISION)
        + tl.dot(b_A_32, b_Ai_21, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )
    b_Ai_42 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_42, b_Ai_22, input_precision=DOT_PRECISION)
        + tl.dot(b_A_43, b_Ai_32, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )
    b_Ai_41 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_41, b_Ai_11, input_precision=DOT_PRECISION)
        + tl.dot(b_A_42, b_Ai_21, input_precision=DOT_PRECISION)
        + tl.dot(b_A_43, b_Ai_31, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )

    p_Ai_11 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT, 0), (16, 16), (1, 0)
    )
    p_Ai_22 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 16, 16), (16, 16), (1, 0)
    )
    p_Ai_33 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 32), (16, 16), (1, 0)
    )
    p_Ai_44 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 48), (16, 16), (1, 0)
    )
    p_Ai_21 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 16, 0), (16, 16), (1, 0)
    )
    p_Ai_31 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 0), (16, 16), (1, 0)
    )
    p_Ai_32 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 16), (16, 16), (1, 0)
    )
    p_Ai_41 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 0), (16, 16), (1, 0)
    )
    p_Ai_42 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 16), (16, 16), (1, 0)
    )
    p_Ai_43 = make_masked_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 32), (16, 16), (1, 0)
    )
    store_masked_block(
        p_Ai_11,
        b_Ai_11.to(p_Ai_11[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_22,
        b_Ai_22.to(p_Ai_22[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_33,
        b_Ai_33.to(p_Ai_33[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_44,
        b_Ai_44.to(p_Ai_44[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_21,
        b_Ai_21.to(p_Ai_21[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_31,
        b_Ai_31.to(p_Ai_31[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_32,
        b_Ai_32.to(p_Ai_32[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_41,
        b_Ai_41.to(p_Ai_41[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_42,
        b_Ai_42.to(p_Ai_42[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    store_masked_block(
        p_Ai_43,
        b_Ai_43.to(p_Ai_43[0].dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )


@libentry()
@triton.jit
def merge_16x16_to_64x64_inverse_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    _merge_16x16_to_64x64_inverse_local(
        A,
        Ai,
        cu_seqlens,
        chunk_indices,
        T,
        B,
        H,
        BT,
        IS_VARLEN,
        DOT_PRECISION,
        i_t,
        i_bh,
    )


@input_guard
def solve_tril(
    A: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float,
) -> torch.Tensor:
    """
    Compute the inverse of the matrix I + A
    A should be strictly lower triangular, i.e., A.triu() == 0.

    Args:
        A (torch.Tensor):
            [B, T, H, BT], where BT should only be 16, 32, or 64.
        cu_seqlens (torch.Tensor):
            The cumulative sequence lengths of the input tensor. Default: `None`.
        output_dtype (torch.dtype):
            The dtype of the output tensor. Default: `torch.float`.
            If `None`, the output dtype will be the same as the input dtype.

    Returns:
        (I + A)^-1 with the same shape as A
    """
    logger.debug("GEMS_EVAS SOLVE_TRIL")
    assert A.shape[-1] in [16, 32, 64]
    output_dtype = A.dtype if output_dtype is None else output_dtype

    B, T, H, BT = A.shape
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)

    Ai = torch.zeros_like(A, dtype=output_dtype)
    if BT == 16:
        merge_fn = solve_tril_16x16_kernel
    elif BT == 32:
        merge_fn = merge_16x16_to_32x32_inverse_kernel
    elif BT == 64:
        merge_fn = merge_16x16_to_64x64_inverse_kernel

    merge_fn[NT, B * H](
        A=A,
        Ai=Ai,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        BT=BT,
        IS_VARLEN=cu_seqlens is not None,
        DOT_PRECISION=FLA_TRIL_PRECISION,
        num_warps=1,
        num_stages=1,
    )
    return Ai
