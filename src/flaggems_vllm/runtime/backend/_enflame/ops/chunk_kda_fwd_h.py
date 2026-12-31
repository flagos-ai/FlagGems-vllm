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

"""Enflame GCU resident KDA H: fixed chunks, FP32 recurrence, BF16 snapshots."""

import logging
from numbers import Integral
from operator import index

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

CHUNK = 64
DIM = 128


@triton.jit(do_not_specialize=["T", "H"])
def _strict_h(
    K,
    W,
    U,
    G,
    INITIAL,
    SNAPSHOTS,
    VALUES,
    FINAL,
    CU,
    CHUNK_OFFSETS,
    T,
    H,
    BV: tl.constexpr,
    CHUNK: tl.constexpr,
    DIM: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    value_tile = tl.program_id(2)
    start = tl.load(CU + seq).to(tl.int32)
    end = tl.load(CU + seq + 1).to(tl.int32)
    first_chunk = tl.load(CHUNK_OFFSETS + seq).to(tl.int32)
    kk = tl.arange(0, DIM)
    vv = value_tile * BV + tl.arange(0, BV)
    rr = tl.arange(0, CHUNK)
    state_offset = (seq * H + head) * DIM * DIM + vv[:, None] * DIM + kk[None, :]
    state = tl.load(INITIAL + state_offset).to(tl.float32)
    for c in range(tl.cdiv(end - start, CHUNK)):
        tokens = start + c * CHUNK + rr
        valid = tokens < end
        rounded_state = state.to(tl.bfloat16)
        snap_offset = (
            ((first_chunk + c) * H + head) * DIM * DIM + vv[:, None] * DIM + kk[None, :]
        )
        tl.store(SNAPSHOTS + snap_offset, rounded_state)
        w = tl.load(
            W + (head * T + tokens[:, None]) * DIM + kk[None, :],
            valid[:, None],
            other=0,
        )
        prediction = tl.dot(w, tl.trans(state).to(tl.bfloat16))
        u = tl.load(
            U + (head * T + tokens[:, None]) * DIM + vv[None, :],
            valid[:, None],
            other=0,
        ).to(tl.float32)
        values = u - prediction
        tl.store(
            VALUES + (head * T + tokens[:, None]) * DIM + vv[None, :],
            values.to(tl.bfloat16),
            valid[:, None],
        )
        valid_f = valid.to(tl.float32)
        values_masked = (values * valid_f[:, None]).to(tl.bfloat16)
        kg = tl.load(
            K + (head * T + tokens[None, :]) * DIM + kk[:, None],
            valid[None, :],
            other=0,
        )
        delta = tl.trans(tl.dot(kg, values_masked))
        last = tl.minimum(start + (c + 1) * CHUNK, end) - 1
        gate = tl.load(G + (head * T + last) * DIM + kk)
        decay = tl.math.exp2(gate.to(tl.float32))
        state = state * decay[None, :] + delta
    tl.store(FINAL + state_offset, state)


def _validate(k, w, u, gk, initial_state, cu_seqlens, value_tile):
    if not isinstance(value_tile, Integral) or value_tile not in (32, 64, 128):
        raise ValueError("value_tile must be 32, 64 or 128")
    if k.ndim != 4 or k.shape[0] != 1 or k.shape[-1] != DIM or k.shape[1] <= 0:
        raise ValueError("expected BNSD [1,H,T,128] with H > 0")
    if k.device.type != "gcu":
        raise NotImplementedError("only GCU is supported")
    for name, tensor in (("k", k), ("w", w), ("u", u), ("gk", gk)):
        dtype = torch.float32 if name == "gk" else torch.bfloat16
        if tensor.shape != k.shape or tensor.device != k.device:
            raise ValueError(f"{name}: shape/device must match k")
        if tensor.dtype != dtype or not tensor.is_contiguous():
            raise NotImplementedError(f"{name}: requires contiguous {dtype}")
    if not isinstance(cu_seqlens, (list, tuple)):
        raise NotImplementedError("cu_seqlens must be a host list or tuple")
    if not all(isinstance(x, Integral) for x in cu_seqlens):
        raise NotImplementedError("cumulative lengths must contain host integers")
    cu = tuple(index(x) for x in cu_seqlens)
    if (
        len(cu) < 2
        or cu[0] != 0
        or cu[-1] != k.shape[2]
        or any(a > b for a, b in zip(cu, cu[1:]))
    ):
        raise ValueError("cumulative lengths must be nondecreasing and cover T")
    expected = (len(cu) - 1, k.shape[1], DIM, DIM)
    if initial_state.shape != expected or initial_state.device != k.device:
        raise ValueError("initial_state must have same-device shape [N,H,V,K]")
    if initial_state.dtype != torch.float32 or not initial_state.is_contiguous():
        raise NotImplementedError("initial_state must be contiguous FP32")
    for tensor in (k, w, u, gk, initial_state):
        if tensor.requires_grad:
            raise NotImplementedError("only forward inference is supported")
    return cu


def chunk_kda_fwd_h(k, w, u, *, gk, initial_state, cu_seqlens, value_tile=128):
    """Return native-shaped (h BF16, v_new BF16, final_state FP32).

    Input state is never mutated. Unsupported contracts raise; no framework
    compute fallback is used.
    """
    cu = _validate(k, w, u, gk, initial_state, cu_seqlens, value_tile)
    value_tile = index(value_tile)
    offsets = [0]
    for a, b in zip(cu, cu[1:]):
        offsets.append(offsets[-1] + triton.cdiv(b - a, CHUNK))
    total_chunks = offsets[-1]
    _, heads, tokens, _ = k.shape
    snapshots = torch.empty(
        (1, total_chunks, heads, DIM, DIM), device=k.device, dtype=k.dtype
    )
    values = torch.empty_like(u)
    final = torch.empty_like(initial_state)
    cu_dev = torch.tensor(cu, dtype=torch.int32, device=k.device)
    offsets_dev = torch.tensor(offsets[:-1], dtype=torch.int32, device=k.device)
    logger.debug("GEMS_ENFLAME CHUNK_KDA_FWD_H")
    _strict_h[(len(cu) - 1, heads, DIM // value_tile)](
        K=k,
        W=w,
        U=u,
        G=gk,
        INITIAL=initial_state,
        SNAPSHOTS=snapshots,
        VALUES=values,
        FINAL=final,
        CU=cu_dev,
        CHUNK_OFFSETS=offsets_dev,
        T=tokens,
        H=heads,
        BV=value_tile,
        CHUNK=CHUNK,
        DIM=DIM,
        num_warps=4,
    )
    return snapshots, values, final
