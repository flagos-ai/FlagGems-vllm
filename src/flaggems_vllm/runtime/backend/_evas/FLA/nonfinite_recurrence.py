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

"""Recover affected recurrent outputs when the blocked form becomes non-finite."""
import triton
import triton.language as tl


@triton.jit
def _recover_nonfinite_local(
    Q,
    Key,
    Value,
    Gate,
    Beta,
    Transformed,
    Output,
    Initial,
    Final,
    Cu,
    Scale,
    T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INITIAL: tl.constexpr,
    STORE_FINAL: tl.constexpr,
    i_v,
    i_nh,
):
    (i_n, i_h) = (i_nh // H, i_nh % H)
    i_hg = i_h // (H // Hg)
    if IS_VARLEN:
        bos = tl.load(Cu + i_n).to(tl.int32)
        eos = tl.load(Cu + i_n + 1).to(tl.int32)
        CAPACITY: tl.constexpr = B * T
        bos = tl.minimum(tl.maximum(bos, 0), CAPACITY)
        eos = tl.minimum(tl.maximum(eos, bos), CAPACITY)
    else:
        bos = i_n * T
        eos = bos + T
    length = eos - bos
    offsets_v = i_v * BV + tl.arange(0, BV)
    offsets_k = tl.arange(0, BK)
    mask_v = offsets_v < V
    mask_k = offsets_k < K
    mask_state = mask_k[:, None] & mask_v[None, :]
    state_ptrs = ((i_n * H + i_h) * K + offsets_k[:, None]) * V + offsets_v[None, :]
    bad = tl.full((), False, tl.int1)
    for block in range(tl.cdiv(length, 64)):
        offsets_t = block * 64 + tl.arange(0, 64)
        mask = (offsets_t[:, None] < length) & mask_v[None, :]
        positions = ((bos + offsets_t[:, None]) * H + i_h) * V + offsets_v[None, :]
        transformed = tl.load(Transformed + positions, mask=mask, other=0).to(
            tl.float32
        )
        output = tl.load(Output + positions, mask=mask, other=0).to(tl.float32)
        transformed_bits = transformed.to(tl.int32, bitcast=True) & 2147483647
        output_bits = output.to(tl.int32, bitcast=True) & 2147483647
        nonfinite = (transformed_bits >= 2139095040) | (output_bits >= 2139095040)
        bad = bad | (tl.sum(tl.sum(nonfinite.to(tl.int32), 0), 0) != 0)
    if STORE_FINAL:
        final = tl.load(Final + state_ptrs, mask=mask_state, other=0).to(tl.float32)
        final_bits = final.to(tl.int32, bitcast=True) & 2147483647
        bad = bad | (tl.sum(tl.sum((final_bits >= 2139095040).to(tl.int32), 0), 0) != 0)
    if bad:
        state = tl.full((BK, BV), 0, tl.float32)
        if USE_INITIAL:
            state = tl.load(Initial + state_ptrs, mask=mask_state, other=0).to(
                tl.float32
            )
        for time in range(length):
            token = bos + time
            q = tl.load(
                Q + (token * Hg + i_hg) * K + offsets_k, mask=mask_k, other=0
            ).to(tl.float32)
            k = tl.load(
                Key + (token * Hg + i_hg) * K + offsets_k, mask=mask_k, other=0
            ).to(tl.float32)
            v = tl.load(
                Value + (token * H + i_h) * V + offsets_v, mask=mask_v, other=0
            ).to(tl.float32)
            g = tl.load(Gate + token * H + i_h).to(tl.float32)
            beta = tl.load(Beta + token * H + i_h).to(tl.float32)
            state = state * tl.exp(g)
            key_state = tl.sum(k[:, None] * state, 0)
            delta = v - key_state
            update = k[:, None] * delta[None, :] * beta
            state = state + update
            result = tl.sum(q[:, None] * state, 0) * Scale
            tl.store(Output + (token * H + i_h) * V + offsets_v, result, mask=mask_v)
        if STORE_FINAL:
            tl.store(Final + state_ptrs, state, mask=mask_state)


@triton.jit
def _recover_nonfinite_kernel(
    Q,
    Key,
    Value,
    Gate,
    Beta,
    Transformed,
    Output,
    Initial,
    Final,
    Cu,
    Scale,
    T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INITIAL: tl.constexpr,
    STORE_FINAL: tl.constexpr,
):
    _recover_nonfinite_local(
        Q,
        Key,
        Value,
        Gate,
        Beta,
        Transformed,
        Output,
        Initial,
        Final,
        Cu,
        Scale,
        T,
        B,
        H,
        Hg,
        K,
        V,
        BK,
        BV,
        IS_VARLEN,
        USE_INITIAL,
        STORE_FINAL,
        tl.program_id(0),
        tl.program_id(1),
    )


def recover_nonfinite_outputs(
    q, k, v, g, beta, transformed, output, initial_state, final_state, cu_seqlens, scale
):
    """Recompute affected sequence/head/value tiles from prepared compute inputs.

    The private forward validates metadata and promotes low precision inputs.
    Finite blocked outputs and requested final states remain unchanged."""
    from flaggems_vllm.runtime import torch_device_fn

    (batch, length, hg, width) = q.shape
    (heads, values) = v.shape[2:]
    sequences = cu_seqlens.numel() - 1 if cu_seqlens is not None else batch
    constants = dict(
        T=length,
        B=batch,
        H=heads,
        Hg=hg,
        K=width,
        V=values,
        BK=triton.next_power_of_2(width),
        BV=32,
        IS_VARLEN=cu_seqlens is not None,
        USE_INITIAL=initial_state is not None,
        STORE_FINAL=final_state is not None,
    )
    with torch_device_fn.device(q.device):
        _recover_nonfinite_kernel[triton.cdiv(values, 32), sequences * heads](
            q,
            k,
            v,
            g,
            beta,
            transformed,
            output,
            initial_state,
            final_state,
            cu_seqlens,
            scale,
            **constants,
        )
    return (output, final_state)
