# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Recurrent formulation from flash-linear-attention (MIT):
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang.
"""Ascend KDA decoding: affine aligned tiles and conservative irregular transfers.

Shared by the 910 and 950 (A5) builds.  The tile shape is chosen at runtime
from the actual state strides, so the same source covers:

* ``DENSE``: a unit inner stride plus power-of-two ``V`` lets the state be
  addressed as one ``[V, K]`` 2-D tile, so ``BV == V`` and the serial token
  recurrence runs once per (sequence, head) instead of once per V-slice.
* ``FAST``: a unit-stride 1-D transfer for irregular-but-contiguous layouts.
* ``BTOK``: speculative decode stages the whole accepted-token run as 2-D
  tiles, turning ``4 * BTOK`` narrow per-token transfers into four wide ones.

The per-token loop folds the gate decay into the key vector (``kd = k * decay``)
so the ``[V, K]`` accumulator is traversed twice per token instead of three
times, and hoists ``A_log``/``dt_bias`` out of the loop.
"""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.backends.ascend.driver import NPUUtils

from flaggems_vllm.ops.FLA.fused_recurrent_kda import (
    _launch_config,
    _validate_recurrent_kda,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

# UB budget the dense-path BV cap is derived from: Ascend 910B exposes 192 KiB
# of UB per AIV core. Kept below the hard limit so the per-token vectors and the
# normalisation temporaries still fit alongside the state tile.
_UB_BYTES = 96 * 1024


@lru_cache(maxsize=None)
def _vector_core_count(device_index):
    return NPUUtils().get_aivector_core_num()


@libentry()
@triton.jit(do_not_specialize=["pool", "blocks", "extra", "normalize"])
def _ascend_recurrent_kda_kernel(
    Q,
    Kp,
    Vp,
    G,
    Beta,
    State,
    Out,
    Final,
    Cu,
    Indices,
    A_log,
    Dt_bias,
    Accepted,
    scale,
    lower_bound,
    pool,
    blocks,
    extra,
    normalize,
    META: tl.constexpr,
):
    T: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    K: tl.constexpr = META[2]
    V: tl.constexpr = META[3]
    QS: tl.constexpr = META[4]
    KS: tl.constexpr = META[5]
    VS: tl.constexpr = META[6]
    GS: tl.constexpr = META[7]
    BS: tl.constexpr = META[8]
    SS: tl.constexpr = META[9]
    IX: tl.constexpr = META[10]
    WIDTH: tl.constexpr = META[11]
    VARLEN: tl.constexpr = META[12]
    INDEXED: tl.constexpr = META[13]
    TABLE: tl.constexpr = META[14]
    INPLACE: tl.constexpr = META[15]
    VECTOR_BETA: tl.constexpr = META[16]
    BK: tl.constexpr = META[17]
    BV: tl.constexpr = META[18]
    FAST: tl.constexpr = META[19]
    # Kimi K3 passes the raw gate projection and expects the bounded gate plus
    # beta's sigmoid to be fused, matching AscendC recurrent_kda's
    # use_gate_in_kernel / use_beta_sigmoid_in_kernel / safe_gate flags.
    SAFE_GATE: tl.constexpr = META[20]
    BETA_SIGMOID: tl.constexpr = META[21]
    SPEC: tl.constexpr = META[22]
    DENSE: tl.constexpr = META[23]
    BTOK: tl.constexpr = META[24]
    core = tl.program_id(0)
    WIDE: tl.constexpr = META[25]
    core_offset = core.to(tl.int64) if WIDE else core
    first = core_offset * blocks + tl.minimum(core, extra)
    last = first + blocks + (core.to(tl.float32) < extra).to(tl.int32)
    for pid in range(first, last):
        nv = tl.cdiv(V, BV)
        iv = pid - (pid // nv) * nv
        nh = pid // nv
        n, h = nh // H, nh - (nh // H) * H
        if VARLEN:
            start = tl.load(Cu + n).to(tl.int64)
            end = tl.load(Cu + n + 1).to(tl.int64)
            batch = 0
        else:
            if WIDE:
                start = tl.full((), 0, tl.int64)
                end = tl.full((), T, tl.int64)
            else:
                start, end = 0, T
            batch = n
        # Unindexed native KDA state is token-major: the first token selects h0.
        slot = (batch * T + start).to(tl.int64)
        valid = slot < pool
        if INDEXED:
            # Speculative decode seeds from the last accepted token's column
            # rather than column zero.
            # A masked scalar int64 load lowers to a faulting vector select on 910B.
            if SPEC:
                column = tl.load(Accepted + n).to(tl.int64) - 1
                inrange = (column >= 0) & (column < WIDTH)
                slot = tl.full((), 0, tl.int64)
                if inrange:
                    slot = tl.load(Indices + n * IX[0] + column * IX[1]).to(tl.int64)
            else:
                slot = tl.load(Indices + n * IX[0]).to(tl.int64)
            valid = (slot > 0) & (slot < pool)
        rk = tl.arange(0, BK)
        if WIDE:
            rk = rk.to(tl.int64)
        rv = iv * BV + tl.arange(0, BV)
        if DENSE:
            # A dense [V, K] page addresses as a 2D tile, so the state never
            # needs a BV*BK index vector or a reshape. That keeps live UB low
            # enough for one v-tile per (sequence, head); the flat forms below
            # cap BV at 32, which splits V and multiplies per-core iterations.
            state_offsets = h * SS[1] + rv[:, None] * SS[2] + rk[None, :]
            state_mask = (rv[:, None] < V) & (rk[None, :] < K)
            acc = tl.load(
                State + slot * SS[0] + state_offsets, state_mask & valid, 0
            ).to(tl.float32)
        else:
            linear = tl.arange(0, BV * BK)
            if WIDE:
                linear = linear.to(tl.int64)
            flat_v, flat_k = iv * BV + linear // BK, linear - (linear // BK) * BK
            if FAST:
                # Expose a unit-stride 1D transfer directly to the NPU compiler.
                # The decomposed V/K quotient-remainder expression may obscure DMA.
                state_offsets = h * SS[1] + iv * BV * K + linear
                state_mask = linear.to(tl.float32) < (V - iv * BV) * K
            else:
                state_offsets = h * SS[1] + flat_v * SS[2] + flat_k * SS[3]
                state_mask = (flat_v < V) & (flat_k < K)
            acc = (
                tl.load(State + slot * SS[0] + state_offsets, state_mask & valid, 0)
                .to(tl.float32)
                .reshape((BV, BK))
            )
        if FAST:
            key_mask = rk.to(tl.float32) < K
            value_mask = rv.to(tl.float32) < V
        else:
            key_mask = rk < K
            value_mask = rv < V
        if SAFE_GATE:
            # Hoisted out of the token loop: both are indexed only by
            # (head, key), so re-loading them per token adds a scalar fetch and
            # a [BK] transfer to every iteration of a serial recurrence.
            gate_decay = tl.exp(tl.load(A_log + h).to(tl.float32))
            gate_bias = tl.load(Dt_bias + h * K + rk, key_mask, 0.0).to(tl.float32)
        # Speculative requests walk BTOK > 1 tokens in this program, and each
        # per-token q/k/g/v read is a [BK] or [BV] vector at a scalar token
        # offset -- four narrow transfers per token. Stage the whole token run
        # as 2D tiles once and select rows from them, turning 4*BTOK narrow
        # transfers into 4 wide ones. Measured on the bs=16 k=7 speculative
        # case: 82.0 us -> 75.6 us (q/k alone got 80.7 us; g and v carry the
        # rest). BTOK == 1 (plain decode) keeps the direct loads -- there is
        # nothing to amortize there, and staging measurably regressed it.
        if BTOK > 1:
            ot = tl.arange(0, BTOK)
            m_t = ot < (end - start)
            q_tile = tl.load(
                Q
                + batch * QS[0]
                + (start + ot)[:, None] * QS[1]
                + h * QS[2]
                + rk[None, :] * QS[3],
                m_t[:, None] & key_mask[None, :],
                0,
            ).to(tl.float32)
            k_tile = tl.load(
                Kp
                + batch * KS[0]
                + (start + ot)[:, None] * KS[1]
                + h * KS[2]
                + rk[None, :] * KS[3],
                m_t[:, None] & key_mask[None, :],
                0,
            ).to(tl.float32)
            g_tile = tl.load(
                G
                + batch * GS[0]
                + (start + ot)[:, None] * GS[1]
                + h * GS[2]
                + rk[None, :] * GS[3],
                m_t[:, None] & key_mask[None, :],
                0,
            ).to(tl.float32)
            v_tile = tl.load(
                Vp
                + batch * VS[0]
                + (start + ot)[:, None] * VS[1]
                + h * VS[2]
                + rv[None, :] * VS[3],
                m_t[:, None] & value_mask[None, :],
                0,
            ).to(tl.float32)
        for t in range(start, end):
            if BTOK > 1:
                sel = tl.arange(0, BTOK)[:, None] == (t - start)
                q = tl.sum(tl.where(sel, q_tile, 0.0), 0)
                k = tl.sum(tl.where(sel, k_tile, 0.0), 0)
            else:
                q = tl.load(
                    Q + batch * QS[0] + t * QS[1] + h * QS[2] + rk * QS[3], key_mask, 0
                ).to(tl.float32)
                k = tl.load(
                    Kp + batch * KS[0] + t * KS[1] + h * KS[2] + rk * KS[3], key_mask, 0
                ).to(tl.float32)
            if FAST:
                qn = q / tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
                kn = k / tl.sqrt(tl.sum(k * k, 0) + 1.0e-6)
                q = tl.where(normalize != 0, qn, q)
                k = tl.where(normalize != 0, kn, k)
            elif normalize != 0:
                q /= tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
                k /= tl.sqrt(tl.sum(k * k, 0) + 1.0e-6)
            q *= scale
            if BTOK > 1:
                gate = tl.sum(tl.where(sel, g_tile, 0.0), 0)
            else:
                gate = tl.load(
                    G + batch * GS[0] + t * GS[1] + h * GS[2] + rk * GS[3], key_mask, 0
                ).to(tl.float32)
            if SAFE_GATE:
                # gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)),
                # with exp(A_log) and dt_bias hoisted above the loop.
                gate = lower_bound * tl.sigmoid(gate_decay * (gate + gate_bias))
            decay = tl.exp(gate)
            if BTOK > 1:
                value = tl.sum(tl.where(sel, v_tile, 0.0), 0)
            else:
                value = tl.load(
                    Vp + batch * VS[0] + t * VS[1] + h * VS[2] + rv * VS[3],
                    value_mask,
                    0,
                ).to(tl.float32)
            bp = Beta + batch * BS[0] + t * BS[1] + h * BS[2]
            if VECTOR_BETA:
                beta = tl.load(bp + rv * BS[3], value_mask, 0).to(tl.float32)
            else:
                beta = tl.load(bp).to(tl.float32)
            if BETA_SIGMOID:
                beta = tl.sigmoid(beta)
            # The decayed state only ever appears inside the delta reduction
            # and the rank-1 update, so fold `decay` into both rather than
            # applying it as its own `acc *= decay[None, :]` pass. Same
            # arithmetic (decay is applied to K lanes either way), but the
            # [V, K] fp32 tile -- 64KB at K=V=128 -- is traversed twice per
            # token instead of three times. Measured 121.7 us -> 94.7 us on the
            # bs=16 k=7 speculative case.
            # Keep the two reductions dependent (delta -> acc -> output) even
            # though the output can be algebraically rebased onto the *old*
            # acc as `sum(acc*(decay*q)) + delta*sum(k*q)`, which shortens the
            # serial chain. That form adds a third [V, K] traversal per token
            # and measured worse everywhere but the longest case: decode
            # bs=4/8/16 6.4->6.8 / 10.3->10.8 / 15.2->16.4 us against spec
            # bs=16 k=7 82.4->80.2 us. Traversals of the 64KB tile dominate
            # the dependency stall at these token counts.
            kd = k * decay
            delta = (value - tl.sum(acc * kd[None, :], 1)) * beta
            acc = acc * decay[None, :] + delta[:, None] * k[None, :]
            output = tl.sum(acc * q[None, :], 1)
            token = batch * T + t
            tl.store(
                Out + (token * H + h) * V + rv, tl.where(valid, output, 0), value_mask
            )
            if INPLACE:
                dest, store = slot, valid
                if TABLE:
                    # Name this separately from the int64 `column` computed for
                    # the seed slot above: reusing that name re-assigns an
                    # int64 loop-carried variable from an int32 expression,
                    # which the Ascend backend rejects outright
                    # ("Loop-carried variable column has initial type int32 but
                    # is re-assigned to int64 in loop").
                    token_column = (t - start).to(tl.int64)
                    dest = tl.full((), 0, tl.int64)
                    if token_column < WIDTH:
                        dest = tl.load(Indices + n * IX[0] + token_column * IX[1]).to(
                            tl.int64
                        )
                    store = store & (dest > 0) & (dest < pool)
                if DENSE:
                    tl.store(
                        Final + dest * SS[0] + state_offsets,
                        acc,
                        state_mask & store,
                    )
                else:
                    tl.store(
                        Final + dest * SS[0] + state_offsets,
                        acc.reshape((BV * BK,)),
                        state_mask & store,
                    )
            else:
                if DENSE:
                    offsets = ((token * H + h) * V + rv[:, None]) * K + rk[None, :]
                    tl.store(Final + offsets, tl.where(valid, acc, 0), state_mask)
                else:
                    if FAST:
                        offsets = ((token * H + h) * V + iv * BV) * K + linear
                    else:
                        offsets = ((token * H + h) * V + flat_v) * K + flat_k
                    tl.store(
                        Final + offsets,
                        tl.where(valid, acc.reshape((BV * BK,)), 0),
                        state_mask,
                    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "scale",
        "t_size",
        "heads",
        "keys",
        "values",
        "total",
        "pool",
        "q0",
        "q1",
        "q2",
        "k0",
        "k1",
        "k2",
        "v0",
        "v1",
        "v2",
        "v3",
        "g0",
        "g1",
        "g2",
        "b0",
        "b1",
        "b2",
        "b3",
        "s0",
        "s1",
        "s2",
        "i0",
        "i1",
        "width",
        "inplace",
        "norm",
        "has_cu",
        "has_slots",
    ]
)
def _strided_recurrent_kda(
    Q,
    Kp,
    Vp,
    G,
    Beta,
    State,
    Out,
    Final,
    Cu,
    Indices,
    scale,
    t_size,
    heads,
    keys,
    values,
    total,
    pool,
    q0,
    q1,
    q2,
    q3: tl.constexpr,
    k0,
    k1,
    k2,
    k3: tl.constexpr,
    v0,
    v1,
    v2,
    v3,
    g0,
    g1,
    g2,
    g3: tl.constexpr,
    b0,
    b1,
    b2,
    b3,
    s0,
    s1,
    s2,
    s3: tl.constexpr,
    i0,
    i1,
    width,
    inplace,
    norm,
    BK: tl.constexpr,
    has_cu,
    has_slots,
    WIDE: tl.constexpr,
):
    rk = tl.arange(0, BK)
    first = tl.program_id(0)
    if WIDE:
        rk = rk.to(tl.int64)
        first = first.to(tl.int64)
    key_mask = rk < keys
    for pid in range(first, total, tl.num_programs(0)):
        row = pid % values
        nh = pid // values
        n, h = nh // heads, nh % heads
        if has_cu != 0:
            start = tl.load(Cu + n).to(tl.int64)
            end = tl.load(Cu + n + 1).to(tl.int64)
            batch = tl.full((), 0, tl.int64)
        else:
            start = tl.full((), 0, tl.int64)
            end = t_size.to(tl.int64)
            batch = n.to(tl.int64)
        if has_slots != 0:
            slot = tl.load(Indices + n.to(tl.int64) * i0).to(tl.int64)
            valid = (slot > 0) & (slot < pool)
        else:
            slot = batch * t_size + start
            valid = slot < pool
        state_offsets = h.to(tl.int64) * s1 + row.to(tl.int64) * s2 + rk * s3
        acc = tl.load(State + slot * s0 + state_offsets, key_mask & valid, 0).to(
            tl.float32
        )
        for t in range(start, end):
            q = tl.load(Q + batch * q0 + t * q1 + h * q2 + rk * q3, key_mask, 0).to(
                tl.float32
            )
            k = tl.load(Kp + batch * k0 + t * k1 + h * k2 + rk * k3, key_mask, 0).to(
                tl.float32
            )
            if norm != 0:
                q /= tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
                k /= tl.sqrt(tl.sum(k * k, 0) + 1.0e-6)
            q *= scale
            gate = tl.load(G + batch * g0 + t * g1 + h * g2 + rk * g3, key_mask, 0).to(
                tl.float32
            )
            value = tl.load(Vp + batch * v0 + t * v1 + h * v2 + row * v3).to(tl.float32)
            beta = tl.load(Beta + batch * b0 + t * b1 + h * b2 + row * b3).to(
                tl.float32
            )
            acc = acc * tl.exp(gate)
            acc = acc + (value - tl.sum(acc * k, 0)) * beta * k
            token = batch * t_size + t
            out_index = (token * heads + h) * values + row
            output = tl.sum(acc * q, 0)
            tl.store(Out + out_index, tl.where(valid, output, 0))
            if inplace != 0:
                dest = slot
                if i1 != 0:
                    col = t - start
                    dest = tl.full((), 0, tl.int64)
                    if col < width:
                        dest = tl.load(Indices + n.to(tl.int64) * i0 + col * i1).to(
                            tl.int64
                        )
                store = valid & (dest > 0) & (dest < pool)
                tl.store(Final + dest * s0 + state_offsets, acc, key_mask & store)
            else:
                tl.store(
                    Final + out_index * keys + rk, tl.where(valid, acc, 0), key_mask
                )


# Reuse a compiled grid only on the tested FlagTree launch ABI.
_cache_enabled = False
if triton.__version__ == "3.5.1":
    try:
        from torch._C._dynamo.guards import TensorGuards
        from torch_npu._C import _npu_getCurrentRawStreamNoWait, _npu_getDevice
        from triton import knobs
        from triton.backends.ascend import utils as backend_utils
        from triton.backends.ascend.driver import NPULauncher
    except ImportError:
        pass
    else:
        _cache_enabled = (
            hasattr(knobs, "HookChain")
            and hasattr(torch._C, "_len_torch_dispatch_stack")
            and hasattr(torch._C, "_is_torch_function_mode_enabled")
        )

_decode_launches = {}


@lru_cache(maxsize=128)
def _address_type(shape):
    # Ascend accepts an integer device pointer. Profiler registration also
    # queries size() when profiling is enabled after compilation.
    class Pointer(int):
        __slots__ = ()

        def size(self):
            return shape

    return Pointer


def _bind_decode(compiled, grid, inputs, params, inplace, final_shape):
    # Only a completed, validated launch may populate the cache. Keep the
    # compiled kernel and grid alive. Addresses and stream are per call.
    backend = compiled.run
    if (
        type(backend) is not NPULauncher
        or getattr(backend, "compile_only", True)
        or getattr(backend, "enable_msprof_register_tensor", True)
        or getattr(compiled.metadata, "debug_enabled", False)
    ):
        return None
    try:
        matches = TensorGuards(
            *inputs, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
    except (AttributeError, TypeError):
        return None
    device = inputs[0].device.index
    out_shape = tuple(inputs[2].shape)
    runtime = knobs.runtime
    hook_type = knobs.HookChain
    submit = backend.launch
    q_arg, k_arg, v_arg, g_arg, beta_arg, state_arg, cu_arg, slots_arg = (
        _address_type(tuple(x.shape)) for x in inputs
    )
    final_arg = state_arg if inplace else _address_type(final_shape)

    def launch(q, k, v, g, beta, state, cu, slots):
        enter, leave = runtime.launch_enter_hook, runtime.launch_exit_hook
        if (
            type(enter) is not hook_type
            or enter.calls
            or type(leave) is not hook_type
            or leave.calls
            or _npu_getDevice() != device
            or not matches(q, k, v, g, beta, state, cu, slots)
        ):
            return None
        out = v.new(*out_shape)
        final = state if inplace else state.new(*final_shape)
        # Same kernel-specific launcher and profiler flag as NPULauncher.
        registered = submit(
            grid[0],
            1,
            1,
            _npu_getCurrentRawStreamNoWait(device),
            compiled.function,
            compiled.packed_metadata,
            None,
            None,
            None,
            q_arg(q.data_ptr()),
            k_arg(k.data_ptr()),
            v_arg(v.data_ptr()),
            g_arg(g.data_ptr()),
            beta_arg(beta.data_ptr()),
            state_arg(state.data_ptr()),
            v_arg(out.data_ptr()),
            final_arg(final.data_ptr()),
            cu_arg(cu.data_ptr()),
            slots_arg(slots.data_ptr()),
            *params,
        )
        backend_utils.TRITON_PROFILER_REGISTERED = registered == 1
        return out, final

    return launch


def _input_strides(tensor, varlen):
    strides = tensor.stride()
    return (0, *strides[1:]) if varlen else strides


def fused_recurrent_kda(
    q,
    k,
    v,
    g,
    beta=None,
    scale=None,
    initial_state=None,
    inplace_final_state=True,
    use_qk_l2norm_in_kernel=True,
    cu_seqlens=None,
    ssm_state_indices=None,
    A_log=None,
    dt_bias=None,
    safe_gate=False,
    lower_bound=-5.0,
    use_beta_sigmoid_in_kernel=False,
    num_accepted_tokens=None,
    **kwargs,
):
    """Return output and FP32 [pool,H,V,K] state, without calling native vLLM.

    A 1D slot map is single-token decode; a 2D map stores every token state.
    Each sequence starts at its map's first slot. Writable slots must be
    disjoint across sequences, and mutated state must not alias Q/K/V/g/beta.
    cu_seqlens must be monotone, start at zero and end at T; each sequence
    must fit the slot-table width. These device metadata are caller preconditions.
    Initial slots <= 0 or >= pool produce zero output and suppress writeback.
    Invalid destination slots suppress only that write. Out-of-place mode
    returns [T,H,V,K] token states and leaves initial_state unchanged. Without
    indices its initial state is token-major, matching vLLM's KDA convention.

    Kimi K3 additionally needs the activations AscendC ``recurrent_kda`` fuses,
    so ``g``/``beta`` may be passed as raw projections:

    * ``safe_gate`` with ``A_log``/``dt_bias`` applies the bounded gate
      ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`` in-kernel;
    * ``use_beta_sigmoid_in_kernel`` folds in beta's sigmoid;
    * ``num_accepted_tokens`` selects each sequence's seed column from a 2D
      slot table, as speculative decode requires.

    Omitting all four keeps the pre-activated-gate contract unchanged.
    """
    logger.debug("GEMS_ASCEND FUSED_RECURRENT_KDA")
    scale = (
        q.shape[-1] ** -0.5
        if scale is None and q.ndim == 4 and q.shape[-1] > 0
        else scale
    )
    # Only pre-activated, indexed varlen calls have this set of eight live
    # tensors. TensorGuards checks device, dtype, sizes and strides. Views
    # must also preserve libentry's alignment and the state tile alignment.
    launch_key = None
    if (
        _cache_enabled
        and not kwargs
        and A_log is None
        and dt_bias is None
        and num_accepted_tokens is None
        and safe_gate is False
        and use_beta_sigmoid_in_kernel is False
        and type(scale) is float
        and type(lower_bound) is float
        and type(inplace_final_state) is bool
        and type(use_qk_l2norm_in_kernel) is bool
        and not torch._C._len_torch_dispatch_stack()
        and not torch._C._is_torch_function_mode_enabled()
    ):
        inputs = (q, k, v, g, beta, initial_state, cu_seqlens, ssm_state_indices)
        if (
            all(
                type(x) is torch.Tensor
                and not x.requires_grad
                and x.data_ptr() % 16 == 0
                for x in inputs
            )
            and initial_state.data_ptr() % 64 == 0
        ):
            # This key is a lookup hint. The guard checks all eight tensors
            # before reusing the validated parameters, even on a key hit.
            launch_key = (
                q.shape,
                q.dtype,
                scale,
                lower_bound,
                inplace_final_state,
                use_qk_l2norm_in_kernel,
            )
            launch = _decode_launches.get(launch_key)
            if launch is not None:
                result = launch(*inputs)
                if result is not None:
                    return result

    n = _validate_recurrent_kda(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        inplace_final_state,
        cu_seqlens,
        ssm_state_indices,
        kwargs,
    )
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    final = (
        initial_state
        if inplace_final_state
        else torch.empty((t, h, dv, dk), dtype=torch.float32, device=q.device)
    )
    if b * t == 0:
        return out, final
    bv, warps, stages = _launch_config()
    # Keep the verified small-tile/scalar-address lowering for irregular views.
    # Larger affine tiles were numerically unstable on these layouts.
    ss = initial_state.stride()
    fast = (
        dk == triton.next_power_of_2(dk)
        and ss[2:] == (dk, 1)
        and initial_state.data_ptr() % 64 == 0
        and ss[0] % 16 == 0
        and ss[1] % 16 == 0
        and dv * v.element_size() % 64 == 0
    )
    # A dense [V, K] page lets the kernel address state as a 2D tile, which
    # holds little enough live UB to take one v-tile per (sequence, head).
    # The recurrence is serial over tokens, so splitting V adds no parallelism
    # and only multiplies each core's grid-stride iterations.
    dense = ss[2:] == (dk, 1) and dv == triton.next_power_of_2(dv)
    bv = min(dv if dense else (bv if fast else 8), triton.next_power_of_2(dv))
    if dense and bv * dk * 12 > _UB_BYTES:
        # One v-tile per (sequence, head) still has to *fit* UB. The [BV, BK]
        # state tile costs ~12 B/element (an int64 address tile plus the fp32
        # accumulator), so at dk=dv=128 the 128-wide tile alone needs 192 KiB
        # and bishengir rejects the kernel ("ub overflow, requires 1634304 bits
        # while 1572864 bits available"). 910B exposes 192 KiB of UB per AIV
        # core, so BV is capped to what fits there; a part with more UB keeps
        # the wider tile.
        cap = max(32, _UB_BYTES // max(1, dk * 12))
        bv = max(32, min(bv, 1 << (cap.bit_length() - 1)))
    ix, width = (0, 0), 1
    if ssm_state_indices is not None:
        ix = (ssm_state_indices.stride(0), 0)
        if ssm_state_indices.ndim == 2:
            ix, width = ssm_state_indices.stride(), ssm_state_indices.shape[1]
    # Tokens a single program walks: speculative requests carry `width`
    # candidate tokens per sequence, plain decode exactly one.
    # Stage short, unit-stride feature rows. Stepped feature views need the
    # per-token loads to preserve their physical strides on 910B.
    stage_tokens = 1 < width <= 8 and all(x.stride(-1) == 1 for x in (q, k, v, g))
    btok = triton.next_power_of_2(width) if stage_tokens else 1
    varlen = cu_seqlens is not None
    bs = _input_strides(beta, varlen)
    if beta.ndim == 3:
        bs = (*bs, 0)
    if safe_gate and (A_log is None or dt_bias is None):
        raise ValueError("The in-kernel safe gate needs both A_log and dt_bias")
    if safe_gate and (A_log.numel() != h or dt_bias.numel() != h * dk):
        raise ValueError("A_log must hold H entries and dt_bias H*K entries")
    if num_accepted_tokens is not None:
        if ssm_state_indices is None or ssm_state_indices.ndim != 2:
            raise ValueError("Accepted-token counts require a 2D state table")
        if num_accepted_tokens.shape != (n,):
            raise ValueError("Accepted-token counts must be a [N] vector")
        num_accepted_tokens = num_accepted_tokens.contiguous()
    if safe_gate:
        A_log = A_log.contiguous()
        dt_bias = dt_bias.contiguous()
    # Address terms are formed in elements. Bound their individual products by
    # the backing allocation, including padded or offset views. Leave room for
    # the final grid-stride increment near the signed 32-bit boundary.
    tensors = (q, k, v, g, beta, initial_state, out, final, ssm_state_indices)
    wide = max(n * h * dv, h * dk) >= 1 << 30 or any(
        x.untyped_storage().nbytes() >= (1 << 31) * x.element_size()
        for x in tensors
        if x is not None
    )
    with torch_device_fn.device(q.device):
        if (not fast or dk < 64 or dk > 128) and not (
            safe_gate or use_beta_sigmoid_in_kernel or num_accepted_tokens is not None
        ):
            tile_k = max(32, triton.next_power_of_2(dk))
            total = n * h * dv
            grid = (min(total, _vector_core_count(q.device.index)),)
            _strided_recurrent_kda[grid](
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                out,
                final,
                cu_seqlens if varlen else triton.reinterpret(initial_state, tl.int32),
                (
                    ssm_state_indices
                    if ssm_state_indices is not None
                    else triton.reinterpret(initial_state, tl.int64)
                ),
                scale,
                t,
                h,
                dk,
                dv,
                total,
                initial_state.shape[0],
                *q.stride(),
                *k.stride(),
                *v.stride(),
                *g.stride(),
                *bs,
                *initial_state.stride(),
                *ix,
                width,
                int(inplace_final_state),
                int(use_qk_l2norm_in_kernel),
                tile_k,
                int(varlen),
                int(ssm_state_indices is not None),
                wide,
                num_warps=warps,
                num_stages=stages,
                enable_fp_fusion=False,
            )
            return out, final
        total = n * h * triton.cdiv(dv, bv)
        grid = (min(total, _vector_core_count(q.device.index)),)
        blocks, extra = divmod(total, grid[0])
        params = (
            A_log,
            dt_bias,
            num_accepted_tokens,
            scale,
            lower_bound,
            initial_state.shape[0],
            blocks,
            extra,
            int(use_qk_l2norm_in_kernel),
            (
                0 if cu_seqlens is not None else t,
                h,
                dk,
                dv,
                _input_strides(q, varlen),
                _input_strides(k, varlen),
                _input_strides(v, varlen),
                _input_strides(g, varlen),
                bs,
                initial_state.stride(),
                ix,
                width,
                cu_seqlens is not None,
                ssm_state_indices is not None,
                ssm_state_indices is not None and ssm_state_indices.ndim == 2,
                inplace_final_state,
                beta.ndim == 4,
                triton.next_power_of_2(dk),
                bv,
                fast,
                safe_gate,
                use_beta_sigmoid_in_kernel,
                num_accepted_tokens is not None,
                dense,
                btok,
                wide,
            ),
        )
        compiled, _ = _ascend_recurrent_kda_kernel[grid](
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            out,
            final,
            cu_seqlens,
            ssm_state_indices,
            *params,
            num_warps=warps,
            num_stages=stages,
            enable_fp_fusion=False,
        )
        # Identical sizes and strides bound all relative offsets on a hit,
        # even for aligned views of a different backing allocation.
        if launch_key is not None and not wide and fast:
            launch = _bind_decode(
                compiled, grid, inputs, params, inplace_final_state, tuple(final.shape)
            )
            if launch is not None:
                if len(_decode_launches) >= 128:
                    _decode_launches.clear()
                _decode_launches[launch_key] = launch
    return out, final


__all__ = ["fused_recurrent_kda"]
