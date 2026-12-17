# SPDX-License-Identifier: Apache-2.0
"""Ascend KDA prefill with up to eight statically unrolled state chunks per launch.

CANN 9/FlagTree produced incorrect values with a dynamic loop-carried Cube
state tile. Static unrolling removes that loop backedge; kernel boundaries
separate groups. Distinct input/output state buffers also keep stage tuning
from consuming its own previous output.
"""

import logging
from functools import lru_cache
from operator import itemgetter

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.data_movement import contiguous_copy, copy_to, fill
from flaggems_vllm.ops.FLA.chunk_kda_with_fused_gate import (
    _CHUNK,
    _RCP_LN2,
    _SUBCHUNK,
    _chunk_layout_args,
    _ckfg_gate,
    _ckfg_inter,
    _ckfg_intra,
    _ckfg_inverse,
    _ckfg_output,
    _ckfg_recompute,
    _gate_bias_args,
    _metadata_expand,
    _metadata_init,
    _norm_rows,
    _stage_bench,
    _validate,
)
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@lru_cache(maxsize=128)
def _stage_launchers(device, shape, n, dtypes, scale, norm, final):
    # The cache stores compiled runners only, never tensors or stream handles.
    return {}


def _launch(stages, kernel, grid, **args):
    if stages is None:
        kernel[grid](**args)
        return
    cache, stream = stages
    entry = cache.get(kernel)
    if entry is None:
        compiled, meta = kernel[grid](**args)
        dims = grid(meta) if callable(grid) else grid
        cache[kernel] = (
            compiled[(dims + (1, 1))[:3]],
            itemgetter(*kernel.arg_names),
            meta,
        )
        return
    run, ordered, meta = entry
    run(*ordered({**args, **meta}), stream=stream)


def _packed_chunks(stages, cu, t, n):
    # Only the launch grid is reusable. Rebuild offsets and indices on device
    # for every call, even if the same cu_seqlens tensor was passed previously.
    chunks = triton.cdiv(t, _CHUNK)
    nt = chunks + n
    indices = cu.new_empty((nt, 2))
    offsets = cu.new_empty((n + 1,))
    _launch(
        stages,
        _metadata_init,
        (1,),
        CU=cu,
        OFF=offsets,
        IDX=indices,
        N=n,
        NT=nt,
        SENTINEL=chunks + 1,
        BN=triton.next_power_of_2(n),
        BT=triton.next_power_of_2(nt),
        num_warps=4,
    )
    _launch(
        stages, _metadata_expand, (n,), CU=cu, OFF=offsets, IDX=indices, num_warps=1
    )
    return indices, offsets


@libentry()
@triton.jit(do_not_specialize=["N"])
def _ckfg_zero_matrices_ascend(Akk, Aqk, Ai, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    tl.store(Akk + i, 0, mask)
    tl.store(Aqk + i, 0, mask)
    tl.store(Ai + i, 0, mask)


@libentry()
@triton.jit(do_not_specialize=["N", "K"])
def _ckfg_prepare_ascend(
    Q,
    Keys,
    QN,
    KN,
    Akk,
    Aqk,
    Ai,
    N,
    K,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    BT: tl.constexpr,
):
    _norm_rows(Q, QN, N, K, BLOCK, ROWS)
    _norm_rows(Keys, KN, N, K, BLOCK, ROWS)
    # Matrix rows follow the same flattened B/T/H order as Q and K.
    i = tl.program_id(0) * ROWS * BT + tl.arange(0, ROWS * BT)
    mask = i < N * BT
    tl.store(Akk + i, 0, mask)
    tl.store(Aqk + i, 0, mask)
    tl.store(Ai + i, 0, mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("ckfg_state_ascend"),
    key=["T", "H", "K", "V", "BT"],
    use_cuda_graph=False,
    do_bench=_stage_bench,
)
@triton.jit(do_not_specialize=["chunk", "T", "K", "V", "INITIAL", "FINAL"])
def _ckfg_state_ascend(
    k,
    v,
    w,
    v_new,
    gk,
    h,
    h0,
    ht,
    S,
    cu_seqlens,
    chunk_offsets,
    chunk,
    T,
    H: tl.constexpr,
    K,
    V,
    INITIAL,
    FINAL,
    BT: tl.constexpr,
    CHUNKS: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    VARLEN,
):
    iv, nh = tl.program_id(0), tl.program_id(1)
    seq, head = nh // H, nh % H
    if VARLEN:
        bos = tl.load(cu_seqlens + seq).to(tl.int32)
        end = tl.load(cu_seqlens + seq + 1).to(tl.int32)
        length = end - bos
        first = tl.load(chunk_offsets + seq).to(tl.int32)
    else:
        bos = seq * T
        length = T
        first = seq * tl.cdiv(T, BT)
    if (chunk * BT < length) | (chunk == 0):
        rv = iv * BV + tl.arange(0, BV)
        rk = tl.arange(0, BK)
        rt = tl.arange(0, BT)
        mask_h = (rv[:, None] < V) & (rk[None, :] < K)
        state = tl.full((BV, BK), 0, tl.float32)
        if INITIAL:
            state = tl.load(
                h0 + nh * V * K + rv[:, None] * K + rk[None, :], mask_h, other=0
            ).to(tl.float32)
        for step in tl.static_range(CHUNKS):
            index = chunk + step
            if index * BT < length:
                tl.store(
                    h
                    + ((first + index) * H + head) * V * K
                    + rv[:, None] * K
                    + rk[None, :],
                    state,
                    mask_h,
                )
                pos = index * BT + rt
                wk = tl.load(
                    w + ((bos + pos[:, None]) * H + head) * K + rk[None, :],
                    (pos[:, None] < length) & (rk[None, :] < K),
                    other=0,
                )
                vu = tl.load(
                    v + ((bos + pos[:, None]) * H + head) * V + rv[None, :],
                    (pos[:, None] < length) & (rv[None, :] < V),
                    other=0,
                ).to(tl.float32)
                residual = vu
                if INITIAL or step > 0:
                    residual = vu - tl.dot(
                        wk, tl.trans(state).to(wk.dtype), input_precision="ieee"
                    )
                residual = tl.where(
                    (pos[:, None] < length) & (rv[None, :] < V), residual, 0
                ).to(v.dtype.element_ty)
                tl.store(
                    v_new + ((bos + pos[:, None]) * H + head) * V + rv[None, :],
                    residual,
                    (pos[:, None] < length) & (rv[None, :] < V),
                )
                last = tl.minimum((index + 1) * BT, length) - 1
                decay = tl.load(
                    gk + ((bos + last) * H + head) * K + rk, rk < K, other=0
                )
                kg = tl.load(
                    k + ((bos + pos[:, None]) * H + head) * K + rk[None, :],
                    (pos[:, None] < length) & (rk[None, :] < K),
                    other=0,
                )
                state = state * tl.exp2(decay)[None, :] + tl.trans(
                    tl.dot(tl.trans(kg), residual, input_precision="ieee")
                )
        tl.store(S + nh * V * K + rv[:, None] * K + rk[None, :], state, mask_h)
        if FINAL:
            if (chunk + CHUNKS) * BT >= length:
                tl.store(ht + nh * V * K + rv[:, None] * K + rk[None, :], state, mask_h)


def chunk_kda_with_fused_gate(
    q,
    k,
    v,
    raw_g,
    beta,
    A_log,
    g_bias,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
    **kwargs,
):
    """Return output and optional [N,H,V,K] FP32 final state.

    Beta is already activated. Packed cu_seqlens must be monotone, start at 0
    and end at T. Like vLLM 0.24.0, extra kwargs do not select a safe gate.
    """
    logger.debug("GEMS_ASCEND CHUNK_KDA_WITH_FUSED_GATE")
    n = _validate(q, k, v, raw_g, beta, A_log, g_bias, initial_state, cu_seqlens, scale)
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    scale = dk ** (-0.5) if scale is None else scale
    q, k, v, raw_g, beta = map(contiguous_copy, (q, k, v, raw_g, beta))
    a = contiguous_copy(A_log).view(-1)
    bias = contiguous_copy(g_bias).view(-1) if g_bias is not None else None
    state = contiguous_copy(initial_state) if initial_state is not None else None
    final = (
        torch.empty((n, h, dv, dk), dtype=torch.float32, device=q.device)
        if output_final_state
        else None
    )
    if t == 0 or b == 0:
        if final is not None:
            if state is None:
                fill(final, 0)
            else:
                copy_to(contiguous_copy(state, dtype=torch.float32), final)
        return (v, final)
    cu = contiguous_copy(cu_seqlens) if cu_seqlens is not None else None
    stages = None
    # FlagTree 3.5 runners accept the complete signature, including constexprs.
    # A single state group keeps each stage's pointer types and grid invariant.
    if (
        t <= 8 * _CHUNK
        and triton.__version__.startswith("3.5.")
        and type(scale) is float
        and type(use_qk_l2norm_in_kernel) is bool
        and type(output_final_state) is bool
    ):
        inputs = (q, k, v, raw_g, beta, a, bias, state, cu)
        if all(x is None or x.data_ptr() % 16 == 0 for x in inputs):
            cache = _stage_launchers(
                q.device,
                (b, t, h, dk, dv),
                n,
                tuple(x.dtype if x is not None else None for x in inputs),
                scale,
                use_qk_l2norm_in_kernel,
                output_final_state,
            )
            # Resolve the active stream once per call, including on cache hits.
            driver = triton.runtime.driver.active
            stages = cache, driver.get_current_stream(q.device.index)
    matrix_shape = (b, t, h, _CHUNK)
    akk = torch.empty(matrix_shape, dtype=torch.float32, device=q.device)
    aqk = torch.empty_like(akk)
    inverse = torch.empty(matrix_shape, dtype=k.dtype, device=q.device)
    key_tile = max(64 if t <= 256 else 16, triton.next_power_of_2(dk))
    if use_qk_l2norm_in_kernel:
        qn, kn = torch.empty_like(q), torch.empty_like(k)
        rows = 32
        _launch(
            stages,
            _ckfg_prepare_ascend,
            (triton.cdiv(b * t * h, rows),),
            Q=q,
            Keys=k,
            QN=qn,
            KN=kn,
            Akk=akk,
            Aqk=aqk,
            Ai=inverse,
            N=b * t * h,
            K=dk,
            BLOCK=key_tile,
            ROWS=rows,
            BT=_CHUNK,
            num_warps=4,
            num_stages=2,
        )
        q, k = qn, kn
    else:
        _ckfg_zero_matrices_ascend[(triton.cdiv(akk.numel(), 512),)](
            akk, aqk, inverse, akk.numel(), 512, num_warps=4, num_stages=2
        )
    if cu is None:
        indices, offsets = (None, None)
        nt = triton.cdiv(t, _CHUNK)
    else:
        indices, offsets = _packed_chunks(stages, cu, t, n)
        nt = indices.shape[0]
    packing = _chunk_layout_args(cu, indices, q.device)
    gate = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    _launch(
        stages,
        _ckfg_gate,
        lambda meta: (triton.cdiv(dk, meta["BD"]), nt, b * h),
        g=raw_g,
        A=a,
        y=gate,
        **_gate_bias_args(bias, a),
        **packing,
        cumsum_scale=_RCP_LN2,
        beta=1.0,
        threshold=20.0,
        T=t,
        H=h,
        D=dk,
        BT=_CHUNK,
    )
    common = dict(
        q=q,
        k=k,
        g=gate,
        beta=beta,
        A=akk,
        Aqk=aqk,
        scale=scale,
        **packing,
        T=t,
        H=h,
        K=dk,
        BT=_CHUNK,
        BC=_SUBCHUNK,
    )
    _launch(stages, _ckfg_inter, (nt, 16, b * h), **common, NC=4)
    _launch(
        stages,
        _ckfg_intra,
        (nt, 4, b * h),
        **common,
        BK=key_tile,
    )
    _launch(
        stages,
        _ckfg_inverse,
        (nt, b * h),
        A=akk,
        Ai=inverse,
        **packing,
        T=t,
        H=h,
        BT=_CHUNK,
        USE_TMA=False,
        DOT_PRECISION="ieee",
    )
    w, u, kg = (torch.empty_like(k), torch.empty_like(v), torch.empty_like(k))
    _launch(
        stages,
        _ckfg_recompute,
        (nt, b * h),
        q=None,
        k=k,
        qg=None,
        kg=kg,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=inverse,
        gk=gate,
        **packing,
        T=t,
        H=h,
        K=dk,
        V=dv,
        BT=_CHUNK,
        BK=64,
        BV=64,
        DOT_PRECISION="ieee",
    )
    history = torch.empty((b, nt, h, dv, dk), dtype=k.dtype, device=q.device)
    v_new = torch.empty_like(u)
    state_args = dict(
        k=kg,
        v=u,
        w=w,
        v_new=v_new,
        gk=gate,
        h=history,
        cu_seqlens=packing["cu_seqlens"],
        chunk_offsets=packing["chunk_indices"] if offsets is None else offsets,
        VARLEN=cu is not None,
        T=t,
        H=h,
        K=dk,
        V=dv,
        BT=_CHUNK,
    )
    state_grid = lambda meta: (triton.cdiv(dv, meta["BV"]), n * h)
    total_chunks = triton.cdiv(t, _CHUNK)
    # Reuse static unrolls across adjacent chunk counts. The kernel masks the tail.
    state_chunks = min(8, max(2, triton.next_power_of_2(total_chunks)))
    # A single group owns the complete sequence. Its FP32 carry can be
    # written directly to final without allocating ping-pong buffers.
    single_group = total_chunks <= state_chunks
    if single_group and final is not None:
        buffers = (final,)
    else:
        buffers = tuple(
            torch.empty((n, h, dv, dk), dtype=torch.float32, device=q.device)
            for _ in range(1 if single_group else 2)
        )
    for chunk in range(0, total_chunks, state_chunks):
        group = chunk // state_chunks
        current = buffers[group % 2]
        previous = state if group == 0 else buffers[(group - 1) % 2]
        _launch(
            stages,
            _ckfg_state_ascend,
            state_grid,
            **state_args,
            # These pointers are only dereferenced under their respective flags.
            h0=current if previous is None else previous,
            ht=current if final is None else final,
            S=current,
            INITIAL=previous is not None,
            FINAL=not single_group and final is not None,
            chunk=chunk,
            CHUNKS=state_chunks,
            BK=key_tile,
        )
    _launch(
        stages,
        _ckfg_output,
        lambda meta: (triton.cdiv(dv, meta["BV"]), nt, b * h),
        q=q,
        v=v_new,
        g=gate,
        h=history,
        o=v,
        A=aqk,
        **packing,
        scale=scale,
        T=t,
        H=h,
        K=dk,
        V=dv,
        BT=_CHUNK,
    )
    return (v, final)
