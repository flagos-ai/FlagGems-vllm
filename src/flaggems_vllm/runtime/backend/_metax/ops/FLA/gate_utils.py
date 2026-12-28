# SPDX-License-Identifier: Apache-2.0
"""MetaX-side helpers for the KDA gate entry points.

The generic baseline lives in ``flaggems_vllm/ops/FLA/chunk_kda.py``; this
module holds the MetaX adaptation of it, per the vendor-override rule in
``docs/content/en/contribution/overview.md`` (section 5: hardware-specific
work belongs under ``runtime/backend/_<vendor>/``).

Right now it owns one thing: recovering the per-token log2 gate from the
cumulative gate that ``chunk_kda_fwd_with_cumulative_g`` receives.  That
recovery is a plain elementwise difference, so it runs as a single Triton
pass here instead of a chain of torch tensor ops in the adapter.

Autotune exemption: the kernel exposes ``BLOCK`` and uses ``num_warps=4``, but
both are fixed on purpose -- the pass is one coalesced elementwise difference
(a 1024-element block is 4 KiB of fp32 output per program, i.e. the whole
workload is bandwidth bound), there is no reduction or tiling dimension to
sweep, and the adapter already pays the launch on the hot path of every
cumulative-g call.  ``runtime.get_tuned_config`` / ``@libtuner`` would add a
key computation per launch and a tuning candidate set that cannot change the
result, which workflow.md section 3 allows to be exempt when the exemption is
stated in the delivery summary.
"""

import torch
import triton
import triton.language as tl

__all__ = ["_raw_log2_gate_from_cumsum"]


@triton.jit
def _kda_raw_gate_from_cumsum_kernel(
    G,
    O,
    N,
    FK,
    TSEG,
    BT,
    LO,
    SB,
    ST,
    BLOCK: tl.constexpr,
):
    """Recover per-token log2 gates from a chunk-local cumulative gate.

    ``O[b, t, f] = (G[b, t, f] - G[b, t - 1, f]) * ln2`` where the previous row
    is taken as zero at every ``BT``-token chunk boundary and at the segment
    start, which is the arithmetic the cumulative-gate reference performs in
    fp32 over the bf16 input.
    """
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    f = idx % FK
    row = idx // FK
    b = row // TSEG
    t = row - b * TSEG
    ptr = G + b * SB + (LO + t) * ST + f
    cur = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
    has_prev = mask & (t > 0) & ((t % BT) != 0)
    prev = tl.load(ptr - ST, mask=has_prev, other=0.0).to(tl.float32)
    tl.store(
        O + b * SB + (LO + t) * ST + f,
        (cur - prev) * 0.6931471805599453,
        mask=mask,
    )


def _raw_log2_gate_from_cumsum(
    g_cum: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
) -> torch.Tensor:
    """Per-token natural-log gate from a chunk-local cumulative gate.

    The cumulative entry is handed a bf16 tensor holding sums of up to
    ``chunk_size`` gate steps, so a value late in a chunk can sit at a magnitude
    where bf16 spacing is a full log2 unit (a factor of two on a decay weight).
    The reference consumes the same tensor and recovers the per-token gate with
    fp32 chunk-local differences (see
    ``tests/test_FLA/test_chunk_kda.py::_reference_chunk_kda_cumulative_gate``),
    so this does the same arithmetic in one elementwise Triton pass: a caller
    that only wants the plain forward can reuse the cumulative-gate tuning
    without handing the forward a differently quantised gate.

    ``g_cum`` is ``[B, T, HV, K]``; with ``cu_seqlens`` every segment is chunked
    on its own grid, exactly like the packed-varlen contract.  The cumulative
    tensor is in log2 space (``_cumulative_log2_gate`` sums ``gate * log2(e)``),
    so the recovered per-token gates are converted back to natural logarithms.
    """
    b, t, hv, kdim = g_cum.shape
    fk = hv * kdim
    out = torch.empty((b, t, hv, kdim), dtype=torch.float32, device=g_cum.device)
    if t == 0 or b == 0 or fk == 0:
        return out
    if not g_cum.is_contiguous():
        g_cum = g_cum.contiguous()
    block = 1024
    sb, st = t * fk, fk
    if cu_seqlens is None:
        n = b * t * fk
        _kda_raw_gate_from_cumsum_kernel[(triton.cdiv(n, block),)](
            g_cum,
            out,
            n,
            fk,
            t,
            int(chunk_size),
            0,
            sb,
            st,
            BLOCK=block,
            num_warps=4,
        )
        return out
    bounds = cu_seqlens.detach().cpu().tolist()
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            continue
        n = b * (hi - lo) * fk
        _kda_raw_gate_from_cumsum_kernel[(triton.cdiv(n, block),)](
            g_cum,
            out,
            n,
            fk,
            hi - lo,
            int(chunk_size),
            lo,
            sb,
            st,
            BLOCK=block,
            num_warps=4,
        )
    return out
