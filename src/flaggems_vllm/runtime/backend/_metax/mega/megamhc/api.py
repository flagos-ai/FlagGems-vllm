"""Public megaMHC operator for the MetaX backend."""

import os
from typing import NamedTuple, Optional

import torch

from .kernels import (
    HIDDEN,
    PADDED_PROJ,
    PROJ,
    STREAMS,
    _mhc_coop,
    _mhc_dot,
    _mhc_split,
    _pack_mhc_weights,
)

# Launch overrides are useful for reproducing the bounded tuning probes.
_BLOCK_M_ENV = int(os.environ.get("MEGAMHC_BLOCK_M", "0"))
_SPLIT_ENV = int(os.environ.get("MEGAMHC_SPLIT", "0"))
_BLOCK_K_ENV = int(os.environ.get("MEGAMHC_BLOCK_K", "0"))
_STAGES = int(os.environ.get("MEGAMHC_STAGES", "1"))
_NUM_WARPS = int(os.environ.get("MEGAMHC_WARPS", "4"))
_TAIL_K = int(os.environ.get("MEGAMHC_TAIL_K", "0"))

_WORKSPACE_CACHE = {}


COOP_ENV = os.environ.get("MEGAMHC_COOP", "1") != "0"


def _plan(tokens):
    """Pick (block_m, splits, block_k, num_warps) for this token count.

    On C550 small and medium batches use a one-wave cooperative tail.
    Larger batches use a non-spinning last-arrival reduction.
    """
    if _BLOCK_M_ENV:
        bm = _BLOCK_M_ENV
        s = _SPLIT_ENV or 1
        bk = _BLOCK_K_ENV or min(128, HIDDEN // s)
        return bm, s, bk, _NUM_WARPS
    # Keep the cooperative grid within one C550 wave (104 CTAs). The host
    # checks the actual device capacity before selecting a spinning kernel.
    if tokens <= 2:
        return 16, 64, 64, 2
    if tokens <= 48:
        return 16, 32, 128, 4
    if tokens <= 96:
        return 16, 16, 64, 4
    if tokens <= 128:
        return 32, 16, 64, 4
    if tokens <= 208:
        return 16, 8, 128, 4
    if tokens <= 416:
        # Wider blocks keep 13 row blocks x 8 splits resident at T=416.
        return 32, 8, 128, 4
    if tokens <= 1028:
        return 16, 16, 64, 4
    return 32, 8, 64, 4


def _workspace(device, n_rb, block_m, splits, cooperative):
    """Reuse temporary buffers on one stream; public outputs remain independent.

    Keep strong references for captured graphs. The stream and the complete
    launch layout are part of the key so counters never change split modulus.
    """
    stream = torch.cuda.current_stream(device).cuda_stream
    key = (device.index, stream, n_rb, block_m, splits, cooperative)
    workspace = _WORKSPACE_CACHE.get(key)
    if workspace is None:
        padded = n_rb * block_m

        def empty(shape, dtype=torch.float32):
            return torch.empty(shape, device=device, dtype=dtype)

        mix = empty((padded, PADDED_PROJ))
        part_acc = part_sq = pre = rstd = ready = flag = None
        if splits > 1:
            slots = n_rb * splits
            part_acc = empty((slots, block_m, PADDED_PROJ))
            part_sq = empty((slots, block_m))
            ready = torch.zeros(n_rb, device=device, dtype=torch.int64)
            if cooperative:
                pre = empty((padded, 4))
                rstd = empty((padded,))
                flag = torch.zeros(n_rb, device=device, dtype=torch.int64)
        workspace = (mix, part_acc, part_sq, pre, rstd, ready, flag)
        _WORKSPACE_CACHE[key] = workspace
    return workspace


class PreparedMegaMHC(NamedTuple):
    fn: torch.Tensor
    packed: torch.Tensor
    max_decode_tokens: Optional[int] = None


def mega_mhc_prepare(fn, max_decode_tokens=None, *, out=None):
    """Pack ``fn`` [24, 16384] fp32 into the bf16 [16384, 32] MMA operand once.

    ``max_decode_tokens`` is the cross-vendor decode/prefill hint (the Hopper and
    Hygon kernels pre-tile their operands for a decode bucket); the MetaX packed
    layout is a plain bf16 transpose, so it is only recorded here.
    """
    k = STREAMS * HIDDEN
    if (
        not isinstance(fn, torch.Tensor)
        or fn.shape != (PROJ, k)
        or fn.device.type != "cuda"
        or fn.dtype != torch.float32
        or not fn.is_contiguous()
        or fn.requires_grad
    ):
        raise NotImplementedError("MegaMHC requires contiguous FP32 fn [24, 4 * 4096]")
    if out is not None and (not isinstance(out, PreparedMegaMHC) or out.fn is not fn):
        raise ValueError("Refresh requires the same MegaMHC weights")
    with torch.cuda.device(fn.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare MegaMHC outside CUDA Graph capture")
        if out is None:
            out = PreparedMegaMHC(
                fn,
                torch.empty((k, PADDED_PROJ), device=fn.device, dtype=torch.bfloat16),
                max_decode_tokens,
            )
        _pack_mhc_weights[(k // 256,)](
            fn, out.packed, k, 256, PROJ, PADDED_PROJ, num_warps=8
        )
    return out


def _check(
    x,
    residual,
    post_layer_mix,
    comb_res_mix,
    fn,
    hc_scale,
    hc_base,
    norm_weight,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    num_splits,
    max_splits,
    norm_eps,
):
    if x.ndim != 2 or x.shape[1] != HIDDEN or x.device.type != "cuda":
        raise NotImplementedError("MegaMHC requires HCU x with shape [T, 4096]")
    if (
        rms_eps != 1e-6
        or hc_pre_eps != 1e-6
        or hc_sinkhorn_eps != 1e-6
        or norm_eps != 1e-6
        or hc_post_mult_value != 2.0
        or type(sinkhorn_repeat) is not int
        or sinkhorn_repeat != 20
        or num_splits != 1
        or max_splits != 1
    ):
        raise NotImplementedError(
            "MegaMHC requires the Normal BF16 V4-Flash parameters"
        )
    tokens, hidden = x.shape
    if tokens * 4 * hidden > 2**31:
        raise NotImplementedError("MegaMHC residual offsets exceed int32 addressing")
    bf16, fp32 = torch.bfloat16, torch.float32
    specs = (
        ("x", x, (tokens, hidden), bf16),
        ("residual", residual, (tokens, 4, hidden), bf16),
        ("post_layer_mix", post_layer_mix, (tokens, 4, 1), fp32),
        ("comb_res_mix", comb_res_mix, (tokens, 4, 4), fp32),
        ("fn", fn, (24, 4 * hidden), fp32),
        ("hc_scale", hc_scale, (3,), fp32),
        ("hc_base", hc_base, (24,), fp32),
        ("norm_weight", norm_weight, (hidden,), bf16),
    )
    for name, tensor, shape, dtype in specs:
        if (
            tensor is None
            or tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != x.device
            or not tensor.is_contiguous()
            or tensor.requires_grad
        ):
            raise NotImplementedError(
                f"MegaMHC requires contiguous {name} with {shape}, {dtype}, "
                f"on {x.device} and no gradients"
            )
    return tokens, hidden


def mega_mhc(
    x,
    residual,
    post_layer_mix,
    comb_res_mix,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    num_splits=1,
    max_splits=1,
    norm_weight=None,
    norm_eps=1e-6,
    *,
    prepared=None,
):
    """Fused mHC post + projection + Sinkhorn + pre-aggregation + RMSNorm.

    Returns ``(new_residual, new_post_mix, new_comb_res_mix, y_bf16)``.
    """
    tokens, hidden = _check(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        num_splits,
        max_splits,
        norm_eps,
    )
    if prepared is not None and (
        not isinstance(prepared, PreparedMegaMHC) or prepared.fn is not fn
    ):
        raise ValueError("MegaMHC prepared weights must match fn")

    device = x.device
    if tokens == 0:
        return (
            torch.empty((0, STREAMS, hidden), device=device, dtype=torch.bfloat16),
            torch.empty((0, STREAMS, 1), device=device, dtype=torch.float32),
            torch.empty((0, STREAMS, STREAMS), device=device, dtype=torch.float32),
            torch.empty((0, hidden), device=device, dtype=torch.bfloat16),
        )

    block_m, splits, block_k, num_warps = _plan(tokens)
    # Tail rows: a lone row block of a tiny batch only needs the real rows in the
    # epilogue/Sinkhorn/collapse, even though the projection runs on 16 rows.
    tail_rows = block_m
    if block_m == 16 and tokens <= 16:
        tr = 1
        while tr < tokens:
            tr *= 2
        tail_rows = tr
    # Keep a whole split in registers when it fits. Larger splits stream
    # through the padded output to limit register pressure.
    if _TAIL_K:
        tail_k = _TAIL_K
    elif block_m <= 16:
        tail_k = 512
    elif block_m == 32 and splits == 8 and block_k == 64:
        # The prefill projection leaves room for a wider last-arrival tile.
        tail_k = 256
    else:
        tail_k = 128
    padded = (tokens + block_m - 1) // block_m * block_m
    n_rb = padded // block_m
    # The first last-arrival bucket on C550 leaves only 16 CTAs in the
    # fifth wave. Use 28 row blocks to stabilize latency and share the
    # next bucket's workspace. The public outputs are sliced back to T.
    if block_m == 16 and splits == 16 and n_rb == 27:
        n_rb += 1
        padded += block_m
    updated = torch.empty(
        (padded, STREAMS, hidden), device=device, dtype=torch.bfloat16
    )
    new_post = torch.empty((padded, STREAMS, 1), device=device, dtype=torch.float32)
    new_comb = torch.empty(
        (padded, STREAMS, STREAMS), device=device, dtype=torch.float32
    )
    y = torch.empty((padded, hidden), device=device, dtype=torch.bfloat16)
    coop_capacity = torch.cuda.get_device_properties(device).multi_processor_count
    cooperative = COOP_ENV and splits > 1 and n_rb * splits <= coop_capacity
    mix, part_acc, part_sq, pre_mix, rstd_buf, ready, flag = _workspace(
        device, n_rb, block_m, splits, cooperative
    )

    weight = prepared.packed if prepared is not None else fn
    k = STREAMS * hidden
    with torch.cuda.device(device):
        if splits == 1:
            _mhc_dot[(n_rb,)](
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                weight,
                hc_scale,
                hc_base,
                norm_weight,
                updated,
                new_post,
                new_comb,
                y,
                mix,
                tokens,
                HIDDEN,
                k,
                block_m,
                block_k,
                tail_k,
                prepared is not None,
                _STAGES,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_eps,
                num_warps=num_warps,
                num_stages=_STAGES,
            )
        elif cooperative:
            coop_tail = min(tail_k, HIDDEN // splits)
            _mhc_coop[(n_rb, splits)](
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                weight,
                hc_scale,
                hc_base,
                norm_weight,
                updated,
                new_post,
                new_comb,
                y,
                mix,
                pre_mix,
                rstd_buf,
                part_acc,
                part_sq,
                ready,
                flag,
                tokens,
                HIDDEN,
                k,
                block_m,
                tail_rows,
                block_k,
                HIDDEN // splits,
                splits,
                coop_tail,
                prepared is not None,
                _STAGES,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_eps,
                num_warps=num_warps,
                num_stages=_STAGES,
            )
        else:
            _mhc_split[(n_rb, splits)](
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                weight,
                hc_scale,
                hc_base,
                norm_weight,
                updated,
                new_post,
                new_comb,
                y,
                mix,
                part_acc,
                part_sq,
                ready,
                tokens,
                HIDDEN,
                k,
                block_m,
                block_k,
                HIDDEN // splits,
                splits,
                tail_k,
                prepared is not None,
                _STAGES,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_eps,
                num_warps=num_warps,
                num_stages=_STAGES,
            )
    return updated[:tokens], new_post[:tokens], new_comb[:tokens], y[:tokens]
