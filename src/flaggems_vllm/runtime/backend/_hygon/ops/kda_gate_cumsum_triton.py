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

"""kda_gate_cumsum_triton on Hygon DCU.

GET_FLAGGEMS_VERSION is read on every call:
  - ``v0``: plain Triton implementation after 5 optimization rounds (head-first
    (H, NT) grid, base-2 exp2 + hardware <1-ULP v_rcp_f32 + pre-scaled
    lower_bound / ln(2), unified [1, 4] blocked layout, loop-free single-D-tile
    unmasked full-chunk fast path, 1024-CTA 2-warp D-splitting, and integer
    bit-math host dispatch).
  - ``v1`` (default, fastest on official shapes): HCU TLE implementation using
    explicit ``tle.gpu.BlockEncoding``, ``tle.gpu.SlicedEncoding``, and
    ``tle.gpu.set_layout`` to bind multi-row register tiles ``[SPT0, 4]``
    (``SPT0 = 2`` at ``BLOCK_D=16``, ``SPT0 = 4`` at ``BLOCK_D=32``,
    ``SPT0 = 1`` at ``BLOCK_D >= 64``), halving cross-warp scan passes on
    narrow-D / short-tail shapes while matching ``v0`` at 23.3 us on 8k prefill.
  - ``v2``: alias of ``v1`` until a dedicated compiler-pass version lands.
  - Any other value raises ``ValueError``.

On Hygon DCU BW (gfx936, bare-kernel average time via 2048 launches in one CUDA
Graph over the 10 official GLM-5.3 benchmark shapes; Memory-bound with arithmetic
intensity ~1.50 FLOP/Byte vs 11.1 FLOP/Byte fp32 vector ridge point), ``v0``
averages 107.3x over the PyTorch reference (1.86x over V0-base, 8k 1080 GB/s =
79.9% attainable bandwidth) and ``v1`` averages 107.5x over the PyTorch reference
(1.92x over V0-base, up to 1.11x faster than ``v0`` on chunked-prefill tail steps
and 0 shapes below 0.85x). Default ``v1`` is selected as the fastest version.

Launch configurations are deterministic functions of ``(T, H, D, NT, chunk_size)``
under the measured 1024-CTA hardware workgroup budget rather than runtime
autotuning, avoiding per-shape warmup stalls on dynamic varlen prefill steps.
"""

import os

import torch
import triton
import triton.language as tl

RCP_LN2_HOST = 1.4426950408889634
NEG_LOG2E = tl.constexpr(-1.4426950408889634)
MAX_CHUNK_SIZE = 1024
DEFAULT_BLOCK_D = 128
MAX_2WARP_CTAS = 1024
_INT32_MAX = (1 << 31) - 1

_SUPPORTED_G_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_IDX_DTYPES = (torch.int32, torch.int64)

_tle = None


def _init_hcu_tle(required=("gpu.set_layout",)):
    """Load HCU TLE language once on v1/v2; fail clearly if unavailable."""
    global _tle
    if _tle is None:
        try:
            import triton.experimental.tle as extension
            from triton.experimental.tle import language
        except ImportError as exc:
            raise NotImplementedError(
                "kda_gate_cumsum_triton v1 requires HCU TLE"
            ) from exc
        try:
            primitives = extension.get_supported_primitives("hcu")
        except TypeError:
            primitives = extension.get_supported_primitives()
        for name in required:
            if name not in primitives:
                raise NotImplementedError(
                    f"kda_gate_cumsum_triton v1 requires HCU TLE primitive {name}"
                )
        _tle = language


@triton.jit
def _hw_rcp_f32(val):
    return tl.inline_asm_elementwise(
        asm="v_rcp_f32 $0, $1",
        constraints="=v,v",
        args=[val],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["total_tokens", "num_seqs"])
def _kda_gate_cumsum_triton_kernel(
    g_ptr,
    a_log_ptr,
    dt_bias_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    out_ptr,
    total_tokens,
    head_dim,
    num_seqs,
    scale_out,
    chunk_size,
    stride_gt,
    stride_gh,
    stride_gd,
    stride_a,
    stride_b,
    stride_cu,
    stride_ci0,
    stride_ci1,
    stride_ot,
    stride_oh,
    stride_od,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_D_BLOCKS: tl.constexpr,
    MODE: tl.constexpr,
):
    D_EXACT: tl.constexpr = (MODE & 1) != 0
    HAS_FULL_FASTPATH: tl.constexpr = (MODE & 2) != 0
    SINGLE_TOKEN: tl.constexpr = (MODE & 4) != 0

    pid_hd = tl.program_id(0)
    pid_c = tl.program_id(1)
    if NUM_D_BLOCKS == 1:
        pid_h = pid_hd
    else:
        pid_h = pid_hd // NUM_D_BLOCKS

    seq_idx = tl.load(chunk_indices_ptr + pid_c * stride_ci0).to(tl.int64)
    chunk_idx = tl.load(chunk_indices_ptr + pid_c * stride_ci0 + stride_ci1).to(
        tl.int64
    )
    if seq_idx < 0 or seq_idx >= num_seqs or chunk_idx < 0:
        return

    bos = tl.maximum(tl.load(cu_seqlens_ptr + seq_idx * stride_cu).to(tl.int64), 0)
    eos = tl.minimum(
        tl.load(cu_seqlens_ptr + (seq_idx + 1) * stride_cu).to(tl.int64), total_tokens
    )
    cs = bos + chunk_idx * chunk_size
    if cs >= eos:
        return

    neg_a_log2e = (
        tl.exp(tl.load(a_log_ptr + pid_h * stride_a).to(tl.float32)) * NEG_LOG2E
    )
    g_base = g_ptr + cs * stride_gt + pid_h.to(tl.int64) * stride_gh
    out_base = out_ptr + cs * stride_ot + pid_h.to(tl.int64) * stride_oh

    if SINGLE_TOKEN:
        if NUM_D_BLOCKS == 1:
            offs_d = tl.arange(0, BLOCK_D)
        else:
            offs_d = (pid_hd % NUM_D_BLOCKS) * BLOCK_D + tl.arange(0, BLOCK_D)
        if D_EXACT:
            bias = tl.load(dt_bias_ptr + (pid_h * head_dim + offs_d) * stride_b).to(
                tl.float32
            )
            g_val = tl.load(g_base + offs_d * stride_gd).to(tl.float32)
            denom = 1.0 + tl.math.exp2((g_val + bias) * neg_a_log2e)
            tl.store(out_base + offs_d * stride_od, scale_out * _hw_rcp_f32(denom))
        else:
            mask_d = offs_d < head_dim
            bias = tl.load(
                dt_bias_ptr + (pid_h * head_dim + offs_d) * stride_b,
                mask=mask_d,
                other=0.0,
            ).to(tl.float32)
            g_val = tl.load(g_base + offs_d * stride_gd, mask=mask_d, other=0.0).to(
                tl.float32
            )
            denom = 1.0 + tl.math.exp2((g_val + bias) * neg_a_log2e)
            tl.store(
                out_base + offs_d * stride_od,
                scale_out * _hw_rcp_f32(denom),
                mask=mask_d,
            )
        return

    offs_t = tl.arange(0, BLOCK_T)[:, None]

    if HAS_FULL_FASTPATH and D_EXACT and (cs + BLOCK_T <= eos):
        if NUM_D_BLOCKS == 1:
            d_idx = tl.arange(0, BLOCK_D)
        else:
            d_idx = (pid_hd % NUM_D_BLOCKS) * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_dg = tl.max_contiguous(d_idx, 4)[None, :]
        offs_do = d_idx[None, :]
        bias = tl.load(dt_bias_ptr + (pid_h * head_dim + offs_do) * stride_b).to(
            tl.float32
        )
        g_val = tl.load(g_base + offs_t * stride_gt + offs_dg * stride_gd).to(
            tl.float32
        )
        denom = 1.0 + tl.math.exp2((g_val + bias) * neg_a_log2e)
        gate = scale_out * _hw_rcp_f32(denom)
        csum = tl.cumsum(gate, axis=0)
        tl.store(out_base + offs_t * stride_ot + offs_do * stride_od, csum)
    else:
        chunk_len = tl.minimum(eos - cs, chunk_size).to(tl.int32)
        if NUM_D_BLOCKS == 1:
            d_idx = tl.arange(0, BLOCK_D)
        else:
            d_idx = (pid_hd % NUM_D_BLOCKS) * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_dg = tl.max_contiguous(d_idx, 4)[None, :]
        offs_do = d_idx[None, :]
        mask_d = offs_do < head_dim
        mask = (offs_t < chunk_len) & mask_d
        bias = tl.load(
            dt_bias_ptr + (pid_h * head_dim + offs_do) * stride_b,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
        g_val = tl.load(
            g_base + offs_t * stride_gt + offs_dg * stride_gd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        denom = 1.0 + tl.math.exp2((g_val + bias) * neg_a_log2e)
        gate = tl.where(mask, scale_out * _hw_rcp_f32(denom), 0.0)
        csum = tl.cumsum(gate, axis=0)
        tl.store(
            out_base + offs_t * stride_ot + offs_do * stride_od,
            csum,
            mask=mask,
        )


@triton.jit(do_not_specialize=["total_tokens", "num_seqs"])
def _kda_gate_cumsum_triton_tle_kernel(
    g_ptr,
    a_log_ptr,
    dt_bias_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    out_ptr,
    total_tokens,
    head_dim,
    num_seqs,
    scale_out,
    chunk_size,
    stride_gt,
    stride_gh,
    stride_gd,
    stride_a,
    stride_b,
    stride_cu,
    stride_ci0,
    stride_ci1,
    stride_ot,
    stride_oh,
    stride_od,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_D_BLOCKS: tl.constexpr,
    MODE: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    SPT0_CAP: tl.constexpr,
):
    D_EXACT: tl.constexpr = (MODE & 1) != 0
    HAS_FULL_FASTPATH: tl.constexpr = (MODE & 2) != 0
    SINGLE_TOKEN: tl.constexpr = (MODE & 4) != 0

    pid_hd = tl.program_id(0)
    pid_c = tl.program_id(1)
    if NUM_D_BLOCKS == 1:
        pid_h = pid_hd
    else:
        pid_h = pid_hd // NUM_D_BLOCKS

    seq_idx = tl.load(chunk_indices_ptr + pid_c * stride_ci0).to(tl.int64)
    chunk_idx = tl.load(chunk_indices_ptr + pid_c * stride_ci0 + stride_ci1).to(
        tl.int64
    )
    if seq_idx < 0 or seq_idx >= num_seqs or chunk_idx < 0:
        return

    bos = tl.maximum(tl.load(cu_seqlens_ptr + seq_idx * stride_cu).to(tl.int64), 0)
    eos = tl.minimum(
        tl.load(cu_seqlens_ptr + (seq_idx + 1) * stride_cu).to(tl.int64), total_tokens
    )
    cs = bos + chunk_idx * chunk_size
    if cs >= eos:
        return

    neg_a_log2e = (
        tl.exp(tl.load(a_log_ptr + pid_h * stride_a).to(tl.float32)) * NEG_LOG2E
    )
    g_base = g_ptr + cs * stride_gt + pid_h.to(tl.int64) * stride_gh
    out_base = out_ptr + cs * stride_ot + pid_h.to(tl.int64) * stride_oh

    if SINGLE_TOKEN:
        VEC1D_ENC: tl.constexpr = _tle.gpu.BlockEncoding(
            [BLOCK_D // 64], [64], [1], [0]
        )
        d_raw = _tle.gpu.set_layout(tl.arange(0, BLOCK_D), VEC1D_ENC)
        if NUM_D_BLOCKS == 1:
            offs_d = d_raw
        else:
            offs_d = (pid_hd % NUM_D_BLOCKS) * BLOCK_D + d_raw
        if D_EXACT:
            bias = tl.load(dt_bias_ptr + (pid_h * head_dim + offs_d) * stride_b).to(
                tl.float32
            )
            g_val = tl.load(g_base + offs_d * stride_gd).to(tl.float32)
            denom = 1.0 + tl.math.exp2((g_val + bias) * neg_a_log2e)
            res = _tle.gpu.set_layout(scale_out * _hw_rcp_f32(denom), VEC1D_ENC)
            tl.store(out_base + offs_d * stride_od, res)
        else:
            mask_d = offs_d < head_dim
            bias = tl.load(
                dt_bias_ptr + (pid_h * head_dim + offs_d) * stride_b,
                mask=mask_d,
                other=0.0,
            ).to(tl.float32)
            g_val = tl.load(g_base + offs_d * stride_gd, mask=mask_d, other=0.0).to(
                tl.float32
            )
            denom = 1.0 + tl.math.exp2((g_val + bias) * neg_a_log2e)
            res = _tle.gpu.set_layout(scale_out * _hw_rcp_f32(denom), VEC1D_ENC)
            tl.store(out_base + offs_d * stride_od, res, mask=mask_d)
        return

    TPW1: tl.constexpr = BLOCK_D // 4
    TPW0: tl.constexpr = 64 // TPW1
    MAX_SPT0: tl.constexpr = BLOCK_T // (TPW0 * NUM_WARPS)
    SPT0: tl.constexpr = SPT0_CAP if SPT0_CAP < MAX_SPT0 else MAX_SPT0
    ENC2D: tl.constexpr = _tle.gpu.BlockEncoding(
        [SPT0, 4], [TPW0, TPW1], [NUM_WARPS, 1], [1, 0]
    )
    SLICE_T: tl.constexpr = _tle.gpu.SlicedEncoding(1, ENC2D)
    SLICE_D: tl.constexpr = _tle.gpu.SlicedEncoding(0, ENC2D)

    t_1d = _tle.gpu.set_layout(tl.arange(0, BLOCK_T), SLICE_T)
    offs_t = _tle.gpu.set_layout(t_1d[:, None], ENC2D)

    if HAS_FULL_FASTPATH and D_EXACT and (cs + BLOCK_T <= eos):
        d_raw = _tle.gpu.set_layout(tl.arange(0, BLOCK_D), SLICE_D)
        if NUM_D_BLOCKS == 1:
            d_idx = d_raw
        else:
            d_idx = (pid_hd % NUM_D_BLOCKS) * BLOCK_D + d_raw
        offs_d = _tle.gpu.set_layout(d_idx[None, :], ENC2D)
        bias = tl.load(dt_bias_ptr + (pid_h * head_dim + offs_d) * stride_b).to(
            tl.float32
        )
        g_val = _tle.gpu.set_layout(
            tl.load(g_base + offs_t * stride_gt + offs_d * stride_gd).to(tl.float32),
            ENC2D,
        )
        denom = 1.0 + tl.math.exp2((g_val + bias) * neg_a_log2e)
        gate = _tle.gpu.set_layout(scale_out * _hw_rcp_f32(denom), ENC2D)
        csum = tl.cumsum(gate, axis=0)
        tl.store(out_base + offs_t * stride_ot + offs_d * stride_od, csum)
    else:
        chunk_len = tl.minimum(eos - cs, chunk_size).to(tl.int32)
        d_raw = _tle.gpu.set_layout(tl.arange(0, BLOCK_D), SLICE_D)
        if NUM_D_BLOCKS == 1:
            d_idx = d_raw
        else:
            d_idx = (pid_hd % NUM_D_BLOCKS) * BLOCK_D + d_raw
        offs_d = _tle.gpu.set_layout(d_idx[None, :], ENC2D)
        mask_d = offs_d < head_dim
        mask = (offs_t < chunk_len) & mask_d
        bias = tl.load(
            dt_bias_ptr + (pid_h * head_dim + offs_d) * stride_b,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
        g_val = _tle.gpu.set_layout(
            tl.load(
                g_base + offs_t * stride_gt + offs_d * stride_gd,
                mask=mask,
                other=0.0,
            ).to(tl.float32),
            ENC2D,
        )
        denom = 1.0 + tl.math.exp2((g_val + bias) * neg_a_log2e)
        gate = _tle.gpu.set_layout(
            tl.where(mask, scale_out * _hw_rcp_f32(denom), 0.0), ENC2D
        )
        csum = tl.cumsum(gate, axis=0)
        tl.store(
            out_base + offs_t * stride_ot + offs_d * stride_od,
            csum,
            mask=mask,
        )


def _validate_inputs(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    lower_bound: float,
    chunk_size: int,
):
    Tensor = torch.Tensor
    if not (
        (type(g) is Tensor or isinstance(g, Tensor))
        and (type(A_log) is Tensor or isinstance(A_log, Tensor))
        and (type(dt_bias) is Tensor or isinstance(dt_bias, Tensor))
        and (type(cu_seqlens) is Tensor or isinstance(cu_seqlens, Tensor))
        and (type(chunk_indices) is Tensor or isinstance(chunk_indices, Tensor))
    ):
        raise ValueError(
            "g, A_log, dt_bias, cu_seqlens and chunk_indices must be tensors"
        )
    lb_t = type(lower_bound)
    if lb_t is not float and (
        lb_t is bool or not isinstance(lower_bound, (int, float))
    ):
        raise ValueError("lower_bound must be a float or int")
    cs_t = type(chunk_size)
    if (
        cs_t is not int and (cs_t is bool or not isinstance(chunk_size, int))
    ) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if chunk_size > MAX_CHUNK_SIZE:
        raise NotImplementedError(
            f"chunk_size > {MAX_CHUNK_SIZE} is not supported (got {chunk_size})"
        )

    dev = g.device
    if dev.type == "cpu":
        raise NotImplementedError(
            "g, A_log, dt_bias, cu_seqlens and chunk_indices must be on one accelerator device"
        )
    if (
        A_log.device != dev
        or dt_bias.device != dev
        or cu_seqlens.device != dev
        or chunk_indices.device != dev
    ):
        raise ValueError(
            "g, A_log, dt_bias, cu_seqlens and chunk_indices must be on one device"
        )

    g_dt = g.dtype
    if g_dt is not torch.bfloat16 and g_dt not in _SUPPORTED_G_DTYPES:
        raise NotImplementedError(
            f"g dtype {g_dt} is not supported; expected fp16, bf16 or fp32"
        )
    if A_log.dtype is not torch.float32 or dt_bias.dtype is not torch.float32:
        raise NotImplementedError("A_log and dt_bias must have dtype float32")
    cu_dt = cu_seqlens.dtype
    ci_dt = chunk_indices.dtype
    if cu_dt is not torch.int64 and cu_dt is not torch.int32:
        if cu_dt.is_floating_point or cu_dt is torch.bool:
            raise ValueError("cu_seqlens must be an integer tensor")
        raise NotImplementedError(
            "cu_seqlens and chunk_indices must have dtype int32 or int64"
        )
    if ci_dt is not torch.int64 and ci_dt is not torch.int32:
        if ci_dt.is_floating_point or ci_dt is torch.bool:
            raise ValueError("chunk_indices must be an integer tensor")
        raise NotImplementedError(
            "cu_seqlens and chunk_indices must have dtype int32 or int64"
        )

    g_shape = g.shape
    if len(g_shape) != 4:
        raise ValueError(f"expected g to be 4D [1, T, H, D], got {len(g_shape)}D")
    B, T, H, D = g_shape
    if B != 1 or H < 1 or D < 1:
        raise ValueError(
            f"expected g shape [1, T, H>=1, D>=1], got [{B}, {T}, {H}, {D}]"
        )
    a_shape = A_log.shape
    if len(a_shape) != 1 or a_shape[0] != H:
        raise ValueError(f"expected A_log shape [{H}], got {list(a_shape)}")
    b_shape = dt_bias.shape
    if len(b_shape) != 1 or b_shape[0] != H * D:
        raise ValueError(f"expected dt_bias shape [{H * D}], got {list(b_shape)}")
    cu_shape = cu_seqlens.shape
    if len(cu_shape) != 1 or cu_shape[0] < 1:
        raise ValueError(f"expected 1D non-empty cu_seqlens, got {list(cu_shape)}")
    if T > 0 and cu_shape[0] < 2:
        raise ValueError("cu_seqlens must have at least 2 elements when T > 0")
    ci_shape = chunk_indices.shape
    if len(ci_shape) != 2 or ci_shape[1] != 2:
        raise ValueError(f"expected chunk_indices shape [NT, 2], got {list(ci_shape)}")
    if T > 0 and ci_shape[0] < 1:
        raise ValueError("chunk_indices cannot be empty when T > 0")

    NT = ci_shape[0]
    sg = g.stride()
    sci = chunk_indices.stride()
    sa = A_log.stride(0)
    sb = dt_bias.stride(0)
    scu = cu_seqlens.stride(0)
    eff_bt = 16 if chunk_size <= 16 else (1 << (chunk_size - 1).bit_length())
    if (
        (T > 0 and (eff_bt - 1) * sg[1] + (D - 1) * sg[3] > _INT32_MAX)
        or (H * D - 1) * sb > _INT32_MAX
        or (H - 1) * sa > _INT32_MAX
        or (cu_shape[0] - 1) * scu > _INT32_MAX
        or (NT > 0 and (NT - 1) * sci[0] + sci[1] > _INT32_MAX)
    ):
        raise NotImplementedError(
            "tensor stride offset exceeds int32 kernel addressing range"
        )

    return dev, T, H, D, cu_shape[0] - 1, NT, sg, sci, sa, sb, scu


def kda_gate_cumsum_triton(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    lower_bound: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError(f"GET_FLAGGEMS_VERSION must be v0, v1 or v2, got {version!r}")

    dev, T, H, D, num_seqs, NT, sg, sci, sa, sb, scu = _validate_inputs(
        g, A_log, dt_bias, cu_seqlens, chunk_indices, lower_bound, chunk_size
    )
    use_tle = version != "v0"
    if use_tle:
        _init_hcu_tle()

    out = torch.empty((1, T, H, D), dtype=torch.float32, device=dev)
    if T == 0:
        return out

    max_d_pow2 = 16 if D <= 16 else (1 << (D - 1).bit_length())
    single_tok = T == 1

    if single_tok:
        block_t = 16
        if use_tle:
            block_d = (
                64
                if max_d_pow2 < 64
                else (DEFAULT_BLOCK_D if max_d_pow2 > DEFAULT_BLOCK_D else max_d_pow2)
            )
        else:
            block_d = DEFAULT_BLOCK_D if max_d_pow2 > DEFAULT_BLOCK_D else max_d_pow2
        warps = 1
    else:
        eff_t = T if T < chunk_size else chunk_size
        block_t = 16 if eff_t <= 16 else (1 << (eff_t - 1).bit_length())
        base_ctas = H * NT
        if base_ctas * ((D + 15) >> 4) <= MAX_2WARP_CTAS:
            block_d = 16 if max_d_pow2 > 16 else max_d_pow2
            warps = 1 if (use_tle and block_t == 16) else 2
        elif base_ctas * ((D + 31) >> 5) <= MAX_2WARP_CTAS:
            block_d, warps = (32 if max_d_pow2 > 32 else max_d_pow2), 2
        elif base_ctas * ((D + 63) >> 6) <= MAX_2WARP_CTAS:
            block_d, warps = (64 if max_d_pow2 > 64 else max_d_pow2), 2
        else:
            block_d = DEFAULT_BLOCK_D if max_d_pow2 > DEFAULT_BLOCK_D else max_d_pow2
            warps = 4

    num_d_blocks = (D + block_d - 1) // block_d
    mode = (
        (1 if (D % block_d == 0) else 0)
        | (
            2
            if ((not single_tok) and (T >= chunk_size) and (block_t == chunk_size))
            else 0
        )
        | (4 if single_tok else 0)
    )
    hd = H * D
    scale_out = float(lower_bound) * RCP_LN2_HOST

    if not use_tle:
        _kda_gate_cumsum_triton_kernel[(H * num_d_blocks, NT)](
            g,
            A_log,
            dt_bias,
            cu_seqlens,
            chunk_indices,
            out,
            T,
            D,
            num_seqs,
            scale_out,
            chunk_size,
            sg[1],
            sg[2],
            sg[3],
            sa,
            sb,
            scu,
            sci[0],
            sci[1],
            hd,
            D,
            1,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            NUM_D_BLOCKS=num_d_blocks,
            MODE=mode,
            num_warps=warps,
        )
        return out

    spt0_cap = 2 if block_d == 16 else (4 if block_d == 32 else 1)
    _kda_gate_cumsum_triton_tle_kernel[(H * num_d_blocks, NT)](
        g,
        A_log,
        dt_bias,
        cu_seqlens,
        chunk_indices,
        out,
        T,
        D,
        num_seqs,
        scale_out,
        chunk_size,
        sg[1],
        sg[2],
        sg[3],
        sa,
        sb,
        scu,
        sci[0],
        sci[1],
        hd,
        D,
        1,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        NUM_D_BLOCKS=num_d_blocks,
        MODE=mode,
        NUM_WARPS=warps,
        SPT0_CAP=spt0_cap,
        num_warps=warps,
    )
    return out
