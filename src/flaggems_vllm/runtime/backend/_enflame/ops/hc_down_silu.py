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

"""Qwen4 HC down projection with the production BF16 rounding boundary."""

from __future__ import annotations

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# Triton 3.6 passes constexprs to the compiled CUDA launcher.
_HOPPER_LAUNCH = (
    runtime.device.vendor_name == "nvidia" and triton.__version__.startswith("3.6.")
)


@triton.jit
def _hc_down_silu_epilogue(acc, columns, RANK: tl.constexpr, HC: tl.constexpr):
    # The materialized down projection is BF16 before the FP32 SiLU stage.
    rounded = acc.to(tl.bfloat16).to(tl.float32)
    z = rounded * (1.0 / HC)
    return tl.where(columns < RANK, z * tl.sigmoid(z), rounded)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("hc_down_silu_gemv"),
    key=["SHAPE"],
    strategy=str,
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def _hc_down_silu_gemv(
    X,
    W,
    O,
    SHAPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    K: tl.constexpr = SHAPE[1]
    N: tl.constexpr = SHAPE[2]
    RANK: tl.constexpr = SHAPE[3]
    HC: tl.constexpr = SHAPE[4]
    SX: tl.constexpr = SHAPE[5]
    SW: tl.constexpr = SHAPE[6]
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets = tl.arange(0, BLOCK_K)
    partial = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    # Bound the reduction tile even for long K. All partials stay in FP32;
    # no BF16 conversion occurs until the entire dot product is reduced.
    for start in range(tl.cdiv(K, BLOCK_K)):
        k = start * BLOCK_K + offsets
        x = tl.load(X + row * SX + k, k < K, other=0).to(tl.float32)
        weight = tl.load(
            W + columns[:, None] * SW + k[None, :],
            (columns[:, None] < RANK + HC) & (k[None, :] < K),
            other=0,
        ).to(tl.float32)
        partial += weight * x[None, :]
    acc = tl.sum(partial, 1)
    value = _hc_down_silu_epilogue(acc, columns, RANK, HC)
    tl.store(O + row * N + columns, value, columns < RANK + HC)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("hc_down_silu_gemm"),
    key=["SHAPE"],
    strategy=str,
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def _hc_down_silu_gemm(
    X,
    W,
    O,
    SHAPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    M: tl.constexpr = SHAPE[0]
    K: tl.constexpr = SHAPE[1]
    N: tl.constexpr = SHAPE[2]
    RANK: tl.constexpr = SHAPE[3]
    HC: tl.constexpr = SHAPE[4]
    SX: tl.constexpr = SHAPE[5]
    SW: tl.constexpr = SHAPE[6]
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        k = start * BLOCK_K + offsets
        x = tl.load(
            X + rows[:, None] * SX + k[None, :],
            (rows[:, None] < M) & (k[None, :] < K),
            other=0,
        )
        # GCU masked tile loads drop `other` for transposed layouts; load row-major then transpose.
        weight = tl.load(
            W + columns[:, None] * SW + k[None, :],
            (columns[:, None] < RANK + HC) & (k[None, :] < K),
            other=0,
        )
        acc = tl.dot(x, tl.trans(weight), acc)
    value = _hc_down_silu_epilogue(acc, columns[None, :], RANK, HC)
    tl.store(
        O + rows[:, None] * N + columns[None, :],
        value,
        (rows[:, None] < M) & (columns[None, :] < RANK + HC),
    )


@libentry()
@libtuner(
    # Current MACA vector loads fail on this large-span path. Scalar K tiles
    # retain the same FP32 reduction and BF16 epilogue without that lowering.
    configs=runtime.get_tuned_config(
        "hc_down_silu_wide_gemv"
        if runtime.device.vendor_name == "metax"
        else "hc_down_silu_gemv"
    ),
    key=["SHAPE"],
    strategy=str,
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def _hc_down_silu_wide_gemv(
    X,
    W,
    O,
    SHAPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Large read-only row strides need widening before multiplication, not
    # after an i32 product has already overflowed. Keep the usual path in i32.
    K: tl.constexpr = SHAPE[1]
    N: tl.constexpr = SHAPE[2]
    RANK: tl.constexpr = SHAPE[3]
    HC: tl.constexpr = SHAPE[4]
    SX: tl.constexpr = SHAPE[5]
    SW: tl.constexpr = SHAPE[6]
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(
        tl.int64
    )
    offsets = tl.arange(0, BLOCK_K).to(tl.int64)
    valid_cols = columns < RANK + HC
    # Masked lanes still issue their address on GCU, so keep them in bounds.
    safe_cols = tl.where(valid_cols, columns, 0)
    partial = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        k = start.to(tl.int64) * BLOCK_K + offsets
        valid_k = k < K
        safe_k = tl.where(valid_k, k, 0)
        # Fold offsets into one i64 expression so GCU does not truncate element offsets >= 2^31.
        x = tl.load(X + (row * SX + safe_k), valid_k, other=0).to(tl.float32)
        weight = tl.load(
            W + (safe_cols[:, None] * SW + safe_k[None, :]),
            valid_cols[:, None] & valid_k[None, :],
            other=0,
        ).to(tl.float32)
        partial += weight * x[None, :]
    acc = tl.sum(partial, 1)
    value = _hc_down_silu_epilogue(acc, columns, RANK, HC)
    tl.store(O + (row * N + safe_cols), value, valid_cols)


@lru_cache(maxsize=256)
def _hopper_dense_launcher(device, m, k, n, rank, hc, sx, sw):
    # Limit the specialization to short dense projections. Keep arbitrary
    # strides, wide addresses and larger prefill workloads on their old paths.
    if not (
        sx == sw == k
        and k % 8 == 0
        and m * n < 2**31
        and ((k == 10240 and rank + hc == 324) or (k <= 4096 and rank + hc <= 64))
        and torch.cuda.get_device_capability(device) == (9, 0)
    ):
        return None
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.hc_down_silu import (
        make_dense_launcher,
    )

    return make_dense_launcher(device, m, k, n, rank, hc)


def hc_down_silu(
    x: torch.Tensor, weight: torch.Tensor, rank: int, hc: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 HC activations and injection logits from BF16 inputs.

    ``x[M, K]`` and ``weight[N, K]`` have positive K, rank and hc, with
    ``N >= rank + hc``. The FP32 dot product rounds to BF16 before the
    activation applies FP32 ``silu(value / hc)``. Injection logits retain
    that rounded dot product. Inputs are read only.

    Both outputs are views into one fresh packed ``[M, N]`` allocation;
    padding columns are neither computed nor read. Unit inner stride with
    arbitrary nonnegative row strides is a candidate extension beyond the
    contiguous native workload. Empty M also preserves these packed views.
    """
    logger.debug("GEMS_ENFLAME HC_DOWN_SILU")
    return _hc_down_silu(x, weight, rank, hc, _launch)


def _hc_down_silu(x, weight, rank, hc, launch):
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("hc_down_silu requires tensor inputs")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("hc_down_silu requires a positive integer rank")
    if isinstance(hc, bool) or not isinstance(hc, int) or hc <= 0:
        raise ValueError("hc_down_silu requires a positive integer hc")
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError("hc_down_silu requires rank-2 inputs")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("hc_down_silu supports only bfloat16 inputs")
    device = x.device
    if device != weight.device:
        raise ValueError("hc_down_silu requires same-device inputs")
    if x.layout != torch.strided or weight.layout != torch.strided:
        raise ValueError("hc_down_silu requires strided inputs")
    m, k = x.shape
    n, weight_k = weight.shape
    if k <= 0 or k != weight_k:
        raise ValueError("hc_down_silu requires matching positive input widths")
    if n < rank + hc:
        raise ValueError("hc_down_silu requires weight rows >= rank + hc")
    sx, sw = x.stride(), weight.stride()
    if sx[1] != 1 or sw[1] != 1 or sx[0] < 0 or sw[0] < 0:
        raise ValueError("hc_down_silu requires unit inner and nonnegative row strides")
    if device.type in ("cpu", "meta"):
        raise NotImplementedError("hc_down_silu requires accelerator inputs")
    output = torch.empty((m, n), dtype=x.dtype, device=device)
    if (
        _HOPPER_LAUNCH
        and 0 < m <= 48
        and device.type == "cuda"
        and device.index == torch.cuda.current_device()
        and (x.data_ptr() | weight.data_ptr() | output.data_ptr()) % 16 == 0
    ):
        hopper_launch = _hopper_dense_launcher(
            device.index, m, k, n, rank, hc, sx[0], sw[0]
        )
        if hopper_launch is not None:
            hopper_launch(x, weight, output)
            return (
                output.as_strided((m, rank), (n, 1), 0),
                output.as_strided((m, hc), (n, 1), rank),
            )
    activation, injection_logits = output[:, :rank], output[:, rank : rank + hc]
    if m == 0:
        return activation, injection_logits
    wide = (
        max(
            (m - 1) * sx[0] + k - 1,
            (rank + hc - 1) * sw[0] + k - 1,
            m * n - 1,
        )
        > 2**31 - 1
    )
    dimensions = (m, k, n, rank, hc, sx[0], sw[0])
    with runtime.torch_device_fn.device(x.device.index):
        launch(x, weight, output, dimensions, wide)
    return activation, injection_logits


def _launch(x, weight, output, dimensions, wide):
    m, k, _, rank, hc, _, _ = dimensions
    use_gemv = m <= 4 or k < 2048
    # H20 and Hygon BW favor GEMV through M=16 at the model workload.
    # S5000 favors it throughout the fused model domain and at M=49.
    if k == 10240 and rank + hc == 324:
        if runtime.device.vendor_name in ("nvidia", "hygon"):
            use_gemv = m <= 16
        elif runtime.device.vendor_name == "mthreads":
            use_gemv = m <= 49
    elif (
        runtime.device.vendor_name == "hygon"
        and m <= 16
        and k <= 4096
        and rank + hc <= 32
    ):
        # A narrow projection has too few GEMM tiles to occupy the device.
        use_gemv = True
    shape = (*dimensions, int(use_gemv))
    if wide:
        _hc_down_silu_wide_gemv[
            lambda meta: (m, triton.cdiv(rank + hc, meta["BLOCK_N"]))
        ](x, weight, output, (*dimensions, 2))
    elif use_gemv:
        _hc_down_silu_gemv[lambda meta: (m, triton.cdiv(rank + hc, meta["BLOCK_N"]))](
            x, weight, output, shape
        )
    else:
        _hc_down_silu_gemm[
            lambda meta: (
                triton.cdiv(m, meta["BLOCK_M"]),
                triton.cdiv(rank + hc, meta["BLOCK_N"]),
            )
        ](x, weight, output, shape)
