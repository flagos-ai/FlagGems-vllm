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

"""Low-latency GEMM for small token counts, aligned with vLLM's Kimi-K3 dispatch.

``try_low_latency_gemm(x, weight, residual)`` follows
``vllm.models.kimi_k3.nvidia.low_latency_gemm.try_low_latency_gemm`` (vLLM
0.32.0). It computes ``x @ weight.T (+ residual)`` for the decode projections of
Kimi-K3. It returns ``None`` whenever the call is not applicable. That is the
signal vLLM defines for this function: the caller then takes its regular
linear path. No path falls back to torch.

vLLM selects between two NVIDIA-only kernels with per-GPU measured tables: a
CUDA-core kernel for the smallest token counts and a tensor-core kernel beyond.
``try_low_latency_gemm_kernel`` carries the same two ways of computing, and the
autotuner measures both per ``(N, K, M)``:

* ``SLIM = 1``: a program reads ``BLOCK_N`` rows of the weight with 16-byte
  vector loads straight into registers and accumulates the FP32 products on
  the CUDA cores. With few tokens the matrix instructions have no work to
  offer, and many small programs stream the weight faster than a grid of
  ``N / 16`` tiles.
* ``SLIM = 0``: a program computes the ``M`` rows of ``BLOCK_N`` output columns,
  walks K in ``BLOCK_K`` steps and accumulates the ``tl.dot`` products in FP32.
  ``M`` is padded to 16 rows, the smallest shape the matrix instructions take,
  which costs nothing extra in memory traffic because the weight is what has
  to be streamed.

The autotuner picks ``SLIM``, ``BLOCK_N``, ``BLOCK_K`` and the launch
parameters per ``(N, K)`` and per token count rounded up to a power of two.
Every config carries ``STAGES``, the depth of the slim loop's software
pipeline. The configs of the other path repeat their ``num_stages`` in it and
do not read it: the tuner stores its results per operator in one table, so
all configs of an operator have to name the same parameters.

Scope, the same as vLLM's:
  * BF16 ``x`` of shape ``[M, K]`` and BF16 ``weight`` of shape ``[N, K]``,
    both 2D and strided, on the same accelerator device, with matching ``K``.
  * ``weight`` packed row-major. ``x`` has unit stride in K; with ``M > 1`` it
    is packed row-major as well, and its row stride is a multiple of 8.
  * ``1 <= M <= 16``.
  * ``(N, K)`` is one of the projections vLLM measures.
  * ``VLLM_BATCH_INVARIANT=1`` disables the operator.
  * A residual, when given, is a contiguous BF16 ``[M, N]`` on the same device.
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

# (N, K) of every projection that appears in any of the three measured tables of
# vLLM 0.32.0 (KIMI_K3_PROJECTIONS, _SM100 and _SM90; the latter two are subsets
# of the first). vLLM returns None for any other shape, and so does this module.
_PROJECTION_SHAPES = frozenset(
    (
        (1536, 128),
        (3072, 128),
        (1536, 7168),
        (3072, 7168),
        (2112, 7168),
        (2304, 1536),
        (4608, 1536),
        (3584, 7168),
        (6288, 7168),
        (12448, 7168),
        (7168, 768),
        (7168, 1536),
        (7168, 3072),
        (7168, 3584),
        (7168, 4224),
        (7168, 8448),
        (8448, 7168),
        (16896, 7168),
        (7168, 14336),
        (20480, 7168),
        (40960, 7168),
        (3216, 7168),
        (768, 7168),
        (1152, 1536),
        (768, 128),
        (7168, 384),
        (4224, 7168),
        (10240, 7168),
    )
)
_MAX_TOKENS = 16
_ROW_STRIDE_MULTIPLE = 8
# Rows of x the tiled kernel works on: M padded to the smallest
# matrix-instruction shape. Padded rows are masked out on load and store. A
# tl.constexpr, so the kernel can read it.
_TILE_ROWS = tl.constexpr(16)
# Shared memory a program may use for the x and weight tiles of all pipeline
# stages together, in bytes. Hopper and Blackwell offer up to 227 KB.
_MAX_TILE_BYTES = 200 * 1024
# Largest product tile of the slim path, in elements: the padded M, times
# BLOCK_N, times BLOCK_K. The tile lives in registers, one value per thread
# and element.
_MAX_SLIM_TILE_ELEMS = 16384
_BATCH_INVARIANT = bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0")))


def _prune_configs(configs, named_args, **kwargs):
    """Keep the configs whose tiles divide N and K and fit their storage.

    Both paths load whole tiles. The masks keep a non-dividing config correct,
    but its tiles would be partly empty for no gain. The slim path then has to
    keep its product tile in registers, the other one its pipeline stages in
    shared memory.
    """
    kept = []
    for config in configs:
        block_n = config.kwargs["BLOCK_N"]
        block_k = config.kwargs["BLOCK_K"]
        if named_args["N"] % block_n or named_args["K"] % block_k:
            continue
        if config.kwargs["SLIM"]:
            rows = 1 << (named_args["M"] - 1).bit_length()
            if rows * block_n * block_k > _MAX_SLIM_TILE_ELEMS:
                continue
        elif (
            _TILE_ROWS.value + block_n
        ) * block_k * 2 * config.num_stages > _MAX_TILE_BYTES:
            continue
        kept.append(config)
    return kept


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("try_low_latency_gemm"),
    key=["N", "K", "M"],
    strategy=["default", "default", "log"],
    prune_configs_by={"early_config_prune": _prune_configs},
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def try_low_latency_gemm_kernel(
    x_ptr,
    w_ptr,
    r_ptr,
    o_ptr,
    N,
    K,
    M,
    SLIM: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr,
    EVICT_WEIGHT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    # M is the exact token count. The weight rows this program owns: BLOCK_N
    # consecutive rows of the packed [N, K] weight. The row stride of x is K:
    # with more than one token x is packed row-major, with one token only row
    # 0 is read.
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    if SLIM:
        # NUM_ROWS is M rounded up to a power of two. Rows at or beyond M are
        # masked out on load and store.
        rows = tl.arange(0, NUM_ROWS)
        row_mask = rows[:, None] < M
        acc = tl.zeros((NUM_ROWS, BLOCK_N), dtype=tl.float32)
        # The loop has no tl.dot to pipeline it, so the depth is given here.
        for k0 in tl.range(0, K, BLOCK_K, num_stages=STAGES):
            offs = k0 + offs_k
            x = tl.load(
                x_ptr + rows[:, None] * K + offs[None, :],
                mask=row_mask,
                other=0.0,
            )
            w_tile = w_ptr + offs_n[:, None] * K + offs[None, :]
            if EVICT_WEIGHT:
                # The weight is streamed once per call and should not push the
                # x rows or the next K step out of the caches.
                w = tl.load(w_tile, eviction_policy="evict_first")
            else:
                w = tl.load(w_tile)
            acc += tl.sum(
                x[:, None, :].to(tl.float32) * w[None, :, :].to(tl.float32), axis=2
            )
        out_mask = row_mask
    else:
        # M is padded to the smallest matrix-instruction shape.
        rows = tl.arange(0, _TILE_ROWS)
        row_mask = rows[:, None] < M
        tile_mask = (offs_n < N)[:, None] & (offs_k < K)[None, :]
        x_tile = x_ptr + rows[:, None] * K + offs_k[None, :]
        w_tile = w_ptr + offs_n[:, None] * K + offs_k[None, :]
        acc = tl.zeros((_TILE_ROWS, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            x = tl.load(x_tile, mask=row_mask & (offs_k < K)[None, :], other=0.0)
            w = tl.load(w_tile, mask=tile_mask, other=0.0)
            # The weight tile is loaded row-major, which keeps the global
            # loads coalesced, and transposed on its way into the matrix
            # instructions.
            acc = tl.dot(x, tl.trans(w), acc)
            x_tile += BLOCK_K
            w_tile += BLOCK_K
        out_mask = row_mask & (offs_n < N)[None, :]
    out_tile = rows[:, None] * N + offs_n[None, :]
    if HAS_RESIDUAL:
        acc += tl.load(r_ptr + out_tile, mask=out_mask, other=0.0).to(tl.float32)
    tl.store(o_ptr + out_tile, acc.to(o_ptr.dtype.element_ty), mask=out_mask)


def _is_packed_row_major(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and tensor.stride() == (tensor.shape[1], 1)


def _runtime_ok(x: torch.Tensor, weight: torch.Tensor, residual) -> bool:
    """Whether x and weight are something the low-latency kernel can take."""
    accelerator = runtime.device.name
    return (
        x.layout == torch.strided
        and weight.layout == torch.strided
        and (residual is None or residual.layout == torch.strided)
        and x.dim() == 2
        and x.stride(1) == 1
        and (x.shape[0] == 1 or x.stride(0) % _ROW_STRIDE_MULTIPLE == 0)
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.device.type == accelerator
        and weight.device.type == accelerator
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
    )


def _residual_ok(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> bool:
    return (
        _is_packed_row_major(x)
        and residual.dim() == 2
        and residual.dtype == torch.bfloat16
        and residual.device.type == runtime.device.name
        and residual.device == x.device
        and residual.is_contiguous()
        and residual.shape == (x.shape[0], weight.shape[0])
    )


def try_low_latency_gemm(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor | None = None
) -> torch.Tensor | None:
    """Run the low-latency GEMM, or return None when it does not apply.

    Computes ``x @ weight.T (+ residual)`` for BF16 ``x`` of shape ``[M, K]``
    and ``weight`` of shape ``[N, K]``, with ``1 <= M <= 16`` and ``(N, K)``
    among the Kimi-K3 projections. The result is a new BF16 ``[M, N]`` tensor;
    the inputs are only read.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be tensors")
    if residual is not None and not isinstance(residual, torch.Tensor):
        raise TypeError("residual must be a tensor or None")
    if _BATCH_INVARIANT or not _runtime_ok(x, weight, residual):
        return None
    num_tokens = x.shape[0]
    n, k = weight.shape
    if not 1 <= num_tokens <= _MAX_TOKENS or (n, k) not in _PROJECTION_SHAPES:
        return None
    if num_tokens != 1 and not _is_packed_row_major(x):
        return None
    if residual is not None and not _residual_ok(x, weight, residual):
        return None

    logger.debug("GEMS TRY_LOW_LATENCY_GEMM")
    output = torch.empty((num_tokens, n), dtype=x.dtype, device=x.device)
    # M rounded up to a power of two, the row count the slim path works on.
    num_rows = 1 << (num_tokens - 1).bit_length()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)
    with runtime.torch_device_fn.device(x.device):
        try_low_latency_gemm_kernel[grid](
            x,
            weight,
            output if residual is None else residual,
            output,
            n,
            k,
            num_tokens,
            NUM_ROWS=num_rows,
            EVICT_WEIGHT=runtime.device.vendor_name == "nvidia",
            HAS_RESIDUAL=residual is not None,
        )
    return output
