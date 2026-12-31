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

"""Fused tanh-approximate GELU and gated multiply for vLLM.

Implements ``torch.ops._C.gelu_tanh_and_mul(out, input)``: the last dimension of
``input`` (``2 * d``) is split into the gate half ``input[..., :d]`` and the up
half ``input[..., d:]``; ``out`` (``..., d``) receives
``gelu_tanh(gate) * up``.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner, tl_extra_shim

logger = logging.getLogger(__name__)
tanh = tl_extra_shim.tanh

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TOKEN_BUCKET_TINY = 4
_TOKEN_BUCKET_SMALL = 128
_TOKEN_BUCKET_LARGE = 2048


def _token_bucket(num_tokens: int) -> int:
    """Share tuned configs between shapes with similar token counts."""
    if num_tokens < _TOKEN_BUCKET_TINY:
        return 0
    if num_tokens < _TOKEN_BUCKET_SMALL:
        return 1
    if num_tokens < _TOKEN_BUCKET_LARGE:
        return 2
    return 3


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("gelu_tanh_and_mul"),
    key=["d", "token_bucket"],
    warmup=5,
    rep=20,
    use_cuda_graph=False,
)
@triton.jit
def _gelu_tanh_and_mul_kernel(
    out_ptr,
    in_ptr,
    d,
    token_bucket,
    BLOCK_SIZE: tl.constexpr,
):
    blocks_per_token = tl.cdiv(d, BLOCK_SIZE)
    pid = tl.program_id(0)
    token = pid // blocks_per_token
    block = pid - token * blocks_per_token
    cols = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < d
    token64 = token.to(tl.int64)
    base = token64 * 2 * d
    x = tl.load(in_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(in_ptr + base + d + cols, mask=mask, other=0.0).to(tl.float32)
    x_cube = x * x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x_cube)
    y = 0.5 * x * (1.0 + tanh(inner)) * up
    tl.store(out_ptr + token64 * d + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(out, input, d, num_tokens):
    token_bucket = _token_bucket(num_tokens)
    grid = lambda meta: (num_tokens * triton.cdiv(d, meta["BLOCK_SIZE"]),)
    with runtime.torch_device_fn.device(out.device):
        _gelu_tanh_and_mul_kernel[grid](
            out,
            input,
            d,
            token_bucket,
        )


def gelu_tanh_and_mul(out: torch.Tensor, input: torch.Tensor) -> None:
    """Compute ``gelu_tanh(input[..., :d]) * input[..., d:]`` into ``out``.

    Args:
        out: output tensor of shape ``(*input.shape[:-1], d)``.
        input: packed tensor of shape ``(..., 2 * d)``.

    Both tensors must be on the same accelerator and share a dtype among
    float16, bfloat16 and float32. ``out`` is written in place and None is
    returned, matching ``torch.ops._C.gelu_tanh_and_mul``.
    """
    logger.debug("GEMS GELU_TANH_AND_MUL")
    if not isinstance(out, torch.Tensor) or not isinstance(input, torch.Tensor):
        raise TypeError("out and input must be torch.Tensor")
    if input.dim() < 1:
        raise ValueError("input must have at least one dimension")
    last = input.shape[-1]
    if last % 2 != 0:
        raise ValueError(f"input last dimension must be even, got {last}")
    d = last // 2
    expected = tuple(input.shape[:-1]) + (d,)
    if tuple(out.shape) != expected:
        raise ValueError(
            f"out shape {tuple(out.shape)} does not match expected {expected}"
        )
    if out.dtype != input.dtype:
        raise TypeError(f"out dtype {out.dtype} must match input dtype {input.dtype}")
    if out.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"unsupported dtype {out.dtype}")
    if out.device != input.device:
        raise ValueError("out and input must be on the same device")
    if out.device.type in ("cpu", "meta"):
        raise NotImplementedError("gelu_tanh_and_mul requires accelerator tensors")
    if out.numel() == 0 or d == 0:
        return None

    if not input.is_contiguous():
        input = input.contiguous()
    num_tokens = input.numel() // (2 * d)

    if out.is_contiguous():
        _launch(out, input, d, num_tokens)
    else:
        tmp = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        _launch(tmp, input, d, num_tokens)
        out.copy_(tmp)
    return None


__all__ = ["gelu_tanh_and_mul"]
