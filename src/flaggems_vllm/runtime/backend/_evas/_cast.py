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

import torch
import triton
import triton.language as tl
from flag_gems.ops.to import _to_copy_func
from flag_gems.runtime.backend._evas.utils.entry import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer
from triton.backends.evas.launcher import die_affinity

from flaggems_vllm.runtime import torch_device_fn

_FLOAT_CAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@libentry()
@triton.jit(do_not_specialize=["size"])
def _cast_float_contiguous_kernel(source, dest, size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    step = num_programs * BLOCK
    start = pid * BLOCK
    offs = tl.arange(0, BLOCK)
    for base in range(start, size, step):
        idx = base + offs
        valid = idx < size
        val = tl.load(source + idx, mask=valid, other=0)
        tl.store(dest + idx, val.to(dest.dtype.element_ty), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["size"])
def _cast_int64_storage(
    source,
    dest,
    size,
    NARROW: tl.constexpr,
    MATCH: tl.constexpr,
    MATCH_LOW: tl.constexpr,
    MATCH_HIGH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < size
    if NARROW:
        low = tl.load(source + 2 * offset, valid, other=0)
        if MATCH:
            high = tl.load(source + 2 * offset + 1, valid, other=0)
            low = tl.where((low == MATCH_LOW) & (high == MATCH_HIGH), -1, low)
        tl.store(dest + offset, low, valid)
    else:
        low = tl.load(source + offset, valid, other=0).to(tl.int32)
        tl.store(dest + 2 * offset, low, valid)
        tl.store(dest + 2 * offset + 1, low >> 31, valid)


def _cast_local(source, dest, ignore_index):
    if source.numel() == 0:
        return
    if torch.int64 not in (source.dtype, dest.dtype):
        if (
            source.dtype in _FLOAT_CAST_DTYPES
            and dest.dtype in _FLOAT_CAST_DTYPES
            and source.is_contiguous()
            and dest.is_contiguous()
        ):
            size = source.numel()
            block = 1024
            grid = (min(triton.cdiv(size, block), 1024),)
            _cast_float_contiguous_kernel[grid](
                source, dest, size, BLOCK=block, num_warps=1, num_stages=1
            )
            return
        if source.ndim == 0:
            _to_copy_func(source.reshape(1), out0=dest.reshape(1))
        else:
            _to_copy_func(source, out0=dest)
        return

    source = source.contiguous()
    if source.storage_offset():
        source = source.clone()
    narrow = source.dtype == torch.int64
    wide = source if narrow else dest
    size = source.numel()
    words = StridedBuffer(wide, shape=(2 * size,), strides=(1,), dtype=torch.int32)
    match_ignore = ignore_index is not None and (-(1 << 63) <= ignore_index < (1 << 63))
    if not match_ignore:
        low = high = 0
    else:
        low = (ignore_index + 2**31) % 2**32 - 2**31
        high = ignore_index >> 32
    _cast_int64_storage[(triton.cdiv(size, 512),)](
        words if narrow else source,
        dest if narrow else words,
        size,
        NARROW=narrow,
        MATCH=match_ignore,
        MATCH_LOW=low,
        MATCH_HIGH=high,
        BLOCK=512,
        num_warps=1,
        num_stages=1,
    )


def _allocate_cast_output(source, dtype):
    split_dim = source.split_dim()
    allocation = (
        {"split_dim": split_dim}
        if split_dim >= 0
        else {
            "split_dim": None,
            "die_affinity": source.die_affinity(),
        }
    )
    return torch.ops.lpu.empty_with_format(
        list(source.shape), dtype=dtype, device=source.device, **allocation
    )


def _cast_tensor_impl(source, dtype, *, ignore_index=None):
    if source.device.type != "lpu":
        raise NotImplementedError("EVAS casts require an LPU tensor")
    if torch.int64 in (source.dtype, dtype) and {source.dtype, dtype} != {
        torch.int32,
        torch.int64,
    }:
        raise NotImplementedError("EVAS int64 casts support int32 conversion only")
    if (
        not getattr(_cast_tensor_impl, "_warned_int64_to_i32", False)
        and source.dtype == torch.int64
        and dtype == torch.int32
    ):
        _cast_tensor_impl._warned_int64_to_i32 = True
        import logging

        banner = "=" * 88
        logging.getLogger("flaggems_vllm.runtime.backend._evas._cast").warning(
            "\n".join(
                [
                    banner,
                    "WARNING [EVAS] int64 input detected: casting torch.int64 -> torch.int32",
                    "  - EVAS kernels recommend int32 metadata inputs.",
                    "  - Values must fit in signed int32; out-of-range values will be truncated.",
                    "  - Pass int32 tensors to avoid this extra cast.",
                    banner,
                ]
            )
        )
    if source.ndim == 0:
        affinity = source.die_affinity()
        with torch_device_fn.device(source.device), die_affinity(affinity):
            result = torch.empty((), dtype=dtype, device=source.device)
            _cast_local(source, result, ignore_index)
        return result
    split_dim = source.split_dim()
    if split_dim >= 0 and (not source.is_contiguous() or source.storage_offset() != 0):
        source = source.contiguous()
        split_dim = source.split_dim()
    result = _allocate_cast_output(source, dtype)
    if source.numel() == 0:
        return result
    with torch_device_fn.device(source.device):
        if split_dim >= 0 and source.shape[split_dim] >= 2:
            unzip = torch.ops.lpu.unzip_double_die_tensor
            src_shards = unzip(source)
            dst_shards = unzip(result)
            if any(
                local_src.numel() != local_dst.numel() or not local_src.is_contiguous()
                for local_src, local_dst in zip(src_shards, dst_shards)
            ):
                source = source.clone()
                split_dim = source.split_dim()
                if result.split_dim() != split_dim:
                    result = _allocate_cast_output(source, dtype)
                if split_dim >= 0 and source.shape[split_dim] >= 2:
                    src_shards = unzip(source)
                    dst_shards = unzip(result)
                else:
                    src_shards = None
            if src_shards is not None:
                for die, (local_src, local_dst) in enumerate(
                    zip(src_shards, dst_shards)
                ):
                    if local_src.shape != local_dst.shape:
                        local_src = local_src.reshape(local_dst.shape)
                    with die_affinity(die):
                        _cast_local(local_src, local_dst, ignore_index)
                return result
        with die_affinity(source.die_affinity()):
            _cast_local(source, result, ignore_index)
    return result


class _CastFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, dtype):
        ctx.source_dtype = source.dtype
        return _cast_tensor_impl(source, dtype, ignore_index=None)

    @staticmethod
    def backward(ctx, grad_output):
        return cast_tensor(grad_output, ctx.source_dtype), None


def cast_tensor(source, dtype, *, ignore_index=None):
    """Cast on EVAS, preserving die placement, split dimension, and autograd.

    The int64 cases operate on storage words because EVAS has no int64 vector
    type. Cross-entropy can map one wide ignore index to the int32 sentinel -1.
    """
    if source.dtype == dtype and ignore_index is None:
        return source
    if ignore_index is None and torch.is_grad_enabled() and source.requires_grad:
        return _CastFunction.apply(source, dtype)
    return _cast_tensor_impl(source, dtype, ignore_index=ignore_index)
