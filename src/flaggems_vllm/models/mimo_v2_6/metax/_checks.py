# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def _check(tensors, capture=False):
    device = tensors[0][0].device
    if device.type != "cuda" or device.index != torch.cuda.current_device():
        raise ValueError("Expected the active CUDA-compatible device")
    if not capture and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Eager prefill only")
    ranges = []
    for tensor, dtype, shape, stride in tensors:
        if (
            tensor.dtype != dtype
            or tensor.device != device
            or tuple(tensor.shape) != shape
            or tensor.requires_grad
            or tensor.data_ptr() % 16
        ):
            raise ValueError("Invalid MiMo buffer")
        if stride is None:
            if not tensor.is_contiguous():
                raise ValueError("Expected a contiguous buffer")
        elif tuple(tensor.stride()) != stride:
            raise ValueError("Invalid strides")
        extent = 1 + sum((d - 1) * s for d, s in zip(shape, tensor.stride()))
        start = tensor.data_ptr()
        ranges.append((start, start + extent * tensor.element_size()))
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("Overlapping MiMo buffers")


def _diffkv(name, kernel, grid, kw):
    from ._layout import attach

    q, k, v, out = (
        kw[p + "_ptr"] for p in ("query", "key_cache", "value_cache", "output")
    )
    if (
        not q.is_cuda
        or q.device.index != torch.cuda.current_device()
        or any(
            x.device != q.device or x.dtype != torch.bfloat16 for x in (q, k, v, out)
        )
        or k.shape[1:] != (64, 1, 192)
        or k.stride() != (20480, 320, 320, 1)
        or q.shape[1:] != (8, 192)
        or out.shape != (q.shape[0], 8, 128)
    ):
        raise ValueError("Unsupported packed DiffKV")
    decode = name == "D16"
    if bool(kw["IS_3D"]) != decode or kw["SLIDING_WINDOW"] != (
        128 if name == "SWAS" else 0
    ):
        raise ValueError("Wrong attention path")
    n = kw["num_seqs"]
    if not 1 <= n <= 64 or not 0 < k.shape[0] * 20480 < 2**31:
        raise ValueError("Unsupported lengths")
    if name == "VF":
        if v.shape != (n, 2080, 128, 32) or not v.is_contiguous():
            raise ValueError("Expected packed vt32 layout")
    elif (
        v.shape != (*k.shape[:3], 128)
        or v.stride() != k.stride()
        or v.data_ptr() != k.data_ptr() + 384
    ):
        raise ValueError("Expected interleaved DiffKV")
    if not hasattr(kernel, "_m64_fixed"):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warmup required before graph capture")
        attach(kernel, name, q.device.index)
    if kernel._m64_fixed != (name, q.device.index, True):
        raise RuntimeError("Invalid device or layout binding")
    return kernel[grid](**kw)
