# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_inplace(
    output,
    gate,
    row_stride,
    head_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.arange(0, D)
    ptr = output + row * row_stride + head * head_stride + dim
    attention = tl.load(ptr).to(tl.float32)
    logits = tl.load(gate + (row * HEADS + head) * DIM + dim).to(tl.float32)
    tl.store(ptr, attention * tl.sigmoid(logits))


def _check_inputs(q, k, v, indices, table, requests, out):
    if q.ndim != 3 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("Invalid QSA Q/K/V shapes")
    rows, heads, dim = q.shape
    pages, page_size, kv_heads, kv_dim = k.shape
    if (
        not heads
        or min(pages, page_size, kv_heads) == 0
        or heads % kv_heads
        or dim != kv_dim
    ):
        raise ValueError("Invalid grouped-query cache")
    if dim < 16 or dim & (dim - 1):
        raise ValueError("QSA head dimension must be a power of two >= 16")
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        raise ValueError("The MetaX 0.29 QSA interface expects BF16 Q/K/V")
    if indices.ndim != 2 or indices.shape[0] != rows or indices.shape[1] < 2:
        raise ValueError("QSA indices must include one packed count per query")
    if table.ndim != 2 or not all(table.shape) or requests.shape != (rows,):
        raise ValueError("Invalid QSA block table or request mapping")
    if not (indices.dtype == table.dtype == requests.dtype == torch.int32):
        raise ValueError("QSA indices, block table and requests must be int32")
    if not (
        q.device
        == k.device
        == v.device
        == indices.device
        == table.device
        == requests.device
    ):
        raise ValueError("QSA inputs must be on the same device")
    if not (
        q.stride(2)
        == k.stride(3)
        == v.stride(3)
        == indices.stride(1)
        == table.stride(1)
        == requests.stride(0)
        == 1
    ):
        raise ValueError("QSA expects contiguous last dimensions")
    if out is not None:
        if (
            out.shape != q.shape
            or out.dtype != q.dtype
            or out.device != q.device
            or out.stride(2) != 1
        ):
            raise ValueError("Invalid QSA output")
        if rows and any(
            t.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
            for t in (q, k, v, indices, table, requests)
        ):
            raise ValueError("QSA output shares storage with an input")
    if pages * page_size > 2**31:
        raise ValueError("QSA physical token offsets exceed int32")


def apply_output_gate(out, output_gate):
    rows, heads, dim = out.shape
    if rows:
        _gate_inplace[(rows, heads)](
            out, output_gate, *out.stride()[:2], heads, dim, dim, num_warps=2
        )
    return out
