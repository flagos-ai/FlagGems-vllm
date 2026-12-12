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

import enum
import functools
import operator
from typing import Callable, Iterable, NamedTuple, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils import triton_lang_extension as tle
from flaggems_vllm.utils.codegen_config_utils import get_heuristics_for_num_warps

Shape = Tuple[int]
Stride = Tuple[int]
MultiIndex = Tuple[int]
Perm = Tuple[int]


def bracket_next_power_of_2(N, lower, upper):
    return min(max(triton.next_power_of_2(N), lower), upper)


class MarlinMoEShape(NamedTuple):
    tokens: int
    hidden: int
    intermediate: int
    experts: int
    top_k: int


def marlin_scale_shapes(experts, hidden, intermediate, group_size):
    """Output-major gate/up and down scale banks; -1 means one scale per channel."""
    return (
        (experts, 2 * intermediate, 1 if group_size == -1 else hidden // group_size),
        (experts, hidden, 1 if group_size == -1 else intermediate // group_size),
    )


def tensors_overlap(target: torch.Tensor, tensor: torch.Tensor) -> bool:
    """Return True if contiguous ``target`` overlaps ``tensor`` in device memory."""
    if not target.numel() or not tensor.numel():
        return False
    start = target.data_ptr()
    end = start + target.nbytes
    first = tensor.data_ptr()
    if end <= first:
        return False
    if tensor.is_contiguous():
        return start < first + tensor.nbytes
    item = tensor.element_size()
    if tensor.ndim == 3 and (tensor.shape[-1] <= 1 or tensor.stride(-1) == 1):
        # Strided 3D [experts, columns, groups] scales with contiguous group rows.
        experts, columns, groups = tensor.shape
        expert_step, column_step, _ = (stride * item for stride in tensor.stride())
        width = groups * item
        if (
            start
            >= first + (experts - 1) * expert_step + (columns - 1) * column_step + width
        ):
            return False
        for expert in range(experts):
            row = first + expert * expert_step
            column = (
                max(0, (start - row - width) // column_step + 1) if column_step else 0
            )
            row += column * column_step
            if column < columns and row < end and start < row + width:
                return True
        return False
    span = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return start < first + (span + 1) * item


def plan_marlin_token_batch(
    total_tokens: int,
    workspace_bytes_fn: Callable[[int], int],
    max_workspace_bytes: int,
    *,
    backend_name: str,
) -> int:
    """Return the largest token chunk <= total_tokens fitting within max_workspace_bytes."""
    if workspace_bytes_fn(total_tokens) <= max_workspace_bytes:
        return total_tokens
    low, high = 0, total_tokens - 1
    while low < high:
        mid = (low + high + 1) // 2
        if workspace_bytes_fn(mid) <= max_workspace_bytes:
            low = mid
        else:
            high = mid - 1
    if low < 1:
        raise NotImplementedError(
            f"{backend_name} MoE workspace exceeds its budget for a single token"
        )
    return low


def align_marlin_routes_no_tle(
    topk_ids: torch.Tensor,
    block_m: int,
    num_experts: int,
    *,
    pad_sorted_ids: bool = False,
    zero_fn: Optional[Callable[[torch.Tensor], None]] = None,
):
    """Allocate a zeroed int32 workspace and run moe_align_block_size_no_tle."""
    from flag_gems import zeros

    from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size_no_tle

    total_words = (num_experts + 1) ** 2
    if zero_fn is not None:
        workspace = topk_ids.new_empty((total_words,), dtype=torch.int32)
        zero_fn(workspace)
    else:
        workspace = zeros((total_words,), dtype=torch.int32, device=topk_ids.device)
    cumsum, counts = workspace.split([num_experts + 1, num_experts * (num_experts + 1)])
    alignment = moe_align_block_size_no_tle(
        topk_ids,
        block_m,
        num_experts,
        pad_sorted_ids=pad_sorted_ids,
        workspace=(cumsum, counts),
    )
    return alignment, cumsum


def validate_plain_marlin_moe_options(
    backend_name: str,
    w1: torch.Tensor,
    *,
    global_num_experts: int,
    activation,
    input_dtype,
    is_k_full: bool,
    inplace: bool,
    output,
    act_order_tensors,
    unsupported_options,
) -> None:
    """Validate common wrapper options for plain-layout fused Marlin MoE backends."""
    if isinstance(activation, enum.Enum):
        if (
            activation.name.lower() != "silu"
            and str(activation.value).lower() != "silu"
        ):
            raise NotImplementedError(
                f"{backend_name} fused Marlin MoE supports only SiLU"
            )
    elif activation is not None and str(activation).lower() != "silu":
        raise NotImplementedError(f"{backend_name} fused Marlin MoE supports only SiLU")
    if any(value is not None for value in act_order_tensors):
        raise NotImplementedError(
            f"{backend_name} fused Marlin MoE does not support act_order"
        )
    if input_dtype is not None:
        raise NotImplementedError(
            f"{backend_name} fused Marlin MoE does not support FP8 input"
        )
    if any(value is not None for value in unsupported_options) or not is_k_full:
        raise NotImplementedError(
            f"Unsupported {backend_name} fused Marlin MoE option "
            "(bias/map/scaling/workspace/activation)"
        )
    if global_num_experts != -1 and (w1.ndim != 3 or global_num_experts != w1.shape[0]):
        raise NotImplementedError(
            f"{backend_name} fused Marlin MoE requires local weights"
        )
    if inplace and output is not None:
        raise ValueError("Cannot pass both inplace=True and output")


def validate_plain_marlin_moe_inputs(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output,
    *,
    inplace: bool,
    group_size: int,
    packing: int,
    alignment: int,
    weight_dtypes,
    scale_dtypes,
    backend_name: str,
    allowed_group_sizes=None,
    min_group_size=None,
    allow_strided_scales: bool = False,
    require_contiguous_weights: bool = True,
    require_unit_group_stride: bool = True,
    require_matching_scale_dtypes: bool = False,
    require_4byte_weight_align: bool = False,
    require_cuda_device: bool = False,
    reject_requires_grad: bool = False,
) -> MarlinMoEShape:
    """Validate shapes, dtypes, alignment and memory overlap for plain-layout MoE."""
    if inplace and output is not None:
        raise ValueError("Cannot pass both inplace=True and output")
    device = hidden_states.device
    live_inputs = (w1, w2, w1_scale, w2_scale, topk_weights, topk_ids)
    if (require_cuda_device and device.type != "cuda") or any(
        t.device != device for t in live_inputs
    ):
        raise ValueError(f"All tensors must reside on the same {backend_name} device")
    if hidden_states.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(
            f"{backend_name} fused Marlin MoE requires FP16 or BF16"
        )
    if hidden_states.ndim != 2 or topk_ids.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("Expected rank-2 activations/routing and rank-3 weights")
    if reject_requires_grad and any(
        t.requires_grad for t in (hidden_states, *live_inputs)
    ):
        raise NotImplementedError(f"{backend_name} fused Marlin MoE is inference-only")
    if allowed_group_sizes is not None and group_size not in allowed_group_sizes:
        raise NotImplementedError(f"Unsupported group_size={group_size}")
    if min_group_size is not None and (
        group_size < min_group_size or group_size % min_group_size
    ):
        raise NotImplementedError(f"group_size must be a multiple of {min_group_size}")

    m, k = hidden_states.shape
    e, n2, packed_k = w1.shape
    n = n2 // 2
    if min(k, n, e) <= 0 or n2 % 2:
        raise ValueError("Positive K/N/E and paired gate/up weights required")
    if k % alignment or n % alignment:
        raise ValueError(
            f"hidden_size and intermediate_size must be multiples of {alignment}"
        )
    if packed_k != k // packing or w2.shape != (e, k, n // packing):
        raise ValueError("Quantized weight shapes do not match activations")

    rows, top_k = topk_ids.shape
    if rows != m or not 1 <= top_k <= e or topk_weights.shape != topk_ids.shape:
        raise ValueError("Routing must have shape [M, topk], 1 <= topk <= E")
    float_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (
        topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype not in float_dtypes
    ):
        raise NotImplementedError("Unsupported routing dtype")
    if not all(t.is_contiguous() for t in (hidden_states, topk_weights, topk_ids)):
        raise ValueError("Activations and routing must be contiguous")
    if output is not None and (
        output.shape != hidden_states.shape
        or output.dtype != hidden_states.dtype
        or output.device != device
        or not output.is_contiguous()
        or (reject_requires_grad and output.requires_grad)
    ):
        raise ValueError(
            "output must match hidden_states shape/dtype/device and be contiguous"
        )

    for weight in (w1, w2):
        if weight.dtype not in weight_dtypes:
            raise ValueError(f"weight dtype must be one of {weight_dtypes}")
        if require_contiguous_weights and not weight.is_contiguous():
            raise ValueError("Quantized weights must be contiguous")
        if require_4byte_weight_align and (
            weight.storage_offset() % 4 or weight.data_ptr() % 4
        ):
            raise ValueError("weight tensors must be 4-byte aligned")

    for scale, expected_shape in zip(
        (w1_scale, w2_scale), marlin_scale_shapes(e, k, n, group_size)
    ):
        if scale.shape != expected_shape:
            raise ValueError("Scale shape does not match the selected group size")
        if scale.dtype not in scale_dtypes:
            raise ValueError(f"scale dtype must be one of {scale_dtypes}")
        if allow_strided_scales:
            if scale.layout != torch.strided or (
                require_unit_group_stride
                and expected_shape[-1] > 1
                and scale.stride(-1) != 1
            ):
                raise NotImplementedError(
                    "Expected strided scales with unit group stride"
                )
        elif not scale.is_contiguous():
            raise ValueError("Scale tensors must be contiguous")
    if require_matching_scale_dtypes and w1_scale.dtype != w2_scale.dtype:
        raise ValueError("w1_scale and w2_scale must have the same dtype")

    target = hidden_states if inplace else output
    if target is not None and target.numel():
        if any(tensors_overlap(target, tensor) for tensor in live_inputs):
            raise ValueError(
                "Output must not alias or overlap weights, scales or routing"
            )
    return MarlinMoEShape(m, k, n, e, top_k)


def broadcast(s1: Shape, s2: Shape) -> Shape:
    _s1, _s2 = s1, s2
    r1 = len(s1)
    if r1 == 0:
        return s2
    r2 = len(s2)
    if r2 == 0:
        return s1

    s1, s2 = (s1, s2) if r1 >= r2 else (s2, s1)
    r1, r2 = (r1, r2) if r1 >= r2 else (r2, r1)

    d = r1 - r2
    s = list(s1)

    for i in range(r2):
        if s1[d + i] == 1:
            s[d + i] = s2[i]
        elif s2[i] == 1:
            s[d + i] = s1[d + i]
        elif s2[i] == s1[d + i]:
            s[d + i] = s2[i]
        else:
            raise ValueError(f"Unbroadcastable {_s1} and {_s2}")
    s = tuple(s)  # type: ignore[assignment]
    return s  # type: ignore[return-value]


def broadcastable(s1: Shape, s2: Shape) -> bool:
    r1 = len(s1)
    if r1 == 0:
        return True
    r2 = len(s2)
    if r2 == 0:
        return True

    s1, s2 = (s1, s2) if r1 >= r2 else (s2, s1)
    r1, r2 = (r1, r2) if r1 >= r2 else (r2, r1)

    d = r1 - r2
    for i in range(r2):
        if s1[d + i] == 1 or s2[i] == 1 or s1[d + i] == s2[i]:
            continue
        return False
    return True


def broadcastable_to(s1: Shape, s2: Shape) -> bool:
    r1 = len(s1)
    if r1 == 0:
        return True
    r2 = len(s2)
    if r2 == 0:  # r1 > 0
        return False

    if r1 > r2:
        return False

    d = r2 - r1
    for i in range(r1):
        if s1[i] == 1 or s1[i] == s2[d + i]:
            continue
        return False
    return True


def broadcast_shapes(  # type: ignore[return-value]
    shapes: Iterable[Shape],
) -> Shape:
    if len(shapes) == 0:  # type: ignore[arg-type]
        return ()  # type: ignore[return-value]
    shape = shapes[0]  # type: ignore[index]
    for s in shapes[1:]:  # type: ignore[index]
        shape = broadcast(shape, s)
    return shape


def broadcasted_stride(shape: Shape, stride: Stride, new_shape: Shape) -> Stride:
    assert broadcastable_to(shape, new_shape)
    r1 = len(shape)
    r2 = len(new_shape)
    d = r2 - r1
    new_stride = [0 for _ in range(r2)]
    for i in range(r1):
        new_stride[d + i] = 0 if (shape[i] == 1 and new_shape[d + i] > 1) else stride[i]
    return tuple(new_stride)  # type: ignore[return-value]


def volume(shape: Shape) -> int:
    return functools.reduce(operator.mul, shape, 1)


def is_valid_perm(perm: Perm) -> bool:
    r = len(perm)
    sorted_axes = sorted(perm)
    for i in range(r):
        if sorted_axes[i] != i:
            return False
    return True


def unravel_index(linear_offset: int, shape: Shape) -> MultiIndex:
    multi_index = []
    r = len(shape)
    for i in range(r):
        s = shape[r - 1 - i]
        i = linear_offset % s
        linear_offset = linear_offset // s
        multi_index.append(i)
    return tuple(reversed(multi_index))  # type: ignore[return-value]


def c_contiguous_stride(shape: Shape) -> Stride:
    strides = []
    s = 1
    for size in reversed(shape):
        strides.append(s)
        s *= max(size, 1)  # treat size 0 as size 1
    return tuple(reversed(strides))  # type: ignore[return-value]


def f_contiguous_stride(shape: Shape) -> Stride:
    strides = []
    s = 1
    for size in shape:
        strides.append(s)
        s *= max(size, 1)  # treat size 0 as size 1
    return tuple(strides)  # type: ignore[return-value]


def ordered_stride(shape: Shape, order: Perm) -> Stride:
    strides = [0] * len(shape)
    s = 1
    for i in order:
        strides[i] = s
        s *= max(shape[i], 1)  # treat size 0 as size 1
    return tuple(strides)  # type: ignore[return-value]


def stride_order(strides):
    # we also handle negative strides
    return sorted(range(len(strides)), key=lambda i: abs(strides[i]))


def all_the_same_shape(tensors: Sequence[torch.Tensor]) -> bool:
    if len(tensors) == 0:
        return True
    shape = tensors[0].shape
    return all(item.shape == shape for item in tensors[1:])


def all_the_same_stride(tensors: Sequence[torch.Tensor]) -> bool:
    if len(tensors) == 0:
        return True
    stride = tensors[0].stride()
    return all(item.stride() == stride for item in tensors[1:])


def all_c_contiguous(tensors: Sequence[torch.Tensor]) -> bool:
    if len(tensors) == 0:
        return True
    return all(tensor.is_contiguous() for tensor in tensors)


def heuristics_for_tile_size(max_tile_size, *sizes):
    ndim = len(sizes)
    tile_sizes = [0 for _ in range(ndim)]
    for i in range(ndim):
        size = sizes[ndim - 1 - i]
        tile_size = min(max_tile_size, triton.next_power_of_2(size))
        tile_sizes[ndim - 1 - i] = tile_size
        max_tile_size = max(1, max_tile_size // tile_size)
    return tuple(tile_sizes)


# This should be part of CodeGenConfig
def heuristics_for_num_warps(tile_size):
    return get_heuristics_for_num_warps(tile_size)


def dim_compress(inp, dims):
    if isinstance(dims, int):
        dims = [dims]
    dim = inp.ndim
    stride = inp.stride()
    batch_dim = [i for i in range(dim) if i not in dims]
    sorted_reduction_dim = sorted(dims, key=lambda x: stride[x], reverse=True)
    order = batch_dim + sorted_reduction_dim
    return inp.permute(order).contiguous()


def size_in_bytes(a):
    return a.numel() * a.element_size()


def can_use_int32_index(a):
    INT32_MAX = torch.iinfo(torch.int32).max
    if a.is_contiguous():
        return size_in_bytes(a) <= INT32_MAX

    max_offset = 0
    for size, stride in zip(a.shape, a.stride()):
        max_offset += size * stride
        if max_offset > INT32_MAX:
            return False
    return True


class MemOverlap(enum.Enum):
    No = 0
    Yes = 1
    TooHard = 2


def has_internal_overlapping(x: torch.Tensor):
    if x.is_contiguous():
        return MemOverlap.No
    if torch.ops.aten.is_non_overlapping_and_dense(x):
        return MemOverlap.No
    for size, stride in zip(x.size(), x.stride()):
        if size > 1 and stride == 0:
            return MemOverlap.Yes
    return MemOverlap.TooHard


def restride_dim(src, dim, shape, step=0, storage_offset=None):
    strides = list(src.stride())
    strides[dim] *= step
    return src.as_strided(shape, strides, storage_offset)


def cfggen():
    block_m = [1, 2, 4]
    block_n = [256, 1024, 2048, 4096]
    configs = [
        triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=4)
        for m in block_m
        for n in block_n
    ]
    return configs


@triton.autotune(configs=cfggen(), key=["M", "N"])
@triton.jit
def add_on_kernel(
    idx,
    add_on,
    cur_shape,
    cur_strides,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_x = tle.program_id(axis=0)
    pid_y = tle.program_id(axis=1)
    rows_offset = pid_x * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    rows_mask = rows_offset < M

    cols_offset = pid_y + tl.arange(0, BLOCK_N)[None, :]
    cols_mask = cols_offset < N
    block_mask = rows_mask and cols_mask

    offsets = rows_offset * N + cols_offset
    cur_idx = tl.load(idx + offsets, mask=block_mask, other=1)
    mod = cur_idx % cur_shape
    res = mod * cur_strides
    tl.store(add_on + offsets, res, mask=block_mask)


def check_tensor_attributes(data_list, is_tensor_list):
    """
    Checks if each element in data_list is a tensor
    and validates whether the corresponding boolean
    value in is_tensor_list is correct.
    Parameters:
    - data_list: A list containing tensor and
      non-tensor objects.
    - is_tensor_list: A list of boolean values
      indicating whether the corresponding element
      in data_list is a tensor.
    Returns:
    - True if all elements' types match their
      corresponding boolean values in
      is_tensor_list.
    - Raise Error otherwise, and prints the index
      and element that do not match.
    """
    # Check if both lists have the same length
    if len(data_list) != len(is_tensor_list):
        raise ValueError(
            "Error: The lists of inputs and" " is_tensor must have the same length."
        )

    for i, (data, is_tensor) in enumerate(zip(data_list, is_tensor_list)):
        actual_is_tensor = isinstance(data, torch.Tensor)

        if actual_is_tensor != is_tensor:
            raise ValueError(
                f"Element at index {i} is incorrect."
                f" Expected {is_tensor},"
                f" but got {actual_is_tensor}."
            )

    return True


_initial_missing = object()


def offset_calculator(inp, idx, strides, dim, isInp):
    """Calculate the flat index (a.k.a offset) for a
    given ravel index in a multi-dimensional array.

    The formula can be seen in:
        - https://numpy.org/doc/stable/reference/
          arrays.ndarray.html
          #internal-memory-layout-of-an-ndarray
        - https://numpy.org/devdocs/user/
          basics.indexing.html
          #single-element-indexing

    Parameters:
        inp (tensor): The input multi-dimensional
            array from which the offset is
            calculated.
        idx (tensor): The linear index for which
            the offset is to be calculated.
        strides (list of int): A list containing
            the stride lengths for each dimension
            of the input array.
        dim (int): The specific dimension for which
            the index offset needs to be calculated.
        isInp (bool): A flag indicating whether the
            tensor 'inp' is the parameter 'self' in
            scatter/gather/index_* operators or not.

            In operators such as scatter/gather and
            index_*, when the input tensor 'inp' is
            the 'self' tensor to be processed, we
            may need to modify its offsets later.
            For instance, in the scatter operator,
            the offset is calculated using the
            formula:

                inp_offset = origin_offset
                - stride[dim] * n_dim
                + stride[dim] * index.

            In this case, we return the fixed part
            of the formula:

                origin_offset - stride[dim] * n_dim

            to facilitate subsequent modifications.
            For other types of input 'inp', we
            return the complete calculation result
            of origin_offsets directly.

    Returns:
        The calculated offset. If isInp is True,
        the fixed offset is returned; otherwise,
        the origin offset is returned.

    Note:
        The function includes a comment suggesting
        the potential optimization of division and
        modulus operations, which may be beneficial
        if this function is called frequently.
        See also:
        - https://ridiculousfish.com/blog/posts/
          labor-of-division-episode-i.html
        - Division by Invariant Integers Using
          Multiplication, Torbjorn Granlund and
          Peter L. Montgomery, 1994.
    """
    ndim = inp.ndim
    shape = list(inp.shape)
    offsets = torch.zeros_like(inp, dtype=torch.int32, device=inp.device)
    idx_dim = torch.zeros_like(inp, dtype=torch.int32, device=inp.device)
    for d in range(0, ndim):
        add_on = torch.zeros_like(inp, dtype=torch.int32, device=inp.device)
        N = idx.size(idx.ndim - 1)
        M = idx.numel() // N

        def grid(meta):
            return (
                triton.cdiv(M, meta["BLOCK_M"]),
                triton.cdiv(N, meta["BLOCK_N"]),
            )

        add_on_kernel[grid](idx, add_on, shape[d], strides[d], M, N)

        offsets = torch.add(offsets, add_on)
        if d == dim:
            idx_dim = add_on
        idx = idx // shape[d]
    return offsets if not isInp else (offsets - idx_dim)


def offsetCalculator(inp, idx, strides, dim, isInp):
    ndim = inp.ndim
    shape = list(inp.shape)
    offsets = 0
    idx_dim = 0
    for d in range(0, ndim):
        mod = idx % shape[d]
        add_on = mod * strides[d]
        offsets += add_on
        if d == dim:
            idx_dim = add_on
        idx = idx // shape[d]
        # FIXME: Should we write a fast div/mod
        # to boost the '%' and '//'? (Since they may be run many times)
        # See also:
        #   - https://ridiculousfish.com/blog/posts/
        #     labor-of-division-episode-i.html
        #   - Division by Invariant Integers Using Multiplication,
        #     Torbjörn Granlund and Peter L. Montgomery, 1994.
    return (offsets) if not isInp else (offsets - idx_dim)
