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

"""Load an offline-built MP31 MegaPreAttention contribution when all peers can use it."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

from flaggems_vllm.runtime import torch_device_fn


class TransportParams(ct.Structure):
    _fields_ = [
        ("hidden", ct.c_void_p),
        ("inbox_ptrs", ct.c_void_p),
        ("signal_ptrs", ct.c_void_p),
        ("signals", ct.c_void_p),
        ("rank", ct.c_int),
        ("local_rows", ct.c_int),
        ("hidden_size", ct.c_int),
        ("comm_ctas", ct.c_int),
    ]


class EpilogueParams(ct.Structure):
    _fields_ = [
        ("positions", ct.c_void_p),
        ("slots", ct.c_void_p),
        ("q_norm", ct.c_void_p),
        ("k_norm", ct.c_void_p),
        ("rope", ct.c_void_p),
        ("cache", ct.c_void_p),
        ("query", ct.c_void_p),
        ("key", ct.c_void_p),
        ("value", ct.c_void_p),
        ("gate", ct.c_void_p),
        ("pos_axis_stride", ct.c_int64),
        ("pos_token_stride", ct.c_int64),
        ("rope_row_stride", ct.c_int64),
        ("slot_stride", ct.c_int64),
        ("cache_block_stride", ct.c_int64),
        ("cache_head_stride", ct.c_int64),
        ("cache_token_stride", ct.c_int64),
        ("cache_dim_stride", ct.c_int64),
        ("tokens", ct.c_int),
        ("q_heads", ct.c_int),
        ("kv_heads", ct.c_int),
        ("cache_block_size", ct.c_int),
        ("section_y", ct.c_int),
        ("section_z", ct.c_int),
        ("eps", ct.c_float),
    ]


def _load_library(device, preset, tp):
    directory = os.environ.get("FLAGGEMS_MUSA_MEGA_NATIVE_DIR")
    if (
        not directory
        or torch_device_fn.get_device_capability(device) != (3, 1)
        or torch_device_fn.get_device_properties(device).multi_processor_count != 60
    ):
        return None
    path = Path(directory) / f"libmp31mega-r10-{preset}.so"
    try:
        lib = ct.CDLL(str(path.resolve()))
        lib.mp31_mega_native_abi.argtypes = []
        lib.mp31_mega_native_abi.restype = ct.c_int
        lib.mp31_mega_world_size.argtypes = []
        lib.mp31_mega_world_size.restype = ct.c_int
        lib.mp31_mega_configure.argtypes = [ct.c_int]
        lib.mp31_mega_configure.restype = ct.c_int
        lib.mp31_mega_weight_pack_ctas.argtypes = []
        lib.mp31_mega_weight_pack_ctas.restype = ct.c_int
        aligned_lib = ct.CDLL(
            str((Path(directory) / f"libmp31mega-fast-{preset}.so").resolve())
        )
        aligned_lib.mp31_mega_world_size.argtypes = []
        aligned_lib.mp31_mega_world_size.restype = ct.c_int
        aligned_lib.mp31_mega_configure.argtypes = [ct.c_int]
        aligned_lib.mp31_mega_configure.restype = ct.c_int
        aligned_lib.mp31_mega_launch_attention.argtypes = [
            ct.POINTER(TransportParams),
            ct.POINTER(EpilogueParams),
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
        ]
        aligned_lib.mp31_mega_launch_attention.restype = ct.c_int
        launch = lib.mp31_mega_launch_attention_packed
        launch.argtypes = [
            ct.POINTER(TransportParams),
            ct.POINTER(EpilogueParams),
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
        ]
        launch.restype = ct.c_int
    except (OSError, AttributeError):
        return None
    if (
        lib.mp31_mega_native_abi() != 1
        or lib.mp31_mega_world_size() != tp
        or aligned_lib.mp31_mega_world_size() != tp
    ):
        return None
    with torch_device_fn.device(device):
        if aligned_lib.mp31_mega_configure(1) or lib.mp31_mega_configure(1):
            return None
    return aligned_lib, lib


@lru_cache(maxsize=None)
def _agree_on_library(group, device, preset):
    if torch_device_fn.is_current_stream_capturing():
        raise RuntimeError("warm up MegaPreAttention before MUSA Graph capture")
    library = _load_library(device, preset, group.size())
    # Negotiate only on the first warmup of this preset. Per-rank alignment
    # never changes the peer protocol or the lifetime of the workspace.
    control_device = "cpu" if dist.get_backend(group) == "gloo" else device
    available = torch.tensor(
        int(library is not None), dtype=torch.int32, device=control_device
    )
    dist.all_reduce(available, op=dist.ReduceOp.MIN, group=group)
    return library if available.item() else None


def get_native_plan(group, device, tokens, hidden, q_heads, kv_heads):
    if tokens not in (4096, 8192, 16384, 32768):
        return None
    tp = group.size()
    programs = 60
    if tp == 2 and (hidden, q_heads, kv_heads) in ((2048, 8, 1), (5120, 12, 2)):
        packets = 8 if tokens == 32768 or (hidden == 5120 and tokens >= 16384) else 4
        preset = f"p{packets}-grouped"
        comm = 2 if hidden == 5120 or packets == 8 else 1
        if hidden == 2048:
            if tokens == 32768:
                preset = "p8-35b-32k-pf64"
            else:
                programs = 59
                if tokens == 16384:
                    preset = "p4-35b-16k-cache"
        elif tokens in (16384, 32768):
            preset = "p8-27b-cache"
    elif tp == 4 and (hidden, q_heads, kv_heads) in ((2048, 4, 1), (5120, 6, 1)):
        preset, comm = "tp4", 8
        if hidden == 2048:
            if tokens == 4096:
                preset, comm = "tp4-35b-4k", 4
            elif tokens == 8192:
                preset, comm = "tp4-35b-8k", 4
            elif tokens in (16384, 32768):
                preset, comm = "tp4-35b-long", 4
    else:
        return None
    measured_presets = {
        (2, 2048, 8, 1, 8192): "p4-35b-short-pf64",
        (2, 2048, 8, 1, 16384): "p4-35b-16k-cache-pf64",
        (4, 2048, 4, 1, 4096): "tp4-35b-4k-pf64",
        (4, 2048, 4, 1, 16384): "tp4-35b-long-pf64",
        (4, 2048, 4, 1, 32768): "tp4-35b-long-pf64",
    }
    preset = measured_presets.get((tp, hidden, q_heads, kv_heads, tokens), preset)
    library = _agree_on_library(group, device, preset)
    return (library, preset, comm, programs) if library is not None else None


def launch_native(
    libraries,
    workspace,
    comm,
    programs,
    group,
    hidden,
    weight,
    positions,
    q_norm,
    k_norm,
    rope,
    cache,
    slots,
    outputs,
    q_heads,
    kv_heads,
    sections,
    eps,
):
    local_rows, hidden_size = hidden.shape
    transport = TransportParams(
        hidden.data_ptr(),
        workspace.inbox_ptrs.data_ptr(),
        workspace.signal_ptrs.data_ptr(),
        workspace.signals.data_ptr(),
        group.rank(),
        local_rows,
        hidden_size,
        comm,
    )
    epilogue = EpilogueParams(
        positions.data_ptr(),
        slots.data_ptr(),
        q_norm.data_ptr(),
        k_norm.data_ptr(),
        rope.data_ptr(),
        cache.data_ptr(),
        *(output.data_ptr() for output in outputs),
        *positions.stride(),
        rope.stride(0),
        slots.stride(0),
        *cache.stride(),
        local_rows * group.size(),
        q_heads,
        kv_heads,
        cache.shape[2],
        sections[1],
        sections[2],
        eps,
    )
    weight_ptr = weight.data_ptr()
    packed_weight_ptr = None
    if weight_ptr % 16:
        if workspace.packed_weight is None:
            workspace.packed_weight = torch.empty_like(weight)
        packed_weight_ptr = workspace.packed_weight.data_ptr()
    aligned_lib, pack_lib = libraries
    args = (
        ct.byref(transport),
        ct.byref(epilogue),
        workspace.inbox.data_ptr(),
        weight_ptr,
        workspace.ticket.data_ptr(),
        2 * (q_heads + kv_heads),
        programs,
    )
    stream = torch_device_fn.current_stream(hidden.device).musa_stream
    if transport.hidden % 16 or weight_ptr % 16:
        status = pack_lib.mp31_mega_launch_attention_packed(
            *args, packed_weight_ptr, workspace.weight_ready.data_ptr(), stream
        )
    else:
        status = aligned_lib.mp31_mega_launch_attention(*args, stream)
    if status:
        raise RuntimeError(
            f"native MP31 MegaPreAttention launch failed with MUSA error {status}"
        )
    return outputs
