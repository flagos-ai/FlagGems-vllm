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

"""Pipeline the vector and Cube stages across disjoint projection tiles on Ascend 910B4."""

from functools import lru_cache

import torch

from .dsv41_o_proj import _grouped_projection, _prepare_activations, _run_kernel


@lru_cache(maxsize=16)
def _vector_stream(device, caller_stream):
    # Keeping a stream per caller avoids serializing unrelated inference streams.
    return torch.npu.Stream(device=device)


def prefill_o_proj(o, positions, table, weight, out):
    """Quantize the next group or token slice while Cube projects the current one."""
    groups, k, rank = weight.shape
    tokens = o.shape[0]
    chunks = 8
    # Group slices keep only their own packed weights active in L2.
    # For uneven group counts, partition the evenly divisible token axis.
    by_group = groups % chunks == 0
    tile_groups = groups // chunks if by_group else groups
    size = tokens if by_group else tokens // chunks
    output = out.view(tokens, groups, rank)
    device = o.device
    caller = torch.npu.current_stream(device)
    caller_id = caller.npu_stream
    vector = _vector_stream(device, caller_id)
    vector_id = vector.npu_stream
    cores = 40
    bm, bn, bk = 128, 256, 256
    grid = (((size + bm - 1) // bm) * (rank // bn), tile_groups)
    # The next vector tile can be prepared while Cube reads the current one.
    # A slot becomes writable again when its previous projection finishes.
    slots = 2 if by_group and tile_groups >= 2 else chunks
    scratch = torch.empty(
        (slots, tile_groups, size, k), device=device, dtype=torch.bfloat16
    )
    consumed = [torch.npu.Event() for _ in range(slots)] if slots < chunks else []
    vector.wait_stream(caller)
    scratch.record_stream(vector)
    o.record_stream(vector)
    positions.record_stream(vector)
    table.record_stream(vector)
    act_meta = (
        size,
        o.stride(0),
        o.stride(1),
        table.stride(0),
        tile_groups * 8,
        8,
        k,
        True,
        8,
        cores,
        False,
        0,
        0,
    )
    gemm_meta = (size, groups, rank, k, *weight.stride(), bm, bn, bk)
    for i in range(chunks):
        if by_group:
            group = i * tile_groups
            x = o.narrow(1, group * 8, tile_groups * 8)
            pos = positions
            w = weight.narrow(0, group, tile_groups)
            y = output.narrow(1, group, tile_groups)
        else:
            token = i * size
            x = o.narrow(0, token, size)
            pos = positions.narrow(0, token, size)
            w = weight
            y = output.narrow(0, token, size)
        slot = i % slots
        if i >= slots:
            vector.wait_event(consumed[slot])
        tile = scratch[slot]
        act_args = (x, pos, table, tile)
        gemm_args = (tile, w, y)
        ready = torch.npu.Event()
        # Slices begin on multiples of eight heads or sixteen tokens and share
        # the first slice's alignment and scalar specialization.
        if i == 0:
            act_key = (
                "prefill_quant",
                device,
                positions.dtype,
                tuple(arg.data_ptr() % 16 for arg in act_args),
                act_meta,
            )
            with torch.npu.stream(vector):
                act_runner = _run_kernel(
                    _prepare_activations,
                    (cores,),
                    (*act_args, *act_meta),
                    act_key,
                    vector_id,
                )
        else:
            act_runner(*act_args, *act_meta, stream=vector_id)
        ready.record(vector)
        caller.wait_event(ready)
        if i == 0:
            gemm_key = (
                "prefill_gemm",
                device,
                tuple(arg.data_ptr() % 16 for arg in gemm_args),
                gemm_meta,
            )
            gemm_runner = _run_kernel(
                _grouped_projection, grid, (*gemm_args, *gemm_meta), gemm_key, caller_id
            )
        else:
            gemm_runner(*gemm_args, *gemm_meta, stream=caller_id)
        if i + slots < chunks:
            consumed[slot].record(caller)
    return out
