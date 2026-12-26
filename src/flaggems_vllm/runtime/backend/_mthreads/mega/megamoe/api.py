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

"""Define the caller-owned MUSA MegaMoE contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import torch


@dataclass(frozen=True)
class WorkspacePlan:
    """Element counts for one symmetric allocation and reusable local scratch."""

    chunk: int
    cap: int
    pool: int
    input_rows: int
    quant_rows: int
    quant_scales: int


def workspace_plan(tokens: int, ranks: int, chunk_size: int = 8192, *, pool=None):
    """Bound every route, including repeated experts, without reading device IDs."""
    if ranks not in (1, 2, 4, 8) or not 1 <= tokens <= 16384 or chunk_size < 1:
        raise ValueError("Expected EP1/2/4/8, 1..16384 tokens and positive chunk size")
    chunk = min(tokens, chunk_size)
    cap = chunk * 8 * ranks
    # Split scheduling (<1024 tokens) stages every BM32 tile before any
    # projection. Each active expert wastes at most 31 rows. A larger
    # bucket must also accommodate any smaller batch or tail chunk.
    staged = min(chunk, 1023) * 8 * ranks
    padded = staged + 31 * min(staged, 256 // ranks)
    if chunk >= 1024:
        # Tile scheduling uses one private BM32 slot per math partition.
        padded = max(padded, 60 * 2 * 32)
    required = (padded + 127) // 128
    if pool is None:
        pool = required
    if pool < required:
        raise ValueError("POOL cannot hold the maximum live tiles")
    rows = pool * 128
    # EP2/4 stage peer tokens after the padded region. Quant stores FP8
    # activations followed by optional int32 route IDs, one per row.
    peer_rows = chunk * ranks if ranks in (2, 4) else 0
    scales = rows * 8 + pool * 32 + peer_rows * 8
    if (rows + peer_rows) * 2048 >= 2**31:
        raise ValueError("Reduce chunk size to keep workspace offsets in int32")
    return WorkspacePlan(
        chunk, cap, pool, rows + peer_rows, rows + pool, (scales + 63) // 64 * 64
    )


@dataclass
class MegaMoEContext:
    """Reusable rank-local state for a serialized stream of MoE layers.

    Allocate with workspace_plan(max_tokens, R, chunk_size). All ranks use
    the same T, chunk size and collective order. Pad unequal batches to a
    common T with inactive IDs. Independent contexts own disjoint grid and
    signal storage. Layers may instead share a context on one stream and
    change packed weights. Keep graph inputs, outputs and weights alive
    and at fixed addresses for the lifetime of every captured graph.

    Pointer tables hold R directly accessible int64 addresses in rank order.
    The caller guarantees the referenced storage sizes (raw pointer extents
    cannot be queried), and passes the local symmetric input views::

        input           [max_tokens, 2048] fp8
        input_scale     [max_tokens, 16] fp32
        route_weight    [max_tokens, 8] fp32
        queue           [E, CAP] int32
        count           [E] int32
        partial         [plan.chunk, 8, 2048] bf16
        signal          [3] int32

    Allocate local input and scale scratch for plan.input_rows rows,
    quant scratch for plan.quant_rows rows and plan.quant_scales floats,
    route weights for 128 * POOL rows and both ready arrays for POOL.
    Zero grid[10] and signals once and rendezvous before first use.
    Replay advances device counters. Never reset live buffers. All 60 CTAs
    must be concurrently resident. Discard state after a failed launch.

    Pack W1 from [E,2,4,128,2048] via permute(0,2,1,3,4).contiguous()
    and flatten to [E*1024,2048]. W2 is contiguous [E*2048,512].
    FP32 block-128 scales retain the original expert/gate/up order.
    """

    input_ptrs: torch.Tensor
    input_scale_ptrs: torch.Tensor
    route_weight_ptrs: torch.Tensor
    queue_ptrs: torch.Tensor
    count_ptrs: torch.Tensor
    partial_ptrs: torch.Tensor
    signal_ptrs: torch.Tensor
    grid: torch.Tensor
    input_workspace: torch.Tensor
    input_scale_workspace: torch.Tensor
    route_weight_workspace: torch.Tensor
    quant_workspace: torch.Tensor
    quant_scale_workspace: torch.Tensor
    ready: torch.Tensor
    quant_ready: torch.Tensor
    max_tokens: int
    barrier: Optional[Callable[[], None]] = None  # legacy, never called during launch
    H: int = 2048
    I: int = 512
    E: int = 256
    TOP: int = 8
    CTAS: int = 60
    CAP: int = 0
    MY: int = 0
    R: int = 1
    POOL: int = 0
    EPW: int = 16
    max_recv: int = 0  # legacy hint, never used to bound routing
    pack: str = "gu256"
    a_tile: Tuple[int, int] = (32, 128)
    b1_tile: Tuple[int, int] = (256, 128)
    b2_tile: Tuple[int, int] = (256, 128)
    q_tile: Tuple[int, int] = (64, 64)
    compact_rows: bool = False
    chunk_size: int = 8192
    _prepared: Dict[bool, Any] = field(default_factory=dict, init=False, repr=False)

    @property
    def pool_tokens(self) -> int:
        return 128 * self.POOL


def megamoe_fp8(
    input_fp8: torch.Tensor,
    input_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    context: MegaMoEContext,
    output: Optional[torch.Tensor] = None,
    *,
    stages: int = 4,
) -> torch.Tensor:
    """Launch one fused FP8 MoE call with caller-owned symmetric workspaces.

    Input is contiguous [T,H] FP8; input scales are FP32 [T,H//128],
    topk_ids int32 [T,TOP] (negative IDs are inactive), and topk_weights
    FP32 [T,TOP]. Packed weights and all capacity/rendezvous preconditions are
    defined by MegaMoEContext. Return BF16 [T,H], allocating output when absent.
    stages=4 is the public API compatibility value; the retained MUSA codegen
    uses num_stages=1 and does not expose a tunable pipeline depth.
    """
    if stages != 4:
        raise ValueError("The retained MUSA implementation requires stages=4")

    from .kernel import launch_megamoe_fp8 as _launch_megamoe_fp8

    return _launch_megamoe_fp8(
        input_fp8,
        input_scales,
        topk_ids,
        topk_weights,
        w1,
        w1_scales,
        w2,
        w2_scales,
        context,
        output,
    )


__all__ = ["megamoe_fp8", "MegaMoEContext"]
