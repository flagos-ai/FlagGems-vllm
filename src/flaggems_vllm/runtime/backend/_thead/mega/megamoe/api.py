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

"""BF16-input, INT8 expert-parallel MegaMoE for the PPU-ZW810E."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import triton

from .kernel import (
    check_tensor,
    init_mailbox,
    launch_megamoe,
    launch_pre_dispatch,
    pack_gate_up_rows,
    schedule,
    tile_weights,
)


@dataclass(frozen=True)
class MegaMoEConfig:
    tokens: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    topk: int
    num_ranks: int
    rank: int = 0

    def __post_init__(self) -> None:
        values = (
            self.tokens,
            self.hidden_size,
            self.intermediate_size,
            self.num_experts,
            self.topk,
            self.num_ranks,
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in values
        ):
            raise ValueError(
                "MegaMoE dimensions and rank count must be positive integers"
            )
        if (
            not isinstance(self.rank, int)
            or isinstance(self.rank, bool)
            or not 0 <= self.rank < self.num_ranks
        ):
            raise ValueError("rank must be in [0, num_ranks)")
        if self.num_experts % self.num_ranks:
            raise ValueError("num_experts must be divisible by num_ranks")
        if self.topk > self.num_experts:
            raise ValueError("topk must not exceed num_experts")


def _peer_sizes(config, plan):
    t, ep = config.tokens, config.num_ranks
    rows = t * (17 if plan.relay else 8)
    if plan.rank_reduce:
        cut = t * plan.direct_eighths // 8
        rows = cut * 8 + (t - cut) * ep
    return dict(
        tok_tab=t * 2048 * (2 if plan.mirror else 1),
        sf_tab=t * ep * 4,
        route_tab=t * 8 * ep * 4,
        cb_tab=rows * 2048 * 2,
        sig_tab=16 * 4,
        w_tab=t * 8 * 4 * (ep if plan.rank_reduce else 1)
        if plan.relay or plan.rank_reduce
        else 4,
    )


class MegaMoEContext:
    """Reusable workspaces for one collective on a serial PPU stream.

    Every rank constructs a context with the same shape and its own rank.
    Host checks cover metadata. The collective assumes finite inputs, IDs in
    [-1, 255], nonoverlapping peer buffers and the same call order on all ranks.
    Allocate symmetric storage with peer_buffer_sizes and provide one
    contiguous device INT64 address table per allocation. The caller owns
    those buffers and must keep them alive and aligned to 16 bytes. The
    stream barrier is needed only during setup, outside graph capture.

    Pack static weights once per weight_tiles layout. Pass the packed weights,
    BF16 hidden states and input_scales=None to megamoe.
    Output aliases this context and is overwritten on reuse. Use independent
    contexts and allocations for concurrent collectives.
    """

    @staticmethod
    def peer_buffer_sizes(config: MegaMoEConfig) -> dict[str, int]:
        """Symmetric bytes per rank, independent of routing or load imbalance."""
        return _peer_sizes(config, schedule(config))

    def __init__(
        self,
        config: MegaMoEConfig,
        device: torch.device,
        peer_tables: dict[str, torch.Tensor],
        barrier: Callable[[int], None],
    ):
        plan = schedule(config)
        if device.type != "cuda" or torch.cuda.get_device_name(device) != "PPU-ZW810E":
            raise NotImplementedError("MegaMoE requires a PPU-ZW810E")
        if not callable(barrier):
            raise TypeError("A stream barrier is required to initialize the mailboxes")
        from triton.experimental import tle as tle_api
        from triton.experimental.tle import language as tle

        if not tle_api.is_tle_supported([tle.load]):
            raise NotImplementedError(
                "MegaMoE requires FlagTree TLE asynchronous loads"
            )

        t, ep = config.tokens, config.num_ranks
        names = _peer_sizes(config, plan)
        for name in names:
            check_tensor(name, peer_tables.get(name), (ep,), torch.int64, device)
        self.config, self.device = config, device
        self.schedule = plan
        self.tables = tuple(peer_tables[name] for name in names)
        self.weight_tiles = plan.weight_tiles
        # sum(ceil(load[e] / M)) <= E_local + ceil(EP*T*8 / M)
        # even if every slot goes to the same expert, including duplicates.
        blocks = 256 // ep + triton.cdiv(ep * t * 8, plan.rows)
        pool = blocks * plan.rows
        ring = min(plan.ring_blocks or blocks, blocks) * plan.rows
        quantized_rows = pool if plan.rank_reduce else ring
        # Reuse the dispatch buffer for rank partials or local FP32 sums
        # once every consumer has finished reading the INT8 activations.
        dispatch_rows = ring
        if plan.rank_reduce:
            suffix = t - t * plan.direct_eighths // 8
            dispatch_rows = max(ring, suffix * ep * 8)
        elif plan.relay:
            dispatch_rows = max(ring, 4 * t)

        def alloc(n, dtype=torch.int32, clear=False):
            factory = torch.zeros if clear else torch.empty
            return factory(n, dtype=dtype, device=device)

        with torch.cuda.device(device):
            self.output = alloc((t, 2048), torch.bfloat16)
            self.scratch = (
                alloc(
                    256 // ep * plan.count_stride, clear=True
                ),  # per-expert route counts
                alloc(t * 8 * 256),  # route indices, up to EP*T*8 per local expert
                alloc(blocks),  # expert block descriptions
                alloc(dispatch_rows * 2048, torch.int8),
                alloc(pool, torch.float32),
                alloc(
                    pool * (2 if plan.rank_reduce else 1), torch.int64
                ),  # return addresses
                alloc(ring * 512, torch.bfloat16),
                alloc(quantized_rows * 512, torch.int8),
                alloc(quantized_rows, torch.float32),
                # M32 appends one completion ticket per actual block after
                # the progress counters. Both sections use the same bound.
                alloc(blocks * (2 if plan.rows == 32 else 1), clear=True),
                alloc(32, clear=True),  # grid counters
            )
            init_mailbox[(1,)](peer_tables["sig_tab"], config.rank)
            barrier(torch.cuda.current_stream(device).cuda_stream)

    def pack_weights(self, w1: torch.Tensor, w2: torch.Tensor):
        """Tile weights once per layout. Interleave W1 and its scales first."""
        return tile_weights(self, w1, w2)

    def pre_dispatch(self, hidden_states, topk_weights, topk_ids):
        """Publish BF16 inputs for a separate Dispatch-to-Combine measurement.

        Follow immediately with megamoe(..., pre_dispatched=True) using the
        same stream, context and inputs on every rank. No host barrier is needed.
        """
        launch_pre_dispatch(self, hidden_states, topk_weights, topk_ids)


# Existing BF16 callers can keep their context import.
FusedMegaMoEContext = MegaMoEContext


def megamoe(
    hidden_states: torch.Tensor,
    input_scales: torch.Tensor | None,
    w1: torch.Tensor,
    w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    context: MegaMoEContext,
    vendor_numerics: bool = True,
    pre_dispatched: bool = False,
) -> torch.Tensor:
    """Run one cooperative kernel and return the context's BF16 output.

    All ranks must use the same mode and call order. Input is BF16 [T, 2048]
    with INT32/INT64 IDs and FP32 weights [T, 8]. Expert weights are tiled INT8,
    scales are FP32 per output channel. By default the kernel also publishes
    the quantized inputs. Set pre_dispatched only after context.pre_dispatch.
    """
    if not isinstance(context, MegaMoEContext):
        raise TypeError("context must be a MegaMoEContext")
    if input_scales is not None or not vendor_numerics:
        raise ValueError("MegaMoE requires input_scales=None and vendor_numerics=True")
    return launch_megamoe(
        context,
        hidden_states,
        w1,
        w1_scales,
        w2,
        w2_scales,
        topk_weights,
        topk_ids,
        pre_dispatched,
    )


def peer_buffer_sizes(
    tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    num_ranks: int,
) -> dict[str, int]:
    """Return symmetric allocation sizes in bytes for a collective invocation.

    Capacities depend only on shape, cover arbitrary expert load including all
    routes targeting one expert, and stay valid when routing IDs change.
    The caller creates INT64 pointer tables with one peer address per rank;
    those buffers are owned by its communication runtime, not this operator.
    """
    return MegaMoEContext.peer_buffer_sizes(
        MegaMoEConfig(
            tokens, hidden_size, intermediate_size, num_experts, topk, num_ranks
        )
    )


__all__ = [
    "FusedMegaMoEContext",
    "MegaMoEConfig",
    "MegaMoEContext",
    "megamoe",
    "pack_gate_up_rows",
    "peer_buffer_sizes",
]
