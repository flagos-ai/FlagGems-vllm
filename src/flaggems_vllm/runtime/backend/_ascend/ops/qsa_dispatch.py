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

"""Use model-provided compact metadata with the Ascend QSA small operators."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .qsa_fia import qsa_fia_paged_attention
from .qsa_gbsa import qsa_gbsa_attention


@dataclass(frozen=True)
class QSAFIAMetadata:
    """FIA metadata from the same QSA selection as the packed indices.

    Q rows are in request order. Each query's visible length and the KV
    length of each request come from the model's cache metadata.
    """

    compact_indices: torch.Tensor
    visible_lens: torch.Tensor
    q_lengths: tuple[int, ...]
    kv_lengths: tuple[int, ...]


@dataclass(frozen=True)
class QSAGBSAMetadata:
    """GBSA metadata from the same QSA selection as the packed indices.

    The compact representation must expand to the same tokens, including the
    visible causal tail. Packed selections without this representation use
    the normal per-token QSA entry.
    """

    compact_indices: torch.Tensor
    logical_positions: torch.Tensor
    seq_lens: torch.Tensor


@triton.jit
def _apply_gate(
    Attention,
    Gate,
    Out,
    ROWS: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    TILE: tl.constexpr,
):
    item = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = item < ROWS * 6 * 256
    value = tl.load(Attention + item, valid, 0).to(tl.float32)
    gate = tl.load(Gate + item, valid, 0).to(tl.float32)
    dst = item // (6 * 256) * OUT_ROW + item // 256 % 6 * OUT_HEAD + item % 256
    tl.store(Out + dst, value * tl.sigmoid(gate), valid)


def run_compact_qsa(q, k, v, table, token_to_req, gate, out, metadata):
    attention = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if isinstance(metadata, QSAFIAMetadata):
        qsa_fia_paged_attention(
            q.contiguous(),
            k,
            v,
            metadata.compact_indices,
            metadata.visible_lens,
            metadata.q_lengths,
            metadata.kv_lengths,
            attention,
            block_table=table,
        )
    elif isinstance(metadata, QSAGBSAMetadata):
        qsa_gbsa_attention(
            q,
            k,
            v,
            metadata.compact_indices,
            table,
            token_to_req,
            metadata.logical_positions,
            metadata.seq_lens,
            attention,
        )
    else:
        raise TypeError("Expected Ascend FIA or GBSA metadata")
    _apply_gate[(triton.cdiv(q.numel(), 512),)](
        attention,
        gate,
        out,
        len(q),
        *out.stride()[:2],
        512,
        num_warps=1,
    )
