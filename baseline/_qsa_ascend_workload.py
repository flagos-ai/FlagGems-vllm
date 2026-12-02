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

"""Recorded BF16 Ascend QSA shape dimensions and synthetic metadata."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def cache(blocks, device, seed):
    torch.manual_seed(seed + blocks)
    key = torch.randn((blocks, 128, 1, 256), dtype=torch.bfloat16, device=device)
    return key, torch.randn_like(key)


def recorded_shapes():
    table = Path(__file__).with_name("qsa_ascend_shapes.txt")
    return tuple(tuple(map(int, row.split())) for row in table.read_text().splitlines())


def build_case(path, case, device):
    case_id, rows, old_blocks, requests, _calls = case
    blocks = old_blocks * 784 // 128
    base_seed = 7800 if path == "fia" else 2026
    key, value = cache(blocks, device, base_seed)
    torch.manual_seed(base_seed + case_id)
    q = torch.randn((rows, 6, 256), dtype=torch.bfloat16, device=device)
    row = torch.arange(rows, dtype=torch.int32, device=device)
    slots = torch.arange(539, dtype=torch.int32, device=device)
    groups = torch.arange(512, dtype=torch.int32, device=device)
    compact = torch.full((rows, 515), -1, dtype=torch.int32, device=device)

    if path == "gbsa":
        req = torch.arange(requests, dtype=torch.int32, device=device)
        table = ((req[:, None] * 539 + slots[None, :]) % blocks).contiguous()
        positions = torch.full((rows,), 65535, dtype=torch.int32, device=device)
        lengths = torch.full((requests,), 65536, dtype=torch.int32, device=device)
        compact[:, :512] = (groups[None, :] * 31 + row[:, None] * 37) % 16384
        return (
            q,
            key,
            value,
            compact,
            table,
            (row % requests).contiguous(),
            positions,
            lengths,
        )

    base, remainder = divmod(rows, requests)
    q_lengths = tuple(base + (req < remainder) for req in range(requests))
    q_pages = sum((length + 127) // 128 for length in q_lengths)
    prefix = min(4064, (blocks - q_pages) // requests * 128)
    kv_lengths = tuple(length + prefix for length in q_lengths)
    pos = [i for length in q_lengths for i in range(prefix + 1, prefix + length + 1)]
    visible = torch.tensor(pos, device=device, dtype=torch.int32)
    full = (visible // 4).clamp_min(1)[:, None]
    count = full.clamp_max(512)
    chosen = (groups[None, :] * full // count + row[:, None] * 37) % full
    compact[:, :512] = torch.where(groups[None, :] < count, chosen, -1)
    physical = torch.randperm(blocks, device=device).to(torch.int32)
    counts = torch.tensor(
        [(n + 127) // 128 for n in kv_lengths], dtype=torch.int32, device=device
    )
    logical = (counts.cumsum(0) - counts)[:, None] + slots
    table = torch.where(
        slots < counts[:, None], physical[logical.clamp_max(blocks - 1).long()], -1
    )
    return q, key, value, compact, table, visible, q_lengths, kv_lengths
