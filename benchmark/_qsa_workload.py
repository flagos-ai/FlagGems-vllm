# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Qwen 3.8 QSA workload shapes with synthetic tensor contents."""

from functools import lru_cache

import torch

VENDOR_FP8_DTYPES = {
    "metax": torch.float8_e4m3fn,
    "mthreads": torch.float8_e4m3fn,
    "thead": torch.float8_e4m3fn,
    "hygon": torch.float8_e5m2,
}


def build_inputs(record, kv_dtype, device, *, prefill, byte_fp8=False, grouped=False):
    """Build the same packed-index inputs for both implementations."""
    rows, blocks, requests, _ = record
    page_size, table_width, head_dim = 784, 88, 256
    selection_width, count = 2051, 2048
    torch.manual_seed(2)
    q = torch.randn((rows, 6, head_dim), dtype=torch.bfloat16, device=device)
    gate = torch.randn_like(q)
    cache_device = "cpu" if byte_fp8 else device
    kv = torch.randn(
        (blocks, page_size, 1, 2 * head_dim),
        dtype=torch.bfloat16,
        device=cache_device,
    )
    k, v = kv.split(head_dim, dim=-1)
    k_scale = v_scale = 1.0
    if kv_dtype != torch.bfloat16:
        k_scale, v_scale = 0.5, 2.0
        k.div_(k_scale)
        v.div_(v_scale)
        kv = kv.to(kv_dtype)
        if byte_fp8:
            kv = kv.view(torch.uint8).to(device)
        k, v = kv.split(head_dim, dim=-1)
        if kv_dtype == torch.float8_e5m2:
            # The Hygon FlashAttention comparison uses separate FP8 buffers.
            k, v = k.contiguous(), v.contiguous()

    row_ids = torch.arange(rows, device=device, dtype=torch.int32)
    table_positions = torch.arange(requests * table_width, device=device)
    page_order = torch.randperm(blocks, device=device)
    table = page_order[table_positions % blocks].reshape(requests, table_width)
    token_to_req = row_ids * requests // rows
    capacity = table_width * page_size
    indices = torch.full(
        (rows, selection_width + 1), -1, device=device, dtype=torch.int32
    )
    if grouped:
        subpage_count = capacity // 4
        selected = torch.randperm(subpage_count, device=device)[: count // 4]
        starts = ((selected + row_ids[:, None]) % subpage_count) * 4
        lanes = torch.arange(4, device=device)
        indices[:, :count] = (starts[:, :, None] + lanes).flatten(1)
    else:
        selected = torch.randperm(capacity, device=device)[:count]
        indices[:, :count] = (selected + row_ids[:, None]) % capacity
    indices[:, -1] = count
    return (q, k, v, indices, table.to(torch.int32), token_to_req), {
        "use_prefill_config": prefill,
        "k_scale": k_scale,
        "v_scale": v_scale,
        "output_gate": gate,
    }


@lru_cache(maxsize=1)
def _ascend_cache(blocks, device, seed):
    torch.manual_seed(seed + blocks)
    key = torch.randn((blocks, 128, 1, 256), dtype=torch.bfloat16, device=device)
    return key, torch.randn_like(key)


def build_ascend_case(path, case, device, *, request_lengths=None):
    case_id, rows, old_blocks, requests, _calls = case
    blocks = old_blocks * 784 // 128
    base_seed = 7800 if path == "fia" else 2026
    key, value = _ascend_cache(blocks, device, base_seed)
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

    if request_lengths is None:
        base, remainder = divmod(rows, requests)
        q_lengths = tuple(base + (req < remainder) for req in range(requests))
        q_pages = sum((length + 127) // 128 for length in q_lengths)
        prefix = min(4064, (blocks - q_pages) // requests * 128)
        kv_lengths = tuple(length + prefix for length in q_lengths)
    else:
        q_lengths, kv_lengths = request_lengths
    pos = [
        i
        for q_length, kv_length in zip(q_lengths, kv_lengths)
        for i in range(kv_length - q_length + 1, kv_length + 1)
    ]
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


def build_auto_inputs(case, request_lengths, phases, device):
    if request_lengths is None and not any(phases):
        q, key, value, compact, table, request, position, lengths = build_ascend_case(
            "gbsa", case, device
        )
        kv_lengths = (65536,) * len(phases)
        q_lengths = (1,) * len(phases)
    else:
        q, key, value, compact, table, visible, q_lengths, kv_lengths = (
            build_ascend_case("fia", case, device, request_lengths=request_lengths)
        )
        # Keep the same set of selected tokens on older candidate kernels that
        # reserve one complete-group slot when a partial causal tail is visible.
        compact[:, 511] = torch.where(visible % 4 == 0, compact[:, 511], -1)
        lengths = torch.tensor(kv_lengths, dtype=torch.int32, device=device)
        request = torch.repeat_interleave(
            torch.arange(len(phases), dtype=torch.int32, device=device),
            torch.tensor(q_lengths, device=device),
            output_size=len(q),
        )
        position = visible - 1
    return (
        (q, key, value, compact, table, request, position, lengths),
        q_lengths,
        kv_lengths,
    )


def reference_sample(inputs, rows):
    q, k, v, compact, table, request, position, lengths = inputs
    expected = []
    for row in rows:
        req = int(request[row].item())
        visible = min(int(position[row].item()) + 1, int(lengths[req].item()))
        group = compact[row, :512].cpu().long()
        group = group[(group >= 0) & (group < visible // 4)]
        tokens = (group[:, None] * 4 + torch.arange(4)).flatten()
        if visible % 4:
            tokens = torch.cat((tokens, torch.arange(visible // 4 * 4, visible)))
        if not len(tokens):
            expected.append(torch.zeros(q.shape[1:], dtype=torch.float32))
            continue
        pages = table[req, (tokens // 128).to(q.device)].long()
        offsets = (tokens % 128).to(q.device)
        keys = k[pages, offsets, 0].cpu().float()
        values = v[pages, offsets, 0].cpu().float()
        scores = q[row].cpu().float() @ keys.T * (q.shape[-1] ** -0.5)
        expected.append(scores.softmax(dim=-1) @ values)
    return torch.stack(expected)
