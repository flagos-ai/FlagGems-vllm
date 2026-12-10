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

# Recorded (query rows, physical KV pages, requests, calls).
RECORDS = (
    (1, 512, 1, 96),
    (1, 2712, 1, 240),
    (2, 512, 2, 96),
    (2, 2712, 2, 240),
    (4, 512, 4, 96),
    (4, 2712, 4, 192),
    (8, 512, 8, 96),
    (8, 2712, 8, 192),
    (16, 512, 16, 96),
    (16, 2712, 16, 192),
    (24, 512, 24, 96),
    (24, 2712, 24, 192),
    (32, 512, 32, 96),
    (32, 2712, 32, 192),
    (40, 512, 40, 96),
    (40, 2712, 40, 192),
    (48, 512, 48, 96),
    (48, 2712, 48, 192),
    (56, 512, 56, 96),
    (56, 2712, 56, 192),
    (64, 512, 64, 96),
    (64, 2712, 64, 192),
    (72, 512, 72, 96),
    (72, 2712, 72, 192),
    (80, 512, 80, 96),
    (80, 2712, 80, 192),
    (88, 512, 88, 96),
    (88, 2712, 88, 192),
    (96, 512, 96, 96),
    (96, 2712, 96, 192),
    (104, 512, 104, 96),
    (104, 2712, 104, 192),
    (112, 512, 112, 96),
    (112, 2712, 112, 192),
    (120, 512, 120, 96),
    (120, 2712, 120, 192),
    (128, 512, 128, 96),
    (128, 2712, 128, 192),
    (136, 512, 136, 96),
    (136, 2712, 136, 192),
    (144, 512, 144, 96),
    (144, 2712, 144, 192),
    (152, 512, 152, 96),
    (152, 2712, 152, 192),
    (160, 512, 160, 96),
    (160, 2712, 160, 192),
    (168, 512, 168, 96),
    (168, 2712, 168, 192),
    (176, 512, 176, 96),
    (176, 2712, 176, 192),
    (184, 512, 184, 96),
    (184, 2712, 184, 192),
    (192, 512, 192, 96),
    (192, 2712, 192, 192),
    (200, 512, 200, 96),
    (200, 2712, 200, 192),
    (208, 512, 208, 96),
    (208, 2712, 208, 192),
    (216, 512, 216, 96),
    (216, 2712, 216, 192),
    (224, 512, 224, 96),
    (224, 2712, 224, 192),
    (232, 512, 232, 96),
    (232, 2712, 232, 192),
    (240, 512, 240, 96),
    (240, 2712, 240, 192),
    (248, 512, 248, 96),
    (248, 2712, 248, 192),
    (256, 512, 256, 96),
    (256, 2712, 256, 192),
    (272, 512, 272, 96),
    (272, 2712, 272, 192),
    (288, 512, 288, 96),
    (288, 2712, 288, 192),
    (304, 512, 304, 96),
    (304, 2712, 304, 192),
    (320, 512, 320, 96),
    (320, 2712, 320, 192),
    (336, 512, 336, 96),
    (336, 2712, 336, 192),
    (352, 512, 352, 96),
    (352, 2712, 352, 192),
    (368, 512, 368, 96),
    (368, 2712, 368, 192),
    (384, 512, 384, 96),
    (384, 2712, 384, 192),
    (400, 512, 400, 96),
    (400, 2712, 400, 192),
    (416, 512, 416, 96),
    (416, 2712, 416, 192),
    (432, 512, 432, 96),
    (432, 2712, 432, 192),
    (448, 512, 448, 96),
    (448, 2712, 448, 192),
    (451, 2712, 451, 48),
    (464, 512, 464, 96),
    (464, 2712, 464, 192),
    (480, 512, 480, 96),
    (480, 2712, 480, 192),
    (496, 512, 496, 192),
    (496, 2712, 496, 192),
    (512, 512, 512, 192),
    (512, 2712, 512, 192),
    (902, 2712, 451, 48),
    (2369, 2712, 54, 48),
    (6177, 2712, 57, 48),
    (16384, 2712, 1, 96),
    (16384, 2712, 2, 96),
    (16384, 2712, 3, 96),
    (16384, 2712, 4, 96),
    (16384, 2712, 5, 96),
    (16384, 2712, 6, 96),
    (16384, 2712, 7, 96),
    (16384, 2712, 8, 96),
    (16384, 2712, 9, 96),
    (16384, 2712, 10, 96),
    (16384, 2712, 11, 96),
    (16384, 2712, 12, 96),
    (16384, 2712, 13, 96),
    (16384, 2712, 14, 96),
    (16384, 2712, 15, 96),
    (16384, 2712, 16, 96),
    (16384, 2712, 17, 96),
    (16384, 2712, 18, 96),
    (16384, 2712, 19, 96),
    (16384, 2712, 20, 96),
    (16384, 2712, 21, 96),
    (16384, 2712, 22, 96),
    (16384, 2712, 23, 96),
    (16384, 2712, 24, 96),
    (16384, 2712, 25, 96),
    (16384, 2712, 26, 96),
    (16384, 2712, 27, 96),
    (16384, 2712, 28, 96),
    (16384, 2712, 29, 96),
    (16384, 2712, 30, 96),
    (16384, 2712, 31, 96),
    (16384, 2712, 32, 96),
    (16384, 2712, 33, 96),
    (16384, 2712, 34, 96),
    (16384, 2712, 35, 96),
    (16384, 2712, 36, 96),
    (16384, 2712, 37, 96),
    (16384, 2712, 38, 96),
    (16384, 2712, 39, 96),
    (16384, 2712, 40, 96),
    (16384, 2712, 41, 96),
    (16384, 2712, 42, 96),
    (16384, 2712, 43, 96),
    (16384, 2712, 44, 96),
    (16384, 2712, 45, 96),
    (16384, 2712, 46, 96),
    (16384, 2712, 47, 96),
    (16384, 2712, 48, 96),
    (16384, 2712, 49, 96),
    (16384, 2712, 50, 96),
    (16384, 2712, 51, 96),
    (16384, 2712, 52, 96),
    (16384, 2712, 53, 96),
    (16384, 2712, 54, 528),
    (16384, 2712, 55, 528),
    (16384, 2712, 56, 96),
    (16384, 2712, 57, 96),
    (16384, 2712, 2048, 48),
)

REPRESENTATIVE_RECORDS = tuple(RECORDS[i] for i in (0, 14, 50, 105, 115, 163))
ASCEND_RECORDS = tuple((i, *record) for i, record in enumerate(RECORDS, 1))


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
