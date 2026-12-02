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

"""BF16 group-index QSA on Ascend 910B (page size 128, group size 4)."""

import torch
import triton
import triton.language as tl

from ._qsa_gbsa_full import _qsa_sparse_paged_gqa_splitk_kernel


@triton.jit
def _check_pages(Table, Flags, blocks, WIDTH: tl.constexpr, TILE: tl.constexpr):
    req = tl.program_id(0)
    page = tl.arange(0, TILE)
    physical = tl.load(Table + req * WIDTH + page, page < WIDTH, other=0)
    good = (page >= WIDTH) | ((physical >= 0) & (physical < blocks))
    tl.store(Flags + req, tl.min(good.to(tl.int32), 0))


@triton.jit
def _prepare_groups(
    Compact,
    Request,
    Position,
    Length,
    PageFlags,
    Packed,
    Visible,
    Full,
    NO_REQUESTS: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    ENABLE_FULL: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    request = tl.load(Request + row)
    safe_request = tl.minimum(tl.maximum(request, 0), NO_REQUESTS - 1)
    request_ok = (request >= 0) & (request < NO_REQUESTS)
    pos = tl.load(Position + row).to(tl.int64)
    length = tl.load(Length + safe_request)
    visible = tl.minimum(tl.maximum(pos + 1, 0), tl.maximum(length, 0))
    visible = tl.minimum(tl.where(request_ok, visible, 0), WIDTH * 128).to(tl.int32)
    raw = tl.load(Compact + row.to(tl.int64) * STRIDE + col)
    valid = (raw >= 0) & (raw < visible // 4)
    tail = visible % 4 != 0
    if ENABLE_FULL:
        full = (tl.min(valid.to(tl.int32), 0) != 0) & ~tail
        full &= tl.load(PageFlags + safe_request) != 0
    else:
        full = False
    tl.store(Full + row, full)
    tl.store(Visible + row, visible)
    if not full:
        # A partial causal group uses the last available slot.
        prefix = tl.cumsum(valid.to(tl.int32), 0)
        keep = valid & (prefix <= 512 - tail.to(tl.int32))
        rank = tl.cumsum(keep.to(tl.int32), 0)
        count = tl.sum(keep.to(tl.int32), 0)
        destination = tl.where(keep, rank - 1, count + col - rank)
        base = Packed + row.to(tl.int64) * 512
        tl.store(base + destination, tl.where(keep, raw, -1))
        if tail:
            tl.store(base + count, visible // 4)


@triton.jit
def _group_attention(
    Q,
    K,
    V,
    Groups,
    Out,
    row,
    visible,
    pages,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    KS0: tl.constexpr,
    VS0: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    BN: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    scale,
):
    heads = tl.arange(0, 8)
    dims = tl.arange(0, 256)
    group_slots = tl.arange(0, BN // 4)
    group_dims = tl.arange(0, 4 * 256)
    cols = tl.arange(0, BN)
    qs = tl.load(
        Q + row * QS0 + heads[:, None] * QS1 + dims[None, :], heads[:, None] < 6, 0
    )
    qt = tl.trans(qs)
    if FOLD_SCALE:
        score_scale = 0.0625 * 1.4426950408889634
    else:
        score_scale = scale * 1.4426950408889634
    maximum = tl.full((8,), -1.0e20, tl.float32)
    norm = tl.zeros((8,), tl.float32)
    accum = tl.zeros((8, 256), tl.float32)
    for tile in range(2048 // BN):
        groups = tl.load(
            Groups + row.to(tl.int64) * STRIDE + tile * (BN // 4) + group_slots
        )
        offsets = (groups % 32) * 4
        selected_page = tl.gather(
            pages, tl.minimum(tl.maximum(groups, 0) // 32, WIDTH - 1), axis=0
        ).to(tl.int32)
        valid_group = (groups >= 0) & (groups // 32 < WIDTH) & (selected_page >= 0)
        page = tl.maximum(selected_page, 0).to(tl.int64)
        k = tl.load(
            K + page[:, None] * KS0 + offsets[:, None] * 256 + group_dims[None, :],
            valid_group[:, None],
            0,
        )
        v = tl.load(
            V + page[:, None] * VS0 + offsets[:, None] * 256 + group_dims[None, :],
            valid_group[:, None],
            0,
        )
        group_mask = tl.gather(valid_group.to(tl.float32), cols // 4, axis=0) != 0
        tokens = (
            tl.gather(groups.to(tl.float32), cols // 4, axis=0).to(tl.int32) * 4
            + cols % 4
        )
        valid = group_mask & (tokens < visible)
        keys = tl.reshape(k, (BN, 256))
        values = tl.reshape(v, (BN, 256))
        scores = tl.trans(tl.dot(keys, qt)) * score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(maximum, tl.max(scores, 1))
        alpha = tl.math.exp2(maximum - next_max)
        p = tl.math.exp2(scores - next_max[:, None])
        p = tl.where(valid[None, :], p, 0.0)
        accum = tl.dot(p.to(values.dtype), values, acc=accum * alpha[:, None])
        norm = norm * alpha + tl.sum(p, 1)
        maximum = next_max
    result = tl.where(
        norm[:, None] > 0, accum / tl.maximum(norm[:, None], 1.0e-20), 0.0
    )
    tl.store(
        Out + row * OS0 + heads[:, None] * OS1 + dims[None, :],
        result,
        heads[:, None] < 6,
    )


@triton.jit
def _paged_gbsa_masked(
    Q,
    K,
    V,
    Table,
    Request,
    Packed,
    Visible,
    Full,
    Out,
    blocks,
    scale,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    KS0: tl.constexpr,
    VS0: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    NO_REQUESTS: tl.constexpr,
    FOLD_SCALE: tl.constexpr,
    ENABLE_FULL: tl.constexpr,
):
    row = tl.program_id(0)
    if ENABLE_FULL and (tl.load(Full + row) != 0):
        return
    request = tl.load(Request + row)
    safe_request = tl.minimum(tl.maximum(request, 0), NO_REQUESTS - 1)
    valid_request = (request >= 0) & (request < NO_REQUESTS)
    slots = tl.arange(0, TILE)
    ids = tl.load(
        Table + safe_request * WIDTH + slots, valid_request & (slots < WIDTH), other=-1
    )
    pages = tl.where((ids >= 0) & (ids < blocks), ids, -1).to(tl.float32)
    visible = tl.load(Visible + row)
    _group_attention(
        Q,
        K,
        V,
        Packed,
        Out,
        row,
        visible,
        pages,
        QS0,
        QS1,
        KS0,
        VS0,
        OS0,
        OS1,
        512,
        WIDTH,
        32,
        FOLD_SCALE,
        scale,
    )


def qsa_gbsa_attention(
    query,
    key,
    value,
    compact,
    block_table,
    token_to_req,
    logical_positions,
    seq_lens,
    output,
):
    """Ungated GBSA contract using the vendor's four-token groups and causal tail."""
    rows = len(query)
    requests, width = block_table.shape
    device = query.device
    if (
        query.shape != (rows, 6, 256)
        or device.type != "npu"
        or key.ndim != 4
        or key.shape[1:] != (128, 1, 256)
        or value.shape != key.shape
        or not 0 < len(key) <= 2**24
        or any(
            x.dtype != torch.bfloat16 or x.device != device or x.stride(-1) != 1
            for x in (query, key, value, output)
        )
        or key.stride(1) != 256
        or value.stride(1) != 256
        or output.shape != query.shape
    ):
        raise ValueError(
            "QSA GBSA expects BF16 Q6/KV1/D256 with dense token rows and page128 on Ascend"
        )
    if (
        not requests
        or not 0 < width <= 1024
        or compact.shape not in ((rows, 512), (rows, 515))
        or tuple(token_to_req.shape) != (rows,)
        or tuple(logical_positions.shape) != (rows,)
        or tuple(seq_lens.shape) != (requests,)
        or compact.stride(-1) != 1
        or any(
            x.dtype != torch.int32 or x.device != device
            for x in (compact, block_table, token_to_req, logical_positions, seq_lens)
        )
        or any(
            not x.is_contiguous()
            for x in (block_table, token_to_req, logical_positions, seq_lens)
        )
    ):
        raise ValueError("Invalid QSA GBSA request or compact-index metadata")
    if not rows:
        return output
    if any(
        output.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        for x in (
            query,
            key,
            value,
            compact,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
        )
    ):
        raise ValueError("QSA GBSA output must not share storage with inputs")

    # Only the recorded wide table uses the 256-token branch. Compile the
    # smaller masked kernel for short tables as BiSheng otherwise allocates
    # buffers for both branches even when no row takes the fast path.
    enable_full = width == 539
    tile = max(8, triton.next_power_of_2(width))
    page_flags = torch.empty((requests,), dtype=torch.int32, device=device)
    packed = torch.empty((rows, 512), dtype=torch.int32, device=device)
    visible = torch.empty((rows,), dtype=torch.int32, device=device)
    full = torch.empty((rows,), dtype=torch.int32, device=device)
    if enable_full:
        _check_pages[(requests,)](block_table, page_flags, len(key), width, tile)
    _prepare_groups[(rows,)](
        compact,
        token_to_req,
        logical_positions,
        seq_lens,
        page_flags,
        packed,
        visible,
        full,
        requests,
        width,
        compact.stride(0),
        enable_full,
    )
    if enable_full:
        # Keep the previously compiled full-row main kernel and its launch.
        # The smaller kernel below only revisits rows needing causal masks.
        _qsa_sparse_paged_gqa_splitk_kernel[(rows, 1, 1)](
            query,
            key,
            value,
            compact,
            block_table,
            token_to_req,
            output,
            output,
            output,
            0.0625,
            1.0,
            query,
            full,
            *query.stride()[:2],
            *key.stride()[:3],
            *value.stride()[:3],
            compact.stride(0),
            block_table.stride(0),
            *output.stride()[:2],
            *query.stride()[:2],
            rows,
            len(key),
            requests,
            TOPK=2048,
            PAGE_SIZE=128,
            PAGE_TABLE_WIDTH=539,
            GROUP_SIZE=6,
            HEAD_DIM=256,
            NUM_QUERY_HEADS=6,
            NUM_SPLITS=1,
            NUM_TILES=16,
            BLOCK_M=8,
            BLOCK_N=128,
            IS_FP8=False,
            CONTIGUOUS_K=True,
            FOLD_SCORE_SCALE=rows > 4,
            PREFETCH_PAGE_TABLE=True,
            NO_K_MASK=True,
            NO_V_MASK=True,
            FUSE_OUTPUT_GATE=False,
            RUN_FULL=True,
            num_warps=2,
            num_stages=1,
        )
    _paged_gbsa_masked[(rows,)](
        query,
        key,
        value,
        block_table,
        token_to_req,
        packed,
        visible,
        full,
        output,
        len(key),
        0.0625,
        *query.stride()[:2],
        key.stride(0),
        value.stride(0),
        *output.stride()[:2],
        width,
        tile,
        requests,
        rows > 4,
        enable_full,
        num_warps=2,
        num_stages=1,
    )
    return output
