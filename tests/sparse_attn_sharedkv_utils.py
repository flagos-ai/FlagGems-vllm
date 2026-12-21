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

"""The six validated DSV4 SparseAttnSharedKV cases and their input construction.

These are the fixed shapes the operator's six schedules are validated on: three
decode cases at KV 8193 and three prefill cases at Q=KV=8192, constructed with a
fixed seed so a measurement can be reproduced.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from functools import lru_cache

import torch

import flaggems_vllm

SEED = 43
Q_HEADS = 64
KV_HEADS = 1
HEAD_DIM = 512
PAGE_SIZE = 128
SOFTMAX_SCALE = 0.04419417
ATOL = RTOL = 2e-2


@dataclasses.dataclass(frozen=True)
class SparseAttnSharedkvCase:
    name: str
    mode: str
    q_len: int
    kv_len: int
    cmp_ratio: int = 0
    topk: int = 0

    @property
    def has_cmp(self) -> bool:
        return self.mode != "SWA"

    @property
    def has_sparse(self) -> bool:
        return self.mode == "SCFA"

    @property
    def is_decode(self) -> bool:
        return self.q_len == 1


CASES = (
    SparseAttnSharedkvCase("scfa_decode", "SCFA", 1, 8193, 4, 512),
    SparseAttnSharedkvCase("swa_decode", "SWA", 1, 8193),
    SparseAttnSharedkvCase("cfa_decode", "CFA", 1, 8193, 128),
    SparseAttnSharedkvCase("scfa_prefill", "SCFA", 8192, 8192, 4, 512),
    SparseAttnSharedkvCase("swa_prefill", "SWA", 8192, 8192),
    SparseAttnSharedkvCase("cfa_prefill", "CFA", 8192, 8192, 128),
)


def case_by_name(name: str) -> SparseAttnSharedkvCase:
    return next(case for case in CASES if case.name == name)


def _enflame_reference(
    q,
    ori_kv,
    cmp_kv=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    seqused_kv=None,
    sinks=None,
    metadata=None,
    softmax_scale=0.0,
    cmp_ratio=0,
    ori_mask_mode=4,
    cmp_mask_mode=3,
    ori_win_left=127,
    ori_win_right=0,
    layout_q="TND",
    layout_kv="PA_ND",
    **kwargs,
):
    """Independent torch reference for the shared-KV attention cases on GCU."""
    del metadata, cmp_mask_mode, layout_q, layout_kv, kwargs
    total_q, heads, head_dim = (int(n) for n in q.shape)
    scale = float(softmax_scale)
    if scale == 0.0:
        scale = head_dim**-0.5
    cu_q = cu_seqlens_q.cpu().tolist()
    kv_lens = seqused_kv.cpu().tolist()
    ori_bt = ori_block_table.cpu()
    ori_kv_cpu = ori_kv.cpu()
    ori_block_size = int(ori_kv_cpu.shape[1])
    sinks_cpu = sinks.cpu().float()
    out = torch.zeros((total_q, heads, head_dim), dtype=torch.bfloat16)
    has_cmp = isinstance(cmp_kv, torch.Tensor) and cmp_kv.numel() > 0
    has_sparse = (
        isinstance(cmp_sparse_indices, torch.Tensor) and cmp_sparse_indices.numel() > 0
    )
    if has_cmp:
        cmp_kv_cpu = cmp_kv.cpu()
        cmp_bt = cmp_block_table.cpu()
        cmp_block_size = int(cmp_kv_cpu.shape[1])
        sparse_cpu = cmp_sparse_indices.cpu() if has_sparse else None
    width = int(ori_win_left) + 1
    batch_size = len(cu_q) - 1
    for batch in range(batch_size):
        q_start = int(cu_q[batch])
        q_end = int(cu_q[batch + 1])
        q_len = q_end - q_start
        if q_len <= 0:
            continue
        kv_len = int(kv_lens[batch])
        ori_positions = torch.arange(kv_len, dtype=torch.long)
        ori_pages = ori_bt[batch][ori_positions // ori_block_size].long()
        logical_ori = ori_kv_cpu[ori_pages, ori_positions % ori_block_size, 0].float()
        logical_cmp = ori_kv_cpu.new_zeros((0, head_dim)).float()
        if has_cmp:
            cmp_total = kv_len // int(cmp_ratio)
            if cmp_total > 0:
                cmp_positions = torch.arange(cmp_total, dtype=torch.long)
                cmp_pages = cmp_bt[batch][cmp_positions // cmp_block_size].long()
                logical_cmp = cmp_kv_cpu[
                    cmp_pages, cmp_positions % cmp_block_size, 0
                ].float()
        chunk = 64 if has_sparse else 256
        for row_start in range(0, q_len, chunk):
            row_end = min(q_len, row_start + chunk)
            rows = torch.arange(row_start, row_end, dtype=torch.long)
            q_chunk = q[q_start + row_start : q_start + row_end].cpu().float()
            pos = (kv_len - q_len) + rows
            win_start = torch.clamp(pos - (width - 1), min=0)
            slots = torch.arange(width, dtype=torch.long)
            ori_idx = win_start[:, None] + slots[None, :]
            ori_valid = ori_idx <= pos[:, None]
            ori_safe = torch.where(ori_valid, ori_idx, torch.zeros_like(ori_idx))
            keys = logical_ori[ori_safe]
            mask = ori_valid
            if has_cmp:
                cmp_limit = (pos + 1) // int(cmp_ratio)
                if has_sparse:
                    sel = sparse_cpu[q_start + rows, 0].long()
                    cmp_valid = (sel >= 0) & (sel < cmp_limit[:, None])
                    if logical_cmp.shape[0] > 0:
                        sel_safe = torch.where(
                            cmp_valid & (sel < logical_cmp.shape[0]),
                            sel,
                            torch.zeros_like(sel),
                        )
                        cmp_keys = logical_cmp[sel_safe]
                    else:
                        cmp_keys = q_chunk.new_zeros(
                            (rows.numel(), sel.shape[1], head_dim)
                        )
                        cmp_valid = torch.zeros_like(cmp_valid)
                else:
                    max_limit = int(cmp_limit.max().item())
                    cslots = torch.arange(max_limit, dtype=torch.long)
                    cidx = cslots[None, :].expand(rows.numel(), -1)
                    cmp_valid = cidx < cmp_limit[:, None]
                    if logical_cmp.shape[0] > 0:
                        cidx_safe = torch.where(
                            cmp_valid & (cidx < logical_cmp.shape[0]),
                            cidx,
                            torch.zeros_like(cidx),
                        )
                        cmp_keys = logical_cmp[cidx_safe]
                    else:
                        cmp_keys = q_chunk.new_zeros(
                            (rows.numel(), max_limit, head_dim)
                        )
                        cmp_valid = torch.zeros_like(cmp_valid)
                keys = torch.cat([keys, cmp_keys], dim=1)
                mask = torch.cat([mask, cmp_valid], dim=1)
            scores = torch.matmul(q_chunk, keys.transpose(1, 2)) * scale
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
            row_max = torch.maximum(scores.max(dim=-1).values, sinks_cpu[None, :])
            probs = torch.exp(scores - row_max[:, :, None])
            denom = probs.sum(dim=-1) + torch.exp(sinks_cpu[None, :] - row_max)
            result = torch.matmul(probs, keys) / denom[:, :, None]
            out[q_start + row_start : q_start + row_end] = result.to(out.dtype)
    return out


@lru_cache(maxsize=1)
def official_operator():
    """The vLLM-Ascend AscendC operator used as the reference."""
    if flaggems_vllm.vendor_name == "enflame":
        return _enflame_reference
    try:
        return torch.ops._C_ascend.npu_sparse_attn_sharedkv
    except AttributeError:
        pass
    try:
        import vllm_ascend.utils

        if not vllm_ascend.utils.enable_custom_op():
            return None
        return torch.ops._C_ascend.npu_sparse_attn_sharedkv
    except (ImportError, AttributeError):
        return None


@lru_cache(maxsize=1)
def metadata_operator():
    if flaggems_vllm.vendor_name == "enflame":

        def _metadata(**kwargs):
            return torch.zeros(
                1024, dtype=torch.int32, device=kwargs.get("device", "gcu")
            )

        return _metadata
    try:
        return torch.ops._C_ascend.npu_sparse_attn_sharedkv_metadata
    except AttributeError:
        pass
    try:
        import vllm_ascend.utils

        if not vllm_ascend.utils.enable_custom_op():
            return None
        return torch.ops._C_ascend.npu_sparse_attn_sharedkv_metadata
    except (ImportError, AttributeError):
        return None


def _paged_tensor(
    token_count: int,
    generator: torch.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    page_count = math.ceil(token_count / PAGE_SIZE)
    block_table = torch.randperm(
        page_count, generator=generator, dtype=torch.int32, device="cpu"
    ).view(1, page_count)
    kv = torch.rand(
        (page_count, PAGE_SIZE, KV_HEADS, HEAD_DIM),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    return (kv * 15 - 5).to(torch.bfloat16).to(device), block_table.to(device)


def make_inputs(
    case: SparseAttnSharedkvCase,
    device: str = "npu",
    metadata_op: Callable[..., torch.Tensor] | None = None,
) -> dict[str, object]:
    if metadata_op is None:
        metadata_op = metadata_operator()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    q = torch.rand(
        (case.q_len, Q_HEADS, HEAD_DIM),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    q = (q * 20 - 10).to(torch.bfloat16).to(device)
    ori_kv, ori_block_table = _paged_tensor(case.kv_len, generator, device)
    cu_seqlens_q = torch.tensor([0, case.q_len], dtype=torch.int32, device=device)
    seqused_kv = torch.tensor([case.kv_len], dtype=torch.int32, device=device)

    cmp_kv = cmp_block_table = cmp_sparse_indices = None
    if case.has_cmp:
        cmp_tokens = case.kv_len // case.cmp_ratio
        cmp_kv, cmp_block_table = _paged_tensor(cmp_tokens, generator, device)
        if case.has_sparse:
            indices = torch.full(
                (case.q_len, KV_HEADS, case.topk), -1, dtype=torch.int32, device="cpu"
            )
            for q_pos in range(case.q_len):
                visible = (
                    case.kv_len // case.cmp_ratio
                    if case.q_len == 1
                    else (q_pos + 1) // case.cmp_ratio
                )
                count = min(visible, case.topk)
                if count:
                    indices[q_pos, 0, :count] = torch.randperm(
                        visible, generator=generator, dtype=torch.int32, device="cpu"
                    )[:count]
            cmp_sparse_indices = indices.to(device)

    sinks = torch.rand(
        (Q_HEADS,), generator=generator, dtype=torch.float32, device="cpu"
    ).to(device)
    inputs = {
        "q": q,
        "ori_kv": ori_kv,
        "cmp_kv": cmp_kv,
        "cmp_sparse_indices": cmp_sparse_indices,
        "ori_block_table": ori_block_table,
        "cmp_block_table": cmp_block_table,
        "cu_seqlens_q": cu_seqlens_q,
        "seqused_kv": seqused_kv,
        "sinks": sinks,
        "softmax_scale": SOFTMAX_SCALE,
        "cmp_ratio": case.cmp_ratio,
        "ori_mask_mode": 4,
        "cmp_mask_mode": 3,
        "ori_win_left": 127,
        "ori_win_right": 0,
        "layout_q": "TND",
        "layout_kv": "PA_ND",
    }
    inputs["metadata"] = metadata_op(
        num_heads_q=Q_HEADS,
        num_heads_kv=KV_HEADS,
        head_dim=HEAD_DIM,
        cu_seqlens_q=cu_seqlens_q,
        seqused_kv=seqused_kv,
        batch_size=1,
        max_seqlen_q=case.q_len,
        max_seqlen_kv=case.kv_len,
        cmp_topk=case.topk,
        cmp_ratio=case.cmp_ratio,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_ND",
        has_ori_kv=True,
        has_cmp_kv=case.has_cmp,
        device=device,
    )
    return inputs


def output_tensor(value):
    return value[0] if isinstance(value, tuple) else value


def shape_label(case: SparseAttnSharedkvCase) -> str:
    return (
        f"{case.mode}/TND/BF16; Q=[{case.q_len},64,512], KV={case.kv_len}, "
        f"ratio={case.cmp_ratio}, topk={case.topk}"
    )
