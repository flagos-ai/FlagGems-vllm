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

"""Shared cases, fixtures, and references for dual-platform SparseAttnSharedKV.

Covers:
1. Ascend NPU: six validated DSV4 SparseAttnSharedKV shapes (SWA / CFA / SCFA
   decode & 8K prefill), vLLM-Ascend AscendC reference handles, and an
   independent FP64 CPU reference for ragged / generalized shapes.
2. Hygon DCU: seven core ``vllm-das`` FP8 584B decode & 8K prefill cases,
   FP8 584B UE8M0 fixture builders, and independent FP64 CPU references.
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

PREFILL_ROWS = (
    0,
    1,
    3,
    31,
    126,
    127,
    128,
    129,
    511,
    512,
    1023,
    2047,
    4095,
    6143,
    8191,
)


# ---------------------------------------------------------------------------
# Ascend NPU validated cases & input builders
# ---------------------------------------------------------------------------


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
    inputs: dict[str, object] = {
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
    if metadata_op is not None:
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
    else:
        inputs["metadata"] = None
    return inputs


def output_tensor(value):
    return value[0] if isinstance(value, tuple) else value


def shape_label(case: SparseAttnSharedkvCase) -> str:
    return (
        f"{case.mode}/TND/BF16; Q=[{case.q_len},64,512], KV={case.kv_len}, "
        f"ratio={case.cmp_ratio}, topk={case.topk}"
    )


def ascend_reference_attention(
    q: torch.Tensor,
    ori_kv: torch.Tensor,
    ori_block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_kv: torch.Tensor,
    sinks: torch.Tensor,
    softmax_scale: float = 0.0,
    cmp_kv: torch.Tensor | None = None,
    cmp_block_table: torch.Tensor | None = None,
    cmp_sparse_indices: torch.Tensor | None = None,
    cmp_ratio: int = 0,
    rows: list[int] | None = None,
) -> torch.Tensor:
    """Independent FP64 CPU reference for Ascend TND / PA_ND SparseAttnSharedKV."""
    q_c = q.cpu()
    ori_c = ori_kv.cpu()
    ori_bt = ori_block_table.cpu()
    cu_q = cu_seqlens_q.cpu().tolist()
    kv_lens = seqused_kv.cpu().tolist()
    sinks_c = sinks.cpu().double()
    cmp_c = None if cmp_kv is None else cmp_kv.cpu()
    cmp_bt = None if cmp_block_table is None else cmp_block_table.cpu()
    sp_c = None if cmp_sparse_indices is None else cmp_sparse_indices.cpu()
    scale = HEAD_DIM**-0.5 if softmax_scale in (None, 0, 0.0) else float(softmax_scale)
    batch = len(kv_lens)
    sel_rows = list(range(q_c.shape[0])) if rows is None else list(rows)
    out = torch.zeros((len(sel_rows), Q_HEADS, HEAD_DIM), dtype=torch.float64)

    for oi, r in enumerate(sel_rows):
        b = next((i for i in range(batch) if cu_q[i] <= r < cu_q[i + 1]), None)
        if b is None:
            continue
        bs_q, be_q, bl_len = cu_q[b], cu_q[b + 1], kv_lens[b]
        if bs_q < 0 or bl_len < (be_q - bs_q) or bl_len > ori_bt.shape[1] * PAGE_SIZE:
            continue
        vis = bl_len - be_q + r + 1
        vecs = []
        for tok in range(max(0, vis - PAGE_SIZE), vis):
            lp, off = divmod(tok, PAGE_SIZE)
            if lp < ori_bt.shape[1]:
                pg = int(ori_bt[b, lp])
                if 0 <= pg < ori_c.shape[0]:
                    vecs.append(ori_c[pg, off, 0].double())
        if cmp_c is not None and cmp_bt is not None and cmp_ratio > 1:
            c_lim = min(vis // cmp_ratio, cmp_bt.shape[1] * PAGE_SIZE)
            c_toks = range(c_lim) if sp_c is None else sp_c[r, 0].tolist()
            for tok in c_toks:
                if 0 <= tok < c_lim:
                    lp, off = divmod(tok, PAGE_SIZE)
                    if lp < cmp_bt.shape[1]:
                        pg = int(cmp_bt[b, lp])
                        if 0 <= pg < cmp_c.shape[0]:
                            vecs.append(cmp_c[pg, off, 0].double())
        if not vecs:
            continue
        kv = torch.stack(vecs)
        logits = (q_c[r].double() @ kv.T) * scale
        denom = torch.logaddexp(torch.logsumexp(logits, dim=-1), sinks_c)
        out[oi] = torch.exp(logits - denom[:, None]) @ kv
    return out.to(q_c.dtype)


# ---------------------------------------------------------------------------
# Hygon DCU vLLM-DAS cases, FP8 584B fixtures, FP64 references, and baselines
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HygonSparseAttnCase:
    name: str
    mode: str
    phase: str
    heads: int
    batch: int


HYGON_BENCH_CASES = (
    HygonSparseAttnCase("swa_decode_h64_b32", "swa", "decode", 64, 32),
    HygonSparseAttnCase("c128a_decode_h64_b32", "c128a", "decode", 64, 32),
    HygonSparseAttnCase("c4a_decode_h64_b32", "c4a", "decode", 64, 32),
    HygonSparseAttnCase("swa_prefill_h64_8k", "swa", "prefill", 64, 1),
    HygonSparseAttnCase("swa_prefill_h16_8k", "swa", "prefill", 16, 1),
    HygonSparseAttnCase("c128a_prefill_h16_8k", "c128a", "prefill", 16, 1),
    HygonSparseAttnCase("c4a_prefill_h16_8k", "c4a", "prefill", 16, 1),
)


def make_fp8_584(bf16_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[P, bs, 512]`` BF16 cache into DS-MLA 584B UE8M0 uint8 + exact dequantized BF16."""
    P, bs, _ = bf16_cache.shape
    raw = torch.zeros((P, bs, 584), dtype=torch.uint8, device=bf16_cache.device)
    raw2d = raw.view(P, -1)
    tok = raw2d[:, : bs * 576].view(P, bs, 576)
    sc = torch.zeros((P, bs, 8), dtype=torch.uint8, device=bf16_cache.device)
    deq = torch.empty_like(bf16_cache)
    for ch in range(7):
        blk = bf16_cache[:, :, ch * 64 : (ch + 1) * 64].float()
        amax = blk.abs().amax(dim=-1).clamp_min(1e-12)
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
        sc_u8 = (exp + 127).to(torch.uint8)
        sc[:, :, ch] = sc_u8
        sf = torch.exp2(sc_u8.float() - 127.0)
        q8 = (blk / sf.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        tok[:, :, ch * 64 : (ch + 1) * 64] = q8.view(torch.uint8)
        deq[:, :, ch * 64 : (ch + 1) * 64] = (q8.float() * sf.unsqueeze(-1)).to(
            torch.bfloat16
        )
    rope = bf16_cache[:, :, 448:].contiguous()
    tok[:, :, 448:] = rope.view(torch.uint8)
    deq[:, :, 448:] = rope
    raw2d[:, bs * 576 :] = sc.reshape(P, -1)
    return raw, deq


def build_ragged_csr(
    dense: torch.Tensor, lens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert dense ``[T, W]`` indices + ``[T]`` lengths into CSR ``(ragged_indices, ragged_indptr)``."""
    parts, indptr = [], [0]
    for r in range(dense.shape[0]):
        n = int(min(int(lens[r]), dense.shape[1]))
        parts.append(dense[r, :n])
        indptr.append(indptr[-1] + n)
    rag = (
        torch.cat(parts)
        if parts and sum(p.numel() for p in parts) > 0
        else torch.empty((0,), dtype=torch.int32, device=dense.device)
    )
    return rag.to(torch.int32), torch.tensor(
        indptr, dtype=torch.int32, device=dense.device
    )


def ref_attention_rows(
    q: torch.Tensor,
    kv_lists: list[torch.Tensor | None],
    scale: float,
    attn_sink: torch.Tensor | None,
    empty_lse: float = float("-inf"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP64 reference computing ``(out, max_logits_nat, lse_nat)`` for per-row KV lists."""
    T, H, D = q.shape
    out = torch.zeros((T, H, D), dtype=torch.float64)
    mx = torch.full((T, H), float("-inf"), dtype=torch.float64)
    lse = torch.full((T, H), empty_lse, dtype=torch.float64)
    sink = None if attn_sink is None else attn_sink[:H].double().cpu()
    q64 = q.double().cpu()
    for t in range(T):
        kv = kv_lists[t]
        if kv is None or kv.shape[0] == 0:
            continue
        kv64 = torch.nan_to_num(kv.double().cpu(), nan=0.0)
        sc = (q64[t] @ kv64.T) * scale
        m_kv = sc.max(dim=-1).values
        e_kv = torch.exp(sc - m_kv[:, None])
        s_kv = e_kv.sum(dim=-1)
        mx[t] = m_kv
        lse[t] = m_kv + torch.log(s_kv)
        if sink is not None:
            m_all = torch.maximum(m_kv, sink)
            e_all = torch.exp(sc - m_all[:, None])
            denom = e_all.sum(dim=-1) + torch.exp(sink - m_all)
            out[t] = (e_all / denom[:, None]) @ kv64
        else:
            out[t] = (e_kv / s_kv[:, None]) @ kv64
    return out.to(q.dtype), mx.float(), lse.float()


def ref_decode(
    q, swa_deq, ext_deq, swa_idx, swa_len, ext_idx, ext_len, scale, attn_sink
) -> tuple[torch.Tensor, torch.Tensor]:
    swa_flat = swa_deq.reshape(-1, 512).cpu()
    ext_flat = None if ext_deq is None else ext_deq.reshape(-1, 512).cpu()
    kv_lists = []
    for t in range(q.shape[0]):
        vecs = []
        sl = min(int(swa_len[t]), swa_idx.shape[-1])
        for slot in swa_idx[t, :sl].tolist():
            if 0 <= slot < swa_flat.shape[0]:
                vecs.append(swa_flat[slot])
        if ext_flat is not None and ext_idx is not None:
            el = min(int(ext_len[t]), ext_idx.shape[-1])
            for slot in ext_idx[t, :el].tolist():
                if 0 <= slot < ext_flat.shape[0]:
                    vecs.append(ext_flat[slot])
        kv_lists.append(torch.stack(vecs) if vecs else None)
    out, _, lse = ref_attention_rows(
        q, kv_lists, scale, attn_sink, empty_lse=float("-inf")
    )
    return out, lse


def ref_prefill_gathered(q, kv, indices, topk_length, scale, attn_sink):
    kv2 = kv.squeeze(1).cpu() if kv.ndim == 3 else kv.cpu()
    idx2 = indices.reshape(q.shape[0], -1).cpu()
    kv_lists = []
    for t in range(q.shape[0]):
        n = (
            idx2.shape[1]
            if topk_length is None
            else min(int(topk_length[t]), idx2.shape[1])
        )
        vecs = [kv2[s] for s in idx2[t, :n].tolist() if 0 <= s < kv2.shape[0]]
        kv_lists.append(torch.stack(vecs) if vecs else None)
    return ref_attention_rows(q, kv_lists, scale, attn_sink, empty_lse=float("inf"))


def ref_prefill_paged(
    q,
    swa_deq,
    swa_bt,
    swa_bs,
    qsl,
    seq_lens,
    scale,
    attn_sink,
    cmp_deq=None,
    cmp_bt=None,
    cmp_bs=0,
    topk=None,
    ratio=1,
    window_size=128,
    rows=None,
) -> torch.Tensor:
    qsl_l = qsl.cpu().tolist()
    base = qsl_l[0]
    sl_l = seq_lens.cpu().tolist()
    swa_bt_c = swa_bt.cpu()
    swa_c = swa_deq.cpu()
    cmp_bt_c = None if cmp_bt is None else cmp_bt.cpu()
    cmp_c = None if cmp_deq is None else cmp_deq.cpu()
    topk_c = None if topk is None else topk.reshape(q.shape[0], -1).cpu()
    sel_rows = list(range(q.shape[0])) if rows is None else list(rows)
    kv_lists = []
    for r in sel_rows:
        b = next(
            (
                i
                for i in range(len(sl_l))
                if (qsl_l[i] - base) <= r < (qsl_l[i + 1] - base)
            ),
            None,
        )
        if b is None:
            kv_lists.append(None)
            continue
        bs_q, be_q = qsl_l[b] - base, qsl_l[b + 1] - base
        bl = sl_l[b]
        if bs_q < 0 or bl < (be_q - bs_q) or bl > swa_bt_c.shape[1] * swa_bs:
            kv_lists.append(None)
            continue
        vis = bl - be_q + r + 1
        vecs = []
        for tok in range(max(0, vis - window_size), vis):
            lp, off = divmod(tok, swa_bs)
            if lp < swa_bt_c.shape[1]:
                pb = int(swa_bt_c[b, lp])
                if 0 <= pb < swa_c.shape[0]:
                    vecs.append(swa_c[pb, off])
        if ratio > 1 and cmp_c is not None and cmp_bt_c is not None:
            lim = min(vis // ratio, cmp_bt_c.shape[1] * cmp_bs)
            c_toks = range(lim) if topk_c is None else topk_c[r].tolist()
            for tok in c_toks:
                if 0 <= tok < lim:
                    lp, off = divmod(tok, cmp_bs)
                    if lp < cmp_bt_c.shape[1]:
                        pb = int(cmp_bt_c[b, lp])
                        if 0 <= pb < cmp_c.shape[0]:
                            vecs.append(cmp_c[pb, off])
        kv_lists.append(torch.stack(vecs) if vecs else None)
    out, _, _ = ref_attention_rows(q[sel_rows], kv_lists, scale, attn_sink)
    return out


def make_hygon_bench_inputs(
    case: HygonSparseAttnCase, device: str = "cuda", seed: int = 0
) -> dict[str, object]:
    """Construct reproducible FP8 584B + BF16 Q tensors for one Hygon benchmark case."""
    torch.manual_seed(seed)
    scale = 512**-0.5
    if case.phase == "decode":
        B, H = case.batch, case.heads
        ek = {"swa": 0, "c128a": 64, "c4a": 512}[case.mode]
        swa_bf16 = (
            torch.randn((256, 64, 512), dtype=torch.bfloat16, device=device) * 0.5
        )
        ext_bf16 = (
            torch.randn((256, 64, 512), dtype=torch.bfloat16, device=device) * 0.5
        )
        swa_c, _ = make_fp8_584(swa_bf16)
        ext_c, _ = make_fp8_584(ext_bf16)
        q = torch.randn((B, H, 512), dtype=torch.bfloat16, device=device) * 0.5
        sink = torch.randn((H,), dtype=torch.float32, device=device)
        sidx = torch.randint(0, 256 * 64, (B, 128), dtype=torch.int32, device=device)
        slen = torch.full((B,), 128, dtype=torch.int32, device=device)
        eidx = torch.randint(
            0, 256 * 64, (B, max(ek, 1)), dtype=torch.int32, device=device
        )
        elen = torch.full((B,), ek, dtype=torch.int32, device=device)
        return {
            "case": case,
            "q": q,
            "swa_c": swa_c,
            "ext_c": ext_c,
            "sidx": sidx,
            "slen": slen,
            "eidx": eidx,
            "elen": elen,
            "ek": ek,
            "sink": sink,
            "scale": scale,
            "out_b": torch.empty_like(q),
            "out_v": torch.empty_like(q),
        }

    T, H = 8192, case.heads
    ratio, topk, cbs = {
        "swa": (1, 0, 64),
        "c128a": (128, 64, 2),
        "c4a": (4, 512, 64),
    }[case.mode]
    swa_bf16 = (
        torch.randn((T // 64, 64, 512), dtype=torch.bfloat16, device=device) * 0.5
    )
    swa_c, _ = make_fp8_584(swa_bf16)
    swa_bt = torch.arange(T // 64, dtype=torch.int32, device=device).unsqueeze(0)
    q = torch.randn((T, H, 512), dtype=torch.bfloat16, device=device) * 0.5
    sink = torch.randn((H,), dtype=torch.float32, device=device)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=device)
    sl = torch.tensor([T], dtype=torch.int32, device=device)
    if ratio > 1:
        n_cmp = T // ratio
        n_blks = max(n_cmp // cbs, 1)
        cmp_bf16 = (
            torch.randn((n_blks, cbs, 512), dtype=torch.bfloat16, device=device) * 0.5
        )
        cmp_c, _ = make_fp8_584(cmp_bf16)
        cmp_bt = torch.arange(n_blks, dtype=torch.int32, device=device).unsqueeze(0)
        if ratio == 4:
            lim = (
                torch.arange(1, T + 1, device=device, dtype=torch.int32) // ratio
            ).unsqueeze(1)
            cols = torch.arange(topk, device=device, dtype=torch.int32).unsqueeze(0)
            raw = torch.randint(0, n_cmp, (T, topk), dtype=torch.int32, device=device)
            tidx = torch.where(cols < lim, raw % lim.clamp(min=1), -1).to(torch.int32)
        else:
            tidx = (
                torch.arange(topk, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .expand(T, topk)
                .contiguous()
            )
    else:
        cmp_c = cmp_bt = None
        tidx = torch.zeros((T, 1), dtype=torch.int32, device=device)
    N = 0 if ratio <= 1 else (T + ratio - 1) // ratio
    M = N + 128 + T
    kv_ws = torch.empty((1, M, 512), dtype=torch.bfloat16, device=device)
    if H != 64:
        qp = q.new_zeros((T, 64, 512))
        sp = sink.new_zeros((64,))
    else:
        qp, sp = q, sink
    return {
        "case": case,
        "q": q,
        "swa_c": swa_c,
        "swa_bt": swa_bt,
        "cmp_c": cmp_c,
        "cmp_bt": cmp_bt,
        "cbs": cbs,
        "tidx": tidx,
        "ratio": ratio,
        "topk": topk,
        "qsl": qsl,
        "sl": sl,
        "sink": sink,
        "scale": scale,
        "N": N,
        "M": M,
        "kv_ws": kv_ws,
        "qp": qp,
        "sp": sp,
        "out_b": torch.empty_like(q),
        "out_v": torch.empty_like(q),
    }
