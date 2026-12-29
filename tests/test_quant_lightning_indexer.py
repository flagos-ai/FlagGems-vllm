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

"""Reference implementations and accuracy tests for dual-platform Quant LightningIndexer."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import torch

import flaggems_vllm
from tests import conftest as test_config

_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
_IS_HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()
_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"
_IS_DUAL_VENDOR = _IS_ASCEND or _IS_HYGON

if _IS_ASCEND:
    try:
        from vllm_ascend.utils import enable_custom_op as _enable_vllm_ascend_custom_op

        _enable_vllm_ascend_custom_op()
        importlib.import_module("vllm_ascend.ops")
    except Exception:
        pass

_HAS_VLLM_ASCEND_NATIVE = (
    _IS_ASCEND
    and hasattr(torch.ops, "_C_ascend")
    and hasattr(torch.ops._C_ascend, "npu_vllm_quant_lightning_indexer")
    and hasattr(torch.ops._C_ascend, "npu_vllm_quant_lightning_indexer_metadata")
)


def has_ascend_native_baseline() -> bool:
    """Return True when vllm-ascend native AscendC indexer ops are available."""
    return _HAS_VLLM_ASCEND_NATIVE


def _build_base_cases() -> list[dict[str, Any]]:
    core: list[dict[str, Any]] = [
        dict(
            id="R1",
            scene="short prefill",
            query_t=1,
            source_q_lengths=[8],
            local_q_lengths=[1],
            key_lengths=[8],
        ),
        dict(
            id="R2",
            scene="128 prefill",
            query_t=16,
            source_q_lengths=[128],
            local_q_lengths=[16],
            key_lengths=[128],
        ),
        dict(
            id="R3",
            scene="2048 prefill",
            query_t=256,
            source_q_lengths=[2048],
            local_q_lengths=[256],
            key_lengths=[2048],
        ),
        dict(
            id="R4",
            scene="8192 prefill",
            query_t=1024,
            source_q_lengths=[8192],
            local_q_lengths=[1024],
            key_lengths=[8192],
        ),
        dict(
            id="R5",
            scene="single MTP decode K=130",
            query_t=1,
            source_q_lengths=[2, 4, 6, 8],
            local_q_lengths=[1, 0, 0, 0],
            key_lengths=[130, 0, 0, 0],
        ),
        dict(
            id="R6",
            scene="single MTP decode K=2050",
            query_t=1,
            source_q_lengths=[2, 4, 6, 8],
            local_q_lengths=[1, 0, 0, 0],
            key_lengths=[2050, 0, 0, 0],
        ),
        dict(
            id="R7",
            scene="single MTP decode K=8194",
            query_t=1,
            source_q_lengths=[2, 4, 6, 8],
            local_q_lengths=[1, 0, 0, 0],
            key_lengths=[8194, 0, 0, 0],
        ),
        dict(
            id="R8",
            scene="B3 chunked prefill",
            query_t=33,
            source_q_lengths=[2, 130, 258],
            local_q_lengths=[1, 16, 16],
            key_lengths=[130, 128, 128],
        ),
        dict(
            id="R9",
            scene="B8 chunked prefill",
            query_t=81,
            source_q_lengths=[2, 4, 6, 134, 262, 390, 518, 646],
            local_q_lengths=[1, 0, 0, 16, 16, 16, 16, 16],
            key_lengths=[132, 130, 130, 128, 128, 128, 128, 128],
        ),
        dict(
            id="R10",
            scene="B8 decode all valid",
            query_t=2,
            source_q_lengths=[2, 4, 6, 8, 10, 12, 14, 16],
            local_q_lengths=[1, 1, 0, 0, 0, 0, 0, 0],
            key_lengths=[134, 132, 132, 130, 130, 130, 130, 130],
        ),
        dict(
            id="R11",
            scene="B8 decode partially valid",
            query_t=2,
            source_q_lengths=[2, 4, 6, 8, 10, 12, 14, 16],
            local_q_lengths=[1, 1, 0, 0, 0, 0, 0, 0],
            key_lengths=[136, 136, 136, 136, 136, 0, 0, 0],
        ),
        dict(
            id="R12",
            scene="single decode with mixed short and long requests",
            query_t=1,
            source_q_lengths=[1, 0],
            local_q_lengths=[1, 0],
            key_lengths=[130, 2050],
        ),
    ]
    boundaries: list[dict[str, Any]] = [
        dict(
            id="B_zero_raw",
            query_t=3,
            source_q_lengths=[3],
            local_q_lengths=[3],
            key_lengths=[0],
        ),
        dict(
            id="B_cmp_tail",
            query_t=5,
            source_q_lengths=[5],
            local_q_lengths=[5],
            key_lengths=[2055],
        ),
        dict(
            id="B_exact512",
            query_t=2,
            source_q_lengths=[2],
            local_q_lengths=[2],
            key_lengths=[2048],
        ),
        dict(
            id="B_first513",
            query_t=1,
            source_q_lengths=[1],
            local_q_lengths=[1],
            key_lengths=[2052],
        ),
        dict(
            id="B_empty_request",
            query_t=5,
            source_q_lengths=[0, 3, 3, 5],
            local_q_lengths=[0, 3, 0, 2],
            key_lengths=[1024, 2055, 8194, 3],
        ),
        dict(
            id="B_int8",
            query_t=3,
            source_q_lengths=[3],
            local_q_lengths=[3],
            key_lengths=[4099],
            full_int8=True,
        ),
        dict(
            id="B_int8_aligned",
            query_t=4,
            source_q_lengths=[4],
            local_q_lengths=[4],
            key_lengths=[4099],
            full_int8=True,
        ),
        dict(
            id="B_signed_weight",
            query_t=3,
            source_q_lengths=[3],
            local_q_lengths=[3],
            key_lengths=[4099],
            full_int8=True,
            signed_weights=True,
        ),
        dict(
            id="B_contiguous",
            query_t=2,
            source_q_lengths=[2],
            local_q_lengths=[2],
            key_lengths=[4099],
            layout="contiguous",
        ),
        dict(
            id="B_inner_stride",
            query_t=2,
            source_q_lengths=[2],
            local_q_lengths=[2],
            key_lengths=[4099],
            layout="inner_stride",
            cpu_only=True,
        ),
        dict(
            id="B_sort_fallback",
            query_t=2,
            source_q_lengths=[2],
            local_q_lengths=[2],
            key_lengths=[16392],
        ),
        dict(
            id="B_empty_query",
            query_t=0,
            source_q_lengths=[0],
            local_q_lengths=[0],
            key_lengths=[0],
            cpu_only=True,
        ),
        dict(
            id="B_signed_packed",
            query_t=8,
            source_q_lengths=[8],
            local_q_lengths=[8],
            key_lengths=[4103],
            full_int8=True,
            signed_weights=True,
        ),
        dict(
            id="B_packed_multi",
            query_t=12,
            source_q_lengths=[4, 4, 12],
            local_q_lengths=[4, 0, 8],
            key_lengths=[2055, 8194, 4099],
            full_int8=True,
        ),
        dict(
            id="B_fullrange_prefill",
            query_t=128,
            source_q_lengths=[128],
            local_q_lengths=[128],
            key_lengths=[8199],
            full_int8=True,
            signed_weights=True,
        ),
        dict(
            id="B_packed_cross512",
            query_t=8,
            source_q_lengths=[8],
            local_q_lengths=[8],
            key_lengths=[2056],
            full_int8=True,
            signed_weights=True,
        ),
        dict(
            id="B_wide_packed_multi",
            query_t=24,
            source_q_lengths=[8, 8, 24],
            local_q_lengths=[8, 0, 16],
            key_lengths=[2056, 8194, 4103],
            full_int8=True,
            signed_weights=True,
        ),
        dict(
            id="B_wide_cache_multi",
            query_t=64,
            source_q_lengths=[16, 16, 64],
            local_q_lengths=[16, 0, 48],
            key_lengths=[2056, 16392, 8199],
            full_int8=True,
            signed_weights=True,
        ),
    ]
    return core + boundaries


def _build_model_matrix(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build the 30-case serving matrix alternating DeepSeek-V4-Flash and GLM5-Next."""
    overrides = {
        "R1": ([1], [8192], "decode"),
        "R2": ([16], [4096], "chunked prefill"),
        "R3": ([256], [16384], "chunked prefill"),
        "R4": ([1024], [32768], "chunked prefill"),
        "R5": ([1, 0, 0, 0], [4096, 0, 0, 0], "MTP decode"),
        "R6": ([1, 0, 0, 0], [32768, 0, 0, 0], "MTP decode"),
        "R7": ([1, 0, 0, 0], [131072, 0, 0, 0], "long-context decode"),
        "R8": ([1, 16, 16], [4096, 8192, 16384], "mixed chunked prefill"),
        "R9": (
            [1, 0, 0, 16, 16, 16, 16, 16],
            [8192, 0, 0, 4096, 8192, 16384, 32768, 65536],
            "mixed chunked prefill",
        ),
        "R10": (
            [1, 1, 0, 0, 0, 0, 0, 0],
            [16384, 32768, 0, 0, 0, 0, 0, 0],
            "batched decode",
        ),
        "R11": (
            [1, 1, 0, 0, 0, 0, 0, 0],
            [65536, 131072, 0, 0, 0, 0, 0, 0],
            "long-context decode",
        ),
    }
    extended = {
        "B_int8": 1024,
        "B_int8_aligned": 2048,
        "B_signed_weight": 256,
        "B_contiguous": 128,
    }
    output: dict[str, dict[str, Any]] = {}
    for idx, original in enumerate(cases):
        case = dict(original)
        if case["id"] in overrides:
            local, keys, scene = overrides[case["id"]]
            case.update(
                local_q_lengths=local,
                key_lengths=keys,
                query_t=sum(local),
                scene=scene,
            )
        glm = idx % 2 == 1
        case.update(
            heads=32 if glm else 64,
            sparse_count=512,
            model="GLM5-Next / GLM-5.3-Flash" if glm else "DeepSeek-V4-Flash INT8",
            output_kind="tokens" if glm else "compressed",
        )
        if case["id"] in extended:
            case.update(
                sparse_count=extended[case["id"]],
                output_kind="compressed",
                model=None,
            )
            if case["id"] in ("B_int8", "B_int8_aligned"):
                case["key_lengths"] = [8199 if case["id"] == "B_int8" else 32771]
        case["token_topk"] = case["sparse_count"] * 4
        output[case["id"]] = case
    return output


def _build_qualification_cases() -> dict[str, dict[str, Any]]:
    """Boundary cases on both sides of the selector thresholds plus an R4-adjacent shape."""
    cases: dict[str, dict[str, Any]] = {}
    for key_count in (128, 129, 2560, 2561, 8192, 8193):
        cid = f"B_dispatch_k{key_count}"
        cases[cid] = dict(
            id=cid,
            query_t=3,
            source_q_lengths=[3],
            local_q_lengths=[3],
            key_lengths=[4 * key_count],
            heads=64,
            sparse_count=512,
            output_kind="compressed",
        )
    cases["B_r4_adjacent_t1020"] = dict(
        id="B_r4_adjacent_t1020",
        query_t=1020,
        source_q_lengths=[8192],
        local_q_lengths=[1020],
        key_lengths=[32768],
        heads=32,
        sparse_count=512,
        output_kind="tokens",
    )
    return cases


CASES_30 = _build_model_matrix(_build_base_cases())
QUALIFICATION_CASES = _build_qualification_cases()
ALL_CASES = {**CASES_30, **QUALIFICATION_CASES}

QUICK_CASE_IDS = {
    "R1",
    "R2",
    "R5",
    "R6",
    "R7",
    "R8",
    "R11",
    "B_zero_raw",
    "B_cmp_tail",
    "B_int8",
    "B_int8_aligned",
    "B_signed_weight",
    "B_contiguous",
    "B_empty_query",
}


def make_case_inputs(
    case: dict[str, Any],
    device: str | torch.device,
    seed: int = 20260915,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t, h, d = case["query_t"], case.get("heads", 64), 128
    lengths = case["key_lengths"]
    used = sum((max(x, 0) + 511) // 512 for x in lengths)
    p = case.get("num_pages", 4422 if case["id"].startswith("R") else max(used + 3, 4))
    g = torch.Generator().manual_seed(seed + 1)
    full_int8 = case.get("full_int8", False)
    q = torch.randint(
        -128 if full_int8 else -8,
        128 if full_int8 else 9,
        (t, h, d),
        dtype=torch.int8,
        generator=g,
    )
    k = torch.randint(
        -128 if full_int8 else -8,
        128 if full_int8 else 9,
        (p, 128, 1, d),
        dtype=torch.int8,
        generator=torch.Generator().manual_seed(seed + 100),
    )
    w = (torch.rand((t, h), generator=g) * 0.99 + 0.01).half()
    if case.get("signed_weights"):
        w[:, ::2] = -w[:, ::2]
    qs = (torch.rand((t, h), generator=g) * 0.09 + 0.01).half()
    ks = (
        torch.rand((p, 128, 1), generator=torch.Generator().manual_seed(seed + 101))
        * 0.09
        + 0.01
    ).half()
    table_width = case.get(
        "table_width", max(260, max((max(x, 0) + 511) // 512 for x in lengths))
    )
    table = torch.zeros((len(lengths), table_width), dtype=torch.int32)
    if case.get("allow_duplicate_pages"):
        for b, length in enumerate(lengths):
            n = (max(length, 0) + 511) // 512
            if n:
                table[b, :n] = torch.randint(0, p, (n,), dtype=torch.int32, generator=g)
    else:
        pages = torch.randperm(p, generator=g)
        offset = 0
        for b, length in enumerate(lengths):
            n = (max(length, 0) + 511) // 512
            table[b, :n] = pages[offset : offset + n].int()
            offset += n
    end = 0
    ends = []
    for n in case["local_q_lengths"]:
        end += n
        ends.append(end)
    if end != t:
        raise ValueError("case local lengths must sum to T")

    cpu: dict[str, Any] = dict(
        query=q,
        key=k,
        weights=w,
        query_dequant_scale=qs,
        key_dequant_scale=ks,
        actual_seq_lengths_query=torch.tensor(ends, dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor(lengths, dtype=torch.int32),
        block_table=table,
        metadata=torch.zeros(1024, dtype=torch.int32),
    )
    padded = case.get("layout", "padded") == "padded"
    strides = {
        "query": (h * 128, 128, 1),
        "key": (16640, 128, 128, 1),
        "weights": (h, 1),
        "query_dequant_scale": (h, 1),
        "key_dequant_scale": (8320, 1, 1),
    }
    if case.get("layout") == "inner_stride":
        strides.update(
            query=(h * 256 + 256, 256, 2),
            key=(33024, 256, 256, 2),
            weights=(h * 2 + 2, 2),
            query_dequant_scale=(h * 2 + 4, 2),
            key_dequant_scale=(300, 2, 2),
        )
        padded = True
    inputs: dict[str, Any] = {}
    for name, source in cpu.items():
        if name in strides and padded:
            target = torch.empty_strided(
                source.shape, strides[name], dtype=source.dtype, device=device
            )
            target.copy_(source)
            inputs[name] = target
        else:
            inputs[name] = source.to(device)
    inputs["sparse_count"] = cpu["sparse_count"] = case.get("sparse_count", 512)
    return inputs, cpu


def expand_pooled_groups_to_topk(
    group_ids: torch.Tensor,
    group_valid: torch.Tensor,
    topk: int,
    pool_size: int = 4,
) -> torch.Tensor:
    """Expand selected compressed pool indices to token indices."""
    assert topk % pool_size == 0
    device = group_ids.device
    offsets = torch.arange(pool_size, device=device, dtype=torch.int64)
    token_ids = (group_ids.to(torch.int64).unsqueeze(-1) * pool_size + offsets).reshape(
        group_ids.shape[0], topk
    )
    valid = (
        group_valid.unsqueeze(-1)
        .expand(-1, -1, pool_size)
        .reshape(group_ids.shape[0], topk)
    )
    output = token_ids.to(torch.int32)
    return torch.where(valid, output, torch.full_like(output, -1))


def append_kpool_tail_to_topk(
    topk_result: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_lens: torch.Tensor,
    pool_size: int = 4,
) -> torch.Tensor:
    """Append incomplete non-pooled tail tokens after selected expanded pools."""
    rows, n_cols = topk_result.shape
    out_cols = n_cols + pool_size - 1
    device = topk_result.device
    cols = torch.arange(out_cols, device=device, dtype=torch.int64).unsqueeze(0)
    seq_lens = seq_lens.to(device=device, dtype=torch.int64).reshape(rows, 1)
    pool_lens = pool_lens.to(device=device, dtype=torch.int64).reshape(rows, 1)

    history_len = (pool_lens * pool_size).clamp(max=n_cols)
    history_mask = cols < history_len
    safe_history_cols = cols.clamp(min=0, max=max(n_cols - 1, 0)).expand(rows, -1)
    history_value = torch.gather(topk_result, dim=1, index=safe_history_cols)
    out = torch.where(
        history_mask,
        history_value,
        torch.full((rows, out_cols), -1, dtype=topk_result.dtype, device=device),
    )

    tail_offset = cols - history_len
    tail_count = seq_lens % pool_size
    tail_mask = (tail_offset >= 0) & (tail_offset < tail_count)
    tail_raw = (pool_lens * pool_size + tail_offset).to(dtype=topk_result.dtype)
    return torch.where(tail_mask, tail_raw, out)


def row_lengths(
    inputs: dict[str, Any], case: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = inputs["query"].device
    seq = []
    for qlen, raw in zip(case["local_q_lengths"], case["key_lengths"]):
        seq.append(
            (torch.arange(qlen, dtype=torch.int32, device=dev) + raw - qlen + 1).clamp(
                min=0
            )
        )
    raw_t = torch.cat(seq) if seq else torch.empty(0, dtype=torch.int32, device=dev)
    return raw_t, torch.div(raw_t, 4, rounding_mode="floor")


def adapt_output(
    result: tuple[torch.Tensor, torch.Tensor],
    inputs: dict[str, Any],
    case: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    if case.get("output_kind", "compressed") == "compressed":
        return result
    raw_t, pool_lens = row_lengths(inputs, case)
    ids = result[0].squeeze(1)
    expanded = expand_pooled_groups_to_topk(
        ids, ids >= 0, topk=ids.shape[1] * 4, pool_size=4
    )
    full = append_kpool_tail_to_topk(expanded, raw_t, pool_lens, pool_size=4)
    return full.unsqueeze(1), result[1]


def candidate_call(
    inputs: dict[str, Any], case: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    if inputs["query"].device.type == "cuda" and case.get("output_kind") == "tokens":
        return flaggems_vllm.quant_lightning_indexer(**inputs, expand_tokens=True)
    return adapt_output(flaggems_vllm.quant_lightning_indexer(**inputs), inputs, case)


def portable_reference(
    inputs: dict[str, Any],
    local_lengths: list[int],
    key_lengths: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent arithmetic reference matching AscendC INT8+DEQF16 semantics."""
    q, k = inputs["query"], inputs["key"]
    w = inputs["weights"]
    qs = inputs["query_dequant_scale"]
    ks = inputs["key_dequant_scale"]
    table = inputs["block_table"]
    keep = inputs.get("sparse_count", 512)
    heads = q.shape[1]
    result = torch.full((q.shape[0], 1, keep), -1, dtype=torch.int32, device=q.device)
    start = 0
    for b, (qlen, raw) in enumerate(zip(local_lengths, key_lengths)):
        max_k = max(raw, 0) // 4
        if not qlen:
            continue
        if max_k <= keep:
            ids = torch.arange(keep, device=q.device, dtype=torch.int32)
            rows = torch.arange(qlen, device=q.device)
            valid = torch.clamp(raw - qlen + rows + 1, min=0) // 4
            result[start : start + qlen, 0] = torch.where(
                ids[None, :] < valid[:, None], ids[None, :], -1
            )
        else:
            pages = (max_k + 127) // 128
            kt = k[table[b, :pages].long(), :, 0, :].reshape(-1, 128)[:max_k]
            if q.device.type == "cuda":
                pad = (-max_k) % 32
                if pad:
                    kt = torch.nn.functional.pad(kt, (0, 0, 0, pad))
            else:
                kt = kt.float()
            st = ks[table[b, :pages].long(), :, 0].reshape(-1)[:max_k].float()
            tile_rows = (
                32
                if q.device.type == "cpu"
                else max(1, (256 << 20) // (heads * kt.shape[0] * 4))
            )
            for lo in range(0, qlen, tile_rows):
                hi = min(lo + tile_rows, qlen)
                if q.device.type == "cuda":
                    qa = q[start + lo : start + hi].contiguous().view(-1, 128)
                    dots = torch._int_mm(qa, kt.t()).view(hi - lo, heads, -1)[
                        :, :, :max_k
                    ]
                else:
                    dots = torch.matmul(q[start + lo : start + hi].float(), kt.t())
                deq = (dots.relu() * (1 / 1024)).half().float()
                wq = (
                    (w[start + lo : start + hi] * qs[start + lo : start + hi])
                    .half()
                    .float()
                )
                score = (deq * wq[:, :, None]).sum(1) * st[None, :]
                cols = torch.arange(max_k, device=q.device)
                rows = torch.arange(lo, hi, device=q.device)
                valid = torch.clamp(raw - qlen + rows + 1, min=0) // 4
                score.masked_fill_(cols[None, :] >= valid[:, None], -torch.inf)
                ids = torch.topk(
                    score, keep, dim=-1, largest=True, sorted=False
                ).indices.int()
                take = torch.arange(keep, device=q.device)[None, :] < valid[:, None]
                result[start + lo : start + hi, 0] = torch.where(take, ids, -1)
        start += qlen
    return result, torch.empty(0, dtype=torch.float32, device=q.device)


def prepare_ascend_metadata(inputs: dict[str, Any], case: dict[str, Any]) -> None:
    """Populate Ascend native metadata tensor (using H=64 as required by 910B3 tiler)."""
    inputs["metadata"] = torch.ops._C_ascend.npu_vllm_quant_lightning_indexer_metadata(
        64,
        1,
        128,
        0,
        0,
        actual_seq_lengths_query=inputs["actual_seq_lengths_query"],
        actual_seq_lengths_key=inputs["actual_seq_lengths_key"],
        batch_size=len(case["key_lengths"]),
        max_seqlen_q=max(case["local_q_lengths"]),
        max_seqlen_k=max(case["key_lengths"]),
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=inputs.get("sparse_count", 512),
        sparse_mode=3,
        cmp_ratio=4,
        device=str(inputs["query"].device),
    )


# Ascend native baseline source provenance:
# - vllm-ascend native AscendC op: torch.ops._C_ascend.npu_vllm_quant_lightning_indexer
# - Aligned SGLang NPU wrapper (sgl-kernel-npu@60c6762119af841895ec6197af5adff3aa465b37):
#   https://github.com/sgl-project/sgl-kernel-npu/blob/60c6762119af841895ec6197af5adff3aa465b37/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/quant_lightning_indexer.py#L14  # noqa: E501
#   https://github.com/sgl-project/sgl-kernel-npu/blob/60c6762119af841895ec6197af5adff3aa465b37/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/indexer_utils.py#L121  # noqa: E501
# - SGLang NPU model caller (sglang@f8fd250dd8e2b00c6ee242403ee61fc2e5cbb4dc):
#   https://github.com/sgl-project/sglang/blob/f8fd250dd8e2b00c6ee242403ee61fc2e5cbb4dc/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L1193  # noqa: E501
def ascend_native_baseline(
    inputs: dict[str, Any], case: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call native AscendC npu_vllm_quant_lightning_indexer with H=32 pad & GLM adapter."""
    dense = inputs
    if case.get("layout") == "inner_stride":
        names = (
            "query",
            "key",
            "weights",
            "query_dequant_scale",
            "key_dequant_scale",
        )
        dense = {**inputs, **{n: inputs[n].contiguous() for n in names}}
    if dense["query"].shape[1] == 32:
        dense = {
            **dense,
            "query": torch.nn.functional.pad(dense["query"], (0, 0, 0, 32)),
            "weights": torch.nn.functional.pad(dense["weights"], (0, 32)),
            "query_dequant_scale": torch.nn.functional.pad(
                dense["query_dequant_scale"], (0, 32)
            ),
        }
    result = torch.ops._C_ascend.npu_vllm_quant_lightning_indexer(
        **dense,
        query_quant_mode=0,
        key_quant_mode=0,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_mode=3,
        cmp_ratio=4,
        return_value=False,
    )
    return adapt_output(result, dense, case)


def torch_reference_baseline(
    inputs: dict[str, Any], case: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Device-side PyTorch composed golden matching exact INT8+DEQF16+KPool semantics.

    Used directly as the Hygon golden/baseline (neither vllm-plugin-das nor the
    shipping LightOp package provides a complete native INT8 paged DEQF16 indexer
    supporting cmp_ratio=4 and arbitrary sparse_count in [1, 2048]) and as the
    fallback when vllm-ascend native ops are unavailable.
    """
    return adapt_output(
        portable_reference(inputs, case["local_q_lengths"], case["key_lengths"]),
        inputs,
        case,
    )


def _f32_ordered_int64(values: torch.Tensor) -> torch.Tensor:
    """Map finite IEEE-754 float32 values to monotonic int64 positions (1 step = 1 ULP)."""
    bits = values.contiguous().to(torch.float32).view(torch.int32).to(torch.int64)
    mag = bits & 0x7FFFFFFF
    return torch.where(
        mag == 0, torch.zeros_like(bits), torch.where(bits < 0, -mag, mag)
    )


def compare_topk(
    expected: tuple[torch.Tensor, torch.Tensor],
    actual: tuple[torch.Tensor, torch.Tensor],
    cpu: dict[str, Any],
    case: dict[str, Any],
    *,
    ulp_tol: int = 2,
) -> dict[str, Any]:
    """Compare TopK multisets, allowing exact or <= ``ulp_tol`` FP32 cutoff ties."""
    a, b = expected[0].cpu(), actual[0].cpu()
    shape_ok = a.shape == b.shape and a.ndim == 3 and a.shape[1] == 1
    dtype_ok = a.dtype == b.dtype == torch.int32
    if shape_ok:
        equal = (a.sort(-1).values == b.sort(-1).values).all(-1).flatten()
        bad = torch.where(~equal)[0].tolist()
    else:
        bad = list(range(a.shape[0]))
    result: dict[str, Any] = {
        "passed": shape_ok and dtype_ok and not bad,
        "shape_equal": shape_ok,
        "dtype_equal": dtype_ok,
        "rows": a.shape[0],
        "mismatch_rows": bad[:32],
        "mismatch_count": len(bad),
        "strict_multiset_equal": shape_ok and dtype_ok and not bad,
        "exact_score_tie_equivalent": False,
        "ulp_tie_equivalent": False,
        "max_ulp_diff": 0,
    }
    if result["passed"] or not (shape_ok and dtype_ok):
        return result

    a2, b2 = a[:, 0], b[:, 0]
    token_output = case.get("output_kind", "compressed") == "tokens"
    records = []
    max_ulp_diff = 0
    for row in bad:
        request, start = 0, 0
        qlen = 0
        for request, qlen in enumerate(case["local_q_lengths"]):
            if row < start + qlen:
                break
            start += qlen
        raw = max(case["key_lengths"][request] - qlen + row - start + 1, 0)
        valid = raw // 4
        aa, bb = a2[row].tolist(), b2[row].tolist()
        positive_a = [x for x in aa if x >= 0]
        positive_b = [x for x in bb if x >= 0]
        bound = raw if token_output else valid
        if (
            aa.count(-1) != bb.count(-1)
            or len(set(positive_a)) != len(positive_a)
            or len(set(positive_b)) != len(positive_b)
            or any(x < -1 or x >= bound for x in aa + bb)
        ):
            return result
        missing = sorted(set(aa) - set(bb))
        extra = sorted(set(bb) - set(aa))
        if -1 in missing + extra or len(missing) != len(extra):
            return result
        if token_output:
            missing_pools = sorted({x // 4 for x in missing})
            extra_pools = sorted({x // 4 for x in extra})
            if missing != sorted(
                4 * j + d for j in missing_pools for d in range(4)
            ) or extra != sorted(4 * j + d for j in extra_pools for d in range(4)):
                return result
            missing, extra = missing_pools, extra_pools
        if not missing or any(j >= valid for j in missing + extra):
            return result
        logical = torch.tensor(missing + extra, dtype=torch.long)
        physical = cpu["block_table"][request, logical // 128].long()
        keys = cpu["key"][physical, logical % 128, 0, :].float()
        dots = cpu["query"][row].float() @ keys.t()
        deq = (dots.relu() * (1 / 1024)).half().float()
        wq = (cpu["weights"][row] * cpu["query_dequant_scale"][row]).half().float()
        scores = (deq * wq[:, None]).sum(0) * cpu["key_dequant_scale"][
            physical, logical % 128, 0
        ].float()
        if torch.isnan(scores).any():
            return result
        n = len(missing)
        missing_scores = scores[:n].sort().values
        extra_scores = scores[n:].sort().values
        row_ulp = int(
            (_f32_ordered_int64(missing_scores) - _f32_ordered_int64(extra_scores))
            .abs()
            .max()
            .item()
        )
        if row_ulp > ulp_tol:
            return result
        max_ulp_diff = max(max_ulp_diff, row_ulp)
        records.append(dict(row=row, missing=missing, extra=extra, ulp_diff=row_ulp))
    result.update(
        passed=True,
        exact_score_tie_equivalent=(max_ulp_diff == 0),
        ulp_tie_equivalent=(max_ulp_diff <= ulp_tol),
        max_ulp_diff=max_ulp_diff,
        exact_score_ties=records,
    )
    return result


def assert_topk_match(
    expected: tuple[torch.Tensor, torch.Tensor],
    actual: tuple[torch.Tensor, torch.Tensor],
    cpu: dict[str, Any],
    case: dict[str, Any],
) -> None:
    report = compare_topk(expected, actual, cpu, case)
    assert report["passed"], (
        f"Quant LightningIndexer mismatch on {case.get('id')}: "
        f"shape_equal={report['shape_equal']} dtype_equal={report['dtype_equal']} "
        f"mismatch_count={report['mismatch_count']} rows={report['mismatch_rows']}"
    )
    assert actual[1].shape == (0,) and actual[1].dtype == torch.float32


@pytest.mark.quant_lightning_indexer
def test_quant_lightning_indexer_exact_tie_checker():
    """Verify the exact-tie comparator accepts equal scores and rejects altered scores."""
    q = torch.zeros((1, 32, 128), dtype=torch.int8)
    q[0, 0, 0] = 1
    k = torch.zeros((1, 128, 1, 128), dtype=torch.int8)
    k[0, :3, 0, 0] = torch.tensor([1, 1, 2], dtype=torch.int8)
    cpu = dict(
        query=q,
        key=k,
        weights=torch.ones((1, 32), dtype=torch.float16),
        query_dequant_scale=torch.ones((1, 32), dtype=torch.float16),
        key_dequant_scale=torch.ones((1, 128, 1), dtype=torch.float16),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
    )
    base_case = dict(local_q_lengths=[1], key_lengths=[8], output_kind="compressed")

    def wrap(ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor([[ids]], dtype=torch.int32), torch.empty(
            0, dtype=torch.float32
        )

    checks = [
        (base_case, [0], [1], True),
        ({**base_case, "key_lengths": [12]}, [2], [1], False),
        (base_case, [0], [2], False),
        ({**base_case, "key_lengths": [12]}, [0, 2], [1, 1], False),
        ({**base_case, "key_lengths": [4]}, [0, -1], [1, -1], False),
        (
            {**base_case, "output_kind": "tokens", "key_lengths": [11]},
            [0, 1, 2, 3, 8, 9, 10],
            [4, 5, 6, 7, 8, 9, 10],
            True,
        ),
        (
            {**base_case, "output_kind": "tokens", "key_lengths": [11]},
            [0, 1, 2, 3, 8, 9, 10],
            [4, 5, 6, 7, 8, 9, 11],
            False,
        ),
        (
            {**base_case, "output_kind": "tokens", "key_lengths": [11]},
            [0, 1, 2, 3, 8, 9, 10],
            [4, 5, 6, 3, 8, 9, 10],
            False,
        ),
    ]
    for case, expected_ids, actual_ids, should_pass in checks:
        assert (
            compare_topk(wrap(expected_ids), wrap(actual_ids), cpu, case)["passed"]
            is should_pass
        )

    # Verify 1-2 ULP cutoff tie tolerance passes while 3+ ULP mismatch fails.
    cpu_ulp = {**cpu}
    cpu_ulp["query"] = torch.zeros((1, 32, 128), dtype=torch.int8)
    cpu_ulp["query"][0, 0, 0] = 32
    cpu_ulp["query"][0, 1, 1] = 1
    cpu_ulp["key"] = torch.zeros((1, 128, 1, 128), dtype=torch.int8)
    # Pool 0: score = 1.0
    # Pool 1: score = 1.0 + 1 * 2^-23 (exact +1 FP32 ULP)
    # Pool 2: score = 1.0 + 3 * 2^-23 (exact +3 FP32 ULPs)
    cpu_ulp["key"][0, :3, 0, 0] = 32
    cpu_ulp["key"][0, 1, 0, 1] = 1
    cpu_ulp["key"][0, 2, 0, 1] = 3
    cpu_ulp["weights"] = torch.zeros((1, 32), dtype=torch.float16)
    cpu_ulp["weights"][0, 0] = 1.0
    cpu_ulp["weights"][0, 1] = 2**-6
    cpu_ulp["query_dequant_scale"] = torch.zeros((1, 32), dtype=torch.float16)
    cpu_ulp["query_dequant_scale"][0, 0] = 1.0
    cpu_ulp["query_dequant_scale"][0, 1] = 2**-7
    cpu_ulp["key_dequant_scale"] = torch.ones((1, 128, 1), dtype=torch.float16)
    ulp1_report = compare_topk(wrap([0]), wrap([1]), cpu_ulp, base_case)
    assert ulp1_report["passed"] and ulp1_report["max_ulp_diff"] == 1
    assert not compare_topk(wrap([0]), wrap([1]), cpu_ulp, base_case, ulp_tol=0)[
        "passed"
    ]
    assert not compare_topk(
        wrap([0]), wrap([2]), cpu_ulp, {**base_case, "key_lengths": [12]}
    )["passed"]
    assert compare_topk(wrap([0]), wrap([1]), cpu, base_case, ulp_tol=0)["passed"]


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@pytest.mark.parametrize("case_id", list(ALL_CASES.keys()))
@torch.inference_mode()
def test_quant_lightning_indexer_matches_reference(monkeypatch, version, case_id):
    if test_config.QUICK_MODE and case_id not in QUICK_CASE_IDS:
        pytest.skip("excluded by --quick")
    case = ALL_CASES[case_id]
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs, cpu = make_case_inputs(case, flaggems_vllm.device)

    actual = candidate_call(inputs, case)
    if _HAS_VLLM_ASCEND_NATIVE and not case.get("cpu_only"):
        prepare_ascend_metadata(inputs, case)
        expected = ascend_native_baseline(inputs, case)
    elif _IS_HYGON and case["query_t"] > 0:
        expected = adapt_output(
            portable_reference(inputs, case["local_q_lengths"], case["key_lengths"]),
            inputs,
            case,
        )
    else:
        expected = adapt_output(
            portable_reference(cpu, case["local_q_lengths"], case["key_lengths"]),
            cpu,
            case,
        )
    assert_topk_match(expected, actual, cpu, case)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@torch.inference_mode()
def test_quant_lightning_indexer_rejects_unsupported_arguments(monkeypatch, version):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs, _ = make_case_inputs(CASES_30["R1"], flaggems_vllm.device)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.quant_lightning_indexer(**inputs, layout_query="BSND")
    with pytest.raises(NotImplementedError):
        flaggems_vllm.quant_lightning_indexer(**inputs, layout_key="TND")
    with pytest.raises(NotImplementedError):
        flaggems_vllm.quant_lightning_indexer(**inputs, sparse_mode=2)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.quant_lightning_indexer(**inputs, cmp_ratio=1)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.quant_lightning_indexer(**inputs, query_quant_mode=1)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.quant_lightning_indexer(**inputs, key_quant_mode=1)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.quant_lightning_indexer(**inputs, return_value=True)
    with pytest.raises(ValueError):
        bad = {**inputs, "sparse_count": 0}
        flaggems_vllm.quant_lightning_indexer(**bad)
    with pytest.raises(ValueError):
        bad = {**inputs, "sparse_count": 2049}
        flaggems_vllm.quant_lightning_indexer(**bad)
    with pytest.raises(TypeError):
        flaggems_vllm.quant_lightning_indexer(**inputs, expand_tokens=1)
    with pytest.raises(TypeError):
        bad = {**inputs, "query": inputs["query"].to(torch.float16)}
        flaggems_vllm.quant_lightning_indexer(**bad)
    with pytest.raises(TypeError):
        bad = {**inputs, "weights": inputs["weights"].to(torch.float32)}
        flaggems_vllm.quant_lightning_indexer(**bad)
    with pytest.raises(TypeError):
        bad = {
            **inputs,
            "actual_seq_lengths_key": inputs["actual_seq_lengths_key"].long(),
        }
        flaggems_vllm.quant_lightning_indexer(**bad)
    with pytest.raises(ValueError):
        bad = {**inputs, "metadata": inputs["metadata"][:512]}
        flaggems_vllm.quant_lightning_indexer(**bad)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@pytest.mark.parametrize(
    "query_ends,key_lengths,bad_page",
    [
        ((2, 1), (16, 16), None),
        ((1, 1), (16, 16), None),
        ((-1, 2), (16, 16), None),
        ((1, 2), (16, 513), None),
        ((1, 2), (16, 16), -1),
        ((1, 2), (16, 16), 999999),
    ],
)
@torch.inference_mode()
def test_quant_lightning_indexer_rejects_invalid_length_contents(
    monkeypatch, version, query_ends, key_lengths, bad_page
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = dict(
        id="B_invalid_meta",
        query_t=2,
        local_q_lengths=[1, 1],
        key_lengths=[16, 16],
        heads=64,
        sparse_count=512,
        output_kind="compressed",
    )
    inputs, _ = make_case_inputs(case, flaggems_vllm.device)
    device = inputs["query"].device
    inputs["actual_seq_lengths_query"] = torch.tensor(
        query_ends, dtype=torch.int32, device=device
    )
    inputs["actual_seq_lengths_key"] = torch.tensor(
        key_lengths, dtype=torch.int32, device=device
    )
    inputs["block_table"] = inputs["block_table"][:, :1].contiguous()
    if bad_page is not None:
        inputs["block_table"][0, 0] = bad_page
    with pytest.raises(ValueError):
        flaggems_vllm.quant_lightning_indexer(**inputs)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@torch.inference_mode()
def test_quant_lightning_indexer_v0_does_not_initialize_operator_extensions(
    monkeypatch,
):
    vendor = flaggems_vllm.vendor_name
    backend = importlib.import_module(
        f"flaggems_vllm.runtime.backend._{vendor}.ops.quant_lightning_indexer"
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("v0 initialized an operator extension")

    initializer = "_init_ascend_tle" if vendor == "ascend" else "_init_hcu_tle"
    monkeypatch.setattr(backend, initializer, forbidden)
    for case_id in ("R1", "R2", "R6"):
        case = CASES_30[case_id]
        inputs, cpu = make_case_inputs(case, flaggems_vllm.device)
        actual = candidate_call(inputs, case)
        expected = adapt_output(
            portable_reference(
                inputs if _IS_HYGON else cpu,
                case["local_q_lengths"],
                case["key_lengths"],
            ),
            inputs if _IS_HYGON else cpu,
            case,
        )
        assert_topk_match(expected, actual, cpu, case)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@pytest.mark.parametrize(
    "case",
    [
        dict(
            id="E_expand_short_tail",
            query_t=4,
            local_q_lengths=[4],
            key_lengths=[2055],
            heads=32,
            sparse_count=512,
            output_kind="tokens",
        ),
        dict(
            id="E_expand_zero_tail",
            query_t=3,
            local_q_lengths=[3],
            key_lengths=[3],
            heads=32,
            sparse_count=512,
            output_kind="tokens",
        ),
        dict(
            id="E_expand_h64_long",
            query_t=4,
            local_q_lengths=[4],
            key_lengths=[8199],
            heads=64,
            sparse_count=512,
            output_kind="tokens",
        ),
    ],
    ids=lambda c: c["id"],
)
@torch.inference_mode()
def test_quant_lightning_indexer_expand_tokens_direct(monkeypatch, version, case):
    """Exercise expand_tokens=True directly on both Ascend and Hygon."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs, cpu = make_case_inputs(case, flaggems_vllm.device)
    actual = flaggems_vllm.quant_lightning_indexer(**inputs, expand_tokens=True)
    expected = adapt_output(
        portable_reference(
            inputs if _IS_HYGON else cpu,
            case["local_q_lengths"],
            case["key_lengths"],
        ),
        inputs if _IS_HYGON else cpu,
        case,
    )
    assert_topk_match(expected, actual, cpu, case)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1", "v2"])
@pytest.mark.parametrize("sparse_count", [17, 500])
@torch.inference_mode()
def test_quant_lightning_indexer_unaligned_sparse_count(
    monkeypatch, version, sparse_count
):
    """Exercise non-multiple-of-8 sparse_count (triggers Ascend _scale_scores_aiv fallback)."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    case = dict(
        id=f"E_unaligned_k{sparse_count}",
        query_t=4,
        local_q_lengths=[4],
        key_lengths=[8199],
        heads=64,
        sparse_count=sparse_count,
        output_kind="compressed",
    )
    inputs, cpu = make_case_inputs(case, flaggems_vllm.device)
    actual = flaggems_vllm.quant_lightning_indexer(**inputs)
    expected = portable_reference(
        inputs if _IS_HYGON else cpu,
        case["local_q_lengths"],
        case["key_lengths"],
    )
    assert_topk_match(expected, actual, cpu, case)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@pytest.mark.parametrize("version", ["v0", "v1"])
@pytest.mark.parametrize(
    "case",
    [
        dict(
            id="E_prefill_h64_compressed",
            query_t=512,
            local_q_lengths=[512],
            key_lengths=[16384],
            heads=64,
            sparse_count=512,
            output_kind="compressed",
        ),
        dict(
            id="E_prefill_k_over_8192_radix",
            query_t=512,
            local_q_lengths=[512],
            key_lengths=[40960],
            heads=32,
            sparse_count=512,
            output_kind="tokens",
        ),
        dict(
            id="E_prefill_single_page",
            query_t=512,
            local_q_lengths=[512],
            key_lengths=[512],
            heads=32,
            sparse_count=128,
            output_kind="compressed",
            num_pages=1,
            table_width=1,
        ),
        dict(
            id="E_prefill_wide_table_1m",
            query_t=512,
            local_q_lengths=[512],
            key_lengths=[8192],
            heads=32,
            sparse_count=512,
            output_kind="tokens",
            table_width=2048,
        ),
        dict(
            id="E_prefill_dup_pages",
            query_t=512,
            local_q_lengths=[512],
            key_lengths=[8192],
            heads=32,
            sparse_count=512,
            output_kind="tokens",
            num_pages=2,
            table_width=64,
            allow_duplicate_pages=True,
        ),
        dict(
            id="E_batch32_device_meta",
            query_t=32,
            local_q_lengths=[1] * 32,
            key_lengths=[2056 if i % 2 == 0 else 512 for i in range(32)],
            heads=64,
            sparse_count=512,
            output_kind="compressed",
        ),
    ],
    ids=lambda c: c["id"],
)
@torch.inference_mode()
def test_quant_lightning_indexer_extended_prefill_paths(monkeypatch, version, case):
    """Cover large-prefill head-loop compressed/H=64/radix/1-page/wide-table/dup-page paths."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    inputs, cpu = make_case_inputs(case, flaggems_vllm.device)
    expand = case["output_kind"] == "tokens"
    actual = flaggems_vllm.quant_lightning_indexer(**inputs, expand_tokens=expand)
    expected = adapt_output(
        portable_reference(
            inputs if _IS_HYGON else cpu,
            case["local_q_lengths"],
            case["key_lengths"],
        ),
        inputs if _IS_HYGON else cpu,
        case,
    )
    assert_topk_match(expected, actual, cpu, case)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_DUAL_VENDOR, reason="requires Ascend or Hygon")
@torch.inference_mode()
def test_quant_lightning_indexer_lazy_extension_and_fallback(monkeypatch):
    """Verify extensions are not initialized on empty/fallback paths and Ascend degrades cleanly."""
    vendor = flaggems_vllm.vendor_name
    backend = importlib.import_module(
        f"flaggems_vllm.runtime.backend._{vendor}.ops.quant_lightning_indexer"
    )
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v1")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("extension initializer should not run on this path")

    if vendor == "hygon":
        monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
        for case_id in ("B_empty_query", "B_zero_raw"):
            case = CASES_30[case_id]
            inputs, _ = make_case_inputs(case, flaggems_vllm.device)
            out, empty = flaggems_vllm.quant_lightning_indexer(**inputs)
            assert out.shape == (case["query_t"], 1, case["sparse_count"])
            assert empty.numel() == 0
    else:
        monkeypatch.setattr(backend, "_init_ascend_tle", forbidden)
        # 1. expand_tokens=True under v1 must not initialize TLE.
        case = dict(
            id="E_ascend_v1_expand_no_tle",
            query_t=2,
            local_q_lengths=[2],
            key_lengths=[2055],
            heads=32,
            sparse_count=512,
            output_kind="tokens",
        )
        inputs, cpu = make_case_inputs(case, flaggems_vllm.device)
        actual = flaggems_vllm.quant_lightning_indexer(**inputs, expand_tokens=True)
        expected = adapt_output(
            portable_reference(cpu, case["local_q_lengths"], case["key_lengths"]),
            cpu,
            case,
        )
        assert_topk_match(expected, actual, cpu, case)

        # 2. Unavailable Dual-Cube (non-910B or missing ccec/llvm-link) falls back cleanly.
        monkeypatch.setattr(backend, "_dual_cube_available", lambda: False)
        case_fb = CASES_30["R1"]
        inputs_fb, cpu_fb = make_case_inputs(case_fb, flaggems_vllm.device)
        actual_fb = flaggems_vllm.quant_lightning_indexer(**inputs_fb)
        expected_fb = portable_reference(
            cpu_fb, case_fb["local_q_lengths"], case_fb["key_lengths"]
        )
        assert_topk_match(expected_fb, actual_fb, cpu_fb, case_fb)


# -----------------------------------------------------------------
# Enflame legacy C4 paged indexer tests (preserved from upstream)
# -----------------------------------------------------------------

_DEVICE = "npu"
_SYNC_MOD = getattr(torch, "npu", None)
_GRAPH_CLS = getattr(_SYNC_MOD, "NPUGraph", None)
if flaggems_vllm.vendor_name == "enflame":
    _DEVICE = "gcu"
    _SYNC_MOD = torch.gcu
    _GRAPH_CLS = torch.gcu.GCUGraph


def implementation():
    import importlib

    if flaggems_vllm.vendor_name == "enflame":
        return importlib.import_module(
            "flaggems_vllm.runtime.backend._enflame.ops.quant_lightning_indexer"
        )
    return importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.quant_lightning_indexer"
    )


def oracle(args):
    q, key, w, bt, req, pos, lengths, topk, qs, ks = args
    q, w, bt, req, pos, lengths = [x.cpu() for x in (q, w, bt, req, pos, lengths)]
    qs = qs.cpu().reshape(q.shape[0], q.shape[1]) if qs is not None else None
    t, h, d = q.shape
    cap = bt.shape[1] * key.shape[1]
    result = torch.full((t, cap), -torch.inf, dtype=torch.float64)
    key_pages, scale_pages = {}, {}
    for row in range(t):
        r = int(req[row])
        if not 0 <= r < min(bt.shape[0], lengths.numel()) or pos[row] < 0:
            continue
        limit = min((int(pos[row]) + 1) // 4, int(lengths[r]), cap)
        qq = q[row].double()
        if qs is not None:
            qq = qq * qs[row].reshape(h, 1).double()
        for j in range(max(limit, 0)):
            page = int(bt[r, j // key.shape[1]])
            if not 0 <= page < key.shape[0] or (ks is not None and page >= ks.shape[0]):
                continue
            if page not in key_pages:
                key_pages[page] = key[page].cpu().double()
                if ks is not None:
                    scale_pages[page] = ks[page].cpu().double()
            kk = key_pages[page][j % key.shape[1]]
            if ks is not None:
                kk = kk * scale_pages[page][j % key.shape[1]]
            result[row, j] = (((qq * kk).sum(-1)).relu() * w[row].double()).sum()
    return result


def invoke(mod, args):
    q, k, w, bt, r, p, le, top, qs, ks = args
    return mod.quant_lightning_indexer(
        q, k, w, bt, r, p, le, top, query_scale=qs, key_scale_cache=ks
    )


def check(args, *, exact_ids=False, mod=None, output=None):
    mod = mod if mod is not None else flaggems_vllm
    expected = oracle(args)
    q, k, w, bt, r, p, le, top, qs, ks = args
    score = (
        implementation()._indexer_scores(q, k, w, bt, r, p, le, qs, ks).cpu().double()
    )
    assert torch.equal(torch.isfinite(score), torch.isfinite(expected))
    finite = torch.isfinite(expected)
    torch.testing.assert_close(score[finite], expected[finite], atol=2e-3, rtol=4e-6)
    max_abs = (
        float((score[finite] - expected[finite]).abs().max()) if finite.any() else 0
    )
    out = (invoke(mod, args) if output is None else output).cpu()
    assert out.dtype == torch.int32 and out.shape == (q.shape[0], top)
    for row in range(q.shape[0]):
        ids = out[row][out[row] >= 0].long()
        count = min(top, int(finite[row].sum()))
        assert ids.numel() == count
        assert ids.unique().numel() == count
        if count:
            assert bool((ids < expected.shape[1]).all())
            assert bool(finite[row, ids].all())
            wanted = expected[row].masked_fill(~finite[row], -torch.inf).topk(count)
            actual = expected[row, ids]
            # Allow near-tie reordering within the measured score error.
            torch.testing.assert_close(
                actual,
                wanted.values,
                atol=2 * max_abs + 1e-8,
                rtol=0,
            )
            if exact_ids:
                assert torch.equal(ids, wanted.indices)
        assert bool((out[row, count:] == -1).all())
    max_abs = (
        float((score[finite] - expected[finite]).abs().max()) if finite.any() else 0
    )
    print(f"case shape={tuple(q.shape)} topk={top} max_abs={max_abs}", flush=True)
    return out


def data(t=4, h=3, d=33, pages=6, block=8, cols=3, top=7, floating=False):
    gen = torch.Generator().manual_seed(345)
    dtype = torch.float32 if floating else torch.int8
    q = torch.randint(-7, 8, (t, h, d), generator=gen).to(dtype).to(_DEVICE)
    k = torch.randint(-7, 8, (pages, block, d), generator=gen).to(dtype).to(_DEVICE)
    if floating:
        q = torch.randn((t, h, d), generator=gen).to(_DEVICE)
        k = torch.randn((pages, block, d), generator=gen).to(_DEVICE)
    w = torch.rand((t, h), generator=gen).to(_DEVICE)
    bt = (
        torch.tensor([[0, 2, 4], [5, 3, 1]], dtype=torch.int64)[:, :cols]
        .contiguous()
        .to(_DEVICE)
    )
    r = torch.tensor([1, 0, 1, 0], dtype=torch.int64)[:t].to(_DEVICE)
    p = torch.tensor([95, 63, 3, -1], dtype=torch.int64)[:t].to(_DEVICE)
    le = torch.tensor([24, 17], dtype=torch.int64).to(_DEVICE)
    qs = None if floating else torch.rand(t, h, 1, generator=gen).to(_DEVICE)
    ks = None if floating else torch.rand(pages, block, 1, generator=gen).to(_DEVICE)
    return [q, k, w, bt, r, p, le, top, qs, ks]


@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
@pytest.mark.quant_lightning_indexer
def test_quantized_general_and_scale_invariant():
    a = data()
    initial = check(a)
    a[8].mul_(2)
    a[9].mul_(0.5)
    assert torch.equal(check(a), initial)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_float_and_mixed():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        a = data(floating=True)
        a[0] = a[0].to(dtype)
        a[1] = a[1].to(dtype)
        check(a)
    a = data()
    a[0] = a[0].float()
    check(a)
    a = data()
    a[1] = a[1].float()
    check(a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_invalid_and_padding():
    a = data(top=39)
    a[3].copy_(torch.tensor([[0, -1, 2**40], [5, 2**40, -1]], device=_DEVICE))
    a[4].copy_(torch.tensor([0, 1, -1, 2**40], device=_DEVICE))
    a[5].copy_(torch.tensor([2**63 - 1, 95, 100, 100], device=_DEVICE))
    check(a)
    a[4].fill_(-1)
    check(a)
    a = data()
    a[5].copy_(torch.tensor([0, 2, 3, 4], device=_DEVICE))
    check(a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_unique_scores_and_ties():
    a = data(t=1, h=1, d=1, pages=6, block=8, top=9)
    a[0].fill_(1)
    a[1].copy_(torch.arange(48, dtype=torch.int8).to(_DEVICE).reshape(6, 8, 1))
    a[2].fill_(1)
    a[4].zero_()
    a[5].fill_(95)
    a[6].fill_(24)
    a[8].fill_(1)
    a[9].fill_(1)
    check(a, exact_ids=True)
    a[1].zero_()
    tied = check(a)
    assert torch.equal(tied[0], torch.arange(9, dtype=torch.int32))


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_empty_and_missing_scales():
    a = data()
    mod = implementation()
    for idx in (8, 9):
        b = list(a)
        b[idx] = None
        with pytest.raises(ValueError, match="scales"):
            invoke(mod, b)
    for idx in (0, 2, 4, 5, 8):
        a[idx] = a[idx][:0]
    assert invoke(mod, a).shape == (0, 7)
    a = data()
    a[3] = a[3][:, :0]
    check(a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_model_shape_and_graph_replay():
    a = data(t=4, h=64, d=128, pages=40, block=32, top=512)
    a[3] = (torch.arange(64, device=_DEVICE).reshape(2, 32) % 40).long()
    a[5].fill_(4095)
    a[6].fill_(1024)
    check(a)
    mod = flaggems_vllm
    # Warm all kernels and allocations before capture.
    invoke(mod, a)
    _SYNC_MOD.synchronize()
    graph = _GRAPH_CLS()
    with _SYNC_MOD.graph(graph):
        out = invoke(mod, a)
    old = out.cpu()
    a[3].copy_((torch.arange(64).reshape(2, 32).flip(1) % 40).long().to(_DEVICE))
    a[4].copy_(torch.tensor([0, 1, 0, 1], device=_DEVICE))
    a[5].copy_(torch.tensor([319, 255, 127, 383], device=_DEVICE))
    a[6].copy_(torch.tensor([72, 88], device=_DEVICE))
    a[0].neg_()
    a[1].neg_()
    a[8].mul_(0.75)
    a[9].mul_(0.5)
    out.fill_(-777)
    graph.replay()
    _SYNC_MOD.synchronize()
    expected = check(a)
    assert torch.equal(out.cpu(), expected)
    assert not torch.equal(old, expected)
    for idx in (0, 1):
        previous = out.cpu()
        a[idx].neg_()
        out.fill_(-777)
        graph.replay()
        _SYNC_MOD.synchronize()
        expected = check(a)
        assert torch.equal(out.cpu(), expected)
        assert not torch.equal(previous, expected)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_wide_high_pages():
    a = data(t=1, h=64, d=128, block=32, top=512)
    # A bounded 4.5GB parent reproduces both key and scale offsets >2**31.
    pages = 3000
    required = max(
        1409024 + (pages - 1) * 1496384 + 4096, 2 * (747520 + (pages - 1) * 748192 + 32)
    )
    if _SYNC_MOD.mem_get_info()[0] < required + 1024**3:
        pytest.skip("Wide-address gate requires 4.5GB plus 1GB free NPU memory")
    key_storage = torch.empty(required, dtype=torch.int8, device=_DEVICE)
    scale = key_storage.view(torch.float16)
    a[1] = key_storage.as_strided((pages, 32, 128), (1496384, 128, 1), 1409024)
    a[9] = scale.as_strided((pages, 32, 1), (748192, 1, 1), 747520)
    # Initialize just selected page views; never copy the large backing store.
    for i, page in enumerate([2997, 2998, 2999]):
        a[1][page].copy_(
            (torch.arange(4096, device=_DEVICE).reshape(32, 128) % 17 - 8 + i).to(
                torch.int8
            )
        )
        a[9][page].fill_(0.1 + i * 0.01)
    a[3] = torch.tensor([[2999, 2997, 2998]], device=_DEVICE)
    a[4].zero_()
    a[5].fill_(383)
    a[6] = torch.tensor([96], device=_DEVICE)
    assert (2999 * a[1].stride(0)) > 2**31 and (2999 * a[9].stride(0)) > 2**31
    check(a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_topk_transport_exact_bits():
    mod = implementation()
    import triton

    # Every logical ID must survive subnormal FP32 bit transport, including
    # IDs beyond 256. Negative scores and ties exercise both comparisons.
    for cap, top in [(512, 512), (1301, 512)]:
        cpu = (
            torch.randperm(cap, generator=torch.Generator().manual_seed(91)).float()
            - cap / 2
        )
        cpu[::37] = 0
        score = cpu[None].to(_DEVICE)
        p = triton.next_power_of_2(top)
        ns = triton.cdiv(cap, p)
        v = torch.empty((1, ns, p), device=_DEVICE)
        i = torch.empty((1, ns, p), dtype=torch.int32, device=_DEVICE)
        mod._sort_segments[(ns,)](score, v, i, cap, p, ns, 0)
        while ns > 1:
            os = triton.cdiv(ns, 2)
            nv = torch.empty((1, os, p), device=_DEVICE)
            ni = torch.empty((1, os, p), dtype=torch.int32, device=_DEVICE)
            mod._merge[(os,)](v, i, nv, ni, p, ns, os, 0)
            v, i, ns = nv, ni, os
        ids = i.cpu().long()[0, 0, :top]
        expected = torch.argsort(cpu, descending=True, stable=True)[:top]
        assert torch.equal(ids, expected)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_strided_metadata_and_scales():
    a = data()
    for idx in (3, 4, 5, 6, 8):
        x = a[idx]
        expanded = torch.empty((*x.shape, 2), dtype=x.dtype, device=x.device)
        expanded[..., 0].copy_(x)
        a[idx] = expanded[..., 0]
    check(a)
    b = list(a)
    b[3] = b[3].float()
    with pytest.raises(ValueError, match="metadata"):
        invoke(implementation(), b)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_negative_weights_and_scales():
    a = data()
    a[2].sub_(0.5)
    a[8][::2].neg_()
    a[9][::2].neg_()
    check(a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
@pytest.mark.parametrize("dim", [33, 128])
def test_page_tile_fast_metadata_masks(dim):
    a = data(t=4, h=64, d=dim, pages=6, block=32, top=128)
    a[3].copy_(torch.tensor([[0, -1, 2**40], [5, 2**40, -1]], device=_DEVICE))
    a[4].copy_(torch.tensor([0, 1, -1, 2**40], device=_DEVICE))
    a[5].copy_(torch.tensor([2**63 - 1, 383, 383, 383], device=_DEVICE))
    a[6].fill_(96)
    out = check(a)
    assert bool((out[0, :32] >= 0).all())  # Physical page zero is valid.
    assert bool((out[0, :32] < 32).all())
    a[4].zero_()
    a[5].fill_(2)
    check(a)  # No causal candidates: the whole fast tile is skipped.
    for limit in (31, 33, 63):
        a[3].copy_(torch.tensor([[0, 2, 4], [5, 3, 1]], device=_DEVICE))
        a[5].fill_(limit * 4 - 1)
        check(a)  # A valid first row must retain the partial tile vector mask.
    a[5].fill_(383)
    a[3].fill_(-1)
    check(a)  # Every physical page is invalid.


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
@pytest.mark.parametrize("p", [32, 64, 512])
def test_sorted_merge_tuple_order(p):
    mod = implementation()
    for ns in (1, 3, 5):
        generator = torch.Generator().manual_seed(781 + p + ns)
        values = torch.randint(-17, 18, (2, ns, p), generator=generator).float() / 4
        flat = torch.arange(2 * ns * p).reshape(2, ns, p)
        # These IDs include subnormal and NaN FP32 bit patterns as well as
        # integers that cannot be represented numerically by FP32.
        ids = torch.where(
            flat % 3 == 0,
            2**24 + 2 * flat + 1,
            torch.where(flat % 3 == 1, 2**31 - 2 - 2 * flat, flat),
        ).to(torch.int32)
        lists = []
        for row in range(2):
            row_lists = []
            for seg in range(ns):
                pairs = sorted(
                    zip(values[row, seg].tolist(), ids[row, seg].tolist()),
                    key=lambda pair: (-pair[0], pair[1]),
                )
                row_lists.append(pairs)
                values[row, seg] = torch.tensor([pair[0] for pair in pairs])
                ids[row, seg] = torch.tensor([pair[1] for pair in pairs])
            lists.append(row_lists)
        os = (ns + 1) // 2
        expected = [
            [
                sorted(
                    sum(row[2 * seg : 2 * seg + 2], []),
                    key=lambda pair: (-pair[0], pair[1]),
                )[:p]
                for seg in range(os)
            ]
            for row in lists
        ]
        want_values = torch.tensor(
            [[[pair[0] for pair in seg] for seg in row] for row in expected]
        )
        want_ids = torch.tensor(
            [[[pair[1] for pair in seg] for seg in row] for row in expected],
            dtype=torch.int32,
        )
        out_values = torch.empty((2, os, p), device=_DEVICE)
        out_ids = torch.empty((2, os, p), dtype=torch.int32, device=_DEVICE)
        mod._launch_chunks(
            mod._merge,
            2 * os,
            values.to(_DEVICE),
            ids.to(_DEVICE),
            out_values,
            out_ids,
            p,
            ns,
            os,
        )
        assert torch.equal(out_values.cpu(), want_values)
        assert torch.equal(out_ids.cpu(), want_ids)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
@pytest.mark.parametrize("shape", ["flat", "matrix", "trailing"])
def test_query_scale_layouts(shape):
    a = data()
    sizes = {"flat": (-1,), "matrix": a[0].shape[:2], "trailing": (*a[0].shape[:2], 1)}
    a[8] = a[8].reshape(sizes[shape])
    check(a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
@pytest.mark.parametrize("strided", [(), (0,), (1,), (2,), (9,), (0, 1, 2, 9)])
def test_int32_metadata_and_strided_numeric_inputs(strided):
    a = data()
    for idx in (3, 4, 5, 6):
        a[idx] = a[idx].to(torch.int32)
    for idx in strided:
        x = a[idx]
        storage = torch.full((*x.shape, 2), 101, dtype=x.dtype, device=x.device)
        storage[..., 0].copy_(x)
        a[idx] = storage[..., 0]
    check(a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
@pytest.mark.parametrize(
    "mutation, message",
    [
        ("ratio", "C4"),
        ("topk", "positive"),
        ("query", "queries"),
        ("keys", "paged keys"),
        ("table", "matrix"),
        ("request", "vectors"),
        ("lengths", "lengths"),
        ("query_scale", "query scales"),
        ("key_scale", "key scales"),
        ("dtype", "INT8 or floating"),
        ("device", "query device"),
    ],
)
def test_invalid_contract(mutation, message):
    a = data()
    if mutation == "ratio":
        with pytest.raises(ValueError, match=message):
            flaggems_vllm.quant_lightning_indexer(*a[:7], a[7], compress_ratio=128)
        return
    if mutation == "topk":
        a[7] = 0
    elif mutation == "query":
        a[0] = a[0][:, 0]
    elif mutation == "keys":
        a[1] = a[1][..., :1]
    elif mutation == "table":
        a[3] = a[3].flatten()
    elif mutation == "request":
        a[4] = a[4][:1]
    elif mutation == "lengths":
        a[6] = a[6][None]
    elif mutation == "query_scale":
        a[8] = a[8][:1]
    elif mutation == "key_scale":
        a[9] = a[9][..., 0]
    elif mutation == "dtype":
        a[0] = a[0].to(torch.int32)
    elif mutation == "device":
        a[6] = a[6].cpu()
    with pytest.raises(ValueError, match=message):
        invoke(flaggems_vllm, a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_short_key_scale_cache_masks_missing_pages():
    a = data()
    a[9] = a[9][:3]
    check(a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_nonfinite_scores_excluded_across_segments():
    a = data(t=1, h=1, d=1, pages=3, block=32, cols=3, top=5, floating=True)
    a[0].fill_(1)
    a[1].fill_(1)
    a[2].fill_(1)
    a[3].copy_(torch.tensor([[0, 1, 2]], device=_DEVICE).expand_as(a[3]))
    a[4].zero_()
    a[5].fill_(383)
    a[6].fill_(96)
    a[8] = None
    a[9] = torch.full((3, 32, 1), torch.inf, device=_DEVICE)
    a[9][0, 1] = torch.nan
    a[9][0, 2] = 3
    a[9][1, 0] = 8
    a[9][2, 0] = 2
    actual = check(a)
    assert actual.tolist() == [[32, 2, 64, -1, -1]]


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_topk_limit_and_padding():
    a = data(top=513)
    assert check(a).shape == (4, 513)
    a[3] = a[3][:, :1].expand(2, 65)
    with pytest.raises(ValueError, match="at most 512"):
        invoke(flaggems_vllm, a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_candidate_id_overflow_rejected_before_launch():
    a = data()
    # A broadcast view exposes huge logical capacity without allocating it.
    a[3] = a[3][:, :1].expand(2, 2**28)
    with pytest.raises(ValueError, match="INT32"):
        invoke(flaggems_vllm, a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("field", ["heads", "dim", "block", "weights", "qs", "ks"])
def test_unsafe_structures_rejected_even_when_empty(empty, field):
    a = data(t=1)
    if empty:
        for idx in (0, 2, 4, 5, 8):
            a[idx] = a[idx][:0]
    if field == "heads":
        a[0] = a[0][:, :0]
        a[2] = a[2][:, :0]
        a[8] = a[8][:, :0]
    elif field == "dim":
        a[0] = a[0][..., :0]
        a[1] = a[1][..., :0]
    elif field == "block":
        a[1] = a[1][:, :0]
        a[9] = a[9][:, :0]
    else:
        idx = {"weights": 2, "qs": 8, "ks": 9}[field]
        a[idx] = a[idx].to(torch.int32)
    with pytest.raises(ValueError, match="positive|weights|scales"):
        invoke(flaggems_vllm, a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
@pytest.mark.parametrize("empty", [False, True])
def test_cpu_device_rejected_even_when_empty(empty):
    a = data(t=1)
    if empty:
        for idx in (0, 2, 4, 5, 8):
            a[idx] = a[idx][:0]
    a = [x.cpu() if isinstance(x, torch.Tensor) else x for x in a]
    with pytest.raises(ValueError, match="Ascend NPU"):
        invoke(flaggems_vllm, a)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_strided_quantized_query_graph_reloads_input_and_metadata():
    args = data()
    for idx in (3, 4, 5, 6):
        args[idx] = args[idx].to(torch.int32)
    original = args[0].clone()
    backing = torch.full(
        (*original.shape, 2), 101, dtype=original.dtype, device=original.device
    )
    args[0] = backing[..., 0]
    args[0].copy_(original)
    invoke(flaggems_vllm, args)
    _SYNC_MOD.synchronize()
    graph = _GRAPH_CLS()
    with _SYNC_MOD.graph(graph):
        output = invoke(flaggems_vllm, args)
    for version in (1, -1):
        args[0].copy_(original * version)
        if version == -1:
            args[5][0] = 3
            args[4][1] = 1
        output.fill_(-2)
        graph.replay()
        _SYNC_MOD.synchronize()
        check(args, output=output)


def require_vllm_ascend_indexer():
    utils = pytest.importorskip("vllm_ascend.utils")
    if not utils.enable_custom_op():
        pytest.skip("vLLM-Ascend custom operators are unavailable")
    native = getattr(torch.ops._C_ascend, "npu_vllm_quant_lightning_indexer", None)
    metadata_op = getattr(
        torch.ops._C_ascend, "npu_vllm_quant_lightning_indexer_metadata", None
    )
    if native is None or metadata_op is None:
        pytest.skip("vLLM-Ascend quantized indexer operators are unavailable")

    return native, metadata_op


def make_vllm_ascend_case(tokens, metadata_op):
    heads, dim, topk = 64, 128, 32
    # Binary weights give each logical key a distinct score.
    bits = torch.arange(7)
    keys = torch.zeros((128, dim), dtype=torch.int8)
    keys[:, :7] = ((torch.arange(128)[:, None] >> bits) & 1).to(torch.int8)
    q = torch.zeros((tokens, heads, dim), dtype=torch.int8)
    q[:, bits, bits] = 1
    weights = torch.zeros((tokens, heads), dtype=torch.float16)
    weights[:, :7] = 2**bits
    q, keys, weights = (
        q.to(_DEVICE),
        keys.reshape(4, 32, dim).to(_DEVICE),
        weights.to(_DEVICE),
    )
    query_scale = torch.ones_like(weights)
    key_scale = torch.ones((4, 32, 1), dtype=torch.float16, device=q.device)
    table = torch.arange(4, dtype=torch.int32, device=q.device).reshape(1, 4)
    query_ends = torch.tensor([tokens], dtype=torch.int32, device=q.device)
    original_lengths = torch.tensor([512], dtype=torch.int32, device=q.device)
    kwargs = dict(
        actual_seq_lengths_query=query_ends,
        actual_seq_lengths_key=original_lengths,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=topk,
        sparse_mode=3,
        cmp_ratio=4,
    )
    metadata = metadata_op(
        heads,
        1,
        dim,
        0,
        0,
        batch_size=1,
        max_seqlen_q=tokens,
        max_seqlen_k=512,
        **kwargs,
    )
    args = [
        q,
        keys,
        weights,
        table,
        torch.zeros(tokens, dtype=torch.int32, device=q.device),
        torch.arange(512 - tokens, 512, dtype=torch.int32, device=q.device),
        torch.tensor([128], dtype=torch.int32, device=q.device),
        topk,
        query_scale,
        key_scale,
    ]
    return args, dict(
        block_table=table, metadata=metadata, return_value=False, **kwargs
    )


def call_vllm_ascend_indexer(native, args, kwargs):
    q, keys, weights, _, _, _, _, topk, query_scale, key_scale = args
    output, _ = native(q, keys.unsqueeze(2), weights, query_scale, key_scale, **kwargs)
    return output.reshape(q.shape[0], topk)


@pytest.mark.quant_lightning_indexer
@pytest.mark.skipif(not _IS_ENFLAME, reason="legacy C4 paged test targets Enflame")
def test_quant_lightning_indexer_matches_vllm_ascend():
    native, metadata_op = require_vllm_ascend_indexer()
    args, kwargs = make_vllm_ascend_case(16, metadata_op)
    expected = call_vllm_ascend_indexer(native, args, kwargs)
    actual = check(args, exact_ids=True)
    torch.testing.assert_close(actual, expected.cpu(), rtol=0, atol=0)
