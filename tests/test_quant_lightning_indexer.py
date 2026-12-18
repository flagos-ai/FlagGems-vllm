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
