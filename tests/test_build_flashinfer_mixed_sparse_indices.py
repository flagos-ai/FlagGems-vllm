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

import inspect
import logging

import pytest
import torch

import flaggems_vllm
from baseline import build_flashinfer_mixed_sparse_indices as baseline
from flaggems_vllm.runtime import torch_device_fn

from . import accuracy_utils as utils
from . import conftest as cfg

ACCURACY_CASES = {
    "empty": baseline._case(w=4, kp=0, kd=None, r=1),
    "empty_compressed": baseline._case(w=4),
    "swa_decode": baseline._case(d=3, w=4, kp=0, kd=None, r=1),
    "swa_prefill": baseline._case(q=(3, 5), w=4, kp=0, kd=None, r=1, history=0),
    "swa_mixed": baseline._case(d=2, q=(3, 5), w=4, kp=0, kd=None, r=1),
    "c4_decode": baseline._case(d=3, kp=0, invalid_tokens=True),
    "c4_prefill": baseline._case(q=(1, 7, 3)),
    "c4_mixed": baseline._case(d=2, q=(3, 5)),
    "c128_decode": baseline._case(d=3, kp=0, r=128, history=2048),
    "c128_prefill": baseline._case(q=(2, 5), r=128, history=2048),
    "c128_mixed": baseline._case(d=2, q=(3, 5), r=128, history=2048),
    "global_without_lens": baseline._case(d=3, kp=0, kd=3, r=128, lens=False),
    "decode_wider": baseline._case(d=2, q=(2, 3), kp=3, kd=7),
    "prefill_wider": baseline._case(d=1, q=(5,), kp=9, kd=3, r=128, history=2048),
    "early_prefill": baseline._case(q=(1, 3, 5), kd=0, history=0),
    "strided_mixed": baseline._case(d=3, q=(1, 7, 3), row_gap=True),
    "all_compressed_padding": baseline._case(
        d=3, q=(3,), padding="all", invalid_tokens=True
    ),
    "shared_block_table": baseline._case(d=2, q=(3, 5), shared=True),
    "model_pro_c4": baseline._case(
        d=4,
        q=(17, 33),
        w=128,
        kp=1024,
        kd=1024,
        history=8192,
        compressed_block_size=64,
        invalid_tokens=True,
    ),
    "c4_mixed_topk384_nonpow2_tiles": baseline._case(
        d=8,
        q=(17, 15),
        w=128,
        kp=384,
        kd=384,
        history=4096,
        compressed_block_size=64,
        invalid_tokens=True,
    ),
    "model_c128_1m": baseline._case(
        d=3,
        q=(5, 9),
        w=128,
        kp=8192,
        kd=8192,
        r=128,
        history=16384,
        index_pattern="sequential",
    ),
    "model_pro_strided": baseline._case(
        d=3,
        q=(7,),
        w=128,
        kp=1027,
        kd=1025,
        r=128,
        history=262144,
        row_gap=True,
    ),
    "large_all_padding": baseline._case(
        d=3,
        q=(5,),
        w=128,
        kp=2049,
        kd=2049,
        history=8192,
        padding="all",
        invalid_tokens=True,
    ),
    "wide_tail_no_lens": baseline._case(
        d=4,
        q=(6,),
        w=128,
        kp=1537,
        kd=1539,
        r=128,
        lens=False,
        history=262144,
    ),
    "dspark_decode_noncausal": baseline._case(
        d=8,
        w=12,
        swa_width=18,
        decode_block_q=4,
        kp=0,
        kd=9,
        history=40,
    ),
    "dspark_decode_short_ctx_and_pad": baseline._case(
        d=8,
        w=12,
        swa_width=18,
        decode_block_q=3,
        decode_pad_tokens=2,
        kp=0,
        kd=7,
        history=5,
        invalid_tokens=True,
    ),
    "dspark_mixed_wide": baseline._case(
        d=6,
        q=(4, 7),
        w=128,
        swa_width=140,
        decode_block_q=3,
        kp=1024,
        kd=1024,
        r=128,
        history=4096,
    ),
    "packed_span_swa_and_comp": baseline._case(
        d=3,
        q=(2, 6),
        w=12,
        kp=9,
        kd=9,
        swa_span=96,
        comp_span=32,
        invalid_tokens=True,
    ),
    "packed_span_comp_only": baseline._case(
        d=4,
        q=(3, 5),
        w=12,
        kp=9,
        kd=9,
        swa_span=None,
        comp_span=40,
        invalid_tokens=True,
    ),
    "packed_span_swa_only": baseline._case(
        d=4,
        q=(3, 5),
        w=12,
        kp=9,
        kd=9,
        swa_span=96,
        comp_span=None,
        invalid_tokens=True,
    ),
    "packed_span_dspark_vl_asym": baseline._case(
        d=6,
        q=(4, 5),
        w=12,
        swa_width=16,
        decode_block_q=3,
        kp=9,
        kd=9,
        swa_span=None,
        comp_span=36,
        max_image_tokens=8,
        vision_spans=True,
        extra_rows=5,
        invalid_tokens=True,
    ),
    "packed_span_global_wide": baseline._case(
        d=4,
        q=(5,),
        w=128,
        kp=1024,
        kd=1024,
        r=128,
        history=8192,
        swa_span=80,
        comp_span=8,
    ),
    "vision_bidirectional_prefill": baseline._case(
        q=(8, 12),
        w=8,
        kp=7,
        kd=0,
        history=6,
        max_image_tokens=16,
        vision_spans=True,
    ),
    "vision_mixed_decode_prefill": baseline._case(
        d=3,
        q=(6, 10),
        w=12,
        kp=11,
        kd=11,
        history=20,
        max_image_tokens=20,
        vision_spans=True,
    ),
    "vision_dspark_combo": baseline._case(
        d=4,
        q=(8,),
        w=12,
        swa_width=16,
        decode_block_q=2,
        kp=9,
        kd=9,
        history=24,
        swa_span=80,
        comp_span=24,
        max_image_tokens=12,
        vision_spans=True,
    ),
    "vision_max_img_without_tensors": baseline._case(
        d=2,
        q=(4,),
        w=8,
        kp=5,
        kd=5,
        max_image_tokens=16,
        vision_spans=False,
    ),
    "num_rows_padded": baseline._case(
        d=3,
        q=(4,),
        w=12,
        kp=7,
        kd=7,
        extra_rows=5,
    ),
    "empty_tokens_num_rows_padded": baseline._case(
        d=0,
        q=(),
        w=8,
        kp=0,
        kd=None,
        r=1,
        extra_rows=4,
    ),
    **{f"perf_{name}": spec for name, spec in baseline.PERF_CASES.items()},
}

QUICK_CASES = (
    *(f"perf_{name}" for name in baseline.PERF_CASES),
    "empty",
    "c4_mixed",
    "c4_mixed_topk384_nonpow2_tiles",
    "strided_mixed",
    "wide_tail_no_lens",
    "dspark_decode_short_ctx_and_pad",
    "packed_span_swa_and_comp",
    "vision_mixed_decode_prefill",
    "num_rows_padded",
)
assert set(QUICK_CASES).issubset(
    ACCURACY_CASES
), f"QUICK_CASES contains unknown keys: {set(QUICK_CASES) - set(ACCURACY_CASES)}"

_V032_REQUIRED_PARAMS = frozenset(
    {
        "swa_block_span",
        "compressed_block_span",
        "prefill_left_visible",
        "prefill_right_visible",
        "max_image_tokens",
        "num_rows",
    }
)


def _is_v032_compatible_op(fn) -> bool:
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return _V032_REQUIRED_PARAMS.issubset(params)


device = flaggems_vllm.device
gems_op = flaggems_vllm.build_flashinfer_mixed_sparse_indices
_OP_SUPPORTS_V032 = _is_v032_compatible_op(gems_op)
if flaggems_vllm.vendor_name in ("nvidia", "hygon", "metax", "thead", "ascend"):
    assert _OP_SUPPORTS_V032, (
        f"{flaggems_vllm.vendor_name} implementation must support "
        "all vLLM 0.32 arguments"
    )


def _case_uses_v032_features(spec: dict) -> bool:
    return bool(
        (spec.get("swa_width") is not None and spec["swa_width"] != spec["w"])
        or spec.get("swa_span") is not None
        or spec.get("comp_span") is not None
        or spec.get("vision_spans")
        or spec.get("max_image_tokens", 0) > 0
        or spec.get("extra_rows", 0) > 0
    )


_RAW_CASE_NAMES = QUICK_CASES if cfg.QUICK_MODE else tuple(ACCURACY_CASES)
CASE_NAMES = (
    _RAW_CASE_NAMES
    if _OP_SUPPORTS_V032
    else tuple(
        name
        for name in _RAW_CASE_NAMES
        if not _case_uses_v032_features(ACCURACY_CASES[name])
    )
)


def _remap_index(val: int, block_size: int, block_span: int) -> int:
    if val < 0:
        return -1
    return (val // block_size) * block_span + (val % block_size)


def cpu_reference(
    decode_swa_indices,
    decode_compressed_indices,
    decode_compressed_topk_lens,
    prefill_topk_indices,
    query_start_loc,
    seq_lens,
    token_to_req_indices,
    swa_block_table,
    swa_block_size,
    compressed_block_table,
    compressed_block_size,
    window_size,
    compress_ratio,
    topk,
    decode_compressed_indices_are_local=False,
    decode_is_valid_token=None,
    swa_block_span=None,
    compressed_block_span=None,
    prefill_left_visible=None,
    prefill_right_visible=None,
    max_image_tokens=0,
    num_rows=None,
):
    def values(tensor):
        return None if tensor is None else tensor.cpu().tolist()

    d = decode_swa_indices.shape[0]
    p = prefill_topk_indices.shape[0]
    num_tokens = d + p
    out_rows = num_tokens if num_rows is None else num_rows
    swa_index_width = decode_swa_indices.shape[1]
    has_image = prefill_left_visible is not None
    image_width = max_image_tokens if has_image else 0
    swa_total_width = swa_index_width + image_width

    kd = 0 if decode_compressed_indices is None else decode_compressed_indices.shape[1]
    padded_topk = (max(topk, kd) + 3) // 4 * 4
    width = swa_total_width + padded_topk
    output = torch.full((out_rows, width), -1, dtype=torch.int32)
    lens = torch.zeros(out_rows, dtype=torch.int32)
    if num_tokens == 0:
        return output, lens

    swa_span = swa_block_size if swa_block_span is None else swa_block_span
    comp_span = (
        compressed_block_size
        if compressed_block_span is None
        else compressed_block_span
    )

    swa, compressed, decode_lens, prefill, starts, seq, req_ids, swa_blocks = map(
        values,
        (
            decode_swa_indices,
            decode_compressed_indices,
            decode_compressed_topk_lens,
            prefill_topk_indices,
            query_start_loc,
            seq_lens,
            token_to_req_indices,
            swa_block_table,
        ),
    )
    compressed_blocks = (
        swa_blocks if compressed_block_table is None else values(compressed_block_table)
    )
    valid_tokens = values(decode_is_valid_token)
    left_vis = values(prefill_left_visible)
    right_vis = values(prefill_right_visible)

    def slot(local, req, table, block_size):
        if local < 0:
            return -1
        bi = local // block_size
        if bi >= len(table[req]) or table[req][bi] < 0:
            return -1
        return table[req][bi] * block_size + local % block_size

    noncausal = swa_index_width > window_size

    for token in range(num_tokens):
        req = req_ids[token]
        if token < d:
            if noncausal:
                q_start = starts[req]
                q_len = starts[req + 1] - q_start
                ctx_len = seq[req] - q_len
                tok_in_q = token - q_start
                win_len = min(ctx_len + tok_in_q + 1, window_size)
                spill_len = min(ctx_len, window_size) + q_len - win_len
                is_blk_tok = 0 <= tok_in_q < q_len
                win_len = win_len if is_blk_tok else 0
                spill_len = spill_len if is_blk_tok else 0
                comp_start = window_size + spill_len
                for col in range(comp_start):
                    if col < window_size:
                        raw = swa[token][col] if col < win_len else -1
                    else:
                        spill_idx = col - window_size
                        src_col = win_len + spill_idx
                        raw = (
                            swa[token][src_col]
                            if (spill_idx < spill_len and src_col < swa_index_width)
                            else -1
                        )
                    output[token, col] = _remap_index(raw, swa_block_size, swa_span)
            else:
                comp_start = swa_total_width
                for col in range(swa_index_width):
                    output[token, col] = _remap_index(
                        swa[token][col], swa_block_size, swa_span
                    )

            row = [] if compressed is None else compressed[token]
            if decode_compressed_indices_are_local:
                mapped = [
                    _remap_index(
                        slot(value, req, compressed_blocks, compressed_block_size),
                        compressed_block_size,
                        comp_span,
                    )
                    for value in row
                ]
                count = (
                    sum(value >= 0 for value in row)
                    if kd and valid_tokens[token]
                    else 0
                )
            else:
                mapped = [
                    _remap_index(value, compressed_block_size, comp_span)
                    for value in row
                ]
                count = (
                    0
                    if not kd
                    else (decode_lens[token] if decode_lens is not None else kd)
                )
            if kd:
                output[token, comp_start : comp_start + kd] = torch.tensor(
                    mapped, dtype=torch.int32
                )
            lens[token] = comp_start + count
            continue

        query_len = starts[req + 1] - starts[req]
        pos = seq[req] - query_len + token - starts[req]
        left = left_vis[token] if (has_image and image_width > 0) else 0
        right = right_vis[token] if (has_image and image_width > 0) else 0
        left_add = max(left - (window_size - 1), 0)
        swa_start_pos = max(pos - (window_size - 1) - left_add, 0)
        swa_len = pos + right - swa_start_pos + 1
        for column in range(min(swa_len, swa_total_width)):
            raw_slot = slot(swa_start_pos + column, req, swa_blocks, swa_block_size)
            output[token, column] = _remap_index(raw_slot, swa_block_size, swa_span)
        topk_len = min((pos + 1) // compress_ratio, topk)
        for column, local in enumerate(prefill[token - d][:topk_len]):
            raw_slot = slot(local, req, compressed_blocks, compressed_block_size)
            output[token, swa_total_width + column] = _remap_index(
                raw_slot, compressed_block_size, comp_span
            )
        lens[token] = swa_total_width + topk_len
    return output, lens


def assert_outputs(actual, expected, device, active_rows=None):
    for result, reference in zip(actual, expected):
        assert result.shape == reference.shape
        assert result.dtype == torch.int32
        assert result.device == torch.device(device)
        if active_rows is None or active_rows == result.shape[0]:
            torch.testing.assert_close(result.cpu(), reference.cpu(), rtol=0, atol=0)
        elif active_rows > 0:
            torch.testing.assert_close(
                result[:active_rows].cpu(),
                reference[:active_rows].cpu(),
                rtol=0,
                atol=0,
            )


def snapshot_inputs(args, kwargs):
    tensors = [
        value for value in (*args, *kwargs.values()) if isinstance(value, torch.Tensor)
    ]
    return [
        (
            value._base if value._base is not None else value,
            (value._base if value._base is not None else value).cpu().clone(),
        )
        for value in tensors
    ]


def assert_inputs_unchanged(snapshot):
    for tensor, original in snapshot:
        torch.testing.assert_close(tensor.cpu(), original, rtol=0, atol=0)


_NATIVE_BYPASSED = object()
_NATIVE_OP_RESOLVED = False
_NATIVE_OP_CACHED = None
_NATIVE_SUPPORTS_V032 = False


def _resolve_installed_vllm_op():
    global _NATIVE_OP_RESOLVED, _NATIVE_OP_CACHED, _NATIVE_SUPPORTS_V032
    if not _NATIVE_OP_RESOLVED:
        _NATIVE_OP_CACHED = baseline.native()
        _NATIVE_SUPPORTS_V032 = _is_v032_compatible_op(_NATIVE_OP_CACHED)
        _NATIVE_OP_RESOLVED = True
    return _NATIVE_OP_CACHED, _NATIVE_SUPPORTS_V032


def _run_native_or_bypass(native_op, args, kwargs, case_name: str):
    assert native_op is not gems_op
    try:
        with torch_device_fn.device(args[0].device):
            native_out = native_op(*args, **kwargs)
            torch_device_fn.synchronize()
    except Exception as exc:
        logging.getLogger(__name__).info(
            "Bypassing secondary native_op check on %s: %s: %s",
            case_name,
            type(exc).__name__,
            exc,
        )
        return _NATIVE_BYPASSED
    return native_out


@pytest.mark.op_timeout(1800)
@pytest.mark.build_flashinfer_mixed_sparse_indices
@pytest.mark.parametrize("case_name", CASE_NAMES)
def test_cpu_oracle(case_name, caplog):
    spec = ACCURACY_CASES[case_name]
    args, kwargs = baseline.make_inputs(spec, device)
    active_rows = args[0].shape[0] + args[3].shape[0]
    expected = cpu_reference(*args, **kwargs)
    saved = snapshot_inputs(args, kwargs)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(gems_op)):
        actual = gems_op(*args, **kwargs)
    assert (
        f"{utils.gems_log_prefix(gems_op)} BUILD_FLASHINFER_MIXED_SPARSE_INDICES"
        in caplog.text
    )
    assert_outputs(actual, expected, args[0].device, active_rows=active_rows)
    assert_inputs_unchanged(saved)

    native_op, vllm_supports_032 = _resolve_installed_vllm_op()
    if native_op is not None and vllm_supports_032:
        native_expected = _run_native_or_bypass(
            native_op, args, kwargs, case_name=case_name
        )
        if native_expected is not _NATIVE_BYPASSED:
            assert_outputs(
                actual, native_expected, args[0].device, active_rows=active_rows
            )
            assert_inputs_unchanged(saved)


_INVALID_CASES = [
    ("dtype", TypeError),
    ("window", ValueError),
    ("query_metadata", ValueError),
    ("missing_mask", TypeError),
    ("column_stride", NotImplementedError),
    ("compress_ratio", ValueError),
    ("mask_dtype", TypeError),
    *(
        [
            ("swa_span", ValueError),
            ("comp_span", ValueError),
            ("num_rows_small", ValueError),
            ("vision_missing_right", ValueError),
        ]
        if _OP_SUPPORTS_V032
        else []
    ),
]


@pytest.mark.build_flashinfer_mixed_sparse_indices
@pytest.mark.parametrize("invalid,error", _INVALID_CASES)
def test_invalid_inputs(invalid, error):
    args, kwargs = baseline.make_inputs(ACCURACY_CASES["c4_mixed"], device)
    args = list(args)
    if invalid == "dtype":
        args[0] = args[0].to(torch.int64)
    elif invalid == "window":
        args[11] = args[0].shape[1] + 1
    elif invalid == "query_metadata":
        args[4] = args[4][:-1]
    elif invalid == "missing_mask":
        kwargs["decode_is_valid_token"] = None
    elif invalid == "column_stride":
        rows, columns = args[3].shape
        args[3] = torch.empty((rows, columns * 2), dtype=torch.int32, device=device)[
            :, ::2
        ]
    elif invalid == "mask_dtype":
        kwargs["decode_is_valid_token"] = kwargs["decode_is_valid_token"].to(
            torch.int32
        )
    elif invalid == "swa_span":
        kwargs["swa_block_span"] = 0
    elif invalid == "comp_span":
        kwargs["compressed_block_span"] = 0
    elif invalid == "num_rows_small":
        kwargs["num_rows"] = 1
    elif invalid == "vision_missing_right":
        total = args[0].shape[0] + args[3].shape[0]
        kwargs["prefill_left_visible"] = torch.zeros(
            total, dtype=torch.int32, device=device
        )
        kwargs["prefill_right_visible"] = None
    else:
        args[12] = 0
    with pytest.raises(error):
        gems_op(*args, **kwargs)


@pytest.mark.build_flashinfer_mixed_sparse_indices
def test_cpu_device_is_unsupported():
    args, kwargs = baseline.make_inputs(ACCURACY_CASES["swa_mixed"], "cpu")
    with pytest.raises(NotImplementedError):
        gems_op(*args, **kwargs)


@pytest.mark.build_flashinfer_mixed_sparse_indices
def test_v032_signature_gate():
    def _pre032_op(
        decode_swa_indices,
        swa_block_span=None,
        compressed_block_span=None,
        prefill_left_visible=None,
        prefill_right_visible=None,
        max_image_tokens=0,
    ):
        return None

    def _v032_op(
        decode_swa_indices,
        swa_block_span=None,
        compressed_block_span=None,
        prefill_left_visible=None,
        prefill_right_visible=None,
        max_image_tokens=0,
        num_rows=None,
    ):
        return None

    assert not _is_v032_compatible_op(None)
    assert not _is_v032_compatible_op(_pre032_op)
    assert _is_v032_compatible_op(_v032_op)
