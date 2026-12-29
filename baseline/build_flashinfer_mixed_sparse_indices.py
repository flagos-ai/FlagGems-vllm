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

import importlib

import torch

OP_NAME = "build_flashinfer_mixed_sparse_indices"
DTYPES = [torch.int32]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None
_ARG_NAMES = (
    "decode_swa_indices",
    "decode_compressed_indices",
    "decode_compressed_topk_lens",
    "prefill_topk_indices",
    "query_start_loc",
    "seq_lens",
    "token_to_req_indices",
    "swa_block_table",
    "swa_block_size",
    "compressed_block_table",
    "compressed_block_size",
    "window_size",
    "compress_ratio",
    "topk",
)


def _case(d=0, q=(), w=12, kp=7, kd=7, r=4, **options):
    spec = dict(
        d=d,
        q=q,
        w=w,
        kp=kp,
        kd=kd,
        r=r,
        local=r == 4,
        lens=r == 128,
        history=128,
        row_gap=False,
        padding="mixed",
        invalid_tokens=False,
        shared=False,
        swa_width=None,
        decode_block_q=1,
        decode_pad_tokens=0,
        swa_span=None,
        comp_span=None,
        max_image_tokens=0,
        vision_spans=False,
        extra_rows=0,
    )
    spec.update(options)
    return spec


PERF_CASES = {
    "swa_decode1": _case(d=1, w=128, kp=0, kd=None, r=1, shared=True, history=8192),
    "swa_prefill128": _case(q=(128,), w=128, kp=0, kd=None, r=1, shared=True),
    "c4_decode1": _case(
        d=1, w=128, kp=0, kd=512, history=8192, compressed_block_size=64
    ),
    "c4_decode64": _case(
        d=64, w=128, kp=0, kd=512, history=8192, compressed_block_size=64
    ),
    "c4_prefill1024": _case(
        q=(256,) * 4, w=128, kp=512, kd=512, history=2048, compressed_block_size=64
    ),
    "c4_mixed": _case(
        d=32,
        q=(256,) * 4,
        w=128,
        kp=512,
        kd=512,
        history=2048,
        compressed_block_size=64,
    ),
    "pro_c4_decode256": _case(
        d=256, w=128, kp=0, kd=1024, history=8192, compressed_block_size=64
    ),
    "pro_c4_prefill1024": _case(
        q=(256,) * 4, w=128, kp=1024, kd=1024, history=8192, compressed_block_size=64
    ),
    "c128_decode1": _case(
        d=1,
        w=128,
        kp=0,
        kd=256,
        r=128,
        history=8192,
        index_pattern="sequential",
        max_model_len=32768,
    ),
    "c128_prefill1024": _case(
        q=(256,) * 4,
        w=128,
        kp=256,
        kd=256,
        r=128,
        history=8192,
        index_pattern="sequential",
        max_model_len=32768,
    ),
    "c128_1m_decode64": _case(
        d=64,
        w=128,
        kp=0,
        kd=8192,
        r=128,
        history=32767,
        index_pattern="sequential",
        max_model_len=1048576,
    ),
    "c128_1m_prefill128": _case(
        q=(128,),
        w=128,
        kp=8192,
        kd=8192,
        r=128,
        history=1048448,
        index_pattern="sequential",
        max_model_len=1048576,
    ),
    "swa_mixed": _case(d=32, q=(256,) * 4, w=128, kp=0, kd=None, r=1, shared=True),
    "c128_decode64": _case(
        d=64,
        w=128,
        kp=0,
        kd=256,
        r=128,
        history=8192,
        index_pattern="sequential",
        max_model_len=32768,
    ),
    "c128_mixed": _case(
        d=32,
        q=(256,) * 4,
        w=128,
        kp=256,
        kd=256,
        r=128,
        history=8192,
        index_pattern="sequential",
        max_model_len=32768,
    ),
    "c4_prefill4096": _case(
        q=(512,) * 8, w=128, kp=512, kd=512, history=8192, compressed_block_size=64
    ),
    "dspark_c4_decode64": _case(
        d=64,
        w=128,
        swa_width=136,
        decode_block_q=4,
        kp=0,
        kd=512,
        history=8192,
        compressed_block_size=64,
    ),
    "packed_span_c4_mixed": _case(
        d=32,
        q=(256,) * 4,
        w=128,
        kp=512,
        kd=512,
        history=2048,
        compressed_block_size=64,
        swa_span=80,
        comp_span=80,
    ),
    "vl_c4_prefill1024": _case(
        q=(256,) * 4,
        w=128,
        kp=512,
        kd=512,
        history=2048,
        compressed_block_size=64,
        max_image_tokens=256,
        vision_spans=True,
    ),
    "padded_rows_c4_decode64": _case(
        d=48,
        w=128,
        kp=0,
        kd=512,
        history=8192,
        compressed_block_size=64,
        extra_rows=16,
    ),
}

for _spec in PERF_CASES.values():
    _spec["padding"] = "full"
    if _spec["r"] != 128:
        _spec.setdefault("compressed_block_size", 64)


def _matrix(values, rows, columns, device, row_gap):
    source = torch.tensor(values, dtype=torch.int32).reshape(rows, columns)
    if not row_gap:
        return source.to(device)
    backing = torch.full((rows, columns + 5), -999, dtype=torch.int32, device=device)
    result = backing[:, 1 : columns + 1]
    result.copy_(source.to(device))
    return result


def make_inputs(spec, device):
    d, w, kp, kd, ratio = (spec[key] for key in ("d", "w", "kp", "kd", "r"))
    swa_width = w if spec.get("swa_width") is None else spec["swa_width"]
    block_q = max(1, int(spec.get("decode_block_q", 1)))
    pad_tokens = int(spec.get("decode_pad_tokens", 0))
    active_d = max(0, d - pad_tokens)

    decode_q_lens = []
    rem = active_d
    while rem > 0:
        step = min(block_q, rem)
        decode_q_lens.append(step)
        rem -= step
    has_pad_req = pad_tokens > 0
    if has_pad_req:
        decode_q_lens.append(0)

    query_lens = decode_q_lens + list(spec["q"])
    query_starts = [0]
    for idx, length in enumerate(query_lens):
        if has_pad_req and idx == len(decode_q_lens) - 1:
            # Pad tokens sit past the empty request's query_end, before prefill starts.
            query_starts.append(query_starts[-1])
        else:
            query_starts.append(query_starts[-1] + length)
    if pad_tokens > 0 and len(spec["q"]) > 0:
        # Shift prefill query_starts past the pad decode tokens.
        pref_base_idx = len(decode_q_lens)
        for j in range(pref_base_idx + 1, len(query_starts)):
            query_starts[j] += pad_tokens

    seq = []
    for idx, length in enumerate(query_lens):
        if has_pad_req and idx == len(decode_q_lens) - 1:
            seq.append(0)
        else:
            seq.append(spec["history"] + length)
    reqs = len(seq)

    token_to_req = []
    for req_i, length in enumerate(decode_q_lens):
        if has_pad_req and req_i == len(decode_q_lens) - 1:
            token_to_req.extend([req_i] * pad_tokens)
        else:
            token_to_req.extend([req_i] * length)
    for off, length in enumerate(spec["q"]):
        req_i = len(decode_q_lens) + off
        token_to_req.extend([req_i] * length)

    swa_block_size = 64
    compressed_block_size = spec.get("compressed_block_size", 2 if ratio == 128 else 16)
    max_seq = max(seq, default=0) + int(spec.get("max_image_tokens", 0))
    max_compressed = max(max_seq // ratio, 1)
    compressed_cols = max(
        1, (max_compressed + compressed_block_size - 1) // compressed_block_size
    )
    swa_cols = max(1, (max_seq + swa_block_size - 1) // swa_block_size, compressed_cols)
    swa_values = [3 + 2 * (reqs * swa_cols - 1 - i) for i in range(reqs * swa_cols)]
    compressed_values = [
        1003 + 3 * (reqs * compressed_cols - 1 - i)
        for i in range(reqs * compressed_cols)
    ]

    def slot(local, req, compressed=False):
        if local < 0:
            return -1
        if compressed:
            bs = compressed_block_size
            table, cols = (
                (swa_values, swa_cols)
                if spec["shared"]
                else (compressed_values, compressed_cols)
            )
        else:
            bs, table, cols = swa_block_size, swa_values, swa_cols
        return table[req * cols + local // bs] * bs + local % bs

    def local_index(token, column, limit):
        if not limit or spec["padding"] == "all":
            return -1
        if spec["padding"] == "mixed" and (token + column) % 5 == 1:
            return -1
        if spec.get("index_pattern") == "sequential":
            return column if column < limit else -1
        return (3 * token + 5 * column) % limit

    swa = []
    compressed = []
    lengths = []
    valid = [not spec["invalid_tokens"] or token % 2 == 0 for token in range(d)]
    for token in range(d):
        req = token_to_req[token]
        q_len = query_lens[req]
        ctx_len = seq[req] - q_len
        if q_len == 0:
            row = [-1] * swa_width
        elif swa_width > w:
            vis_start = max(0, ctx_len - w)
            positions = range(vis_start, seq[req])
            row = [slot(pos, req) for pos in positions][:swa_width]
            row = row + [-1] * (swa_width - len(row))
        else:
            positions = range(max(0, seq[req] - w), seq[req])
            row = [slot(pos, req) for pos in positions]
            row = row + [-1] * (swa_width - len(row))
        swa.extend(row)
        if kd is not None:
            lim = max(0, seq[req] // ratio)
            local = [local_index(token, col, lim) for col in range(kd)]
            compressed.extend(
                local if spec["local"] else [slot(value, req, True) for value in local]
            )
            lengths.append(sum(value >= 0 for value in local) if valid[token] else 0)

    prefill = []
    left_vis = [0] * d
    right_vis = [0] * d
    max_img = int(spec.get("max_image_tokens", 0))
    use_vis = bool(spec.get("vision_spans", False))
    for token in range(d, len(token_to_req)):
        req = token_to_req[token]
        pos = seq[req] - query_lens[req] + token - query_starts[req]
        limit = (pos + 1) // ratio
        topk_len = min(limit, kp)
        prefill.extend(
            local_index(token, col, limit) if col < topk_len else -1
            for col in range(kp)
        )
        if use_vis and max_img > 0:
            tok_in_q = token - query_starts[req]
            span = min(max_img // 2, query_lens[req])
            if span > 0 and tok_in_q < span:
                left_vis.append(tok_in_q)
                right_vis.append(span - 1 - tok_in_q)
            else:
                left_vis.append(0)
                right_vis.append(0)

    row_gap = spec["row_gap"]
    args = (
        _matrix(swa, d, swa_width, device, row_gap),
        None if kd is None else _matrix(compressed, d, kd, device, row_gap),
        (
            torch.tensor(lengths, dtype=torch.int32, device=device)
            if spec["lens"] and kd is not None
            else None
        ),
        _matrix(prefill, len(token_to_req) - d, kp, device, row_gap),
        torch.tensor(query_starts, dtype=torch.int32, device=device),
        torch.tensor(seq, dtype=torch.int32, device=device),
        torch.tensor(token_to_req, dtype=torch.int32, device=device),
        _matrix(swa_values, reqs, swa_cols, device, row_gap),
        swa_block_size,
        (
            None
            if spec["shared"]
            else _matrix(compressed_values, reqs, compressed_cols, device, row_gap)
        ),
        compressed_block_size,
        w,
        ratio,
        kp,
    )
    kwargs = dict(
        decode_compressed_indices_are_local=spec["local"],
        decode_is_valid_token=(
            torch.tensor(valid, dtype=torch.bool, device=device)
            if spec["local"]
            else None
        ),
    )
    if spec.get("swa_span") is not None:
        kwargs["swa_block_span"] = int(spec["swa_span"])
    if spec.get("comp_span") is not None:
        kwargs["compressed_block_span"] = int(spec["comp_span"])
    if use_vis:
        kwargs["prefill_left_visible"] = torch.tensor(
            left_vis, dtype=torch.int32, device=device
        )
        kwargs["prefill_right_visible"] = torch.tensor(
            right_vis, dtype=torch.int32, device=device
        )
        kwargs["max_image_tokens"] = max_img
    elif max_img > 0:
        kwargs["max_image_tokens"] = max_img
    if spec.get("extra_rows", 0) > 0:
        kwargs["num_rows"] = len(token_to_req) + int(spec["extra_rows"])
    return args, kwargs


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        module = importlib.import_module(
            "vllm.models.deepseek_v4.common.ops.cache_utils"
        )
        op = getattr(module, OP_NAME)
    except (ImportError, AttributeError) as exc:
        NATIVE_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
        return None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            "native must be the installed original vLLM callable"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def grid():
    return [{"case": name} for name in PERF_CASES]


def key_shape(binding):
    return [binding["case"]]


def build_inputs(binding, dtype, device):
    if dtype != torch.int32:
        raise ValueError("mixed sparse indices require torch.int32 indices")
    return make_inputs(PERF_CASES[binding["case"]], device)


def config(binding, dtype):
    args, kwargs = build_inputs(binding, dtype, "meta")

    def describe(value):
        if isinstance(value, torch.Tensor):
            return dict(
                shape=list(value.shape),
                dtype=str(value.dtype),
                stride=list(value.stride()),
                storage_offset=value.storage_offset(),
            )
        return None if value is None else {"scalar": value}

    inputs = {"_case": {"scalar": binding["case"]}}
    inputs.update({name: describe(value) for name, value in zip(_ARG_NAMES, args)})
    inputs.update({name: describe(value) for name, value in kwargs.items()})
    tokens = args[0].shape[0] + args[3].shape[0]
    out_rows = kwargs.get("num_rows") or tokens
    swa_width = args[0].shape[1]
    img_width = (
        kwargs.get("max_image_tokens", 0)
        if kwargs.get("prefill_left_visible") is not None
        else 0
    )
    decode_topk = 0 if args[1] is None else args[1].shape[1]
    width = swa_width + img_width + (max(args[13], decode_topk) + 3) // 4 * 4
    return {
        "inputs": inputs,
        "outputs": {
            "sparse_indices": dict(
                shape=[out_rows, width], dtype="torch.int32", stride=[max(width, 1), 1]
            ),
            "sparse_topk_lens": dict(shape=[out_rows], dtype="torch.int32", stride=[1]),
        },
        "dims": {"case": binding["case"], **PERF_CASES[binding["case"]]},
        "mutation": [],
        "graph": False,
    }
