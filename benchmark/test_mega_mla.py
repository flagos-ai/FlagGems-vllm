# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Latency benchmark of the Ascend 910B megaMLA decode operator against the
vllm-ascend V4.1-Flash DSA decode step (``vllm_ascend/attention/dsa_v41.py``).

The baseline is that step built from its operators: npu_dynamic_quant ->
npu_quant_matmul(wq_a) -> npu_rms_norm -> npu_dynamic_quant ->
npu_quant_matmul(wq_b) -> inplace_partial_rotary_mul, and npu_quant_matmul(wkv)
-> npu_rms_norm -> inplace_partial_rotary_mul -> npu_scatter_nd_update_sk ->
npu_sparse_flash_mla over BF16 paged caches (a 128-row window and top-k
compressed rows, compress ratio 1).  Weights are quantized to W8A8 INT8 and the
caches are paged up front, outside the timed calls.

vllm-ascend's custom op package has to be on ``ASCEND_CUSTOM_OPP_PATH`` before
the process starts: the NPU runtime loads the packages once, when the first
device is initialized, and importing ``flaggems_vllm`` already does that.

    ASCEND_CUSTOM_OPP_PATH=<vllm_ascend>/_cann_ops_custom/vendors/custom_transformer:$ASCEND_CUSTOM_OPP_PATH \\
        flagos-optest --ops mega_mla ...

Without it the benchmark measures the latency only and the record says why
(``native_baseline_skip_reason``).  Every shape has 512 or 1024 compressed rows
per token: that is all the attention operator takes.
"""

import os

import pytest
import torch

import flaggems_vllm

if flaggems_vllm.vendor_name == "enflame":
    pytest.skip(
        "mega_mla benchmark requires Ascend torch_npu",
        allow_module_level=True,
    )

import torch_npu  # noqa: E402,F401

from . import base  # noqa: E402
from .conftest import TEST_RESULTS  # noqa: E402

HEAD_DIM = 512
HIDDEN_DIM = 5120
Q_LORA_RANK = 1280
PAGE_SIZE = 128
WINDOW_COLS = 128
ROPE_DIM = 64
RMS_EPS = 1e-20

CORE_SHAPES = [
    (16, 16, 640),
    (32, 16, 640),
    (64, 16, 640),
    (128, 16, 640),
    (256, 16, 640),
    (320, 16, 640),
    (512, 16, 640),
    (8192, 16, 640),
    (16, 64, 640),
    (24, 64, 640),
]


def _make_inputs(tokens, heads, kv_cols):
    generator = torch.Generator().manual_seed(31)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    def randint(low, high, shape):
        return torch.randint(low, high, shape, dtype=torch.int32, generator=generator)

    weight_shapes = (
        (Q_LORA_RANK, HIDDEN_DIM),
        (HEAD_DIM, HIDDEN_DIM),
        (heads * HEAD_DIM, Q_LORA_RANK),
    )
    weights = [(randn(n, k) * 0.05).to(torch.float8_e4m3fn) for n, k in weight_shapes]
    scales = [
        randint(121, 128, (n, k // 64, 2)).to(torch.uint8).view(torch.float8_e8m0fnu)
        for n, k in weight_shapes
    ]
    compressed_cols = kv_cols - WINDOW_COLS
    compressed_pages = max(5, -(-compressed_cols // PAGE_SIZE) + 1)
    theta = randn(tokens, 32)

    def cache(pages):
        return (randn(pages, PAGE_SIZE, 1, HEAD_DIM) * 0.1).to(torch.bfloat16)

    k_cache = cache(max(2, -(-(PAGE_SIZE + tokens) // PAGE_SIZE)))
    extra_k_cache = cache(compressed_pages)
    window_cache_slots = torch.arange(PAGE_SIZE, PAGE_SIZE + tokens, dtype=torch.int32)
    window_indices, compressed_indices = _decode_indices(
        k_cache.shape[0] * PAGE_SIZE,
        extra_k_cache.shape[0] * PAGE_SIZE,
        compressed_cols,
        window_cache_slots,
    )

    return dict(
        hidden_states=(randn(tokens, HIDDEN_DIM) * 0.1).to(torch.bfloat16),
        query_norm_weight=torch.rand(1, Q_LORA_RANK, generator=generator) + 0.5,
        kv_norm_weight=torch.rand(1, HEAD_DIM, generator=generator) + 0.5,
        query_down_proj_weight=weights[0],
        kv_proj_weight=weights[1],
        query_up_proj_weight=weights[2],
        query_down_proj_scale=scales[0],
        kv_proj_scale=scales[1],
        query_up_proj_scale=scales[2],
        k_cache=k_cache,
        extra_k_cache=extra_k_cache,
        indices_in_kvcache=window_indices,
        extra_indices_in_kvcache=compressed_indices,
        attn_sink=randn(1, heads),
        rope_cos=theta.cos(),
        rope_sin=theta.sin(),
        window_cache_slots=window_cache_slots,
    )


def _decode_indices(window_rows, compressed_rows, compressed_cols, own):
    """Row indices of a real decode step, for every token: 127 distinct history
    rows of the window cache followed by the row of the token itself, and
    ``compressed_cols`` distinct compressed records.  ``own`` holds the row of
    every token."""
    generator = torch.Generator().manual_seed(5)
    history = []
    for _ in range(own.shape[0]):
        order = torch.randperm(window_rows, generator=generator)
        history.append(order[~torch.isin(order, own)][: WINDOW_COLS - 1])
    window = torch.stack(
        [torch.cat((rows, own[b : b + 1])) for b, rows in enumerate(history)]
    )
    compressed = torch.stack(
        [
            torch.randperm(compressed_rows, generator=generator)[:compressed_cols]
            for _ in history
        ]
    )
    return window.to(torch.int32), compressed.to(torch.int32)


def _mega_mla(*args):
    return flaggems_vllm.mega_mla(*args[:-1], out=args[-1])


def _dequantize(weight, scale):
    exponents = scale.view(torch.uint8).reshape(weight.shape[0], -1).float()
    return (weight.float() * torch.exp2(exponents - 127.0).repeat_interleave(32, 1)).to(
        torch.bfloat16
    )


def _quantize_int8(weight):
    """BF16 [N, K] -> (INT8 [K, N] as npu_quant_matmul takes it, FP32 scale [N])."""
    scale = weight.float().abs().amax(dim=1).clamp_min(1e-8) / 127.0
    int8 = (
        torch.round(weight.float() / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    )
    return int8.t().contiguous().npu(), scale.contiguous().npu()


class _VllmAscendV41:
    """The V4.1-Flash DSA decode step of vllm-ascend on the records of ``inputs``
    (the dict of ``_make_inputs``).  Request b owns one window block (its 127
    history rows, then its own row, which the step writes) and the pages of its
    selected compressed records; everything but the step itself is built here."""

    def __init__(self, ops, inputs):
        tokens, heads = inputs["hidden_states"].shape[0], inputs["attn_sink"].shape[1]
        selected = inputs["extra_indices_in_kvcache"].shape[1]
        self.ops, self.tokens, self.heads = ops, tokens, heads

        def npu(tensor):
            return tensor.contiguous().npu()

        self.weights = [
            _quantize_int8(_dequantize(inputs[w], inputs[s]))
            for w, s in (
                ("query_down_proj_weight", "query_down_proj_scale"),
                ("query_up_proj_weight", "query_up_proj_scale"),
                ("kv_proj_weight", "kv_proj_scale"),
            )
        ]
        self.gamma_q = npu(inputs["query_norm_weight"].reshape(-1).to(torch.bfloat16))
        self.gamma_kv = npu(inputs["kv_norm_weight"].reshape(-1).to(torch.bfloat16))
        self.cos = npu(
            inputs["rope_cos"].repeat_interleave(2, dim=-1).view(tokens, 1, 1, ROPE_DIM)
        )
        self.sin = npu(
            inputs["rope_sin"].repeat_interleave(2, dim=-1).view(tokens, 1, 1, ROPE_DIM)
        )
        self.sink = npu(inputs["attn_sink"].reshape(heads).float())
        window = inputs["k_cache"].view(-1, HEAD_DIM)
        compressed = inputs["extra_k_cache"].view(-1, HEAD_DIM)
        history = inputs["indices_in_kvcache"].long()[:, : WINDOW_COLS - 1]
        ori = torch.zeros(tokens, WINDOW_COLS, 1, HEAD_DIM, dtype=torch.bfloat16)
        ori[:, : WINDOW_COLS - 1, 0] = window[history]
        self.ori = npu(ori)
        self.plane = self.ori.view(tokens, WINDOW_COLS, HEAD_DIM)
        blocks = selected // WINDOW_COLS
        records = inputs["extra_indices_in_kvcache"].long()
        self.cmp = npu(
            compressed[records].view(tokens * blocks, WINDOW_COLS, 1, HEAD_DIM)
        )
        self.slots = npu(
            torch.stack(
                (torch.arange(tokens), torch.full((tokens,), WINDOW_COLS - 1)), -1
            ).to(torch.int32)
        )
        self.ori_table = npu(
            torch.arange(tokens, dtype=torch.int32).view(tokens, 1).expand(-1, blocks)
        )
        self.cmp_table = npu(
            torch.arange(tokens * blocks, dtype=torch.int32).view(tokens, blocks)
        )
        self.cmp_sparse_indices = npu(
            torch.arange(selected, dtype=torch.int32)
            .view(1, 1, -1)
            .expand(tokens, -1, -1)
        )
        self.cu_seqlens_q = npu(torch.arange(tokens + 1, dtype=torch.int32))
        self.seq_lens = npu(torch.full((tokens,), selected, dtype=torch.int32))
        self.metadata = ops.npu_sparse_flash_mla_metadata(
            heads,
            1,
            HEAD_DIM,
            cu_seqlens_q=self.cu_seqlens_q,
            seqused_ori_kv=self.seq_lens,
            seqused_cmp_kv=self.seq_lens,
            cmp_residual_kv=None,
            batch_size=tokens,
            max_seqlen_q=1,
            max_seqlen_ori_kv=selected,
            max_seqlen_cmp_kv=selected,
            ori_topk=0,
            ori_topk_length=None,
            cmp_topk=selected,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=WINDOW_COLS - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            has_ori_kv=True,
            has_cmp_kv=True,
        )

    def __call__(self, hidden):
        ops, tokens = self.ops, self.tokens
        wqa, wqb, wkv = self.weights
        rope = [HEAD_DIM - ROPE_DIM, HEAD_DIM]
        hidden_i8, hidden_scale = torch_npu.npu_dynamic_quant(hidden)
        q_a = torch_npu.npu_quant_matmul(
            hidden_i8, *wqa, pertoken_scale=hidden_scale, output_dtype=torch.bfloat16
        )
        q_a, _ = torch_npu.npu_rms_norm(q_a, self.gamma_q, epsilon=RMS_EPS)
        q_a_i8, q_a_scale = torch_npu.npu_dynamic_quant(q_a)
        q = torch_npu.npu_quant_matmul(
            q_a_i8, *wqb, pertoken_scale=q_a_scale, output_dtype=torch.bfloat16
        ).view(tokens, 1, self.heads, HEAD_DIM)
        kv = torch_npu.npu_quant_matmul(
            hidden_i8, *wkv, pertoken_scale=hidden_scale, output_dtype=torch.bfloat16
        )
        kv, _ = torch_npu.npu_rms_norm(kv, self.gamma_kv, epsilon=RMS_EPS)
        kv = kv.view(tokens, 1, 1, HEAD_DIM)
        ops.inplace_partial_rotary_mul(q, self.cos, self.sin, "interleave", rope)
        ops.inplace_partial_rotary_mul(kv, self.cos, self.sin, "interleave", rope)
        ops.npu_scatter_nd_update_sk(
            self.plane, self.slots, kv.view(tokens, 1, HEAD_DIM)
        )
        return ops.npu_sparse_flash_mla(
            q.view(tokens, self.heads, HEAD_DIM),
            ori_kv=self.ori,
            cmp_kv=self.cmp,
            ori_sparse_indices=None,
            ori_topk_length=None,
            cmp_sparse_indices=self.cmp_sparse_indices,
            ori_block_table=self.ori_table,
            cmp_block_table=self.cmp_table,
            cu_seqlens_q=self.cu_seqlens_q,
            seqused_ori_kv=self.seq_lens,
            seqused_cmp_kv=self.seq_lens,
            cmp_residual_kv=None,
            sinks=self.sink,
            metadata=self.metadata,
            softmax_scale=HEAD_DIM**-0.5,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=WINDOW_COLS - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            topk_value_mode=1,
            return_softmax_lse=False,
        )[0]


def _startup_opp_path():
    """ASCEND_CUSTOM_OPP_PATH as the process was started with it: ``os.environ``
    may get vllm-ascend's package prepended later (other benchmarks call
    ``enable_custom_op`` when they are imported), too late for the runtime."""
    try:
        with open("/proc/self/environ", "rb") as environ:
            entries = environ.read().split(b"\0")
    except OSError:
        return os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    name = b"ASCEND_CUSTOM_OPP_PATH="
    return next(
        (entry[len(name) :].decode() for entry in entries if entry.startswith(name)), ""
    )


def _load_vllm_ops():
    """(torch.ops._C_ascend of the installed vllm-ascend or None, why it is None)."""
    try:
        import vllm_ascend
        from vllm_ascend.utils import enable_custom_op
    except ImportError as exc:
        return None, f"vllm-ascend is not installed ({exc})"
    package = os.path.join(
        os.path.dirname(vllm_ascend.__file__),
        "_cann_ops_custom",
        "vendors",
        "custom_transformer",
    )
    if package not in _startup_opp_path().split(os.pathsep):
        return None, (
            "vllm-ascend's op package was not loaded by this process; start it with "
            f"ASCEND_CUSTOM_OPP_PATH={package}:$ASCEND_CUSTOM_OPP_PATH"
        )
    if not enable_custom_op() or not hasattr(
        torch.ops._C_ascend, "npu_sparse_flash_mla"
    ):
        return (
            None,
            "the installed vllm-ascend does not provide the V4.1-Flash operators",
        )
    return torch.ops._C_ascend, None


class MegaMlaBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPES = CORE_SHAPES
    DEFAULT_SHAPE_DESC = "tokens, heads, kv_cols"

    def __init__(self, ops, baseline_reason, **kwargs):
        super().__init__(torch_op=self._baseline if ops is not None else None, **kwargs)
        self._ops = ops
        self._baseline_reason = baseline_reason
        self._v41 = None
        self._shape = None

    def _baseline(self, hidden_states, *_):
        return self._v41(hidden_states)

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = CORE_SHAPES

    def record_shapes(self, *_):
        return self._shape

    def get_input_iter(self, dtype):
        assert dtype is torch.bfloat16
        device = flaggems_vllm.device
        for self._shape in self.shapes:
            inputs = _make_inputs(*self._shape)
            self._v41 = None if self._ops is None else _VllmAscendV41(self._ops, inputs)
            out = torch.empty(
                (self._shape[0], self._shape[1], HEAD_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
            yield (
                *[value.to(device) for value in inputs.values()],
                out,
            )

    def run(self):
        records = TEST_RESULTS.get(self.op_name, {}).get("details", [])
        first = len(records)
        super().run()
        for record in TEST_RESULTS.get(self.op_name, {}).get("details", [])[first:]:
            if self._baseline_reason:
                record["native_baseline_skip_reason"] = self._baseline_reason


@pytest.mark.mega_mla
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="mega_mla runs on Ascend 910B"
)
def test_mega_mla():
    try:
        from flaggems_vllm.runtime.backend._ascend.ops.mega_mla import (  # noqa: F401
            mega_mla,
        )
    except (AttributeError, ImportError):
        pytest.skip(
            "mega_mla needs triton.experimental.tle.dsa.ascend (a FlagTree build)"
        )
    ops, reason = _load_vllm_ops()
    MegaMlaBenchmark(ops, reason, op_name="mega_mla", gems_op=_mega_mla).run()
