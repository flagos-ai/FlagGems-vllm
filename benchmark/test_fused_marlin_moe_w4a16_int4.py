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

import functools
import gc
import inspect
from itertools import groupby
from pathlib import Path

import pytest
import torch

import flaggems_vllm

# vLLM imports (baseline). Optional: when vllm is not installed (e.g. in CI),
# the entire benchmark is skipped via the skipif marker below.
try:
    from vllm import _custom_ops as _vllm_custom_ops

    try:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            fused_marlin_moe as vllm_fused_marlin_moe,
        )
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "vllm.model_executor.layers.fused_moe.experts",
            "vllm.model_executor.layers.fused_moe.experts.marlin_moe",
        }:
            raise
        from vllm.model_executor.layers.fused_moe.fused_marlin_moe import (
            fused_marlin_moe as vllm_fused_marlin_moe,
        )

    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
        marlin_quantize,
    )
    from vllm.scalar_type import scalar_types

    VLLM_QUANT_TYPE = scalar_types.uint4b8
    HAS_VLLM_FUSED_MARLIN_MOE = True
except ImportError:
    HAS_VLLM_FUSED_MARLIN_MOE = False

# vLLM 0.6.2 on Hygon registers no Marlin MoE ops (torch.ops._moe_C is empty),
# so the Hygon path compares against the native Triton fused_experts kernel.
# vLLM-MetaX 0.23's fused_experts wrapper reads a quant config field vLLM
# no longer has, so MetaX calls outplace_fused_experts.
try:
    if flaggems_vllm.vendor_name == "metax":
        from vllm_metax.model_executor.layers.fused_moe.fused_moe import (
            outplace_fused_experts as vllm_fused_experts,
        )
    else:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            fused_experts as vllm_fused_experts,
        )

    HAS_VLLM_FUSED_EXPERTS = True
except ImportError:
    HAS_VLLM_FUSED_EXPERTS = False

# FlagGems wrapper under test
from flaggems_vllm.ops.fused_marlin_moe import QUANT_TYPE_UINT4B8
from flaggems_vllm.ops.fused_marlin_moe import fused_marlin_moe as gems_fused_marlin_moe
from flaggems_vllm.runtime import torch_device_fn

from . import base


# vLLM 0.32 removed the permutation input for non-act-order Marlin weights.
def repack(qweight, perm, size_k, size_n, num_bits):
    if "perm" in inspect.signature(_vllm_custom_ops.gptq_marlin_repack).parameters:
        return _vllm_custom_ops.gptq_marlin_repack(
            qweight, perm, size_k, size_n, num_bits
        )
    return _vllm_custom_ops.gptq_marlin_repack(qweight, size_k, size_n, num_bits)


def repack_gptq_experts(codes, scales, group_size, bits):
    """Convert the candidate's packed GPTQ weights and scales to Marlin layout."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_permute_scales,
    )

    experts, n, packed_k = codes.shape
    k = packed_k * (8 // bits)
    perm = codes.new_empty(0, dtype=torch.int32)
    weights, native_scales = [], []
    for e in range(experts):
        weights.append(
            repack(codes[e].view(torch.int32).T.contiguous(), perm, k, n, bits)
        )
        native_scales.append(
            marlin_permute_scales(scales[e].T.contiguous(), k, n, group_size)
        )
    return torch.stack(weights), torch.stack(native_scales)


def _expert_bank(experts, out_dim, in_dim, dtype, encode):
    # Bound the source weights and repacking temporaries independently of E.
    chunk = max(1, (64 << 20) // (out_dim * in_dim * dtype.itemsize))
    for start in range(0, experts, chunk):
        count = min(chunk, experts - start)
        source = torch.randn(count, out_dim, in_dim, device="cuda", dtype=dtype).div_(
            10
        )
        encoded = encode(source)
        if start == 0:
            banks = [x.new_empty((experts, *x.shape[1:])) for x in encoded]
        for bank, x in zip(banks, encoded):
            bank[start : start + count].copy_(x)
    return banks


# FlagOSTune f4f65a7d, DeepSeek-V4-Flash: top ten by merged count across four traces.
MARLIN_TRACE_TOP10 = [
    (tokens, 256, 4096, 256, 6)
    for tokens in (16384, 496, 512, 1, 104, 112, 120, 128, 136, 144)
]


def nvidia_marlin_inputs(shapes, dtype, encode):
    """Keep one pair of packed projections for each consecutive expert geometry."""
    for (experts, hidden, intermediate), cases in groupby(shapes, key=lambda s: s[1:4]):
        up = _expert_bank(experts, intermediate * 2, hidden, dtype, encode)
        down = _expert_bank(experts, hidden, intermediate, dtype, encode)
        for tokens, _, _, _, topk in cases:
            x = torch.randn(tokens, hidden, device="cuda", dtype=dtype)
            logits = torch.randn(tokens, experts, device="cuda", dtype=torch.float32)
            weights, ids = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
            weights /= weights.sum(dim=-1, keepdim=True)
            yield x, up[0], down[0], up[1], down[1], up[2], down[2], up[3], down[
                3
            ], weights, ids
        del up, down


def is_supported_device():
    if flaggems_vllm.fused_marlin_moe is gems_fused_marlin_moe:
        return False
    if flaggems_vllm.vendor_name in ("hygon", "metax", "mthreads"):
        return True
    if flaggems_vllm.vendor_name != "nvidia" or flaggems_vllm.device != "cuda":
        return False
    return torch.cuda.get_device_capability()[0] == 9


SUPPORTED_DEVICE = is_supported_device()
HAS_REQUIRED_VLLM = (
    HAS_VLLM_FUSED_EXPERTS
    if flaggems_vllm.vendor_name in ("hygon", "metax", "mthreads")
    else HAS_VLLM_FUSED_MARLIN_MOE
)

GROUP_SIZE = 128

if flaggems_vllm.vendor_name == "ascend":
    from importlib.util import find_spec

    HAS_REQUIRED_VLLM = find_spec("vllm_ascend") is not None
    SUPPORTED_DEVICE = (
        flaggems_vllm.fused_marlin_moe is not gems_fused_marlin_moe
        and HAS_REQUIRED_VLLM
    )

# -----------------------------------------------------------------------------
# Hygon path helpers. The Hygon backend consumes plain output-major uint4b8
# weights; the baseline is vLLM's native BF16 Triton fused_experts running the
# same decoded weights. Both implementations are checked against a PyTorch
# fp32 reference on every benchmarked shape before timing them.
# -----------------------------------------------------------------------------


def _hygon_reference(hidden_states, w1_ref, w2_ref, topk_weights, topk_ids):
    """PyTorch SwiGLU MoE ground truth, rounding each GEMM stage into the
    activation dtype like the Hygon kernel."""
    dtype = hidden_states.dtype
    accumulation_dtype = torch.float64 if dtype == torch.float16 else torch.float32
    m, k = hidden_states.shape
    topk = topk_ids.shape[1]
    flat_ids = topk_ids.flatten()
    flat_weights = topk_weights.flatten()
    result = torch.zeros((m * topk, k), dtype=dtype, device=hidden_states.device)
    for expert in range(w1_ref.shape[0]):
        routes = torch.where(flat_ids == expert)[0]
        if routes.numel() == 0:
            continue
        x = hidden_states[routes // topk].to(accumulation_dtype)
        gate_up = x @ w1_ref[expert].to(accumulation_dtype).T
        gate, up = gate_up.to(dtype).float().chunk(2, -1)
        act = (torch.nn.functional.silu(gate) * up).to(dtype)
        out = (
            act.to(accumulation_dtype) @ w2_ref[expert].to(accumulation_dtype).T
        ).float()
        result[routes] = (out * flat_weights[routes, None].float()).to(dtype)
    return result.view(m, topk, k).float().sum(1).to(dtype)


def _hygon_relative_errors(actual, expected):
    delta = actual.float() - expected.float()
    rms = (
        delta.square().mean().sqrt()
        / expected.float().square().mean().sqrt().clamp_min(1e-12)
    )
    peak = delta.abs().max() / expected.float().abs().max().clamp_min(1e-12)
    return rms.item(), peak.item()


def _hygon_dequant_int4(w_q, scales):
    """Decode plain-layout uint4b8 codes to activation dtype, one expert at a
    time to bound scratch memory."""
    num_experts, out_dim, packed_k = w_q.shape
    in_dim = packed_k * 2
    ref = torch.empty(
        (num_experts, out_dim, in_dim), device=w_q.device, dtype=scales.dtype
    )
    for expert in range(num_experts):
        lo = w_q[expert].to(torch.int32) & 15
        hi = w_q[expert].to(torch.int32) >> 4
        codes = torch.stack((lo, hi), dim=-1).reshape(out_dim, in_dim)
        expanded = scales[expert].float().repeat_interleave(GROUP_SIZE, dim=-1)
        ref[expert] = ((codes - 8).float() * expanded).to(scales.dtype)
    return ref


_HYGON_ADDRESS_PATCH = None


def _hygon_ensure_vllm_expert_offset_int64(weights):
    """Process-local 64-bit addressing fix for the installed vLLM 0.6.2 kernel.

    The Triton expert offset in vllm 0.6.2's fused_moe kernel is int32; on
    gfx936 its generated buffer load also has a 2 GiB resource range, so large
    expert banks overflow. Patch the JIT source of this benchmark process's
    kernel only; the installed package is not modified.
    """
    global _HYGON_ADDRESS_PATCH
    if _HYGON_ADDRESS_PATCH is not None and (
        _HYGON_ADDRESS_PATCH["address_patch"]
        or _HYGON_ADDRESS_PATCH.get("already_int64")
    ):
        return _HYGON_ADDRESS_PATCH
    required = any(
        sum((size - 1) * stride for size, stride in zip(w.shape, w.stride()))
        * w.element_size()
        + w.element_size()
        >= 2**31 - 2
        for w in weights
    )
    if not required:
        print("HYGON_VLLM_ADDRESS", dict(address_patch=False), flush=True)
        return dict(address_patch=False)
    import hashlib
    import importlib
    import importlib.util
    import sys
    import tempfile
    from pathlib import Path

    module = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    original = module.fused_moe_kernel.src
    before = "off_experts = tl.load(expert_ids_ptr + pid_m)"
    after = before + ".to(tl.int64)"
    if after in original:
        _HYGON_ADDRESS_PATCH = dict(address_patch=False, already_int64=True)
        print("HYGON_VLLM_ADDRESS", _HYGON_ADDRESS_PATCH, flush=True)
        return _HYGON_ADDRESS_PATCH
    if original.count(before) != 1:
        raise RuntimeError(
            "Unexpected vLLM source; review the address fix before benchmarking"
        )
    patched = original.replace(before, after, 1)
    patch_dir = tempfile.TemporaryDirectory(prefix="hygon-vllm-address-")
    path = Path(patch_dir.name) / "reference.py"
    path.write_text(
        "import triton\nimport triton.language as tl\n\n@triton.jit\n" + patched
    )
    name = "_hygon_vllm_address_reference"
    spec = importlib.util.spec_from_file_location(name, path)
    copied = importlib.util.module_from_spec(spec)
    sys.modules[name] = copied
    spec.loader.exec_module(copied)
    module.fused_moe_kernel = copied.fused_moe_kernel
    # Keep the temporary directory alive for the process lifetime.
    _hygon_ensure_vllm_expert_offset_int64._patch_dir = patch_dir
    _HYGON_ADDRESS_PATCH = dict(
        address_patch=True,
        original_kernel_sha256=hashlib.sha256(original.encode()).hexdigest(),
        patched_kernel_sha256=hashlib.sha256(patched.encode()).hexdigest(),
    )
    print("HYGON_VLLM_ADDRESS", _HYGON_ADDRESS_PATCH, flush=True)
    return _HYGON_ADDRESS_PATCH


def _make_hygon_weights(num_experts, hidden_size, intermediate_size, dtype):
    """Plain-layout uint4b8 weight bank plus the same weights decoded for the
    native BF16 fused_experts baseline."""
    torch.manual_seed(7)
    device = flaggems_vllm.device
    w1 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        device=device,
        dtype=torch.uint8,
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        device=device,
        dtype=torch.uint8,
    )
    w1_scale = (
        torch.rand(
            (num_experts, 2 * intermediate_size, hidden_size // GROUP_SIZE),
            device=device,
        )
        * 0.02
        + 0.02
    ).to(dtype)
    w2_scale = (
        torch.rand(
            (num_experts, hidden_size, intermediate_size // GROUP_SIZE),
            device=device,
        )
        * 0.02
        + 0.02
    ).to(dtype)
    w1_bf16 = _hygon_dequant_int4(w1, w1_scale)
    w2_bf16 = _hygon_dequant_int4(w2, w2_scale)
    return (w1, w2, w1_scale, w2_scale, w1_bf16, w2_bf16)


def _hygon_verify(op_name, config, inputs):
    """Check both implementations against the fp32 reference before timing."""
    hidden_states, _, _, _, _, w1_bf16, w2_bf16, _, _, topk_weights, topk_ids = inputs
    expected = _hygon_reference(hidden_states, w1_bf16, w2_bf16, topk_weights, topk_ids)
    checks = [("flaggems", _gems_call(*inputs))]
    if HAS_REQUIRED_VLLM:
        checks.append(("vllm", _vllm_baseline(*inputs)))
    errors = []
    for name, output in checks:
        rms, peak = _hygon_relative_errors(output, expected)
        assert rms < 0.01 and peak < 0.02, (
            f"{op_name} {config}: {name} mismatch against fp32 reference "
            f"(relative_rms={rms}, relative_peak={peak})"
        )
        errors.append((name, round(rms, 6), round(peak, 6)))
    print(f"HYGON_VERIFY {config} {errors}", flush=True)


def _wna16_quantize_per_expert(w_fp):
    """
    Per-expert GPTQ-style INT4 quantization for FlagGems wna16 kernel layout.

    Input  w_fp: (E, out_dim, in_dim), bf16/fp16
    Output w_q:   (E, out_dim, in_dim // 2), uint8 (two nibbles per byte)
           scales: (E, out_dim, in_dim // GROUP_SIZE), same dtype as w_fp
    """
    E, out_dim, in_dim = w_fp.shape
    assert in_dim % GROUP_SIZE == 0
    w_q = torch.empty(E, out_dim, in_dim // 2, device=w_fp.device, dtype=torch.uint8)
    scales = torch.empty(
        E, out_dim, in_dim // GROUP_SIZE, device=w_fp.device, dtype=w_fp.dtype
    )
    for e in range(E):
        q_e, sc_e = _quantize_uint4b8(w_fp[e])
        w_q[e] = q_e[:, 1::2] * 16 + q_e[:, ::2]
        scales[e] = sc_e
    return w_q, scales


def _quantize_uint4b8(w):
    """
    Symmetric per-group GPTQ uint4b8 quantization without vLLM.

    Matches vllm quantize_weights(w.T, scalar_types.uint4b8, GROUP_SIZE,
    zero_points=False): scale = max(|max| / 7, |min| / 8) per group of
    GROUP_SIZE input channels, codes clamped to [-8, 7] and biased by +8.

    Input  w:      (out_dim, in_dim), bf16/fp16
    Output codes:  (out_dim, in_dim), uint8 in [0, 15]
           scales: (out_dim, in_dim // GROUP_SIZE), same dtype as w
    """
    out_dim, in_dim = w.shape
    grouped = w.reshape(out_dim, in_dim // GROUP_SIZE, GROUP_SIZE)
    max_val = grouped.amax(dim=-1, keepdim=True)
    min_val = grouped.amin(dim=-1, keepdim=True)
    scales = torch.maximum((max_val / 7).abs(), (min_val / -8).abs())
    codes = torch.round(grouped / scales).int().clamp(-8, 7) + 8
    return codes.reshape(out_dim, in_dim).to(torch.uint8), scales.squeeze(-1)


def _marlin_quantize_per_expert(w_fp):
    """
    Per-expert Marlin-layout INT4 quantization for vLLM's fused_marlin_moe.

    Input  w_fp: (E, out_dim, in_dim), bf16/fp16
    Output qweight: stacked (E, ...), int32 (Marlin packed layout)
           scales:  stacked (E, ...), same dtype as w_fp
    """
    qweight_l, scales_l = [], []
    E = w_fp.shape[0]
    for e in range(E):
        # marlin_quantize expects (in_dim, out_dim)
        _, qw, sc, _, _, _ = marlin_quantize(
            w_fp[e].T.contiguous(), VLLM_QUANT_TYPE, GROUP_SIZE, act_order=False
        )
        qweight_l.append(qw)
        scales_l.append(sc)
    qweight = torch.stack(qweight_l, dim=0).contiguous()
    scales = torch.stack(scales_l, dim=0).contiguous()
    return qweight, scales


class FusedMarlinMoEW4A16INT4Benchmark(base.Benchmark):
    """
    Benchmark for fused_marlin_moe W4A16 INT4 (fused-dequant MoE GEMM).

    Compares FlagGems' Triton wna16 kernel against vLLM's Marlin CUDA kernel.
    Both consume per-group-128 GPTQ uint4b8 weights (different packed layouts).
    """

    DEFAULT_SHAPE_DESC = "M, E, K, N, topk"

    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name=op_name, torch_op=torch_op, dtypes=dtypes)
        self._active_case = None
        if not HAS_REQUIRED_VLLM:
            # Without the vLLM baseline, time the FlagGems kernel only.
            print("required vLLM baseline is unavailable; recording latency only")
            self.metrics = ["latency"]

    def unpack_to_args_kwargs(self, input_tuple):
        args, kwargs = super().unpack_to_args_kwargs(input_tuple)
        self._active_case = (args, kwargs)
        return args, kwargs

    def _release_case(self, case):
        case.clear()
        if self._active_case is not None:
            self._active_case[0].clear()
            self._active_case[1].clear()
            self._active_case = None
        gc.collect()

    def set_shapes(self, shape_file_path=None):
        if (
            shape_file_path
            and Path(shape_file_path).resolve()
            != Path(__file__).with_name("core_shapes.yaml").resolve()
        ):
            return super().set_shapes(shape_file_path)
        self.shape_desc = self.DEFAULT_SHAPE_DESC
        # The four production MoE architectures over the decode token range (1 .. 256).
        self.shapes = [
            # Mixtral-8x7B
            (1, 8, 4096, 14336, 2),
            (4, 8, 4096, 14336, 2),
            (8, 8, 4096, 14336, 2),
            (16, 8, 4096, 14336, 2),
            (32, 8, 4096, 14336, 2),
            (64, 8, 4096, 14336, 2),
            (128, 8, 4096, 14336, 2),
            (256, 8, 4096, 14336, 2),
            # DeepSeek-V3 (TP=8 shard)
            (1, 256, 7168, 2048, 8),
            (4, 256, 7168, 2048, 8),
            (8, 256, 7168, 2048, 8),
            (16, 256, 7168, 2048, 8),
            (32, 256, 7168, 2048, 8),
            (64, 256, 7168, 2048, 8),
            (128, 256, 7168, 2048, 8),
            (256, 256, 7168, 2048, 8),
            # Qwen3-5-397B-A17B
            (1, 512, 4096, 1024, 10),
            (4, 512, 4096, 1024, 10),
            (8, 512, 4096, 1024, 10),
            (16, 512, 4096, 1024, 10),
            (32, 512, 4096, 1024, 10),
            (64, 512, 4096, 1024, 10),
            (128, 512, 4096, 1024, 10),
            (256, 512, 4096, 1024, 10),
            # DeepSeek-V4-Flash
            (1, 256, 4096, 2048, 6),
            (4, 256, 4096, 2048, 6),
            (8, 256, 4096, 2048, 6),
            (16, 256, 4096, 2048, 6),
            (32, 256, 4096, 2048, 6),
            (64, 256, 4096, 2048, 6),
            (128, 256, 4096, 2048, 6),
            (256, 256, 4096, 2048, 6),
        ]
        if flaggems_vllm.vendor_name == "nvidia":
            self.shapes.extend(MARLIN_TRACE_TOP10)

    def get_input_iter(self, cur_dtype):
        if flaggems_vllm.vendor_name == "nvidia":

            def encode(w):
                q, scales = _wna16_quantize_per_expert(w)
                native_q, native_scales = repack_gptq_experts(q, scales, GROUP_SIZE, 4)
                return q, scales, native_q, native_scales

            yield from nvidia_marlin_inputs(self.shapes, cur_dtype, encode)
            return
        if flaggems_vllm.vendor_name == "hygon":
            yield from self._get_hygon_input_iter(cur_dtype)
            return
        for config in self.shapes:
            yield from self._gen(config, cur_dtype)

    def _get_hygon_input_iter(self, dtype):
        geometry = None
        weights = None
        for config in self.shapes:
            num_tokens, num_experts, hidden_size, intermediate_size, top_k = config
            next_geometry = (num_experts, hidden_size, intermediate_size)
            if geometry != next_geometry:
                # Drop the previous geometry's tensors before allocating the new
                # bank; generator locals keep them alive otherwise.
                weights = inputs = None
                w1, w2, w1_scale, w2_scale, w1_bf16, w2_bf16 = [None] * 6
                torch.cuda.empty_cache()
                weights = _make_hygon_weights(
                    num_experts, hidden_size, intermediate_size, dtype
                )
                if HAS_REQUIRED_VLLM:
                    _hygon_ensure_vllm_expert_offset_int64([weights[4], weights[5]])
                geometry = next_geometry
            w1, w2, w1_scale, w2_scale, w1_bf16, w2_bf16 = weights
            torch.manual_seed(7 + num_tokens)
            hidden_states = (
                torch.randn((num_tokens, hidden_size), device=flaggems_vllm.device)
                * 0.1
            ).to(dtype)
            topk_ids = (
                torch.rand((num_tokens, num_experts), device=flaggems_vllm.device)
                .topk(top_k, dim=-1)
                .indices
            )
            topk_weights = torch.softmax(
                torch.randn((num_tokens, top_k), device=flaggems_vllm.device),
                dim=-1,
            )
            inputs = (
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                w1_bf16,
                w2_bf16,
                None,
                None,
                topk_weights,
                topk_ids,
            )
            _hygon_verify(self.op_name, config, inputs)
            yield inputs

    def _gen(self, config, dtype):
        num_tokens, num_experts, hidden_size, intermediate_size, topk = config
        device = flaggems_vllm.device

        hidden_states = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)

        # Original FP weights (kept only as source for both quantizers).
        w1_fp = (
            torch.randn(
                num_experts,
                intermediate_size * 2,
                hidden_size,
                device=device,
                dtype=dtype,
            )
            / 10.0
        )
        w2_fp = (
            torch.randn(
                num_experts,
                hidden_size,
                intermediate_size,
                device=device,
                dtype=dtype,
            )
            / 10.0
        )

        # FlagGems wna16 layout
        w1_q_wna16, w1_scale_wna16 = _wna16_quantize_per_expert(w1_fp)
        w2_q_wna16, w2_scale_wna16 = _wna16_quantize_per_expert(w2_fp)

        if not HAS_REQUIRED_VLLM:
            # Latency-only run: no baseline weights are needed.
            w1_q_marlin = w1_scale_marlin = w2_q_marlin = w2_scale_marlin = None
        elif flaggems_vllm.vendor_name in ("metax", "mthreads"):
            # Plain INT4 weights are consumed directly by MetaX / MUSA vLLM.
            w1_q_marlin, w1_scale_marlin = w1_q_wna16, w1_scale_wna16
            w2_q_marlin, w2_scale_marlin = w2_q_wna16, w2_scale_wna16
        else:
            w1_q_marlin, w1_scale_marlin = _marlin_quantize_per_expert(w1_fp)
            w2_q_marlin, w2_scale_marlin = _marlin_quantize_per_expert(w2_fp)

        del w1_fp, w2_fp
        torch_device_fn.empty_cache()

        # Routing
        gating = torch.randn(
            num_tokens, num_experts, device=device, dtype=torch.float32
        )
        topk_weights, topk_ids = torch.topk(torch.softmax(gating, dim=-1), topk, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        # vLLM requires fp32 topk_weights; FlagGems wrapper is dtype-agnostic.

        # Both ops get the same list; clear it after yielding so the previous
        # weight bank is freed before the next shape allocates.
        case = [
            hidden_states,
            w1_q_wna16,
            w2_q_wna16,
            w1_scale_wna16,
            w2_scale_wna16,
            w1_q_marlin,
            w2_q_marlin,
            w1_scale_marlin,
            w2_scale_marlin,
            topk_weights,
            topk_ids,
        ]
        try:
            yield case
        finally:
            self._release_case(case)


def _vllm_baseline(
    hidden_states,
    w1_q_wna16,
    w2_q_wna16,
    w1_scale_wna16,
    w2_scale_wna16,
    w1_q_marlin,
    w2_q_marlin,
    w1_scale_marlin,
    w2_scale_marlin,
    topk_weights,
    topk_ids,
):
    """Baseline: vLLM's CUDA Marlin fused_marlin_moe (NVIDIA) or native BF16
    fused_experts (Hygon)."""
    if flaggems_vllm.vendor_name == "metax":
        return vllm_fused_experts(
            hidden_states,
            w1_q_wna16,
            w2_q_wna16,
            topk_weights,
            topk_ids,
            use_int4_w4a16=True,
            w1_scale=w1_scale_wna16,
            w2_scale=w2_scale_wna16,
            block_shape=[0, GROUP_SIZE],
        )
    if flaggems_vllm.vendor_name == "mthreads":
        from vllm.model_executor.layers.fused_moe.config import (
            int4_w4a16_moe_quant_config,
        )

        return vllm_fused_experts(
            hidden_states,
            w1_q_wna16,
            w2_q_wna16,
            topk_weights,
            topk_ids,
            quant_config=int4_w4a16_moe_quant_config(
                w1_scale_wna16, w2_scale_wna16, None, None, block_shape=[0, GROUP_SIZE]
            ),
        )
    if flaggems_vllm.vendor_name == "hygon":
        return vllm_fused_experts(
            hidden_states,
            w1_q_marlin,
            w2_q_marlin,
            topk_weights,
            topk_ids,
        )
    return vllm_fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1_q_marlin,
        w2=w2_q_marlin,
        bias1=None,
        bias2=None,
        w1_scale=w1_scale_marlin,
        w2_scale=w2_scale_marlin,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=VLLM_QUANT_TYPE.id,
    )


def _gems_call(
    hidden_states,
    w1_q_wna16,
    w2_q_wna16,
    w1_scale_wna16,
    w2_scale_wna16,
    w1_q_marlin,
    w2_q_marlin,
    w1_scale_marlin,
    w2_scale_marlin,
    topk_weights,
    topk_ids,
):
    """FlagGems' Triton wna16 fused_marlin_moe (Phase 2)."""
    return flaggems_vllm.fused_marlin_moe_w4a16(
        hidden_states=hidden_states,
        w1=w1_q_wna16,
        w2=w2_q_wna16,
        bias1=None,
        bias2=None,
        w1_scale=w1_scale_wna16,
        w2_scale=w2_scale_wna16,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=QUANT_TYPE_UINT4B8,
    )


@pytest.mark.fused_marlin_moe_w4a16
@pytest.mark.skipif(
    not SUPPORTED_DEVICE,
    reason="requires NVIDIA Hopper, Ascend, Hygon, MetaX, or Moore Threads",
)
def test_fused_marlin_moe_w4a16_int4():
    """
    Benchmark FlagGems fused_marlin_moe (Triton wna16) vs vLLM fused_marlin_moe
    (CUDA Marlin) on Hopper, or vs vLLM native BF16 fused_experts on Hygon.
    Both run GPTQ uint4b8 + per-group-128 W4A16 GEMM.
    """
    if flaggems_vllm.vendor_name == "ascend":
        AscendMarlinBenchmark(4, QUANT_TYPE_UINT4B8).run()
        return
    bench = FusedMarlinMoEW4A16INT4Benchmark(
        op_name="fused_marlin_moe_w4a16",
        torch_op=_vllm_baseline,
        dtypes=[torch.bfloat16],
    )
    bench.base_variant = "int4"
    bench.set_gems(_gems_call)
    bench.run()


# -----------------------------------------------------------------------------
# Ascend native single-device vLLM-Ascend MoE baselines for W4A16 & W8A16.
# -----------------------------------------------------------------------------


def _ascend_core_shapes(tokens):
    # Mixtral-8x7B, DeepSeek-V3 TP8, Qwen3.5-397B, and DeepSeek-V4-Flash.
    return [
        (m, *geometry)
        for geometry in (
            (8, 4096, 14336, 2),
            (256, 7168, 2048, 8),
            (512, 4096, 1024, 10),
            (256, 4096, 2048, 6),
        )
        for m in tokens
    ]


def _ascend_vllm_runtime():
    from vllm_ascend.ops.fused_moe import moe_mlp
    from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
    from vllm_ascend.quantization.quant_type import QuantType

    try:
        from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
    except ImportError:
        apply_moe_mlp = None

    if apply_moe_mlp is not None:
        from vllm_ascend.ops.fused_moe.dataclass.fused_experts import (
            build_fused_experts_input,
        )
        from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
        from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
            build_token_dispatch_input,
        )
    else:
        from vllm_ascend.ops.fused_moe.moe_runtime_args import (
            build_fused_experts_input,
            build_mlp_compute_input,
            build_token_dispatch_input,
        )
    return (
        moe_mlp,
        TokenDispatcherWithAllGather,
        QuantType,
        apply_moe_mlp,
        build_fused_experts_input,
        build_mlp_compute_input,
        build_token_dispatch_input,
    )


@functools.lru_cache(maxsize=16)
def _ascend_dispatcher(experts, topk):
    from vllm_ascend.utils import enable_custom_op

    _, TokenDispatcherWithAllGather, *_ = _ascend_vllm_runtime()
    # Register the plugin extension when available. The native 0.32 MoE
    # also supports the torch_npu kernels when this returns False.
    enable_custom_op()
    return TokenDispatcherWithAllGather(
        num_experts=experts, num_local_experts=experts, top_k=topk
    )


@functools.lru_cache(maxsize=2)
def _ascend_quant_method(quant_type):
    from types import SimpleNamespace

    _, _, QuantType, *_ = _ascend_vllm_runtime()
    # Initialize only the inference hooks used by apply_moe_mlp. The normal
    # constructors also require a model runner and its global vLLM config.
    if quant_type == QuantType.W4A16:
        from vllm_ascend.quantization.methods.wna16.w4a16 import (
            AscendW4A16FusedMoEMethod,
        )

        method = object.__new__(AscendW4A16FusedMoEMethod)
        method.num_bits = 4
        method.pack_factor = 8
        method.group_size = 128
    else:
        from vllm_ascend.ops.fused_moe.routed_experts import (
            AscendUnquantizedFusedMoEMethod,
        )

        method = object.__new__(AscendUnquantizedFusedMoEMethod)
        method.moe = SimpleNamespace(has_bias=False)
        method.lora_context = None
        method._lora_routing = None
    method.dynamic_eplb = False
    return method


def _ascend_native_moe(
    x, w1, w2, probabilities, ids, s1=None, s2=None, z1=None, z2=None
):
    from types import SimpleNamespace

    (
        moe_mlp,
        _,
        QuantType,
        apply_moe_mlp,
        build_fused_experts_input,
        build_mlp_compute_input,
        build_token_dispatch_input,
    ) = _ascend_vllm_runtime()
    routing = _ascend_dispatcher(w1.shape[0], ids.shape[1])
    quant_type = QuantType.NONE if s1 is None else QuantType.W4A16
    kwargs = {}
    if s1 is not None:
        kwargs.update(w1_scale=s1, w2_scale=s2, w1_offset=z1, w2_offset=z2)
    if apply_moe_mlp is not None:
        kwargs["layer"] = SimpleNamespace(
            w13_weight=w1,
            w2_weight=w2,
            w13_weight_packed=w1,
            w2_weight_packed=w2,
            w13_weight_scale=s1,
            w2_weight_scale=s2,
            w13_weight_offset=z1,
            w2_weight_offset=z2,
        )
    inputs = build_fused_experts_input(
        hidden_states=x,
        topk_weights=probabilities,
        topk_ids=ids,
        w1=w1,
        w2=w2,
        quant_type=quant_type,
        dynamic_eplb=False,
        need_trans=False,
        **kwargs,
    )
    routed = routing.token_dispatch(
        build_token_dispatch_input(fused_experts_input=inputs)
    )
    mlp = build_mlp_compute_input(
        fused_experts_input=inputs, token_dispatch_output=routed, use_fusion_ops=False
    )
    if apply_moe_mlp is not None:
        projected, _ = apply_moe_mlp(mlp, _ascend_quant_method(quant_type))
    else:
        from vllm import forward_context

        # vllm-ascend 0.26 quant_apply_mlp reads fields on the active forward context.
        prev_context = forward_context._forward_context
        if prev_context is None:
            forward_context._forward_context = SimpleNamespace(
                moe_comm_type=None,
                mc2_mask=None,
                padded_num_tokens=None,
                in_profile_run=False,
                with_quant=True,
                flash_comm_v1_enabled=False,
                in_piecewise_cudagraph=False,
            )
        try:
            projected = moe_mlp.unified_apply_mlp(mlp_compute_input=mlp)
        finally:
            if prev_context is None:
                forward_context._forward_context = None
        if isinstance(projected, tuple):
            projected, _ = projected
    return routing.token_combine(projected, routed.combine_metadata)


def _ascend_make_weights(experts, output_size, input_size, dtype, bits):
    """Prepare candidate and vendor layouts outside the timed call, one expert at a time."""
    from tests.test_fused_marlin_moe import (
        _gptq_quantize_uint4b8,
        _gptq_quantize_uint8b128,
    )

    device = flaggems_vllm.device
    codes = torch.empty(
        (experts, output_size, input_size // (8 // bits)),
        device=device,
        dtype=torch.uint8,
    )
    scales = torch.empty(
        (experts, output_size, input_size // 128), device=device, dtype=dtype
    )
    if bits == 4:
        try:
            from vllm_ascend.quantization.methods.wna16.w4a16 import pack_to_int32
        except ModuleNotFoundError:
            from vllm_ascend.quantization.methods.w4a16 import pack_to_int32

        native = torch.empty(
            (experts, input_size, output_size // 8), device=device, dtype=torch.int32
        )
    else:
        native = torch.empty(
            (experts, input_size, output_size), device=device, dtype=torch.bfloat16
        )
    for expert in range(experts):
        source = (
            torch.randn((output_size, input_size), device=device, dtype=dtype) / 10.0
        )
        if bits == 4:
            _, nibbles, scale = _gptq_quantize_uint4b8(source, 128)
            codes[expert] = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
            signed = (nibbles.to(torch.int32) - 8).T.contiguous()
            native[expert] = pack_to_int32(signed[None])[0]
        else:
            ref, codes[expert], scale = _gptq_quantize_uint8b128(source, 128)
            native[expert].copy_(ref.T)
        scales[expert] = scale
    return codes, scales, native


class AscendMarlinBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "M, E, K, N, topk"

    def __init__(self, bits, quant_type_id):
        self.bits = bits
        self.quant_type_id = quant_type_id
        self.verdicts = []
        if bits == 4:
            tokens = (1, 4, 8, 16, 32, 64, 128, 256)
        else:
            tokens = (1, 16, 64, 256, 1024, 4096, 16384)
        super().__init__(
            f"fused_marlin_moe_w{bits}a16", self.native_apply, dtypes=[torch.bfloat16]
        )
        self.base_variant = "int4" if bits == 4 else "bf16"
        self.DEFAULT_SHAPES = _ascend_core_shapes(tokens)
        self.set_gems(self.gems_apply)

    def set_shapes(self, shape_file_path=None):
        from pathlib import Path

        if (
            shape_file_path
            and Path(shape_file_path).resolve()
            != Path(__file__).with_name("core_shapes.yaml").resolve()
        ):
            return super().set_shapes(shape_file_path)
        self.shapes = self.DEFAULT_SHAPES.copy()
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def native_apply(
        self, x, w1, w2, s1, s2, native1, native2, ns1, ns2, probs, ids, *offsets
    ):
        if self.bits == 4:
            return _ascend_native_moe(
                x, native1, native2, probs, ids, ns1, ns2, *offsets
            )
        return _ascend_native_moe(x, native1, native2, probs, ids)

    def gems_apply(
        self, x, w1, w2, s1, s2, native1, native2, ns1, ns2, probs, ids, *offsets
    ):
        op = (
            flaggems_vllm.fused_marlin_moe_w4a16
            if self.bits == 4
            else flaggems_vllm.fused_marlin_moe_w8a16
        )
        return op(x, w1, w2, None, None, s1, s2, probs, ids, self.quant_type_id)

    def get_input_iter(self, dtype):
        from itertools import groupby
        from operator import itemgetter

        for geometry, cases in groupby(self.shapes, key=itemgetter(1, 2, 3)):
            if self.bits == 4:
                yield from self.int4_inputs(cases, geometry, dtype)
            else:
                yield from self.int8_inputs(cases, geometry, dtype)

    def verify(self, inputs):
        import json

        from tests.test_fused_marlin_moe import (
            _reference_w8a16_grouped,
            compute_max_diff,
        )

        x, w1, w2, s1, s2, _, _, _, _, probs, ids, *_ = inputs
        # Compute FP32 ground truth directly from quantized integer codes and
        # scales without BF16/FP16 intermediate weight rounding.
        expected = _reference_w8a16_grouped(
            x, w1, w2, probs, ids, group128=(self.bits, (s1, s2))
        )
        tol = 0.02 if self.bits == 8 else 0.04
        errors = {}
        passed = {}
        for label, op in (
            ("candidate", self.gems_apply),
            ("baseline", self.native_apply),
        ):
            output = op(*inputs)
            assert output.shape == x.shape and output.dtype == x.dtype, label
            err = compute_max_diff(output.float(), expected).item()
            errors[label] = err
            passed[label] = bool(torch.isfinite(output).all().item() and err < tol)
        shape = [
            x.shape[0],
            w1.shape[0],
            x.shape[1],
            w2.shape[-1] * (8 // self.bits),
            ids.shape[1],
        ]
        verdict = {
            "bits": self.bits,
            "shape": shape,
            "dtype": str(x.dtype),
            "tol": tol,
            "candidate_error": round(errors["candidate"], 6),
            "baseline_error": round(errors["baseline"], 6),
            "candidate_passed": passed["candidate"],
            "baseline_passed": passed["baseline"],
        }
        self.verdicts.append(verdict)
        print(f"ASCEND_VERIFY {json.dumps(verdict, sort_keys=True)}", flush=True)
        assert passed["candidate"], f"candidate failed FP32 check: {verdict}"
        assert passed["baseline"], f"baseline failed FP32 check: {verdict}"

    def int4_inputs(self, cases, geometry, dtype):
        device = flaggems_vllm.device
        e, k, n = geometry
        torch.manual_seed(0)
        w1, s1, native1 = _ascend_make_weights(e, 2 * n, k, dtype, 4)
        w2, s2, native2 = _ascend_make_weights(e, k, n, dtype, 4)
        ns1, ns2 = (
            s1.transpose(1, 2).contiguous(),
            s2.transpose(1, 2).contiguous(),
        )
        z1, z2 = torch.zeros_like(ns1), torch.zeros_like(ns2)
        for m, _, _, _, t in cases:
            torch.manual_seed(m)
            x = torch.randn((m, k), device=device, dtype=dtype) / 10.0
            p, ids = torch.softmax(torch.randn((m, e), device=device), dim=-1).topk(t)
            # Pre-cast probabilities outside the timed region so candidate and
            # baseline share identical input tensors and timing boundaries.
            p = (p / p.sum(dim=-1, keepdim=True)).to(dtype)
            ids = ids.int()
            inputs = (x, w1, w2, s1, s2, native1, native2, ns1, ns2, p, ids, z1, z2)
            self.verify(inputs)
            yield inputs

    def int8_inputs(self, shapes, geometry, dtype):
        experts, hidden, intermediate = geometry
        torch.manual_seed(0)
        w1, s1, baseline1 = _ascend_make_weights(
            experts, 2 * intermediate, hidden, dtype, 8
        )
        w2, s2, baseline2 = _ascend_make_weights(
            experts, hidden, intermediate, dtype, 8
        )
        for num_tokens, _, _, _, topk in shapes:
            torch.manual_seed(num_tokens)
            hidden_states = torch.randn(
                (num_tokens, hidden), device=flaggems_vllm.device, dtype=dtype
            )
            probabilities, ids = torch.randn(
                (num_tokens, experts), device=flaggems_vllm.device
            ).topk(topk)
            probabilities = torch.softmax(probabilities, dim=-1).to(dtype)
            ids = ids.to(torch.int32)
            inputs = (
                hidden_states,
                w1,
                w2,
                s1,
                s2,
                baseline1,
                baseline2,
                None,
                None,
                probabilities,
                ids,
            )
            self.verify(inputs)
            yield inputs
