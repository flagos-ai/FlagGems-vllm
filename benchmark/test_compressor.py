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

"""Performance benchmark for compressor (Ascend vllm-ascend / Hygon vLLM baseline)."""

from __future__ import annotations

import importlib

import pytest
import torch

import flaggems_vllm
from tests.compressor_cases import (
    HYGON_PRODUCTION_CASES,
    PRODUCTION_CASES,
    ascendc_norm_rope_dtype,
    ascendc_th_inputs,
    make_hygon_inputs,
    make_inputs,
)

from . import base

_IS_ASCEND = (
    flaggems_vllm.vendor_name == "ascend"
    and hasattr(torch, "npu")
    and torch.npu.is_available()
)
_IS_HYGON = flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()
_IS_ENFLAME = flaggems_vllm.vendor_name == "enflame"

_HAS_ASCENDC = False
if _IS_ASCEND:
    try:
        from vllm_ascend.utils import enable_custom_op as _enable_vllm_ascend_custom_op

        _HAS_ASCENDC = bool(_enable_vllm_ascend_custom_op())
    except Exception:
        _HAS_ASCENDC = False
_HAS_ASCENDC = (
    _HAS_ASCENDC
    and hasattr(torch.ops, "_C_ascend")
    and hasattr(torch.ops._C_ascend, "compressor")
)

_ASCENDC_FP32_CACHE: dict[tuple[torch.dtype, str], bool] = {}
_HYGON_SCRATCH_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _resolve_ascend_inputs(inputs: dict[str, object]) -> dict[str, object]:
    x = inputs["x"]
    assert torch.is_tensor(x)
    cache_key = (x.dtype, str(x.device))
    need_fp32 = _ASCENDC_FP32_CACHE.get(cache_key)
    if need_fp32 is None:
        probe = ascendc_th_inputs(
            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
        )
        try:
            torch.ops._C_ascend.compressor(**probe)
            need_fp32 = False
        except RuntimeError:
            need_fp32 = True
        _ASCENDC_FP32_CACHE[cache_key] = need_fp32
    if not need_fp32:
        return inputs
    aligned = dict(inputs)
    for key in ("norm_weight", "rope_sin", "rope_cos"):
        val = aligned.get(key)
        if torch.is_tensor(val) and val.dtype != torch.float32:
            aligned[key] = val.to(torch.float32)
    return aligned


def _ascend_reference(index, **kwargs):
    del index
    return torch.ops._C_ascend.compressor(**kwargs)


def _ascend_candidate(index, **kwargs):
    del index
    return flaggems_vllm.compressor(**kwargs)


class AscendCompressorPerfBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            op_name="compressor",
            torch_op=_ascend_reference,
            dtypes=[torch.bfloat16],
        )
        self.set_gems(_ascend_candidate)
        self.matrix = PRODUCTION_CASES
        self.shape_desc = "case(B,S,T,H,D,R,C)"

    def get_latency(self, op, *args, **kwargs):
        # Keep FlagGems in BSH and adapt rank-3 inputs to TH for AscendC outside timing.
        if (
            op is self.torch_op
            and kwargs.get("x") is not None
            and kwargs["x"].ndim == 3
        ):
            kwargs = ascendc_th_inputs(kwargs)
        return super().get_latency(op, *args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = list(PRODUCTION_CASES)

    def get_input_iter(self, dtype):
        del dtype
        norm_rope_dtype = ascendc_norm_rope_dtype()
        for index, name in enumerate(self.shapes):
            inputs = make_inputs(
                name,
                self.device,
                seed=42,
                norm_rope_dtype=norm_rope_dtype,
            )
            yield index, _resolve_ascend_inputs(inputs)

    def record_shapes(self, index, **kwargs):
        shapes = dict(
            case=self.shapes[index],
            x=list(kwargs["x"].shape),
            head_dim=kwargs["norm_weight"].shape[0],
            cmp_ratio=kwargs["cmp_ratio"],
            coff=kwargs["coff"],
            state_cache=list(kwargs["state_cache"].shape),
        )
        if kwargs["x"].ndim == 3:
            shapes["layout"] = "AscendC TH vs FlagGems BSH"
        return shapes


def _vllm_linear_fp32(
    hidden_states: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    if weight.shape[1] == hidden_states.shape[-1]:
        if hasattr(torch.ops, "vllm") and hasattr(
            torch.ops.vllm, "hcu_linear_bf16_fp32"
        ):
            return torch.ops.vllm.hcu_linear_bf16_fp32(hidden_states, weight)
        rhs = weight.t()
    else:
        rhs = weight
    try:
        return torch.mm(hidden_states, rhs, out_dtype=torch.float32)
    except TypeError:
        return torch.mm(hidden_states.float(), rhs.float())


def _build_vllm_deepseek_compressor_baseline():
    """Fallback to vllm's DeepseekCompressor unfused kernel pipeline on ROCm/Hygon."""
    try:
        vllm_cmp = importlib.import_module("vllm.models.deepseek_v4.compressor")
        vllm_ops = importlib.import_module(
            "vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache"
        )
        vllm_save = importlib.import_module(
            "vllm.models.deepseek_v4.common.ops.save_partial_states"
        )
    except ImportError:
        return None

    if not hasattr(vllm_cmp, "DeepseekCompressor"):
        return None
    save_partial_states_kernel = getattr(vllm_save, "_SAVE_PARTIAL_STATES_KERNEL", None)
    compress_triton = getattr(vllm_ops, "compress_norm_rope_store_triton", None)
    compress_two_stage = getattr(
        vllm_ops, "compress_norm_rope_store_two_stage_triton", None
    )
    if save_partial_states_kernel is None or compress_triton is None:
        return None

    def _baseline(**kwargs):
        num_actual = int(kwargs["num_actual"])
        if num_actual == 0:
            return
        head_dim = int(kwargs["head_dim"])
        overlap = bool(kwargs["overlap"])
        proj_dim = (1 + int(overlap)) * head_dim
        hidden = kwargs["hidden_states"][:num_actual]
        kv_score = _vllm_linear_fp32(hidden, kwargs["weight"])
        kv_part, score_part = kv_score.split([proj_dim, proj_dim], dim=-1)
        pdl_kwargs = kwargs.get("pdl_kwargs") or {}
        save_partial_states_kernel(
            kv=kv_part,
            score=score_part,
            ape=kwargs["ape"],
            positions=kwargs["positions"],
            state_cache=kwargs["state_cache"],
            slot_mapping=kwargs["slot_mapping"][:num_actual],
            block_size=kwargs["block_size"],
            state_width=kwargs["state_width"],
            compress_ratio=kwargs["compress_ratio"],
            pdl_kwargs=pdl_kwargs,
        )
        common = dict(
            state_cache=kwargs["state_cache"],
            num_actual=num_actual,
            token_to_req_indices=kwargs["token_to_req_indices"],
            positions=kwargs["positions"],
            slot_mapping=kwargs["slot_mapping"],
            block_table=kwargs["block_table"],
            block_size=kwargs["block_size"],
            state_width=kwargs["state_width"],
            cos_sin_cache=kwargs["cos_sin_cache"],
            kv_cache=kwargs["kv_cache"],
            k_cache_metadata=kwargs["k_cache_metadata"],
            pdl_kwargs=pdl_kwargs,
            head_dim=head_dim,
            rope_head_dim=kwargs["rope_head_dim"],
            compress_ratio=kwargs["compress_ratio"],
            overlap=overlap,
            use_fp4_cache=kwargs["use_fp4_cache"],
            rms_norm_weight=kwargs["rms_norm_weight"],
            rms_norm_eps=kwargs["rms_norm_eps"],
            quant_block=kwargs["quant_block"],
            token_stride=kwargs["token_stride"],
            scale_dim=kwargs["scale_dim"],
        )
        if head_dim == 512 and not overlap and compress_two_stage is not None:
            key = (num_actual, head_dim, str(hidden.device))
            scratch = _HYGON_SCRATCH_CACHE.get(key)
            if scratch is None:
                scratch = torch.empty(
                    (num_actual, head_dim), dtype=torch.float32, device=hidden.device
                )
                _HYGON_SCRATCH_CACHE[key] = scratch
            num_decode_tokens = int(kwargs.get("num_decode_tokens", 0))
            compress_two_stage(
                **common,
                num_decode_tokens=num_decode_tokens,
                compress_scratch=scratch,
            )
        else:
            compress_triton(**common)

    _baseline._is_vllm_fallback = True
    return _baseline


def _find_hygon_native_baseline():
    """Discover native Hygon vllm_hcu/vllm_plugin_das baseline, falling back to vLLM DeepseekCompressor."""
    for mod_name in ("vllm_hcu", "vllm_plugin_das", "vllm_plugin_das.ops"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for attr in ("deepseek_v4_compressor", "compressor"):
            fn = getattr(mod, attr, None)
            if callable(fn):
                return fn
    for ns_name in ("_C", "vllm"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is None:
            continue
        for attr in ("deepseek_v4_compressor", "compressor"):
            fn = getattr(ns, attr, None)
            if fn is not None:
                return fn
    return _build_vllm_deepseek_compressor_baseline()


_HYGON_NATIVE_BASELINE = _find_hygon_native_baseline() if _IS_HYGON else None


def _hygon_reference(index, **kwargs):
    del index
    assert _HYGON_NATIVE_BASELINE is not None
    kwargs = dict(kwargs)
    kwargs.pop("num_decode_tokens", None)
    return _HYGON_NATIVE_BASELINE(**kwargs)


def _hygon_candidate(index, **kwargs):
    del index
    kwargs = dict(kwargs)
    kwargs.pop("num_decode_tokens", None)
    flaggems_vllm.deepseek_v4_compressor(**kwargs)


class HygonCompressorPerfBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            op_name="compressor",
            torch_op=_hygon_reference,
            dtypes=[torch.bfloat16],
        )
        self.set_gems(_hygon_candidate)
        self.matrix = HYGON_PRODUCTION_CASES
        self.shape_desc = "case(mode,B,S,H,D,R)"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        is_vllm_fallback = getattr(_HYGON_NATIVE_BASELINE, "_is_vllm_fallback", False)
        if is_vllm_fallback:
            # vLLM's fallback compress_norm_rope_store_triton embeds CUDA PTX
            # (cvt.rn.satfinite.e2m1x2.f32) for MXFP4, which fails HSACO compilation
            # on Hygon DCU. Measure the 16 non-MXFP4 production cases against vLLM.
            self.shapes = [
                name
                for name, case in HYGON_PRODUCTION_CASES.items()
                if not getattr(case, "use_fp4_cache", False)
                and not name.startswith("mxfp4_")
            ]
        else:
            self.shapes = list(HYGON_PRODUCTION_CASES)

    def get_input_iter(self, dtype):
        del dtype
        for index, name in enumerate(self.shapes):
            inputs = make_hygon_inputs(name, self.device, seed=42)
            # Only pass decode token count hint to two-stage vLLM fallback when in decode mode.
            if "decode" in name:
                inputs["num_decode_tokens"] = int(inputs["num_actual"])
            yield index, inputs

    def record_shapes(self, index, **kwargs):
        return dict(
            case=self.shapes[index],
            hidden_states=list(kwargs["hidden_states"].shape),
            weight=list(kwargs["weight"].shape),
            head_dim=kwargs["head_dim"],
            compress_ratio=kwargs["compress_ratio"],
            overlap=kwargs["overlap"],
            kv_cache=list(kwargs["kv_cache"].shape),
        )


def _enflame_input_fn(case_name, dtype, device):
    del dtype
    inputs = make_inputs(
        case_name,
        device=device,
        seed=42,
        norm_rope_dtype=ascendc_norm_rope_dtype(),
    )
    yield (inputs,)


class _EnflameCompressorBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        self.shapes = list(PRODUCTION_CASES)
        self.shape_desc = "case(B,S,T,H,D,R,C)"

    def set_more_shapes(self):
        return []


@pytest.mark.compressor
def test_compressor():
    if _IS_ASCEND:
        if not _HAS_ASCENDC:
            pytest.skip("vllm-ascend custom operators are unavailable")
        AscendCompressorPerfBenchmark().run()
    elif _IS_HYGON:
        if _HYGON_NATIVE_BASELINE is None:
            pytest.skip("Hygon vllm DeepseekCompressor baseline is unavailable")
        HygonCompressorPerfBenchmark().run()
    elif _IS_ENFLAME:
        # Enflame GCU has no AscendC baseline; measure FlagGems latency only.
        bench = _EnflameCompressorBenchmark(
            op_name="compressor",
            input_fn=_enflame_input_fn,
            torch_op=None,
            dtypes=[torch.bfloat16],
        )
        bench.set_gems(flaggems_vllm.compressor)
        bench.run()
    else:
        pytest.skip("requires Ascend NPU, Hygon DCU, or Enflame GCU")
