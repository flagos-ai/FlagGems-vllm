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

from __future__ import annotations

from collections import OrderedDict

import torch

OP_NAME = "fused_recurrent_kda_packed_decode"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True
MUTATED_INPUTS = ("initial_state",)
NATIVE_UNAVAILABLE_REASON = None

PERF_CASES: OrderedDict[str, dict] = OrderedDict(
    [
        (
            "kimik3_tp8_decode1_fp32state",
            dict(
                model="Kimi-K3/TP8-fp32state",
                B=1,
                H=12,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_decode8_fp32state",
            dict(
                model="Kimi-K3/TP8-fp32state",
                B=8,
                H=12,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_decode32_fp32state",
            dict(
                model="Kimi-K3/TP8-fp32state",
                B=32,
                H=12,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_decode128_fp32state",
            dict(
                model="Kimi-K3/TP8-fp32state",
                B=128,
                H=12,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_decode1_fp32state",
            dict(
                model="Kimi-K3/TP4-fp32state",
                B=1,
                H=24,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_decode16_fp32state",
            dict(
                model="Kimi-K3/TP4-fp32state",
                B=16,
                H=24,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp4_decode64_fp32state",
            dict(
                model="Kimi-K3/TP4-fp32state",
                B=64,
                H=24,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp2_decode32_fp32state",
            dict(
                model="Kimi-K3/TP2-fp32state",
                B=32,
                H=48,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp1_decode16_fp32state",
            dict(
                model="Kimi-K3/TP1-fp32state",
                B=16,
                H=96,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimilinear_48b_tp4_decode32_fp32state",
            dict(
                model="KimiLinear-48B/TP4-softplus-fp32state",
                B=32,
                H=8,
                K=128,
                V=128,
                lower_bound=None,
                fp32_state=True,
                proj_view=False,
                alloc_out=False,
            ),
        ),
        (
            "kimilinear_48b_tp1_decode32_fp32state",
            dict(
                model="KimiLinear-48B/TP1-softplus-fp32state",
                B=32,
                H=32,
                K=128,
                V=128,
                lower_bound=None,
                fp32_state=True,
                proj_view=False,
                alloc_out=False,
            ),
        ),
        (
            "kimik3_tp4_decode64_actstate",
            dict(
                model="Kimi-K3/TP4-actstate",
                B=64,
                H=24,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=False,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_decode32_actstate",
            dict(
                model="Kimi-K3/TP8-actstate",
                B=32,
                H=12,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=False,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp8_decode128_actstate",
            dict(
                model="Kimi-K3/TP8-actstate",
                B=128,
                H=12,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=False,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp2_decode32_actstate",
            dict(
                model="Kimi-K3/TP2-actstate",
                B=32,
                H=48,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=False,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimik3_tp1_decode16_actstate",
            dict(
                model="Kimi-K3/TP1-actstate",
                B=16,
                H=96,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=False,
                proj_view=True,
                alloc_out=True,
            ),
        ),
        (
            "kimilinear_48b_tp2_decode64_fp32state",
            dict(
                model="KimiLinear-48B/TP2-softplus-fp32state",
                B=64,
                H=16,
                K=128,
                V=128,
                lower_bound=None,
                fp32_state=True,
                proj_view=False,
                alloc_out=False,
            ),
        ),
        (
            "kimik3_tp4_mixed_slice_decode32_fp32state",
            dict(
                model="Kimi-K3/TP4-MixedBatchSlice-fp32state",
                B=32,
                H=24,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=True,
                alloc_out=True,
                prefill_tail_tokens=512,
            ),
        ),
        (
            "kimik3_tp4_postconv_strided_beta_decode32_fp32state",
            dict(
                model="Kimi-K3/TP4-PostConvContigQKV-StridedBeta-fp32state",
                B=32,
                H=24,
                K=128,
                V=128,
                lower_bound=-5.0,
                fp32_state=True,
                proj_view=False,
                strided_beta=True,
                alloc_out=True,
            ),
        ),
    ]
)

# Ensure 100% symmetric state-precision coverage across all Kimi-K3 / KimiLinear
# shapes: every default FP32-state case (`_fp32state`) is paired with its
# explicit activation-dtype state override counterpart (`_actstate`).
for _orig_name, _orig_spec in list(PERF_CASES.items()):
    if _orig_spec["fp32_state"] and _orig_name.endswith("_fp32state"):
        _alt_name = f"{_orig_name[:-10]}_actstate"
        if _alt_name not in PERF_CASES:
            PERF_CASES[_alt_name] = {
                **_orig_spec,
                "model": _orig_spec["model"].replace("-fp32state", "-actstate"),
                "fp32_state": False,
            }


def native():
    global NATIVE_UNAVAILABLE_REASON
    mod_path = "vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent"
    try:
        mod = __import__(mod_path, fromlist=[OP_NAME])
        native_op = getattr(mod, OP_NAME)
        if callable(native_op):
            NATIVE_UNAVAILABLE_REASON = None
            return native_op
        NATIVE_UNAVAILABLE_REASON = f"{mod_path}.{OP_NAME} is not callable"
    except (ImportError, AttributeError) as exc:
        NATIVE_UNAVAILABLE_REASON = repr(exc)
    return None


def grid():
    return [{"case": name} for name in PERF_CASES]


def key_shape(binding):
    return [binding["case"]]


def _to_device_preserve_strides(
    host_tensor: torch.Tensor, dtype: torch.dtype, device: str | torch.device
) -> torch.Tensor:
    cast_host = host_tensor.to(dtype=dtype)
    dev = torch.device(device)
    if dev.type == "cpu":
        return cast_host
    out = torch.empty_strided(
        cast_host.shape, cast_host.stride(), dtype=dtype, device=dev
    )
    out.copy_(cast_host)
    return out


def _seed_key(name: str) -> str:
    if name.endswith("_actstate"):
        return f"{name[:-9]}_fp32state"
    return name


def build_inputs(binding, dtype: torch.dtype, device: str | torch.device):
    name = binding["case"]
    spec = PERF_CASES[name]
    seed_key = _seed_key(name)
    gen = torch.Generator(device="cpu").manual_seed(
        20261118 + sum(ord(ch) for ch in seed_key)
    )

    B = spec["B"]
    H = spec["H"]
    K = spec["K"]
    V = spec["V"]
    tail = int(spec.get("prefill_tail_tokens", 0))
    total_tokens = B + tail
    state_dtype = torch.float32 if spec["fp32_state"] else dtype
    qkv_width = 2 * H * K + H * V

    if spec.get("proj_view", False):
        local_width = qkv_width + H * V + K + H
        pad = -local_width % 16
        proj_width = local_width + pad
        proj_host = (
            torch.randn((total_tokens, proj_width), generator=gen, dtype=torch.float32)
            * 0.2
        )
        proj = _to_device_preserve_strides(proj_host, dtype, device)
        mixed_qkv = proj[:B, :qkv_width]
        beta_start = qkv_width + H * V + K
        raw_beta = proj[:B, beta_start : beta_start + H].unsqueeze(0)
    elif spec.get("strided_beta", False):
        # Matches vLLM Kimi-K3 Triton decode (kimi_k3/nvidia/kda.py:1324-1343):
        # causal_conv1d_update writes mixed_qkv into a contiguous post-conv buffer,
        # while raw_beta remains a slice of the wide projection buffer.
        mixed_qkv = _to_device_preserve_strides(
            torch.randn((B, qkv_width), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            device,
        )
        local_width = qkv_width + H * V + K + H
        pad = -local_width % 16
        proj_width = local_width + pad
        proj_host = (
            torch.randn((total_tokens, proj_width), generator=gen, dtype=torch.float32)
            * 0.5
        )
        proj = _to_device_preserve_strides(proj_host, dtype, device)
        beta_start = qkv_width + H * V + K
        raw_beta = proj[:B, beta_start : beta_start + H].unsqueeze(0)
    else:
        mixed_qkv = _to_device_preserve_strides(
            torch.randn((B, qkv_width), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            device,
        )
        raw_beta = _to_device_preserve_strides(
            torch.randn((1, B, H), generator=gen, dtype=torch.float32) * 0.5,
            dtype,
            device,
        )

    raw_g_full = _to_device_preserve_strides(
        torch.randn((1, total_tokens, H, K), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        device,
    )
    raw_g = raw_g_full[:, :B]

    A_log = _to_device_preserve_strides(
        torch.randn((H,), generator=gen, dtype=torch.float32) - 2.0,
        torch.float32,
        device,
    )
    dt_bias = _to_device_preserve_strides(
        torch.randn((H * K,), generator=gen, dtype=torch.float32) * 0.2,
        torch.float32,
        device,
    )

    pool = B + 16
    initial_state = _to_device_preserve_strides(
        torch.randn((pool, H, V, K), generator=gen, dtype=torch.float32) * 0.05,
        state_dtype,
        device,
    )
    perm = torch.randperm(B, generator=gen, dtype=torch.int32) + 1
    state_indices = perm.to(device=device)

    if spec.get("alloc_out", True):
        out_full = torch.empty(
            (1, total_tokens, H, V), dtype=dtype, device=torch.device(device)
        )
        out = out_full[:, :B]
    else:
        out = None

    kwargs = dict(
        mixed_qkv=mixed_qkv,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=spec["lower_bound"],
        initial_state=initial_state,
        state_indices=state_indices,
        scale=K**-0.5,
        out=out,
    )
    return (), kwargs


def config(binding, dtype: torch.dtype) -> dict:
    _, kwargs = build_inputs(binding, dtype, "cpu")
    name = binding["case"]
    spec = PERF_CASES[name]

    def _describe(val):
        if isinstance(val, torch.Tensor):
            return {
                "shape": list(val.shape),
                "stride": list(val.stride()),
                "dtype": str(val.dtype),
            }
        return {"scalar": val}

    return {
        "case": name,
        "dims": dict(spec),
        "inputs": {
            "_case": {"scalar": name},
            **{k: _describe(v) for k, v in kwargs.items() if v is not None},
        },
        "mutation": ["initial_state"],
        "graph": False,
    }
