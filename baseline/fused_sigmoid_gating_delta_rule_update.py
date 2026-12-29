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

OP_NAME = "fused_sigmoid_gating_delta_rule_update"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True
MUTATED_INPUTS = ("initial_state",)
NATIVE_UNAVAILABLE_REASON = None

PERF_CASES: OrderedDict[str, dict] = OrderedDict(
    [
        (
            "qwen35_35b_tp4_mtp2_bs16",
            dict(
                model="Qwen3.5-35B-A3B/TP4-MTP2",
                num_seqs=16,
                seq_len=2,
                H=4,
                HV=8,
                K=128,
                V=128,
                mode="spec",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_27b_tp4_mtp4_bs16",
            dict(
                model="Qwen3.5-27B/TP4-MTP4-fp32state",
                num_seqs=16,
                seq_len=4,
                H=4,
                HV=12,
                K=128,
                V=128,
                mode="spec",
                fp32_state=True,
            ),
        ),
        (
            "qwen35_397b_tp8_mtp2_bs32",
            dict(
                model="Qwen3.5-397B-A17B/TP8-MTP2",
                num_seqs=32,
                seq_len=2,
                H=2,
                HV=8,
                K=128,
                V=128,
                mode="spec",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_35b_tp4_mixed_spec_decode32",
            dict(
                model="Qwen3.5-35B-A3B/TP4-MixedSpecDecode",
                num_seqs=32,
                seq_len=3,
                seq_lens=(1,) * 24 + (3,) * 8,
                H=4,
                HV=8,
                K=128,
                V=128,
                mode="mixed_spec",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_35b_tp4_decode1",
            dict(
                model="Qwen3.5-35B-A3B/TP4",
                num_seqs=1,
                seq_len=1,
                H=4,
                HV=8,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_35b_tp4_decode16",
            dict(
                model="Qwen3.5-35B-A3B/TP4",
                num_seqs=16,
                seq_len=1,
                H=4,
                HV=8,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_35b_tp4_decode64",
            dict(
                model="Qwen3.5-35B-A3B/TP4",
                num_seqs=64,
                seq_len=1,
                H=4,
                HV=8,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_35b_tp4_decode256",
            dict(
                model="Qwen3.5-35B-A3B/TP4-fp32state",
                num_seqs=256,
                seq_len=1,
                H=4,
                HV=8,
                K=128,
                V=128,
                mode="decode",
                fp32_state=True,
            ),
        ),
        (
            "qwen35_9b_tp1_decode8",
            dict(
                model="Qwen3.5-9B/TP1",
                num_seqs=8,
                seq_len=1,
                H=16,
                HV=32,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_9b_tp1_decode64",
            dict(
                model="Qwen3.5-9B/TP1-fp32state",
                num_seqs=64,
                seq_len=1,
                H=16,
                HV=32,
                K=128,
                V=128,
                mode="decode",
                fp32_state=True,
            ),
        ),
        (
            "qwen35_27b_tp1_decode32",
            dict(
                model="Qwen3.5-27B/TP1",
                num_seqs=32,
                seq_len=1,
                H=16,
                HV=48,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_122b_tp4_decode32",
            dict(
                model="Qwen3.5-122B-A10B/TP4-fp32state",
                num_seqs=32,
                seq_len=1,
                H=4,
                HV=16,
                K=128,
                V=128,
                mode="decode",
                fp32_state=True,
            ),
        ),
        (
            "qwen35_35b_tp2_decode32",
            dict(
                model="Qwen3.5-35B-A3B/TP2",
                num_seqs=32,
                seq_len=1,
                H=8,
                HV=16,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_27b_tp2_decode16",
            dict(
                model="Qwen3.5-27B/TP2",
                num_seqs=16,
                seq_len=1,
                H=8,
                HV=24,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_397b_tp8_decode32",
            dict(
                model="Qwen3.5-397B-A17B/TP8",
                num_seqs=32,
                seq_len=1,
                H=2,
                HV=8,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_2b_tp1_decode32",
            dict(
                model="Qwen3.5-2B/TP1",
                num_seqs=32,
                seq_len=1,
                H=16,
                HV=16,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_35b_tp8_decode128",
            dict(
                model="Qwen3.5-35B-A3B/TP8",
                num_seqs=128,
                seq_len=1,
                H=2,
                HV=4,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
            ),
        ),
        (
            "qwen35_35b_tp4_split_decode32_qkv_view",
            dict(
                model="Qwen3.5-35B-A3B/TP4-SplitNonSpecQKVView",
                num_seqs=32,
                seq_len=1,
                H=4,
                HV=8,
                K=128,
                V=128,
                mode="decode",
                fp32_state=False,
                qkv_packed=True,
                prefill_tail_tokens=512,
            ),
        ),
        (
            "qwen35_35b_tp4_mtp2_bs16_qkv_view",
            dict(
                model="Qwen3.5-35B-A3B/TP4-MTP2-QKVView",
                num_seqs=16,
                seq_len=2,
                H=4,
                HV=8,
                K=128,
                V=128,
                mode="spec",
                fp32_state=False,
                qkv_packed=True,
            ),
        ),
    ]
)

for _orig_name, _orig_spec in list(PERF_CASES.items()):
    if _orig_spec["fp32_state"]:
        _alt_name = f"{_orig_name}_actstate"
        _alt_model = _orig_spec["model"].replace("-fp32state", "-actstate")
    else:
        _alt_name = f"{_orig_name}_fp32state"
        _alt_model = f"{_orig_spec['model']}-fp32state"
    PERF_CASES[_alt_name] = {
        **_orig_spec,
        "model": _alt_model,
        "fp32_state": not _orig_spec["fp32_state"],
    }


# vLLM >= 0.32 relocated this op to vllm.third_party.flash_linear_attention.ops;
# older releases exposed an earlier signature/contract under
# vllm.model_executor.layers.fla.ops.
def native():
    global NATIVE_UNAVAILABLE_REASON
    mod_path = "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating"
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


def build_inputs(binding, dtype: torch.dtype, device: str | torch.device):
    name = binding["case"]
    spec = PERF_CASES[name]
    gen = torch.Generator(device="cpu").manual_seed(
        20261111 + sum(ord(ch) for ch in name)
    )

    N = spec["num_seqs"]
    seq_len = spec["seq_len"]
    seq_lens = spec.get("seq_lens")
    T = sum(seq_lens) if seq_lens is not None else N * seq_len
    H = spec["H"]
    HV = spec["HV"]
    K = spec["K"]
    V = spec["V"]
    state_dtype = torch.float32 if spec["fp32_state"] else dtype

    if spec.get("qkv_packed", False):
        tail = int(spec.get("prefill_tail_tokens", 0))
        total_buf_tokens = T + tail
        q_dim = H * K
        v_dim = HV * V
        mixed_qkv_host = (
            torch.randn(
                (total_buf_tokens, 2 * q_dim + v_dim),
                generator=gen,
                dtype=torch.float32,
            )
            * 0.2
        )
        mixed_qkv = _to_device_preserve_strides(mixed_qkv_host, dtype, device)
        q_part, k_part, v_part = torch.split(
            mixed_qkv[:T], [q_dim, q_dim, v_dim], dim=-1
        )
        q = q_part.view(1, T, H, K)
        k = k_part.view(1, T, H, K)
        v = v_part.view(1, T, HV, V)

        ba_host = (
            torch.randn((total_buf_tokens, 2 * HV), generator=gen, dtype=torch.float32)
            * 0.5
        )
        ba = _to_device_preserve_strides(ba_host, dtype, device)
        a_full, b_full = ba.chunk(2, dim=-1)
        a = a_full[:T]
        b = b_full[:T]
    else:
        q = _to_device_preserve_strides(
            torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            device,
        )
        k = _to_device_preserve_strides(
            torch.randn((1, T, H, K), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            device,
        )
        v = _to_device_preserve_strides(
            torch.randn((1, T, HV, V), generator=gen, dtype=torch.float32) * 0.2,
            dtype,
            device,
        )
        b = _to_device_preserve_strides(
            torch.randn((T, HV), generator=gen, dtype=torch.float32) * 0.5,
            dtype,
            device,
        )
        a = _to_device_preserve_strides(
            torch.randn((T, HV), generator=gen, dtype=torch.float32) * 0.5,
            dtype,
            device,
        )

    A_log = _to_device_preserve_strides(
        torch.randn((HV,), generator=gen, dtype=torch.float32) - 2.0,
        torch.float32,
        device,
    )
    dt_bias = _to_device_preserve_strides(
        torch.randn((HV,), generator=gen, dtype=torch.float32) * 0.2,
        dtype,
        device,
    )

    if spec["mode"] == "mixed_spec":
        max_len = max(seq_lens)
        pool = N * max_len + 16
        initial_state = _to_device_preserve_strides(
            torch.randn((pool, HV, V, K), generator=gen, dtype=torch.float32) * 0.05,
            state_dtype,
            device,
        )
        starts = [0]
        for length in seq_lens:
            starts.append(starts[-1] + length)
        cu_seqlens = torch.tensor(starts, dtype=torch.int32, device=device)
        perm = torch.randperm(N * max_len, generator=gen, dtype=torch.int32) + 1
        table = perm.view(N, max_len).clone()
        accepted_list = []
        for idx, length in enumerate(seq_lens):
            if length < max_len:
                table[idx, length:] = 0
            if length == 1:
                accepted_list.append(1)
            else:
                accepted_list.append(
                    int(torch.randint(1, length + 1, (1,), generator=gen).item())
                )
        ssm_state_indices = table.to(device=device)
        num_accepted_tokens = torch.tensor(
            accepted_list, dtype=torch.int32, device=device
        )
    else:
        pool = T + 16
        initial_state = _to_device_preserve_strides(
            torch.randn((pool, HV, V, K), generator=gen, dtype=torch.float32) * 0.05,
            state_dtype,
            device,
        )
        cu_seqlens = torch.arange(0, T + 1, seq_len, dtype=torch.int32, device=device)
        perm = torch.randperm(T, generator=gen, dtype=torch.int32) + 1
        if spec["mode"] == "spec":
            ssm_state_indices = perm.view(N, seq_len).to(device=device)
            num_accepted_tokens = torch.randint(
                1, seq_len + 1, (N,), generator=gen, dtype=torch.int32
            ).to(device=device)
        else:
            ssm_state_indices = perm[:N].to(device=device)
            num_accepted_tokens = None

    kwargs = dict(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        scale=K**-0.5,
        initial_state=initial_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
        is_kda=False,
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
